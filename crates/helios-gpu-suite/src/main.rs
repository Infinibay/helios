//! Helios multi-API GPU verification suite (Vulkan, DX11, DX10, DX12, OpenGL).

pub mod backends;
pub mod crc;
pub mod report;
pub mod watchdog;
pub mod win32_window;

use report::{ApiFilter, CategoryFilter, SuiteConfig, SuiteReport};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::ExitCode;
use std::time::Duration;
use watchdog::WatchdogHandle;

fn print_usage() {
    eprintln!(
        "Usage: helios-gpu-suite [OPTIONS]\n\
         \n\
         Options:\n\
           --api <all|vk|dx12|dx11|dx10|gl|mp> GPU API backend filter (default: all)\n\
           --category <all|sync|ordering|mem|fmt|pipe|compute|wsi|stress>\n\
                                              Filter tests by inferred category (default: all)\n\
           --test <substring>                 Run only tests whose name contains substring\n\
           --repeat <N>                       Repeat selected backends N times (default: 1)\n\
           --fail-fast                        Stop running further tests after first FAIL or HANG\n\
           --verbose                          Print full per-test ASCII table even when >40 tests\n\
           --res <WxH>                        Target render/window resolution (default: 1920x1080)\n\
           --fullscreen                       Create borderless fullscreen WSI windows\n\
           --frames <N>                       Frames for swapchain tests (default: 180)\n\
           --stream-stress                    Enable long stress + mid-run resize tests\n\
           --watchdog-ms <ms>                 Stall watchdog timeout in ms (default: 3000)\n\
           --json <path>                      Write JSON report to path (always includes all tests)\n\
           --host-diag <url>                  Optional HTTP URL for host shm-diag snapshot\n\
           --infinigpu-diag <url>             Optional HTTP URL for InfiniGPU /telemetry (default auto-probe)\n\
           -h, --help                         Show this help message"
    );
}

fn parse_res(s: &str) -> Result<(u32, u32), String> {
    let lower = s.to_ascii_lowercase();
    let (ws, hs) = lower
        .split_once('x')
        .ok_or_else(|| format!("invalid --res '{s}' (expected WxH, e.g. 1920x1080)"))?;
    let w: u32 = ws
        .parse()
        .map_err(|_| format!("invalid width '{ws}' in --res '{s}'"))?;
    let h: u32 = hs
        .parse()
        .map_err(|_| format!("invalid height '{hs}' in --res '{s}'"))?;
    if w < 64 || h < 64 {
        return Err(format!("--res '{s}' must be at least 64x64"));
    }
    Ok((w, h))
}

#[derive(Debug)]
enum CliAction {
    Help,
    RunSuite(SuiteConfig),
    InternalWorker { mode: String, cfg: SuiteConfig },
}

fn parse_cli<I: IntoIterator<Item = String>>(args: I) -> Result<CliAction, String> {
    let mut cfg = SuiteConfig::default();
    let mut internal_worker: Option<String> = None;
    let mut iter = args.into_iter().skip(1);

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(CliAction::Help),
            "--api" => {
                let v = iter.next().ok_or("--api requires a value")?;
                cfg.api = ApiFilter::parse(&v)?;
            }
            "--category" => {
                let v = iter.next().ok_or("--category requires a value")?;
                cfg.category = CategoryFilter::parse(&v)?;
            }
            "--test" => {
                let v = iter.next().ok_or("--test requires a value")?;
                cfg.test_filter = Some(v);
            }
            "--repeat" => {
                let v = iter.next().ok_or("--repeat requires a positive integer")?;
                let n = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --repeat '{v}'"))?;
                if n == 0 {
                    return Err("--repeat must be at least 1".to_string());
                }
                cfg.repeat = n;
            }
            "--fail-fast" => {
                cfg.fail_fast = true;
            }
            "-v" | "--verbose" => {
                cfg.verbose = true;
            }
            "--res" => {
                let v = iter.next().ok_or("--res requires a value (WxH)")?;
                let (w, h) = parse_res(&v)?;
                cfg.width = w;
                cfg.height = h;
            }
            "--fullscreen" => {
                cfg.fullscreen = true;
            }
            "--frames" => {
                let v = iter.next().ok_or("--frames requires a number")?;
                cfg.frames = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --frames '{v}'"))?
                    .max(1);
            }
            "--stream-stress" => {
                cfg.stream_stress = true;
            }
            "--watchdog-ms" => {
                let v = iter.next().ok_or("--watchdog-ms requires milliseconds")?;
                cfg.watchdog_ms = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --watchdog-ms '{v}'"))?
                    .max(100);
            }
            "--json" => {
                let v = iter.next().ok_or("--json requires a file path")?;
                cfg.json_path = Some(v);
            }
            "--host-diag" => {
                let v = iter.next().ok_or("--host-diag requires an HTTP URL")?;
                cfg.host_diag_url = Some(v);
            }
            "--infinigpu-diag" => {
                let v = iter.next().ok_or("--infinigpu-diag requires an HTTP URL")?;
                cfg.infinigpu_diag_url = Some(v);
            }
            "--internal-worker" => {
                let v = iter.next().ok_or("--internal-worker requires a mode")?;
                internal_worker = Some(v);
            }
            other => {
                return Err(format!("unknown argument '{other}' (use --help)"));
            }
        }
    }

    match internal_worker {
        Some(mode) => Ok(CliAction::InternalWorker { mode, cfg }),
        None => Ok(CliAction::RunSuite(cfg)),
    }
}

#[cfg(test)]
fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Option<SuiteConfig>, String> {
    match parse_cli(args)? {
        CliAction::Help => Ok(None),
        CliAction::RunSuite(cfg) | CliAction::InternalWorker { cfg, .. } => Ok(Some(cfg)),
    }
}

/// Lightweight dependency-free HTTP/1.1 GET returning parsed JSON (`http://host:port/path`).
pub fn fetch_http_json(url: &str, timeout: Duration) -> Result<serde_json::Value, String> {
    let stripped = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// URLs are supported (got '{url}')"))?;
    let (host_port, path) = match stripped.split_once('/') {
        Some((hp, p)) => (hp, format!("/{p}")),
        None => (stripped, "/".to_string()),
    };
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };

    let sock_addr: std::net::SocketAddr = addr
        .parse()
        .or_else(|_| {
            use std::net::ToSocketAddrs;
            addr.to_socket_addrs()
                .ok()
                .and_then(|mut it| it.next())
                .ok_or(())
        })
        .map_err(|_| format!("invalid address '{addr}'"))?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, timeout)
        .map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    // Use HTTP/1.0 so servers never wrap the JSON body in `Transfer-Encoding: chunked`.
    let req = format!(
        "GET {path} HTTP/1.0\r\nHost: {host_port}\r\nConnection: close\r\nAccept: application/json\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write: {e}"))?;
    let mut raw = Vec::new();
    if let Err(e) = stream.read_to_end(&mut raw) {
        if raw.is_empty() {
            return Err(format!("read: {e}"));
        }
    }
    let text = String::from_utf8_lossy(&raw);
    let body = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .unwrap_or(&text)
        .trim();
    serde_json::from_str::<serde_json::Value>(body)
        .map_err(|e| format!("invalid JSON from {url}: {e}"))
}

/// Lightweight dependency-free HTTP/1.1 GET for `--host-diag http://host:port/path`.
fn fetch_host_diag(url: &str) -> serde_json::Value {
    match fetch_http_json(url, Duration::from_secs(3)) {
        Ok(val) => val,
        Err(e) => serde_json::json!({ "error": e, "url": url }),
    }
}

/// Preload app-local DXVK DLLs (`dxgi.dll`, `d3d11.dll`, `d3d10core.dll`) from `<exe_dir>`
/// before any backend runs so LunarG `vulkan-1.dll` or Windows `d3d10.dll` cannot bind to
/// `C:\Windows\System32\{dxgi,d3d11,d3d10core}.dll` first during `--api all`.
#[cfg(windows)]
fn preload_local_dx_dlls(cfg: &SuiteConfig) {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::OnceLock;

    if !(cfg.api.includes("dx10") || cfg.api.includes("dx11") || cfg.api.includes("dx12")) {
        return;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
    }

    static PRELOADED_HANDLES: OnceLock<Vec<usize>> = OnceLock::new();

    let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.to_path_buf()))
    else {
        return;
    };

    let mut handles = Vec::new();
    let mut loaded_names = Vec::new();
    for dll in ["dxgi.dll", "d3d11.dll", "d3d10core.dll"] {
        let dll_path = exe_dir.join(dll);
        if !dll_path.is_file() {
            continue;
        }
        let wide: Vec<u16> = dll_path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 path string.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if !handle.is_null() {
            handles.push(handle as usize);
            loaded_names.push(dll);
        } else {
            let err = std::io::Error::last_os_error();
            eprintln!(
                "[SUITE] warning: failed to preload {}: {err}",
                dll_path.display()
            );
        }
    }

    if !loaded_names.is_empty() {
        let _ = PRELOADED_HANDLES.set(handles);
        eprintln!(
            "[SUITE] preloaded app-local DLLs from {}: {}",
            exe_dir.display(),
            loaded_names.join(", ")
        );
    }
}

/// Hidden child worker entrypoint invoked by `backends::multiproc`.
fn run_internal_worker(mode: &str, mut cfg: SuiteConfig) -> ExitCode {
    match mode {
        "noop_ready" => {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "READY");
            let _ = out.flush();
            drop(out);
            std::thread::sleep(Duration::from_millis(u64::from(cfg.frames.min(10_000))));
            ExitCode::SUCCESS
        }
        "hang_forever" => {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "READY");
            let _ = out.flush();
            drop(out);
            loop {
                std::thread::sleep(Duration::from_secs(60));
            }
        }
        "vk_mem_ordering_survivor" => {
            cfg.api = ApiFilter::Vk;
            let repeats = cfg.repeat.max(1);
            let wd = WatchdogHandle::new(cfg.clone(), true);
            let mut results = Vec::new();
            for _ in 0..repeats {
                let mut mem_cfg = cfg.clone();
                mem_cfg.category = CategoryFilter::Mem;
                mem_cfg.repeat = 1;
                results.extend(backends::vulkan::run_tests(&mem_cfg, &wd));
                wd.record_completed(&results);

                let mut ord_cfg = cfg.clone();
                ord_cfg.category = CategoryFilter::Ordering;
                ord_cfg.repeat = 1;
                results.extend(backends::vulkan::run_tests(&ord_cfg, &wd));
                wd.record_completed(&results);
            }
            wd.shutdown();
            let report = SuiteReport::from_results(cfg, results, None);
            println!("{}", report.format_ascii_table());
            if report.failed > 0 || report.hung > 0 {
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        }
        "vk_compute_loop" => {
            cfg.api = ApiFilter::Vk;
            cfg.category = CategoryFilter::Compute;
            cfg.repeat = cfg.repeat.max(300);
            run_suite(cfg)
        }
        "vk_present_loop" => {
            cfg.api = ApiFilter::Vk;
            cfg.test_filter = Some("vk_wsi_swapchain_present".to_string());
            cfg.frames = cfg.frames.max(50_000);
            run_suite(cfg)
        }
        "dx11_present_loop" => {
            cfg.api = ApiFilter::Dx11;
            cfg.test_filter = Some("dx11_swapchain_present_stress".to_string());
            cfg.frames = cfg.frames.max(50_000);
            run_suite(cfg)
        }
        "dx12_present_loop" => {
            cfg.api = ApiFilter::Dx12;
            cfg.test_filter = Some("dx12_swapchain_present_stress".to_string());
            cfg.frames = cfg.frames.max(50_000);
            run_suite(cfg)
        }
        "gl_present_loop" => {
            cfg.api = ApiFilter::Gl;
            cfg.test_filter = Some("gl_stress_swapbuffers_sustained".to_string());
            cfg.frames = cfg.frames.max(50_000);
            run_suite(cfg)
        }
        other => {
            eprintln!("error: unknown --internal-worker mode '{other}'");
            ExitCode::from(2)
        }
    }
}

fn run_suite(cfg: SuiteConfig) -> ExitCode {
    #[cfg(windows)]
    preload_local_dx_dlls(&cfg);

    let wd = WatchdogHandle::new(cfg.clone(), true);
    let results = backends::run_selected_backends(&cfg, &wd);
    wd.shutdown();

    let host_diag = cfg.host_diag_url.as_deref().map(fetch_host_diag);
    let report = SuiteReport::from_results(cfg.clone(), results, host_diag);

    println!("{}", report.format_ascii_table());

    if let Some(ref json_path) = cfg.json_path {
        if let Err(e) = report.write_json(json_path) {
            eprintln!("error: failed to write JSON report to '{json_path}': {e}");
            return ExitCode::from(1);
        }
        eprintln!("[SUITE] JSON report written to {json_path}");
    }

    if report.failed > 0 || report.hung > 0 {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

fn main() -> ExitCode {
    match parse_cli(std::env::args()) {
        Ok(CliAction::Help) => {
            print_usage();
            ExitCode::SUCCESS
        }
        Ok(CliAction::RunSuite(cfg)) => run_suite(cfg),
        Ok(CliAction::InternalWorker { mode, cfg }) => run_internal_worker(&mode, cfg),
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parsing() {
        let args = [
            "helios-gpu-suite",
            "--api",
            "dx11",
            "--category",
            "ordering",
            "--test",
            "swapchain",
            "--repeat",
            "3",
            "--fail-fast",
            "--verbose",
            "--res",
            "1280x720",
            "--fullscreen",
            "--frames",
            "60",
            "--stream-stress",
            "--watchdog-ms",
            "5000",
            "--json",
            "out.json",
            "--host-diag",
            "http://10.10.1.1:8080/v1/vms/abc/shm-diag",
        ]
        .into_iter()
        .map(String::from);

        let cfg = parse_args(args).unwrap().unwrap();
        assert_eq!(cfg.api, ApiFilter::Dx11);
        assert_eq!(cfg.category, CategoryFilter::Ordering);
        assert_eq!(cfg.test_filter.as_deref(), Some("swapchain"));
        assert_eq!(cfg.repeat, 3);
        assert!(cfg.fail_fast);
        assert!(cfg.verbose);
        assert_eq!(cfg.width, 1280);
        assert_eq!(cfg.height, 720);
        assert!(cfg.fullscreen);
        assert_eq!(cfg.frames, 60);
        assert!(cfg.stream_stress);
        assert_eq!(cfg.watchdog_ms, 5000);
        assert_eq!(cfg.json_path.as_deref(), Some("out.json"));
        assert_eq!(
            cfg.host_diag_url.as_deref(),
            Some("http://10.10.1.1:8080/v1/vms/abc/shm-diag")
        );
    }

    #[test]
    fn cli_rejects_invalid_repeat_and_category() {
        let bad_repeat = ["helios-gpu-suite", "--repeat", "0"]
            .into_iter()
            .map(String::from);
        assert!(parse_args(bad_repeat).is_err());

        let bad_cat = ["helios-gpu-suite", "--category", "bogus"]
            .into_iter()
            .map(String::from);
        assert!(parse_args(bad_cat).is_err());
    }

    #[test]
    fn cli_parses_mp_api_and_internal_worker() {
        let mp_args = ["helios-gpu-suite", "--api", "mp", "--test", "kill", "--fullscreen"]
            .into_iter()
            .map(String::from);
        let cfg = parse_args(mp_args).unwrap().unwrap();
        assert_eq!(cfg.api, ApiFilter::Mp);
        assert_eq!(cfg.test_filter.as_deref(), Some("kill"));
        assert!(cfg.fullscreen);

        let worker_args = [
            "helios-gpu-suite",
            "--internal-worker",
            "vk_mem_ordering_survivor",
            "--repeat",
            "2",
            "--watchdog-ms",
            "12000",
        ]
        .into_iter()
        .map(String::from);
        match parse_cli(worker_args).unwrap() {
            CliAction::InternalWorker { mode, cfg } => {
                assert_eq!(mode, "vk_mem_ordering_survivor");
                assert_eq!(cfg.repeat, 2);
                assert_eq!(cfg.watchdog_ms, 12000);
            }
            other => panic!("expected InternalWorker, got {other:?}"),
        }
    }
}
