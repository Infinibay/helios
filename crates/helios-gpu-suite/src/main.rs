//! Helios multi-API GPU verification suite (Vulkan, DX11, DX10, DX12, OpenGL).

pub mod backends;
pub mod crc;
pub mod report;
pub mod watchdog;
pub mod win32_window;

use report::{ApiFilter, SuiteConfig, SuiteReport};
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
           --api <all|vk|dx12|dx11|dx10|gl>   GPU API backend filter (default: all)\n\
           --test <substring>                 Run only tests whose name contains substring\n\
           --res <WxH>                        Target render/window resolution (default: 1920x1080)\n\
           --fullscreen                       Create borderless fullscreen WSI windows\n\
           --frames <N>                       Frames for swapchain tests (default: 180)\n\
           --stream-stress                    Enable long stress + mid-run resize tests\n\
           --watchdog-ms <ms>                 Stall watchdog timeout in ms (default: 3000)\n\
           --json <path>                      Write JSON report to path\n\
           --host-diag <url>                  Optional HTTP URL for host shm-diag snapshot\n\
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

fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Option<SuiteConfig>, String> {
    let mut cfg = SuiteConfig::default();
    let mut iter = args.into_iter().skip(1);

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--api" => {
                let v = iter.next().ok_or("--api requires a value")?;
                cfg.api = ApiFilter::parse(&v)?;
            }
            "--test" => {
                let v = iter.next().ok_or("--test requires a value")?;
                cfg.test_filter = Some(v);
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
            other => {
                return Err(format!("unknown argument '{other}' (use --help)"));
            }
        }
    }

    Ok(Some(cfg))
}

/// Lightweight dependency-free HTTP/1.1 GET for `--host-diag http://host:port/path`.
fn fetch_host_diag(url: &str) -> serde_json::Value {
    let stripped = match url.strip_prefix("http://") {
        Some(rest) => rest,
        None => {
            return serde_json::json!({
                "error": "only http:// URLs are supported for --host-diag",
                "url": url,
            });
        }
    };
    let (host_port, path) = match stripped.split_once('/') {
        Some((hp, p)) => (hp, format!("/{p}")),
        None => (stripped, "/".to_string()),
    };
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };

    let mut stream = match TcpStream::connect(&addr) {
        Ok(s) => s,
        Err(e) => {
            return serde_json::json!({
                "error": format!("connect {addr}: {e}"),
                "url": url,
            });
        }
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));

    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\nAccept: application/json\r\n\r\n"
    );
    if let Err(e) = stream.write_all(req.as_bytes()) {
        return serde_json::json!({ "error": format!("write: {e}"), "url": url });
    }
    let mut raw = Vec::new();
    if let Err(e) = stream.read_to_end(&mut raw) {
        if raw.is_empty() {
            return serde_json::json!({ "error": format!("read: {e}"), "url": url });
        }
    }
    let text = String::from_utf8_lossy(&raw);
    let body = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .unwrap_or(&text)
        .trim();
    match serde_json::from_str::<serde_json::Value>(body) {
        Ok(val) => val,
        Err(_) => serde_json::json!({ "raw": body, "url": url }),
    }
}

fn main() -> ExitCode {
    let cfg = match parse_args(std::env::args()) {
        Ok(Some(c)) => c,
        Ok(None) => {
            print_usage();
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            return ExitCode::from(2);
        }
    };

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parsing() {
        let args = [
            "helios-gpu-suite",
            "--api",
            "dx11",
            "--test",
            "swapchain",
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
        assert_eq!(cfg.test_filter.as_deref(), Some("swapchain"));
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
}
