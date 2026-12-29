//! HTTP/1.1 JSON Control API (`:9454`) & Multi-VM Worker Supervisor (`in-process` and
//! `--sandbox-mode=process-per-vm` isolated worker processes, Spec 05 §1.2 & §4).

use crate::capabilities::SandboxMode;
use crate::cuda::CudaSessionDispatcher;
use crate::server::{create_shm_host_session, run_shm_session, HostServices};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_HTTP_REQ_BYTES: usize = 64 * 1024;

#[derive(Debug, Deserialize)]
pub struct RegisterVmRequest {
    pub shm_path: String,
    #[serde(default)]
    pub shm_size_mib: Option<u64>,
    #[serde(default)]
    pub vsock_cid: Option<u32>,
    #[serde(default)]
    pub vram_soft_mb: Option<u64>,
    #[serde(default)]
    pub vram_hard_mb: Option<u64>,
    #[serde(default)]
    pub queues: Option<u32>,
    #[serde(default)]
    pub gpu_index: Option<u32>,
    #[serde(default)]
    pub pci_bus: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct VramPolicyRequest {
    pub vram_soft_mb: u64,
    pub vram_hard_mb: u64,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    gpu_count: usize,
    active_vms: usize,
    sandbox_mode: &'static str,
    cuda_available: bool,
}

#[derive(Debug, Serialize)]
struct GpuInfoResponse {
    gpu_index: u32,
    pci_bus: Option<String>,
    device_name: String,
    vendor: String,
    vendor_id: u32,
    device_id: u32,
    api_version: u32,
    vram_bytes: u64,
    supports_external_memory_host: bool,
    supports_robustness2: bool,
    supports_device_fault: bool,
    bda_allowed: bool,
}

#[derive(Debug, Serialize)]
pub struct VmInfoResponse {
    vm_id: String,
    shm_path: String,
    shm_size_mib: u64,
    vsock_cid: Option<u32>,
    gpu_index: u32,
    mode: &'static str,
    pid: Option<u32>,
    vram_used_bytes: u64,
    vram_soft_limit_bytes: u64,
    vram_hard_limit_bytes: u64,
    pressure_level: u32,
}

enum VmWorkerHandle {
    InProcess {
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    },
    SandboxedProcess {
        child: Child,
    },
}

struct RegisteredVm {
    shm_path: PathBuf,
    shm_size_mib: u64,
    vsock_cid: Option<u32>,
    gpu_index: u32,
    worker: VmWorkerHandle,
}

impl RegisteredVm {
    fn shutdown(mut self) {
        match &mut self.worker {
            VmWorkerHandle::InProcess { stop, thread } => {
                stop.store(true, Ordering::Release);
                if let Some(h) = thread.take() {
                    let _ = h.join();
                }
            }
            VmWorkerHandle::SandboxedProcess { child } => {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    fn mode_str(&self) -> &'static str {
        match self.worker {
            VmWorkerHandle::InProcess { .. } => "in-process",
            VmWorkerHandle::SandboxedProcess { .. } => "process-per-vm",
        }
    }

    fn pid(&self) -> Option<u32> {
        match &self.worker {
            VmWorkerHandle::InProcess { .. } => Some(std::process::id()),
            VmWorkerHandle::SandboxedProcess { child } => Some(child.id()),
        }
    }
}

/// Manages active VM workers (both in-process threads and `--sandbox-mode=process-per-vm` children).
#[derive(Default)]
pub struct VmRegistry {
    vms: Mutex<HashMap<String, RegisteredVm>>,
}

impl VmRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_count(&self) -> usize {
        self.reap_exited_children();
        self.vms.lock().len()
    }

    fn reap_exited_children(&self) {
        let mut g = self.vms.lock();
        g.retain(|vm_id, entry| match &mut entry.worker {
            VmWorkerHandle::InProcess { .. } => true,
            VmWorkerHandle::SandboxedProcess { child } => match child.try_wait() {
                Ok(Some(status)) => {
                    log::warn!("sandbox worker for VM '{vm_id}' exited: {status}");
                    false
                }
                Ok(None) => true,
                Err(_) => false,
            },
        });
    }

    pub fn register_vm(
        &self,
        vm_id: String,
        req: RegisterVmRequest,
        services: &Arc<HostServices>,
    ) -> Result<(), (u16, String)> {
        if !is_valid_vm_id(&vm_id) {
            return Err((400, "invalid vm_id".into()));
        }
        if req.shm_path.trim().is_empty() {
            return Err((400, "shm_path must not be empty".into()));
        }
        let resolved_gpu_index = services
            .vk_instance
            .resolve_gpu_index(
                req.pci_bus.as_deref(),
                req.gpu_index,
                services.cfg.gpu_index,
            )
            .map_err(|e| (400, e))?;

        // Idempotent re-registration: capture any existing `vsock_cid` before stopping the
        // previous worker so callers that omit `vsock_cid` on re-register don't silently break
        // `AF_VSOCK` overflow authentication for this VM.
        let prev_vsock_cid = self.vms.lock().get(&vm_id).and_then(|e| e.vsock_cid);
        self.unregister_vm(&vm_id, services);
        let effective_vsock_cid = req.vsock_cid.or(prev_vsock_cid);

        let shm_path = PathBuf::from(&req.shm_path);
        let shm_size_mib = req
            .shm_size_mib
            .or_else(|| {
                std::fs::metadata(&shm_path)
                    .ok()
                    .filter(|m| m.len() >= 64 * 1024 * 1024)
                    .map(|m| m.len() / (1024 * 1024))
            })
            .unwrap_or(services.cfg.shm_size_bytes / (1024 * 1024))
            .clamp(64, 4096);
        let shm_size_bytes = shm_size_mib * 1024 * 1024;
        let queues = req.queues.unwrap_or(services.cfg.shm_queues).clamp(1, 32);
        let soft_bytes = req
            .vram_soft_mb
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or(services.cfg.vram_soft_limit_bytes);
        let hard_bytes = req
            .vram_hard_mb
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or(services.cfg.vram_hard_limit_bytes);

        services
            .vram_ledger
            .register_vm(vm_id.clone(), soft_bytes, hard_bytes);
        services
            .vm_gpu_map
            .lock()
            .insert(vm_id.clone(), resolved_gpu_index);
        if let Some(cid) = effective_vsock_cid {
            services.vsock_cid_map.lock().insert(cid, vm_id.clone());
        }

        let worker = match services.cfg.sandbox_mode {
            SandboxMode::InProcess => {
                let shm_host = create_shm_host_session(&shm_path, shm_size_bytes, queues)
                    .map_err(|e| (500, e))?;
                let stop = Arc::new(AtomicBool::new(false));
                let stop_bg = Arc::clone(&stop);
                let svc_bg = Arc::clone(services);
                let id_bg = vm_id.clone();
                let thread = thread::Builder::new()
                    .name(format!("helios-vm-{vm_id}"))
                    .spawn(move || {
                        if let Err(e) = run_shm_session(shm_host, id_bg.clone(), svc_bg, stop_bg) {
                            log::warn!("VM '{id_bg}' SHM session ended with error: {e}");
                        }
                    })
                    .map_err(|e| (500, format!("failed to spawn VM worker thread: {e}")))?;
                VmWorkerHandle::InProcess {
                    stop,
                    thread: Some(thread),
                }
            }
            SandboxMode::ProcessPerVm => {
                let exe = std::env::current_exe()
                    .map_err(|e| (500, format!("resolve helios-host executable failed: {e}")))?;
                let mut cmd = Command::new(exe);
                cmd.arg("--worker-vm")
                    .arg(&vm_id)
                    .arg("--shm-path")
                    .arg(&shm_path)
                    .arg("--shm-size-mib")
                    .arg(shm_size_mib.to_string())
                    .arg("--queues")
                    .arg(queues.to_string())
                    .arg("--sandbox-mode")
                    .arg("process-per-vm")
                    .arg("--gpu-index")
                    .arg(resolved_gpu_index.to_string())
                    .arg("--vram-soft-mib")
                    .arg((soft_bytes / (1024 * 1024)).to_string())
                    .arg("--vram-hard-mib")
                    .arg((hard_bytes / (1024 * 1024)).to_string())
                    .arg("--tcp-bind")
                    .arg("none")
                    .arg("--vsock-port")
                    .arg("none")
                    .arg("--control-bind")
                    .arg("none")
                    .stdin(Stdio::null());
                if services.cfg.multi_tenant {
                    cmd.arg("--multi-tenant");
                }
                if let Some(ref psock) = services.cfg.present_sock_path {
                    cmd.arg("--present-sock").arg(psock);
                } else {
                    cmd.arg("--present-sock").arg("none");
                }
                if let Some(ref cdir) = services.cfg.cache_root {
                    cmd.arg("--cache-dir").arg(cdir);
                }
                let mut child = cmd
                    .spawn()
                    .map_err(|e| (500, format!("failed to spawn sandbox worker process: {e}")))?;

                // Wait briefly for the sandbox worker to create and initialize `shm_path`.
                let deadline = Instant::now() + Duration::from_secs(3);
                while !shm_path.exists() && Instant::now() < deadline {
                    if let Ok(Some(status)) = child.try_wait() {
                        return Err((
                            500,
                            format!("sandbox worker for VM '{vm_id}' exited early: {status}"),
                        ));
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                VmWorkerHandle::SandboxedProcess { child }
            }
        };

        self.vms.lock().insert(
            vm_id,
            RegisteredVm {
                shm_path,
                shm_size_mib,
                vsock_cid: effective_vsock_cid,
                gpu_index: resolved_gpu_index,
                worker,
            },
        );
        Ok(())
    }

    pub fn unregister_vm(&self, vm_id: &str, services: &Arc<HostServices>) -> bool {
        let removed = self.vms.lock().remove(vm_id);
        let existed = removed.is_some();
        if let Some(entry) = removed {
            if let Some(cid) = entry.vsock_cid {
                services.vsock_cid_map.lock().remove(&cid);
            }
            entry.shutdown();
        }
        services.vm_gpu_map.lock().remove(vm_id);
        services.vram_ledger.unregister_vm(vm_id);
        services.scheduler.unregister_vm(vm_id);
        existed
    }

    pub fn list_vms(&self, services: &HostServices) -> Vec<VmInfoResponse> {
        self.reap_exited_children();
        let g = self.vms.lock();
        g.iter()
            .map(|(id, entry)| {
                let snap = services.vram_ledger.snapshot(id);
                VmInfoResponse {
                    vm_id: id.clone(),
                    shm_path: entry.shm_path.display().to_string(),
                    shm_size_mib: entry.shm_size_mib,
                    vsock_cid: entry.vsock_cid,
                    gpu_index: entry.gpu_index,
                    mode: entry.mode_str(),
                    pid: entry.pid(),
                    vram_used_bytes: snap.map_or(0, |s| s.used_bytes),
                    vram_soft_limit_bytes: snap.map_or(0, |s| s.soft_limit_bytes),
                    vram_hard_limit_bytes: snap.map_or(0, |s| s.hard_limit_bytes),
                    pressure_level: snap.map_or(0, |s| s.pressure_level as u32),
                }
            })
            .collect()
    }

    pub fn shutdown_all(&self, services: &Arc<HostServices>) {
        let entries: Vec<(String, RegisteredVm)> = self.vms.lock().drain().collect();
        for (vm_id, entry) in entries {
            if let Some(cid) = entry.vsock_cid {
                services.vsock_cid_map.lock().remove(&cid);
            }
            entry.shutdown();
            services.vm_gpu_map.lock().remove(&vm_id);
            services.vram_ledger.unregister_vm(&vm_id);
            services.scheduler.unregister_vm(&vm_id);
        }
    }
}

fn is_valid_vm_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}

/// Spawns the lightweight HTTP/1.1 JSON Control API server (default `127.0.0.1:9454`).
/// Returns the bound `SocketAddr` (supporting `127.0.0.1:0` in tests) and background thread handle.
pub fn spawn_control_api_server(
    bind_addr: &str,
    services: Arc<HostServices>,
    registry: Arc<VmRegistry>,
    stop: Arc<AtomicBool>,
) -> Result<(SocketAddr, JoinHandle<()>), String> {
    let addr: SocketAddr = bind_addr
        .parse()
        .map_err(|e| format!("invalid control API bind address '{bind_addr}': {e}"))?;
    let listener =
        TcpListener::bind(addr).map_err(|e| format!("control API bind {addr} failed: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("control API local_addr failed: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("control API set_nonblocking failed: {e}"))?;

    log::info!("helios-host HTTP Control API active on http://{local_addr}");

    let handle = thread::Builder::new()
        .name("helios-control-api".to_owned())
        .spawn(move || {
            while !stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let svc = Arc::clone(&services);
                        let reg = Arc::clone(&registry);
                        thread::spawn(move || handle_http_conn(stream, svc, reg));
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {
                        continue;
                    }
                    Err(e) => {
                        log::warn!("control API accept error (backing off): {e}");
                        thread::sleep(Duration::from_millis(50));
                    }
                }
            }
            registry.shutdown_all(&services);
        })
        .map_err(|e| format!("failed to spawn control API thread: {e}"))?;

    Ok((local_addr, handle))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn handle_http_conn(mut stream: TcpStream, services: Arc<HostServices>, registry: Arc<VmRegistry>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    let Some((method, path, secret_hdr, body)) = read_http_request(&mut stream) else {
        write_json(
            &mut stream,
            400,
            &serde_json::json!({"error": "bad request"}),
        );
        return;
    };

    let path_clean = path.split('?').next().unwrap_or(&path);

    if method == "GET" && path_clean == "/v1/health" {
        let resp = HealthResponse {
            status: "ok",
            gpu_count: services.vk_instance.gpus().len(),
            active_vms: registry.active_count(),
            sandbox_mode: match services.cfg.sandbox_mode {
                SandboxMode::InProcess => "in-process",
                SandboxMode::ProcessPerVm => "process-per-vm",
            },
            cuda_available: CudaSessionDispatcher::is_driver_available(),
        };
        write_json(&mut stream, 200, &resp);
        return;
    }

    if method == "GET" && path_clean == "/v1/gpus" {
        let gpus: Vec<GpuInfoResponse> = services
            .vk_instance
            .gpus()
            .iter()
            .map(|g| GpuInfoResponse {
                gpu_index: g.gpu_index,
                pci_bus: g.pci_bus_info.map(crate::capabilities::format_pci_bus),
                device_name: g.device_name.clone(),
                vendor: format!("{:?}", g.vendor),
                vendor_id: g.vendor_id,
                device_id: g.device_id,
                api_version: g.api_version,
                vram_bytes: g.device_local_vram_bytes,
                supports_external_memory_host: g.supports_external_memory_host,
                supports_robustness2: g.supports_robustness2,
                supports_device_fault: g.supports_device_fault,
                bda_allowed: g.bda_allowed(services.cfg.sandbox_mode, services.cfg.multi_tenant),
            })
            .collect();
        write_json(&mut stream, 200, &gpus);
        return;
    }

    if method == "GET" && path_clean == "/v1/vms" {
        let vms = registry.list_vms(&services);
        write_json(&mut stream, 200, &vms);
        return;
    }

    if method == "GET" {
        if let Some(vm_id) = path_clean
            .strip_prefix("/v1/vms/")
            .and_then(|rest| rest.strip_suffix("/shm-diag"))
        {
            let diag_opt = services.shm_diags.read().get(vm_id).cloned();
            match diag_opt {
                Some(diag) => {
                    let snap = diag.snapshot();
                    write_json(&mut stream, 200, &snap);
                }
                None => {
                    write_json(
                        &mut stream,
                        404,
                        &serde_json::json!({
                            "error": "no active SHM session for vm_id",
                            "vm_id": vm_id
                        }),
                    );
                }
            }
            return;
        }
    }

    // Mutating endpoints require `X-Helios-Secret` whenever `auth_secret` is configured (BUG #2).
    if let Some(ref expected_secret) = services.cfg.auth_secret {
        let authorized = secret_hdr
            .as_deref()
            .is_some_and(|hdr| constant_time_eq(hdr.as_bytes(), expected_secret));
        if !authorized {
            write_json(
                &mut stream,
                401,
                &serde_json::json!({"error": "missing or invalid X-Helios-Secret"}),
            );
            return;
        }
    }

    // Match `/v1/vms/<vmId>/register`, `/v1/vms/<vmId>/vram-policy`, and `/v1/vms/<vmId>`.
    if let Some(rest) = path_clean.strip_prefix("/v1/vms/") {
        if let Some(vm_id) = rest.strip_suffix("/register") {
            if method == "POST" {
                let req: RegisterVmRequest = match serde_json::from_slice(&body) {
                    Ok(r) => r,
                    Err(e) => {
                        write_json(
                            &mut stream,
                            400,
                            &serde_json::json!({"error": format!("invalid JSON: {e}")}),
                        );
                        return;
                    }
                };
                let shm_path_echo = req.shm_path.clone();
                match registry.register_vm(vm_id.to_owned(), req, &services) {
                    Ok(()) => {
                        write_json(
                            &mut stream,
                            200,
                            &serde_json::json!({
                                "status": "registered",
                                "vm_id": vm_id,
                                "shm_path": shm_path_echo,
                                "gpu_index": services.vm_gpu_index(vm_id),
                                "sandbox_mode": match services.cfg.sandbox_mode {
                                    SandboxMode::InProcess => "in-process",
                                    SandboxMode::ProcessPerVm => "process-per-vm",
                                }
                            }),
                        );
                    }
                    Err((status, msg)) => {
                        write_json(&mut stream, status, &serde_json::json!({"error": msg}));
                    }
                }
                return;
            }
        } else if let Some(vm_id) = rest.strip_suffix("/vram-policy") {
            if method == "POST" {
                let req: VramPolicyRequest = match serde_json::from_slice(&body) {
                    Ok(r) => r,
                    Err(e) => {
                        write_json(
                            &mut stream,
                            400,
                            &serde_json::json!({"error": format!("invalid JSON: {e}")}),
                        );
                        return;
                    }
                };
                match services.vram_ledger.update_vm_policy(
                    vm_id,
                    req.vram_soft_mb.saturating_mul(1024 * 1024),
                    req.vram_hard_mb.saturating_mul(1024 * 1024),
                    None,
                ) {
                    Ok(snap) => {
                        write_json(
                            &mut stream,
                            200,
                            &serde_json::json!({
                                "status": "updated",
                                "vm_id": vm_id,
                                "vram_used_bytes": snap.used_bytes,
                                "vram_soft_limit_bytes": snap.soft_limit_bytes,
                                "vram_hard_limit_bytes": snap.hard_limit_bytes,
                                "pressure_level": snap.pressure_level as u32,
                            }),
                        );
                    }
                    Err(e) => {
                        write_json(
                            &mut stream,
                            404,
                            &serde_json::json!({"error": e.to_string()}),
                        );
                    }
                }
                return;
            }
        } else if !rest.contains('/') && method == "DELETE" {
            let existed = registry.unregister_vm(rest, &services);
            write_json(
                &mut stream,
                200,
                &serde_json::json!({
                    "status": if existed { "deleted" } else { "not_found" },
                    "vm_id": rest
                }),
            );
            return;
        }
    }

    write_json(&mut stream, 404, &serde_json::json!({"error": "not found"}));
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, Option<String>, Vec<u8>)> {
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 1024];
    let header_end;
    loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > MAX_HTTP_REQ_BYTES {
            return None;
        }
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }

    let head_str = std::str::from_utf8(&buf[..header_end]).ok()?;
    let mut lines = head_str.lines();
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_owned();
    let path = parts.next()?.to_owned();

    let mut content_len = 0usize;
    let mut secret_hdr: Option<String> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().ok()?;
            } else if key.eq_ignore_ascii_case("x-helios-secret") {
                secret_hdr = Some(v.trim().to_owned());
            }
        }
    }
    if content_len > MAX_HTTP_REQ_BYTES {
        return None;
    }

    let mut body = buf[header_end..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
        if body.len() > MAX_HTTP_REQ_BYTES {
            return None;
        }
    }
    body.truncate(content_len);
    Some((method, path, secret_hdr, body))
}

fn write_json<T: Serialize>(stream: &mut TcpStream, status: u16, value: &T) {
    let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "Error",
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(&body);
    let _ = stream.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_vm_request_backward_compat_and_gpu_fields_deserialize() {
        // Legacy callers omitting gpu_index / pci_bus continue to deserialize cleanly.
        let legacy: RegisterVmRequest =
            serde_json::from_str(r#"{"shm_path":"/dev/shm/helios/vm1.shm"}"#).unwrap();
        assert_eq!(legacy.shm_path, "/dev/shm/helios/vm1.shm");
        assert_eq!(legacy.gpu_index, None);
        assert_eq!(legacy.pci_bus, None);

        // Multi-GPU callers specifying gpu_index and/or pci_bus deserialize both fields.
        let multi: RegisterVmRequest = serde_json::from_str(
            r#"{"shm_path":"/dev/shm/helios/vm2.shm","gpu_index":1,"pci_bus":"0000:41:00.0"}"#,
        )
        .unwrap();
        assert_eq!(multi.gpu_index, Some(1));
        assert_eq!(multi.pci_bus.as_deref(), Some("0000:41:00.0"));
    }

    #[test]
    fn http_request_parser_and_json_writer_handle_headers_bodies_and_oversized_caps() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // 1. Valid POST with X-Helios-Secret and JSON body + write_json response
        let client = thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let body = r#"{"vram_soft_mb":2048,"vram_hard_mb":4096}"#;
            let req = format!(
                "POST /vms/vm-1/vram-policy HTTP/1.1\r\nHost: localhost\r\nX-Helios-Secret: top-secret\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            s.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            resp
        });
        let (mut srv, _) = listener.accept().unwrap();
        let (method, path, secret, body) = read_http_request(&mut srv).unwrap();
        assert_eq!(method, "POST");
        assert_eq!(path, "/vms/vm-1/vram-policy");
        assert_eq!(secret.as_deref(), Some("top-secret"));
        let parsed: VramPolicyRequest = serde_json::from_slice(&body).unwrap();
        assert_eq!((parsed.vram_soft_mb, parsed.vram_hard_mb), (2048, 4096));
        write_json(&mut srv, 200, &serde_json::json!({"ok": true}));
        drop(srv);
        let resp = client.join().unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp.contains(r#"{"ok":true}"#));

        // 2. Oversized Content-Length rejected cleanly
        let client_big = thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let _ = s.write_all(
                b"POST /vms/vm-1 HTTP/1.1\r\nContent-Length: 999999\r\n\r\n",
            );
        });
        let (mut srv2, _) = listener.accept().unwrap();
        assert!(read_http_request(&mut srv2).is_none());
        client_big.join().unwrap();

        assert_eq!(VmRegistry::new().active_count(), 0);
    }
}
