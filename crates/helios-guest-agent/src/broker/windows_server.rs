//! Windows Named Pipe broker server (`\\.\pipe\helios-shm-broker`).

use super::{
    compute_super_slab_geometry, reclaim_queues_for_epoch, BrokerLeaseReply, BROKER_LEASE_MAGIC,
    BROKER_STATUS_GRANTED,
};
use helios_shm::layout::{
    FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS, FEAT_VRAM_PRESSURE,
};
use helios_shm::region::{ShmGuestSession, ShmOwnerLock, ShmRegion};
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
const PIPE_READMODE_BYTE: u32 = 0x0000_0000;
const PIPE_WAIT: u32 = 0x0000_0000;
const PIPE_UNLIMITED_INSTANCES: u32 = 255;
const INVALID_HANDLE_VALUE: isize = -1;
const ERROR_PIPE_CONNECTED: u32 = 535;
const SDDL_REVISION_1: u32 = 1;
const SERVICE_WIN32_OWN_PROCESS: u32 = 0x0000_0010;
const SERVICE_START_PENDING: u32 = 0x0000_0002;
const SERVICE_STOP_PENDING: u32 = 0x0000_0003;
const SERVICE_RUNNING: u32 = 0x0000_0004;
const SERVICE_STOPPED: u32 = 0x0000_0001;
const SERVICE_ACCEPT_STOP: u32 = 0x0000_0001;
const SERVICE_ACCEPT_SHUTDOWN: u32 = 0x0000_0004;
const SERVICE_CONTROL_STOP: u32 = 0x0000_0001;
const SERVICE_CONTROL_SHUTDOWN: u32 = 0x0000_0005;
const ERROR_FAILED_SERVICE_CONTROLLER_CONNECT: u32 = 1063;

#[repr(C)]
struct SecurityAttributes {
    n_length: u32,
    lp_security_descriptor: *mut c_void,
    b_inherit_handle: i32,
}

#[repr(C)]
struct ServiceStatus {
    dw_service_type: u32,
    dw_current_state: u32,
    dw_controls_accepted: u32,
    dw_win32_exit_code: u32,
    dw_service_specific_exit_code: u32,
    dw_check_point: u32,
    dw_wait_hint: u32,
}

#[repr(C)]
struct ServiceTableEntryW {
    lp_service_name: *const u16,
    lp_service_proc: Option<unsafe extern "system" fn(u32, *mut *mut u16)>,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateNamedPipeW(
        lp_name: *const u16,
        dw_open_mode: u32,
        dw_pipe_mode: u32,
        n_max_instances: u32,
        n_out_buffer_size: u32,
        n_in_buffer_size: u32,
        n_default_time_out: u32,
        lp_security_attributes: *const SecurityAttributes,
    ) -> isize;
    fn ConnectNamedPipe(h_named_pipe: isize, lp_overlapped: *mut c_void) -> i32;
    fn DisconnectNamedPipe(h_named_pipe: isize) -> i32;
    fn WriteFile(
        h_file: isize,
        lp_buffer: *const u8,
        n_number_of_bytes_to_write: u32,
        lp_number_of_bytes_written: *mut u32,
        lp_overlapped: *mut c_void,
    ) -> i32;
    fn ReadFile(
        h_file: isize,
        lp_buffer: *mut u8,
        n_number_of_bytes_to_read: u32,
        lp_number_of_bytes_read: *mut u32,
        lp_overlapped: *mut c_void,
    ) -> i32;
    fn FlushFileBuffers(h_file: isize) -> i32;
    fn CloseHandle(h_object: isize) -> i32;
    fn GetLastError() -> u32;
    fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
        string_sd: *const u16,
        string_sd_revision: u32,
        security_descriptor: *mut *mut c_void,
        security_descriptor_size: *mut u32,
    ) -> i32;
    fn StartServiceCtrlDispatcherW(lp_service_start_table: *const ServiceTableEntryW) -> i32;
    fn RegisterServiceCtrlHandlerW(
        lp_service_name: *const u16,
        lp_handler_proc: unsafe extern "system" fn(u32),
    ) -> isize;
    fn SetServiceStatus(h_service_status: isize, lp_service_status: *const ServiceStatus) -> i32;
}

struct PipeSd(*mut c_void);
impl Drop for PipeSd {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Allocated by `ConvertStringSecurityDescriptorToSecurityDescriptorW`.
            unsafe {
                let _ = LocalFree(self.0);
            }
        }
    }
}

fn build_pipe_security_descriptor() -> Option<PipeSd> {
    // Allow Authenticated Users (AU) read/write so non-elevated apps (Steam, Blender, games)
    // can lease SHM queues when HeliosGuestAgent runs as LocalSystem.
    let sddl: Vec<u16> = "D:(A;;GRGW;;;AU)(A;;GA;;;SY)(A;;GA;;;BA)"
        .encode_utf16()
        .chain(core::iter::once(0))
        .collect();
    let mut sd: *mut c_void = core::ptr::null_mut();
    // SAFETY: Standard Win32 SDDL conversion.
    let ok = unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl.as_ptr(),
            SDDL_REVISION_1,
            &mut sd,
            core::ptr::null_mut(),
        )
    };
    if ok != 0 && !sd.is_null() {
        Some(PipeSd(sd))
    } else {
        None
    }
}

static SERVICE_PIPE_NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static SERVICE_STATUS_HANDLE: std::sync::atomic::AtomicIsize =
    std::sync::atomic::AtomicIsize::new(0);
static SERVICE_STOP_REQUESTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn report_service_status(state: u32, exit_code: u32) {
    let h = SERVICE_STATUS_HANDLE.load(Ordering::Acquire);
    if h == 0 {
        return;
    }
    let accepted = if state == SERVICE_RUNNING {
        SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_SHUTDOWN
    } else {
        0
    };
    let st = ServiceStatus {
        dw_service_type: SERVICE_WIN32_OWN_PROCESS,
        dw_current_state: state,
        dw_controls_accepted: accepted,
        dw_win32_exit_code: exit_code,
        dw_service_specific_exit_code: 0,
        dw_check_point: 0,
        dw_wait_hint: if state == SERVICE_START_PENDING {
            3000
        } else {
            0
        },
    };
    // SAFETY: `h` came from `RegisterServiceCtrlHandlerW`.
    unsafe {
        let _ = SetServiceStatus(h, &st);
    }
}

unsafe extern "system" fn service_ctrl_handler(ctrl: u32) {
    if ctrl == SERVICE_CONTROL_STOP || ctrl == SERVICE_CONTROL_SHUTDOWN {
        SERVICE_STOP_REQUESTED.store(true, Ordering::Release);
        report_service_status(SERVICE_STOP_PENDING, 0);
        // Unblock `ConnectNamedPipe` by opening a dummy client connection if needed.
        if let Some(pipe_name) = SERVICE_PIPE_NAME.get() {
            let _ = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(pipe_name);
        }
    }
}

unsafe extern "system" fn service_main(_argc: u32, _argv: *mut *mut u16) {
    let svc_name: Vec<u16> = "HeliosGuestAgent"
        .encode_utf16()
        .chain(core::iter::once(0))
        .collect();
    // SAFETY: Standard Win32 SCM callback registration.
    let handle = unsafe { RegisterServiceCtrlHandlerW(svc_name.as_ptr(), service_ctrl_handler) };
    if handle == 0 {
        return;
    }
    SERVICE_STATUS_HANDLE.store(handle, Ordering::Release);
    report_service_status(SERVICE_START_PENDING, 0);

    let pipe = SERVICE_PIPE_NAME
        .get()
        .map(String::as_str)
        .unwrap_or(r"\\.\pipe\helios-shm-broker");
    report_service_status(SERVICE_RUNNING, 0);
    let exit_code = match run(pipe) {
        Ok(()) => 0,
        Err(e) => {
            log::error!("HeliosGuestAgent service error: {e}");
            1
        }
    };
    report_service_status(SERVICE_STOPPED, exit_code);
}

/// Starts as a Windows Service when launched by SCM, or falls back transparently to
/// foreground console mode when invoked manually from a terminal/debugger.
pub fn run_service_or_console(pipe_name: &str) -> Result<(), String> {
    let _ = SERVICE_PIPE_NAME.set(pipe_name.to_owned());
    let svc_name: Vec<u16> = "HeliosGuestAgent"
        .encode_utf16()
        .chain(core::iter::once(0))
        .collect();
    let table = [
        ServiceTableEntryW {
            lp_service_name: svc_name.as_ptr(),
            lp_service_proc: Some(service_main),
        },
        ServiceTableEntryW {
            lp_service_name: core::ptr::null(),
            lp_service_proc: None,
        },
    ];
    // SAFETY: Standard Win32 SCM dispatcher entry point.
    let ok = unsafe { StartServiceCtrlDispatcherW(table.as_ptr()) };
    if ok != 0 {
        return Ok(());
    }
    // SAFETY: `GetLastError` immediately follows failed `StartServiceCtrlDispatcherW`.
    let err = unsafe { GetLastError() };
    if err == ERROR_FAILED_SERVICE_CONTROLLER_CONNECT {
        run(pipe_name)
    } else {
        Err(format!(
            "StartServiceCtrlDispatcherW failed with error {err}"
        ))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WinLeasePhase {
    Idle,
    Active,
    Reclaiming,
}

struct WinExclusiveState {
    phase: WinLeasePhase,
    total_queues: u32,
    total_slabs: u32,
    shm_len: u64,
    current_epoch: u64,
}

/// Probes `ivshmem.sys`, completes/refreshes the SHM superblock handshake if needed, and
/// immediately releases the BAR2 mapping (`Drop` -> `IOCTL_IVSHMEM_RELEASE_MMAP`).
///
/// Red Hat's `ivshmem.sys` driver only allows ONE active `IOCTL_IVSHMEM_REQUEST_MMAP`
/// mapping across the entire Windows guest (`STATUS_DEVICE_ALREADY_ATTACHED`), so the
/// broker must NEVER hold BAR2 mapped while a client process is running.
fn probe_ivshmem_geometry() -> Result<(u32, u32, u64, u64), String> {
    let region = ShmRegion::open_ivshmem().map_err(|e| e.to_string())?;
    let req_feats = FEAT_COHERENT_SHM
        | FEAT_BULK_ARENA
        | FEAT_MULTI_QUEUE
        | FEAT_TIMELINE_SLOTS
        | FEAT_VRAM_PRESSURE;
    let session = ShmGuestSession::attach_existing(region.clone())
        .or_else(|_| ShmGuestSession::attach(region.clone(), req_feats, 12, Duration::from_secs(3)))
        .map_err(|e| format!("ivshmem attach failed: {e}"))?;
    let total_queues = session.geometry().queue_count;
    let (_slab_sz, total_slabs) =
        compute_super_slab_geometry(session.geometry().coherent_heap_size);
    let shm_len = region.len() as u64;
    let epoch = session.attached_session_epoch();
    drop(session);
    drop(region);
    Ok((total_queues, total_slabs, shm_len, epoch))
}

pub fn run(pipe_name: &str) -> Result<(), String> {
    let _owner_lock = ShmOwnerLock::try_acquire_global("Global\\HeliosShmOwner")
        .map_err(|e| format!("CreateMutexW failed: {e}"))?
        .ok_or_else(|| "another Helios Windows broker already owns SHM".to_owned())?;

    // Initial probe (immediately drops BAR2 mapping so clients can map ivshmem.sys).
    let init_state = match probe_ivshmem_geometry() {
        Ok((q, s, len, ep)) => {
            log::info!(
                    "helios-guest-agent probed ivshmem.sys successfully (queues={q}, slabs={s}, shm={} MiB, epoch={ep:#x})",
                    len / (1024 * 1024)
                );
            WinExclusiveState {
                phase: WinLeasePhase::Idle,
                total_queues: q,
                total_slabs: s,
                shm_len: len,
                current_epoch: ep,
            }
        }
        Err(e) => {
            log::warn!(
                "ivshmem.sys not ready at startup ({e}); will retry lazily on client connect"
            );
            WinExclusiveState {
                phase: WinLeasePhase::Idle,
                total_queues: 0,
                total_slabs: 0,
                shm_len: 0,
                current_epoch: 0,
            }
        }
    };

    let state = Arc::new((Mutex::new(init_state), Condvar::new()));
    let wide_name: Vec<u16> = pipe_name
        .encode_utf16()
        .chain(core::iter::once(0))
        .collect();
    let pipe_sd = build_pipe_security_descriptor();
    let pipe_sa = pipe_sd.as_ref().map(|sd| SecurityAttributes {
        n_length: core::mem::size_of::<SecurityAttributes>() as u32,
        lp_security_descriptor: sd.0,
        b_inherit_handle: 0,
    });
    log::info!(
            "helios-guest-agent Windows Named Pipe broker listening on {pipe_name} (single-owner ivshmem.sys mode)"
        );

    while !SERVICE_STOP_REQUESTED.load(Ordering::Acquire) {
        // SAFETY: Standard Win32 Named Pipe server loop.
        let pipe = unsafe {
            CreateNamedPipeW(
                wide_name.as_ptr(),
                PIPE_ACCESS_DUPLEX,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                PIPE_UNLIMITED_INSTANCES,
                256,
                256,
                0,
                pipe_sa
                    .as_ref()
                    .map_or(core::ptr::null(), |sa| sa as *const SecurityAttributes),
            )
        };
        if pipe == INVALID_HANDLE_VALUE {
            return Err(format!(
                "CreateNamedPipeW failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        // SAFETY: `pipe` is a valid named pipe handle.
        let connected = unsafe {
            let ok = ConnectNamedPipe(pipe, core::ptr::null_mut());
            ok != 0 || GetLastError() == ERROR_PIPE_CONNECTED
        };
        if !connected || SERVICE_STOP_REQUESTED.load(Ordering::Acquire) {
            unsafe {
                let _ = CloseHandle(pipe);
            }
            if SERVICE_STOP_REQUESTED.load(Ordering::Acquire) {
                break;
            }
            continue;
        }

        let state_clone = state.clone();
        thread::spawn(move || {
            // Acquire exclusive BAR2 lease if idle; if a previous short-lived probe
            // instance just disconnected and is finishing queue reclaim, wait briefly
            // (up to 1s) so the app's real rendering `VkInstance` receives SHM instead
            // of needlessly overflowing to `viosock`.
            let (granted, reply, my_epoch) = {
                let (lock, cvar) = &*state_clone;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                let wait_deadline = Instant::now() + Duration::from_secs(1);
                while st.phase == WinLeasePhase::Reclaiming {
                    let rem = wait_deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    let (guard, _) = cvar
                        .wait_timeout(st, rem)
                        .unwrap_or_else(|e| e.into_inner());
                    st = guard;
                }
                if st.phase != WinLeasePhase::Idle {
                    (
                        false,
                        BrokerLeaseReply::overflow(st.shm_len),
                        st.current_epoch,
                    )
                } else {
                    match probe_ivshmem_geometry() {
                        Ok((q, s, len, ep)) if q > 0 => {
                            if st.current_epoch != 0 && ep != st.current_epoch {
                                log::warn!(
                                        "helios-guest-agent Windows broker detected host restart (epoch {ep:#x}); refreshed SHM (queues={q}, slabs={s})"
                                    );
                            }
                            st.total_queues = q;
                            st.total_slabs = s;
                            st.shm_len = len;
                            st.current_epoch = ep;
                            st.phase = WinLeasePhase::Active;
                            (
                                true,
                                BrokerLeaseReply {
                                    magic: BROKER_LEASE_MAGIC,
                                    status: BROKER_STATUS_GRANTED,
                                    queue_start: 0,
                                    queue_count: q,
                                    slab_start: 0,
                                    slab_count: s,
                                    shm_len: len,
                                },
                                ep,
                            )
                        }
                        Ok(_) => (false, BrokerLeaseReply::overflow(0), 0),
                        Err(e) => {
                            log::warn!(
                                "ivshmem.sys probe failed ({e}); overflowing client to viosock"
                            );
                            (
                                false,
                                BrokerLeaseReply::overflow(st.shm_len),
                                st.current_epoch,
                            )
                        }
                    }
                }
            };

            let bytes = reply.to_le_bytes();
            let mut written = 0u32;
            // SAFETY: `pipe` is a connected Win32 Named Pipe handle owned by this thread.
            unsafe {
                let _ = WriteFile(
                    pipe,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                    &mut written,
                    core::ptr::null_mut(),
                );
                let _ = FlushFileBuffers(pipe);
                if granted {
                    let mut buf = [0u8; 16];
                    let mut read_n = 0u32;
                    while ReadFile(
                        pipe,
                        buf.as_mut_ptr(),
                        buf.len() as u32,
                        &mut read_n,
                        core::ptr::null_mut(),
                    ) != 0
                        && read_n > 0
                    {}
                }
                let _ = DisconnectNamedPipe(pipe);
                let _ = CloseHandle(pipe);
            }

            if granted {
                {
                    let (lock, _) = &*state_clone;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.phase = WinLeasePhase::Reclaiming;
                }
                // Wait briefly for the exiting client's `ivshmem.sys` handle to close,
                // reclaim its queues, and immediately drop the BAR2 mapping before
                // notifying any waiting client (e.g. Blender's 2nd `VkInstance`).
                for attempt in 0..10 {
                    match ShmRegion::open_ivshmem() {
                        Ok(reg) => {
                            reclaim_queues_for_epoch(
                                &reg,
                                reply.queue_start,
                                reply.queue_count,
                                Some(my_epoch),
                            );
                            drop(reg);
                            break;
                        }
                        Err(_) if attempt < 9 => {
                            thread::sleep(Duration::from_millis(15));
                        }
                        Err(e) => {
                            log::debug!("ivshmem.sys reclaim skipped after client disconnect: {e}");
                        }
                    }
                }
                let (lock, cvar) = &*state_clone;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.phase = WinLeasePhase::Idle;
                cvar.notify_all();
            }
        });
    }
    Ok(())
}
