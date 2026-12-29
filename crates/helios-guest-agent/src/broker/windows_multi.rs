//! Multi-process Windows Named Pipe broker server backed by native `helios_shm.sys` (`\\.\HeliosShm`).
//!
//! Mirrors Linux `unix_server.rs`: holds one persistent Write-Back/Write-Combined BAR2 mapping
//! (safe because `helios_shm.sys` allows unlimited concurrent handles across broker + all guest
//! processes), grants disjoint SPSC queues with zero upfront slab reservation (`slab_start =
//! BROKER_ONDEMAND_SLAB_MARKER, slab_count = 0`), serves dynamic 8/16/32 MiB `COHERENT_SHM` chunk
//! acquire/release RPCs over the persistent Named Pipe, handles `helios-host` restarts, and
//! reclaims orphaned queues/contexts on client exit or crash.

use super::steam_watch::spawn_windows_steam_watcher;
use super::windows_server::{
    close_pipe_handle, connect_broker_pipe, create_broker_pipe_instance, disconnect_and_close_pipe,
    query_pipe_client_process, read_pipe_exact, write_pipe_all, SecurityAttributes,
    SERVICE_STOP_REQUESTED,
};
use super::{
    compute_super_slab_geometry, handle_chunk_request, reclaim_queues_for_epoch, BrokerChunkReq,
    LeaseGuard, LeaseManager, BROKER_CHUNK_MAGIC, SUB_SLAB_CHUNK_SIZE,
};
use helios_shm::layout::{
    FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS, FEAT_VRAM_PRESSURE,
    HOST_STATE_ACTIVE, HOST_STATE_READY,
};
use helios_shm::region::{ShmGuestSession, ShmRegion, HELIOS_SHM_CACHE_WB, HELIOS_SHM_CACHE_WC};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

pub(super) enum MultiStartError {
    /// Failed to open `\\.\HeliosShm` at startup (caller may fall back to legacy `ivshmem.sys`).
    OpenFailed(String),
    /// Fatal Named Pipe server error after startup.
    Fatal(String),
}

fn cache_mode_label(cache_mode: u32) -> &'static str {
    match cache_mode {
        HELIOS_SHM_CACHE_WB => "WB/MmCached",
        HELIOS_SHM_CACHE_WC => "WC/MmWriteCombined",
        _ => "Unknown",
    }
}

fn attach_shm_session(region: &ShmRegion, timeout: Duration) -> Result<ShmGuestSession, String> {
    let req_feats = FEAT_COHERENT_SHM
        | FEAT_BULK_ARENA
        | FEAT_MULTI_QUEUE
        | FEAT_TIMELINE_SLOTS
        | FEAT_VRAM_PRESSURE;
    ShmGuestSession::attach_existing(region.clone())
        .or_else(|_| ShmGuestSession::attach(region.clone(), req_feats, 12, timeout))
        .map_err(|e| e.to_string())
}

/// Detects initial `helios-host` readiness or a host restart (`HOST_STATE_READY` or a changed
/// `session_epoch`), automatically completes the SHM handshake, re-reads superblock geometry,
/// and resets `LeaseManager` so new Windows clients attach cleanly without restarting the service.
fn maybe_reattach_on_host_restart(
    region: &ShmRegion,
    mgr: &Arc<Mutex<LeaseManager>>,
    current_epoch: &mut u64,
    broker_gen: &Arc<AtomicU64>,
    total_slabs_out: &mut u32,
) {
    let sb = region.superblock();
    let state = sb.host_state().load(Ordering::Acquire);
    let epoch = sb.session_epoch();
    let needs_reattach = state == HOST_STATE_READY
        || (state == HOST_STATE_ACTIVE && epoch != 0 && epoch != *current_epoch);
    if !needs_reattach {
        return;
    }
    let req_feats = FEAT_COHERENT_SHM
        | FEAT_BULK_ARENA
        | FEAT_MULTI_QUEUE
        | FEAT_TIMELINE_SLOTS
        | FEAT_VRAM_PRESSURE;
    let session = if state == HOST_STATE_READY {
        ShmGuestSession::attach(region.clone(), req_feats, 12, Duration::from_secs(5))
    } else {
        ShmGuestSession::attach_existing(region.clone())
    };
    match session {
        Ok(sess) => {
            let new_epoch = sess.attached_session_epoch();
            let new_queues = sess.geometry().queue_count;
            let (new_slab_sz, new_slabs) =
                compute_super_slab_geometry(sess.geometry().coherent_heap_size);
            let eff_slab_sz = new_slab_sz.max(SUB_SLAB_CHUNK_SIZE);
            let prev_epoch = *current_epoch;
            *current_epoch = new_epoch;
            *total_slabs_out = new_slabs;
            let new_gen = mgr
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reset_geometry(new_queues, new_slabs, eff_slab_sz);
            broker_gen.store(new_gen, Ordering::Release);
            let total_chunks =
                new_slabs * ((eff_slab_sz / SUB_SLAB_CHUNK_SIZE).clamp(1, 16) as u32);
            log::warn!(
                "helios-guest-agent Windows multi-process broker attached/refreshed SHM (epoch {prev_epoch:#x} -> {new_epoch:#x}, queues={new_queues}, super_slabs={new_slabs}, ondemand_8mib_chunks={total_chunks})"
            );
        }
        Err(e) => {
            log::warn!("helios-guest-agent Windows multi-process broker re-attach failed: {e}");
        }
    }
}

pub(super) fn run_multiprocess(
    pipe_name: &str,
    pipe_sa: Option<&SecurityAttributes>,
    bar2_size: u64,
    cache_mode: u32,
) -> Result<(), MultiStartError> {
    let region =
        ShmRegion::try_open_helios_shm().map_err(|e| MultiStartError::OpenFailed(e.to_string()))?;

    let (total_queues, mut total_slabs, eff_slab_sz, mut current_epoch) = match attach_shm_session(
        &region,
        Duration::from_secs(3),
    ) {
        Ok(sess) => {
            let q = sess.geometry().queue_count;
            let (slab_sz, slabs) = compute_super_slab_geometry(sess.geometry().coherent_heap_size);
            let ep = sess.attached_session_epoch();
            (q, slabs, slab_sz.max(SUB_SLAB_CHUNK_SIZE), ep)
        }
        Err(e) => {
            log::warn!(
                    "helios_shm.sys superblock not ready at startup ({e}); will attach lazily on client connect"
                );
            (0, 0, SUB_SLAB_CHUNK_SIZE, 0)
        }
    };

    let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
        total_queues,
        total_slabs,
        eff_slab_sz,
        region.len() as u64,
    )));
    let broker_gen = Arc::new(AtomicU64::new(1));
    let wide_name: Vec<u16> = pipe_name
        .encode_utf16()
        .chain(core::iter::once(0))
        .collect();
    let total_chunks = total_slabs * ((eff_slab_sz / SUB_SLAB_CHUNK_SIZE).clamp(1, 16) as u32);
    log::info!(
        "helios-guest-agent Windows Named Pipe broker listening on {pipe_name} (multi-process helios_shm.sys mode, cache={}, bar2={} MiB, queues={total_queues}, super_slabs={total_slabs}, ondemand_8mib_chunks={total_chunks}, epoch={current_epoch:#x})",
        cache_mode_label(cache_mode),
        bar2_size / (1024 * 1024),
    );
    spawn_windows_steam_watcher(&SERVICE_STOP_REQUESTED);

    while !SERVICE_STOP_REQUESTED.load(Ordering::Acquire) {
        let pipe = create_broker_pipe_instance(&wide_name, pipe_sa, 4096)
            .map_err(MultiStartError::Fatal)?;
        let connected = connect_broker_pipe(pipe);
        if !connected || SERVICE_STOP_REQUESTED.load(Ordering::Acquire) {
            close_pipe_handle(pipe);
            if SERVICE_STOP_REQUESTED.load(Ordering::Acquire) {
                break;
            }
            continue;
        }

        // Refresh superblock handshake/geometry if `helios-host` started lazily or restarted.
        maybe_reattach_on_host_restart(
            &region,
            &mgr,
            &mut current_epoch,
            &broker_gen,
            &mut total_slabs,
        );

        let mgr_clone = mgr.clone();
        let region_keepalive = region.clone();
        let my_epoch = current_epoch;
        let my_gen = broker_gen.load(Ordering::Acquire);
        let gen_clone = broker_gen.clone();
        let slabs_enabled = total_slabs > 0;

        thread::spawn(move || {
            let (client_pid, client_exe) = query_pipe_client_process(pipe);
            let Some((mut guard, reply)) =
                LeaseGuard::acquire_ondemand_for_generation(mgr_clone.clone(), my_gen)
            else {
                disconnect_and_close_pipe(pipe);
                return;
            };
            if mgr_clone
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .generation()
                != my_gen
            {
                disconnect_and_close_pipe(pipe);
                drop(guard);
                return;
            }
            if guard.is_some() {
                log::info!(
                    "helios-guest-agent: pid={} exe={} granted multi-process helios_shm.sys SHM lease: queue={} (on-demand 8 MiB chunks enabled={})",
                    client_pid.unwrap_or(0),
                    client_exe.as_deref().unwrap_or("<unknown>"),
                    reply.queue_start,
                    slabs_enabled,
                );
            } else {
                log::info!(
                    "helios-guest-agent: pid={} exe={} SHM queues saturated; directing client to AF_VSOCK overflow",
                    client_pid.unwrap_or(0),
                    client_exe.as_deref().unwrap_or("<unknown>"),
                );
            }

            if !write_pipe_all(pipe, &reply.to_le_bytes()) {
                disconnect_and_close_pipe(pipe);
                return;
            }

            if let Some(ref mut g) = guard {
                let lease_id = g.lease_id();
                let mut buf = [0u8; BrokerChunkReq::SIZE];
                let mut host_restarted = false;
                loop {
                    if gen_clone.load(Ordering::Acquire) != my_gen {
                        host_restarted = true;
                        break;
                    }
                    if !read_pipe_exact(pipe, &mut buf) {
                        break;
                    }
                    if gen_clone.load(Ordering::Acquire) != my_gen {
                        host_restarted = true;
                        break;
                    }
                    let req = BrokerChunkReq::from_le_bytes(&buf);
                    if req.magic != BROKER_CHUNK_MAGIC {
                        continue;
                    }
                    let resp = handle_chunk_request(&mgr_clone, lease_id, req);
                    if !write_pipe_all(pipe, &resp.to_le_bytes()) {
                        break;
                    }
                }
                disconnect_and_close_pipe(pipe);

                if !host_restarted && gen_clone.load(Ordering::Acquire) == my_gen {
                    let failed_queues = reclaim_queues_for_epoch(
                        &region_keepalive,
                        reply.queue_start,
                        reply.queue_count,
                        Some(my_epoch),
                    );
                    if !failed_queues.is_empty() {
                        g.quarantine_queue();
                        log::warn!(
                            "helios-guest-agent: pid={} exe={} quarantined SHM queue(s) {:?} after failed/timed-out reclaim",
                            client_pid.unwrap_or(0),
                            client_exe.as_deref().unwrap_or("<unknown>"),
                            failed_queues,
                        );
                    } else {
                        log::info!(
                            "helios-guest-agent: pid={} exe={} reclaimed SHM queue {} and dynamic chunks on disconnect",
                            client_pid.unwrap_or(0),
                            client_exe.as_deref().unwrap_or("<unknown>"),
                            reply.queue_start,
                        );
                    }
                }
            } else {
                disconnect_and_close_pipe(pipe);
            }
            drop(guard);
        });
    }
    Ok(())
}
