//! Guest SHM session handshake and per-queue SPSC ownership (`ShmGuestSession`).

use super::{GuestQueueChannel, ShmRegion};
use crate::arena::{BulkArenaConsumer, BulkArenaProducer};
use crate::doorbell::{DoorbellConfig, DoorbellKicker, DoorbellMode};
use crate::layout::{
    BulkArenaHeader, ComputedShmGeometry, QueuePairControl, QueueRingGeometry, ShmSuperblock,
    StatusBlockRef, SuperblockRef, BULK_ARENA_HEADER_SIZE, GUEST_OS_LINUX, GUEST_OS_UNKNOWN,
    GUEST_OS_WINDOWS, GUEST_STATE_ACTIVE, GUEST_STATE_NEGOTIATING, HELIOS_BULK_ARENA_MAGIC,
    HELIOS_PROTO_MAJOR, HELIOS_SHM_MAGIC, HOST_STATE_ACTIVE, HOST_STATE_FAULTED, HOST_STATE_READY,
    HOST_STATE_SHUTDOWN, MAX_INLINE_PACKET_CAP, MAX_QUEUES, MIN_RING_CAPACITY, PAGE_SIZE,
    QUEUE_PAIR_CONTROL_STRIDE,
};
use crate::ring::{RingConsumer, RingDirection, RingProducer};
use crate::ShmError;
use core::ptr::{addr_of, read_volatile};
use core::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// ShmGuestSession (Validates Superblock Geometry & Completes Handshake)
// ---------------------------------------------------------------------------

pub struct ShmGuestSession {
    region: ShmRegion,
    geometry: ComputedShmGeometry,
    active_features: u64,
    attached_session_epoch: u64,
    doorbell_cfg: DoorbellConfig,
    queues_taken: Vec<bool>,
}

impl ShmGuestSession {
    /// Attaches to an already-initialized host SHM region, validates every geometry offset against
    /// `region.len()`, and executes the Spec 02 §3.1 `Acquire`/`Release` feature handshake.
    ///
    /// If the host is already in `HOST_STATE_ACTIVE` (e.g., a second sequential guest process
    /// attaching after an earlier guest process exited on `ivshmem-plain`), re-attaches cleanly
    /// without resetting `guest_state` back to `GUEST_STATE_NEGOTIATING`.
    pub fn attach(
        region: ShmRegion,
        requested_features: u64,
        requested_queues: u32,
        timeout: Duration,
    ) -> Result<Self, ShmError> {
        let start = Instant::now();
        let sb = region.superblock();
        let initial_host_state = loop {
            let st = sb.host_state().load(Ordering::Acquire);
            if st == HOST_STATE_READY || st == HOST_STATE_ACTIVE {
                break st;
            }
            if st == HOST_STATE_FAULTED || st == HOST_STATE_SHUTDOWN {
                return Err(ShmError::InvalidState(st));
            }
            if start.elapsed() >= timeout {
                return Err(ShmError::Timeout);
            }
            crate::doorbell::sleep_high_res(Duration::from_micros(100));
        };

        let geom = Self::parse_and_validate_geometry(&region)?;
        let attached_session_epoch = sb.session_epoch();
        sb.guest_pid_hash()
            .store(std::process::id() as u64, Ordering::Relaxed);

        if initial_host_state == HOST_STATE_READY {
            let req_q = requested_queues.clamp(1, geom.queue_count);
            sb.guest_requested_queues().store(req_q, Ordering::Relaxed);
            sb.guest_features()
                .store(requested_features, Ordering::Relaxed);
            let os_kind = if cfg!(target_os = "linux") {
                GUEST_OS_LINUX
            } else if cfg!(target_os = "windows") {
                GUEST_OS_WINDOWS
            } else {
                GUEST_OS_UNKNOWN
            };
            sb.guest_os_kind().store(os_kind, Ordering::Relaxed);
            crate::wc_store_fence();
            sb.guest_state()
                .store(GUEST_STATE_NEGOTIATING, Ordering::Release);
            crate::wc_store_fence();

            loop {
                let st = sb.host_state().load(Ordering::Acquire);
                if st == HOST_STATE_ACTIVE {
                    break;
                }
                if st == HOST_STATE_FAULTED || st == HOST_STATE_SHUTDOWN {
                    return Err(ShmError::InvalidState(st));
                }
                if start.elapsed() >= timeout {
                    return Err(ShmError::Timeout);
                }
                crate::doorbell::sleep_high_res(Duration::from_micros(100));
            }
        }

        let active_features = sb.active_features().load(Ordering::Acquire);
        crate::wc_store_fence();
        sb.guest_state()
            .store(GUEST_STATE_ACTIVE, Ordering::Release);
        crate::wc_store_fence();

        let doorbell_cfg = DoorbellConfig::for_guest_session(
            DoorbellMode::from_raw(sb.host_doorbell_mode().load(Ordering::Acquire)),
            sb.host_spin_budget_ns().load(Ordering::Acquire),
        );

        let queue_count = geom.queue_count as usize;
        Ok(Self {
            region,
            geometry: geom,
            active_features,
            attached_session_epoch,
            doorbell_cfg,
            queues_taken: vec![false; queue_count],
        })
    }

    /// Attaches to an already-active SHM region without re-running the global handshake.
    /// Returns `Err(ShmError::InvalidState)` if `host_state != HOST_STATE_ACTIVE`.
    pub fn attach_existing(region: ShmRegion) -> Result<Self, ShmError> {
        let sb = region.superblock();
        let st = sb.host_state().load(Ordering::Acquire);
        if st != HOST_STATE_ACTIVE {
            return Err(ShmError::InvalidState(st));
        }
        let geom = Self::parse_and_validate_geometry(&region)?;
        let attached_session_epoch = sb.session_epoch();
        let active_features = sb.active_features().load(Ordering::Acquire);
        let doorbell_cfg = DoorbellConfig::for_guest_session(
            DoorbellMode::from_raw(sb.host_doorbell_mode().load(Ordering::Acquire)),
            sb.host_spin_budget_ns().load(Ordering::Acquire),
        );
        let queue_count = geom.queue_count as usize;
        Ok(Self {
            region,
            geometry: geom,
            active_features,
            attached_session_epoch,
            doorbell_cfg,
            queues_taken: vec![false; queue_count],
        })
    }

    fn parse_and_validate_geometry(region: &ShmRegion) -> Result<ComputedShmGeometry, ShmError> {
        let len = region.len() as u64;
        let base = region.base_ptr();
        let sb = base.cast::<ShmSuperblock>();

        // SAFETY: `base` is page-aligned and `len >= 16 KiB`; read every non-atomic field
        // strictly via `read_volatile` on raw pointers (never forms `&ShmSuperblock`, C5 fix).
        let (
            magic,
            version,
            total_shm_size,
            queue_count,
            queue_ctrl_stride,
            status_block_offset,
            status_block_size,
            queue_table_offset,
            queue_table_size,
            rings_offset,
            rings_size,
            bulk_arena_offset,
            bulk_arena_size,
            coherent_heap_offset,
            coherent_heap_size,
            coherent_heap_align,
            max_inline_packet_bytes,
        ) = unsafe {
            (
                read_volatile(addr_of!((*sb).magic)),
                read_volatile(addr_of!((*sb).version)),
                read_volatile(addr_of!((*sb).total_shm_size)),
                read_volatile(addr_of!((*sb).queue_count)),
                read_volatile(addr_of!((*sb).queue_ctrl_stride)),
                read_volatile(addr_of!((*sb).status_block_offset)),
                read_volatile(addr_of!((*sb).status_block_size)),
                read_volatile(addr_of!((*sb).queue_table_offset)),
                read_volatile(addr_of!((*sb).queue_table_size)),
                read_volatile(addr_of!((*sb).rings_offset)),
                read_volatile(addr_of!((*sb).rings_size)),
                read_volatile(addr_of!((*sb).bulk_arena_offset)),
                read_volatile(addr_of!((*sb).bulk_arena_size)),
                read_volatile(addr_of!((*sb).coherent_heap_offset)),
                read_volatile(addr_of!((*sb).coherent_heap_size)),
                read_volatile(addr_of!((*sb).coherent_heap_align)),
                read_volatile(addr_of!((*sb).max_inline_packet_bytes)),
            )
        };

        if magic != HELIOS_SHM_MAGIC {
            return Err(ShmError::InvalidSuperblock(
                "bad SHM magic (expected HLOS)".into(),
            ));
        }
        if (version >> 16) as u16 != HELIOS_PROTO_MAJOR {
            return Err(ShmError::InvalidSuperblock(format!(
                "unsupported protocol version {version:#x}"
            )));
        }
        if total_shm_size == 0 || total_shm_size > len {
            return Err(ShmError::InvalidSuperblock(format!(
                "superblock total_shm_size {total_shm_size} exceeds mapped len {len}"
            )));
        }
        if queue_count == 0
            || queue_count > MAX_QUEUES
            || queue_ctrl_stride != QUEUE_PAIR_CONTROL_STRIDE
        {
            return Err(ShmError::InvalidSuperblock(
                "invalid queue_count or stride".into(),
            ));
        }
        let required_qt_size = (queue_count as u64)
            .checked_mul(QUEUE_PAIR_CONTROL_STRIDE as u64)
            .ok_or_else(|| ShmError::InvalidSuperblock("queue table size overflow".into()))?;
        let qt_end = queue_table_offset
            .checked_add(queue_table_size)
            .ok_or_else(|| ShmError::InvalidSuperblock("queue table overflow".into()))?;
        if queue_table_offset != 0x2000 || queue_table_size < required_qt_size || qt_end > len {
            return Err(ShmError::InvalidSuperblock(
                "queue table out of bounds".into(),
            ));
        }

        let bulk_enabled = bulk_arena_size > 0;
        if bulk_enabled {
            let ba_end = bulk_arena_offset
                .checked_add(bulk_arena_size)
                .ok_or_else(|| ShmError::InvalidSuperblock("bulk arena overflow".into()))?;
            if !bulk_arena_offset.is_multiple_of(PAGE_SIZE as u64)
                || bulk_arena_size < BULK_ARENA_HEADER_SIZE as u64
                || ba_end > len
            {
                return Err(ShmError::InvalidSuperblock(
                    "bulk arena out of bounds".into(),
                ));
            }
            // SAFETY: Bounds and 4 KiB alignment checked above; volatile read only (C5).
            let ba_magic = unsafe {
                let bh = base
                    .add(bulk_arena_offset as usize)
                    .cast::<BulkArenaHeader>();
                read_volatile(addr_of!((*bh).magic))
            };
            if ba_magic != HELIOS_BULK_ARENA_MAGIC {
                return Err(ShmError::InvalidSuperblock(
                    "bad BulkArenaHeader magic (expected HLBA)".into(),
                ));
            }
        }

        let mut queues = Vec::with_capacity(queue_count as usize);
        for q in 0..queue_count {
            let off =
                queue_table_offset as usize + (q as usize) * QUEUE_PAIR_CONTROL_STRIDE as usize;
            // SAFETY: `off + 512 <= qt_end <= len` and 64 B aligned; volatile reads only (C5).
            let (queue_role, cmd_off, cmd_cap, comp_off, comp_cap) = unsafe {
                let qc = base.add(off).cast::<QueuePairControl>();
                (
                    read_volatile(addr_of!((*qc).queue_role)),
                    read_volatile(addr_of!((*qc).cmd_ring_offset)),
                    read_volatile(addr_of!((*qc).cmd_ring_capacity)),
                    read_volatile(addr_of!((*qc).comp_ring_offset)),
                    read_volatile(addr_of!((*qc).comp_ring_capacity)),
                )
            };
            if !cmd_cap.is_power_of_two()
                || cmd_cap < MIN_RING_CAPACITY
                || !comp_cap.is_power_of_two()
                || comp_cap < MIN_RING_CAPACITY
            {
                return Err(ShmError::InvalidSuperblock("invalid ring capacity".into()));
            }
            if cmd_off.checked_add(cmd_cap).is_none_or(|e| e > len)
                || comp_off.checked_add(comp_cap).is_none_or(|e| e > len)
            {
                return Err(ShmError::InvalidSuperblock(
                    "ring buffer out of bounds".into(),
                ));
            }

            let (g2h_off, g2h_cap, h2g_off, h2g_cap) = if bulk_enabled {
                // SAFETY: Validated `BulkArenaHeader` above; volatile reads only (C5).
                let (go, gc, ho, hc) = unsafe {
                    let bh = base
                        .add(bulk_arena_offset as usize)
                        .cast::<BulkArenaHeader>();
                    let bq = addr_of!((*bh).queues)
                        .cast::<crate::layout::BulkQueueControl>()
                        .add(q as usize);
                    (
                        read_volatile(addr_of!((*bq).g2h.offset)),
                        read_volatile(addr_of!((*bq).g2h.capacity)),
                        read_volatile(addr_of!((*bq).h2g.offset)),
                        read_volatile(addr_of!((*bq).h2g.capacity)),
                    )
                };
                if gc < 8192
                    || hc < 8192
                    || go.checked_add(gc).is_none_or(|e| e > len)
                    || ho.checked_add(hc).is_none_or(|e| e > len)
                {
                    return Err(ShmError::InvalidSuperblock(
                        "bulk sub-arena out of bounds".into(),
                    ));
                }
                (go, gc, ho, hc)
            } else {
                (0, 0, 0, 0)
            };

            queues.push(QueueRingGeometry {
                queue_id: q,
                queue_role,
                cmd_ring_offset: cmd_off,
                cmd_ring_capacity: cmd_cap,
                comp_ring_offset: comp_off,
                comp_ring_capacity: comp_cap,
                g2h_arena_offset: g2h_off,
                g2h_arena_capacity: g2h_cap,
                h2g_arena_offset: h2g_off,
                h2g_arena_capacity: h2g_cap,
            });
        }

        if coherent_heap_size > 0
            && coherent_heap_offset
                .checked_add(coherent_heap_size)
                .is_none_or(|e| e > len)
        {
            return Err(ShmError::InvalidSuperblock(
                "coherent_heap out of bounds".into(),
            ));
        }

        Ok(ComputedShmGeometry {
            total_shm_size,
            queue_count,
            status_block_offset,
            status_block_size,
            queue_table_offset,
            queue_table_size,
            rings_offset,
            rings_size,
            bulk_arena_offset,
            bulk_arena_size,
            coherent_heap_offset,
            coherent_heap_size,
            coherent_heap_align,
            max_inline_packet_bytes,
            queues,
        })
    }

    #[inline]
    pub fn region(&self) -> &ShmRegion {
        &self.region
    }

    #[inline]
    pub fn geometry(&self) -> &ComputedShmGeometry {
        &self.geometry
    }

    #[inline]
    pub fn active_features(&self) -> u64 {
        self.active_features
    }

    #[inline]
    pub fn attached_session_epoch(&self) -> u64 {
        self.attached_session_epoch
    }

    /// Returns `true` if `helios-host` restarted (publishing a new `session_epoch`) or left
    /// `HOST_STATE_READY`/`HOST_STATE_ACTIVE` (e.g. `HOST_STATE_SHUTDOWN`, `HOST_STATE_FAULTED`,
    /// or `HOST_STATE_UNINITIALIZED` during re-initialization).
    #[inline]
    pub fn is_host_session_stale(&self) -> bool {
        let sb = self.region.superblock();
        let state = sb.host_state().load(Ordering::Acquire);
        if state != HOST_STATE_ACTIVE && state != HOST_STATE_READY {
            return true;
        }
        sb.session_epoch() != self.attached_session_epoch
    }

    #[inline]
    pub fn status_block(&self) -> StatusBlockRef<'_> {
        self.region.status_block()
    }

    #[inline]
    pub fn superblock(&self) -> SuperblockRef<'_> {
        self.region.superblock()
    }

    /// Returns `true` when the underlying SHM mapping supports concurrent multi-process access.
    #[inline]
    pub fn is_multi_process_capable(&self) -> bool {
        self.region.is_multi_process_capable()
    }

    /// Returns `true` when CPU reads from the underlying SHM mapping are Write-Back (`MmCached`).
    #[inline]
    pub fn is_cached_wb(&self) -> bool {
        self.region.is_cached_wb()
    }

    /// Returns `(guest_ptr, shm_offset, byte_len)` for the `COHERENT_SHM` heap (if non-empty).
    #[inline]
    pub fn coherent_heap_raw(&self) -> Option<(*mut u8, u64, usize)> {
        if self.geometry.coherent_heap_size == 0 {
            return None;
        }
        // SAFETY: Validated within `region.len()` in `parse_and_validate_geometry`.
        let ptr = unsafe {
            self.region
                .base_ptr()
                .add(self.geometry.coherent_heap_offset as usize)
        };
        Some((
            ptr,
            self.geometry.coherent_heap_offset,
            self.geometry.coherent_heap_size as usize,
        ))
    }

    /// Claims exclusive guest SPSC ownership of queue `queue_id`.
    pub fn take_queue_channel(
        &mut self,
        queue_id: u32,
        kicker: Option<Arc<dyn DoorbellKicker>>,
    ) -> Result<GuestQueueChannel, ShmError> {
        let idx = queue_id as usize;
        if idx >= self.queues_taken.len() {
            return Err(ShmError::InvalidConfig(format!(
                "queue_id {queue_id} out of range 0..{}",
                self.queues_taken.len()
            )));
        }
        if self.queues_taken[idx] {
            return Err(ShmError::QueueAlreadyClaimed(queue_id));
        }

        let qg = &self.geometry.queues[idx];
        let keepalive: Arc<dyn Send + Sync> = self.region.backing.clone();
        let base = self.region.base_ptr();
        let ctrl_off =
            self.geometry.queue_table_offset as usize + idx * QUEUE_PAIR_CONTROL_STRIDE as usize;

        // SAFETY: All geometry bounds verified in `parse_and_validate_geometry`, and
        // `self.queues_taken[idx]` guarantees strictly one guest SPSC handle per queue.
        let channel = unsafe {
            let ctrl = base.add(ctrl_off).cast::<QueuePairControl>();
            let cmd_tx = RingProducer::new(
                keepalive.clone(),
                ctrl,
                base.add(qg.cmd_ring_offset as usize),
                qg.cmd_ring_capacity,
                self.geometry.max_inline_packet_bytes,
                queue_id,
                RingDirection::Cmd,
                self.doorbell_cfg,
                kicker.clone(),
            )?;
            let comp_rx = RingConsumer::new(
                keepalive.clone(),
                ctrl,
                base.add(qg.comp_ring_offset as usize),
                qg.comp_ring_capacity,
                (qg.comp_ring_capacity / 4).min(MAX_INLINE_PACKET_CAP as u64) as u32,
                queue_id,
                RingDirection::Comp,
                self.doorbell_cfg,
                kicker,
            )?;
            let (bulk_tx, bulk_rx) = if self.geometry.bulk_arena_size > 0 {
                let arena_hdr = base
                    .add(self.geometry.bulk_arena_offset as usize)
                    .cast::<BulkArenaHeader>();
                let q_ptr = addr_of!((*arena_hdr).queues)
                    .cast::<crate::layout::BulkQueueControl>()
                    .add(idx);
                (
                    Some(BulkArenaProducer::new(
                        keepalive.clone(),
                        addr_of!((*q_ptr).g2h),
                        base.add(qg.g2h_arena_offset as usize),
                        qg.g2h_arena_capacity,
                    )),
                    Some(BulkArenaConsumer::new(
                        keepalive,
                        addr_of!((*q_ptr).h2g),
                        base.add(qg.h2g_arena_offset as usize),
                        qg.h2g_arena_capacity,
                    )),
                )
            } else {
                (None, None)
            };

            GuestQueueChannel {
                queue_id,
                cmd_tx,
                comp_rx,
                bulk_tx,
                bulk_rx,
            }
        };
        self.queues_taken[idx] = true;
        Ok(channel)
    }
}
