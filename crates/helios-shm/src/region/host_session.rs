//! Host-authoritative SHM session lifecycle (`ShmHostSession`).

use super::{generate_unique_session_epoch, HostQueueChannel, ShmRegion};
use crate::arena::{BulkArenaConsumer, BulkArenaProducer};
use crate::doorbell::{DoorbellConfig, DoorbellKicker, DoorbellMode};
use crate::layout::{
    BulkArenaHeader, ComputedShmGeometry, QueuePairControl, ShmLayoutConfig, ShmSuperblock,
    StatusBlockRef, SuperblockRef, BULK_ARENA_HEADER_SIZE, FEAT_BULK_ARENA, GUEST_STATE_ACTIVE,
    GUEST_STATE_NEGOTIATING, HELIOS_BULK_ARENA_MAGIC, HELIOS_PROTO_VERSION, HELIOS_SHM_MAGIC,
    HOST_STATE_ACTIVE, HOST_STATE_INIT, HOST_STATE_READY, HOST_STATE_SHUTDOWN,
    MAX_INLINE_PACKET_CAP, QUEUE_PAIR_CONTROL_STRIDE,
};
use crate::ring::{RingConsumer, RingDirection, RingProducer};
use crate::ShmError;
use core::ptr::{addr_of, addr_of_mut, write_volatile};
use core::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// ShmHostSession (Host Authority — Never Re-Reads Geometry from SHM!)
// ---------------------------------------------------------------------------

pub struct ShmHostSession {
    region: ShmRegion,
    geometry: ComputedShmGeometry,
    host_features: u64,
    session_epoch: u64,
    doorbell_cfg: DoorbellConfig,
    queues_taken: Vec<bool>,
}

impl ShmHostSession {
    /// Zero-initializes SHM control blocks via raw volatile writes (zero `&mut T` over MAP_SHARED),
    /// writes immutable geometry to `ShmSuperblock`, `QueuePairControl[0..N]`, and `BulkArenaHeader`,
    /// caches `ComputedShmGeometry` privately, and publishes `HOST_STATE_READY` with `Release`.
    pub fn init(region: ShmRegion, mut cfg: ShmLayoutConfig) -> Result<Self, ShmError> {
        cfg.total_shm_size = region.len() as u64;
        let geom = ComputedShmGeometry::compute(&cfg)?;

        // Zero control metadata regions (superblock + status + queue table + bulk header).
        // SAFETY: Host holds exclusive init ownership before setting `HOST_STATE_READY`.
        unsafe {
            let meta_end = (geom.queue_table_offset + geom.queue_table_size) as usize;
            core::ptr::write_bytes(region.base_ptr(), 0, meta_end);
            if geom.bulk_arena_size > 0 {
                core::ptr::write_bytes(
                    region.base_ptr().add(geom.bulk_arena_offset as usize),
                    0,
                    BULK_ARENA_HEADER_SIZE,
                );
            }
        }

        // Write immutable QueuePairControl geometry using raw volatile writes (C5 fix).
        for q in &geom.queues {
            let off = geom.queue_table_offset as usize
                + (q.queue_id as usize) * QUEUE_PAIR_CONTROL_STRIDE as usize;
            // SAFETY: `off + 512 <= queue_table_offset + queue_table_size <= region.len()` and 64 B aligned.
            unsafe {
                let ctrl = region.base_ptr().add(off).cast::<QueuePairControl>();
                write_volatile(addr_of_mut!((*ctrl).queue_id), q.queue_id);
                write_volatile(addr_of_mut!((*ctrl).queue_role), q.queue_role);
                write_volatile(addr_of_mut!((*ctrl).cmd_ring_offset), q.cmd_ring_offset);
                write_volatile(addr_of_mut!((*ctrl).cmd_ring_capacity), q.cmd_ring_capacity);
                write_volatile(addr_of_mut!((*ctrl).comp_ring_offset), q.comp_ring_offset);
                write_volatile(
                    addr_of_mut!((*ctrl).comp_ring_capacity),
                    q.comp_ring_capacity,
                );
                write_volatile(addr_of_mut!((*ctrl).host_doorbell_vector), q.queue_id);
                write_volatile(addr_of_mut!((*ctrl).guest_doorbell_vector), q.queue_id);
            }
        }

        // Write immutable BulkArenaHeader if enabled (raw volatile writes, C5 fix).
        if geom.bulk_arena_size > 0 {
            // SAFETY: `bulk_arena_offset` is 4 KiB aligned and `bulk_arena_offset + 0x5000 <= len`.
            unsafe {
                let hdr = region
                    .base_ptr()
                    .add(geom.bulk_arena_offset as usize)
                    .cast::<BulkArenaHeader>();
                write_volatile(addr_of_mut!((*hdr).magic), HELIOS_BULK_ARENA_MAGIC);
                write_volatile(addr_of_mut!((*hdr).version), HELIOS_PROTO_VERSION);
                write_volatile(addr_of_mut!((*hdr).queue_count), geom.queue_count);
                write_volatile(addr_of_mut!((*hdr).max_slice_divisor), 2);
                write_volatile(addr_of_mut!((*hdr).total_arena_size), geom.bulk_arena_size);
                write_volatile(
                    addr_of_mut!((*hdr).data_offset_rel),
                    BULK_ARENA_HEADER_SIZE as u64,
                );
                let queues_base =
                    addr_of_mut!((*hdr).queues).cast::<crate::layout::BulkQueueControl>();
                for q in &geom.queues {
                    let slot = queues_base.add(q.queue_id as usize);
                    write_volatile(addr_of_mut!((*slot).g2h.offset), q.g2h_arena_offset);
                    write_volatile(addr_of_mut!((*slot).g2h.capacity), q.g2h_arena_capacity);
                    write_volatile(addr_of_mut!((*slot).h2g.offset), q.h2g_arena_offset);
                    write_volatile(addr_of_mut!((*slot).h2g.capacity), q.h2g_arena_capacity);
                }
            }
        }

        let effective_host_features = cfg.host_features
            & !(if geom.coherent_heap_size == 0 {
                crate::layout::FEAT_COHERENT_SHM
            } else {
                0
            })
            & !(if geom.bulk_arena_size == 0 {
                FEAT_BULK_ARENA
            } else {
                0
            });

        let session_epoch = if cfg.session_epoch == 0 {
            generate_unique_session_epoch()
        } else {
            cfg.session_epoch
        };

        // Write immutable ShmSuperblock geometry via raw volatile writes (C5 fix) before READY.
        // SAFETY: `base_ptr` is 4 KiB aligned and valid for `size_of::<ShmSuperblock>()`.
        unsafe {
            let sb = region.base_ptr().cast::<ShmSuperblock>();
            write_volatile(addr_of_mut!((*sb).magic), HELIOS_SHM_MAGIC);
            write_volatile(addr_of_mut!((*sb).version), HELIOS_PROTO_VERSION);
            write_volatile(addr_of_mut!((*sb).total_shm_size), geom.total_shm_size);
            write_volatile(addr_of_mut!((*sb).host_features), effective_host_features);
            write_volatile(addr_of_mut!((*sb).queue_count), geom.queue_count);
            write_volatile(
                addr_of_mut!((*sb).queue_ctrl_stride),
                QUEUE_PAIR_CONTROL_STRIDE,
            );
            write_volatile(
                addr_of_mut!((*sb).status_block_offset),
                geom.status_block_offset,
            );
            write_volatile(
                addr_of_mut!((*sb).status_block_size),
                geom.status_block_size,
            );
            write_volatile(
                addr_of_mut!((*sb).queue_table_offset),
                geom.queue_table_offset,
            );
            write_volatile(addr_of_mut!((*sb).queue_table_size), geom.queue_table_size);
            write_volatile(addr_of_mut!((*sb).rings_offset), geom.rings_offset);
            write_volatile(addr_of_mut!((*sb).rings_size), geom.rings_size);
            write_volatile(
                addr_of_mut!((*sb).bulk_arena_offset),
                geom.bulk_arena_offset,
            );
            write_volatile(addr_of_mut!((*sb).bulk_arena_size), geom.bulk_arena_size);
            write_volatile(
                addr_of_mut!((*sb).coherent_heap_offset),
                geom.coherent_heap_offset,
            );
            write_volatile(
                addr_of_mut!((*sb).coherent_heap_size),
                geom.coherent_heap_size,
            );
            write_volatile(
                addr_of_mut!((*sb).coherent_heap_align),
                geom.coherent_heap_align,
            );
            write_volatile(
                addr_of_mut!((*sb).max_inline_packet_bytes),
                geom.max_inline_packet_bytes,
            );
            write_volatile(addr_of_mut!((*sb).session_epoch), session_epoch);
        }
        let sb_ref = region.superblock();
        sb_ref
            .host_doorbell_mode()
            .store(cfg.doorbell_mode, Ordering::Relaxed);
        sb_ref
            .host_spin_budget_ns()
            .store(cfg.spin_budget_ns, Ordering::Relaxed);
        sb_ref
            .host_state()
            .store(HOST_STATE_INIT, Ordering::Relaxed);
        // Publish READY with Release so all geometry fields happen-before guest Acquire load.
        sb_ref
            .host_state()
            .store(HOST_STATE_READY, Ordering::Release);

        let doorbell_cfg = DoorbellConfig {
            mode: DoorbellMode::from_raw(cfg.doorbell_mode),
            spin_budget_ns: cfg.spin_budget_ns,
            ..DoorbellConfig::default()
        };

        let queue_count = geom.queue_count as usize;
        Ok(Self {
            region,
            geometry: geom,
            host_features: effective_host_features,
            session_epoch,
            doorbell_cfg,
            queues_taken: vec![false; queue_count],
        })
    }

    #[inline]
    pub fn session_epoch(&self) -> u64 {
        self.session_epoch
    }

    /// Transitions `host_state -> HOST_STATE_SHUTDOWN` if this session is still the active epoch
    /// on the superblock, signaling attached guest clients immediately (`VK_ERROR_DEVICE_LOST`).
    pub fn mark_shutdown(&self) {
        let sb = self.region.superblock();
        if sb.session_epoch() == self.session_epoch {
            sb.host_state()
                .store(HOST_STATE_SHUTDOWN, Ordering::Release);
        }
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
    pub fn status_block(&self) -> StatusBlockRef<'_> {
        self.region.status_block()
    }

    #[inline]
    pub fn superblock(&self) -> SuperblockRef<'_> {
        self.region.superblock()
    }

    /// Returns `(host_ptr, shm_offset, byte_len)` for the `COHERENT_SHM` heap (if non-empty).
    #[inline]
    pub fn coherent_heap_raw(&self) -> Option<(*mut u8, u64, usize)> {
        if self.geometry.coherent_heap_size == 0 {
            return None;
        }
        // SAFETY: `coherent_heap_offset + coherent_heap_size <= region.len()` verified by `ComputedShmGeometry`.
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

    /// Polls for a guest handshake (`GUEST_STATE_NEGOTIATING`), negotiates `active_features`,
    /// and transitions `host_state -> HOST_STATE_ACTIVE`.
    pub fn poll_guest_handshake(&self) -> Option<u64> {
        let sb = self.region.superblock();
        let gstate = sb.guest_state().load(Ordering::Acquire);
        if gstate != GUEST_STATE_NEGOTIATING && gstate != GUEST_STATE_ACTIVE {
            return None;
        }
        let guest_feats = sb.guest_features().load(Ordering::Acquire);
        let active = self.host_features & guest_feats;
        sb.active_features().store(active, Ordering::Relaxed);
        sb.host_state().store(HOST_STATE_ACTIVE, Ordering::Release);
        Some(active)
    }

    /// Waits up to `timeout` for the guest to complete SHM feature negotiation.
    pub fn wait_guest_handshake(&self, timeout: Duration) -> Result<u64, ShmError> {
        let start = Instant::now();
        loop {
            if let Some(active) = self.poll_guest_handshake() {
                return Ok(active);
            }
            if start.elapsed() >= timeout {
                return Err(ShmError::Timeout);
            }
            crate::doorbell::sleep_high_res(Duration::from_micros(100));
        }
    }

    /// Claims exclusive host SPSC ownership of queue `queue_id` using host-private cached geometry.
    pub fn take_queue_channel(
        &mut self,
        queue_id: u32,
        kicker: Option<Arc<dyn DoorbellKicker>>,
    ) -> Result<HostQueueChannel, ShmError> {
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

        // SAFETY: All offsets and capacities are validated and cached privately in `self.geometry`,
        // and `self.queues_taken[idx]` guarantees strictly one host consumer/producer per queue.
        let channel = unsafe {
            let ctrl = base.add(ctrl_off).cast::<QueuePairControl>();
            let cmd_rx = RingConsumer::new(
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
            let comp_tx = RingProducer::new(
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
            let (bulk_rx, bulk_tx) = if self.geometry.bulk_arena_size > 0 {
                let arena_hdr = base
                    .add(self.geometry.bulk_arena_offset as usize)
                    .cast::<BulkArenaHeader>();
                let q_ptr = addr_of!((*arena_hdr).queues)
                    .cast::<crate::layout::BulkQueueControl>()
                    .add(idx);
                (
                    Some(BulkArenaConsumer::new(
                        keepalive.clone(),
                        addr_of!((*q_ptr).g2h),
                        base.add(qg.g2h_arena_offset as usize),
                        qg.g2h_arena_capacity,
                    )),
                    Some(BulkArenaProducer::new(
                        keepalive,
                        addr_of!((*q_ptr).h2g),
                        base.add(qg.h2g_arena_offset as usize),
                        qg.h2g_arena_capacity,
                    )),
                )
            } else {
                (None, None)
            };

            HostQueueChannel {
                queue_id,
                cmd_rx,
                comp_tx,
                bulk_rx,
                bulk_tx,
            }
        };
        self.queues_taken[idx] = true;
        Ok(channel)
    }
}
