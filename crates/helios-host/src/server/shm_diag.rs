//! Host SHM flight recorder, 3-second stall watchdog, and lock-free diagnostic snapshots
//! served via `GET /v1/vms/:id/shm-diag`.

use super::{monotonic_ns, VmSession};
use helios_shm::layout::{
    BulkArenaHeader, ComputedShmGeometry, QueuePairControl, QUEUE_PAIR_CONTROL_STRIDE,
};
use helios_shm::ShmRegion;
use parking_lot::Mutex;
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

pub const FLIGHT_HISTORY_CAP: usize = 64;
pub const WATCHDOG_STALL_NS: u64 = 3_000_000_000;
pub const WATCHDOG_REPEAT_NS: u64 = 10_000_000_000;

pub const STAGE_IDLE: u32 = 0;
pub const STAGE_WAIT_QUEUE_SEQ: u32 = 1;
pub const STAGE_BULK_RX: u32 = 2;
pub const STAGE_HANDLE_PACKET: u32 = 3;
pub const STAGE_REPLY_BULK_TX: u32 = 4;
pub const STAGE_REPLY_COMP_TX: u32 = 5;

pub fn stage_name(stage: u32) -> &'static str {
    match stage {
        STAGE_IDLE => "idle",
        STAGE_WAIT_QUEUE_SEQ => "wait_queue_seq",
        STAGE_BULK_RX => "bulk_rx",
        STAGE_HANDLE_PACKET => "handle_packet_with_drr",
        STAGE_REPLY_BULK_TX => "reply_bulk_tx",
        STAGE_REPLY_COMP_TX => "reply_comp_tx",
        _ => "unknown",
    }
}

pub struct QueueFlightSlot {
    pub in_flight_opcode: AtomicU32,
    pub in_flight_seq: AtomicU64,
    pub in_flight_start_ns: AtomicU64,
    pub in_flight_stage: AtomicU32,
    pub total_dispatched: AtomicU64,
    pub last_warn_ns: AtomicU64,
}

impl Default for QueueFlightSlot {
    fn default() -> Self {
        Self {
            in_flight_opcode: AtomicU32::new(0),
            in_flight_seq: AtomicU64::new(0),
            in_flight_start_ns: AtomicU64::new(0),
            in_flight_stage: AtomicU32::new(STAGE_IDLE),
            total_dispatched: AtomicU64::new(0),
            last_warn_ns: AtomicU64::new(0),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct FlightPacketRecord {
    pub ts_ms: u64,
    pub q: u16,
    pub op: u16,
    pub op_hex: String,
    pub seq: u64,
    pub dt_us: u64,
    pub flags: u16,
    pub reply_bytes: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct DeviceDiagSnapshot {
    pub context_id: u64,
    pub device_slot: u8,
    pub owner_group_id: u64,
    pub alive: bool,
    pub mutex_locked: bool,
    pub fence_count: usize,
    pub retire_in_flight: usize,
    pub active_super_slabs: Vec<u16>,
    pub super_slab_capacity: u32,
    pub super_slab_size_mib: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct QueueDiagSnapshot {
    pub queue_id: u16,
    pub cmd_head: u64,
    pub cmd_tail: u64,
    pub cmd_pending_bytes: u64,
    pub produced_cmd_seq: u64,
    pub consumed_cmd_seq: u64,
    pub cmd_prod_state: u32,
    pub cmd_cons_state: u32,
    pub cmd_doorbell_kicks: u64,
    pub comp_head: u64,
    pub comp_tail: u64,
    pub comp_pending_bytes: u64,
    pub produced_comp_seq: u64,
    pub consumed_comp_seq: u64,
    pub comp_prod_state: u32,
    pub comp_cons_state: u32,
    pub comp_doorbell_kicks: u64,
    pub bulk_g2h_head: u64,
    pub bulk_g2h_tail: u64,
    pub bulk_g2h_pending_bytes: u64,
    pub bulk_h2g_head: u64,
    pub bulk_h2g_tail: u64,
    pub bulk_h2g_pending_bytes: u64,
    pub in_flight_stage: &'static str,
    pub in_flight_opcode: u16,
    pub in_flight_opcode_hex: String,
    pub in_flight_seq: u64,
    pub in_flight_elapsed_ms: u64,
    pub total_dispatched: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct StatusBlockDiagSnapshot {
    pub host_heartbeat_ns: u64,
    pub sticky_device_lost: u32,
    pub first_async_error_vk_result: i32,
    pub first_async_error_seq: u64,
    pub first_async_error_queue_op: u32,
    pub async_error_count: u32,
    pub vram_used_bytes: u64,
    pub vram_pressure_level: u32,
    pub last_present_complete_id: u64,
    pub last_present_timestamp_ns: u64,
    pub encoder_queue_depth: u32,
    pub last_encode_us: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct ShmDiagSnapshot {
    pub vm_id: String,
    pub now_monotonic_ms: u64,
    pub host_state: u32,
    pub guest_state: u32,
    pub queue_count: u32,
    pub session_epoch: u64,
    pub active_features: u64,
    pub status_block: StatusBlockDiagSnapshot,
    pub queues: Vec<QueueDiagSnapshot>,
    pub devices: Vec<DeviceDiagSnapshot>,
    pub last_packets: Vec<FlightPacketRecord>,
}

pub struct VmShmDiagHandle {
    pub vm_id: String,
    region: ShmRegion,
    geom: ComputedShmGeometry,
    session: Arc<VmSession>,
    pub queues: Vec<QueueFlightSlot>,
    history: Mutex<VecDeque<FlightPacketRecord>>,
}

impl VmShmDiagHandle {
    pub fn new(
        vm_id: String,
        region: ShmRegion,
        geom: ComputedShmGeometry,
        session: Arc<VmSession>,
    ) -> Arc<Self> {
        let mut queues = Vec::with_capacity(geom.queue_count as usize);
        for _ in 0..geom.queue_count {
            queues.push(QueueFlightSlot::default());
        }
        Arc::new(Self {
            vm_id,
            region,
            geom,
            session,
            queues,
            history: Mutex::new(VecDeque::with_capacity(FLIGHT_HISTORY_CAP)),
        })
    }

    #[inline]
    pub fn mark_begin(&self, qid: u16, stage: u32, opcode: u16, seq: u64) -> u64 {
        let now = monotonic_ns();
        if let Some(slot) = self.queues.get(qid as usize) {
            slot.in_flight_opcode.store(opcode as u32, Ordering::Release);
            slot.in_flight_seq.store(seq, Ordering::Release);
            slot.in_flight_stage.store(stage, Ordering::Release);
            slot.in_flight_start_ns.store(now, Ordering::Release);
        }
        now
    }

    #[inline]
    pub fn set_stage(&self, qid: u16, stage: u32) {
        if let Some(slot) = self.queues.get(qid as usize) {
            slot.in_flight_stage.store(stage, Ordering::Release);
        }
    }

    #[inline]
    pub fn mark_end(&self, qid: u16, opcode: u16, seq: u64, flags: u16, start_ns: u64, reply_bytes: usize) {
        let end_ns = monotonic_ns();
        if let Some(slot) = self.queues.get(qid as usize) {
            slot.in_flight_stage.store(STAGE_IDLE, Ordering::Release);
            slot.in_flight_start_ns.store(0, Ordering::Release);
            slot.in_flight_opcode.store(0, Ordering::Release);
            slot.in_flight_seq.store(0, Ordering::Release);
            slot.total_dispatched.fetch_add(1, Ordering::Relaxed);
        }
        let dt_us = end_ns.saturating_sub(start_ns) / 1000;
        let rec = FlightPacketRecord {
            ts_ms: end_ns / 1_000_000,
            q: qid,
            op: opcode,
            op_hex: format!("0x{opcode:04x}"),
            seq,
            dt_us,
            flags,
            reply_bytes: reply_bytes.min(u32::MAX as usize) as u32,
        };
        let mut h = self.history.lock();
        if h.len() >= FLIGHT_HISTORY_CAP {
            h.pop_front();
        }
        h.push_back(rec);
    }

    /// Checks all queues for any in-flight packet stalled > 3s and logs a rich diagnostic dump.
    pub fn check_watchdog(&self) {
        let now = monotonic_ns();
        for (qid, slot) in self.queues.iter().enumerate() {
            let start = slot.in_flight_start_ns.load(Ordering::Acquire);
            if start == 0 {
                continue;
            }
            let elapsed_ns = now.saturating_sub(start);
            if elapsed_ns < WATCHDOG_STALL_NS {
                continue;
            }
            let last_warn = slot.last_warn_ns.load(Ordering::Relaxed);
            if last_warn != 0 && now.saturating_sub(last_warn) < WATCHDOG_REPEAT_NS {
                continue;
            }
            slot.last_warn_ns.store(now, Ordering::Relaxed);
            let op = slot.in_flight_opcode.load(Ordering::Acquire) as u16;
            let seq = slot.in_flight_seq.load(Ordering::Acquire);
            let stage = slot.in_flight_stage.load(Ordering::Acquire);
            let qsnap = self.read_queue_snapshot(qid as u16, now);
            let recent: Vec<String> = self
                .history
                .lock()
                .iter()
                .rev()
                .take(8)
                .map(|r| format!("q{} {}#{}({}us)", r.q, r.op_hex, r.seq, r.dt_us))
                .collect();
            log::error!(
                "[SHM-WATCHDOG] vm={} q={} STALLED {}ms stage={} op=0x{:04x} seq={} | cmd=({},{},pend={}) comp=({},{},pend={}) bulk_g2h=({},{}) bulk_h2g=({},{}) | recent=[{}]",
                self.vm_id,
                qid,
                elapsed_ns / 1_000_000,
                stage_name(stage),
                op,
                seq,
                qsnap.cmd_head,
                qsnap.cmd_tail,
                qsnap.cmd_pending_bytes,
                qsnap.comp_head,
                qsnap.comp_tail,
                qsnap.comp_pending_bytes,
                qsnap.bulk_g2h_head,
                qsnap.bulk_g2h_tail,
                qsnap.bulk_h2g_head,
                qsnap.bulk_h2g_tail,
                recent.join(", ")
            );
        }
    }

    fn read_queue_snapshot(&self, qid: u16, now_ns: u64) -> QueueDiagSnapshot {
        let q_off = self.geom.queue_table_offset as usize
            + (qid as usize) * QUEUE_PAIR_CONTROL_STRIDE as usize;
        // SAFETY: `qid < self.geom.queue_count`; project ONLY individual `Atomic*` fields via
        // `addr_of!` without ever forming `&QueuePairControl` over concurrent SHM (C5).
        let (
            cmd_head,
            produced_cmd_seq,
            cmd_prod_state,
            cmd_tail,
            consumed_cmd_seq,
            cmd_cons_state,
            cmd_doorbell_kicks,
            comp_head,
            produced_comp_seq,
            comp_prod_state,
            comp_tail,
            consumed_comp_seq,
            comp_cons_state,
            comp_doorbell_kicks,
        ) = unsafe {
            let p = self.region.base_ptr().add(q_off).cast::<QueuePairControl>();
            (
                (*core::ptr::addr_of!((*p).cmd_head)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).produced_cmd_seq)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).cmd_prod_state)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).cmd_tail)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).consumed_cmd_seq)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).cmd_cons_state)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).cmd_doorbell_kicks)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).comp_head)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).produced_comp_seq)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).comp_prod_state)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).comp_tail)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).consumed_comp_seq)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).comp_cons_state)).load(Ordering::Acquire),
                (*core::ptr::addr_of!((*p).comp_doorbell_kicks)).load(Ordering::Acquire),
            )
        };

        let (bulk_g2h_head, bulk_g2h_tail, bulk_h2g_head, bulk_h2g_tail) =
            if self.geom.bulk_arena_size >= core::mem::size_of::<BulkArenaHeader>() as u64
                && (qid as usize) < 64
            {
                // SAFETY: `bulk_arena_offset` is within `region` and `qid < 64`; project only atomics.
                unsafe {
                    let bh = self
                        .region
                        .base_ptr()
                        .add(self.geom.bulk_arena_offset as usize)
                        .cast::<BulkArenaHeader>();
                    let qptr = core::ptr::addr_of!((*bh).queues[qid as usize]);
                    (
                        (*core::ptr::addr_of!((*qptr).g2h.head)).load(Ordering::Acquire),
                        (*core::ptr::addr_of!((*qptr).g2h.tail)).load(Ordering::Acquire),
                        (*core::ptr::addr_of!((*qptr).h2g.head)).load(Ordering::Acquire),
                        (*core::ptr::addr_of!((*qptr).h2g.tail)).load(Ordering::Acquire),
                    )
                }
            } else {
                (0, 0, 0, 0)
            };

        let (stage, op, seq, elapsed_ms, total_dispatched) =
            if let Some(slot) = self.queues.get(qid as usize) {
                let start = slot.in_flight_start_ns.load(Ordering::Acquire);
                let stage = slot.in_flight_stage.load(Ordering::Acquire);
                let op = slot.in_flight_opcode.load(Ordering::Acquire) as u16;
                let seq = slot.in_flight_seq.load(Ordering::Acquire);
                let elapsed_ms = if start != 0 {
                    now_ns.saturating_sub(start) / 1_000_000
                } else {
                    0
                };
                (
                    stage,
                    op,
                    seq,
                    elapsed_ms,
                    slot.total_dispatched.load(Ordering::Relaxed),
                )
            } else {
                (STAGE_IDLE, 0, 0, 0, 0)
            };

        QueueDiagSnapshot {
            queue_id: qid,
            cmd_head,
            cmd_tail,
            cmd_pending_bytes: cmd_head.wrapping_sub(cmd_tail),
            produced_cmd_seq,
            consumed_cmd_seq,
            cmd_prod_state,
            cmd_cons_state,
            cmd_doorbell_kicks,
            comp_head,
            comp_tail,
            comp_pending_bytes: comp_head.wrapping_sub(comp_tail),
            produced_comp_seq,
            consumed_comp_seq,
            comp_prod_state,
            comp_cons_state,
            comp_doorbell_kicks,
            bulk_g2h_head,
            bulk_g2h_tail,
            bulk_g2h_pending_bytes: bulk_g2h_head.wrapping_sub(bulk_g2h_tail),
            bulk_h2g_head,
            bulk_h2g_tail,
            bulk_h2g_pending_bytes: bulk_h2g_head.wrapping_sub(bulk_h2g_tail),
            in_flight_stage: stage_name(stage),
            in_flight_opcode: op,
            in_flight_opcode_hex: format!("0x{op:04x}"),
            in_flight_seq: seq,
            in_flight_elapsed_ms: elapsed_ms,
            total_dispatched,
        }
    }

    pub fn snapshot(&self) -> ShmDiagSnapshot {
        let now_ns = monotonic_ns();
        let sb = self.region.superblock();
        let st = self.region.status_block();

        let status_block = StatusBlockDiagSnapshot {
            host_heartbeat_ns: st.host_heartbeat_ns().load(Ordering::Acquire),
            sticky_device_lost: st.sticky_device_lost().load(Ordering::Acquire),
            first_async_error_vk_result: st.first_async_error_vk_result().load(Ordering::Acquire),
            first_async_error_seq: st.first_async_error_seq().load(Ordering::Acquire),
            first_async_error_queue_op: st.first_async_error_queue_op().load(Ordering::Acquire),
            async_error_count: st.async_error_count().load(Ordering::Acquire),
            vram_used_bytes: st.vram_used_bytes().load(Ordering::Acquire),
            vram_pressure_level: st.vram_pressure_level().load(Ordering::Acquire),
            last_present_complete_id: st.last_present_complete_id().load(Ordering::Acquire),
            last_present_timestamp_ns: st.last_present_timestamp_ns().load(Ordering::Acquire),
            encoder_queue_depth: st.encoder_queue_depth().load(Ordering::Acquire),
            last_encode_us: st.last_encode_us().load(Ordering::Acquire),
        };

        let mut queues = Vec::with_capacity(self.geom.queue_count as usize);
        for qid in 0..self.geom.queue_count {
            queues.push(self.read_queue_snapshot(qid as u16, now_ns));
        }

        let last_packets = self.history.lock().iter().cloned().collect();
        let devices = self.session.diag_devices();

        ShmDiagSnapshot {
            vm_id: self.vm_id.clone(),
            now_monotonic_ms: now_ns / 1_000_000,
            host_state: sb.host_state().load(Ordering::Acquire),
            guest_state: sb.guest_state().load(Ordering::Acquire),
            queue_count: self.geom.queue_count,
            session_epoch: sb.session_epoch(),
            active_features: sb.active_features().load(Ordering::Acquire),
            status_block,
            queues,
            devices,
            last_packets,
        }
    }
}
