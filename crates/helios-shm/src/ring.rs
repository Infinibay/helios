//! Lock-free SPSC variable-length byte ring (`CmdRing` and `CompRing`) with mandatory
//! copy-before-validate TOCTOU protection (Spec 02 §4 & §9).

use crate::doorbell::{
    notify_consumer_if_sleeping, notify_producer_if_waiting, wait_for_data, wait_for_space,
    DoorbellConfig, DoorbellKicker,
};
use crate::layout::{HeliosPacketHeader, QueuePairControl, FLAG_COMPRESSED, OP_NOP_PAD};
use crate::{align_up_8_u64, crc32c, ShmError, ShmFault};
use core::ptr::addr_of;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Copies `len` bytes from raw untrusted SHM pointer `src` into private destination `out`
/// using strictly single-read volatile operations (never forms a Rust `&[u8]` over SHM).
///
/// # Safety
/// - `src` must be valid for reads of `len` bytes within the mapped SHM region.
/// - `out` must be valid for writes of `len` bytes and non-overlapping with `src`.
#[inline]
pub(crate) unsafe fn volatile_copy_out_raw(mut src: *const u8, mut out: *mut u8, mut len: usize) {
    // Fast path: 8-byte aligned volatile loads, 4x-unrolled (32 B/iter) for wide SIMD/pipelined copy.
    if (src as usize) & 7 == 0 {
        let mut chunks32 = len / 32;
        while chunks32 > 0 {
            // SAFETY: Caller guarantees `src` and `out` are valid for `len` bytes and `src` is 8-byte aligned.
            unsafe {
                let v0 = core::ptr::read_volatile(src.cast::<u64>());
                let v1 = core::ptr::read_volatile(src.add(8).cast::<u64>());
                let v2 = core::ptr::read_volatile(src.add(16).cast::<u64>());
                let v3 = core::ptr::read_volatile(src.add(24).cast::<u64>());
                core::ptr::write_unaligned(out.cast::<u64>(), v0);
                core::ptr::write_unaligned(out.add(8).cast::<u64>(), v1);
                core::ptr::write_unaligned(out.add(16).cast::<u64>(), v2);
                core::ptr::write_unaligned(out.add(24).cast::<u64>(), v3);
                src = src.add(32);
                out = out.add(32);
            }
            chunks32 -= 1;
        }
        len &= 31;

        let mut qwords = len / 8;
        while qwords > 0 {
            // SAFETY: Caller guarantees `src` and `out` remain valid for `len` bytes; `src` is 8-byte aligned.
            unsafe {
                let v = core::ptr::read_volatile(src.cast::<u64>());
                core::ptr::write_unaligned(out.cast::<u64>(), v);
                src = src.add(8);
                out = out.add(8);
            }
            qwords -= 1;
        }
        len &= 7;
    }

    while len > 0 {
        // SAFETY: Caller guarantees `src` and `out` remain within bounds for remaining `len`.
        unsafe {
            *out = core::ptr::read_volatile(src);
            src = src.add(1);
            out = out.add(1);
        }
        len -= 1;
    }
}

/// Copies `dst.len()` bytes from raw untrusted SHM pointer `src` into private slice `dst`
/// using strictly single-read volatile operations (never forms a Rust `&[u8]` over SHM).
///
/// # Safety
/// `src` must be valid for reads of `dst.len()` bytes within the mapped SHM region.
#[inline]
pub(crate) unsafe fn volatile_copy_out(src: *const u8, dst: &mut [u8]) {
    // SAFETY: Caller guarantees `src` is valid for `dst.len()` bytes and disjoint from `dst`.
    unsafe {
        volatile_copy_out_raw(src, dst.as_mut_ptr(), dst.len());
    }
}

/// Copies `src.len()` bytes from private slice `src` into SHM pointer `dst` using
/// volatile writes so the compiler cannot tear, elide, or reorder stores across SHM boundaries.
///
/// # Safety
/// `dst` must be valid for writes of `src.len()` bytes within the mapped SHM region,
/// and the caller must hold exclusive SPSC producer ownership over `[dst .. dst + src.len())`.
#[inline]
pub(crate) unsafe fn volatile_copy_in(mut dst: *mut u8, src: &[u8]) {
    let mut len = src.len();
    let mut inp = src.as_ptr();

    if (dst as usize) & 7 == 0 {
        let mut chunks32 = len / 32;
        while chunks32 > 0 {
            // SAFETY: Caller guarantees exclusive producer ownership and bounds for `src.len()`.
            unsafe {
                let v0 = core::ptr::read_unaligned(inp.cast::<u64>());
                let v1 = core::ptr::read_unaligned(inp.add(8).cast::<u64>());
                let v2 = core::ptr::read_unaligned(inp.add(16).cast::<u64>());
                let v3 = core::ptr::read_unaligned(inp.add(24).cast::<u64>());
                core::ptr::write_volatile(dst.cast::<u64>(), v0);
                core::ptr::write_volatile(dst.add(8).cast::<u64>(), v1);
                core::ptr::write_volatile(dst.add(16).cast::<u64>(), v2);
                core::ptr::write_volatile(dst.add(24).cast::<u64>(), v3);
                dst = dst.add(32);
                inp = inp.add(32);
            }
            chunks32 -= 1;
        }
        len &= 31;

        let mut qwords = len / 8;
        while qwords > 0 {
            // SAFETY: Caller guarantees exclusive producer ownership and bounds for `src.len()`.
            unsafe {
                let v = core::ptr::read_unaligned(inp.cast::<u64>());
                core::ptr::write_volatile(dst.cast::<u64>(), v);
                dst = dst.add(8);
                inp = inp.add(8);
            }
            qwords -= 1;
        }
        len &= 7;
    }

    while len > 0 {
        // SAFETY: Caller guarantees exclusive producer ownership and bounds for remaining `len`.
        unsafe {
            core::ptr::write_volatile(dst, *inp);
            dst = dst.add(1);
            inp = inp.add(1);
        }
        len -= 1;
    }
}

/// Writes `count` zero bytes to SHM pointer `dst` via volatile stores (0..7 pad bytes).
///
/// # Safety
/// `dst` must be valid for writes of `count` bytes under exclusive SPSC producer ownership.
#[inline]
unsafe fn volatile_zero_bytes(mut dst: *mut u8, mut count: usize) {
    while count > 0 {
        // SAFETY: Bounds and exclusive producer ownership guaranteed by caller.
        unsafe {
            core::ptr::write_volatile(dst, 0u8);
            dst = dst.add(1);
        }
        count -= 1;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingDirection {
    /// Guest -> Host Command Ring
    Cmd,
    /// Host -> Guest Completion Ring
    Comp,
}

/// Owns host-private cached geometry and raw pointers into one SPSC ring inside an `Arc<ShmBacking>`.
pub struct RingProducer {
    _keepalive: Arc<dyn Send + Sync>,
    ctrl: *const QueuePairControl,
    buf_base: *mut u8,
    capacity: u64,
    mask: u64,
    max_inline_packet_bytes: u32,
    queue_id: u32,
    direction: RingDirection,
    local_head: u64,
    cached_tail: u64,
    next_seq: u64,
    doorbell_cfg: DoorbellConfig,
    kicker: Option<Arc<dyn DoorbellKicker>>,
    verify_crc: bool,
}

// SAFETY: `RingProducer` holds exclusive SPSC producer access to one ring direction and keeps
// the underlying SHM mapping alive for its entire lifetime via `_keepalive`.
unsafe impl Send for RingProducer {}

impl RingProducer {
    /// # Safety
    /// - `ctrl` must point to a valid, 64-byte-aligned `QueuePairControl` kept alive by `keepalive`.
    /// - `buf_base` must point to a valid read/write SHM slice of `capacity` bytes (power of two >= 65536).
    /// - Caller must guarantee strictly one `RingProducer` exists for this `(queue_id, direction)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn new(
        keepalive: Arc<dyn Send + Sync>,
        ctrl: *const QueuePairControl,
        buf_base: *mut u8,
        capacity: u64,
        max_inline_packet_bytes: u32,
        queue_id: u32,
        direction: RingDirection,
        doorbell_cfg: DoorbellConfig,
        kicker: Option<Arc<dyn DoorbellKicker>>,
    ) -> Result<Self, ShmError> {
        debug_assert!(capacity.is_power_of_two() && capacity >= crate::layout::MIN_RING_CAPACITY);
        debug_assert!((max_inline_packet_bytes as u64) <= capacity / 4);
        // SAFETY: `ctrl` is valid per constructor safety contract; project only individual
        // `AtomicU64` fields via `addr_of!` without ever forming `&QueuePairControl` (C5 fix).
        let (head, tail, prod_seq) = unsafe {
            match direction {
                RingDirection::Cmd => (
                    (*addr_of!((*ctrl).cmd_head)).load(Ordering::Acquire),
                    (*addr_of!((*ctrl).cmd_tail)).load(Ordering::Acquire),
                    (*addr_of!((*ctrl).produced_cmd_seq)).load(Ordering::Acquire),
                ),
                RingDirection::Comp => (
                    (*addr_of!((*ctrl).comp_head)).load(Ordering::Acquire),
                    (*addr_of!((*ctrl).comp_tail)).load(Ordering::Acquire),
                    (*addr_of!((*ctrl).produced_comp_seq)).load(Ordering::Acquire),
                ),
            }
        };
        if (head & 7) != 0 || (tail & 7) != 0 {
            return Err(ShmError::Fault(ShmFault::CorruptCursor));
        }
        Ok(Self {
            _keepalive: keepalive,
            ctrl,
            buf_base,
            capacity,
            mask: capacity - 1,
            max_inline_packet_bytes,
            queue_id,
            direction,
            local_head: head,
            cached_tail: tail,
            next_seq: prod_seq.wrapping_add(1).max(1),
            doorbell_cfg,
            kicker,
            verify_crc: false,
        })
    }

    pub fn set_crc_enabled(&mut self, enabled: bool) {
        self.verify_crc = enabled;
    }

    #[inline]
    pub fn queue_id(&self) -> u32 {
        self.queue_id
    }

    #[inline]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    #[inline]
    pub fn max_inline_packet_bytes(&self) -> u32 {
        self.max_inline_packet_bytes
    }

    /// Allocates and returns the next monotonic per-queue `seq_id` (`>= 1`).
    #[inline]
    pub fn alloc_seq(&mut self) -> u64 {
        let s = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        s
    }

    /// Reads the consumer's `consumed_cmd_seq` (or `consumed_comp_seq`) with `Acquire` ordering.
    #[inline]
    pub fn consumed_seq(&self) -> u64 {
        // SAFETY: `self.ctrl` is valid for lifetime of `self._keepalive`; project atomic field only.
        unsafe {
            match self.direction {
                RingDirection::Cmd => {
                    (*addr_of!((*self.ctrl).consumed_cmd_seq)).load(Ordering::Acquire)
                }
                RingDirection::Comp => {
                    (*addr_of!((*self.ctrl).consumed_comp_seq)).load(Ordering::Acquire)
                }
            }
        }
    }

    /// # Safety
    /// `ctrl` must remain valid for the returned lifetime `'a`.
    #[inline]
    unsafe fn ctrl_atomics<'a>(
        ctrl: *const QueuePairControl,
        direction: RingDirection,
    ) -> (
        &'a AtomicU64,
        &'a AtomicU64,
        &'a AtomicU64,
        &'a AtomicU32,
        &'a AtomicU32,
        &'a AtomicU64,
    ) {
        // SAFETY: Caller guarantees `ctrl` is valid for `'a`; project individual atomic fields
        // via `addr_of!` without ever creating `&QueuePairControl` over MAP_SHARED (C5 fix).
        unsafe {
            match direction {
                RingDirection::Cmd => (
                    &*addr_of!((*ctrl).cmd_head),
                    &*addr_of!((*ctrl).cmd_tail),
                    &*addr_of!((*ctrl).produced_cmd_seq),
                    &*addr_of!((*ctrl).cmd_prod_state),
                    &*addr_of!((*ctrl).cmd_cons_state),
                    &*addr_of!((*ctrl).cmd_doorbell_kicks),
                ),
                RingDirection::Comp => (
                    &*addr_of!((*ctrl).comp_head),
                    &*addr_of!((*ctrl).comp_tail),
                    &*addr_of!((*ctrl).produced_comp_seq),
                    &*addr_of!((*ctrl).comp_prod_state),
                    &*addr_of!((*ctrl).comp_cons_state),
                    &*addr_of!((*ctrl).comp_doorbell_kicks),
                ),
            }
        }
    }

    /// Attempts a non-blocking lock-free SPSC enqueue.
    /// Returns `Ok(true)` if enqueued, `Ok(false)` if ring currently lacks space, or `Err` on invalid packet.
    pub fn try_push(
        &mut self,
        opcode: u16,
        flags: u16,
        seq_id: u64,
        context_id: u64,
        payload: &[u8],
    ) -> Result<bool, ShmError> {
        if opcode == OP_NOP_PAD {
            return Err(ShmError::InvalidPacket(
                "OP_NOP_PAD cannot be pushed directly".into(),
            ));
        }
        if (flags & FLAG_COMPRESSED) != 0 {
            return Err(ShmError::InvalidPacket(
                "FLAG_COMPRESSED is forbidden on SHM rings".into(),
            ));
        }
        let payload_len = u32::try_from(payload.len())
            .map_err(|_| ShmError::InvalidPacket("payload exceeds u32".into()))?;
        let aligned_size = align_up_8_u64(HeliosPacketHeader::SIZE as u64 + payload_len as u64);
        if aligned_size > self.max_inline_packet_bytes as u64 {
            return Err(ShmError::PacketTooLarge {
                size: aligned_size,
                max: self.max_inline_packet_bytes as u64,
            });
        }

        if (self.local_head & 7) != 0 {
            return Err(ShmError::Fault(ShmFault::CorruptCursor));
        }

        let off = (self.local_head & self.mask) as usize;
        let rem = self.capacity - off as u64;
        let wraps = (off as u64) + aligned_size > self.capacity;
        let needed = if wraps {
            rem + aligned_size
        } else {
            aligned_size
        };

        // SAFETY: `self.ctrl` stays valid for the lifetime of `self._keepalive`.
        let (head_a, tail_a, prod_seq_a, _prod_state_a, cons_state_a, kicks_a) =
            unsafe { Self::ctrl_atomics(self.ctrl, self.direction) };

        let used = self.local_head.wrapping_sub(self.cached_tail);
        if used > self.capacity || (self.capacity - used) < needed {
            self.cached_tail = tail_a.load(Ordering::Acquire);
            let used2 = self.local_head.wrapping_sub(self.cached_tail);
            if used2 > self.capacity {
                return Err(ShmError::Fault(ShmFault::CorruptCursor));
            }
            if (self.capacity - used2) < needed {
                return Ok(false);
            }
        }

        let crc = if self.verify_crc { crc32c(payload) } else { 0 };
        let hdr = HeliosPacketHeader::new_shm(opcode, flags, seq_id, context_id, payload_len, crc);
        let hdr_bytes = hdr.to_le_bytes();
        let pad_bytes =
            (aligned_size - (HeliosPacketHeader::SIZE as u64 + payload_len as u64)) as usize;

        if wraps {
            // Write 8-byte OP_NOP_PAD wrap-around sentinel at `off`.
            let mut pad_sentinel = [0u8; 8];
            pad_sentinel[0..4].copy_from_slice(&(rem as u32).to_le_bytes());
            // bytes 4..6 = OP_NOP_PAD (0x0000), bytes 6..8 = flags (0x0000)
            // SAFETY: `off` is 8-byte aligned and `rem >= 8`; `free >= rem + aligned_size`
            // proves `[off .. capacity)` and `[0 .. aligned_size)` are disjoint from unread data.
            unsafe {
                volatile_copy_in(self.buf_base.add(off), &pad_sentinel);
                volatile_copy_in(self.buf_base, &hdr_bytes);
                volatile_copy_in(self.buf_base.add(HeliosPacketHeader::SIZE), payload);
                volatile_zero_bytes(
                    self.buf_base.add(HeliosPacketHeader::SIZE + payload.len()),
                    pad_bytes,
                );
            }
        } else {
            // SAFETY: `off + aligned_size <= capacity` and `free >= aligned_size` proves
            // exclusive producer ownership of `[off .. off + aligned_size)`.
            unsafe {
                let dst = self.buf_base.add(off);
                volatile_copy_in(dst, &hdr_bytes);
                volatile_copy_in(dst.add(HeliosPacketHeader::SIZE), payload);
                volatile_zero_bytes(dst.add(HeliosPacketHeader::SIZE + payload.len()), pad_bytes);
            }
        }

        let new_head = self.local_head.wrapping_add(needed);
        self.local_head = new_head;
        if seq_id != 0 {
            prod_seq_a.store(seq_id, Ordering::Relaxed);
        }
        // Flush x86 Write-Combining buffers (e.g. PCIe BAR2 `resource2_wc` COHERENT_SHM + ring
        // payload writes) before publishing `head_a`, and flush again immediately after storing
        // `head_a` so `SpinPoll` mode (where `notify_consumer_if_sleeping` emits no SeqCst fence)
        // never stalls with `head_a` trapped inside x86 WC fill buffers.
        crate::wc_store_fence();
        // Single Release publish orders all ring writes and `prod_seq` before consumer Acquire load.
        head_a.store(new_head, Ordering::Release);
        crate::wc_store_fence();

        notify_consumer_if_sleeping(
            cons_state_a,
            kicks_a,
            self.doorbell_cfg.mode,
            self.queue_id,
            self.kicker.as_deref(),
        );
        Ok(true)
    }

    /// Blocking enqueue with symmetric Dekker full-ring backpressure (`prod_state == WAITING_FOR_SPACE`).
    pub fn push_blocking(
        &mut self,
        opcode: u16,
        flags: u16,
        seq_id: u64,
        context_id: u64,
        payload: &[u8],
        timeout: Option<Duration>,
    ) -> Result<(), ShmError> {
        loop {
            if self.try_push(opcode, flags, seq_id, context_id, payload)? {
                return Ok(());
            }
            let aligned_size =
                align_up_8_u64(HeliosPacketHeader::SIZE as u64 + payload.len() as u64);
            if (self.local_head & 7) != 0 {
                return Err(ShmError::Fault(ShmFault::CorruptCursor));
            }

            let off = (self.local_head & self.mask) as usize;
            let needed = if (off as u64) + aligned_size > self.capacity {
                (self.capacity - off as u64) + aligned_size
            } else {
                aligned_size
            };
            // SAFETY: `self.ctrl` stays valid for the lifetime of `self._keepalive`.
            let (_, tail_a, _, prod_state_a, _, _) =
                unsafe { Self::ctrl_atomics(self.ctrl, self.direction) };
            if !wait_for_space(
                tail_a,
                self.local_head,
                self.capacity,
                needed,
                prod_state_a,
                &self.doorbell_cfg,
                self.queue_id,
                self.kicker.as_deref(),
                timeout,
            ) {
                return Err(ShmError::Timeout);
            }
            self.cached_tail = tail_a.load(Ordering::Acquire);
        }
    }
}

/// Owned, host-private copy of a validated packet popped from an SPSC ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPacket {
    pub header: HeliosPacketHeader,
    pub payload_range: core::ops::Range<usize>,
}

/// Lock-free SPSC consumer enforcing strict **Copy-Before-Validate** TOCTOU safety (Spec 02 §9).
pub struct RingConsumer {
    _keepalive: Arc<dyn Send + Sync>,
    ctrl: *const QueuePairControl,
    buf_base: *const u8,
    capacity: u64,
    mask: u64,
    max_inline_packet_bytes: u32,
    queue_id: u32,
    direction: RingDirection,
    local_tail: u64,
    doorbell_cfg: DoorbellConfig,
    kicker: Option<Arc<dyn DoorbellKicker>>,
    enforce_crc: bool,
}

// SAFETY: `RingConsumer` holds exclusive SPSC consumer ownership of one ring direction and keeps
// the underlying SHM mapping alive via `_keepalive`.
unsafe impl Send for RingConsumer {}

impl RingConsumer {
    /// # Safety
    /// - `ctrl` must point to a valid, 64-byte-aligned `QueuePairControl` kept alive by `keepalive`.
    /// - `buf_base` must point to a valid readable SHM slice of `capacity` bytes (power of two >= 65536).
    /// - Caller must guarantee strictly one `RingConsumer` exists for this `(queue_id, direction)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn new(
        keepalive: Arc<dyn Send + Sync>,
        ctrl: *const QueuePairControl,
        buf_base: *const u8,
        capacity: u64,
        max_inline_packet_bytes: u32,
        queue_id: u32,
        direction: RingDirection,
        doorbell_cfg: DoorbellConfig,
        kicker: Option<Arc<dyn DoorbellKicker>>,
    ) -> Result<Self, ShmError> {
        debug_assert!(capacity.is_power_of_two() && capacity >= crate::layout::MIN_RING_CAPACITY);
        // SAFETY: `ctrl` is valid per constructor safety contract; project atomic field only (C5).
        let tail = unsafe {
            match direction {
                RingDirection::Cmd => (*addr_of!((*ctrl).cmd_tail)).load(Ordering::Acquire),
                RingDirection::Comp => (*addr_of!((*ctrl).comp_tail)).load(Ordering::Acquire),
            }
        };
        // L1 fix: enforce 8-byte alignment of initial tail cursor so `capacity - off >= 8`.
        if (tail & 7) != 0 {
            return Err(ShmError::Fault(ShmFault::CorruptCursor));
        }
        Ok(Self {
            _keepalive: keepalive,
            ctrl,
            buf_base,
            capacity,
            mask: capacity - 1,
            max_inline_packet_bytes,
            queue_id,
            direction,
            local_tail: tail,
            doorbell_cfg,
            kicker,
            enforce_crc: false,
        })
    }

    pub fn set_enforce_crc(&mut self, enforce: bool) {
        self.enforce_crc = enforce;
    }

    #[inline]
    pub fn queue_id(&self) -> u32 {
        self.queue_id
    }

    #[inline]
    pub fn local_tail(&self) -> u64 {
        self.local_tail
    }

    /// Returns the consumer's current adaptive spin/sleep [`DoorbellConfig`].
    #[inline]
    pub fn doorbell_config(&self) -> DoorbellConfig {
        self.doorbell_cfg
    }

    /// Updates the consumer's adaptive spin/sleep [`DoorbellConfig`] (e.g., host queue workers
    /// switching between active burst polling and low-CPU idle decay).
    #[inline]
    pub fn set_doorbell_config(&mut self, cfg: DoorbellConfig) {
        self.doorbell_cfg = cfg;
    }

    /// Resynchronizes this consumer's `local_tail` and shared `tail` to the current `head`
    /// (snapping any corrupt unaligned `head` forward to an 8-byte boundary), dropping any
    /// corrupt/unconsumed bytes and waking a space-waiting producer so a single faulted queue
    /// in a multi-queue brokered VM can self-heal without poisoning sibling queues.
    pub fn resync_drop_pending(&mut self) {
        // SAFETY: `self.ctrl` is valid for lifetime of `self._keepalive`; project atomic fields only.
        let (head_a, tail_a, _, prod_state_a, _, _) =
            unsafe { RingProducer::ctrl_atomics(self.ctrl, self.direction) };
        let mut raw_head = head_a.load(Ordering::Acquire);
        let aligned_head = loop {
            let aligned = align_up_8_u64(raw_head);
            if aligned == raw_head {
                break aligned;
            }
            match head_a.compare_exchange(raw_head, aligned, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break aligned,
                Err(actual) => raw_head = actual,
            }
        };
        self.local_tail = aligned_head;
        tail_a.store(aligned_head, Ordering::Release);
        crate::wc_store_fence();
        notify_producer_if_waiting(
            prod_state_a,
            self.doorbell_cfg.mode,
            self.queue_id,
            self.kicker.as_deref(),
        );
    }

    /// Publishes `consumed_cmd_seq` (or `consumed_comp_seq`) with `Release` ordering so the
    /// peer knows async commands up to `seq` have been decoded & dispatched.
    #[inline]
    pub fn publish_consumed_seq(&self, seq: u64) {
        // SAFETY: `self.ctrl` is valid for lifetime of `self._keepalive`; project atomic field only.
        unsafe {
            match self.direction {
                RingDirection::Cmd => {
                    (*addr_of!((*self.ctrl).consumed_cmd_seq)).store(seq, Ordering::Release)
                }
                RingDirection::Comp => {
                    (*addr_of!((*self.ctrl).consumed_comp_seq)).store(seq, Ordering::Release)
                }
            }
        }
        crate::wc_store_fence();
    }

    /// # Safety
    /// `ctrl` must remain valid for the returned lifetime `'a`.
    #[inline]
    unsafe fn ctrl_atomics<'a>(
        ctrl: *const QueuePairControl,
        direction: RingDirection,
    ) -> (&'a AtomicU64, &'a AtomicU64, &'a AtomicU32, &'a AtomicU32) {
        // SAFETY: Caller guarantees `ctrl` is valid for `'a`; project individual atomic fields
        // via `addr_of!` without ever creating `&QueuePairControl` over MAP_SHARED (C5 fix).
        unsafe {
            match direction {
                RingDirection::Cmd => (
                    &*addr_of!((*ctrl).cmd_head),
                    &*addr_of!((*ctrl).cmd_tail),
                    &*addr_of!((*ctrl).cmd_prod_state),
                    &*addr_of!((*ctrl).cmd_cons_state),
                ),
                RingDirection::Comp => (
                    &*addr_of!((*ctrl).comp_head),
                    &*addr_of!((*ctrl).comp_tail),
                    &*addr_of!((*ctrl).comp_prod_state),
                    &*addr_of!((*ctrl).comp_cons_state),
                ),
            }
        }
    }

    /// Non-blocking single-packet copy-out into caller-owned private buffer `out_buf`.
    ///
    /// Enforces Spec 02 §9.1 Steps 1–4 & 6:
    /// - Reads `head` ONCE (`Acquire`), checks `used <= capacity`.
    /// - Copies 8-byte prefix ONCE into stack-private `[u8; 8]`, NEVER re-fetching those 8 bytes.
    /// - Validates `OP_NOP_PAD` or `total_len` strictly from private stack copy.
    /// - Copies bytes `8..total_len` ONCE into `out_buf` before parsing/validating `payload_len` and `crc32c`.
    /// - Publishes `tail` (`Release`) and wakes producer if `WAITING_FOR_SPACE`.
    pub fn try_pop(
        &mut self,
        out_buf: &mut Vec<u8>,
    ) -> Result<Option<HeliosPacketHeader>, ShmFault> {
        loop {
            // L1 fix: guarantee 8-byte alignment of `local_tail` before computing `off` and `rem`.
            if (self.local_tail & 7) != 0 {
                return Err(ShmFault::CorruptCursor);
            }
            // SAFETY: `self.ctrl` stays valid for the lifetime of `self._keepalive`.
            let (head_a, tail_a, prod_state_a, _) =
                unsafe { Self::ctrl_atomics(self.ctrl, self.direction) };
            let obs_head = head_a.load(Ordering::Acquire);
            let used = obs_head.wrapping_sub(self.local_tail);
            if used == 0 {
                return Ok(None);
            }
            if used > self.capacity {
                return Err(ShmFault::CorruptCursor);
            }

            let off = (self.local_tail & self.mask) as usize;
            let rem = self.capacity - off as u64;
            debug_assert!(rem >= 8);

            // Step 2: Single volatile copy of 8-byte prefix into private stack array.
            let mut prefix = [0u8; 8];
            // SAFETY: `off` is within `0..capacity` and `rem = capacity - off >= 8`.
            unsafe {
                volatile_copy_out(self.buf_base.add(off), &mut prefix);
            }
            let total_len = u32::from_le_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]);
            let opcode = u16::from_le_bytes([prefix[4], prefix[5]]);
            let flags = u16::from_le_bytes([prefix[6], prefix[7]]);

            if opcode == OP_NOP_PAD {
                if flags != 0 || (total_len as u64) != rem || (total_len as u64) > used {
                    return Err(ShmFault::InvalidPadSentinel);
                }
                self.local_tail = self.local_tail.wrapping_add(total_len as u64);
                tail_a.store(self.local_tail, Ordering::Release);
                crate::wc_store_fence();
                notify_producer_if_waiting(
                    prod_state_a,
                    self.doorbell_cfg.mode,
                    self.queue_id,
                    self.kicker.as_deref(),
                );
                continue;
            }

            // Step 3: Validate `total_len` strictly from private stack copy.
            let total_u64 = total_len as u64;
            if total_len < HeliosPacketHeader::SIZE as u32
                || total_len > self.max_inline_packet_bytes
                || (total_len & 7) != 0
                || total_u64 > used
                || (off as u64) + total_u64 > self.capacity
            {
                return Err(ShmFault::MalformedPacket);
            }

            // Step 4: Copy bytes `8..total_len` ONCE directly into `out_buf`'s spare capacity
            // (eliminates redundant zero-fill `memset` before volatile copy-out).
            let total_usize = total_len as usize;
            out_buf.clear();
            out_buf.reserve(total_usize);
            // SAFETY: `out_buf` has capacity >= `total_usize >= 32`; bytes `0..8` are filled from
            // `prefix` and bytes `8..total_usize` are unconditionally filled from validated SHM
            // range `[off + 8 .. off + total_usize)` before calling `set_len(total_usize)`.
            unsafe {
                let dst = out_buf.as_mut_ptr();
                core::ptr::copy_nonoverlapping(prefix.as_ptr(), dst, 8);
                volatile_copy_out_raw(self.buf_base.add(off + 8), dst.add(8), total_usize - 8);
                out_buf.set_len(total_usize);
            }

            // Advance and publish tail BEFORE downstream decoding so producer can reuse ring space
            // while host operates exclusively on `out_buf`. Flush WC store buffers immediately so
            // `SpinPoll` mode never leaves `tail_a` trapped in x86 WC fill buffers.
            self.local_tail = self.local_tail.wrapping_add(total_u64);
            tail_a.store(self.local_tail, Ordering::Release);
            crate::wc_store_fence();
            notify_producer_if_waiting(
                prod_state_a,
                self.doorbell_cfg.mode,
                self.queue_id,
                self.kicker.as_deref(),
            );

            // Parse full 32-byte header strictly from private `out_buf`.
            let hdr_arr: &[u8; 32] = out_buf[0..32]
                .try_into()
                .map_err(|_| ShmFault::MalformedPacket)?;
            let header = HeliosPacketHeader::from_le_bytes(hdr_arr);

            // Checked u64 arithmetic prevents u32 overflow on `32 + payload_len`.
            let expected_total =
                align_up_8_u64(HeliosPacketHeader::SIZE as u64 + header.payload_len as u64);
            if expected_total != header.total_len as u64 {
                return Err(ShmFault::MalformedPacket);
            }
            if (header.flags & FLAG_COMPRESSED) != 0 {
                return Err(ShmFault::ForbiddenCompressedOnShm);
            }
            let payload_end = HeliosPacketHeader::SIZE + header.payload_len as usize;
            if payload_end > out_buf.len() {
                return Err(ShmFault::MalformedPacket);
            }
            if header.crc32c != 0 || self.enforce_crc {
                let actual = crc32c(&out_buf[HeliosPacketHeader::SIZE..payload_end]);
                if actual != header.crc32c {
                    return Err(ShmFault::CrcMismatch {
                        expected: header.crc32c,
                        actual,
                    });
                }
            }
            // Trim trailing 0..7 alignment padding so `out_buf[32..]` is exact payload bytes.
            out_buf.truncate(payload_end);
            return Ok(Some(header));
        }
    }

    /// Blocking pop using the adaptive spin-then-sleep Dekker doorbell.
    /// Returns `Ok(Some(header))` on packet, `Ok(None)` on timeout, or `Err(ShmFault)` on corruption.
    pub fn pop_blocking(
        &mut self,
        out_buf: &mut Vec<u8>,
        timeout: Option<Duration>,
    ) -> Result<Option<HeliosPacketHeader>, ShmFault> {
        if let Some(hdr) = self.try_pop(out_buf)? {
            return Ok(Some(hdr));
        }
        // SAFETY: `self.ctrl` stays valid for the lifetime of `self._keepalive`.
        let (head_a, _, _, cons_state_a) = unsafe { Self::ctrl_atomics(self.ctrl, self.direction) };
        if !wait_for_data(
            head_a,
            self.local_tail,
            cons_state_a,
            &self.doorbell_cfg,
            self.queue_id,
            self.kicker.as_deref(),
            timeout,
        ) {
            return Ok(None);
        }
        self.try_pop(out_buf)
    }
}
