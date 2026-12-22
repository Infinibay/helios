//! Per-queue lock-free SPSC circular Bulk Data Arena (`G2H` upload & `H2G` readback)
//! with mandatory `obs_head` cursor-underflow guard and single copy-out TOCTOU protection
//! (Spec 02 §5 & §9.1 Step 5).

use crate::layout::{BulkArenaRef, BulkSubArenaControl};
use crate::ring::{volatile_copy_in, volatile_copy_out_raw};
use crate::{align_up_64_u64, ShmError, ShmFault};
use core::ptr::addr_of;
use core::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Lock-free SPSC Bulk Data Arena producer (Guest for `G2H`, Host for `H2G`).
pub struct BulkArenaProducer {
    _keepalive: Arc<dyn Send + Sync>,
    ctrl: *const BulkSubArenaControl,
    buf_base: *mut u8,
    capacity: u64,
    max_slice_len: u32,
    local_head: u64,
    cached_tail: u64,
}

// SAFETY: `BulkArenaProducer` holds exclusive SPSC producer ownership over one sub-arena
// and keeps the underlying SHM mapping alive via `_keepalive`.
unsafe impl Send for BulkArenaProducer {}

impl BulkArenaProducer {
    /// # Safety
    /// - `ctrl` must point to a valid, 64-byte-aligned `BulkSubArenaControl` kept alive by `keepalive`.
    /// - `buf_base` must point to a valid read/write SHM slice of `capacity` bytes (multiple of 4096, >= 8192).
    /// - Caller must guarantee strictly one `BulkArenaProducer` exists for this sub-arena.
    pub(crate) unsafe fn new(
        keepalive: Arc<dyn Send + Sync>,
        ctrl: *const BulkSubArenaControl,
        buf_base: *mut u8,
        capacity: u64,
    ) -> Self {
        debug_assert!(capacity >= 8192 && capacity.is_multiple_of(4096));
        // SAFETY: `ctrl` is valid per constructor safety contract; project only individual
        // `AtomicU64` fields via `addr_of!` without ever forming `&BulkSubArenaControl` (C5 fix).
        let (head, tail) = unsafe {
            (
                (*addr_of!((*ctrl).head)).load(Ordering::Acquire),
                (*addr_of!((*ctrl).tail)).load(Ordering::Acquire),
            )
        };
        Self {
            _keepalive: keepalive,
            ctrl,
            buf_base,
            capacity,
            max_slice_len: (capacity / 2).min(u32::MAX as u64) as u32,
            local_head: head,
            cached_tail: tail,
        }
    }

    #[inline]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    #[inline]
    pub fn max_slice_len(&self) -> u32 {
        self.max_slice_len
    }

    /// Attempts a non-blocking SPSC bulk write, returning `Ok(Some(BulkArenaRef))` on success,
    /// `Ok(None)` if insufficient space right now, or `Err` if `data` is empty or `> capacity / 2`.
    pub fn try_write(&mut self, data: &[u8]) -> Result<Option<BulkArenaRef>, ShmError> {
        if data.is_empty() {
            return Err(ShmError::InvalidPacket(
                "BulkArenaRef cannot be empty".into(),
            ));
        }
        let len_u32 = u32::try_from(data.len())
            .map_err(|_| ShmError::InvalidPacket("bulk slice exceeds u32".into()))?;
        if len_u32 > self.max_slice_len {
            return Err(ShmError::PacketTooLarge {
                size: data.len() as u64,
                max: self.max_slice_len as u64,
            });
        }

        let alloc_len = align_up_64_u64(len_u32 as u64);
        let off = self.local_head % self.capacity;
        let wraps = off + alloc_len > self.capacity;
        let (write_off, needed) = if wraps {
            let rem = self.capacity - off;
            (0u64, rem + alloc_len)
        } else {
            (off, alloc_len)
        };

        // SAFETY: `self.ctrl` is valid for lifetime of `self._keepalive`; project atomic fields only.
        let (head_a, tail_a) =
            unsafe { (&*addr_of!((*self.ctrl).head), &*addr_of!((*self.ctrl).tail)) };
        let used = self.local_head.wrapping_sub(self.cached_tail);
        if used > self.capacity || (self.capacity - used) < needed {
            self.cached_tail = tail_a.load(Ordering::Acquire);
            let used2 = self.local_head.wrapping_sub(self.cached_tail);
            if used2 > self.capacity {
                return Err(ShmError::Fault(ShmFault::CorruptArenaCursor));
            }
            if (self.capacity - used2) < needed {
                return Ok(None);
            }
        }

        // SAFETY: `write_off + data.len() <= capacity` and `free >= needed` proves exclusive
        // producer ownership over `[write_off .. write_off + alloc_len)`.
        unsafe {
            volatile_copy_in(self.buf_base.add(write_off as usize), data);
        }

        let new_head = self.local_head.wrapping_add(needed);
        let epoch = (new_head / self.capacity) as u16;
        self.local_head = new_head;
        crate::wc_store_fence();
        head_a.store(new_head, Ordering::Release);
        crate::wc_store_fence();

        Ok(Some(BulkArenaRef {
            offset: write_off,
            len: len_u32,
            arena_epoch: epoch,
            flags: 0,
        }))
    }

    /// Blocking write spinning briefly and yielding until space is freed or `timeout` elapses.
    pub fn write_blocking(
        &mut self,
        data: &[u8],
        timeout: Option<Duration>,
    ) -> Result<BulkArenaRef, ShmError> {
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if let Some(arena_ref) = self.try_write(data)? {
                return Ok(arena_ref);
            }
            if let Some(t) = timeout {
                if start.elapsed() >= t {
                    return Err(ShmError::Timeout);
                }
            }
            if spins < 256 {
                core::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }
}

/// Lock-free SPSC Bulk Data Arena consumer (Host for `G2H`, Guest for `H2G`).
/// Enforces Spec 02 §5.4 & §9.1 Step 5 mandatory `obs_head` + `advance_bytes <= used` underflow guard.
pub struct BulkArenaConsumer {
    _keepalive: Arc<dyn Send + Sync>,
    ctrl: *const BulkSubArenaControl,
    buf_base: *const u8,
    capacity: u64,
    max_slice_len: u32,
    local_tail: u64,
}

// SAFETY: `BulkArenaConsumer` holds exclusive SPSC consumer ownership over one sub-arena
// and keeps the underlying SHM mapping alive via `_keepalive`.
unsafe impl Send for BulkArenaConsumer {}

impl BulkArenaConsumer {
    /// # Safety
    /// - `ctrl` must point to a valid, 64-byte-aligned `BulkSubArenaControl` kept alive by `keepalive`.
    /// - `buf_base` must point to a valid readable SHM slice of `capacity` bytes (multiple of 4096, >= 8192).
    /// - Caller must guarantee strictly one `BulkArenaConsumer` exists for this sub-arena.
    pub(crate) unsafe fn new(
        keepalive: Arc<dyn Send + Sync>,
        ctrl: *const BulkSubArenaControl,
        buf_base: *const u8,
        capacity: u64,
    ) -> Self {
        debug_assert!(capacity >= 8192 && capacity.is_multiple_of(4096));
        // SAFETY: `ctrl` is valid per constructor safety contract; project atomic field only (C5).
        let tail = unsafe { (*addr_of!((*ctrl).tail)).load(Ordering::Acquire) };
        Self {
            _keepalive: keepalive,
            ctrl,
            buf_base,
            capacity,
            max_slice_len: (capacity / 2).min(u32::MAX as u64) as u32,
            local_tail: tail,
        }
    }

    #[inline]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    #[inline]
    pub fn local_tail(&self) -> u64 {
        self.local_tail
    }

    /// Resynchronizes this bulk consumer's `local_tail` and shared `tail` to the current `head`,
    /// discarding unread slices after a per-queue fault in multi-queue mode.
    pub fn resync_drop_pending(&mut self) {
        // SAFETY: `self.ctrl` is valid for lifetime of `self._keepalive`; project atomic fields only.
        let (head_a, tail_a) =
            unsafe { (&*addr_of!((*self.ctrl).head), &*addr_of!((*self.ctrl).tail)) };
        let obs_head = head_a.load(Ordering::Acquire);
        self.local_tail = obs_head;
        tail_a.store(obs_head, Ordering::Release);
        crate::wc_store_fence();
    }

    /// Validates `arena_ref` (parsed from host-private memory!) against `obs_head` and FIFO
    /// `local_tail`, copies `arena_ref.len` bytes ONCE into `out_buf`, and advances `tail`.
    pub fn read_copy_out(
        &mut self,
        arena_ref: &BulkArenaRef,
        out_buf: &mut Vec<u8>,
    ) -> Result<(), ShmFault> {
        if arena_ref.flags != 0 {
            return Err(ShmFault::InvalidArenaRef);
        }
        if arena_ref.len == 0 || arena_ref.len > self.max_slice_len {
            return Err(ShmFault::InvalidArenaRef);
        }
        if arena_ref.offset & 63 != 0 {
            return Err(ShmFault::InvalidArenaRef);
        }
        let alloc_len = align_up_64_u64(arena_ref.len as u64);
        let end_off = arena_ref
            .offset
            .checked_add(alloc_len)
            .ok_or(ShmFault::InvalidArenaRef)?;
        if end_off > self.capacity {
            return Err(ShmFault::InvalidArenaRef);
        }

        // Step 1: Snapshot `obs_head` ONCE with Acquire ordering and check `used <= capacity`.
        // SAFETY: `self.ctrl` is valid for lifetime of `self._keepalive`; project atomic fields only (C5).
        let (head_a, tail_a) =
            unsafe { (&*addr_of!((*self.ctrl).head), &*addr_of!((*self.ctrl).tail)) };
        let obs_head = head_a.load(Ordering::Acquire);
        let used = obs_head.wrapping_sub(self.local_tail);
        if used > self.capacity {
            return Err(ShmFault::CorruptArenaCursor);
        }

        // Step 2: Validate strict FIFO position (contiguous or legal wrap-to-0) and compute `advance_bytes`.
        let tail_off = self.local_tail % self.capacity;
        let advance_bytes = if arena_ref.offset == tail_off {
            alloc_len
        } else if arena_ref.offset == 0 && tail_off + alloc_len > self.capacity {
            (self.capacity - tail_off) + alloc_len
        } else {
            return Err(ShmFault::InvalidArenaRef);
        };

        // Step 3 (CRITICAL UNDERFLOW GUARD): `advance_bytes <= used` BEFORE copy or advancing tail!
        if advance_bytes > used {
            return Err(ShmFault::InvalidArenaRef);
        }

        // Step 3b (L2 fix): Verify `arena_epoch` matches expected FIFO wrap epoch.
        let new_tail = self.local_tail.wrapping_add(advance_bytes);
        let expected_epoch = (new_tail / self.capacity) as u16;
        if arena_ref.arena_epoch != expected_epoch {
            return Err(ShmFault::InvalidArenaRef);
        }

        // Step 4: Single volatile copy-out directly into `out_buf` spare capacity (no zero-fill).
        let copy_len = arena_ref.len as usize;
        out_buf.clear();
        out_buf.reserve(copy_len);
        // SAFETY: `arena_ref.offset + copy_len <= end_off <= self.capacity` verified above,
        // `obs_head` Acquire load synchronizes with producer's Release store, and every byte in
        // `0..copy_len` is unconditionally initialized before calling `set_len(copy_len)`.
        unsafe {
            volatile_copy_out_raw(
                self.buf_base.add(arena_ref.offset as usize),
                out_buf.as_mut_ptr(),
                copy_len,
            );
            out_buf.set_len(copy_len);
        }

        // Step 5: Advance host-private `local_tail` and publish `tail` with Release ordering.
        self.local_tail = new_tail;
        tail_a.store(self.local_tail, Ordering::Release);
        crate::wc_store_fence();
        Ok(())
    }
}
