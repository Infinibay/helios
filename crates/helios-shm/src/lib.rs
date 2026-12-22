//! `helios-shm`: Lock-free cache-line-isolated SPSC SHM rings, Bulk Data Arena,
//! adaptive spin-then-sleep Dekker doorbells, and TOCTOU copy-before-validate primitives.

pub mod arena;
pub mod doorbell;
pub mod layout;
pub mod region;
pub mod ring;

#[cfg(test)]
mod tests;

pub use arena::{BulkArenaConsumer, BulkArenaProducer};
pub use doorbell::{sleep_high_res, DoorbellConfig, DoorbellKicker, DoorbellMode};
pub use layout::*;
pub use region::{
    GuestQueueChannel, HostQueueChannel, ShmGuestSession, ShmHostSession, ShmOwnerLock, ShmRegion,
};
pub use ring::{DecodedPacket, RingConsumer, RingDirection, RingProducer};

use thiserror::Error;

/// Security / protocol faults detected during TOCTOU-safe copy-out from untrusted SHM.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum ShmFault {
    #[error("SHM ring head/tail cursor corrupted (used > capacity)")]
    CorruptCursor,
    #[error("invalid OP_NOP_PAD wrap-around sentinel")]
    InvalidPadSentinel,
    #[error("malformed packet header or length")]
    MalformedPacket,
    #[error("FLAG_COMPRESSED is forbidden on SHM rings")]
    ForbiddenCompressedOnShm,
    #[error("CRC32C mismatch (expected {expected:#010x}, actual {actual:#010x})")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("Bulk Data Arena cursor corrupted (used > capacity)")]
    CorruptArenaCursor,
    #[error("invalid or out-of-order BulkArenaRef (or cursor underflow attempt)")]
    InvalidArenaRef,
}

/// Top-level error type for `helios-shm` setup and operations.
#[derive(Debug, Error)]
pub enum ShmError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid SHM configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid SHM superblock: {0}")]
    InvalidSuperblock(String),
    #[error("queue {0} already claimed by another SPSC owner")]
    QueueAlreadyClaimed(u32),
    #[error("invalid packet: {0}")]
    InvalidPacket(String),
    #[error("packet size {size} exceeds maximum {max}")]
    PacketTooLarge { size: u64, max: u64 },
    #[error("SHM operation timed out")]
    Timeout,
    #[error("unexpected SHM host state: {0}")]
    InvalidState(u32),
    #[error("SHM security/protocol fault: {0}")]
    Fault(#[from] ShmFault),
}

// ---------------------------------------------------------------------------
// Alignment Helpers
// ---------------------------------------------------------------------------

#[inline]
pub const fn align_up_8_u64(v: u64) -> u64 {
    (v + 7) & !7
}

#[inline]
pub const fn align_up_8(v: usize) -> usize {
    (v + 7) & !7
}

#[inline]
pub const fn align_up_64_u64(v: u64) -> u64 {
    (v + 63) & !63
}

#[inline]
pub const fn align_up_4096_u64(v: u64) -> u64 {
    (v + 4095) & !4095
}

#[inline]
pub const fn align_down_4096_u64(v: u64) -> u64 {
    v & !4095
}

#[inline]
pub const fn align_up_u64(v: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (v + (align - 1)) & !(align - 1)
}

/// Flushes x86 Write-Combining (WC) store buffers and orders all prior stores
/// (including `COHERENT_SHM` writes and ring/arena payloads) before or after an
/// atomic cursor publish on PCIe `resource2_wc` mappings.
/// No-op on non-x86 architectures where `Ordering::Release` already emits a store barrier.
#[inline]
pub fn wc_store_fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `sfence` is mandatory in the x86-64 baseline (SSE2).
    unsafe {
        core::arch::x86_64::_mm_sfence();
    }
    #[cfg(all(target_arch = "x86", target_feature = "sse"))]
    // SAFETY: `sfence` is available whenever SSE is enabled.
    unsafe {
        core::arch::x86::_mm_sfence();
    }
}

// ---------------------------------------------------------------------------
// Fast Table-Driven Castagnoli CRC32C (Polynomial 0x82F63B78, Zero External Deps)
// ---------------------------------------------------------------------------

const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Computes IEEE/iSCSI Castagnoli CRC32C over `bytes`.
#[inline]
pub fn crc32c(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}
