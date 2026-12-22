//! OS shared-memory mapping (`ShmRegion`), cross-OS single-owner SHM lock (`ShmOwnerLock`),
//! and aliasing-safe Host/Guest session lifecycles (`ShmHostSession` / `ShmGuestSession`)
//! enforcing strict single-SPSC queue ownership and host-private cached geometry
//! (Spec 02 §2.2, §3.1, §7.2; C5 & C6 fixes).

mod backing;
mod guest_session;
pub mod helios_shm_win;
mod host_session;

pub use backing::{ShmOwnerLock, ShmRegion};
pub use guest_session::ShmGuestSession;
#[cfg(target_os = "windows")]
pub use helios_shm_win::probe_windows_helios_shm_driver;
pub use helios_shm_win::{
    HeliosShmInfo, HeliosShmMapResp, HELIOS_SHM_CACHE_WB, HELIOS_SHM_CACHE_WC,
    HELIOS_SHM_DRIVER_MAGIC, HELIOS_SHM_DRIVER_VERSION, HELIOS_SHM_WIN_DEVICE_PATH,
    IOCTL_HELIOS_SHM_GET_INFO, IOCTL_HELIOS_SHM_MAP, IOCTL_HELIOS_SHM_UNMAP,
    MIN_HELIOS_SHM_BAR2_SIZE,
};
pub use host_session::ShmHostSession;

use crate::arena::{BulkArenaConsumer, BulkArenaProducer};
use crate::ring::{RingConsumer, RingProducer};
use core::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static EPOCH_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Generates a non-zero `session_epoch` unique across `helios-host` restarts and re-registrations.
pub fn generate_unique_session_epoch() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = (std::process::id() as u64).rotate_left(32);
    let seq = EPOCH_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mixed = nanos ^ pid ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    if mixed == 0 {
        seq.max(1)
    } else {
        mixed
    }
}

// ---------------------------------------------------------------------------
// Per-Queue SPSC Channel Bundles
// ---------------------------------------------------------------------------

pub struct HostQueueChannel {
    pub queue_id: u32,
    pub cmd_rx: RingConsumer,
    pub comp_tx: RingProducer,
    pub bulk_rx: Option<BulkArenaConsumer>,
    pub bulk_tx: Option<BulkArenaProducer>,
}

pub struct GuestQueueChannel {
    pub queue_id: u32,
    pub cmd_tx: RingProducer,
    pub comp_rx: RingConsumer,
    pub bulk_tx: Option<BulkArenaProducer>,
    pub bulk_rx: Option<BulkArenaConsumer>,
}
