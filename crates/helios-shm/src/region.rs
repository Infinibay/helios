//! OS shared-memory mapping (`ShmRegion`) and safe Host/Guest session lifecycles
//! (`ShmHostSession` / `ShmGuestSession`) enforcing strict single-SPSC queue ownership
//! and host-private cached geometry (Spec 02 §2.2, §3.1, §7.2).

use crate::arena::{BulkArenaConsumer, BulkArenaProducer};
use crate::doorbell::{DoorbellConfig, DoorbellKicker, DoorbellMode};
use crate::layout::{
    BulkArenaHeader, ComputedShmGeometry, HostStatusBlock, QueuePairControl, QueueRingGeometry,
    ShmLayoutConfig, ShmSuperblock, BULK_ARENA_HEADER_SIZE, FEAT_BULK_ARENA, GUEST_OS_LINUX,
    GUEST_OS_UNKNOWN, GUEST_OS_WINDOWS, GUEST_STATE_ACTIVE, GUEST_STATE_NEGOTIATING,
    HELIOS_BULK_ARENA_MAGIC, HELIOS_PROTO_MAJOR, HELIOS_PROTO_VERSION, HELIOS_SHM_MAGIC,
    HOST_STATE_ACTIVE, HOST_STATE_INIT, HOST_STATE_READY, MAX_INLINE_PACKET_CAP, MAX_QUEUES,
    MIN_RING_CAPACITY, PAGE_SIZE, QUEUE_PAIR_CONTROL_STRIDE,
};
use crate::ring::{RingConsumer, RingDirection, RingProducer};
use crate::ShmError;
use core::sync::atomic::Ordering;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// OS Shared-Memory Mapping Backing (`ShmBacking` + `ShmRegion`)
// ---------------------------------------------------------------------------

struct ShmBacking {
    base: *mut u8,
    len: usize,
    #[cfg(unix)]
    _fd: Option<std::os::fd::OwnedFd>,
    #[cfg(target_os = "windows")]
    _mapping_handle: isize,
}

// SAFETY: `ShmBacking` owns an OS-level `MAP_SHARED` / `MapViewOfFile` mapping whose virtual
// address stays fixed until `Drop`; concurrent interior access is synchronized atomically
// by SPSC rings, Bulk Arenas, and `HostStatusBlock`.
unsafe impl Send for ShmBacking {}
// SAFETY: Shared references only lend atomic control structures or disjoint SPSC channels.
unsafe impl Sync for ShmBacking {}

impl Drop for ShmBacking {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            // SAFETY: `self.base` and `self.len` came from a successful `libc::mmap` call.
            unsafe {
                let _ = libc::munmap(self.base.cast::<libc::c_void>(), self.len);
            }
        }
        #[cfg(target_os = "windows")]
        {
            extern "system" {
                fn UnmapViewOfFile(lp_base_address: *const core::ffi::c_void) -> i32;
                fn CloseHandle(h_object: isize) -> i32;
            }
            // SAFETY: `self.base` and `self._mapping_handle` came from successful Win32 calls.
            unsafe {
                let _ = UnmapViewOfFile(self.base.cast());
                if self._mapping_handle != 0 {
                    let _ = CloseHandle(self._mapping_handle);
                }
            }
        }
    }
}

/// Reference-counted mapped shared-memory region (4 KiB page-aligned).
#[derive(Clone)]
pub struct ShmRegion {
    backing: Arc<ShmBacking>,
}

impl ShmRegion {
    #[inline]
    pub fn base_ptr(&self) -> *mut u8 {
        self.backing.base
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.backing.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.backing.len == 0
    }

    #[cfg(unix)]
    pub fn as_raw_fd(&self) -> Option<std::os::fd::RawFd> {
        use std::os::fd::AsRawFd;
        self.backing._fd.as_ref().map(|f| f.as_raw_fd())
    }

    #[cfg(unix)]
    fn map_fd(fd: std::os::fd::OwnedFd, len: usize) -> Result<Self, ShmError> {
        use std::os::fd::AsRawFd;
        if len < PAGE_SIZE * 4 || !len.is_multiple_of(PAGE_SIZE) {
            return Err(ShmError::InvalidConfig(format!(
                "SHM mapping length {len} must be page-aligned and >= 16 KiB"
            )));
        }
        // SAFETY: `fd` is a valid open file descriptor with at least `len` bytes backing it.
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return Err(ShmError::Io(std::io::Error::last_os_error()));
        }
        Ok(Self {
            backing: Arc::new(ShmBacking {
                base: ptr.cast::<u8>(),
                len,
                _fd: Some(fd),
            }),
        })
    }

    /// Creates (or truncates) a host SHM file with restrictive `0600` permissions and maps it.
    #[cfg(unix)]
    pub fn create_file(path: &Path, size: u64) -> Result<Self, ShmError> {
        use std::os::unix::fs::OpenOptionsExt;
        if !size.is_multiple_of(PAGE_SIZE as u64) || size < (PAGE_SIZE * 4) as u64 {
            return Err(ShmError::InvalidConfig(format!(
                "invalid SHM file size {size}"
            )));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        file.set_len(size)?;
        let len = usize::try_from(size)
            .map_err(|_| ShmError::InvalidConfig("size exceeds address space".into()))?;
        Self::map_fd(file.into(), len)
    }

    /// Opens an existing SHM file, `ivshmem-plain` PCI `resource2`, or `/dev/uio*` device.
    #[cfg(unix)]
    pub fn open_file(path: &Path) -> Result<Self, ShmError> {
        let file = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
        let meta_len = file.metadata()?.len();
        let raw_len = if meta_len > 0 {
            meta_len
        } else {
            // Character devices such as `/dev/uio0` report size 0; read sysfs map0/size.
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| ShmError::InvalidConfig("invalid uio device path".into()))?;
            let sysfs = format!("/sys/class/uio/{name}/maps/map0/size");
            let text = std::fs::read_to_string(&sysfs)?;
            let trimmed = text.trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16)
                    .map_err(|_| ShmError::InvalidConfig(format!("bad sysfs size '{trimmed}'")))?
            } else {
                trimmed
                    .parse::<u64>()
                    .map_err(|_| ShmError::InvalidConfig(format!("bad sysfs size '{trimmed}'")))?
            }
        };
        let len = usize::try_from(raw_len & !(PAGE_SIZE as u64 - 1))
            .map_err(|_| ShmError::InvalidConfig("SHM size exceeds address space".into()))?;
        Self::map_fd(file.into(), len)
    }

    /// Creates an anonymous Linux `memfd` shared memory region (ideal for tests, benchmarks, and FD passing).
    #[cfg(target_os = "linux")]
    pub fn create_memfd(name: &str, size: u64) -> Result<Self, ShmError> {
        use std::ffi::CString;
        use std::os::fd::FromRawFd;
        if !size.is_multiple_of(PAGE_SIZE as u64) || size < (PAGE_SIZE * 4) as u64 {
            return Err(ShmError::InvalidConfig(format!(
                "invalid memfd size {size}"
            )));
        }
        let cname = CString::new(name)
            .map_err(|_| ShmError::InvalidConfig("memfd name contains NUL".into()))?;
        // SAFETY: `cname` is a valid NUL-terminated C string.
        let raw_fd = unsafe { libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC) };
        if raw_fd < 0 {
            return Err(ShmError::Io(std::io::Error::last_os_error()));
        }
        // SAFETY: `raw_fd` was just returned by `memfd_create`.
        let fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(raw_fd) };
        // SAFETY: `fd` is a valid open file descriptor.
        let rc = unsafe { libc::ftruncate(raw_fd, size as libc::off_t) };
        if rc != 0 {
            return Err(ShmError::Io(std::io::Error::last_os_error()));
        }
        let len = usize::try_from(size)
            .map_err(|_| ShmError::InvalidConfig("size exceeds address space".into()))?;
        Self::map_fd(fd, len)
    }

    /// Maps an already-open Unix file descriptor (e.g., received over `SCM_RIGHTS` in sandbox mode).
    #[cfg(unix)]
    pub fn from_owned_fd(fd: std::os::fd::OwnedFd, len: usize) -> Result<Self, ShmError> {
        Self::map_fd(fd, len)
    }

    /// Creates an anonymous Windows pagefile-backed shared memory region for tests/local IPC.
    #[cfg(target_os = "windows")]
    pub fn create_anonymous(size: u64) -> Result<Self, ShmError> {
        extern "system" {
            fn CreateFileMappingW(
                h_file: isize,
                lp_attributes: *const core::ffi::c_void,
                fl_protect: u32,
                dw_max_size_high: u32,
                dw_max_size_low: u32,
                lp_name: *const u16,
            ) -> isize;
            fn MapViewOfFile(
                h_file_mapping: isize,
                dw_desired_access: u32,
                dw_offset_high: u32,
                dw_offset_low: u32,
                dw_bytes: usize,
            ) -> *mut core::ffi::c_void;
            fn CloseHandle(h_object: isize) -> i32;
        }
        const INVALID_HANDLE_VALUE: isize = -1;
        const PAGE_READWRITE: u32 = 0x04;
        const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
        if !size.is_multiple_of(PAGE_SIZE as u64) || size < (PAGE_SIZE * 4) as u64 {
            return Err(ShmError::InvalidConfig(format!("invalid SHM size {size}")));
        }
        let len = usize::try_from(size)
            .map_err(|_| ShmError::InvalidConfig("size exceeds address space".into()))?;
        // SAFETY: Standard Win32 anonymous file mapping creation & view mapping.
        unsafe {
            let handle = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                core::ptr::null(),
                PAGE_READWRITE,
                (size >> 32) as u32,
                size as u32,
                core::ptr::null(),
            );
            if handle == 0 {
                return Err(ShmError::Io(std::io::Error::last_os_error()));
            }
            let ptr = MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, len);
            if ptr.is_null() {
                let err = std::io::Error::last_os_error();
                let _ = CloseHandle(handle);
                return Err(ShmError::Io(err));
            }
            Ok(Self {
                backing: Arc::new(ShmBacking {
                    base: ptr.cast::<u8>(),
                    len,
                    _mapping_handle: handle,
                }),
            })
        }
    }

    /// Helper: returns `&ShmSuperblock` at offset `0x0000`.
    #[inline]
    pub fn superblock(&self) -> &ShmSuperblock {
        debug_assert!(self.backing.len >= 0x2000);
        // SAFETY: `base` is page-aligned (`>= 4096` from OS `mmap`/`MapViewOfFile`) and
        // `len >= 16 KiB` covers `[0x0000 .. 0x1000)`.
        unsafe { &*self.backing.base.cast::<ShmSuperblock>() }
    }

    /// Helper: returns `&HostStatusBlock` at offset `0x1000`.
    #[inline]
    pub fn status_block(&self) -> &HostStatusBlock {
        debug_assert!(self.backing.len >= 0x2000);
        // SAFETY: `base + 0x1000` is 4 KiB aligned and within `self.backing.len`.
        unsafe { &*self.backing.base.add(0x1000).cast::<HostStatusBlock>() }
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

// ---------------------------------------------------------------------------
// ShmHostSession (Host Authority — Never Re-Reads Geometry from SHM!)
// ---------------------------------------------------------------------------

pub struct ShmHostSession {
    region: ShmRegion,
    geometry: ComputedShmGeometry,
    host_features: u64,
    doorbell_cfg: DoorbellConfig,
    queues_taken: Vec<bool>,
}

impl ShmHostSession {
    /// Zero-initializes SHM control blocks, writes immutable geometry to `ShmSuperblock`,
    /// `QueuePairControl[0..N]`, and `BulkArenaHeader`, caches `ComputedShmGeometry` privately,
    /// and publishes `HOST_STATE_READY` with `Release` ordering.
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

        // Write immutable QueuePairControl geometry.
        for q in &geom.queues {
            let off = geom.queue_table_offset as usize
                + (q.queue_id as usize) * QUEUE_PAIR_CONTROL_STRIDE as usize;
            // SAFETY: `off + 512 <= queue_table_offset + queue_table_size <= region.len()` and 64 B aligned.
            let ctrl = unsafe { &mut *region.base_ptr().add(off).cast::<QueuePairControl>() };
            ctrl.queue_id = q.queue_id;
            ctrl.queue_role = q.queue_role;
            ctrl.cmd_ring_offset = q.cmd_ring_offset;
            ctrl.cmd_ring_capacity = q.cmd_ring_capacity;
            ctrl.comp_ring_offset = q.comp_ring_offset;
            ctrl.comp_ring_capacity = q.comp_ring_capacity;
            ctrl.host_doorbell_vector = q.queue_id;
            ctrl.guest_doorbell_vector = q.queue_id;
        }

        // Write immutable BulkArenaHeader if enabled.
        if geom.bulk_arena_size > 0 {
            // SAFETY: `bulk_arena_offset` is 4 KiB aligned and `bulk_arena_offset + 0x5000 <= len`.
            let hdr = unsafe {
                &mut *region
                    .base_ptr()
                    .add(geom.bulk_arena_offset as usize)
                    .cast::<BulkArenaHeader>()
            };
            hdr.magic = HELIOS_BULK_ARENA_MAGIC;
            hdr.version = HELIOS_PROTO_VERSION;
            hdr.queue_count = geom.queue_count;
            hdr.max_slice_divisor = 2;
            hdr.total_arena_size = geom.bulk_arena_size;
            hdr.data_offset_rel = BULK_ARENA_HEADER_SIZE as u64;
            for q in &geom.queues {
                let slot = &mut hdr.queues[q.queue_id as usize];
                slot.g2h.offset = q.g2h_arena_offset;
                slot.g2h.capacity = q.g2h_arena_capacity;
                slot.h2g.offset = q.h2g_arena_offset;
                slot.h2g.capacity = q.h2g_arena_capacity;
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

        // Write immutable ShmSuperblock geometry before publishing STATE_READY.
        // SAFETY: Host has exclusive init ownership before setting `HOST_STATE_READY`.
        let sb = unsafe { &mut *region.base_ptr().cast::<ShmSuperblock>() };
        sb.magic = HELIOS_SHM_MAGIC;
        sb.version = HELIOS_PROTO_VERSION;
        sb.total_shm_size = geom.total_shm_size;
        sb.host_features = effective_host_features;
        sb.queue_count = geom.queue_count;
        sb.queue_ctrl_stride = QUEUE_PAIR_CONTROL_STRIDE;
        sb.status_block_offset = geom.status_block_offset;
        sb.status_block_size = geom.status_block_size;
        sb.queue_table_offset = geom.queue_table_offset;
        sb.queue_table_size = geom.queue_table_size;
        sb.rings_offset = geom.rings_offset;
        sb.rings_size = geom.rings_size;
        sb.bulk_arena_offset = geom.bulk_arena_offset;
        sb.bulk_arena_size = geom.bulk_arena_size;
        sb.coherent_heap_offset = geom.coherent_heap_offset;
        sb.coherent_heap_size = geom.coherent_heap_size;
        sb.coherent_heap_align = geom.coherent_heap_align;
        sb.max_inline_packet_bytes = geom.max_inline_packet_bytes;
        sb.session_epoch = cfg.session_epoch;
        sb.host_doorbell_mode
            .store(cfg.doorbell_mode, Ordering::Relaxed);
        sb.host_spin_budget_ns
            .store(cfg.spin_budget_ns, Ordering::Relaxed);
        sb.host_state.store(HOST_STATE_INIT, Ordering::Relaxed);
        // Publish READY with Release so all geometry fields happen-before guest Acquire load.
        sb.host_state.store(HOST_STATE_READY, Ordering::Release);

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
            doorbell_cfg,
            queues_taken: vec![false; queue_count],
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
    pub fn status_block(&self) -> &HostStatusBlock {
        self.region.status_block()
    }

    #[inline]
    pub fn superblock(&self) -> &ShmSuperblock {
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
        let gstate = sb.guest_state.load(Ordering::Acquire);
        if gstate != GUEST_STATE_NEGOTIATING && gstate != GUEST_STATE_ACTIVE {
            return None;
        }
        let guest_feats = sb.guest_features.load(Ordering::Acquire);
        let active = self.host_features & guest_feats;
        sb.active_features.store(active, Ordering::Relaxed);
        sb.host_state.store(HOST_STATE_ACTIVE, Ordering::Release);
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
            std::thread::sleep(Duration::from_micros(100));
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
        self.queues_taken[idx] = true;

        let qg = &self.geometry.queues[idx];
        let keepalive: Arc<dyn Send + Sync> = self.region.backing.clone();
        let base = self.region.base_ptr();
        let ctrl_off = self.geometry.queue_table_offset as usize
            + idx * QUEUE_PAIR_CONTROL_STRIDE as usize;

        // SAFETY: All offsets and capacities are validated and cached privately in `self.geometry`,
        // and `self.queues_taken[idx]` guarantees strictly one host consumer/producer per queue.
        unsafe {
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
            );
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
            );
            let (bulk_rx, bulk_tx) = if self.geometry.bulk_arena_size > 0 {
                let arena_hdr = base
                    .add(self.geometry.bulk_arena_offset as usize)
                    .cast::<BulkArenaHeader>();
                let q_ctrl = &(*arena_hdr).queues[idx];
                (
                    Some(BulkArenaConsumer::new(
                        keepalive.clone(),
                        &q_ctrl.g2h,
                        base.add(qg.g2h_arena_offset as usize),
                        qg.g2h_arena_capacity,
                    )),
                    Some(BulkArenaProducer::new(
                        keepalive,
                        &q_ctrl.h2g,
                        base.add(qg.h2g_arena_offset as usize),
                        qg.h2g_arena_capacity,
                    )),
                )
            } else {
                (None, None)
            };

            Ok(HostQueueChannel {
                queue_id,
                cmd_rx,
                comp_tx,
                bulk_rx,
                bulk_tx,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// ShmGuestSession (Validates Superblock Geometry & Completes Handshake)
// ---------------------------------------------------------------------------

pub struct ShmGuestSession {
    region: ShmRegion,
    geometry: ComputedShmGeometry,
    active_features: u64,
    doorbell_cfg: DoorbellConfig,
    queues_taken: Vec<bool>,
}

impl ShmGuestSession {
    /// Attaches to an already-initialized host SHM region, validates every geometry offset against
    /// `region.len()`, and executes the Spec 02 §3.1 `Acquire`/`Release` feature handshake.
    pub fn attach(
        region: ShmRegion,
        requested_features: u64,
        requested_queues: u32,
        timeout: Duration,
    ) -> Result<Self, ShmError> {
        let start = Instant::now();
        let sb = region.superblock();
        loop {
            let st = sb.host_state.load(Ordering::Acquire);
            if st == HOST_STATE_READY || st == HOST_STATE_ACTIVE {
                break;
            }
            if start.elapsed() >= timeout {
                return Err(ShmError::Timeout);
            }
            std::thread::sleep(Duration::from_micros(100));
        }

        let geom = Self::parse_and_validate_geometry(&region)?;
        let req_q = requested_queues.clamp(1, geom.queue_count);
        sb.guest_requested_queues.store(req_q, Ordering::Relaxed);
        sb.guest_features
            .store(requested_features, Ordering::Relaxed);
        sb.guest_pid_hash
            .store(std::process::id() as u64, Ordering::Relaxed);
        let os_kind = if cfg!(target_os = "linux") {
            GUEST_OS_LINUX
        } else if cfg!(target_os = "windows") {
            GUEST_OS_WINDOWS
        } else {
            GUEST_OS_UNKNOWN
        };
        sb.guest_os_kind.store(os_kind, Ordering::Relaxed);
        sb.guest_state
            .store(GUEST_STATE_NEGOTIATING, Ordering::Release);

        loop {
            if sb.host_state.load(Ordering::Acquire) == HOST_STATE_ACTIVE {
                break;
            }
            if start.elapsed() >= timeout {
                return Err(ShmError::Timeout);
            }
            std::thread::sleep(Duration::from_micros(100));
        }

        let active_features = sb.active_features.load(Ordering::Acquire);
        sb.guest_state.store(GUEST_STATE_ACTIVE, Ordering::Release);

        let doorbell_cfg = DoorbellConfig {
            mode: DoorbellMode::from_raw(sb.host_doorbell_mode.load(Ordering::Acquire)),
            spin_budget_ns: sb.host_spin_budget_ns.load(Ordering::Acquire),
            ..DoorbellConfig::default()
        };

        let queue_count = geom.queue_count as usize;
        Ok(Self {
            region,
            geometry: geom,
            active_features,
            doorbell_cfg,
            queues_taken: vec![false; queue_count],
        })
    }

    /// Attaches to an already-active SHM region without re-running the global handshake
    /// (for leased multi-process guest workers after `helios-guest-agent` negotiation).
    pub fn attach_existing(region: ShmRegion) -> Result<Self, ShmError> {
        let geom = Self::parse_and_validate_geometry(&region)?;
        let sb = region.superblock();
        let active_features = sb.active_features.load(Ordering::Acquire);
        let doorbell_cfg = DoorbellConfig {
            mode: DoorbellMode::from_raw(sb.host_doorbell_mode.load(Ordering::Acquire)),
            spin_budget_ns: sb.host_spin_budget_ns.load(Ordering::Acquire),
            ..DoorbellConfig::default()
        };
        let queue_count = geom.queue_count as usize;
        Ok(Self {
            region,
            geometry: geom,
            active_features,
            doorbell_cfg,
            queues_taken: vec![false; queue_count],
        })
    }

    fn parse_and_validate_geometry(region: &ShmRegion) -> Result<ComputedShmGeometry, ShmError> {
        let len = region.len() as u64;
        let sb = region.superblock();
        if sb.magic != HELIOS_SHM_MAGIC {
            return Err(ShmError::InvalidSuperblock("bad SHM magic (expected HLOS)".into()));
        }
        if (sb.version >> 16) as u16 != HELIOS_PROTO_MAJOR {
            return Err(ShmError::InvalidSuperblock(format!(
                "unsupported protocol version {:#x}",
                sb.version
            )));
        }
        if sb.total_shm_size == 0 || sb.total_shm_size > len {
            return Err(ShmError::InvalidSuperblock(format!(
                "superblock total_shm_size {} exceeds mapped len {len}",
                sb.total_shm_size
            )));
        }
        if sb.queue_count == 0
            || sb.queue_count > MAX_QUEUES
            || sb.queue_ctrl_stride != QUEUE_PAIR_CONTROL_STRIDE
        {
            return Err(ShmError::InvalidSuperblock("invalid queue_count or stride".into()));
        }
        let qt_end = sb
            .queue_table_offset
            .checked_add(sb.queue_table_size)
            .ok_or_else(|| ShmError::InvalidSuperblock("queue table overflow".into()))?;
        if sb.queue_table_offset != 0x2000 || qt_end > len {
            return Err(ShmError::InvalidSuperblock("queue table out of bounds".into()));
        }

        let bulk_enabled = sb.bulk_arena_size > 0;
        if bulk_enabled {
            let ba_end = sb
                .bulk_arena_offset
                .checked_add(sb.bulk_arena_size)
                .ok_or_else(|| ShmError::InvalidSuperblock("bulk arena overflow".into()))?;
            if !sb.bulk_arena_offset.is_multiple_of(PAGE_SIZE as u64)
                || sb.bulk_arena_size < BULK_ARENA_HEADER_SIZE as u64
                || ba_end > len
            {
                return Err(ShmError::InvalidSuperblock("bulk arena out of bounds".into()));
            }
            // SAFETY: Bounds and 4 KiB alignment checked above.
            let bh = unsafe {
                &*region
                    .base_ptr()
                    .add(sb.bulk_arena_offset as usize)
                    .cast::<BulkArenaHeader>()
            };
            if bh.magic != HELIOS_BULK_ARENA_MAGIC {
                return Err(ShmError::InvalidSuperblock(
                    "bad BulkArenaHeader magic (expected HLBA)".into(),
                ));
            }
        }

        let mut queues = Vec::with_capacity(sb.queue_count as usize);
        for q in 0..sb.queue_count {
            let off = sb.queue_table_offset as usize + (q as usize) * QUEUE_PAIR_CONTROL_STRIDE as usize;
            // SAFETY: `off + 512 <= qt_end <= len` and 64 B aligned.
            let qc = unsafe { &*region.base_ptr().add(off).cast::<QueuePairControl>() };
            if !qc.cmd_ring_capacity.is_power_of_two()
                || qc.cmd_ring_capacity < MIN_RING_CAPACITY
                || !qc.comp_ring_capacity.is_power_of_two()
                || qc.comp_ring_capacity < MIN_RING_CAPACITY
            {
                return Err(ShmError::InvalidSuperblock("invalid ring capacity".into()));
            }
            if qc
                .cmd_ring_offset
                .checked_add(qc.cmd_ring_capacity)
                .is_none_or(|e| e > len)
                || qc
                    .comp_ring_offset
                    .checked_add(qc.comp_ring_capacity)
                    .is_none_or(|e| e > len)
            {
                return Err(ShmError::InvalidSuperblock("ring buffer out of bounds".into()));
            }

            let (g2h_off, g2h_cap, h2g_off, h2g_cap) = if bulk_enabled {
                // SAFETY: Validated `BulkArenaHeader` above.
                let bh = unsafe {
                    &*region
                        .base_ptr()
                        .add(sb.bulk_arena_offset as usize)
                        .cast::<BulkArenaHeader>()
                };
                let bq = &bh.queues[q as usize];
                if bq.g2h.capacity < 8192
                    || bq.h2g.capacity < 8192
                    || bq
                        .g2h
                        .offset
                        .checked_add(bq.g2h.capacity)
                        .is_none_or(|e| e > len)
                    || bq
                        .h2g
                        .offset
                        .checked_add(bq.h2g.capacity)
                        .is_none_or(|e| e > len)
                {
                    return Err(ShmError::InvalidSuperblock("bulk sub-arena out of bounds".into()));
                }
                (bq.g2h.offset, bq.g2h.capacity, bq.h2g.offset, bq.h2g.capacity)
            } else {
                (0, 0, 0, 0)
            };

            queues.push(QueueRingGeometry {
                queue_id: q,
                queue_role: qc.queue_role,
                cmd_ring_offset: qc.cmd_ring_offset,
                cmd_ring_capacity: qc.cmd_ring_capacity,
                comp_ring_offset: qc.comp_ring_offset,
                comp_ring_capacity: qc.comp_ring_capacity,
                g2h_arena_offset: g2h_off,
                g2h_arena_capacity: g2h_cap,
                h2g_arena_offset: h2g_off,
                h2g_arena_capacity: h2g_cap,
            });
        }

        if sb.coherent_heap_size > 0
            && sb
                .coherent_heap_offset
                .checked_add(sb.coherent_heap_size)
                .is_none_or(|e| e > len)
        {
            return Err(ShmError::InvalidSuperblock(
                "coherent_heap out of bounds".into(),
            ));
        }

        Ok(ComputedShmGeometry {
            total_shm_size: sb.total_shm_size,
            queue_count: sb.queue_count,
            status_block_offset: sb.status_block_offset,
            status_block_size: sb.status_block_size,
            queue_table_offset: sb.queue_table_offset,
            queue_table_size: sb.queue_table_size,
            rings_offset: sb.rings_offset,
            rings_size: sb.rings_size,
            bulk_arena_offset: sb.bulk_arena_offset,
            bulk_arena_size: sb.bulk_arena_size,
            coherent_heap_offset: sb.coherent_heap_offset,
            coherent_heap_size: sb.coherent_heap_size,
            coherent_heap_align: sb.coherent_heap_align,
            max_inline_packet_bytes: sb.max_inline_packet_bytes,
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
    pub fn status_block(&self) -> &HostStatusBlock {
        self.region.status_block()
    }

    #[inline]
    pub fn superblock(&self) -> &ShmSuperblock {
        self.region.superblock()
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
        self.queues_taken[idx] = true;

        let qg = &self.geometry.queues[idx];
        let keepalive: Arc<dyn Send + Sync> = self.region.backing.clone();
        let base = self.region.base_ptr();
        let ctrl_off = self.geometry.queue_table_offset as usize
            + idx * QUEUE_PAIR_CONTROL_STRIDE as usize;

        // SAFETY: All geometry bounds verified in `parse_and_validate_geometry`, and
        // `self.queues_taken[idx]` guarantees strictly one guest SPSC handle per queue.
        unsafe {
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
            );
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
            );
            let (bulk_tx, bulk_rx) = if self.geometry.bulk_arena_size > 0 {
                let arena_hdr = base
                    .add(self.geometry.bulk_arena_offset as usize)
                    .cast::<BulkArenaHeader>();
                let q_ctrl = &(*arena_hdr).queues[idx];
                (
                    Some(BulkArenaProducer::new(
                        keepalive.clone(),
                        &q_ctrl.g2h,
                        base.add(qg.g2h_arena_offset as usize),
                        qg.g2h_arena_capacity,
                    )),
                    Some(BulkArenaConsumer::new(
                        keepalive,
                        &q_ctrl.h2g,
                        base.add(qg.h2g_arena_offset as usize),
                        qg.h2g_arena_capacity,
                    )),
                )
            } else {
                (None, None)
            };

            Ok(GuestQueueChannel {
                queue_id,
                cmd_tx,
                comp_rx,
                bulk_tx,
                bulk_rx,
            })
        }
    }
}
