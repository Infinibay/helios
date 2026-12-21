//! OS shared-memory mapping (`ShmRegion`), cross-OS single-owner SHM lock (`ShmOwnerLock`),
//! and aliasing-safe Host/Guest session lifecycles (`ShmHostSession` / `ShmGuestSession`)
//! enforcing strict single-SPSC queue ownership and host-private cached geometry
//! (Spec 02 §2.2, §3.1, §7.2; C5 & C6 fixes).

use crate::arena::{BulkArenaConsumer, BulkArenaProducer};
use crate::doorbell::{DoorbellConfig, DoorbellKicker, DoorbellMode};
use crate::layout::{
    BulkArenaHeader, ComputedShmGeometry, HostStatusBlock, QueuePairControl, QueueRingGeometry,
    ShmLayoutConfig, ShmSuperblock, StatusBlockRef, SuperblockRef, BULK_ARENA_HEADER_SIZE,
    FEAT_BULK_ARENA, GUEST_OS_LINUX, GUEST_OS_UNKNOWN, GUEST_OS_WINDOWS, GUEST_STATE_ACTIVE,
    GUEST_STATE_NEGOTIATING, HELIOS_BULK_ARENA_MAGIC, HELIOS_PROTO_MAJOR, HELIOS_PROTO_VERSION,
    HELIOS_SHM_MAGIC, HOST_STATE_ACTIVE, HOST_STATE_FAULTED, HOST_STATE_INIT, HOST_STATE_READY,
    HOST_STATE_SHUTDOWN, MAX_INLINE_PACKET_CAP, MAX_QUEUES, MIN_RING_CAPACITY, PAGE_SIZE,
    QUEUE_PAIR_CONTROL_STRIDE,
};
use crate::ring::{RingConsumer, RingDirection, RingProducer};
use crate::ShmError;
use core::ptr::{addr_of, addr_of_mut, read_volatile, write_volatile};
use core::sync::atomic::{AtomicU64, Ordering};
#[cfg(unix)]
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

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
// OS Shared-Memory Mapping Backing (`ShmBacking` + `ShmRegion`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
enum WinShmKind {
    /// Standard Win32 `CreateFileMappingW` / `MapViewOfFile`
    FileMapping { mapping_handle: isize },
    /// WHQL-signed Red Hat `virtio-win` `ivshmem.sys` BAR2 mapping via `IOCTL_IVSHMEM_REQUEST_MMAP`
    IvshmemDevice { device_handle: isize },
}

struct ShmBacking {
    base: *mut u8,
    len: usize,
    #[cfg(unix)]
    _fd: Option<std::os::fd::OwnedFd>,
    #[cfg(target_os = "windows")]
    win_kind: WinShmKind,
}

// SAFETY: `ShmBacking` owns an OS-level `MAP_SHARED` / `MapViewOfFile` / `ivshmem.sys` mapping
// whose virtual address stays fixed until `Drop`; concurrent interior access is synchronized
// atomically by SPSC rings, Bulk Arenas, and `StatusBlockRef` without non-atomic `&T` aliasing.
unsafe impl Send for ShmBacking {}
// SAFETY: Shared references only lend raw-pointer atomic views or disjoint SPSC channels.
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
            match self.win_kind {
                WinShmKind::FileMapping { mapping_handle } => {
                    // SAFETY: `self.base` and `mapping_handle` came from successful Win32 calls.
                    unsafe {
                        let _ = win_ffi::UnmapViewOfFile(self.base.cast());
                        if mapping_handle != 0 {
                            let _ = win_ffi::CloseHandle(mapping_handle);
                        }
                    }
                }
                WinShmKind::IvshmemDevice { device_handle } => {
                    // SAFETY: Release BAR2 mapping via `IOCTL_IVSHMEM_RELEASE_MMAP` before closing.
                    unsafe {
                        let mut bytes_ret = 0u32;
                        let _ = win_ffi::DeviceIoControl(
                            device_handle,
                            win_ffi::IOCTL_IVSHMEM_RELEASE_MMAP,
                            core::ptr::null(),
                            0,
                            core::ptr::null_mut(),
                            0,
                            &mut bytes_ret,
                            core::ptr::null_mut(),
                        );
                        if device_handle != 0 && device_handle != win_ffi::INVALID_HANDLE_VALUE {
                            let _ = win_ffi::CloseHandle(device_handle);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_os = "windows")]
mod win_ffi {
    use core::ffi::c_void;

    pub const INVALID_HANDLE_VALUE: isize = -1;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    pub const GENERIC_READ: u32 = 0x8000_0000;
    pub const GENERIC_WRITE: u32 = 0x4000_0000;
    pub const OPEN_EXISTING: u32 = 3;
    pub const FILE_SHARE_READ: u32 = 0x0000_0001;
    pub const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    pub const DIGCF_PRESENT: u32 = 0x0000_0002;
    pub const DIGCF_DEVICEINTERFACE: u32 = 0x0000_0010;
    pub const ERROR_ALREADY_EXISTS: u32 = 183;

    // Red Hat `virtio-win` `ivshmem.sys` IOCTL definitions (CTL_CODE(FILE_DEVICE_UNKNOWN=0x22, fn, METHOD_BUFFERED=0, FILE_ANY_ACCESS=0)):
    pub const IOCTL_IVSHMEM_REQUEST_MMAP: u32 = 0x0022_2008;
    pub const IOCTL_IVSHMEM_RELEASE_MMAP: u32 = 0x0022_200C;
    /// `IVSHMEM_CACHE_CACHED` (normal write-back cacheable mapping required for lock-free atomics).
    pub const IVSHMEM_CACHE_CACHED: u8 = 1;

    /// `GUID_DEVINTERFACE_IVSHMEM = {DF576976-569D-4672-95A0-F57E4EA0B210}`
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Guid {
        pub data1: u32,
        pub data2: u16,
        pub data3: u16,
        pub data4: [u8; 8],
    }

    pub const GUID_DEVINTERFACE_IVSHMEM: Guid = Guid {
        data1: 0xDF57_6976,
        data2: 0x569D,
        data3: 0x4672,
        data4: [0x95, 0xA0, 0xF5, 0x7E, 0x4E, 0xA0, 0xB2, 0x10],
    };

    #[repr(C)]
    pub struct SpDeviceInterfaceData {
        pub cb_size: u32,
        pub interface_class_guid: Guid,
        pub flags: u32,
        pub reserved: usize,
    }

    #[repr(C)]
    pub struct IvshmemMmapConfig {
        pub cache_mode: u8,
    }

    /// Red Hat `kvm-guest-drivers-windows/ivshmem/Public.h` `IVSHMEM_MMAP` layout:
    /// `peerID` (u16) @ 0, `size` (u64) @ 8, `ptr` (PVOID) @ 16, `vectors` (u16) @ 24 (x64: 32B) / 20 (x86: 24B).
    #[repr(C)]
    pub struct IvshmemMmap {
        pub peer_id: u16,
        pub size: u64,
        pub ptr: *mut c_void,
        pub vectors: u16,
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(core::mem::size_of::<IvshmemMmap>() == 32);
    #[cfg(target_pointer_width = "32")]
    const _: () = assert!(core::mem::size_of::<IvshmemMmap>() == 24);

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileMappingW(
            h_file: isize,
            lp_attributes: *const c_void,
            fl_protect: u32,
            dw_max_size_high: u32,
            dw_max_size_low: u32,
            lp_name: *const u16,
        ) -> isize;
        pub fn MapViewOfFile(
            h_file_mapping: isize,
            dw_desired_access: u32,
            dw_offset_high: u32,
            dw_offset_low: u32,
            dw_bytes: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        pub fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: isize,
        ) -> isize;
        pub fn DeviceIoControl(
            h_device: isize,
            dw_io_control_code: u32,
            lp_in_buffer: *const c_void,
            n_in_buffer_size: u32,
            lp_out_buffer: *mut c_void,
            n_out_buffer_size: u32,
            lp_bytes_returned: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        pub fn CreateMutexW(
            lp_mutex_attributes: *const c_void,
            b_initial_owner: i32,
            lp_name: *const u16,
        ) -> isize;
        pub fn ReleaseMutex(h_mutex: isize) -> i32;
        pub fn GetLastError() -> u32;
        pub fn CloseHandle(h_object: isize) -> i32;
    }

    #[link(name = "setupapi")]
    extern "system" {
        pub fn SetupDiGetClassDevsW(
            class_guid: *const Guid,
            enumerator: *const u16,
            hwnd_parent: isize,
            flags: u32,
        ) -> isize;
        pub fn SetupDiEnumDeviceInterfaces(
            device_info_set: isize,
            device_info_data: *const c_void,
            interface_class_guid: *const Guid,
            member_index: u32,
            device_interface_data: *mut SpDeviceInterfaceData,
        ) -> i32;
        pub fn SetupDiGetDeviceInterfaceDetailW(
            device_info_set: isize,
            device_interface_data: *mut SpDeviceInterfaceData,
            device_interface_detail_data: *mut c_void,
            device_interface_detail_data_size: u32,
            required_size: *mut u32,
            device_info_data: *mut c_void,
        ) -> i32;
        pub fn SetupDiDestroyDeviceInfoList(device_info_set: isize) -> i32;
    }
}

/// Exclusive OS-level guest SHM owner lock (`flock` on Unix, `Global\HeliosShmOwner` mutex on Windows)
/// preventing two unbrokered guest processes from racing on the same SPSC `cmd_head` (Spec 02 §7.2).
pub struct ShmOwnerLock {
    #[cfg(unix)]
    _file: std::fs::File,
    #[cfg(target_os = "windows")]
    handle: isize,
}

impl ShmOwnerLock {
    /// Non-blocking exclusive lock acquisition on Unix (`flock(LOCK_EX | LOCK_NB)`).
    /// Returns `Ok(Some(lock))` if acquired, `Ok(None)` if another process already holds it.
    #[cfg(unix)]
    pub fn try_acquire(lock_path: &Path) -> std::io::Result<Option<Self>> {
        use std::os::fd::AsRawFd;
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)?;
        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            Ok(Some(Self { _file: file }))
        } else {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::WouldBlock {
                Ok(None)
            } else {
                Err(err)
            }
        }
    }

    /// Non-blocking exclusive lock acquisition on Windows (`Global\HeliosShmOwner` named mutex).
    /// Returns `Ok(Some(lock))` if this process created and owns the mutex, `Ok(None)` if already held.
    #[cfg(target_os = "windows")]
    pub fn try_acquire_global(name: &str) -> std::io::Result<Option<Self>> {
        let wide: Vec<u16> = name.encode_utf16().chain(core::iter::once(0)).collect();
        // SAFETY: `wide` is NUL-terminated UTF-16.
        unsafe {
            let h = win_ffi::CreateMutexW(core::ptr::null(), 1, wide.as_ptr());
            if h == 0 {
                return Err(std::io::Error::last_os_error());
            }
            if win_ffi::GetLastError() == win_ffi::ERROR_ALREADY_EXISTS {
                let _ = win_ffi::CloseHandle(h);
                return Ok(None);
            }
            Ok(Some(Self { handle: h }))
        }
    }
}

#[cfg(target_os = "windows")]
impl Drop for ShmOwnerLock {
    fn drop(&mut self) {
        // SAFETY: `self.handle` is a valid owned Win32 mutex handle.
        unsafe {
            let _ = win_ffi::ReleaseMutex(self.handle);
            let _ = win_ffi::CloseHandle(self.handle);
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

    /// Opens an existing SHM file, `/dev/helios-shm0` char device, `ivshmem-plain` PCI `resource2`, or `/dev/uio*` device.
    #[cfg(unix)]
    pub fn open_file(path: &Path) -> Result<Self, ShmError> {
        use std::os::fd::AsRawFd;
        let file = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
        let meta_len = file.metadata()?.len();
        let raw_len = if meta_len > 0 {
            meta_len
        } else {
            // Try `lseek(SEEK_END)` first (supported by `/dev/helios-shm0` misc driver),
            // then fall back to `/sys/class/misc/<name>/size` and `/sys/class/uio/<name>/maps/map0/size`.
            // SAFETY: `file.as_raw_fd()` is a valid open file descriptor.
            let seek_len = unsafe {
                let end = libc::lseek(file.as_raw_fd(), 0, libc::SEEK_END);
                if end > 0 {
                    let _ = libc::lseek(file.as_raw_fd(), 0, libc::SEEK_SET);
                    Some(end as u64)
                } else {
                    None
                }
            };
            if let Some(len) = seek_len {
                len
            } else {
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| ShmError::InvalidConfig("invalid device path".into()))?;
                let misc_sysfs = format!("/sys/class/misc/{name}/size");
                let uio_sysfs = format!("/sys/class/uio/{name}/maps/map0/size");
                let text = std::fs::read_to_string(&misc_sysfs)
                    .or_else(|_| std::fs::read_to_string(&uio_sysfs))?;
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

    /// Opens the WHQL-signed Red Hat `virtio-win` `ivshmem.sys` PCI BAR2 device on Windows
    /// via `GUID_DEVINTERFACE_IVSHMEM` + `IOCTL_IVSHMEM_REQUEST_MMAP(IVSHMEM_CACHE_CACHED)` (C6 fix).
    #[cfg(target_os = "windows")]
    pub fn open_ivshmem() -> Result<Self, ShmError> {
        // SAFETY: Standard Win32 SetupAPI device interface enumeration + DeviceIoControl.
        unsafe {
            let dev_info = win_ffi::SetupDiGetClassDevsW(
                &win_ffi::GUID_DEVINTERFACE_IVSHMEM,
                core::ptr::null(),
                0,
                win_ffi::DIGCF_PRESENT | win_ffi::DIGCF_DEVICEINTERFACE,
            );
            if dev_info == win_ffi::INVALID_HANDLE_VALUE || dev_info == 0 {
                return Err(ShmError::Io(std::io::Error::last_os_error()));
            }

            let mut iface_data = win_ffi::SpDeviceInterfaceData {
                cb_size: core::mem::size_of::<win_ffi::SpDeviceInterfaceData>() as u32,
                interface_class_guid: win_ffi::GUID_DEVINTERFACE_IVSHMEM,
                flags: 0,
                reserved: 0,
            };
            if win_ffi::SetupDiEnumDeviceInterfaces(
                dev_info,
                core::ptr::null(),
                &win_ffi::GUID_DEVINTERFACE_IVSHMEM,
                0,
                &mut iface_data,
            ) == 0
            {
                let err = std::io::Error::last_os_error();
                let _ = win_ffi::SetupDiDestroyDeviceInfoList(dev_info);
                return Err(ShmError::Io(err));
            }

            let mut req_size = 0u32;
            let _ = win_ffi::SetupDiGetDeviceInterfaceDetailW(
                dev_info,
                &mut iface_data,
                core::ptr::null_mut(),
                0,
                &mut req_size,
                core::ptr::null_mut(),
            );
            if req_size < 8 {
                let err = std::io::Error::last_os_error();
                let _ = win_ffi::SetupDiDestroyDeviceInfoList(dev_info);
                return Err(ShmError::Io(err));
            }

            // SP_DEVICE_INTERFACE_DETAIL_DATA_W layout:
            //   u32 cbSize = 8 on 64-bit Windows, 6 on 32-bit Windows (4 + sizeof(WCHAR))
            //   WCHAR DevicePath[1] starts at byte offset 4.
            let mut detail_buf = vec![0u8; req_size as usize];
            let cb_size: u32 = if core::mem::size_of::<usize>() == 8 {
                8
            } else {
                6
            };
            detail_buf[0..4].copy_from_slice(&cb_size.to_le_bytes());

            if win_ffi::SetupDiGetDeviceInterfaceDetailW(
                dev_info,
                &mut iface_data,
                detail_buf.as_mut_ptr().cast(),
                req_size,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            ) == 0
            {
                let err = std::io::Error::last_os_error();
                let _ = win_ffi::SetupDiDestroyDeviceInfoList(dev_info);
                return Err(ShmError::Io(err));
            }
            let _ = win_ffi::SetupDiDestroyDeviceInfoList(dev_info);

            let path_ptr = detail_buf.as_ptr().add(4).cast::<u16>();
            let dev_handle = win_ffi::CreateFileW(
                path_ptr,
                win_ffi::GENERIC_READ | win_ffi::GENERIC_WRITE,
                win_ffi::FILE_SHARE_READ | win_ffi::FILE_SHARE_WRITE,
                core::ptr::null(),
                win_ffi::OPEN_EXISTING,
                0,
                0,
            );
            if dev_handle == win_ffi::INVALID_HANDLE_VALUE || dev_handle == 0 {
                return Err(ShmError::Io(std::io::Error::last_os_error()));
            }

            let cfg = win_ffi::IvshmemMmapConfig {
                cache_mode: win_ffi::IVSHMEM_CACHE_CACHED,
            };
            let mut out = win_ffi::IvshmemMmap {
                peer_id: 0,
                size: 0,
                ptr: core::ptr::null_mut(),
                vectors: 0,
            };
            let mut returned = 0u32;
            let mut ok = win_ffi::DeviceIoControl(
                dev_handle,
                win_ffi::IOCTL_IVSHMEM_REQUEST_MMAP,
                (&cfg as *const win_ffi::IvshmemMmapConfig).cast(),
                core::mem::size_of::<win_ffi::IvshmemMmapConfig>() as u32,
                (&mut out as *mut win_ffi::IvshmemMmap).cast(),
                core::mem::size_of::<win_ffi::IvshmemMmap>() as u32,
                &mut returned,
                core::ptr::null_mut(),
            );
            if ok == 0 {
                // Fallback for older `ivshmem.sys` builds that reject an input buffer.
                let first_err = std::io::Error::last_os_error();
                if matches!(first_err.raw_os_error(), Some(87) | Some(1784)) {
                    ok = win_ffi::DeviceIoControl(
                        dev_handle,
                        win_ffi::IOCTL_IVSHMEM_REQUEST_MMAP,
                        core::ptr::null(),
                        0,
                        (&mut out as *mut win_ffi::IvshmemMmap).cast(),
                        core::mem::size_of::<win_ffi::IvshmemMmap>() as u32,
                        &mut returned,
                        core::ptr::null_mut(),
                    );
                }
            }
            if ok == 0 || out.ptr.is_null() || out.size < (PAGE_SIZE * 4) as u64 {
                let err = std::io::Error::last_os_error();
                let _ = win_ffi::CloseHandle(dev_handle);
                return Err(ShmError::Io(err));
            }
            let len = usize::try_from(out.size & !(PAGE_SIZE as u64 - 1))
                .map_err(|_| ShmError::InvalidConfig("ivshmem BAR2 exceeds address space".into()))?;
            Ok(Self {
                backing: Arc::new(ShmBacking {
                    base: out.ptr.cast::<u8>(),
                    len,
                    win_kind: WinShmKind::IvshmemDevice {
                        device_handle: dev_handle,
                    },
                }),
            })
        }
    }

    /// Creates an anonymous Windows pagefile-backed shared memory region for tests/local IPC.
    #[cfg(target_os = "windows")]
    pub fn create_anonymous(size: u64) -> Result<Self, ShmError> {
        if !size.is_multiple_of(PAGE_SIZE as u64) || size < (PAGE_SIZE * 4) as u64 {
            return Err(ShmError::InvalidConfig(format!("invalid SHM size {size}")));
        }
        let len = usize::try_from(size)
            .map_err(|_| ShmError::InvalidConfig("size exceeds address space".into()))?;
        // SAFETY: Standard Win32 anonymous file mapping creation & view mapping.
        unsafe {
            let handle = win_ffi::CreateFileMappingW(
                win_ffi::INVALID_HANDLE_VALUE,
                core::ptr::null(),
                win_ffi::PAGE_READWRITE,
                (size >> 32) as u32,
                size as u32,
                core::ptr::null(),
            );
            if handle == 0 {
                return Err(ShmError::Io(std::io::Error::last_os_error()));
            }
            let ptr = win_ffi::MapViewOfFile(handle, win_ffi::FILE_MAP_ALL_ACCESS, 0, 0, len);
            if ptr.is_null() {
                let err = std::io::Error::last_os_error();
                let _ = win_ffi::CloseHandle(handle);
                return Err(ShmError::Io(err));
            }
            Ok(Self {
                backing: Arc::new(ShmBacking {
                    base: ptr.cast::<u8>(),
                    len,
                    win_kind: WinShmKind::FileMapping {
                        mapping_handle: handle,
                    },
                }),
            })
        }
    }

    /// Aliasing-safe view over `ShmSuperblock` at offset `0x0000` (never forms `&ShmSuperblock`, C5 fix).
    #[inline]
    pub fn superblock(&self) -> SuperblockRef<'_> {
        debug_assert!(self.backing.len >= 0x2000);
        // SAFETY: `base` is page-aligned (`>= 4096`) and `len >= 16 KiB` covers `[0x0000..0x1000)`.
        unsafe { SuperblockRef::from_raw(self.backing.base.cast::<ShmSuperblock>()) }
    }

    /// Aliasing-safe view over `HostStatusBlock` at offset `0x1000` (never forms `&HostStatusBlock`, C5 fix).
    #[inline]
    pub fn status_block(&self) -> StatusBlockRef<'_> {
        debug_assert!(self.backing.len >= 0x2000);
        // SAFETY: `base + 0x1000` is 4 KiB aligned and within `self.backing.len`.
        unsafe { StatusBlockRef::from_raw(self.backing.base.add(0x1000).cast::<HostStatusBlock>()) }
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
                write_volatile(addr_of_mut!((*ctrl).comp_ring_capacity), q.comp_ring_capacity);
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
                let queues_base = addr_of_mut!((*hdr).queues).cast::<crate::layout::BulkQueueControl>();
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
            write_volatile(addr_of_mut!((*sb).queue_ctrl_stride), QUEUE_PAIR_CONTROL_STRIDE);
            write_volatile(addr_of_mut!((*sb).status_block_offset), geom.status_block_offset);
            write_volatile(addr_of_mut!((*sb).status_block_size), geom.status_block_size);
            write_volatile(addr_of_mut!((*sb).queue_table_offset), geom.queue_table_offset);
            write_volatile(addr_of_mut!((*sb).queue_table_size), geom.queue_table_size);
            write_volatile(addr_of_mut!((*sb).rings_offset), geom.rings_offset);
            write_volatile(addr_of_mut!((*sb).rings_size), geom.rings_size);
            write_volatile(addr_of_mut!((*sb).bulk_arena_offset), geom.bulk_arena_offset);
            write_volatile(addr_of_mut!((*sb).bulk_arena_size), geom.bulk_arena_size);
            write_volatile(addr_of_mut!((*sb).coherent_heap_offset), geom.coherent_heap_offset);
            write_volatile(addr_of_mut!((*sb).coherent_heap_size), geom.coherent_heap_size);
            write_volatile(addr_of_mut!((*sb).coherent_heap_align), geom.coherent_heap_align);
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
        sb_ref.host_state().store(HOST_STATE_INIT, Ordering::Relaxed);
        // Publish READY with Release so all geometry fields happen-before guest Acquire load.
        sb_ref.host_state().store(HOST_STATE_READY, Ordering::Release);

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
            sb.host_state().store(HOST_STATE_SHUTDOWN, Ordering::Release);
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

        let qg = &self.geometry.queues[idx];
        let keepalive: Arc<dyn Send + Sync> = self.region.backing.clone();
        let base = self.region.base_ptr();
        let ctrl_off = self.geometry.queue_table_offset as usize
            + idx * QUEUE_PAIR_CONTROL_STRIDE as usize;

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
            std::thread::sleep(Duration::from_micros(100));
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
                std::thread::sleep(Duration::from_micros(100));
            }
        }

        let active_features = sb.active_features().load(Ordering::Acquire);
        crate::wc_store_fence();
        sb.guest_state()
            .store(GUEST_STATE_ACTIVE, Ordering::Release);
        crate::wc_store_fence();

        let doorbell_cfg = DoorbellConfig {
            mode: DoorbellMode::from_raw(sb.host_doorbell_mode().load(Ordering::Acquire)),
            spin_budget_ns: sb.host_spin_budget_ns().load(Ordering::Acquire),
            ..DoorbellConfig::default()
        };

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
        let doorbell_cfg = DoorbellConfig {
            mode: DoorbellMode::from_raw(sb.host_doorbell_mode().load(Ordering::Acquire)),
            spin_budget_ns: sb.host_spin_budget_ns().load(Ordering::Acquire),
            ..DoorbellConfig::default()
        };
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
        if queue_count == 0 || queue_count > MAX_QUEUES || queue_ctrl_stride != QUEUE_PAIR_CONTROL_STRIDE {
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
                let bh = base.add(bulk_arena_offset as usize).cast::<BulkArenaHeader>();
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
            let off = queue_table_offset as usize + (q as usize) * QUEUE_PAIR_CONTROL_STRIDE as usize;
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
                    let bh = base.add(bulk_arena_offset as usize).cast::<BulkArenaHeader>();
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
        let ctrl_off = self.geometry.queue_table_offset as usize
            + idx * QUEUE_PAIR_CONTROL_STRIDE as usize;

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
