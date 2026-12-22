//! OS shared-memory mapping backing (`ShmRegion`) and cross-OS single-owner lock (`ShmOwnerLock`).

use crate::layout::{HostStatusBlock, ShmSuperblock, StatusBlockRef, SuperblockRef, PAGE_SIZE};
use crate::ShmError;
#[cfg(unix)]
use std::path::Path;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// OS Shared-Memory Mapping Backing (`ShmBacking` + `ShmRegion`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
enum WinShmKind {
    /// Standard Win32 `CreateFileMappingW` / `MapViewOfFile`
    FileMapping { mapping_handle: isize },
    /// WHQL-signed Red Hat `virtio-win` `ivshmem.sys` BAR2 mapping via `IOCTL_IVSHMEM_REQUEST_MMAP`
    IvshmemDevice { device_handle: isize },
    /// Native multi-process Write-Back/Write-Combined `helios_shm.sys` (`\\.\HeliosShm`)
    HeliosShm {
        device_handle: isize,
        cache_mode: u32,
    },
}

pub(super) struct ShmBacking {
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
                WinShmKind::HeliosShm { device_handle, .. } => {
                    // SAFETY: Release caller's BAR2 mapping via `IOCTL_HELIOS_SHM_UNMAP` before closing.
                    unsafe {
                        super::helios_shm_win::unmap_and_close_helios_shm(device_handle);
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
    pub(super) backing: Arc<ShmBacking>,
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

    /// Returns `true` when this SHM backing supports concurrent multi-process mappings
    /// (Linux/Unix `mmap`, Windows `helios_shm.sys` `\\.\HeliosShm`, or Win32 file mappings;
    /// `false` for legacy Red Hat single-owner `ivshmem.sys`).
    #[inline]
    pub fn is_multi_process_capable(&self) -> bool {
        #[cfg(unix)]
        {
            true
        }
        #[cfg(target_os = "windows")]
        {
            matches!(
                self.backing.win_kind,
                WinShmKind::HeliosShm { .. } | WinShmKind::FileMapping { .. }
            )
        }
        #[cfg(not(any(unix, target_os = "windows")))]
        {
            false
        }
    }

    /// Returns `true` when CPU reads from this SHM region are Write-Back cached (`MmCached` on
    /// Windows `helios_shm.sys`, Linux `/dev/helios-shm0` WB / `memfd`), where single-core cached
    /// AVX2 reads achieve 20–30 GB/s without multi-threaded BAR2 striping.
    #[inline]
    pub fn is_cached_wb(&self) -> bool {
        #[cfg(unix)]
        {
            true
        }
        #[cfg(target_os = "windows")]
        {
            matches!(
                self.backing.win_kind,
                WinShmKind::HeliosShm {
                    cache_mode: super::helios_shm_win::HELIOS_SHM_CACHE_WB,
                    ..
                } | WinShmKind::FileMapping { .. }
            )
        }
        #[cfg(not(any(unix, target_os = "windows")))]
        {
            false
        }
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
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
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
                    u64::from_str_radix(hex, 16).map_err(|_| {
                        ShmError::InvalidConfig(format!("bad sysfs size '{trimmed}'"))
                    })?
                } else {
                    trimmed.parse::<u64>().map_err(|_| {
                        ShmError::InvalidConfig(format!("bad sysfs size '{trimmed}'"))
                    })?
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

    /// Attempts to open the native multi-process `helios_shm.sys` driver (`\\.\HeliosShm`)
    /// using `IOCTL_HELIOS_SHM_GET_INFO` + `IOCTL_HELIOS_SHM_MAP`.
    #[cfg(target_os = "windows")]
    pub fn try_open_helios_shm() -> Result<Self, ShmError> {
        let (base, len, device_handle, cache_mode) =
            super::helios_shm_win::try_open_helios_shm_mapping()?;
        Ok(Self {
            backing: Arc::new(ShmBacking {
                base,
                len,
                win_kind: WinShmKind::HeliosShm {
                    device_handle,
                    cache_mode,
                },
            }),
        })
    }

    /// Opens the Helios PCIe ivshmem BAR2 device on Windows: prefers the native multi-process
    /// Write-Back `helios_shm.sys` driver (`\\.\HeliosShm`) and falls back transparently to
    /// WHQL-signed Red Hat `virtio-win` `ivshmem.sys` (`GUID_DEVINTERFACE_IVSHMEM`) when absent.
    #[cfg(target_os = "windows")]
    pub fn open_ivshmem() -> Result<Self, ShmError> {
        if let Ok(region) = Self::try_open_helios_shm() {
            return Ok(region);
        }
        // Fallback: Standard Win32 SetupAPI enumeration for Red Hat `ivshmem.sys`.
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
            let len = usize::try_from(out.size & !(PAGE_SIZE as u64 - 1)).map_err(|_| {
                ShmError::InvalidConfig("ivshmem BAR2 exceeds address space".into())
            })?;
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
