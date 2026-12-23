//! Native Windows `helios_shm.sys` (`\\.\HeliosShm`) kernel driver IOCTL ABI and mapping helpers.
//!
//! Matches `helios/packaging/guest/helios-shm-win/` byte-for-byte so multiple concurrent Windows
//! guest processes (plus `helios-guest-agent`) can share PCIe ivshmem BAR2 with Write-Back
//! (`MmCached`) or Write-Combined (`MmWriteCombined`) CPU caching instead of Red Hat `ivshmem.sys`
//! single-owner `MmNonCached` (`UC`).

#[cfg(target_os = "windows")]
use crate::layout::PAGE_SIZE;
#[cfg(target_os = "windows")]
use crate::ShmError;

/// Win32 device symlink exposed by `helios_shm.sys`.
pub const HELIOS_SHM_WIN_DEVICE_PATH: &str = r"\\.\HeliosShm";

/// Magic bytes `"HLHS"` (`0x5348_4C48` little-endian) returned by `IOCTL_HELIOS_SHM_GET_INFO`.
pub const HELIOS_SHM_DRIVER_MAGIC: u32 = 0x5348_4C48;

/// Supported `helios_shm.sys` IOCTL ABI version.
pub const HELIOS_SHM_DRIVER_VERSION: u32 = 1;

/// `MmCached` (Write-Back, hardware-coherent 20–30 GB/s on KVM x86_64).
pub const HELIOS_SHM_CACHE_WB: u32 = 1;

/// `MmWriteCombined` (Write-Combining fallback).
pub const HELIOS_SHM_CACHE_WC: u32 = 2;

/// Minimum valid Helios ivshmem BAR2 size (64 MiB).
pub const MIN_HELIOS_SHM_BAR2_SIZE: u64 = 64 * 1024 * 1024;

/// `CTL_CODE(0x8000, 0x800, METHOD_BUFFERED, FILE_ANY_ACCESS)`
pub const IOCTL_HELIOS_SHM_GET_INFO: u32 = 0x8000_2000;

/// `CTL_CODE(0x8000, 0x801, METHOD_BUFFERED, FILE_ANY_ACCESS)`
pub const IOCTL_HELIOS_SHM_MAP: u32 = 0x8000_2004;

/// `CTL_CODE(0x8000, 0x802, METHOD_BUFFERED, FILE_ANY_ACCESS)`
pub const IOCTL_HELIOS_SHM_UNMAP: u32 = 0x8000_2008;

/// 24-byte response returned by `IOCTL_HELIOS_SHM_GET_INFO`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeliosShmInfo {
    pub magic: u32,
    pub version: u32,
    pub cache_mode: u32,
    pub reserved: u32,
    pub bar2_size: u64,
}

/// 24-byte response returned by `IOCTL_HELIOS_SHM_MAP`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeliosShmMapResp {
    pub ptr: u64,
    pub size: u64,
    pub cache_mode: u32,
    pub reserved: u32,
}

const _: () = {
    assert!(core::mem::size_of::<HeliosShmInfo>() == 24);
    assert!(core::mem::offset_of!(HeliosShmInfo, magic) == 0);
    assert!(core::mem::offset_of!(HeliosShmInfo, version) == 4);
    assert!(core::mem::offset_of!(HeliosShmInfo, cache_mode) == 8);
    assert!(core::mem::offset_of!(HeliosShmInfo, reserved) == 12);
    assert!(core::mem::offset_of!(HeliosShmInfo, bar2_size) == 16);

    assert!(core::mem::size_of::<HeliosShmMapResp>() == 24);
    assert!(core::mem::offset_of!(HeliosShmMapResp, ptr) == 0);
    assert!(core::mem::offset_of!(HeliosShmMapResp, size) == 8);
    assert!(core::mem::offset_of!(HeliosShmMapResp, cache_mode) == 16);
    assert!(core::mem::offset_of!(HeliosShmMapResp, reserved) == 20);
};

#[cfg(target_os = "windows")]
mod win_impl {
    use super::*;
    use core::ffi::c_void;

    const INVALID_HANDLE_VALUE: isize = -1;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const OPEN_EXISTING: u32 = 3;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: isize,
        ) -> isize;
        fn DeviceIoControl(
            h_device: isize,
            dw_io_control_code: u32,
            lp_in_buffer: *const c_void,
            n_in_buffer_size: u32,
            lp_out_buffer: *mut c_void,
            n_out_buffer_size: u32,
            lp_bytes_returned: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(h_object: isize) -> i32;
    }

    fn open_device_handle() -> Result<isize, std::io::Error> {
        let wide: Vec<u16> = HELIOS_SHM_WIN_DEVICE_PATH
            .encode_utf16()
            .chain(core::iter::once(0))
            .collect();
        // SAFETY: `wide` is NUL-terminated UTF-16.
        let handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                core::ptr::null(),
                OPEN_EXISTING,
                0,
                0,
            )
        };
        if handle == INVALID_HANDLE_VALUE || handle == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(handle)
        }
    }

    fn query_info(handle: isize) -> Result<HeliosShmInfo, ShmError> {
        let mut info = HeliosShmInfo::default();
        let mut returned = 0u32;
        // SAFETY: `handle` is an open `\\.\HeliosShm` handle and `info` is a 24-byte `#[repr(C)]` struct.
        let ok = unsafe {
            DeviceIoControl(
                handle,
                IOCTL_HELIOS_SHM_GET_INFO,
                core::ptr::null(),
                0,
                (&mut info as *mut HeliosShmInfo).cast(),
                core::mem::size_of::<HeliosShmInfo>() as u32,
                &mut returned,
                core::ptr::null_mut(),
            )
        };
        if ok == 0 {
            return Err(ShmError::Io(std::io::Error::last_os_error()));
        }
        if (returned as usize) < core::mem::size_of::<HeliosShmInfo>()
            || info.magic != HELIOS_SHM_DRIVER_MAGIC
            || info.version != HELIOS_SHM_DRIVER_VERSION
            || info.bar2_size < MIN_HELIOS_SHM_BAR2_SIZE
        {
            return Err(ShmError::InvalidConfig(format!(
                "invalid helios_shm.sys info (bytes={returned}, magic={:#x}, version={}, bar2_size={})",
                info.magic, info.version, info.bar2_size
            )));
        }
        Ok(info)
    }

    /// Probes whether the native multi-process `helios_shm.sys` driver (`\\.\HeliosShm`) is
    /// installed and active without mapping BAR2 into the caller's address space.
    ///
    /// Returns `Some((bar2_size, cache_mode))` when `\\.\HeliosShm` responds with a valid
    /// `HeliosShmInfo` (`magic == 0x5348_4C48`, `version == 1`, `bar2_size >= 64 MiB`).
    pub fn probe_windows_helios_shm_driver() -> Option<(u64, u32)> {
        let handle = open_device_handle().ok()?;
        let res = query_info(handle).ok().map(|i| (i.bar2_size, i.cache_mode));
        // SAFETY: `handle` was opened by `open_device_handle` and is owned exclusively here.
        unsafe {
            let _ = CloseHandle(handle);
        }
        res
    }

    /// Opens `\\.\HeliosShm`, validates `IOCTL_HELIOS_SHM_GET_INFO`, and maps PCIe BAR2 into the
    /// calling process via `IOCTL_HELIOS_SHM_MAP`.
    pub(in crate::region) fn try_open_helios_shm_mapping(
    ) -> Result<(*mut u8, usize, isize, u32), ShmError> {
        let handle = open_device_handle()?;
        let info = match query_info(handle) {
            Ok(i) => i,
            Err(e) => {
                // SAFETY: `handle` was just opened by `open_device_handle`.
                unsafe {
                    let _ = CloseHandle(handle);
                }
                return Err(e);
            }
        };

        let mut resp = HeliosShmMapResp::default();
        let mut returned = 0u32;
        // SAFETY: `handle` is an open `\\.\HeliosShm` handle and `resp` is a 24-byte `#[repr(C)]` struct.
        let ok = unsafe {
            DeviceIoControl(
                handle,
                IOCTL_HELIOS_SHM_MAP,
                core::ptr::null(),
                0,
                (&mut resp as *mut HeliosShmMapResp).cast(),
                core::mem::size_of::<HeliosShmMapResp>() as u32,
                &mut returned,
                core::ptr::null_mut(),
            )
        };
        if ok == 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: `handle` is owned exclusively here; `MAP` failed so nothing is mapped.
            unsafe {
                let _ = CloseHandle(handle);
            }
            return Err(ShmError::Io(err));
        }

        if (returned as usize) < core::mem::size_of::<HeliosShmMapResp>()
            || resp.ptr == 0
            || resp.size < MIN_HELIOS_SHM_BAR2_SIZE
        {
            // SAFETY: Release any partial mapping and close `handle`.
            unsafe { unmap_and_close_helios_shm(handle) };
            return Err(ShmError::InvalidConfig(format!(
                "invalid helios_shm.sys map response (bytes={returned}, ptr={:#x}, size={})",
                resp.ptr, resp.size
            )));
        }

        let Ok(base_addr) = usize::try_from(resp.ptr) else {
            // SAFETY: Unmap before returning address-space error.
            unsafe { unmap_and_close_helios_shm(handle) };
            return Err(ShmError::InvalidConfig(
                "helios_shm.sys mapped pointer exceeds process address space".into(),
            ));
        };
        let Ok(len) = usize::try_from(resp.size & !(PAGE_SIZE as u64 - 1)) else {
            // SAFETY: Unmap before returning address-space error.
            unsafe { unmap_and_close_helios_shm(handle) };
            return Err(ShmError::InvalidConfig(
                "helios_shm.sys BAR2 size exceeds process address space".into(),
            ));
        };
        let cache_mode = if resp.cache_mode != 0 {
            resp.cache_mode
        } else {
            info.cache_mode
        };
        Ok((base_addr as *mut u8, len, handle, cache_mode))
    }

    /// Unmaps the calling handle's BAR2 user-mode view (`IOCTL_HELIOS_SHM_UNMAP`) and closes the handle.
    ///
    /// # Safety
    /// `device_handle` must be an owned Win32 handle opened against `\\.\HeliosShm` with no
    /// remaining live pointers to its mapped view.
    pub(in crate::region) unsafe fn unmap_and_close_helios_shm(device_handle: isize) {
        if device_handle == 0 || device_handle == INVALID_HANDLE_VALUE {
            return;
        }
        let mut bytes_ret = 0u32;
        // SAFETY: Caller transfers exclusive ownership of `device_handle`.
        unsafe {
            let _ = DeviceIoControl(
                device_handle,
                IOCTL_HELIOS_SHM_UNMAP,
                core::ptr::null(),
                0,
                core::ptr::null_mut(),
                0,
                &mut bytes_ret,
                core::ptr::null_mut(),
            );
            let _ = CloseHandle(device_handle);
        }
    }
}

#[cfg(target_os = "windows")]
pub use win_impl::probe_windows_helios_shm_driver;
#[cfg(target_os = "windows")]
pub(super) use win_impl::{try_open_helios_shm_mapping, unmap_and_close_helios_shm};

#[cfg(test)]
mod tests {
    use super::*;

    const fn ctl_code(device_type: u32, function: u32, method: u32, access: u32) -> u32 {
        (device_type << 16) | (access << 14) | (function << 2) | method
    }

    #[test]
    fn helios_shm_win_ioctl_abi_and_layouts_match_driver_contract() {
        assert_eq!(HELIOS_SHM_DRIVER_MAGIC.to_le_bytes(), *b"HLHS");
        assert_eq!(HELIOS_SHM_DRIVER_VERSION, 1);
        assert_eq!(HELIOS_SHM_CACHE_WB, 1);
        assert_eq!(HELIOS_SHM_CACHE_WC, 2);
        assert_eq!(HELIOS_SHM_WIN_DEVICE_PATH, r"\\.\HeliosShm");
        assert_eq!(IOCTL_HELIOS_SHM_GET_INFO, ctl_code(0x8000, 0x800, 0, 0));
        assert_eq!(IOCTL_HELIOS_SHM_MAP, ctl_code(0x8000, 0x801, 0, 0));
        assert_eq!(IOCTL_HELIOS_SHM_UNMAP, ctl_code(0x8000, 0x802, 0, 0));
        assert_eq!(core::mem::size_of::<HeliosShmInfo>(), 24);
        assert_eq!(core::mem::size_of::<HeliosShmMapResp>(), 24);
    }
}
