//! Windows `AF_VSOCK` (`viosock`) socket transport via Winsock2 FFI.

use super::TransportError;
use std::io::{Read, Write};
use std::sync::Once;

const AF_VSOCK_DEFAULT: i32 = 40;
const SOCK_STREAM: i32 = 1;
const SOL_SOCKET: i32 = 0xFFFF;
const SO_SNDBUF: i32 = 0x1001;
const SO_RCVBUF: i32 = 0x1002;
const SO_SNDTIMEO: i32 = 0x1005;
const SO_RCVTIMEO: i32 = 0x1006;
// Canonical virtio-win viosock.sys stream buffer size options (`vio_sockets.h`, `u64` value).
const SO_VM_SOCKETS_BUFFER_SIZE: i32 = 0x6000;
const SO_VM_SOCKETS_BUFFER_MAX_SIZE: i32 = 0x6002;
const INVALID_SOCKET: usize = usize::MAX;
const SOCKET_ERROR: i32 = -1;
// Canonical virtio-win viosock.sys IOCTL_GET_AF (vio_sockets.h).
const IOCTL_GET_AF: u32 = 0x0801_300C;
const GENERIC_READ: u32 = 0x8000_0000;
const FILE_SHARE_READ: u32 = 1;
const FILE_SHARE_WRITE: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const INVALID_HANDLE_VALUE: isize = -1;

#[repr(C)]
struct WsaData {
    data: [u8; 512],
}

#[repr(C)]
struct SockAddrVm {
    svm_family: u16,
    svm_reserved1: u16,
    svm_port: u32,
    svm_cid: u32,
}

#[link(name = "ws2_32")]
unsafe extern "system" {
    fn WSAStartup(w_version_requested: u16, lp_wsa_data: *mut WsaData) -> i32;
    fn socket(af: i32, ty: i32, protocol: i32) -> usize;
    fn connect(s: usize, name: *const SockAddrVm, namelen: i32) -> i32;
    fn setsockopt(s: usize, level: i32, optname: i32, optval: *const u8, optlen: i32) -> i32;
    fn recv(s: usize, buf: *mut u8, len: i32, flags: i32) -> i32;
    fn send(s: usize, buf: *const u8, len: i32, flags: i32) -> i32;
    fn closesocket(s: usize) -> i32;
    fn WSAGetLastError() -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileA(
        lp_file_name: *const u8,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *mut core::ffi::c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: isize,
    ) -> isize;
    fn DeviceIoControl(
        h_device: isize,
        dw_io_control_code: u32,
        lp_in_buffer: *mut core::ffi::c_void,
        n_in_buffer_size: u32,
        lp_out_buffer: *mut core::ffi::c_void,
        n_out_buffer_size: u32,
        lp_bytes_returned: *mut u32,
        lp_overlapped: *mut core::ffi::c_void,
    ) -> i32;
    fn CloseHandle(h_object: isize) -> i32;
}

fn query_viosock_af() -> Option<i32> {
    let dev_path = b"\\\\.\\Viosock\0";
    // SAFETY: Standard Win32 `CreateFileA` + `DeviceIoControl(IOCTL_GET_AF)` on `\\.\Viosock`.
    unsafe {
        let h = CreateFileA(
            dev_path.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            core::ptr::null_mut(),
            OPEN_EXISTING,
            0,
            0,
        );
        if h == INVALID_HANDLE_VALUE || h == 0 {
            return None;
        }
        let mut af: u32 = 0;
        let mut bytes_ret: u32 = 0;
        let ok = DeviceIoControl(
            h,
            IOCTL_GET_AF,
            core::ptr::null_mut(),
            0,
            (&mut af as *mut u32).cast(),
            core::mem::size_of::<u32>() as u32,
            &mut bytes_ret,
            core::ptr::null_mut(),
        );
        let _ = CloseHandle(h);
        if ok != 0 && bytes_ret as usize >= core::mem::size_of::<u32>() && af > 0 {
            Some(af as i32)
        } else {
            None
        }
    }
}

fn ensure_winsock_init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let mut wsa = WsaData { data: [0u8; 512] };
        // SAFETY: Standard Winsock 2.2 process initialization.
        unsafe {
            let _ = WSAStartup(0x0202, &mut wsa);
        }
    });
}

pub struct WinVsockStream {
    sock: usize,
}

impl WinVsockStream {
    pub fn connect(cid: u32, port: u32) -> Result<Self, TransportError> {
        ensure_winsock_init();
        let af = std::env::var("HELIOS_VSOCK_AF")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .or_else(query_viosock_af)
            .unwrap_or(AF_VSOCK_DEFAULT);
        // SAFETY: Standard Winsock2 `socket` + `connect` over `viosock.sys` `AF_VSOCK`.
        unsafe {
            let s = socket(af, SOCK_STREAM, 0);
            if s == INVALID_SOCKET {
                let code = WSAGetLastError();
                return Err(TransportError::Io(std::io::Error::from_raw_os_error(code)));
            }
            // Enlarge viosock.sys virtio-vsock credit window (`SO_VM_SOCKETS_BUFFER_MAX_SIZE` +
            // `SO_VM_SOCKETS_BUFFER_SIZE`, `u64`) BEFORE `connect` so the peer sees a wide buffer
            // instead of the 64 KiB default that caps AF_VSOCK throughput at ~12 MB/s!
            for &level in &[af, SOL_SOCKET] {
                let mut applied = false;
                for &sz in &[4 * 1024 * 1024u64, 2 * 1024 * 1024, 1024 * 1024] {
                    let _ = setsockopt(
                        s,
                        level,
                        SO_VM_SOCKETS_BUFFER_MAX_SIZE,
                        (&sz as *const u64).cast(),
                        core::mem::size_of::<u64>() as i32,
                    );
                    if setsockopt(
                        s,
                        level,
                        SO_VM_SOCKETS_BUFFER_SIZE,
                        (&sz as *const u64).cast(),
                        core::mem::size_of::<u64>() as i32,
                    ) == 0
                    {
                        applied = true;
                        break;
                    }
                }
                if applied {
                    break;
                }
            }
            // Also widen standard Winsock send/receive buffers as belt-and-suspenders.
            for &opt in &[SO_SNDBUF, SO_RCVBUF] {
                for &sz in &[4 * 1024 * 1024i32, 2 * 1024 * 1024, 1024 * 1024] {
                    if setsockopt(
                        s,
                        SOL_SOCKET,
                        opt,
                        (&sz as *const i32).cast(),
                        core::mem::size_of::<i32>() as i32,
                    ) == 0
                    {
                        break;
                    }
                }
            }
            let addr = SockAddrVm {
                svm_family: af as u16,
                svm_reserved1: 0,
                svm_port: port,
                svm_cid: cid,
            };
            if connect(s, &addr, core::mem::size_of::<SockAddrVm>() as i32) == SOCKET_ERROR {
                let code = WSAGetLastError();
                let _ = closesocket(s);
                return Err(TransportError::Io(std::io::Error::from_raw_os_error(code)));
            }
            let snd_ms: u32 = 30_000;
            let _ = setsockopt(
                s,
                SOL_SOCKET,
                SO_SNDTIMEO,
                (&snd_ms as *const u32).cast(),
                core::mem::size_of::<u32>() as i32,
            );
            Ok(Self { sock: s })
        }
    }

    pub fn set_read_timeout(&self, timeout: Option<std::time::Duration>) {
        let ms: u32 = match timeout {
            Some(d) => d.as_millis().clamp(1, u32::MAX as u128) as u32,
            None => 0,
        };
        // SAFETY: `self.sock` is an open Winsock2 socket.
        unsafe {
            let _ = setsockopt(
                self.sock,
                SOL_SOCKET,
                SO_RCVTIMEO,
                (&ms as *const u32).cast(),
                core::mem::size_of::<u32>() as i32,
            );
        }
    }
}

impl Read for WinVsockStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let cap = buf.len().min(i32::MAX as usize) as i32;
        // SAFETY: `buf` is valid for `cap` writable bytes.
        let n = unsafe { recv(self.sock, buf.as_mut_ptr(), cap, 0) };
        if n < 0 {
            let code = unsafe { WSAGetLastError() };
            Err(std::io::Error::from_raw_os_error(code))
        } else {
            Ok(n as usize)
        }
    }
}

impl Write for WinVsockStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let cap = buf.len().min(i32::MAX as usize) as i32;
        // SAFETY: `buf` is valid for `cap` readable bytes.
        let n = unsafe { send(self.sock, buf.as_ptr(), cap, 0) };
        if n < 0 {
            let code = unsafe { WSAGetLastError() };
            Err(std::io::Error::from_raw_os_error(code))
        } else {
            Ok(n as usize)
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for WinVsockStream {
    fn drop(&mut self) {
        if self.sock != INVALID_SOCKET {
            // SAFETY: `self.sock` is an owned Winsock2 socket handle.
            unsafe {
                let _ = closesocket(self.sock);
            }
            self.sock = INVALID_SOCKET;
        }
    }
}
