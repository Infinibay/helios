//! WSI Swapchain Backing & Zero-Copy Present IPC (`HPRS` + `ReadbackShm` / `ReadbackStream`,
//! Specs 04 §2 & 05 §4.3).
//!
//! - Creates offscreen (optionally `OPAQUE_FD` exportable) swapchain `VkImage`s + backing
//!   `VkDeviceMemory` + a per-swapchain timeline semaphore.
//! - Supports `DirectZeroCopy` (Unix `SOCK_SEQPACKET` `/run/helios/present.sock` with `SCM_RIGHTS`
//!   FD handoff using exact 152 B `RegisterSwapchainImage` / 64 B `PresentSlot` / 48 B `PresentAck`
//!   / 24 B `UnregisterSurface`), **`ReadbackShm`** (direct `vkCmdCopyImageToBuffer(rowLen=0)` into
//!   guest's `COHERENT_SHM` `VkBuffer` with 0 host `memcpy`), and **`ReadbackStream`** fallback.
//! - Updates per-swapchain `present_id_sync_slot` & `timeline_sync_slot` in `HostStatusBlock`!

use ash::vk;
use helios_proto::handle::HeliosHandle;
use helios_proto::present::{
    PresentAck, PresentMode, PresentSlot, RegisterSwapchainImage, UnregisterSurface,
    HELIOS_PRESENT_MAGIC, HPRS_MSG_PRESENT_ACK, HPRS_MSG_PRESENT_SLOT,
    HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE, HPRS_MSG_UNREGISTER_SURFACE, REG_FLAG_HAS_TIMELINE_SEM,
    REG_FLAG_OPAQUE_FD,
};
use parking_lot::Mutex;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

/// Maximum swapchain dimensions & image counts accepted from untrusted guests.
pub const MAX_SWAPCHAIN_DIM: u32 = 16_384;
pub const MAX_SWAPCHAIN_IMAGES: usize = 16;

pub struct SwapchainImageEntry {
    pub image_handle: HeliosHandle,
    pub vk_image: vk::Image,
    pub vk_memory: vk::DeviceMemory,
    pub memory_size: u64,
    pub exported_mem_fd: Option<i32>,
    /// Tracks whether the image has already been transitioned out of `UNDEFINED`.
    pub initialized: bool,
}

pub struct HostSwapchainEntry {
    pub surface_id: u64,
    pub width: u32,
    pub height: u32,
    pub vk_format: i32,
    pub mode: PresentMode,
    pub timeline_sync_slot: u16,
    pub present_id_sync_slot: u16,
    pub timeline_sem: vk::Semaphore,
    pub exported_sem_fd: Option<i32>,
    pub timeline_counter: u64,
    pub last_completed_present_id: u64,
    pub images: Vec<SwapchainImageEntry>,
    /// Lazy tight-stride `HOST_CACHED` staging buffer used ONLY for `ReadbackStream`.
    pub stream_staging_buf: vk::Buffer,
    pub stream_staging_mem: vk::DeviceMemory,
    pub stream_staging_size: u64,
}

impl HostSwapchainEntry {
    pub fn bytes_per_pixel(vk_format: i32) -> u32 {
        match vk::Format::from_raw(vk_format) {
            vk::Format::R16G16B16A16_SFLOAT | vk::Format::R16G16B16A16_UNORM => 8,
            vk::Format::R5G6B5_UNORM_PACK16 => 2,
            _ => 4, // B8G8R8A8 / R8G8B8A8 / A2B10G10R10
        }
    }

    pub fn vk_format_to_drm_fourcc(vk_format: i32) -> u32 {
        match vk::Format::from_raw(vk_format) {
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => u32::from_le_bytes(*b"XR24"),
            vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => u32::from_le_bytes(*b"XB24"),
            vk::Format::A2B10G10R10_UNORM_PACK32 => u32::from_le_bytes(*b"AB30"),
            vk::Format::R16G16B16A16_SFLOAT => u32::from_le_bytes(*b"AB4H"),
            _ => u32::from_le_bytes(*b"XR24"),
        }
    }
}

/// Optional Unix `SOCK_SEQPACKET` client speaking `HPRS` to `infinigpu-host` (`/run/helios/present.sock`).
/// Enforces bounded `SO_RCVTIMEO`/`SO_SNDTIMEO` and automatic reconnect on broken pipe.
pub struct PresentIpcClient {
    #[cfg(unix)]
    path: Option<PathBuf>,
    #[cfg(unix)]
    sock: Mutex<Option<OwnedFd>>,
}

impl PresentIpcClient {
    pub fn connect_optional(path: Option<&Path>) -> Self {
        #[cfg(unix)]
        {
            let sock = path.and_then(|p| connect_seqpacket(p).ok());
            Self {
                path: path.map(Path::to_path_buf),
                sock: Mutex::new(sock),
            }
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            Self {}
        }
    }

    pub fn is_connected(&self) -> bool {
        #[cfg(unix)]
        {
            let mut g = self.sock.lock();
            if g.is_some() {
                return true;
            }
            if let Some(ref p) = self.path {
                if let Ok(fd) = connect_seqpacket(p) {
                    *g = Some(fd);
                    return true;
                }
            }
            false
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    #[cfg(unix)]
    fn try_reconnect_locked(&self, guard: &mut Option<OwnedFd>) -> bool {
        *guard = None;
        if let Some(ref p) = self.path {
            if let Ok(fd) = connect_seqpacket(p) {
                *guard = Some(fd);
                return true;
            }
        }
        false
    }

    pub fn register_swapchain_image(
        &self,
        msg: &RegisterSwapchainImage,
        image_fd: i32,
        sem_fd: Option<i32>,
    ) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            let mut g = self.sock.lock();
            if g.is_none() && !self.try_reconnect_locked(&mut g) {
                return Ok(());
            }
            let mut fds = Vec::with_capacity(2);
            fds.push(image_fd);
            if let Some(sfd) = sem_fd {
                fds.push(sfd);
            }
            let raw = bytemuck::bytes_of(msg);
            let res = send_seqpacket_with_fds(g.as_ref().unwrap().as_raw_fd(), raw, &fds);
            match res {
                Ok(()) => Ok(()),
                Err(e) if is_broken_pipe(&e) && self.try_reconnect_locked(&mut g) => {
                    send_seqpacket_with_fds(g.as_ref().unwrap().as_raw_fd(), raw, &fds)
                }
                Err(e) => {
                    if is_broken_pipe(&e) {
                        *g = None;
                    }
                    Err(e)
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (msg, image_fd, sem_fd);
            Ok(())
        }
    }

    pub fn send_present_slot(&self, msg: &PresentSlot) -> std::io::Result<Option<PresentAck>> {
        #[cfg(unix)]
        {
            let mut g = self.sock.lock();
            if g.is_none() && !self.try_reconnect_locked(&mut g) {
                return Ok(None);
            }
            let raw = bytemuck::bytes_of(msg);
            for attempt in 0..2 {
                let fd = match g.as_ref() {
                    Some(s) => s.as_raw_fd(),
                    None => return Ok(None),
                };
                if let Err(e) = send_seqpacket_with_fds(fd, raw, &[]) {
                    if attempt == 0 && is_broken_pipe(&e) && self.try_reconnect_locked(&mut g) {
                        continue;
                    }
                    if is_broken_pipe(&e) {
                        *g = None;
                    }
                    return Err(e);
                }
                let mut buf = [0u8; core::mem::size_of::<PresentAck>()];
                let n = loop {
                    // SAFETY: `fd` is a valid connected `SOCK_SEQPACKET` FD and `buf` is writable.
                    let rc = unsafe { libc::recv(fd, buf.as_mut_ptr().cast(), buf.len(), 0) };
                    if rc < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        if attempt == 0 && is_broken_pipe(&err) && self.try_reconnect_locked(&mut g)
                        {
                            break -2isize;
                        }
                        if is_broken_pipe(&err) {
                            *g = None;
                        }
                        return Err(err);
                    }
                    break rc;
                };
                if n == -2 {
                    continue;
                }
                if n == 0 {
                    // Peer closed SEQPACKET connection; reconnect lazily on next present.
                    *g = None;
                    return Ok(None);
                }
                if n == buf.len() as isize {
                    if let Ok(ack) = bytemuck::try_from_bytes::<PresentAck>(&buf) {
                        if ack.magic == HELIOS_PRESENT_MAGIC && ack.msg_type == HPRS_MSG_PRESENT_ACK
                        {
                            return Ok(Some(*ack));
                        }
                    }
                }
                return Ok(None);
            }
            Ok(None)
        }
        #[cfg(not(unix))]
        {
            let _ = msg;
            Ok(None)
        }
    }

    pub fn unregister_surface(&self, vm_id_hash: u64, surface_id: u64) {
        let msg = UnregisterSurface {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_UNREGISTER_SURFACE,
            flags: 0,
            vm_id_hash,
            surface_id,
        };
        #[cfg(unix)]
        {
            let mut g = self.sock.lock();
            if let Some(sock) = g.as_ref() {
                if let Err(e) =
                    send_seqpacket_with_fds(sock.as_raw_fd(), bytemuck::bytes_of(&msg), &[])
                {
                    if is_broken_pipe(&e) {
                        *g = None;
                    }
                }
            }
        }
        #[cfg(not(unix))]
        let _ = msg;
    }
}

#[cfg(unix)]
fn is_broken_pipe(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::NotConnected
            | std::io::ErrorKind::UnexpectedEof
    )
}

/// Computes a stable 64-bit hash of `vm_id` for `HPRS` messages.
pub fn hash_vm_id(vm_id: &str) -> u64 {
    let d = crate::cache::blake3_hash(vm_id.as_bytes());
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

/// Helper building a canonical 152-byte `RegisterSwapchainImage` `HPRS` payload.
#[allow(clippy::too_many_arguments)]
pub fn build_register_swapchain_msg(
    vm_id_str: &str,
    surface_id: u64,
    image_index: u32,
    width: u32,
    height: u32,
    vk_format: i32,
    stride: u32,
    allocation_size: u64,
    memory_type_index: u32,
    gpu_index: u32,
    has_timeline_sem: bool,
    drm_modifier: u64,
    is_dma_buf: bool,
) -> RegisterSwapchainImage {
    let mut vm_id = [0u8; 64];
    let bytes = vm_id_str.as_bytes();
    let n = bytes.len().min(64);
    vm_id[..n].copy_from_slice(&bytes[..n]);
    let mut flags = if is_dma_buf { 0 } else { REG_FLAG_OPAQUE_FD };
    if has_timeline_sem {
        flags |= REG_FLAG_HAS_TIMELINE_SEM;
    }
    RegisterSwapchainImage {
        magic: HELIOS_PRESENT_MAGIC,
        msg_type: HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
        flags,
        vm_id_hash: hash_vm_id(vm_id_str),
        vm_id,
        surface_id,
        image_index,
        width,
        height,
        vk_format,
        drm_fourcc: HostSwapchainEntry::vk_format_to_drm_fourcc(vk_format),
        _pad_fourcc: 0,
        drm_modifier,
        stride,
        plane_count: 1,
        _pad_stride: [0; 3],
        offset: 0,
        allocation_size,
        memory_type_index,
        gpu_index,
    }
}

/// Helper building a canonical 64-byte `PresentSlot` `HPRS` payload.
#[allow(clippy::too_many_arguments)]
pub fn build_present_slot_msg(
    vm_id_hash: u64,
    surface_id: u64,
    present_id: u64,
    image_index: u32,
    flags: u16,
    wait_timeline_value: u64,
    signal_timeline_value: u64,
    guest_submit_ns: u64,
) -> PresentSlot {
    PresentSlot {
        magic: HELIOS_PRESENT_MAGIC,
        msg_type: HPRS_MSG_PRESENT_SLOT,
        flags,
        vm_id_hash,
        surface_id,
        image_index,
        reserved: 0,
        wait_timeline_value,
        signal_timeline_value,
        present_id,
        guest_submit_ns,
    }
}

pub fn monotonic_ns() -> u64 {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid stack `timespec`.
        unsafe {
            libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        }
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    }
    #[cfg(not(unix))]
    {
        0
    }
}

#[cfg(unix)]
fn connect_seqpacket(path: &Path) -> std::io::Result<OwnedFd> {
    use std::os::unix::ffi::OsStrExt;
    let raw_bytes = path.as_os_str().as_bytes();
    // SAFETY: `libc::sockaddr_un` is a plain C POD struct where all-zero is a valid initial state.
    let mut addr: libc::sockaddr_un = unsafe { core::mem::zeroed() };
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    if raw_bytes.len() >= addr.sun_path.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "present socket path too long",
        ));
    }
    for (i, &b) in raw_bytes.iter().enumerate() {
        addr.sun_path[i] = b as libc::c_char;
    }
    // SAFETY: Standard POSIX `socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0)`.
    let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC, 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` was just returned by `socket`.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: `addr` is properly populated `sockaddr_un`.
    let rc = unsafe {
        libc::connect(
            owned.as_raw_fd(),
            (&addr as *const libc::sockaddr_un).cast(),
            core::mem::size_of::<libc::sockaddr_un>() as libc::socklen_t,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // Enforce bounded send/receive timeouts so a stalled compositor/encoder never blocks helios-host forever.
    let tv = libc::timeval {
        tv_sec: 0,
        tv_usec: 500_000,
    };
    // SAFETY: `owned` is a valid socket FD and `tv` is a stack `timeval`.
    unsafe {
        let _ = libc::setsockopt(
            owned.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_RCVTIMEO,
            (&tv as *const libc::timeval).cast(),
            core::mem::size_of::<libc::timeval>() as libc::socklen_t,
        );
        let _ = libc::setsockopt(
            owned.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_SNDTIMEO,
            (&tv as *const libc::timeval).cast(),
            core::mem::size_of::<libc::timeval>() as libc::socklen_t,
        );
    }
    Ok(owned)
}

#[cfg(unix)]
fn send_seqpacket_with_fds(sock: RawFd, payload: &[u8], fds: &[RawFd]) -> std::io::Result<()> {
    let mut iov = libc::iovec {
        iov_base: payload.as_ptr() as *mut libc::c_void,
        iov_len: payload.len(),
    };
    #[repr(C, align(8))]
    struct CmsgBuf([u8; 64]);
    let mut cmsg_buf = CmsgBuf([0u8; 64]);
    // SAFETY: `libc::msghdr` is a plain C POD struct where all-zero is a valid initial state.
    let mut msg: libc::msghdr = unsafe { core::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;

    if !fds.is_empty() {
        let fd_bytes = core::mem::size_of_val(fds);
        // SAFETY: Computing CMSG_SPACE for `fds.len() <= 2` fits well inside 64 bytes.
        let space = unsafe { libc::CMSG_SPACE(fd_bytes as u32) as usize };
        if space > cmsg_buf.0.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "too many SCM_RIGHTS FDs",
            ));
        }
        msg.msg_control = cmsg_buf.0.as_mut_ptr().cast();
        msg.msg_controllen = space as _;
        // SAFETY: `msg_control` is 8-byte aligned and sized to `space`; we null-check `CMSG_FIRSTHDR`.
        unsafe {
            let cmsg = libc::CMSG_FIRSTHDR(&msg);
            if cmsg.is_null() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "CMSG_FIRSTHDR returned null",
                ));
            }
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = libc::CMSG_LEN(fd_bytes as u32) as _;
            core::ptr::copy_nonoverlapping(
                fds.as_ptr().cast::<u8>(),
                libc::CMSG_DATA(cmsg),
                fd_bytes,
            );
        }
    }

    loop {
        // SAFETY: `sock` is a valid connected `SOCK_SEQPACKET` FD and `msg` points to valid buffers.
        let sent = unsafe { libc::sendmsg(sock, &msg, libc::MSG_NOSIGNAL) };
        if sent >= 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}
