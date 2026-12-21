//! Linux dynamic library loader helper and Wayland `wl_shm` double-buffered presenter.

// ---------------------------------------------------------------------------
// Linux dynamic loader helper (zero hard GUI link dependencies)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
pub(super) mod linux_dl {
    use std::ffi::{c_char, c_int, c_void};

    pub const RTLD_LAZY: c_int = 0x00001;
    pub const RTLD_LOCAL: c_int = 0x00000;

    unsafe extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    /// # Safety
    /// `handle` must be a valid `dlopen` handle and `name` NUL-terminated; `T` must match the C symbol ABI.
    pub unsafe fn sym<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
        // SAFETY: Caller guarantees valid `handle` and NUL-terminated `name`.
        let p = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
        if p.is_null() {
            None
        } else {
            // SAFETY: Non-null symbol pointer cast to matching `extern "C" fn` type `T`.
            Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
        }
    }
}

// ---------------------------------------------------------------------------
// Linux Wayland `wl_shm` presenter (double-buffered, dynamic libwayland-client)
// ---------------------------------------------------------------------------

use super::pixels::{copy_rows_to_bgra, copy_rows_to_bgra_from_ptr, is_rgba_format};
use ash::vk;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

const WL_DISPLAY_GET_REGISTRY: u32 = 1;
const WL_REGISTRY_BIND: u32 = 0;
const WL_SHM_CREATE_POOL: u32 = 0;
const WL_SHM_POOL_CREATE_BUFFER: u32 = 0;
const WL_SHM_POOL_DESTROY: u32 = 1;
const WL_BUFFER_DESTROY: u32 = 0;
const WL_SURFACE_ATTACH: u32 = 1;
const WL_SURFACE_DAMAGE: u32 = 2;
const WL_SURFACE_COMMIT: u32 = 6;
const WL_SHM_FORMAT_ARGB8888: u32 = 0;
const WL_SHM_FORMAT_XRGB8888: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
union WlArgument {
    i: i32,
    u: u32,
    s: *const c_char,
    o: *mut c_void,
    n: u32,
    h: i32,
}

#[repr(C)]
struct WlRegistryListener {
    global: unsafe extern "C" fn(
        data: *mut c_void,
        registry: *mut c_void,
        name: u32,
        interface: *const c_char,
        version: u32,
    ),
    global_remove: unsafe extern "C" fn(data: *mut c_void, registry: *mut c_void, name: u32),
}

#[repr(C)]
struct WlBufferListener {
    release: unsafe extern "C" fn(data: *mut c_void, wl_buffer: *mut c_void),
}

static WL_BUFFER_LISTENER: WlBufferListener = WlBufferListener {
    release: on_buffer_release,
};

unsafe extern "C" fn on_buffer_release(data: *mut c_void, _wl_buffer: *mut c_void) {
    if !data.is_null() {
        // SAFETY: `data` points to a heap-pinned `AtomicBool` owned by `ShmSlot`
        // whose lifetime outlives the Wayland `wl_buffer` proxy (M4 fix).
        let busy = unsafe { &*(data.cast::<AtomicBool>()) };
        busy.store(false, Ordering::Release);
    }
}

struct WaylandApi {
    _lib: usize,
    display_create_queue: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    display_dispatch_queue_pending: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    display_roundtrip_queue: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    display_flush: unsafe extern "C" fn(*mut c_void) -> c_int,
    display_get_error: unsafe extern "C" fn(*mut c_void) -> c_int,
    event_queue_destroy: unsafe extern "C" fn(*mut c_void),
    proxy_create_wrapper: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    proxy_wrapper_destroy: unsafe extern "C" fn(*mut c_void),
    proxy_set_queue: unsafe extern "C" fn(*mut c_void, *mut c_void),
    proxy_add_listener: unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int,
    proxy_marshal_array: unsafe extern "C" fn(*mut c_void, u32, *mut WlArgument),
    proxy_marshal_array_constructor:
        unsafe extern "C" fn(*mut c_void, u32, *mut WlArgument, *const c_void) -> *mut c_void,
    proxy_marshal_array_constructor_versioned:
        unsafe extern "C" fn(*mut c_void, u32, *mut WlArgument, *const c_void, u32) -> *mut c_void,
    proxy_destroy: unsafe extern "C" fn(*mut c_void),
    registry_interface: usize,
    shm_interface: usize,
    shm_pool_interface: usize,
    buffer_interface: usize,
}

// SAFETY: Function pointers and immutable `wl_interface` symbols loaded from libwayland-client.
unsafe impl Send for WaylandApi {}
// SAFETY: Immutable symbol table shared across threads.
unsafe impl Sync for WaylandApi {}

fn api() -> Option<&'static WaylandApi> {
    static API: OnceLock<Option<WaylandApi>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: Dynamic loading of standard `libwayland-client.so.0` symbols.
        unsafe {
            let lib = linux_dl::dlopen(
                c"libwayland-client.so.0".as_ptr(),
                linux_dl::RTLD_LAZY | linux_dl::RTLD_LOCAL,
            );
            if lib.is_null() {
                return None;
            }
            let reg_if = linux_dl::dlsym(lib, c"wl_registry_interface".as_ptr()) as usize;
            let shm_if = linux_dl::dlsym(lib, c"wl_shm_interface".as_ptr()) as usize;
            let pool_if = linux_dl::dlsym(lib, c"wl_shm_pool_interface".as_ptr()) as usize;
            let buf_if = linux_dl::dlsym(lib, c"wl_buffer_interface".as_ptr()) as usize;
            if reg_if == 0 || shm_if == 0 || pool_if == 0 || buf_if == 0 {
                return None;
            }
            Some(WaylandApi {
                _lib: lib as usize,
                display_create_queue: linux_dl::sym(lib, b"wl_display_create_queue\0")?,
                display_dispatch_queue_pending: linux_dl::sym(
                    lib,
                    b"wl_display_dispatch_queue_pending\0",
                )?,
                display_roundtrip_queue: linux_dl::sym(lib, b"wl_display_roundtrip_queue\0")?,
                display_flush: linux_dl::sym(lib, b"wl_display_flush\0")?,
                display_get_error: linux_dl::sym(lib, b"wl_display_get_error\0")?,
                event_queue_destroy: linux_dl::sym(lib, b"wl_event_queue_destroy\0")?,
                proxy_create_wrapper: linux_dl::sym(lib, b"wl_proxy_create_wrapper\0")?,
                proxy_wrapper_destroy: linux_dl::sym(lib, b"wl_proxy_wrapper_destroy\0")?,
                proxy_set_queue: linux_dl::sym(lib, b"wl_proxy_set_queue\0")?,
                proxy_add_listener: linux_dl::sym(lib, b"wl_proxy_add_listener\0")?,
                proxy_marshal_array: linux_dl::sym(lib, b"wl_proxy_marshal_array\0")?,
                proxy_marshal_array_constructor: linux_dl::sym(
                    lib,
                    b"wl_proxy_marshal_array_constructor\0",
                )?,
                proxy_marshal_array_constructor_versioned: linux_dl::sym(
                    lib,
                    b"wl_proxy_marshal_array_constructor_versioned\0",
                )?,
                proxy_destroy: linux_dl::sym(lib, b"wl_proxy_destroy\0")?,
                registry_interface: reg_if,
                shm_interface: shm_if,
                shm_pool_interface: pool_if,
                buffer_interface: buf_if,
            })
        }
    })
    .as_ref()
}

struct RegistryProbe {
    api: &'static WaylandApi,
    shm_proxy: *mut c_void,
}

unsafe extern "C" fn on_registry_global(
    data: *mut c_void,
    registry: *mut c_void,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    if data.is_null() || interface.is_null() {
        return;
    }
    // SAFETY: `data` points to live `RegistryProbe` on stack during roundtrip.
    let probe = unsafe { &mut *(data.cast::<RegistryProbe>()) };
    if !probe.shm_proxy.is_null() {
        return;
    }
    // SAFETY: Wayland passes valid NUL-terminated interface name.
    let Ok(iface) = unsafe { CStr::from_ptr(interface) }.to_str() else {
        return;
    };
    if iface == "wl_shm" {
        let bind_ver = version.min(1);
        let mut args = [
            WlArgument { u: name },
            WlArgument { s: interface },
            WlArgument { u: bind_ver },
            WlArgument { o: ptr::null_mut() },
        ];
        // SAFETY: Standard Wayland registry bind call.
        probe.shm_proxy = unsafe {
            (probe.api.proxy_marshal_array_constructor_versioned)(
                registry,
                WL_REGISTRY_BIND,
                args.as_mut_ptr(),
                probe.api.shm_interface as *const c_void,
                bind_ver,
            )
        };
    }
}

unsafe extern "C" fn on_registry_global_remove(
    _data: *mut c_void,
    _registry: *mut c_void,
    _name: u32,
) {
}

struct ShmSlot {
    fd: c_int,
    ptr: *mut u8,
    len: usize,
    width: u32,
    height: u32,
    wl_buffer: *mut c_void,
    /// Heap-pinned compositor-in-use flag cleared by `wl_buffer.release` (M4 fix).
    busy: Box<AtomicBool>,
}

// SAFETY: `ShmSlot` is only accessed under `IcdSwapchain::presenter` mutex.
unsafe impl Send for ShmSlot {}

impl ShmSlot {
    fn destroy(&mut self, wl: &WaylandApi) {
        // SAFETY: Valid handles created by `ShmSlot::create`.
        // Destroying `wl_buffer` BEFORE `self.busy` drops guarantees `on_buffer_release`
        // can never dereference freed memory.
        unsafe {
            if !self.wl_buffer.is_null() {
                let mut args: [WlArgument; 0] = [];
                (wl.proxy_marshal_array)(self.wl_buffer, WL_BUFFER_DESTROY, args.as_mut_ptr());
                (wl.proxy_destroy)(self.wl_buffer);
                self.wl_buffer = ptr::null_mut();
            }
            if !self.ptr.is_null() && self.len > 0 {
                libc::munmap(self.ptr.cast::<c_void>(), self.len);
                self.ptr = ptr::null_mut();
            }
            if self.fd >= 0 {
                libc::close(self.fd);
                self.fd = -1;
            }
        }
    }
}

pub struct WaylandPresenter {
    display: usize,
    surface: usize,
    use_alpha: bool,
    queue: usize,
    shm: usize,
    slots: Vec<Option<ShmSlot>>,
    next_slot: usize,
}

impl WaylandPresenter {
    pub fn new(display: usize, surface: usize, use_alpha: bool) -> Self {
        Self {
            display,
            surface,
            use_alpha,
            queue: 0,
            shm: 0,
            slots: vec![None, None, None],
            next_slot: 0,
        }
    }

    fn ensure_shm(&mut self, wl: &'static WaylandApi) -> bool {
        if self.shm != 0 {
            return true;
        }
        let dpy = self.display as *mut c_void;
        if dpy.is_null() {
            return false;
        }
        // SAFETY: Standard Wayland private event queue + registry roundtrip.
        unsafe {
            if (wl.display_get_error)(dpy) != 0 {
                return false;
            }
            let queue = (wl.display_create_queue)(dpy);
            if queue.is_null() {
                return false;
            }
            let wrapper = (wl.proxy_create_wrapper)(dpy);
            if wrapper.is_null() {
                (wl.event_queue_destroy)(queue);
                return false;
            }
            (wl.proxy_set_queue)(wrapper, queue);
            let mut reg_args = [WlArgument { o: ptr::null_mut() }];
            let registry = (wl.proxy_marshal_array_constructor)(
                wrapper,
                WL_DISPLAY_GET_REGISTRY,
                reg_args.as_mut_ptr(),
                wl.registry_interface as *const c_void,
            );
            if registry.is_null() {
                (wl.proxy_wrapper_destroy)(wrapper);
                (wl.event_queue_destroy)(queue);
                return false;
            }
            let mut probe = RegistryProbe {
                api: wl,
                shm_proxy: ptr::null_mut(),
            };
            let listener = WlRegistryListener {
                global: on_registry_global,
                global_remove: on_registry_global_remove,
            };
            (wl.proxy_add_listener)(
                registry,
                (&listener as *const WlRegistryListener).cast::<c_void>(),
                (&mut probe as *mut RegistryProbe).cast::<c_void>(),
            );
            let rc = (wl.display_roundtrip_queue)(dpy, queue);
            (wl.proxy_destroy)(registry);
            (wl.proxy_wrapper_destroy)(wrapper);
            if rc < 0 || probe.shm_proxy.is_null() {
                (wl.event_queue_destroy)(queue);
                return false;
            }
            self.queue = queue as usize;
            self.shm = probe.shm_proxy as usize;
            true
        }
    }

    /// Zero-staging present copying directly from a validated raw SHM pointer into `wl_shm`.
    ///
    /// # Safety
    /// `src_ptr` must be valid for reads of `src_len` bytes for the duration of this call.
    pub unsafe fn present_from_raw_ptr(
        &mut self,
        width: u32,
        height: u32,
        src_stride: u32,
        format: i32,
        src_ptr: *const u8,
        src_len: usize,
    ) -> vk::Result {
        self.present_with(width, height, |dst, tight_stride| unsafe {
            copy_rows_to_bgra_from_ptr(
                src_ptr,
                src_len,
                src_stride as usize,
                dst,
                tight_stride,
                width as usize,
                height as usize,
                is_rgba_format(format),
            )
        })
    }

    pub fn present(
        &mut self,
        width: u32,
        height: u32,
        src_stride: u32,
        format: i32,
        pixels: &[u8],
    ) -> vk::Result {
        self.present_with(width, height, |dst, tight_stride| {
            copy_rows_to_bgra(
                pixels,
                src_stride as usize,
                dst,
                tight_stride,
                width as usize,
                height as usize,
                is_rgba_format(format),
            )
        })
    }

    fn present_with(
        &mut self,
        width: u32,
        height: u32,
        fill_dst: impl FnOnce(&mut [u8], usize) -> bool,
    ) -> vk::Result {
        let Some(wl) = api() else {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        };
        if !self.ensure_shm(wl) {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        let Some(tight_stride) = (width as usize).checked_mul(4) else {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        };
        let Some(byte_len) = tight_stride.checked_mul(height as usize) else {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        };
        if byte_len == 0 || byte_len > i32::MAX as usize {
            return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        }
        let dpy = self.display as *mut c_void;
        let queue = self.queue as *mut c_void;
        // Pump pending `wl_buffer.release` events on our private queue (M4 fix).
        // SAFETY: `dpy` and `queue` validated in `ensure_shm`.
        unsafe {
            let _ = (wl.display_dispatch_queue_pending)(dpy, queue);
        }

        // Pick a non-busy slot; NEVER overwrite a busy `wl_buffer`! If all current slots are
        // held by the compositor, pump/roundtrip, grow up to 8 slots, or wait for release.
        const MAX_WL_SLOTS: usize = 8;
        let find_free_slot = |slots: &[Option<ShmSlot>], start: usize| -> Option<usize> {
            if slots.is_empty() {
                return None;
            }
            for step in 0..slots.len() {
                let i = (start + step) % slots.len();
                match &slots[i] {
                    None => return Some(i),
                    Some(s) if !s.busy.load(Ordering::Acquire) => return Some(i),
                    Some(_) => {}
                }
            }
            None
        };
        let slot_idx = match find_free_slot(&self.slots, self.next_slot) {
            Some(i) => i,
            None => {
                // SAFETY: Private Wayland event queue roundtrip collects pending release events.
                unsafe {
                    let _ = (wl.display_roundtrip_queue)(dpy, queue);
                }
                if let Some(i) = find_free_slot(&self.slots, self.next_slot) {
                    i
                } else if self.slots.len() < MAX_WL_SLOTS {
                    self.slots.push(None);
                    self.slots.len() - 1
                } else {
                    // All 8 slots are held by the compositor: wait up to 50 roundtrips for release.
                    let mut released = None;
                    for _ in 0..50 {
                        unsafe {
                            if (wl.display_roundtrip_queue)(dpy, queue) < 0 {
                                return vk::Result::ERROR_SURFACE_LOST_KHR;
                            }
                        }
                        if let Some(i) = find_free_slot(&self.slots, self.next_slot) {
                            released = Some(i);
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    let Some(i) = released else {
                        return vk::Result::ERROR_OUT_OF_DATE_KHR;
                    };
                    i
                }
            }
        };
        self.next_slot = (slot_idx + 1) % self.slots.len();

        let need_recreate = match &self.slots[slot_idx] {
            Some(s) => s.width != width || s.height != height || s.len < byte_len,
            None => true,
        };
        if need_recreate {
            if let Some(mut old) = self.slots[slot_idx].take() {
                if old.busy.load(Ordering::Acquire) {
                    // SAFETY: Wait for compositor release before destroying an active buffer.
                    unsafe {
                        let _ = (wl.display_roundtrip_queue)(dpy, queue);
                    }
                }
                old.destroy(wl);
            }
            // SAFETY: `memfd_create` + `ftruncate` + `mmap` + `wl_shm::create_pool`.
            let created = unsafe {
                let fd = libc::memfd_create(c"helios-wl-shm".as_ptr(), libc::MFD_CLOEXEC as c_uint);
                if fd < 0 {
                    return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                }
                if libc::ftruncate(fd, byte_len as libc::off_t) != 0 {
                    libc::close(fd);
                    return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                }
                let ptr = libc::mmap(
                    ptr::null_mut(),
                    byte_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    0,
                );
                if ptr == libc::MAP_FAILED || ptr.is_null() {
                    libc::close(fd);
                    return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                }
                let mut pool_args = [
                    WlArgument { o: ptr::null_mut() },
                    WlArgument { h: fd },
                    WlArgument { i: byte_len as i32 },
                ];
                let pool = (wl.proxy_marshal_array_constructor)(
                    self.shm as *mut c_void,
                    WL_SHM_CREATE_POOL,
                    pool_args.as_mut_ptr(),
                    wl.shm_pool_interface as *const c_void,
                );
                if pool.is_null() {
                    libc::munmap(ptr, byte_len);
                    libc::close(fd);
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
                let mut buf_args = [
                    WlArgument { o: ptr::null_mut() },
                    WlArgument { i: 0 },
                    WlArgument { i: width as i32 },
                    WlArgument { i: height as i32 },
                    WlArgument {
                        i: tight_stride as i32,
                    },
                    WlArgument {
                        u: if self.use_alpha {
                            WL_SHM_FORMAT_ARGB8888
                        } else {
                            WL_SHM_FORMAT_XRGB8888
                        },
                    },
                ];
                let wl_buf = (wl.proxy_marshal_array_constructor)(
                    pool,
                    WL_SHM_POOL_CREATE_BUFFER,
                    buf_args.as_mut_ptr(),
                    wl.buffer_interface as *const c_void,
                );
                let mut destroy_args: [WlArgument; 0] = [];
                (wl.proxy_marshal_array)(pool, WL_SHM_POOL_DESTROY, destroy_args.as_mut_ptr());
                (wl.proxy_destroy)(pool);
                if wl_buf.is_null() {
                    libc::munmap(ptr, byte_len);
                    libc::close(fd);
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
                let busy = Box::new(AtomicBool::new(false));
                let busy_ptr = (&*busy as *const AtomicBool) as *mut c_void;
                (wl.proxy_set_queue)(wl_buf, queue);
                (wl.proxy_add_listener)(
                    wl_buf,
                    (&WL_BUFFER_LISTENER as *const WlBufferListener).cast::<c_void>(),
                    busy_ptr,
                );
                ShmSlot {
                    fd,
                    ptr: ptr.cast::<u8>(),
                    len: byte_len,
                    width,
                    height,
                    wl_buffer: wl_buf,
                    busy,
                }
            };
            self.slots[slot_idx] = Some(created);
        }

        let Some(slot) = self.slots[slot_idx].as_mut() else {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        };
        // SAFETY: `slot.ptr` is mapped for `slot.len >= byte_len` bytes and not busy.
        let dst = unsafe { slice::from_raw_parts_mut(slot.ptr, byte_len) };
        if !fill_dst(dst, tight_stride) {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }

        let surface = self.surface as *mut c_void;
        // Mark busy BEFORE commit so the compositor's `wl_buffer.release` clears it (M4 fix).
        slot.busy.store(true, Ordering::Release);
        // SAFETY: Attaching valid `wl_buffer` to `wl_surface` and committing.
        unsafe {
            let mut attach_args = [
                WlArgument { o: slot.wl_buffer },
                WlArgument { i: 0 },
                WlArgument { i: 0 },
            ];
            (wl.proxy_marshal_array)(surface, WL_SURFACE_ATTACH, attach_args.as_mut_ptr());
            let mut dmg_args = [
                WlArgument { i: 0 },
                WlArgument { i: 0 },
                WlArgument { i: width as i32 },
                WlArgument { i: height as i32 },
            ];
            (wl.proxy_marshal_array)(surface, WL_SURFACE_DAMAGE, dmg_args.as_mut_ptr());
            let mut commit_args: [WlArgument; 0] = [];
            (wl.proxy_marshal_array)(surface, WL_SURFACE_COMMIT, commit_args.as_mut_ptr());
            if (wl.display_flush)(dpy) < 0 {
                slot.busy.store(false, Ordering::Release);
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            }
        }
        vk::Result::SUCCESS
    }
}

impl Drop for WaylandPresenter {
    fn drop(&mut self) {
        if let Some(wl) = api() {
            for slot in &mut self.slots {
                if let Some(mut s) = slot.take() {
                    s.destroy(wl);
                }
            }
            // SAFETY: Valid Wayland proxies owned by this presenter.
            unsafe {
                if self.shm != 0 {
                    (wl.proxy_destroy)(self.shm as *mut c_void);
                    self.shm = 0;
                }
                if self.queue != 0 {
                    (wl.event_queue_destroy)(self.queue as *mut c_void);
                    self.queue = 0;
                }
            }
        }
    }
}
