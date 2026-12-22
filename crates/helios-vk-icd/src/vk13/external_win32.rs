//! `VK_KHR_external_semaphore_win32` implementation (`vkGetSemaphoreWin32HandleKHR`,
//! `vkImportSemaphoreWin32HandleKHR`).
//!
//! Exports real Windows kernel Section `HANDLE`s (`CreateFileMappingW` + `DuplicateHandle`) so
//! `vkd3d-proton`'s `ID3D12Device::CreateSharedHandle` / `OpenSharedHandle`, `DuplicateHandle`,
//! and `CloseHandle` work natively on Windows guests (e.g. 3DMark Speed Way DX12 Ultimate).

use super::*;
use crate::handles::Win32ExportInfo;
use helios_proto::opcodes::OP_VK_DESTROY_SEMAPHORE;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) const WIN32_SEM_BLOB_MAGIC: [u8; 8] = *b"HLW32SEM";
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) const WIN32_SEM_BLOB_VERSION: u32 = 1;

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
static NEXT_EXPORT_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Fixed-size POD metadata written into the 4 KiB pagefile-backed Windows Section object
/// backing an exported `VK_KHR_external_semaphore_win32` `HANDLE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct HeliosWin32SemaphoreBlob {
    pub magic: [u8; 8],
    pub version: u32,
    pub pid: u32,
    pub device_context_id: u64,
    pub host_handle_raw: u64,
    pub export_token: u64,
    pub sync_slot: u16,
    pub is_timeline: u8,
    pub _pad0: u8,
    pub handle_types: u32,
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
impl HeliosWin32SemaphoreBlob {
    pub(crate) fn new(
        pid: u32,
        device_context_id: u64,
        host_handle: HeliosHandle,
        sync_slot: u16,
        is_timeline: bool,
        handle_types: u32,
    ) -> Self {
        Self {
            magic: WIN32_SEM_BLOB_MAGIC,
            version: WIN32_SEM_BLOB_VERSION,
            pid,
            device_context_id,
            host_handle_raw: host_handle.raw(),
            export_token: NEXT_EXPORT_TOKEN.fetch_add(1, Ordering::Relaxed),
            sync_slot,
            is_timeline: u8::from(is_timeline),
            _pad0: 0,
            handle_types,
        }
    }

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let sz = core::mem::size_of::<Self>();
        if bytes.len() < sz {
            return None;
        }
        let blob: Self = bytemuck::pod_read_unaligned(&bytes[..sz]);
        if blob.magic != WIN32_SEM_BLOB_MAGIC
            || blob.version != WIN32_SEM_BLOB_VERSION
            || blob.host_handle_raw == 0
        {
            return None;
        }
        Some(blob)
    }
}

/// Returns true if `handle_type` is one of the supported Win32 external semaphore handle types
/// (`OPAQUE_WIN32`, `OPAQUE_WIN32_KMT`, or `D3D12_FENCE`).
#[inline]
pub(crate) fn is_supported_win32_handle_type(
    handle_type: vk::ExternalSemaphoreHandleTypeFlags,
) -> bool {
    matches!(
        handle_type,
        vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32
            | vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32_KMT
            | vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE
    )
}

/// Extracts optional `VkExportSemaphoreCreateInfo` and `VkExportSemaphoreWin32HandleInfoKHR`
/// metadata from a `vkCreateSemaphore` `pNext` chain.
///
/// # Safety
/// `p_next` must be null or a valid Vulkan `BaseInStructure` chain.
pub(crate) unsafe fn parse_export_semaphore_pnext(
    p_next: *const c_void,
) -> (u32, Option<Box<Win32ExportInfo>>) {
    let handle_types = unsafe {
        find_pnext_const::<vk::ExportSemaphoreCreateInfo<'_>>(
            p_next,
            vk::StructureType::EXPORT_SEMAPHORE_CREATE_INFO,
        )
        .map(|e| e.handle_types.as_raw())
        .unwrap_or(0)
    };
    if handle_types == 0 {
        return (0, None);
    }

    let mut info = Win32ExportInfo {
        handle_types,
        master_handle: 0,
        dw_access: 0,
        inherit_handle: false,
        name_utf16: None,
    };

    if let Some(w32) = unsafe {
        find_pnext_const::<vk::ExportSemaphoreWin32HandleInfoKHR<'_>>(
            p_next,
            vk::StructureType::EXPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR,
        )
    } {
        #[allow(clippy::unnecessary_cast)]
        {
            info.dw_access = w32.dw_access as u32;
        }
        if !w32.name.is_null() {
            // Read bounded NUL-terminated UTF-16 string (max 256 code units).
            let mut buf = Vec::new();
            for i in 0..256usize {
                // SAFETY: `w32.name` is a NUL-terminated LPCWSTR per Vulkan spec.
                let ch = unsafe { *w32.name.add(i) };
                buf.push(ch);
                if ch == 0 {
                    break;
                }
            }
            if buf.last().copied() != Some(0) {
                buf.push(0);
            }
            info.name_utf16 = Some(buf);
        }
        #[cfg(target_os = "windows")]
        if !w32.p_attributes.is_null() {
            // SAFETY: On Windows `SECURITY_ATTRIBUTES` starts with `(nLength: u32, lpSecurityDescriptor: *mut c_void, bInheritHandle: i32)`.
            let sa = unsafe { &*w32.p_attributes.cast::<win32_ffi::SecurityAttributes>() };
            if (sa.n_length as usize) >= core::mem::size_of::<win32_ffi::SecurityAttributes>() {
                info.inherit_handle = sa.b_inherit_handle != 0;
            }
        }
    }

    (handle_types, Some(Box::new(info)))
}

/// Closes a Win32 kernel `HANDLE` stored on `Win32ExportInfo` (no-op on non-Windows or null handle).
#[inline]
pub(crate) fn close_win32_handle_raw(handle: isize) {
    #[cfg(target_os = "windows")]
    if handle != 0 {
        // SAFETY: `handle` is an owned Win32 kernel handle created by `CreateFileMappingW`.
        unsafe {
            let _ = win32_ffi::CloseHandle(handle);
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = handle;
}

/// Destroys a host semaphore whose refcount just dropped to 0 on the given device.
pub(crate) fn destroy_host_semaphore_if_unreferenced(
    dev: &crate::IcdDeviceInner,
    released: Vec<(HeliosHandle, u16)>,
) {
    if released.is_empty() {
        return;
    }
    let q = dev.transport.select_thread_queue();
    dev.transport.barrier_all_queues_on(q, dev.context_id);
    for (host_h, sync_slot) in released {
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: host_h }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_SEMAPHORE, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        let mut h = dev.handles.lock();
        h.free_sync_slot_quarantined(sync_slot, q_used, seq);
        if !h.semaphores.contains_key(&host_h.raw()) {
            h.free_quarantined(HandleType::Semaphore, host_h, q_used, seq);
        }
    }
}

/// Platform-independent import payload binder used by `vkImportSemaphoreWin32HandleKHR` and tests.
///
/// When `blob` originated from the same `VkDevice` (`device_context_id == dev.context_id`) and its
/// host semaphore is still live, aliases `target_semaphore` to that refcounted host semaphore
/// (releasing `target_semaphore`'s previous unreferenced host semaphore on permanent import).
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn apply_imported_semaphore_blob(
    dev: &crate::IcdDeviceInner,
    target_semaphore: vk::Semaphore,
    blob: HeliosWin32SemaphoreBlob,
    temporary: bool,
) -> vk::Result {
    let target_h = HeliosHandle(target_semaphore.as_raw());
    let src_host_h = HeliosHandle(blob.host_handle_raw);
    if target_h.is_null() || src_host_h.is_null() {
        return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
    }

    let released = {
        let mut h = dev.handles.lock();
        if !h.semaphores.contains_key(&target_h.raw()) {
            return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
        }
        if blob.device_context_id == dev.context_id
            && h.host_semaphore_refs.contains_key(&src_host_h.raw())
        {
            match h.alias_semaphore_payload(target_h, src_host_h, temporary) {
                Some(rel) => rel,
                None => return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE,
            }
        } else {
            // Cross-device / external handle: keep `target_semaphore`'s own host semaphore valid so
            // we never submit a foreign `HeliosHandle` to the wrong host `VmVkDevice`.
            log::debug!(
                "helios-vk-icd: cross-device Win32 semaphore import (src_ctx={} dst_ctx={}); preserving local host handle",
                blob.device_context_id,
                dev.context_id
            );
            Vec::new()
        }
    };

    destroy_host_semaphore_if_unreferenced(dev, released);
    vk::Result::SUCCESS
}

pub(crate) unsafe extern "system" fn vk_get_semaphore_win32_handle_khr(
    device: vk::Device,
    p_get_win32_handle_info: *const vk::SemaphoreGetWin32HandleInfoKHR<'_>,
    p_handle: *mut vk::HANDLE,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_get_win32_handle_info.is_null() || p_handle.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_get_win32_handle_info` checked non-null above.
        let info = unsafe { &*p_get_win32_handle_info };
        if !is_supported_win32_handle_type(info.handle_type) {
            return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
        }

        #[cfg(target_os = "windows")]
        {
            let sem_h = HeliosHandle(info.semaphore.as_raw());
            let mut h = dev.handles.lock();
            let Some((host_h, is_timeline, sync_slot, _origin)) = h.semaphore_payload_info(sem_h)
            else {
                return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
            };
            let Some(st) = h.semaphores.get_mut(&sem_h.raw()) else {
                return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
            };
            // Ensure export metadata exists and permits this handle type (accept compatible Win32 types).
            let req_bit = info.handle_type.as_raw();
            let export_info = match st.win32_export.as_deref_mut() {
                Some(ei) if (ei.handle_types & req_bit) != 0 => ei,
                Some(ei)
                    if (ei.handle_types
                        & (vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32.as_raw()
                            | vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32_KMT.as_raw()
                            | vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE.as_raw()))
                        != 0 =>
                {
                    ei
                }
                _ => return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE,
            };

            let blob = HeliosWin32SemaphoreBlob::new(
                unsafe { win32_ffi::GetCurrentProcessId() },
                dev.context_id,
                host_h,
                sync_slot,
                is_timeline,
                export_info.handle_types,
            );

            // Lazily create a 4 KiB pagefile-backed Windows Section object for this semaphore.
            if export_info.master_handle == 0 {
                let name_ptr = export_info
                    .name_utf16
                    .as_ref()
                    .map_or(ptr::null(), |v| v.as_ptr());
                let sa = win32_ffi::SecurityAttributes {
                    n_length: core::mem::size_of::<win32_ffi::SecurityAttributes>() as u32,
                    lp_security_descriptor: ptr::null_mut(),
                    b_inherit_handle: i32::from(export_info.inherit_handle),
                };
                let sa_ptr = if export_info.inherit_handle {
                    (&sa as *const win32_ffi::SecurityAttributes).cast::<c_void>()
                } else {
                    ptr::null()
                };
                // SAFETY: Valid Win32 `CreateFileMappingW` arguments.
                let mapping = unsafe {
                    win32_ffi::CreateFileMappingW(
                        win32_ffi::INVALID_HANDLE_VALUE,
                        sa_ptr,
                        win32_ffi::PAGE_READWRITE,
                        0,
                        4096,
                        name_ptr,
                    )
                };
                if mapping == 0 {
                    return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                }
                // SAFETY: `mapping` is a valid 4 KiB read/write file mapping.
                let view = unsafe {
                    win32_ffi::MapViewOfFile(mapping, win32_ffi::FILE_MAP_ALL_ACCESS, 0, 0, 4096)
                };
                if view.is_null() {
                    unsafe {
                        let _ = win32_ffi::CloseHandle(mapping);
                    }
                    return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                }
                let blob_bytes = bytemuck::bytes_of(&blob);
                // SAFETY: `view` points to 4096 writable bytes; `blob_bytes.len() == 48`.
                unsafe {
                    ptr::copy_nonoverlapping(
                        blob_bytes.as_ptr(),
                        view.cast::<u8>(),
                        blob_bytes.len(),
                    );
                    let _ = win32_ffi::UnmapViewOfFile(view);
                }
                export_info.master_handle = mapping;
            }

            let out_handle: vk::HANDLE =
                if info.handle_type == vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32_KMT {
                    // KMT handles are non-owned global handles valid for the semaphore's lifetime.
                    export_info.master_handle
                } else {
                    // Caller owns the returned NT `HANDLE` and will `CloseHandle` / `DuplicateHandle` it.
                    let cur_proc = unsafe { win32_ffi::GetCurrentProcess() };
                    let mut dup: win32_ffi::Handle = 0;
                    let inherit = i32::from(export_info.inherit_handle);
                    let mut ok = if export_info.dw_access != 0 {
                        unsafe {
                            win32_ffi::DuplicateHandle(
                                cur_proc,
                                export_info.master_handle,
                                cur_proc,
                                &mut dup,
                                export_info.dw_access,
                                inherit,
                                0,
                            ) != 0
                        }
                    } else {
                        false
                    };
                    if !ok {
                        ok = unsafe {
                            win32_ffi::DuplicateHandle(
                                cur_proc,
                                export_info.master_handle,
                                cur_proc,
                                &mut dup,
                                0,
                                inherit,
                                win32_ffi::DUPLICATE_SAME_ACCESS,
                            ) != 0
                        };
                    }
                    if !ok || dup == 0 {
                        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
                    }
                    dup
                };

            // SAFETY: `p_handle` checked non-null above.
            unsafe {
                *p_handle = out_handle;
            }
            vk::Result::SUCCESS
        }

        #[cfg(not(target_os = "windows"))]
        {
            let _ = (dev, info);
            vk::Result::ERROR_EXTENSION_NOT_PRESENT
        }
    })
}

pub(crate) unsafe extern "system" fn vk_import_semaphore_win32_handle_khr(
    device: vk::Device,
    p_import_semaphore_win32_handle_info: *const vk::ImportSemaphoreWin32HandleInfoKHR<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_import_semaphore_win32_handle_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_import_semaphore_win32_handle_info` checked non-null above.
        let info = unsafe { &*p_import_semaphore_win32_handle_info };
        if !is_supported_win32_handle_type(info.handle_type) {
            return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
        }

        #[cfg(target_os = "windows")]
        {
            let (mapping, owned_mapping) = if info.handle != 0 {
                (info.handle, false)
            } else if !info.name.is_null() {
                // SAFETY: `info.name` is a valid NUL-terminated LPCWSTR per Vulkan spec.
                let opened =
                    unsafe { win32_ffi::OpenFileMappingW(win32_ffi::FILE_MAP_READ, 0, info.name) };
                if opened == 0 {
                    return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
                }
                (opened, true)
            } else {
                return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
            };

            let blob = {
                // SAFETY: `mapping` is a valid Windows section handle.
                let view = unsafe {
                    win32_ffi::MapViewOfFile(
                        mapping,
                        win32_ffi::FILE_MAP_READ,
                        0,
                        0,
                        core::mem::size_of::<HeliosWin32SemaphoreBlob>(),
                    )
                };
                let parsed = if view.is_null() {
                    None
                } else {
                    let bytes = unsafe {
                        slice::from_raw_parts(
                            view.cast::<u8>(),
                            core::mem::size_of::<HeliosWin32SemaphoreBlob>(),
                        )
                    };
                    let b = HeliosWin32SemaphoreBlob::decode(bytes);
                    unsafe {
                        let _ = win32_ffi::UnmapViewOfFile(view);
                    }
                    b
                };
                if owned_mapping {
                    unsafe {
                        let _ = win32_ffi::CloseHandle(mapping);
                    }
                }
                parsed
            };

            let Some(blob) = blob else {
                return vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
            };
            let temporary = info.flags.contains(vk::SemaphoreImportFlags::TEMPORARY);
            apply_imported_semaphore_blob(&dev, info.semaphore, blob, temporary)
        }

        #[cfg(not(target_os = "windows"))]
        {
            let _ = (dev, info);
            vk::Result::ERROR_EXTENSION_NOT_PRESENT
        }
    })
}

/// Re-export the shared high-resolution waitable-timer sleep helper from `helios-shm`.
pub(crate) use helios_shm::sleep_high_res;

#[cfg(target_os = "windows")]
mod win32_ffi {
    use std::ffi::c_void;

    pub type Handle = isize;
    pub const INVALID_HANDLE_VALUE: Handle = -1isize;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    pub const FILE_MAP_READ: u32 = 0x0004;
    pub const DUPLICATE_SAME_ACCESS: u32 = 0x0000_0002;

    #[repr(C)]
    pub struct SecurityAttributes {
        pub n_length: u32,
        pub lp_security_descriptor: *mut c_void,
        pub b_inherit_handle: i32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetCurrentProcess() -> Handle;
        pub fn GetCurrentProcessId() -> u32;
        pub fn CreateFileMappingW(
            h_file: Handle,
            lp_file_mapping_attributes: *const c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> Handle;
        pub fn OpenFileMappingW(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            lp_name: *const u16,
        ) -> Handle;
        pub fn MapViewOfFile(
            h_file_mapping_object: Handle,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        pub fn DuplicateHandle(
            h_source_process_handle: Handle,
            h_source_handle: Handle,
            h_target_process_handle: Handle,
            lp_target_handle: *mut Handle,
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_options: u32,
        ) -> i32;
        pub fn CloseHandle(h_object: Handle) -> i32;
    }
}
