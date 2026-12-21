//! Cross-OS (Linux/Windows) Khronos Vulkan 1.3 ICD for Helios.
//!
//! Compiles as a shared library (`libhelios_vk_icd.so` on Linux, `helios_vk_icd.dll` on Windows)
//! plus an `rlib` for integration tests. Every `extern "system"` FFI entrypoint is wrapped in
//! [`ffi_guard`] (`catch_unwind`) so a Rust panic can never unwind across the C ABI boundary.

#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

pub mod cmd_recorder;
pub mod handles;
pub mod memory;
pub mod transport;
mod vk13;
pub mod wsi;

use ash::vk::{self, Handle};
use cmd_recorder::CmdRecorder;
use handles::{BufferMeta, DeviceHandleTable, FenceState, ImageMeta, OriginStamp, SemaphoreState};
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::handle::{HandleType, HeliosHandle};
use helios_proto::opcodes::{
    OP_CTRL_CREATE_CONTEXT, OP_CTRL_DESTROY_CONTEXT, OP_VK_ALLOCATE_MEMORY,
    OP_VK_BIND_BUFFER_MEMORY2, OP_VK_BIND_IMAGE_MEMORY2, OP_VK_CREATE_BUFFER, OP_VK_CREATE_DEVICE,
    OP_VK_CREATE_FENCE, OP_VK_CREATE_IMAGE, OP_VK_CREATE_SEMAPHORE, OP_VK_CREATE_SHADER_MODULE,
    OP_VK_DESTROY_BUFFER, OP_VK_DESTROY_DEVICE, OP_VK_DESTROY_FENCE, OP_VK_DESTROY_IMAGE,
    OP_VK_DESTROY_SEMAPHORE, OP_VK_DESTROY_SHADER_MODULE, OP_VK_DEVICE_WAIT_IDLE,
    OP_VK_FREE_MEMORY, OP_VK_GET_BUFFER_MEM_REQS, OP_VK_GET_FENCE_STATUS,
    OP_VK_GET_IMAGE_MEM_REQS, OP_VK_GET_SEMAPHORE_COUNTER, OP_VK_QUEUE_SUBMIT2,
    OP_VK_QUEUE_WAIT_IDLE, OP_VK_READ_MEMORY_RANGE, OP_VK_REGISTER_SHM_MEMORY, OP_VK_RESET_FENCES,
    OP_VK_WAIT_FOR_FENCES, OP_VK_WRITE_MEMORY_RANGE,
};
use helios_proto::vulkan::{
    eds3_bit, AllocateMemoryReq, BindMemoryBatchReq, BindMemoryEntry, BufferMemoryReqTable,
    CreateBufferReq, CreateContextReq, CreateContextResp, CreateDeviceReq, CreateDeviceResp,
    CreateFenceReq, CreateImageReq, CreateSemaphoreReq, CreateShaderModuleReq, DestroyHandleReq,
    MemoryRequirementsResp, PhysicalDeviceSnapshot, QueueSubmit2Req, ReadMemoryRangeReq,
    ReadMemoryRangeResp, RegisterShmMemoryReq, ResetFencesReq, SemaphoreSubmitDesc, VkResultResp,
    WaitForFencesReq, WriteMemoryRangeReq,
};
use memory::GuestMemoryManager;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use transport::TransportClient;

/// Khronos Vulkan Loader-ICD dispatchable object magic (`VK_ICD_LOADER_MAGIC`, offset 0).
pub const ICD_LOADER_MAGIC: usize = 0x01CD_C0DE;

/// Maximum Loader-ICD interface version supported by Helios (v5, v6, and v7).
pub const MAX_ICD_LOADER_INTERFACE_VERSION: u32 = 7;

/// Minimum Loader-ICD interface version supported by Helios.
pub const MIN_ICD_LOADER_INTERFACE_VERSION: u32 = 5;

/// Device slots are strictly `1..=255` (`0` is reserved as invalid/unassigned, C1 fix).
static NEXT_DEVICE_SLOT: AtomicU8 = AtomicU8::new(1);

/// Live device-slot occupancy bitmap (`bit 0` is reserved; bits `1..=255` track active `VkDevice`s).
static ACTIVE_DEVICE_SLOTS: Mutex<[u64; 4]> = Mutex::new([1, 0, 0, 0]);

fn alloc_device_slot() -> u8 {
    let mut cur = NEXT_DEVICE_SLOT.load(Ordering::Relaxed);
    loop {
        let slot = if cur == 0 { 1 } else { cur };
        let next = if slot == u8::MAX { 1 } else { slot + 1 };
        match NEXT_DEVICE_SLOT.compare_exchange_weak(
            cur,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return slot,
            Err(observed) => cur = observed,
        }
    }
}

fn try_alloc_device_slot() -> Option<u8> {
    let mut bitmap = ACTIVE_DEVICE_SLOTS.lock();
    let start = alloc_device_slot();
    for offset in 0..255u16 {
        let cand = (((start as u16 - 1) + offset) % 255) as u8 + 1;
        let word = (cand / 64) as usize;
        let bit = 1u64 << (cand % 64);
        if (bitmap[word] & bit) == 0 {
            bitmap[word] |= bit;
            return Some(cand);
        }
    }
    None
}

fn free_device_slot(slot: u8) {
    if slot == 0 {
        return;
    }
    let mut bitmap = ACTIVE_DEVICE_SLOTS.lock();
    let word = (slot / 64) as usize;
    let bit = 1u64 << (slot % 64);
    bitmap[word] &= !bit;
}

/// Hard cycle-guard bound for Vulkan `pNext` linked-list traversal (H4 fix).
const MAX_PNEXT_NODES: usize = 64;

// ---------------------------------------------------------------------------
// FFI panic guard & shared crate helpers
// ---------------------------------------------------------------------------

/// Guards an FFI entrypoint so a Rust panic can never unwind across the C ABI boundary.
#[inline]
pub(crate) fn ffi_guard<T>(default: T, f: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}

#[inline]
pub(crate) unsafe fn cstr_to_string(ptr: *const c_char, default: &str) -> String {
    if ptr.is_null() {
        return default.to_owned();
    }
    // SAFETY: Caller supplies a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map(str::to_owned)
        .unwrap_or_else(|_| default.to_owned())
}

/// Walks a const `pNext` chain looking for the first structure matching `target`
/// with alignment validation and a 64-node cycle cap (H4 fix).
///
/// # Safety
/// Every link in `p_next` must be a valid Vulkan `BaseInStructure`-prefixed struct
/// alive for at least `'a`.
pub(crate) unsafe fn find_pnext_const<'a, T>(
    mut p_next: *const c_void,
    target: vk::StructureType,
) -> Option<&'a T> {
    let base_align = core::mem::align_of::<vk::BaseInStructure<'_>>();
    let target_align = core::mem::align_of::<T>();
    for _ in 0..MAX_PNEXT_NODES {
        if p_next.is_null() || !(p_next as usize).is_multiple_of(base_align) {
            return None;
        }
        // SAFETY: Alignment verified above and caller guarantees valid `BaseInStructure` prefix.
        let base = unsafe { &*p_next.cast::<vk::BaseInStructure<'_>>() };
        if base.s_type == target {
            if !(p_next as usize).is_multiple_of(target_align) {
                return None;
            }
            // SAFETY: `s_type == target` and `target_align` verified above.
            return Some(unsafe { &*p_next.cast::<T>() });
        }
        p_next = base.p_next.cast::<c_void>();
    }
    None
}

/// Walks a mutable `pNext` chain looking for the first structure matching `target`
/// with alignment validation and a 64-node cycle cap (H4 fix).
///
/// # Safety
/// Every link in `p_next` must be a valid, uniquely accessible Vulkan `BaseOutStructure`-prefixed
/// struct alive for at least `'a`.
pub(crate) unsafe fn find_pnext_mut<'a, T>(
    mut p_next: *mut c_void,
    target: vk::StructureType,
) -> Option<&'a mut T> {
    let base_align = core::mem::align_of::<vk::BaseOutStructure<'_>>();
    let target_align = core::mem::align_of::<T>();
    for _ in 0..MAX_PNEXT_NODES {
        if p_next.is_null() || !(p_next as usize).is_multiple_of(base_align) {
            return None;
        }
        // SAFETY: Alignment verified above and caller guarantees valid `BaseOutStructure` prefix.
        let base = unsafe { &mut *p_next.cast::<vk::BaseOutStructure<'_>>() };
        if base.s_type == target {
            if !(p_next as usize).is_multiple_of(target_align) {
                return None;
            }
            // SAFETY: `s_type == target` and `target_align` verified above.
            return Some(unsafe { &mut *p_next.cast::<T>() });
        }
        p_next = base.p_next.cast::<c_void>();
    }
    None
}

fn write_vk_cstr(dst: &mut [c_char], src: &str) {
    dst.fill(0);
    let max_len = dst.len().saturating_sub(1);
    for (d, b) in dst.iter_mut().zip(src.as_bytes().iter().take(max_len)) {
        *d = *b as c_char;
    }
}

// ---------------------------------------------------------------------------
// Dispatchable Vulkan ICD Objects (loader_magic == ICD_LOADER_MAGIC at offset 0)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct IcdInstance {
    pub loader_magic: usize,
    transport: Arc<TransportClient>,
    context_id: u64,
    #[allow(clippy::vec_box)]
    physical_devices: Mutex<Vec<Box<IcdPhysicalDevice>>>,
}

#[repr(C)]
pub struct IcdPhysicalDevice {
    pub loader_magic: usize,
    transport: Arc<TransportClient>,
    context_id: u64,
    physical_device_index: u32,
    snapshot: PhysicalDeviceSnapshot,
    format_map: HashMap<i32, vk::FormatProperties>,
}

pub(crate) struct IcdDeviceInner {
    pub(crate) transport: Arc<TransportClient>,
    pub(crate) context_id: u64,
    pub(crate) device_handle: HeliosHandle,
    pub(crate) snapshot: PhysicalDeviceSnapshot,
    pub(crate) buffer_req_table: BufferMemoryReqTable,
    pub(crate) bda_active: bool,
    pub(crate) handles: Mutex<DeviceHandleTable>,
    pub(crate) memory: Mutex<GuestMemoryManager>,
    pub(crate) shadow_readback_lock: Mutex<()>,
    pub(crate) private_data: Mutex<HashMap<(u64, i32, u64), u64>>,
    pub(crate) started_at: Instant,
}

impl IcdDeviceInner {
    #[inline]
    pub(crate) fn elapsed_ns(&self) -> u64 {
        self.started_at.elapsed().as_nanos() as u64
    }
}

#[repr(C)]
pub struct IcdDevice {
    pub loader_magic: usize,
    inner: Arc<IcdDeviceInner>,
    #[allow(clippy::vec_box)]
    queues: Mutex<HashMap<(u32, u32), Box<IcdQueue>>>,
}

#[repr(C)]
pub struct IcdQueue {
    pub loader_magic: usize,
    dev: Arc<IcdDeviceInner>,
    queue_family_index: u32,
    queue_index: u32,
}

#[repr(C)]
pub struct IcdCommandBuffer {
    pub loader_magic: usize,
    dev: Arc<IcdDeviceInner>,
    pool_handle: HeliosHandle,
    pub(crate) recorder: Mutex<CmdRecorder>,
}

/// # Safety
/// `device` must be `VK_NULL_HANDLE` or a valid `IcdDevice` pointer created by `vkCreateDevice`.
pub(crate) unsafe fn device_inner_from_vk(device: vk::Device) -> Option<Arc<IcdDeviceInner>> {
    let raw = device.as_raw() as usize as *const IcdDevice;
    if raw.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees valid `IcdDevice` handle.
        Some(unsafe { (*raw).inner.clone() })
    }
}

/// # Safety
/// `queue` must be `VK_NULL_HANDLE` or a valid `IcdQueue` pointer created by `vkGetDeviceQueue`.
pub(crate) unsafe fn queue_ref_from_vk(queue: vk::Queue) -> Option<(Arc<IcdDeviceInner>, u32, u32)> {
    let raw = queue.as_raw() as usize as *const IcdQueue;
    if raw.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees valid `IcdQueue` handle.
        let q = unsafe { &*raw };
        Some((q.dev.clone(), q.queue_family_index, q.queue_index))
    }
}

/// # Safety
/// `phys` must be `VK_NULL_HANDLE` or a valid `IcdPhysicalDevice` pointer.
pub(crate) unsafe fn physical_device_queue_family_count(phys: vk::PhysicalDevice) -> u32 {
    let raw = phys.as_raw() as usize as *const IcdPhysicalDevice;
    if raw.is_null() {
        0
    } else {
        // SAFETY: Caller guarantees valid `IcdPhysicalDevice` handle.
        unsafe { (*raw).snapshot.queue_families.len() as u32 }
    }
}

/// Creates a Vulkan `VkInstance` backed by an explicit [`TransportClient`] (for tests & embedded hosts).
pub fn create_instance_with_transport(
    transport: Arc<TransportClient>,
    app_name: &str,
    api_version: u32,
) -> Result<vk::Instance, vk::Result> {
    let req = CreateContextReq {
        app_name: app_name.to_owned(),
        api_version,
    };
    let mut w = BinWriter::with_capacity(64);
    req.encode(&mut w)
        .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
    let (_, resp_bytes) = transport
        .call_sync_on_queue(0, OP_CTRL_CREATE_CONTEXT, 0, 0, w.as_slice())
        .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
    let mut r = BinReader::new(&resp_bytes);
    let resp = CreateContextResp::decode(&mut r)
        .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;

    let mut format_map = HashMap::with_capacity(resp.snapshot.format_properties.len());
    for fp in &resp.snapshot.format_properties {
        format_map.insert(
            fp.format,
            vk::FormatProperties {
                linear_tiling_features: vk::FormatFeatureFlags::from_raw(
                    fp.linear_tiling_features,
                ),
                optimal_tiling_features: vk::FormatFeatureFlags::from_raw(
                    fp.optimal_tiling_features,
                ),
                buffer_features: vk::FormatFeatureFlags::from_raw(fp.buffer_features),
            },
        );
    }

    let pdev = Box::new(IcdPhysicalDevice {
        loader_magic: ICD_LOADER_MAGIC,
        transport: transport.clone(),
        context_id: resp.context_id,
        physical_device_index: 0,
        snapshot: resp.snapshot,
        format_map,
    });

    let inst = Box::new(IcdInstance {
        loader_magic: ICD_LOADER_MAGIC,
        transport,
        context_id: resp.context_id,
        physical_devices: Mutex::new(vec![pdev]),
    });
    Ok(vk::Instance::from_raw(Box::into_raw(inst) as usize as u64))
}

// ---------------------------------------------------------------------------
// Khronos Loader-ICD Interface Exports (v5 / v6 / v7)
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(
    p_supported_version: *mut u32,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INCOMPATIBLE_DRIVER, || {
        if p_supported_version.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_supported_version` checked non-null above.
        let requested = unsafe { *p_supported_version };
        if requested < MIN_ICD_LOADER_INTERFACE_VERSION {
            return vk::Result::ERROR_INCOMPATIBLE_DRIVER;
        }
        // SAFETY: `p_supported_version` checked non-null above.
        unsafe {
            *p_supported_version = requested.min(MAX_ICD_LOADER_INTERFACE_VERSION);
        }
        vk::Result::SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
    instance: vk::Instance,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    ffi_guard(None, || {
        if p_name.is_null() {
            return None;
        }
        // SAFETY: `p_name` checked non-null above and NUL-terminated per Vulkan spec.
        let name = unsafe { CStr::from_ptr(p_name) }.to_str().ok()?;
        let ptr = resolve_instance_proc_addr(instance, name);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: Non-null `extern "system" fn` pointer cast to Vulkan function pointer.
            Some(unsafe { std::mem::transmute::<*mut c_void, unsafe extern "system" fn()>(ptr) })
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(
    _instance: vk::Instance,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    ffi_guard(None, || {
        if p_name.is_null() {
            return None;
        }
        // SAFETY: `p_name` checked non-null above.
        let name = unsafe { CStr::from_ptr(p_name) }.to_str().ok()?;
        let ptr = resolve_physical_device_proc_addr(name);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: Non-null `extern "system" fn` pointer cast to Vulkan function pointer.
            Some(unsafe { std::mem::transmute::<*mut c_void, unsafe extern "system" fn()>(ptr) })
        }
    })
}

/// Windows `LUID` ABI layout for `vk_icdEnumerateAdapterPhysicalDevices` (C6 fix).
#[cfg(target_os = "windows")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WinLuid {
    pub low_part: u32,
    pub high_part: i32,
}

#[cfg(target_os = "windows")]
#[no_mangle]
pub unsafe extern "system" fn vk_icdEnumerateAdapterPhysicalDevices(
    instance: vk::Instance,
    adapter_luid: WinLuid,
    p_physical_device_count: *mut u32,
    p_physical_devices: *mut vk::PhysicalDevice,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let raw = instance.as_raw() as usize as *const IcdInstance;
        if raw.is_null() || p_physical_device_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdInstance`.
        let inst = unsafe { &*raw };
        let devs = inst.physical_devices.lock();
        let wildcard = adapter_luid.low_part == 0 && adapter_luid.high_part == 0;
        let mut target_luid = [0u8; 8];
        target_luid[..4].copy_from_slice(&adapter_luid.low_part.to_le_bytes());
        target_luid[4..8].copy_from_slice(&adapter_luid.high_part.to_le_bytes());
        let handles: Vec<vk::PhysicalDevice> = devs
            .iter()
            .filter(|pd| wildcard || pd.snapshot.device_uuid[..8] == target_luid)
            .map(|pd| vk::PhysicalDevice::from_raw((&**pd as *const IcdPhysicalDevice) as usize as u64))
            .collect();
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { wsi::enumerate_slice(&handles, p_physical_device_count, p_physical_devices) }
    })
}

fn resolve_physical_device_proc_addr(name: &str) -> *mut c_void {
    let wsi_ptr = wsi::get_instance_proc_addr(name);
    if !wsi_ptr.is_null() {
        return wsi_ptr;
    }
    match name {
        "vkGetPhysicalDeviceProperties" => vk_get_physical_device_properties as *mut c_void,
        "vkGetPhysicalDeviceProperties2" | "vkGetPhysicalDeviceProperties2KHR" => {
            vk_get_physical_device_properties2 as *mut c_void
        }
        "vkGetPhysicalDeviceFeatures" => vk_get_physical_device_features as *mut c_void,
        "vkGetPhysicalDeviceFeatures2" | "vkGetPhysicalDeviceFeatures2KHR" => {
            vk_get_physical_device_features2 as *mut c_void
        }
        "vkGetPhysicalDeviceQueueFamilyProperties" => {
            vk_get_physical_device_queue_family_properties as *mut c_void
        }
        "vkGetPhysicalDeviceQueueFamilyProperties2"
        | "vkGetPhysicalDeviceQueueFamilyProperties2KHR" => {
            vk_get_physical_device_queue_family_properties2 as *mut c_void
        }
        "vkGetPhysicalDeviceMemoryProperties" => {
            vk_get_physical_device_memory_properties as *mut c_void
        }
        "vkGetPhysicalDeviceMemoryProperties2" | "vkGetPhysicalDeviceMemoryProperties2KHR" => {
            vk_get_physical_device_memory_properties2 as *mut c_void
        }
        "vkGetPhysicalDeviceFormatProperties" => {
            vk_get_physical_device_format_properties as *mut c_void
        }
        "vkGetPhysicalDeviceFormatProperties2" | "vkGetPhysicalDeviceFormatProperties2KHR" => {
            vk_get_physical_device_format_properties2 as *mut c_void
        }
        "vkGetPhysicalDeviceImageFormatProperties" => {
            vk_get_physical_device_image_format_properties as *mut c_void
        }
        "vkGetPhysicalDeviceImageFormatProperties2"
        | "vkGetPhysicalDeviceImageFormatProperties2KHR" => {
            vk_get_physical_device_image_format_properties2 as *mut c_void
        }
        "vkGetPhysicalDeviceSparseImageFormatProperties" => {
            vk_get_physical_device_sparse_image_format_properties as *mut c_void
        }
        "vkGetPhysicalDeviceSparseImageFormatProperties2"
        | "vkGetPhysicalDeviceSparseImageFormatProperties2KHR" => {
            vk_get_physical_device_sparse_image_format_properties2 as *mut c_void
        }
        "vkEnumerateDeviceExtensionProperties" => {
            vk_enumerate_device_extension_properties as *mut c_void
        }
        "vkEnumerateDeviceLayerProperties" => vk_enumerate_device_layer_properties as *mut c_void,
        "vkGetPhysicalDeviceToolProperties" | "vkGetPhysicalDeviceToolPropertiesEXT" => {
            vk_get_physical_device_tool_properties as *mut c_void
        }
        "vkGetPhysicalDeviceExternalBufferProperties"
        | "vkGetPhysicalDeviceExternalBufferPropertiesKHR" => {
            vk_get_physical_device_external_buffer_properties as *mut c_void
        }
        "vkGetPhysicalDeviceExternalSemaphoreProperties"
        | "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR" => {
            vk_get_physical_device_external_semaphore_properties as *mut c_void
        }
        "vkGetPhysicalDeviceExternalFenceProperties"
        | "vkGetPhysicalDeviceExternalFencePropertiesKHR" => {
            vk_get_physical_device_external_fence_properties as *mut c_void
        }
        "vkCreateDevice" => vk_create_device as *mut c_void,
        _ => ptr::null_mut(),
    }
}

fn resolve_instance_proc_addr(instance: vk::Instance, name: &str) -> *mut c_void {
    if instance == vk::Instance::null() {
        return match name {
            "vkGetInstanceProcAddr" => vk_icdGetInstanceProcAddr as *mut c_void,
            "vkEnumerateInstanceVersion" => vk_enumerate_instance_version as *mut c_void,
            "vkEnumerateInstanceExtensionProperties" => {
                vk_enumerate_instance_extension_properties as *mut c_void
            }
            "vkEnumerateInstanceLayerProperties" => {
                vk_enumerate_instance_layer_properties as *mut c_void
            }
            "vkCreateInstance" => vk_create_instance as *mut c_void,
            _ => ptr::null_mut(),
        };
    }
    match name {
        "vkGetInstanceProcAddr" => vk_icdGetInstanceProcAddr as *mut c_void,
        "vkEnumerateInstanceVersion" => vk_enumerate_instance_version as *mut c_void,
        "vkEnumerateInstanceExtensionProperties" => {
            vk_enumerate_instance_extension_properties as *mut c_void
        }
        "vkEnumerateInstanceLayerProperties" => {
            vk_enumerate_instance_layer_properties as *mut c_void
        }
        "vkCreateInstance" => vk_create_instance as *mut c_void,
        "vkDestroyInstance" => vk_destroy_instance as *mut c_void,
        "vkEnumeratePhysicalDevices" => vk_enumerate_physical_devices as *mut c_void,
        "vkEnumeratePhysicalDeviceGroups" | "vkEnumeratePhysicalDeviceGroupsKHR" => {
            vk_enumerate_physical_device_groups as *mut c_void
        }
        "vkGetDeviceProcAddr" => vk_get_device_proc_addr as *mut c_void,
        _ => {
            let pdev = resolve_physical_device_proc_addr(name);
            if !pdev.is_null() {
                return pdev;
            }
            resolve_device_proc_addr(name)
        }
    }
}

fn resolve_device_proc_addr(name: &str) -> *mut c_void {
    let wsi_ptr = wsi::get_device_proc_addr(name);
    if !wsi_ptr.is_null() {
        return wsi_ptr;
    }
    let vk13_ptr = vk13::get_device_proc_addr(name);
    if !vk13_ptr.is_null() {
        return vk13_ptr;
    }
    match name {
        "vkGetDeviceProcAddr" => vk_get_device_proc_addr as *mut c_void,
        "vkDestroyDevice" => vk_destroy_device as *mut c_void,
        "vkGetDeviceQueue" => vk_get_device_queue as *mut c_void,
        "vkGetDeviceQueue2" => vk_get_device_queue2 as *mut c_void,
        "vkQueueSubmit" => vk_queue_submit as *mut c_void,
        "vkQueueSubmit2" | "vkQueueSubmit2KHR" => vk_queue_submit2 as *mut c_void,
        "vkQueueWaitIdle" => vk_queue_wait_idle as *mut c_void,
        "vkDeviceWaitIdle" => vk_device_wait_idle as *mut c_void,
        "vkAllocateMemory" => vk_allocate_memory as *mut c_void,
        "vkFreeMemory" => vk_free_memory as *mut c_void,
        "vkMapMemory" => vk_map_memory as *mut c_void,
        "vkUnmapMemory" => vk_unmap_memory as *mut c_void,
        "vkMapMemory2" | "vkMapMemory2KHR" => vk_map_memory2 as *mut c_void,
        "vkUnmapMemory2" | "vkUnmapMemory2KHR" => vk_unmap_memory2 as *mut c_void,
        "vkFlushMappedMemoryRanges" => vk_flush_mapped_memory_ranges as *mut c_void,
        "vkInvalidateMappedMemoryRanges" => vk_invalidate_mapped_memory_ranges as *mut c_void,
        "vkCreateBuffer" => vk_create_buffer as *mut c_void,
        "vkDestroyBuffer" => vk_destroy_buffer as *mut c_void,
        "vkGetBufferMemoryRequirements" => vk_get_buffer_memory_requirements as *mut c_void,
        "vkGetBufferMemoryRequirements2" | "vkGetBufferMemoryRequirements2KHR" => {
            vk_get_buffer_memory_requirements2 as *mut c_void
        }
        "vkBindBufferMemory" => vk_bind_buffer_memory as *mut c_void,
        "vkBindBufferMemory2" | "vkBindBufferMemory2KHR" => vk_bind_buffer_memory2 as *mut c_void,
        "vkCreateImage" => vk_create_image as *mut c_void,
        "vkDestroyImage" => vk_destroy_image as *mut c_void,
        "vkGetImageMemoryRequirements" => vk_get_image_memory_requirements as *mut c_void,
        "vkGetImageMemoryRequirements2" | "vkGetImageMemoryRequirements2KHR" => {
            vk_get_image_memory_requirements2 as *mut c_void
        }
        "vkBindImageMemory" => vk_bind_image_memory as *mut c_void,
        "vkBindImageMemory2" | "vkBindImageMemory2KHR" => vk_bind_image_memory2 as *mut c_void,
        "vkCreateShaderModule" => vk_create_shader_module as *mut c_void,
        "vkDestroyShaderModule" => vk_destroy_shader_module as *mut c_void,
        "vkCreateFence" => vk_create_fence as *mut c_void,
        "vkDestroyFence" => vk_destroy_fence as *mut c_void,
        "vkResetFences" => vk_reset_fences as *mut c_void,
        "vkGetFenceStatus" => vk_get_fence_status as *mut c_void,
        "vkWaitForFences" => vk_wait_for_fences as *mut c_void,
        "vkCreateSemaphore" => vk_create_semaphore as *mut c_void,
        "vkDestroySemaphore" => vk_destroy_semaphore as *mut c_void,
        "vkGetSemaphoreCounterValue" | "vkGetSemaphoreCounterValueKHR" => {
            vk_get_semaphore_counter_value as *mut c_void
        }
        "vkCreateCommandPool" => vk_create_command_pool as *mut c_void,
        "vkDestroyCommandPool" => vk_destroy_command_pool as *mut c_void,
        "vkResetCommandPool" => vk_reset_command_pool as *mut c_void,
        "vkAllocateCommandBuffers" => vk_allocate_command_buffers as *mut c_void,
        "vkFreeCommandBuffers" => vk_free_command_buffers as *mut c_void,
        "vkBeginCommandBuffer" => vk_begin_command_buffer as *mut c_void,
        "vkEndCommandBuffer" => vk_end_command_buffer as *mut c_void,
        "vkResetCommandBuffer" => vk_reset_command_buffer as *mut c_void,
        "vkCmdBindPipeline" => vk_cmd_bind_pipeline as *mut c_void,
        "vkCmdBindDescriptorSets" => vk_cmd_bind_descriptor_sets as *mut c_void,
        "vkCmdPushConstants" => vk_cmd_push_constants as *mut c_void,
        "vkCmdBindVertexBuffers" => vk_cmd_bind_vertex_buffers as *mut c_void,
        "vkCmdBindIndexBuffer" => vk_cmd_bind_index_buffer as *mut c_void,
        "vkCmdDraw" => vk_cmd_draw as *mut c_void,
        "vkCmdDrawIndexed" => vk_cmd_draw_indexed as *mut c_void,
        "vkCmdDispatch" => vk_cmd_dispatch as *mut c_void,
        "vkCmdCopyBuffer" => vk_cmd_copy_buffer as *mut c_void,
        "vkCmdFillBuffer" => vk_cmd_fill_buffer as *mut c_void,
        "vkCmdPipelineBarrier" => vk_cmd_pipeline_barrier as *mut c_void,
        "vkCmdPipelineBarrier2" | "vkCmdPipelineBarrier2KHR" => {
            vk_cmd_pipeline_barrier2 as *mut c_void
        }
        "vkCmdSetViewport" => vk_cmd_set_viewport as *mut c_void,
        "vkCmdSetScissor" => vk_cmd_set_scissor as *mut c_void,
        "vkCmdBeginRendering" | "vkCmdBeginRenderingKHR" => vk_cmd_begin_rendering as *mut c_void,
        "vkCmdEndRendering" | "vkCmdEndRenderingKHR" => vk_cmd_end_rendering as *mut c_void,
        "vkCmdWriteTimestamp2" | "vkCmdWriteTimestamp2KHR" => {
            vk_cmd_write_timestamp2 as *mut c_void
        }
        "vkCmdExecuteCommands" => vk_cmd_execute_commands as *mut c_void,
        _ => ptr::null_mut(),
    }
}

unsafe extern "system" fn vk_get_device_proc_addr(
    device: vk::Device,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    ffi_guard(None, || {
        if device == vk::Device::null() || p_name.is_null() {
            return None;
        }
        // SAFETY: `p_name` checked non-null above.
        let name = unsafe { CStr::from_ptr(p_name) }.to_str().ok()?;
        let ptr = resolve_device_proc_addr(name);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: Non-null `extern "system" fn` pointer cast to Vulkan function pointer.
            Some(unsafe { std::mem::transmute::<*mut c_void, unsafe extern "system" fn()>(ptr) })
        }
    })
}

// ---------------------------------------------------------------------------
// Instance & Physical Device Entrypoints
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_enumerate_instance_version(p_api_version: *mut u32) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_api_version.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_api_version` checked non-null above.
        unsafe {
            *p_api_version = vk::make_api_version(0, 1, 3, 296);
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_enumerate_instance_layer_properties(
    p_property_count: *mut u32,
    _p_properties: *mut vk::LayerProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_property_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_property_count` checked non-null above.
        unsafe {
            *p_property_count = 0;
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_enumerate_instance_extension_properties(
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if !p_layer_name.is_null() {
            return vk::Result::ERROR_LAYER_NOT_PRESENT;
        }
        let mut exts = Vec::with_capacity(wsi::INSTANCE_EXTENSIONS.len() + 3);
        for &(name, spec_ver) in wsi::INSTANCE_EXTENSIONS {
            let mut ep = vk::ExtensionProperties::default();
            write_vk_cstr(&mut ep.extension_name, name);
            ep.spec_version = spec_ver;
            exts.push(ep);
        }
        for &(name, spec_ver) in &[
            ("VK_KHR_get_physical_device_properties2", 2u32),
            ("VK_KHR_external_memory_capabilities", 1u32),
            ("VK_KHR_external_semaphore_capabilities", 1u32),
        ] {
            let mut ep = vk::ExtensionProperties::default();
            write_vk_cstr(&mut ep.extension_name, name);
            ep.spec_version = spec_ver;
            exts.push(ep);
        }
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { wsi::enumerate_slice(&exts, p_property_count, p_properties) }
    })
}

unsafe extern "system" fn vk_create_instance(
    p_create_info: *const vk::InstanceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_instance: *mut vk::Instance,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_instance.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let (app_name, api_version) = if !ci.p_application_info.is_null() {
            // SAFETY: Non-null `p_application_info`.
            let ai = unsafe { &*ci.p_application_info };
            let name = unsafe { cstr_to_string(ai.p_application_name, "helios-app") };
            let ver = if ai.api_version == 0 {
                vk::API_VERSION_1_3
            } else {
                ai.api_version
            };
            (name, ver)
        } else {
            ("helios-app".to_owned(), vk::API_VERSION_1_3)
        };

        let Ok(transport) = TransportClient::connect_shared() else {
            log::debug!("helios-vk-icd: failed to connect to Helios host");
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        match create_instance_with_transport(transport, &app_name, api_version) {
            Ok(inst) => {
                // SAFETY: `p_instance` checked non-null above.
                unsafe {
                    *p_instance = inst;
                }
                vk::Result::SUCCESS
            }
            Err(res) => res,
        }
    })
}

unsafe extern "system" fn vk_destroy_instance(
    instance: vk::Instance,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let raw = instance.as_raw() as usize as *mut IcdInstance;
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` was allocated via `Box::into_raw` in `create_instance_with_transport`.
        let inst = unsafe { Box::from_raw(raw) };
        let _ = inst.transport.send_async_on_queue(
            0,
            OP_CTRL_DESTROY_CONTEXT,
            0,
            inst.context_id,
            &[],
        );
        drop(inst);
    });
}

unsafe extern "system" fn vk_enumerate_physical_devices(
    instance: vk::Instance,
    p_physical_device_count: *mut u32,
    p_physical_devices: *mut vk::PhysicalDevice,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let raw = instance.as_raw() as usize as *const IcdInstance;
        if raw.is_null() || p_physical_device_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdInstance`.
        let inst = unsafe { &*raw };
        let devs = inst.physical_devices.lock();
        let handles: Vec<vk::PhysicalDevice> = devs
            .iter()
            .map(|pd| vk::PhysicalDevice::from_raw((&**pd as *const IcdPhysicalDevice) as usize as u64))
            .collect();
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { wsi::enumerate_slice(&handles, p_physical_device_count, p_physical_devices) }
    })
}

unsafe extern "system" fn vk_enumerate_physical_device_groups(
    instance: vk::Instance,
    p_group_count: *mut u32,
    p_group_properties: *mut vk::PhysicalDeviceGroupProperties<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let raw = instance.as_raw() as usize as *const IcdInstance;
        if raw.is_null() || p_group_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdInstance`.
        let inst = unsafe { &*raw };
        let devs = inst.physical_devices.lock();
        if p_group_properties.is_null() {
            // SAFETY: `p_group_count` checked non-null above.
            unsafe {
                *p_group_count = devs.len() as u32;
            }
            return vk::Result::SUCCESS;
        }
        // SAFETY: Caller supplies array of `*p_group_count` entries.
        let cap = unsafe { *p_group_count } as usize;
        let n = cap.min(devs.len());
        for (i, pd) in devs.iter().take(n).enumerate() {
            let mut g = vk::PhysicalDeviceGroupProperties {
                physical_device_count: 1,
                subset_allocation: vk::FALSE,
                ..Default::default()
            };
            g.physical_devices[0] =
                vk::PhysicalDevice::from_raw((&**pd as *const IcdPhysicalDevice) as usize as u64);
            unsafe {
                *p_group_properties.add(i) = g;
            }
        }
        unsafe {
            *p_group_count = n as u32;
        }
        if n < devs.len() {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    })
}

fn fill_physical_device_properties(snap: &PhysicalDeviceSnapshot) -> vk::PhysicalDeviceProperties {
    let mut props = vk::PhysicalDeviceProperties {
        api_version: snap.api_version.max(vk::API_VERSION_1_3),
        driver_version: snap.driver_version,
        vendor_id: snap.vendor_id,
        device_id: snap.device_id,
        device_type: vk::PhysicalDeviceType::from_raw(snap.device_type),
        pipeline_cache_uuid: snap.pipeline_cache_uuid,
        ..Default::default()
    };
    write_vk_cstr(&mut props.device_name, &snap.device_name);

    let copied_raw_limits = if cfg!(target_pointer_width = "64")
        && snap.raw_limits_bytes.len() == core::mem::size_of::<vk::PhysicalDeviceLimits>()
    {
        // SAFETY: Both host and guest are 64-bit little-endian with identical `VkPhysicalDeviceLimits` size.
        unsafe {
            ptr::copy_nonoverlapping(
                snap.raw_limits_bytes.as_ptr(),
                (&mut props.limits as *mut vk::PhysicalDeviceLimits).cast::<u8>(),
                snap.raw_limits_bytes.len(),
            );
        }
        true
    } else if cfg!(target_pointer_width = "32") && snap.raw_limits_bytes.len() == 504 {
        // WOW64 / 32-bit guest decoding 64-bit host `VkPhysicalDeviceLimits`:
        // `min_memory_map_alignment` is `size_t` (8 bytes on host, 4 bytes on 32-bit guest).
        let prefix_len = core::mem::offset_of!(vk::PhysicalDeviceLimits, min_memory_map_alignment);
        let host_map_off = (prefix_len + 7) & !7;
        let host_next_off = host_map_off + 8;
        let dst_next_off =
            core::mem::offset_of!(vk::PhysicalDeviceLimits, min_texel_buffer_offset_alignment);
        let dst_total = core::mem::size_of::<vk::PhysicalDeviceLimits>();
        if snap.raw_limits_bytes.len() - host_next_off == dst_total - dst_next_off {
            let dst = (&mut props.limits as *mut vk::PhysicalDeviceLimits).cast::<u8>();
            // SAFETY: Prefix and suffix lengths match exact field offsets on both ABIs.
            unsafe {
                ptr::copy_nonoverlapping(snap.raw_limits_bytes.as_ptr(), dst, prefix_len);
                let host_map_align = u64::from_le_bytes(
                    snap.raw_limits_bytes[host_map_off..host_map_off + 8]
                        .try_into()
                        .unwrap_or([0; 8]),
                );
                props.limits.min_memory_map_alignment =
                    host_map_align.min(usize::MAX as u64) as usize;
                ptr::copy_nonoverlapping(
                    snap.raw_limits_bytes.as_ptr().add(host_next_off),
                    dst.add(dst_next_off),
                    dst_total - dst_next_off,
                );
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    if !copied_raw_limits {
        props.limits.max_image_dimension1_d = 16384;
        props.limits.max_image_dimension2_d = 16384;
        props.limits.max_image_dimension3_d = 2048;
        props.limits.max_image_dimension_cube = 16384;
        props.limits.max_memory_allocation_count = snap.max_memory_allocation_count.max(4096);
        props.limits.min_memory_map_alignment = (snap.min_memory_map_alignment.max(64)) as usize;
        props.limits.min_uniform_buffer_offset_alignment =
            snap.min_uniform_buffer_offset_alignment.max(256);
        props.limits.min_storage_buffer_offset_alignment =
            snap.min_storage_buffer_offset_alignment.max(16);
        props.limits.timestamp_period = if snap.timestamp_period > 0.0 {
            snap.timestamp_period
        } else {
            1.0
        };
        props.limits.timestamp_compute_and_graphics = vk::TRUE;
        props.limits.max_compute_work_group_count = [65535, 65535, 65535];
        props.limits.max_compute_work_group_invocations = 1024;
        props.limits.max_compute_work_group_size = [1024, 1024, 64];
        props.limits.max_bound_descriptor_sets = 8;
        props.limits.max_push_constants_size = 256;
    }
    props
}

unsafe extern "system" fn vk_get_physical_device_properties(
    physical_device: vk::PhysicalDevice,
    p_properties: *mut vk::PhysicalDeviceProperties,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        unsafe {
            *p_properties = fill_physical_device_properties(&pd.snapshot);
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_properties2(
    physical_device: vk::PhysicalDevice,
    p_properties: *mut vk::PhysicalDeviceProperties2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        let p2 = unsafe { &mut *p_properties };
        p2.properties = fill_physical_device_properties(&pd.snapshot);

        // SAFETY: Valid Vulkan `pNext` output chain.
        unsafe {
            if let Some(drv) = find_pnext_mut::<vk::PhysicalDeviceDriverProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DRIVER_PROPERTIES,
            ) {
                drv.driver_id = vk::DriverId::from_raw(pd.snapshot.driver_id);
                write_vk_cstr(&mut drv.driver_name, &pd.snapshot.driver_name);
                write_vk_cstr(&mut drv.driver_info, &pd.snapshot.driver_info);
                drv.conformance_version = vk::ConformanceVersion {
                    major: pd.snapshot.conformance_version[0],
                    minor: pd.snapshot.conformance_version[1],
                    subminor: pd.snapshot.conformance_version[2],
                    patch: pd.snapshot.conformance_version[3],
                };
            }
            if let Some(id_props) = find_pnext_mut::<vk::PhysicalDeviceIDProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_ID_PROPERTIES,
            ) {
                id_props.device_uuid = pd.snapshot.device_uuid;
                id_props.driver_uuid = pd.snapshot.pipeline_cache_uuid;
                id_props.device_luid.copy_from_slice(&pd.snapshot.device_uuid[..8]);
                id_props.device_luid_valid = vk::TRUE;
                id_props.device_node_mask = 1;
            }
            if let Some(sg) = find_pnext_mut::<vk::PhysicalDeviceSubgroupProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            ) {
                sg.subgroup_size = pd.snapshot.subgroup_size.max(32);
                sg.supported_stages = vk::ShaderStageFlags::ALL;
                sg.supported_operations = vk::SubgroupFeatureFlags::BASIC
                    | vk::SubgroupFeatureFlags::VOTE
                    | vk::SubgroupFeatureFlags::ARITHMETIC
                    | vk::SubgroupFeatureFlags::BALLOT
                    | vk::SubgroupFeatureFlags::SHUFFLE;
            }
            if let Some(host_ext) =
                find_pnext_mut::<vk::PhysicalDeviceExternalMemoryHostPropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
                )
            {
                host_ext.min_imported_host_pointer_alignment =
                    pd.snapshot.min_imported_host_pointer_alignment.max(4096);
            }
            if let Some(p11) = find_pnext_mut::<vk::PhysicalDeviceVulkan11Properties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
            ) {
                p11.device_uuid = pd.snapshot.device_uuid;
                p11.driver_uuid = pd.snapshot.pipeline_cache_uuid;
                p11.device_luid.copy_from_slice(&pd.snapshot.device_uuid[..8]);
                p11.device_luid_valid = vk::TRUE;
                p11.device_node_mask = 1;
                p11.subgroup_size = pd.snapshot.subgroup_size.max(32);
                p11.subgroup_supported_stages = vk::ShaderStageFlags::ALL;
                p11.subgroup_supported_operations = vk::SubgroupFeatureFlags::BASIC
                    | vk::SubgroupFeatureFlags::VOTE
                    | vk::SubgroupFeatureFlags::ARITHMETIC
                    | vk::SubgroupFeatureFlags::BALLOT
                    | vk::SubgroupFeatureFlags::SHUFFLE
                    | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
                    | vk::SubgroupFeatureFlags::CLUSTERED
                    | vk::SubgroupFeatureFlags::QUAD;
                p11.subgroup_quad_operations_in_all_stages = vk::TRUE;
                p11.point_clipping_behavior = vk::PointClippingBehavior::ALL_CLIP_PLANES;
                p11.max_multiview_view_count = 32;
                p11.max_multiview_instance_index = i32::MAX as u32;
                p11.max_per_set_descriptors = 1024;
                p11.max_memory_allocation_size = 4 * 1024 * 1024 * 1024;
            }
            if let Some(p12) = find_pnext_mut::<vk::PhysicalDeviceVulkan12Properties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
            ) {
                p12.driver_id = vk::DriverId::from_raw(pd.snapshot.driver_id);
                write_vk_cstr(&mut p12.driver_name, &pd.snapshot.driver_name);
                write_vk_cstr(&mut p12.driver_info, &pd.snapshot.driver_info);
                p12.conformance_version = vk::ConformanceVersion {
                    major: pd.snapshot.conformance_version[0],
                    minor: pd.snapshot.conformance_version[1],
                    subminor: pd.snapshot.conformance_version[2],
                    patch: pd.snapshot.conformance_version[3],
                };
                p12.denorm_behavior_independence = vk::ShaderFloatControlsIndependence::ALL;
                p12.rounding_mode_independence = vk::ShaderFloatControlsIndependence::ALL;
                let dil = pd.snapshot.descriptor_indexing_limits;
                let nz = |v: u32, fallback: u32| if v != 0 { v } else { fallback };
                p12.max_update_after_bind_descriptors_in_all_pools =
                    nz(dil.max_update_after_bind_descriptors_in_all_pools, 1_048_576);
                p12.shader_uniform_buffer_array_non_uniform_indexing_native = vk::TRUE;
                p12.shader_sampled_image_array_non_uniform_indexing_native = vk::TRUE;
                p12.shader_storage_buffer_array_non_uniform_indexing_native = vk::TRUE;
                p12.shader_storage_image_array_non_uniform_indexing_native = vk::TRUE;
                p12.shader_input_attachment_array_non_uniform_indexing_native = vk::TRUE;
                p12.robust_buffer_access_update_after_bind = vk::TRUE;
                p12.quad_divergent_implicit_lod = vk::TRUE;
                p12.max_per_stage_descriptor_update_after_bind_samplers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_samplers,
                    500_000,
                );
                p12.max_per_stage_descriptor_update_after_bind_uniform_buffers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_uniform_buffers,
                    500_000,
                );
                p12.max_per_stage_descriptor_update_after_bind_storage_buffers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_storage_buffers,
                    500_000,
                );
                p12.max_per_stage_descriptor_update_after_bind_sampled_images = nz(
                    dil.max_per_stage_descriptor_update_after_bind_sampled_images,
                    500_000,
                );
                p12.max_per_stage_descriptor_update_after_bind_storage_images = nz(
                    dil.max_per_stage_descriptor_update_after_bind_storage_images,
                    500_000,
                );
                p12.max_per_stage_descriptor_update_after_bind_input_attachments = nz(
                    dil.max_per_stage_descriptor_update_after_bind_input_attachments,
                    500_000,
                );
                p12.max_per_stage_update_after_bind_resources =
                    nz(dil.max_per_stage_update_after_bind_resources, 1_048_576);
                p12.max_descriptor_set_update_after_bind_samplers =
                    nz(dil.max_descriptor_set_update_after_bind_samplers, 500_000);
                p12.max_descriptor_set_update_after_bind_uniform_buffers = nz(
                    dil.max_descriptor_set_update_after_bind_uniform_buffers,
                    500_000,
                );
                p12.max_descriptor_set_update_after_bind_uniform_buffers_dynamic = nz(
                    dil.max_descriptor_set_update_after_bind_uniform_buffers_dynamic,
                    15,
                );
                p12.max_descriptor_set_update_after_bind_storage_buffers = nz(
                    dil.max_descriptor_set_update_after_bind_storage_buffers,
                    500_000,
                );
                p12.max_descriptor_set_update_after_bind_storage_buffers_dynamic = nz(
                    dil.max_descriptor_set_update_after_bind_storage_buffers_dynamic,
                    16,
                );
                p12.max_descriptor_set_update_after_bind_sampled_images = nz(
                    dil.max_descriptor_set_update_after_bind_sampled_images,
                    500_000,
                );
                p12.max_descriptor_set_update_after_bind_storage_images = nz(
                    dil.max_descriptor_set_update_after_bind_storage_images,
                    500_000,
                );
                p12.max_descriptor_set_update_after_bind_input_attachments = nz(
                    dil.max_descriptor_set_update_after_bind_input_attachments,
                    500_000,
                );
                p12.supported_depth_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                    | vk::ResolveModeFlags::AVERAGE
                    | vk::ResolveModeFlags::MIN
                    | vk::ResolveModeFlags::MAX;
                p12.supported_stencil_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                    | vk::ResolveModeFlags::MIN
                    | vk::ResolveModeFlags::MAX;
                p12.independent_resolve_none = vk::TRUE;
                p12.independent_resolve = vk::TRUE;
                p12.filter_minmax_single_component_formats = vk::TRUE;
                p12.filter_minmax_image_component_mapping = vk::TRUE;
                p12.max_timeline_semaphore_value_difference = i64::MAX as u64;
                p12.framebuffer_integer_color_sample_counts =
                    vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4;
            }
            if let Some(p13) = find_pnext_mut::<vk::PhysicalDeviceVulkan13Properties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
            ) {
                p13.min_subgroup_size = pd.snapshot.subgroup_size.max(32);
                p13.max_subgroup_size = pd.snapshot.subgroup_size.max(32);
                p13.max_compute_workgroup_subgroups = 32;
                p13.required_subgroup_size_stages = vk::ShaderStageFlags::ALL;
                p13.max_inline_uniform_block_size = 256;
                p13.max_per_stage_descriptor_inline_uniform_blocks = 32;
                p13.max_per_stage_descriptor_update_after_bind_inline_uniform_blocks = 32;
                p13.max_descriptor_set_inline_uniform_blocks = 32;
                p13.max_descriptor_set_update_after_bind_inline_uniform_blocks = 32;
                p13.max_inline_uniform_total_size = 3584;
                p13.storage_texel_buffer_offset_alignment_bytes = 16;
                p13.storage_texel_buffer_offset_single_texel_alignment = vk::TRUE;
                p13.uniform_texel_buffer_offset_alignment_bytes = 16;
                p13.uniform_texel_buffer_offset_single_texel_alignment = vk::TRUE;
                p13.max_buffer_size = u32::MAX as u64;
            }
            if let Some(m3) = find_pnext_mut::<vk::PhysicalDeviceMaintenance3Properties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES,
            ) {
                m3.max_per_set_descriptors = 1024;
                m3.max_memory_allocation_size = 4 * 1024 * 1024 * 1024;
            }
            if let Some(m4) = find_pnext_mut::<vk::PhysicalDeviceMaintenance4Properties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES,
            ) {
                m4.max_buffer_size = u32::MAX as u64;
            }
            if let Some(mv) = find_pnext_mut::<vk::PhysicalDeviceMultiviewProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES,
            ) {
                mv.max_multiview_view_count = 32;
                mv.max_multiview_instance_index = i32::MAX as u32;
            }
            if let Some(dsr) =
                find_pnext_mut::<vk::PhysicalDeviceDepthStencilResolveProperties<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES,
                )
            {
                dsr.supported_depth_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                    | vk::ResolveModeFlags::AVERAGE
                    | vk::ResolveModeFlags::MIN
                    | vk::ResolveModeFlags::MAX;
                dsr.supported_stencil_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                    | vk::ResolveModeFlags::MIN
                    | vk::ResolveModeFlags::MAX;
                dsr.independent_resolve_none = vk::TRUE;
                dsr.independent_resolve = vk::TRUE;
            }
            if let Some(tl) = find_pnext_mut::<vk::PhysicalDeviceTimelineSemaphoreProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES,
            ) {
                tl.max_timeline_semaphore_value_difference = i64::MAX as u64;
            }
            if let Some(di) =
                find_pnext_mut::<vk::PhysicalDeviceDescriptorIndexingProperties<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES,
                )
            {
                let dil = pd.snapshot.descriptor_indexing_limits;
                let nz = |v: u32, fallback: u32| if v != 0 { v } else { fallback };
                di.max_update_after_bind_descriptors_in_all_pools =
                    nz(dil.max_update_after_bind_descriptors_in_all_pools, 1_048_576);
                di.shader_uniform_buffer_array_non_uniform_indexing_native = vk::TRUE;
                di.shader_sampled_image_array_non_uniform_indexing_native = vk::TRUE;
                di.shader_storage_buffer_array_non_uniform_indexing_native = vk::TRUE;
                di.shader_storage_image_array_non_uniform_indexing_native = vk::TRUE;
                di.shader_input_attachment_array_non_uniform_indexing_native = vk::TRUE;
                di.robust_buffer_access_update_after_bind = vk::TRUE;
                di.quad_divergent_implicit_lod = vk::TRUE;
                di.max_per_stage_descriptor_update_after_bind_samplers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_samplers,
                    500_000,
                );
                di.max_per_stage_descriptor_update_after_bind_uniform_buffers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_uniform_buffers,
                    500_000,
                );
                di.max_per_stage_descriptor_update_after_bind_storage_buffers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_storage_buffers,
                    500_000,
                );
                di.max_per_stage_descriptor_update_after_bind_sampled_images = nz(
                    dil.max_per_stage_descriptor_update_after_bind_sampled_images,
                    500_000,
                );
                di.max_per_stage_descriptor_update_after_bind_storage_images = nz(
                    dil.max_per_stage_descriptor_update_after_bind_storage_images,
                    500_000,
                );
                di.max_per_stage_descriptor_update_after_bind_input_attachments = nz(
                    dil.max_per_stage_descriptor_update_after_bind_input_attachments,
                    500_000,
                );
                di.max_per_stage_update_after_bind_resources =
                    nz(dil.max_per_stage_update_after_bind_resources, 1_048_576);
                di.max_descriptor_set_update_after_bind_samplers =
                    nz(dil.max_descriptor_set_update_after_bind_samplers, 500_000);
                di.max_descriptor_set_update_after_bind_uniform_buffers = nz(
                    dil.max_descriptor_set_update_after_bind_uniform_buffers,
                    500_000,
                );
                di.max_descriptor_set_update_after_bind_uniform_buffers_dynamic = nz(
                    dil.max_descriptor_set_update_after_bind_uniform_buffers_dynamic,
                    15,
                );
                di.max_descriptor_set_update_after_bind_storage_buffers = nz(
                    dil.max_descriptor_set_update_after_bind_storage_buffers,
                    500_000,
                );
                di.max_descriptor_set_update_after_bind_storage_buffers_dynamic = nz(
                    dil.max_descriptor_set_update_after_bind_storage_buffers_dynamic,
                    16,
                );
                di.max_descriptor_set_update_after_bind_sampled_images = nz(
                    dil.max_descriptor_set_update_after_bind_sampled_images,
                    500_000,
                );
                di.max_descriptor_set_update_after_bind_storage_images = nz(
                    dil.max_descriptor_set_update_after_bind_storage_images,
                    500_000,
                );
                di.max_descriptor_set_update_after_bind_input_attachments = nz(
                    dil.max_descriptor_set_update_after_bind_input_attachments,
                    500_000,
                );
            }
            if let Some(iub) =
                find_pnext_mut::<vk::PhysicalDeviceInlineUniformBlockProperties<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES,
                )
            {
                iub.max_inline_uniform_block_size = 256;
                iub.max_per_stage_descriptor_inline_uniform_blocks = 32;
                iub.max_per_stage_descriptor_update_after_bind_inline_uniform_blocks = 32;
                iub.max_descriptor_set_inline_uniform_blocks = 32;
                iub.max_descriptor_set_update_after_bind_inline_uniform_blocks = 32;
            }
            if let Some(ssc) =
                find_pnext_mut::<vk::PhysicalDeviceSubgroupSizeControlProperties<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
                )
            {
                ssc.min_subgroup_size = pd.snapshot.subgroup_size.max(32);
                ssc.max_subgroup_size = pd.snapshot.subgroup_size.max(32);
                ssc.max_compute_workgroup_subgroups = 32;
                ssc.required_subgroup_size_stages = vk::ShaderStageFlags::ALL;
            }
            if let Some(pc) = find_pnext_mut::<vk::PhysicalDevicePointClippingProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES,
            ) {
                pc.point_clipping_behavior = vk::PointClippingBehavior::ALL_CLIP_PLANES;
            }
            if let Some(vad) =
                find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorPropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT,
                )
            {
                vad.max_vertex_attrib_divisor = u32::MAX;
            }
            if let Some(vad_khr) =
                find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorPropertiesKHR<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR,
                )
            {
                vad_khr.max_vertex_attrib_divisor = u32::MAX;
                vad_khr.supports_non_zero_first_instance = vk::TRUE;
            }
            if let Some(cbc) =
                find_pnext_mut::<vk::PhysicalDeviceCustomBorderColorPropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT,
                )
            {
                let has_cbc = pd
                    .snapshot
                    .supported_extensions
                    .iter()
                    .any(|e| e.name == "VK_EXT_custom_border_color");
                cbc.max_custom_border_color_samplers = if has_cbc { 4096 } else { 0 };
            }
            if let Some(pv) =
                find_pnext_mut::<vk::PhysicalDeviceProvokingVertexPropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT,
                )
            {
                pv.provoking_vertex_mode_per_pipeline = vk::TRUE;
                pv.transform_feedback_preserves_triangle_fan_provoking_vertex = vk::FALSE;
            }
            if let Some(lr) =
                find_pnext_mut::<vk::PhysicalDeviceLineRasterizationPropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_EXT,
                )
            {
                lr.line_sub_pixel_precision_bits = 8;
            }
            if let Some(lr_khr) =
                find_pnext_mut::<vk::PhysicalDeviceLineRasterizationPropertiesKHR<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR,
                )
            {
                lr_khr.line_sub_pixel_precision_bits = 8;
            }
            if let Some(m6p) = find_pnext_mut::<vk::PhysicalDeviceMaintenance6PropertiesKHR<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR,
            ) {
                m6p.block_texel_view_compatible_multiple_layers = vk::TRUE;
                m6p.max_combined_image_sampler_descriptor_count = 1;
                m6p.fragment_shading_rate_clamp_combiner_inputs = vk::FALSE;
            }
            if let Some(tf) =
                find_pnext_mut::<vk::PhysicalDeviceTransformFeedbackPropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT,
                )
            {
                let has_tf = pd
                    .snapshot
                    .supported_extensions
                    .iter()
                    .any(|e| e.name == "VK_EXT_transform_feedback");
                if has_tf {
                    tf.max_transform_feedback_streams = 4;
                    tf.max_transform_feedback_buffers = 4;
                    tf.max_transform_feedback_buffer_size = u32::MAX as u64;
                    tf.max_transform_feedback_stream_data_size = 2048;
                    tf.max_transform_feedback_buffer_data_size = 512;
                    tf.max_transform_feedback_buffer_data_stride = 2048;
                    tf.transform_feedback_queries = vk::TRUE;
                    tf.transform_feedback_streams_lines_triangles = vk::FALSE;
                    tf.transform_feedback_rasterization_stream_select = vk::TRUE;
                    tf.transform_feedback_draw = vk::TRUE;
                } else {
                    tf.max_transform_feedback_streams = 0;
                    tf.max_transform_feedback_buffers = 0;
                    tf.max_transform_feedback_buffer_size = 0;
                    tf.max_transform_feedback_stream_data_size = 0;
                    tf.max_transform_feedback_buffer_data_size = 0;
                    tf.max_transform_feedback_buffer_data_stride = 0;
                    tf.transform_feedback_queries = vk::FALSE;
                    tf.transform_feedback_streams_lines_triangles = vk::FALSE;
                    tf.transform_feedback_rasterization_stream_select = vk::FALSE;
                    tf.transform_feedback_draw = vk::FALSE;
                }
            }
            if let Some(eds3) =
                find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT,
                )
            {
                eds3.dynamic_primitive_topology_unrestricted = vk::TRUE;
            }
            if let Some(pd_push) =
                find_pnext_mut::<vk::PhysicalDevicePushDescriptorPropertiesKHR<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR,
                )
            {
                pd_push.max_push_descriptors = 32;
            }
            if let Some(r2p) = find_pnext_mut::<vk::PhysicalDeviceRobustness2PropertiesEXT<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT,
            ) {
                r2p.robust_storage_buffer_access_size_alignment = 1;
                r2p.robust_uniform_buffer_access_size_alignment = 256;
            }
            if let Some(gplp) =
                find_pnext_mut::<vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT,
                )
            {
                gplp.graphics_pipeline_library_fast_linking = vk::FALSE;
                gplp.graphics_pipeline_library_independent_interpolation_decoration = vk::FALSE;
            }
            if let Some(m5p) = find_pnext_mut::<vk::PhysicalDeviceMaintenance5PropertiesKHR<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR,
            ) {
                m5p.early_fragment_multisample_coverage_after_sample_counting = vk::TRUE;
                m5p.early_fragment_sample_mask_test_before_sample_counting = vk::TRUE;
                m5p.depth_stencil_swizzle_one_support = vk::TRUE;
                m5p.polygon_mode_point_size = vk::TRUE;
                m5p.non_strict_single_pixel_wide_lines_use_parallelogram = vk::FALSE;
                m5p.non_strict_wide_lines_use_parallelogram = vk::FALSE;
            }
        }
    });
}

fn fill_physical_device_features() -> vk::PhysicalDeviceFeatures {
    vk::PhysicalDeviceFeatures {
        robust_buffer_access: vk::TRUE,
        full_draw_index_uint32: vk::TRUE,
        image_cube_array: vk::TRUE,
        independent_blend: vk::TRUE,
        geometry_shader: vk::TRUE,
        tessellation_shader: vk::TRUE,
        sample_rate_shading: vk::TRUE,
        dual_src_blend: vk::TRUE,
        logic_op: vk::TRUE,
        multi_draw_indirect: vk::TRUE,
        draw_indirect_first_instance: vk::TRUE,
        depth_clamp: vk::TRUE,
        depth_bias_clamp: vk::TRUE,
        fill_mode_non_solid: vk::TRUE,
        depth_bounds: vk::TRUE,
        wide_lines: vk::TRUE,
        large_points: vk::TRUE,
        alpha_to_one: vk::TRUE,
        multi_viewport: vk::TRUE,
        sampler_anisotropy: vk::TRUE,
        texture_compression_bc: vk::TRUE,
        occlusion_query_precise: vk::TRUE,
        pipeline_statistics_query: vk::TRUE,
        vertex_pipeline_stores_and_atomics: vk::TRUE,
        fragment_stores_and_atomics: vk::TRUE,
        shader_tessellation_and_geometry_point_size: vk::TRUE,
        shader_image_gather_extended: vk::TRUE,
        shader_storage_image_extended_formats: vk::TRUE,
        shader_storage_image_multisample: vk::TRUE,
        shader_storage_image_read_without_format: vk::TRUE,
        shader_storage_image_write_without_format: vk::TRUE,
        shader_uniform_buffer_array_dynamic_indexing: vk::TRUE,
        shader_sampled_image_array_dynamic_indexing: vk::TRUE,
        shader_storage_buffer_array_dynamic_indexing: vk::TRUE,
        shader_storage_image_array_dynamic_indexing: vk::TRUE,
        shader_clip_distance: vk::TRUE,
        shader_cull_distance: vk::TRUE,
        shader_float64: vk::TRUE,
        shader_int64: vk::TRUE,
        shader_int16: vk::TRUE,
        shader_resource_min_lod: vk::TRUE,
        variable_multisample_rate: vk::TRUE,
        inherited_queries: vk::TRUE,
        ..Default::default()
    }
}

unsafe extern "system" fn vk_get_physical_device_features(
    physical_device: vk::PhysicalDevice,
    p_features: *mut vk::PhysicalDeviceFeatures,
) {
    ffi_guard((), || {
        if physical_device == vk::PhysicalDevice::null() || p_features.is_null() {
            return;
        }
        // SAFETY: `p_features` checked non-null above.
        unsafe {
            *p_features = fill_physical_device_features();
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_features2(
    physical_device: vk::PhysicalDevice,
    p_features: *mut vk::PhysicalDeviceFeatures2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_features.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        let f2 = unsafe { &mut *p_features };
        f2.features = fill_physical_device_features();
        let bda_flag = if pd.snapshot.bda_supported {
            vk::TRUE
        } else {
            vk::FALSE
        };
        let r2_flag = if pd.snapshot.robustness2_enabled {
            vk::TRUE
        } else {
            vk::FALSE
        };
        let ef = &pd.snapshot.ext_features;
        let b = |v: bool| if v { vk::TRUE } else { vk::FALSE };

        // SAFETY: Valid Vulkan `pNext` output chain.
        unsafe {
            if let Some(f11) = find_pnext_mut::<vk::PhysicalDeviceVulkan11Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            ) {
                f11.storage_buffer16_bit_access = vk::TRUE;
                f11.uniform_and_storage_buffer16_bit_access =
                    b(ef.uniform_and_storage_buffer_16bit_access);
                f11.storage_push_constant16 = b(ef.storage_push_constant_16);
                f11.multiview = vk::TRUE;
                f11.multiview_geometry_shader = b(ef.multiview_geometry_shader);
                f11.multiview_tessellation_shader = b(ef.multiview_tessellation_shader);
                f11.variable_pointers_storage_buffer = vk::TRUE;
                f11.variable_pointers = vk::TRUE;
                f11.sampler_ycbcr_conversion = vk::TRUE;
                f11.shader_draw_parameters = vk::TRUE;
            }
            if let Some(f12) = find_pnext_mut::<vk::PhysicalDeviceVulkan12Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            ) {
                f12.sampler_mirror_clamp_to_edge = vk::TRUE;
                f12.draw_indirect_count = vk::TRUE;
                f12.storage_buffer8_bit_access = vk::TRUE;
                f12.uniform_and_storage_buffer8_bit_access = vk::TRUE;
                f12.storage_push_constant8 = vk::TRUE;
                f12.shader_int8 = vk::TRUE;
                f12.descriptor_indexing = vk::TRUE;
                f12.shader_input_attachment_array_dynamic_indexing = vk::TRUE;
                f12.shader_uniform_texel_buffer_array_dynamic_indexing = vk::TRUE;
                f12.shader_storage_texel_buffer_array_dynamic_indexing = vk::TRUE;
                f12.shader_uniform_buffer_array_non_uniform_indexing = vk::TRUE;
                f12.shader_sampled_image_array_non_uniform_indexing = vk::TRUE;
                f12.shader_storage_buffer_array_non_uniform_indexing = vk::TRUE;
                f12.shader_storage_image_array_non_uniform_indexing = vk::TRUE;
                f12.shader_input_attachment_array_non_uniform_indexing = vk::TRUE;
                f12.shader_uniform_texel_buffer_array_non_uniform_indexing = vk::TRUE;
                f12.shader_storage_texel_buffer_array_non_uniform_indexing = vk::TRUE;
                f12.descriptor_binding_uniform_buffer_update_after_bind = vk::TRUE;
                f12.descriptor_binding_sampled_image_update_after_bind = vk::TRUE;
                f12.descriptor_binding_storage_image_update_after_bind = vk::TRUE;
                f12.descriptor_binding_storage_buffer_update_after_bind = vk::TRUE;
                f12.descriptor_binding_uniform_texel_buffer_update_after_bind = vk::TRUE;
                f12.descriptor_binding_storage_texel_buffer_update_after_bind = vk::TRUE;
                f12.descriptor_binding_update_unused_while_pending = vk::TRUE;
                f12.descriptor_binding_partially_bound = vk::TRUE;
                f12.descriptor_binding_variable_descriptor_count = vk::TRUE;
                f12.runtime_descriptor_array = vk::TRUE;
                f12.sampler_filter_minmax = vk::TRUE;
                f12.scalar_block_layout = vk::TRUE;
                f12.imageless_framebuffer = vk::FALSE;
                f12.uniform_buffer_standard_layout = vk::TRUE;
                f12.shader_subgroup_extended_types = vk::TRUE;
                f12.separate_depth_stencil_layouts = vk::TRUE;
                f12.host_query_reset = vk::TRUE;
                f12.timeline_semaphore = vk::TRUE;
                f12.buffer_device_address = bda_flag;
                f12.vulkan_memory_model = vk::TRUE;
                f12.vulkan_memory_model_device_scope = vk::TRUE;
                f12.shader_output_viewport_index = vk::TRUE;
                f12.shader_output_layer = vk::TRUE;
                f12.subgroup_broadcast_dynamic_id = vk::TRUE;
            }
            if let Some(f13) = find_pnext_mut::<vk::PhysicalDeviceVulkan13Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            ) {
                f13.robust_image_access = vk::TRUE;
                f13.inline_uniform_block = vk::TRUE;
                f13.descriptor_binding_inline_uniform_block_update_after_bind = vk::TRUE;
                f13.pipeline_creation_cache_control = vk::TRUE;
                f13.private_data = vk::TRUE;
                f13.shader_demote_to_helper_invocation = vk::TRUE;
                f13.shader_terminate_invocation = vk::TRUE;
                f13.subgroup_size_control = vk::TRUE;
                f13.compute_full_subgroups = b(ef.compute_full_subgroups);
                f13.synchronization2 = vk::TRUE;
                f13.shader_zero_initialize_workgroup_memory = vk::TRUE;
                f13.dynamic_rendering = vk::TRUE;
                f13.shader_integer_dot_product = vk::TRUE;
                f13.maintenance4 = vk::TRUE;
            }
            // Standalone KHR/EXT feature structs queried directly by Mesa Zink, DXVK, and VKD3D:
            if let Some(s16) = find_pnext_mut::<vk::PhysicalDevice16BitStorageFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            ) {
                s16.storage_buffer16_bit_access = vk::TRUE;
                s16.uniform_and_storage_buffer16_bit_access =
                    b(ef.uniform_and_storage_buffer_16bit_access);
                s16.storage_push_constant16 = b(ef.storage_push_constant_16);
                s16.storage_input_output16 = vk::FALSE;
            }
            if let Some(im) = find_pnext_mut::<vk::PhysicalDeviceImagelessFramebufferFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES,
            ) {
                im.imageless_framebuffer = vk::FALSE;
            }
            if let Some(tl) = find_pnext_mut::<vk::PhysicalDeviceTimelineSemaphoreFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            ) {
                tl.timeline_semaphore = vk::TRUE;
            }
            if let Some(dr) = find_pnext_mut::<vk::PhysicalDeviceDynamicRenderingFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
            ) {
                dr.dynamic_rendering = vk::TRUE;
            }
            if let Some(s2) = find_pnext_mut::<vk::PhysicalDeviceSynchronization2Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
            ) {
                s2.synchronization2 = vk::TRUE;
            }
            if let Some(m4) = find_pnext_mut::<vk::PhysicalDeviceMaintenance4Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES,
            ) {
                m4.maintenance4 = vk::TRUE;
            }
            if let Some(sbl) = find_pnext_mut::<vk::PhysicalDeviceScalarBlockLayoutFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES,
            ) {
                sbl.scalar_block_layout = vk::TRUE;
            }
            if let Some(sdsl) =
                find_pnext_mut::<vk::PhysicalDeviceSeparateDepthStencilLayoutsFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES,
                )
            {
                sdsl.separate_depth_stencil_layouts = vk::TRUE;
            }
            if let Some(hqr) = find_pnext_mut::<vk::PhysicalDeviceHostQueryResetFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES,
            ) {
                hqr.host_query_reset = vk::TRUE;
            }
            if let Some(sdp) =
                find_pnext_mut::<vk::PhysicalDeviceShaderDrawParametersFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES,
                )
            {
                sdp.shader_draw_parameters = vk::TRUE;
            }
            if let Some(mv) = find_pnext_mut::<vk::PhysicalDeviceMultiviewFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MULTIVIEW_FEATURES,
            ) {
                mv.multiview = vk::TRUE;
                mv.multiview_geometry_shader = b(ef.multiview_geometry_shader);
                mv.multiview_tessellation_shader = b(ef.multiview_tessellation_shader);
            }
            if let Some(di) = find_pnext_mut::<vk::PhysicalDeviceDescriptorIndexingFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
            ) {
                di.shader_input_attachment_array_dynamic_indexing = vk::TRUE;
                di.shader_uniform_texel_buffer_array_dynamic_indexing = vk::TRUE;
                di.shader_storage_texel_buffer_array_dynamic_indexing = vk::TRUE;
                di.shader_uniform_buffer_array_non_uniform_indexing = vk::TRUE;
                di.shader_sampled_image_array_non_uniform_indexing = vk::TRUE;
                di.shader_storage_buffer_array_non_uniform_indexing = vk::TRUE;
                di.shader_storage_image_array_non_uniform_indexing = vk::TRUE;
                di.shader_input_attachment_array_non_uniform_indexing = vk::TRUE;
                di.shader_uniform_texel_buffer_array_non_uniform_indexing = vk::TRUE;
                di.shader_storage_texel_buffer_array_non_uniform_indexing = vk::TRUE;
                di.descriptor_binding_uniform_buffer_update_after_bind = vk::TRUE;
                di.descriptor_binding_sampled_image_update_after_bind = vk::TRUE;
                di.descriptor_binding_storage_image_update_after_bind = vk::TRUE;
                di.descriptor_binding_storage_buffer_update_after_bind = vk::TRUE;
                di.descriptor_binding_uniform_texel_buffer_update_after_bind = vk::TRUE;
                di.descriptor_binding_storage_texel_buffer_update_after_bind = vk::TRUE;
                di.descriptor_binding_update_unused_while_pending = vk::TRUE;
                di.descriptor_binding_partially_bound = vk::TRUE;
                di.descriptor_binding_variable_descriptor_count = vk::TRUE;
                di.runtime_descriptor_array = vk::TRUE;
            }
            if let Some(mdt) =
                find_pnext_mut::<vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT,
                )
            {
                mdt.mutable_descriptor_type = b(ef.mutable_descriptor_type);
            }
            if let Some(ub) =
                find_pnext_mut::<vk::PhysicalDeviceUniformBufferStandardLayoutFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES,
                )
            {
                ub.uniform_buffer_standard_layout = vk::TRUE;
            }
            if let Some(bda) =
                find_pnext_mut::<vk::PhysicalDeviceBufferDeviceAddressFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
                )
            {
                bda.buffer_device_address = bda_flag;
            }
            if let Some(iub) = find_pnext_mut::<vk::PhysicalDeviceInlineUniformBlockFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES,
            ) {
                iub.inline_uniform_block = vk::TRUE;
                iub.descriptor_binding_inline_uniform_block_update_after_bind = vk::TRUE;
            }
            if let Some(pd_f) = find_pnext_mut::<vk::PhysicalDevicePrivateDataFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES,
            ) {
                pd_f.private_data = vk::TRUE;
            }
            if let Some(pcc) =
                find_pnext_mut::<vk::PhysicalDevicePipelineCreationCacheControlFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES,
                )
            {
                pcc.pipeline_creation_cache_control = vk::TRUE;
            }
            if let Some(ssc) =
                find_pnext_mut::<vk::PhysicalDeviceSubgroupSizeControlFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
                )
            {
                ssc.subgroup_size_control = vk::TRUE;
                ssc.compute_full_subgroups = b(ef.compute_full_subgroups);
            }
            if let Some(dem) =
                find_pnext_mut::<vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES,
                )
            {
                dem.shader_demote_to_helper_invocation = vk::TRUE;
            }
            if let Some(eds1) =
                find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT,
                )
            {
                eds1.extended_dynamic_state = vk::TRUE;
            }
            if let Some(eds2) =
                find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT,
                )
            {
                eds2.extended_dynamic_state2 = b(ef.eds2);
                eds2.extended_dynamic_state2_logic_op = b(ef.eds2_logic_op);
                eds2.extended_dynamic_state2_patch_control_points =
                    b(ef.eds2_patch_control_points);
            }
            if let Some(eds3) =
                find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
                )
            {
                // Explicitly zero all unimplemented EDS3 bits while preserving `s_type`/`p_next`.
                let (s_type, p_next) = (eds3.s_type, eds3.p_next);
                *eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
                eds3.s_type = s_type;
                eds3.p_next = p_next;
                let has_bit = |bit: u32| b((ef.eds3_mask & bit) != 0);
                eds3.extended_dynamic_state3_polygon_mode = has_bit(eds3_bit::POLYGON_MODE);
                eds3.extended_dynamic_state3_rasterization_samples =
                    has_bit(eds3_bit::RASTERIZATION_SAMPLES);
                eds3.extended_dynamic_state3_sample_mask = has_bit(eds3_bit::SAMPLE_MASK);
                eds3.extended_dynamic_state3_alpha_to_coverage_enable =
                    has_bit(eds3_bit::ALPHA_TO_COVERAGE_ENABLE);
                eds3.extended_dynamic_state3_alpha_to_one_enable =
                    has_bit(eds3_bit::ALPHA_TO_ONE_ENABLE);
                eds3.extended_dynamic_state3_logic_op_enable = has_bit(eds3_bit::LOGIC_OP_ENABLE);
                eds3.extended_dynamic_state3_color_blend_enable =
                    has_bit(eds3_bit::COLOR_BLEND_ENABLE);
                eds3.extended_dynamic_state3_color_blend_equation =
                    has_bit(eds3_bit::COLOR_BLEND_EQUATION);
                eds3.extended_dynamic_state3_color_write_mask =
                    has_bit(eds3_bit::COLOR_WRITE_MASK);
                eds3.extended_dynamic_state3_depth_clamp_enable =
                    has_bit(eds3_bit::DEPTH_CLAMP_ENABLE);
                eds3.extended_dynamic_state3_depth_clip_enable =
                    has_bit(eds3_bit::DEPTH_CLIP_ENABLE);
                eds3.extended_dynamic_state3_provoking_vertex_mode =
                    has_bit(eds3_bit::PROVOKING_VERTEX_MODE);
                eds3.extended_dynamic_state3_line_rasterization_mode =
                    has_bit(eds3_bit::LINE_RASTERIZATION_MODE);
                eds3.extended_dynamic_state3_line_stipple_enable =
                    has_bit(eds3_bit::LINE_STIPPLE_ENABLE);
                eds3.extended_dynamic_state3_depth_clip_negative_one_to_one =
                    has_bit(eds3_bit::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
                eds3.extended_dynamic_state3_tessellation_domain_origin =
                    has_bit(eds3_bit::TESSELLATION_DOMAIN_ORIGIN);
                eds3.extended_dynamic_state3_rasterization_stream =
                    has_bit(eds3_bit::RASTERIZATION_STREAM);
            }
            if let Some(cwe) = find_pnext_mut::<vk::PhysicalDeviceColorWriteEnableFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT,
            ) {
                cwe.color_write_enable = b(ef.color_write_enable);
            }
            if let Some(cbc) =
                find_pnext_mut::<vk::PhysicalDeviceCustomBorderColorFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
                )
            {
                cbc.custom_border_colors = b(ef.custom_border_color);
                cbc.custom_border_color_without_format =
                    b(ef.custom_border_color_without_format);
            }
            if let Some(vad) =
                find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT,
                )
            {
                vad.vertex_attribute_instance_rate_divisor =
                    b(ef.vertex_attribute_instance_rate_divisor);
                vad.vertex_attribute_instance_rate_zero_divisor =
                    b(ef.vertex_attribute_instance_rate_zero_divisor);
            }
            if let Some(pv) = find_pnext_mut::<vk::PhysicalDeviceProvokingVertexFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT,
            ) {
                pv.provoking_vertex_last = b(ef.provoking_vertex_last);
                pv.transform_feedback_preserves_provoking_vertex =
                    b(ef.transform_feedback_preserves_provoking_vertex);
            }
            if let Some(fsb) =
                find_pnext_mut::<vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
                )
            {
                fsb.fragment_shader_barycentric = b(ef.fragment_shader_barycentric);
            }
            if let Some(lr) =
                find_pnext_mut::<vk::PhysicalDeviceLineRasterizationFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT,
                )
            {
                lr.rectangular_lines = b(ef.rectangular_lines);
                lr.bresenham_lines = b(ef.bresenham_lines);
                lr.smooth_lines = b(ef.smooth_lines);
                lr.stippled_rectangular_lines = b(ef.stippled_rectangular_lines);
                lr.stippled_bresenham_lines = b(ef.stippled_bresenham_lines);
                lr.stippled_smooth_lines = b(ef.stippled_smooth_lines);
            }
            if let Some(tf) =
                find_pnext_mut::<vk::PhysicalDeviceTransformFeedbackFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
                )
            {
                tf.transform_feedback = b(ef.transform_feedback);
                tf.geometry_streams = b(ef.geometry_streams);
            }
            if let Some(dce) =
                find_pnext_mut::<vk::PhysicalDeviceDepthClipEnableFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT,
                )
            {
                dce.depth_clip_enable = b(ef.depth_clip_enable);
            }
            if let Some(cr) =
                find_pnext_mut::<vk::PhysicalDeviceConditionalRenderingFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
                )
            {
                cr.conditional_rendering = vk::FALSE;
                cr.inherited_conditional_rendering = vk::FALSE;
            }
            if let Some(r2) = find_pnext_mut::<vk::PhysicalDeviceRobustness2FeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
            ) {
                r2.robust_buffer_access2 = r2_flag;
                r2.robust_image_access2 = r2_flag;
                r2.null_descriptor = r2_flag;
            }
            if let Some(pid) = find_pnext_mut::<vk::PhysicalDevicePresentIdFeaturesKHR<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR,
            ) {
                pid.present_id = vk::TRUE;
            }
            if let Some(pw) = find_pnext_mut::<vk::PhysicalDevicePresentWaitFeaturesKHR<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR,
            ) {
                pw.present_wait = vk::TRUE;
            }
            if let Some(m5) = find_pnext_mut::<vk::PhysicalDeviceMaintenance5FeaturesKHR<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR,
            ) {
                m5.maintenance5 = b(ef.maintenance5);
            }
            let has_ext = |name: &str| {
                pd.snapshot
                    .supported_extensions
                    .iter()
                    .any(|e| e.name == name)
            };
            if let Some(vad_khr) =
                find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR,
                )
            {
                vad_khr.vertex_attribute_instance_rate_divisor =
                    b(ef.vertex_attribute_instance_rate_divisor);
                vad_khr.vertex_attribute_instance_rate_zero_divisor =
                    b(ef.vertex_attribute_instance_rate_zero_divisor);
            }
            if let Some(lr_khr) =
                find_pnext_mut::<vk::PhysicalDeviceLineRasterizationFeaturesKHR<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR,
                )
            {
                lr_khr.rectangular_lines = b(ef.rectangular_lines);
                lr_khr.bresenham_lines = b(ef.bresenham_lines);
                lr_khr.smooth_lines = b(ef.smooth_lines);
                lr_khr.stippled_rectangular_lines = b(ef.stippled_rectangular_lines);
                lr_khr.stippled_bresenham_lines = b(ef.stippled_bresenham_lines);
                lr_khr.stippled_smooth_lines = b(ef.stippled_smooth_lines);
            }
            if let Some(u8f) =
                find_pnext_mut::<vk::PhysicalDeviceIndexTypeUint8FeaturesKHR<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_KHR,
                )
            {
                u8f.index_type_uint8 = vk::Bool32::from(
                    has_ext("VK_KHR_index_type_uint8") || has_ext("VK_EXT_index_type_uint8"),
                );
            }
            if let Some(dcc) =
                find_pnext_mut::<vk::PhysicalDeviceDepthClipControlFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT,
                )
            {
                dcc.depth_clip_control = b(ef.depth_clip_control);
            }
            if let Some(dcz) =
                find_pnext_mut::<vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT,
                )
            {
                dcz.depth_clamp_zero_one = vk::Bool32::from(
                    has_ext("VK_KHR_depth_clamp_zero_one")
                        || has_ext("VK_EXT_depth_clamp_zero_one"),
                );
            }
            if let Some(nscm) =
                find_pnext_mut::<vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT,
                )
            {
                nscm.non_seamless_cube_map =
                    vk::Bool32::from(has_ext("VK_EXT_non_seamless_cube_map"));
            }
            if let Some(drua) =
                find_pnext_mut::<vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT,
                )
            {
                drua.dynamic_rendering_unused_attachments =
                    vk::Bool32::from(has_ext("VK_EXT_dynamic_rendering_unused_attachments"));
            }
            if let Some(afll) =
                find_pnext_mut::<vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT,
                )
            {
                afll.attachment_feedback_loop_layout = b(ef.attachment_feedback_loop_layout);
            }
            if let Some(i2d3d) =
                find_pnext_mut::<vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT,
                )
            {
                i2d3d.image2_d_view_of3_d = b(ef.image_2d_view_of_3d);
                i2d3d.sampler2_d_view_of3_d = b(ef.sampler_2d_view_of_3d);
            }
            if let Some(mlod) =
                find_pnext_mut::<vk::PhysicalDeviceImageViewMinLodFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT,
                )
            {
                mlod.min_lod = b(ef.image_view_min_lod);
            }
            if let Some(bcs) =
                find_pnext_mut::<vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT,
                )
            {
                bcs.border_color_swizzle = b(ef.border_color_swizzle);
                bcs.border_color_swizzle_from_image = b(ef.border_color_swizzle_from_image);
            }
            if let Some(m6) = find_pnext_mut::<vk::PhysicalDeviceMaintenance6FeaturesKHR<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR,
            ) {
                m6.maintenance6 = b(ef.maintenance6);
            }
            if let Some(drlr) =
                find_pnext_mut::<vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
                )
            {
                drlr.dynamic_rendering_local_read = b(ef.dynamic_rendering_local_read);
            }
            if let Some(ptlr) =
                find_pnext_mut::<vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT,
                )
            {
                ptlr.primitive_topology_list_restart = b(ef.primitive_topology_list_restart);
            }
            if let Some(f4444) = find_pnext_mut::<vk::PhysicalDevice4444FormatsFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT,
            ) {
                f4444.format_a4r4g4b4 = b(ef.format_a4r4g4b4);
                f4444.format_a4b4g4r4 = b(ef.format_a4b4g4r4);
            }
            if let Some(gpl) =
                find_pnext_mut::<vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
                )
            {
                gpl.graphics_pipeline_library = vk::FALSE;
            }
        }
    });
}

fn build_queue_family_props(snap: &PhysicalDeviceSnapshot) -> Vec<vk::QueueFamilyProperties> {
    if snap.queue_families.is_empty() {
        return vec![vk::QueueFamilyProperties {
            queue_flags: vk::QueueFlags::GRAPHICS
                | vk::QueueFlags::COMPUTE
                | vk::QueueFlags::TRANSFER,
            queue_count: 1,
            timestamp_valid_bits: 64,
            min_image_transfer_granularity: vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
        }];
    }
    snap.queue_families
        .iter()
        .map(|q| vk::QueueFamilyProperties {
            queue_flags: vk::QueueFlags::from_raw(q.queue_flags),
            queue_count: q.queue_count.max(1),
            timestamp_valid_bits: q.timestamp_valid_bits,
            min_image_transfer_granularity: vk::Extent3D {
                width: q.min_image_transfer_granularity[0].max(1),
                height: q.min_image_transfer_granularity[1].max(1),
                depth: q.min_image_transfer_granularity[2].max(1),
            },
        })
        .collect()
}

unsafe extern "system" fn vk_get_physical_device_queue_family_properties(
    physical_device: vk::PhysicalDevice,
    p_count: *mut u32,
    p_props: *mut vk::QueueFamilyProperties,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        let items = build_queue_family_props(&pd.snapshot);
        // SAFETY: Output pointers validated by `enumerate_slice`.
        let _ = unsafe { wsi::enumerate_slice(&items, p_count, p_props) };
    });
}

unsafe extern "system" fn vk_get_physical_device_queue_family_properties2(
    physical_device: vk::PhysicalDevice,
    p_count: *mut u32,
    p_props: *mut vk::QueueFamilyProperties2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_count.is_null() {
            return;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        let items = build_queue_family_props(&pd.snapshot);
        if p_props.is_null() {
            // SAFETY: `p_count` checked non-null above.
            unsafe {
                *p_count = items.len() as u32;
            }
            return;
        }
        // SAFETY: Caller supplies array of `*p_count` entries.
        let cap = unsafe { *p_count } as usize;
        let n = cap.min(items.len());
        for (i, item) in items.iter().take(n).enumerate() {
            unsafe {
                (*p_props.add(i)).queue_family_properties = *item;
            }
        }
        unsafe {
            *p_count = n as u32;
        }
    });
}

fn build_memory_properties(snap: &PhysicalDeviceSnapshot) -> vk::PhysicalDeviceMemoryProperties {
    let mut mp = vk::PhysicalDeviceMemoryProperties::default();
    let mt_n = snap.memory_types.len().min(mp.memory_types.len());
    mp.memory_type_count = mt_n as u32;
    for (i, mt) in snap.memory_types.iter().take(mt_n).enumerate() {
        mp.memory_types[i] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::from_raw(mt.property_flags),
            heap_index: mt.heap_index,
        };
    }
    let mh_n = snap.memory_heaps.len().min(mp.memory_heaps.len());
    mp.memory_heap_count = mh_n as u32;
    for (i, mh) in snap.memory_heaps.iter().take(mh_n).enumerate() {
        mp.memory_heaps[i] = vk::MemoryHeap {
            size: mh.size,
            flags: vk::MemoryHeapFlags::from_raw(mh.flags),
        };
    }
    mp
}

unsafe extern "system" fn vk_get_physical_device_memory_properties(
    physical_device: vk::PhysicalDevice,
    p_memory_properties: *mut vk::PhysicalDeviceMemoryProperties,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_memory_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        unsafe {
            *p_memory_properties = build_memory_properties(&pd.snapshot);
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_memory_properties2(
    physical_device: vk::PhysicalDevice,
    p_memory_properties: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_memory_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        let mp2 = unsafe { &mut *p_memory_properties };
        mp2.memory_properties = build_memory_properties(&pd.snapshot);

        // Spec 03 §1.2 (F13): Populate `VkPhysicalDeviceMemoryBudgetPropertiesEXT` from LIVE
        // `HostStatusBlock` CL1 VRAM telemetry (`vram_used_bytes` / `min(soft, hard)`).
        // SAFETY: Valid Vulkan `pNext` output chain.
        if let Some(budget) = unsafe {
            find_pnext_mut::<vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>(
                mp2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
            )
        } {
            let live = pd.transport.live_vram_budget();
            let heap_count = mp2.memory_properties.memory_heap_count as usize;
            for i in 0..heap_count {
                let heap = mp2.memory_properties.memory_heaps[i];
                let is_device_local = heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
                if is_device_local {
                    if let Some(b) = live {
                        let cap = match (b.soft_limit_bytes, b.hard_limit_bytes) {
                            (0, 0) => heap.size,
                            (s, 0) => s,
                            (0, h) => h,
                            (s, h) => s.min(h),
                        };
                        budget.heap_budget[i] = cap;
                        budget.heap_usage[i] = b.used_bytes;
                    } else {
                        budget.heap_budget[i] = heap.size;
                        budget.heap_usage[i] = 0;
                    }
                } else {
                    budget.heap_budget[i] = heap.size;
                    budget.heap_usage[i] = 0;
                }
            }
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_format_properties(
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    p_format_properties: *mut vk::FormatProperties,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_format_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        let fp = pd
            .format_map
            .get(&format.as_raw())
            .copied()
            .unwrap_or_default();
        unsafe {
            *p_format_properties = fp;
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_format_properties2(
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    p_format_properties: *mut vk::FormatProperties2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_format_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        let fp = pd
            .format_map
            .get(&format.as_raw())
            .copied()
            .unwrap_or_default();
        unsafe {
            let out = &mut *p_format_properties;
            out.format_properties = fp;
            if let Some(fp3) = find_pnext_mut::<vk::FormatProperties3<'_>>(
                out.p_next,
                vk::StructureType::FORMAT_PROPERTIES_3,
            ) {
                fp3.linear_tiling_features =
                    vk::FormatFeatureFlags2::from_raw(fp.linear_tiling_features.as_raw() as u64);
                fp3.optimal_tiling_features =
                    vk::FormatFeatureFlags2::from_raw(fp.optimal_tiling_features.as_raw() as u64);
                fp3.buffer_features =
                    vk::FormatFeatureFlags2::from_raw(fp.buffer_features.as_raw() as u64);
            }
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_image_format_properties(
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    image_type: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    _flags: vk::ImageCreateFlags,
    p_props: *mut vk::ImageFormatProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_FORMAT_NOT_SUPPORTED, || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_props.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        if !pd.format_map.is_empty() {
            let Some(fp) = pd.format_map.get(&format.as_raw()) else {
                return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
            };
            let feats = match tiling {
                vk::ImageTiling::LINEAR => fp.linear_tiling_features,
                vk::ImageTiling::OPTIMAL => fp.optimal_tiling_features,
                _ => return vk::Result::ERROR_FORMAT_NOT_SUPPORTED,
            };
            if feats.is_empty() {
                return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
            }
            let mut required = vk::FormatFeatureFlags::empty();
            if usage.contains(vk::ImageUsageFlags::SAMPLED) {
                required |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
            }
            if usage.contains(vk::ImageUsageFlags::STORAGE) {
                required |= vk::FormatFeatureFlags::STORAGE_IMAGE;
            }
            if usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
                required |= vk::FormatFeatureFlags::COLOR_ATTACHMENT;
            }
            if usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT) {
                required |= vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
            }
            if usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
                required |= vk::FormatFeatureFlags::TRANSFER_SRC;
            }
            if usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
                required |= vk::FormatFeatureFlags::TRANSFER_DST;
            }
            if !feats.contains(required) {
                return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        let max_extent = match image_type {
            vk::ImageType::TYPE_1D => vk::Extent3D {
                width: 16384,
                height: 1,
                depth: 1,
            },
            vk::ImageType::TYPE_3D => vk::Extent3D {
                width: 2048,
                height: 2048,
                depth: 2048,
            },
            _ => vk::Extent3D {
                width: 16384,
                height: 16384,
                depth: 1,
            },
        };
        let is_compressed = matches!(
            format.as_raw(),
            131..=184 | 1000066000..=1000066013
        );
        let sample_counts = if tiling == vk::ImageTiling::LINEAR
            || image_type != vk::ImageType::TYPE_2D
            || is_compressed
        {
            vk::SampleCountFlags::TYPE_1
        } else {
            let base = vk::SampleCountFlags::TYPE_1
                | vk::SampleCountFlags::TYPE_2
                | vk::SampleCountFlags::TYPE_4
                | vk::SampleCountFlags::TYPE_8;
            let limits = fill_physical_device_properties(&pd.snapshot).limits;
            let host_samples = if usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                && !limits.framebuffer_depth_sample_counts.is_empty()
            {
                limits.framebuffer_depth_sample_counts
            } else {
                limits.framebuffer_color_sample_counts
            };
            if host_samples.is_empty() {
                base
            } else {
                (base & host_samples) | vk::SampleCountFlags::TYPE_1
            }
        };
        let max_array_layers = if image_type == vk::ImageType::TYPE_3D {
            1
        } else {
            2048
        };
        // SAFETY: `p_props` checked non-null above.
        unsafe {
            *p_props = vk::ImageFormatProperties {
                max_extent,
                max_mip_levels: 15,
                max_array_layers,
                sample_counts,
                max_resource_size: u32::MAX as u64,
            };
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_get_physical_device_image_format_properties2(
    physical_device: vk::PhysicalDevice,
    p_info: *const vk::PhysicalDeviceImageFormatInfo2<'_>,
    p_props: *mut vk::ImageFormatProperties2<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_FORMAT_NOT_SUPPORTED, || {
        if p_info.is_null() || p_props.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        let out = unsafe { &mut (*p_props).image_format_properties };
        unsafe {
            vk_get_physical_device_image_format_properties(
                physical_device,
                info.format,
                info.ty,
                info.tiling,
                info.usage,
                info.flags,
                out,
            )
        }
    })
}

unsafe extern "system" fn vk_get_physical_device_sparse_image_format_properties(
    _physical_device: vk::PhysicalDevice,
    _format: vk::Format,
    _ty: vk::ImageType,
    _samples: vk::SampleCountFlags,
    _usage: vk::ImageUsageFlags,
    _tiling: vk::ImageTiling,
    p_count: *mut u32,
    _p_props: *mut vk::SparseImageFormatProperties,
) {
    ffi_guard((), || {
        if !p_count.is_null() {
            // SAFETY: `p_count` checked non-null above.
            unsafe {
                *p_count = 0;
            }
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_sparse_image_format_properties2(
    _physical_device: vk::PhysicalDevice,
    _p_info: *const vk::PhysicalDeviceSparseImageFormatInfo2<'_>,
    p_count: *mut u32,
    _p_props: *mut vk::SparseImageFormatProperties2<'_>,
) {
    ffi_guard((), || {
        if !p_count.is_null() {
            // SAFETY: `p_count` checked non-null above.
            unsafe {
                *p_count = 0;
            }
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_external_buffer_properties(
    _physical_device: vk::PhysicalDevice,
    _p_external_buffer_info: *const vk::PhysicalDeviceExternalBufferInfo<'_>,
    p_external_buffer_properties: *mut vk::ExternalBufferProperties<'_>,
) {
    ffi_guard((), || {
        if !p_external_buffer_properties.is_null() {
            // SAFETY: `p_external_buffer_properties` checked non-null above.
            unsafe {
                (*p_external_buffer_properties).external_memory_properties =
                    vk::ExternalMemoryProperties::default();
            }
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_external_semaphore_properties(
    _physical_device: vk::PhysicalDevice,
    _p_external_semaphore_info: *const vk::PhysicalDeviceExternalSemaphoreInfo<'_>,
    p_external_semaphore_properties: *mut vk::ExternalSemaphoreProperties<'_>,
) {
    ffi_guard((), || {
        if !p_external_semaphore_properties.is_null() {
            // SAFETY: `p_external_semaphore_properties` checked non-null above.
            unsafe {
                let p = &mut *p_external_semaphore_properties;
                p.export_from_imported_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
                p.compatible_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
                p.external_semaphore_features = vk::ExternalSemaphoreFeatureFlags::empty();
            }
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_external_fence_properties(
    _physical_device: vk::PhysicalDevice,
    _p_external_fence_info: *const vk::PhysicalDeviceExternalFenceInfo<'_>,
    p_external_fence_properties: *mut vk::ExternalFenceProperties<'_>,
) {
    ffi_guard((), || {
        if !p_external_fence_properties.is_null() {
            // SAFETY: `p_external_fence_properties` checked non-null above.
            unsafe {
                let p = &mut *p_external_fence_properties;
                p.export_from_imported_handle_types = vk::ExternalFenceHandleTypeFlags::empty();
                p.compatible_handle_types = vk::ExternalFenceHandleTypeFlags::empty();
                p.external_fence_features = vk::ExternalFenceFeatureFlags::empty();
            }
        }
    });
}

unsafe extern "system" fn vk_get_physical_device_tool_properties(
    _physical_device: vk::PhysicalDevice,
    p_tool_count: *mut u32,
    _p_tool_properties: *mut vk::PhysicalDeviceToolProperties<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_tool_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_tool_count` checked non-null above.
        unsafe {
            *p_tool_count = 0;
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_enumerate_device_layer_properties(
    _physical_device: vk::PhysicalDevice,
    p_property_count: *mut u32,
    _p_properties: *mut vk::LayerProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_property_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_property_count` checked non-null above.
        unsafe {
            *p_property_count = 0;
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_enumerate_device_extension_properties(
    physical_device: vk::PhysicalDevice,
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if !p_layer_name.is_null() {
            return vk::Result::ERROR_LAYER_NOT_PRESENT;
        }
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        let mut exts = Vec::with_capacity(
            pd.snapshot.supported_extensions.len() + wsi::DEVICE_EXTENSIONS.len(),
        );
        let mut seen = std::collections::HashSet::new();
        for ext in &pd.snapshot.supported_extensions {
            if seen.insert(ext.name.clone()) {
                let mut ep = vk::ExtensionProperties::default();
                write_vk_cstr(&mut ep.extension_name, &ext.name);
                ep.spec_version = ext.spec_version;
                exts.push(ep);
            }
        }
        for &(name, spec_ver) in wsi::DEVICE_EXTENSIONS {
            if seen.insert(name.to_owned()) {
                let mut ep = vk::ExtensionProperties::default();
                write_vk_cstr(&mut ep.extension_name, name);
                ep.spec_version = spec_ver;
                exts.push(ep);
            }
        }
        // `VK_KHR_descriptor_update_template` is required by Mesa 25.2.x Zink (all 4
        // entrypoints are implemented client-side in `vk13.rs`).
        if pd.snapshot.api_version >= vk::API_VERSION_1_1
            && seen.insert("VK_KHR_descriptor_update_template".to_owned())
        {
            let mut ep = vk::ExtensionProperties::default();
            write_vk_cstr(&mut ep.extension_name, "VK_KHR_descriptor_update_template");
            ep.spec_version = 1;
            exts.push(ep);
        }
        // `VK_KHR_maintenance5` is required by Mesa 26.3+ Zink; advertise it if the host
        // supports Vulkan 1.3+ (the ICD emulates inline `VkShaderModuleCreateInfo`,
        // `vkCmdBindIndexBuffer2KHR`, `vkGetRenderingAreaGranularityKHR`, and
        // `vkGetDeviceImageSubresourceLayoutKHR`).
        if pd.snapshot.api_version >= vk::API_VERSION_1_3
            && seen.insert("VK_KHR_maintenance5".to_owned())
        {
            let mut ep = vk::ExtensionProperties::default();
            write_vk_cstr(&mut ep.extension_name, "VK_KHR_maintenance5");
            ep.spec_version = 1;
            exts.push(ep);
        }
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { wsi::enumerate_slice(&exts, p_property_count, p_properties) }
    })
}

// ---------------------------------------------------------------------------
// Logical Device & Queue Entrypoints
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_device(
    physical_device: vk::PhysicalDevice,
    p_create_info: *const vk::DeviceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_device: *mut vk::Device,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_create_info.is_null() || p_device.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: All pointers verified non-null above.
        let pd = unsafe { &*raw };
        let ci = unsafe { &*p_create_info };

        let mut enabled_extensions = Vec::new();
        if ci.enabled_extension_count > 0 && !ci.pp_enabled_extension_names.is_null() {
            // SAFETY: Caller supplies `enabled_extension_count` valid C strings.
            let slice_ptrs = unsafe {
                slice::from_raw_parts(
                    ci.pp_enabled_extension_names,
                    ci.enabled_extension_count as usize,
                )
            };
            for &p in slice_ptrs {
                enabled_extensions.push(unsafe { cstr_to_string(p, "") });
            }
        }

        let mut queue_families = Vec::new();
        if ci.queue_create_info_count > 0 && !ci.p_queue_create_infos.is_null() {
            // SAFETY: Caller supplies `queue_create_info_count` queue create infos.
            let qcis = unsafe {
                slice::from_raw_parts(ci.p_queue_create_infos, ci.queue_create_info_count as usize)
            };
            for qci in qcis {
                queue_families.push((qci.queue_family_index, qci.queue_count));
            }
        }

        let request_bda = enabled_extensions
            .iter()
            .any(|e| e == "VK_KHR_buffer_device_address")
            || unsafe {
                find_pnext_const::<vk::PhysicalDeviceVulkan12Features<'_>>(
                    ci.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                )
                .is_some_and(|f| f.buffer_device_address != vk::FALSE)
                    || find_pnext_const::<vk::PhysicalDeviceBufferDeviceAddressFeatures<'_>>(
                        ci.p_next,
                        vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
                    )
                    .is_some_and(|f| f.buffer_device_address != vk::FALSE)
            };
        let Some(device_slot) = try_alloc_device_slot() else {
            return vk::Result::ERROR_TOO_MANY_OBJECTS;
        };
        let device_handle = HeliosHandle::pack(HandleType::Device, device_slot, 1, 0);
        // Pack `(instance_context_id << 8) | device_slot` so every `(VkInstance, VkDevice)` across
        // all concurrent guest processes gets a globally unique host device key in `VmSession`.
        let device_context_id = if pd.context_id != 0 {
            (pd.context_id << 8) | (device_slot as u64)
        } else {
            device_slot as u64
        };

        let req = CreateDeviceReq {
            device_handle,
            physical_device_index: pd.physical_device_index,
            enabled_extensions,
            queue_families,
            request_bda,
        };
        let mut w = BinWriter::with_capacity(256);
        if req.encode(&mut w).is_err() {
            free_device_slot(device_slot);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((_, resp_bytes)) = pd.transport.call_sync_on_queue(
            0,
            OP_VK_CREATE_DEVICE,
            0,
            device_context_id,
            w.as_slice(),
        ) else {
            free_device_slot(device_slot);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = CreateDeviceResp::decode(&mut r) else {
            free_device_slot(device_slot);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let vk_res = vk::Result::from_raw(resp.vk_result);
        if vk_res != vk::Result::SUCCESS {
            free_device_slot(device_slot);
            return vk_res;
        }

        // If `helios-guest-agent` leased a disjoint super-slab sub-range, preserve the FULL SHM
        // heap base and set `slab_id_base = slab_start` so guest pointers and host `super_slab_id`
        // match 1:1. When the broker supports on-demand 8/16/32 MiB sub-slab chunks (`slab_start
        // == u32::MAX, slab_count == 0`), keep `COHERENT_SHM` enabled with 0 upfront chunks so
        // idle/probe processes consume 0 B and active workloads grow dynamically on demand.
        let (heap_raw_effective, eff_coherent, eff_slab_base, eff_slab_count) =
            if pd.transport.supports_ondemand_chunks() {
                match pd.transport.coherent_heap_raw() {
                    Some((base, len)) if resp.coherent_shm_active && resp.super_slab_size > 0 => {
                        (Some((base, len)), true, 0u16, 0u32)
                    }
                    _ => (None, false, 0u16, 0u32),
                }
            } else {
                match (pd.transport.coherent_heap_raw(), pd.transport.leased_slab_range()) {
                    (_, Some((_, 0))) => (None, false, 0u16, 0u32),
                    (Some((base, len)), Some((slab_start, leased_cnt)))
                        if resp.super_slab_size > 0 =>
                    {
                        let end_off = (slab_start as u64)
                            .saturating_add(leased_cnt as u64)
                            .saturating_mul(resp.super_slab_size);
                        if end_off <= len as u64 {
                            (
                                Some((base, len)),
                                resp.coherent_shm_active,
                                slab_start as u16,
                                leased_cnt,
                            )
                        } else {
                            (None, false, 0u16, 0u32)
                        }
                    }
                    (heap, None) => (heap, resp.coherent_shm_active, 0u16, resp.super_slab_count),
                    _ => (None, false, 0u16, 0u32),
                }
            };

        let shared_pool = if eff_coherent {
            pd.transport.get_or_init_shm_pool(
                resp.super_slab_size,
                eff_slab_base,
                eff_slab_count,
                resp.buffer_req_table.max_coherent_buffer_alignment,
                resp.buffer_req_table.min_memory_map_alignment,
            )
        } else {
            None
        };
        let mem_mgr = GuestMemoryManager::new_with_shared_pool(
            heap_raw_effective,
            pd.snapshot.coherent_shm_memory_type_index,
            shared_pool,
        );

        // Share the process's partitioned `HostStatusBlock::sync_slots` pool across sibling
        // `VkDevice`s in the same process so fences/semaphores never collide on sync slots.
        let handle_table =
            DeviceHandleTable::new_with_shared_sync_slots(device_slot, pd.transport.shared_sync_slots());

        let inner = Arc::new(IcdDeviceInner {
            transport: pd.transport.clone(),
            context_id: device_context_id,
            device_handle,
            snapshot: pd.snapshot.clone(),
            buffer_req_table: resp.buffer_req_table,
            bda_active: resp.bda_active,
            handles: Mutex::new(handle_table),
            memory: Mutex::new(mem_mgr),
            shadow_readback_lock: Mutex::new(()),
            private_data: Mutex::new(HashMap::new()),
            started_at: Instant::now(),
        });

        let dev = Box::new(IcdDevice {
            loader_magic: ICD_LOADER_MAGIC,
            inner,
            queues: Mutex::new(HashMap::new()),
        });
        // SAFETY: `p_device` checked non-null above.
        unsafe {
            *p_device = vk::Device::from_raw(Box::into_raw(dev) as usize as u64);
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_device(
    device: vk::Device,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let raw = device.as_raw() as usize as *mut IcdDevice;
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` was allocated via `Box::into_raw` in `vk_create_device`.
        let dev = unsafe { Box::from_raw(raw) };
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq {
            handle: dev.inner.device_handle,
        }
        .encode(&mut w);
        let _ = dev.inner.transport.call_sync_on_queue(
            0,
            OP_VK_DESTROY_DEVICE,
            0,
            dev.inner.context_id,
            w.as_slice(),
        );
        free_device_slot(dev.inner.device_handle.device_slot());
        drop(dev);
    });
}

unsafe extern "system" fn vk_get_device_queue(
    device: vk::Device,
    queue_family_index: u32,
    queue_index: u32,
    p_queue: *mut vk::Queue,
) {
    ffi_guard((), || {
        let raw = device.as_raw() as usize as *const IcdDevice;
        if raw.is_null() || p_queue.is_null() {
            return;
        }
        // SAFETY: `raw` is a valid `IcdDevice`.
        let dev = unsafe { &*raw };
        let mut queues = dev.queues.lock();
        let entry = queues.entry((queue_family_index, queue_index)).or_insert_with(|| {
            Box::new(IcdQueue {
                loader_magic: ICD_LOADER_MAGIC,
                dev: dev.inner.clone(),
                queue_family_index,
                queue_index,
            })
        });
        let q_ptr = (&**entry as *const IcdQueue) as usize as u64;
        // SAFETY: `p_queue` checked non-null above.
        unsafe {
            *p_queue = vk::Queue::from_raw(q_ptr);
        }
    });
}

unsafe extern "system" fn vk_get_device_queue2(
    device: vk::Device,
    p_queue_info: *const vk::DeviceQueueInfo2<'_>,
    p_queue: *mut vk::Queue,
) {
    ffi_guard((), || {
        if p_queue_info.is_null() {
            return;
        }
        // SAFETY: `p_queue_info` checked non-null above.
        let qi = unsafe { &*p_queue_info };
        unsafe { vk_get_device_queue(device, qi.queue_family_index, qi.queue_index, p_queue) };
    });
}

// ---------------------------------------------------------------------------
// Memory Management (`COHERENT_SHM` zero-copy + shadow fallback)
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_allocate_memory(
    device: vk::Device,
    p_allocate_info: *const vk::MemoryAllocateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_memory: *mut vk::DeviceMemory,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_allocate_info.is_null() || p_memory.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_allocate_info` checked non-null above.
        let ai = unsafe { &*p_allocate_info };
        let mem_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::DeviceMemory, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        // Parse `pNext` flags & dedicated allocation info BEFORE `COHERENT_SHM` routing so
        // dedicated allocations or unsupported BDA requests never get silently sub-allocated
        // into a `COHERENT_SHM` super-slab.
        let mut allocate_flags = 0u32;
        let mut dedicated_image = HeliosHandle::NULL;
        let mut dedicated_buffer = HeliosHandle::NULL;
        // SAFETY: Valid Vulkan `pNext` chain.
        unsafe {
            if let Some(fi) = find_pnext_const::<vk::MemoryAllocateFlagsInfo<'_>>(
                ai.p_next,
                vk::StructureType::MEMORY_ALLOCATE_FLAGS_INFO,
            ) {
                allocate_flags = fi.flags.as_raw();
            }
            if let Some(di) = find_pnext_const::<vk::MemoryDedicatedAllocateInfo<'_>>(
                ai.p_next,
                vk::StructureType::MEMORY_DEDICATED_ALLOCATE_INFO,
            ) {
                dedicated_image = HeliosHandle(di.image.as_raw());
                dedicated_buffer = HeliosHandle(di.buffer.as_raw());
            }
        }
        let is_dedicated = !dedicated_image.is_null() || !dedicated_buffer.is_null();
        let wants_bda = (allocate_flags & vk::MemoryAllocateFlags::DEVICE_ADDRESS.as_raw()) != 0;
        let shm_supports_bda = dev.bda_active && {
            let coh_bit = 1u32.checked_shl(dev.snapshot.coherent_shm_memory_type_index).unwrap_or(0);
            dev.buffer_req_table
                .lookup_local(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(), 256)
                .map(|(_, _, bits)| (bits & coh_bit) != 0)
                .unwrap_or(false)
        };
        let allow_shm_fastpath = !is_dedicated && (!wants_bda || shm_supports_bda);

        let host_visible = dev
            .snapshot
            .memory_types
            .get(ai.memory_type_index as usize)
            .map(|m| {
                vk::MemoryPropertyFlags::from_raw(m.property_flags)
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
            .unwrap_or(false);

        // Fast path: `COHERENT_SHM` sub-allocation inside pre-imported super-slabs (0 host allocs!).
        // Route ANY `HOST_VISIBLE` memory type on the `COHERENT_SHM` heap (e.g. both Type 1
        // uncached and Type 2 cached) into `COHERENT_SHM` so DXVK/VKD3D/Zink staging buffers
        // hit zero-copy BAR2 memory (H8 fix).
        let shm_suballoc = if allow_shm_fastpath {
            let mut mem = dev.memory.lock();
            let coherent_heap_idx = dev
                .snapshot
                .memory_types
                .get(mem.coherent_memory_type_index() as usize)
                .map(|m| m.heap_index);
            let req_heap_idx = dev
                .snapshot
                .memory_types
                .get(ai.memory_type_index as usize)
                .map(|m| m.heap_index);
            let eligible_for_shm = ai.memory_type_index == mem.coherent_memory_type_index()
                || (host_visible
                    && coherent_heap_idx.is_some()
                    && req_heap_idx == coherent_heap_idx);
            if mem.is_coherent_shm_active() && eligible_for_shm {
                let res = mem.try_alloc_shm(mem_h, ai.allocation_size, |q| {
                    dev.transport.consumed_cmd_seq(q)
                });
                if res.is_none() && helios_profile_enabled() && host_visible {
                    eprintln!(
                        "[HELIOS_PROFILE] alloc SHM MISS size={} MiB type={} dedicated={} wants_bda={} shm_bda={}",
                        ai.allocation_size / (1024 * 1024),
                        ai.memory_type_index,
                        is_dedicated,
                        wants_bda,
                        shm_supports_bda
                    );
                }
                res
            } else {
                if helios_profile_enabled() && host_visible {
                    eprintln!(
                        "[HELIOS_PROFILE] alloc SHM INELIGIBLE size={} KiB type={} coh_type={} shm_active={} dedicated={} wants_bda={} shm_bda={}",
                        ai.allocation_size / 1024,
                        ai.memory_type_index,
                        mem.coherent_memory_type_index(),
                        mem.is_coherent_shm_active(),
                        is_dedicated,
                        wants_bda,
                        shm_supports_bda
                    );
                }
                None
            }
        } else {
            if helios_profile_enabled() && host_visible {
                eprintln!(
                    "[HELIOS_PROFILE] alloc SHM BLOCKED size={} KiB type={} dedicated={} wants_bda={} shm_bda={} bda_active={}",
                    ai.allocation_size / 1024,
                    ai.memory_type_index,
                    is_dedicated,
                    wants_bda,
                    shm_supports_bda,
                    dev.bda_active
                );
            }
            None
        };

        if let Some((super_slab_id, slab_offset)) = shm_suballoc {
            let mut w = BinWriter::with_capacity(48);
            RegisterShmMemoryReq {
                memory_handle: mem_h,
                super_slab_id,
                slab_offset,
                size: ai.allocation_size,
            }
            .encode(&mut w);
            match dev
                .transport
                .send_async(OP_VK_REGISTER_SHM_MEMORY, 0, dev.context_id, w.as_slice())
            {
                Ok((q, seq)) => {
                    dev.handles.lock().stamp_origin(mem_h, q, seq);
                    // SAFETY: `p_memory` checked non-null above.
                    unsafe {
                        *p_memory = vk::DeviceMemory::from_raw(mem_h.raw());
                    }
                    return vk::Result::SUCCESS;
                }
                Err(_) => {
                    dev.memory.lock().free_memory(mem_h, 0, 0);
                    dev.handles
                        .lock()
                        .free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
                    return vk::Result::ERROR_DEVICE_LOST;
                }
            }
        }

        // Host VRAM / shadow-buffered allocation: ensure causal order for any dedicated resource.
        let q = dev.transport.select_thread_queue();
        if is_dedicated {
            vk13::ensure_deps_on_queue(&dev, q, &[dedicated_image, dedicated_buffer]);
        }

        let mut w = BinWriter::with_capacity(64);
        AllocateMemoryReq {
            memory_handle: mem_h,
            allocation_size: ai.allocation_size,
            memory_type_index: ai.memory_type_index,
            allocate_flags,
            dedicated_image,
            dedicated_buffer,
        }
        .encode(&mut w);

        let needs_sync = ai.allocation_size > 64 * 1024 * 1024
            || dev
                .transport
                .live_vram_budget()
                .map(|b| b.pressure_level != 0)
                .unwrap_or(false);

        if needs_sync {
            let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
                q,
                OP_VK_ALLOCATE_MEMORY,
                0,
                dev.context_id,
                w.as_slice(),
            ) else {
                dev.handles
                    .lock()
                    .free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
                return vk::Result::ERROR_DEVICE_LOST;
            };
            let mut r = BinReader::new(&resp_bytes);
            if let Ok(vr) = VkResultResp::decode(&mut r) {
                let res = vk::Result::from_raw(vr.vk_result);
                if res != vk::Result::SUCCESS {
                    dev.handles
                        .lock()
                        .free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
                    return res;
                }
            }
            dev.memory
                .lock()
                .register_host_alloc(mem_h, ai.allocation_size, ai.memory_type_index, host_visible);
        } else {
            let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
                q,
                OP_VK_ALLOCATE_MEMORY,
                0,
                dev.context_id,
                w.as_slice(),
            ) else {
                dev.handles
                    .lock()
                    .free_quarantined(HandleType::DeviceMemory, mem_h, 0, 0);
                return vk::Result::ERROR_DEVICE_LOST;
            };
            dev.handles.lock().stamp_origin(mem_h, q_used, seq);
            dev.memory
                .lock()
                .register_host_alloc(mem_h, ai.allocation_size, ai.memory_type_index, host_visible);
        }

        // SAFETY: `p_memory` checked non-null above.
        unsafe {
            *p_memory = vk::DeviceMemory::from_raw(mem_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_free_memory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if memory == vk::DeviceMemory::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let mem_h = HeliosHandle(memory.as_raw());
        let _rb_guard = dev.shadow_readback_lock.lock();
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: mem_h }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_FREE_MEMORY, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        dev.memory.lock().free_memory(mem_h, q_used, seq);
        dev.handles
            .lock()
            .free_quarantined(HandleType::DeviceMemory, mem_h, q_used, seq);
    });
}

pub(crate) fn helios_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("HELIOS_PROFILE").ok().as_deref() == Some("1"))
}

pub(crate) fn write_memory_range_chunked(
    dev: &Arc<IcdDeviceInner>,
    q: u16,
    mem_h: HeliosHandle,
    offset: u64,
    data: &[u8],
) {
    if data.is_empty() {
        return;
    }
    vk13::ensure_deps_on_queue(dev, q, &[mem_h]);
    let max_chunk = dev.transport.max_transfer_chunk_bytes();
    let mut pos = 0usize;
    let mut last_seq = None;
    while pos < data.len() {
        let end = (pos + max_chunk).min(data.len());
        let chunk = &data[pos..end];
        let mut w = BinWriter::with_capacity(32 + chunk.len());
        let req = WriteMemoryRangeReq {
            memory_handle: mem_h,
            offset: offset + pos as u64,
            data: chunk.to_vec(),
        };
        if req.encode(&mut w).is_ok() {
            if let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
                q,
                OP_VK_WRITE_MEMORY_RANGE,
                0,
                dev.context_id,
                w.as_slice(),
            ) {
                last_seq = Some((q_used, seq));
            }
        }
        pos = end;
    }
    if let Some((q_used, seq)) = last_seq {
        dev.handles.lock().stamp_origin(mem_h, q_used, seq);
    }
}

pub(crate) fn read_memory_range_chunked(
    dev: &Arc<IcdDeviceInner>,
    q: u16,
    mem_h: HeliosHandle,
    offset: u64,
    size: u64,
    preserve_cpu_dirty: bool,
) {
    if size == 0 {
        return;
    }
    vk13::ensure_deps_on_queue(dev, q, &[mem_h]);
    let max_chunk: u64 = dev.transport.max_transfer_chunk_bytes() as u64;
    let mut done = 0u64;
    while done < size {
        let cur_sz = (size - done).min(max_chunk);
        let cur_off = offset + done;
        let mut w = BinWriter::with_capacity(32);
        ReadMemoryRangeReq {
            memory_handle: mem_h,
            offset: cur_off,
            size: cur_sz,
        }
        .encode(&mut w);
        match dev.transport.call_sync_on_queue(
            q,
            OP_VK_READ_MEMORY_RANGE,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, resp_bytes)) => {
                let mut br = BinReader::new(&resp_bytes);
                match ReadMemoryRangeResp::decode(&mut br) {
                    Ok(resp) if vk::Result::from_raw(resp.vk_result) == vk::Result::SUCCESS => {
                        let mut mem = dev.memory.lock();
                        if preserve_cpu_dirty {
                            mem.write_shadow_range_preserving_cpu_dirty(mem_h, cur_off, &resp.data);
                        } else {
                            mem.write_shadow_range(mem_h, cur_off, &resp.data);
                        }
                    }
                    _ => break,
                }
            }
            Err(_) => break,
        }
        done += cur_sz;
    }
}

/// Pulls fresh host GPU-written bytes into any persistently mapped `HostShadow` buffers that were
/// explicitly targeted by a submitted GPU transfer or compute dispatch.
/// Zero-cost no-op for `COHERENT_SHM` and CPU-only uniform/vertex upload buffers.
pub(crate) fn sync_mapped_shadows_from_host(dev: &Arc<IcdDeviceInner>, q: u16) {
    let t0 = if helios_profile_enabled() { Some(Instant::now()) } else { None };
    let _rb_guard = dev.shadow_readback_lock.lock();
    let ranges = dev.memory.lock().take_pending_gpu_readback_shadows();
    let total_bytes: u64 = ranges.iter().map(|(_, _, sz)| *sz).sum();
    for (mem_h, off, sz) in ranges {
        read_memory_range_chunked(dev, q, mem_h, off, sz, true);
    }
    if let Some(start) = t0 {
        if total_bytes > 0 {
            eprintln!(
                "[HELIOS_PROFILE] shadow_readback bytes={} KiB dt={:.1}ms",
                total_bytes / 1024,
                start.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
}

fn mark_submitted_gpu_writes(
    dev: &Arc<IcdDeviceInner>,
    gpu_write_ranges: &[(HeliosHandle, u64, u64)],
    has_compute_dispatch: bool,
) {
    if gpu_write_ranges.is_empty() && !has_compute_dispatch {
        return;
    }
    let mem_ranges: Vec<(HeliosHandle, u64, u64)> = if gpu_write_ranges.is_empty() {
        Vec::new()
    } else {
        let h = dev.handles.lock();
        gpu_write_ranges
            .iter()
            .filter_map(|&(bh, rel_off, rel_sz)| {
                let m = h.buffers.get(&bh.raw())?;
                if m.bound_memory.is_null() || m.size == 0 || rel_off >= m.size {
                    return None;
                }
                let avail = m.size.saturating_sub(rel_off);
                let eff_sz = if rel_sz == u64::MAX { avail } else { rel_sz.min(avail) };
                if eff_sz == 0 {
                    return None;
                }
                Some((m.bound_memory, m.bound_offset.saturating_add(rel_off), eff_sz))
            })
            .collect()
    };
    let mut mem = dev.memory.lock();
    for (mh, off, sz) in mem_ranges {
        mem.mark_pending_gpu_readback_range(mh, off, sz);
    }
    if has_compute_dispatch {
        mem.mark_storage_shadows_pending_readback();
    }
}

unsafe extern "system" fn vk_map_memory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    _flags: vk::MemoryMapFlags,
    pp_data: *mut *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_MEMORY_MAP_FAILED, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if pp_data.is_null() {
            return vk::Result::ERROR_MEMORY_MAP_FAILED;
        }
        let mem_h = HeliosHandle(memory.as_raw());
        let _rb_guard = dev.shadow_readback_lock.lock();
        let res = {
            let mut mem = dev.memory.lock();
            let mapped = mem.map_memory(mem_h, offset, size);
            let pull_ranges = if let Ok((_, false)) = mapped {
                mem.take_shadow_readback_on_map(mem_h)
            } else {
                Vec::new()
            };
            (mapped, pull_ranges)
        };
        match res.0 {
            Ok((ptr, _is_shm)) => {
                if !res.1.is_empty() {
                    let q = dev.transport.select_thread_queue();
                    for (off, sz) in res.1 {
                        read_memory_range_chunked(&dev, q, mem_h, off, sz, true);
                    }
                }
                // SAFETY: `pp_data` checked non-null above.
                unsafe {
                    *pp_data = ptr.cast::<c_void>();
                }
                vk::Result::SUCCESS
            }
            Err(code) => vk::Result::from_raw(code),
        }
    })
}

unsafe extern "system" fn vk_map_memory2(
    device: vk::Device,
    p_memory_map_info: *const vk::MemoryMapInfoKHR<'_>,
    pp_data: *mut *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_MEMORY_MAP_FAILED, || {
        if p_memory_map_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_memory_map_info` checked non-null above.
        let info = unsafe { &*p_memory_map_info };
        // SAFETY: Delegates to `vk_map_memory`.
        unsafe { vk_map_memory(device, info.memory, info.offset, info.size, info.flags, pp_data) }
    })
}

unsafe extern "system" fn vk_unmap_memory2(
    device: vk::Device,
    p_memory_unmap_info: *const vk::MemoryUnmapInfoKHR<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::SUCCESS, || {
        if p_memory_unmap_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_memory_unmap_info` checked non-null above.
        let info = unsafe { &*p_memory_unmap_info };
        // SAFETY: Delegates to `vk_unmap_memory`.
        unsafe {
            vk_unmap_memory(device, info.memory);
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_unmap_memory(device: vk::Device, memory: vk::DeviceMemory) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let mem_h = HeliosHandle(memory.as_raw());
        let _rb_guard = dev.shadow_readback_lock.lock();
        let flushes = dev.memory.lock().unmap_memory(mem_h);
        if !flushes.is_empty() {
            let q = dev.transport.select_thread_queue();
            for (offset, data) in flushes {
                write_memory_range_chunked(&dev, q, mem_h, offset, &data);
            }
        }
    });
}

unsafe extern "system" fn vk_flush_mapped_memory_ranges(
    device: vk::Device,
    range_count: u32,
    p_ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if range_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_ranges.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `range_count` ranges.
        let ranges = unsafe { slice::from_raw_parts(p_ranges, range_count as usize) };
        let _rb_guard = dev.shadow_readback_lock.lock();
        let q = dev.transport.select_thread_queue();
        for r in ranges {
            let mem_h = HeliosHandle(r.memory.as_raw());
            // Returns `None` for `COHERENT_SHM` (0 wire traffic!).
            if let Some((off, data)) = dev.memory.lock().read_shadow_range(mem_h, r.offset, r.size)
            {
                write_memory_range_chunked(&dev, q, mem_h, off, &data);
            }
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_invalidate_mapped_memory_ranges(
    device: vk::Device,
    range_count: u32,
    p_ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if range_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_ranges.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `range_count` ranges.
        let ranges = unsafe { slice::from_raw_parts(p_ranges, range_count as usize) };
        let _rb_guard = dev.shadow_readback_lock.lock();
        let q = dev.transport.select_thread_queue();
        for r in ranges {
            let mem_h = HeliosHandle(r.memory.as_raw());
            // Skip wire readback for `COHERENT_SHM` (already hardware-coherent!).
            let shadow_len = dev
                .memory
                .lock()
                .read_shadow_range(mem_h, r.offset, r.size)
                .map(|(off, v)| (off, v.len() as u64));
            if let Some((off, sz)) = shadow_len {
                read_memory_range_chunked(&dev, q, mem_h, off, sz, false);
            }
        }
        vk::Result::SUCCESS
    })
}

// ---------------------------------------------------------------------------
// Buffers, Images & Shaders (Class B Fire-and-Forget + Local Req Cache)
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_buffer(
    device: vk::Device,
    p_create_info: *const vk::BufferCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_buffer: *mut vk::Buffer,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_buffer.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let buf_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::Buffer, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        let queue_family_indices = if ci.sharing_mode == vk::SharingMode::CONCURRENT
            && ci.queue_family_index_count > 0
            && !ci.p_queue_family_indices.is_null()
        {
            // SAFETY: Caller supplies `queue_family_index_count` queue family indices when `CONCURRENT`.
            unsafe {
                slice::from_raw_parts(ci.p_queue_family_indices, ci.queue_family_index_count as usize)
            }
            .to_vec()
        } else {
            Vec::new()
        };

        let mut w = BinWriter::with_capacity(48 + queue_family_indices.len() * 4);
        CreateBufferReq {
            buffer_handle: buf_h,
            flags: ci.flags.as_raw(),
            size: ci.size,
            usage: ci.usage.as_raw(),
            sharing_mode: ci.sharing_mode.as_raw() as u32,
            queue_family_indices,
        }
        .encode(&mut w);

        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_BUFFER, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };

        let mut h = dev.handles.lock();
        h.buffers.insert(
            buf_h.raw(),
            BufferMeta {
                size: ci.size,
                usage: ci.usage.as_raw(),
                flags: ci.flags.as_raw(),
                bound_memory: HeliosHandle::NULL,
                bound_offset: 0,
                cached_device_address: None,
                origin: OriginStamp {
                    origin_queue: q,
                    origin_seq: seq,
                },
            },
        );
        h.stamp_origin(buf_h, q, seq);
        // SAFETY: `p_buffer` checked non-null above.
        unsafe {
            *p_buffer = vk::Buffer::from_raw(buf_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_buffer(
    device: vk::Device,
    buffer: vk::Buffer,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if buffer == vk::Buffer::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let buf_h = HeliosHandle(buffer.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: buf_h }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_BUFFER, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        let mut h = dev.handles.lock();
        h.buffers.remove(&buf_h.raw());
        h.free_quarantined(HandleType::Buffer, buf_h, q_used, seq);
    });
}

fn get_buffer_mem_reqs_impl(dev: &Arc<IcdDeviceInner>, buffer: vk::Buffer) -> vk::MemoryRequirements {
    let buf_h = HeliosHandle(buffer.as_raw());
    let meta = dev.handles.lock().buffers.get(&buf_h.raw()).copied();
    if let Some(m) = meta {
        // Class A Pure Local O(1) lookup via `BufferMemoryReqTable` (0 round-trips!).
        if let Some((size, alignment, memory_type_bits)) =
            dev.buffer_req_table.lookup_local(m.usage, m.size)
        {
            return vk::MemoryRequirements {
                size,
                alignment,
                memory_type_bits,
            };
        }
    }
    // Class C Sync fallback when usage class is marked `sync_fallback` or table empty.
    let q = dev.transport.select_thread_queue();
    if let Some(m) = meta {
        let _ = dev.transport.ensure_cross_queue_order(
            q,
            dev.context_id,
            m.origin.origin_queue,
            m.origin.origin_seq,
        );
    }
    let mut w = BinWriter::with_capacity(16);
    DestroyHandleReq { handle: buf_h }.encode(&mut w);
    if let Ok((_, resp_bytes)) =
        dev.transport
            .call_sync_on_queue(q, OP_VK_GET_BUFFER_MEM_REQS, 0, dev.context_id, w.as_slice())
    {
        let mut r = BinReader::new(&resp_bytes);
        if let Ok(req) = MemoryRequirementsResp::decode(&mut r) {
            return vk::MemoryRequirements {
                size: req.size,
                alignment: req.alignment,
                memory_type_bits: req.memory_type_bits,
            };
        }
    }
    let fallback_sz = meta.map(|m| m.size).unwrap_or(256);
    vk::MemoryRequirements {
        size: fallback_sz.div_ceil(256) * 256,
        alignment: 256,
        memory_type_bits: u32::MAX,
    }
}

unsafe extern "system" fn vk_get_buffer_memory_requirements(
    device: vk::Device,
    buffer: vk::Buffer,
    p_memory_requirements: *mut vk::MemoryRequirements,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_memory_requirements.is_null() {
            return;
        }
        let reqs = get_buffer_mem_reqs_impl(&dev, buffer);
        // SAFETY: `p_memory_requirements` checked non-null above.
        unsafe {
            *p_memory_requirements = reqs;
        }
    });
}

unsafe extern "system" fn vk_get_buffer_memory_requirements2(
    device: vk::Device,
    p_info: *const vk::BufferMemoryRequirementsInfo2<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        let reqs = get_buffer_mem_reqs_impl(&dev, info.buffer);
        unsafe {
            let out = &mut *p_memory_requirements;
            out.memory_requirements = reqs;
            if let Some(ded) = find_pnext_mut::<vk::MemoryDedicatedRequirements<'_>>(
                out.p_next,
                vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS,
            ) {
                ded.prefers_dedicated_allocation = vk::FALSE;
                ded.requires_dedicated_allocation = vk::FALSE;
            }
        }
    });
}

unsafe extern "system" fn vk_bind_buffer_memory(
    device: vk::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    memory_offset: vk::DeviceSize,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let bind = vk::BindBufferMemoryInfo::default()
            .buffer(buffer)
            .memory(memory)
            .memory_offset(memory_offset);
        // SAFETY: Valid single-element slice passed to `vk_bind_buffer_memory2`.
        unsafe { vk_bind_buffer_memory2(device, 1, &bind) }
    })
}

unsafe extern "system" fn vk_bind_buffer_memory2(
    device: vk::Device,
    bind_info_count: u32,
    p_bind_infos: *const vk::BindBufferMemoryInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if bind_info_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_bind_infos.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `bind_info_count` entries.
        let infos = unsafe { slice::from_raw_parts(p_bind_infos, bind_info_count as usize) };
        let q = dev.transport.select_thread_queue();
        let mut binds = Vec::with_capacity(infos.len());
        let mut deps = Vec::with_capacity(infos.len() * 2);
        for info in infos {
            let bh = HeliosHandle(info.buffer.as_raw());
            let mh = HeliosHandle(info.memory.as_raw());
            deps.push(bh);
            deps.push(mh);
            binds.push(BindMemoryEntry {
                resource_handle: bh,
                memory_handle: mh,
                memory_offset: info.memory_offset,
            });
        }
        vk13::ensure_deps_on_queue(&dev, q, &deps);
        let mut w = BinWriter::with_capacity(16 + binds.len() * 24);
        let batch = BindMemoryBatchReq { binds };
        if batch.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_BIND_BUFFER_MEMORY2,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            for info in infos {
                let bh = HeliosHandle(info.buffer.as_raw());
                let mh = HeliosHandle(info.memory.as_raw());
                if let Some(meta) = h.buffers.get_mut(&bh.raw()) {
                    meta.bound_memory = mh;
                    meta.bound_offset = info.memory_offset;
                    meta.origin = OriginStamp {
                        origin_queue: q_used,
                        origin_seq: seq,
                    };
                }
                h.stamp_origin(bh, q_used, seq);
            }
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe fn build_create_image_req(
    image_handle: HeliosHandle,
    ci: &vk::ImageCreateInfo<'_>,
    clamp_dims: bool,
) -> CreateImageReq {
    let queue_family_indices = if ci.sharing_mode == vk::SharingMode::CONCURRENT
        && ci.queue_family_index_count > 0
        && !ci.p_queue_family_indices.is_null()
    {
        // SAFETY: Caller supplies `queue_family_index_count` queue family indices when `CONCURRENT`.
        unsafe {
            slice::from_raw_parts(ci.p_queue_family_indices, ci.queue_family_index_count as usize)
        }
        .to_vec()
    } else {
        Vec::new()
    };
    let view_formats = unsafe {
        if let Some(fl) = find_pnext_const::<vk::ImageFormatListCreateInfo<'_>>(
            ci.p_next,
            vk::StructureType::IMAGE_FORMAT_LIST_CREATE_INFO,
        ) {
            if fl.view_format_count > 0 && !fl.p_view_formats.is_null() {
                slice::from_raw_parts(fl.p_view_formats, fl.view_format_count as usize)
                    .iter()
                    .map(|f| f.as_raw())
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        }
    };
    let stencil_usage = unsafe {
        find_pnext_const::<vk::ImageStencilUsageCreateInfo<'_>>(
            ci.p_next,
            vk::StructureType::IMAGE_STENCIL_USAGE_CREATE_INFO,
        )
        .map(|su| su.stencil_usage.as_raw())
        .unwrap_or(0)
    };
    CreateImageReq {
        image_handle,
        flags: ci.flags.as_raw(),
        image_type: ci.image_type.as_raw(),
        format: ci.format.as_raw(),
        width: if clamp_dims { ci.extent.width.max(1) } else { ci.extent.width },
        height: if clamp_dims { ci.extent.height.max(1) } else { ci.extent.height },
        depth: if clamp_dims { ci.extent.depth.max(1) } else { ci.extent.depth },
        mip_levels: if clamp_dims { ci.mip_levels.max(1) } else { ci.mip_levels },
        array_layers: if clamp_dims { ci.array_layers.max(1) } else { ci.array_layers },
        samples: if clamp_dims {
            ci.samples.as_raw().max(1)
        } else {
            ci.samples.as_raw()
        },
        tiling: ci.tiling.as_raw(),
        usage: ci.usage.as_raw(),
        initial_layout: ci.initial_layout.as_raw(),
        sharing_mode: ci.sharing_mode.as_raw() as u32,
        queue_family_indices,
        view_formats,
        stencil_usage,
    }
}

unsafe extern "system" fn vk_create_image(
    device: vk::Device,
    p_create_info: *const vk::ImageCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_image: *mut vk::Image,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_image.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let img_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::Image, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let req = unsafe { build_create_image_req(img_h, ci, false) };
        let mut w = BinWriter::with_capacity(
            80 + req.queue_family_indices.len() * 4 + req.view_formats.len() * 4,
        );
        req.encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_IMAGE, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut h = dev.handles.lock();
        h.images.insert(
            img_h.raw(),
            ImageMeta {
                format: ci.format.as_raw(),
                width: ci.extent.width,
                height: ci.extent.height,
                depth: ci.extent.depth,
                mip_levels: ci.mip_levels,
                array_layers: ci.array_layers,
                usage: ci.usage.as_raw(),
                tiling: ci.tiling.as_raw(),
                cached_reqs: None,
                origin: OriginStamp {
                    origin_queue: q,
                    origin_seq: seq,
                },
            },
        );
        h.stamp_origin(img_h, q, seq);
        // SAFETY: `p_image` checked non-null above.
        unsafe {
            *p_image = vk::Image::from_raw(img_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_image(
    device: vk::Device,
    image: vk::Image,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if image == vk::Image::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let img_h = HeliosHandle(image.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: img_h }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_IMAGE, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        let mut h = dev.handles.lock();
        h.images.remove(&img_h.raw());
        h.free_quarantined(HandleType::Image, img_h, q_used, seq);
    });
}

fn get_image_mem_reqs_impl(dev: &Arc<IcdDeviceInner>, image: vk::Image) -> vk::MemoryRequirements {
    let img_h = HeliosHandle(image.as_raw());
    let origin = {
        let h = dev.handles.lock();
        if let Some(m) = h.images.get(&img_h.raw()) {
            if let Some((size, alignment, memory_type_bits)) = m.cached_reqs {
                return vk::MemoryRequirements {
                    size,
                    alignment,
                    memory_type_bits,
                };
            }
            Some(m.origin)
        } else {
            None
        }
    };
    let q = dev.transport.select_thread_queue();
    if let Some(o) = origin {
        let _ = dev.transport.ensure_cross_queue_order(
            q,
            dev.context_id,
            o.origin_queue,
            o.origin_seq,
        );
    }
    let mut w = BinWriter::with_capacity(16);
    DestroyHandleReq { handle: img_h }.encode(&mut w);
    if let Ok((_, resp_bytes)) =
        dev.transport
            .call_sync_on_queue(q, OP_VK_GET_IMAGE_MEM_REQS, 0, dev.context_id, w.as_slice())
    {
        let mut r = BinReader::new(&resp_bytes);
        if let Ok(req) = MemoryRequirementsResp::decode(&mut r) {
            if let Some(m) = dev.handles.lock().images.get_mut(&img_h.raw()) {
                m.cached_reqs = Some((req.size, req.alignment, req.memory_type_bits));
            }
            return vk::MemoryRequirements {
                size: req.size,
                alignment: req.alignment,
                memory_type_bits: req.memory_type_bits,
            };
        }
    }
    vk::MemoryRequirements {
        size: 4096,
        alignment: 4096,
        memory_type_bits: u32::MAX,
    }
}

unsafe extern "system" fn vk_get_image_memory_requirements(
    device: vk::Device,
    image: vk::Image,
    p_memory_requirements: *mut vk::MemoryRequirements,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_memory_requirements.is_null() {
            return;
        }
        let reqs = get_image_mem_reqs_impl(&dev, image);
        // SAFETY: `p_memory_requirements` checked non-null above.
        unsafe {
            *p_memory_requirements = reqs;
        }
    });
}

unsafe extern "system" fn vk_get_image_memory_requirements2(
    device: vk::Device,
    p_info: *const vk::ImageMemoryRequirementsInfo2<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        let reqs = get_image_mem_reqs_impl(&dev, info.image);
        unsafe {
            let out = &mut *p_memory_requirements;
            out.memory_requirements = reqs;
            if let Some(ded) = find_pnext_mut::<vk::MemoryDedicatedRequirements<'_>>(
                out.p_next,
                vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS,
            ) {
                ded.prefers_dedicated_allocation = vk::FALSE;
                ded.requires_dedicated_allocation = vk::FALSE;
            }
        }
    });
}

unsafe extern "system" fn vk_bind_image_memory(
    device: vk::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    memory_offset: vk::DeviceSize,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let bind = vk::BindImageMemoryInfo::default()
            .image(image)
            .memory(memory)
            .memory_offset(memory_offset);
        // SAFETY: Valid single-element slice passed to `vk_bind_image_memory2`.
        unsafe { vk_bind_image_memory2(device, 1, &bind) }
    })
}

unsafe extern "system" fn vk_bind_image_memory2(
    device: vk::Device,
    bind_info_count: u32,
    p_bind_infos: *const vk::BindImageMemoryInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if bind_info_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_bind_infos.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `bind_info_count` entries.
        let infos = unsafe { slice::from_raw_parts(p_bind_infos, bind_info_count as usize) };
        let q = dev.transport.select_thread_queue();
        let mut binds = Vec::with_capacity(infos.len());
        let mut deps = Vec::with_capacity(infos.len() * 2);
        for info in infos {
            let ih = HeliosHandle(info.image.as_raw());
            let mh = HeliosHandle(info.memory.as_raw());
            deps.push(ih);
            deps.push(mh);
            binds.push(BindMemoryEntry {
                resource_handle: ih,
                memory_handle: mh,
                memory_offset: info.memory_offset,
            });
        }
        vk13::ensure_deps_on_queue(&dev, q, &deps);
        let mut w = BinWriter::with_capacity(16 + binds.len() * 24);
        let batch = BindMemoryBatchReq { binds };
        if batch.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_BIND_IMAGE_MEMORY2,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            for info in infos {
                h.stamp_origin(HeliosHandle(info.image.as_raw()), q_used, seq);
            }
        }
        {
            let mut mem = dev.memory.lock();
            for info in infos {
                mem.mark_storage_writable(HeliosHandle(info.memory.as_raw()));
            }
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_create_shader_module(
    device: vk::Device,
    p_create_info: *const vk::ShaderModuleCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_shader_module: *mut vk::ShaderModule,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_shader_module.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        if ci.code_size == 0 || !ci.code_size.is_multiple_of(4) || ci.p_code.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `code_size` valid bytes of SPIR-V bytecode.
        let spirv_bytes = unsafe { slice::from_raw_parts(ci.p_code.cast::<u8>(), ci.code_size) };
        let shader_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::ShaderModule, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        // Host computes authoritative BLAKE3 hash; send zeroed guest hint + bytecode.
        let req = CreateShaderModuleReq {
            shader_handle: shader_h,
            blake3_hash: [0u8; 32],
            spirv_bytes: spirv_bytes.to_vec(),
        };
        let mut w = BinWriter::with_capacity(64 + spirv_bytes.len());
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_SHADER_MODULE, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(shader_h, q, seq);
        // SAFETY: `p_shader_module` checked non-null above.
        unsafe {
            *p_shader_module = vk::ShaderModule::from_raw(shader_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_shader_module(
    device: vk::Device,
    shader_module: vk::ShaderModule,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if shader_module == vk::ShaderModule::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let sh = HeliosHandle(shader_module.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: sh }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_SHADER_MODULE, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        dev.handles
            .lock()
            .free_quarantined(HandleType::ShaderModule, sh, q_used, seq);
    });
}

// ---------------------------------------------------------------------------
// Fences, Semaphores (~15 ns monotonic `fence_epoch` SHM fast path) & QueueSubmit2
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_fence(
    device: vk::Device,
    p_create_info: *const vk::FenceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_fence: *mut vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_fence.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let signaled = ci.flags.contains(vk::FenceCreateFlags::SIGNALED);
        let (fence_h, sync_slot) = {
            let mut h = dev.handles.lock();
            let Some(fh) = h.alloc(HandleType::Fence, |q| dev.transport.consumed_cmd_seq(q)) else {
                return vk::Result::ERROR_TOO_MANY_OBJECTS;
            };
            let slot = h.alloc_sync_slot_with_consumed(|q| dev.transport.consumed_cmd_seq(q));
            (fh, slot)
        };
        let mut w = BinWriter::with_capacity(16);
        CreateFenceReq {
            fence_handle: fence_h,
            signaled,
            sync_slot_idx: sync_slot,
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_FENCE, 0, dev.context_id, w.as_slice())
        else {
            let mut h = dev.handles.lock();
            h.free_sync_slot_quarantined(sync_slot, 0, 0);
            h.free_quarantined(HandleType::Fence, fence_h, 0, 0);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        // H3 fix: read the current value of `sync_slot` in `HostStatusBlock` and start
        // `expected_epoch` strictly above it (`cur + 1`) so recycling a previously signaled
        // `sync_slot` can never cause a stale ABA false-positive in `vkGetFenceStatus`.
        let current_slot_val = dev.transport.read_sync_slot(sync_slot).unwrap_or(0);
        let mut h = dev.handles.lock();
        h.fences.insert(
            fence_h.raw(),
            FenceState::new(
                sync_slot,
                current_slot_val,
                signaled,
                OriginStamp {
                    origin_queue: q,
                    origin_seq: seq,
                },
            ),
        );
        h.stamp_origin(fence_h, q, seq);
        // SAFETY: `p_fence` checked non-null above.
        unsafe {
            *p_fence = vk::Fence::from_raw(fence_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_fence(
    device: vk::Device,
    fence: vk::Fence,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if fence == vk::Fence::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let fh = HeliosHandle(fence.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: fh }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_FENCE, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        let mut h = dev.handles.lock();
        if let Some(st) = h.fences.remove(&fh.raw()) {
            h.free_sync_slot_quarantined(st.sync_slot, q_used, seq);
        }
        h.free_quarantined(HandleType::Fence, fh, q_used, seq);
    });
}

unsafe extern "system" fn vk_reset_fences(
    device: vk::Device,
    fence_count: u32,
    p_fences: *const vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if fence_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_fences.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `fence_count` fences.
        let fences: Vec<HeliosHandle> = unsafe { slice::from_raw_parts(p_fences, fence_count as usize) }
            .iter()
            .map(|f| HeliosHandle(f.as_raw()))
            .collect();
        let q = dev.transport.select_thread_queue();
        vk13::ensure_deps_on_queue(&dev, q, &fences);
        let mut w = BinWriter::with_capacity(16 + fences.len() * 8);
        if (ResetFencesReq {
            fences: fences.clone(),
        })
        .encode(&mut w)
        .is_err()
        {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_RESET_FENCES,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        // CRITICAL (F3): Increment monotonic `expected_epoch` on every reset fence so stale
        // signals from earlier epochs can NEVER satisfy a post-reset `vkGetFenceStatus` / `vkWaitForFences`!
        let mut h = dev.handles.lock();
        for fh in fences {
            if let Some(st) = h.fences.get_mut(&fh.raw()) {
                st.expected_epoch = st.expected_epoch.saturating_add(1);
                st.signaled_at_create = false;
                st.origin = OriginStamp {
                    origin_queue: q_used,
                    origin_seq: seq,
                };
            }
            h.stamp_origin(fh, q_used, seq);
        }
        vk::Result::SUCCESS
    })
}

fn check_fence_signaled_fast(dev: &Arc<IcdDeviceInner>, fence: HeliosHandle) -> Option<bool> {
    let st = dev.handles.lock().fences.get(&fence.raw()).copied()?;
    if st.signaled_at_create {
        return Some(true);
    }
    let val = dev.transport.read_sync_slot(st.sync_slot)?;
    Some(val >= st.expected_epoch)
}

unsafe extern "system" fn vk_get_fence_status(
    device: vk::Device,
    fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if dev.transport.is_device_lost() {
            return vk::Result::ERROR_DEVICE_LOST;
        }
        let fh = HeliosHandle(fence.as_raw());
        // ~15 ns zero-RTT fast path via `HostStatusBlock::sync_slots`!
        if let Some(signaled) = check_fence_signaled_fast(&dev, fh) {
            return if signaled {
                let q = dev.transport.select_thread_queue();
                sync_mapped_shadows_from_host(&dev, q);
                vk::Result::SUCCESS
            } else {
                vk::Result::NOT_READY
            };
        }
        let q = dev.transport.select_thread_queue();
        vk13::ensure_deps_on_queue(&dev, q, &[fh]);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: fh }.encode(&mut w);
        match dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_FENCE_STATUS,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                let vr = VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::ERROR_DEVICE_LOST);
                if vr == vk::Result::SUCCESS {
                    sync_mapped_shadows_from_host(&dev, q);
                }
                vr
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

unsafe extern "system" fn vk_wait_for_fences(
    device: vk::Device,
    fence_count: u32,
    p_fences: *const vk::Fence,
    wait_all: vk::Bool32,
    timeout: u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if dev.transport.is_device_lost() {
            return vk::Result::ERROR_DEVICE_LOST;
        }
        if fence_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_fences.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `fence_count` fences.
        let fences: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(p_fences, fence_count as usize) }
                .iter()
                .map(|f| HeliosHandle(f.as_raw()))
                .collect();
        let all = wait_all != vk::FALSE;

        // Zero-RTT local wait via `HostStatusBlock::sync_slots`: never blocks the host SHM
        // queue worker thread (eliminates single-queue multithreaded wait-before-signal deadlocks
        // and stale worker hangs when a guest process exits mid-wait).
        if dev.transport.is_shm() {
            let check_all = || -> Option<bool> {
                let mut any_sig = false;
                let mut all_sig = true;
                for &fh in &fences {
                    let s = check_fence_signaled_fast(&dev, fh)?;
                    any_sig |= s;
                    all_sig &= s;
                }
                Some(if all { all_sig } else { any_sig })
            };
            if let Some(signaled_now) = check_all() {
                if signaled_now {
                    let q = dev.transport.select_thread_queue();
                    sync_mapped_shadows_from_host(&dev, q);
                    return vk::Result::SUCCESS;
                }
                if timeout == 0 {
                    return vk::Result::TIMEOUT;
                }
                let start = Instant::now();
                let spin_deadline = start.checked_add(Duration::from_micros(100));
                let total_deadline = if timeout == u64::MAX {
                    None
                } else {
                    start.checked_add(Duration::from_nanos(timeout))
                };
                let mut yields = 0u32;
                let mut sleep_us = 100u64;
                loop {
                    if dev.transport.is_device_lost() {
                        return vk::Result::ERROR_DEVICE_LOST;
                    }
                    if let Some(true) = check_all() {
                        let q = dev.transport.select_thread_queue();
                        sync_mapped_shadows_from_host(&dev, q);
                        return vk::Result::SUCCESS;
                    }
                    let now = Instant::now();
                    if let Some(dl) = total_deadline {
                        if now >= dl {
                            return vk::Result::TIMEOUT;
                        }
                    }
                    if spin_deadline.is_some_and(|sd| now < sd) {
                        std::hint::spin_loop();
                    } else if yields < 16 {
                        yields += 1;
                        std::thread::yield_now();
                    } else {
                        let nap = Duration::from_micros(sleep_us);
                        let capped = total_deadline
                            .map_or(nap, |dl| nap.min(dl.saturating_duration_since(now)));
                        if !capped.is_zero() {
                            std::thread::sleep(capped);
                        }
                        sleep_us = (sleep_us * 2).min(500);
                    }
                }
            }
        }

        // Fall through to Class C Sync `OP_VK_WAIT_FOR_FENCES` in bounded 25 ms slices so a
        // host queue worker can never block indefinitely on `timeout = u64::MAX`.
        let q = dev.transport.select_thread_queue();
        vk13::ensure_deps_on_queue(&dev, q, &fences);
        let total_deadline = if timeout == u64::MAX {
            None
        } else {
            Instant::now().checked_add(Duration::from_nanos(timeout))
        };
        const MAX_SLICE_NS: u64 = 25_000_000;
        loop {
            if dev.transport.is_device_lost() {
                return vk::Result::ERROR_DEVICE_LOST;
            }
            let slice_ns = match total_deadline {
                None => MAX_SLICE_NS,
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() && timeout != 0 {
                        return vk::Result::TIMEOUT;
                    }
                    (rem.as_nanos().min(MAX_SLICE_NS as u128)) as u64
                }
            };
            let mut w = BinWriter::with_capacity(32 + fences.len() * 8);
            if (WaitForFencesReq {
                fences: fences.clone(),
                wait_all: all,
                timeout_ns: slice_ns,
            })
            .encode(&mut w)
            .is_err()
            {
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            match dev.transport.call_sync_on_queue_with_timeout(
                q,
                OP_VK_WAIT_FOR_FENCES,
                0,
                dev.context_id,
                w.as_slice(),
                Some(Duration::from_secs(5)),
            ) {
                Ok((_, bytes)) => {
                    let mut r = BinReader::new(&bytes);
                    let vr = VkResultResp::decode(&mut r)
                        .map(|vr| vk::Result::from_raw(vr.vk_result))
                        .unwrap_or(vk::Result::ERROR_DEVICE_LOST);
                    if vr == vk::Result::SUCCESS {
                        sync_mapped_shadows_from_host(&dev, q);
                        return vk::Result::SUCCESS;
                    }
                    if vr != vk::Result::TIMEOUT || timeout == 0 {
                        return vr;
                    }
                }
                Err(_) => return vk::Result::ERROR_DEVICE_LOST,
            }
        }
    })
}

unsafe extern "system" fn vk_create_semaphore(
    device: vk::Device,
    p_create_info: *const vk::SemaphoreCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_semaphore: *mut vk::Semaphore,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_semaphore.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let (is_timeline, initial_value) = unsafe {
            find_pnext_const::<vk::SemaphoreTypeCreateInfo<'_>>(
                ci.p_next,
                vk::StructureType::SEMAPHORE_TYPE_CREATE_INFO,
            )
            .map(|t| (t.semaphore_type == vk::SemaphoreType::TIMELINE, t.initial_value))
            .unwrap_or((false, 0))
        };
        let (sem_h, sync_slot) = {
            let mut h = dev.handles.lock();
            let Some(sh) = h.alloc(HandleType::Semaphore, |q| dev.transport.consumed_cmd_seq(q))
            else {
                return vk::Result::ERROR_TOO_MANY_OBJECTS;
            };
            let slot = if is_timeline {
                h.alloc_sync_slot_with_consumed(|q| dev.transport.consumed_cmd_seq(q))
            } else {
                u16::MAX
            };
            (sh, slot)
        };
        let mut w = BinWriter::with_capacity(32);
        CreateSemaphoreReq {
            semaphore_handle: sem_h,
            is_timeline,
            initial_value,
            sync_slot_idx: sync_slot,
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_SEMAPHORE, 0, dev.context_id, w.as_slice())
        else {
            let mut h = dev.handles.lock();
            h.free_sync_slot_quarantined(sync_slot, 0, 0);
            h.free_quarantined(HandleType::Semaphore, sem_h, 0, 0);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut h = dev.handles.lock();
        h.semaphores.insert(
            sem_h.raw(),
            SemaphoreState {
                is_timeline,
                sync_slot,
                origin: OriginStamp {
                    origin_queue: q,
                    origin_seq: seq,
                },
            },
        );
        h.stamp_origin(sem_h, q, seq);
        // SAFETY: `p_semaphore` checked non-null above.
        unsafe {
            *p_semaphore = vk::Semaphore::from_raw(sem_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_semaphore(
    device: vk::Device,
    semaphore: vk::Semaphore,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if semaphore == vk::Semaphore::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let sh = HeliosHandle(semaphore.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: sh }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_SEMAPHORE, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        let mut h = dev.handles.lock();
        if let Some(st) = h.semaphores.remove(&sh.raw()) {
            h.free_sync_slot_quarantined(st.sync_slot, q_used, seq);
        }
        h.free_quarantined(HandleType::Semaphore, sh, q_used, seq);
    });
}

unsafe extern "system" fn vk_get_semaphore_counter_value(
    device: vk::Device,
    semaphore: vk::Semaphore,
    p_value: *mut u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_value.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let sh = HeliosHandle(semaphore.as_raw());
        if let Some(st) = dev.handles.lock().semaphores.get(&sh.raw()).copied() {
            // Only use SHM fast-read once the host has processed `OP_VK_CREATE_SEMAPHORE`
            // (which initializes `sync_slot` with `initial_value`) so stale slot values or
            // uninitialized 0s can never be observed.
            if st.is_timeline
                && st.sync_slot != u16::MAX
                && dev.transport.consumed_cmd_seq(st.origin.origin_queue) >= st.origin.origin_seq
            {
                if let Some(val) = dev.transport.read_sync_slot(st.sync_slot) {
                    // SAFETY: `p_value` checked non-null above.
                    unsafe {
                        *p_value = val;
                    }
                    return vk::Result::SUCCESS;
                }
            }
        }
        let q = dev.transport.select_thread_queue();
        vk13::ensure_deps_on_queue(&dev, q, &[sh]);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: sh }.encode(&mut w);
        match dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_SEMAPHORE_COUNTER,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                if let (Ok(res), Ok(val)) = (r.read_i32(), r.read_u64()) {
                    // SAFETY: `p_value` checked non-null above.
                    unsafe {
                        *p_value = val;
                    }
                    vk::Result::from_raw(res)
                } else {
                    vk::Result::ERROR_DEVICE_LOST
                }
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

fn submit_batch(
    dev: &Arc<IcdDeviceInner>,
    qf: u32,
    qi: u32,
    wait_sems: Vec<SemaphoreSubmitDesc>,
    signal_sems: Vec<SemaphoreSubmitDesc>,
    cmd_streams: Vec<Vec<u8>>,
    fence: vk::Fence,
) -> vk::Result {
    if dev.transport.is_device_lost() {
        return vk::Result::ERROR_DEVICE_LOST;
    }
    let q = dev.transport.select_thread_queue();
    // H8 fix: flush any persistently mapped `HostShadow` fallback allocations before submitting
    // so `HOST_COHERENT` writes are visible to the host GPU even when `vkUnmapMemory` /
    // `vkFlushMappedMemoryRanges` was not called. (`COHERENT_SHM` returns empty = 0 overhead!)
    // Hold `shadow_readback_lock` across BOTH dirty-block extraction AND `OP_VK_WRITE_MEMORY_RANGE`
    // enqueueing so no sibling thread can call `barrier_all_queues_on` or read back stale pre-flush
    // bytes before every dirty block is already in the SHM ring!
    let t_prof = if helios_profile_enabled() { Some(Instant::now()) } else { None };
    let shadow_bytes: usize = {
        let _sync_guard = dev.shadow_readback_lock.lock();
        let shadow_flushes = dev.memory.lock().flush_all_mapped_shadows();
        let bytes: usize = shadow_flushes.iter().map(|(_, _, d)| d.len()).sum();
        for (mem_h, offset, data) in shadow_flushes {
            write_memory_range_chunked(dev, q, mem_h, offset, &data);
        }
        bytes
    };
    if let Some(start) = t_prof {
        if shadow_bytes > 0 {
            eprintln!(
                "[HELIOS_PROFILE] shadow_flush bytes={} KiB dt={:.1}ms",
                shadow_bytes / 1024,
                start.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    let fence_h = HeliosHandle(fence.as_raw());
    let mut deps = Vec::with_capacity(wait_sems.len() + signal_sems.len() + 1);
    for s in &wait_sems {
        deps.push(s.semaphore_handle);
    }
    for s in &signal_sems {
        deps.push(s.semaphore_handle);
    }
    if !fence_h.is_null() {
        deps.push(fence_h);
    }
    // Enforce cross-queue causal ordering (`OP_CTRL_WAIT_QUEUE_SEQ`) across ALL sibling queues
    // before submitting GPU work so pipelines, buffers, images, and descriptor updates created on
    // worker threads (e.g. Blender shader compilation / DXVK CS threads) are guaranteed visible.
    dev.transport.barrier_all_queues_on(q, dev.context_id);
    vk13::ensure_deps_on_queue(dev, q, &deps);

    let fence_signal_epoch = if !fence_h.is_null() {
        dev.handles
            .lock()
            .fences
            .get(&fence_h.raw())
            .map(|f| f.expected_epoch)
            .unwrap_or(1)
    } else {
        0
    };

    // Split multi-command-buffer batches if their combined HCMD payload exceeds 8 MiB so no
    // submission can overflow `MAX_STREAM_PACKET_LEN` (16 MiB). On a FIFO Vulkan queue,
    // attaching wait semaphores to the first chunk and signal semaphores + fence to the final
    // chunk preserves exact submission ordering and synchronization semantics.
    const MAX_SUBMIT_CMD_BYTES: usize = 8 * 1024 * 1024;
    let total_cmd_bytes: usize = cmd_streams.iter().map(Vec::len).sum();
    let chunks: Vec<Vec<Vec<u8>>> = if cmd_streams.len() <= 1 || total_cmd_bytes <= MAX_SUBMIT_CMD_BYTES {
        vec![cmd_streams]
    } else {
        let mut out: Vec<Vec<Vec<u8>>> = Vec::new();
        let mut cur: Vec<Vec<u8>> = Vec::new();
        let mut cur_bytes = 0usize;
        for s in cmd_streams {
            if !cur.is_empty() && cur_bytes.saturating_add(s.len()) > MAX_SUBMIT_CMD_BYTES {
                out.push(std::mem::take(&mut cur));
                cur_bytes = 0;
            }
            cur_bytes = cur_bytes.saturating_add(s.len());
            cur.push(s);
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        out
    };

    let chunk_count = chunks.len();
    let mut final_origin: Option<(u16, u64)> = None;
    let mut wait_opt = Some(wait_sems);
    for (ci, chunk_streams) in chunks.into_iter().enumerate() {
        let is_last = ci + 1 == chunk_count;
        let req = QueueSubmit2Req {
            queue_family_index: qf,
            queue_index: qi,
            fence_handle: if is_last { fence_h } else { HeliosHandle::NULL },
            fence_signal_epoch: if is_last { fence_signal_epoch } else { 0 },
            wait_semaphores: wait_opt.take().unwrap_or_default(),
            signal_semaphores: if is_last { signal_sems.clone() } else { Vec::new() },
            cmd_streams: chunk_streams,
        };
        let mut w = BinWriter::with_capacity(256);
        if let Err(e) = req.encode(&mut w) {
            log::error!("helios-vk-icd: QueueSubmit2Req encode failed: {e:?}");
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        match dev
            .transport
            .send_async_on_queue(q, OP_VK_QUEUE_SUBMIT2, 0, dev.context_id, w.as_slice())
        {
            Ok((q_used, seq)) => {
                if is_last {
                    final_origin = Some((q_used, seq));
                }
            }
            Err(e) => {
                log::error!("helios-vk-icd: OP_VK_QUEUE_SUBMIT2 send failed: {e:?}");
                return vk::Result::ERROR_DEVICE_LOST;
            }
        }
    }
    if let Some((q_used, seq)) = final_origin {
        let mut h = dev.handles.lock();
        if !fence_h.is_null() {
            h.stamp_origin(fence_h, q_used, seq);
        }
        for s in &signal_sems {
            h.stamp_origin(s.semaphore_handle, q_used, seq);
        }
    }
    vk::Result::SUCCESS
}

unsafe extern "system" fn vk_queue_submit(
    queue: vk::Queue,
    submit_count: u32,
    p_submits: *const vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `queue` is a valid dispatchable `IcdQueue`.
        let Some((dev, qf, qi)) = (unsafe { queue_ref_from_vk(queue) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if submit_count == 0 {
            if fence != vk::Fence::null() {
                return submit_batch(&dev, qf, qi, Vec::new(), Vec::new(), Vec::new(), fence);
            }
            return vk::Result::SUCCESS;
        }
        if p_submits.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `submit_count` submit infos.
        let submits = unsafe { slice::from_raw_parts(p_submits, submit_count as usize) };
        for (idx, si) in submits.iter().enumerate() {
            // M2 fix: parse optional `VkTimelineSemaphoreSubmitInfo` from `si.p_next`.
            // SAFETY: `si.p_next` is a valid Vulkan `pNext` chain.
            let (wait_vals, sig_vals): (&[u64], &[u64]) = unsafe {
                find_pnext_const::<vk::TimelineSemaphoreSubmitInfo<'_>>(
                    si.p_next,
                    vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO,
                )
                .map(|tl| {
                    let wv = if tl.wait_semaphore_value_count > 0
                        && !tl.p_wait_semaphore_values.is_null()
                    {
                        slice::from_raw_parts(
                            tl.p_wait_semaphore_values,
                            tl.wait_semaphore_value_count as usize,
                        )
                    } else {
                        &[]
                    };
                    let sv = if tl.signal_semaphore_value_count > 0
                        && !tl.p_signal_semaphore_values.is_null()
                    {
                        slice::from_raw_parts(
                            tl.p_signal_semaphore_values,
                            tl.signal_semaphore_value_count as usize,
                        )
                    } else {
                        &[]
                    };
                    (wv, sv)
                })
                .unwrap_or((&[], &[]))
            };

            let mut wait_sems = Vec::new();
            if si.wait_semaphore_count > 0 && !si.p_wait_semaphores.is_null() {
                // SAFETY: Caller supplies `wait_semaphore_count` elements.
                let sems = unsafe {
                    slice::from_raw_parts(si.p_wait_semaphores, si.wait_semaphore_count as usize)
                };
                let stages = if !si.p_wait_dst_stage_mask.is_null() {
                    unsafe {
                        slice::from_raw_parts(
                            si.p_wait_dst_stage_mask,
                            si.wait_semaphore_count as usize,
                        )
                    }
                } else {
                    &[]
                };
                for (i, &s) in sems.iter().enumerate() {
                    wait_sems.push(SemaphoreSubmitDesc {
                        semaphore_handle: HeliosHandle(s.as_raw()),
                        value: wait_vals.get(i).copied().unwrap_or(0),
                        stage_mask: stages
                            .get(i)
                            .map(|m| m.as_raw() as u64)
                            .unwrap_or(vk::PipelineStageFlags2::ALL_COMMANDS.as_raw()),
                    });
                }
            }
            let mut signal_sems = Vec::new();
            if si.signal_semaphore_count > 0 && !si.p_signal_semaphores.is_null() {
                // SAFETY: Caller supplies `signal_semaphore_count` elements.
                let sems = unsafe {
                    slice::from_raw_parts(
                        si.p_signal_semaphores,
                        si.signal_semaphore_count as usize,
                    )
                };
                for (i, &s) in sems.iter().enumerate() {
                    signal_sems.push(SemaphoreSubmitDesc {
                        semaphore_handle: HeliosHandle(s.as_raw()),
                        value: sig_vals.get(i).copied().unwrap_or(0),
                        stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
                    });
                }
            }
            let mut cmd_streams = Vec::new();
            let mut gpu_write_ranges = Vec::new();
            let mut has_compute_dispatch = false;
            if si.command_buffer_count > 0 && !si.p_command_buffers.is_null() {
                // SAFETY: Caller supplies `command_buffer_count` valid `IcdCommandBuffer` handles.
                let cbs = unsafe {
                    slice::from_raw_parts(si.p_command_buffers, si.command_buffer_count as usize)
                };
                for &cb in cbs {
                    let raw_cb = cb.as_raw() as usize as *const IcdCommandBuffer;
                    if !raw_cb.is_null() {
                        let rec = unsafe { &*raw_cb }.recorder.lock();
                        cmd_streams.push(rec.finalized_bytes.clone());
                        gpu_write_ranges.extend_from_slice(&rec.gpu_write_ranges);
                        has_compute_dispatch |= rec.has_compute_dispatch;
                    }
                }
            }
            let batch_fence = if idx + 1 == submits.len() {
                fence
            } else {
                vk::Fence::null()
            };
            let res = submit_batch(&dev, qf, qi, wait_sems, signal_sems, cmd_streams, batch_fence);
            if res != vk::Result::SUCCESS {
                return res;
            }
            // Mark GPU-written ranges ONLY after `submit_batch` has flushed CPU shadow writes and
            // enqueued `OP_VK_QUEUE_SUBMIT2`, preventing a concurrent `vkWaitForFences` on an
            // earlier fence from pulling stale pre-flush host bytes over fresh CPU writes!
            mark_submitted_gpu_writes(&dev, &gpu_write_ranges, has_compute_dispatch);
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_queue_submit2(
    queue: vk::Queue,
    submit_count: u32,
    p_submits: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `queue` is a valid dispatchable `IcdQueue`.
        let Some((dev, qf, qi)) = (unsafe { queue_ref_from_vk(queue) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if submit_count == 0 {
            if fence != vk::Fence::null() {
                return submit_batch(&dev, qf, qi, Vec::new(), Vec::new(), Vec::new(), fence);
            }
            return vk::Result::SUCCESS;
        }
        if p_submits.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `submit_count` entries.
        let submits = unsafe { slice::from_raw_parts(p_submits, submit_count as usize) };
        for (idx, si) in submits.iter().enumerate() {
            let wait_sems = if si.wait_semaphore_info_count > 0
                && !si.p_wait_semaphore_infos.is_null()
            {
                // SAFETY: Caller supplies `wait_semaphore_info_count` entries.
                unsafe {
                    slice::from_raw_parts(
                        si.p_wait_semaphore_infos,
                        si.wait_semaphore_info_count as usize,
                    )
                }
                .iter()
                .map(|w| SemaphoreSubmitDesc {
                    semaphore_handle: HeliosHandle(w.semaphore.as_raw()),
                    value: w.value,
                    stage_mask: w.stage_mask.as_raw(),
                })
                .collect()
            } else {
                Vec::new()
            };
            let signal_sems = if si.signal_semaphore_info_count > 0
                && !si.p_signal_semaphore_infos.is_null()
            {
                // SAFETY: Caller supplies `signal_semaphore_info_count` entries.
                unsafe {
                    slice::from_raw_parts(
                        si.p_signal_semaphore_infos,
                        si.signal_semaphore_info_count as usize,
                    )
                }
                .iter()
                .map(|s| SemaphoreSubmitDesc {
                    semaphore_handle: HeliosHandle(s.semaphore.as_raw()),
                    value: s.value,
                    stage_mask: s.stage_mask.as_raw(),
                })
                .collect()
            } else {
                Vec::new()
            };
            let mut cmd_streams = Vec::new();
            let mut gpu_write_ranges = Vec::new();
            let mut has_compute_dispatch = false;
            if si.command_buffer_info_count > 0 && !si.p_command_buffer_infos.is_null() {
                // SAFETY: Caller supplies `command_buffer_info_count` entries.
                let infos = unsafe {
                    slice::from_raw_parts(
                        si.p_command_buffer_infos,
                        si.command_buffer_info_count as usize,
                    )
                };
                for cbi in infos {
                    let raw_cb = cbi.command_buffer.as_raw() as usize as *const IcdCommandBuffer;
                    if !raw_cb.is_null() {
                        let rec = unsafe { &*raw_cb }.recorder.lock();
                        cmd_streams.push(rec.finalized_bytes.clone());
                        gpu_write_ranges.extend_from_slice(&rec.gpu_write_ranges);
                        has_compute_dispatch |= rec.has_compute_dispatch;
                    }
                }
            }
            let batch_fence = if idx + 1 == submits.len() {
                fence
            } else {
                vk::Fence::null()
            };
            let res = submit_batch(&dev, qf, qi, wait_sems, signal_sems, cmd_streams, batch_fence);
            if res != vk::Result::SUCCESS {
                return res;
            }
            mark_submitted_gpu_writes(&dev, &gpu_write_ranges, has_compute_dispatch);
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_queue_wait_idle(queue: vk::Queue) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `queue` is a valid dispatchable `IcdQueue`.
        let Some((dev, qf, qi)) = (unsafe { queue_ref_from_vk(queue) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.transport.barrier_all_queues_on(0, dev.context_id);
        let mut w = BinWriter::with_capacity(8);
        w.write_u32(qf);
        w.write_u32(qi);
        match dev.transport.call_sync_on_queue_with_timeout(
            0,
            OP_VK_QUEUE_WAIT_IDLE,
            0,
            dev.context_id,
            w.as_slice(),
            None,
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                let vr = VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::SUCCESS);
                if vr == vk::Result::SUCCESS {
                    sync_mapped_shadows_from_host(&dev, 0);
                }
                vr
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

unsafe extern "system" fn vk_device_wait_idle(device: vk::Device) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.transport.barrier_all_queues_on(0, dev.context_id);
        match dev.transport.call_sync_on_queue_with_timeout(
            0,
            OP_VK_DEVICE_WAIT_IDLE,
            0,
            dev.context_id,
            &[],
            None,
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                let vr = VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::SUCCESS);
                if vr == vk::Result::SUCCESS {
                    sync_mapped_shadows_from_host(&dev, 0);
                }
                vr
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

// ---------------------------------------------------------------------------
// Command Pools & Local `HCMD` Command Buffer Recording (Class A Pure Local)
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_command_pool(
    device: vk::Device,
    p_create_info: *const vk::CommandPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_command_pool: *mut vk::CommandPool,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_command_pool.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let mut h = dev.handles.lock();
        let Some(pool_h) = h.alloc(HandleType::CommandPool, |q| {
            dev.transport.consumed_cmd_seq(q)
        }) else {
            return vk::Result::ERROR_TOO_MANY_OBJECTS;
        };
        // SAFETY: `p_command_pool` checked non-null above.
        unsafe {
            *p_command_pool = vk::CommandPool::from_raw(pool_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_command_pool(
    device: vk::Device,
    command_pool: vk::CommandPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if command_pool == vk::CommandPool::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let pool_h = HeliosHandle(command_pool.as_raw());
        // M2 fix: free all `IcdCommandBuffer` allocations still owned by this pool.
        let owned_cbs = {
            let mut h = dev.handles.lock();
            let cbs = h.pool_command_buffers.remove(&pool_h.raw()).unwrap_or_default();
            h.free_quarantined(HandleType::CommandPool, pool_h, 0, 0);
            cbs
        };
        for raw_addr in owned_cbs {
            let ptr = raw_addr as *mut IcdCommandBuffer;
            if !ptr.is_null() {
                // SAFETY: Each tracked address came from `Box::into_raw` in `vk_allocate_command_buffers`
                // and was not previously freed by `vk_free_command_buffers`.
                let _ = unsafe { Box::from_raw(ptr) };
            }
        }
    });
}

unsafe extern "system" fn vk_reset_command_pool(
    device: vk::Device,
    command_pool: vk::CommandPool,
    _flags: vk::CommandPoolResetFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        // M2 fix: reset every live `IcdCommandBuffer` belonging to `command_pool`.
        let tracked = dev
            .handles
            .lock()
            .pool_command_buffers
            .get(&command_pool.as_raw())
            .cloned()
            .unwrap_or_default();
        for raw_addr in tracked {
            let ptr = raw_addr as *const IcdCommandBuffer;
            if !ptr.is_null() {
                // SAFETY: Tracked live `IcdCommandBuffer` owned by `command_pool`.
                unsafe { &*ptr }.recorder.lock().reset();
            }
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_allocate_command_buffers(
    device: vk::Device,
    p_allocate_info: *const vk::CommandBufferAllocateInfo<'_>,
    p_command_buffers: *mut vk::CommandBuffer,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_allocate_info.is_null() || p_command_buffers.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_allocate_info` checked non-null above.
        let ai = unsafe { &*p_allocate_info };
        let pool_h = HeliosHandle(ai.command_pool.as_raw());
        let mut newly_allocated = Vec::with_capacity(ai.command_buffer_count as usize);
        for i in 0..ai.command_buffer_count as usize {
            let cb = Box::new(IcdCommandBuffer {
                loader_magic: ICD_LOADER_MAGIC,
                dev: dev.clone(),
                pool_handle: pool_h,
                recorder: Mutex::new(CmdRecorder::new(ai.level)),
            });
            let addr = Box::into_raw(cb) as usize;
            newly_allocated.push(addr);
            // SAFETY: Caller supplies space for `command_buffer_count` entries.
            unsafe {
                *p_command_buffers.add(i) = vk::CommandBuffer::from_raw(addr as u64);
            }
        }
        dev.handles
            .lock()
            .pool_command_buffers
            .entry(pool_h.raw())
            .or_default()
            .extend(newly_allocated);
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_free_command_buffers(
    device: vk::Device,
    command_pool: vk::CommandPool,
    command_buffer_count: u32,
    p_command_buffers: *const vk::CommandBuffer,
) {
    ffi_guard((), || {
        if command_buffer_count == 0 || p_command_buffers.is_null() {
            return;
        }
        // SAFETY: Caller supplies `command_buffer_count` handles allocated by `vk_allocate_command_buffers`.
        let cbs = unsafe { slice::from_raw_parts(p_command_buffers, command_buffer_count as usize) };
        if let Some(dev) = unsafe { device_inner_from_vk(device) } {
            let mut h = dev.handles.lock();
            if let Some(list) = h.pool_command_buffers.get_mut(&command_pool.as_raw()) {
                for &cb in cbs {
                    let addr = cb.as_raw() as usize;
                    if let Some(pos) = list.iter().position(|&p| p == addr) {
                        list.swap_remove(pos);
                    }
                }
            }
        }
        for &cb in cbs {
            let raw = cb.as_raw() as usize as *mut IcdCommandBuffer;
            if !raw.is_null() {
                let _ = unsafe { Box::from_raw(raw) };
            }
        }
    });
}

#[inline]
pub(crate) unsafe fn cb_ref<'a>(cb: vk::CommandBuffer) -> Option<&'a IcdCommandBuffer> {
    let raw = cb.as_raw() as usize as *const IcdCommandBuffer;
    if raw.is_null() {
        None
    } else {
        // SAFETY: Caller passes valid `IcdCommandBuffer`.
        Some(unsafe { &*raw })
    }
}

unsafe extern "system" fn vk_begin_command_buffer(
    cb: vk::CommandBuffer,
    p_begin_info: *const vk::CommandBufferBeginInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_begin_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `cb` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(cb) }) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let _ = (&cmd.dev, cmd.pool_handle);
        cmd.recorder.lock().begin();
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_end_command_buffer(cb: vk::CommandBuffer) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `cb` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(cb) }) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        cmd.recorder.lock().end()
    })
}

unsafe extern "system" fn vk_reset_command_buffer(
    cb: vk::CommandBuffer,
    _flags: vk::CommandBufferResetFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `cb` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(cb) }) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        cmd.recorder.lock().reset();
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_cmd_bind_pipeline(
    cb: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_bind_pipeline(bind_point, pipeline);
        }
    });
}

unsafe extern "system" fn vk_cmd_bind_descriptor_sets(
    cb: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    first_set: u32,
    descriptor_set_count: u32,
    p_descriptor_sets: *const vk::DescriptorSet,
    dynamic_offset_count: u32,
    p_dynamic_offsets: *const u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` and slices validated by caller per Vulkan spec.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let sets = if descriptor_set_count > 0 && !p_descriptor_sets.is_null() {
                unsafe { slice::from_raw_parts(p_descriptor_sets, descriptor_set_count as usize) }
            } else {
                &[]
            };
            let offsets = if dynamic_offset_count > 0 && !p_dynamic_offsets.is_null() {
                unsafe { slice::from_raw_parts(p_dynamic_offsets, dynamic_offset_count as usize) }
            } else {
                &[]
            };
            cmd.recorder
                .lock()
                .cmd_bind_descriptor_sets(bind_point, layout, first_set, sets, offsets);
        }
    });
}

unsafe extern "system" fn vk_cmd_push_constants(
    cb: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    stage_flags: vk::ShaderStageFlags,
    offset: u32,
    size: u32,
    p_values: *const c_void,
) {
    ffi_guard((), || {
        if size == 0 || p_values.is_null() {
            return;
        }
        // SAFETY: `cb` valid and `p_values` valid for `size` bytes.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let data = unsafe { slice::from_raw_parts(p_values.cast::<u8>(), size as usize) };
            cmd.recorder
                .lock()
                .cmd_push_constants(layout, stage_flags, offset, data);
        }
    });
}

unsafe extern "system" fn vk_cmd_bind_vertex_buffers(
    cb: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const vk::Buffer,
    p_offsets: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        if binding_count == 0 || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        // SAFETY: `cb` valid and caller supplies `binding_count` elements.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let bufs = unsafe { slice::from_raw_parts(p_buffers, binding_count as usize) };
            let offs = unsafe { slice::from_raw_parts(p_offsets, binding_count as usize) };
            cmd.recorder
                .lock()
                .cmd_bind_vertex_buffers(first_binding, bufs, offs);
        }
    });
}

unsafe extern "system" fn vk_cmd_bind_index_buffer(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_bind_index_buffer(buffer, offset, vk::WHOLE_SIZE, index_type);
        }
    });
}

unsafe extern "system" fn vk_cmd_draw(
    cb: vk::CommandBuffer,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_draw(vertex_count, instance_count, first_vertex, first_instance);
        }
    });
}

unsafe extern "system" fn vk_cmd_draw_indexed(
    cb: vk::CommandBuffer,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_draw_indexed(
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_dispatch(cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_dispatch(x, y, z);
        }
    });
}

unsafe extern "system" fn vk_cmd_copy_buffer(
    cb: vk::CommandBuffer,
    src_buffer: vk::Buffer,
    dst_buffer: vk::Buffer,
    region_count: u32,
    p_regions: *const vk::BufferCopy,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` valid and caller supplies `region_count` regions.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<helios_proto::cmd_stream::CmdBufferCopyRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| helios_proto::cmd_stream::CmdBufferCopyRegion {
                        src_offset: r.src_offset,
                        dst_offset: r.dst_offset,
                        size: r.size,
                    })
                    .collect();
            cmd.recorder
                .lock()
                .cmd_copy_buffer(src_buffer, dst_buffer, &regs);
        }
    });
}

unsafe extern "system" fn vk_cmd_fill_buffer(
    cb: vk::CommandBuffer,
    dst_buffer: vk::Buffer,
    dst_offset: vk::DeviceSize,
    size: vk::DeviceSize,
    data: u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_fill_buffer(dst_buffer, dst_offset, size, data);
        }
    });
}

unsafe extern "system" fn vk_cmd_pipeline_barrier(
    cb: vk::CommandBuffer,
    src_stage_mask: vk::PipelineStageFlags,
    dst_stage_mask: vk::PipelineStageFlags,
    dep_flags: vk::DependencyFlags,
    mem_count: u32,
    p_mem: *const vk::MemoryBarrier<'_>,
    buf_count: u32,
    p_buf: *const vk::BufferMemoryBarrier<'_>,
    img_count: u32,
    p_img: *const vk::ImageMemoryBarrier<'_>,
) {
    ffi_guard((), || {
        // SAFETY: `cb` valid and barrier slices match counts.
        let Some(cmd) = (unsafe { cb_ref(cb) }) else {
            return;
        };
        let src_s = src_stage_mask.as_raw() as u64;
        let dst_s = dst_stage_mask.as_raw() as u64;
        let mut mems: Vec<_> = if mem_count > 0 && !p_mem.is_null() {
            unsafe { slice::from_raw_parts(p_mem, mem_count as usize) }
                .iter()
                .map(|m| helios_proto::cmd_stream::CmdMemoryBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: m.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: m.dst_access_mask.as_raw() as u64,
                })
                .collect()
        } else {
            Vec::new()
        };
        let bufs: Vec<_> = if buf_count > 0 && !p_buf.is_null() {
            unsafe { slice::from_raw_parts(p_buf, buf_count as usize) }
                .iter()
                .map(|b| helios_proto::cmd_stream::CmdBufferBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: b.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: b.dst_access_mask.as_raw() as u64,
                    src_queue_family: b.src_queue_family_index,
                    dst_queue_family: b.dst_queue_family_index,
                    buffer: HeliosHandle(b.buffer.as_raw()),
                    offset: b.offset,
                    size: b.size,
                })
                .collect()
        } else {
            Vec::new()
        };
        let imgs: Vec<_> = if img_count > 0 && !p_img.is_null() {
            unsafe { slice::from_raw_parts(p_img, img_count as usize) }
                .iter()
                .map(|i| helios_proto::cmd_stream::CmdImageBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: i.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: i.dst_access_mask.as_raw() as u64,
                    old_layout: i.old_layout.as_raw(),
                    new_layout: i.new_layout.as_raw(),
                    src_queue_family: i.src_queue_family_index,
                    dst_queue_family: i.dst_queue_family_index,
                    image: HeliosHandle(i.image.as_raw()),
                    aspect_mask: i.subresource_range.aspect_mask.as_raw(),
                    base_mip_level: i.subresource_range.base_mip_level,
                    level_count: i.subresource_range.level_count,
                    base_array_layer: i.subresource_range.base_array_layer,
                    layer_count: i.subresource_range.layer_count,
                    _pad: 0,
                })
                .collect()
        } else {
            Vec::new()
        };
        if mems.is_empty() && bufs.is_empty() && imgs.is_empty() {
            mems.push(helios_proto::cmd_stream::CmdMemoryBarrier2Pod {
                src_stage_mask: src_s,
                src_access_mask: 0,
                dst_stage_mask: dst_s,
                dst_access_mask: 0,
            });
        }
        cmd.recorder
            .lock()
            .cmd_pipeline_barrier2(dep_flags.as_raw() as u16, &mems, &bufs, &imgs);
    });
}

unsafe extern "system" fn vk_cmd_pipeline_barrier2(
    cb: vk::CommandBuffer,
    p_dep_info: *const vk::DependencyInfo<'_>,
) {
    ffi_guard((), || {
        if p_dep_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_dep_info` validated non-null.
        let Some(cmd) = (unsafe { cb_ref(cb) }) else {
            return;
        };
        let dep = unsafe { &*p_dep_info };
        let mems: Vec<_> = if dep.memory_barrier_count > 0 && !dep.p_memory_barriers.is_null() {
            unsafe { slice::from_raw_parts(dep.p_memory_barriers, dep.memory_barrier_count as usize) }
                .iter()
                .map(|m| helios_proto::cmd_stream::CmdMemoryBarrier2Pod {
                    src_stage_mask: m.src_stage_mask.as_raw(),
                    src_access_mask: m.src_access_mask.as_raw(),
                    dst_stage_mask: m.dst_stage_mask.as_raw(),
                    dst_access_mask: m.dst_access_mask.as_raw(),
                })
                .collect()
        } else {
            Vec::new()
        };
        let bufs: Vec<_> = if dep.buffer_memory_barrier_count > 0
            && !dep.p_buffer_memory_barriers.is_null()
        {
            unsafe {
                slice::from_raw_parts(
                    dep.p_buffer_memory_barriers,
                    dep.buffer_memory_barrier_count as usize,
                )
            }
            .iter()
            .map(|b| helios_proto::cmd_stream::CmdBufferBarrier2Pod {
                src_stage_mask: b.src_stage_mask.as_raw(),
                src_access_mask: b.src_access_mask.as_raw(),
                dst_stage_mask: b.dst_stage_mask.as_raw(),
                dst_access_mask: b.dst_access_mask.as_raw(),
                src_queue_family: b.src_queue_family_index,
                dst_queue_family: b.dst_queue_family_index,
                buffer: HeliosHandle(b.buffer.as_raw()),
                offset: b.offset,
                size: b.size,
            })
            .collect()
        } else {
            Vec::new()
        };
        let imgs: Vec<_> = if dep.image_memory_barrier_count > 0
            && !dep.p_image_memory_barriers.is_null()
        {
            unsafe {
                slice::from_raw_parts(
                    dep.p_image_memory_barriers,
                    dep.image_memory_barrier_count as usize,
                )
            }
            .iter()
            .map(|i| helios_proto::cmd_stream::CmdImageBarrier2Pod {
                src_stage_mask: i.src_stage_mask.as_raw(),
                src_access_mask: i.src_access_mask.as_raw(),
                dst_stage_mask: i.dst_stage_mask.as_raw(),
                dst_access_mask: i.dst_access_mask.as_raw(),
                old_layout: i.old_layout.as_raw(),
                new_layout: i.new_layout.as_raw(),
                src_queue_family: i.src_queue_family_index,
                dst_queue_family: i.dst_queue_family_index,
                image: HeliosHandle(i.image.as_raw()),
                aspect_mask: i.subresource_range.aspect_mask.as_raw(),
                base_mip_level: i.subresource_range.base_mip_level,
                level_count: i.subresource_range.level_count,
                base_array_layer: i.subresource_range.base_array_layer,
                layer_count: i.subresource_range.layer_count,
                _pad: 0,
            })
            .collect()
        } else {
            Vec::new()
        };
        cmd.recorder
            .lock()
            .cmd_pipeline_barrier2(dep.dependency_flags.as_raw() as u16, &mems, &bufs, &imgs);
    });
}

unsafe extern "system" fn vk_cmd_set_viewport(
    cb: vk::CommandBuffer,
    first: u32,
    count: u32,
    p_viewports: *const vk::Viewport,
) {
    ffi_guard((), || {
        if count == 0 || p_viewports.is_null() {
            return;
        }
        // SAFETY: `cb` valid and caller supplies `count` viewports.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let vps = unsafe { slice::from_raw_parts(p_viewports, count as usize) };
            cmd.recorder.lock().cmd_set_viewports(first, vps);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_scissor(
    cb: vk::CommandBuffer,
    first: u32,
    count: u32,
    p_scissors: *const vk::Rect2D,
) {
    ffi_guard((), || {
        if count == 0 || p_scissors.is_null() {
            return;
        }
        // SAFETY: `cb` valid and caller supplies `count` scissors.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let scs = unsafe { slice::from_raw_parts(p_scissors, count as usize) };
            cmd.recorder.lock().cmd_set_scissors(first, scs);
        }
    });
}

unsafe extern "system" fn vk_cmd_begin_rendering(
    cb: vk::CommandBuffer,
    p_rendering_info: *const vk::RenderingInfo<'_>,
) {
    ffi_guard((), || {
        if p_rendering_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_rendering_info` checked non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let ri = unsafe { &*p_rendering_info };
            let cvt_att = |a: &vk::RenderingAttachmentInfo<'_>| {
                helios_proto::cmd_stream::CmdRenderingAttachmentPod {
                    image_view: HeliosHandle(a.image_view.as_raw()),
                    resolve_image_view: HeliosHandle(a.resolve_image_view.as_raw()),
                    image_layout: a.image_layout.as_raw(),
                    resolve_mode: a.resolve_mode.as_raw(),
                    resolve_image_layout: a.resolve_image_layout.as_raw(),
                    load_op: a.load_op.as_raw(),
                    store_op: a.store_op.as_raw(),
                    _pad: 0,
                    clear_value: cmd_recorder::clear_value_to_pod(&a.clear_value),
                }
            };
            let color_atts: Vec<_> =
                if ri.color_attachment_count > 0 && !ri.p_color_attachments.is_null() {
                    unsafe {
                        slice::from_raw_parts(
                            ri.p_color_attachments,
                            ri.color_attachment_count as usize,
                        )
                    }
                    .iter()
                    .map(cvt_att)
                    .collect()
                } else {
                    Vec::new()
                };
            let depth_att = if !ri.p_depth_attachment.is_null() {
                Some(cvt_att(unsafe { &*ri.p_depth_attachment }))
            } else {
                None
            };
            let stencil_att = if !ri.p_stencil_attachment.is_null() {
                Some(cvt_att(unsafe { &*ri.p_stencil_attachment }))
            } else {
                None
            };
            cmd.recorder.lock().cmd_begin_rendering(
                ri.flags.as_raw(),
                ri.render_area,
                ri.layer_count,
                ri.view_mask,
                &color_atts,
                depth_att,
                stencil_att,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_end_rendering(cb: vk::CommandBuffer) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_end_rendering();
        }
    });
}

unsafe extern "system" fn vk_cmd_write_timestamp2(
    cb: vk::CommandBuffer,
    stage: vk::PipelineStageFlags2,
    query_pool: vk::QueryPool,
    query: u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_write_timestamp2(stage, query_pool, query);
        }
    });
}

unsafe extern "system" fn vk_cmd_execute_commands(
    cb: vk::CommandBuffer,
    count: u32,
    p_command_buffers: *const vk::CommandBuffer,
) {
    ffi_guard((), || {
        if count == 0 || p_command_buffers.is_null() {
            return;
        }
        // SAFETY: `cb` and secondary command buffers validated non-null.
        let Some(pri) = (unsafe { cb_ref(cb) }) else {
            return;
        };
        let secs = unsafe { slice::from_raw_parts(p_command_buffers, count as usize) };
        let mut pri_rec = pri.recorder.lock();
        for &sec in secs {
            if sec == cb {
                continue;
            }
            if let Some(sec_cb) = unsafe { cb_ref(sec) } {
                let sec_rec = sec_cb.recorder.lock();
                let bytes = sec_rec.finalized_bytes.clone();
                pri_rec
                    .gpu_write_ranges
                    .extend_from_slice(&sec_rec.gpu_write_ranges);
                pri_rec.has_compute_dispatch |= sec_rec.has_compute_dispatch;
                drop(sec_rec);
                let _ = pri_rec.cmd_execute_secondary(&bytes);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Integration & FFI Safety Tests (including live in-process `helios-shm` host!)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use helios_proto::opcodes::{
        OP_CTRL_CREATE_CONTEXT, OP_VK_CREATE_DEVICE, OP_WSI_CREATE_SWAPCHAIN, OP_WSI_PRESENT,
    };
    use helios_proto::present::WsiCreateSwapchainResp;
    use helios_proto::vulkan::{
        BufferMemoryReqEntry, MemoryHeapSnapshot, MemoryTypeSnapshot, QueueFamilySnapshot,
    };
    use helios_shm::layout::{
        FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS,
        ShmLayoutConfig,
    };
    use helios_shm::region::{ShmGuestSession, ShmHostSession, ShmRegion};
    use std::thread;

    #[test]
    fn ffi_guard_null_pointers_and_loader_negotiation() {
        let mut ver = 7u32;
        // SAFETY: Valid pointer to stack `u32`.
        assert_eq!(
            unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(&mut ver) },
            vk::Result::SUCCESS
        );
        assert_eq!(ver, 7);

        let mut old_ver = 4u32;
        assert_eq!(
            unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(&mut old_ver) },
            vk::Result::ERROR_INCOMPATIBLE_DRIVER
        );
        assert_eq!(
            unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(ptr::null_mut()) },
            vk::Result::ERROR_INITIALIZATION_FAILED
        );
        assert!(unsafe { vk_icdGetInstanceProcAddr(vk::Instance::null(), ptr::null()) }.is_none());
        assert!(unsafe {
            vk_icdGetInstanceProcAddr(vk::Instance::null(), c"vkCreateInstance".as_ptr())
        }
        .is_some());

        // Null pointer guards must never panic or UB.
        assert_eq!(
            unsafe { vk_create_instance(ptr::null(), ptr::null(), ptr::null_mut()) },
            vk::Result::ERROR_INITIALIZATION_FAILED
        );
        assert_eq!(
            unsafe { vk_create_buffer(vk::Device::null(), ptr::null(), ptr::null(), ptr::null_mut()) },
            vk::Result::ERROR_DEVICE_LOST
        );
        unsafe { vk_destroy_instance(vk::Instance::null(), ptr::null()) };
        unsafe { vk_destroy_device(vk::Device::null(), ptr::null()) };
    }

    #[test]
    fn device_slot_never_allocates_zero_and_pnext_guards_cycles() {
        // C1 fix: verify device_slot wraps 255 -> 1 and never returns 0.
        for _ in 0..300 {
            let slot = alloc_device_slot();
            assert_ne!(slot, 0, "device_slot must stay in 1..=255");
        }

        // H4 fix: cyclic pNext chain must terminate safely at MAX_PNEXT_NODES instead of hanging.
        let mut node = vk::BaseInStructure {
            s_type: vk::StructureType::APPLICATION_INFO,
            p_next: ptr::null(),
            _marker: core::marker::PhantomData,
        };
        node.p_next = (&node as *const vk::BaseInStructure<'_>).cast();
        // SAFETY: Valid self-referential test node checking cycle cap.
        let found = unsafe {
            find_pnext_const::<vk::TimelineSemaphoreSubmitInfo<'_>>(
                (&node as *const vk::BaseInStructure<'_>).cast::<c_void>(),
                vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO,
            )
        };
        assert!(found.is_none());

        // C7 fix: verify all core Vulkan 1.3 device entrypoints resolve non-null.
        for name in [
            "vkCreateImageView",
            "vkCreateBufferView",
            "vkCreateSampler",
            "vkGetImageSubresourceLayout",
            "vkCreateDescriptorSetLayout",
            "vkCreateDescriptorPool",
            "vkResetDescriptorPool",
            "vkAllocateDescriptorSets",
            "vkFreeDescriptorSets",
            "vkUpdateDescriptorSets",
            "vkCreatePipelineLayout",
            "vkCreatePipelineCache",
            "vkGetPipelineCacheData",
            "vkMergePipelineCaches",
            "vkCreateGraphicsPipelines",
            "vkCreateComputePipelines",
            "vkDestroyPipeline",
            "vkCreateRenderPass",
            "vkCreateRenderPass2",
            "vkCreateFramebuffer",
            "vkCreateQueryPool",
            "vkResetQueryPool",
            "vkGetQueryPoolResults",
            "vkCreateEvent",
            "vkSetEvent",
            "vkResetEvent",
            "vkGetEventStatus",
            "vkSignalSemaphore",
            "vkWaitSemaphores",
            "vkGetBufferDeviceAddress",
            "vkCmdBeginRenderPass",
            "vkCmdBeginRenderPass2",
            "vkCmdCopyImage",
            "vkCmdCopyBufferToImage",
            "vkCmdCopyImageToBuffer",
            "vkCmdBlitImage",
            "vkCmdResolveImage",
            "vkCmdClearColorImage",
            "vkCmdClearAttachments",
            "vkCmdUpdateBuffer",
            "vkCmdDrawIndirect",
            "vkCmdDrawIndexedIndirect",
            "vkCmdDispatchIndirect",
            "vkCmdPushDescriptorSetKHR",
            "vkCmdBeginQuery",
            "vkCmdEndQuery",
            "vkCmdResetQueryPool",
            "vkCmdSetBlendConstants",
            "vkCmdSetCullMode",
            "vkCmdSetPolygonModeEXT",
        ] {
            assert!(
                !resolve_device_proc_addr(name).is_null(),
                "missing Vulkan 1.3 entrypoint {name}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn end_to_end_shm_icd_async_compute_fence_epoch_and_wsi() {
        // Spin up a real `ShmHostSession` + `ShmGuestSession` over a 32 MiB memfd
        // (16 MiB+ COHERENT_SHM heap -> 1 x 16 MiB super-slab!).
        let mut cfg = ShmLayoutConfig::compact_for_testing(2);
        cfg.total_shm_size = 32 * 1024 * 1024;
        cfg.host_features =
            FEAT_COHERENT_SHM | FEAT_BULK_ARENA | FEAT_MULTI_QUEUE | FEAT_TIMELINE_SLOTS;
        let region = ShmRegion::create_memfd("helios-icd-e2e", cfg.total_shm_size).unwrap();
        let guest_region = region.clone();

        let mut host = ShmHostSession::init(region, cfg).unwrap();
        let host_thread = thread::spawn(move || {
            let _ = host
                .wait_guest_handshake(Duration::from_secs(3))
                .expect("handshake");
            let mut ch0 = host.take_queue_channel(0, None).unwrap();
            let mut ch1 = host.take_queue_channel(1, None).unwrap();
            let mut raw = Vec::new();
            let mut fence_slots: HashMap<u64, u16> = HashMap::new();
            let mut stop = false;
            while !stop {
                for ch in [&mut ch0, &mut ch1] {
                    while let Ok(Some(hdr)) = ch.cmd_rx.try_pop(&mut raw) {
                        let body = &raw[helios_shm::HeliosPacketHeader::SIZE..];
                        match hdr.opcode {
                            OP_CTRL_CREATE_CONTEXT => {
                                let snap = PhysicalDeviceSnapshot {
                                    api_version: vk::make_api_version(0, 1, 3, 296),
                                    vendor_id: 0x10DE,
                                    device_id: 0x2231,
                                    device_type: vk::PhysicalDeviceType::DISCRETE_GPU.as_raw(),
                                    device_name: "Helios Mock RTX A5000".to_owned(),
                                    driver_name: "Helios".to_owned(),
                                    driver_info: "0.1.0".to_owned(),
                                    coherent_shm_enabled: true,
                                    coherent_shm_memory_type_index: 0,
                                    robustness2_enabled: true,
                                    queue_families: vec![QueueFamilySnapshot {
                                        queue_flags: (vk::QueueFlags::GRAPHICS
                                            | vk::QueueFlags::COMPUTE
                                            | vk::QueueFlags::TRANSFER)
                                            .as_raw(),
                                        queue_count: 1,
                                        timestamp_valid_bits: 64,
                                        min_image_transfer_granularity: [1, 1, 1],
                                    }],
                                    memory_types: vec![MemoryTypeSnapshot {
                                        property_flags: (vk::MemoryPropertyFlags::HOST_VISIBLE
                                            | vk::MemoryPropertyFlags::HOST_COHERENT)
                                            .as_raw(),
                                        heap_index: 0,
                                    }],
                                    memory_heaps: vec![MemoryHeapSnapshot {
                                        size: 8 * 1024 * 1024 * 1024,
                                        flags: vk::MemoryHeapFlags::DEVICE_LOCAL.as_raw(),
                                    }],
                                    ..Default::default()
                                };
                                // Publish live VRAM telemetry into HostStatusBlock CL1
                                host.status_block().mirror_vram_telemetry(
                                    512 * 1024 * 1024,
                                    2 * 1024 * 1024 * 1024,
                                    4 * 1024 * 1024 * 1024,
                                    0,
                                    1,
                                );
                                let mut w = BinWriter::with_capacity(512);
                                CreateContextResp {
                                    context_id: 42,
                                    snapshot: snap,
                                }
                                .encode(&mut w)
                                .unwrap();
                                ch.comp_tx
                                    .push_blocking(hdr.opcode, 0, hdr.seq_id, 42, w.as_slice(), None)
                                    .unwrap();
                            }
                            OP_VK_CREATE_DEVICE => {
                                let table = BufferMemoryReqTable {
                                    entries: vec![BufferMemoryReqEntry {
                                        usage_mask: vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
                                            | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
                                        alignment: 256,
                                        size_granularity: 256,
                                        memory_type_bits: 0x1,
                                        sync_fallback: false,
                                    }],
                                    max_coherent_buffer_alignment: 256,
                                    min_memory_map_alignment: 64,
                                };
                                let mut w = BinWriter::with_capacity(128);
                                CreateDeviceResp {
                                    vk_result: 0,
                                    coherent_shm_active: true,
                                    super_slab_size: 16 * 1024 * 1024,
                                    super_slab_count: 1,
                                    bda_active: false,
                                    buffer_req_table: table,
                                }
                                .encode(&mut w)
                                .unwrap();
                                ch.comp_tx
                                    .push_blocking(hdr.opcode, 0, hdr.seq_id, 42, w.as_slice(), None)
                                    .unwrap();
                            }
                            OP_VK_CREATE_FENCE => {
                                let mut r = BinReader::new(body);
                                let req = CreateFenceReq::decode(&mut r).unwrap();
                                fence_slots.insert(req.fence_handle.raw(), req.sync_slot_idx);
                            }
                            OP_VK_QUEUE_SUBMIT2 => {
                                let mut r = BinReader::new(body);
                                let req = QueueSubmit2Req::decode(&mut r).unwrap();
                                if let Some(&slot) = fence_slots.get(&req.fence_handle.raw()) {
                                    host.status_block()
                                        .write_sync_slot(slot, req.fence_signal_epoch);
                                }
                            }
                            OP_WSI_CREATE_SWAPCHAIN => {
                                let mut w = BinWriter::with_capacity(32);
                                WsiCreateSwapchainResp {
                                    vk_result: 0,
                                    timeline_sync_slot: 400,
                                    present_id_sync_slot: 401,
                                    image_count: 3,
                                }
                                .encode(&mut w);
                                ch.comp_tx
                                    .push_blocking(hdr.opcode, 0, hdr.seq_id, 42, w.as_slice(), None)
                                    .unwrap();
                            }
                            OP_WSI_PRESENT => {
                                // Simulate zero-copy encoder completing frame 1 (`signal = 2`)
                                host.status_block().write_sync_slot(400, 2);
                                host.status_block().write_sync_slot(401, 1);
                            }
                            OP_VK_DESTROY_DEVICE => {
                                let mut w = BinWriter::with_capacity(8);
                                VkResultResp { vk_result: 0 }.encode(&mut w);
                                ch.comp_tx
                                    .push_blocking(hdr.opcode, 0, hdr.seq_id, 42, w.as_slice(), None)
                                    .unwrap();
                            }
                            OP_CTRL_DESTROY_CONTEXT => {
                                stop = true;
                            }
                            _ => {}
                        }
                        ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                    }
                }
                thread::sleep(Duration::from_micros(50));
            }
        });

        let guest = ShmGuestSession::attach(
            guest_region,
            FEAT_COHERENT_SHM | FEAT_BULK_ARENA | FEAT_MULTI_QUEUE | FEAT_TIMELINE_SLOTS,
            2,
            Duration::from_secs(3),
        )
        .unwrap();
        let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
        let instance = create_instance_with_transport(transport, "icd-e2e", vk::API_VERSION_1_3)
            .expect("create_instance");

        // Enumerate physical device & verify live CL1 VRAM budget
        let mut pdev_count = 1u32;
        let mut pdev = vk::PhysicalDevice::null();
        assert_eq!(
            unsafe { vk_enumerate_physical_devices(instance, &mut pdev_count, &mut pdev) },
            vk::Result::SUCCESS
        );
        assert_eq!(pdev_count, 1);

        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mp2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { vk_get_physical_device_memory_properties2(pdev, &mut mp2) };
        assert_eq!(budget.heap_usage[0], 512 * 1024 * 1024);
        assert_eq!(budget.heap_budget[0], 2 * 1024 * 1024 * 1024);

        // Create device
        let dci = vk::DeviceCreateInfo::default();
        let mut device = vk::Device::null();
        assert_eq!(
            unsafe { vk_create_device(pdev, &dci, ptr::null(), &mut device) },
            vk::Result::SUCCESS
        );
        let mut queue = vk::Queue::null();
        unsafe { vk_get_device_queue(device, 0, 0, &mut queue) };
        assert_ne!(queue, vk::Queue::null());

        // Zero-copy COHERENT_SHM memory + local BufferMemoryReqTable lookup
        let bci = vk::BufferCreateInfo::default()
            .size(1024)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
        let mut buf = vk::Buffer::null();
        assert_eq!(
            unsafe { vk_create_buffer(device, &bci, ptr::null(), &mut buf) },
            vk::Result::SUCCESS
        );
        let mut reqs = vk::MemoryRequirements::default();
        unsafe { vk_get_buffer_memory_requirements(device, buf, &mut reqs) };
        assert_eq!(reqs.size, 1024);
        assert_eq!(reqs.alignment, 256);

        let mai = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(0);
        let mut mem = vk::DeviceMemory::null();
        assert_eq!(
            unsafe { vk_allocate_memory(device, &mai, ptr::null(), &mut mem) },
            vk::Result::SUCCESS
        );
        let mut mapped: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { vk_map_memory(device, mem, 0, reqs.size, vk::MemoryMapFlags::empty(), &mut mapped) },
            vk::Result::SUCCESS
        );
        assert!(!mapped.is_null());
        unsafe { vk_unmap_memory(device, mem) };
        assert_eq!(
            unsafe { vk_bind_buffer_memory(device, buf, mem, 0) },
            vk::Result::SUCCESS
        );

        // Fence monotonic epoch + async QueueSubmit2 + ~15 ns SHM fence completion
        let fci = vk::FenceCreateInfo::default();
        let mut fence = vk::Fence::null();
        assert_eq!(
            unsafe { vk_create_fence(device, &fci, ptr::null(), &mut fence) },
            vk::Result::SUCCESS
        );
        assert_eq!(unsafe { vk_reset_fences(device, 1, &fence) }, vk::Result::SUCCESS);
        let mut pool = vk::CommandPool::null();
        let cpci = vk::CommandPoolCreateInfo::default();
        assert_eq!(
            unsafe { vk_create_command_pool(device, &cpci, ptr::null(), &mut pool) },
            vk::Result::SUCCESS
        );
        let cbai = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let mut cb = vk::CommandBuffer::null();
        assert_eq!(
            unsafe { vk_allocate_command_buffers(device, &cbai, &mut cb) },
            vk::Result::SUCCESS
        );
        let cbbi = vk::CommandBufferBeginInfo::default();
        assert_eq!(unsafe { vk_begin_command_buffer(cb, &cbbi) }, vk::Result::SUCCESS);
        unsafe { vk_cmd_dispatch(cb, 8, 1, 1) };
        assert_eq!(unsafe { vk_end_command_buffer(cb) }, vk::Result::SUCCESS);

        let si = vk::SubmitInfo::default().command_buffers(core::slice::from_ref(&cb));
        assert_eq!(unsafe { vk_queue_submit(queue, 1, &si, fence) }, vk::Result::SUCCESS);
        // Wait for host to mirror monotonic `fence_epoch == 2` into `HostStatusBlock::sync_slots`!
        let start = Instant::now();
        while unsafe { vk_get_fence_status(device, fence) } == vk::Result::NOT_READY {
            assert!(start.elapsed() < Duration::from_secs(2), "fence timed out");
            thread::sleep(Duration::from_micros(100));
        }
        assert_eq!(unsafe { vk_get_fence_status(device, fence) }, vk::Result::SUCCESS);

        // Headless Zero-Copy Swapchain + Acquire + Present + WaitForPresent
        let create_surface = wsi::get_instance_proc_addr("vkCreateHeadlessSurfaceEXT");
        let create_sc = wsi::get_device_proc_addr("vkCreateSwapchainKHR");
        let acq = wsi::get_device_proc_addr("vkAcquireNextImageKHR");
        let pres = wsi::get_device_proc_addr("vkQueuePresentKHR");
        let wait_p = wsi::get_device_proc_addr("vkWaitForPresentKHR");
        let dest_sc = wsi::get_device_proc_addr("vkDestroySwapchainKHR");
        let dest_surf = wsi::get_instance_proc_addr("vkDestroySurfaceKHR");
        assert!(!create_surface.is_null() && !create_sc.is_null() && !wait_p.is_null());

        type CreateHeadlessFn = unsafe extern "system" fn(
            vk::Instance,
            *const vk::HeadlessSurfaceCreateInfoEXT<'_>,
            *const vk::AllocationCallbacks<'_>,
            *mut vk::SurfaceKHR,
        ) -> vk::Result;
        type CreateScFn = unsafe extern "system" fn(
            vk::Device,
            *const vk::SwapchainCreateInfoKHR<'_>,
            *const vk::AllocationCallbacks<'_>,
            *mut vk::SwapchainKHR,
        ) -> vk::Result;
        type AcqFn = unsafe extern "system" fn(
            vk::Device,
            vk::SwapchainKHR,
            u64,
            vk::Semaphore,
            vk::Fence,
            *mut u32,
        ) -> vk::Result;
        type PresFn =
            unsafe extern "system" fn(vk::Queue, *const vk::PresentInfoKHR<'_>) -> vk::Result;
        type WaitPFn =
            unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, u64, u64) -> vk::Result;
        type DestScFn = unsafe extern "system" fn(
            vk::Device,
            vk::SwapchainKHR,
            *const vk::AllocationCallbacks<'_>,
        );
        type DestSurfFn = unsafe extern "system" fn(
            vk::Instance,
            vk::SurfaceKHR,
            *const vk::AllocationCallbacks<'_>,
        );

        let mut surf = vk::SurfaceKHR::null();
        let hci = vk::HeadlessSurfaceCreateInfoEXT::default();
        assert_eq!(
            unsafe {
                std::mem::transmute::<*mut c_void, CreateHeadlessFn>(create_surface)(
                    instance,
                    &hci,
                    ptr::null(),
                    &mut surf,
                )
            },
            vk::Result::SUCCESS
        );
        let mut sc = vk::SwapchainKHR::null();
        let scci = vk::SwapchainCreateInfoKHR::default()
            .surface(surf)
            .min_image_count(3)
            .image_format(vk::Format::B8G8R8A8_SRGB)
            .image_extent(vk::Extent2D {
                width: 1920,
                height: 1080,
            })
            .present_mode(vk::PresentModeKHR::FIFO);
        assert_eq!(
            unsafe {
                std::mem::transmute::<*mut c_void, CreateScFn>(create_sc)(
                    device,
                    &scci,
                    ptr::null(),
                    &mut sc,
                )
            },
            vk::Result::SUCCESS
        );
        let mut img_idx = u32::MAX;
        assert_eq!(
            unsafe {
                std::mem::transmute::<*mut c_void, AcqFn>(acq)(
                    device,
                    sc,
                    u64::MAX,
                    vk::Semaphore::null(),
                    vk::Fence::null(),
                    &mut img_idx,
                )
            },
            vk::Result::SUCCESS
        );
        assert_eq!(img_idx, 0);

        let pids = [1u64];
        let pid_info = vk::PresentIdKHR::default().present_ids(&pids);
        let scs = [sc];
        let idxs = [img_idx];
        let mut pi = vk::PresentInfoKHR::default()
            .swapchains(&scs)
            .image_indices(&idxs);
        pi.p_next = (&pid_info as *const vk::PresentIdKHR<'_>).cast::<c_void>();
        assert_eq!(
            unsafe { std::mem::transmute::<*mut c_void, PresFn>(pres)(queue, &pi) },
            vk::Result::SUCCESS
        );
        assert_eq!(
            unsafe {
                std::mem::transmute::<*mut c_void, WaitPFn>(wait_p)(
                    device,
                    sc,
                    1,
                    Duration::from_secs(2).as_nanos() as u64,
                )
            },
            vk::Result::SUCCESS
        );

        // Clean teardown
        unsafe {
            std::mem::transmute::<*mut c_void, DestScFn>(dest_sc)(device, sc, ptr::null());
            std::mem::transmute::<*mut c_void, DestSurfFn>(dest_surf)(instance, surf, ptr::null());
            vk_free_command_buffers(device, pool, 1, &cb);
            vk_destroy_command_pool(device, pool, ptr::null());
            vk_destroy_fence(device, fence, ptr::null());
            vk_destroy_buffer(device, buf, ptr::null());
            vk_free_memory(device, mem, ptr::null());
            vk_destroy_device(device, ptr::null());
            vk_destroy_instance(instance, ptr::null());
        }
        host_thread.join().expect("host thread clean exit");
    }

    #[test]
    fn vk13_core_sparse_procs_and_descriptor_indexing_entry_points_resolve() {
        // vkd3d-proton 3.2+ aborts device init if any core Vulkan 1.0-1.3 sparse proc returns NULL.
        for name in [
            "vkGetImageSparseMemoryRequirements",
            "vkGetImageSparseMemoryRequirements2",
            "vkGetImageSparseMemoryRequirements2KHR",
            "vkGetDeviceImageSparseMemoryRequirements",
            "vkGetDeviceImageSparseMemoryRequirementsKHR",
            "vkQueueBindSparse",
        ] {
            let p = vk13::get_device_proc_addr(name);
            assert!(!p.is_null(), "core Vulkan 1.0-1.3 sparse proc {name} must resolve non-NULL");
        }
    }
}
