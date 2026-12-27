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
use handles::{BufferMeta, DeviceHandleTable, FenceState, ImageMeta, OriginStamp};
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::handle::{HandleType, HeliosHandle};
use helios_proto::opcodes::{
    OP_CTRL_CREATE_CONTEXT, OP_CTRL_DESTROY_CONTEXT, OP_VK_ALLOCATE_MEMORY,
    OP_VK_BIND_BUFFER_MEMORY2, OP_VK_BIND_IMAGE_MEMORY2, OP_VK_CREATE_BUFFER, OP_VK_CREATE_DEVICE,
    OP_VK_CREATE_FENCE, OP_VK_CREATE_IMAGE, OP_VK_CREATE_SEMAPHORE, OP_VK_CREATE_SHADER_MODULE,
    OP_VK_DESTROY_BUFFER, OP_VK_DESTROY_DEVICE, OP_VK_DESTROY_FENCE, OP_VK_DESTROY_IMAGE,
    OP_VK_DESTROY_SHADER_MODULE, OP_VK_DEVICE_WAIT_IDLE, OP_VK_FREE_MEMORY,
    OP_VK_GET_BUFFER_MEM_REQS, OP_VK_GET_CALIBRATEABLE_TIME_DOMAINS, OP_VK_GET_FENCE_STATUS,
    OP_VK_GET_IMAGE_MEM_REQS, OP_VK_GET_SEMAPHORE_COUNTER, OP_VK_GET_SPARSE_IMAGE_FORMAT_PROPS,
    OP_VK_QUEUE_SUBMIT2, OP_VK_QUEUE_WAIT_IDLE, OP_VK_READ_MEMORY_RANGE, OP_VK_REGISTER_SHM_MEMORY,
    OP_VK_RESET_FENCES, OP_VK_WAIT_FOR_FENCES, OP_VK_WRITE_MEMORY_RANGE,
};
#[cfg(test)]
use helios_proto::vulkan::QueueSubmit2Req;
use helios_proto::vulkan::{
    eds3_bit, f10_bit, f11_bit, f12_bit, f13_bit, AllocateMemoryReq, BindMemoryBatchReq,
    BindMemoryEntry, BufferMemoryReqTable, CreateBufferReq, CreateContextReq, CreateContextResp,
    CreateDeviceReq, CreateDeviceResp, CreateFenceReq, CreateImageReq, CreateSemaphoreReq,
    CreateShaderModuleReq, DestroyHandleReq, GetCalibrateableTimeDomainsResp,
    GetSparseImageFormatPropsReq, GetSparseImageFormatPropsResp, MemoryRequirementsResp,
    PhysicalDeviceSnapshot, ReadMemoryRangeReq, ReadMemoryRangeResp, RegisterShmMemoryReq,
    ResetFencesReq, SemaphoreSubmitDesc, VkResultResp, WaitForFencesReq,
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
pub(crate) static NEXT_DEVICE_SLOT: AtomicU8 = AtomicU8::new(1);

/// Live device-slot occupancy bitmap (`bit 0` is reserved; bits `1..=255` track active `VkDevice`s).
pub(crate) static ACTIVE_DEVICE_SLOTS: Mutex<[u64; 4]> = Mutex::new([1, 0, 0, 0]);

pub(crate) fn alloc_device_slot() -> u8 {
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

pub(crate) fn try_alloc_device_slot() -> Option<u8> {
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

pub(crate) fn free_device_slot(slot: u8) {
    if slot == 0 {
        return;
    }
    let mut bitmap = ACTIVE_DEVICE_SLOTS.lock();
    let word = (slot / 64) as usize;
    let bit = 1u64 << (slot % 64);
    bitmap[word] &= !bit;
}

/// Hard cycle-guard bound for Vulkan `pNext` linked-list traversal (H4 fix).
pub(crate) const MAX_PNEXT_NODES: usize = 64;

/// Pins `helios_vk_icd.dll` in the current Windows process so LunarG `vulkan-1.dll`'s
/// `FreeLibrary` on `vkDestroyInstance` cannot unmap code still executing on process-lifetime
/// singleton ICD threads (`helios-hang-wd`, `helios-shm-rd-*`), preventing `0xC0000005`
/// `helios_vk_icd.dll_unloaded` crashes on process teardown.
#[cfg(target_os = "windows")]
pub(crate) fn pin_icd_module_on_windows() {
    static PINNED: std::sync::Once = std::sync::Once::new();
    PINNED.call_once(|| {
        const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 0x0000_0001;
        const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
        extern "system" {
            fn GetModuleHandleExW(
                dw_flags: u32,
                lp_module_name: *const c_void,
                ph_module: *mut *mut c_void,
            ) -> i32;
        }
        let mut module: *mut c_void = ptr::null_mut();
        // SAFETY: Passing our own function address with `FROM_ADDRESS | PIN` pins this DLL
        // in process memory for the lifetime of the process.
        unsafe {
            let _ = GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                pin_icd_module_on_windows as *const () as *const c_void,
                &mut module,
            );
        }
    });
}

#[cfg(not(target_os = "windows"))]
#[inline]
pub(crate) fn pin_icd_module_on_windows() {}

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

pub(crate) fn write_vk_cstr(dst: &mut [c_char], src: &str) {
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

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ImageReqCacheKey {
    pub flags: u32,
    pub image_type: i32,
    pub format: i32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub tiling: i32,
    pub usage: u32,
    pub stencil_usage: u32,
    pub view_formats: Vec<i32>,
}

impl ImageReqCacheKey {
    pub(crate) fn from_create_image_req(req: &CreateImageReq) -> Self {
        Self {
            flags: req.flags,
            image_type: req.image_type,
            format: req.format,
            width: req.width,
            height: req.height,
            depth: req.depth,
            mip_levels: req.mip_levels,
            array_layers: req.array_layers,
            samples: req.samples,
            tiling: req.tiling,
            usage: req.usage,
            stencil_usage: req.stencil_usage,
            view_formats: req.view_formats.clone(),
        }
    }
}

pub(crate) type SparseFormatKey = (i32, i32, u32);
pub(crate) type SparseQueryKey = (i32, i32, u32, u32, i32);

pub(crate) fn build_sparse_format_map(
    snapshot: &PhysicalDeviceSnapshot,
) -> HashMap<SparseFormatKey, Vec<vk::SparseImageFormatProperties>> {
    let mut map = HashMap::with_capacity(snapshot.sparse_image_format_properties.len());
    for entry in &snapshot.sparse_image_format_properties {
        let props = entry
            .properties
            .iter()
            .map(|p| vk::SparseImageFormatProperties {
                aspect_mask: vk::ImageAspectFlags::from_raw(p.aspect_mask),
                image_granularity: vk::Extent3D {
                    width: p.image_granularity[0],
                    height: p.image_granularity[1],
                    depth: p.image_granularity[2],
                },
                flags: vk::SparseImageFormatFlags::from_raw(p.flags),
            })
            .collect();
        map.insert((entry.format, entry.image_type, entry.samples), props);
    }
    map
}

#[repr(C)]
pub struct IcdPhysicalDevice {
    pub loader_magic: usize,
    transport: Arc<TransportClient>,
    context_id: u64,
    physical_device_index: u32,
    snapshot: PhysicalDeviceSnapshot,
    /// Full 64-bit `VkFormatFeatureFlags2` `(linear, optimal, buffer)` per `VkFormat`.
    format_map: HashMap<i32, (u64, u64, u64)>,
    /// Pre-probed Class A sparse image format properties keyed by `(format, image_type, samples)`
    /// for `VK_IMAGE_TILING_OPTIMAL`.
    sparse_format_map: HashMap<SparseFormatKey, Vec<vk::SparseImageFormatProperties>>,
    /// Fallback memo cache for exotic sparse format queries outside the pre-probed domain.
    sparse_query_cache: Mutex<HashMap<SparseQueryKey, Vec<vk::SparseImageFormatProperties>>>,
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
    pub(crate) device_image_mem_reqs_cache:
        Mutex<HashMap<ImageReqCacheKey, vk::MemoryRequirements>>,
    pub(crate) device_image_sparse_reqs_cache:
        Mutex<HashMap<ImageReqCacheKey, Vec<vk::SparseImageMemoryRequirements>>>,
    pub(crate) image_sparse_reqs_cache: Mutex<HashMap<u64, Vec<vk::SparseImageMemoryRequirements>>>,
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
    pub(crate) dev: Arc<IcdDeviceInner>,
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
pub(crate) unsafe fn queue_ref_from_vk(
    queue: vk::Queue,
) -> Option<(Arc<IcdDeviceInner>, u32, u32)> {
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
    let resp =
        CreateContextResp::decode(&mut r).map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;

    let mut format_map = HashMap::with_capacity(resp.snapshot.format_properties.len());
    for fp in &resp.snapshot.format_properties {
        format_map.insert(
            fp.format,
            (
                fp.linear_tiling_features,
                fp.optimal_tiling_features,
                fp.buffer_features,
            ),
        );
    }

    let sparse_format_map = build_sparse_format_map(&resp.snapshot);

    let pdev = Box::new(IcdPhysicalDevice {
        loader_magic: ICD_LOADER_MAGIC,
        transport: transport.clone(),
        context_id: resp.context_id,
        physical_device_index: 0,
        snapshot: resp.snapshot,
        format_map,
        sparse_format_map,
        sparse_query_cache: Mutex::new(HashMap::new()),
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

/// Derives a deterministic, positive WDDM-compatible 8-byte `deviceLUID` from `device_uuid`.
///
/// Windows `AllocateLocallyUniqueId` produces `HighPart = 0` and a positive non-zero `LowPart`
/// (bit 31 clear in both halves so the signed 64-bit `(HighPart << 32) | LowPart` is strictly > 0).
/// Mixes all 16 UUID bytes via rotated XOR before masking to 31 bits so multi-GPU UUIDs that
/// differ only in upper words remain collision-free, and maps 0 to 1.
#[inline]
pub(crate) fn device_luid_from_uuid(device_uuid: &[u8; 16]) -> [u8; 8] {
    let w0 = u32::from_le_bytes([
        device_uuid[0],
        device_uuid[1],
        device_uuid[2],
        device_uuid[3],
    ]);
    let w1 = u32::from_le_bytes([
        device_uuid[4],
        device_uuid[5],
        device_uuid[6],
        device_uuid[7],
    ]);
    let w2 = u32::from_le_bytes([
        device_uuid[8],
        device_uuid[9],
        device_uuid[10],
        device_uuid[11],
    ]);
    let w3 = u32::from_le_bytes([
        device_uuid[12],
        device_uuid[13],
        device_uuid[14],
        device_uuid[15],
    ]);
    let mixed = w0 ^ w1.rotate_left(7) ^ w2.rotate_left(13) ^ w3.rotate_left(23);
    let low = (mixed & 0x7FFF_FFFF).max(1);
    let mut luid = [0u8; 8];
    luid[..4].copy_from_slice(&low.to_le_bytes());
    luid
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
            .filter(|pd| wildcard || device_luid_from_uuid(&pd.snapshot.device_uuid) == target_luid)
            .map(|pd| {
                vk::PhysicalDevice::from_raw((&**pd as *const IcdPhysicalDevice) as usize as u64)
            })
            .collect();
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { wsi::enumerate_slice(&handles, p_physical_device_count, p_physical_devices) }
    })
}

pub(crate) fn resolve_physical_device_proc_addr(name: &str) -> *mut c_void {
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
        "vkGetPhysicalDeviceFragmentShadingRatesKHR" => {
            vk_get_physical_device_fragment_shading_rates_khr as *mut c_void
        }
        "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR"
        | "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT" => {
            vk_get_physical_device_calibrateable_time_domains as *mut c_void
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

pub(crate) fn resolve_instance_proc_addr(instance: vk::Instance, name: &str) -> *mut c_void {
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

pub(crate) fn resolve_device_proc_addr(name: &str) -> *mut c_void {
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

mod entry;
#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub(crate) use entry::*;
