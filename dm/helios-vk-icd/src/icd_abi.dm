# Helios Vulkan 1.3 ICD — Khronos C-ABI Exports & Dispatch Table (`no_alloc`, cross-target safe)
#
# Exports the canonical Khronos Loader-ICD C ABI entrypoints using `#[export("...")]` +
# `#[extern_c(no_unwind)]` with ZERO libc or runtime allocator imports, so this module
# compiles cleanly to:
#   - Linux ELF shared library (`libhelios_vk_icd.so`)
#   - Windows x86_64 (`x86_64-pc-windows-gnu`) & i686 (`i686-pc-windows-gnu`) COFF objects/DLLs
#
# Matches `helios/crates/helios-vk-icd/src/{lib.rs, entry/instance/mod.rs}`.

module HeliosVkIcdAbi
no_alloc

import shadow_core as sc

# ============================================================================
# 1. Vulkan 1.3 API Version & Proc-Table Dispatch Kinds
# ============================================================================

# Vulkan 1.3.296 = VK_MAKE_API_VERSION(0, 1, 3, 296)
pub const HELIOS_VK_API_VERSION_1_3: UInt32 = 4206888_u32

pub const PROC_NONE: UInt32 = 0_u32
pub const PROC_GET_INSTANCE_PROC_ADDR: UInt32 = 1_u32
pub const PROC_ENUMERATE_INSTANCE_VERSION: UInt32 = 2_u32
pub const PROC_ENUMERATE_INSTANCE_LAYER_PROPERTIES: UInt32 = 3_u32
pub const PROC_ENUMERATE_INSTANCE_EXTENSION_PROPERTIES: UInt32 = 4_u32
pub const PROC_CREATE_INSTANCE: UInt32 = 5_u32
pub const PROC_DESTROY_INSTANCE: UInt32 = 6_u32
pub const PROC_ENUMERATE_PHYSICAL_DEVICES: UInt32 = 7_u32
pub const PROC_GET_DEVICE_PROC_ADDR: UInt32 = 8_u32
pub const PROC_CREATE_DEVICE: UInt32 = 9_u32
pub const PROC_DESTROY_DEVICE: UInt32 = 10_u32
pub const PROC_ALLOCATE_MEMORY: UInt32 = 11_u32
pub const PROC_FREE_MEMORY: UInt32 = 12_u32
pub const PROC_MAP_MEMORY: UInt32 = 13_u32
pub const PROC_UNMAP_MEMORY: UInt32 = 14_u32
pub const PROC_FLUSH_MAPPED_MEMORY_RANGES: UInt32 = 15_u32
pub const PROC_INVALIDATE_MAPPED_MEMORY_RANGES: UInt32 = 16_u32
pub const PROC_QUEUE_SUBMIT: UInt32 = 17_u32
pub const PROC_QUEUE_SUBMIT2: UInt32 = 18_u32
pub const PROC_WAIT_FOR_FENCES: UInt32 = 19_u32

# Byte-exact StrView equality with zero runtime (`dm_rt_str_eq`) dependency (`no_alloc`, freestanding).
def strview_eq?(a: StrView, b: StrView) -> Bool
  n = a.size
  return false if n != b.size
  i = 0
  while i < n
    return false if a.byte_at(i) != b.byte_at(i)
    i += 1
  end
  true
end

# Pure dispatch-table resolver for Vulkan instance/global proc names (matches Rust `lib.rs:700-738`).
pub def resolve_instance_proc_kind(has_instance: Bool, name: StrView) -> UInt32
  if strview_eq?(name, "vkGetInstanceProcAddr")
    return PROC_GET_INSTANCE_PROC_ADDR
  elsif strview_eq?(name, "vkEnumerateInstanceVersion")
    return PROC_ENUMERATE_INSTANCE_VERSION
  elsif strview_eq?(name, "vkEnumerateInstanceLayerProperties")
    return PROC_ENUMERATE_INSTANCE_LAYER_PROPERTIES
  elsif strview_eq?(name, "vkEnumerateInstanceExtensionProperties")
    return PROC_ENUMERATE_INSTANCE_EXTENSION_PROPERTIES
  elsif strview_eq?(name, "vkCreateInstance")
    return PROC_CREATE_INSTANCE
  end
  return PROC_NONE if !has_instance
  if strview_eq?(name, "vkDestroyInstance")
    PROC_DESTROY_INSTANCE
  elsif strview_eq?(name, "vkEnumeratePhysicalDevices")
    PROC_ENUMERATE_PHYSICAL_DEVICES
  elsif strview_eq?(name, "vkGetDeviceProcAddr")
    PROC_GET_DEVICE_PROC_ADDR
  elsif strview_eq?(name, "vkCreateDevice")
    PROC_CREATE_DEVICE
  else
    resolve_device_proc_kind(name)
  end
end

# Pure dispatch-table resolver for Vulkan device proc names (matches Rust `lib.rs:740-826`).
pub def resolve_device_proc_kind(name: StrView) -> UInt32
  if strview_eq?(name, "vkGetDeviceProcAddr")
    PROC_GET_DEVICE_PROC_ADDR
  elsif strview_eq?(name, "vkDestroyDevice")
    PROC_DESTROY_DEVICE
  elsif strview_eq?(name, "vkAllocateMemory")
    PROC_ALLOCATE_MEMORY
  elsif strview_eq?(name, "vkFreeMemory")
    PROC_FREE_MEMORY
  elsif strview_eq?(name, "vkMapMemory") || strview_eq?(name, "vkMapMemory2") || strview_eq?(name, "vkMapMemory2KHR")
    PROC_MAP_MEMORY
  elsif strview_eq?(name, "vkUnmapMemory") || strview_eq?(name, "vkUnmapMemory2") || strview_eq?(name, "vkUnmapMemory2KHR")
    PROC_UNMAP_MEMORY
  elsif strview_eq?(name, "vkFlushMappedMemoryRanges")
    PROC_FLUSH_MAPPED_MEMORY_RANGES
  elsif strview_eq?(name, "vkInvalidateMappedMemoryRanges")
    PROC_INVALIDATE_MAPPED_MEMORY_RANGES
  elsif strview_eq?(name, "vkQueueSubmit")
    PROC_QUEUE_SUBMIT
  elsif strview_eq?(name, "vkQueueSubmit2") || strview_eq?(name, "vkQueueSubmit2KHR")
    PROC_QUEUE_SUBMIT2
  elsif strview_eq?(name, "vkWaitForFences")
    PROC_WAIT_FOR_FENCES
  else
    PROC_NONE
  end
end

# Compares a NUL-terminated C string at `cstr_ptr` against an ASCII StrView (`no_alloc`, 32/64-bit safe).
pub def cstr_ptr_eq?(cstr_ptr: RawPtr, expected: StrView) -> Bool
  return false if Ffi.null?(cstr_ptr)
  n = expected.size
  i = 0
  while i < n
    b = Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, i))
    return false if b != expected.byte_at(i)
    i += 1
  end
  Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, n)) == 0_u8
end

# ============================================================================
# 2. Exported Khronos Vulkan ICD C-ABI Entrypoints (`#[export]`, `#[extern_c(no_unwind)]`)
# ============================================================================

#[export("vk_icdNegotiateLoaderICDInterfaceVersion")]
#[extern_c(no_unwind)]
pub def vk_icd_negotiate_loader_interface_version(p_supported_version: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_supported_version)
  req = Mem.volatile_read_u32(p_supported_version)
  match sc.icd_negotiate_version_verified(req.to_u64)
    when Some(ver) then
      Mem.volatile_write_u32(p_supported_version, ver.to_u32)
      sc.VK_SUCCESS
    when None then
      sc.VK_ERROR_INCOMPATIBLE_DRIVER
  end
end

#[export("vkEnumerateInstanceVersion")]
#[extern_c(no_unwind)]
pub def vk_enumerate_instance_version(p_api_version: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_api_version)
  ver = sc.vk_make_api_version_verified(0_u64, 1_u64, 3_u64, 296_u64).to_u32
  Mem.volatile_write_u32(p_api_version, ver)
  sc.VK_SUCCESS
end

#[export("vkEnumerateInstanceLayerProperties")]
#[extern_c(no_unwind)]
pub def vk_enumerate_instance_layer_properties(p_property_count: RawPtr, _p_properties: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_property_count)
  Mem.volatile_write_u32(p_property_count, 0_u32)
  sc.VK_SUCCESS
end

#[export("vk_icdGetInstanceProcAddr")]
#[extern_c(no_unwind)]
pub def vk_icd_get_instance_proc_addr(instance: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(p_name)
  if cstr_ptr_eq?(p_name, "vkEnumerateInstanceVersion")
    return Ffi.ptr_add(vk_enumerate_instance_version, 0)
  elsif cstr_ptr_eq?(p_name, "vkEnumerateInstanceLayerProperties")
    return Ffi.ptr_add(vk_enumerate_instance_layer_properties, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetInstanceProcAddr")
    return Ffi.ptr_add(vk_icd_get_instance_proc_addr, 0)
  elsif !Ffi.null?(instance) && cstr_ptr_eq?(p_name, "vkGetDeviceProcAddr")
    return Ffi.ptr_add(vk_get_device_proc_addr, 0)
  end
  Ffi.null
end

#[export("vk_icdGetPhysicalDeviceProcAddr")]
#[extern_c(no_unwind)]
pub def vk_icd_get_physical_device_proc_addr(instance: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(instance) || Ffi.null?(p_name)
  Ffi.null
end

#[export("vkGetDeviceProcAddr")]
#[extern_c(no_unwind)]
pub def vk_get_device_proc_addr(device: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(device) || Ffi.null?(p_name)
  if cstr_ptr_eq?(p_name, "vkGetDeviceProcAddr")
    return Ffi.ptr_add(vk_get_device_proc_addr, 0)
  end
  Ffi.null
end
