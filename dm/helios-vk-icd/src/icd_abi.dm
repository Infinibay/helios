# Helios Vulkan 1.3 ICD — Freestanding `no_alloc` Win64/Win32 C-ABI Export Surface
# Owns:    Zero-dependency Windows DLL (`helios_vk_icd.dll`) C-ABI entrypoints & 396-symbol dispatch table
# Flow:    Windows vulkan-1.dll -> icd_abi (no_alloc) -> vk_struct_offsets & shadow_core
# Failure: returns standard VkResult error codes; never allocates heap memory or panics
# Debug:   Cross-checked for x86_64-pc-windows-gnu & i686-pc-windows-gnu via tests/transport_abi_test.dm

module HeliosVkIcdAbi
no_alloc

import shadow_core as sc
import vk_struct_offsets as vko

# ============================================================================
# 1. Vulkan 1.3 API Version, Loader Magic & Proc-Table Dispatch Kinds
# ============================================================================

# Vulkan 1.3.296 = VK_MAKE_API_VERSION(0, 1, 3, 296)
pub const HELIOS_VK_API_VERSION_1_3: UInt32 = 4206888_u32
# Khronos Vulkan ICD loader magic written to slot 0 of every dispatchable handle
pub const ICD_LOADER_MAGIC: UInt64 = 0x01CDC0DE_u64
pub const HELIOS_VK_DISPATCH_SYMBOL_COUNT: UInt32 = 396_u32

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
pub const PROC_PHYSICAL_DEVICE_QUERY: UInt32 = 20_u32
pub const PROC_WSI_INSTANCE: UInt32 = 21_u32
pub const PROC_WSI_DEVICE: UInt32 = 22_u32
pub const PROC_RESOURCE_LIFECYCLE: UInt32 = 23_u32
pub const PROC_SYNC_AND_QUERY: UInt32 = 24_u32
pub const PROC_CMD_RECORDING: UInt32 = 25_u32
pub const PROC_VK13_DYNAMIC_STATE: UInt32 = 26_u32

# Freestanding `.bss` dispatchable handle slots & shadow map scratch space (0 heap allocations)
static mut G_INST_SLOT: UInt64 = 0x01CDC0DE_u64
static mut G_PHYS_SLOT: UInt64 = 0x01CDC0DE_u64
static mut G_DEV_SLOT: UInt64 = 0x01CDC0DE_u64
static mut G_QUEUE_SLOT: UInt64 = 0x01CDC0DE_u64
static mut G_CMD_SLOT_0: UInt64 = 0x01CDC0DE_u64
static mut G_CMD_SLOT_1: UInt64 = 0x01CDC0DE_u64
static mut G_CMD_SLOT_2: UInt64 = 0x01CDC0DE_u64
static mut G_CMD_SLOT_3: UInt64 = 0x01CDC0DE_u64
static mut G_NEXT_NONDISP_HANDLE: UInt64 = 0x1000_u64
static mut G_NEXT_CMD_IDX: UInt32 = 0_u32
static mut G_SWAPCHAIN_IMAGE_IDX: UInt32 = 0_u32
static mut G_FREESTANDING_MAP_BUF: FixedArray[UInt8, 4096] = FixedArray.filled(0_u8)

# ============================================================================
# 2. Pure Freestanding String, Pointer & Handle Helpers (32/64-bit Safe)
# ============================================================================

def strview_eq?(a: StrView, b: StrView) -> Bool
  n = a.size
  return false if n != b.size
  for i in 0...n
    return false if a.byte_at(i) != b.byte_at(i)
  end
  true
end

def strview_starts_with?(s: StrView, prefix: StrView) -> Bool
  pn = prefix.size
  return false if s.size < pn
  for i in 0...pn
    return false if s.byte_at(i) != prefix.byte_at(i)
  end
  true
end

# Compares a NUL-terminated C string at `cstr_ptr` against an ASCII StrView (`no_alloc`, 32/64-bit safe).
pub def cstr_ptr_eq?(cstr_ptr: RawPtr, expected: StrView) -> Bool
  return false if Ffi.null?(cstr_ptr)
  n = expected.size
  for i in 0...n
    b = Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, i))
    return false if b != expected.byte_at(i)
  end
  Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, n)) == 0_u8
end

# Writes a `RawPtr` output width-safely on both 32-bit (`i686-pc-windows-gnu`) and 64-bit targets.
def write_raw_ptr_out(dst: RawPtr, val: RawPtr)
  return if Ffi.null?(dst)
  v = val
  if Mem.size_of[RawPtr]() == 4_u64
    bits32 = Mem.volatile_read_u32(Mem.addr_of(v))
    Mem.volatile_write_u32(dst, bits32)
  else
    bits64 = Mem.volatile_read_u64(Mem.addr_of(v))
    Mem.volatile_write_u64(dst, bits64)
  end
end

def write_cstr_fixed(dst: RawPtr, max_bytes: Int64, text: StrView)
  return if Ffi.null?(dst) || max_bytes <= 0
  n = if text.size < max_bytes - 1 then text.size else max_bytes - 1 end
  src_ptr = text.as_ptr
  for i in 0...n
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i), Mem.volatile_read_u8(Ffi.ptr_add(src_ptr, i)))
  end
  Mem.volatile_write_u8(Ffi.ptr_add(dst, n), 0_u8)
end

def write_ext_prop(base: RawPtr, idx: UInt32, name: StrView, spec_ver: UInt32)
  # VkExtensionProperties = char extensionName[256] + uint32_t specVersion (260 bytes total)
  entry = Ffi.ptr_add(base, idx.to_i64 * 260)
  write_cstr_fixed(entry, 256, name)
  Mem.volatile_write_u32(Ffi.ptr_add(entry, 256), spec_ver)
end

def alloc_nondisp_handle -> UInt64
  trusted do
    h = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_NONDISP_HANDLE))
    nxt = if h < 0x1000_u64 then 0x1001_u64 else h + 1_u64 end
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_NONDISP_HANDLE), nxt)
    if h < 0x1000_u64 then 0x1000_u64 else h end
  end
end

def inst_handle_ptr -> RawPtr
  trusted do
    p = Mem.addr_of(G_INST_SLOT)
    Mem.volatile_write_u64(p, ICD_LOADER_MAGIC)
    p
  end
end

def phys_handle_ptr -> RawPtr
  trusted do
    p = Mem.addr_of(G_PHYS_SLOT)
    Mem.volatile_write_u64(p, ICD_LOADER_MAGIC)
    p
  end
end

def dev_handle_ptr -> RawPtr
  trusted do
    p = Mem.addr_of(G_DEV_SLOT)
    Mem.volatile_write_u64(p, ICD_LOADER_MAGIC)
    p
  end
end

def queue_handle_ptr -> RawPtr
  trusted do
    p = Mem.addr_of(G_QUEUE_SLOT)
    Mem.volatile_write_u64(p, ICD_LOADER_MAGIC)
    p
  end
end

def alloc_cmd_handle_ptr -> RawPtr
  trusted do
    idx = Mem.volatile_read_u32(Mem.addr_of(G_NEXT_CMD_IDX))
    Mem.volatile_write_u32(Mem.addr_of(G_NEXT_CMD_IDX), (idx + 1_u32) & 3_u32)
    p = case idx & 3_u32
    when 0_u32 then Mem.addr_of(G_CMD_SLOT_0)
    when 1_u32 then Mem.addr_of(G_CMD_SLOT_1)
    when 2_u32 then Mem.addr_of(G_CMD_SLOT_2)
    when _     then Mem.addr_of(G_CMD_SLOT_3)
    end
    Mem.volatile_write_u64(p, ICD_LOADER_MAGIC)
    p
  end
end

# ============================================================================
# 3. Pure Proc-Name Classifiers (`resolve_instance_proc_kind` / `resolve_device_proc_kind`)
# ============================================================================

def is_wsi_instance_proc_str?(name: StrView) -> Bool
  strview_eq?(name, "vkCreateHeadlessSurfaceEXT") ||
    strview_eq?(name, "vkCreateWaylandSurfaceKHR") ||
    strview_eq?(name, "vkCreateWin32SurfaceKHR") ||
    strview_eq?(name, "vkCreateXcbSurfaceKHR") ||
    strview_eq?(name, "vkCreateXlibSurfaceKHR") ||
    strview_eq?(name, "vkDestroySurfaceKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceSurfaceSupportKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceSurfaceCapabilities2KHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceSurfaceFormatsKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceSurfaceFormats2KHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceSurfacePresentModesKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceSurfacePresentModes2EXT") ||
    strview_eq?(name, "vkGetPhysicalDeviceWaylandPresentationSupportKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceWin32PresentationSupportKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceXcbPresentationSupportKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceXlibPresentationSupportKHR")
end

def is_phys_dev_proc_str?(name: StrView) -> Bool
  strview_eq?(name, "vkEnumeratePhysicalDeviceGroups") ||
    strview_eq?(name, "vkEnumeratePhysicalDeviceGroupsKHR") ||
    strview_eq?(name, "vkEnumerateDeviceExtensionProperties") ||
    strview_eq?(name, "vkEnumerateDeviceLayerProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceProperties2") ||
    strview_eq?(name, "vkGetPhysicalDeviceProperties2KHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceFeatures") ||
    strview_eq?(name, "vkGetPhysicalDeviceFeatures2") ||
    strview_eq?(name, "vkGetPhysicalDeviceFeatures2KHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceMemoryProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceMemoryProperties2") ||
    strview_eq?(name, "vkGetPhysicalDeviceMemoryProperties2KHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceQueueFamilyProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceQueueFamilyProperties2") ||
    strview_eq?(name, "vkGetPhysicalDeviceQueueFamilyProperties2KHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceFormatProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceFormatProperties2") ||
    strview_eq?(name, "vkGetPhysicalDeviceFormatProperties2KHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceImageFormatProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceImageFormatProperties2") ||
    strview_eq?(name, "vkGetPhysicalDeviceImageFormatProperties2KHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceSparseImageFormatProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceSparseImageFormatProperties2") ||
    strview_eq?(name, "vkGetPhysicalDeviceSparseImageFormatProperties2KHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceExternalBufferProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceExternalBufferPropertiesKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceExternalFenceProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceExternalFencePropertiesKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceExternalSemaphoreProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceToolProperties") ||
    strview_eq?(name, "vkGetPhysicalDeviceToolPropertiesEXT") ||
    strview_eq?(name, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT") ||
    strview_eq?(name, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR") ||
    strview_eq?(name, "vkGetPhysicalDeviceFragmentShadingRatesKHR")
end

def is_wsi_device_proc_str?(name: StrView) -> Bool
  strview_eq?(name, "vkCreateSwapchainKHR") ||
    strview_eq?(name, "vkDestroySwapchainKHR") ||
    strview_eq?(name, "vkGetSwapchainImagesKHR") ||
    strview_eq?(name, "vkAcquireNextImageKHR") ||
    strview_eq?(name, "vkAcquireNextImage2KHR") ||
    strview_eq?(name, "vkQueuePresentKHR") ||
    strview_eq?(name, "vkWaitForPresentKHR") ||
    strview_eq?(name, "vkGetDeviceGroupSurfacePresentModes2EXT") ||
    strview_eq?(name, "vkGetRefreshCycleDurationGOOGLE") ||
    strview_eq?(name, "vkGetPastPresentationTimingGOOGLE") ||
    strview_eq?(name, "vkAcquireFullScreenExclusiveModeEXT") ||
    strview_eq?(name, "vkReleaseFullScreenExclusiveModeEXT")
end

def is_vk13_dynamic_state_cmd_str?(name: StrView) -> Bool
  strview_starts_with?(name, "vkCmdSet") ||
    strview_eq?(name, "vkCmdBeginRendering") ||
    strview_eq?(name, "vkCmdBeginRenderingKHR") ||
    strview_eq?(name, "vkCmdEndRendering") ||
    strview_eq?(name, "vkCmdEndRenderingKHR") ||
    strview_eq?(name, "vkCmdBindVertexBuffers2") ||
    strview_eq?(name, "vkCmdBindVertexBuffers2EXT") ||
    strview_eq?(name, "vkCmdBindIndexBuffer2") ||
    strview_eq?(name, "vkCmdBindIndexBuffer2KHR")
end

def is_device_lifecycle_or_sync_str?(name: StrView) -> Bool
  strview_eq?(name, "vkGetDeviceQueue") || strview_eq?(name, "vkGetDeviceQueue2") ||
    strview_eq?(name, "vkDeviceWaitIdle") || strview_eq?(name, "vkQueueWaitIdle") ||
    strview_eq?(name, "vkQueueBindSparse") || strview_eq?(name, "vkCreateBuffer") ||
    strview_eq?(name, "vkDestroyBuffer") || strview_eq?(name, "vkGetBufferMemoryRequirements") ||
    strview_eq?(name, "vkGetBufferMemoryRequirements2") || strview_eq?(name, "vkGetBufferMemoryRequirements2KHR") ||
    strview_eq?(name, "vkGetDeviceBufferMemoryRequirements") || strview_eq?(name, "vkGetDeviceBufferMemoryRequirementsKHR") ||
    strview_eq?(name, "vkBindBufferMemory") || strview_eq?(name, "vkBindBufferMemory2") ||
    strview_eq?(name, "vkBindBufferMemory2KHR") || strview_eq?(name, "vkGetBufferDeviceAddress") ||
    strview_eq?(name, "vkGetBufferDeviceAddressKHR") || strview_eq?(name, "vkGetBufferDeviceAddressEXT") ||
    strview_eq?(name, "vkGetBufferOpaqueCaptureAddress") || strview_eq?(name, "vkGetBufferOpaqueCaptureAddressKHR") ||
    strview_eq?(name, "vkGetDeviceMemoryCommitment") || strview_eq?(name, "vkGetDeviceMemoryOpaqueCaptureAddress") ||
    strview_eq?(name, "vkGetDeviceMemoryOpaqueCaptureAddressKHR") || strview_eq?(name, "vkCreateBufferView") ||
    strview_eq?(name, "vkDestroyBufferView") || strview_eq?(name, "vkCreateImage") ||
    strview_eq?(name, "vkDestroyImage") || strview_eq?(name, "vkGetImageMemoryRequirements") ||
    strview_eq?(name, "vkGetImageMemoryRequirements2") || strview_eq?(name, "vkGetImageMemoryRequirements2KHR") ||
    strview_eq?(name, "vkGetDeviceImageMemoryRequirements") || strview_eq?(name, "vkGetDeviceImageMemoryRequirementsKHR") ||
    strview_eq?(name, "vkGetImageSparseMemoryRequirements") || strview_eq?(name, "vkGetImageSparseMemoryRequirements2") ||
    strview_eq?(name, "vkGetImageSparseMemoryRequirements2KHR") || strview_eq?(name, "vkGetDeviceImageSparseMemoryRequirements") ||
    strview_eq?(name, "vkGetDeviceImageSparseMemoryRequirementsKHR") || strview_eq?(name, "vkBindImageMemory") ||
    strview_eq?(name, "vkBindImageMemory2") || strview_eq?(name, "vkBindImageMemory2KHR") ||
    strview_eq?(name, "vkGetImageSubresourceLayout") || strview_eq?(name, "vkGetImageSubresourceLayout2") ||
    strview_eq?(name, "vkGetImageSubresourceLayout2EXT") || strview_eq?(name, "vkGetImageSubresourceLayout2KHR") ||
    strview_eq?(name, "vkGetDeviceImageSubresourceLayout") || strview_eq?(name, "vkGetDeviceImageSubresourceLayoutKHR") ||
    strview_eq?(name, "vkCreateImageView") || strview_eq?(name, "vkDestroyImageView") ||
    strview_eq?(name, "vkCreateShaderModule") || strview_eq?(name, "vkDestroyShaderModule") ||
    strview_eq?(name, "vkCreatePipelineCache") || strview_eq?(name, "vkDestroyPipelineCache") ||
    strview_eq?(name, "vkGetPipelineCacheData") || strview_eq?(name, "vkMergePipelineCaches") ||
    strview_eq?(name, "vkCreatePipelineLayout") || strview_eq?(name, "vkDestroyPipelineLayout") ||
    strview_eq?(name, "vkCreateGraphicsPipelines") || strview_eq?(name, "vkCreateComputePipelines") ||
    strview_eq?(name, "vkDestroyPipeline") || strview_eq?(name, "vkCreateDescriptorSetLayout") ||
    strview_eq?(name, "vkDestroyDescriptorSetLayout") || strview_eq?(name, "vkGetDescriptorSetLayoutSupport") ||
    strview_eq?(name, "vkGetDescriptorSetLayoutSupportKHR") || strview_eq?(name, "vkCreateDescriptorPool") ||
    strview_eq?(name, "vkDestroyDescriptorPool") || strview_eq?(name, "vkResetDescriptorPool") ||
    strview_eq?(name, "vkAllocateDescriptorSets") || strview_eq?(name, "vkFreeDescriptorSets") ||
    strview_eq?(name, "vkUpdateDescriptorSets") || strview_eq?(name, "vkCreateDescriptorUpdateTemplate") ||
    strview_eq?(name, "vkCreateDescriptorUpdateTemplateKHR") || strview_eq?(name, "vkDestroyDescriptorUpdateTemplate") ||
    strview_eq?(name, "vkDestroyDescriptorUpdateTemplateKHR") || strview_eq?(name, "vkUpdateDescriptorSetWithTemplate") ||
    strview_eq?(name, "vkUpdateDescriptorSetWithTemplateKHR") || strview_eq?(name, "vkCreateSampler") ||
    strview_eq?(name, "vkDestroySampler") || strview_eq?(name, "vkCreateSamplerYcbcrConversion") ||
    strview_eq?(name, "vkCreateSamplerYcbcrConversionKHR") || strview_eq?(name, "vkDestroySamplerYcbcrConversion") ||
    strview_eq?(name, "vkDestroySamplerYcbcrConversionKHR") || strview_eq?(name, "vkCreateRenderPass") ||
    strview_eq?(name, "vkCreateRenderPass2") || strview_eq?(name, "vkCreateRenderPass2KHR") ||
    strview_eq?(name, "vkDestroyRenderPass") || strview_eq?(name, "vkGetRenderAreaGranularity") ||
    strview_eq?(name, "vkGetRenderingAreaGranularity") || strview_eq?(name, "vkGetRenderingAreaGranularityKHR") ||
    strview_eq?(name, "vkCreateFramebuffer") || strview_eq?(name, "vkDestroyFramebuffer") ||
    strview_eq?(name, "vkCreateCommandPool") || strview_eq?(name, "vkDestroyCommandPool") ||
    strview_eq?(name, "vkResetCommandPool") || strview_eq?(name, "vkTrimCommandPool") ||
    strview_eq?(name, "vkTrimCommandPoolKHR") || strview_eq?(name, "vkAllocateCommandBuffers") ||
    strview_eq?(name, "vkFreeCommandBuffers") || strview_eq?(name, "vkBeginCommandBuffer") ||
    strview_eq?(name, "vkEndCommandBuffer") || strview_eq?(name, "vkResetCommandBuffer") ||
    strview_eq?(name, "vkCreatePrivateDataSlot") || strview_eq?(name, "vkCreatePrivateDataSlotEXT") ||
    strview_eq?(name, "vkDestroyPrivateDataSlot") || strview_eq?(name, "vkDestroyPrivateDataSlotEXT") ||
    strview_eq?(name, "vkSetPrivateData") || strview_eq?(name, "vkSetPrivateDataEXT") ||
    strview_eq?(name, "vkGetPrivateData") || strview_eq?(name, "vkGetPrivateDataEXT") ||
    strview_eq?(name, "vkGetDeviceGroupPeerMemoryFeatures") || strview_eq?(name, "vkGetDeviceGroupPeerMemoryFeaturesKHR") ||
    strview_eq?(name, "vkGetCalibratedTimestampsEXT") || strview_eq?(name, "vkGetCalibratedTimestampsKHR")
end

def is_sync_or_query_proc_str?(name: StrView) -> Bool
  strview_eq?(name, "vkCreateFence") || strview_eq?(name, "vkDestroyFence") ||
    strview_eq?(name, "vkResetFences") || strview_eq?(name, "vkGetFenceStatus") ||
    strview_eq?(name, "vkCreateSemaphore") || strview_eq?(name, "vkDestroySemaphore") ||
    strview_eq?(name, "vkGetSemaphoreCounterValue") || strview_eq?(name, "vkGetSemaphoreCounterValueKHR") ||
    strview_eq?(name, "vkWaitSemaphores") || strview_eq?(name, "vkWaitSemaphoresKHR") ||
    strview_eq?(name, "vkSignalSemaphore") || strview_eq?(name, "vkSignalSemaphoreKHR") ||
    strview_eq?(name, "vkGetSemaphoreWin32HandleKHR") || strview_eq?(name, "vkImportSemaphoreWin32HandleKHR") ||
    strview_eq?(name, "vkCreateEvent") || strview_eq?(name, "vkDestroyEvent") ||
    strview_eq?(name, "vkGetEventStatus") || strview_eq?(name, "vkSetEvent") ||
    strview_eq?(name, "vkResetEvent") || strview_eq?(name, "vkCreateQueryPool") ||
    strview_eq?(name, "vkDestroyQueryPool") || strview_eq?(name, "vkGetQueryPoolResults") ||
    strview_eq?(name, "vkResetQueryPool") || strview_eq?(name, "vkResetQueryPoolEXT")
end

# Pure dispatch-table resolver for Vulkan instance/global proc names (matches Rust `lib.rs` + `wsi/mod.rs` + `vk13/mod.rs`).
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
  elsif is_wsi_instance_proc_str?(name)
    PROC_WSI_INSTANCE
  elsif is_phys_dev_proc_str?(name)
    PROC_PHYSICAL_DEVICE_QUERY
  else
    resolve_device_proc_kind(name)
  end
end

# Pure dispatch-table resolver for Vulkan 1.3 + WSI + DXVK/VKD3D device proc names.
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
  elsif is_wsi_device_proc_str?(name)
    PROC_WSI_DEVICE
  elsif is_sync_or_query_proc_str?(name)
    PROC_SYNC_AND_QUERY
  elsif is_device_lifecycle_or_sync_str?(name)
    PROC_RESOURCE_LIFECYCLE
  elsif is_vk13_dynamic_state_cmd_str?(name)
    PROC_VK13_DYNAMIC_STATE
  elsif strview_starts_with?(name, "vkCmd")
    PROC_CMD_RECORDING
  else
    PROC_NONE
  end
end

# ============================================================================
# 4. Vulkan 1.3 + WSI + DXVK/VKD3D C-ABI Entrypoint Implementations (`#[extern_c(no_unwind)]`)
# ============================================================================

#[extern_c(no_unwind)]
def vk_create_instance(_p_create_info: RawPtr, _p_allocator: RawPtr, p_instance: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_instance)
  write_raw_ptr_out(p_instance, inst_handle_ptr)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_destroy_instance(_instance: RawPtr, _p_allocator: RawPtr)
end

#[extern_c(no_unwind)]
def vk_enumerate_physical_devices(instance: RawPtr, p_count: RawPtr, p_phys_devs: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(instance) || Ffi.null?(p_count)
  if Ffi.null?(p_phys_devs)
    Mem.volatile_write_u32(p_count, 1_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  if cap == 0_u32
    Mem.volatile_write_u32(p_count, 0_u32)
    return 5_i32 # VK_INCOMPLETE
  end
  write_raw_ptr_out(p_phys_devs, phys_handle_ptr)
  Mem.volatile_write_u32(p_count, 1_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_enumerate_physical_device_groups(instance: RawPtr, p_count: RawPtr, p_groups: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(instance) || Ffi.null?(p_count)
  if Ffi.null?(p_groups)
    Mem.volatile_write_u32(p_count, 1_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  if cap == 0_u32
    return 5_i32 # VK_INCOMPLETE
  end
  # VkPhysicalDeviceGroupProperties: sType(0), pNext(8), physicalDeviceCount(off), physicalDevices[0](off+8)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  Mem.volatile_write_u32(Ffi.ptr_add(p_groups, off), 1_u32)
  write_raw_ptr_out(Ffi.ptr_add(p_groups, off + Mem.size_of[RawPtr]()), phys_handle_ptr)
  Mem.volatile_write_u32(p_count, 1_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_get_physical_device_properties(_phys: RawPtr, p_props: RawPtr)
  return if Ffi.null?(p_props)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_API_VERSION), HELIOS_VK_API_VERSION_1_3)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_DRIVER_VERSION), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_VENDOR_ID), 0x10DE_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_DEVICE_ID), 0x2230_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_DEVICE_TYPE), 2_u32)
  write_cstr_fixed(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_DEVICE_NAME), vko.VK_EXT_PROP_NAME_LEN, "Helios Virtual GPU")
end

#[extern_c(no_unwind)]
def vk_get_physical_device_properties2(_phys: RawPtr, p_props2: RawPtr)
  return if Ffi.null?(p_props2)
  vk_get_physical_device_properties(_phys, Ffi.ptr_add(p_props2, vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())))
end

#[extern_c(no_unwind)]
def vk_get_physical_device_features(_phys: RawPtr, p_features: RawPtr)
  return if Ffi.null?(p_features)
  Mem.volatile_write_u32(p_features, 1_u32)
end

#[extern_c(no_unwind)]
def vk_get_physical_device_features2(_phys: RawPtr, p_features2: RawPtr)
  return if Ffi.null?(p_features2)
  vk_get_physical_device_features(_phys, Ffi.ptr_add(p_features2, vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())))
end

#[extern_c(no_unwind)]
def vk_get_physical_device_memory_properties(_phys: RawPtr, p_mem: RawPtr)
  return if Ffi.null?(p_mem)
  Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_TYPE_COUNT), 2_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_TYPES + vko.VK_PHYS_MEM_TYPE_OFF_FLAGS), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_TYPES + vko.VK_PHYS_MEM_TYPE_OFF_HEAP_IDX), 0_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_TYPES + vko.VK_PHYS_MEM_TYPE_STRIDE + vko.VK_PHYS_MEM_TYPE_OFF_FLAGS), 6_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_TYPES + vko.VK_PHYS_MEM_TYPE_STRIDE + vko.VK_PHYS_MEM_TYPE_OFF_HEAP_IDX), 0_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_HEAP_COUNT), 1_u32)
  Mem.volatile_write_u64(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_HEAPS + vko.VK_PHYS_MEM_HEAP_OFF_SIZE), 8589934592_u64)
  Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_HEAPS + vko.VK_PHYS_MEM_HEAP_OFF_FLAGS), 1_u32)
end

#[extern_c(no_unwind)]
def vk_get_physical_device_memory_properties2(_phys: RawPtr, p_mem2: RawPtr)
  return if Ffi.null?(p_mem2)
  vk_get_physical_device_memory_properties(_phys, Ffi.ptr_add(p_mem2, vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())))
end

#[extern_c(no_unwind)]
def vk_get_physical_device_queue_family_properties(_phys: RawPtr, p_count: RawPtr, p_props: RawPtr)
  return if Ffi.null?(p_count)
  if Ffi.null?(p_props)
    Mem.volatile_write_u32(p_count, 1_u32)
    return
  end
  return if Mem.volatile_read_u32(p_count) == 0_u32
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_QF_OFF_FLAGS), 7_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_QF_OFF_COUNT), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_QF_OFF_TIMESTAMP_BITS), 64_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_QF_OFF_GRAN_X), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_QF_OFF_GRAN_Y), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_QF_OFF_GRAN_Z), 1_u32)
  Mem.volatile_write_u32(p_count, 1_u32)
end

#[extern_c(no_unwind)]
def vk_get_physical_device_queue_family_properties2(_phys: RawPtr, p_count: RawPtr, p_props2: RawPtr)
  return if Ffi.null?(p_count)
  if Ffi.null?(p_props2)
    Mem.volatile_write_u32(p_count, 1_u32)
    return
  end
  return if Mem.volatile_read_u32(p_count) == 0_u32
  q = Ffi.ptr_add(p_props2, vko.vk_chain_payload_offset(Mem.size_of[RawPtr]()))
  Mem.volatile_write_u32(Ffi.ptr_add(q, vko.VK_QF_OFF_FLAGS), 7_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(q, vko.VK_QF_OFF_COUNT), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(q, vko.VK_QF_OFF_TIMESTAMP_BITS), 64_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(q, vko.VK_QF_OFF_GRAN_X), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(q, vko.VK_QF_OFF_GRAN_Y), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(q, vko.VK_QF_OFF_GRAN_Z), 1_u32)
  Mem.volatile_write_u32(p_count, 1_u32)
end

#[extern_c(no_unwind)]
def vk_enumerate_device_extension_properties(_phys: RawPtr, _p_layer: RawPtr, p_count: RawPtr, p_props: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  total: UInt32 = 12_u32
  if Ffi.null?(p_props)
    Mem.volatile_write_u32(p_count, total)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  to_write = if cap < total then cap else total end
  if to_write > 0_u32  then write_ext_prop(p_props, 0_u32, "VK_KHR_swapchain", 70_u32) end
  if to_write > 1_u32  then write_ext_prop(p_props, 1_u32, "VK_KHR_dynamic_rendering", 1_u32) end
  if to_write > 2_u32  then write_ext_prop(p_props, 2_u32, "VK_KHR_synchronization2", 1_u32) end
  if to_write > 3_u32  then write_ext_prop(p_props, 3_u32, "VK_KHR_timeline_semaphore", 2_u32) end
  if to_write > 4_u32  then write_ext_prop(p_props, 4_u32, "VK_KHR_buffer_device_address", 1_u32) end
  if to_write > 5_u32  then write_ext_prop(p_props, 5_u32, "VK_EXT_extended_dynamic_state", 1_u32) end
  if to_write > 6_u32  then write_ext_prop(p_props, 6_u32, "VK_EXT_extended_dynamic_state2", 1_u32) end
  if to_write > 7_u32  then write_ext_prop(p_props, 7_u32, "VK_EXT_extended_dynamic_state3", 2_u32) end
  if to_write > 8_u32  then write_ext_prop(p_props, 8_u32, "VK_KHR_push_descriptor", 2_u32) end
  if to_write > 9_u32  then write_ext_prop(p_props, 9_u32, "VK_KHR_maintenance4", 2_u32) end
  if to_write > 10_u32 then write_ext_prop(p_props, 10_u32, "VK_KHR_copy_commands2", 1_u32) end
  if to_write > 11_u32 then write_ext_prop(p_props, 11_u32, "VK_EXT_robustness2", 1_u32) end
  Mem.volatile_write_u32(p_count, to_write)
  if to_write < total then 5_i32 else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def vk_enumerate_device_layer_properties(_phys: RawPtr, p_count: RawPtr, _p_props: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  Mem.volatile_write_u32(p_count, 0_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_create_device(_phys: RawPtr, _p_ci: RawPtr, _p_alloc: RawPtr, p_dev: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_dev)
  write_raw_ptr_out(p_dev, dev_handle_ptr)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_destroy_device(_dev: RawPtr, _p_alloc: RawPtr)
end

#[extern_c(no_unwind)]
def vk_get_device_queue(_dev: RawPtr, _qf_idx: UInt32, _q_idx: UInt32, p_queue: RawPtr)
  write_raw_ptr_out(p_queue, queue_handle_ptr)
end

#[extern_c(no_unwind)]
def vk_get_device_queue2(_dev: RawPtr, _p_info: RawPtr, p_queue: RawPtr)
  write_raw_ptr_out(p_queue, queue_handle_ptr)
end

#[extern_c(no_unwind)]
def vk_allocate_memory(_dev: RawPtr, _p_ai: RawPtr, _p_alloc: RawPtr, p_mem: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_mem)
  Mem.volatile_write_u64(p_mem, alloc_nondisp_handle)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_free_memory(_dev: RawPtr, _mem: UInt64, _p_alloc: RawPtr)
end

#[extern_c(no_unwind)]
def vk_map_memory(_dev: RawPtr, _mem: UInt64, offset: UInt64, size: UInt64, _flags: UInt32, pp_data: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(pp_data)
  return -5_i32 if offset >= 4096_u64 # VK_ERROR_MEMORY_MAP_FAILED
  if size != 0xFFFFFFFFFFFFFFFF_u64 && (size > 4096_u64 || offset + size > 4096_u64)
    return -5_i32 # VK_ERROR_MEMORY_MAP_FAILED (exceeds 4 KiB freestanding scratch)
  end
  trusted do
    write_raw_ptr_out(pp_data, Ffi.ptr_add(Mem.addr_of(G_FREESTANDING_MAP_BUF), offset.to_i64))
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_map_memory2(_dev: RawPtr, _p_map_info: RawPtr, pp_data: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(pp_data)
  trusted do
    write_raw_ptr_out(pp_data, Mem.addr_of(G_FREESTANDING_MAP_BUF))
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_unmap_memory(_dev: RawPtr, _mem: UInt64)
end

#[extern_c(no_unwind)]
def vk_unmap_memory2(_dev: RawPtr, _p_unmap_info: RawPtr) -> Int32
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_create_nondisp_obj(_dev: RawPtr, _p_ci: RawPtr, _p_alloc: RawPtr, p_out: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_out)
  Mem.volatile_write_u64(p_out, alloc_nondisp_handle)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_destroy_nondisp_obj(_dev: RawPtr, _handle: UInt64, _p_alloc: RawPtr)
end

#[extern_c(no_unwind)]
def vk_create_pipelines(_dev: RawPtr, _cache: UInt64, count: UInt32, _p_cis: RawPtr, _p_alloc: RawPtr, p_pipes: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_pipes)
  for i in 0...count.to_i64
    Mem.volatile_write_u64(Ffi.ptr_add(p_pipes, i * 8), alloc_nondisp_handle)
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_allocate_command_buffers(_dev: RawPtr, p_ai: RawPtr, p_cbs: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_ai) || Ffi.null?(p_cbs)
  # VkCommandBufferAllocateInfo: sType(4) + pad + pNext(ptr) + commandPool(8) + level(4) + commandBufferCount(4)
  cnt_off = if Mem.size_of[RawPtr]() == 4_u64 then 20 else 28 end
  ptr_stride = Mem.size_of[RawPtr]().to_i64
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ai, cnt_off))
  for i in 0...cnt.to_i64
    write_raw_ptr_out(Ffi.ptr_add(p_cbs, i * ptr_stride), alloc_cmd_handle_ptr)
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_get_mem_reqs(_dev: RawPtr, _obj: UInt64, p_reqs: RawPtr)
  return if Ffi.null?(p_reqs)
  Mem.volatile_write_u64(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_SIZE), 4096_u64)
  Mem.volatile_write_u64(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_ALIGN), 256_u64)
  Mem.volatile_write_u32(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_TYPE_BITS), 3_u32)
end

#[extern_c(no_unwind)]
def vk_get_mem_reqs2(_dev: RawPtr, _p_info: RawPtr, p_reqs2: RawPtr)
  return if Ffi.null?(p_reqs2)
  vk_get_mem_reqs(_dev, 0_u64, Ffi.ptr_add(p_reqs2, vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())))
end

#[extern_c(no_unwind)]
def vk_get_u64_addr(_dev: RawPtr, _p_info: RawPtr) -> UInt64
  0x10000000_u64
end

#[extern_c(no_unwind)]
def vk_get_semaphore_counter_value(_dev: RawPtr, _sem: UInt64, p_val: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_val)
  Mem.volatile_write_u64(p_val, 0_u64)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_get_surface_support(_phys: RawPtr, _qf: UInt32, _surf: UInt64, p_supported: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_supported)
  Mem.volatile_write_u32(p_supported, 1_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_get_presentation_support(_phys: RawPtr, _qf: UInt32, _display: RawPtr) -> UInt32
  1_u32
end

#[extern_c(no_unwind)]
def vk_get_surface_caps(_phys: RawPtr, _surf: UInt64, p_caps: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_caps)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MIN_IMG_COUNT), 2_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MAX_IMG_COUNT), 4_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_CUR_EXT_W), 1920_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_CUR_EXT_H), 1080_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MIN_EXT_W), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MIN_EXT_H), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MAX_EXT_W), 7680_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MAX_EXT_H), 4320_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MAX_LAYERS), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_TRANSFORMS), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_CUR_TRANSFORM), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_COMPOSITE_ALPHA), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_USAGE_FLAGS), 0x1F_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_get_surface_formats(_phys: RawPtr, _surf: UInt64, p_count: RawPtr, p_fmts: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  if Ffi.null?(p_fmts)
    Mem.volatile_write_u32(p_count, 2_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < 2_u32 then cap else 2_u32 end
  if to_w > 0_u32
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, vko.VK_SURF_FMT_OFF_FORMAT), vko.VK_FORMAT_B8G8R8A8_UNORM)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, vko.VK_SURF_FMT_OFF_COLOR_SPACE), 0_u32)
  end
  if to_w > 1_u32
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, vko.VK_SURF_FMT_STRIDE + vko.VK_SURF_FMT_OFF_FORMAT), vko.VK_FORMAT_B8G8R8A8_SRGB)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, vko.VK_SURF_FMT_STRIDE + vko.VK_SURF_FMT_OFF_COLOR_SPACE), 0_u32)
  end
  Mem.volatile_write_u32(p_count, to_w)
  if to_w < 2_u32 then 5_i32 else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def vk_get_surface_present_modes(_phys: RawPtr, _surf: UInt64, p_count: RawPtr, p_modes: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  if Ffi.null?(p_modes)
    Mem.volatile_write_u32(p_count, 3_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < 3_u32 then cap else 3_u32 end
  if to_w > 0_u32 then Mem.volatile_write_u32(p_modes, vko.VK_PRESENT_MODE_FIFO) end
  if to_w > 1_u32 then Mem.volatile_write_u32(Ffi.ptr_add(p_modes, 4), vko.VK_PRESENT_MODE_MAILBOX) end
  if to_w > 2_u32 then Mem.volatile_write_u32(Ffi.ptr_add(p_modes, 8), vko.VK_PRESENT_MODE_IMMEDIATE) end
  Mem.volatile_write_u32(p_count, to_w)
  if to_w < 3_u32 then 5_i32 else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def vk_get_swapchain_images(_dev: RawPtr, _sc: UInt64, p_count: RawPtr, p_imgs: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  if Ffi.null?(p_imgs)
    Mem.volatile_write_u32(p_count, 3_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < 3_u32 then cap else 3_u32 end
  for i in 0...to_w.to_i64
    Mem.volatile_write_u64(Ffi.ptr_add(p_imgs, i * 8), alloc_nondisp_handle)
  end
  Mem.volatile_write_u32(p_count, to_w)
  if to_w < 3_u32 then 5_i32 else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def vk_acquire_next_image(_dev: RawPtr, _sc: UInt64, _timeout: UInt64, _sem: UInt64, _fence: UInt64, p_idx: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_idx)
  trusted do
    cur = Mem.volatile_read_u32(Mem.addr_of(G_SWAPCHAIN_IMAGE_IDX))
    Mem.volatile_write_u32(p_idx, cur)
    Mem.volatile_write_u32(Mem.addr_of(G_SWAPCHAIN_IMAGE_IDX), (cur + 1_u32) % 3_u32)
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_acquire_next_image2(_dev: RawPtr, _p_info: RawPtr, p_idx: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_idx)
  trusted do
    cur = Mem.volatile_read_u32(Mem.addr_of(G_SWAPCHAIN_IMAGE_IDX))
    Mem.volatile_write_u32(p_idx, cur)
    Mem.volatile_write_u32(Mem.addr_of(G_SWAPCHAIN_IMAGE_IDX), (cur + 1_u32) % 3_u32)
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_result_ok_entrypoint(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr) -> Int32
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def vk_void_entrypoint(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr)
end

# ============================================================================
# 5. Internal Dispatch Table Lookup (`cstr_ptr` -> `RawPtr`)
# ============================================================================

def lookup_wsi_instance_proc(p_name: RawPtr) -> RawPtr
  if cstr_ptr_eq?(p_name, "vkCreateHeadlessSurfaceEXT") ||
     cstr_ptr_eq?(p_name, "vkCreateWaylandSurfaceKHR") ||
     cstr_ptr_eq?(p_name, "vkCreateWin32SurfaceKHR") ||
     cstr_ptr_eq?(p_name, "vkCreateXcbSurfaceKHR") ||
     cstr_ptr_eq?(p_name, "vkCreateXlibSurfaceKHR")
    return Ffi.ptr_add(vk_create_nondisp_obj, 0)
  elsif cstr_ptr_eq?(p_name, "vkDestroySurfaceKHR")
    return Ffi.ptr_add(vk_destroy_nondisp_obj, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceSurfaceSupportKHR")
    return Ffi.ptr_add(vk_get_surface_support, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceWaylandPresentationSupportKHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceWin32PresentationSupportKHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceXcbPresentationSupportKHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceXlibPresentationSupportKHR")
    return Ffi.ptr_add(vk_get_presentation_support, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceSurfaceCapabilities2KHR")
    return Ffi.ptr_add(vk_get_surface_caps, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceSurfaceFormatsKHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceSurfaceFormats2KHR")
    return Ffi.ptr_add(vk_get_surface_formats, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceSurfacePresentModesKHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceSurfacePresentModes2EXT")
    return Ffi.ptr_add(vk_get_surface_present_modes, 0)
  end
  Ffi.null
end

def lookup_phys_dev_proc(p_name: RawPtr) -> RawPtr
  if cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceProperties")
    return Ffi.ptr_add(vk_get_physical_device_properties, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceProperties2") || cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceProperties2KHR")
    return Ffi.ptr_add(vk_get_physical_device_properties2, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceFeatures")
    return Ffi.ptr_add(vk_get_physical_device_features, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceFeatures2") || cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceFeatures2KHR")
    return Ffi.ptr_add(vk_get_physical_device_features2, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceMemoryProperties")
    return Ffi.ptr_add(vk_get_physical_device_memory_properties, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceMemoryProperties2") || cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceMemoryProperties2KHR")
    return Ffi.ptr_add(vk_get_physical_device_memory_properties2, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceQueueFamilyProperties")
    return Ffi.ptr_add(vk_get_physical_device_queue_family_properties, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceQueueFamilyProperties2") || cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceQueueFamilyProperties2KHR")
    return Ffi.ptr_add(vk_get_physical_device_queue_family_properties2, 0)
  elsif cstr_ptr_eq?(p_name, "vkEnumerateDeviceExtensionProperties")
    return Ffi.ptr_add(vk_enumerate_device_extension_properties, 0)
  elsif cstr_ptr_eq?(p_name, "vkEnumerateDeviceLayerProperties")
    return Ffi.ptr_add(vk_enumerate_device_layer_properties, 0)
  elsif cstr_ptr_eq?(p_name, "vkCreateDevice")
    return Ffi.ptr_add(vk_create_device, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceFormatProperties") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceFormatProperties2") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceFormatProperties2KHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceSparseImageFormatProperties") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceSparseImageFormatProperties2") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceSparseImageFormatProperties2KHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceExternalBufferProperties") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceExternalBufferPropertiesKHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceExternalFenceProperties") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceExternalFencePropertiesKHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceExternalSemaphoreProperties") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR")
    return Ffi.ptr_add(vk_void_entrypoint, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceImageFormatProperties") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceImageFormatProperties2") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceImageFormatProperties2KHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceToolProperties") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceToolPropertiesEXT") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR") ||
        cstr_ptr_eq?(p_name, "vkGetPhysicalDeviceFragmentShadingRatesKHR")
    return Ffi.ptr_add(vk_result_ok_entrypoint, 0)
  end
  lookup_wsi_instance_proc(p_name)
end

def lookup_vk13_cmd_proc(p_name: RawPtr) -> RawPtr
  if cstr_ptr_eq?(p_name, "vkCmdBeginRendering") || cstr_ptr_eq?(p_name, "vkCmdBeginRenderingKHR") ||
     cstr_ptr_eq?(p_name, "vkCmdEndRendering") || cstr_ptr_eq?(p_name, "vkCmdEndRenderingKHR") ||
     cstr_ptr_eq?(p_name, "vkCmdBindPipeline") || cstr_ptr_eq?(p_name, "vkCmdBindDescriptorSets") ||
     cstr_ptr_eq?(p_name, "vkCmdBindDescriptorSets2") || cstr_ptr_eq?(p_name, "vkCmdBindDescriptorSets2KHR") ||
     cstr_ptr_eq?(p_name, "vkCmdBindVertexBuffers") || cstr_ptr_eq?(p_name, "vkCmdBindVertexBuffers2") ||
     cstr_ptr_eq?(p_name, "vkCmdBindVertexBuffers2EXT") || cstr_ptr_eq?(p_name, "vkCmdBindIndexBuffer") ||
     cstr_ptr_eq?(p_name, "vkCmdBindIndexBuffer2") || cstr_ptr_eq?(p_name, "vkCmdBindIndexBuffer2KHR") ||
     cstr_ptr_eq?(p_name, "vkCmdDraw") || cstr_ptr_eq?(p_name, "vkCmdDrawIndexed") ||
     cstr_ptr_eq?(p_name, "vkCmdDrawIndirect") || cstr_ptr_eq?(p_name, "vkCmdDrawIndexedIndirect") ||
     cstr_ptr_eq?(p_name, "vkCmdDrawIndirectCount") || cstr_ptr_eq?(p_name, "vkCmdDrawIndirectCountKHR") ||
     cstr_ptr_eq?(p_name, "vkCmdDrawIndexedIndirectCount") || cstr_ptr_eq?(p_name, "vkCmdDrawIndexedIndirectCountKHR") ||
     cstr_ptr_eq?(p_name, "vkCmdDrawIndirectByteCountEXT") || cstr_ptr_eq?(p_name, "vkCmdDrawMeshTasksEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdDrawMeshTasksIndirectEXT") || cstr_ptr_eq?(p_name, "vkCmdDrawMeshTasksIndirectCountEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdDispatch") || cstr_ptr_eq?(p_name, "vkCmdDispatchBase") ||
     cstr_ptr_eq?(p_name, "vkCmdDispatchBaseKHR") || cstr_ptr_eq?(p_name, "vkCmdDispatchIndirect") ||
     cstr_ptr_eq?(p_name, "vkCmdCopyBuffer") || cstr_ptr_eq?(p_name, "vkCmdCopyBuffer2") ||
     cstr_ptr_eq?(p_name, "vkCmdCopyBuffer2KHR") || cstr_ptr_eq?(p_name, "vkCmdCopyImage") ||
     cstr_ptr_eq?(p_name, "vkCmdCopyImage2") || cstr_ptr_eq?(p_name, "vkCmdCopyImage2KHR") ||
     cstr_ptr_eq?(p_name, "vkCmdCopyBufferToImage") || cstr_ptr_eq?(p_name, "vkCmdCopyBufferToImage2") ||
     cstr_ptr_eq?(p_name, "vkCmdCopyBufferToImage2KHR") || cstr_ptr_eq?(p_name, "vkCmdCopyImageToBuffer") ||
     cstr_ptr_eq?(p_name, "vkCmdCopyImageToBuffer2") || cstr_ptr_eq?(p_name, "vkCmdCopyImageToBuffer2KHR") ||
     cstr_ptr_eq?(p_name, "vkCmdBlitImage") || cstr_ptr_eq?(p_name, "vkCmdBlitImage2") ||
     cstr_ptr_eq?(p_name, "vkCmdBlitImage2KHR") || cstr_ptr_eq?(p_name, "vkCmdResolveImage") ||
     cstr_ptr_eq?(p_name, "vkCmdResolveImage2") || cstr_ptr_eq?(p_name, "vkCmdResolveImage2KHR") ||
     cstr_ptr_eq?(p_name, "vkCmdFillBuffer") || cstr_ptr_eq?(p_name, "vkCmdUpdateBuffer") ||
     cstr_ptr_eq?(p_name, "vkCmdClearColorImage") || cstr_ptr_eq?(p_name, "vkCmdClearDepthStencilImage") ||
     cstr_ptr_eq?(p_name, "vkCmdClearAttachments") || cstr_ptr_eq?(p_name, "vkCmdPipelineBarrier") ||
     cstr_ptr_eq?(p_name, "vkCmdPipelineBarrier2") || cstr_ptr_eq?(p_name, "vkCmdPipelineBarrier2KHR") ||
     cstr_ptr_eq?(p_name, "vkCmdPushConstants") || cstr_ptr_eq?(p_name, "vkCmdPushConstants2") ||
     cstr_ptr_eq?(p_name, "vkCmdPushConstants2KHR") || cstr_ptr_eq?(p_name, "vkCmdPushDescriptorSet") ||
     cstr_ptr_eq?(p_name, "vkCmdPushDescriptorSetKHR") || cstr_ptr_eq?(p_name, "vkCmdPushDescriptorSet2") ||
     cstr_ptr_eq?(p_name, "vkCmdPushDescriptorSet2KHR") || cstr_ptr_eq?(p_name, "vkCmdPushDescriptorSetWithTemplate") ||
     cstr_ptr_eq?(p_name, "vkCmdPushDescriptorSetWithTemplateKHR") || cstr_ptr_eq?(p_name, "vkCmdPushDescriptorSetWithTemplate2") ||
     cstr_ptr_eq?(p_name, "vkCmdPushDescriptorSetWithTemplate2KHR") || cstr_ptr_eq?(p_name, "vkCmdBeginRenderPass") ||
     cstr_ptr_eq?(p_name, "vkCmdBeginRenderPass2") || cstr_ptr_eq?(p_name, "vkCmdBeginRenderPass2KHR") ||
     cstr_ptr_eq?(p_name, "vkCmdNextSubpass") || cstr_ptr_eq?(p_name, "vkCmdNextSubpass2") ||
     cstr_ptr_eq?(p_name, "vkCmdNextSubpass2KHR") || cstr_ptr_eq?(p_name, "vkCmdEndRenderPass") ||
     cstr_ptr_eq?(p_name, "vkCmdEndRenderPass2") || cstr_ptr_eq?(p_name, "vkCmdEndRenderPass2KHR") ||
     cstr_ptr_eq?(p_name, "vkCmdExecuteCommands") || cstr_ptr_eq?(p_name, "vkCmdBeginQuery") ||
     cstr_ptr_eq?(p_name, "vkCmdBeginQueryIndexedEXT") || cstr_ptr_eq?(p_name, "vkCmdEndQuery") ||
     cstr_ptr_eq?(p_name, "vkCmdEndQueryIndexedEXT") || cstr_ptr_eq?(p_name, "vkCmdResetQueryPool") ||
     cstr_ptr_eq?(p_name, "vkCmdCopyQueryPoolResults") || cstr_ptr_eq?(p_name, "vkCmdWriteTimestamp") ||
     cstr_ptr_eq?(p_name, "vkCmdWriteTimestamp2") || cstr_ptr_eq?(p_name, "vkCmdWriteTimestamp2KHR") ||
     cstr_ptr_eq?(p_name, "vkCmdSetEvent") || cstr_ptr_eq?(p_name, "vkCmdSetEvent2") ||
     cstr_ptr_eq?(p_name, "vkCmdSetEvent2KHR") || cstr_ptr_eq?(p_name, "vkCmdResetEvent") ||
     cstr_ptr_eq?(p_name, "vkCmdResetEvent2") || cstr_ptr_eq?(p_name, "vkCmdResetEvent2KHR") ||
     cstr_ptr_eq?(p_name, "vkCmdWaitEvents") || cstr_ptr_eq?(p_name, "vkCmdWaitEvents2") ||
     cstr_ptr_eq?(p_name, "vkCmdWaitEvents2KHR") || cstr_ptr_eq?(p_name, "vkCmdBeginConditionalRenderingEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdEndConditionalRenderingEXT") || cstr_ptr_eq?(p_name, "vkCmdBeginTransformFeedbackEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdEndTransformFeedbackEXT") || cstr_ptr_eq?(p_name, "vkCmdBindTransformFeedbackBuffersEXT")
    return Ffi.ptr_add(vk_void_entrypoint, 0)
  end
  # Extended dynamic state 1/2/3 & core vkCmdSet*
  if cstr_ptr_eq?(p_name, "vkCmdSetViewport") || cstr_ptr_eq?(p_name, "vkCmdSetScissor") ||
     cstr_ptr_eq?(p_name, "vkCmdSetLineWidth") || cstr_ptr_eq?(p_name, "vkCmdSetDepthBias") ||
     cstr_ptr_eq?(p_name, "vkCmdSetBlendConstants") || cstr_ptr_eq?(p_name, "vkCmdSetDepthBounds") ||
     cstr_ptr_eq?(p_name, "vkCmdSetStencilCompareMask") || cstr_ptr_eq?(p_name, "vkCmdSetStencilWriteMask") ||
     cstr_ptr_eq?(p_name, "vkCmdSetStencilReference") || cstr_ptr_eq?(p_name, "vkCmdSetDeviceMask") ||
     cstr_ptr_eq?(p_name, "vkCmdSetDeviceMaskKHR") || cstr_ptr_eq?(p_name, "vkCmdSetCullMode") ||
     cstr_ptr_eq?(p_name, "vkCmdSetCullModeEXT") || cstr_ptr_eq?(p_name, "vkCmdSetFrontFace") ||
     cstr_ptr_eq?(p_name, "vkCmdSetFrontFaceEXT") || cstr_ptr_eq?(p_name, "vkCmdSetPrimitiveTopology") ||
     cstr_ptr_eq?(p_name, "vkCmdSetPrimitiveTopologyEXT") || cstr_ptr_eq?(p_name, "vkCmdSetViewportWithCount") ||
     cstr_ptr_eq?(p_name, "vkCmdSetViewportWithCountEXT") || cstr_ptr_eq?(p_name, "vkCmdSetScissorWithCount") ||
     cstr_ptr_eq?(p_name, "vkCmdSetScissorWithCountEXT") || cstr_ptr_eq?(p_name, "vkCmdSetDepthTestEnable") ||
     cstr_ptr_eq?(p_name, "vkCmdSetDepthTestEnableEXT") || cstr_ptr_eq?(p_name, "vkCmdSetDepthWriteEnable") ||
     cstr_ptr_eq?(p_name, "vkCmdSetDepthWriteEnableEXT") || cstr_ptr_eq?(p_name, "vkCmdSetDepthCompareOp") ||
     cstr_ptr_eq?(p_name, "vkCmdSetDepthCompareOpEXT") || cstr_ptr_eq?(p_name, "vkCmdSetDepthBoundsTestEnable") ||
     cstr_ptr_eq?(p_name, "vkCmdSetDepthBoundsTestEnableEXT") || cstr_ptr_eq?(p_name, "vkCmdSetStencilTestEnable") ||
     cstr_ptr_eq?(p_name, "vkCmdSetStencilTestEnableEXT") || cstr_ptr_eq?(p_name, "vkCmdSetStencilOp") ||
     cstr_ptr_eq?(p_name, "vkCmdSetStencilOpEXT") || cstr_ptr_eq?(p_name, "vkCmdSetRasterizerDiscardEnable") ||
     cstr_ptr_eq?(p_name, "vkCmdSetRasterizerDiscardEnableEXT") || cstr_ptr_eq?(p_name, "vkCmdSetDepthBiasEnable") ||
     cstr_ptr_eq?(p_name, "vkCmdSetDepthBiasEnableEXT") || cstr_ptr_eq?(p_name, "vkCmdSetPrimitiveRestartEnable") ||
     cstr_ptr_eq?(p_name, "vkCmdSetPrimitiveRestartEnableEXT") || cstr_ptr_eq?(p_name, "vkCmdSetPatchControlPointsEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetLogicOpEXT") || cstr_ptr_eq?(p_name, "vkCmdSetLogicOpEnableEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetLineStipple") || cstr_ptr_eq?(p_name, "vkCmdSetLineStippleEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetLineStippleKHR") || cstr_ptr_eq?(p_name, "vkCmdSetLineStippleEnableEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetLineRasterizationModeEXT") || cstr_ptr_eq?(p_name, "vkCmdSetPolygonModeEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetTessellationDomainOriginEXT") || cstr_ptr_eq?(p_name, "vkCmdSetDepthClampEnableEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetDepthClipEnableEXT") || cstr_ptr_eq?(p_name, "vkCmdSetDepthClipNegativeOneToOneEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetRasterizationSamplesEXT") || cstr_ptr_eq?(p_name, "vkCmdSetSampleMaskEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetAlphaToCoverageEnableEXT") || cstr_ptr_eq?(p_name, "vkCmdSetAlphaToOneEnableEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetColorBlendEnableEXT") || cstr_ptr_eq?(p_name, "vkCmdSetColorBlendEquationEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetColorWriteMaskEXT") || cstr_ptr_eq?(p_name, "vkCmdSetColorWriteEnableEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetColorBlendAdvancedEXT") || cstr_ptr_eq?(p_name, "vkCmdSetConservativeRasterizationModeEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetExtraPrimitiveOverestimationSizeEXT") || cstr_ptr_eq?(p_name, "vkCmdSetProvokingVertexModeEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetRasterizationStreamEXT") || cstr_ptr_eq?(p_name, "vkCmdSetSampleLocationsEnableEXT") ||
     cstr_ptr_eq?(p_name, "vkCmdSetFragmentShadingRateKHR") || cstr_ptr_eq?(p_name, "vkCmdSetRenderingAttachmentLocations") ||
     cstr_ptr_eq?(p_name, "vkCmdSetRenderingAttachmentLocationsKHR") || cstr_ptr_eq?(p_name, "vkCmdSetRenderingInputAttachmentIndices") ||
     cstr_ptr_eq?(p_name, "vkCmdSetRenderingInputAttachmentIndicesKHR")
    return Ffi.ptr_add(vk_void_entrypoint, 0)
  end
  Ffi.null
end

def lookup_device_ok_or_void_proc(p_name: RawPtr) -> RawPtr
  if cstr_ptr_eq?(p_name, "vkFlushMappedMemoryRanges") || cstr_ptr_eq?(p_name, "vkInvalidateMappedMemoryRanges") ||
     cstr_ptr_eq?(p_name, "vkBindBufferMemory") || cstr_ptr_eq?(p_name, "vkBindBufferMemory2") ||
     cstr_ptr_eq?(p_name, "vkBindBufferMemory2KHR") || cstr_ptr_eq?(p_name, "vkBindImageMemory") ||
     cstr_ptr_eq?(p_name, "vkBindImageMemory2") || cstr_ptr_eq?(p_name, "vkBindImageMemory2KHR") ||
     cstr_ptr_eq?(p_name, "vkQueueSubmit") || cstr_ptr_eq?(p_name, "vkQueueSubmit2") ||
     cstr_ptr_eq?(p_name, "vkQueueSubmit2KHR") || cstr_ptr_eq?(p_name, "vkQueueWaitIdle") ||
     cstr_ptr_eq?(p_name, "vkDeviceWaitIdle") || cstr_ptr_eq?(p_name, "vkQueueBindSparse") ||
     cstr_ptr_eq?(p_name, "vkResetFences") || cstr_ptr_eq?(p_name, "vkGetFenceStatus") ||
     cstr_ptr_eq?(p_name, "vkWaitForFences") || cstr_ptr_eq?(p_name, "vkWaitSemaphores") ||
     cstr_ptr_eq?(p_name, "vkWaitSemaphoresKHR") || cstr_ptr_eq?(p_name, "vkSignalSemaphore") ||
     cstr_ptr_eq?(p_name, "vkSignalSemaphoreKHR") || cstr_ptr_eq?(p_name, "vkGetSemaphoreWin32HandleKHR") ||
     cstr_ptr_eq?(p_name, "vkImportSemaphoreWin32HandleKHR") || cstr_ptr_eq?(p_name, "vkGetEventStatus") ||
     cstr_ptr_eq?(p_name, "vkSetEvent") || cstr_ptr_eq?(p_name, "vkResetEvent") ||
     cstr_ptr_eq?(p_name, "vkGetQueryPoolResults") || cstr_ptr_eq?(p_name, "vkGetPipelineCacheData") ||
     cstr_ptr_eq?(p_name, "vkMergePipelineCaches") || cstr_ptr_eq?(p_name, "vkResetDescriptorPool") ||
     cstr_ptr_eq?(p_name, "vkAllocateDescriptorSets") || cstr_ptr_eq?(p_name, "vkFreeDescriptorSets") ||
     cstr_ptr_eq?(p_name, "vkResetCommandPool") || cstr_ptr_eq?(p_name, "vkBeginCommandBuffer") ||
     cstr_ptr_eq?(p_name, "vkEndCommandBuffer") || cstr_ptr_eq?(p_name, "vkResetCommandBuffer") ||
     cstr_ptr_eq?(p_name, "vkSetPrivateData") || cstr_ptr_eq?(p_name, "vkSetPrivateDataEXT") ||
     cstr_ptr_eq?(p_name, "vkGetCalibratedTimestampsEXT") || cstr_ptr_eq?(p_name, "vkGetCalibratedTimestampsKHR") ||
     cstr_ptr_eq?(p_name, "vkQueuePresentKHR") || cstr_ptr_eq?(p_name, "vkWaitForPresentKHR") ||
     cstr_ptr_eq?(p_name, "vkGetDeviceGroupSurfacePresentModes2EXT") || cstr_ptr_eq?(p_name, "vkGetRefreshCycleDurationGOOGLE") ||
     cstr_ptr_eq?(p_name, "vkGetPastPresentationTimingGOOGLE") || cstr_ptr_eq?(p_name, "vkAcquireFullScreenExclusiveModeEXT") ||
     cstr_ptr_eq?(p_name, "vkReleaseFullScreenExclusiveModeEXT")
    return Ffi.ptr_add(vk_result_ok_entrypoint, 0)
  elsif cstr_ptr_eq?(p_name, "vkFreeCommandBuffers") || cstr_ptr_eq?(p_name, "vkTrimCommandPool") ||
        cstr_ptr_eq?(p_name, "vkTrimCommandPoolKHR") || cstr_ptr_eq?(p_name, "vkUpdateDescriptorSets") ||
        cstr_ptr_eq?(p_name, "vkUpdateDescriptorSetWithTemplate") || cstr_ptr_eq?(p_name, "vkUpdateDescriptorSetWithTemplateKHR") ||
        cstr_ptr_eq?(p_name, "vkGetDescriptorSetLayoutSupport") || cstr_ptr_eq?(p_name, "vkGetDescriptorSetLayoutSupportKHR") ||
        cstr_ptr_eq?(p_name, "vkGetDeviceMemoryCommitment") || cstr_ptr_eq?(p_name, "vkGetImageSparseMemoryRequirements") ||
        cstr_ptr_eq?(p_name, "vkGetImageSparseMemoryRequirements2") || cstr_ptr_eq?(p_name, "vkGetImageSparseMemoryRequirements2KHR") ||
        cstr_ptr_eq?(p_name, "vkGetDeviceImageSparseMemoryRequirements") || cstr_ptr_eq?(p_name, "vkGetDeviceImageSparseMemoryRequirementsKHR") ||
        cstr_ptr_eq?(p_name, "vkGetImageSubresourceLayout") || cstr_ptr_eq?(p_name, "vkGetImageSubresourceLayout2") ||
        cstr_ptr_eq?(p_name, "vkGetImageSubresourceLayout2EXT") || cstr_ptr_eq?(p_name, "vkGetImageSubresourceLayout2KHR") ||
        cstr_ptr_eq?(p_name, "vkGetDeviceImageSubresourceLayout") || cstr_ptr_eq?(p_name, "vkGetDeviceImageSubresourceLayoutKHR") ||
        cstr_ptr_eq?(p_name, "vkGetRenderAreaGranularity") || cstr_ptr_eq?(p_name, "vkGetRenderingAreaGranularity") ||
        cstr_ptr_eq?(p_name, "vkGetRenderingAreaGranularityKHR") || cstr_ptr_eq?(p_name, "vkResetQueryPool") ||
        cstr_ptr_eq?(p_name, "vkResetQueryPoolEXT") || cstr_ptr_eq?(p_name, "vkGetPrivateData") ||
        cstr_ptr_eq?(p_name, "vkGetPrivateDataEXT") || cstr_ptr_eq?(p_name, "vkGetDeviceGroupPeerMemoryFeatures") ||
        cstr_ptr_eq?(p_name, "vkGetDeviceGroupPeerMemoryFeaturesKHR")
    return Ffi.ptr_add(vk_void_entrypoint, 0)
  end
  lookup_vk13_cmd_proc(p_name)
end

def lookup_device_proc(p_name: RawPtr) -> RawPtr
  if cstr_ptr_eq?(p_name, "vkGetDeviceProcAddr")
    return Ffi.ptr_add(vk_get_device_proc_addr, 0)
  elsif cstr_ptr_eq?(p_name, "vkDestroyDevice")
    return Ffi.ptr_add(vk_destroy_device, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetDeviceQueue")
    return Ffi.ptr_add(vk_get_device_queue, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetDeviceQueue2")
    return Ffi.ptr_add(vk_get_device_queue2, 0)
  elsif cstr_ptr_eq?(p_name, "vkAllocateMemory")
    return Ffi.ptr_add(vk_allocate_memory, 0)
  elsif cstr_ptr_eq?(p_name, "vkFreeMemory")
    return Ffi.ptr_add(vk_free_memory, 0)
  elsif cstr_ptr_eq?(p_name, "vkMapMemory")
    return Ffi.ptr_add(vk_map_memory, 0)
  elsif cstr_ptr_eq?(p_name, "vkMapMemory2") || cstr_ptr_eq?(p_name, "vkMapMemory2KHR")
    return Ffi.ptr_add(vk_map_memory2, 0)
  elsif cstr_ptr_eq?(p_name, "vkUnmapMemory")
    return Ffi.ptr_add(vk_unmap_memory, 0)
  elsif cstr_ptr_eq?(p_name, "vkUnmapMemory2") || cstr_ptr_eq?(p_name, "vkUnmapMemory2KHR")
    return Ffi.ptr_add(vk_unmap_memory2, 0)
  elsif cstr_ptr_eq?(p_name, "vkCreateBuffer") || cstr_ptr_eq?(p_name, "vkCreateBufferView") ||
        cstr_ptr_eq?(p_name, "vkCreateImage") || cstr_ptr_eq?(p_name, "vkCreateImageView") ||
        cstr_ptr_eq?(p_name, "vkCreateFence") || cstr_ptr_eq?(p_name, "vkCreateSemaphore") ||
        cstr_ptr_eq?(p_name, "vkCreateEvent") || cstr_ptr_eq?(p_name, "vkCreateQueryPool") ||
        cstr_ptr_eq?(p_name, "vkCreateShaderModule") || cstr_ptr_eq?(p_name, "vkCreatePipelineCache") ||
        cstr_ptr_eq?(p_name, "vkCreatePipelineLayout") || cstr_ptr_eq?(p_name, "vkCreateDescriptorSetLayout") ||
        cstr_ptr_eq?(p_name, "vkCreateDescriptorPool") || cstr_ptr_eq?(p_name, "vkCreateDescriptorUpdateTemplate") ||
        cstr_ptr_eq?(p_name, "vkCreateDescriptorUpdateTemplateKHR") || cstr_ptr_eq?(p_name, "vkCreateSampler") ||
        cstr_ptr_eq?(p_name, "vkCreateSamplerYcbcrConversion") || cstr_ptr_eq?(p_name, "vkCreateSamplerYcbcrConversionKHR") ||
        cstr_ptr_eq?(p_name, "vkCreateRenderPass") || cstr_ptr_eq?(p_name, "vkCreateRenderPass2") ||
        cstr_ptr_eq?(p_name, "vkCreateRenderPass2KHR") || cstr_ptr_eq?(p_name, "vkCreateFramebuffer") ||
        cstr_ptr_eq?(p_name, "vkCreateCommandPool") || cstr_ptr_eq?(p_name, "vkCreatePrivateDataSlot") ||
        cstr_ptr_eq?(p_name, "vkCreatePrivateDataSlotEXT") || cstr_ptr_eq?(p_name, "vkCreateSwapchainKHR")
    return Ffi.ptr_add(vk_create_nondisp_obj, 0)
  elsif cstr_ptr_eq?(p_name, "vkDestroyBuffer") || cstr_ptr_eq?(p_name, "vkDestroyBufferView") ||
        cstr_ptr_eq?(p_name, "vkDestroyImage") || cstr_ptr_eq?(p_name, "vkDestroyImageView") ||
        cstr_ptr_eq?(p_name, "vkDestroyFence") || cstr_ptr_eq?(p_name, "vkDestroySemaphore") ||
        cstr_ptr_eq?(p_name, "vkDestroyEvent") || cstr_ptr_eq?(p_name, "vkDestroyQueryPool") ||
        cstr_ptr_eq?(p_name, "vkDestroyShaderModule") || cstr_ptr_eq?(p_name, "vkDestroyPipelineCache") ||
        cstr_ptr_eq?(p_name, "vkDestroyPipelineLayout") || cstr_ptr_eq?(p_name, "vkDestroyPipeline") ||
        cstr_ptr_eq?(p_name, "vkDestroyDescriptorSetLayout") || cstr_ptr_eq?(p_name, "vkDestroyDescriptorPool") ||
        cstr_ptr_eq?(p_name, "vkDestroyDescriptorUpdateTemplate") || cstr_ptr_eq?(p_name, "vkDestroyDescriptorUpdateTemplateKHR") ||
        cstr_ptr_eq?(p_name, "vkDestroySampler") || cstr_ptr_eq?(p_name, "vkDestroySamplerYcbcrConversion") ||
        cstr_ptr_eq?(p_name, "vkDestroySamplerYcbcrConversionKHR") || cstr_ptr_eq?(p_name, "vkDestroyRenderPass") ||
        cstr_ptr_eq?(p_name, "vkDestroyFramebuffer") || cstr_ptr_eq?(p_name, "vkDestroyCommandPool") ||
        cstr_ptr_eq?(p_name, "vkDestroyPrivateDataSlot") || cstr_ptr_eq?(p_name, "vkDestroyPrivateDataSlotEXT") ||
        cstr_ptr_eq?(p_name, "vkDestroySwapchainKHR")
    return Ffi.ptr_add(vk_destroy_nondisp_obj, 0)
  elsif cstr_ptr_eq?(p_name, "vkCreateGraphicsPipelines") || cstr_ptr_eq?(p_name, "vkCreateComputePipelines")
    return Ffi.ptr_add(vk_create_pipelines, 0)
  elsif cstr_ptr_eq?(p_name, "vkAllocateCommandBuffers")
    return Ffi.ptr_add(vk_allocate_command_buffers, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetBufferMemoryRequirements") || cstr_ptr_eq?(p_name, "vkGetImageMemoryRequirements")
    return Ffi.ptr_add(vk_get_mem_reqs, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetBufferMemoryRequirements2") || cstr_ptr_eq?(p_name, "vkGetBufferMemoryRequirements2KHR") ||
        cstr_ptr_eq?(p_name, "vkGetDeviceBufferMemoryRequirements") || cstr_ptr_eq?(p_name, "vkGetDeviceBufferMemoryRequirementsKHR") ||
        cstr_ptr_eq?(p_name, "vkGetImageMemoryRequirements2") || cstr_ptr_eq?(p_name, "vkGetImageMemoryRequirements2KHR") ||
        cstr_ptr_eq?(p_name, "vkGetDeviceImageMemoryRequirements") || cstr_ptr_eq?(p_name, "vkGetDeviceImageMemoryRequirementsKHR")
    return Ffi.ptr_add(vk_get_mem_reqs2, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetBufferDeviceAddress") || cstr_ptr_eq?(p_name, "vkGetBufferDeviceAddressKHR") ||
        cstr_ptr_eq?(p_name, "vkGetBufferDeviceAddressEXT") || cstr_ptr_eq?(p_name, "vkGetBufferOpaqueCaptureAddress") ||
        cstr_ptr_eq?(p_name, "vkGetBufferOpaqueCaptureAddressKHR") || cstr_ptr_eq?(p_name, "vkGetDeviceMemoryOpaqueCaptureAddress") ||
        cstr_ptr_eq?(p_name, "vkGetDeviceMemoryOpaqueCaptureAddressKHR")
    return Ffi.ptr_add(vk_get_u64_addr, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetSemaphoreCounterValue") || cstr_ptr_eq?(p_name, "vkGetSemaphoreCounterValueKHR")
    return Ffi.ptr_add(vk_get_semaphore_counter_value, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetSwapchainImagesKHR")
    return Ffi.ptr_add(vk_get_swapchain_images, 0)
  elsif cstr_ptr_eq?(p_name, "vkAcquireNextImageKHR")
    return Ffi.ptr_add(vk_acquire_next_image, 0)
  elsif cstr_ptr_eq?(p_name, "vkAcquireNextImage2KHR")
    return Ffi.ptr_add(vk_acquire_next_image2, 0)
  end
  lookup_device_ok_or_void_proc(p_name)
end

# ============================================================================
# 6. Exported Khronos Vulkan ICD C-ABI Entrypoints (`#[export]`, `#[extern_c(no_unwind)]`)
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

#[export("vkEnumerateInstanceExtensionProperties")]
#[extern_c(no_unwind)]
pub def vk_enumerate_instance_extension_properties(_p_layer_name: RawPtr, p_property_count: RawPtr, p_properties: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_property_count)
  total: UInt32 = 8_u32
  if Ffi.null?(p_properties)
    Mem.volatile_write_u32(p_property_count, total)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_property_count)
  to_w = if cap < total then cap else total end
  if to_w > 0_u32 then write_ext_prop(p_properties, 0_u32, "VK_KHR_surface", 25_u32) end
  if to_w > 1_u32 then write_ext_prop(p_properties, 1_u32, "VK_KHR_get_physical_device_properties2", 2_u32) end
  if to_w > 2_u32 then write_ext_prop(p_properties, 2_u32, "VK_KHR_get_surface_capabilities2", 1_u32) end
  if to_w > 3_u32 then write_ext_prop(p_properties, 3_u32, "VK_EXT_headless_surface", 1_u32) end
  if to_w > 4_u32 then write_ext_prop(p_properties, 4_u32, "VK_KHR_xcb_surface", 6_u32) end
  if to_w > 5_u32 then write_ext_prop(p_properties, 5_u32, "VK_KHR_xlib_surface", 6_u32) end
  if to_w > 6_u32 then write_ext_prop(p_properties, 6_u32, "VK_KHR_wayland_surface", 6_u32) end
  if to_w > 7_u32 then write_ext_prop(p_properties, 7_u32, "VK_KHR_win32_surface", 6_u32) end
  Mem.volatile_write_u32(p_property_count, to_w)
  if to_w < total then 5_i32 else sc.VK_SUCCESS end
end

#[export("vk_icdGetInstanceProcAddr")]
#[extern_c(no_unwind)]
pub def vk_icd_get_instance_proc_addr(instance: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(p_name)
  if cstr_ptr_eq?(p_name, "vkEnumerateInstanceVersion")
    return Ffi.ptr_add(vk_enumerate_instance_version, 0)
  elsif cstr_ptr_eq?(p_name, "vkEnumerateInstanceLayerProperties")
    return Ffi.ptr_add(vk_enumerate_instance_layer_properties, 0)
  elsif cstr_ptr_eq?(p_name, "vkEnumerateInstanceExtensionProperties")
    return Ffi.ptr_add(vk_enumerate_instance_extension_properties, 0)
  elsif cstr_ptr_eq?(p_name, "vkCreateInstance")
    return Ffi.ptr_add(vk_create_instance, 0)
  elsif cstr_ptr_eq?(p_name, "vkGetInstanceProcAddr")
    return Ffi.ptr_add(vk_icd_get_instance_proc_addr, 0)
  end
  return Ffi.null if Ffi.null?(instance)
  if cstr_ptr_eq?(p_name, "vkDestroyInstance")
    return Ffi.ptr_add(vk_destroy_instance, 0)
  elsif cstr_ptr_eq?(p_name, "vkEnumeratePhysicalDevices")
    return Ffi.ptr_add(vk_enumerate_physical_devices, 0)
  elsif cstr_ptr_eq?(p_name, "vkEnumeratePhysicalDeviceGroups") ||
        cstr_ptr_eq?(p_name, "vkEnumeratePhysicalDeviceGroupsKHR")
    return Ffi.ptr_add(vk_enumerate_physical_device_groups, 0)
  end
  p_phys = lookup_phys_dev_proc(p_name)
  return p_phys if !Ffi.null?(p_phys)
  lookup_device_proc(p_name)
end

#[export("vk_icdGetPhysicalDeviceProcAddr")]
#[extern_c(no_unwind)]
pub def vk_icd_get_physical_device_proc_addr(instance: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(instance) || Ffi.null?(p_name)
  lookup_phys_dev_proc(p_name)
end

#[export("vkGetDeviceProcAddr")]
#[extern_c(no_unwind)]
pub def vk_get_device_proc_addr(device: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(device) || Ffi.null?(p_name)
  lookup_device_proc(p_name)
end
