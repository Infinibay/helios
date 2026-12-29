# Helios Host — Multi-Vendor GPU Backend (Vulkan Loader FFI + Dynamic CUDA Probe +
# Formally Verified `helios-ops` Safety Invariants).
#
# Multi-vendor & `helios-ops` safety invariants enforced here:
# 1. ZERO NVIDIA-only link dependencies: Vulkan uses vendor-neutral `libvulkan.so.1`
#    (works identically on NVIDIA, AMD RADV, Intel ANV, and Lavapipe); CUDA is probed
#    strictly via dynamic `dlopen("libcuda.so.1")` + `dlsym` with clean fallback when absent.
# 2. Headless host device extension filter (`filter_host_device_extensions`):
#    NEVER enables `VK_KHR_swapchain` or `VK_KHR_swapchain_mutable_format` on headless host.
# 3. Buffer usage sanitizer (`sanitize_buffer_usage`):
#    Masks `VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT` unless `VK_EXT_conditional_rendering`
#    is enabled, and masks `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT` when BDA is disallowed.
# 4. Timestamp query queue gating (`queue_supports_timestamps?`):
#    ONLY queues with `GRAPHICS` or `COMPUTE` capability and `timestampValidBits > 0`
#    (NEVER pure `TRANSFER` queues).
# 5. Fallback `HOST_VISIBLE` memory zero-init policy (`memory_requires_zero_init?`):
#    Always zero-initializes non-SHM `HOST_VISIBLE` allocations to prevent stale VRAM leakage.
# 6. Safe `VK_EXT_device_fault` two-call allocation clamping (`clamp_device_fault_count`).
# 7. Multi-GPU auto-selection (`select_best_gpu_index`): explicit index if provided, else
#    discrete > integrated > virtual > cpu, then largest `device_local` VRAM, then lowest index.

module HeliosHostGpuBackend

import config as cfg
import std.core.endian as endian
import std.os.ffi as ffi

# ============================================================================
# 1. Vulkan & CUDA Constants
# ============================================================================

pub const VK_SUCCESS: Int32 = 0_i32
pub const VK_INCOMPLETE: Int32 = 5_i32

pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: UInt32 = 0_u32
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: UInt32 = 1_u32

pub const VK_API_VERSION_1_3: UInt32 = 0x0040_3000_u32  # VK_MAKE_API_VERSION(0, 1, 3, 0)

pub const VK_PHYSICAL_DEVICE_TYPE_OTHER: UInt32 = 0_u32
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: UInt32 = 1_u32
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: UInt32 = 2_u32
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: UInt32 = 3_u32
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: UInt32 = 4_u32

pub const VK_QUEUE_GRAPHICS_BIT: UInt32 = 0x0000_0001_u32
pub const VK_QUEUE_COMPUTE_BIT: UInt32 = 0x0000_0002_u32
pub const VK_QUEUE_TRANSFER_BIT: UInt32 = 0x0000_0004_u32

pub const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: UInt32 = 0x0000_0001_u32
pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: UInt32 = 0x0000_0001_u32
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: UInt32 = 0x0000_0002_u32

pub const VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT: UInt32 = 0x0000_0200_u32
pub const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: UInt32 = 0x0002_0000_u32

pub const MAX_DEVICE_FAULT_ITEMS: UInt32 = 4096_u32
pub const MAX_ENUMERATED_GPUS: UInt32 = 16_u32

# CUDA result codes (matching `helios-proto/src/cuda.rs`)
pub const CUDA_SUCCESS: UInt32 = 0_u32
pub const CUDA_ERROR_INVALID_VALUE: UInt32 = 1_u32
pub const CUDA_ERROR_OUT_OF_MEMORY: UInt32 = 2_u32
pub const CUDA_ERROR_NO_DEVICE: UInt32 = 100_u32
pub const CUDA_ERROR_INVALID_DEVICE: UInt32 = 101_u32
pub const CUDA_ERROR_INVALID_HANDLE: UInt32 = 400_u32
pub const CUDA_ERROR_NOT_SUPPORTED: UInt32 = 801_u32

const RTLD_LAZY: Int32 = 1_i32
const RTLD_LOCAL: Int32 = 0_i32

# ============================================================================
# 2. Formally Verified `helios-ops` GPU Safety Kernels
# ============================================================================

# Invariant: NEVER pass VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT (bit 9 = 512) unless enabled,
# and NEVER pass VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT (bit 17 = 131072) when BDA is disallowed.
pub verified total def sanitize_buffer_usage(
  usage: UInt32,
  conditional_rendering_enabled: Bool,
  bda_allowed: Bool
) -> res: UInt32
  ensures res <= usage
  ensures (!conditional_rendering_enabled ==> ((res / 512_u32) % 2_u32) == 0_u32)
  ensures (!bda_allowed ==> ((res / 131072_u32) % 2_u32) == 0_u32)
  ensures (conditional_rendering_enabled && bda_allowed ==> res == usage)

  step1 = if !conditional_rendering_enabled && ((usage / 512_u32) % 2_u32) == 1_u32
    usage - 512_u32
  else
    usage
  end
  if !bda_allowed && ((step1 / 131072_u32) % 2_u32) == 1_u32
    step1 - 131072_u32
  else
    step1
  end
end

# Invariant: Only GRAPHICS or COMPUTE queues with timestamp_valid_bits > 0 may run GPU timestamp queries.
pub verified total def queue_supports_timestamps?(queue_flags: UInt32, timestamp_valid_bits: UInt32) -> res: Bool
  ensures (timestamp_valid_bits == 0_u32 ==> res == false)
  ensures (((queue_flags & 3_u32) == 0_u32) ==> res == false)
  ensures (((queue_flags & 3_u32) != 0_u32 && timestamp_valid_bits > 0_u32) ==> res == true)

  ((queue_flags & 3_u32) != 0_u32) && (timestamp_valid_bits > 0_u32)
end

# Invariant: Fallback non-SHM HOST_VISIBLE allocations MUST be zero-initialized before returning to guest.
pub verified total def memory_requires_zero_init?(is_host_visible: Bool, is_coherent_shm: Bool) -> res: Bool
  ensures (is_coherent_shm ==> res == false)
  ensures (!is_host_visible ==> res == false)
  ensures (is_host_visible && !is_coherent_shm ==> res == true)

  is_host_visible && !is_coherent_shm
end

# Invariant: Bound VK_EXT_device_fault two-call allocation counts against corrupted driver responses.
pub verified total def clamp_device_fault_count(reported_count: UInt32) -> res: UInt32
  ensures res <= 4096_u32
  ensures (reported_count <= 4096_u32 ==> res == reported_count)
  ensures (reported_count > 4096_u32 ==> res == 4096_u32)

  if reported_count > MAX_DEVICE_FAULT_ITEMS
    MAX_DEVICE_FAULT_ITEMS
  else
    reported_count
  end
end

# Verified preference rank for multi-vendor GPU auto-selection (discrete > integrated > virtual > other > cpu)
pub verified total def gpu_type_rank(device_type: UInt32) -> res: UInt32
  ensures res <= 4_u32
  ensures (device_type == 2_u32 ==> res == 4_u32)
  ensures (device_type == 1_u32 ==> res == 3_u32)
  ensures (device_type == 4_u32 ==> res == 0_u32)

  if device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    4_u32
  elsif device_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
    3_u32
  elsif device_type == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU
    2_u32
  elsif device_type == VK_PHYSICAL_DEVICE_TYPE_OTHER
    1_u32
  else
    0_u32
  end
end

pub verified total def vk_version_major(api_version: UInt32) -> res: UInt32
  ensures res <= 127_u32

  (api_version >> 22_u32) & 0x7F_u32
end

pub verified total def vk_version_minor(api_version: UInt32) -> res: UInt32
  ensures res <= 1023_u32

  (api_version >> 12_u32) & 0x3FF_u32
end

pub verified total def vk_version_patch(api_version: UInt32) -> res: UInt32
  ensures res <= 4095_u32

  api_version & 0xFFF_u32
end

# ============================================================================
# 3. Headless Host Extension Filter (`helios-ops` Invariant)
# ============================================================================

# Invariant: NEVER enable VK_KHR_swapchain or VK_KHR_swapchain_mutable_format on headless host!
pub def is_forbidden_headless_extension?(ext_name: StrView) -> Bool
  ext_name == "VK_KHR_swapchain" || ext_name == "VK_KHR_swapchain_mutable_format" || ext_name == "VK_KHR_win32_surface" || ext_name == "VK_KHR_xlib_surface" || ext_name == "VK_KHR_xcb_surface" || ext_name == "VK_KHR_wayland_surface"
end

pub def is_bda_extension?(ext_name: StrView) -> Bool
  ext_name == "VK_KHR_buffer_device_address" || ext_name == "VK_EXT_buffer_device_address"
end

pub def filter_host_device_extensions(
  available: Array[String],
  requested: Array[String],
  bda_allowed: Bool
) -> Array[String]
  mut enabled = Array[String].new
  mut i: UInt64 = 0_u64
  n = requested.size.to_u64
  while i < n
    name = requested[i]
    if is_forbidden_headless_extension?(name)
      i += 1_u64
      next
    end
    if !bda_allowed && is_bda_extension?(name)
      i += 1_u64
      next
    end
    # Check if host physical device supports `name`
    mut supported = false
    mut j: UInt64 = 0_u64
    na = available.size.to_u64
    while j < na
      if available[j] == name
        supported = true
        break
      end
      j += 1_u64
    end
    if supported
      # Avoid duplicates
      mut dup = false
      mut k: UInt64 = 0_u64
      while k < enabled.size.to_u64
        if enabled[k] == name
          dup = true
          break
        end
        k += 1_u64
      end
      if !dup
        enabled.push!(name.clone)
      end
    end
    i += 1_u64
  end
  enabled
end

# ============================================================================
# 4. Multi-Vendor GPU Descriptor & Selection
# ============================================================================

pub struct HostGpuInfo
  index: UInt32
  name: String
  vendor: cfg.GpuVendor
  vendor_id: UInt32
  device_id: UInt32
  device_type: UInt32
  api_version: UInt32
  driver_version: UInt32
  vram_total_bytes: UInt64
  pipeline_cache_uuid: FixedArray[UInt8, 16]
  has_graphics_queue: Bool
  has_compute_queue: Bool
  has_timestamps: Bool
  supports_external_memory_host: Bool
  supports_robustness2: Bool
  supports_device_fault: Bool
  cuda_available: Bool
end

pub def gpu_device_type_name(dt: UInt32) -> StrView
  match dt
    when 1_u32 then "integrated"
    when 2_u32 then "discrete"
    when 3_u32 then "virtual"
    when 4_u32 then "cpu"
    when _     then "other"
  end
end

pub def format_vk_version(v: UInt32) -> String
  maj = vk_version_major(v)
  min = vk_version_minor(v)
  pat = vk_version_patch(v)
  "#{maj}.#{min}.#{pat}"
end

pub def select_best_gpu_index(gpus: Array[HostGpuInfo], explicit_index: Option[UInt32]) -> Option[UInt32]
  n = gpus.size.to_u64
  return None if n == 0_u64
  match explicit_index
    when Some(req)
      mut i: UInt64 = 0_u64
      while i < n
        if gpus[i].index == req
          return Some(req)
        end
        i += 1_u64
      end
      None
    when None
      mut best_idx: UInt64 = 0_u64
      mut best_rank = gpu_type_rank(gpus[0].device_type)
      mut best_vram = gpus[0].vram_total_bytes
      mut i: UInt64 = 1_u64
      while i < n
        rank = gpu_type_rank(gpus[i].device_type)
        vram = gpus[i].vram_total_bytes
        if rank > best_rank || (rank == best_rank && vram > best_vram)
          best_idx = i
          best_rank = rank
          best_vram = vram
        end
        i += 1_u64
      end
      Some(gpus[best_idx].index)
  end
end

# ============================================================================
# 5. Audited FFI Boundary: Vendor-Neutral `libvulkan.so.1` + Dynamic `dlopen("libcuda.so.1")`
# ============================================================================

extern_spec("vulkan", link: "vulkan")
  def vk_create_instance(p_create_info: RawPtr, p_allocator: RawPtr, p_instance: RawPtr) -> Int32 as "vkCreateInstance"
  def vk_destroy_instance(instance: RawPtr, p_allocator: RawPtr) as "vkDestroyInstance"
  def vk_enumerate_physical_devices(instance: RawPtr, p_count: RawPtr, p_devices: RawPtr) -> Int32 as "vkEnumeratePhysicalDevices"
  def vk_get_physical_device_properties(phys_dev: RawPtr, p_props: RawPtr) as "vkGetPhysicalDeviceProperties"
  def vk_get_physical_device_memory_properties(phys_dev: RawPtr, p_mem_props: RawPtr) as "vkGetPhysicalDeviceMemoryProperties"
  def vk_get_physical_device_queue_family_properties(phys_dev: RawPtr, p_count: RawPtr, p_props: RawPtr) as "vkGetPhysicalDeviceQueueFamilyProperties"
  def vk_enumerate_device_extension_properties(phys_dev: RawPtr, p_layer_name: RawPtr, p_count: RawPtr, p_props: RawPtr) -> Int32 as "vkEnumerateDeviceExtensionProperties"
end

extern_spec("libc")
  def gpu_c_dlopen(filename: ffi.CStr, flags: Int32) -> RawPtr as "dlopen"
  def gpu_c_dlsym(handle: RawPtr, symbol: ffi.CStr) -> RawPtr as "dlsym"
  def gpu_c_dlclose(handle: RawPtr) -> Int32 as "dlclose"
end

pub struct CudaDriverProbe
  driver_loaded: Bool
  has_cu_init: Bool
  has_cu_device_get_count: Bool
  has_cu_ctx_create: Bool
  has_cu_mem_alloc: Bool
  has_cu_mem_free: Bool
end

impl CudaDriverProbe
  pub def ready? -> Bool
    @driver_loaded && @has_cu_init && @has_cu_device_get_count && @has_cu_ctx_create && @has_cu_mem_alloc && @has_cu_mem_free
  end
end

# Dynamically probes `libcuda.so.1` via dlopen/dlsym without linking `-lcuda`.
# Returns `driver_loaded = false` cleanly on AMD/Intel/CPU hosts.
pub def probe_cuda_driver -> CudaDriverProbe
  lib_name = "libcuda.so.1"
  h = trusted(reason: "lib_name.as_cstr is NUL-terminated for dynamic dlopen probe of optional libcuda.so.1") do
    libc.gpu_c_dlopen(lib_name.as_cstr, RTLD_LAZY | RTLD_LOCAL)
  end
  if Ffi.null?(h)
    return CudaDriverProbe.new(
      driver_loaded: false,
      has_cu_init: false,
      has_cu_device_get_count: false,
      has_cu_ctx_create: false,
      has_cu_mem_alloc: false,
      has_cu_mem_free: false
    )
  end
  s_init = "cuInit"
  s_cnt  = "cuDeviceGetCount"
  s_ctx  = "cuCtxCreate_v2"
  s_alc  = "cuMemAlloc_v2"
  s_fre  = "cuMemFree_v2"
  has_init = trusted(reason: "dlsym on valid dlopen handle with NUL-terminated symbol name") do
    !Ffi.null?(libc.gpu_c_dlsym(h, s_init.as_cstr))
  end
  has_cnt = trusted(reason: "dlsym on valid dlopen handle with NUL-terminated symbol name") do
    !Ffi.null?(libc.gpu_c_dlsym(h, s_cnt.as_cstr))
  end
  has_ctx = trusted(reason: "dlsym on valid dlopen handle with NUL-terminated symbol name") do
    !Ffi.null?(libc.gpu_c_dlsym(h, s_ctx.as_cstr))
  end
  has_alc = trusted(reason: "dlsym on valid dlopen handle with NUL-terminated symbol name") do
    !Ffi.null?(libc.gpu_c_dlsym(h, s_alc.as_cstr))
  end
  has_fre = trusted(reason: "dlsym on valid dlopen handle with NUL-terminated symbol name") do
    !Ffi.null?(libc.gpu_c_dlsym(h, s_fre.as_cstr))
  end
  trusted(reason: "closing probed libcuda.so.1 dlopen handle") do
    _ = libc.gpu_c_dlclose(h)
  end
  CudaDriverProbe.new(
    driver_loaded: true,
    has_cu_init: has_init,
    has_cu_device_get_count: has_cnt,
    has_cu_ctx_create: has_ctx,
    has_cu_mem_alloc: has_alc,
    has_cu_mem_free: has_fre
  )
end

def read_cstr_from_array(buf: Bytes, start: UInt64, max_len: UInt64) -> String
  mut out = String.with_capacity(64)
  mut i: UInt64 = 0_u64
  while i < max_len && (start + i) < buf.size
    b = buf[start + i]
    break if b == 0_u8
    out.push_byte!(b)
    i += 1_u64
  end
  out
end

def write_u32_le_into!(mut buf: Array[UInt8], off: Int64, val: UInt32)
  le = endian.write_le_u32(val)
  buf[off]     = le[0]
  buf[off + 1] = le[1]
  buf[off + 2] = le[2]
  buf[off + 3] = le[3]
end

def write_u64_le_into!(mut buf: Array[UInt8], off: Int64, val: UInt64)
  le = endian.write_le_u64(val)
  mut i: Int64 = 0
  while i < 8
    buf[off + i] = le[i]
    i += 1
  end
end

# Probes real host GPUs via vendor-neutral `libvulkan.so.1` + dynamic CUDA availability check.
pub def probe_host_gpus -> Array[HostGpuInfo]
  cuda_probe = probe_cuda_driver
  cuda_ok = cuda_probe.ready?

  # VkApplicationInfo (48 bytes on x86_64 LP64):
  #   0: sType (0), 8: pNext (0), 16: pApplicationName, 24: appVersion,
  #   32: pEngineName, 40: engineVersion, 44: apiVersion
  mut app_info = Array[UInt8].filled(48_u64, 0_u8)
  write_u32_le_into!(mut app_info, 0, VK_STRUCTURE_TYPE_APPLICATION_INFO)
  write_u32_le_into!(mut app_info, 44, VK_API_VERSION_1_3)

  # VkInstanceCreateInfo (64 bytes on x86_64 LP64):
  #   0: sType (1), 8: pNext (0), 16: flags (0), 24: pApplicationInfo
  mut inst_info = Array[UInt8].filled(64_u64, 0_u8)
  write_u32_le_into!(mut inst_info, 0, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO)
  app_ptr_u64 = ffi.ptr_to_u64(app_info.as_ptr)
  write_u64_le_into!(mut inst_info, 24, app_ptr_u64)

  mut inst_out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "inst_info and inst_out are properly sized C ABI structs for vkCreateInstance") do
    vulkan.vk_create_instance(inst_info.as_ptr, Ffi.null, inst_out.as_mut_ptr)
  end
  if rc != VK_SUCCESS
    return Array[HostGpuInfo].new
  end

  inst_u64 = endian.read_le_u64(inst_out.as_bytes, 0_u64)
  if inst_u64 == 0_u64
    return Array[HostGpuInfo].new
  end
  inst_ptr = trusted(reason: "reconstructing non-null VkInstance handle returned by vkCreateInstance") do
    dm_rt_ptr_from_u64(inst_u64)
  end

  # Query physical device count
  mut cnt_buf = Array[UInt8].filled(4_u64, 0_u8)
  rc_cnt = trusted(reason: "valid VkInstance and 4-byte count out-pointer for vkEnumeratePhysicalDevices") do
    vulkan.vk_enumerate_physical_devices(inst_ptr, cnt_buf.as_mut_ptr, Ffi.null)
  end
  mut dev_count = if rc_cnt == VK_SUCCESS || rc_cnt == VK_INCOMPLETE
    endian.read_le_u32(cnt_buf.as_bytes, 0_u64)
  else
    0_u32
  end
  if dev_count > MAX_ENUMERATED_GPUS
    dev_count = MAX_ENUMERATED_GPUS
    write_u32_le_into!(mut cnt_buf, 0, dev_count)
  end

  mut out = Array[HostGpuInfo].new
  if dev_count > 0_u32
    mut devs_buf = Array[UInt8].filled(dev_count.to_u64 * 8_u64, 0_u8)
    rc_enum = trusted(reason: "devs_buf sized to dev_count*8 for vkEnumeratePhysicalDevices") do
      vulkan.vk_enumerate_physical_devices(inst_ptr, cnt_buf.as_mut_ptr, devs_buf.as_mut_ptr)
    end
    actual_count = endian.read_le_u32(cnt_buf.as_bytes, 0_u64)
    limit = if actual_count < dev_count then actual_count else dev_count end

    if rc_enum == VK_SUCCESS || rc_enum == VK_INCOMPLETE
      mut props_buf = Array[UInt8].filled(824_u64, 0_u8)
      mut mem_buf = Array[UInt8].filled(520_u64, 0_u8)
      mut qcnt_buf = Array[UInt8].filled(4_u64, 0_u8)
      mut idx: UInt32 = 0_u32
      while idx < limit
        pdev_u64 = endian.read_le_u64(devs_buf.as_bytes, idx.to_u64 * 8_u64)
        if pdev_u64 != 0_u64
          pdev_ptr = trusted(reason: "non-null VkPhysicalDevice handle from vkEnumeratePhysicalDevices") do
            dm_rt_ptr_from_u64(pdev_u64)
          end
          trusted(reason: "props_buf (824B) and mem_buf (520B) match Vulkan x86_64 struct layouts") do
            vulkan.vk_get_physical_device_properties(pdev_ptr, props_buf.as_mut_ptr)
            vulkan.vk_get_physical_device_memory_properties(pdev_ptr, mem_buf.as_mut_ptr)
            vulkan.vk_get_physical_device_queue_family_properties(pdev_ptr, qcnt_buf.as_mut_ptr, Ffi.null)
          end

          pb = props_buf.as_bytes
          api_ver = endian.read_le_u32(pb, 0_u64)
          drv_ver = endian.read_le_u32(pb, 4_u64)
          vid     = endian.read_le_u32(pb, 8_u64)
          did     = endian.read_le_u32(pb, 12_u64)
          dtype   = endian.read_le_u32(pb, 16_u64)
          name    = read_cstr_from_array(pb, 20_u64, 256_u64)

          mut uuid: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
          mut u: Int64 = 0
          while u < 16
            uuid[u] = pb[276_u64 + u.to_u64]
            u += 1
          end

          # Sum DEVICE_LOCAL memory heaps (`memoryHeapCount` at offset 260, `memoryHeaps[16]` at 264, stride 16)
          mb = mem_buf.as_bytes
          raw_hcnt = endian.read_le_u32(mb, 260_u64)
          hcnt = if raw_hcnt > 16_u32 then 16_u32 else raw_hcnt end
          mut vram_total: UInt64 = 0_u64
          mut hi: UInt32 = 0_u32
          while hi < hcnt
            hoff = 264_u64 + hi.to_u64 * 16_u64
            hsize = endian.read_le_u64(mb, hoff)
            hflags = endian.read_le_u32(mb, hoff + 8_u64)
            if (hflags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0_u32
              vram_total += hsize
            end
            hi += 1_u32
          end

          # Inspect queue families (`VkQueueFamilyProperties` = 24 bytes: flags@0, count@4, tsBits@8)
          raw_qcnt = endian.read_le_u32(qcnt_buf.as_bytes, 0_u64)
          qcnt = if raw_qcnt > 16_u32 then 16_u32 else raw_qcnt end
          mut has_gfx = false
          mut has_cmp = false
          mut has_ts  = false
          if qcnt > 0_u32
            write_u32_le_into!(mut qcnt_buf, 0, qcnt)
            mut qprops_buf = Array[UInt8].filled(qcnt.to_u64 * 24_u64, 0_u8)
            trusted(reason: "qprops_buf sized to qcnt*24 matches VkQueueFamilyProperties array") do
              vulkan.vk_get_physical_device_queue_family_properties(pdev_ptr, qcnt_buf.as_mut_ptr, qprops_buf.as_mut_ptr)
            end
            qb = qprops_buf.as_bytes
            mut qi: UInt32 = 0_u32
            while qi < qcnt
              qoff = qi.to_u64 * 24_u64
              qflags = endian.read_le_u32(qb, qoff)
              tsbits = endian.read_le_u32(qb, qoff + 8_u64)
              if (qflags & VK_QUEUE_GRAPHICS_BIT) != 0_u32 then has_gfx = true end
              if (qflags & VK_QUEUE_COMPUTE_BIT) != 0_u32 then has_cmp = true end
              if queue_supports_timestamps?(qflags, tsbits) then has_ts = true end
              qi += 1_u32
            end
          end

          # Query real Vulkan device extensions (`VkExtensionProperties` = 260 bytes: char[256] + u32 specVersion)
          mut ext_cnt_buf = Array[UInt8].filled(4_u64, 0_u8)
          mut sup_ext_mem_host = false
          mut sup_robust2 = false
          mut sup_dev_fault = false
          rc_ec = trusted(reason: "valid VkPhysicalDevice and 4-byte count pointer for vkEnumerateDeviceExtensionProperties") do
            vulkan.vk_enumerate_device_extension_properties(pdev_ptr, Ffi.null, ext_cnt_buf.as_mut_ptr, Ffi.null)
          end
          if rc_ec == VK_SUCCESS || rc_ec == VK_INCOMPLETE
            raw_ec = endian.read_le_u32(ext_cnt_buf.as_bytes, 0_u64)
            ec = if raw_ec > 1024_u32 then 1024_u32 else raw_ec end
            if ec > 0_u32
              write_u32_le_into!(mut ext_cnt_buf, 0, ec)
              mut ext_buf = Array[UInt8].filled(ec.to_u64 * 260_u64, 0_u8)
              rc_ee = trusted(reason: "ext_buf sized to ec*260 matches VkExtensionProperties array") do
                vulkan.vk_enumerate_device_extension_properties(pdev_ptr, Ffi.null, ext_cnt_buf.as_mut_ptr, ext_buf.as_mut_ptr)
              end
              if rc_ee == VK_SUCCESS || rc_ee == VK_INCOMPLETE
                got_ec = endian.read_le_u32(ext_cnt_buf.as_bytes, 0_u64)
                el = if got_ec < ec then got_ec else ec end
                eb = ext_buf.as_bytes
                mut ei: UInt32 = 0_u32
                while ei < el
                  ename = read_cstr_from_array(eb, ei.to_u64 * 260_u64, 256_u64)
                  if ename == "VK_EXT_external_memory_host"
                    sup_ext_mem_host = true
                  elsif ename == "VK_EXT_robustness2"
                    sup_robust2 = true
                  elsif ename == "VK_EXT_device_fault"
                    sup_dev_fault = true
                  end
                  ei += 1_u32
                end
              end
            end
          end

          vendor = cfg.gpu_vendor_from_id(vid)
          is_nvidia = vid == cfg.VENDOR_ID_NVIDIA
          out.push!(HostGpuInfo.new(
            index: idx,
            name: take name,
            vendor: vendor,
            vendor_id: vid,
            device_id: did,
            device_type: dtype,
            api_version: api_ver,
            driver_version: drv_ver,
            vram_total_bytes: vram_total,
            pipeline_cache_uuid: uuid,
            has_graphics_queue: has_gfx,
            has_compute_queue: has_cmp,
            has_timestamps: has_ts,
            supports_external_memory_host: sup_ext_mem_host,
            supports_robustness2: sup_robust2,
            supports_device_fault: sup_dev_fault,
            cuda_available: is_nvidia && cuda_ok
          ))
        end
        idx += 1_u32
      end
    end
  end

  trusted(reason: "destroying temporary VkInstance after GPU enumeration") do
    vulkan.vk_destroy_instance(inst_ptr, Ffi.null)
  end
  out
end

extern_spec("dm_rt")
  def gpu_rt_u64_to_ptr(addr: UInt64) -> RawPtr as "dm_rt_ffi_u64_to_ptr"
end

def dm_rt_ptr_from_u64(addr: UInt64) -> RawPtr
  trusted(reason: "converting opaque Vulkan handle u64 back to RawPtr") do
    dm_rt.gpu_rt_u64_to_ptr(addr)
  end
end
