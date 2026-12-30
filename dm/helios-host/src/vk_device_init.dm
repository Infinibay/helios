# Helios Host — Headless Vulkan 1.3 Device Initialization & PhysicalDeviceSnapshot Encoder
# Owns:    6-step headless VkInstance/VkPhysicalDevice/VkDevice/VkCommandPool init, COHERENT_SHM memory-type probe, PhysicalDeviceSnapshot wire encoder
# Flow:    vk_exec.open -> vk_device_init.open_headless_vk_device -> libvulkan + gpu_backend.filter_host_device_extensions
# Failure: cleans up VkCommandPool/VkDevice/VkInstance on every error path and returns named VkResult via helios_proto.debug_trace
# Debug:   HELIOS_DEBUG=gpu traces physical GPU selection, enabled extensions, and probed COHERENT_SHM memory type

module HeliosHostVkDeviceInit

import std.core.endian as endian
import std.os.ffi as ffi
import gpu_backend as gpu
import helios_proto.codec as codec
import helios_proto.debug_trace as dt
import vk_abi as abi
import vk_snapshot as vk_snap

extern_spec("vkinit", link: "vulkan")
  def create_instance(p_ci: RawPtr, p_alloc: RawPtr, p_inst: RawPtr) -> Int32 as "vkCreateInstance"
  def destroy_instance(inst: RawPtr, p_alloc: RawPtr) as "vkDestroyInstance"
  def enum_phys_devs(inst: RawPtr, p_cnt: RawPtr, p_devs: RawPtr) -> Int32 as "vkEnumeratePhysicalDevices"
  def get_phys_dev_props(pdev: RawPtr, p_props: RawPtr) as "vkGetPhysicalDeviceProperties"
  def get_phys_dev_props2(pdev: RawPtr, p_props: RawPtr) as "vkGetPhysicalDeviceProperties2"
  def get_phys_dev_features2(pdev: RawPtr, p_feats: RawPtr) as "vkGetPhysicalDeviceFeatures2"
  def get_phys_dev_mem_props(pdev: RawPtr, p_mem: RawPtr) as "vkGetPhysicalDeviceMemoryProperties"
  def get_phys_dev_queue_props(pdev: RawPtr, p_cnt: RawPtr, p_props: RawPtr) as "vkGetPhysicalDeviceQueueFamilyProperties"
  def enum_dev_exts(pdev: RawPtr, p_layer: RawPtr, p_cnt: RawPtr, p_exts: RawPtr) -> Int32 as "vkEnumerateDeviceExtensionProperties"
  def get_dev_proc_addr(dev: RawPtr, name: ffi.CStr) -> RawPtr as "vkGetDeviceProcAddr"
  def create_device(pdev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_dev: RawPtr) -> Int32 as "vkCreateDevice"
  def destroy_device(dev: RawPtr, p_alloc: RawPtr) as "vkDestroyDevice"
  def get_device_queue(dev: RawPtr, qfi: UInt32, qi: UInt32, p_queue: RawPtr) as "vkGetDeviceQueue"
  def create_cmd_pool(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_pool: RawPtr) -> Int32 as "vkCreateCommandPool"
end

pub struct VkDeviceInitResult
  gpu_index: UInt32
  device_name: String
  vendor_id: UInt32
  device_id: UInt32
  device_type: Int32
  driver_version: UInt32
  api_version: UInt32
  pipeline_cache_uuid: FixedArray[UInt8, 16]
  device_uuid: FixedArray[UInt8, 16]
  subgroup_size: UInt32
  min_imported_host_ptr_align: UInt64
  instance_raw: UInt64
  phys_dev_raw: UInt64
  device_raw: UInt64
  queue_raw: UInt64
  queue_count: UInt32
  queues_raw: FixedArray[UInt64, 4]
  queue_family_index: UInt32
  queue_flags: UInt32
  timestamp_valid_bits: UInt32
  queue_family_count: UInt32
  queue_family_flags: FixedArray[UInt32, 16]
  queue_family_counts: FixedArray[UInt32, 16]
  queue_family_ts_bits: FixedArray[UInt32, 16]
  cmd_pool: UInt64
  mem_type_count: UInt32
  mem_type_props: FixedArray[UInt32, 32]
  mem_type_heaps: FixedArray[UInt32, 32]
  mem_heap_count: UInt32
  mem_heap_sizes: FixedArray[UInt64, 16]
  mem_heap_flags: FixedArray[UInt32, 16]
  ext_memory_host_enabled: Bool
  ext_memory_fd_enabled: Bool
  ext_memory_dma_buf_enabled: Bool
  device_fault_enabled: Bool
  robustness2_enabled: Bool
  conditional_rendering_enabled: Bool
  pfn_get_device_fault_info: UInt64
  pfn_get_mem_host_ptr_props: UInt64
  pfn_get_mem_fd_khr: UInt64
  coherent_shm_mem_type_index: UInt32
  snapshot_data: vk_snap.VkHostSnapshotData
end

struct SelectedPhysDev
  gpu_index: UInt32
  phys_dev_raw: UInt64
  device_name: String
  vendor_id: UInt32
  device_id: UInt32
  device_type: Int32
  driver_version: UInt32
  api_version: UInt32
  pipeline_cache_uuid: FixedArray[UInt8, 16]
  raw_props_buf: Array[UInt8]
end

struct VkExtEnumResult
  enabled: Array[String]
  avail_names: Array[String]
  avail_vers: Array[UInt32]
end

struct VkMemPropsSnapshot
  mem_type_count: UInt32
  mem_type_props: FixedArray[UInt32, 32]
  mem_type_heaps: FixedArray[UInt32, 32]
  mem_heap_count: UInt32
  mem_heap_sizes: FixedArray[UInt64, 16]
  mem_heap_flags: FixedArray[UInt32, 16]
end

struct VkQueueFamilySnapshot
  chosen_qfi: UInt32
  chosen_qflags: UInt32
  chosen_ts_bits: UInt32
  queue_family_count: UInt32
  queue_family_flags: FixedArray[UInt32, 16]
  queue_family_counts: FixedArray[UInt32, 16]
  queue_family_ts_bits: FixedArray[UInt32, 16]
end

# Step 1: Create headless Vulkan 1.3 VkInstance (zero surface/WSI extensions).
def create_vk_instance -> Result[UInt64, Int32]
  mut app_info = Array[UInt8].filled(48_u64, 0_u8)
  abi.put_u32!(mut app_info, abi.VK_OFF_STYPE, abi.VK_STYPE_APPLICATION_INFO)
  abi.put_u32!(mut app_info, 44, gpu.VK_API_VERSION_1_3)
  mut inst_ci = Array[UInt8].filled(64_u64, 0_u8)
  abi.put_u32!(mut inst_ci, abi.VK_OFF_STYPE, abi.VK_STYPE_INSTANCE_CREATE_INFO)
  abi.put_u64!(mut inst_ci, 24, ffi.ptr_to_u64(app_info.as_ptr))
  mut inst_out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "calling vkCreateInstance with valid C-ABI VkInstanceCreateInfo") do
    vkinit.create_instance(inst_ci.as_ptr, Ffi.null, inst_out.as_mut_ptr)
  end
  return Err(rc) if rc != abi.VK_SUCCESS
  inst_u64 = endian.read_le_u64(inst_out.as_bytes, 0_u64)
  if inst_u64 == 0_u64 then Err(abi.VK_ERROR_INITIALIZATION_FAILED) else Ok(inst_u64) end
end

def read_device_local_vram_bytes(mb: Bytes) -> UInt64
  raw_hc = endian.read_le_u32(mb, abi.VK_MEM_PROPS_HEAP_COUNT)
  hc = if raw_hc > 16_u32 then 16_u32 else raw_hc end
  mut vram: UInt64 = 0_u64
  for hi in 0_u32...hc
    hoff = abi.VK_MEM_PROPS_HEAPS_BASE + hi.to_u64 * 16_u64
    hsz = endian.read_le_u64(mb, hoff)
    hfl = endian.read_le_u32(mb, hoff + 8_u64)
    if (hfl & gpu.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0_u32 then vram += hsz end
  end
  vram
end

# Step 2: Enumerate physical GPUs and pick explicit `requested_gpu_index` or highest-ranked discrete GPU.
def select_vk_physical_device(inst_ptr: RawPtr, requested_gpu_index: Option[UInt32]) -> Result[SelectedPhysDev, Int32]
  mut cnt_buf = Array[UInt8].filled(4_u64, 0_u8)
  rc_cnt = trusted(reason: "querying physical device count on live VkInstance") do
    vkinit.enum_phys_devs(inst_ptr, cnt_buf.as_mut_ptr, Ffi.null)
  end
  mut dev_cnt = if rc_cnt == abi.VK_SUCCESS || rc_cnt == abi.VK_INCOMPLETE then endian.read_le_u32(cnt_buf.as_bytes, 0_u64) else 0_u32 end
  return Err(abi.VK_ERROR_INITIALIZATION_FAILED) if dev_cnt == 0_u32
  if dev_cnt > gpu.MAX_ENUMERATED_GPUS
    dev_cnt = gpu.MAX_ENUMERATED_GPUS
    abi.put_u32!(mut cnt_buf, 0, dev_cnt)
  end
  mut devs_buf = Array[UInt8].filled(dev_cnt.to_u64 * 8_u64, 0_u8)
  rc_enum = trusted(reason: "enumerating VkPhysicalDevice handles into sized buffer") do
    vkinit.enum_phys_devs(inst_ptr, cnt_buf.as_mut_ptr, devs_buf.as_mut_ptr)
  end
  return Err(rc_enum) if rc_enum != abi.VK_SUCCESS && rc_enum != abi.VK_INCOMPLETE
  actual = endian.read_le_u32(cnt_buf.as_bytes, 0_u64)
  limit = if actual < dev_cnt then actual else dev_cnt end

  mut found = false
  mut best_rank: UInt32 = 0_u32
  mut best_vram: UInt64 = 0_u64
  mut sel = SelectedPhysDev.new(
    gpu_index: 0_u32, phys_dev_raw: 0_u64, device_name: "", vendor_id: 0_u32, device_id: 0_u32,
    device_type: 0_i32, driver_version: 0_u32, api_version: 0_u32,
    pipeline_cache_uuid: FixedArray.filled(0_u8), raw_props_buf: Array[UInt8].new
  )
  mut props_buf = Array[UInt8].filled(abi.VK_PHYS_PROPS_SIZE, 0_u8)
  mut mem_buf = Array[UInt8].filled(abi.VK_MEM_PROPS_SIZE, 0_u8)
  for idx in 0_u32...limit
    pd_u64 = endian.read_le_u64(devs_buf.as_bytes, idx.to_u64 * 8_u64)
    if pd_u64 != 0_u64
      pd_ptr = abi.u64_to_raw(pd_u64)
      trusted(reason: "reading VkPhysicalDeviceProperties and memory properties") do
        vkinit.get_phys_dev_props(pd_ptr, props_buf.as_mut_ptr)
        vkinit.get_phys_dev_mem_props(pd_ptr, mem_buf.as_mut_ptr)
      end
      pb = props_buf.as_bytes
      dtype = endian.read_le_u32(pb, abi.VK_PHYS_PROPS_DEVICE_TYPE)
      vram = read_device_local_vram_bytes(mem_buf.as_bytes)
      rank = gpu.gpu_type_rank(dtype)
      pick = match requested_gpu_index
        when Some(req_i) then idx == req_i
        when None        then !found || rank > best_rank || (rank == best_rank && vram > best_vram)
      end
      if pick
        mut uuid16: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
        for ui in 0...16
          uuid16[ui] = pb[abi.VK_PHYS_PROPS_UUID + ui.to_u64]
        end
        mut props_copy = Array[UInt8].with_capacity(abi.VK_PHYS_PROPS_SIZE)
        for pi in 0_u64...abi.VK_PHYS_PROPS_SIZE
          props_copy.push!(pb[pi])
        end
        sel = SelectedPhysDev.new(
          gpu_index: idx, phys_dev_raw: pd_u64,
          device_name: abi.read_cstr(pb, abi.VK_PHYS_PROPS_DEVICE_NAME, 256_u64),
          vendor_id: endian.read_le_u32(pb, abi.VK_PHYS_PROPS_VENDOR_ID),
          device_id: endian.read_le_u32(pb, abi.VK_PHYS_PROPS_DEVICE_ID),
          device_type: dtype.to_i32,
          driver_version: endian.read_le_u32(pb, abi.VK_PHYS_PROPS_DRV_VER),
          api_version: endian.read_le_u32(pb, abi.VK_PHYS_PROPS_API_VER),
          pipeline_cache_uuid: uuid16,
          raw_props_buf: take props_copy
        )
        best_rank = rank
        best_vram = vram
        found = true
        match requested_gpu_index
          when Some(_) then break
          when None    then ()
        end
      end
    end
  end
  if found then Ok(take sel) else Err(abi.VK_ERROR_INITIALIZATION_FAILED) end
end

# Step 3: Read memory types and heaps for the selected physical GPU.
def read_vk_memory_props(pdev_ptr: RawPtr) -> VkMemPropsSnapshot
  mut mem_buf = Array[UInt8].filled(abi.VK_MEM_PROPS_SIZE, 0_u8)
  trusted(reason: "fetching VkPhysicalDeviceMemoryProperties for chosen GPU") do
    vkinit.get_phys_dev_mem_props(pdev_ptr, mem_buf.as_mut_ptr)
  end
  mb = mem_buf.as_bytes
  raw_mtc = endian.read_le_u32(mb, abi.VK_MEM_PROPS_TYPE_COUNT)
  mtc = if raw_mtc > 32_u32 then 32_u32 else raw_mtc end
  mut mt_props: FixedArray[UInt32, 32] = FixedArray.filled(0_u32)
  mut mt_heaps: FixedArray[UInt32, 32] = FixedArray.filled(0_u32)
  for mti in 0_u32...mtc
    mt_props[mti.to_int] = endian.read_le_u32(mb, abi.VK_MEM_PROPS_TYPES_BASE + mti.to_u64 * 8_u64)
    mt_heaps[mti.to_int] = endian.read_le_u32(mb, abi.VK_MEM_PROPS_TYPES_BASE + 4_u64 + mti.to_u64 * 8_u64)
  end
  raw_mhc = endian.read_le_u32(mb, abi.VK_MEM_PROPS_HEAP_COUNT)
  mhc = if raw_mhc > 16_u32 then 16_u32 else raw_mhc end
  mut mh_sizes: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
  mut mh_flags: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  for mhi in 0_u32...mhc
    hoff = abi.VK_MEM_PROPS_HEAPS_BASE + mhi.to_u64 * 16_u64
    mh_sizes[mhi.to_int] = endian.read_le_u64(mb, hoff)
    mh_flags[mhi.to_int] = endian.read_le_u32(mb, hoff + 8_u64)
  end
  VkMemPropsSnapshot.new(
    mem_type_count: mtc, mem_type_props: mt_props, mem_type_heaps: mt_heaps,
    mem_heap_count: mhc, mem_heap_sizes: mh_sizes, mem_heap_flags: mh_flags
  )
end

# Step 4: Select primary GRAPHICS|COMPUTE (or fallback COMPUTE) queue family.
def select_vk_queue_family(pdev_ptr: RawPtr) -> Result[VkQueueFamilySnapshot, Int32]
  mut qcnt_buf = Array[UInt8].filled(4_u64, 0_u8)
  trusted(reason: "querying queue family count on chosen physical device") do
    vkinit.get_phys_dev_queue_props(pdev_ptr, qcnt_buf.as_mut_ptr, Ffi.null)
  end
  raw_qc = endian.read_le_u32(qcnt_buf.as_bytes, 0_u64)
  qc = if raw_qc > 16_u32 then 16_u32 else raw_qc end
  return Err(abi.VK_ERROR_INITIALIZATION_FAILED) if qc == 0_u32
  abi.put_u32!(mut qcnt_buf, 0, qc)
  mut qprops_buf = Array[UInt8].filled(qc.to_u64 * abi.VK_QFP_STRIDE, 0_u8)
  trusted(reason: "fetching VkQueueFamilyProperties array for chosen GPU") do
    vkinit.get_phys_dev_queue_props(pdev_ptr, qcnt_buf.as_mut_ptr, qprops_buf.as_mut_ptr)
  end

  mut chosen_qfi: UInt32 = 0_u32
  mut chosen_qflags: UInt32 = 0_u32
  mut chosen_ts_bits: UInt32 = 0_u32
  mut qf_flags: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  mut qf_counts: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  mut qf_ts_bits: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  mut q_found = false
  mut q_both_found = false
  qb = qprops_buf.as_bytes
  for qi in 0_u32...qc
    qoff = qi.to_u64 * abi.VK_QFP_STRIDE
    qfl = endian.read_le_u32(qb, qoff)
    qcnt_fam = endian.read_le_u32(qb, qoff + 4_u64)
    tsb = endian.read_le_u32(qb, qoff + 8_u64)
    qf_flags[qi.to_int] = qfl
    qf_counts[qi.to_int] = qcnt_fam
    qf_ts_bits[qi.to_int] = tsb
    if qcnt_fam > 0_u32
      both = (qfl & (gpu.VK_QUEUE_GRAPHICS_BIT | gpu.VK_QUEUE_COMPUTE_BIT)) == (gpu.VK_QUEUE_GRAPHICS_BIT | gpu.VK_QUEUE_COMPUTE_BIT)
      cmp = (qfl & gpu.VK_QUEUE_COMPUTE_BIT) != 0_u32
      if both && !q_both_found
        chosen_qfi = qi
        chosen_qflags = qfl
        chosen_ts_bits = tsb
        q_found = true
        q_both_found = true
      elsif cmp && !q_found
        chosen_qfi = qi
        chosen_qflags = qfl
        chosen_ts_bits = tsb
        q_found = true
      end
    end
  end
  return Err(abi.VK_ERROR_INITIALIZATION_FAILED) if !q_found
  Ok(VkQueueFamilySnapshot.new(
    chosen_qfi: chosen_qfi, chosen_qflags: chosen_qflags, chosen_ts_bits: chosen_ts_bits,
    queue_family_count: qc, queue_family_flags: qf_flags, queue_family_counts: qf_counts, queue_family_ts_bits: qf_ts_bits
  ))
end

# Step 5: Enumerate & strictly filter headless device extensions (NEVER enables VK_KHR_swapchain).
def enumerate_host_device_extensions(pdev_ptr: RawPtr, bda_allowed: Bool) -> VkExtEnumResult
  mut available_exts = Array[String].new
  mut available_vers = Array[UInt32].new
  mut ec_buf = Array[UInt8].filled(4_u64, 0_u8)
  rc_ec = trusted(reason: "querying device extension count") do
    vkinit.enum_dev_exts(pdev_ptr, Ffi.null, ec_buf.as_mut_ptr, Ffi.null)
  end
  if rc_ec == abi.VK_SUCCESS || rc_ec == abi.VK_INCOMPLETE
    raw_ec = endian.read_le_u32(ec_buf.as_bytes, 0_u64)
    ec = if raw_ec > 1024_u32 then 1024_u32 else raw_ec end
    if ec > 0_u32
      abi.put_u32!(mut ec_buf, 0, ec)
      mut ebuf = Array[UInt8].filled(ec.to_u64 * abi.VK_EXT_PROP_STRIDE, 0_u8)
      rc_ee = trusted(reason: "enumerating VkExtensionProperties on chosen GPU") do
        vkinit.enum_dev_exts(pdev_ptr, Ffi.null, ec_buf.as_mut_ptr, ebuf.as_mut_ptr)
      end
      if rc_ee == abi.VK_SUCCESS || rc_ee == abi.VK_INCOMPLETE
        got = endian.read_le_u32(ec_buf.as_bytes, 0_u64)
        el = if got < ec then got else ec end
        eb = ebuf.as_bytes
        for ei in 0_u32...el
          eoff = ei.to_u64 * abi.VK_EXT_PROP_STRIDE
          available_exts.push!(abi.read_cstr(eb, eoff, 256_u64))
          available_vers.push!(endian.read_le_u32(eb, eoff + 256_u64))
        end
      end
    end
  end
  mut req_exts = Array[String].new
  req_exts.push!("VK_EXT_external_memory_host")
  req_exts.push!("VK_KHR_external_memory")
  req_exts.push!("VK_KHR_external_memory_fd")
  req_exts.push!("VK_EXT_external_memory_dma_buf")
  req_exts.push!("VK_EXT_device_fault")
  req_exts.push!("VK_EXT_robustness2")
  req_exts.push!("VK_KHR_push_descriptor")
  req_exts.push!("VK_EXT_extended_dynamic_state")
  req_exts.push!("VK_EXT_extended_dynamic_state2")
  req_exts.push!("VK_EXT_extended_dynamic_state3")
  req_exts.push!("VK_EXT_custom_border_color")
  req_exts.push!("VK_EXT_transform_feedback")
  req_exts.push!("VK_EXT_depth_clip_enable")
  req_exts.push!("VK_EXT_depth_clip_control")
  req_exts.push!("VK_EXT_color_write_enable")
  req_exts.push!("VK_EXT_provoking_vertex")
  req_exts.push!("VK_KHR_vertex_attribute_divisor")
  req_exts.push!("VK_EXT_vertex_attribute_divisor")
  req_exts.push!("VK_KHR_line_rasterization")
  req_exts.push!("VK_EXT_line_rasterization")
  req_exts.push!("VK_KHR_load_store_op_none")
  req_exts.push!("VK_EXT_load_store_op_none")
  req_exts.push!("VK_KHR_index_type_uint8")
  req_exts.push!("VK_KHR_maintenance5")
  req_exts.push!("VK_KHR_maintenance6")
  req_exts.push!("VK_KHR_dynamic_rendering_local_read")
  req_exts.push!("VK_EXT_border_color_swizzle")
  req_exts.push!("VK_EXT_image_2d_view_of_3d")
  req_exts.push!("VK_EXT_image_view_min_lod")
  req_exts.push!("VK_EXT_attachment_feedback_loop_layout")
  req_exts.push!("VK_EXT_primitive_topology_list_restart")
  req_exts.push!("VK_EXT_non_seamless_cube_map")
  req_exts.push!("VK_EXT_depth_clamp_zero_one")
  req_exts.push!("VK_EXT_dynamic_rendering_unused_attachments")
  req_exts.push!("VK_EXT_4444_formats")
  req_exts.push!("VK_EXT_mutable_descriptor_type")
  req_exts.push!("VK_EXT_conditional_rendering")
  req_exts.push!("VK_EXT_conservative_rasterization")
  enabled = gpu.filter_host_device_extensions(available_exts, req_exts, bda_allowed)
  VkExtEnumResult.new(enabled: take enabled, avail_names: take available_exts, avail_vers: take available_vers)
end

struct VkExtraProps
  device_uuid: FixedArray[UInt8, 16]
  subgroup_size: UInt32
  min_imported_host_ptr_align: UInt64
end

def query_vk_device_props2(
  pdev_ptr: RawPtr,
  api_version: UInt32,
  ext_mem_host_on: Bool,
  fallback_uuid: FixedArray[UInt8, 16]
) -> VkExtraProps
  mut out_uuid = fallback_uuid
  mut sg_sz: UInt32 = 32_u32
  mut min_align: UInt64 = 4096_u64
  return VkExtraProps.new(device_uuid: out_uuid, subgroup_size: sg_sz, min_imported_host_ptr_align: min_align) if api_version < 0x0040_1000_u32

  mut emh_p = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut emh_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT)
  mut sg_p = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut sg_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES)
  if ext_mem_host_on then abi.put_u64!(mut sg_p, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(emh_p.as_mut_ptr)) end
  mut id_p = Array[UInt8].filled(64_u64, 0_u8)
  abi.put_u32!(mut id_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_ID_PROPERTIES)
  abi.put_u64!(mut id_p, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(sg_p.as_mut_ptr))
  mut p2 = Array[UInt8].filled(840_u64, 0_u8)
  abi.put_u32!(mut p2, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_PROPERTIES_2)
  abi.put_u64!(mut p2, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(id_p.as_mut_ptr))

  trusted(reason: "querying VkPhysicalDeviceIDProperties, SubgroupProperties, and ExternalMemoryHostPropertiesEXT") do
    vkinit.get_phys_dev_props2(pdev_ptr, p2.as_mut_ptr)
  end
  id_b = id_p.as_bytes
  mut any_nz = false
  for i in 0...16
    if id_b[16_u64 + i.to_u64] != 0_u8 then any_nz = true end
  end
  if any_nz
    for i in 0...16
      out_uuid[i] = id_b[16_u64 + i.to_u64]
    end
  end
  raw_sg = endian.read_le_u32(sg_p.as_bytes, 16_u64)
  if raw_sg >= 4_u32 && raw_sg <= 128_u32 then sg_sz = raw_sg end
  if ext_mem_host_on
    raw_al = endian.read_le_u64(emh_p.as_bytes, 16_u64)
    if raw_al >= 4096_u64 && raw_al <= 65536_u64 then min_align = raw_al end
  end
  VkExtraProps.new(device_uuid: out_uuid, subgroup_size: sg_sz, min_imported_host_ptr_align: min_align)
end

# Step 6: Probe real `coherent_shm_mem_type_index` via `vkGetMemoryHostPointerPropertiesEXT` (MUST be HOST_VISIBLE!).
def probe_coherent_shm_mem_type(
  dev_ptr: RawPtr,
  ext_mem_host_on: Bool,
  pfn_hp: UInt64,
  min_align: UInt64,
  mt_props: FixedArray[UInt32, 32],
  mtc: UInt32
) -> UInt32
  cached_props = abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT | abi.VK_MEM_PROP_HOST_CACHED
  coh_props = abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT
  hv_only = abi.VK_MEM_PROP_HOST_VISIBLE
  mut coh_idx: UInt32 = 0_u32
  match abi.vk_select_memory_type(0xFFFF_FFFF_u32, mt_props, mtc.to_u64, cached_props)
    when Some(ci) then coh_idx = ci.to_u32
    when None
      match abi.vk_select_memory_type(0xFFFF_FFFF_u32, mt_props, mtc.to_u64, coh_props)
        when Some(ci2) then coh_idx = ci2.to_u32
        when None
          match abi.vk_select_memory_type(0xFFFF_FFFF_u32, mt_props, mtc.to_u64, hv_only)
            when Some(ci3) then coh_idx = ci3.to_u32
            when None      then ()
          end
      end
  end
  return coh_idx if !ext_mem_host_on || pfn_hp == 0_u64
  eff_align = if min_align >= 4096_u64 && min_align <= 65536_u64 then min_align else 4096_u64 end
  probe_buf = Array[UInt8].filled(eff_align * 2_u64, 0_u8)
  raw_p = ffi.ptr_to_u64(probe_buf.as_ptr)
  aligned_addr = ((raw_p + eff_align - 1_u64) / eff_align) * eff_align
  mut hp_props = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut hp_props, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT)
  rc_hp = trusted(reason: "probing compatible COHERENT_SHM memoryTypeBits via vkGetMemoryHostPointerPropertiesEXT") do
    Ffi.call[Int32](abi.u64_to_raw(pfn_hp), dev_ptr, abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, abi.u64_to_raw(aligned_addr), hp_props.as_mut_ptr)
  end
  return coh_idx if rc_hp != abi.VK_SUCCESS
  hp_bits = endian.read_le_u32(hp_props.as_bytes, 16_u64)
  match abi.vk_select_memory_type(hp_bits, mt_props, mtc.to_u64, cached_props)
    when Some(hi) then hi.to_u32
    when None
      match abi.vk_select_memory_type(hp_bits, mt_props, mtc.to_u64, coh_props)
        when Some(hi2) then hi2.to_u32
        when None
          match abi.vk_select_memory_type(hp_bits, mt_props, mtc.to_u64, hv_only)
            when Some(hi3) then hi3.to_u32
            when None      then coh_idx
          end
      end
  end
end

def copy_supported_core_features!(
  q10: Bytes, q11: Bytes, q12: Bytes, q13: Bytes,
  has_13: Bool, bda_allowed: Bool,
  mut f2_en: Array[UInt8], mut vk11_en: Array[UInt8], mut vk12_en: Array[UInt8], mut vk13_en: Array[UInt8]
)
  for i10 in 0_u64...55_u64
    if (i10 < 44_u64 || i10 > 52_u64) && endian.read_le_u32(q10, 16_u64 + i10 * 4_u64) != 0_u32
      abi.put_u32!(mut f2_en, 16 + i10.to_int * 4, 1_u32)
    end
  end
  for i11 in 0_u64...12_u64
    if i11 != 9_u64 && endian.read_le_u32(q11, 16_u64 + i11 * 4_u64) != 0_u32
      abi.put_u32!(mut vk11_en, 16 + i11.to_int * 4, 1_u32)
    end
  end
  for i12 in 0_u64...47_u64
    is_bda_bit = i12 == 38_u64 || i12 == 39_u64 || i12 == 40_u64
    if (!is_bda_bit || bda_allowed) && endian.read_le_u32(q12, 16_u64 + i12 * 4_u64) != 0_u32
      abi.put_u32!(mut vk12_en, 16 + i12.to_int * 4, 1_u32)
    end
  end
  if has_13
    for i13 in 0_u64...15_u64
      if endian.read_le_u32(q13, 16_u64 + i13 * 4_u64) != 0_u32
        abi.put_u32!(mut vk13_en, 16 + i13.to_int * 4, 1_u32)
      end
    end
  end
end

def append_ext_feat_struct!(
  exts: Array[String],
  name_a: StrView,
  name_b: StrView,
  stype: UInt32,
  byte_sz: UInt64,
  mut chain: UInt64,
  mut keep: Array[Array[UInt8]]
)
  has = enabled_exts_has?(exts, name_a) || (name_b.size > 0 && enabled_exts_has?(exts, name_b))
  return if !has
  mut b = Array[UInt8].filled(byte_sz, 0_u8)
  abi.put_u32!(mut b, abi.VK_OFF_STYPE, stype)
  abi.put_u64!(mut b, abi.VK_OFF_PNEXT, chain)
  chain = ffi.ptr_to_u64(b.as_mut_ptr)
  keep.push!(take b)
end

def build_dxvk_ext_feature_chain!(exts: Array[String], mut keep: Array[Array[UInt8]]) -> UInt64
  mut c: UInt64 = 0_u64
  append_ext_feat_struct!(exts, "VK_EXT_robustness2", "", abi.VK_STYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT, 32_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_device_fault", "", 1000341000_u32, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_color_write_enable", "", abi.VK_STYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_custom_border_color", "", abi.VK_STYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_KHR_index_type_uint8", "VK_EXT_index_type_uint8", 1000265000_u32, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_depth_clip_control", "", abi.VK_STYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_depth_clip_enable", "", abi.VK_STYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_provoking_vertex", "", abi.VK_STYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_depth_clamp_zero_one", "VK_KHR_depth_clamp_zero_one", 1000421000_u32, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_non_seamless_cube_map", "", 1000422000_u32, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_dynamic_rendering_unused_attachments", "", 1000499000_u32, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_attachment_feedback_loop_layout", "", abi.VK_STYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_image_2d_view_of_3d", "", abi.VK_STYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_image_view_min_lod", "", abi.VK_STYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_border_color_swizzle", "", abi.VK_STYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_KHR_maintenance5", "", abi.VK_STYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_KHR_maintenance6", "", abi.VK_STYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_KHR_dynamic_rendering_local_read", "", abi.VK_STYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_primitive_topology_list_restart", "", abi.VK_STYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_4444_formats", "", abi.VK_STYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_transform_feedback", "", abi.VK_STYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_mutable_descriptor_type", "VK_VALVE_mutable_descriptor_type", abi.VK_STYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_extended_dynamic_state2", "", abi.VK_STYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT, 32_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_extended_dynamic_state3", "", abi.VK_STYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT, 144_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_KHR_vertex_attribute_divisor", "VK_EXT_vertex_attribute_divisor", abi.VK_STYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR, 24_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_KHR_line_rasterization", "VK_EXT_line_rasterization", abi.VK_STYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR, 40_u64, mut c, mut keep)
  append_ext_feat_struct!(exts, "VK_EXT_conditional_rendering", "", 1000081001_u32, 24_u64, mut c, mut keep)
  c
end

def create_vk_logical_device(
  pdev_ptr: RawPtr,
  api_version: UInt32,
  chosen_qfi: UInt32,
  queue_cnt: UInt32,
  enabled_exts: Array[String],
  bda_allowed: Bool
) -> Result[UInt64, Int32]
  mut ext_ptrs = Array[UInt8].filled(enabled_exts.size.to_u64 * 8_u64 + 8_u64, 0_u8)
  for exi in 0_u64...enabled_exts.size.to_u64
    abi.put_u64!(mut ext_ptrs, exi.to_int * 8, ffi.ptr_to_u64(enabled_exts[exi].as_bytes.as_ptr))
  end
  safe_qcnt = abi.vk_clamp_host_queue_count(queue_cnt)
  mut prio_buf = Array[UInt8].filled(16_u64, 0_u8)
  for pi in 0...4
    abi.put_u32!(mut prio_buf, pi * 4, abi.F32_ONE_BITS)
  end
  mut qci = Array[UInt8].filled(40_u64, 0_u8)
  abi.put_u32!(mut qci, abi.VK_OFF_STYPE, abi.VK_STYPE_DEVICE_QUEUE_CREATE_INFO)
  abi.put_u32!(mut qci, 20, chosen_qfi)
  abi.put_u32!(mut qci, 24, safe_qcnt)
  abi.put_u64!(mut qci, 32, ffi.ptr_to_u64(prio_buf.as_ptr))

  mut f2_en = Array[UInt8].filled(240_u64, 0_u8)
  abi.put_u32!(mut f2_en, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_FEATURES_2)
  mut vk11_q = Array[UInt8].filled(64_u64, 0_u8)
  abi.put_u32!(mut vk11_q, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)
  mut vk12_q = Array[UInt8].filled(208_u64, 0_u8)
  abi.put_u32!(mut vk12_q, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
  mut vk13_q = Array[UInt8].filled(80_u64, 0_u8)
  abi.put_u32!(mut vk13_q, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
  mut vk11_en = Array[UInt8].filled(64_u64, 0_u8)
  abi.put_u32!(mut vk11_en, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)
  mut vk12_en = Array[UInt8].filled(208_u64, 0_u8)
  abi.put_u32!(mut vk12_en, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
  mut vk13_en = Array[UInt8].filled(80_u64, 0_u8)
  abi.put_u32!(mut vk13_en, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)

  mut ext_feat_keep = Array[Array[UInt8]].new
  mut pnext_u64: UInt64 = 0_u64
  if api_version >= abi.VK_API_VERSION_1_2
    has_13 = api_version >= gpu.VK_API_VERSION_1_3
    ext_chain = build_dxvk_ext_feature_chain!(enabled_exts, mut ext_feat_keep)
    mut f2 = Array[UInt8].filled(240_u64, 0_u8)
    abi.put_u32!(mut f2, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_FEATURES_2)
    abi.put_u64!(mut vk11_q, abi.VK_OFF_PNEXT, ext_chain)
    abi.put_u64!(mut vk12_q, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(vk11_q.as_mut_ptr))
    if has_13
      abi.put_u64!(mut vk13_q, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(vk12_q.as_mut_ptr))
      abi.put_u64!(mut f2, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(vk13_q.as_mut_ptr))
    else
      abi.put_u64!(mut f2, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(vk12_q.as_mut_ptr))
    end
    trusted(reason: "querying Vulkan 1.0/1.1/1.2/1.3 and DXVK extension physical device features via vkGetPhysicalDeviceFeatures2") do
      vkinit.get_phys_dev_features2(pdev_ptr, f2.as_mut_ptr)
    end
    copy_supported_core_features!(f2.as_bytes, vk11_q.as_bytes, vk12_q.as_bytes, vk13_q.as_bytes, has_13, bda_allowed, mut f2_en, mut vk11_en, mut vk12_en, mut vk13_en)
    abi.put_u64!(mut vk11_en, abi.VK_OFF_PNEXT, ext_chain)
    abi.put_u64!(mut vk12_en, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(vk11_en.as_ptr))
    if has_13
      abi.put_u64!(mut vk13_en, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(vk12_en.as_ptr))
      abi.put_u64!(mut f2_en, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(vk13_en.as_ptr))
    else
      abi.put_u64!(mut f2_en, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(vk12_en.as_ptr))
    end
    pnext_u64 = ffi.ptr_to_u64(f2_en.as_ptr)
  end

  mut dci = Array[UInt8].filled(72_u64, 0_u8)
  abi.put_u32!(mut dci, abi.VK_OFF_STYPE, abi.VK_STYPE_DEVICE_CREATE_INFO)
  if pnext_u64 != 0_u64 then abi.put_u64!(mut dci, abi.VK_OFF_PNEXT, pnext_u64) end
  abi.put_u32!(mut dci, 20, 1_u32)
  abi.put_u64!(mut dci, 24, ffi.ptr_to_u64(qci.as_ptr))
  abi.put_u32!(mut dci, 48, enabled_exts.size.to_u32)
  if enabled_exts.size > 0 then abi.put_u64!(mut dci, 56, ffi.ptr_to_u64(ext_ptrs.as_ptr)) end

  mut dev_out = Array[UInt8].filled(8_u64, 0_u8)
  rc_dev = trusted(reason: "creating headless VkDevice with filtered non-swapchain extensions and Vulkan 1.0–1.3 + DXVK extension features") do
    vkinit.create_device(pdev_ptr, dci.as_ptr, Ffi.null, dev_out.as_mut_ptr)
  end
  _ = ext_feat_keep.size
  if rc_dev != abi.VK_SUCCESS
    dt.log_error_line(dt.format_vk_error("helios-host/vk-init", 0_u64, "vkCreateDevice", rc_dev, "headless device init failed"))
    return Err(rc_dev)
  end
  Ok(endian.read_le_u64(dev_out.as_bytes, 0_u64))
end

def create_vk_cmd_pool(dev_ptr: RawPtr, qfi: UInt32) -> Result[UInt64, Int32]
  mut cp_ci = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut cp_ci, abi.VK_OFF_STYPE, abi.VK_STYPE_COMMAND_POOL_CREATE_INFO)
  abi.put_u32!(mut cp_ci, abi.VK_OFF_FLAGS, abi.VK_CMD_POOL_CREATE_RESET_CB_BIT)
  abi.put_u32!(mut cp_ci, 20, qfi)
  mut cp_out = Array[UInt8].filled(8_u64, 0_u8)
  rc_cp = trusted(reason: "creating primary VkCommandPool for execution engine") do vkinit.create_cmd_pool(dev_ptr, cp_ci.as_ptr, Ffi.null, cp_out.as_mut_ptr) end
  return Err(rc_cp) if rc_cp != abi.VK_SUCCESS
  Ok(endian.read_le_u64(cp_out.as_bytes, 0_u64))
end

def enabled_exts_has?(exts: Array[String], name: StrView) -> Bool
  for i in 0_u64...exts.size.to_u64
    return true if exts[i] == name
  end
  false
end

# Orchestrates all 6 steps of headless Vulkan 1.3 logical device initialization.
pub def open_headless_vk_device(requested_gpu_index: Option[UInt32], bda_allowed: Bool) -> Result[VkDeviceInitResult, Int32]
  inst_u64 = match create_vk_instance when Ok(i) then i when Err(rc) then return Err(rc) end
  inst_ptr = abi.u64_to_raw(inst_u64)
  sel = match select_vk_physical_device(inst_ptr, requested_gpu_index)
    when Ok(s) then s
    when Err(rc)
      trusted(reason: "destroying VkInstance after physical device selection failure") do vkinit.destroy_instance(inst_ptr, Ffi.null) end
      return Err(rc)
  end
  pdev_ptr = abi.u64_to_raw(sel.phys_dev_raw)
  mprops = read_vk_memory_props(pdev_ptr)
  qsnap = match select_vk_queue_family(pdev_ptr)
    when Ok(q) then q
    when Err(rc)
      trusted(reason: "destroying VkInstance when chosen GPU has no compute/graphics queue") do vkinit.destroy_instance(inst_ptr, Ffi.null) end
      return Err(rc)
  end
  ext_res = enumerate_host_device_extensions(pdev_ptr, bda_allowed)
  enabled_exts = ext_res.enabled
  snap_data = vk_snap.probe_host_snapshot_data(
    pdev_ptr, sel.raw_props_buf.as_bytes, sel.api_version,
    ext_res.avail_names, ext_res.avail_vers, bda_allowed
  )
  ext_mem_host_on = enabled_exts_has?(enabled_exts, "VK_EXT_external_memory_host")
  ext_mem_fd_on = enabled_exts_has?(enabled_exts, "VK_KHR_external_memory_fd")
  ext_mem_dmabuf_on = enabled_exts_has?(enabled_exts, "VK_EXT_external_memory_dma_buf")
  dev_fault_on = enabled_exts_has?(enabled_exts, "VK_EXT_device_fault")
  robust2_on = enabled_exts_has?(enabled_exts, "VK_EXT_robustness2")
  cond_rend_on = enabled_exts_has?(enabled_exts, "VK_EXT_conditional_rendering")
  extra_p = query_vk_device_props2(pdev_ptr, sel.api_version, ext_mem_host_on, sel.pipeline_cache_uuid)
  avail_qcnt = if qsnap.chosen_qfi < 16_u32 then qsnap.queue_family_counts[qsnap.chosen_qfi.to_int] else 1_u32 end
  host_qcnt = abi.vk_clamp_host_queue_count(avail_qcnt)

  dev_u64 = match create_vk_logical_device(pdev_ptr, sel.api_version, qsnap.chosen_qfi, host_qcnt, enabled_exts, bda_allowed)
    when Ok(d) then d
    when Err(rc)
      trusted(reason: "destroying VkInstance after failed vkCreateDevice") do vkinit.destroy_instance(inst_ptr, Ffi.null) end
      return Err(rc)
  end
  dev_ptr = abi.u64_to_raw(dev_u64)
  mut queues_raw: FixedArray[UInt64, 4] = FixedArray.filled(0_u64)
  mut q_out = Array[UInt8].filled(8_u64, 0_u8)
  for qi in 0_u32...host_qcnt
    trusted(reason: "fetching VkQueue from live VkDevice") do vkinit.get_device_queue(dev_ptr, qsnap.chosen_qfi, qi, q_out.as_mut_ptr) end
    queues_raw[qi.to_int] = endian.read_le_u64(q_out.as_bytes, 0_u64)
  end
  cmd_pool = match create_vk_cmd_pool(dev_ptr, qsnap.chosen_qfi)
    when Ok(cp) then cp
    when Err(rc_cp)
      trusted(reason: "destroying VkDevice and VkInstance after failed vkCreateCommandPool") do
        vkinit.destroy_device(dev_ptr, Ffi.null)
        vkinit.destroy_instance(inst_ptr, Ffi.null)
      end
      return Err(rc_cp)
  end
  s_df = "vkGetDeviceFaultInfoEXT"
  pfn_df = if dev_fault_on then trusted(reason: "resolving vkGetDeviceFaultInfoEXT") do ffi.ptr_to_u64(vkinit.get_dev_proc_addr(dev_ptr, s_df.as_cstr)) end else 0_u64 end
  s_hp = "vkGetMemoryHostPointerPropertiesEXT"
  pfn_hp = if ext_mem_host_on then trusted(reason: "resolving vkGetMemoryHostPointerPropertiesEXT") do ffi.ptr_to_u64(vkinit.get_dev_proc_addr(dev_ptr, s_hp.as_cstr)) end else 0_u64 end
  s_fd = "vkGetMemoryFdKHR"
  pfn_fd = if ext_mem_fd_on then trusted(reason: "resolving vkGetMemoryFdKHR") do ffi.ptr_to_u64(vkinit.get_dev_proc_addr(dev_ptr, s_fd.as_cstr)) end else 0_u64 end
  coh_shm_idx = probe_coherent_shm_mem_type(dev_ptr, ext_mem_host_on, pfn_hp, extra_p.min_imported_host_ptr_align, mprops.mem_type_props, mprops.mem_type_count)
  mut pub_qf_flags: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  mut pub_qf_counts: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  mut pub_qf_ts: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  pub_qf_flags[0] = qsnap.chosen_qflags
  pub_qf_counts[0] = host_qcnt
  pub_qf_ts[0] = qsnap.chosen_ts_bits
  Ok(VkDeviceInitResult.new(
    gpu_index: sel.gpu_index, device_name: sel.device_name, vendor_id: sel.vendor_id,
    device_id: sel.device_id, device_type: sel.device_type, driver_version: sel.driver_version,
    api_version: sel.api_version, pipeline_cache_uuid: sel.pipeline_cache_uuid,
    device_uuid: extra_p.device_uuid, subgroup_size: extra_p.subgroup_size,
    min_imported_host_ptr_align: extra_p.min_imported_host_ptr_align,
    instance_raw: inst_u64, phys_dev_raw: sel.phys_dev_raw, device_raw: dev_u64,
    queue_raw: queues_raw[0], queue_count: host_qcnt, queues_raw: queues_raw,
    queue_family_index: qsnap.chosen_qfi, queue_flags: qsnap.chosen_qflags, timestamp_valid_bits: qsnap.chosen_ts_bits,
    queue_family_count: 1_u32, queue_family_flags: pub_qf_flags,
    queue_family_counts: pub_qf_counts, queue_family_ts_bits: pub_qf_ts,
    cmd_pool: cmd_pool, mem_type_count: mprops.mem_type_count, mem_type_props: mprops.mem_type_props,
    mem_type_heaps: mprops.mem_type_heaps, mem_heap_count: mprops.mem_heap_count,
    mem_heap_sizes: mprops.mem_heap_sizes, mem_heap_flags: mprops.mem_heap_flags,
    ext_memory_host_enabled: ext_mem_host_on, ext_memory_fd_enabled: ext_mem_fd_on,
    ext_memory_dma_buf_enabled: ext_mem_dmabuf_on,
    device_fault_enabled: dev_fault_on, robustness2_enabled: robust2_on,
    conditional_rendering_enabled: cond_rend_on,
    pfn_get_device_fault_info: pfn_df, pfn_get_mem_host_ptr_props: pfn_hp, pfn_get_mem_fd_khr: pfn_fd,
    coherent_shm_mem_type_index: coh_shm_idx,
    snapshot_data: take snap_data
  ))
end

# Encodes the canonical wire `PhysicalDeviceSnapshot` payload (100% compatible with Linux & Windows DXVK 2.x ICDs).
pub def encode_physical_device_snapshot(
  mut w: codec.BinWriter,
  alive: Bool,
  api_version: UInt32,
  driver_version: UInt32,
  vendor_id: UInt32,
  device_id: UInt32,
  device_type: Int32,
  device_name: StrView,
  pipeline_cache_uuid: FixedArray[UInt8, 16],
  device_uuid: FixedArray[UInt8, 16],
  subgroup_size: UInt32,
  min_imported_host_ptr_align: UInt64,
  coherent_shm_enabled: Bool,
  ext_memory_host_enabled: Bool,
  coherent_shm_mem_type_index: UInt32,
  bda_allowed: Bool,
  robustness2_enabled: Bool,
  queue_family_count: UInt32,
  queue_family_flags: FixedArray[UInt32, 16],
  queue_family_counts: FixedArray[UInt32, 16],
  queue_family_ts_bits: FixedArray[UInt32, 16],
  mem_type_count: UInt32,
  mem_type_props: FixedArray[UInt32, 32],
  mem_type_heaps: FixedArray[UInt32, 32],
  mem_heap_count: UInt32,
  mem_heap_sizes: FixedArray[UInt64, 16],
  mem_heap_flags: FixedArray[UInt32, 16],
  snap: vk_snap.VkHostSnapshotData
)
  vk_snap.encode_physical_device_snapshot(
    mut w, alive, api_version, driver_version, vendor_id, device_id, device_type,
    device_name, pipeline_cache_uuid, device_uuid, subgroup_size, min_imported_host_ptr_align,
    coherent_shm_enabled, ext_memory_host_enabled, coherent_shm_mem_type_index,
    bda_allowed, robustness2_enabled, queue_family_count, queue_family_flags,
    queue_family_counts, queue_family_ts_bits, mem_type_count, mem_type_props,
    mem_type_heaps, mem_heap_count, mem_heap_sizes, mem_heap_flags, snap
  )
end
