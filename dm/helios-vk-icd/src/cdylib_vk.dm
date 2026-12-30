# Helios Vulkan 1.3 ICD — Live Shared-Library (`libhelios_vk_icd.so`) C-ABI Entrypoint
# Owns:    Instance/PhysicalDevice/Device lifecycle, Khronos loader proc dispatch, 7 exported `vk*` symbols
# Flow:    libvulkan.so.1 -> cdylib_vk -> cdylib_vk_{state,memory,commands} -> transport -> helios-host
# Failure: returns standard VkResult error codes; falls back to offline virtual GPU metadata when disconnected
# Debug:   HELIOS_DEBUG=rpc,shm,gpu,wsi (cached once in vkCreateInstance; 0 ns overhead when 0)

module HeliosVkIcdCdylib

import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.handle as ph
import shadow_core as sc
import transport as tr
import vk_session as vks
import vk_struct_offsets as vko
import cdylib_vk_state as st
import cdylib_vk_memory as cmem
import cdylib_vk_sync_objs as cso
import cdylib_vk_commands as ccmd
import cdylib_vk_wsi as cwsi

# ============================================================================
# 1. Instance, PhysicalDevice & Logical Device C-ABI Implementations
# ============================================================================

def try_connect_live_instance!
  req = match vks.encode_create_context_req("helios-vk-icd-cdylib", vko.VK_API_VERSION_1_3_296)
    when Ok(b)  then b
    when Err(_) then Array[UInt8].new
  end
  # 1. Prefer guest-agent SHM broker (`/run/helios/guest-broker.sock` or `HELIOS_BROKER_SOCKET`)
  match tr.connect_raw_shm_from_env
    when Ok(raw) then
      match tr.raw_shm_call_rpc!(raw, op.OP_VK_CREATE_INSTANCE, 1_u64, 0_u64, req.as_bytes)
        when Ok(rep) then
          match vks.decode_create_context_resp_summary(rep.as_bytes)
            when Ok(sum) then
              st.store_live_snapshot!(sum)
              st.store_raw_shm!(raw)
              st.set_inst_ctx_id!(sum.context_id)
              return
            when Err(_) then tr.raw_shm_close!(raw)
          end
        when Err(_) then tr.raw_shm_close!(raw)
      end
    when Err(_) then
  end
  # 2. Fallback to live TCP (`HELIOS_HOST_ADDR`)
  match tr.VkTcpTransport.connect_from_env
    when Ok(t) then
      mut tcp = t
      match tcp.call_rpc!(op.OP_VK_CREATE_INSTANCE, 0_u64, req.as_bytes)
        when Ok(rep) then
          match vks.decode_create_context_resp_summary(rep.as_bytes)
            when Ok(sum) then
              st.store_live_snapshot!(sum)
              seq = tcp.next_seq_id
              feats = tcp.active_features
              fd = tcp.into_raw_fd!
              st.store_tcp_transport!(fd, seq, feats, sum.context_id)
            when Err(_) then tcp.close!
          end
        when Err(_) then tcp.close!
      end
    when Err(_) then
  end
end

#[extern_c(no_unwind)]
def live_vk_create_instance(_p_ci: RawPtr, _p_alloc: RawPtr, p_instance: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_instance)
  st.acquire_lock!
  st.init_debug_mask!
  st.init_default_snapshot_if_needed!
  try_connect_live_instance!
  st.write_ptr_out(p_instance, st.init_inst_handle)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_instance(_instance: RawPtr, _p_alloc: RawPtr)
  st.acquire_lock!
  inst_ctx = st.inst_ctx_id
  if inst_ctx != 0_u64
    empty = Array[UInt8].new
    _ = st.live_call_rpc!(op.OP_VK_DESTROY_INSTANCE, inst_ctx, empty.as_bytes)
  end
  st.close_live_transport_and_shadows!
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_enumerate_physical_devices(instance: RawPtr, p_count: RawPtr, p_phys: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(instance) || Ffi.null?(p_count)
  if Ffi.null?(p_phys)
    Mem.volatile_write_u32(p_count, 1_u32)
    return sc.VK_SUCCESS
  end
  return sc.VK_INCOMPLETE if Mem.volatile_read_u32(p_count) == 0_u32
  st.write_ptr_out(p_phys, st.init_phys_handle)
  Mem.volatile_write_u32(p_count, 1_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_enumerate_physical_device_groups(instance: RawPtr, p_count: RawPtr, p_groups: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(instance) || Ffi.null?(p_count)
  if Ffi.null?(p_groups)
    Mem.volatile_write_u32(p_count, 1_u32)
    return sc.VK_SUCCESS
  end
  return sc.VK_INCOMPLETE if Mem.volatile_read_u32(p_count) == 0_u32
  ptr_sz = Mem.size_of[RawPtr]()
  off_cnt = vko.vk_chain_payload_offset(ptr_sz)
  off_arr = off_cnt + ptr_sz.to_i64
  Mem.volatile_write_u32(Ffi.ptr_add(p_groups, off_cnt), 1_u32)
  st.write_ptr_out(Ffi.ptr_add(p_groups, off_arr), st.init_phys_handle)
  Mem.volatile_write_u32(p_count, 1_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_properties(_phys: RawPtr, p_props: RawPtr)
  return if Ffi.null?(p_props)
  st.init_default_snapshot_if_needed!
  st.fill_snapshot_props(p_props)
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_properties2(_phys: RawPtr, p_props2: RawPtr)
  return if Ffi.null?(p_props2)
  ptr_sz = Mem.size_of[RawPtr]()
  off = vko.vk_chain_payload_offset(ptr_sz)
  live_vk_get_physical_device_properties(_phys, Ffi.ptr_add(p_props2, off))
  pnext_off = vko.vk_pnext_offset(ptr_sz)
  mut cur_u64 = if ptr_sz == 4_u64
    Mem.volatile_read_u32(Ffi.ptr_add(p_props2, pnext_off)).to_u64
  else
    Mem.volatile_read_u64(Ffi.ptr_add(p_props2, pnext_off))
  end
  for _depth in 0...vko.VK_MAX_PNEXT_DEPTH
    break if cur_u64 == 0_u64
    node = trusted(reason: "follow Vulkan pNext pointer chain") do ffi.u64_to_ptr(cur_u64) end
    st.fill_snapshot_pnext_node(node, Mem.volatile_read_u32(node), off)
    cur_u64 = if ptr_sz == 4_u64
      Mem.volatile_read_u32(Ffi.ptr_add(node, pnext_off)).to_u64
    else
      Mem.volatile_read_u64(Ffi.ptr_add(node, pnext_off))
    end
  end
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_features(_phys: RawPtr, p_features: RawPtr)
  return if Ffi.null?(p_features)
  st.fill_snapshot_features(p_features)
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_features2(phys: RawPtr, p_features2: RawPtr)
  return if Ffi.null?(p_features2)
  ptr_sz = Mem.size_of[RawPtr]()
  off = vko.vk_chain_payload_offset(ptr_sz)
  live_vk_get_physical_device_features(phys, Ffi.ptr_add(p_features2, off))
  pnext_off = vko.vk_pnext_offset(ptr_sz)
  mut cur_u64 = if ptr_sz == 4_u64
    Mem.volatile_read_u32(Ffi.ptr_add(p_features2, pnext_off)).to_u64
  else
    Mem.volatile_read_u64(Ffi.ptr_add(p_features2, pnext_off))
  end
  for _depth in 0...vko.VK_MAX_PNEXT_DEPTH
    break if cur_u64 == 0_u64
    node = trusted(reason: "follow Vulkan Features2 pNext pointer chain") do ffi.u64_to_ptr(cur_u64) end
    st.fill_snapshot_features_pnext_node(node, Mem.volatile_read_u32(node), off)
    cur_u64 = if ptr_sz == 4_u64
      Mem.volatile_read_u32(Ffi.ptr_add(node, pnext_off)).to_u64
    else
      Mem.volatile_read_u64(Ffi.ptr_add(node, pnext_off))
    end
  end
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_memory_properties(_phys: RawPtr, p_mem: RawPtr)
  return if Ffi.null?(p_mem)
  st.init_default_snapshot_if_needed!
  st.fill_snapshot_mem_props(p_mem)
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_memory_properties2(phys: RawPtr, p_mem2: RawPtr)
  return if Ffi.null?(p_mem2)
  live_vk_get_physical_device_memory_properties(phys, Ffi.ptr_add(p_mem2, vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())))
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_queue_family_properties(_phys: RawPtr, p_count: RawPtr, p_props: RawPtr)
  return if Ffi.null?(p_count)
  st.init_default_snapshot_if_needed!
  total = st.snapshot_qf_count
  if Ffi.null?(p_props)
    Mem.volatile_write_u32(p_count, total)
    return
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < total then cap else total end
  st.copy_snapshot_queue_families(p_props, to_w, vko.VK_QF_PROPS_STRIDE, 0)
  Mem.volatile_write_u32(p_count, to_w)
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_queue_family_properties2(_phys: RawPtr, p_count: RawPtr, p_props2: RawPtr)
  return if Ffi.null?(p_count)
  st.init_default_snapshot_if_needed!
  total = st.snapshot_qf_count
  if Ffi.null?(p_props2)
    Mem.volatile_write_u32(p_count, total)
    return
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < total then cap else total end
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  st.copy_snapshot_queue_families(p_props2, to_w, off + vko.VK_QF_PROPS_STRIDE, off)
  Mem.volatile_write_u32(p_count, to_w)
end

#[extern_c(no_unwind)]
def live_vk_enumerate_device_extension_properties(_phys: RawPtr, _p_layer: RawPtr, p_count: RawPtr, p_props: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  # Advertise extensions wired end-to-end (incl. Mesa 26.2 Zink Vulkan 1.3 required=True set).
  total: UInt32 = 14_u32
  if Ffi.null?(p_props)
    Mem.volatile_write_u32(p_count, total)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < total then cap else total end
  if to_w > 0_u32  then st.write_ext_entry(p_props, 0_u32, "VK_KHR_swapchain", 70_u32) end
  if to_w > 1_u32  then st.write_ext_entry(p_props, 1_u32, "VK_KHR_synchronization2", 1_u32) end
  if to_w > 2_u32  then st.write_ext_entry(p_props, 2_u32, "VK_KHR_timeline_semaphore", 2_u32) end
  if to_w > 3_u32  then st.write_ext_entry(p_props, 3_u32, "VK_KHR_buffer_device_address", 1_u32) end
  if to_w > 4_u32  then st.write_ext_entry(p_props, 4_u32, "VK_KHR_maintenance1", 2_u32) end
  if to_w > 5_u32  then st.write_ext_entry(p_props, 5_u32, "VK_KHR_maintenance4", 2_u32) end
  if to_w > 6_u32  then st.write_ext_entry(p_props, 6_u32, "VK_KHR_maintenance5", 1_u32) end
  if to_w > 7_u32  then st.write_ext_entry(p_props, 7_u32, "VK_KHR_copy_commands2", 1_u32) end
  if to_w > 8_u32  then st.write_ext_entry(p_props, 8_u32, "VK_KHR_create_renderpass2", 1_u32) end
  if to_w > 9_u32  then st.write_ext_entry(p_props, 9_u32, "VK_KHR_descriptor_update_template", 1_u32) end
  if to_w > 10_u32 then st.write_ext_entry(p_props, 10_u32, "VK_KHR_dynamic_rendering", 1_u32) end
  if to_w > 11_u32 then st.write_ext_entry(p_props, 11_u32, "VK_EXT_robustness2", 1_u32) end
  if to_w > 12_u32 then st.write_ext_entry(p_props, 12_u32, "VK_EXT_custom_border_color", 12_u32) end
  if to_w > 13_u32 then st.write_ext_entry(p_props, 13_u32, "VK_EXT_line_rasterization", 1_u32) end
  Mem.volatile_write_u32(p_count, to_w)
  if to_w < total then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_enumerate_device_layer_properties(_phys: RawPtr, p_count: RawPtr, _p_props: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  Mem.volatile_write_u32(p_count, 0_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_create_device(_phys: RawPtr, _p_ci: RawPtr, _p_alloc: RawPtr, p_dev: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_dev)
  st.acquire_lock!
  slot: UInt8 = 1_u8
  inst_ctx = st.inst_ctx_id
  ctx_id = if inst_ctx <= 0x00FFFFFFFFFFFFFF_u64
    vks.pack_device_context_id(inst_ctx, slot.to_u64)
  else
    slot.to_u64
  end
  dev_h = match ph.HeliosHandle.pack(ph.HandleType::Device, slot, 1_u16, 0_u32)
    when Some(hh) then hh.raw
    when None     then 1_u64
  end
  req = vks.encode_create_device_req(dev_h, 0_u32, 0_u32, 1_u32, true)
  match st.live_call_rpc!(op.OP_VK_CREATE_DEVICE, ctx_id, req.as_bytes)
    when Ok(rep) then
      match vks.decode_create_device_resp(rep.as_bytes)
        when Ok(cd) then
          if cd.vk_result != sc.VK_SUCCESS
            st.release_lock!
            return cd.vk_result
          end
        when Err(_) then
      end
    when Err(_) then
  end
  st.write_ptr_out(p_dev, st.init_dev_handle(slot, ctx_id))
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_device(_dev: RawPtr, _p_alloc: RawPtr)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    empty = Array[UInt8].new
    _ = st.live_call_rpc!(op.OP_VK_DESTROY_DEVICE, dev_ctx, empty.as_bytes)
  end
  st.clear_dev_ctx!
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_get_device_queue(_dev: RawPtr, qf: UInt32, qi: UInt32, p_queue: RawPtr)
  st.write_ptr_out(p_queue, st.init_queue_handle_for(qf, qi))
end

#[extern_c(no_unwind)]
def live_vk_get_device_queue2(dev: RawPtr, p_info: RawPtr, p_queue: RawPtr)
  mut qf: UInt32 = 0_u32
  mut qi: UInt32 = 0_u32
  if !Ffi.null?(p_info)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    qf = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_DEV_QUEUE2_OFF_FAMILY))
    qi = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_DEV_QUEUE2_OFF_INDEX))
  end
  live_vk_get_device_queue(dev, qf, qi, p_queue)
end

# ============================================================================
# 2. Proc-Addr Resolvers (PhysicalDevice, Live Device, Compat Fallbacks)
# ============================================================================

def resolve_live_phys_proc(p_name: RawPtr) -> RawPtr
  if st.cstr_eq?(p_name, "vkGetPhysicalDeviceProperties")
    return Ffi.ptr_add(live_vk_get_physical_device_properties, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceProperties2") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceProperties2KHR")
    return Ffi.ptr_add(live_vk_get_physical_device_properties2, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceFeatures")
    return Ffi.ptr_add(live_vk_get_physical_device_features, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceFeatures2") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceFeatures2KHR")
    return Ffi.ptr_add(live_vk_get_physical_device_features2, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceMemoryProperties")
    return Ffi.ptr_add(live_vk_get_physical_device_memory_properties, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceMemoryProperties2") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceMemoryProperties2KHR")
    return Ffi.ptr_add(live_vk_get_physical_device_memory_properties2, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceQueueFamilyProperties")
    return Ffi.ptr_add(live_vk_get_physical_device_queue_family_properties, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceQueueFamilyProperties2") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceQueueFamilyProperties2KHR")
    return Ffi.ptr_add(live_vk_get_physical_device_queue_family_properties2, 0)
  elsif st.cstr_eq?(p_name, "vkEnumerateDeviceExtensionProperties")
    return Ffi.ptr_add(live_vk_enumerate_device_extension_properties, 0)
  elsif st.cstr_eq?(p_name, "vkEnumerateDeviceLayerProperties")
    return Ffi.ptr_add(live_vk_enumerate_device_layer_properties, 0)
  elsif st.cstr_eq?(p_name, "vkCreateDevice")
    return Ffi.ptr_add(live_vk_create_device, 0)
  end
  Ffi.null
end

def resolve_live_dev_proc(p_name: RawPtr) -> RawPtr
  if st.cstr_eq?(p_name, "vkGetDeviceProcAddr") then return Ffi.ptr_add(cdylib_vk_get_device_proc_addr, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyDevice") then return Ffi.ptr_add(live_vk_destroy_device, 0)
  elsif st.cstr_eq?(p_name, "vkGetDeviceQueue") then return Ffi.ptr_add(live_vk_get_device_queue, 0)
  elsif st.cstr_eq?(p_name, "vkGetDeviceQueue2") then return Ffi.ptr_add(live_vk_get_device_queue2, 0)
  end
  pm = cmem.resolve_mem_proc(p_name)
  return pm if !Ffi.null?(pm)
  ps = cso.resolve_sync_obj_proc(p_name)
  return ps if !Ffi.null?(ps)
  pw = cwsi.resolve_wsi_proc(p_name)
  return pw if !Ffi.null?(pw)
  ccmd.resolve_cmd_proc(p_name)
end

# ============================================================================
# 3. The 7 Canonical Exported Khronos Loader-ICD C-ABI Symbols
# ============================================================================

#[export("vk_icdNegotiateLoaderICDInterfaceVersion")]
#[extern_c(no_unwind)]
pub def cdylib_vk_icd_negotiate_loader_interface_version(p_supported_version: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_supported_version)
  req = Mem.volatile_read_u32(p_supported_version)
  match sc.icd_negotiate_version_verified(req.to_u64)
    when Some(ver) then
      Mem.volatile_write_u32(p_supported_version, ver.to_u32)
      sc.VK_SUCCESS
    when None then sc.VK_ERROR_INCOMPATIBLE_DRIVER
  end
end

#[export("vkEnumerateInstanceVersion")]
#[extern_c(no_unwind)]
pub def cdylib_vk_enumerate_instance_version(p_api_version: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_api_version)
  ver = sc.vk_make_api_version_verified(0_u64, 1_u64, 3_u64, 296_u64).to_u32
  Mem.volatile_write_u32(p_api_version, ver)
  sc.VK_SUCCESS
end

#[export("vkEnumerateInstanceLayerProperties")]
#[extern_c(no_unwind)]
pub def cdylib_vk_enumerate_instance_layer_properties(p_property_count: RawPtr, _p_properties: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_property_count)
  Mem.volatile_write_u32(p_property_count, 0_u32)
  sc.VK_SUCCESS
end

#[export("vkEnumerateInstanceExtensionProperties")]
#[extern_c(no_unwind)]
pub def cdylib_vk_enumerate_instance_extension_properties(_p_layer: RawPtr, p_count: RawPtr, p_props: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  total: UInt32 = 8_u32
  if Ffi.null?(p_props)
    Mem.volatile_write_u32(p_count, total)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < total then cap else total end
  if to_w > 0_u32 then st.write_ext_entry(p_props, 0_u32, "VK_KHR_surface", 25_u32) end
  if to_w > 1_u32 then st.write_ext_entry(p_props, 1_u32, "VK_KHR_get_physical_device_properties2", 2_u32) end
  if to_w > 2_u32 then st.write_ext_entry(p_props, 2_u32, "VK_KHR_get_surface_capabilities2", 1_u32) end
  if to_w > 3_u32 then st.write_ext_entry(p_props, 3_u32, "VK_EXT_headless_surface", 1_u32) end
  if to_w > 4_u32 then st.write_ext_entry(p_props, 4_u32, "VK_KHR_xcb_surface", 6_u32) end
  if to_w > 5_u32 then st.write_ext_entry(p_props, 5_u32, "VK_KHR_xlib_surface", 6_u32) end
  if to_w > 6_u32 then st.write_ext_entry(p_props, 6_u32, "VK_KHR_wayland_surface", 6_u32) end
  if to_w > 7_u32 then st.write_ext_entry(p_props, 7_u32, "VK_KHR_win32_surface", 6_u32) end
  Mem.volatile_write_u32(p_count, to_w)
  if to_w < total then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[export("vk_icdGetInstanceProcAddr")]
#[extern_c(no_unwind)]
pub def cdylib_vk_icd_get_instance_proc_addr(instance: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(p_name)
  if st.cstr_eq?(p_name, "vkEnumerateInstanceVersion") then return Ffi.ptr_add(cdylib_vk_enumerate_instance_version, 0)
  elsif st.cstr_eq?(p_name, "vkEnumerateInstanceLayerProperties") then return Ffi.ptr_add(cdylib_vk_enumerate_instance_layer_properties, 0)
  elsif st.cstr_eq?(p_name, "vkEnumerateInstanceExtensionProperties") then return Ffi.ptr_add(cdylib_vk_enumerate_instance_extension_properties, 0)
  elsif st.cstr_eq?(p_name, "vkCreateInstance") then return Ffi.ptr_add(live_vk_create_instance, 0)
  elsif st.cstr_eq?(p_name, "vkGetInstanceProcAddr") then return Ffi.ptr_add(cdylib_vk_icd_get_instance_proc_addr, 0)
  end
  return Ffi.null if Ffi.null?(instance)
  if st.cstr_eq?(p_name, "vkDestroyInstance") then return Ffi.ptr_add(live_vk_destroy_instance, 0)
  elsif st.cstr_eq?(p_name, "vkEnumeratePhysicalDevices") then return Ffi.ptr_add(live_vk_enumerate_physical_devices, 0)
  elsif st.cstr_eq?(p_name, "vkEnumeratePhysicalDeviceGroups") || st.cstr_eq?(p_name, "vkEnumeratePhysicalDeviceGroupsKHR")
    return Ffi.ptr_add(live_vk_enumerate_physical_device_groups, 0)
  end
  p_phys = resolve_live_phys_proc(p_name)
  return p_phys if !Ffi.null?(p_phys)
  p_phys_compat = ccmd.resolve_compat_phys_proc(p_name)
  return p_phys_compat if !Ffi.null?(p_phys_compat)
  p_dev = resolve_live_dev_proc(p_name)
  return p_dev if !Ffi.null?(p_dev)
  ccmd.resolve_compat_dev_proc(p_name)
end

#[export("vk_icdGetPhysicalDeviceProcAddr")]
#[extern_c(no_unwind)]
pub def cdylib_vk_icd_get_physical_device_proc_addr(instance: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(instance) || Ffi.null?(p_name)
  p_phys = resolve_live_phys_proc(p_name)
  return p_phys if !Ffi.null?(p_phys)
  ccmd.resolve_compat_phys_proc(p_name)
end

#[export("vkGetDeviceProcAddr")]
#[extern_c(no_unwind)]
pub def cdylib_vk_get_device_proc_addr(device: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(device) || Ffi.null?(p_name)
  p_dev = resolve_live_dev_proc(p_name)
  return p_dev if !Ffi.null?(p_dev)
  ccmd.resolve_compat_dev_proc(p_name)
end
