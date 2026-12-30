# Helios D3D12 UMD — Core Device State, Heaps, Resources, PSO Stream _0075 & sret Helpers (`no_alloc`)
# Owns:    UMD12-04 D3D12DDI_DEVICE_FUNCS_CORE state: heaps, committed/placed/opened resources,
#          WebGPU zero-init tracking, PSO + _0075 stream subobjects -> VK_KHR_dynamic_rendering,
#          command signatures, query heaps, GetResourceAllocationInfo (16B) & GetCustomHeapProperties (20B).

module HeliosUmd12DeviceFuncs
no_alloc

import abi_types as uabi
import caps_formats as caps
import gpuva_tree as gva
import descriptors as desc

# ============================================================================
# 1. Heap Types, Resource Dimensions, Pipeline Stream _0075 & Query Constants
# ============================================================================

pub const D3D12_HEAP_TYPE_DEFAULT: UInt32 = 1_u32
pub const D3D12_HEAP_TYPE_UPLOAD: UInt32 = 2_u32
pub const D3D12_HEAP_TYPE_READBACK: UInt32 = 3_u32
pub const D3D12_HEAP_TYPE_CUSTOM: UInt32 = 4_u32

pub const D3D12_CPU_PAGE_UNKNOWN: UInt32 = 0_u32
pub const D3D12_CPU_PAGE_NOT_AVAILABLE: UInt32 = 1_u32
pub const D3D12_CPU_PAGE_WRITE_COMBINE: UInt32 = 2_u32
pub const D3D12_CPU_PAGE_WRITE_BACK: UInt32 = 3_u32

pub const D3D12_MEMORY_POOL_UNKNOWN: UInt32 = 0_u32
pub const D3D12_MEMORY_POOL_L0: UInt32 = 1_u32  # System / COHERENT_SHM
pub const D3D12_MEMORY_POOL_L1: UInt32 = 2_u32  # Device Local VRAM

pub const RES_DIM_BUFFER: UInt32 = 1_u32
pub const RES_DIM_TEXTURE1D: UInt32 = 2_u32
pub const RES_DIM_TEXTURE2D: UInt32 = 3_u32
pub const RES_DIM_TEXTURE3D: UInt32 = 4_u32

# D3D12DDI_PIPELINE_STATE_SUBOBJECT_TYPE (_0075 stream subobjects)
pub const PSO_SUBOBJ_ROOT_SIG: UInt32 = 0_u32
pub const PSO_SUBOBJ_VS: UInt32 = 1_u32
pub const PSO_SUBOBJ_PS: UInt32 = 2_u32
pub const PSO_SUBOBJ_DS: UInt32 = 3_u32
pub const PSO_SUBOBJ_HS: UInt32 = 4_u32
pub const PSO_SUBOBJ_GS: UInt32 = 5_u32
pub const PSO_SUBOBJ_CS: UInt32 = 6_u32
pub const PSO_SUBOBJ_BLEND: UInt32 = 8_u32
pub const PSO_SUBOBJ_DEPTH_STENCIL: UInt32 = 9_u32
pub const PSO_SUBOBJ_INPUT_LAYOUT: UInt32 = 11_u32
pub const PSO_SUBOBJ_RASTERIZER: UInt32 = 13_u32
pub const PSO_SUBOBJ_RTV_FORMATS: UInt32 = 14_u32
pub const PSO_SUBOBJ_DSV_FORMAT: UInt32 = 15_u32
pub const PSO_SUBOBJ_SAMPLE_DESC: UInt32 = 16_u32

# Query Heap Types
pub const QUERY_HEAP_OCCLUSION: UInt32 = 0_u32
pub const QUERY_HEAP_TIMESTAMP: UInt32 = 1_u32
pub const QUERY_HEAP_PIPELINE_STATS: UInt32 = 2_u32
pub const QUERY_HEAP_COPY_QUEUE_TIMESTAMP: UInt32 = 5_u32

pub const DEV_MAX_HEAPS: Int64 = 4
pub const DEV_MAX_RESOURCES: Int64 = 8
pub const DEV_MAX_PSOS: Int64 = 4
pub const DEV_MAX_QUERY_HEAPS: Int64 = 4
pub const DEV_MAX_CMD_SIGS: Int64 = 4

# ============================================================================
# 2. Formally Verified Custom Heap Properties (20B sret) & PSO _0075 Stream Math
# ============================================================================

# Formally proves L0/L1 memory pool mapping for D3D12 heap types.
pub verified total def custom_heap_memory_pool(heap_type: UInt32) -> pool: UInt32
  ensures (heap_type == D3D12_HEAP_TYPE_DEFAULT ==> pool == D3D12_MEMORY_POOL_L1)
  ensures ((heap_type == D3D12_HEAP_TYPE_UPLOAD || heap_type == D3D12_HEAP_TYPE_READBACK) ==> pool == D3D12_MEMORY_POOL_L0)

  if heap_type == D3D12_HEAP_TYPE_DEFAULT
    D3D12_MEMORY_POOL_L1
  elsif heap_type == D3D12_HEAP_TYPE_UPLOAD || heap_type == D3D12_HEAP_TYPE_READBACK
    D3D12_MEMORY_POOL_L0
  else
    D3D12_MEMORY_POOL_UNKNOWN
  end
end

# Formally proves CPU page property mapping for D3D12 heap types.
pub verified total def custom_heap_cpu_page_property(heap_type: UInt32) -> prop: UInt32
  ensures (heap_type == D3D12_HEAP_TYPE_DEFAULT ==> prop == D3D12_CPU_PAGE_NOT_AVAILABLE)
  ensures (heap_type == D3D12_HEAP_TYPE_UPLOAD ==> prop == D3D12_CPU_PAGE_WRITE_COMBINE)
  ensures (heap_type == D3D12_HEAP_TYPE_READBACK ==> prop == D3D12_CPU_PAGE_WRITE_BACK)

  if heap_type == D3D12_HEAP_TYPE_DEFAULT
    D3D12_CPU_PAGE_NOT_AVAILABLE
  elsif heap_type == D3D12_HEAP_TYPE_UPLOAD
    D3D12_CPU_PAGE_WRITE_COMBINE
  elsif heap_type == D3D12_HEAP_TYPE_READBACK
    D3D12_CPU_PAGE_WRITE_BACK
  else
    D3D12_CPU_PAGE_UNKNOWN
  end
end

# Computes exact 20-byte D3D12DDI_HEAP_PROPERTIES for sret GetCustomHeapProperties.
pub def compute_custom_heap_properties(
  node_mask: UInt32,
  heap_type: UInt32
) -> uabi.D3D12DDI_HEAP_PROPERTIES
  eff_mask = if node_mask == 0_u32 then 1_u32 else node_mask end
  uabi.D3D12DDI_HEAP_PROPERTIES.new(
    heap_type: D3D12_HEAP_TYPE_CUSTOM,
    cpu_page_property: custom_heap_cpu_page_property(heap_type),
    memory_pool: custom_heap_memory_pool(heap_type),
    creation_node_mask: eff_mask,
    visible_node_mask: eff_mask
  )
end

# Verified step advance for _0075 pipeline state stream subobjects (proves monotonic cursor <= total).
pub verified total def pso_stream_step_valid?(
  cursor: UInt64,
  subobj_payload_bytes: UInt64,
  total_bytes: UInt64
) -> ok: Bool
  requires cursor <= total_bytes
  requires subobj_payload_bytes <= 4096_u64
  ensures  ok ==> (total_bytes - cursor >= 8_u64 + subobj_payload_bytes)

  needed = 8_u64 + subobj_payload_bytes
  total_bytes - cursor >= needed
end

# ============================================================================
# 3. Device Object Pool Structs (`no_alloc`)
# ============================================================================

pub struct DeviceHeapObj
  in_use: Bool
  heap_id: UInt32
  heap_type: UInt32
  size_bytes: UInt64
  alignment: UInt64
  shared: Bool
  vk_memory: UInt64
end

pub struct DeviceResourceObj
  in_use: Bool
  resource_id: UInt32
  heap_id: UInt32
  dimension: UInt32
  width: UInt64
  height: UInt32
  depth_or_layers: UInt32
  mip_levels: UInt32
  dxgi_format: UInt32
  vk_format: UInt32
  sample_count: UInt32
  gpu_va: UInt64
  size_bytes: UInt64
  vk_handle: UInt64
  global_surf_id: UInt64
  current_state: UInt32
  zero_init_pending: Bool
  is_shared: Bool
end

pub struct DynamicRenderingPsoKey
  in_use: Bool
  pso_id: UInt32
  is_compute: Bool
  root_sig_id: UInt32
  rtv_count: UInt32
  rtv_vk_formats: FixedArray[UInt32, 8]
  dsv_vk_format: UInt32
  sample_count: UInt32
  has_vs: Bool
  has_ps: Bool
  has_cs: Bool
  uses_dynamic_rendering: Bool
end

pub struct QueryHeapObj
  in_use: Bool
  heap_id: UInt32
  query_type: UInt32
  count: UInt32
end

pub struct CommandSignatureObj
  in_use: Bool
  sig_id: UInt32
  byte_stride: UInt32
  arg_count: UInt32
  root_sig_id: UInt32
end

pub struct DeviceState
  active: Bool
  context_id: UInt32
  next_obj_id: UInt32
  next_gpu_va: UInt64
  gpuva_tree: gva.GpuVaIntervalTree
  heaps: FixedArray[DeviceHeapObj, 4]
  resources: FixedArray[DeviceResourceObj, 8]
  psos: FixedArray[DynamicRenderingPsoKey, 4]
  query_heaps: FixedArray[QueryHeapObj, 4]
  cmd_sigs: FixedArray[CommandSignatureObj, 4]
  zero_init_dispatches: UInt32
  shared_opens: UInt32
end

def empty_heap_obj -> DeviceHeapObj
  DeviceHeapObj.new(in_use: false, heap_id: 0_u32, heap_type: 0_u32, size_bytes: 0_u64, alignment: 65536_u64, shared: false, vk_memory: 0_u64)
end

def empty_res_obj -> DeviceResourceObj
  DeviceResourceObj.new(
    in_use: false, resource_id: 0_u32, heap_id: 0_u32, dimension: 0_u32,
    width: 0_u64, height: 0_u32, depth_or_layers: 0_u32, mip_levels: 1_u32,
    dxgi_format: 0_u32, vk_format: 0_u32, sample_count: 1_u32, gpu_va: 0_u64,
    size_bytes: 0_u64, vk_handle: 0_u64, global_surf_id: 0_u64,
    current_state: 0_u32, zero_init_pending: false, is_shared: false
  )
end

def empty_pso_obj -> DynamicRenderingPsoKey
  DynamicRenderingPsoKey.new(
    in_use: false, pso_id: 0_u32, is_compute: false, root_sig_id: 0_u32,
    rtv_count: 0_u32, rtv_vk_formats: FixedArray.filled(0_u32), dsv_vk_format: 0_u32,
    sample_count: 1_u32, has_vs: false, has_ps: false, has_cs: false, uses_dynamic_rendering: true
  )
end

def empty_query_heap -> QueryHeapObj
  QueryHeapObj.new(in_use: false, heap_id: 0_u32, query_type: 0_u32, count: 0_u32)
end

def empty_cmd_sig -> CommandSignatureObj
  CommandSignatureObj.new(in_use: false, sig_id: 0_u32, byte_stride: 0_u32, arg_count: 0_u32, root_sig_id: 0_u32)
end

pub def device_state_new(context_id: UInt32) -> DeviceState
  DeviceState.new(
    active: true,
    context_id: context_id,
    next_obj_id: 1_u32,
    next_gpu_va: 0x0001_0000_0000_u64, # 4 GiB base in 40-bit WDDM 2.0 guest VA
    gpuva_tree: gva.gpuva_tree_new,
    heaps: FixedArray.filled(empty_heap_obj),
    resources: FixedArray.filled(empty_res_obj),
    psos: FixedArray.filled(empty_pso_obj),
    query_heaps: FixedArray.filled(empty_query_heap),
    cmd_sigs: FixedArray.filled(empty_cmd_sig),
    zero_init_dispatches: 0_u32,
    shared_opens: 0_u32
  )
end

# ============================================================================
# 4. Heap, Resource (Committed/Placed/Opened), PSO _0075 & Query Operations
# ============================================================================

pub def device_create_heap!(
  mut dev: DeviceState,
  heap_type: UInt32,
  size_bytes: UInt64,
  alignment: UInt64,
  shared: Bool
) -> UInt32
  return 0_u32 if !dev.active || size_bytes == 0_u64
  return 0_u32 if heap_type < D3D12_HEAP_TYPE_DEFAULT || heap_type > D3D12_HEAP_TYPE_CUSTOM
  i: Int64 = 0
  while i < DEV_MAX_HEAPS
    if !dev.heaps[i].in_use
      hid = dev.next_obj_id
      dev.next_obj_id += 1_u32
      dev.heaps[i] = DeviceHeapObj.new(
        in_use: true,
        heap_id: hid,
        heap_type: heap_type,
        size_bytes: size_bytes,
        alignment: if alignment == 0_u64 then caps.D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT else alignment end,
        shared: shared,
        vk_memory: 0x10000_u64 + hid.to_u64
      )
      return hid
    end
    i += 1
  end
  0_u32
end

pub def device_create_resource!(
  mut dev: DeviceState,
  heap_id: UInt32,
  dimension: UInt32,
  width: UInt64,
  height: UInt32,
  depth_or_layers: UInt32,
  mip_levels: UInt32,
  dxgi_fmt: UInt32,
  sample_count: UInt32,
  initial_state: UInt32,
  global_surf_id: UInt64
) -> UInt32
  return 0_u32 if !dev.active || width == 0_u64 || height == 0_u32 || depth_or_layers == 0_u32
  return 0_u32 if dimension < RES_DIM_BUFFER || dimension > RES_DIM_TEXTURE3D
  vk_fmt = if dimension == RES_DIM_BUFFER then 0_u32 else caps.dxgi_format_to_vk(dxgi_fmt) end
  return 0_u32 if dimension != RES_DIM_BUFFER && vk_fmt == 0_u32
  sc = if sample_count == 1_u32 || sample_count == 2_u32 || sample_count == 4_u32 || sample_count == 8_u32 then sample_count else 1_u32 end
  alloc_sz = if dimension == RES_DIM_BUFFER
    if width <= UInt64::MAX - 255_u64 then caps.align_up_256(width) else width end
  else
    w_clamped = if width > 16384_u64 then 16384_u64 else width end
    h_clamped = if height.to_u64 > 16384_u64 then 16384_u64 else height.to_u64 end
    d_clamped = if depth_or_layers.to_u64 > 2048_u64 then 2048_u64 else depth_or_layers.to_u64 end
    caps.compute_resource_allocation_info(w_clamped, h_clamped, d_clamped, dxgi_fmt, sc).size_in_bytes
  end

  i: Int64 = 0
  while i < DEV_MAX_RESOURCES
    if !dev.resources[i].in_use
      rid = dev.next_obj_id
      dev.next_obj_id += 1_u32
      vk_h = 0x20000_u64 + rid.to_u64
      va: UInt64 = 0_u64
      if dimension == RES_DIM_BUFFER
        va = dev.next_gpu_va
        stride = if alloc_sz < 65536_u64 then 65536_u64 else alloc_sz end
        err = gva.gpuva_insert!(mut dev.gpuva_tree, va, alloc_sz, vk_h, heap_id, 0_u32)
        return 0_u32 if err != gva.GPUVA_ERR_OK
        dev.next_gpu_va += stride + 65536_u64
      end
      is_opened = global_surf_id != 0_u64
      need_zero = caps.resource_needs_zero_init?(is_opened, false)
      if need_zero
        dev.zero_init_dispatches += 1_u32
      end
      if is_opened
        dev.shared_opens += 1_u32
      end
      dev.resources[i] = DeviceResourceObj.new(
        in_use: true,
        resource_id: rid,
        heap_id: heap_id,
        dimension: dimension,
        width: width,
        height: height,
        depth_or_layers: depth_or_layers,
        mip_levels: if mip_levels == 0_u32 then 1_u32 else mip_levels end,
        dxgi_format: dxgi_fmt,
        vk_format: vk_fmt,
        sample_count: sc,
        gpu_va: va,
        size_bytes: alloc_sz,
        vk_handle: vk_h,
        global_surf_id: global_surf_id,
        current_state: initial_state,
        zero_init_pending: need_zero,
        is_shared: is_opened
      )
      return rid
    end
    i += 1
  end
  0_u32
end

pub def device_destroy_resource!(mut dev: DeviceState, resource_id: UInt32) -> Bool
  i: Int64 = 0
  while i < DEV_MAX_RESOURCES
    if dev.resources[i].in_use && dev.resources[i].resource_id == resource_id
      va = dev.resources[i].gpu_va
      if va != 0_u64
        _ = gva.gpuva_remove!(mut dev.gpuva_tree, va)
      end
      dev.resources[i] = empty_res_obj
      return true
    end
    i += 1
  end
  false
end

# Parses a flat _0075 pipeline state stream buffer (`[type:u32, val:u32]` pairs) into a
# VK_KHR_dynamic_rendering PSO key (no legacy VkRenderPass required!).
pub def device_create_pso_from_stream_0075!(
  mut dev: DeviceState,
  subobj_types: FixedArray[UInt32, 16],
  subobj_vals: FixedArray[UInt32, 16],
  subobj_count: UInt32
) -> UInt32
  return 0_u32 if !dev.active || subobj_count == 0_u32 || subobj_count > 16_u32
  slot: Int64 = -1
  i: Int64 = 0
  while i < DEV_MAX_PSOS
    if !dev.psos[i].in_use
      slot = i
      break
    end
    i += 1
  end
  return 0_u32 if slot < 0

  pso = empty_pso_obj
  pso.in_use = true
  pso.pso_id = dev.next_obj_id
  dev.next_obj_id += 1_u32
  pso.uses_dynamic_rendering = true

  k: UInt32 = 0_u32
  while k < subobj_count
    t = subobj_types[k.to_i64]
    v = subobj_vals[k.to_i64]
    case t
    when PSO_SUBOBJ_ROOT_SIG    then pso.root_sig_id = v
    when PSO_SUBOBJ_VS          then pso.has_vs = v != 0_u32
    when PSO_SUBOBJ_PS          then pso.has_ps = v != 0_u32
    when PSO_SUBOBJ_CS
      pso.has_cs = v != 0_u32
      pso.is_compute = v != 0_u32
    when PSO_SUBOBJ_RTV_FORMATS
      if pso.rtv_count < 8_u32
        pso.rtv_vk_formats[pso.rtv_count.to_i64] = caps.dxgi_format_to_vk(v)
        pso.rtv_count += 1_u32
      end
    when PSO_SUBOBJ_DSV_FORMAT  then pso.dsv_vk_format = caps.dxgi_format_to_vk(v)
    when PSO_SUBOBJ_SAMPLE_DESC then pso.sample_count = if v == 0_u32 then 1_u32 else v end
    when _                      then ()
    end
    k += 1_u32
  end

  if !pso.is_compute && !pso.has_vs
    return 0_u32
  end
  dev.psos[slot] = pso
  pso.pso_id
end

pub def device_create_query_heap!(mut dev: DeviceState, query_type: UInt32, count: UInt32) -> UInt32
  return 0_u32 if !dev.active || count == 0_u32
  i: Int64 = 0
  while i < DEV_MAX_QUERY_HEAPS
    if !dev.query_heaps[i].in_use
      qid = dev.next_obj_id
      dev.next_obj_id += 1_u32
      dev.query_heaps[i] = QueryHeapObj.new(in_use: true, heap_id: qid, query_type: query_type, count: count)
      return qid
    end
    i += 1
  end
  0_u32
end

pub def device_create_command_signature!(
  mut dev: DeviceState,
  byte_stride: UInt32,
  arg_count: UInt32,
  root_sig_id: UInt32
) -> UInt32
  return 0_u32 if !dev.active || byte_stride == 0_u32 || arg_count == 0_u32
  i: Int64 = 0
  while i < DEV_MAX_CMD_SIGS
    if !dev.cmd_sigs[i].in_use
      sid = dev.next_obj_id
      dev.next_obj_id += 1_u32
      dev.cmd_sigs[i] = CommandSignatureObj.new(in_use: true, sig_id: sid, byte_stride: byte_stride, arg_count: arg_count, root_sig_id: root_sig_id)
      return sid
    end
    i += 1
  end
  0_u32
end

pub def device_get_resource_gpu_va(dev: DeviceState, resource_id: UInt32) -> UInt64
  i: Int64 = 0
  while i < DEV_MAX_RESOURCES
    if dev.resources[i].in_use && dev.resources[i].resource_id == resource_id
      return dev.resources[i].gpu_va
    end
    i += 1
  end
  0_u64
end

pub def device_get_resource_zero_init_pending?(dev: DeviceState, resource_id: UInt32) -> Bool
  i: Int64 = 0
  while i < DEV_MAX_RESOURCES
    if dev.resources[i].in_use && dev.resources[i].resource_id == resource_id
      return dev.resources[i].zero_init_pending
    end
    i += 1
  end
  false
end
