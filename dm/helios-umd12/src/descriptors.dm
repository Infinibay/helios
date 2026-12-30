# Helios D3D12 UMD — 4-Set Vulkan-Legal Root Signature & Descriptor Heap Engine (`no_alloc`)
# Owns:    UMD12-03 <=4-set descriptor architecture (max 1 VK_KHR_push_descriptor), CPU-only heaps (0 host RPCs),
#          Shader-Visible CBV_SRV_UAV -> Set 0, Sampler -> Set 1 (<=2048), Inline Root Views -> Set 2 (push_descriptor),
#          Static Samplers -> Set 3, 128B Push Constants + Push-UBO spill, verified CopyDescriptors bounds.

module HeliosUmd12Descriptors
no_alloc

import gpuva_tree as gva

# ============================================================================
# 1. Frozen 4-Set Vulkan-Legal ABI Constants (RFC-0003 Section 1.2 & UMD12-03)
# ============================================================================

pub const VK_MAX_DESCRIPTOR_SETS: UInt32 = 4_u32
pub const VK_MAX_PUSH_DESCRIPTOR_SETS: UInt32 = 1_u32

pub const SET_BINDLESS_CBV_SRV_UAV: UInt32 = 0_u32   # UPDATE_AFTER_BIND | PARTIALLY_BOUND | VARIABLE_DESCRIPTOR_COUNT
pub const SET_SAMPLER_HEAP: UInt32 = 1_u32           # <= 2048 samplers
pub const SET_INLINE_ROOT_PUSH_DESC: UInt32 = 2_u32  # Sole VK_KHR_push_descriptor set (VUID-00293)
pub const SET_STATIC_SAMPLERS: UInt32 = 3_u32        # Immutable static samplers

# Descriptor binding flags for Set 0 (Vulkan 1.2 descriptor indexing)
pub const VK_DESC_BINDING_UPDATE_AFTER_BIND: UInt32 = 1_u32
pub const VK_DESC_BINDING_PARTIALLY_BOUND: UInt32 = 4_u32
pub const VK_DESC_BINDING_VARIABLE_COUNT: UInt32 = 8_u32
pub const SET0_BINDLESS_FLAGS: UInt32 = 13_u32       # 1 | 4 | 8

# D3D12 Descriptor Heap Types
pub const HEAP_TYPE_CBV_SRV_UAV: UInt32 = 0_u32
pub const HEAP_TYPE_SAMPLER: UInt32 = 1_u32
pub const HEAP_TYPE_RTV: UInt32 = 2_u32
pub const HEAP_TYPE_DSV: UInt32 = 3_u32

pub const MAX_SAMPLER_HEAP_DESCRIPTORS: UInt32 = 2048_u32
pub const MAX_CBV_SRV_UAV_HEAP_DESCRIPTORS: UInt32 = 1_000_000_u32
pub const MAX_ROOT_SIGNATURE_DWORDS: UInt32 = 64_u32
pub const MAX_PUSH_CONSTANT_BYTES: UInt32 = 128_u32
pub const MAX_PUSH_CONSTANT_DWORDS: UInt32 = 32_u32
pub const MAX_ROOT_PARAMS: Int64 = 16
pub const MAX_INLINE_PUSH_BINDINGS: UInt32 = 16_u32
pub const MAX_DESC_ENTRIES_PER_HEAP: Int64 = 64

# Root parameter kinds
pub const ROOT_PARAM_TABLE: UInt32 = 1_u32           # 1 DWORD cost
pub const ROOT_PARAM_32BIT_CONSTANTS: UInt32 = 2_u32 # num_32bit_values DWORD cost
pub const ROOT_PARAM_CBV: UInt32 = 3_u32             # 2 DWORD cost -> Set 2 push_descriptor
pub const ROOT_PARAM_SRV: UInt32 = 4_u32             # 2 DWORD cost -> Set 2 push_descriptor
pub const ROOT_PARAM_UAV: UInt32 = 5_u32             # 2 DWORD cost -> Set 2 push_descriptor

# Descriptor entry kinds
pub const DESC_KIND_EMPTY: UInt8 = 0_u8
pub const DESC_KIND_CBV: UInt8 = 1_u8
pub const DESC_KIND_SRV: UInt8 = 2_u8
pub const DESC_KIND_UAV: UInt8 = 3_u8
pub const DESC_KIND_SAMPLER: UInt8 = 4_u8
pub const DESC_KIND_RTV: UInt8 = 5_u8
pub const DESC_KIND_DSV: UInt8 = 6_u8

# ============================================================================
# 2. Formally Verified Root Signature, 4-Set Legality & CopyDescriptors Proofs
# ============================================================================

# Proves exact D3D12 root parameter DWORD cost: Table=1, Inline View=2, Constants=num_values.
pub verified total def root_param_dword_cost(param_type: UInt32, num_32bit_values: UInt32) -> cost: UInt32
  requires num_32bit_values <= 64_u32
  ensures  (param_type == ROOT_PARAM_TABLE ==> cost == 1_u32)
  ensures  (param_type == ROOT_PARAM_32BIT_CONSTANTS ==> cost == num_32bit_values)
  ensures  ((param_type == ROOT_PARAM_CBV || param_type == ROOT_PARAM_SRV || param_type == ROOT_PARAM_UAV) ==> cost == 2_u32)
  ensures  cost <= 64_u32

  case param_type
  when ROOT_PARAM_TABLE           then 1_u32
  when ROOT_PARAM_32BIT_CONSTANTS then num_32bit_values
  when ROOT_PARAM_CBV, ROOT_PARAM_SRV, ROOT_PARAM_UAV then 2_u32
  when _                          then 0_u32
  end
end

# Proves D3D12 64-DWORD root signature budget and exact push-constant (<=128B) vs Push-UBO spill bytes!
pub verified total def root_sig_push_spill_bytes(total_dwords: UInt32) -> spill_bytes: UInt32
  requires total_dwords <= MAX_ROOT_SIGNATURE_DWORDS
  ensures  (total_dwords <= MAX_PUSH_CONSTANT_DWORDS ==> spill_bytes == 0_u32)
  ensures  (total_dwords > MAX_PUSH_CONSTANT_DWORDS ==> spill_bytes == (total_dwords - MAX_PUSH_CONSTANT_DWORDS) * 4_u32)
  ensures  spill_bytes <= 128_u32
  ensures  (spill_bytes % 4_u32) == 0_u32

  if total_dwords <= MAX_PUSH_CONSTANT_DWORDS
    0_u32
  else
    (total_dwords - MAX_PUSH_CONSTANT_DWORDS) * 4_u32
  end
end

# Proves inline push-constant bytes never exceed Vulkan's 128-byte minimum guaranteed ceiling.
pub verified total def root_sig_inline_push_bytes(total_dwords: UInt32) -> inline_bytes: UInt32
  requires total_dwords <= MAX_ROOT_SIGNATURE_DWORDS
  ensures  inline_bytes <= MAX_PUSH_CONSTANT_BYTES
  ensures  (inline_bytes % 4_u32) == 0_u32
  ensures  inline_bytes + root_sig_push_spill_bytes(total_dwords) == total_dwords * 4_u32

  if total_dwords <= MAX_PUSH_CONSTANT_DWORDS
    total_dwords * 4_u32
  else
    MAX_PUSH_CONSTANT_BYTES
  end
end

# Proves Vulkan-legal <= 4 descriptor sets, max 1 push_descriptor set (VUID-00293), and sampler <= 2048.
pub verified total def vulkan_descriptor_layout_legal?(
  set_count: UInt32,
  push_desc_set_count: UInt32,
  sampler_heap_count: UInt32
) -> res: Bool
  ensures res ==> set_count <= VK_MAX_DESCRIPTOR_SETS
  ensures res ==> push_desc_set_count <= VK_MAX_PUSH_DESCRIPTOR_SETS
  ensures res ==> sampler_heap_count <= MAX_SAMPLER_HEAP_DESCRIPTORS

  set_count <= VK_MAX_DESCRIPTOR_SETS &&
  push_desc_set_count <= VK_MAX_PUSH_DESCRIPTOR_SETS &&
  sampler_heap_count <= MAX_SAMPLER_HEAP_DESCRIPTORS
end

# Proves CPU-only descriptor heaps NEVER require host Vulkan RPCs (0 RPCs in guest RAM).
pub verified total def heap_requires_host_rpc?(heap_type: UInt32, shader_visible: Bool) -> res: Bool
  ensures (!shader_visible ==> !res)
  ensures ((heap_type == HEAP_TYPE_RTV || heap_type == HEAP_TYPE_DSV) ==> !res)

  shader_visible && (heap_type == HEAP_TYPE_CBV_SRV_UAV || heap_type == HEAP_TYPE_SAMPLER)
end

# Proves CopyDescriptors / CopyDescriptorsSimple source & destination bounds and matching heap type!
pub verified total def copy_descriptors_bounds_ok?(
  dst_type: UInt32,
  src_type: UInt32,
  dst_cap: UInt32,
  dst_start: UInt32,
  src_cap: UInt32,
  src_start: UInt32,
  count: UInt32
) -> res: Bool
  ensures res ==> (dst_type == src_type && dst_type <= HEAP_TYPE_DSV)
  ensures res ==> (dst_start <= dst_cap && count <= dst_cap - dst_start)
  ensures res ==> (src_start <= src_cap && count <= src_cap - src_start)

  return false if dst_type != src_type || dst_type > HEAP_TYPE_DSV
  return false if dst_start > dst_cap || src_start > src_cap
  count <= dst_cap - dst_start && count <= src_cap - src_start
end

# Validates shader-visible heap descriptor capacity against D3D12 Tier 2 & Vulkan limits.
pub verified total def descriptor_heap_capacity_valid?(
  heap_type: UInt32,
  num_descriptors: UInt32,
  shader_visible: Bool
) -> res: Bool
  ensures res ==> num_descriptors >= 1_u32
  ensures (res && heap_type == HEAP_TYPE_SAMPLER && shader_visible ==> num_descriptors <= MAX_SAMPLER_HEAP_DESCRIPTORS)
  ensures (res && (heap_type == HEAP_TYPE_RTV || heap_type == HEAP_TYPE_DSV) ==> !shader_visible)

  return false if num_descriptors == 0_u32 || heap_type > HEAP_TYPE_DSV
  if heap_type == HEAP_TYPE_RTV || heap_type == HEAP_TYPE_DSV
    return !shader_visible && num_descriptors <= MAX_CBV_SRV_UAV_HEAP_DESCRIPTORS
  end
  if heap_type == HEAP_TYPE_SAMPLER
    return num_descriptors <= MAX_SAMPLER_HEAP_DESCRIPTORS
  end
  num_descriptors <= MAX_CBV_SRV_UAV_HEAP_DESCRIPTORS
end

# ============================================================================
# 3. Descriptor Heap & Root Signature Runtime State (`no_alloc`)
# ============================================================================

pub struct DescriptorEntry
  kind: UInt8
  resource_id: UInt32
  vk_handle: UInt64
  offset_bytes: UInt64
  range_bytes: UInt64
  dxgi_format: UInt32
end

pub def empty_descriptor_entry -> DescriptorEntry
  DescriptorEntry.new(
    kind: DESC_KIND_EMPTY,
    resource_id: 0_u32,
    vk_handle: 0_u64,
    offset_bytes: 0_u64,
    range_bytes: 0_u64,
    dxgi_format: 0_u32
  )
end

pub struct DescriptorHeapState
  heap_id: UInt32
  heap_type: UInt32
  shader_visible: Bool
  capacity: UInt32
  target_vk_set: UInt32
  vk_binding_flags: UInt32
  host_rpc_count: UInt32
  entries: FixedArray[DescriptorEntry, 64]
end

pub def descriptor_heap_create(
  heap_id: UInt32,
  heap_type: UInt32,
  num_descriptors: UInt32,
  shader_visible: Bool
) -> DescriptorHeapState
  needs_rpc = heap_requires_host_rpc?(heap_type, shader_visible)
  vk_set = if !needs_rpc
    0xFFFFFFFF_u32
  elsif heap_type == HEAP_TYPE_CBV_SRV_UAV
    SET_BINDLESS_CBV_SRV_UAV
  else
    SET_SAMPLER_HEAP
  end
  bind_flags = if needs_rpc && heap_type == HEAP_TYPE_CBV_SRV_UAV then SET0_BINDLESS_FLAGS else 0_u32 end
  rpc_cnt = if needs_rpc then 1_u32 else 0_u32 end
  DescriptorHeapState.new(
    heap_id: heap_id,
    heap_type: heap_type,
    shader_visible: shader_visible,
    capacity: num_descriptors,
    target_vk_set: vk_set,
    vk_binding_flags: bind_flags,
    host_rpc_count: rpc_cnt,
    entries: FixedArray.filled(empty_descriptor_entry)
  )
end

pub def write_descriptor!(
  mut heap: DescriptorHeapState,
  slot: UInt32,
  entry: DescriptorEntry
) -> Bool
  return false if slot >= heap.capacity || slot.to_i64 >= MAX_DESC_ENTRIES_PER_HEAP
  heap.entries[slot.to_i64] = entry
  true
end

pub def copy_descriptors_simple!(
  mut dst: DescriptorHeapState,
  dst_start: UInt32,
  src: DescriptorHeapState,
  src_start: UInt32,
  count: UInt32
) -> Bool
  return false if !copy_descriptors_bounds_ok?(dst.heap_type, src.heap_type, dst.capacity, dst_start, src.capacity, src_start, count)
  return false if (dst_start + count).to_i64 > MAX_DESC_ENTRIES_PER_HEAP
  return false if (src_start + count).to_i64 > MAX_DESC_ENTRIES_PER_HEAP
  i: UInt32 = 0_u32
  while i < count
    dst.entries[(dst_start + i).to_i64] = src.entries[(src_start + i).to_i64]
    i += 1_u32
  end
  true
end

pub struct RootParamDesc
  param_type: UInt32
  shader_visibility: UInt32
  num_32bit_values: UInt32
  push_const_offset_bytes: UInt32
  push_desc_binding: UInt32
end

pub def empty_root_param -> RootParamDesc
  RootParamDesc.new(
    param_type: 0_u32,
    shader_visibility: 0_u32,
    num_32bit_values: 0_u32,
    push_const_offset_bytes: 0_u32,
    push_desc_binding: 0_u32
  )
end

pub struct RootSignatureLayout
  valid: Bool
  param_count: UInt32
  total_dwords: UInt32
  inline_push_bytes: UInt32
  spill_ubo_bytes: UInt32
  set_count: UInt32
  push_desc_set_count: UInt32
  inline_view_count: UInt32
  static_sampler_count: UInt32
  params: FixedArray[RootParamDesc, 16]
end

pub def root_signature_new -> RootSignatureLayout
  RootSignatureLayout.new(
    valid: true,
    param_count: 0_u32,
    total_dwords: 0_u32,
    inline_push_bytes: 0_u32,
    spill_ubo_bytes: 0_u32,
    set_count: VK_MAX_DESCRIPTOR_SETS,
    push_desc_set_count: VK_MAX_PUSH_DESCRIPTOR_SETS,
    inline_view_count: 0_u32,
    static_sampler_count: 0_u32,
    params: FixedArray.filled(empty_root_param)
  )
end

# Adds a root parameter while enforcing the 64-DWORD D3D12 budget and Set 2 push_descriptor limit.
pub def root_signature_add_param!(
  mut rs: RootSignatureLayout,
  param_type: UInt32,
  shader_visibility: UInt32,
  num_32bit_values: UInt32
) -> Bool
  return false if !rs.valid || rs.param_count.to_i64 >= MAX_ROOT_PARAMS
  return false if param_type < ROOT_PARAM_TABLE || param_type > ROOT_PARAM_UAV
  return false if num_32bit_values > MAX_ROOT_SIGNATURE_DWORDS
  if param_type == ROOT_PARAM_32BIT_CONSTANTS && num_32bit_values == 0_u32
    return false
  end
  cost = root_param_dword_cost(param_type, num_32bit_values)
  return false if cost == 0_u32 || rs.total_dwords + cost > MAX_ROOT_SIGNATURE_DWORDS

  is_inline_view = param_type == ROOT_PARAM_CBV || param_type == ROOT_PARAM_SRV || param_type == ROOT_PARAM_UAV
  if is_inline_view && rs.inline_view_count >= MAX_INLINE_PUSH_BINDINGS
    return false
  end

  idx = rs.param_count.to_i64
  pc_off = rs.total_dwords * 4_u32
  binding = if is_inline_view then rs.inline_view_count else 0_u32 end
  rs.params[idx] = RootParamDesc.new(
    param_type: param_type,
    shader_visibility: shader_visibility,
    num_32bit_values: num_32bit_values,
    push_const_offset_bytes: pc_off,
    push_desc_binding: binding
  )
  rs.param_count += 1_u32
  rs.total_dwords += cost
  if is_inline_view
    rs.inline_view_count += 1_u32
  end
  rs.inline_push_bytes = root_sig_inline_push_bytes(rs.total_dwords)
  rs.spill_ubo_bytes = root_sig_push_spill_bytes(rs.total_dwords)
  true
end

# Resolves an inline Root CBV/SRV/UAV GPUVA into a Set 2 VK_KHR_push_descriptor binding (ZERO BDA!).
pub struct InlineRootPushUpdate
  valid: Bool
  set_index: UInt32
  binding_index: UInt32
  vk_buffer: UInt64
  offset: UInt64
  range: UInt64
end

pub def resolve_inline_root_view(
  rs: RootSignatureLayout,
  tree: gva.GpuVaIntervalTree,
  root_param_idx: UInt32,
  gpu_va: UInt64
) -> InlineRootPushUpdate
  empty_upd = InlineRootPushUpdate.new(
    valid: false,
    set_index: SET_INLINE_ROOT_PUSH_DESC,
    binding_index: 0_u32,
    vk_buffer: 0_u64,
    offset: 0_u64,
    range: 0_u64
  )
  return empty_upd if !rs.valid || root_param_idx >= rs.param_count
  p = rs.params[root_param_idx.to_i64]
  is_inline = p.param_type == ROOT_PARAM_CBV || p.param_type == ROOT_PARAM_SRV || p.param_type == ROOT_PARAM_UAV
  return empty_upd if !is_inline
  res = gva.gpuva_resolve(tree, gpu_va, 1_u64)
  return empty_upd if !res.found
  InlineRootPushUpdate.new(
    valid: true,
    set_index: SET_INLINE_ROOT_PUSH_DESC,
    binding_index: p.push_desc_binding,
    vk_buffer: res.vk_buffer,
    offset: res.offset,
    range: res.remaining_range
  )
end
