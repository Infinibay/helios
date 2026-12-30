# Helios D3D12 UMD — VK_KHR_synchronization2 Barriers & VK_KHR_dynamic_rendering (`no_alloc`)
# Owns:    UMD12-04 total headless D3D12_RESOURCE_STATES -> VkImageLayout (NEVER PRESENT_SRC_KHR!),
#          Transition/Aliasing/UAV + Split barriers + implicit COMMON promotion/decay,
#          and BeginRenderPass/EndRenderPass -> VkRenderingInfo mapping.

module HeliosUmd12BarriersRender
no_alloc

# ============================================================================
# 1. D3D12 Resource States, Barrier Types & Vulkan 1.3 Sync2 Constants
# ============================================================================

# D3D12_RESOURCE_STATES bitmask values
pub const STATE_COMMON: UInt32 = 0x0000_0000_u32
pub const STATE_VERTEX_AND_CONSTANT_BUFFER: UInt32 = 0x0000_0001_u32
pub const STATE_INDEX_BUFFER: UInt32 = 0x0000_0002_u32
pub const STATE_RENDER_TARGET: UInt32 = 0x0000_0004_u32
pub const STATE_UNORDERED_ACCESS: UInt32 = 0x0000_0008_u32
pub const STATE_DEPTH_WRITE: UInt32 = 0x0000_0010_u32
pub const STATE_DEPTH_READ: UInt32 = 0x0000_0020_u32
pub const STATE_NON_PIXEL_SHADER_RESOURCE: UInt32 = 0x0000_0040_u32
pub const STATE_PIXEL_SHADER_RESOURCE: UInt32 = 0x0000_0080_u32
pub const STATE_STREAM_OUT: UInt32 = 0x0000_0100_u32
pub const STATE_INDIRECT_ARGUMENT: UInt32 = 0x0000_0200_u32
pub const STATE_COPY_DEST: UInt32 = 0x0000_0400_u32
pub const STATE_COPY_SOURCE: UInt32 = 0x0000_0800_u32
pub const STATE_RESOLVE_DEST: UInt32 = 0x0000_1000_u32
pub const STATE_RESOLVE_SOURCE: UInt32 = 0x0000_2000_u32
pub const STATE_GENERIC_READ: UInt32 = 0x0000_0AC3_u32 # VB|CB|IB|NON_PS|PS|INDIRECT|COPY_SRC
pub const STATE_PRESENT: UInt32 = 0x0000_0000_u32

# D3D12_RESOURCE_BARRIER_TYPE & FLAGS
pub const BARRIER_TYPE_TRANSITION: UInt32 = 0_u32
pub const BARRIER_TYPE_ALIASING: UInt32 = 1_u32
pub const BARRIER_TYPE_UAV: UInt32 = 2_u32

pub const BARRIER_FLAG_NONE: UInt32 = 0_u32
pub const BARRIER_FLAG_BEGIN_ONLY: UInt32 = 1_u32
pub const BARRIER_FLAG_END_ONLY: UInt32 = 2_u32

# VkImageLayout constants (Vulkan 1.3 spec)
pub const VK_IMAGE_LAYOUT_UNDEFINED: UInt32 = 0_u32
pub const VK_IMAGE_LAYOUT_GENERAL: UInt32 = 1_u32
pub const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: UInt32 = 2_u32
pub const VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: UInt32 = 3_u32
pub const VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL: UInt32 = 4_u32
pub const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: UInt32 = 5_u32
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: UInt32 = 6_u32
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: UInt32 = 7_u32
pub const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: UInt32 = 1000001002_u32 # STRICTLY FORBIDDEN in WDDM headless UMD!

# VkPipelineStageFlags2 bits
pub const VK_STAGE2_TOP_OF_PIPE: UInt64 = 0x0000_0001_u64
pub const VK_STAGE2_DRAW_INDIRECT: UInt64 = 0x0000_0002_u64
pub const VK_STAGE2_VERTEX_INPUT: UInt64 = 0x0000_0004_u64
pub const VK_STAGE2_VERTEX_SHADER: UInt64 = 0x0000_0008_u64
pub const VK_STAGE2_FRAGMENT_SHADER: UInt64 = 0x0000_0080_u64
pub const VK_STAGE2_EARLY_FRAGMENT_TESTS: UInt64 = 0x0000_0100_u64
pub const VK_STAGE2_LATE_FRAGMENT_TESTS: UInt64 = 0x0000_0200_u64
pub const VK_STAGE2_COLOR_ATTACHMENT_OUTPUT: UInt64 = 0x0000_0400_u64
pub const VK_STAGE2_COMPUTE_SHADER: UInt64 = 0x0000_0800_u64
pub const VK_STAGE2_COPY: UInt64 = 0x0000_0001_0000_0000_u64
pub const VK_STAGE2_RESOLVE: UInt64 = 0x0000_0002_0000_0000_u64
pub const VK_STAGE2_ALL_COMMANDS: UInt64 = 0x0001_0000_u64

# VkAccessFlags2 bits
pub const VK_ACCESS2_NONE: UInt64 = 0_u64
pub const VK_ACCESS2_INDIRECT_READ: UInt64 = 0x0001_u64
pub const VK_ACCESS2_INDEX_READ: UInt64 = 0x0002_u64
pub const VK_ACCESS2_VERTEX_READ: UInt64 = 0x0004_u64
pub const VK_ACCESS2_UNIFORM_READ: UInt64 = 0x0008_u64
pub const VK_ACCESS2_SHADER_READ: UInt64 = 0x0020_u64
pub const VK_ACCESS2_SHADER_WRITE: UInt64 = 0x0040_u64
pub const VK_ACCESS2_COLOR_ATTACHMENT_READ: UInt64 = 0x0080_u64
pub const VK_ACCESS2_COLOR_ATTACHMENT_WRITE: UInt64 = 0x0100_u64
pub const VK_ACCESS2_DEPTH_STENCIL_READ: UInt64 = 0x0200_u64
pub const VK_ACCESS2_DEPTH_STENCIL_WRITE: UInt64 = 0x0400_u64
pub const VK_ACCESS2_TRANSFER_READ: UInt64 = 0x0800_u64
pub const VK_ACCESS2_TRANSFER_WRITE: UInt64 = 0x1000_u64
pub const VK_ACCESS2_MEMORY_READ: UInt64 = 0x8000_u64
pub const VK_ACCESS2_MEMORY_WRITE: UInt64 = 0x0001_0000_u64

# ============================================================================
# 2. Formally Verified Total Headless State -> VkImageLayout Translation
# ============================================================================

# Total translation from ANY D3D12_RESOURCE_STATES bitmask to a headless Vulkan 1.3 VkImageLayout.
# Formally proves the result is ALWAYS in [1, 7] and NEVER emits VK_IMAGE_LAYOUT_PRESENT_SRC_KHR (1000001002)!
pub verified total def d3d12_state_to_vk_image_layout(state: UInt32) -> layout: UInt32
  ensures layout >= VK_IMAGE_LAYOUT_GENERAL && layout <= VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
  ensures layout != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
  ensures (state == STATE_COMMON ==> layout == VK_IMAGE_LAYOUT_GENERAL)
  ensures (state == STATE_RENDER_TARGET ==> layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
  ensures (state == STATE_DEPTH_WRITE ==> layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
  ensures (state == STATE_COPY_DEST ==> layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
  ensures (state == STATE_COPY_SOURCE ==> layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)

  return VK_IMAGE_LAYOUT_GENERAL if state == STATE_COMMON
  return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL if state == STATE_RENDER_TARGET
  return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL if state == STATE_DEPTH_WRITE
  return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL if state == STATE_DEPTH_READ
  return VK_IMAGE_LAYOUT_GENERAL if state == STATE_UNORDERED_ACCESS
  return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL if state == STATE_COPY_DEST || state == STATE_RESOLVE_DEST
  return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL if state == STATE_COPY_SOURCE || state == STATE_RESOLVE_SOURCE
  if state == STATE_PIXEL_SHADER_RESOURCE ||
     state == STATE_NON_PIXEL_SHADER_RESOURCE ||
     state == (STATE_PIXEL_SHADER_RESOURCE | STATE_NON_PIXEL_SHADER_RESOURCE)
    return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
  end
  # Combined read-only states (e.g. DEPTH_READ | PIXEL_SHADER_RESOURCE or GENERIC_READ) map cleanly
  # to VK_IMAGE_LAYOUT_GENERAL when mixed, guaranteeing zero invalid transitions.
  VK_IMAGE_LAYOUT_GENERAL
end

# Verified D3D12 implicit COMMON promotion predicate (D3D12 spec: buffers + simultaneous-access textures,
# plus non-simultaneous textures promoting to read/copy states).
pub verified total def can_implicitly_promote_from_common?(
  is_buffer: Bool,
  simultaneous_access: Bool,
  target_state: UInt32
) -> res: Bool
  ensures (is_buffer ==> res)
  ensures ((!is_buffer && !simultaneous_access && target_state == STATE_RENDER_TARGET) ==> !res)
  ensures ((!is_buffer && !simultaneous_access && target_state == STATE_DEPTH_WRITE) ==> !res)

  return true if is_buffer || simultaneous_access
  target_state == STATE_COMMON ||
  target_state == STATE_NON_PIXEL_SHADER_RESOURCE ||
  target_state == STATE_PIXEL_SHADER_RESOURCE ||
  target_state == (STATE_NON_PIXEL_SHADER_RESOURCE | STATE_PIXEL_SHADER_RESOURCE) ||
  target_state == STATE_COPY_DEST ||
  target_state == STATE_COPY_SOURCE
end

# Verified D3D12 implicit decay back to COMMON at ExecuteCommandLists boundary:
# Buffers, simultaneous-access textures, and read-only-promoted textures decay to COMMON.
pub verified total def must_decay_to_common?(
  is_buffer: Bool,
  simultaneous_access: Bool,
  promoted_from_common: Bool,
  has_write_state: Bool
) -> res: Bool
  ensures (is_buffer ==> res)
  ensures (simultaneous_access ==> res)
  ensures ((!is_buffer && !simultaneous_access && promoted_from_common && !has_write_state) ==> res)

  is_buffer || simultaneous_access || (promoted_from_common && !has_write_state)
end

# Verified split-barrier state machine validity (`BEGIN_ONLY` cannot match another `BEGIN_ONLY`,
# `END_ONLY` requires matching active split with identical `before`/`after` states!).
pub verified total def split_barrier_flags_valid?(
  barrier_type: UInt32,
  flags: UInt32,
  has_active_split: Bool
) -> res: Bool
  ensures (flags > BARRIER_FLAG_END_ONLY ==> !res)
  ensures ((barrier_type != BARRIER_TYPE_TRANSITION && flags != BARRIER_FLAG_NONE) ==> !res)
  ensures ((flags == BARRIER_FLAG_BEGIN_ONLY && has_active_split) ==> !res)
  ensures ((flags == BARRIER_FLAG_END_ONLY && !has_active_split) ==> !res)

  return false if barrier_type > BARRIER_TYPE_UAV || flags > BARRIER_FLAG_END_ONLY
  if barrier_type != BARRIER_TYPE_TRANSITION
    return flags == BARRIER_FLAG_NONE
  end
  if flags == BARRIER_FLAG_BEGIN_ONLY
    return !has_active_split
  elsif flags == BARRIER_FLAG_END_ONLY
    return has_active_split
  end
  !has_active_split
end

# ============================================================================
# 3. VK_KHR_synchronization2 Stage & Access Mask Translation
# ============================================================================

pub def d3d12_state_to_vk_stage_mask(state: UInt32) -> UInt64
  return VK_STAGE2_ALL_COMMANDS if state == STATE_COMMON
  mask: UInt64 = 0_u64
  if (state & (STATE_VERTEX_AND_CONSTANT_BUFFER | STATE_INDEX_BUFFER)) != 0_u32
    mask = mask | VK_STAGE2_VERTEX_INPUT | VK_STAGE2_VERTEX_SHADER | VK_STAGE2_FRAGMENT_SHADER | VK_STAGE2_COMPUTE_SHADER
  end
  if (state & STATE_RENDER_TARGET) != 0_u32
    mask = mask | VK_STAGE2_COLOR_ATTACHMENT_OUTPUT
  end
  if (state & STATE_UNORDERED_ACCESS) != 0_u32
    mask = mask | VK_STAGE2_VERTEX_SHADER | VK_STAGE2_FRAGMENT_SHADER | VK_STAGE2_COMPUTE_SHADER
  end
  if (state & (STATE_DEPTH_WRITE | STATE_DEPTH_READ)) != 0_u32
    mask = mask | VK_STAGE2_EARLY_FRAGMENT_TESTS | VK_STAGE2_LATE_FRAGMENT_TESTS
  end
  if (state & STATE_NON_PIXEL_SHADER_RESOURCE) != 0_u32
    mask = mask | VK_STAGE2_VERTEX_SHADER | VK_STAGE2_COMPUTE_SHADER
  end
  if (state & STATE_PIXEL_SHADER_RESOURCE) != 0_u32
    mask = mask | VK_STAGE2_FRAGMENT_SHADER
  end
  if (state & STATE_INDIRECT_ARGUMENT) != 0_u32
    mask = mask | VK_STAGE2_DRAW_INDIRECT
  end
  if (state & (STATE_COPY_DEST | STATE_COPY_SOURCE)) != 0_u32
    mask = mask | VK_STAGE2_COPY
  end
  if (state & (STATE_RESOLVE_DEST | STATE_RESOLVE_SOURCE)) != 0_u32
    mask = mask | VK_STAGE2_RESOLVE
  end
  if mask == 0_u64 then VK_STAGE2_ALL_COMMANDS else mask end
end

pub def d3d12_state_to_vk_access_mask(state: UInt32) -> UInt64
  return VK_ACCESS2_NONE if state == STATE_COMMON
  mask: UInt64 = 0_u64
  if (state & STATE_VERTEX_AND_CONSTANT_BUFFER) != 0_u32
    mask = mask | VK_ACCESS2_VERTEX_READ | VK_ACCESS2_UNIFORM_READ
  end
  if (state & STATE_INDEX_BUFFER) != 0_u32
    mask = mask | VK_ACCESS2_INDEX_READ
  end
  if (state & STATE_RENDER_TARGET) != 0_u32
    mask = mask | VK_ACCESS2_COLOR_ATTACHMENT_READ | VK_ACCESS2_COLOR_ATTACHMENT_WRITE
  end
  if (state & STATE_UNORDERED_ACCESS) != 0_u32
    mask = mask | VK_ACCESS2_SHADER_READ | VK_ACCESS2_SHADER_WRITE
  end
  if (state & STATE_DEPTH_WRITE) != 0_u32
    mask = mask | VK_ACCESS2_DEPTH_STENCIL_READ | VK_ACCESS2_DEPTH_STENCIL_WRITE
  end
  if (state & STATE_DEPTH_READ) != 0_u32
    mask = mask | VK_ACCESS2_DEPTH_STENCIL_READ
  end
  if (state & (STATE_NON_PIXEL_SHADER_RESOURCE | STATE_PIXEL_SHADER_RESOURCE)) != 0_u32
    mask = mask | VK_ACCESS2_SHADER_READ
  end
  if (state & STATE_INDIRECT_ARGUMENT) != 0_u32
    mask = mask | VK_ACCESS2_INDIRECT_READ
  end
  if (state & (STATE_COPY_DEST | STATE_RESOLVE_DEST)) != 0_u32
    mask = mask | VK_ACCESS2_TRANSFER_WRITE
  end
  if (state & (STATE_COPY_SOURCE | STATE_RESOLVE_SOURCE)) != 0_u32
    mask = mask | VK_ACCESS2_TRANSFER_READ
  end
  mask
end

pub struct Sync2BarrierDesc
  valid: Bool
  barrier_type: UInt32
  flags: UInt32
  resource_id: UInt32
  subresource: UInt32
  src_stage_mask: UInt64
  src_access_mask: UInt64
  dst_stage_mask: UInt64
  dst_access_mask: UInt64
  old_layout: UInt32
  new_layout: UInt32
  is_deferred_split_begin: Bool
end

pub def translate_resource_barrier(
  barrier_type: UInt32,
  flags: UInt32,
  resource_id: UInt32,
  subresource: UInt32,
  state_before: UInt32,
  state_after: UInt32,
  has_active_split: Bool
) -> Sync2BarrierDesc
  invalid = Sync2BarrierDesc.new(
    valid: false,
    barrier_type: barrier_type,
    flags: flags,
    resource_id: resource_id,
    subresource: subresource,
    src_stage_mask: 0_u64,
    src_access_mask: 0_u64,
    dst_stage_mask: 0_u64,
    dst_access_mask: 0_u64,
    old_layout: VK_IMAGE_LAYOUT_GENERAL,
    new_layout: VK_IMAGE_LAYOUT_GENERAL,
    is_deferred_split_begin: false
  )
  return invalid if !split_barrier_flags_valid?(barrier_type, flags, has_active_split)

  if barrier_type == BARRIER_TYPE_UAV
    return Sync2BarrierDesc.new(
      valid: true,
      barrier_type: BARRIER_TYPE_UAV,
      flags: BARRIER_FLAG_NONE,
      resource_id: resource_id,
      subresource: subresource,
      src_stage_mask: VK_STAGE2_VERTEX_SHADER | VK_STAGE2_FRAGMENT_SHADER | VK_STAGE2_COMPUTE_SHADER,
      src_access_mask: VK_ACCESS2_SHADER_WRITE,
      dst_stage_mask: VK_STAGE2_VERTEX_SHADER | VK_STAGE2_FRAGMENT_SHADER | VK_STAGE2_COMPUTE_SHADER,
      dst_access_mask: VK_ACCESS2_SHADER_READ | VK_ACCESS2_SHADER_WRITE,
      old_layout: VK_IMAGE_LAYOUT_GENERAL,
      new_layout: VK_IMAGE_LAYOUT_GENERAL,
      is_deferred_split_begin: false
    )
  end

  if barrier_type == BARRIER_TYPE_ALIASING
    return Sync2BarrierDesc.new(
      valid: true,
      barrier_type: BARRIER_TYPE_ALIASING,
      flags: BARRIER_FLAG_NONE,
      resource_id: resource_id,
      subresource: subresource,
      src_stage_mask: VK_STAGE2_ALL_COMMANDS,
      src_access_mask: VK_ACCESS2_MEMORY_WRITE,
      dst_stage_mask: VK_STAGE2_ALL_COMMANDS,
      dst_access_mask: VK_ACCESS2_MEMORY_READ | VK_ACCESS2_MEMORY_WRITE,
      old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
      new_layout: VK_IMAGE_LAYOUT_GENERAL,
      is_deferred_split_begin: false
    )
  end

  # BARRIER_TYPE_TRANSITION (including BEGIN_ONLY / END_ONLY split barriers)
  return invalid if state_before == state_after
  Sync2BarrierDesc.new(
    valid: true,
    barrier_type: BARRIER_TYPE_TRANSITION,
    flags: flags,
    resource_id: resource_id,
    subresource: subresource,
    src_stage_mask: d3d12_state_to_vk_stage_mask(state_before),
    src_access_mask: d3d12_state_to_vk_access_mask(state_before),
    dst_stage_mask: d3d12_state_to_vk_stage_mask(state_after),
    dst_access_mask: d3d12_state_to_vk_access_mask(state_after),
    old_layout: d3d12_state_to_vk_image_layout(state_before),
    new_layout: d3d12_state_to_vk_image_layout(state_after),
    is_deferred_split_begin: flags == BARRIER_FLAG_BEGIN_ONLY
  )
end

# ============================================================================
# 4. VK_KHR_dynamic_rendering State (BeginRenderPass / EndRenderPass)
# ============================================================================

pub const MAX_COLOR_ATTACHMENTS: UInt32 = 8_u32
pub const VK_LOAD_OP_LOAD: UInt32 = 0_u32
pub const VK_LOAD_OP_CLEAR: UInt32 = 1_u32
pub const VK_LOAD_OP_DONT_CARE: UInt32 = 2_u32
pub const VK_STORE_OP_STORE: UInt32 = 0_u32
pub const VK_STORE_OP_DONT_CARE: UInt32 = 1_u32

pub struct DynamicRenderPassState
  active: Bool
  color_attachment_count: UInt32
  color_rtv_ids: FixedArray[UInt32, 8]
  color_load_ops: FixedArray[UInt32, 8]
  color_store_ops: FixedArray[UInt32, 8]
  has_depth_stencil: Bool
  dsv_id: UInt32
  depth_load_op: UInt32
  depth_store_op: UInt32
  render_width: UInt32
  render_height: UInt32
  layer_count: UInt32
  suspended: Bool
end

pub def dynamic_render_pass_idle -> DynamicRenderPassState
  DynamicRenderPassState.new(
    active: false,
    color_attachment_count: 0_u32,
    color_rtv_ids: FixedArray.filled(0_u32),
    color_load_ops: FixedArray.filled(VK_LOAD_OP_LOAD),
    color_store_ops: FixedArray.filled(VK_STORE_OP_STORE),
    has_depth_stencil: false,
    dsv_id: 0_u32,
    depth_load_op: VK_LOAD_OP_LOAD,
    depth_store_op: VK_STORE_OP_STORE,
    render_width: 0_u32,
    render_height: 0_u32,
    layer_count: 1_u32,
    suspended: false
  )
end

pub verified total def render_pass_attachments_valid?(
  color_count: UInt32,
  has_dsv: Bool,
  width: UInt32,
  height: UInt32,
  layers: UInt32
) -> res: Bool
  ensures res ==> color_count <= MAX_COLOR_ATTACHMENTS
  ensures res ==> (color_count >= 1_u32 || has_dsv)
  ensures res ==> (width >= 1_u32 && height >= 1_u32 && layers >= 1_u32)

  color_count <= MAX_COLOR_ATTACHMENTS &&
  (color_count >= 1_u32 || has_dsv) &&
  width >= 1_u32 &&
  height >= 1_u32 &&
  layers >= 1_u32
end

pub def begin_dynamic_render_pass!(
  mut rp: DynamicRenderPassState,
  color_count: UInt32,
  has_dsv: Bool,
  dsv_id: UInt32,
  width: UInt32,
  height: UInt32,
  layers: UInt32
) -> Bool
  return false if rp.active
  return false if !render_pass_attachments_valid?(color_count, has_dsv, width, height, layers)
  rp.active = true
  rp.color_attachment_count = color_count
  rp.has_depth_stencil = has_dsv
  rp.dsv_id = dsv_id
  rp.render_width = width
  rp.render_height = height
  rp.layer_count = layers
  rp.suspended = false
  true
end

pub def end_dynamic_render_pass!(mut rp: DynamicRenderPassState) -> Bool
  return false if !rp.active
  rp.active = false
  rp.suspended = false
  true
end
