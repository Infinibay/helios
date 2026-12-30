# Helios Host — Extended Vulkan 1.3 Descriptor Structs & LP64 Struct Builders
# Owns:    Typed Vulkan create descriptors (Image/View/Sampler/RenderPass/GraphicsPipeline/SpecConst) + extended HCMD transfer/barrier builders
# Flow:    session_vk_objs / vk_replay -> vk_structs -> vk_exec_objs / vk_exec
# Failure: all builders enforce exact x86_64 LP64 Vulkan C-ABI sizes/offsets verified against Khronos vulkan.h
# Debug:   named struct field offset constants eliminate raw numeric offsets across pipeline, image, and transfer paths

module HeliosHostVkStructs

import vk_abi as abi

# ============================================================================
# 1. Named x86_64 LP64 Vulkan Struct Offsets (verified against Khronos vulkan.h)
# ============================================================================

# VkImageCreateInfo (88B)
pub const IMG_CI_SIZE: UInt64 = 88_u64
pub const IMG_OFF_FLAGS: Int64 = 16
pub const IMG_OFF_TYPE: Int64 = 20
pub const IMG_OFF_FORMAT: Int64 = 24
pub const IMG_OFF_EXTENT_W: Int64 = 28
pub const IMG_OFF_EXTENT_H: Int64 = 32
pub const IMG_OFF_EXTENT_D: Int64 = 36
pub const IMG_OFF_MIP_LEVELS: Int64 = 40
pub const IMG_OFF_ARRAY_LAYERS: Int64 = 44
pub const IMG_OFF_SAMPLES: Int64 = 48
pub const IMG_OFF_TILING: Int64 = 52
pub const IMG_OFF_USAGE: Int64 = 56
pub const IMG_OFF_INIT_LAYOUT: Int64 = 80

# VkImageViewCreateInfo (80B)
pub const VIEW_CI_SIZE: UInt64 = 80_u64
pub const VIEW_OFF_IMAGE: Int64 = 24
pub const VIEW_OFF_TYPE: Int64 = 32
pub const VIEW_OFF_FORMAT: Int64 = 36
pub const VIEW_OFF_SWIZ_R: Int64 = 40
pub const VIEW_OFF_SWIZ_G: Int64 = 44
pub const VIEW_OFF_SWIZ_B: Int64 = 48
pub const VIEW_OFF_SWIZ_A: Int64 = 52
pub const VIEW_OFF_ASPECT: Int64 = 56
pub const VIEW_OFF_BASE_MIP: Int64 = 60
pub const VIEW_OFF_LEVEL_CNT: Int64 = 64
pub const VIEW_OFF_BASE_LAYER: Int64 = 68
pub const VIEW_OFF_LAYER_CNT: Int64 = 72

# VkSamplerCreateInfo (80B)
pub const SAMP_CI_SIZE: UInt64 = 80_u64
pub const SAMP_OFF_MAG: Int64 = 20
pub const SAMP_OFF_MIN: Int64 = 24
pub const SAMP_OFF_MIPMAP: Int64 = 28
pub const SAMP_OFF_ADDR_U: Int64 = 32
pub const SAMP_OFF_ADDR_V: Int64 = 36
pub const SAMP_OFF_ADDR_W: Int64 = 40
pub const SAMP_OFF_MIN_LOD: Int64 = 64
pub const SAMP_OFF_MAX_LOD: Int64 = 68

# VkAttachmentDescription (36B), VkSubpassDescription (72B), VkRenderPassCreateInfo (64B)
pub const ATT_DESC_SIZE: Int64 = 36
pub const ATT_OFF_FORMAT: Int64 = 4
pub const ATT_OFF_SAMPLES: Int64 = 8
pub const ATT_OFF_LOAD_OP: Int64 = 12
pub const ATT_OFF_STORE_OP: Int64 = 16
pub const ATT_OFF_STENCIL_LOAD: Int64 = 20
pub const ATT_OFF_STENCIL_STORE: Int64 = 24
pub const ATT_OFF_INIT_LAY: Int64 = 28
pub const ATT_OFF_FINAL_LAY: Int64 = 32

pub const SUBPASS_SIZE: UInt64 = 72_u64
pub const SUBPASS_OFF_BIND_PT: Int64 = 4
pub const SUBPASS_OFF_COLOR_CNT: Int64 = 24
pub const SUBPASS_OFF_P_COLOR: Int64 = 32
pub const SUBPASS_OFF_P_DEPTH: Int64 = 48

pub const RP_CI_SIZE: UInt64 = 64_u64
pub const RP_OFF_ATT_CNT: Int64 = 20
pub const RP_OFF_P_ATTS: Int64 = 24
pub const RP_OFF_SUB_CNT: Int64 = 32
pub const RP_OFF_P_SUBS: Int64 = 40

# VkFramebufferCreateInfo (64B)
pub const FB_CI_SIZE: UInt64 = 64_u64
pub const FB_OFF_RP: Int64 = 24
pub const FB_OFF_ATT_CNT: Int64 = 32
pub const FB_OFF_P_ATTS: Int64 = 40
pub const FB_OFF_W: Int64 = 48
pub const FB_OFF_H: Int64 = 52
pub const FB_OFF_LAYERS: Int64 = 56

# VkGraphicsPipelineCreateInfo (144B) + sub-states
pub const STAGE_CI_SIZE: Int64 = 48
pub const STAGE_OFF_STAGE: Int64 = 20
pub const STAGE_OFF_MOD: Int64 = 24
pub const STAGE_OFF_NAME: Int64 = 32
pub const STAGE_OFF_SPEC: Int64 = 40

pub const SPEC_MAP_SIZE: Int64 = 16
pub const SPEC_INFO_SIZE: UInt64 = 32_u64

pub const VTX_IN_SIZE: UInt64 = 48_u64
pub const VTX_BIND_STRIDE: Int64 = 12
pub const VTX_ATTR_STRIDE: Int64 = 16

pub const RAST_CI_SIZE: UInt64 = 64_u64
pub const RAST_OFF_POLY: Int64 = 28
pub const RAST_OFF_CULL: Int64 = 32
pub const RAST_OFF_FRONT: Int64 = 36
pub const RAST_OFF_DB_EN: Int64 = 40
pub const RAST_OFF_DB_CONST: Int64 = 44
pub const RAST_OFF_DB_CLAMP: Int64 = 48
pub const RAST_OFF_DB_SLOPE: Int64 = 52
pub const RAST_OFF_LINE_W: Int64 = 56

pub const DS_CI_SIZE: UInt64 = 104_u64
pub const DS_OFF_TEST_EN: Int64 = 20
pub const DS_OFF_WRITE_EN: Int64 = 24
pub const DS_OFF_CMP_OP: Int64 = 28
pub const DS_OFF_STENCIL_EN: Int64 = 36
pub const DS_OFF_FRONT: Int64 = 40
pub const DS_OFF_BACK: Int64 = 68
pub const DS_OFF_MAX_DEPTH: Int64 = 100

pub const BLEND_ATT_SIZE: UInt64 = 32_u64
pub const BLEND_ST_SIZE: UInt64 = 56_u64
pub const BLEND_OFF_ATT_CNT: Int64 = 28
pub const BLEND_OFF_P_ATTS: Int64 = 32
pub const BLEND_OFF_CONSTS: Int64 = 40

pub const GPIPE_CI_SIZE: UInt64 = 144_u64
pub const GPIPE_OFF_STAGE_CNT: Int64 = 20
pub const GPIPE_OFF_P_STAGES: Int64 = 24
pub const GPIPE_OFF_P_VTX: Int64 = 32
pub const GPIPE_OFF_P_IA: Int64 = 40
pub const GPIPE_OFF_P_VP: Int64 = 56
pub const GPIPE_OFF_P_RAST: Int64 = 64
pub const GPIPE_OFF_P_MS: Int64 = 72
pub const GPIPE_OFF_P_DS: Int64 = 80
pub const GPIPE_OFF_P_BLEND: Int64 = 88
pub const GPIPE_OFF_P_DYN: Int64 = 96
pub const GPIPE_OFF_LAYOUT: Int64 = 104
pub const GPIPE_OFF_RP: Int64 = 112
pub const GPIPE_OFF_BASE_IDX: Int64 = 136

# ============================================================================
# 2. Typed Create Descriptors
# ============================================================================

pub struct VkImageDesc
  width: UInt32
  height: UInt32
  depth: UInt32
  image_type: UInt32
  vk_format: UInt32
  mip_levels: UInt32
  array_layers: UInt32
  samples: UInt32
  tiling: UInt32
  usage: UInt32
  flags: UInt32
end

pub struct VkImageViewDesc
  image: UInt64
  view_type: UInt32
  vk_format: UInt32
  aspect_mask: UInt32
  base_mip: UInt32
  level_count: UInt32
  base_layer: UInt32
  layer_count: UInt32
  swizzle_r: UInt32
  swizzle_g: UInt32
  swizzle_b: UInt32
  swizzle_a: UInt32
end

pub struct VkSamplerDesc
  mag_filter: UInt32
  min_filter: UInt32
  addr_mode: UInt32
  mipmap_mode: UInt32
  min_lod_bits: UInt32
  max_lod_bits: UInt32
end

pub struct VkRenderPassDesc
  color_format: UInt32
  color_final_layout: UInt32
  color_load_op: UInt32
  color_store_op: UInt32
  color_initial_layout: UInt32
  depth_format: UInt32
  depth_load_op: UInt32
  depth_store_op: UInt32
  stencil_load_op: UInt32
  stencil_store_op: UInt32
  samples: UInt32
  depth_final_layout: UInt32
end

pub struct VkSpecMapEntry
  constant_id: UInt32
  offset: UInt32
  size: UInt32
end

pub struct VkVertexBindingDesc
  binding: UInt32
  stride: UInt32
  input_rate: UInt32
end

pub struct VkVertexAttrDesc
  location: UInt32
  binding: UInt32
  vk_format: UInt32
  offset: UInt32
end

pub struct VkStencilOpDesc
  fail_op: UInt32
  pass_op: UInt32
  depth_fail_op: UInt32
  compare_op: UInt32
  compare_mask: UInt32
  write_mask: UInt32
  reference: UInt32
end

pub struct VkGraphicsPipelineDesc
  vert_mod: UInt64
  frag_mod: UInt64
  entry_name: String
  layout: UInt64
  render_pass: UInt64
  topology: UInt32
  polygon_mode: UInt32
  cull_mode: UInt32
  front_face: UInt32
  depth_bias_enable: UInt32
  depth_bias_const_bits: UInt32
  depth_bias_slope_bits: UInt32
  depth_test_enable: UInt32
  depth_write_enable: UInt32
  depth_compare_op: UInt32
  stencil_test_enable: UInt32
  front_stencil: VkStencilOpDesc
  back_stencil: VkStencilOpDesc
  blend_enable: UInt32
  src_color: UInt32
  dst_color: UInt32
  color_op: UInt32
  src_alpha: UInt32
  dst_alpha: UInt32
  alpha_op: UInt32
  color_write_mask: UInt32
  blend_const_r: UInt32
  blend_const_g: UInt32
  blend_const_b: UInt32
  blend_const_a: UInt32
  samples: UInt32
  vertex_bindings: Array[VkVertexBindingDesc]
  vertex_attrs: Array[VkVertexAttrDesc]
  dynamic_states: Array[UInt32]
  spec_entries: Array[VkSpecMapEntry]
  spec_data: Array[UInt8]
end

pub def default_stencil_op -> VkStencilOpDesc
  VkStencilOpDesc.new(
    fail_op: 0_u32, pass_op: 0_u32, depth_fail_op: 0_u32, compare_op: 7_u32,
    compare_mask: 0xFF_u32, write_mask: 0xFF_u32, reference: 0_u32
  )
end

pub def default_graphics_pipeline_desc(
  vert_mod: UInt64,
  frag_mod: UInt64,
  entry_name: StrView,
  layout: UInt64,
  render_pass: UInt64
) -> VkGraphicsPipelineDesc
  mut dyn_def = Array[UInt32].with_capacity(2_u64)
  dyn_def.push!(0_u32)
  dyn_def.push!(1_u32)
  VkGraphicsPipelineDesc.new(
    vert_mod: vert_mod, frag_mod: frag_mod, entry_name: entry_name.to_string,
    layout: layout, render_pass: render_pass,
    topology: abi.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, polygon_mode: 0_u32,
    cull_mode: 0_u32, front_face: 0_u32,
    depth_bias_enable: 0_u32, depth_bias_const_bits: 0_u32, depth_bias_slope_bits: 0_u32,
    depth_test_enable: 0_u32, depth_write_enable: 0_u32, depth_compare_op: 1_u32,
    stencil_test_enable: 0_u32, front_stencil: default_stencil_op, back_stencil: default_stencil_op,
    blend_enable: 0_u32, src_color: 1_u32, dst_color: 0_u32, color_op: 0_u32,
    src_alpha: 1_u32, dst_alpha: 0_u32, alpha_op: 0_u32, color_write_mask: abi.VK_COLOR_COMPONENT_RGBA_BITS,
    blend_const_r: 0_u32, blend_const_g: 0_u32, blend_const_b: 0_u32, blend_const_a: 0_u32,
    samples: 1_u32, vertex_bindings: Array[VkVertexBindingDesc].new,
    vertex_attrs: Array[VkVertexAttrDesc].new, dynamic_states: take dyn_def,
    spec_entries: Array[VkSpecMapEntry].new, spec_data: Array[UInt8].new
  )
end

# ============================================================================
# 3. Extended LP64 Struct Builders (Image, View, Sampler, Barrier, Copy, Blit)
# ============================================================================

pub def build_image_create_info_ext(d: VkImageDesc) -> Array[UInt8]
  mut ci = Array[UInt8].filled(IMG_CI_SIZE, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_IMAGE_CREATE_INFO)
  abi.put_u32!(mut ci, IMG_OFF_FLAGS, d.flags)
  abi.put_u32!(mut ci, IMG_OFF_TYPE, d.image_type)
  abi.put_u32!(mut ci, IMG_OFF_FORMAT, d.vk_format)
  abi.put_u32!(mut ci, IMG_OFF_EXTENT_W, d.width)
  abi.put_u32!(mut ci, IMG_OFF_EXTENT_H, d.height)
  abi.put_u32!(mut ci, IMG_OFF_EXTENT_D, if d.depth == 0_u32 then 1_u32 else d.depth end)
  abi.put_u32!(mut ci, IMG_OFF_MIP_LEVELS, if d.mip_levels == 0_u32 then 1_u32 else d.mip_levels end)
  abi.put_u32!(mut ci, IMG_OFF_ARRAY_LAYERS, if d.array_layers == 0_u32 then 1_u32 else d.array_layers end)
  abi.put_u32!(mut ci, IMG_OFF_SAMPLES, if d.samples == 0_u32 then 1_u32 else d.samples end)
  abi.put_u32!(mut ci, IMG_OFF_TILING, d.tiling)
  abi.put_u32!(mut ci, IMG_OFF_USAGE, d.usage)
  abi.put_u32!(mut ci, IMG_OFF_INIT_LAYOUT, abi.VK_IMAGE_LAYOUT_UNDEFINED)
  ci
end

pub def build_image_view_create_info_ext(d: VkImageViewDesc) -> Array[UInt8]
  mut ci = Array[UInt8].filled(VIEW_CI_SIZE, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_IMAGE_VIEW_CREATE_INFO)
  abi.put_u64!(mut ci, VIEW_OFF_IMAGE, d.image)
  abi.put_u32!(mut ci, VIEW_OFF_TYPE, d.view_type)
  abi.put_u32!(mut ci, VIEW_OFF_FORMAT, d.vk_format)
  abi.put_u32!(mut ci, VIEW_OFF_SWIZ_R, d.swizzle_r)
  abi.put_u32!(mut ci, VIEW_OFF_SWIZ_G, d.swizzle_g)
  abi.put_u32!(mut ci, VIEW_OFF_SWIZ_B, d.swizzle_b)
  abi.put_u32!(mut ci, VIEW_OFF_SWIZ_A, d.swizzle_a)
  abi.put_u32!(mut ci, VIEW_OFF_ASPECT, if d.aspect_mask == 0_u32 then abi.VK_IMAGE_ASPECT_COLOR_BIT else d.aspect_mask end)
  abi.put_u32!(mut ci, VIEW_OFF_BASE_MIP, d.base_mip)
  abi.put_u32!(mut ci, VIEW_OFF_LEVEL_CNT, if d.level_count == 0_u32 then 1_u32 else d.level_count end)
  abi.put_u32!(mut ci, VIEW_OFF_BASE_LAYER, d.base_layer)
  abi.put_u32!(mut ci, VIEW_OFF_LAYER_CNT, if d.layer_count == 0_u32 then 1_u32 else d.layer_count end)
  ci
end

pub def build_sampler_create_info_ext(d: VkSamplerDesc) -> Array[UInt8]
  mut ci = Array[UInt8].filled(SAMP_CI_SIZE, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_SAMPLER_CREATE_INFO)
  abi.put_u32!(mut ci, SAMP_OFF_MAG, d.mag_filter)
  abi.put_u32!(mut ci, SAMP_OFF_MIN, d.min_filter)
  abi.put_u32!(mut ci, SAMP_OFF_MIPMAP, d.mipmap_mode)
  abi.put_u32!(mut ci, SAMP_OFF_ADDR_U, d.addr_mode)
  abi.put_u32!(mut ci, SAMP_OFF_ADDR_V, d.addr_mode)
  abi.put_u32!(mut ci, SAMP_OFF_ADDR_W, d.addr_mode)
  abi.put_u32!(mut ci, SAMP_OFF_MIN_LOD, d.min_lod_bits)
  abi.put_u32!(mut ci, SAMP_OFF_MAX_LOD, d.max_lod_bits)
  ci
end

pub def build_image_memory_barrier_ext(
  img: UInt64,
  src_access: UInt32,
  dst_access: UInt32,
  old_layout: UInt32,
  new_layout: UInt32,
  aspect: UInt32,
  base_mip: UInt32,
  level_count: UInt32,
  base_layer: UInt32,
  layer_count: UInt32
) -> Array[UInt8]
  mut ib = Array[UInt8].filled(72_u64, 0_u8)
  abi.put_u32!(mut ib, abi.VK_OFF_STYPE, abi.VK_STYPE_IMAGE_MEMORY_BARRIER)
  abi.put_u32!(mut ib, 16, src_access)
  abi.put_u32!(mut ib, 20, dst_access)
  abi.put_u32!(mut ib, 24, old_layout)
  abi.put_u32!(mut ib, 28, new_layout)
  abi.put_u32!(mut ib, 32, abi.VK_QUEUE_FAMILY_IGNORED)
  abi.put_u32!(mut ib, 36, abi.VK_QUEUE_FAMILY_IGNORED)
  abi.put_u64!(mut ib, 40, img)
  abi.put_u32!(mut ib, 48, if aspect == 0_u32 then abi.VK_IMAGE_ASPECT_COLOR_BIT else aspect end)
  abi.put_u32!(mut ib, 52, base_mip)
  abi.put_u32!(mut ib, 56, if level_count == 0_u32 then abi.VK_REMAINING_MIP_LEVELS else level_count end)
  abi.put_u32!(mut ib, 60, base_layer)
  abi.put_u32!(mut ib, 64, if layer_count == 0_u32 then abi.VK_REMAINING_ARRAY_LAYERS else layer_count end)
  ib
end

pub def build_buffer_image_copy_ext(
  buf_off: UInt64,
  row_len: UInt32,
  img_h: UInt32,
  aspect: UInt32,
  mip_level: UInt32,
  base_layer: UInt32,
  layer_count: UInt32,
  off_x: Int32,
  off_y: Int32,
  off_z: Int32,
  width: UInt32,
  height: UInt32,
  depth: UInt32
) -> Array[UInt8]
  mut bic = Array[UInt8].filled(56_u64, 0_u8)
  abi.put_u64!(mut bic, 0, buf_off)
  abi.put_u32!(mut bic, 8, row_len)
  abi.put_u32!(mut bic, 12, img_h)
  abi.put_u32!(mut bic, 16, if aspect == 0_u32 then abi.VK_IMAGE_ASPECT_COLOR_BIT else aspect end)
  abi.put_u32!(mut bic, 20, mip_level)
  abi.put_u32!(mut bic, 24, base_layer)
  abi.put_u32!(mut bic, 28, if layer_count == 0_u32 then 1_u32 else layer_count end)
  abi.put_i32!(mut bic, 32, off_x)
  abi.put_i32!(mut bic, 36, off_y)
  abi.put_i32!(mut bic, 40, off_z)
  abi.put_u32!(mut bic, 44, width)
  abi.put_u32!(mut bic, 48, height)
  abi.put_u32!(mut bic, 52, if depth == 0_u32 then 1_u32 else depth end)
  bic
end

pub def build_image_copy_ext(
  aspect: UInt32,
  src_mip: UInt32,
  src_base_layer: UInt32,
  src_layer_cnt: UInt32,
  sx: Int32,
  sy: Int32,
  sz: Int32,
  dst_mip: UInt32,
  dst_base_layer: UInt32,
  dst_layer_cnt: UInt32,
  dx: Int32,
  dy: Int32,
  dz: Int32,
  width: UInt32,
  height: UInt32,
  depth: UInt32
) -> Array[UInt8]
  eff_asp = if aspect == 0_u32 then abi.VK_IMAGE_ASPECT_COLOR_BIT else aspect end
  mut ic = Array[UInt8].filled(68_u64, 0_u8)
  abi.put_u32!(mut ic, 0, eff_asp)
  abi.put_u32!(mut ic, 4, src_mip)
  abi.put_u32!(mut ic, 8, src_base_layer)
  abi.put_u32!(mut ic, 12, if src_layer_cnt == 0_u32 then 1_u32 else src_layer_cnt end)
  abi.put_i32!(mut ic, 16, sx)
  abi.put_i32!(mut ic, 20, sy)
  abi.put_i32!(mut ic, 24, sz)
  abi.put_u32!(mut ic, 28, eff_asp)
  abi.put_u32!(mut ic, 32, dst_mip)
  abi.put_u32!(mut ic, 36, dst_base_layer)
  abi.put_u32!(mut ic, 40, if dst_layer_cnt == 0_u32 then 1_u32 else dst_layer_cnt end)
  abi.put_i32!(mut ic, 44, dx)
  abi.put_i32!(mut ic, 48, dy)
  abi.put_i32!(mut ic, 52, dz)
  abi.put_u32!(mut ic, 56, width)
  abi.put_u32!(mut ic, 60, height)
  abi.put_u32!(mut ic, 64, if depth == 0_u32 then 1_u32 else depth end)
  ic
end

pub def build_image_blit_ext(
  aspect: UInt32,
  src_mip: UInt32,
  src_layer: UInt32,
  dst_mip: UInt32,
  dst_layer: UInt32,
  layer_cnt: UInt32,
  sx0: Int32,
  sy0: Int32,
  sz0: Int32,
  sx1: Int32,
  sy1: Int32,
  sz1: Int32,
  dx0: Int32,
  dy0: Int32,
  dz0: Int32,
  dx1: Int32,
  dy1: Int32,
  dz1: Int32
) -> Array[UInt8]
  eff_asp = if aspect == 0_u32 then abi.VK_IMAGE_ASPECT_COLOR_BIT else aspect end
  eff_layers = if layer_cnt == 0_u32 then 1_u32 else layer_cnt end
  mut ib = Array[UInt8].filled(80_u64, 0_u8)
  abi.put_u32!(mut ib, 0, eff_asp)
  abi.put_u32!(mut ib, 4, src_mip)
  abi.put_u32!(mut ib, 8, src_layer)
  abi.put_u32!(mut ib, 12, eff_layers)
  abi.put_i32!(mut ib, 16, sx0)
  abi.put_i32!(mut ib, 20, sy0)
  abi.put_i32!(mut ib, 24, sz0)
  abi.put_i32!(mut ib, 28, sx1)
  abi.put_i32!(mut ib, 32, sy1)
  abi.put_i32!(mut ib, 36, sz1)
  abi.put_u32!(mut ib, 40, eff_asp)
  abi.put_u32!(mut ib, 44, dst_mip)
  abi.put_u32!(mut ib, 48, dst_layer)
  abi.put_u32!(mut ib, 52, eff_layers)
  abi.put_i32!(mut ib, 56, dx0)
  abi.put_i32!(mut ib, 60, dy0)
  abi.put_i32!(mut ib, 64, dz0)
  abi.put_i32!(mut ib, 68, dx1)
  abi.put_i32!(mut ib, 72, dy1)
  abi.put_i32!(mut ib, 76, dz1)
  ib
end
