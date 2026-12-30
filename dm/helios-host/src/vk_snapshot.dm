# Helios Host — PhysicalDeviceSnapshot Probing & Canonical Wire Encoder
# Owns:    Real host format properties, DXVK 2.x extension allowlist, 504B VkPhysicalDeviceLimits, Vulkan 1.0–1.3 feature bitmasks, and full PhysicalDeviceSnapshot encoding
# Flow:    vk_device_init.open_headless_vk_device -> vk_snapshot.probe_host_snapshot_data -> vk_exec -> session -> PhysicalDeviceSnapshot wire reply
# Failure: gracefully falls back to safe minimal defaults when running without a physical GPU or on older Vulkan drivers
# Debug:   HELIOS_DEBUG=gpu traces probed format counts, extensions, limits, and core/extension feature masks

module HeliosHostVkSnapshot

import std.core.endian as endian
import std.os.ffi as ffi
import gpu_backend as gpu
import helios_proto.codec as codec
import vk_abi as abi

extern_spec("vksnap", link: "vulkan")
  def get_format_props(pdev: RawPtr, fmt: Int32, p_props: RawPtr) as "vkGetPhysicalDeviceFormatProperties"
  def get_format_props2(pdev: RawPtr, fmt: Int32, p_props2: RawPtr) as "vkGetPhysicalDeviceFormatProperties2"
  def get_phys_dev_props2(pdev: RawPtr, p_props2: RawPtr) as "vkGetPhysicalDeviceProperties2"
  def get_phys_dev_features2(pdev: RawPtr, p_feats2: RawPtr) as "vkGetPhysicalDeviceFeatures2"
end

pub const VK_LIMITS_RAW_BYTES_LEN: UInt64 = 504_u64
pub const VK_FORMAT_CORE_MAX: Int32 = 184_i32
pub const VK_FORMAT_A4R4G4B4_EXT: Int32 = 1000340000_i32
pub const VK_FORMAT_A4B4G4R4_EXT: Int32 = 1000340001_i32

pub struct VkFormatPropEntry
  format: Int32
  linear_features: UInt64
  optimal_features: UInt64
  buffer_features: UInt64
end

pub struct VkExtEntry
  name: String
  spec_version: UInt32
end

pub struct VkHostSnapshotData
  driver_uuid: FixedArray[UInt8, 16]
  driver_id: Int32
  driver_name: String
  driver_info: String
  conformance_version: FixedArray[UInt8, 4]
  timestamp_period_bits: UInt32
  max_memory_allocation_count: UInt32
  min_memory_map_alignment: UInt64
  min_uniform_buffer_offset_alignment: UInt64
  min_storage_buffer_offset_alignment: UInt64
  robust_ubo_access_size_alignment: UInt64
  robust_ssbo_access_size_alignment: UInt64
  format_properties: Array[VkFormatPropEntry]
  supported_extensions: Array[VkExtEntry]
  raw_limits_bytes: Array[UInt8]
  descriptor_indexing_limits: FixedArray[UInt32, 16]
  ext_features_flags1: UInt64
  ext_features_eds3_mask: UInt32
  ext_features_flags2: UInt64
  has_core_feature_bits: Bool
  features10_bits: UInt64
  features11_bits: UInt32
  features12_bits: UInt64
  features13_bits: UInt32
  sparse_props_mask: UInt8
  subgroup_size: UInt32
  subgroup_supported_stages: UInt32
  subgroup_supported_operations: UInt32
  subgroup_quad_all_stages: Bool
  min_subgroup_size: UInt32
  max_subgroup_size: UInt32
  max_compute_workgroup_subgroups: UInt32
  required_subgroup_size_stages: UInt32
  float_denorm_independence: Int32
  float_rounding_independence: Int32
  float_controls_flags: UInt32
  dynamic_primitive_topology_unrestricted: Bool
end

impl VkHostSnapshotData
  pub def empty -> VkHostSnapshotData
    mut conf4: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
    conf4[0] = 1_u8
    conf4[1] = 3_u8
    VkHostSnapshotData.new(
      driver_uuid: FixedArray.filled(0_u8),
      driver_id: 0_i32,
      driver_name: "Helios Host Vulkan",
      driver_info: "helios-host-dm",
      conformance_version: conf4,
      timestamp_period_bits: abi.F32_ONE_BITS,
      max_memory_allocation_count: 4096_u32,
      min_memory_map_alignment: 64_u64,
      min_uniform_buffer_offset_alignment: 256_u64,
      min_storage_buffer_offset_alignment: 64_u64,
      robust_ubo_access_size_alignment: 16_u64,
      robust_ssbo_access_size_alignment: 4_u64,
      format_properties: Array[VkFormatPropEntry].new,
      supported_extensions: Array[VkExtEntry].new,
      raw_limits_bytes: Array[UInt8].new,
      descriptor_indexing_limits: FixedArray.filled(0_u32),
      ext_features_flags1: 0_u64,
      ext_features_eds3_mask: 0_u32,
      ext_features_flags2: 0_u64,
      has_core_feature_bits: false,
      features10_bits: 0_u64,
      features11_bits: 0_u32,
      features12_bits: 0_u64,
      features13_bits: 0_u32,
      sparse_props_mask: 0_u8,
      subgroup_size: 32_u32,
      subgroup_supported_stages: 0x3F_u32,
      subgroup_supported_operations: 0xFF_u32,
      subgroup_quad_all_stages: true,
      min_subgroup_size: 32_u32,
      max_subgroup_size: 32_u32,
      max_compute_workgroup_subgroups: 32_u32,
      required_subgroup_size_stages: 0x20_u32,
      float_denorm_independence: 0_i32,
      float_rounding_independence: 0_i32,
      float_controls_flags: 0_u32,
      dynamic_primitive_topology_unrestricted: false
    )
  end
end

# Verified contract: clamp snapshot alignment floors safely (never 0, never overflows).
pub verified total def clamp_alignment_floor(val: UInt64, floor: UInt64) -> res: UInt64
  requires floor >= 1_u64
  ensures  res >= floor
  ensures  (val >= floor ==> res == val)
  ensures  (val < floor ==> res == floor)

  if val >= floor then val else floor end
end

# Verified contract: clamp advertised Vulkan API version to 1.3.290 (0x00403122) so DXVK 2.6+ never probes Vulkan 1.4 on 1.3 guest ICDs.
pub verified total def clamp_advertised_vk_api_version(raw_api: UInt32) -> res: UInt32
  ensures res <= 0x0040_3122_u32
  ensures (raw_api == 0_u32 ==> res == 0x0040_3000_u32)
  ensures (raw_api > 0x0040_3122_u32 ==> res == 0x0040_3122_u32)
  ensures (raw_api > 0_u32 && raw_api <= 0x0040_3122_u32 ==> res == raw_api)

  if raw_api == 0_u32
    gpu.VK_API_VERSION_1_3
  elsif raw_api > abi.VK_API_VERSION_1_3_290
    abi.VK_API_VERSION_1_3_290
  else
    raw_api
  end
end

# Verified contract: raw VkPhysicalDeviceLimits length is either 0 (offline/stub) or exact 504 B.
pub verified total def raw_limits_len_valid?(byte_len: UInt64) -> res: Bool
  ensures res == (byte_len == 0_u64 || byte_len == 504_u64)

  byte_len == 0_u64 || byte_len == VK_LIMITS_RAW_BYTES_LEN
end

def has_ext?(names: Array[String], target: StrView) -> Bool
  for i in 0_u64...names.size.to_u64
    return true if names[i] == target
  end
  false
end

# Guest-facing device extension allowlist (DXVK 2.x + Vulkan 1.3 core + WSI; external FD extensions stay host-only).
pub def is_guest_allowed_device_extension?(name: StrView, bda_allowed: Bool) -> Bool
  return false if name == "VK_KHR_buffer_device_address" && !bda_allowed
  return true if name == "VK_KHR_swapchain" || name == "VK_KHR_swapchain_mutable_format"
  return true if name == "VK_KHR_dynamic_rendering" || name == "VK_KHR_synchronization2" || name == "VK_KHR_timeline_semaphore"
  return true if name == "VK_KHR_sampler_ycbcr_conversion" || name == "VK_KHR_load_store_op_none" || name == "VK_EXT_load_store_op_none"
  return true if name == "VK_KHR_index_type_uint8" || name == "VK_EXT_index_type_uint8" || name == "VK_KHR_line_rasterization" || name == "VK_EXT_line_rasterization"
  return true if name == "VK_KHR_vertex_attribute_divisor" || name == "VK_EXT_vertex_attribute_divisor" || name == "VK_KHR_maintenance5" || name == "VK_KHR_maintenance6"
  return true if name == "VK_KHR_map_memory2" || name == "VK_KHR_dynamic_rendering_local_read" || name == "VK_KHR_robustness2" || name == "VK_EXT_robustness2"
  return true if name == "VK_KHR_zero_initialize_workgroup_memory" || name == "VK_KHR_shader_integer_dot_product" || name == "VK_KHR_format_feature_flags2"
  return true if name == "VK_KHR_shader_subgroup_extended_types" || name == "VK_KHR_shader_terminate_invocation" || name == "VK_KHR_shader_non_semantic_info"
  return true if name == "VK_KHR_vulkan_memory_model" || name == "VK_KHR_shader_atomic_int64" || name == "VK_KHR_depth_clamp_zero_one" || name == "VK_EXT_depth_clamp_zero_one"
  return true if name == "VK_EXT_depth_clip_control" || name == "VK_EXT_depth_clip_enable" || name == "VK_EXT_non_seamless_cube_map" || name == "VK_EXT_4444_formats"
  return true if name == "VK_EXT_image_robustness" || name == "VK_EXT_image_2d_view_of_3d" || name == "VK_EXT_image_view_min_lod" || name == "VK_EXT_border_color_swizzle"
  return true if name == "VK_EXT_dynamic_rendering_unused_attachments" || name == "VK_EXT_attachment_feedback_loop_layout" || name == "VK_EXT_primitive_topology_list_restart"
  return true if name == "VK_EXT_transform_feedback" || name == "VK_EXT_shader_stencil_export" || name == "VK_EXT_shader_viewport_index_layer"
  return true if name == "VK_EXT_sampler_filter_minmax" || name == "VK_EXT_texel_buffer_alignment" || name == "VK_EXT_separate_stencil_usage"
  return true if name == "VK_EXT_depth_range_unrestricted" || name == "VK_EXT_post_depth_coverage" || name == "VK_EXT_pipeline_creation_feedback"
  return true if name == "VK_EXT_private_data" || name == "VK_EXT_descriptor_indexing" || name == "VK_EXT_mutable_descriptor_type" || name == "VK_VALVE_mutable_descriptor_type"
  return true if name == "VK_KHR_buffer_device_address" || name == "VK_EXT_extended_dynamic_state" || name == "VK_EXT_extended_dynamic_state2" || name == "VK_EXT_extended_dynamic_state3"
  return true if name == "VK_KHR_push_descriptor" || name == "VK_KHR_shader_draw_parameters" || name == "VK_EXT_memory_budget"
  return true if name == "VK_KHR_maintenance1" || name == "VK_KHR_maintenance2" || name == "VK_KHR_maintenance3" || name == "VK_KHR_maintenance4"
  return true if name == "VK_KHR_scalar_block_layout" || name == "VK_KHR_uniform_buffer_standard_layout" || name == "VK_KHR_shader_float16_int8"
  return true if name == "VK_KHR_8bit_storage" || name == "VK_KHR_16bit_storage" || name == "VK_KHR_storage_buffer_storage_class"
  return true if name == "VK_KHR_separate_depth_stencil_layouts" || name == "VK_KHR_depth_stencil_resolve" || name == "VK_KHR_create_renderpass2"
  return true if name == "VK_KHR_copy_commands2" || name == "VK_KHR_spirv_1_4" || name == "VK_KHR_shader_float_controls"
  return true if name == "VK_KHR_get_memory_requirements2" || name == "VK_KHR_bind_memory2" || name == "VK_KHR_dedicated_allocation"
  return true if name == "VK_KHR_descriptor_update_template" || name == "VK_KHR_image_format_list" || name == "VK_KHR_sampler_mirror_clamp_to_edge"
  return true if name == "VK_KHR_variable_pointers" || name == "VK_KHR_multiview" || name == "VK_KHR_relaxed_block_layout"
  return true if name == "VK_KHR_driver_properties" || name == "VK_KHR_draw_indirect_count" || name == "VK_EXT_host_query_reset"
  return true if name == "VK_EXT_subgroup_size_control" || name == "VK_EXT_inline_uniform_block" || name == "VK_EXT_shader_demote_to_helper_invocation"
  return true if name == "VK_EXT_provoking_vertex" || name == "VK_EXT_color_write_enable" || name == "VK_EXT_custom_border_color"
  return true if name == "VK_EXT_shader_subgroup_ballot" || name == "VK_EXT_shader_subgroup_vote"
  return true if name == "VK_EXT_conditional_rendering" || name == "VK_EXT_conservative_rasterization"
  false
end

def query_single_format(pdev_ptr: RawPtr, fmt: Int32, use_ff2: Bool) -> Option[VkFormatPropEntry]
  mut lin: UInt64 = 0_u64
  mut opt: UInt64 = 0_u64
  mut buf: UInt64 = 0_u64
  if use_ff2
    mut fp3 = Array[UInt8].filled(40_u64, 0_u8)
    abi.put_u32!(mut fp3, abi.VK_OFF_STYPE, abi.VK_STYPE_FORMAT_PROPERTIES_3)
    mut fp2 = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut fp2, abi.VK_OFF_STYPE, abi.VK_STYPE_FORMAT_PROPERTIES_2)
    abi.put_u64!(mut fp2, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(fp3.as_mut_ptr))
    trusted(reason: "querying VkFormatProperties2 + VkFormatProperties3 on live physical GPU") do
      vksnap.get_format_props2(pdev_ptr, fmt, fp2.as_mut_ptr)
    end
    b2 = fp2.as_bytes
    b3 = fp3.as_bytes
    lin = endian.read_le_u64(b3, 16_u64) | endian.read_le_u32(b2, 16_u64).to_u64
    opt = endian.read_le_u64(b3, 24_u64) | endian.read_le_u32(b2, 20_u64).to_u64
    buf = endian.read_le_u64(b3, 32_u64) | endian.read_le_u32(b2, 24_u64).to_u64
  else
    mut fp = Array[UInt8].filled(12_u64, 0_u8)
    trusted(reason: "querying VkFormatProperties on live physical GPU") do
      vksnap.get_format_props(pdev_ptr, fmt, fp.as_mut_ptr)
    end
    fb = fp.as_bytes
    lin = endian.read_le_u32(fb, 0_u64).to_u64
    opt = endian.read_le_u32(fb, 4_u64).to_u64
    buf = endian.read_le_u32(fb, 8_u64).to_u64
  end
  return None if lin == 0_u64 && opt == 0_u64 && buf == 0_u64
  Some(VkFormatPropEntry.new(format: fmt, linear_features: lin, optimal_features: opt, buffer_features: buf))
end

def probe_all_formats(pdev_ptr: RawPtr, api_version: UInt32, avail_names: Array[String]) -> Array[VkFormatPropEntry]
  use_ff2 = api_version >= gpu.VK_API_VERSION_1_3 || has_ext?(avail_names, "VK_KHR_format_feature_flags2")
  mut out = Array[VkFormatPropEntry].with_capacity(192_u64)
  mut fmt: Int32 = 1_i32
  while fmt <= VK_FORMAT_CORE_MAX
    match query_single_format(pdev_ptr, fmt, use_ff2)
      when Some(e) then out.push!(e)
      when None    then ()
    end
    fmt += 1_i32
  end
  if has_ext?(avail_names, "VK_EXT_4444_formats")
    match query_single_format(pdev_ptr, VK_FORMAT_A4R4G4B4_EXT, use_ff2)
      when Some(e) then out.push!(e)
      when None    then ()
    end
    match query_single_format(pdev_ptr, VK_FORMAT_A4B4G4R4_EXT, use_ff2)
      when Some(e) then out.push!(e)
      when None    then ()
    end
  end
  # Multi-planar video formats (NV12, P010, I420) packed into 0-RTT PhysicalDeviceSnapshot bitmap (HOST-07/08).
  for yuv_fmt in [1000156002_i32, 1000156003_i32, 1000156014_i32]
    match query_single_format(pdev_ptr, yuv_fmt, use_ff2)
      when Some(e) then out.push!(e)
      when None    then ()
    end
  end
  out
end

def probe_guest_extensions(avail_names: Array[String], avail_vers: Array[UInt32], bda_allowed: Bool) -> Array[VkExtEntry]
  mut out = Array[VkExtEntry].new
  mut has_swapchain = false
  n = if avail_names.size < avail_vers.size then avail_names.size.to_u64 else avail_vers.size.to_u64 end
  for i in 0_u64...n
    name = avail_names[i]
    next if !is_guest_allowed_device_extension?(name.as_str, bda_allowed)
    has_swapchain = true if name == "VK_KHR_swapchain"
    out.push!(VkExtEntry.new(name: name.clone, spec_version: avail_vers[i]))
  end
  if !has_swapchain
    out.push!(VkExtEntry.new(name: "VK_KHR_swapchain", spec_version: 70_u32))
  end
  out
end

def pack_bool32_mask_u64(buf: Bytes, base_off: UInt64, count: UInt64) -> UInt64
  mut mask: UInt64 = 0_u64
  for i in 0_u64...count
    if endian.read_le_u32(buf, base_off + i * 4_u64) != 0_u32
      mask = mask | (1_u64 << i)
    end
  end
  mask
end

def pack_bool32_mask_u32(buf: Bytes, base_off: UInt64, count: UInt64) -> UInt32
  mut mask: UInt32 = 0_u32
  for i in 0_u64...count
    if endian.read_le_u32(buf, base_off + i * 4_u64) != 0_u32
      mask = mask | (1_u32 << i.to_u32)
    end
  end
  mask
end

def pack_ext_feature_flags1(
  has_eds2: Bool, eds2_b: Bytes,
  has_vad: Bool, vad_b: Bytes,
  has_lr: Bool, lr_b: Bytes,
  has_dce: Bool, dce_b: Bytes,
  has_dcc: Bool, dcc_b: Bytes,
  has_pv: Bool, pv_b: Bytes,
  has_cwe: Bool, cwe_b: Bytes,
  has_tf: Bool, tf_b: Bytes,
  has_cbc: Bool, cbc_b: Bytes
) -> UInt64
  mut fl1: UInt64 = 0_u64
  if has_eds2
    if endian.read_le_u32(eds2_b, 16_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 0_u64) end
    if endian.read_le_u32(eds2_b, 20_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 1_u64) end
    if endian.read_le_u32(eds2_b, 24_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 2_u64) end
  end
  if has_vad
    if endian.read_le_u32(vad_b, 16_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 5_u64) end
    if endian.read_le_u32(vad_b, 20_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 6_u64) end
  end
  if has_lr
    for li in 0_u64...6_u64
      if endian.read_le_u32(lr_b, 16_u64 + li * 4_u64) != 0_u32 then fl1 = fl1 | (1_u64 << (7_u64 + li)) end
    end
  end
  if has_dce && endian.read_le_u32(dce_b, 16_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 13_u64) end
  if has_dcc && endian.read_le_u32(dcc_b, 16_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 14_u64) end
  if has_pv
    if endian.read_le_u32(pv_b, 16_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 15_u64) end
    if endian.read_le_u32(pv_b, 20_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 16_u64) end
  end
  if has_cwe && endian.read_le_u32(cwe_b, 16_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 18_u64) end
  if has_tf
    if endian.read_le_u32(tf_b, 16_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 19_u64) end
    if endian.read_le_u32(tf_b, 20_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 20_u64) end
  end
  if has_cbc
    if endian.read_le_u32(cbc_b, 16_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 21_u64) end
    if endian.read_le_u32(cbc_b, 20_u64) != 0_u32 then fl1 = fl1 | (1_u64 << 22_u64) end
  end
  fl1
end

def chain_feat_struct!(mut buf: Array[UInt8], stype: UInt32, chain_head: UInt64) -> UInt64
  abi.put_u32!(mut buf, abi.VK_OFF_STYPE, stype)
  abi.put_u64!(mut buf, abi.VK_OFF_PNEXT, chain_head)
  ffi.ptr_to_u64(buf.as_mut_ptr)
end

def probe_ext_feature_flags_wave2(pdev_ptr: RawPtr, avail_names: Array[String], f11: UInt32, f13: UInt32) -> UInt64
  mut f2 = Array[UInt8].filled(240_u64, 0_u8)
  abi.put_u32!(mut f2, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_FEATURES_2)
  mut chain: UInt64 = 0_u64

  has_m5 = has_ext?(avail_names, "VK_KHR_maintenance5")
  mut m5_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_m5 then chain = chain_feat_struct!(mut m5_b, abi.VK_STYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR, chain) end
  has_m6 = has_ext?(avail_names, "VK_KHR_maintenance6")
  mut m6_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_m6 then chain = chain_feat_struct!(mut m6_b, abi.VK_STYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR, chain) end
  has_bcs = has_ext?(avail_names, "VK_EXT_border_color_swizzle")
  mut bcs_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_bcs then chain = chain_feat_struct!(mut bcs_b, abi.VK_STYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT, chain) end
  has_i2d3d = has_ext?(avail_names, "VK_EXT_image_2d_view_of_3d")
  mut i2d3d_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_i2d3d then chain = chain_feat_struct!(mut i2d3d_b, abi.VK_STYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT, chain) end
  has_mlod = has_ext?(avail_names, "VK_EXT_image_view_min_lod")
  mut mlod_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_mlod then chain = chain_feat_struct!(mut mlod_b, abi.VK_STYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT, chain) end
  has_afll = has_ext?(avail_names, "VK_EXT_attachment_feedback_loop_layout")
  mut afll_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_afll then chain = chain_feat_struct!(mut afll_b, abi.VK_STYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT, chain) end
  has_drlr = has_ext?(avail_names, "VK_KHR_dynamic_rendering_local_read")
  mut drlr_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_drlr then chain = chain_feat_struct!(mut drlr_b, abi.VK_STYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR, chain) end
  has_ptlr = has_ext?(avail_names, "VK_EXT_primitive_topology_list_restart")
  mut ptlr_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_ptlr then chain = chain_feat_struct!(mut ptlr_b, abi.VK_STYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT, chain) end
  has_4444 = has_ext?(avail_names, "VK_EXT_4444_formats")
  mut f4444_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_4444 then chain = chain_feat_struct!(mut f4444_b, abi.VK_STYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT, chain) end
  has_mut = has_ext?(avail_names, "VK_EXT_mutable_descriptor_type") || has_ext?(avail_names, "VK_VALVE_mutable_descriptor_type")
  mut mut_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_mut then chain = chain_feat_struct!(mut mut_b, abi.VK_STYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT, chain) end

  mut fl: UInt64 = 0_u64
  if chain != 0_u64
    abi.put_u64!(mut f2, abi.VK_OFF_PNEXT, chain)
    trusted(reason: "querying maintenance5/6 and DXVK 2.6+ extension features via vkGetPhysicalDeviceFeatures2") do
      vksnap.get_phys_dev_features2(pdev_ptr, f2.as_mut_ptr)
    end
    if has_m5 && endian.read_le_u32(m5_b.as_bytes, 16_u64) != 0_u32 then fl = fl | (1_u64 << 3_u64) end
    if has_m6 && endian.read_le_u32(m6_b.as_bytes, 16_u64) != 0_u32 then fl = fl | (1_u64 << 4_u64) end
    if has_bcs
      if endian.read_le_u32(bcs_b.as_bytes, 16_u64) != 0_u32 then fl = fl | (1_u64 << 23_u64) end
      if endian.read_le_u32(bcs_b.as_bytes, 20_u64) != 0_u32 then fl = fl | (1_u64 << 24_u64) end
    end
    if has_i2d3d
      if endian.read_le_u32(i2d3d_b.as_bytes, 16_u64) != 0_u32 then fl = fl | (1_u64 << 25_u64) end
      if endian.read_le_u32(i2d3d_b.as_bytes, 20_u64) != 0_u32 then fl = fl | (1_u64 << 26_u64) end
    end
    if has_mlod && endian.read_le_u32(mlod_b.as_bytes, 16_u64) != 0_u32 then fl = fl | (1_u64 << 27_u64) end
    if has_afll && endian.read_le_u32(afll_b.as_bytes, 16_u64) != 0_u32 then fl = fl | (1_u64 << 28_u64) end
    if has_drlr && endian.read_le_u32(drlr_b.as_bytes, 16_u64) != 0_u32 then fl = fl | (1_u64 << 29_u64) end
    if has_ptlr && endian.read_le_u32(ptlr_b.as_bytes, 16_u64) != 0_u32 then fl = fl | (1_u64 << 30_u64) end
    if has_4444
      if endian.read_le_u32(f4444_b.as_bytes, 16_u64) != 0_u32 then fl = fl | (1_u64 << 31_u64) end
      if endian.read_le_u32(f4444_b.as_bytes, 20_u64) != 0_u32 then fl = fl | (1_u64 << 32_u64) end
    end
    if has_mut && endian.read_le_u32(mut_b.as_bytes, 16_u64) != 0_u32 then fl = fl | (1_u64 << 33_u64) end
  end
  # Mirror core Vulkan 1.1/1.3 bits 34..38 directly into HostExtensionFeaturesSnapshot.
  if (f13 & (1_u32 << 8_u32)) != 0_u32 then fl = fl | (1_u64 << 34_u64) end
  if (f11 & (1_u32 << 5_u32)) != 0_u32 then fl = fl | (1_u64 << 35_u64) end
  if (f11 & (1_u32 << 6_u32)) != 0_u32 then fl = fl | (1_u64 << 36_u64) end
  if (f11 & (1_u32 << 1_u32)) != 0_u32 then fl = fl | (1_u64 << 37_u64) end
  if (f11 & (1_u32 << 2_u32)) != 0_u32 then fl = fl | (1_u64 << 38_u64) end
  fl
end

def probe_ext_feature_flags(pdev_ptr: RawPtr, avail_names: Array[String], mut out: VkHostSnapshotData)
  mut f2 = Array[UInt8].filled(240_u64, 0_u8)
  abi.put_u32!(mut f2, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_FEATURES_2)
  mut chain: UInt64 = 0_u64

  has_eds2 = has_ext?(avail_names, "VK_EXT_extended_dynamic_state2")
  mut eds2_b = Array[UInt8].filled(32_u64, 0_u8)
  if has_eds2 then chain = chain_feat_struct!(mut eds2_b, abi.VK_STYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT, chain) end
  has_eds3 = has_ext?(avail_names, "VK_EXT_extended_dynamic_state3")
  mut eds3_b = Array[UInt8].filled(144_u64, 0_u8)
  if has_eds3 then chain = chain_feat_struct!(mut eds3_b, abi.VK_STYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT, chain) end
  has_vad = has_ext?(avail_names, "VK_KHR_vertex_attribute_divisor") || has_ext?(avail_names, "VK_EXT_vertex_attribute_divisor")
  mut vad_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_vad then chain = chain_feat_struct!(mut vad_b, abi.VK_STYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR, chain) end
  has_lr = has_ext?(avail_names, "VK_KHR_line_rasterization") || has_ext?(avail_names, "VK_EXT_line_rasterization")
  mut lr_b = Array[UInt8].filled(40_u64, 0_u8)
  if has_lr then chain = chain_feat_struct!(mut lr_b, abi.VK_STYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR, chain) end
  has_dce = has_ext?(avail_names, "VK_EXT_depth_clip_enable")
  mut dce_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_dce then chain = chain_feat_struct!(mut dce_b, abi.VK_STYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT, chain) end
  has_dcc = has_ext?(avail_names, "VK_EXT_depth_clip_control")
  mut dcc_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_dcc then chain = chain_feat_struct!(mut dcc_b, abi.VK_STYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT, chain) end
  has_pv = has_ext?(avail_names, "VK_EXT_provoking_vertex")
  mut pv_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_pv then chain = chain_feat_struct!(mut pv_b, abi.VK_STYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT, chain) end
  has_cwe = has_ext?(avail_names, "VK_EXT_color_write_enable")
  mut cwe_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_cwe then chain = chain_feat_struct!(mut cwe_b, abi.VK_STYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT, chain) end
  has_tf = has_ext?(avail_names, "VK_EXT_transform_feedback")
  mut tf_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_tf then chain = chain_feat_struct!(mut tf_b, abi.VK_STYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT, chain) end
  has_cbc = has_ext?(avail_names, "VK_EXT_custom_border_color")
  mut cbc_b = Array[UInt8].filled(24_u64, 0_u8)
  if has_cbc then chain = chain_feat_struct!(mut cbc_b, abi.VK_STYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT, chain) end
  mut fl1: UInt64 = 0_u64
  if chain != 0_u64
    abi.put_u64!(mut f2, abi.VK_OFF_PNEXT, chain)
    trusted(reason: "querying DXVK 2.x extension feature structs via vkGetPhysicalDeviceFeatures2") do
      vksnap.get_phys_dev_features2(pdev_ptr, f2.as_mut_ptr)
    end
    if has_eds3 then out.ext_features_eds3_mask = pack_bool32_mask_u32(eds3_b.as_bytes, 16_u64, 31_u64) end
    fl1 = pack_ext_feature_flags1(
      has_eds2, eds2_b.as_bytes, has_vad, vad_b.as_bytes, has_lr, lr_b.as_bytes,
      has_dce, dce_b.as_bytes, has_dcc, dcc_b.as_bytes, has_pv, pv_b.as_bytes,
      has_cwe, cwe_b.as_bytes, has_tf, tf_b.as_bytes, has_cbc, cbc_b.as_bytes
    )
  end
  fl1 = fl1 | probe_ext_feature_flags_wave2(pdev_ptr, avail_names, out.features11_bits, out.features13_bits)
  out.ext_features_flags1 = fl1
end

def probe_core_feature_bits(pdev_ptr: RawPtr, api_version: UInt32, bda_allowed: Bool, mut out: VkHostSnapshotData)
  mut f11 = Array[UInt8].filled(64_u64, 0_u8)
  abi.put_u32!(mut f11, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)
  mut f12 = Array[UInt8].filled(208_u64, 0_u8)
  abi.put_u32!(mut f12, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
  mut f13 = Array[UInt8].filled(80_u64, 0_u8)
  abi.put_u32!(mut f13, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
  mut f2 = Array[UInt8].filled(240_u64, 0_u8)
  abi.put_u32!(mut f2, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_FEATURES_2)

  mut chain: UInt64 = 0_u64
  if api_version >= abi.VK_API_VERSION_1_2
    abi.put_u64!(mut f11, abi.VK_OFF_PNEXT, chain)
    chain = ffi.ptr_to_u64(f11.as_mut_ptr)
    abi.put_u64!(mut f12, abi.VK_OFF_PNEXT, chain)
    chain = ffi.ptr_to_u64(f12.as_mut_ptr)
  end
  if api_version >= gpu.VK_API_VERSION_1_3
    abi.put_u64!(mut f13, abi.VK_OFF_PNEXT, chain)
    chain = ffi.ptr_to_u64(f13.as_mut_ptr)
  end
  abi.put_u64!(mut f2, abi.VK_OFF_PNEXT, chain)
  trusted(reason: "querying Vulkan 1.0/1.1/1.2/1.3 physical device features via vkGetPhysicalDeviceFeatures2") do
    vksnap.get_phys_dev_features2(pdev_ptr, f2.as_mut_ptr)
  end
  # Mask out sparse (bits 44..52) on f10, protectedMemory (bit 9) on f11, and BDA (bits 38..40) on f12 when !bda_allowed.
  # Preserve f12::IMAGELESS_FRAMEBUFFER (bit 32) and f13::PIPELINE_CREATION_CACHE_CONTROL (bit 3) for Vulkan 1.3 / DXVK 2.6+ compliance.
  raw10 = pack_bool32_mask_u64(f2.as_bytes, 16_u64, 55_u64) & (0xFFFF_FFFF_FFFF_FFFF_u64 ^ 0x001F_F000_0000_0000_u64)
  raw11 = if api_version >= abi.VK_API_VERSION_1_2 then pack_bool32_mask_u32(f11.as_bytes, 16_u64, 12_u64) & (0xFFFF_FFFF_u32 ^ (1_u32 << 9_u32)) else 0_u32 end
  mut raw12 = if api_version >= abi.VK_API_VERSION_1_2 then pack_bool32_mask_u64(f12.as_bytes, 16_u64, 47_u64) else 0_u64 end
  if !bda_allowed then raw12 = raw12 & (0xFFFF_FFFF_FFFF_FFFF_u64 ^ (7_u64 << 38_u64)) end
  raw13 = if api_version >= gpu.VK_API_VERSION_1_3 then pack_bool32_mask_u32(f13.as_bytes, 16_u64, 15_u64) else 0_u32 end

  out.has_core_feature_bits = true
  out.features10_bits = raw10
  out.features11_bits = raw11
  out.features12_bits = raw12
  out.features13_bits = raw13
end

def decode_extended_props2_v12!(drv_p: Array[UInt8], di_p: Array[UInt8], fc_p: Array[UInt8], mut out: VkHostSnapshotData)
  db = drv_p.as_bytes
  out.driver_id = endian.read_le_i32(db, 16_u64)
  dname = abi.read_cstr(db, 20_u64, 256_u64)
  dinfo = abi.read_cstr(db, 276_u64, 256_u64)
  if dname.size > 0 then out.driver_name = dname end
  if dinfo.size > 0 then out.driver_info = dinfo end
  for ci in 0...4
    out.conformance_version[ci] = db[532_u64 + ci.to_u64]
  end
  if out.conformance_version[0] > 1_u8 || (out.conformance_version[0] == 1_u8 && out.conformance_version[1] > 3_u8)
    out.conformance_version[0] = 1_u8
    out.conformance_version[1] = 3_u8
    out.conformance_version[2] = 0_u8
    out.conformance_version[3] = 0_u8
  end
  dib = di_p.as_bytes
  out.descriptor_indexing_limits[0] = endian.read_le_u32(dib, 16_u64)
  for k in 0...15
    out.descriptor_indexing_limits[k + 1] = endian.read_le_u32(dib, 48_u64 + k.to_u64 * 4_u64)
  end
  fcb = fc_p.as_bytes
  out.float_denorm_independence = endian.read_le_i32(fcb, 16_u64)
  out.float_rounding_independence = endian.read_le_i32(fcb, 20_u64)
  out.float_controls_flags = pack_bool32_mask_u32(fcb, 24_u64, 15_u64)
end

def probe_extended_props2(pdev_ptr: RawPtr, api_version: UInt32, avail_names: Array[String], mut out: VkHostSnapshotData)
  return if api_version < 0x0040_1000_u32
  mut id_p = Array[UInt8].filled(64_u64, 0_u8)
  abi.put_u32!(mut id_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_ID_PROPERTIES)
  mut sg_p = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut sg_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES)
  abi.put_u64!(mut sg_p, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(id_p.as_mut_ptr))
  mut chain = ffi.ptr_to_u64(sg_p.as_mut_ptr)

  has_12 = api_version >= abi.VK_API_VERSION_1_2
  has_13 = api_version >= gpu.VK_API_VERSION_1_3
  mut drv_p = Array[UInt8].filled(536_u64, 0_u8)
  mut di_p = Array[UInt8].filled(112_u64, 0_u8)
  mut fc_p = Array[UInt8].filled(88_u64, 0_u8)
  if has_12
    abi.put_u32!(mut drv_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES)
    abi.put_u64!(mut drv_p, abi.VK_OFF_PNEXT, chain)
    chain = ffi.ptr_to_u64(drv_p.as_mut_ptr)
    abi.put_u32!(mut di_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES)
    abi.put_u64!(mut di_p, abi.VK_OFF_PNEXT, chain)
    chain = ffi.ptr_to_u64(di_p.as_mut_ptr)
    abi.put_u32!(mut fc_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES)
    abi.put_u64!(mut fc_p, abi.VK_OFF_PNEXT, chain)
    chain = ffi.ptr_to_u64(fc_p.as_mut_ptr)
  end
  has_sgc = has_13 || has_ext?(avail_names, "VK_EXT_subgroup_size_control")
  mut sgc_p = Array[UInt8].filled(32_u64, 0_u8)
  if has_sgc
    abi.put_u32!(mut sgc_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES)
    abi.put_u64!(mut sgc_p, abi.VK_OFF_PNEXT, chain)
    chain = ffi.ptr_to_u64(sgc_p.as_mut_ptr)
  end
  has_rob2 = has_ext?(avail_names, "VK_EXT_robustness2")
  mut rob2_p = Array[UInt8].filled(32_u64, 0_u8)
  if has_rob2
    abi.put_u32!(mut rob2_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT)
    abi.put_u64!(mut rob2_p, abi.VK_OFF_PNEXT, chain)
    chain = ffi.ptr_to_u64(rob2_p.as_mut_ptr)
  end
  has_eds3 = has_ext?(avail_names, "VK_EXT_extended_dynamic_state3")
  mut eds3_p = Array[UInt8].filled(24_u64, 0_u8)
  if has_eds3
    abi.put_u32!(mut eds3_p, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT)
    abi.put_u64!(mut eds3_p, abi.VK_OFF_PNEXT, chain)
    chain = ffi.ptr_to_u64(eds3_p.as_mut_ptr)
  end
  mut p2 = Array[UInt8].filled(840_u64, 0_u8)
  abi.put_u32!(mut p2, abi.VK_OFF_STYPE, abi.VK_STYPE_PHYSICAL_DEVICE_PROPERTIES_2)
  abi.put_u64!(mut p2, abi.VK_OFF_PNEXT, chain)
  trusted(reason: "querying extended Vulkan 1.2/1.3 physical device properties for PhysicalDeviceSnapshot") do
    vksnap.get_phys_dev_props2(pdev_ptr, p2.as_mut_ptr)
  end

  id_b = id_p.as_bytes
  for i in 0...16
    out.driver_uuid[i] = id_b[32_u64 + i.to_u64]
  end
  sg_b = sg_p.as_bytes
  sg_sz = endian.read_le_u32(sg_b, 16_u64)
  out.subgroup_size = if sg_sz >= 4_u32 && sg_sz <= 128_u32 then sg_sz else 32_u32 end
  out.subgroup_supported_stages = endian.read_le_u32(sg_b, 20_u64)
  out.subgroup_supported_operations = endian.read_le_u32(sg_b, 24_u64)
  out.subgroup_quad_all_stages = endian.read_le_u32(sg_b, 28_u64) != 0_u32
  if has_sgc
    sgcb = sgc_p.as_bytes
    out.min_subgroup_size = endian.read_le_u32(sgcb, 16_u64)
    out.max_subgroup_size = endian.read_le_u32(sgcb, 20_u64)
    out.max_compute_workgroup_subgroups = endian.read_le_u32(sgcb, 24_u64)
    out.required_subgroup_size_stages = endian.read_le_u32(sgcb, 28_u64)
  end
  if has_12
    decode_extended_props2_v12!(drv_p, di_p, fc_p, mut out)
  end
  if has_rob2
    rb = rob2_p.as_bytes
    out.robust_ssbo_access_size_alignment = clamp_alignment_floor(endian.read_le_u64(rb, 16_u64), 1_u64)
    out.robust_ubo_access_size_alignment = clamp_alignment_floor(endian.read_le_u64(rb, 24_u64), 1_u64)
  end
  if has_eds3
    out.dynamic_primitive_topology_unrestricted = endian.read_le_u32(eds3_p.as_bytes, 16_u64) != 0_u32
  end
end

# Probes all real physical GPU capabilities once at headless VkDevice init for zero-RPC guest queries.
pub def probe_host_snapshot_data(
  pdev_ptr: RawPtr,
  props_buf: Bytes,
  api_version: UInt32,
  avail_ext_names: Array[String],
  avail_ext_vers: Array[UInt32],
  bda_allowed: Bool
) -> VkHostSnapshotData
  mut out = VkHostSnapshotData.empty
  if props_buf.size >= abi.VK_PHYS_PROPS_SIZE
    mut lim = Array[UInt8].with_capacity(VK_LIMITS_RAW_BYTES_LEN)
    for i in 0_u64...VK_LIMITS_RAW_BYTES_LEN
      lim.push!(props_buf[abi.VK_PHYS_PROPS_LIMITS_OFF + i])
    end
    out.raw_limits_bytes = take lim
    raw_max_alloc = endian.read_le_u32(props_buf, abi.VK_PHYS_PROPS_LIMITS_OFF + 36_u64)
    out.max_memory_allocation_count = if raw_max_alloc > 0_u32 && raw_max_alloc < 4096_u32 then raw_max_alloc else 4096_u32 end
    out.min_memory_map_alignment = clamp_alignment_floor(endian.read_le_u64(props_buf, abi.VK_PHYS_PROPS_LIMITS_OFF + 304_u64), 64_u64)
    out.min_uniform_buffer_offset_alignment = clamp_alignment_floor(endian.read_le_u64(props_buf, abi.VK_PHYS_PROPS_LIMITS_OFF + 320_u64), 16_u64)
    out.min_storage_buffer_offset_alignment = clamp_alignment_floor(endian.read_le_u64(props_buf, abi.VK_PHYS_PROPS_LIMITS_OFF + 328_u64), 16_u64)
    out.timestamp_period_bits = endian.read_le_u32(props_buf, abi.VK_PHYS_PROPS_LIMITS_OFF + 424_u64)
    out.sparse_props_mask = pack_bool32_mask_u32(props_buf, abi.VK_PHYS_PROPS_SPARSE_OFF, 5_u64).to_u8
  end
  out.format_properties = probe_all_formats(pdev_ptr, api_version, avail_ext_names)
  out.supported_extensions = probe_guest_extensions(avail_ext_names, avail_ext_vers, bda_allowed)
  probe_extended_props2(pdev_ptr, api_version, avail_ext_names, mut out)
  probe_core_feature_bits(pdev_ptr, api_version, bda_allowed, mut out)
  probe_ext_feature_flags(pdev_ptr, avail_ext_names, mut out)
  out
end

def write_u32_zeros!(mut w: codec.BinWriter, count: UInt64)
  for _i in 0_u64...count
    w.write_u32!(0_u32)
  end
end

def encode_snapshot_trailing_sections(mut w: codec.BinWriter, snap: VkHostSnapshotData)
  # 1. format_properties
  w.write_u32!(snap.format_properties.size.to_u32)
  for fi in 0_u64...snap.format_properties.size.to_u64
    f = snap.format_properties[fi]
    w.write_i32!(f.format)
    w.write_u64!(f.linear_features)
    w.write_u64!(f.optimal_features)
    w.write_u64!(f.buffer_features)
  end
  # 2. supported_extensions
  w.write_u32!(snap.supported_extensions.size.to_u32)
  for ei in 0_u64...snap.supported_extensions.size.to_u64
    ex = snap.supported_extensions[ei]
    _ = w.write_str!(ex.name.as_str)
    w.write_u32!(ex.spec_version)
  end
  # 3. raw_limits_bytes (504 B on live GPU)
  _ = w.write_bytes!(snap.raw_limits_bytes.as_bytes)
  # 4. descriptor_indexing_limits (16 x u32)
  for di in 0...16
    w.write_u32!(snap.descriptor_indexing_limits[di])
  end
  # 5. ext_features (u64 flags1 + u32 eds3_mask + u64 flags2)
  w.write_u64!(snap.ext_features_flags1)
  w.write_u32!(snap.ext_features_eds3_mask)
  w.write_u64!(snap.ext_features_flags2)
  # 6. driver_uuid (16 B)
  mut du16 = Array[UInt8].with_capacity(16_u64)
  for ui in 0...16
    du16.push!(snap.driver_uuid[ui])
  end
  w.write_raw_bytes!(du16.as_bytes)
  # 7. core Vulkan 1.0/1.1/1.2/1.3 feature bitmasks
  w.write_bool!(snap.has_core_feature_bits)
  w.write_u64!(snap.features10_bits)
  w.write_u32!(snap.features11_bits)
  w.write_u64!(snap.features12_bits)
  w.write_u32!(snap.features13_bits)
  # 8. sparse_properties (1 B)
  w.write_u8!(snap.sparse_props_mask)
  # 9. subgroup_properties (29 B)
  w.write_u32!(snap.subgroup_size)
  w.write_u32!(snap.subgroup_supported_stages)
  w.write_u32!(snap.subgroup_supported_operations)
  w.write_bool!(snap.subgroup_quad_all_stages)
  w.write_u32!(snap.min_subgroup_size)
  w.write_u32!(snap.max_subgroup_size)
  w.write_u32!(snap.max_compute_workgroup_subgroups)
  w.write_u32!(snap.required_subgroup_size_stages)
  # 10. float_controls_properties (12 B)
  w.write_i32!(snap.float_denorm_independence)
  w.write_i32!(snap.float_rounding_independence)
  w.write_u32!(snap.float_controls_flags)
  # 11. conservative_rasterization (16 B), fragment_shading_rate (48 B), mesh_shader (129 B), ray_tracing (84 B)
  write_u32_zeros!(mut w, 4_u64)
  write_u32_zeros!(mut w, 12_u64)
  write_u32_zeros!(mut w, 32_u64)
  w.write_u8!(0_u8)
  write_u32_zeros!(mut w, 21_u64)
  # 12. sparse_image_format_properties (0), calibrateable_time_domains ([DEVICE=0]), dynamic_primitive_topology_unrestricted
  w.write_u32!(0_u32)
  w.write_u32!(1_u32)
  w.write_i32!(0_i32)
  w.write_bool!(snap.dynamic_primitive_topology_unrestricted)
end

def encode_queues_and_memory(
  mut w: codec.BinWriter,
  alive: Bool,
  queue_family_count: UInt32,
  queue_family_flags: FixedArray[UInt32, 16],
  queue_family_counts: FixedArray[UInt32, 16],
  queue_family_ts_bits: FixedArray[UInt32, 16],
  mem_type_count: UInt32,
  mem_type_props: FixedArray[UInt32, 32],
  mem_type_heaps: FixedArray[UInt32, 32],
  mem_heap_count: UInt32,
  mem_heap_sizes: FixedArray[UInt64, 16],
  mem_heap_flags: FixedArray[UInt32, 16]
)
  if alive && queue_family_count > 0_u32
    qcnt = if queue_family_count > 16_u32 then 16_u32 else queue_family_count end
    w.write_u32!(qcnt)
    for qi in 0_u32...qcnt
      w.write_u32!(queue_family_flags[qi.to_int])
      w.write_u32!(queue_family_counts[qi.to_int])
      w.write_u32!(queue_family_ts_bits[qi.to_int])
      w.write_u32!(1_u32)
      w.write_u32!(1_u32)
      w.write_u32!(1_u32)
    end
  else
    w.write_u32!(1_u32)
    w.write_u32!(gpu.VK_QUEUE_GRAPHICS_BIT | gpu.VK_QUEUE_COMPUTE_BIT | gpu.VK_QUEUE_TRANSFER_BIT)
    w.write_u32!(1_u32)
    w.write_u32!(64_u32)
    w.write_u32!(1_u32)
    w.write_u32!(1_u32)
    w.write_u32!(1_u32)
  end
  if alive && mem_type_count > 0_u32
    mtc = if mem_type_count > 32_u32 then 32_u32 else mem_type_count end
    w.write_u32!(mtc)
    for mti in 0_u32...mtc
      w.write_u32!(mem_type_props[mti.to_int])
      w.write_u32!(mem_type_heaps[mti.to_int])
    end
  else
    w.write_u32!(2_u32)
    w.write_u32!(abi.VK_MEM_PROP_DEVICE_LOCAL)
    w.write_u32!(0_u32)
    w.write_u32!(abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT)
    w.write_u32!(1_u32)
  end
  if alive && mem_heap_count > 0_u32
    mhc = if mem_heap_count > 16_u32 then 16_u32 else mem_heap_count end
    w.write_u32!(mhc)
    for mhi in 0_u32...mhc
      w.write_u64!(mem_heap_sizes[mhi.to_int])
      w.write_u32!(mem_heap_flags[mhi.to_int])
    end
  else
    w.write_u32!(2_u32)
    w.write_u64!(8_589_934_592_u64)
    w.write_u32!(gpu.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
    w.write_u64!(4_294_967_296_u64)
    w.write_u32!(0_u32)
  end
end

# Encodes the complete canonical wire `PhysicalDeviceSnapshot` (100% compatible with Linux & Windows DXVK 2.x ICDs).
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
  snap: VkHostSnapshotData
)
  eff_vid = if alive && vendor_id != 0_u32 then vendor_id else 0x10DE_u32 end
  advertised_api = if alive then clamp_advertised_vk_api_version(api_version) else gpu.VK_API_VERSION_1_3 end
  w.write_u32!(advertised_api)
  w.write_u32!(if alive then driver_version else 1_u32 end)
  w.write_u32!(eff_vid)
  w.write_u32!(if alive then device_id else 0x0001_u32 end)
  w.write_i32!(if alive then device_type else gpu.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU.to_i32 end)
  _ = w.write_str!(if alive && device_name.size > 0 then device_name else "Helios Virtual Vulkan GPU" end)
  mut pc_u16 = Array[UInt8].with_capacity(16_u64)
  mut dv_u16 = Array[UInt8].with_capacity(16_u64)
  for ui in 0...16
    pc_u16.push!(pipeline_cache_uuid[ui])
    dv_u16.push!(device_uuid[ui])
  end
  w.write_raw_bytes!(pc_u16.as_bytes)
  w.write_raw_bytes!(dv_u16.as_bytes)
  w.write_i32!(if alive && snap.driver_id != 0_i32 then snap.driver_id else abi.vk_driver_id_for_vendor(eff_vid) end)
  _ = w.write_str!(snap.driver_name.as_str)
  _ = w.write_str!(snap.driver_info.as_str)
  mut conf4 = Array[UInt8].with_capacity(4_u64)
  for ci in 0...4
    conf4.push!(snap.conformance_version[ci])
  end
  w.write_raw_bytes!(conf4.as_bytes)
  w.write_u32!(if alive && subgroup_size >= 4_u32 then subgroup_size else 32_u32 end)
  w.write_f32_bits!(if alive && snap.timestamp_period_bits != 0_u32 then snap.timestamp_period_bits else abi.F32_ONE_BITS end)
  w.write_u32!(snap.max_memory_allocation_count)
  w.write_u64!(snap.min_memory_map_alignment)
  w.write_u64!(snap.min_uniform_buffer_offset_alignment)
  w.write_u64!(snap.min_storage_buffer_offset_alignment)
  w.write_u64!(clamp_alignment_floor(min_imported_host_ptr_align, 4096_u64))
  w.write_u64!(snap.robust_ubo_access_size_alignment)
  w.write_u64!(snap.robust_ssbo_access_size_alignment)
  w.write_bool!(coherent_shm_enabled && ext_memory_host_enabled)
  w.write_u32!(coherent_shm_mem_type_index)
  w.write_bool!(bda_allowed)
  w.write_bool!(robustness2_enabled)
  encode_queues_and_memory(
    mut w, alive, queue_family_count, queue_family_flags, queue_family_counts, queue_family_ts_bits,
    mem_type_count, mem_type_props, mem_type_heaps, mem_heap_count, mem_heap_sizes, mem_heap_flags
  )
  encode_snapshot_trailing_sections(mut w, snap)
end
