# Helios D3D12 UMD — Comprehensive Unit & Deterministic PRNG Fuzzer Test Suite (`UMD12-01..05`)
# Runs on Linux host with `DM_ALLOC_DEBUG=1 dm test` across all no_alloc core modules.

module HeliosUmd12Test

import std.test as t
import abi_types as abi
import caps_formats as caps
import gpuva_tree as gva
import descriptors as desc
import barriers_render as br
import adapter as adp
import device_funcs as devf
import cmd_list as cl
import sync_dxgi as sdx

def xorshift64(s: UInt64) -> UInt64
  x = s ^ (s << 13_u64)
  y = x ^ (x >> 7_u64)
  y ^ (y << 17_u64)
end

def test_umd12_01_adapter_and_strict_table_size
  st = adp.adapter_state_new
  t.eq!(adp.adapter_supported_version_at(0_u32), abi.D3D12DDI_BUILD_0050)
  t.eq!(adp.adapter_supported_version_at(1_u32), abi.D3D12DDI_BUILD_0062)
  t.eq!(adp.adapter_supported_version_at(2_u32), abi.D3D12DDI_BUILD_0073)
  t.eq!(adp.adapter_supported_version_at(3_u32), abi.D3D12DDI_BUILD_0080)
  t.eq!(adp.adapter_supported_version_at(4_u32), abi.D3D12DDI_BUILD_0084)
  assert(!adp.ddi_version_supported?(0x1234_u64))

  t.eq!(adp.adapter_create_device!(mut st, abi.D3D12DDI_BUILD_0084), abi.S_OK)
  t.eq!(st.active_devices, 1_u32)
  t.eq!(adp.adapter_create_device!(mut st, 0_u64), abi.E_INVALIDARG)
  t.eq!(adp.adapter_calc_private_device_size(abi.D3D12DDI_BUILD_0080), adp.PRIVATE_DEVICE_STATE_BYTES)
  t.eq!(adp.adapter_calc_private_device_size(999_u64), 0_u64)

  # Strict TableSize validation on BOTH x64 (8B) and x86 (4B) across all 7 DDI table types
  tt: UInt32 = 0_u32
  while tt <= abi.D3D12DDI_TABLE_TYPE_DEVICE_EXT_0075
    req64 = adp.expected_ddi_table_bytes(tt, abi.D3D12DDI_BUILD_0084, 8_u64)
    req32 = adp.expected_ddi_table_bytes(tt, abi.D3D12DDI_BUILD_0084, 4_u64)
    assert(req64 > 0_u64 && req32 * 2_u64 == req64)
    t.eq!(adp.adapter_record_table_fill!(mut st, tt, abi.D3D12DDI_BUILD_0084, 8_u64, req64), abi.S_OK)
    t.eq!(adp.adapter_record_table_fill!(mut st, tt, abi.D3D12DDI_BUILD_0084, 8_u64, req64 - 1_u64), abi.E_INVALIDARG)
    t.eq!(adp.adapter_record_table_fill!(mut st, tt, abi.D3D12DDI_BUILD_0084, 4_u64, req32), abi.S_OK)
    t.eq!(adp.adapter_record_table_fill!(mut st, tt, abi.D3D12DDI_BUILD_0084, 4_u64, req32 - 1_u64), abi.E_INVALIDARG)
    tt += 1_u32
  end

  # Verify fixed-width & sret ABI sizes
  t.eq!(Mem.size_of[abi.HeliosUmdPrivateDriverData](), 64_u64)
  t.eq!(Mem.size_of[abi.HeliosDmaPrivateData](), 48_u64)
  t.eq!(Mem.size_of[abi.HeliosKmdEscapeHeader](), 24_u64)
  t.eq!(Mem.size_of[abi.HeliosKmdEscapeMapShm](), 64_u64)
  t.eq!(Mem.size_of[abi.D3D12DDI_RESOURCE_ALLOCATION_INFO](), 16_u64)
  t.eq!(Mem.size_of[abi.D3D12DDI_HEAP_PROPERTIES](), 20_u64)
  assert(abi.kmd_escape_header_valid?(abi.HELIOS_KMD_ESCAPE_MAGIC, abi.HELIOS_KMD_ESCAPE_VERSION, abi.ESC_MAP_SHM_USER, 64_u32))
  assert(!abi.kmd_escape_header_valid?(0_u32, 1_u32, abi.ESC_MAP_SHM_USER, 64_u32))
  t.eq!(adp.adapter_destroy_device!(mut st), abi.S_OK)
  t.eq!(adp.adapter_close!(mut st), abi.S_OK)
end

def test_umd12_02_caps_formats_and_copyable_footprints
  c = caps.default_d3d12_caps
  t.eq!(c.max_feature_level, caps.D3D_FEATURE_LEVEL_12_0)
  t.eq!(c.max_shader_model, caps.D3D_SHADER_MODEL_6_0)
  assert(caps.feature_level_supported?(caps.D3D_FEATURE_LEVEL_11_0))
  assert(caps.feature_level_supported?(caps.D3D_FEATURE_LEVEL_11_1))
  assert(caps.feature_level_supported?(caps.D3D_FEATURE_LEVEL_12_0))
  assert(caps.shader_model_supported?(caps.D3D_SHADER_MODEL_5_1))
  assert(caps.shader_model_supported?(caps.D3D_SHADER_MODEL_6_0))
  t.eq!(c.resource_binding_tier, caps.D3D12_RESOURCE_BINDING_TIER_2)
  t.eq!(c.resource_heap_tier, caps.D3D12_RESOURCE_HEAP_TIER_2)
  assert(c.typed_uav_load_additional_formats && c.ps_specified_stencil_ref_supported)
  assert(c.depth_bounds_test_supported && c.isolated_mmu && c.wave_ops_supported)
  t.eq!(c.root_signature_highest_version, caps.D3D_ROOT_SIGNATURE_VERSION_1_1)
  assert(caps.deferred_tiers_disabled?(
    c.raytracing_tier, c.mesh_shader_tier, c.variable_shading_rate_tier,
    c.sampler_feedback_tier, c.tiled_resources_tier, c.rovs_supported
  ))

  # Total DXGI <-> VkFormat checks (RGBA8, BGRA8, sRGB, _TYPELESS, Depth, BC1..BC7, NV12, P010)
  t.eq!(caps.dxgi_format_to_vk(28_u32), 37_u32)
  t.eq!(caps.vk_format_to_dxgi(37_u32), 28_u32)
  t.eq!(caps.dxgi_format_to_vk(27_u32), 37_u32) # R8G8B8A8_TYPELESS
  assert(caps.dxgi_format_is_typeless?(27_u32))
  t.eq!(caps.dxgi_format_to_vk(87_u32), 44_u32)
  t.eq!(caps.dxgi_format_to_vk(98_u32), 145_u32) # BC7_UNORM
  t.eq!(caps.dxgi_format_to_vk(103_u32), 1000156003_u32) # NV12
  t.eq!(caps.dxgi_format_to_vk(104_u32), 1000156013_u32) # P010
  t.eq!(caps.dxgi_format_to_vk(9999_u32), 0_u32)
  assert(caps.dxgi_format_support_flags(28_u32) != 0_u32)
  t.eq!(caps.dxgi_format_support_flags(9999_u32), 0_u32)

  # 256B row pitch & 512B placement alignment on odd dimensions (1366x768) & BC7 (13x17)
  fp1 = caps.compute_copyable_footprint(13_u64, 1366_u64, 768_u64, 1_u64, 28_u32)
  t.eq!(fp1.offset, 512_u64)
  t.eq!(fp1.row_pitch, 5632_u64) # align_up_256(1366 * 4 = 5464) = 5632
  t.eq!(fp1.row_pitch % 256_u64, 0_u64)
  t.eq!(fp1.next_placement_offset % 512_u64, 0_u64)

  fp_bc7 = caps.compute_copyable_footprint(0_u64, 13_u64, 17_u64, 2_u64, 98_u32)
  t.eq!(fp_bc7.num_rows, 5_u64) # ceil(17 / 4) = 5 blocks
  t.eq!(fp_bc7.row_pitch, 256_u64)
  t.eq!(fp_bc7.total_bytes, 2560_u64)
  t.eq!(caps.d3d12_subresource_index_4mip(2_u32, 3_u32), 14_u32)
end

def test_umd12_03_gpuva_avl_tree_and_4set_descriptors
  tree = gva.gpuva_tree_new
  assert(tree.bda_forbidden)

  # Insert 64 ascending intervals -> AVL rotations MUST keep height O(log N) <= 8!
  i: UInt64 = 0_u64
  while i < 64_u64
    base = 0x1000_0000_u64 + i * 0x20000_u64
    rc = gva.gpuva_insert!(mut tree, base, 0x10000_u64, 0x5000_u64 + i, 1_u32, 0_u32)
    t.eq!(rc, gva.GPUVA_ERR_OK)
    i += 1_u64
  end
  t.eq!(tree.count, 64_i32)
  h = gva.gpuva_tree_height(tree)
  assert(h >= 6_i32 && h <= 8_i32)
  t.eq!(gva.gpuva_avl_height(3_i32, 2_i32), 4_i32)
  assert(gva.gpuva_avl_balanced?(3_i32, 2_i32))
  assert(!gva.gpuva_avl_balanced?(4_i32, 1_i32))

  # Overlap rejection
  t.eq!(gva.gpuva_insert!(mut tree, 0x1000_8000_u64, 4096_u64, 999_u64, 1_u32, 0_u32), gva.GPUVA_ERR_OVERLAP)

  # Interior lookup + remaining range bounds check
  res = gva.gpuva_resolve(tree, 0x1000_0000_u64 + 42_u64 * 0x20000_u64 + 4096_u64, 1024_u64)
  assert(res.found)
  t.eq!(res.vk_buffer, 0x5000_u64 + 42_u64)
  t.eq!(res.offset, 4096_u64)
  t.eq!(res.remaining_range, 0x10000_u64 - 4096_u64)

  # Requesting more bytes than remaining_range MUST fail safely
  oob = gva.gpuva_resolve(tree, 0x1000_0000_u64 + 42_u64 * 0x20000_u64 + 0xF000_u64, 8192_u64)
  assert(!oob.found)

  # Remove and re-query
  t.eq!(gva.gpuva_remove!(mut tree, 0x1000_0000_u64 + 42_u64 * 0x20000_u64), gva.GPUVA_ERR_OK)
  assert(!gva.gpuva_resolve(tree, 0x1000_0000_u64 + 42_u64 * 0x20000_u64 + 64_u64, 16_u64).found)

  # 4-set descriptors & CPU-only heaps (0 host RPCs)
  cpu_heap = desc.descriptor_heap_create(1_u32, desc.HEAP_TYPE_CBV_SRV_UAV, 32_u32, false)
  t.eq!(cpu_heap.host_rpc_count, 0_u32)
  gpu_heap = desc.descriptor_heap_create(2_u32, desc.HEAP_TYPE_CBV_SRV_UAV, 32_u32, true)
  t.eq!(gpu_heap.target_vk_set, desc.SET_BINDLESS_CBV_SRV_UAV)
  t.eq!(gpu_heap.vk_binding_flags, desc.SET0_BINDLESS_FLAGS)
  assert(desc.descriptor_heap_capacity_valid?(desc.HEAP_TYPE_SAMPLER, 2048_u32, true))
  assert(!desc.descriptor_heap_capacity_valid?(desc.HEAP_TYPE_SAMPLER, 2049_u32, true))
  assert(!desc.descriptor_heap_capacity_valid?(desc.HEAP_TYPE_RTV, 16_u32, true))

  # CopyDescriptorsSimple bounds & data fidelity
  ent = desc.DescriptorEntry.new(kind: desc.DESC_KIND_SRV, resource_id: 7_u32, vk_handle: 0xAA_u64, offset_bytes: 0_u64, range_bytes: 256_u64, dxgi_format: 28_u32)
  assert(desc.write_descriptor!(mut cpu_heap, 2_u32, ent))
  assert(desc.copy_descriptors_simple!(mut gpu_heap, 5_u32, cpu_heap, 2_u32, 1_u32))
  t.eq!(gpu_heap.entries[5].vk_handle, 0xAA_u64)
  assert(!desc.copy_descriptors_simple!(mut gpu_heap, 30_u32, cpu_heap, 0_u32, 8_u32))

  # Root signature 64-DWORD budget + Push-UBO spill + Set 2 inline root push_descriptor
  rs = desc.root_signature_new
  assert(desc.root_signature_add_param!(mut rs, desc.ROOT_PARAM_32BIT_CONSTANTS, 0_u32, 32_u32))
  t.eq!(rs.inline_push_bytes, 128_u32)
  t.eq!(rs.spill_ubo_bytes, 0_u32)
  assert(desc.root_signature_add_param!(mut rs, desc.ROOT_PARAM_CBV, 0_u32, 0_u32))
  t.eq!(rs.total_dwords, 34_u32)
  t.eq!(rs.spill_ubo_bytes, 8_u32)
  assert(!desc.root_signature_add_param!(mut rs, desc.ROOT_PARAM_32BIT_CONSTANTS, 0_u32, 31_u32)) # 34+31=65 > 64

  upd = desc.resolve_inline_root_view(rs, tree, 1_u32, 0x1000_0000_u64 + 512_u64)
  assert(upd.valid)
  t.eq!(upd.set_index, desc.SET_INLINE_ROOT_PUSH_DESC)
  t.eq!(upd.vk_buffer, 0x5000_u64)
  t.eq!(upd.offset, 512_u64)
end

def test_umd12_04_device_cmdlist_barriers_and_queue
  dev = devf.device_state_new(7_u32)
  hid = devf.device_create_heap!(mut dev, devf.D3D12_HEAP_TYPE_DEFAULT, 16_777_216_u64, 65536_u64, false)
  assert(hid > 0_u32)
  buf_id = devf.device_create_resource!(mut dev, hid, devf.RES_DIM_BUFFER, 65536_u64, 1_u32, 1_u32, 1_u32, 0_u32, 1_u32, 0_u32, 0_u64)
  assert(buf_id > 0_u32)
  assert(devf.device_get_resource_zero_init_pending?(dev, buf_id))
  buf_va = devf.device_get_resource_gpu_va(dev, buf_id)
  assert(buf_va >= gva.GPUVA_MIN_VALID_ADDR)

  # _0075 pipeline stream subobjects -> VK_KHR_dynamic_rendering PSO
  types: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  vals: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  types[0] = devf.PSO_SUBOBJ_ROOT_SIG; vals[0] = 1_u32
  types[1] = devf.PSO_SUBOBJ_VS; vals[1] = 101_u32
  types[2] = devf.PSO_SUBOBJ_PS; vals[2] = 102_u32
  types[3] = devf.PSO_SUBOBJ_RTV_FORMATS; vals[3] = 28_u32
  types[4] = devf.PSO_SUBOBJ_DSV_FORMAT; vals[4] = 45_u32
  pso_id = devf.device_create_pso_from_stream_0075!(mut dev, types, vals, 5_u32)
  assert(pso_id > 0_u32)
  assert(devf.pso_stream_step_valid?(0_u64, 16_u64, 64_u64))
  assert(!devf.pso_stream_step_valid?(60_u64, 16_u64, 64_u64))
  qheap_id = devf.device_create_query_heap!(mut dev, devf.QUERY_HEAP_TIMESTAMP, 64_u32)
  assert(qheap_id > 0_u32)
  csig_id = devf.device_create_command_signature!(mut dev, 16_u32, 1_u32, 1_u32)
  assert(csig_id > 0_u32)

  # Implicit COMMON promotion/decay rules
  assert(br.can_implicitly_promote_from_common?(true, false, br.STATE_RENDER_TARGET))
  assert(!br.can_implicitly_promote_from_common?(false, false, br.STATE_RENDER_TARGET))
  assert(br.must_decay_to_common?(false, false, true, false))
  assert(!br.must_decay_to_common?(false, false, true, true))

  # Build root signature for inline root view test
  rs_cl = desc.root_signature_new
  assert(desc.root_signature_add_param!(mut rs_cl, desc.ROOT_PARAM_CBV, 0_u32, 0_u32))

  # Command list recording (3D + split barriers + dynamic rendering + copy/compute/bundle/indirect)
  cl3d = cl.command_list_new(1_u32, cl.CMD_LIST_TYPE_DIRECT, 10_u32)
  assert(cl.cmd_set_pipeline_state!(mut cl3d, pso_id))
  assert(cl.cmd_set_descriptor_heaps!(mut cl3d, 1_u32, 2_u32))
  assert(cl.cmd_set_root_signature!(mut cl3d, false, 1_u32))
  assert(cl.cmd_set_root_signature!(mut cl3d, true, 1_u32))
  assert(cl.cmd_set_inline_root_view!(mut cl3d, rs_cl, dev.gpuva_tree, 0_u32, buf_va))
  assert(cl.cmd_set_root_32bit_constants!(mut cl3d, 0_u32, 4_u32, 0_u32))
  b_beg = cl.cmd_resource_barrier!(mut cl3d, br.BARRIER_TYPE_TRANSITION, br.BARRIER_FLAG_BEGIN_ONLY, buf_id, 0_u32, br.STATE_COMMON, br.STATE_RENDER_TARGET)
  assert(b_beg.valid && b_beg.is_deferred_split_begin && b_beg.new_layout != br.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
  # Double BEGIN_ONLY rejected
  assert(!cl.cmd_resource_barrier!(mut cl3d, br.BARRIER_TYPE_TRANSITION, br.BARRIER_FLAG_BEGIN_ONLY, buf_id, 0_u32, br.STATE_COMMON, br.STATE_RENDER_TARGET).valid)
  b_end = cl.cmd_resource_barrier!(mut cl3d, br.BARRIER_TYPE_TRANSITION, br.BARRIER_FLAG_END_ONLY, buf_id, 0_u32, br.STATE_COMMON, br.STATE_RENDER_TARGET)
  assert(b_end.valid)

  assert(cl.cmd_begin_render_pass!(mut cl3d, 1_u32, true, 1_u32, 1920_u32, 1080_u32))
  assert(cl.cmd_clear_rtv!(mut cl3d, 1_u32))
  assert(cl.cmd_clear_dsv!(mut cl3d, 1_u32, 1_u32))
  assert(cl.cmd_clear_uav!(mut cl3d, 1_u32))
  assert(cl.cmd_set_predication!(mut cl3d, true, buf_id))
  assert(cl.cmd_draw_instanced!(mut cl3d, 3_u32, 1_u32, 0_u32))
  assert(cl.cmd_draw_indexed_instanced!(mut cl3d, 6_u32, 1_u32, 0_u32))
  assert(cl.cmd_execute_indirect!(mut cl3d, dev.gpuva_tree, csig_id, 4_u32, buf_va))
  assert(cl.cmd_execute_bundle!(mut cl3d, 99_u32))
  assert(cl.cmd_end_render_pass!(mut cl3d))
  assert(cl.cmd_copy_buffer_region!(mut cl3d, buf_id, buf_id, 4096_u64))
  assert(cl.cmd_copy_texture_region!(mut cl3d, buf_id, buf_id, 1024_u64))
  assert(cl.cmd_resolve_subresource!(mut cl3d, buf_id, buf_id, 28_u32))
  t.eq!(cl.cmd_list_close!(mut cl3d), abi.S_OK)

  cl_copy = cl.command_list_new(2_u32, cl.CMD_LIST_TYPE_COPY, 10_u32)
  assert(!cl.cmd_draw_instanced!(mut cl_copy, 3_u32, 1_u32, 0_u32))
  assert(!cl.cmd_dispatch!(mut cl_copy, 1_u32, 1_u32, 1_u32))

  # Queue execution -> COHERENT_SHM flush + OP_VK_QUEUE_SUBMIT2 + valid 48B HeliosDmaPrivateData
  q = cl.command_queue_new(1_u32, cl.CMD_LIST_TYPE_DIRECT, 7_u32, 0x9001_u64, 325_u32)
  pkt = cl.queue_execute_command_list!(mut q, cl3d)
  assert(pkt.ok)
  t.eq!(pkt.wire_opcode, abi.OP_VK_QUEUE_SUBMIT2)
  t.eq!(pkt.flushed_shm_bytes, 5120_u64)
  assert(abi.dma_private_data_valid?(pkt.dma_token.magic, pkt.dma_token.version, pkt.dma_token.opcode, pkt.dma_token.sync_slot))
  t.eq!(cl.queue_get_timestamp_frequency(q), cl.HELIOS_TIMESTAMP_FREQ_HZ)
  cal = cl.queue_get_clock_calibration(q, 50000_u64)
  assert(cal.gpu_timestamp >= cal.cpu_timestamp)
  assert(cl.cmd_list_reset!(mut cl3d, 11_u32, pso_id))
  assert(devf.device_destroy_resource!(mut dev, buf_id))
end

def test_umd12_05_monitored_fences_shared_nt_and_dxgi161
  fence = sdx.monitored_fence_new(1_u32, 330_u32, 0x8001_u64, 0_u64, true)
  assert(sdx.monitored_fence_slot_valid?(fence.sync_slot))
  t.eq!(sdx.fence_export_shared_sync!(mut fence, 0xFACE_u64), abi.OP_VK_EXPORT_SHARED_SYNC)
  assert(!sdx.fence_set_event_on_completion!(mut fence, 5_u64))
  assert(fence.event_armed)
  t.eq!(sdx.fence_signal_cpu!(mut fence, 5_u64), abi.S_OK)
  assert(!fence.event_armed)
  t.eq!(sdx.fence_get_completed_value(fence), 5_u64)
  assert(sdx.fence_set_event_on_completion!(mut fence, 5_u64))
  t.eq!(sdx.fence_signal_cpu!(mut fence, 4_u64), abi.E_INVALIDARG) # non-monotonic rejected
  gpu_tok = sdx.fence_signal_gpu!(mut fence, 6_u64)
  assert(abi.dma_private_data_valid?(gpu_tok.magic, gpu_tok.version, gpu_tok.opcode, gpu_tok.sync_slot))
  t.eq!(sdx.fence_import_shared_sync!(mut fence, 0xBEEF_u64), abi.OP_VK_IMPORT_SHARED_SYNC)

  # OpenHeapAndResource via 64B HeliosUmdPrivateDriverData (0x0161)
  dev = devf.device_state_new(9_u32)
  priv = abi.HeliosUmdPrivateDriverData.new(
    magic: abi.HELIOS_UMD_PRIVATE_DATA_MAGIC, version: abi.HELIOS_UMD_PRIVATE_DATA_VERSION,
    global_surf_id: 0x1234_5678_u64, width: 1920_u32, height: 1080_u32, depth_or_layers: 1_u32,
    mip_levels: 1_u32, dxgi_format: 87_u32, vk_format: 44_u32, pitch: 7680_u32,
    sample_count: 1_u32, flags: abi.UMD_ALLOC_FLAG_SHARED | abi.UMD_ALLOC_FLAG_NT_HANDLE,
    usage_flags: 0_u32, allocation_size: 8_294_400_u64
  )
  opened = sdx.open_shared_heap_and_resource!(mut dev, priv)
  t.eq!(opened.hr, abi.S_OK)
  t.eq!(opened.wire_opcode, abi.OP_VK_IMPORT_SHARED_SURFACE)
  assert(!devf.device_get_resource_zero_init_pending?(dev, opened.resource_id))

  # Separate DXGI 1.6.1 DDI base functions (NEVER emitting OP_WSI_PRESENT!)
  dxgi = sdx.dxgi161_state_new
  q = cl.command_queue_new(2_u32, cl.CMD_LIST_TYPE_DIRECT, 9_u32, 0x9002_u64, 331_u32)
  pres = sdx.dxgi_present1!(mut dxgi, mut q, 0x1234_5678_u64, 1_u32, false, true)
  t.eq!(pres.hr, abi.S_OK)
  assert(pres.wire_opcode != abi.OP_WSI_PRESENT_FORBIDDEN)
  t.eq!(pres.dma_token.opcode, abi.DMA_OP_PRESENT_PRIMARY)
  t.eq!(dxgi.mpo_present_count, 1_u64)

  t.eq!(sdx.dxgi_blt!(mut dxgi, 1_u32, 2_u32), abi.S_OK)
  bufs: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
  bufs[0] = 10_u64; bufs[1] = 20_u64; bufs[2] = 30_u64
  t.eq!(sdx.dxgi_rotate_resource_identities!(mut dxgi, mut bufs, 3_u32), abi.S_OK)
  t.eq!(bufs[0], 20_u64)
  t.eq!(bufs[2], 10_u64)
  t.eq!(sdx.dxgi_resolve_shared_resource!(mut dxgi, 0x1234_5678_u64), abi.OP_VK_SYNC_SHARED_SURFACE)
  t.eq!(sdx.dxgi_offer_resources1!(mut dxgi, 2_u32), abi.S_OK)
  t.eq!(sdx.dxgi_reclaim_resources1!(mut dxgi, 2_u32), sdx.DXGI_OFFER_NOT_DISCARDED)
  t.eq!(sdx.dxgi_trim_residency_set!(mut dxgi), abi.S_OK)
end

def test_prng_fuzzer_adversarial_inputs
  seed: UInt64 = 0x9E37_79B9_7F4A_7C15_u64
  tree = gva.gpuva_tree_new
  rs = desc.root_signature_new
  iter: Int64 = 0
  while iter < 1500
    seed = xorshift64(seed)
    r0 = (seed & 0xFFFF_FFFF_u64).to_u32
    r1 = (seed >> 32_u64).to_u32

    # 1. Fuzz D3D12_RESOURCE_STATES -> VkImageLayout (NEVER PRESENT_SRC_KHR!)
    vk_l = br.d3d12_state_to_vk_image_layout(r0)
    assert(vk_l != br.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)

    # 2. Fuzz malformed barriers
    _ = br.translate_resource_barrier(r0 & 7_u32, r1 & 7_u32, 1_u32, 0_u32, r0, r1, (r0 & 1_u32) == 1_u32)

    # 3. Fuzz TableSize validation (never accepts truncated size)
    tt = r0 & 15_u32
    ps = if (r1 & 1_u32) == 0_u32 then 8_u64 else 4_u64 end
    sz = (r1 & 0x3FF_u32).to_u64
    ok = adp.validate_ddi_table_fill_request(tt, abi.D3D12DDI_BUILD_0084, ps, sz)
    if ok
      assert(sz >= adp.expected_ddi_table_bytes(tt, abi.D3D12DDI_BUILD_0084, ps))
    end

    # 4. Fuzz root signature additions (budget NEVER exceeds 64 DWORDs!)
    _ = desc.root_signature_add_param!(mut rs, r0 & 7_u32, 0_u32, r1 & 127_u32)
    assert(rs.total_dwords <= desc.MAX_ROOT_SIGNATURE_DWORDS)
    assert(rs.inline_push_bytes <= desc.MAX_PUSH_CONSTANT_BYTES)

    # 5. Fuzz GPUVA insert/resolve/remove
    base = 0x2000_0000_u64 + ((r0 & 255_u32).to_u64 * 0x10000_u64)
    if (r1 & 3_u32) == 0_u32
      _ = gva.gpuva_insert!(mut tree, base, 0x8000_u64, base | 1_u64, 1_u32, 0_u32)
    elsif (r1 & 3_u32) == 1_u32
      _ = gva.gpuva_remove!(mut tree, base)
    else
      q = gva.gpuva_resolve(tree, base + (r1 & 0x7FFF_u32).to_u64, 64_u64)
      if q.found
        assert(q.offset + q.remaining_range == q.size)
        assert(q.remaining_range >= 64_u64)
      end
    end

    # 6. Fuzz total DXGI format lookup (never panics)
    _ = caps.dxgi_format_to_vk(r0 & 255_u32)
    iter += 1
  end
end

def main
  test_umd12_01_adapter_and_strict_table_size
  test_umd12_02_caps_formats_and_copyable_footprints
  test_umd12_03_gpuva_avl_tree_and_4set_descriptors
  test_umd12_04_device_cmdlist_barriers_and_queue
  test_umd12_05_monitored_fences_shared_nt_and_dxgi161
  test_prng_fuzzer_adversarial_inputs
end
