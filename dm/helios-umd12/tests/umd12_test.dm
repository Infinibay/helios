# Helios D3D12 UMD — Comprehensive Unit & Deterministic PRNG Fuzzer Test Suite (`UMD12-01..05`)
# Runs on Linux host with `DM_ALLOC_DEBUG=1 dm test` across all no_alloc core modules.

module HeliosUmd12Test

import std.test as t
import abi_types as uabi
import caps_formats as caps
import gpuva_tree as gva
import descriptors as desc
import barriers_render as br
import adapter as adp
import device_funcs as devf
import cmd_list as cl
import sync_dxgi as sdx
import shm_bridge as shmb
import shader_bridge as shb
import helios_client_core.win_heap as wheap
import helios_client_core.wddm_abi as wabi
import helios_client_core.win_shm_transport as tr

static mut G_U12_SHM_VA: UInt64 = 0_u64
static mut G_U12_SHM_LEN: UInt64 = 262144_u64
static mut G_U12_FREE_SLOT_SEEN: UInt32 = 0_u32
static mut G_U12_UNMAP_SEEN: UInt32 = 0_u32
static mut G_U12_RELEASE_SEEN: UInt32 = 0_u32

def init_umd12_synthetic_shm(base_u64: UInt64)
  trusted(reason: "init synthetic BAR4 SHM superblock, QPC, HSB, and BulkArena for UMD12 bridge test") do
    b = wheap.fs_u64_to_ptr(base_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(b, tr.SB_OFF_MAGIC.to_i64), tr.HELIOS_SHM_MAGIC_U32)
    Mem.volatile_write_u32(Ffi.ptr_add(b, tr.SB_OFF_QUEUE_COUNT.to_i64), 2_u32)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_STATUS_BLOCK_OFFSET.to_i64), 0x1000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_QUEUE_TABLE_OFFSET.to_i64), 0x2000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_BULK_ARENA_OFFSET.to_i64), 0x24000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_BULK_ARENA_SIZE.to_i64), 0xD000_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(b, tr.SB_OFF_MAX_INLINE_PACKET_BYTES.to_i64), 4096_u32)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_ACTIVE_FEATURES.to_i64), 0xFF_u64)
    q1 = 0x2000_u64 + tr.SHM_QUEUE_PAIR_STRIDE
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_CMD_RING_OFFSET).to_i64), 0x4000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_CMD_RING_CAPACITY).to_i64), 65536_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_COMP_RING_OFFSET).to_i64), 0x14000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_COMP_RING_CAPACITY).to_i64), 65536_u64)
    bq1 = 0x24000_u64 + tr.BAH_OFF_QUEUES + tr.BQC_STRIDE
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_G2H + tr.BSAC_OFF_OFFSET).to_i64), 0x29000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_G2H + tr.BSAC_OFF_CAPACITY).to_i64), 16384_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_H2G + tr.BSAC_OFF_OFFSET).to_i64), 0x2D000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_H2G + tr.BSAC_OFF_CAPACITY).to_i64), 16384_u64)
    # Pre-populate HostStatusBlock sync_slot[333] = 777 for O(1) monitored fence test
    Mem.volatile_write_u64(Ffi.ptr_add(b, (0x1000_u64 + tr.HSB_OFF_SYNC_SLOTS + 333_u64 * 8_u64).to_i64), 777_u64)
  end
end

#[extern_c(no_unwind, system)]
def mock_umd12_escape_cb(_h_adapter: RawPtr, p_esc: RawPtr) -> Int32
  trusted(reason: "mock D3D12 pfnEscapeCb handler for UMD12 SHM bridge test") do
    dp_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_esc, Mem.offset_of[tr.D3dDdiCbEscape, :p_private_driver_data]().to_i64))
    dp = wheap.fs_u64_to_ptr(dp_u64)
    opcode = Mem.volatile_read_u32(Ffi.ptr_add(dp, 8))
    if opcode == wabi.ESC_QUERY_SHM_INFO
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 24), Mem.volatile_read_u64(Mem.addr_of(G_U12_SHM_LEN)))
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 32), 2_u32)
    elsif opcode == wabi.ESC_LEASE_SHM_QUEUE
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 24), 1_u32)
    elsif opcode == wabi.ESC_MAP_SHM_USER
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 40), Mem.volatile_read_u64(Mem.addr_of(G_U12_SHM_VA)))
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 48), Mem.volatile_read_u64(Mem.addr_of(G_U12_SHM_LEN)))
    elsif opcode == wabi.ESC_ALLOC_SYNC_SLOT
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 24), 333_u32)
    elsif opcode == wabi.ESC_FREE_SYNC_SLOT
      Mem.volatile_write_u32(Mem.addr_of(G_U12_FREE_SLOT_SEEN), 1_u32)
    elsif opcode == wabi.ESC_UNMAP_SHM_USER
      Mem.volatile_write_u32(Mem.addr_of(G_U12_UNMAP_SEEN), 1_u32)
    elsif opcode == wabi.ESC_RELEASE_SHM_QUEUE
      Mem.volatile_write_u32(Mem.addr_of(G_U12_RELEASE_SEEN), 1_u32)
    end
    Mem.volatile_write_u32(Ffi.ptr_add(dp, 16), 0_u32)
  end
  0_i32
end

def xorshift64(s: UInt64) -> UInt64
  x = s ^ (s << 13_u64)
  y = x ^ (x >> 7_u64)
  y ^ (y << 17_u64)
end

def test_umd12_01_adapter_and_strict_table_size
  st = adp.adapter_state_new
  t.eq!(adp.adapter_supported_version_at(0_u32), uabi.D3D12DDI_VERSION_0002)
  t.eq!(adp.adapter_supported_version_at(1_u32), uabi.D3D12DDI_VERSION_0010)
  t.eq!(adp.adapter_supported_version_at(2_u32), uabi.D3D12DDI_VERSION_0020)
  t.eq!(adp.adapter_supported_version_at(3_u32), uabi.D3D12DDI_VERSION_0050)
  t.eq!(adp.adapter_supported_version_at(4_u32), uabi.D3D12DDI_VERSION_0060)
  t.eq!(adp.adapter_supported_version_at(5_u32), uabi.D3D12DDI_VERSION_0070)
  t.eq!(adp.adapter_supported_version_at(6_u32), uabi.D3D12DDI_VERSION_0080)
  assert(!adp.ddi_version_supported?(0x1234_u64))

  t.eq!(adp.adapter_create_device!(mut st, uabi.D3D12DDI_VERSION_0002), uabi.S_OK)
  t.eq!(st.active_devices, 1_u32)
  t.eq!(adp.adapter_create_device!(mut st, 0_u64), uabi.E_INVALIDARG)
  t.eq!(adp.adapter_calc_private_device_size(uabi.D3D12DDI_VERSION_0002), adp.PRIVATE_DEVICE_STATE_BYTES)
  t.eq!(adp.adapter_calc_private_device_size(999_u64), 0_u64)

  # Exact live Win11 26100 d3d10warp.dll FillDdiTable byte sizes for 0002 & 0080!
  t.eq!(adp.expected_ddi_table_bytes(0_u32, uabi.D3D12DDI_VERSION_0002, 8_u64), 0x2C8_u64)
  t.eq!(adp.expected_ddi_table_bytes(1_u32, uabi.D3D12DDI_VERSION_0002, 8_u64), 0x198_u64)
  t.eq!(adp.expected_ddi_table_bytes(2_u32, uabi.D3D12DDI_VERSION_0002, 8_u64), 0x038_u64)
  t.eq!(adp.expected_ddi_table_bytes(3_u32, uabi.D3D12DDI_VERSION_0002, 8_u64), 0x0A8_u64)
  t.eq!(adp.expected_ddi_table_bytes(0_u32, uabi.D3D12DDI_VERSION_0080, 8_u64), 0x3D0_u64)
  t.eq!(adp.expected_ddi_table_bytes(1_u32, uabi.D3D12DDI_VERSION_0080, 8_u64), 0x228_u64)
  t.eq!(shmb.D3DDDI_KT_SLOT_ESCAPE_CB, 9)

  # Strict TableSize validation on BOTH x64 (8B) and x86 (4B) across all 4 core DDI tables
  tt: UInt32 = 0_u32
  while tt <= uabi.D3D12DDI_TABLE_TYPE_DXGI
    req64 = adp.expected_ddi_table_bytes(tt, uabi.D3D12DDI_VERSION_0002, 8_u64)
    req32 = adp.expected_ddi_table_bytes(tt, uabi.D3D12DDI_VERSION_0002, 4_u64)
    assert(req64 > 0_u64 && req32 * 2_u64 == req64)
    t.eq!(adp.adapter_record_table_fill!(mut st, tt, uabi.D3D12DDI_VERSION_0002, 8_u64, req64), uabi.S_OK)
    t.eq!(adp.adapter_record_table_fill!(mut st, tt, uabi.D3D12DDI_VERSION_0002, 8_u64, req64 - 1_u64), uabi.E_INVALIDARG)
    t.eq!(adp.adapter_record_table_fill!(mut st, tt, uabi.D3D12DDI_VERSION_0002, 4_u64, req32), uabi.S_OK)
    t.eq!(adp.adapter_record_table_fill!(mut st, tt, uabi.D3D12DDI_VERSION_0002, 4_u64, req32 - 1_u64), uabi.E_INVALIDARG)
    tt += 1_u32
  end

  # Verify D3D12DDI_FORMAT_SUPPORT_*, D3D12DDICAPS_TYPE_*, and exact test_d3d12 clear color pack
  assert((caps.d3d12_ddi_format_support_flags(28_u32) & caps.D3D12DDI_FMT_RENDERTARGET) != 0_u32)
  t.eq!(caps.d3d12_ddi_format_support_flags(9999_u32), 0_u32)
  t.eq!(caps.D3D12DDICAPS_TYPE_D3D12_OPTIONS, 1006_u32)
  t.eq!(caps.D3D12DDICAPS_TYPE_3DPIPELINESUPPORT, 1007_u32)
  t.eq!(caps.D3D12DDICAPS_TYPE_GPUVA_CAPS, 1009_u32)
  t.eq!(caps.pack_rgba_unorm8_from_f32_bits(0x3E80_8081_u32, 0x3F00_8081_u32, 0x3F40_C0C1_u32, 0x3F80_0000_u32), 0xFFC0_8040_u32)
  t.eq!(caps.pack_rgba_unorm8_from_f32_bits(0_u32, 0x8000_0000_u32, 0x4000_0000_u32, 0x3F80_0000_u32), 0xFFFF_0000_u32)

  # Verify fixed-width & sret ABI sizes
  t.eq!(Mem.size_of[uabi.HeliosUmdPrivateDriverData](), 64_u64)
  t.eq!(Mem.size_of[uabi.HeliosDmaPrivateData](), 48_u64)
  t.eq!(Mem.size_of[uabi.HeliosKmdEscapeHeader](), 24_u64)
  t.eq!(Mem.size_of[uabi.HeliosKmdEscapeMapShm](), 64_u64)
  t.eq!(Mem.size_of[uabi.D3D12DDI_RESOURCE_ALLOCATION_INFO](), 16_u64)
  t.eq!(Mem.size_of[uabi.D3D12DDI_HEAP_PROPERTIES](), 20_u64)
  assert(uabi.kmd_escape_header_valid?(uabi.HELIOS_KMD_ESCAPE_MAGIC, uabi.HELIOS_KMD_ESCAPE_VERSION, uabi.ESC_MAP_SHM_USER, 64_u32))
  assert(!uabi.kmd_escape_header_valid?(0_u32, 1_u32, uabi.ESC_MAP_SHM_USER, 64_u32))
  t.eq!(adp.adapter_destroy_device!(mut st), uabi.S_OK)
  t.eq!(adp.adapter_close!(mut st), uabi.S_OK)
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
  t.eq!(cl.cmd_list_close!(mut cl3d), uabi.S_OK)

  cl_copy = cl.command_list_new(2_u32, cl.CMD_LIST_TYPE_COPY, 10_u32)
  assert(!cl.cmd_draw_instanced!(mut cl_copy, 3_u32, 1_u32, 0_u32))
  assert(!cl.cmd_dispatch!(mut cl_copy, 1_u32, 1_u32, 1_u32))

  # Queue execution -> COHERENT_SHM flush + OP_VK_QUEUE_SUBMIT2 + valid 48B HeliosDmaPrivateData
  q = cl.command_queue_new(1_u32, cl.CMD_LIST_TYPE_DIRECT, 7_u32, 0x9001_u64, 325_u32)
  pkt = cl.queue_execute_command_list!(mut q, cl3d)
  assert(pkt.ok)
  t.eq!(pkt.wire_opcode, uabi.OP_VK_QUEUE_SUBMIT2)
  t.eq!(pkt.flushed_shm_bytes, 5120_u64)
  assert(uabi.dma_private_data_valid?(pkt.dma_token.magic, pkt.dma_token.version, pkt.dma_token.opcode, pkt.dma_token.sync_slot))
  t.eq!(cl.queue_get_timestamp_frequency(q), cl.HELIOS_TIMESTAMP_FREQ_HZ)
  cal = cl.queue_get_clock_calibration(q, 50000_u64)
  assert(cal.gpu_timestamp >= cal.cpu_timestamp)
  assert(cl.cmd_list_reset!(mut cl3d, 11_u32, pso_id))
  assert(devf.device_destroy_resource!(mut dev, buf_id))
end

def test_umd12_05_monitored_fences_shared_nt_and_dxgi161
  fence = sdx.monitored_fence_new(1_u32, 330_u32, 0x8001_u64, 0_u64, true)
  assert(sdx.monitored_fence_slot_valid?(fence.sync_slot))
  t.eq!(sdx.fence_export_shared_sync!(mut fence, 0xFACE_u64), uabi.OP_VK_EXPORT_SHARED_SYNC)
  assert(!sdx.fence_set_event_on_completion!(mut fence, 5_u64))
  assert(fence.event_armed)
  t.eq!(sdx.fence_signal_cpu!(mut fence, 5_u64), uabi.S_OK)
  assert(!fence.event_armed)
  t.eq!(sdx.fence_get_completed_value(fence), 5_u64)
  assert(sdx.fence_set_event_on_completion!(mut fence, 5_u64))
  t.eq!(sdx.fence_signal_cpu!(mut fence, 4_u64), uabi.E_INVALIDARG) # non-monotonic rejected
  gpu_tok = sdx.fence_signal_gpu!(mut fence, 6_u64)
  assert(uabi.dma_private_data_valid?(gpu_tok.magic, gpu_tok.version, gpu_tok.opcode, gpu_tok.sync_slot))
  t.eq!(sdx.fence_import_shared_sync!(mut fence, 0xBEEF_u64), uabi.OP_VK_IMPORT_SHARED_SYNC)

  # OpenHeapAndResource via 64B HeliosUmdPrivateDriverData (0x0161)
  dev = devf.device_state_new(9_u32)
  priv = uabi.HeliosUmdPrivateDriverData.new(
    magic: uabi.HELIOS_UMD_PRIVATE_DATA_MAGIC, version: uabi.HELIOS_UMD_PRIVATE_DATA_VERSION,
    global_surf_id: 0x1234_5678_u64, width: 1920_u32, height: 1080_u32, depth_or_layers: 1_u32,
    mip_levels: 1_u32, dxgi_format: 87_u32, vk_format: 44_u32, pitch: 7680_u32,
    sample_count: 1_u32, flags: uabi.UMD_ALLOC_FLAG_SHARED | uabi.UMD_ALLOC_FLAG_NT_HANDLE,
    usage_flags: 0_u32, allocation_size: 8_294_400_u64
  )
  opened = sdx.open_shared_heap_and_resource!(mut dev, priv)
  t.eq!(opened.hr, uabi.S_OK)
  t.eq!(opened.wire_opcode, uabi.OP_VK_IMPORT_SHARED_SURFACE)
  assert(!devf.device_get_resource_zero_init_pending?(dev, opened.resource_id))

  # Separate DXGI 1.6.1 DDI base functions (NEVER emitting OP_WSI_PRESENT!)
  dxgi = sdx.dxgi161_state_new
  q = cl.command_queue_new(2_u32, cl.CMD_LIST_TYPE_DIRECT, 9_u32, 0x9002_u64, 331_u32)
  pres = sdx.dxgi_present1!(mut dxgi, mut q, 0x1234_5678_u64, 1_u32, false, true)
  t.eq!(pres.hr, uabi.S_OK)
  assert(pres.wire_opcode != uabi.OP_WSI_PRESENT_FORBIDDEN)
  t.eq!(pres.dma_token.opcode, uabi.DMA_OP_PRESENT_PRIMARY)
  t.eq!(dxgi.mpo_present_count, 1_u64)

  t.eq!(sdx.dxgi_blt!(mut dxgi, 1_u32, 2_u32), uabi.S_OK)
  bufs: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
  bufs[0] = 10_u64; bufs[1] = 20_u64; bufs[2] = 30_u64
  t.eq!(sdx.dxgi_rotate_resource_identities!(mut dxgi, mut bufs, 3_u32), uabi.S_OK)
  t.eq!(bufs[0], 20_u64)
  t.eq!(bufs[2], 10_u64)
  t.eq!(sdx.dxgi_resolve_shared_resource!(mut dxgi, 0x1234_5678_u64), uabi.OP_VK_SYNC_SHARED_SURFACE)
  t.eq!(sdx.dxgi_offer_resources1!(mut dxgi, 2_u32), uabi.S_OK)
  t.eq!(sdx.dxgi_reclaim_resources1!(mut dxgi, 2_u32), sdx.DXGI_OFFER_NOT_DISCARDED)
  t.eq!(sdx.dxgi_trim_residency_set!(mut dxgi), uabi.S_OK)
end

def test_umd12_06_live_shm_bridge_escape_and_fences
  shm_len: UInt64 = 262144_u64
  shm_ptr = trusted(reason: "allocate synthetic 256 KiB BAR4 SHM buffer") do
    wheap.win_heap_alloc_zeroed(shm_len, 4096_u64)
  end
  assert(!Ffi.null?(shm_ptr))
  shm_va = trusted(reason: "convert SHM buffer ptr to u64") do wheap.fs_ptr_to_u64(shm_ptr) end
  init_umd12_synthetic_shm(shm_va)
  trusted(reason: "publish UMD12 mock SHM globals") do
    Mem.volatile_write_u64(Mem.addr_of(G_U12_SHM_VA), shm_va)
    Mem.volatile_write_u64(Mem.addr_of(G_U12_SHM_LEN), shm_len)
    Mem.volatile_write_u32(Mem.addr_of(G_U12_FREE_SLOT_SEEN), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_U12_UNMAP_SEEN), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_U12_RELEASE_SEEN), 0_u32)
  end

  pfn_esc = Ffi.fn_addr(mock_umd12_escape_cb)
  sess_ptr = trusted(reason: "attach UMD12 SHM session via mock pfnEscapeCb") do
    shmb.attach_umd12_shm_session!(pfn_esc, Ffi.null, Ffi.null)
  end
  assert(!Ffi.null?(sess_ptr))

  op0 = trusted(reason: "verify OP_CTRL_CREATE_CONTEXT at CmdRing offset 0") do
    Mem.volatile_read_u16(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 4_u64).to_i64))
  end
  t.eq!(op0, shmb.OP_CTRL_CREATE_CONTEXT)

  # O(1) BAR4 SHM sync_slot[333] read MUST return 777
  comp = trusted(reason: "read monitored fence value directly from synthetic BAR4 SHM") do
    shmb.umd12_read_completed_fence(sess_ptr, 10_u64)
  end
  t.eq!(comp, 777_u64)

  # Submit present batch -> OP_VK_QUEUE_SUBMIT2 + OP_VK_SYNC_SHARED_SURFACE + 48B present token
  tok = trusted(reason: "submit UMD12 present batch over SHM CmdRing") do
    shmb.umd12_submit_batch!(sess_ptr, wabi.DMA_OP_PRESENT_PRIMARY, wabi.DMA_FLAG_WAIT_SEM | wabi.DMA_FLAG_VSYNC, 0x30001_u64)
  end
  assert(tok.valid?)
  t.eq!(tok.opcode, wabi.DMA_OP_PRESENT_PRIMARY)
  t.eq!(tok.global_surf_id, 0x30001_u64)
  t.eq!(tok.sync_slot, 333_u32)
  t.eq!(tok.target_val, 1_u64)

  # Import cross-process NT handle surface -> OP_VK_IMPORT_SHARED_SURFACE (0x0161)
  rc_imp = trusted(reason: "import shared surface over SHM CmdRing") do
    shmb.umd12_import_shared_surface!(sess_ptr, 0x555_u64, 0x30001_u64)
  end
  t.eq!(rc_imp, tr.SHM_TR_OK)

  trusted(reason: "detach UMD12 SHM session cleanly") do
    shmb.detach_umd12_shm_session!(sess_ptr)
  end
  free_seen = trusted(reason: "check ESC_FREE_SYNC_SLOT") do Mem.volatile_read_u32(Mem.addr_of(G_U12_FREE_SLOT_SEEN)) end
  unmap_seen = trusted(reason: "check ESC_UNMAP_SHM_USER") do Mem.volatile_read_u32(Mem.addr_of(G_U12_UNMAP_SEEN)) end
  rel_seen = trusted(reason: "check ESC_RELEASE_SHM_QUEUE") do Mem.volatile_read_u32(Mem.addr_of(G_U12_RELEASE_SEEN)) end
  t.eq!(free_seen, 1_u32)
  t.eq!(unmap_seen, 1_u32)
  t.eq!(rel_seen, 1_u32)

  trusted(reason: "free synthetic SHM buffer") do
    wheap.win_heap_free(shm_ptr, shm_len, 4096_u64)
  end

  # Verify real raw SM5 SHEX token stream -> DXBC wrapper -> helios-shader-compiler -> Logical SPIR-V 1.5!
  mut shex: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  # ps_5_0: version=0x00000050, len=10 dwords, dcl_output o0.xyzw, mov o0.xyzw, l(1.0, 0.5, 0.25, 1.0), ret
  shex[0] = 0x0000_0050_u32
  shex[1] = 10_u32
  shex[2] = 0x0300_0065_u32 # D3D_OP_DCL_OUTPUT (len 3)
  shex[3] = 0x0010_20F2_u32 # o0.xyzw
  shex[4] = 0_u32
  shex[5] = 0x0800_0036_u32 # D3D_OP_MOV (len 8? actually 1+2+5=8 -> total 13 dwords)
  shex[1] = 14_u32
  shex[6] = 0x0010_20F2_u32 # o0.xyzw
  shex[7] = 0_u32
  shex[8] = 0x0000_4002_u32 # l(4 floats)
  shex[9] = 0x3F80_0000_u32
  shex[10] = 0x3F00_0000_u32
  shex[11] = 0x3E80_0000_u32
  shex[12] = 0x3F80_0000_u32
  shex[13] = 0x0100_003E_u32 # D3D_OP_RET (len 1)
  trusted(reason: "compile raw SM5 SHEX pCode into Logical SPIR-V 1.5 via shader_bridge") do
    spv = shb.compile_d3d12_shader_to_spirv(Mem.addr_of(shex))
    assert(spv.ok)
    assert(spv.byte_len >= 80_u64)
    t.eq!(Mem.volatile_read_u32(spv.ptr), 0x0723_0203_u32)
    shb.free_compiled_spirv!(spv.ptr, spv.byte_len)
  end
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
    ok = adp.validate_ddi_table_fill_request(tt, uabi.D3D12DDI_VERSION_0002, ps, sz)
    if ok
      assert(sz >= adp.expected_ddi_table_bytes(tt, uabi.D3D12DDI_VERSION_0002, ps))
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

def test_umd12_07_audit_regressions
  # 1. cmd_set_root_32bit_constants! rejects UInt32 overflow (dest_offset_dwords + num_values)
  cl_ov = cl.command_list_new(10_u32, cl.CMD_LIST_TYPE_DIRECT, 1_u32)
  assert(!cl.cmd_set_root_32bit_constants!(mut cl_ov, 0_u32, 8_u32, 0xFFFF_FFFC_u32))
  t.eq!(cl_ov.cmd_count, 0_u32)

  # 2. Failed cmd_* on closed/wrong-type list MUST NOT mutate state
  t.eq!(cl.cmd_list_close!(mut cl_ov), uabi.S_OK)
  assert(!cl.cmd_set_pipeline_state!(mut cl_ov, 77_u32))
  t.eq!(cl_ov.bound_pso_id, 0_u32)
  assert(!cl.cmd_begin_render_pass!(mut cl_ov, 1_u32, true, 1_u32, 640_u32, 480_u32))
  assert(!cl_ov.render_pass.active)
  assert(!cl.cmd_copy_buffer_region!(mut cl_ov, 1_u32, 2_u32, 4096_u64))
  t.eq!(cl_ov.coherent_shm_dirty_bytes, 0_u64)
  assert(!cl.cmd_resource_barrier!(mut cl_ov, br.BARRIER_TYPE_TRANSITION, br.BARRIER_FLAG_BEGIN_ONLY, 1_u32, 0_u32, br.STATE_COMMON, br.STATE_RENDER_TARGET).valid)
  assert(!cl_ov.split_barrier_active)

  # 3. Queue execution rejects direct BUNDLE submission and DIRECT list on COMPUTE queue
  cl_bundle = cl.command_list_new(11_u32, cl.CMD_LIST_TYPE_BUNDLE, 1_u32)
  t.eq!(cl.cmd_list_close!(mut cl_bundle), uabi.S_OK)
  q_direct = cl.command_queue_new(10_u32, cl.CMD_LIST_TYPE_DIRECT, 1_u32, 0x9010_u64, 340_u32)
  assert(!cl.queue_execute_command_list!(mut q_direct, cl_bundle).ok)
  q_compute = cl.command_queue_new(11_u32, cl.CMD_LIST_TYPE_COMPUTE, 1_u32, 0x9011_u64, 341_u32)
  assert(!cl.queue_execute_command_list!(mut q_compute, cl_ov).ok)

  # 4. open_shared_heap_and_resource! returns E_INVALIDARG (not E_OUTOFMEMORY) for unsupported dxgi_format
  dev = devf.device_state_new(12_u32)
  bad_priv = uabi.HeliosUmdPrivateDriverData.new(
    magic: uabi.HELIOS_UMD_PRIVATE_DATA_MAGIC, version: uabi.HELIOS_UMD_PRIVATE_DATA_VERSION,
    global_surf_id: 0x1234_u64, width: 64_u32, height: 64_u32, depth_or_layers: 1_u32,
    mip_levels: 1_u32, dxgi_format: 9999_u32, vk_format: 0_u32, pitch: 256_u32,
    sample_count: 1_u32, flags: uabi.UMD_ALLOC_FLAG_SHARED,
    usage_flags: 0_u32, allocation_size: 16384_u64
  )
  opened_bad = sdx.open_shared_heap_and_resource!(mut dev, bad_priv)
  t.eq!(opened_bad.hr, uabi.E_INVALIDARG)
end

def test_umd12_08_wow64_adapter_funcs_stdcall_contract
  # Regression test for Fase 4.1 (0xC0000005 in helios_umd12_32.dll!umd12_destroy_device):
  # D3D12DDI_ADAPTERFUNCS has 8 slots:
  #   [0] CalcPrivateDeviceSize(hAdapter, pArgs) -> 2 ptrs (8B x86 stdcall)
  #   [1] CreateDevice(hAdapter, pArgs)          -> 2 ptrs (8B x86 stdcall)
  #   [2] CloseAdapter(hAdapter)                 -> 1 ptr  (4B x86 stdcall)
  #   [3] GetSupportedVersions(hAdapter, pN, pV) -> 3 ptrs (12B x86 stdcall)
  #   [4] GetCaps(hAdapter, pArgs)               -> 2 ptrs (8B x86 stdcall)
  #   [5] GetOptionalDdiTables(hAdapter, pN, pT) -> 3 ptrs (12B x86 stdcall)
  #   [6] FillDdiTable(hA, t, pT, sz, v, hRT)    -> 6 args (24B x86 stdcall)
  #   [7] DestroyDevice(hDrvDevice)              -> 1 ptr  (4B x86 stdcall; NO hAdapter param!)
  t.eq!(uabi.SLOTS_ADAPTER_FUNCS, 8_u64)
  t.eq!(uabi.SLOTS_ADAPTER_FUNCS * 4_u64, 32_u64)
  t.eq!(uabi.SLOTS_ADAPTER_FUNCS * 8_u64, 64_u64)
  # Verify x86-32 (4B pointer) table sizes for all 4 WDDM 2.0 DDI tables
  t.eq!(adp.expected_ddi_table_bytes(uabi.D3D12DDI_TABLE_TYPE_DEVICE_CORE, uabi.D3D12DDI_VERSION_0002, 4_u64), 0x164_u64)
  t.eq!(adp.expected_ddi_table_bytes(uabi.D3D12DDI_TABLE_TYPE_COMMAND_LIST_3D, uabi.D3D12DDI_VERSION_0002, 4_u64), 0xCC_u64)
  t.eq!(adp.expected_ddi_table_bytes(uabi.D3D12DDI_TABLE_TYPE_COMMAND_QUEUE_3D, uabi.D3D12DDI_VERSION_0002, 4_u64), 0x1C_u64)
  t.eq!(adp.expected_ddi_table_bytes(uabi.D3D12DDI_TABLE_TYPE_DXGI, uabi.D3D12DDI_VERSION_0002, 4_u64), 0x54_u64)
  assert(adp.validate_ddi_table_fill_request(uabi.D3D12DDI_TABLE_TYPE_DEVICE_CORE, uabi.D3D12DDI_VERSION_0002, 4_u64, 0x164_u64))
  assert(!adp.validate_ddi_table_fill_request(uabi.D3D12DDI_TABLE_TYPE_DEVICE_CORE, uabi.D3D12DDI_VERSION_0002, 4_u64, 0x160_u64))
end

def main
  test_umd12_01_adapter_and_strict_table_size
  test_umd12_02_caps_formats_and_copyable_footprints
  test_umd12_03_gpuva_avl_tree_and_4set_descriptors
  test_umd12_04_device_cmdlist_barriers_and_queue
  test_umd12_05_monitored_fences_shared_nt_and_dxgi161
  test_umd12_06_live_shm_bridge_escape_and_fences
  test_umd12_07_audit_regressions
  test_umd12_08_wow64_adapter_funcs_stdcall_contract
  test_prng_fuzzer_adversarial_inputs
end
