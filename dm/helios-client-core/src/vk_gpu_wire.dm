# Helios Client Core — Freestanding DXVK-Wire Encoders, Snapshot Parser & Pipeline Specs (`no_alloc`)
# Owns:    WireBuf, Vulkan constants, VkMemReqs, VkGfxPipelineDynSpec, PhysicalDeviceSnapshot parser,
#          and exact DXVK 2.6+ wire encoders matching helios-host/src/vk_dxvk_*.dm byte-for-byte
# Flow:    vk_gpu_client -> vk_gpu_wire -> win_shm_transport -> helios-host (dxvk_proto_mode)
# Failure: WireBuf clamps/flags overflow cleanly without out-of-bounds writes; verified framing contracts
# Debug:   Byte-parity tested against live helios-host RTX A5000 in tests/

module HeliosClientVkGpuWire
no_alloc

import win_heap as wheap

# ============================================================================
# 1. Canonical Helios DXVK-Wire Opcodes & Vulkan 1.3 Constants
# ============================================================================

pub const OP_CTRL_CREATE_CONTEXT: UInt16 = 0x0004_u16
pub const OP_CTRL_DESTROY_CONTEXT: UInt16 = 0x0005_u16

pub const OP_VK_CREATE_DEVICE: UInt16 = 0x0105_u16
pub const OP_VK_DESTROY_DEVICE: UInt16 = 0x0106_u16

pub const OP_VK_ALLOCATE_MEMORY: UInt16 = 0x0120_u16
pub const OP_VK_REGISTER_SHM_MEMORY: UInt16 = 0x0121_u16
pub const OP_VK_FREE_MEMORY: UInt16 = 0x0122_u16
pub const OP_VK_WRITE_MEMORY_RANGE: UInt16 = 0x0123_u16
pub const OP_VK_READ_MEMORY_RANGE: UInt16 = 0x0124_u16
pub const OP_VK_CREATE_BUFFER: UInt16 = 0x0128_u16
pub const OP_VK_DESTROY_BUFFER: UInt16 = 0x0129_u16
pub const OP_VK_GET_BUFFER_MEM_REQS: UInt16 = 0x012A_u16
pub const OP_VK_BIND_BUFFER_MEMORY2: UInt16 = 0x012B_u16
pub const OP_VK_GET_BUFFER_DEVICE_ADDRESS: UInt16 = 0x012C_u16
pub const OP_VK_CREATE_BUFFER_VIEW: UInt16 = 0x012D_u16
pub const OP_VK_DESTROY_BUFFER_VIEW: UInt16 = 0x012E_u16

pub const OP_VK_CREATE_IMAGE: UInt16 = 0x0150_u16
pub const OP_VK_DESTROY_IMAGE: UInt16 = 0x0151_u16
pub const OP_VK_GET_IMAGE_MEM_REQS: UInt16 = 0x0152_u16
pub const OP_VK_BIND_IMAGE_MEMORY2: UInt16 = 0x0154_u16
pub const OP_VK_CREATE_IMAGE_VIEW: UInt16 = 0x0155_u16
pub const OP_VK_DESTROY_IMAGE_VIEW: UInt16 = 0x0156_u16
pub const OP_VK_CREATE_SAMPLER: UInt16 = 0x0157_u16
pub const OP_VK_DESTROY_SAMPLER: UInt16 = 0x0158_u16
pub const OP_VK_EXPORT_SHARED_SURFACE: UInt16 = 0x0160_u16
pub const OP_VK_IMPORT_SHARED_SURFACE: UInt16 = 0x0161_u16
pub const OP_VK_SYNC_SHARED_SURFACE: UInt16 = 0x0162_u16
pub const OP_VK_EXPORT_SHARED_SYNC: UInt16 = 0x0163_u16
pub const OP_VK_IMPORT_SHARED_SYNC: UInt16 = 0x0164_u16

pub const OP_VK_CREATE_SHADER_MODULE: UInt16 = 0x0180_u16
pub const OP_VK_CREATE_SHADER_MODULE_BY_HASH: UInt16 = 0x0181_u16
pub const OP_VK_DESTROY_SHADER_MODULE: UInt16 = 0x0182_u16
pub const OP_VK_CREATE_DESC_SET_LAYOUT: UInt16 = 0x0184_u16
pub const OP_VK_DESTROY_DESC_SET_LAYOUT: UInt16 = 0x0185_u16
pub const OP_VK_CREATE_DESC_POOL: UInt16 = 0x0186_u16
pub const OP_VK_DESTROY_DESC_POOL: UInt16 = 0x0187_u16
pub const OP_VK_RESET_DESC_POOL: UInt16 = 0x0188_u16
pub const OP_VK_ALLOCATE_DESC_SETS: UInt16 = 0x0189_u16
pub const OP_VK_FREE_DESC_SETS: UInt16 = 0x018A_u16
pub const OP_VK_UPDATE_DESC_SETS: UInt16 = 0x018B_u16
pub const OP_VK_CREATE_PIPELINE_LAYOUT: UInt16 = 0x0190_u16
pub const OP_VK_DESTROY_PIPELINE_LAYOUT: UInt16 = 0x0191_u16
pub const OP_VK_CREATE_GRAPHICS_PIPELINES: UInt16 = 0x0196_u16
pub const OP_VK_CREATE_COMPUTE_PIPELINES: UInt16 = 0x0197_u16
pub const OP_VK_DESTROY_PIPELINE: UInt16 = 0x0198_u16

pub const OP_VK_CREATE_FENCE: UInt16 = 0x01E0_u16
pub const OP_VK_DESTROY_FENCE: UInt16 = 0x01E1_u16
pub const OP_VK_RESET_FENCES: UInt16 = 0x01E2_u16
pub const OP_VK_WAIT_FOR_FENCES: UInt16 = 0x01E3_u16
pub const OP_VK_GET_FENCE_STATUS: UInt16 = 0x01E4_u16
pub const OP_VK_CREATE_SEMAPHORE: UInt16 = 0x01E8_u16
pub const OP_VK_DESTROY_SEMAPHORE: UInt16 = 0x01E9_u16
pub const OP_VK_SIGNAL_SEMAPHORE: UInt16 = 0x01EA_u16
pub const OP_VK_WAIT_SEMAPHORES: UInt16 = 0x01EB_u16
pub const OP_VK_GET_SEMAPHORE_COUNTER: UInt16 = 0x01EC_u16
pub const OP_VK_QUEUE_SUBMIT2: UInt16 = 0x0200_u16
pub const OP_VK_QUEUE_WAIT_IDLE: UInt16 = 0x0201_u16
pub const OP_VK_DEVICE_WAIT_IDLE: UInt16 = 0x0202_u16

# Vulkan Results & Property Constants
pub const VK_SUCCESS: Int32 = 0_i32
pub const VK_NOT_READY: Int32 = 1_i32
pub const VK_TIMEOUT: Int32 = 2_i32
pub const VK_ERROR_OUT_OF_HOST_MEMORY: Int32 = -1_i32
pub const VK_ERROR_OUT_OF_DEVICE_MEMORY: Int32 = -2_i32
pub const VK_ERROR_INITIALIZATION_FAILED: Int32 = -3_i32
pub const VK_ERROR_DEVICE_LOST: Int32 = -4_i32
pub const VK_ERROR_UNKNOWN: Int32 = -13_i32

pub const VK_API_VERSION_1_3: UInt32 = 0x0040_3000_u32
pub const VK_F32_ONE_BITS: UInt32 = 0x3F80_0000_u32

pub const VK_MEM_PROP_DEVICE_LOCAL: UInt32 = 0x0000_0001_u32
pub const VK_MEM_PROP_HOST_VISIBLE: UInt32 = 0x0000_0002_u32
pub const VK_MEM_PROP_HOST_COHERENT: UInt32 = 0x0000_0004_u32
pub const VK_MEM_PROP_HOST_CACHED: UInt32 = 0x0000_0008_u32

pub const VK_BUFFER_USAGE_TRANSFER_SRC: UInt32 = 0x0000_0001_u32
pub const VK_BUFFER_USAGE_TRANSFER_DST: UInt32 = 0x0000_0002_u32
pub const VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER: UInt32 = 0x0000_0004_u32
pub const VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER: UInt32 = 0x0000_0008_u32
pub const VK_BUFFER_USAGE_UNIFORM_BUFFER: UInt32 = 0x0000_0010_u32
pub const VK_BUFFER_USAGE_STORAGE_BUFFER: UInt32 = 0x0000_0020_u32
pub const VK_BUFFER_USAGE_INDEX_BUFFER: UInt32 = 0x0000_0040_u32
pub const VK_BUFFER_USAGE_VERTEX_BUFFER: UInt32 = 0x0000_0080_u32
pub const VK_BUFFER_USAGE_INDIRECT_BUFFER: UInt32 = 0x0000_0100_u32

pub const VK_IMAGE_USAGE_TRANSFER_SRC: UInt32 = 0x0000_0001_u32
pub const VK_IMAGE_USAGE_TRANSFER_DST: UInt32 = 0x0000_0002_u32
pub const VK_IMAGE_USAGE_SAMPLED: UInt32 = 0x0000_0004_u32
pub const VK_IMAGE_USAGE_STORAGE: UInt32 = 0x0000_0008_u32
pub const VK_IMAGE_USAGE_COLOR_ATTACHMENT: UInt32 = 0x0000_0010_u32
pub const VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT: UInt32 = 0x0000_0020_u32

pub const VK_IMAGE_LAYOUT_UNDEFINED: UInt32 = 0_u32
pub const VK_IMAGE_LAYOUT_GENERAL: UInt32 = 1_u32
pub const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: UInt32 = 2_u32
pub const VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: UInt32 = 3_u32
pub const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: UInt32 = 5_u32
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: UInt32 = 6_u32
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: UInt32 = 7_u32

pub const VK_IMAGE_ASPECT_COLOR: UInt32 = 1_u32
pub const VK_IMAGE_ASPECT_DEPTH: UInt32 = 2_u32
pub const VK_IMAGE_ASPECT_STENCIL: UInt32 = 4_u32

pub const VK_SHADER_STAGE_VERTEX: UInt32 = 0x0000_0001_u32
pub const VK_SHADER_STAGE_TESSELLATION_CONTROL: UInt32 = 0x0000_0002_u32
pub const VK_SHADER_STAGE_TESSELLATION_EVALUATION: UInt32 = 0x0000_0004_u32
pub const VK_SHADER_STAGE_GEOMETRY: UInt32 = 0x0000_0008_u32
pub const VK_SHADER_STAGE_FRAGMENT: UInt32 = 0x0000_0010_u32
pub const VK_SHADER_STAGE_COMPUTE: UInt32 = 0x0000_0020_u32
pub const VK_SHADER_STAGE_ALL_GRAPHICS: UInt32 = 0x0000_001F_u32

pub const VK_DESCRIPTOR_TYPE_SAMPLER: Int32 = 0_i32
pub const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: Int32 = 1_i32
pub const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: Int32 = 2_i32
pub const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: Int32 = 3_i32
pub const VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: Int32 = 4_i32
pub const VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: Int32 = 5_i32
pub const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: Int32 = 6_i32
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: Int32 = 7_i32

pub const VK_PRIMITIVE_TOPOLOGY_POINT_LIST: Int32 = 0_i32
pub const VK_PRIMITIVE_TOPOLOGY_LINE_LIST: Int32 = 1_i32
pub const VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: Int32 = 2_i32
pub const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: Int32 = 3_i32
pub const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: Int32 = 4_i32
pub const VK_PRIMITIVE_TOPOLOGY_PATCH_LIST: Int32 = 10_i32
pub const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: Int32 = 5_i32

pub const VK_DYNAMIC_STATE_VIEWPORT: Int32 = 0_i32
pub const VK_DYNAMIC_STATE_SCISSOR: Int32 = 1_i32
pub const VK_DYNAMIC_STATE_BLEND_CONSTANTS: Int32 = 5_i32
pub const VK_DYNAMIC_STATE_STENCIL_REFERENCE: Int32 = 8_i32
pub const VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT: Int32 = 1000267003_i32
pub const VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT: Int32 = 1000267004_i32

pub const VK_SYNC_SLOT_NONE: UInt16 = 0xFFFF_u16

# ============================================================================
# 2. Formally Verified Wire-Framing & Context-ID Kernels
# ============================================================================

# Proves canonical DXVK device context derivation: `(inst_ctx_id << 8) | device_slot`.
pub verified total def dxvk_device_context_id(inst_ctx_id: UInt64, device_slot: UInt8) -> res: UInt64
  requires inst_ctx_id > 0_u64 && inst_ctx_id <= 0x00FF_FFFF_FFFF_FFFF_u64
  requires device_slot >= 1_u8
  ensures  res >= 257_u64
  ensures  (res / 256_u64) == inst_ctx_id
  ensures  (res % 256_u64) == device_slot.to_u64

  inst_ctx_id * 256_u64 + device_slot.to_u64
end

# Proves exact `QueueSubmit2Req` header prefix byte count before `hcmd[hcmd_len]`.
pub verified total def queue_submit2_hdr_bytes(wait_cnt: UInt32, sig_cnt: UInt32) -> res: UInt64
  requires wait_cnt <= 64_u32 && sig_cnt <= 64_u32
  ensures  res >= 40_u64 && res <= 3112_u64
  ensures  res == 40_u64 + wait_cnt.to_u64 * 24_u64 + sig_cnt.to_u64 * 24_u64

  40_u64 + wait_cnt.to_u64 * 24_u64 + sig_cnt.to_u64 * 24_u64
end

# Proves `OP_VK_READ_MEMORY_RANGE` ICD reply total byte size (`8 + byte_len`).
pub verified total def read_memory_icd_reply_bytes(byte_len: UInt64) -> res: UInt64
  requires byte_len <= 67108856_u64
  ensures  res == 8_u64 + byte_len
  ensures  res >= 8_u64 && res <= 67108864_u64

  8_u64 + byte_len
end

pub const SHM_INLINE_SAFE_IO_CHUNK: UInt64 = 3072_u64
pub const SHM_BULK_SAFE_IO_CHUNK_CAP: UInt64 = 262144_u64

# Proves single-RPC G2H/H2G memory I/O chunk size NEVER exceeds `arena_cap / 2`
# (`BulkArena.max_slice_len`) even after adding `header_bytes` (e.g. 8B H2G reply
# header or 20B G2H write header). Falls back to 3072B inline when `arena_cap < 8192`.
pub verified total def safe_shm_io_chunk_bytes(arena_cap: UInt64, header_bytes: UInt64) -> res: UInt64
  requires header_bytes <= 256_u64
  ensures  res >= 1024_u64
  ensures  res <= 262144_u64
  ensures  (arena_cap >= 8192_u64 ==> res + header_bytes <= arena_cap / 2_u64)
  ensures  (arena_cap < 8192_u64 ==> res == 3072_u64)

  if arena_cap >= 8192_u64
    half = arena_cap / 2_u64
    avail = half - header_bytes
    if avail > 262144_u64
      262144_u64
    else
      avail
    end
  else
    3072_u64
  end
end

# Proves bounded single chunk step for memory range read/write loops.
pub verified total def shm_io_chunk_step(remaining: UInt64, max_chunk: UInt64) -> res: UInt64
  requires remaining >= 1_u64 && max_chunk >= 1_u64
  ensures  res >= 1_u64 && res <= remaining && res <= max_chunk

  if remaining > max_chunk then max_chunk else remaining end
end

# ============================================================================
# 3. `WireBuf` — Bounds-Checked `no_alloc` LE Binary Writer
# ============================================================================

pub struct WireBuf
  ptr: RawPtr
  cap: UInt64
  len: UInt64
  overflow: Bool
end

impl WireBuf
  pub trusted def create(ptr: RawPtr, cap: UInt64) -> WireBuf
    WireBuf.new(ptr: ptr, cap: cap, len: 0_u64, overflow: Ffi.null?(ptr))
  end

  pub def ok? -> Bool = !@overflow
  pub def byte_len -> UInt64 = @len

  pub def write_u8!(v: UInt8)
    if @overflow || @len + 1_u64 > @cap
      @overflow = true
      return
    end
    trusted(reason: "write u8 into bounds-checked WireBuf") do
      Mem.volatile_write_u8(Ffi.ptr_add(@ptr, @len.to_i64), v)
    end
    @len += 1_u64
  end

  pub def write_bool!(v: Bool)
    write_u8!(if v then 1_u8 else 0_u8 end)
  end

  pub def write_u16!(v: UInt16)
    if @overflow || @len + 2_u64 > @cap
      @overflow = true
      return
    end
    trusted(reason: "write LE u16 into bounds-checked WireBuf") do
      Mem.volatile_write_u16(Ffi.ptr_add(@ptr, @len.to_i64), v)
    end
    @len += 2_u64
  end

  pub def write_u32!(v: UInt32)
    if @overflow || @len + 4_u64 > @cap
      @overflow = true
      return
    end
    trusted(reason: "write LE u32 into bounds-checked WireBuf") do
      Mem.volatile_write_u32(Ffi.ptr_add(@ptr, @len.to_i64), v)
    end
    @len += 4_u64
  end

  pub def write_i32!(v: Int32)
    write_u32!(v.to_u32)
  end

  pub def write_u64!(v: UInt64)
    if @overflow || @len + 8_u64 > @cap
      @overflow = true
      return
    end
    trusted(reason: "write LE u64 into bounds-checked WireBuf") do
      Mem.volatile_write_u64(Ffi.ptr_add(@ptr, @len.to_i64), v)
    end
    @len += 8_u64
  end

  pub trusted def write_raw!(src: RawPtr, n: UInt64)
    return if n == 0_u64
    if @overflow || Ffi.null?(src) || n > @cap - @len
      @overflow = true
      return
    end
    trusted(reason: "copy raw bytes into bounds-checked WireBuf") do
      wheap.fs_copy_bytes!(Ffi.ptr_add(@ptr, @len.to_i64), src, n)
    end
    @len += n
  end

  pub def write_str_main!
    write_u32!(4_u32)
    write_u8!(109_u8); write_u8!(97_u8); write_u8!(105_u8); write_u8!(110_u8)
  end
end

# ============================================================================
# 4. Data Transfer Structs (`VkMemReqs`, Descriptors, Graphics Pipeline Spec)
# ============================================================================

pub struct VkMemReqs
  vk_result: Int32
  size: UInt64
  alignment: UInt64
  memory_type_bits: UInt32
end

impl VkMemReqs
  pub def empty -> VkMemReqs
    VkMemReqs.new(vk_result: VK_ERROR_UNKNOWN, size: 0_u64, alignment: 1_u64, memory_type_bits: 0_u32)
  end
end

#[repr(C)]
pub struct VkDslBinding
  binding: UInt32
  desc_type: Int32
  desc_count: UInt32
  stage_flags: UInt32
end

#[repr(C)]
pub struct VkDescPoolSize
  desc_type: Int32
  desc_count: UInt32
end

#[repr(C)]
pub struct VkPushConstantRange
  stage_flags: UInt32
  offset: UInt32
  size: UInt32
end

#[repr(C)]
pub struct VkVertexBinding
  binding: UInt32
  stride: UInt32
  input_rate: Int32
end

#[repr(C)]
pub struct VkVertexAttr
  location: UInt32
  binding: UInt32
  format: Int32
  offset: UInt32
end

#[repr(C)]
pub struct VkColorBlendAtt
  blend_enable: UInt32
  src_color: UInt32
  dst_color: UInt32
  color_op: UInt32
  src_alpha: UInt32
  dst_alpha: UInt32
  alpha_op: UInt32
  write_mask: UInt32
end

impl VkColorBlendAtt
  pub def opaque -> VkColorBlendAtt
    VkColorBlendAtt.new(
      blend_enable: 0_u32, src_color: 1_u32, dst_color: 0_u32, color_op: 0_u32,
      src_alpha: 1_u32, dst_alpha: 0_u32, alpha_op: 0_u32, write_mask: 0xF_u32
    )
  end

  pub def alpha_blend -> VkColorBlendAtt
    VkColorBlendAtt.new(
      blend_enable: 1_u32, src_color: 6_u32, dst_color: 7_u32, color_op: 0_u32,
      src_alpha: 1_u32, dst_alpha: 7_u32, alpha_op: 0_u32, write_mask: 0xF_u32
    )
  end
end

#[repr(C)]
pub struct VkStencilOpState
  fail_op: UInt32
  pass_op: UInt32
  depth_fail_op: UInt32
  compare_op: UInt32
  compare_mask: UInt32
  write_mask: UInt32
  reference: UInt32
end

impl VkStencilOpState
  pub def keep -> VkStencilOpState
    VkStencilOpState.new(
      fail_op: 0_u32, pass_op: 0_u32, depth_fail_op: 0_u32, compare_op: 7_u32,
      compare_mask: 0xFF_u32, write_mask: 0xFF_u32, reference: 0_u32
    )
  end
end

pub struct VkGfxPipelineDynSpec
  vs_shader: UInt64
  hs_shader: UInt64
  ds_shader: UInt64
  gs_shader: UInt64
  fs_shader: UInt64
  layout_h: UInt64
  topology: Int32
  prim_restart: Bool
  patch_control_points: UInt32
  polygon_mode: Int32
  cull_mode: UInt32
  front_face: Int32
  depth_test: Bool
  depth_write: Bool
  depth_compare_op: Int32
  stencil_test: Bool
  front_stencil: VkStencilOpState
  back_stencil: VkStencilOpState
  vb_count: UInt32
  vbs: FixedArray[VkVertexBinding, 16]
  va_count: UInt32
  vas: FixedArray[VkVertexAttr, 32]
  color_att_count: UInt32
  color_fmts: FixedArray[Int32, 8]
  blend_atts: FixedArray[VkColorBlendAtt, 8]
  depth_fmt: Int32
  stencil_fmt: Int32
  dyn_viewport_scissor_with_count: Bool
  dyn_blend_constants: Bool
  dyn_stencil_reference: Bool
  depth_clip_neg_one_to_one: Bool
  rasterization_samples: UInt32
end

# Normalizes `VkSampleCountFlagBits` to a valid power-of-2 sample count in `{1, 2, 4, 8, 16, 32, 64}`.
pub verified total def normalize_rasterization_samples(samples: UInt32) -> res: UInt32
  ensures res >= 1_u32 && res <= 64_u32
  ensures (res & (res - 1_u32)) == 0_u32

  if samples >= 1_u32 && samples <= 64_u32 && (samples & (samples - 1_u32)) == 0_u32
    samples
  else
    1_u32
  end
end

impl VkGfxPipelineDynSpec
  pub def create(vs_shader: UInt64, fs_shader: UInt64, layout_h: UInt64, color_fmt: Int32) -> VkGfxPipelineDynSpec
    mut cfmts: FixedArray[Int32, 8] = FixedArray.filled(0_i32)
    cfmts[0] = color_fmt
    mut bls: FixedArray[VkColorBlendAtt, 8] = FixedArray.filled(VkColorBlendAtt.opaque)
    VkGfxPipelineDynSpec.new(
      vs_shader: vs_shader, hs_shader: 0_u64, ds_shader: 0_u64, gs_shader: 0_u64, fs_shader: fs_shader, layout_h: layout_h,
      topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, prim_restart: false, patch_control_points: 0_u32,
      polygon_mode: 0_i32, cull_mode: 0_u32, front_face: 0_i32,
      depth_test: false, depth_write: false, depth_compare_op: 1_i32, stencil_test: false,
      front_stencil: VkStencilOpState.keep, back_stencil: VkStencilOpState.keep,
      vb_count: 0_u32, vbs: FixedArray.filled(VkVertexBinding.new(binding: 0_u32, stride: 0_u32, input_rate: 0_i32)),
      va_count: 0_u32, vas: FixedArray.filled(VkVertexAttr.new(location: 0_u32, binding: 0_u32, format: 0_i32, offset: 0_u32)),
      color_att_count: if color_fmt != 0_i32 then 1_u32 else 0_u32 end,
      color_fmts: cfmts, blend_atts: bls, depth_fmt: 0_i32, stencil_fmt: 0_i32,
      dyn_viewport_scissor_with_count: false, dyn_blend_constants: false, dyn_stencil_reference: false,
      depth_clip_neg_one_to_one: false,
      rasterization_samples: 1_u32
    )
  end
end

# ============================================================================
# 5. `PhysicalDeviceSnapshot` Memory-Type Parser (`OP_CTRL_CREATE_CONTEXT` Reply)
# ============================================================================

def skip_wire_str(base: RawPtr, len: UInt64, pos: UInt64) -> Option[UInt64]
  return None if pos + 4_u64 > len
  slen = trusted(reason: "read wire string len in snapshot") do
    Mem.volatile_read_u32(Ffi.ptr_add(base, pos.to_i64)).to_u64
  end
  return None if slen > len - (pos + 4_u64)
  Some(pos + 4_u64 + slen)
end

# Parses `inst_ctx_id` and real host `VkMemoryType.propertyFlags[0..32]` from `OP_CTRL_CREATE_CONTEXT` reply.
pub trusted def parse_create_context_reply(
  resp_ptr: RawPtr,
  resp_len: UInt64,
  mut out_inst_ctx: UInt64,
  mut out_mt_count: UInt32,
  mut out_mt_props: FixedArray[UInt32, 32]
) -> Bool
  return false if Ffi.null?(resp_ptr) || resp_len < 8_u64
  out_inst_ctx = trusted(reason: "read inst_ctx_id from CreateContextResp") do
    Mem.volatile_read_u64(resp_ptr)
  end
  return false if out_inst_ctx == 0_u64
  # Default fallback if snapshot is truncated
  out_mt_count = 2_u32
  out_mt_props[0] = VK_MEM_PROP_DEVICE_LOCAL
  out_mt_props[1] = VK_MEM_PROP_HOST_VISIBLE | VK_MEM_PROP_HOST_COHERENT
  # Walk PhysicalDeviceSnapshot prefix (`vk_snapshot.dm:827-865`)
  mut pos: UInt64 = 8_u64 + 20_u64
  return true if pos > resp_len
  pos = match skip_wire_str(resp_ptr, resp_len, pos) when Some(n) then n when None then return true end
  pos += 36_u64 # 16B pipeline_cache_uuid + 16B device_uuid + 4B driver_id
  return true if pos > resp_len
  pos = match skip_wire_str(resp_ptr, resp_len, pos) when Some(n) then n when None then return true end
  pos = match skip_wire_str(resp_ptr, resp_len, pos) when Some(n) then n when None then return true end
  # 4B conformance + 12B (subgroup, ts_period, max_alloc) + 48B (6 u64 aligns) + 7B (bool, u32, bool, bool) = 71B
  pos += 71_u64
  return true if pos + 4_u64 > resp_len
  qcnt = trusted(reason: "read queue_family_count in snapshot") do
    Mem.volatile_read_u32(Ffi.ptr_add(resp_ptr, pos.to_i64)).to_u64
  end
  pos += 4_u64
  return true if qcnt > 64_u64 || qcnt * 24_u64 > resp_len - pos
  pos += qcnt * 24_u64
  return true if pos + 4_u64 > resp_len
  mtc = trusted(reason: "read mem_type_count in snapshot") do
    Mem.volatile_read_u32(Ffi.ptr_add(resp_ptr, pos.to_i64))
  end
  pos += 4_u64
  eff_mtc = if mtc > 32_u32 then 32_u32 else mtc end
  return true if eff_mtc == 0_u32 || eff_mtc.to_u64 * 8_u64 > resp_len - pos
  for i in 0_u32...eff_mtc
    p_flags = trusted(reason: "read VkMemoryType.propertyFlags from snapshot") do
      Mem.volatile_read_u32(Ffi.ptr_add(resp_ptr, (pos + i.to_u64 * 8_u64).to_i64))
    end
    out_mt_props[i.to_i64] = p_flags
  end
  out_mt_count = eff_mtc
  true
end

# ============================================================================
# 6. DXVK-Wire Complex Encoders (Graphics/Compute Pipelines, Images, Samplers, Submit2)
# ============================================================================

def write_gfx_stage!(mut w: WireBuf, stage_bit: UInt32, shader_h: UInt64)
  w.write_u32!(0_u32)      # stage flags
  w.write_u32!(stage_bit)  # VK_SHADER_STAGE_*
  w.write_u64!(shader_h)
  w.write_str_main!
  w.write_u32!(0_u32)      # spec map entries
  w.write_u32!(0_u32)      # spec data bytes len
  w.write_u32!(0_u32)      # required subgroup size
end

def write_gfx_fixed_states!(mut w: WireBuf, spec: VkGfxPipelineDynSpec)
  vbc = if spec.vb_count > 16_u32 then 16_u32 else spec.vb_count end
  w.write_u32!(vbc)
  for i in 0_u32...vbc
    vb = spec.vbs[i.to_i64]
    w.write_u32!(vb.binding); w.write_u32!(vb.stride); w.write_i32!(vb.input_rate)
  end
  vac = if spec.va_count > 32_u32 then 32_u32 else spec.va_count end
  w.write_u32!(vac)
  for i in 0_u32...vac
    va = spec.vas[i.to_i64]
    w.write_u32!(va.location); w.write_u32!(va.binding); w.write_i32!(va.format); w.write_u32!(va.offset)
  end
  w.write_i32!(spec.topology); w.write_bool!(spec.prim_restart); w.write_u32!(spec.patch_control_points)
  # Viewport/scissor counts (0 static; 0 total if *_WITH_COUNT else 1 total)
  vp_tot = if spec.dyn_viewport_scissor_with_count then 0_u32 else 1_u32 end
  w.write_u32!(0_u32); w.write_u32!(0_u32); w.write_u32!(vp_tot); w.write_u32!(vp_tot)
  # Rasterization state
  w.write_bool!(false); w.write_bool!(false)
  w.write_i32!(spec.polygon_mode); w.write_u32!(spec.cull_mode); w.write_i32!(spec.front_face)
  w.write_bool!(false); w.write_u32!(0_u32); w.write_u32!(0_u32); w.write_u32!(0_u32); w.write_u32!(VK_F32_ONE_BITS)
  # Multisample state (honors spec.rasterization_samples; defaults/normalizes to 1x)
  eff_samples = normalize_rasterization_samples(spec.rasterization_samples)
  w.write_u32!(eff_samples); w.write_bool!(false); w.write_u32!(0_u32); w.write_u32!(0_u32)
  w.write_bool!(false); w.write_bool!(false)
  # Depth-stencil state
  w.write_bool!(spec.depth_test); w.write_bool!(spec.depth_write); w.write_i32!(spec.depth_compare_op)
  w.write_bool!(false); w.write_bool!(spec.stencil_test)
  fs = spec.front_stencil
  w.write_u32!(fs.fail_op); w.write_u32!(fs.pass_op); w.write_u32!(fs.depth_fail_op)
  w.write_u32!(fs.compare_op); w.write_u32!(fs.compare_mask); w.write_u32!(fs.write_mask); w.write_u32!(fs.reference)
  bs = spec.back_stencil
  w.write_u32!(bs.fail_op); w.write_u32!(bs.pass_op); w.write_u32!(bs.depth_fail_op)
  w.write_u32!(bs.compare_op); w.write_u32!(bs.compare_mask); w.write_u32!(bs.write_mask); w.write_u32!(bs.reference)
  w.write_u32!(0_u32); w.write_u32!(VK_F32_ONE_BITS)
  # Color blend state
  ccnt = if spec.color_att_count > 8_u32 then 8_u32 else spec.color_att_count end
  w.write_bool!(false); w.write_i32!(0_i32); w.write_u32!(ccnt)
  for i in 0_u32...ccnt
    ba = spec.blend_atts[i.to_i64]
    w.write_bool!(ba.blend_enable != 0_u32)
    w.write_u32!(ba.src_color); w.write_u32!(ba.dst_color); w.write_u32!(ba.color_op)
    w.write_u32!(ba.src_alpha); w.write_u32!(ba.dst_alpha); w.write_u32!(ba.alpha_op)
    w.write_u32!(ba.write_mask)
  end
  w.write_u32!(VK_F32_ONE_BITS); w.write_u32!(VK_F32_ONE_BITS); w.write_u32!(VK_F32_ONE_BITS); w.write_u32!(VK_F32_ONE_BITS)
  # Dynamic states: VIEWPORT + SCISSOR (or WITH_COUNT variants) + optional BLEND_CONSTANTS + optional STENCIL_REFERENCE
  dyn_n = 2_u32 + (if spec.dyn_blend_constants then 1_u32 else 0_u32 end) + (if spec.dyn_stencil_reference then 1_u32 else 0_u32 end)
  w.write_u32!(dyn_n)
  if spec.dyn_viewport_scissor_with_count
    w.write_i32!(VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT); w.write_i32!(VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT)
  else
    w.write_i32!(VK_DYNAMIC_STATE_VIEWPORT); w.write_i32!(VK_DYNAMIC_STATE_SCISSOR)
  end
  if spec.dyn_blend_constants
    w.write_i32!(VK_DYNAMIC_STATE_BLEND_CONSTANTS)
  end
  if spec.dyn_stencil_reference
    w.write_i32!(VK_DYNAMIC_STATE_STENCIL_REFERENCE)
  end
end

# Encodes exact `OP_VK_CREATE_GRAPHICS_PIPELINES` (`0x0196`) for Dynamic Rendering (`rp_h = 0`).
pub def encode_create_gfx_pipeline_dyn!(mut w: WireBuf, pipe_h: UInt64, spec: VkGfxPipelineDynSpec)
  w.write_u64!(0_u64)   # pipeline_cache_h = 0
  w.write_u32!(1_u32)   # pipeline count = 1
  w.write_u64!(pipe_h)
  w.write_u32!(0_u32)   # pipeline flags
  scnt = (if spec.vs_shader != 0_u64 then 1_u32 else 0_u32 end) +
         (if spec.hs_shader != 0_u64 then 1_u32 else 0_u32 end) +
         (if spec.ds_shader != 0_u64 then 1_u32 else 0_u32 end) +
         (if spec.gs_shader != 0_u64 then 1_u32 else 0_u32 end) +
         (if spec.fs_shader != 0_u64 then 1_u32 else 0_u32 end)
  w.write_u32!(scnt)
  if spec.vs_shader != 0_u64 then write_gfx_stage!(mut w, VK_SHADER_STAGE_VERTEX, spec.vs_shader) end
  if spec.hs_shader != 0_u64 then write_gfx_stage!(mut w, VK_SHADER_STAGE_TESSELLATION_CONTROL, spec.hs_shader) end
  if spec.ds_shader != 0_u64 then write_gfx_stage!(mut w, VK_SHADER_STAGE_TESSELLATION_EVALUATION, spec.ds_shader) end
  if spec.gs_shader != 0_u64 then write_gfx_stage!(mut w, VK_SHADER_STAGE_GEOMETRY, spec.gs_shader) end
  if spec.fs_shader != 0_u64 then write_gfx_stage!(mut w, VK_SHADER_STAGE_FRAGMENT, spec.fs_shader) end
  write_gfx_fixed_states!(mut w, spec)
  # Tail (`decode_gfx_tail!` in `vk_dxvk_gfx_pipe.dm:139-200`)
  w.write_u64!(spec.layout_h)
  w.write_u64!(0_u64) # render_pass = 0 -> triggers VkPipelineRenderingCreateInfo!
  w.write_u32!(0_u32); w.write_u32!(0_u32) # subpass, view_mask
  ccnt = if spec.color_att_count > 8_u32 then 8_u32 else spec.color_att_count end
  w.write_u32!(ccnt)
  for i in 0_u32...ccnt
    w.write_i32!(spec.color_fmts[i.to_i64])
  end
  w.write_i32!(spec.depth_fmt); w.write_i32!(spec.stencil_fmt)
  w.write_u32!(0_u32) # vertex divisors len
  w.write_bool!(false); w.write_bool!(false) # has_dclip, dclip_en
  w.write_bool!(false); w.write_i32!(0_i32)  # has_tdom, tdom
  w.write_bool!(false); w.write_u32!(0_u32)  # has_rstream, rstream
  w.write_bool!(spec.depth_clip_neg_one_to_one)
  w.write_bool!(false); w.write_i32!(0_i32)  # has_prov, prov_mode
  w.write_bool!(false); w.write_i32!(0_i32); w.write_bool!(false); w.write_u32!(1_u32); w.write_u16!(0xFFFF_u16)
  w.write_u32!(0_u32)  # color write enables len
  w.write_bool!(spec.hs_shader != 0_u64 && spec.ds_shader != 0_u64) # has_tess
  w.write_u64!(0_u64)  # flags2
  w.write_bool!(true); w.write_bool!(true)   # has_vi, has_ia
  # Optional trailing fields (conservative rast, FSR, local read)
  w.write_bool!(false); w.write_i32!(0_i32); w.write_u32!(0_u32)
  w.write_bool!(false); w.write_u32!(1_u32); w.write_u32!(1_u32); w.write_i32!(0_i32); w.write_i32!(0_i32)
  w.write_bool!(false); w.write_u32!(0_u32); w.write_bool!(false); w.write_u32!(0_u32)
  w.write_bool!(false); w.write_bool!(false)
end

# Encodes exact `OP_VK_CREATE_COMPUTE_PIPELINES` (`0x0197`, `vk_dxvk_pipe.dm:95-123`).
pub def encode_create_compute_pipeline!(mut w: WireBuf, pipe_h: UInt64, cs_shader_h: UInt64, layout_h: UInt64)
  w.write_u64!(0_u64)   # cache_h
  w.write_u32!(1_u32)   # pcnt
  w.write_u64!(pipe_h)
  w.write_u32!(0_u32)   # pflags
  write_gfx_stage!(mut w, VK_SHADER_STAGE_COMPUTE, cs_shader_h)
  w.write_u64!(layout_h)
  w.write_u64!(0_u64)   # flags2
end

# Encodes exact `OP_VK_CREATE_IMAGE` (`0x0150`, `vk_dxvk_res.dm:53-86`).
pub def encode_create_image!(
  mut w: WireBuf, img_h: UInt64, flags: UInt32, image_type: Int32, vk_format: Int32,
  width: UInt32, height: UInt32, depth: UInt32, mip_levels: UInt32, array_layers: UInt32,
  samples: UInt32, tiling: Int32, usage: UInt32, initial_layout: Int32
)
  w.write_u64!(img_h); w.write_u32!(flags); w.write_i32!(image_type); w.write_i32!(vk_format)
  w.write_u32!(width); w.write_u32!(height); w.write_u32!(depth)
  w.write_u32!(mip_levels); w.write_u32!(array_layers); w.write_u32!(samples)
  w.write_i32!(tiling); w.write_u32!(usage); w.write_i32!(initial_layout)
  w.write_u32!(0_u32); w.write_u32!(0_u32); w.write_u32!(0_u32); w.write_u32!(0_u32)
end

# Encodes exact `OP_VK_CREATE_SAMPLER` (`0x0157`, `vk_dxvk_res.dm:431-492`).
pub def encode_create_sampler!(
  mut w: WireBuf, samp_h: UInt64, mag: Int32, min_f: Int32, mipmap: Int32,
  addr_u: Int32, addr_v: Int32, addr_w: Int32, aniso: Bool, max_aniso_bits: UInt32,
  cmp_en: Bool, cmp_op: Int32, min_lod_bits: UInt32, max_lod_bits: UInt32, border_color: Int32
)
  w.write_u64!(samp_h); w.write_u32!(0_u32)
  w.write_i32!(mag); w.write_i32!(min_f); w.write_i32!(mipmap)
  w.write_i32!(addr_u); w.write_i32!(addr_v); w.write_i32!(addr_w)
  w.write_u32!(0_u32) # mipLodBias = 0.0
  w.write_bool!(aniso); w.write_u32!(max_aniso_bits)
  w.write_bool!(cmp_en); w.write_i32!(cmp_op)
  w.write_u32!(min_lod_bits); w.write_u32!(max_lod_bits)
  w.write_i32!(border_color); w.write_bool!(false) # unnormalized = false
  w.write_bool!(false); w.write_i32!(0_i32); w.write_bool!(false); w.write_u64!(0_u64)
end

# Encodes exact `OP_VK_QUEUE_SUBMIT2` (`0x0200`) header up to and including `u32 hcmd_len` (`session_vk_sync.dm:589-627`).
pub def encode_queue_submit2_hdr!(
  mut w: WireBuf, qf_idx: UInt32, q_idx: UInt32, fence_h: UInt64, fence_epoch: UInt64,
  wait_sem: UInt64, wait_val: UInt64, wait_stage: UInt64,
  sig_sem: UInt64, sig_val: UInt64, sig_stage: UInt64,
  hcmd_len: UInt32
)
  w.write_u32!(qf_idx); w.write_u32!(q_idx)
  w.write_u64!(fence_h); w.write_u64!(fence_epoch)
  if wait_sem != 0_u64
    w.write_u32!(1_u32); w.write_u64!(wait_sem); w.write_u64!(wait_val); w.write_u64!(wait_stage)
  else
    w.write_u32!(0_u32)
  end
  if sig_sem != 0_u64
    w.write_u32!(1_u32); w.write_u64!(sig_sem); w.write_u64!(sig_val); w.write_u64!(sig_stage)
  else
    w.write_u32!(0_u32)
  end
  w.write_u32!(1_u32) # cs_cnt = 1
  w.write_u32!(hcmd_len)
end
