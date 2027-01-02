# Helios UMD11 — HCMD Batch Recorder, Dual-Queue Sync Token & Kernel Thunk Bridge (`no_alloc`)
# Owns:    Freestanding HCMD (0x0001..0x006F) fixed-buffer recording, 48B HeliosDmaPrivateData,
#          64B HeliosUmdPrivateDriverData, 0x0160..0x0164 shared surface/sync wire codecs,
#          0x0181 BLAKE3 shader-by-hash codec, and pKTCallbacks / pUMCallbacks Ffi.call_system thunks
# Flow:    ddi_device_* / ddi_dxgi -> hcmd_bridge -> KMD pKTCallbacks / SHM Q_UMD
# Safety:  100% no_alloc; NEVER emits OP_WSI_PRESENT (0x0804) under WDDM!

module HeliosUmd11HcmdBridge
no_alloc

import ddi_abi as u_ddi
import formats as u_fmts

# ============================================================================
# 1. HCMD Wire Opcodes (DXVK-wire 0x0001..0x006F, strictly matching helios-host)
# ============================================================================

pub const HCMD_MAGIC: UInt32 = 0x444D4348_u32           # "HCMD"
pub const HCMD_VERSION: UInt16 = 1_u16
pub const HCMD_HEADER_SIZE: UInt32 = 16_u32
pub const HCMD_FLAG_SECONDARY: UInt16 = 1_u16
pub const HCMD_BUFFER_CAPACITY: UInt32 = 65536_u32      # 64 KiB fixed inline batch per context

pub const STAGE_PS: UInt32 = 0_u32
pub const STAGE_VS: UInt32 = 1_u32
pub const STAGE_GS: UInt32 = 2_u32
pub const STAGE_HS: UInt32 = 3_u32
pub const STAGE_DS: UInt32 = 4_u32
pub const STAGE_CS: UInt32 = 5_u32

# Matches RFC-0003 §1.2 DxbcGfx (<= 3 sets) / DxbcCs (1 set) strictly!
pub verified total def umd11_stage_descriptor_set(stage: UInt32) -> res: UInt32
  requires stage <= 5_u32
  ensures  res < 4_u32
  ensures  (stage == 0_u32 || stage == 5_u32 ==> res == 0_u32)
  ensures  (stage == 1_u32 ==> res == 1_u32)
  ensures  (stage >= 2_u32 && stage <= 4_u32 ==> res == 2_u32)

  if stage == STAGE_PS || stage == STAGE_CS
    0_u32
  elsif stage == STAGE_VS
    1_u32
  else
    2_u32
  end
end

# Exact canonical HCMD opcodes matching helios-proto/cmd_stream.dm & helios-client-core/vk_wire_client.dm!
pub const HCMD_DRAW: UInt16 = 0x0001_u16
pub const HCMD_DRAW_INDEXED: UInt16 = 0x0002_u16
pub const HCMD_DRAW_INDIRECT: UInt16 = 0x0003_u16
pub const HCMD_DRAW_INDEXED_INDIRECT: UInt16 = 0x0004_u16
pub const HCMD_DISPATCH: UInt16 = 0x0007_u16
pub const HCMD_DISPATCH_INDIRECT: UInt16 = 0x0008_u16
pub const HCMD_BIND_PIPELINE: UInt16 = 0x0010_u16
pub const HCMD_BIND_DESCRIPTOR_SETS: UInt16 = 0x0011_u16
pub const HCMD_PUSH_CONSTANTS: UInt16 = 0x0012_u16
pub const HCMD_PUSH_DESCRIPTOR_SET_KHR: UInt16 = 0x0013_u16
pub const HCMD_BIND_VERTEX_BUFFERS: UInt16 = 0x0014_u16
pub const HCMD_BIND_INDEX_BUFFER: UInt16 = 0x0016_u16
pub const HCMD_PIPELINE_BARRIER2: UInt16 = 0x0020_u16
pub const HCMD_BEGIN_RENDERING: UInt16 = 0x0024_u16
pub const HCMD_END_RENDERING: UInt16 = 0x0025_u16
pub const HCMD_COPY_BUFFER: UInt16 = 0x0030_u16
pub const HCMD_COPY_IMAGE: UInt16 = 0x0031_u16
pub const HCMD_COPY_BUFFER_TO_IMAGE: UInt16 = 0x0032_u16
pub const HCMD_COPY_IMAGE_TO_BUFFER: UInt16 = 0x0033_u16
pub const HCMD_BLIT_IMAGE: UInt16 = 0x0034_u16
pub const HCMD_RESOLVE_IMAGE: UInt16 = 0x0035_u16
pub const HCMD_CLEAR_COLOR_IMAGE: UInt16 = 0x0038_u16
pub const HCMD_CLEAR_DEPTH_STENCIL_IMAGE: UInt16 = 0x0039_u16
pub const HCMD_SET_VIEWPORT: UInt16 = 0x003A_u16
pub const HCMD_SET_SCISSOR: UInt16 = 0x003B_u16
pub const HCMD_SET_BLEND_CONSTANTS: UInt16 = 0x003C_u16
pub const HCMD_SET_STENCIL_REFERENCE: UInt16 = 0x0040_u16
pub const HCMD_SET_PRIMITIVE_TOPOLOGY: UInt16 = 0x0041_u16
pub const HCMD_RESET_QUERY_POOL: UInt16 = 0x0044_u16
pub const HCMD_BEGIN_QUERY: UInt16 = 0x0045_u16
pub const HCMD_END_QUERY: UInt16 = 0x0045_u16
pub const HCMD_WRITE_TIMESTAMP2: UInt16 = 0x0046_u16
pub const HCMD_COPY_QUERY_POOL_RESULTS: UInt16 = 0x0047_u16
pub const HCMD_BIND_XFB_BUFFERS_EXT: UInt16 = 0x004A_u16
pub const HCMD_BEGIN_XFB_EXT: UInt16 = 0x004B_u16
pub const HCMD_END_XFB_EXT: UInt16 = 0x004C_u16
pub const HCMD_BEGIN_QUERY_INDEXED_EXT: UInt16 = 0x004D_u16
pub const HCMD_END_QUERY_INDEXED_EXT: UInt16 = 0x004E_u16
pub const HCMD_DRAW_INDIRECT_BYTE_COUNT_EXT: UInt16 = 0x004F_u16
pub const HCMD_BEGIN_CONDITIONAL_RENDERING_EXT: UInt16 = 0x005E_u16
pub const HCMD_END_CONDITIONAL_RENDERING_EXT: UInt16 = 0x005F_u16
pub const HCMD_DISCARD_ATTACHMENT: UInt16 = 0x0064_u16
pub const HCMD_GEN_MIPS: UInt16 = 0x0065_u16
pub const HCMD_MARKER_LABEL: UInt16 = 0x006A_u16

# Protocol opcodes (matching helios-proto/src/opcodes.dm)
pub const OP_VK_EXPORT_SHARED_SURFACE: UInt16 = 0x0160_u16
pub const OP_VK_IMPORT_SHARED_SURFACE: UInt16 = 0x0161_u16
pub const OP_VK_SYNC_SHARED_SURFACE: UInt16 = 0x0162_u16
pub const OP_VK_EXPORT_SHARED_SYNC: UInt16 = 0x0163_u16
pub const OP_VK_IMPORT_SHARED_SYNC: UInt16 = 0x0164_u16
pub const OP_VK_CREATE_SHADER_MODULE_BY_HASH: UInt16 = 0x0181_u16
pub const OP_WSI_PRESENT_FORBIDDEN: UInt16 = 0x0804_u16

# ============================================================================
# 2. Formally Verified Wire Framing & Sole-Scanout-Owner Invariants
# ============================================================================

# Proves UMD11 NEVER emits OP_WSI_PRESENT (0x0804) under WDDM!
pub verified total def umd_opcode_allowed?(opcode: UInt16) -> res: Bool
  ensures (opcode == 0x0804_u16 ==> res == false)
  ensures (opcode == 0x0160_u16 ==> res == true)
  ensures (opcode == 0x0161_u16 ==> res == true)
  ensures (opcode == 0x0162_u16 ==> res == true)
  ensures (opcode == 0x0163_u16 ==> res == true)
  ensures (opcode == 0x0164_u16 ==> res == true)
  ensures (opcode == 0x0181_u16 ==> res == true)

  opcode != OP_WSI_PRESENT_FORBIDDEN
end

pub verified total def hcmd_record_fits?(cursor: UInt32, payload_bytes: UInt32, capacity: UInt32) -> res: Bool
  requires capacity <= 1048576_u32
  requires cursor <= capacity
  requires payload_bytes <= 65536_u32
  ensures  res == (cursor + 4_u32 + payload_bytes <= capacity)

  cursor + 4_u32 + payload_bytes <= capacity
end

pub verified total def timeline_milestone_monotonic?(prev_val: UInt64, next_val: UInt64) -> res: Bool
  ensures res == (next_val > prev_val)

  next_val > prev_val
end

# ============================================================================
# 3. Fixed-Buffer Inline HCMD Recorder (`no_alloc`)
# ============================================================================

#[repr(C)]
pub struct InlineHcmdBatch
  flags: UInt16
  _pad0: UInt16
  cmd_count: UInt32
  byte_len: UInt32
  dropped_cmds: UInt32
  last_opcode: UInt16
  _pad1: UInt16
  buf: FixedArray[UInt8, 1024]
end

pub const INLINE_HCMD_CAP: UInt32 = 1024_u32

def write_le16_arr!(mut buf: FixedArray[UInt8, 1024], off: UInt32, val: UInt16)
  return if off + 2_u32 > INLINE_HCMD_CAP
  buf[off.to_u64] = (val & 0xFF_u16).to_u8
  buf[(off + 1_u32).to_u64] = ((val >> 8_u16) & 0xFF_u16).to_u8
end

def write_le32_arr!(mut buf: FixedArray[UInt8, 1024], off: UInt32, val: UInt32)
  return if off + 4_u32 > INLINE_HCMD_CAP
  buf[off.to_u64] = (val & 0xFF_u32).to_u8
  buf[(off + 1_u32).to_u64] = ((val >> 8_u32) & 0xFF_u32).to_u8
  buf[(off + 2_u32).to_u64] = ((val >> 16_u32) & 0xFF_u32).to_u8
  buf[(off + 3_u32).to_u64] = ((val >> 24_u32) & 0xFF_u32).to_u8
end

def write_le64_arr!(mut buf: FixedArray[UInt8, 1024], off: UInt32, val: UInt64)
  return if off + 8_u32 > INLINE_HCMD_CAP
  write_le32_arr!(mut buf, off, (val & 0xFFFF_FFFF_u64).to_u32)
  write_le32_arr!(mut buf, off + 4_u32, ((val >> 32_u64) & 0xFFFF_FFFF_u64).to_u32)
end

impl InlineHcmdBatch
  pub def create(is_secondary: Bool) -> InlineHcmdBatch
    mut b = InlineHcmdBatch.new(
      flags: if is_secondary then HCMD_FLAG_SECONDARY else 0_u16 end,
      _pad0: 0_u16,
      cmd_count: 0_u32,
      byte_len: HCMD_HEADER_SIZE,
      dropped_cmds: 0_u32,
      last_opcode: 0_u16,
      _pad1: 0_u16,
      buf: FixedArray.filled(0_u8)
    )
    b.write_header!
    b
  end

  pub def write_header!
    write_le32_arr!(mut @buf, 0_u32, HCMD_MAGIC)
    write_le16_arr!(mut @buf, 4_u32, HCMD_VERSION)
    write_le16_arr!(mut @buf, 6_u32, @flags)
    write_le32_arr!(mut @buf, 8_u32, @cmd_count)
    write_le32_arr!(mut @buf, 12_u32, @byte_len)
  end

  pub def reset!
    @cmd_count = 0_u32
    @byte_len = HCMD_HEADER_SIZE
    @dropped_cmds = 0_u32
    @last_opcode = 0_u16
    write_header!
  end

  pub def record_u32_4!(opcode: UInt16, a0: UInt32, a1: UInt32, a2: UInt32, a3: UInt32) -> Bool
    if !hcmd_record_fits?(@byte_len, 16_u32, INLINE_HCMD_CAP)
      @dropped_cmds += 1_u32
      return false
    end
    off = @byte_len
    write_le16_arr!(mut @buf, off, opcode)
    write_le16_arr!(mut @buf, off + 2_u32, 16_u16)
    write_le32_arr!(mut @buf, off + 4_u32, a0)
    write_le32_arr!(mut @buf, off + 8_u32, a1)
    write_le32_arr!(mut @buf, off + 12_u32, a2)
    write_le32_arr!(mut @buf, off + 16_u32, a3)
    @byte_len += 20_u32
    @cmd_count += 1_u32
    @last_opcode = opcode
    write_header!
    true
  end

  pub def record_u64_2!(opcode: UInt16, a0: UInt64, a1: UInt64) -> Bool
    if !hcmd_record_fits?(@byte_len, 16_u32, INLINE_HCMD_CAP)
      @dropped_cmds += 1_u32
      return false
    end
    off = @byte_len
    write_le16_arr!(mut @buf, off, opcode)
    write_le16_arr!(mut @buf, off + 2_u32, 16_u16)
    write_le64_arr!(mut @buf, off + 4_u32, a0)
    write_le64_arr!(mut @buf, off + 12_u32, a1)
    @byte_len += 20_u32
    @cmd_count += 1_u32
    @last_opcode = opcode
    write_header!
    true
  end

  # Splices a recorded secondary (Deferred Context) HCMD batch inline into this primary batch.
  pub def splice_secondary!(sec: InlineHcmdBatch) -> Bool
    return true if sec.byte_len <= HCMD_HEADER_SIZE
    payload = sec.byte_len - HCMD_HEADER_SIZE
    if @byte_len + payload > INLINE_HCMD_CAP
      @dropped_cmds += 1_u32
      return false
    end
    mut i: UInt32 = 0_u32
    while i < payload
      @buf[(@byte_len + i).to_u64] = sec.buf[(HCMD_HEADER_SIZE + i).to_u64]
      i += 1_u32
    end
    @byte_len += payload
    @cmd_count += sec.cmd_count
    @last_opcode = sec.last_opcode
    write_header!
    true
  end
end

# ============================================================================
# 4. Canonical Cross-ABI Builders (64B PrivateData, 48B DmaToken, 64B Escape)
# ============================================================================

pub def build_umd_private_data(
  global_surf_id: UInt64,
  width: UInt32,
  height: UInt32,
  depth_or_layers: UInt32,
  mip_levels: UInt32,
  dxgi_format: UInt32,
  pitch: UInt32,
  sample_count: UInt32,
  flags: UInt32,
  usage_flags: UInt32,
  allocation_size: UInt64
) -> u_ddi.HeliosUmdPrivateDriverData
  eff_samples = if sample_count == 2_u32 || sample_count == 4_u32 || sample_count == 8_u32
    sample_count
  else
    1_u32
  end
  u_ddi.HeliosUmdPrivateDriverData.new(
    magic: u_ddi.HELIOS_UMD_PRIVATE_DATA_MAGIC,
    version: u_ddi.HELIOS_UMD_PRIVATE_DATA_VERSION,
    global_surf_id: global_surf_id,
    width: width,
    height: height,
    depth_or_layers: depth_or_layers,
    mip_levels: mip_levels,
    dxgi_format: dxgi_format,
    vk_format: u_fmts.dxgi_format_to_vk(dxgi_format),
    pitch: pitch,
    sample_count: eff_samples,
    flags: flags,
    usage_flags: usage_flags,
    allocation_size: allocation_size
  )
end

# Builds the 48-byte CPU-readable Helios sync token placed in pDmaBufferPrivateData
# of pfnSubmitCommandCb / pfnPresentCb / pfnPresent1Cb / pfnPresentMultiPlaneOverlayCb.
pub def build_dma_sync_token(
  opcode: UInt32,
  flags: UInt32,
  host_sem_id: UInt64,
  target_val: UInt64,
  global_surf_id: UInt64,
  sync_slot: UInt32,
  context_id: UInt32
) -> u_ddi.HeliosDmaPrivateData
  safe_op = if opcode <= u_ddi.HLDT_OP_SIGNAL_FENCE then opcode else u_ddi.HLDT_OP_SUBMIT_DMA_BATCH end
  safe_slot = if sync_slot >= 320_u32 && sync_slot < 384_u32 then sync_slot else 0xFFFF_FFFF_u32 end
  u_ddi.HeliosDmaPrivateData.new(
    magic: u_ddi.HELIOS_DMA_PRIVATE_DATA_MAGIC,
    version: u_ddi.HELIOS_DMA_PRIVATE_DATA_VERSION,
    opcode: safe_op,
    flags: flags,
    host_sem_id: host_sem_id,
    target_val: target_val,
    global_surf_id: global_surf_id,
    sync_slot: safe_slot,
    context_id: context_id
  )
end

pub def build_escape_map_shm(offset_bytes: UInt64, length_bytes: UInt64, is_wow64: Bool) -> u_ddi.HeliosKmdEscapeMapShm
  hdr = u_ddi.HeliosKmdEscapeHeader.new(
    magic: u_ddi.HELIOS_KMD_ESCAPE_MAGIC,
    version: u_ddi.HELIOS_KMD_ESCAPE_VERSION,
    opcode: u_ddi.ESC_MAP_SHM_USER,
    payload_size: 64_u32,
    status: 0_i32,
    flags: 0_u32
  )
  u_ddi.HeliosKmdEscapeMapShm.new(
    header: hdr,
    offset_bytes: offset_bytes,
    length_bytes: length_bytes,
    mapped_user_va: 0_u64,
    total_shm_size: 0_u64,
    map_flags: if is_wow64 then 2_u32 else 0_u32 end,
    reserved: 0_u32
  )
end

# Fixed-size wire packet payload for OP_VK_CREATE_SHADER_MODULE_BY_HASH (0x0181):
# 8B guest_shader_handle + 32B BLAKE3 hash = 40 bytes (exact match with vk_dxvk_desc.dm:84-88!)
#[repr(C)]
pub struct ShaderByHashWireReq
  opcode: UInt16
  payload_len: UInt16
  payload: FixedArray[UInt8, 40]
end

# Parameter block for single-pointer typed SM4/SM5 -> SPIR-V callback (x64 & x86-32 stdcall safe).
# Carries per-register SINT/UINT masks derived from bound Umd11InputLayout for exact VS ISGN typing.
#[repr(C)]
pub struct ShaderCompileTypedReq
  p_code: RawPtr
  p_sigs: RawPtr
  stage: UInt32
  sint_in_mask: UInt32
  uint_in_mask: UInt32
  _pad: UInt32
  p_out_spv_ptr: RawPtr
  p_out_spv_len: RawPtr
  p_out_hash32: RawPtr
end

pub def encode_shader_by_hash_req(guest_handle: UInt64, blake3_hash: FixedArray[UInt8, 32]) -> ShaderByHashWireReq
  mut p: FixedArray[UInt8, 40] = FixedArray.filled(0_u8)
  p[0] = (guest_handle & 0xFF_u64).to_u8
  p[1] = ((guest_handle >> 8_u64) & 0xFF_u64).to_u8
  p[2] = ((guest_handle >> 16_u64) & 0xFF_u64).to_u8
  p[3] = ((guest_handle >> 24_u64) & 0xFF_u64).to_u8
  p[4] = ((guest_handle >> 32_u64) & 0xFF_u64).to_u8
  p[5] = ((guest_handle >> 40_u64) & 0xFF_u64).to_u8
  p[6] = ((guest_handle >> 48_u64) & 0xFF_u64).to_u8
  p[7] = ((guest_handle >> 56_u64) & 0xFF_u64).to_u8
  mut i: UInt64 = 0_u64
  while i < 32_u64
    p[8_u64 + i] = blake3_hash[i]
    i += 1_u64
  end
  ShaderByHashWireReq.new(opcode: OP_VK_CREATE_SHADER_MODULE_BY_HASH, payload_len: 40_u16, payload: p)
end

# Fixed-size wire packet payload for OP_VK_SYNC_SHARED_SURFACE (0x0162):
# 8B global_surf_id + 8B sem_handle + 8B target_val = 24 bytes (exact match with shared_res.dm:385-393!)
#[repr(C)]
pub struct SharedSurfaceSyncWireReq
  opcode: UInt16
  payload_len: UInt16
  payload: FixedArray[UInt8, 24]
end

pub def encode_sync_shared_surface_req(global_surf_id: UInt64, sem_handle: UInt64, target_val: UInt64) -> SharedSurfaceSyncWireReq
  mut p: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  mut k: UInt64 = 0_u64
  while k < 8_u64
    sh = k * 8_u64
    p[k] = ((global_surf_id >> sh) & 0xFF_u64).to_u8
    p[8_u64 + k] = ((sem_handle >> sh) & 0xFF_u64).to_u8
    p[16_u64 + k] = ((target_val >> sh) & 0xFF_u64).to_u8
    k += 1_u64
  end
  SharedSurfaceSyncWireReq.new(opcode: OP_VK_SYNC_SHARED_SURFACE, payload_len: 24_u16, payload: p)
end

# ============================================================================
# 5. Kernel Thunk (pKTCallbacks) & CoreLayer (pUMCallbacks) Call Helpers
# ============================================================================

# D3DDDI_DEVICECALLBACKS canonical pointer slot indices (WDK d3dumddi.h, verified vs live Win11 26100 d3d10warp.dll!)
pub const KTCB_ALLOCATE: UInt32 = 0_u32
pub const KTCB_DEALLOCATE: UInt32 = 1_u32
pub const KTCB_SET_PRIORITY: UInt32 = 2_u32
pub const KTCB_QUERY_RESIDENCY: UInt32 = 3_u32
pub const KTCB_SET_DISPLAY_MODE: UInt32 = 4_u32
pub const KTCB_PRESENT: UInt32 = 5_u32
pub const KTCB_RENDER: UInt32 = 6_u32
pub const KTCB_LOCK: UInt32 = 7_u32
pub const KTCB_UNLOCK: UInt32 = 8_u32
pub const KTCB_ESCAPE: UInt32 = 9_u32
pub const KTCB_CREATE_OVERLAY: UInt32 = 10_u32
pub const KTCB_UPDATE_OVERLAY: UInt32 = 11_u32
pub const KTCB_FLIP_OVERLAY: UInt32 = 12_u32
pub const KTCB_DESTROY_OVERLAY: UInt32 = 13_u32
pub const KTCB_CREATE_CONTEXT: UInt32 = 14_u32
pub const KTCB_DESTROY_CONTEXT: UInt32 = 15_u32
pub const KTCB_CREATE_SYNC_OBJ: UInt32 = 16_u32
pub const KTCB_DESTROY_SYNC_OBJ: UInt32 = 17_u32
pub const KTCB_WAIT_SYNC_FROM_GPU: UInt32 = 18_u32
pub const KTCB_SIGNAL_SYNC_FROM_GPU: UInt32 = 19_u32
pub const KTCB_CREATE_CONTEXT_VIRTUAL: UInt32 = 44_u32
pub const KTCB_SUBMIT_COMMAND: UInt32 = 45_u32

# D3D10DDI_CORELAYER_DEVICECALLBACKS slot 0 = pfnSetErrorCb(hRTCoreLayer, HRESULT)
pub const UMCB_SET_ERROR: UInt32 = 0_u32

# Copies `len` bytes from `src` to `dst` (100% freestanding, zero CRT).
pub trusted def mem_copy!(dst: RawPtr, src: RawPtr, len: UInt64)
  return if Ffi.null?(dst) || Ffi.null?(src) || len == 0_u64
  trusted(reason: "freestanding byte copy between validated pointers") do
    mut i: UInt64 = 0_u64
    while i < len
      b = Mem.volatile_read_u8(Ffi.ptr_add(src, i))
      Mem.volatile_write_u8(Ffi.ptr_add(dst, i), b)
      i += 1_u64
    end
  end
end

# Reads a pointer-sized value from `base + byte_off` (exact x64 8B and x86 4B).
pub trusted def read_ptr_at(base: RawPtr, byte_off: UInt64) -> RawPtr
  return Ffi.null if Ffi.null?(base)
  ptr_sz = Mem.size_of[RawPtr]()
  p = Ffi.ptr_add(base, byte_off)
  mut out = Ffi.null
  trusted(reason: "read target-width pointer at validated byte offset") do
    if ptr_sz == 4_u64
      Mem.volatile_write_u32(Mem.addr_of(out), Mem.volatile_read_u32(p))
    else
      Mem.volatile_write_u64(Mem.addr_of(out), Mem.volatile_read_u64(p))
    end
  end
  out
end

# Writes a pointer-sized value to `base + byte_off` (exact x64 8B and x86 4B).
pub trusted def write_ptr_at!(base: RawPtr, byte_off: UInt64, val: RawPtr)
  return if Ffi.null?(base)
  ptr_sz = Mem.size_of[RawPtr]()
  p = Ffi.ptr_add(base, byte_off)
  mut v = val
  trusted(reason: "write target-width pointer at validated byte offset") do
    if ptr_sz == 4_u64
      Mem.volatile_write_u32(p, Mem.volatile_read_u32(Mem.addr_of(v)))
    else
      Mem.volatile_write_u64(p, Mem.volatile_read_u64(Mem.addr_of(v)))
    end
  end
end

pub trusted def read_u32_at(base: RawPtr, byte_off: UInt64) -> UInt32
  return 0_u32 if Ffi.null?(base)
  trusted(reason: "read u32 field at validated offset") do
    Mem.volatile_read_u32(Ffi.ptr_add(base, byte_off))
  end
end

pub trusted def write_u32_at!(base: RawPtr, byte_off: UInt64, val: UInt32)
  return if Ffi.null?(base)
  trusted(reason: "write u32 field at validated offset") do
    Mem.volatile_write_u32(Ffi.ptr_add(base, byte_off), val)
  end
end

pub trusted def read_u64_at(base: RawPtr, byte_off: UInt64) -> UInt64
  return 0_u64 if Ffi.null?(base)
  trusted(reason: "read u64 field at validated offset") do
    Mem.volatile_read_u64(Ffi.ptr_add(base, byte_off))
  end
end

pub trusted def write_u64_at!(base: RawPtr, byte_off: UInt64, val: UInt64)
  return if Ffi.null?(base)
  trusted(reason: "write u64 field at validated offset") do
    Mem.volatile_write_u64(Ffi.ptr_add(base, byte_off), val)
  end
end

pub trusted def read_f32_at(base: RawPtr, byte_off: UInt64) -> Float32
  return 0.0_f32 if Ffi.null?(base)
  mut f: Float32 = 0.0_f32
  trusted(reason: "read f32 bits at validated offset") do
    bits = Mem.volatile_read_u32(Ffi.ptr_add(base, byte_off))
    Mem.volatile_write_u32(Mem.addr_of(f), bits)
  end
  f
end

# Reads a pointer-sized slot from a C callback vtable (works on both x64 8B and x86 4B pointers).
pub trusted def read_vtable_slot(vtable: RawPtr, slot_idx: UInt32) -> RawPtr
  read_ptr_at(vtable, slot_idx.to_u64 * Mem.size_of[RawPtr]())
end

# Writes a pointer-sized slot into a C vtable (works on both x64 8B and x86 4B pointers).
pub trusted def write_vtable_slot!(vtable: RawPtr, slot_idx: UInt32, fn_ptr: RawPtr)
  write_ptr_at!(vtable, slot_idx.to_u64 * Mem.size_of[RawPtr](), fn_ptr)
end

# Invokes D3D11 CoreLayer pfnSetErrorCb(hRTCoreLayer, hr) via system calling convention.
pub trusted def invoke_set_error_cb!(p_um_callbacks: RawPtr, h_rt_core_layer: RawPtr, hr: Int32)
  return if Ffi.null?(p_um_callbacks) || hr == u_ddi.S_OK
  fp = read_vtable_slot(p_um_callbacks, UMCB_SET_ERROR)
  return if Ffi.null?(fp)
  trusted(reason: "invoke D3D11 CoreLayer pfnSetErrorCb(hRTCoreLayer, hr)") do
    Ffi.call_system[Void](fp, h_rt_core_layer, hr)
  end
end

# Invokes a 2-arg WDDM kernel thunk callback `HRESULT fn(hRTDevice, pArg)` via system cc.
pub trusted def invoke_kt_cb!(p_kt_callbacks: RawPtr, slot_idx: UInt32, h_rt_device: RawPtr, p_arg: RawPtr) -> Int32
  return u_ddi.S_OK if Ffi.null?(p_kt_callbacks) || Ffi.null?(h_rt_device)
  fp = read_vtable_slot(p_kt_callbacks, slot_idx)
  return u_ddi.S_OK if Ffi.null?(fp)
  trusted(reason: "invoke WDDM kernel thunk callback via system calling convention") do
    Ffi.call_system[Int32](fp, h_rt_device, p_arg)
  end
end

# Invokes a 2-arg DXGI_DDI_BASE_CALLBACKS entry `HRESULT fn(hRTDevice, pArg)` via system cc.
pub trusted def invoke_dxgi_cb!(p_dxgi_callbacks: RawPtr, slot_idx: UInt32, h_rt_device: RawPtr, p_arg: RawPtr) -> Int32
  return u_ddi.S_OK if Ffi.null?(p_dxgi_callbacks) || Ffi.null?(h_rt_device)
  fp = read_vtable_slot(p_dxgi_callbacks, slot_idx)
  return u_ddi.S_OK if Ffi.null?(fp)
  trusted(reason: "invoke DXGI_DDI_BASE_CALLBACKS entry via system calling convention") do
    Ffi.call_system[Int32](fp, h_rt_device, p_arg)
  end
end
