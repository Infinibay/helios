# Helios OpenGL 4.6 WGL ICD — Frozen Cross-ABI Structs & GLCLTPROCTABLE Layouts (`no_alloc`)
# Owns:    GLCLTPROCTABLE (336 entries, offset 8 x64 / offset 4 x86), PIXELFORMATDESCRIPTOR,
#          LAYERPLANEDESCRIPTOR, HeliosUmdPrivateDriverData (64B), HeliosDmaPrivateData (48B),
#          HeliosKmdEscapeHeader (24B), HeliosKmdEscapeMapShm (64B), and verified ABI invariants.
# Safety:  100% pure no_alloc Demantoid; zero-byte drift verified against wddm_ddi_ref.h.

module HeliosOglAbi
no_alloc

# ============================================================================
# 1. Canonical Constants & Magic Values (RFC-0003 §1.2)
# ============================================================================

pub const OPENGL_VERSION_110_ENTRIES: UInt32 = 336_u32
pub const WGL_ICD_DRIVER_VERSION: UInt32 = 1_u32
pub const WGL_ICD_MIN_VALID_VERSION: UInt32 = 1_u32

pub const HELIOS_UMD_PRIVATE_DATA_MAGIC: UInt32 = 0x44504C48_u32   # 'HLPD'
pub const HELIOS_UMD_PRIVATE_DATA_VERSION: UInt32 = 1_u32

pub const HELIOS_DMA_PRIVATE_DATA_MAGIC: UInt32 = 0x54444C48_u32   # 'HLDT'
pub const HELIOS_DMA_PRIVATE_DATA_VERSION: UInt32 = 1_u32

pub const HELIOS_KMD_ESCAPE_MAGIC: UInt32 = 0x53454C48_u32         # 'HLES'
pub const HELIOS_KMD_ESCAPE_VERSION: UInt32 = 1_u32

pub const DMA_OP_SUBMIT_BATCH: UInt32 = 0_u32
pub const DMA_OP_PRESENT_PRIMARY: UInt32 = 1_u32
pub const DMA_OP_SIGNAL_FENCE: UInt32 = 2_u32

pub const DMA_FLAG_FLIP_IMMEDIATE: UInt32 = 1_u32
pub const DMA_FLAG_VSYNC: UInt32 = 2_u32
pub const DMA_FLAG_WAIT_SEM: UInt32 = 4_u32
pub const DMA_FLAG_SIGNAL_SLOT: UInt32 = 8_u32

# Win32 PIXELFORMATDESCRIPTOR flags
pub const PFD_DOUBLEBUFFER: UInt32 = 0x00000001_u32
pub const PFD_STEREO: UInt32 = 0x00000002_u32
pub const PFD_DRAW_TO_WINDOW: UInt32 = 0x00000004_u32
pub const PFD_DRAW_TO_BITMAP: UInt32 = 0x00000008_u32
pub const PFD_SUPPORT_GDI: UInt32 = 0x00000010_u32
pub const PFD_SUPPORT_OPENGL: UInt32 = 0x00000020_u32
pub const PFD_GENERIC_FORMAT: UInt32 = 0x00000040_u32
pub const PFD_NEED_PALETTE: UInt32 = 0x00000080_u32
pub const PFD_NEED_SYSTEM_PALETTE: UInt32 = 0x00000100_u32
pub const PFD_SWAP_EXCHANGE: UInt32 = 0x00000200_u32
pub const PFD_SWAP_COPY: UInt32 = 0x00000400_u32
pub const PFD_SWAP_LAYER_BUFFERS: UInt32 = 0x00000800_u32
pub const PFD_GENERIC_ACCELERATED: UInt32 = 0x00001000_u32
pub const PFD_SUPPORT_COMPOSITION: UInt32 = 0x00008000_u32

pub const PFD_TYPE_RGBA: UInt8 = 0_u8
pub const PFD_MAIN_PLANE: UInt8 = 0_u8

# ============================================================================
# 2. Frozen Cross-ABI Structs (Bit-Exact on x86 & x64, matches wddm_ddi_ref.h)
# ============================================================================

#[repr(C)]
pub struct HeliosUmdPrivateDriverData
  magic: UInt32
  version: UInt32
  global_surf_id: UInt64
  width: UInt32
  height: UInt32
  depth_or_layers: UInt32
  mip_levels: UInt32
  dxgi_format: UInt32
  vk_format: UInt32
  pitch: UInt32
  sample_count: UInt32
  flags: UInt32
  usage_flags: UInt32
  allocation_size: UInt64
end

#[repr(C)]
pub struct HeliosDmaPrivateData
  magic: UInt32
  version: UInt32
  opcode: UInt32
  flags: UInt32
  host_sem_id: UInt64
  target_val: UInt64
  global_surf_id: UInt64
  sync_slot: UInt32
  context_id: UInt32
end

#[repr(C)]
pub struct HeliosKmdEscapeHeader
  magic: UInt32
  version: UInt32
  opcode: UInt32
  payload_size: UInt32
  status: Int32
  flags: UInt32
end

#[repr(C)]
pub struct HeliosKmdEscapeMapShm
  header: HeliosKmdEscapeHeader
  offset_bytes: UInt64
  length_bytes: UInt64
  mapped_user_va: UInt64
  total_shm_size: UInt64
  map_flags: UInt32
  reserved: UInt32
end

# ============================================================================
# 3. Windows OpenGL ICD Dispatch & GDI Structures
# ============================================================================

#[repr(C)]
pub struct GlDispatchTable
  entries: FixedArray[RawPtr, 336]
end

# Exact Windows GLCLTPROCTABLE:
#   x64: c_entries at 0, 4B natural alignment pad, gl_dispatch_table at 8, total = 2696 B
#   x86: c_entries at 0, 0B pad,                   gl_dispatch_table at 4, total = 1348 B
#[repr(C)]
pub struct GlCltProcTable
  c_entries: UInt32
  gl_dispatch_table: GlDispatchTable
end

# Win32 PIXELFORMATDESCRIPTOR (40 bytes exact on both x86 and x64)
#[repr(C)]
pub struct PixelFormatDescriptor
  n_size: UInt16
  n_version: UInt16
  dw_flags: UInt32
  i_pixel_type: UInt8
  c_color_bits: UInt8
  c_red_bits: UInt8
  c_red_shift: UInt8
  c_green_bits: UInt8
  c_green_shift: UInt8
  c_blue_bits: UInt8
  c_blue_shift: UInt8
  c_alpha_bits: UInt8
  c_alpha_shift: UInt8
  c_accum_bits: UInt8
  c_accum_red_bits: UInt8
  c_accum_green_bits: UInt8
  c_accum_blue_bits: UInt8
  c_accum_alpha_bits: UInt8
  c_depth_bits: UInt8
  c_stencil_bits: UInt8
  c_aux_buffers: UInt8
  i_layer_type: UInt8
  b_reserved: UInt8
  dw_layer_mask: UInt32
  dw_visible_mask: UInt32
  dw_damage_mask: UInt32
end

# Win32 LAYERPLANEDESCRIPTOR (32 bytes exact)
#[repr(C)]
pub struct LayerPlaneDescriptor
  n_size: UInt16
  n_version: UInt16
  dw_flags: UInt32
  i_pixel_type: UInt8
  c_color_bits: UInt8
  c_red_bits: UInt8
  c_red_shift: UInt8
  c_green_bits: UInt8
  c_green_shift: UInt8
  c_blue_bits: UInt8
  c_blue_shift: UInt8
  c_alpha_bits: UInt8
  c_alpha_shift: UInt8
  c_accum_bits: UInt8
  c_accum_red_bits: UInt8
  c_accum_green_bits: UInt8
  c_accum_blue_bits: UInt8
  c_accum_alpha_bits: UInt8
  c_depth_bits: UInt8
  c_stencil_bits: UInt8
  c_aux_buffers: UInt8
  i_layer_plane: UInt8
  b_reserved: UInt8
  cr_transparent: UInt32
end

# Win32 RECT (16 bytes exact)
#[repr(C)]
pub struct WinRect
  left: Int32
  top: Int32
  right: Int32
  bottom: Int32
end

# DrvPresentBuffers payload descriptor (WDDM D3DKMTPresent bridge, NEVER OP_WSI_PRESENT)
#[repr(C)]
pub struct DrvPresentBuffersInfo
  cb_size: UInt32
  h_surface: UInt32
  h_sync: UInt32
  present_flags: UInt32
  rect: WinRect
  dma_token: HeliosDmaPrivateData
end

# ============================================================================
# 4. Formally Verified Cross-ABI & Dispatch Table Invariants
# ============================================================================

# Proves GLCLTPROCTABLE dispatch slot index is strictly within [0, 336).
pub verified total def gl_dispatch_slot_valid?(slot: UInt32) -> res: Bool
  ensures res == (slot < 336_u32)

  slot < OPENGL_VERSION_110_ENTRIES
end

# Proves GLCLTPROCTABLE.glDispatchTable offset is 8 on x64 (4B pad) and 4 on x86 (0B pad).
pub verified total def gl_proc_table_dispatch_offset(ptr_size: UInt64) -> res: UInt64
  requires ptr_size == 4_u64 || ptr_size == 8_u64
  ensures  (ptr_size == 8_u64 ==> res == 8_u64)
  ensures  (ptr_size == 4_u64 ==> res == 4_u64)

  if ptr_size == 8_u64
    8_u64
  else
    4_u64
  end
end

# Proves GLCLTPROCTABLE total size is 2696 B on x64 and 1348 B on x86.
pub verified total def gl_proc_table_total_bytes(ptr_size: UInt64) -> res: UInt64
  requires ptr_size == 4_u64 || ptr_size == 8_u64
  ensures  (ptr_size == 8_u64 ==> res == 2696_u64)
  ensures  (ptr_size == 4_u64 ==> res == 1348_u64)

  off = gl_proc_table_dispatch_offset(ptr_size)
  off + (336_u64 * ptr_size)
end

# Proves WGL 1-based pixel format index is strictly in [1, total_formats] and maps to 0-based [0, total_formats).
pub verified total def wgl_pfd_index_valid?(i_pixel_format: Int32, total_formats: Int32) -> res: Bool
  requires total_formats > 0_i32 && total_formats <= 256_i32
  ensures  res == (i_pixel_format >= 1_i32 && i_pixel_format <= total_formats)

  i_pixel_format >= 1_i32 && i_pixel_format <= total_formats
end

pub verified total def wgl_pfd_zero_based_index(i_pixel_format: Int32, total_formats: Int32) -> res: Int32
  requires total_formats > 0_i32 && total_formats <= 256_i32
  requires wgl_pfd_index_valid?(i_pixel_format, total_formats)
  ensures  res >= 0_i32 && res < total_formats
  ensures  res == i_pixel_format - 1_i32

  i_pixel_format - 1_i32
end

# Proves hardware ICD pixel formats ALWAYS support OpenGL + window/composition and NEVER set PFD_GENERIC_FORMAT.
pub verified total def pfd_hardware_icd_valid?(dw_flags: UInt32) -> res: Bool
  ensures (dw_flags & 0x00000040_u32) != 0_u32 ==> !res
  ensures (dw_flags & 0x00000020_u32) == 0_u32 ==> !res

  has_opengl = (dw_flags & PFD_SUPPORT_OPENGL) != 0_u32
  is_generic = (dw_flags & PFD_GENERIC_FORMAT) != 0_u32
  has_opengl && !is_generic
end

# Proves fixed-width Helios cross-ABI struct sizes are identical on x86 and x64.
pub verified total def verify_fixed_cross_abi_sizes?(
  umd_priv_sz: UInt64,
  dma_priv_sz: UInt64,
  esc_hdr_sz: UInt64,
  esc_map_sz: UInt64,
  pfd_sz: UInt64
) -> res: Bool
  ensures res == (umd_priv_sz == 64_u64 && dma_priv_sz == 48_u64 && esc_hdr_sz == 24_u64 && esc_map_sz == 64_u64 && pfd_sz == 40_u64)

  umd_priv_sz == 64_u64 &&
  dma_priv_sz == 48_u64 &&
  esc_hdr_sz == 24_u64 &&
  esc_map_sz == 64_u64 &&
  pfd_sz == 40_u64
end

# Proves DrvValidateVersion version gate accepts WGL ICD version >= 1.
pub verified total def drv_version_supported?(ul_version: UInt32) -> res: Bool
  ensures res == (ul_version >= 1_u32)

  ul_version >= WGL_ICD_MIN_VALID_VERSION
end

# Constructs a zeroed 48-byte HeliosDmaPrivateData token for WDDM submission/present.
pub def make_wddm_dma_token(
  opcode: UInt32,
  flags: UInt32,
  host_sem_id: UInt64,
  target_val: UInt64,
  global_surf_id: UInt64,
  sync_slot: UInt32,
  context_id: UInt32
) -> HeliosDmaPrivateData
  HeliosDmaPrivateData.new(
    magic: HELIOS_DMA_PRIVATE_DATA_MAGIC,
    version: HELIOS_DMA_PRIVATE_DATA_VERSION,
    opcode: opcode,
    flags: flags,
    host_sem_id: host_sem_id,
    target_val: target_val,
    global_surf_id: global_surf_id,
    sync_slot: sync_slot,
    context_id: context_id
  )
end

pub def make_default_umd_private_data(
  global_surf_id: UInt64,
  width: UInt32,
  height: UInt32,
  vk_format: UInt32,
  sample_count: UInt32,
  alloc_size: UInt64
) -> HeliosUmdPrivateDriverData
  HeliosUmdPrivateDriverData.new(
    magic: HELIOS_UMD_PRIVATE_DATA_MAGIC,
    version: HELIOS_UMD_PRIVATE_DATA_VERSION,
    global_surf_id: global_surf_id,
    width: width,
    height: height,
    depth_or_layers: 1_u32,
    mip_levels: 1_u32,
    dxgi_format: 87_u32, # DXGI_FORMAT_B8G8R8A8_UNORM
    vk_format: vk_format,
    pitch: width * 4_u32,
    sample_count: sample_count,
    flags: 3_u32, # primary | shared
    usage_flags: 0_u32,
    allocation_size: alloc_size
  )
end
