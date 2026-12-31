# Helios OpenGL 4.6 WGL ICD — Package Entrypoint & Formal Verification Composition Theorems (`no_alloc`)
# Owns:    Cross-module verified composition theorems locked in specs.lock for OGL-01..OGL-05.
# Safety:  100% pure no_alloc Demantoid (0 C/H files, dm verify --all-modules --audit-specs clean).

module HeliosOglMain
no_alloc

import ogl_abi as oabi
import gl_enums as gl
import gl_wire as gwire
import gl_objects as objs
import gl_state_core as core
import gl_compat_ffp as ffp
import wgl_pfd as pfd
import wgl_icd as wgl

# ============================================================================
# 1. Cross-Module Formally Verified Composition Theorems (Locked in specs.lock)
# ============================================================================

# Proves GLCLTPROCTABLE x64 (offset 8, 2696B) & x86 (offset 4, 1348B) + 336-slot bounds + 1-based PFD indexing.
pub verified total def verify_ogl_abi_and_wgl_invariants?(
  slot: UInt32,
  pfd_idx: Int32,
  pfd_flags: UInt32
) -> res: Bool
  requires slot < 336_u32
  requires pfd_idx >= 1_i32 && pfd_idx <= 12_i32
  requires (pfd_flags & 0x00000020_u32) != 0_u32
  requires (pfd_flags & 0x00000040_u32) == 0_u32
  ensures  res == true

  oabi.gl_dispatch_slot_valid?(slot) &&
  oabi.gl_proc_table_dispatch_offset(8_u64) == 8_u64 &&
  oabi.gl_proc_table_dispatch_offset(4_u64) == 4_u64 &&
  oabi.gl_proc_table_total_bytes(8_u64) == 2696_u64 &&
  oabi.gl_proc_table_total_bytes(4_u64) == 1348_u64 &&
  oabi.wgl_pfd_index_valid?(pfd_idx, 12_i32) &&
  oabi.wgl_pfd_zero_based_index(pfd_idx, 12_i32) >= 0_i32 &&
  oabi.pfd_hardware_icd_valid?(pfd_flags) &&
  oabi.verify_fixed_cross_abi_sizes?(64_u64, 48_u64, 24_u64, 64_u64, 40_u64) &&
  oabi.drv_version_supported?(1_u32)
end

# Proves GL unpack stride and buffer sub-range overflow-free bounds.
pub verified total def verify_ogl_stride_and_range_invariants?(
  width: UInt64,
  bpp: UInt64,
  alignment: UInt64,
  buf_size: UInt64,
  offset: UInt64,
  length: UInt64
) -> res: Bool
  requires width >= 1_u64 && width <= 4096_u64
  requires bpp >= 1_u64 && bpp <= 16_u64
  requires alignment == 1_u64 || alignment == 2_u64 || alignment == 4_u64 || alignment == 8_u64
  requires offset <= buf_size && length <= buf_size - offset
  ensures  res == true

  stride = gl.gl_pixel_row_stride(width, 0_u64, bpp, alignment)
  rng_ok = gl.gl_buffer_range_valid?(buf_size, offset, length)
  (stride % alignment) == 0_u64 &&
  stride >= width * bpp &&
  rng_ok
end

# Proves default-FBO Y-flip, ARB_clip_control & non-drop glMemoryBarrier invariants.
pub verified total def verify_ogl_yflip_and_barrier_invariants?(
  fbo_h: Int64,
  vp_y: Int64,
  vp_h: Int64,
  barriers: UInt32
) -> res: Bool
  requires fbo_h >= 1 && fbo_h <= 8192
  requires vp_y >= 0 && vp_y <= fbo_h
  requires vp_h >= 1 && vp_h <= 8192
  requires barriers != 0_u32
  ensures  res == true

  y_vk = gl.gl_yflip_viewport_y(true, fbo_h, vp_y)
  h_vk = gl.gl_yflip_viewport_h(true, vp_h)
  vk_acc = gl.gl_barrier_to_vk_access(barriers)
  y_vk == fbo_h - vp_y &&
  h_vk == 0 - vp_h &&
  vk_acc != 0_u64 &&
  gl.gl_clip_control_neg_one?(gl.GL_NEGATIVE_ONE_TO_ONE) &&
  !gl.gl_clip_control_neg_one?(gl.GL_ZERO_TO_ONE)
end

# Proves WDDM present guard (zero OP_WSI_PRESENT), HCMD/ring bounds, FFP stack & triangulation invariants.
pub verified total def verify_ogl_wire_and_ffp_invariants?(
  ring_head: UInt64,
  alloc_bytes: UInt64,
  raw_quad_verts: UInt32,
  lights: UInt32
) -> res: Bool
  requires ring_head <= 4194304_u64
  requires alloc_bytes >= 256_u64 && alloc_bytes <= 65536_u64
  requires raw_quad_verts >= 4_u32 && raw_quad_verts <= 512_u32
  requires lights <= 8_u32
  ensures  res == true

  off = gwire.gl_ring_alloc_offset(ring_head, alloc_bytes, 4194304_u64)
  tri_v = ffp.ffp_triangulated_vertex_count(gl.GL_QUADS, raw_quad_verts)
  spv_w = ffp.ffp_spirv_word_count(lights, 2_u32, 1_u32)
  fs_w = ffp.ffp_fs_spirv_word_count()
  off + alloc_bytes <= 4194304_u64 &&
  !gwire.gl_wddm_present_opcode_allowed?(gwire.OP_WSI_PRESENT_FORBIDDEN) &&
  gwire.gl_wddm_present_opcode_allowed?(gwire.OP_VK_SYNC_SHARED_SURFACE) &&
  gwire.gl_hcmd_record_fits?(16_u64, 16_u64, 16384_u64) &&
  tri_v >= 6_u32 &&
  spv_w >= 12_u32 && spv_w <= 128_u32 &&
  fs_w >= 12_u32 && fs_w <= 128_u32 &&
  ffp.ffp_matrix_push_valid?(0_u32, ffp.MODELVIEW_STACK_MAX) &&
  ffp.ffp_matrix_pop_valid?(1_u32) &&
  objs.gl_obj_slot_valid?(1_u32, 128_u32) &&
  objs.gl_dx_interop_lock_valid?(true, false, 1_u64)
end

# Smoke entrypoint for host verification & CLI self-check
#[cfg(not(test))]
def main -> Int32
  ok1 = verify_ogl_abi_and_wgl_invariants?(0_u32, 1_i32, oabi.PFD_DRAW_TO_WINDOW | oabi.PFD_SUPPORT_OPENGL | oabi.PFD_DOUBLEBUFFER)
  ok2 = verify_ogl_stride_and_range_invariants?(1920_u64, 4_u64, 4_u64, 65536_u64, 256_u64, 1024_u64) &&
        verify_ogl_yflip_and_barrier_invariants?(1080, 0, 1080, gl.GL_SHADER_STORAGE_BARRIER_BIT)
  ok3 = verify_ogl_wire_and_ffp_invariants?(0_u64, 256_u64, 8_u32, 4_u32)
  mut st = wgl.WglIcdState.init
  cid = st.create_context!(0x1000_u64, 0_i32, 4_u8, 6_u8, true, false, false, 0_u32)
  if ok1 && ok2 && ok3 && cid == 1_u32
    0_i32
  else
    1_i32
  end
end
