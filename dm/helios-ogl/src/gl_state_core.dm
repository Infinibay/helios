# Helios OpenGL 4.6 WGL ICD — OpenGL 1.1-4.6 Core State Machine & Vulkan HCMD Emission (`no_alloc`)
# Owns:    GlContextState (GL 1.1-3.3 Core + GL 4.0-4.6 Compute/SSBO/Images/Indirect/DSA/Sync/ClipControl/SPIR-V),
#          dynamic EDS1/2/3 state tracking, 64-entry PSO LRU cache, and WDDM present submission.
# Safety:  100% pure no_alloc Demantoid; presents strictly through WDDM DrvPresentBuffers/D3DKMTPresent.

module HeliosGlStateCore
no_alloc

import ogl_abi as oabi
import gl_enums as gl
import gl_wire as gwire
import gl_objects as objs

# ============================================================================
# 1. PSO LRU Cache & Dynamic State Structures
# ============================================================================

pub const MAX_PSO_CACHE_SLOTS: Int64 = 64

pub struct GlPsoCacheEntry
  in_use: Bool
  key_hash: UInt64
  vk_pipeline_id: UInt64
  last_used_seq: UInt64
end

impl GlPsoCacheEntry
  pub def empty -> GlPsoCacheEntry
    GlPsoCacheEntry.new(in_use: false, key_hash: 0_u64, vk_pipeline_id: 0_u64, last_used_seq: 0_u64)
  end
end

pub struct GlPsoCache
  entries: FixedArray[GlPsoCacheEntry, 64]
  next_pipe_id: UInt64
  clock_seq: UInt64
  hits: UInt64
  misses: UInt64
end

impl GlPsoCache
  pub def init -> GlPsoCache
    GlPsoCache.new(
      entries: FixedArray.filled(GlPsoCacheEntry.empty),
      next_pipe_id: 0x5000_u64,
      clock_seq: 0_u64,
      hits: 0_u64,
      misses: 0_u64
    )
  end

  pub def lookup_or_insert!(key_hash: UInt64) -> UInt64
    @clock_seq += 1_u64
    i: Int64 = 0
    evict_idx: Int64 = 0
    oldest_seq: UInt64 = 0xFFFFFFFFFFFFFFFF_u64
    while i < MAX_PSO_CACHE_SLOTS
      if @entries[i].in_use && @entries[i].key_hash == key_hash
        @entries[i].last_used_seq = @clock_seq
        @hits += 1_u64
        return @entries[i].vk_pipeline_id
      end
      if !@entries[i].in_use
        evict_idx = i
        oldest_seq = 0_u64
      elsif @entries[i].last_used_seq < oldest_seq
        oldest_seq = @entries[i].last_used_seq
        evict_idx = i
      end
      i += 1
    end
    pipe_id = @next_pipe_id
    @next_pipe_id += 1_u64
    @entries[evict_idx] = GlPsoCacheEntry.new(
      in_use: true, key_hash: key_hash, vk_pipeline_id: pipe_id, last_used_seq: @clock_seq
    )
    @misses += 1_u64
    pipe_id
  end
end

# ============================================================================
# 2. Core OpenGL 4.6 Context State Machine
# ============================================================================

pub struct GlContextState
  ctx_id: UInt32
  share_group_id: UInt32
  major_version: UInt8
  minor_version: UInt8
  compat_profile: Bool
  robust_access: Bool
  no_error_mode: Bool
  debug_enabled: Bool
  last_error: UInt32

  # Default framebuffer geometry (updated via GetClientRect lazy resize)
  default_fbo_width: Int32
  default_fbo_height: Int32
  default_fbo_surf_id: UInt64
  swap_interval: Int32
  allow_tearing: Bool

  # Active bindings
  bound_vao: UInt32
  bound_draw_fbo: UInt32
  bound_read_fbo: UInt32
  bound_program: UInt32
  bound_pipeline: UInt32
  bound_vbo: UInt32
  bound_ebo: UInt32
  bound_ubo: UInt32
  bound_ssbo: UInt32
  bound_pbo_pack: UInt32
  bound_pbo_unpack: UInt32
  bound_indirect_buf: UInt32
  bound_dispatch_indirect_buf: UInt32
  bound_param_buf: UInt32
  bound_atomic_buf: UInt32
  bound_xfb_buf: UInt32
  active_tex_unit: UInt32
  bound_tex2d: FixedArray[UInt32, 32]
  bound_image_tex: FixedArray[UInt32, 8]
  bound_ubo_slots: FixedArray[UInt32, 16]
  bound_ssbo_slots: FixedArray[UInt32, 16]
  bound_xfb_slots: FixedArray[UInt32, 4]

  # Viewport / Scissor / Clip Control / Pixel Store
  vp_x: Int32
  vp_y: Int32
  vp_w: Int32
  vp_h: Int32
  scissor_x: Int32
  scissor_y: Int32
  scissor_w: Int32
  scissor_h: Int32
  clip_origin: UInt32
  clip_depth_mode: UInt32
  unpack_alignment: UInt32
  unpack_row_length: UInt32
  pack_alignment: UInt32
  pack_row_length: UInt32
  patch_vertices: UInt32
  provoking_vertex_mode: UInt32
  line_stipple_factor: UInt32
  line_stipple_pattern: UInt16

  # Dynamic enable bitmask (EDS1/2/3):
  # bit0=cull, bit1=depth_test, bit2=stencil, bit3=blend, bit4=scissor,
  # bit5=depth_clamp, bit6=srgb, bit7=line_stipple, bit8=raster_discard, bit9=xfb_active
  enable_bits: UInt32

  # Context-local object tables
  vaos: FixedArray[objs.GlVaoObj, 64]
  fbos: FixedArray[objs.GlFboObj, 32]
  queries: FixedArray[objs.GlQueryObj, 32]

  # Command recording, Push-UBO ring, PSO cache & timeline tracking
  hcmd: gwire.GlHcmdBuffer
  push_ubo_ring: gwire.GlStreamRing
  pso_cache: GlPsoCache
  host_sem_id: UInt64
  timeline_seq: UInt64
  draw_calls: UInt64
  dispatch_calls: UInt64
  present_count: UInt64
end

impl GlContextState
  pub def init(
    ctx_id: UInt32,
    share_group_id: UInt32,
    major: UInt8,
    minor: UInt8,
    compat: Bool
  ) -> GlContextState
    GlContextState.new(
      ctx_id: ctx_id,
      share_group_id: share_group_id,
      major_version: major,
      minor_version: minor,
      compat_profile: compat,
      robust_access: false,
      no_error_mode: false,
      debug_enabled: false,
      last_error: gl.GL_NO_ERROR,
      default_fbo_width: 1280_i32,
      default_fbo_height: 720_i32,
      default_fbo_surf_id: 0x2_0000_u64 + ctx_id.to_u64,
      swap_interval: 1_i32,
      allow_tearing: true,
      bound_vao: 0_u32,
      bound_draw_fbo: 0_u32,
      bound_read_fbo: 0_u32,
      bound_program: 0_u32,
      bound_pipeline: 0_u32,
      bound_vbo: 0_u32,
      bound_ebo: 0_u32,
      bound_ubo: 0_u32,
      bound_ssbo: 0_u32,
      bound_pbo_pack: 0_u32,
      bound_pbo_unpack: 0_u32,
      bound_indirect_buf: 0_u32,
      bound_dispatch_indirect_buf: 0_u32,
      bound_param_buf: 0_u32,
      bound_atomic_buf: 0_u32,
      bound_xfb_buf: 0_u32,
      active_tex_unit: 0_u32,
      bound_tex2d: FixedArray.filled(0_u32),
      bound_image_tex: FixedArray.filled(0_u32),
      bound_ubo_slots: FixedArray.filled(0_u32),
      bound_ssbo_slots: FixedArray.filled(0_u32),
      bound_xfb_slots: FixedArray.filled(0_u32),
      vp_x: 0_i32,
      vp_y: 0_i32,
      vp_w: 1280_i32,
      vp_h: 720_i32,
      scissor_x: 0_i32,
      scissor_y: 0_i32,
      scissor_w: 1280_i32,
      scissor_h: 720_i32,
      clip_origin: gl.GL_LOWER_LEFT,
      clip_depth_mode: gl.GL_NEGATIVE_ONE_TO_ONE,
      unpack_alignment: 4_u32,
      unpack_row_length: 0_u32,
      pack_alignment: 4_u32,
      pack_row_length: 0_u32,
      patch_vertices: 3_u32,
      provoking_vertex_mode: 0x8E4E_u32, # GL_LAST_VERTEX_CONVENTION
      line_stipple_factor: 1_u32,
      line_stipple_pattern: 0xFFFF_u16,
      enable_bits: 0_u32,
      vaos: FixedArray.filled(objs.GlVaoObj.empty),
      fbos: FixedArray.filled(objs.GlFboObj.empty),
      queries: FixedArray.filled(objs.GlQueryObj.empty),
      hcmd: gwire.GlHcmdBuffer.init,
      push_ubo_ring: gwire.GlStreamRing.init(gwire.GL_STREAM_RING_CAP),
      pso_cache: GlPsoCache.init,
      host_sem_id: 0x9000_u64 + ctx_id.to_u64,
      timeline_seq: 0_u64,
      draw_calls: 0_u64,
      dispatch_calls: 0_u64,
      present_count: 0_u64
    )
  end

  pub def set_error!(err: UInt32)
    return if @no_error_mode
    if @last_error == gl.GL_NO_ERROR
      @last_error = err
    end
  end

  pub def get_error! -> UInt32
    e = @last_error
    @last_error = gl.GL_NO_ERROR
    e
  end

  # Updates default FBO size lazily when Win32 GetClientRect changes.
  pub def resize_default_fbo!(w: Int32, h: Int32)
    return if w <= 0_i32 || h <= 0_i32
    if w != @default_fbo_width || h != @default_fbo_height
      @default_fbo_width = w
      @default_fbo_height = h
      @vp_w = w
      @vp_h = h
      @scissor_w = w
      @scissor_h = h
    end
  end

  pub def set_capability!(cap: UInt32, enabled: Bool)
    bit: UInt32 = if cap == gl.GL_CULL_FACE then 1_u32
    elsif cap == gl.GL_DEPTH_TEST then 2_u32
    elsif cap == gl.GL_STENCIL_TEST then 4_u32
    elsif cap == gl.GL_BLEND then 8_u32
    elsif cap == gl.GL_SCISSOR_TEST then 16_u32
    elsif cap == gl.GL_DEPTH_CLAMP then 32_u32
    elsif cap == gl.GL_FRAMEBUFFER_SRGB then 64_u32
    elsif cap == gl.GL_LINE_STIPPLE then 128_u32
    elsif cap == gl.GL_RASTERIZER_DISCARD then 256_u32
    else 0_u32
    end
    return if bit == 0_u32
    if enabled
      @enable_bits = @enable_bits | bit
    else
      @enable_bits = @enable_bits & (bit ^ 0xFFFFFFFF_u32)
    end
    if cap == gl.GL_LINE_STIPPLE
      _ = @hcmd.push_rec4!(gwire.CMD_OP_SET_LINE_STIPPLE_ENABLE, if enabled then 1_u32 else 0_u32 end, 0_u32, 0_u32, 0_u32)
    end
  end

  pub def viewport!(x: Int32, y: Int32, w: Int32, h: Int32)
    if w < 0_i32 || h < 0_i32
      set_error!(gl.GL_INVALID_VALUE)
      return
    end
    @vp_x = x
    @vp_y = y
    @vp_w = w
    @vp_h = h
    is_def = @bound_draw_fbo == 0_u32
    fbo_h = if @default_fbo_height >= 0_i32 && @default_fbo_height <= 16384_i32 then @default_fbo_height.to_i64 else 720 end
    cy = if y >= -16384_i32 && y <= 16384_i32 then y.to_i64 else 0 end
    ch = if h >= 0_i32 && h <= 16384_i32 then h.to_i64 else 0 end
    vk_y = gl.gl_yflip_viewport_y(is_def, fbo_h, cy).to_i32
    vk_h = gl.gl_yflip_viewport_h(is_def, ch).to_i32
    _ = @hcmd.push_rec4!(gwire.CMD_OP_SET_VIEWPORT_WITH_COUNT, x.to_u32, vk_y.to_u32, w.to_u32, vk_h.to_u32)
  end

  pub def scissor!(x: Int32, y: Int32, w: Int32, h: Int32)
    if w < 0_i32 || h < 0_i32
      set_error!(gl.GL_INVALID_VALUE)
      return
    end
    @scissor_x = x
    @scissor_y = y
    @scissor_w = w
    @scissor_h = h
    _ = @hcmd.push_rec4!(gwire.CMD_OP_SET_SCISSOR_WITH_COUNT, x.to_u32, y.to_u32, w.to_u32, h.to_u32)
  end

  # GL 4.5 ARB_clip_control -> VK_EXT_depth_clip_control (CMD_OP_SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE)
  pub def clip_control!(origin: UInt32, depth_mode: UInt32)
    if (origin != gl.GL_LOWER_LEFT && origin != gl.GL_UPPER_LEFT) ||
       (depth_mode != gl.GL_NEGATIVE_ONE_TO_ONE && depth_mode != gl.GL_ZERO_TO_ONE)
      set_error!(gl.GL_INVALID_ENUM)
      return
    end
    @clip_origin = origin
    @clip_depth_mode = depth_mode
    neg_one = if gl.gl_clip_control_neg_one?(depth_mode) then 1_u32 else 0_u32 end
    _ = @hcmd.push_rec4!(gwire.CMD_OP_SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE, neg_one, origin, depth_mode, 0_u32)
  end

  pub def bind_buffer!(target: UInt32, buffer_name: UInt32)
    if target == gl.GL_ARRAY_BUFFER
      @bound_vbo = buffer_name
    elsif target == gl.GL_ELEMENT_ARRAY_BUFFER
      @bound_ebo = buffer_name
      if objs.gl_obj_slot_valid?(@bound_vao, objs.MAX_GL_VAOS.to_u32)
        vi = (@bound_vao - 1_u32).to_i64
        if @vaos[vi].in_use
          @vaos[vi].ebo_name = buffer_name
        end
      end
    elsif target == gl.GL_UNIFORM_BUFFER
      @bound_ubo = buffer_name
    elsif target == gl.GL_SHADER_STORAGE_BUFFER
      @bound_ssbo = buffer_name
    elsif target == gl.GL_PIXEL_PACK_BUFFER
      @bound_pbo_pack = buffer_name
    elsif target == gl.GL_PIXEL_UNPACK_BUFFER
      @bound_pbo_unpack = buffer_name
    elsif target == gl.GL_DRAW_INDIRECT_BUFFER
      @bound_indirect_buf = buffer_name
    elsif target == gl.GL_DISPATCH_INDIRECT_BUFFER
      @bound_dispatch_indirect_buf = buffer_name
    elsif target == gl.GL_PARAMETER_BUFFER
      @bound_param_buf = buffer_name
    elsif target == gl.GL_ATOMIC_COUNTER_BUFFER
      @bound_atomic_buf = buffer_name
    elsif target == gl.GL_TRANSFORM_FEEDBACK_BUFFER
      @bound_xfb_buf = buffer_name
    else
      set_error!(gl.GL_INVALID_ENUM)
    end
  end

  pub def bind_buffer_base!(target: UInt32, index: UInt32, buffer_name: UInt32)
    if target == gl.GL_UNIFORM_BUFFER && index < 16_u32
      @bound_ubo_slots[index.to_i64] = buffer_name
    elsif target == gl.GL_SHADER_STORAGE_BUFFER && index < 16_u32
      @bound_ssbo_slots[index.to_i64] = buffer_name
    elsif target == gl.GL_TRANSFORM_FEEDBACK_BUFFER && index < 4_u32
      @bound_xfb_slots[index.to_i64] = buffer_name
      _ = @hcmd.push_rec4!(gwire.CMD_OP_BIND_TRANSFORM_FEEDBACK_BUFFERS, index, buffer_name, 0_u32, 0_u32)
    else
      set_error!(gl.GL_INVALID_VALUE)
    end
  end

  pub def alloc_vao! -> UInt32
    i: Int64 = 0
    while i < objs.MAX_GL_VAOS
      if !@vaos[i].in_use
        id = (i + 1).to_u32
        @vaos[i] = objs.GlVaoObj.empty
        @vaos[i].in_use = true
        @vaos[i].name = id
        return id
      end
      i += 1
    end
    0_u32
  end

  pub def alloc_fbo! -> UInt32
    i: Int64 = 0
    while i < objs.MAX_GL_FBOS
      if !@fbos[i].in_use
        id = (i + 1).to_u32
        @fbos[i] = objs.GlFboObj.empty
        @fbos[i].in_use = true
        @fbos[i].name = id
        return id
      end
      i += 1
    end
    0_u32
  end

  pub def framebuffer_texture2d!(fbo_name: UInt32, attachment: UInt32, tex_name: UInt32, level: UInt32) -> Bool
    return false if !objs.gl_obj_slot_valid?(fbo_name, objs.MAX_GL_FBOS.to_u32)
    fi = (fbo_name - 1_u32).to_i64
    return false if !@fbos[fi].in_use
    if attachment >= gl.GL_COLOR_ATTACHMENT0 && attachment < gl.GL_COLOR_ATTACHMENT0 + 8_u32
      slot = (attachment - gl.GL_COLOR_ATTACHMENT0).to_i64
      @fbos[fi].color_tex[slot] = tex_name
      @fbos[fi].color_level[slot] = level
      true
    elsif attachment == gl.GL_DEPTH_ATTACHMENT
      @fbos[fi].depth_tex = tex_name
      true
    elsif attachment == gl.GL_STENCIL_ATTACHMENT
      @fbos[fi].stencil_tex = tex_name
      true
    elsif attachment == gl.GL_DEPTH_STENCIL_ATTACHMENT
      @fbos[fi].depth_tex = tex_name
      @fbos[fi].stencil_tex = tex_name
      true
    else
      set_error!(gl.GL_INVALID_ENUM)
      false
    end
  end

  # Binds pipeline from PSO LRU cache and emits dynamic rendering + draw HCMD records.
  pub def draw_arrays_instanced!(mode: UInt32, first: Int32, count: Int32, instances: Int32)
    if count < 0_i32 || instances < 0_i32
      set_error!(gl.GL_INVALID_VALUE)
      return
    end
    return if count == 0_i32 || instances == 0_i32
    topo = gl.gl_mode_to_vk_topology(mode)
    pso_key = (@bound_program.to_u64 << 32_u64) ^ (@bound_vao.to_u64 << 16_u64) ^ @enable_bits.to_u64 ^ topo.to_u64
    pipe_id = @pso_cache.lookup_or_insert!(pso_key)
    _ = @hcmd.push_rec_u64x2!(gwire.CMD_OP_BIND_PIPELINE, 0_u64, pipe_id)
    _ = @hcmd.push_rec4!(gwire.CMD_OP_SET_CULL_FRONT_TOPOLOGY, @enable_bits & 1_u32, 0_u32, topo, 0_u32)
    _ = @hcmd.push_rec4!(gwire.CMD_OP_BEGIN_RENDERING, @bound_draw_fbo, @vp_w.to_u32, @vp_h.to_u32, 0_u32)
    _ = @hcmd.push_rec4!(gwire.CMD_OP_DRAW, count.to_u32, instances.to_u32, first.to_u32, 0_u32)
    _ = @hcmd.push_rec4!(gwire.CMD_OP_END_RENDERING, 0_u32, 0_u32, 0_u32, 0_u32)
    @draw_calls += 1_u64
  end

  pub def draw_elements_instanced!(mode: UInt32, count: Int32, idx_type: UInt32, instances: Int32, base_vtx: Int32)
    if count < 0_i32 || instances < 0_i32
      set_error!(gl.GL_INVALID_VALUE)
      return
    end
    return if count == 0_i32 || instances == 0_i32
    topo = gl.gl_mode_to_vk_topology(mode)
    pso_key = (@bound_program.to_u64 << 32_u64) ^ (@bound_vao.to_u64 << 16_u64) ^ @enable_bits.to_u64 ^ topo.to_u64 ^ idx_type.to_u64
    pipe_id = @pso_cache.lookup_or_insert!(pso_key)
    _ = @hcmd.push_rec_u64x2!(gwire.CMD_OP_BIND_PIPELINE, 0_u64, pipe_id)
    _ = @hcmd.push_rec4!(gwire.CMD_OP_BEGIN_RENDERING, @bound_draw_fbo, @vp_w.to_u32, @vp_h.to_u32, 0_u32)
    _ = @hcmd.push_rec4!(gwire.CMD_OP_DRAW_INDEXED, count.to_u32, instances.to_u32, base_vtx.to_u32, idx_type)
    _ = @hcmd.push_rec4!(gwire.CMD_OP_END_RENDERING, 0_u32, 0_u32, 0_u32, 0_u32)
    @draw_calls += 1_u64
  end

  # GL 4.3 / 4.6 MultiDrawIndirect & MultiDrawIndirectCount (VK_KHR_draw_indirect_count)
  pub def multi_draw_indirect_count!(indexed: Bool, indirect_off: UInt64, count_off: UInt64, max_draw_count: UInt32, stride: UInt32)
    op = if indexed then gwire.CMD_OP_DRAW_INDEXED_INDIRECT_COUNT else gwire.CMD_OP_DRAW_INDIRECT_COUNT end
    _ = @hcmd.push_rec4!(op, indirect_off.to_u32, count_off.to_u32, max_draw_count, stride)
    @draw_calls += 1_u64
  end

  # GL 4.3 Compute Dispatch & Indirect Compute
  pub def dispatch_compute!(gx: UInt32, gy: UInt32, gz: UInt32)
    return if gx == 0_u32 || gy == 0_u32 || gz == 0_u32
    _ = @hcmd.push_rec4!(gwire.CMD_OP_DISPATCH, gx, gy, gz, @bound_program)
    @dispatch_calls += 1_u64
  end

  pub def dispatch_compute_indirect!(indirect_off: UInt64)
    _ = @hcmd.push_rec_u64x2!(gwire.CMD_OP_DISPATCH_INDIRECT, @bound_dispatch_indirect_buf.to_u64, indirect_off)
    @dispatch_calls += 1_u64
  end

  # GL 4.2 glMemoryBarrier / glMemoryBarrierByRegion -> vkCmdPipelineBarrier2
  pub def memory_barrier!(barriers: UInt32, by_region: Bool)
    vk_access = gl.gl_barrier_to_vk_access(barriers)
    return if vk_access == 0_u64
    flags: UInt64 = if by_region then 1_u64 else 0_u64 end
    _ = @hcmd.push_rec_u64x2!(gwire.CMD_OP_PIPELINE_BARRIER2, vk_access, flags)
  end

  pub def clear!(mask: UInt32)
    return if mask == 0_u32
    _ = @hcmd.push_rec4!(gwire.CMD_OP_CLEAR_ATTACHMENTS, mask, @bound_draw_fbo, @vp_w.to_u32, @vp_h.to_u32)
  end

  pub def blit_framebuffer!(sx0: Int32, sy0: Int32, sx1: Int32, sy1: Int32, mask: UInt32)
    _ = (sx0, sy0, sx1, sy1)
    _ = @hcmd.push_rec4!(gwire.CMD_OP_BLIT_IMAGE2, @bound_read_fbo, @bound_draw_fbo, mask, 0_u32)
  end

  pub def bind_image_texture!(unit: UInt32, tex_name: UInt32)
    if unit >= 8_u32
      set_error!(gl.GL_INVALID_VALUE)
      return
    end
    @bound_image_tex[unit.to_i64] = tex_name
  end

  pub def upload_uniform_bytes!(bytes: UInt64) -> UInt64
    off = @push_ubo_ring.alloc_aligned_256!(bytes)
    _ = @hcmd.push_rec_u64x2!(gwire.CMD_OP_PUSH_CONSTANTS, off, bytes)
    off
  end

  # Advances timeline milestone, flushes HCMD buffer, and builds WDDM present info (NEVER OP_WSI_PRESENT).
  pub def prepare_wddm_present!(sync_slot: UInt32) -> oabi.DrvPresentBuffersInfo
    @timeline_seq += 1_u64
    @present_count += 1_u64
    @hcmd.mark_flushed!
    gwire.build_wddm_present_info(
      @ctx_id,
      sync_slot,
      @default_fbo_width,
      @default_fbo_height,
      @swap_interval,
      @allow_tearing,
      @host_sem_id,
      @timeline_seq,
      @default_fbo_surf_id,
      sync_slot,
      @ctx_id
    )
  end
end
