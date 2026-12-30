# Helios OpenGL 4.6 WGL ICD — ShareGroup Objects, Context-Local Tables & WGL_NV_DX_interop2 (`no_alloc`)
# Owns:    Shared buffers/textures/samplers/shaders/programs/syncs/DX-interop objects +
#          per-context VAOs/FBOs/TransformFeedback/ProgramPipelines/Queries.
# Safety:  100% pure no_alloc Demantoid; fixed-capacity tables with verified handle/slot bounds.

module HeliosGlObjects
no_alloc

import gl_enums as gl

# ============================================================================
# 1. Fixed Table Capacities & Verified Slot Bounds
# ============================================================================

pub const MAX_GL_BUFFERS: Int64 = 128
pub const MAX_GL_TEXTURES: Int64 = 128
pub const MAX_GL_SAMPLERS: Int64 = 64
pub const MAX_GL_SHADERS: Int64 = 64
pub const MAX_GL_PROGRAMS: Int64 = 64
pub const MAX_GL_SYNCS: Int64 = 32
pub const MAX_GL_VAOS: Int64 = 64
pub const MAX_GL_FBOS: Int64 = 32
pub const MAX_GL_XFB_OBJS: Int64 = 16
pub const MAX_GL_QUERIES: Int64 = 32
pub const MAX_DX_INTEROP_DEVS: Int64 = 8
pub const MAX_DX_INTEROP_OBJS: Int64 = 32

pub verified total def gl_obj_slot_valid?(name: UInt32, max_slots: UInt32) -> res: Bool
  requires max_slots >= 1_u32 && max_slots <= 1024_u32
  ensures  res == (name >= 1_u32 && name <= max_slots)

  name >= 1_u32 && name <= max_slots
end

pub verified total def gl_dx_interop_lock_valid?(
  registered: Bool,
  already_locked: Bool,
  global_surf_id: UInt64
) -> res: Bool
  ensures res == (registered && !already_locked && global_surf_id != 0_u64)

  registered && !already_locked && global_surf_id != 0_u64
end

# ============================================================================
# 2. Shared Object Descriptors (Buffers, Textures, Samplers, Shaders, Sync, DX Interop)
# ============================================================================

pub struct GlBufferObj
  in_use: Bool
  name: UInt32
  target: UInt32
  size: UInt64
  storage_flags: UInt32
  immutable: Bool
  persistent_coherent: Bool
  orphan_gen: UInt32
  vk_buffer_id: UInt64
  shm_offset: UInt64
  mapped: Bool
  map_offset: UInt64
  map_length: UInt64
end

impl GlBufferObj
  pub def empty -> GlBufferObj
    GlBufferObj.new(
      in_use: false, name: 0_u32, target: 0_u32, size: 0_u64, storage_flags: 0_u32,
      immutable: false, persistent_coherent: false, orphan_gen: 0_u32,
      vk_buffer_id: 0_u64, shm_offset: 0_u64, mapped: false, map_offset: 0_u64, map_length: 0_u64
    )
  end
end

pub struct GlTextureObj
  in_use: Bool
  name: UInt32
  target: UInt32
  internal_format: UInt32
  vk_format: UInt32
  width: UInt32
  height: UInt32
  depth: UInt32
  mip_levels: UInt32
  samples: UInt32
  immutable: Bool
  is_view: Bool
  parent_tex: UInt32
  swizzle_rgba: UInt32
  vk_image_id: UInt64
  global_surf_id: UInt64
end

impl GlTextureObj
  pub def empty -> GlTextureObj
    GlTextureObj.new(
      in_use: false, name: 0_u32, target: 0_u32, internal_format: gl.GL_RGBA8,
      vk_format: gl.VK_FORMAT_R8G8B8A8_UNORM, width: 0_u32, height: 0_u32, depth: 1_u32,
      mip_levels: 1_u32, samples: 1_u32, immutable: false, is_view: false, parent_tex: 0_u32,
      swizzle_rgba: 0x03020100_u32, vk_image_id: 0_u64, global_surf_id: 0_u64
    )
  end
end

pub struct GlShaderObj
  in_use: Bool
  name: UInt32
  stage: UInt32
  is_spirv: Bool
  compiled: Bool
  specialized: Bool
  source_hash: UInt64
  vk_shader_module_id: UInt64
end

impl GlShaderObj
  pub def empty -> GlShaderObj
    GlShaderObj.new(
      in_use: false, name: 0_u32, stage: 0_u32, is_spirv: false,
      compiled: false, specialized: false, source_hash: 0_u64, vk_shader_module_id: 0_u64
    )
  end
end

pub struct GlProgramObj
  in_use: Bool
  name: UInt32
  vs_shader: UInt32
  fs_shader: UInt32
  gs_shader: UInt32
  tcs_shader: UInt32
  tes_shader: UInt32
  cs_shader: UInt32
  linked: Bool
  separable: Bool
  push_ubo_bytes: UInt32
  pipeline_hash: UInt64
end

impl GlProgramObj
  pub def empty -> GlProgramObj
    GlProgramObj.new(
      in_use: false, name: 0_u32, vs_shader: 0_u32, fs_shader: 0_u32,
      gs_shader: 0_u32, tcs_shader: 0_u32, tes_shader: 0_u32, cs_shader: 0_u32,
      linked: false, separable: false, push_ubo_bytes: 0_u32, pipeline_hash: 0_u64
    )
  end
end

pub struct GlSyncObj
  in_use: Bool
  name: UInt32
  condition: UInt32
  flags: UInt32
  host_sem_id: UInt64
  target_val: UInt64
  signaled: Bool
end

impl GlSyncObj
  pub def empty -> GlSyncObj
    GlSyncObj.new(
      in_use: false, name: 0_u32, condition: 0_u32, flags: 0_u32,
      host_sem_id: 0_u64, target_val: 0_u64, signaled: false
    )
  end
end

# WGL_NV_DX_interop2 device & registered object (aliases identical host VkImage via global_surf_id!)
pub struct GlDxInteropDevice
  in_use: Bool
  handle_id: UInt32
  dx_device_ptr: UInt64
  share_group_id: UInt32
end

impl GlDxInteropDevice
  pub def empty -> GlDxInteropDevice
    GlDxInteropDevice.new(in_use: false, handle_id: 0_u32, dx_device_ptr: 0_u64, share_group_id: 0_u32)
  end
end

pub struct GlDxInteropObject
  in_use: Bool
  handle_id: UInt32
  dev_id: UInt32
  dx_resource_ptr: UInt64
  gl_name: UInt32
  gl_type: UInt32
  access: UInt32
  global_surf_id: UInt64
  locked: Bool
  sync_timeline_val: UInt64
end

impl GlDxInteropObject
  pub def empty -> GlDxInteropObject
    GlDxInteropObject.new(
      in_use: false, handle_id: 0_u32, dev_id: 0_u32, dx_resource_ptr: 0_u64,
      gl_name: 0_u32, gl_type: 0_u32, access: 0_u32, global_surf_id: 0_u64,
      locked: false, sync_timeline_val: 0_u64
    )
  end
end

# ============================================================================
# 3. Context-Local Tables (VAOs, FBOs, Transform Feedback, Queries)
# ============================================================================

pub struct GlVertexAttribState
  enabled: Bool
  size: UInt8
  attrib_type: UInt32
  normalized: Bool
  stride: UInt32
  offset: UInt64
  vbo_name: UInt32
  divisor: UInt32
  needs_3comp_conv: Bool
end

impl GlVertexAttribState
  pub def empty -> GlVertexAttribState
    GlVertexAttribState.new(
      enabled: false, size: 4_u8, attrib_type: 0x1406_u32, normalized: false,
      stride: 0_u32, offset: 0_u64, vbo_name: 0_u32, divisor: 0_u32, needs_3comp_conv: false
    )
  end
end

pub struct GlVaoObj
  in_use: Bool
  name: UInt32
  ebo_name: UInt32
  attribs: FixedArray[GlVertexAttribState, 16]
end

impl GlVaoObj
  pub def empty -> GlVaoObj
    GlVaoObj.new(
      in_use: false, name: 0_u32, ebo_name: 0_u32,
      attribs: FixedArray.filled(GlVertexAttribState.empty)
    )
  end
end

pub struct GlFboObj
  in_use: Bool
  name: UInt32
  color_tex: FixedArray[UInt32, 8]
  color_level: FixedArray[UInt32, 8]
  depth_tex: UInt32
  stencil_tex: UInt32
  width: UInt32
  height: UInt32
  samples: UInt32
  srgb_capable: Bool
end

impl GlFboObj
  pub def empty -> GlFboObj
    GlFboObj.new(
      in_use: false, name: 0_u32,
      color_tex: FixedArray.filled(0_u32),
      color_level: FixedArray.filled(0_u32),
      depth_tex: 0_u32, stencil_tex: 0_u32,
      width: 0_u32, height: 0_u32, samples: 1_u32, srgb_capable: false
    )
  end
end

pub struct GlQueryObj
  in_use: Bool
  name: UInt32
  target: UInt32
  active: Bool
  result_u64: UInt64
  vk_query_index: UInt32
end

impl GlQueryObj
  pub def empty -> GlQueryObj
    GlQueryObj.new(in_use: false, name: 0_u32, target: 0_u32, active: false, result_u64: 0_u64, vk_query_index: 0_u32)
  end
end

# ============================================================================
# 4. GlShareGroup Container & Lifecycle Operations
# ============================================================================

pub struct GlShareGroup
  group_id: UInt32
  ref_count: UInt32
  next_vk_id: UInt64
  next_surf_id: UInt64
  buffers: FixedArray[GlBufferObj, 128]
  textures: FixedArray[GlTextureObj, 128]
  shaders: FixedArray[GlShaderObj, 64]
  programs: FixedArray[GlProgramObj, 64]
  syncs: FixedArray[GlSyncObj, 32]
  dx_devs: FixedArray[GlDxInteropDevice, 8]
  dx_objs: FixedArray[GlDxInteropObject, 32]
end

impl GlShareGroup
  pub def init(group_id: UInt32) -> GlShareGroup
    GlShareGroup.new(
      group_id: group_id,
      ref_count: 1_u32,
      next_vk_id: 0x1000_u64,
      next_surf_id: 0x1_0000_u64,
      buffers: FixedArray.filled(GlBufferObj.empty),
      textures: FixedArray.filled(GlTextureObj.empty),
      shaders: FixedArray.filled(GlShaderObj.empty),
      programs: FixedArray.filled(GlProgramObj.empty),
      syncs: FixedArray.filled(GlSyncObj.empty),
      dx_devs: FixedArray.filled(GlDxInteropDevice.empty),
      dx_objs: FixedArray.filled(GlDxInteropObject.empty)
    )
  end

  pub def alloc_buffer! -> UInt32
    i: Int64 = 0
    while i < MAX_GL_BUFFERS
      if !@buffers[i].in_use
        id = (i + 1).to_u32
        vk_id = @next_vk_id
        @next_vk_id += 1_u64
        @buffers[i] = GlBufferObj.empty
        @buffers[i].in_use = true
        @buffers[i].name = id
        @buffers[i].vk_buffer_id = vk_id
        return id
      end
      i += 1
    end
    0_u32
  end

  pub def buffer_storage!(name: UInt32, size: UInt64, flags: UInt32, immutable: Bool) -> Bool
    return false if !gl_obj_slot_valid?(name, MAX_GL_BUFFERS.to_u32)
    idx = (name - 1_u32).to_i64
    return false if !@buffers[idx].in_use
    return false if @buffers[idx].immutable
    @buffers[idx].size = size
    @buffers[idx].storage_flags = flags
    @buffers[idx].immutable = immutable
    pers = (flags & gl.GL_MAP_PERSISTENT_BIT) != 0_u32
    coh = (flags & gl.GL_MAP_COHERENT_BIT) != 0_u32
    @buffers[idx].persistent_coherent = pers && coh
    @buffers[idx].orphan_gen += 1_u32
    true
  end

  pub def alloc_texture!(target: UInt32) -> UInt32
    i: Int64 = 0
    while i < MAX_GL_TEXTURES
      if !@textures[i].in_use
        id = (i + 1).to_u32
        vk_id = @next_vk_id
        @next_vk_id += 1_u64
        @textures[i] = GlTextureObj.empty
        @textures[i].in_use = true
        @textures[i].name = id
        @textures[i].target = target
        @textures[i].vk_image_id = vk_id
        return id
      end
      i += 1
    end
    0_u32
  end

  pub def texture_storage_2d!(
    name: UInt32,
    levels: UInt32,
    internal_fmt: UInt32,
    width: UInt32,
    height: UInt32,
    samples: UInt32,
    immutable: Bool
  ) -> Bool
    return false if !gl_obj_slot_valid?(name, MAX_GL_TEXTURES.to_u32)
    return false if width == 0_u32 || height == 0_u32 || levels == 0_u32
    vk_fmt = gl.gl_internal_format_to_vk(internal_fmt)
    return false if vk_fmt == gl.VK_FORMAT_UNDEFINED
    idx = (name - 1_u32).to_i64
    return false if !@textures[idx].in_use || @textures[idx].immutable
    @textures[idx].internal_format = internal_fmt
    @textures[idx].vk_format = vk_fmt
    @textures[idx].width = width
    @textures[idx].height = height
    @textures[idx].mip_levels = levels
    @textures[idx].samples = if samples == 0_u32 then 1_u32 else samples end
    @textures[idx].immutable = immutable
    true
  end

  pub def texture_view!(view_name: UInt32, target: UInt32, orig_tex: UInt32, internal_fmt: UInt32) -> Bool
    return false if !gl_obj_slot_valid?(view_name, MAX_GL_TEXTURES.to_u32)
    return false if !gl_obj_slot_valid?(orig_tex, MAX_GL_TEXTURES.to_u32)
    vk_fmt = gl.gl_internal_format_to_vk(internal_fmt)
    return false if vk_fmt == gl.VK_FORMAT_UNDEFINED
    oi = (orig_tex - 1_u32).to_i64
    vi = (view_name - 1_u32).to_i64
    return false if !@textures[oi].in_use || !@textures[oi].immutable
    @textures[vi] = @textures[oi]
    @textures[vi].name = view_name
    @textures[vi].target = target
    @textures[vi].internal_format = internal_fmt
    @textures[vi].vk_format = vk_fmt
    @textures[vi].is_view = true
    @textures[vi].parent_tex = orig_tex
    true
  end

  pub def alloc_shader!(stage: UInt32) -> UInt32
    i: Int64 = 0
    while i < MAX_GL_SHADERS
      if !@shaders[i].in_use
        id = (i + 1).to_u32
        vk_id = @next_vk_id
        @next_vk_id += 1_u64
        @shaders[i] = GlShaderObj.empty
        @shaders[i].in_use = true
        @shaders[i].name = id
        @shaders[i].stage = stage
        @shaders[i].vk_shader_module_id = vk_id
        return id
      end
      i += 1
    end
    0_u32
  end

  pub def alloc_program! -> UInt32
    i: Int64 = 0
    while i < MAX_GL_PROGRAMS
      if !@programs[i].in_use
        id = (i + 1).to_u32
        @programs[i] = GlProgramObj.empty
        @programs[i].in_use = true
        @programs[i].name = id
        return id
      end
      i += 1
    end
    0_u32
  end

  pub def alloc_sync!(condition: UInt32, flags: UInt32, sem_id: UInt64, target_val: UInt64) -> UInt32
    i: Int64 = 0
    while i < MAX_GL_SYNCS
      if !@syncs[i].in_use
        id = (i + 1).to_u32
        @syncs[i] = GlSyncObj.new(
          in_use: true, name: id, condition: condition, flags: flags,
          host_sem_id: sem_id, target_val: target_val, signaled: false
        )
        return id
      end
      i += 1
    end
    0_u32
  end

  # WGL_NV_DX_interop2: open interop handle bound to a D3D11/D3D12 device pointer.
  pub def dx_open_device!(dx_dev_ptr: UInt64) -> UInt32
    return 0_u32 if dx_dev_ptr == 0_u64
    i: Int64 = 0
    while i < MAX_DX_INTEROP_DEVS
      if !@dx_devs[i].in_use
        id = (i + 1).to_u32
        @dx_devs[i] = GlDxInteropDevice.new(
          in_use: true, handle_id: id, dx_device_ptr: dx_dev_ptr, share_group_id: @group_id
        )
        return id
      end
      i += 1
    end
    0_u32
  end

  pub def dx_close_device!(dev_id: UInt32) -> Bool
    return false if !gl_obj_slot_valid?(dev_id, MAX_DX_INTEROP_DEVS.to_u32)
    idx = (dev_id - 1_u32).to_i64
    return false if !@dx_devs[idx].in_use
    @dx_devs[idx] = GlDxInteropDevice.empty
    true
  end

  # Registers a D3D11/D3D12 shared resource as a GL texture/renderbuffer sharing identical `global_surf_id`.
  pub def dx_register_object!(
    dev_id: UInt32,
    dx_res_ptr: UInt64,
    gl_name: UInt32,
    gl_type: UInt32,
    access: UInt32,
    global_surf_id: UInt64
  ) -> UInt32
    return 0_u32 if !gl_obj_slot_valid?(dev_id, MAX_DX_INTEROP_DEVS.to_u32)
    return 0_u32 if dx_res_ptr == 0_u64 || gl_name == 0_u32
    eff_surf = if global_surf_id != 0_u64
      global_surf_id
    else
      s = @next_surf_id
      @next_surf_id += 1_u64
      s
    end
    i: Int64 = 0
    while i < MAX_DX_INTEROP_OBJS
      if !@dx_objs[i].in_use
        id = (i + 1).to_u32
        @dx_objs[i] = GlDxInteropObject.new(
          in_use: true, handle_id: id, dev_id: dev_id, dx_resource_ptr: dx_res_ptr,
          gl_name: gl_name, gl_type: gl_type, access: access, global_surf_id: eff_surf,
          locked: false, sync_timeline_val: 0_u64
        )
        # Bind identical global_surf_id onto the GL texture object for zero-copy aliasing
        if gl_obj_slot_valid?(gl_name, MAX_GL_TEXTURES.to_u32)
          ti = (gl_name - 1_u32).to_i64
          if @textures[ti].in_use
            @textures[ti].global_surf_id = eff_surf
          end
        end
        return id
      end
      i += 1
    end
    0_u32
  end

  pub def dx_lock_object!(obj_id: UInt32, timeline_val: UInt64) -> Bool
    return false if !gl_obj_slot_valid?(obj_id, MAX_DX_INTEROP_OBJS.to_u32)
    idx = (obj_id - 1_u32).to_i64
    o = @dx_objs[idx]
    return false if !gl_dx_interop_lock_valid?(o.in_use, o.locked, o.global_surf_id)
    @dx_objs[idx].locked = true
    @dx_objs[idx].sync_timeline_val = timeline_val
    true
  end

  pub def dx_unlock_object!(obj_id: UInt32, timeline_val: UInt64) -> Bool
    return false if !gl_obj_slot_valid?(obj_id, MAX_DX_INTEROP_OBJS.to_u32)
    idx = (obj_id - 1_u32).to_i64
    return false if !@dx_objs[idx].in_use || !@dx_objs[idx].locked
    @dx_objs[idx].locked = false
    @dx_objs[idx].sync_timeline_val = timeline_val
    true
  end

  pub def dx_unregister_object!(obj_id: UInt32) -> Bool
    return false if !gl_obj_slot_valid?(obj_id, MAX_DX_INTEROP_OBJS.to_u32)
    idx = (obj_id - 1_u32).to_i64
    return false if !@dx_objs[idx].in_use || @dx_objs[idx].locked
    @dx_objs[idx] = GlDxInteropObject.empty
    true
  end
end
