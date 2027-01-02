# Helios OpenGL 4.6 WGL ICD — Core GLSL Shader, Program & VAO Runtime Thunks
# Owns:    glCreateShader, glShaderSource, glCompileShader, glGetShaderiv, glDeleteShader,
#          glCreateProgram, glAttachShader, glLinkProgram, glGetProgramiv, glUseProgram,
#          glDeleteProgram, glGenVertexArrays, glBindVertexArray, glDeleteVertexArrays,
#          dispatching 100% through helios-shader-compiler -> VkGpuClient -> physical host RTX GPU!
# Safety:  Freestanding zero-CRT; HeapAlloc-backed object tables (zero static mut aggregates!).

module HeliosOglDllGlsl

import helios_client_core.win_heap as wheap
import shader_bridge as shb
import shm_bridge as shmb
import dll_gl_raster as rast

const MAX_GL_SHADERS: Int64 = 32
const MAX_GL_PROGRAMS: Int64 = 16
const MAX_GL_VAOS: Int64 = 32
const GL_SHADER_TYPE_ENUM: UInt32 = 0x8B4F_u32
const GL_DELETE_STATUS: UInt32 = 0x8B80_u32
const GL_COMPILE_STATUS: UInt32 = 0x8B81_u32
const GL_LINK_STATUS: UInt32 = 0x8B82_u32
const GL_INFO_LOG_LENGTH: UInt32 = 0x8B84_u32
const GL_FRAGMENT_SHADER: UInt32 = 0x8B30_u32
const GL_VERTEX_SHADER: UInt32 = 0x8B31_u32
const GL_GEOMETRY_SHADER: UInt32 = 0x8DD9_u32
const GL_TESS_EVALUATION_SHADER: UInt32 = 0x8E87_u32
const GL_TESS_CONTROL_SHADER: UInt32 = 0x8E88_u32
const GL_COMPUTE_SHADER: UInt32 = 0x91B9_u32

#[repr(C)]
struct GlShaderSlot
  in_use: UInt32
  shader_type: UInt32
  compile_status: UInt32
  pad0: UInt32
  src_ptr: RawPtr
  src_len: UInt64
  vk_shader_h: UInt64
end

#[repr(C)]
struct GlProgramSlot
  in_use: UInt32
  vs_id: UInt32
  fs_id: UInt32
  link_status: UInt32
  vk_pipe_h: UInt64
end

#[repr(C)]
struct GlGlslTables
  shaders: FixedArray[GlShaderSlot, 32]
  progs: FixedArray[GlProgramSlot, 16]
  vao_used: FixedArray[UInt32, 32]
  active_prog: UInt32
  active_vao: UInt32
end

static mut G_GLSL_TABLES_PTR: RawPtr = Ffi.null

trusted def ensure_tables! -> RawPtr
  return G_GLSL_TABLES_PTR if !Ffi.null?(G_GLSL_TABLES_PTR)
  p = wheap.win_heap_alloc_zeroed(Mem.size_of[GlGlslTables](), 8_u64)
  G_GLSL_TABLES_PTR = p
  p
end

trusted def shader_slot_ptr(tbl: RawPtr, id: UInt32) -> RawPtr
  return Ffi.null if Ffi.null?(tbl) || id == 0_u32 || id.to_i64 > MAX_GL_SHADERS
  base = Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :shaders]().to_i64)
  Ffi.ptr_add(base, (id - 1_u32).to_i64 * Mem.size_of[GlShaderSlot]().to_i64)
end

trusted def prog_slot_ptr(tbl: RawPtr, id: UInt32) -> RawPtr
  return Ffi.null if Ffi.null?(tbl) || id == 0_u32 || id.to_i64 > MAX_GL_PROGRAMS
  base = Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :progs]().to_i64)
  Ffi.ptr_add(base, (id - 1_u32).to_i64 * Mem.size_of[GlProgramSlot]().to_i64)
end

trusted def read_ptr_at(p: RawPtr) -> RawPtr
  if Mem.size_of[RawPtr]() == 4_u64
    Ffi.ptr_add(Ffi.null, Mem.volatile_read_u32(p).to_i64)
  else
    Ffi.ptr_add(Ffi.null, Mem.volatile_read_u64(p).to_i64)
  end
end

trusted def write_ptr_at(p: RawPtr, val: RawPtr)
  v = val
  if Mem.size_of[RawPtr]() == 4_u64
    Mem.volatile_write_u32(p, Mem.volatile_read_u32(Mem.addr_of(v)))
  else
    Mem.volatile_write_u64(p, Mem.volatile_read_u64(Mem.addr_of(v)))
  end
end

trusted def cstr_len_bounded(p: RawPtr, max_n: UInt64) -> UInt64
  return 0_u64 if Ffi.null?(p)
  mut i: UInt64 = 0_u64
  while i < max_n
    break if Mem.volatile_read_u8(Ffi.ptr_add(p, i.to_i64)) == 0_u8
    i += 1_u64
  end
  i
end

# Returns the active GLSL program's host VkPipeline handle (0 if FFP/no program bound).
pub trusted def active_program_vk_pipeline -> UInt64
  tbl = G_GLSL_TABLES_PTR
  return 0_u64 if Ffi.null?(tbl)
  pid = Mem.volatile_read_u32(Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :active_prog]().to_i64))
  return 0_u64 if pid == 0_u32
  ps = prog_slot_ptr(tbl, pid)
  return 0_u64 if Ffi.null?(ps)
  Mem.volatile_read_u64(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :vk_pipe_h]().to_i64))
end

pub trusted def destroy_glsl_tables!
  tbl = G_GLSL_TABLES_PTR
  return if Ffi.null?(tbl)
  sess = rast.active_shm_session
  mut i: UInt32 = 1_u32
  while i <= MAX_GL_SHADERS.to_u32
    ss = shader_slot_ptr(tbl, i)
    if !Ffi.null?(ss) && Mem.volatile_read_u32(ss) != 0_u32
      sp = read_ptr_at(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :src_ptr]().to_i64))
      sl = Mem.volatile_read_u64(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :src_len]().to_i64))
      vh = Mem.volatile_read_u64(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :vk_shader_h]().to_i64))
      wheap.win_heap_free(sp, sl, 8_u64) if !Ffi.null?(sp)
      shmb.ogl_gpu_destroy_shader!(sess, vh) if vh != 0_u64 && !Ffi.null?(sess)
    end
    i += 1_u32
  end
  mut j: UInt32 = 1_u32
  while j <= MAX_GL_PROGRAMS.to_u32
    ps = prog_slot_ptr(tbl, j)
    if !Ffi.null?(ps) && Mem.volatile_read_u32(ps) != 0_u32
      ph = Mem.volatile_read_u64(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :vk_pipe_h]().to_i64))
      shmb.ogl_gpu_destroy_pipeline!(sess, ph) if ph != 0_u64 && !Ffi.null?(sess)
    end
    j += 1_u32
  end
  wheap.win_heap_free(tbl, Mem.size_of[GlGlslTables](), 8_u64)
  G_GLSL_TABLES_PTR = Ffi.null
end

# ============================================================================
# 1. OpenGL 2.0–4.6 Shader & Program Entrypoints (`wglGetProcAddress`)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def gl_create_shader_thunk(shader_type: UInt32) -> UInt32
  valid_stage = shader_type == GL_VERTEX_SHADER || shader_type == GL_FRAGMENT_SHADER ||
                shader_type == GL_GEOMETRY_SHADER || shader_type == GL_TESS_CONTROL_SHADER ||
                shader_type == GL_TESS_EVALUATION_SHADER || shader_type == GL_COMPUTE_SHADER
  return 0_u32 if !valid_stage
  tbl = ensure_tables!
  return 0_u32 if Ffi.null?(tbl)
  mut i: UInt32 = 1_u32
  while i <= MAX_GL_SHADERS.to_u32
    ss = shader_slot_ptr(tbl, i)
    if Mem.volatile_read_u32(ss) == 0_u32
      wheap.fs_zero_bytes!(ss, Mem.size_of[GlShaderSlot]())
      Mem.volatile_write_u32(ss, 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :shader_type]().to_i64), shader_type)
      return i
    end
    i += 1_u32
  end
  0_u32
end

#[extern_c(no_unwind, system)]
pub trusted def gl_shader_source_thunk(shader: UInt32, count: Int32, strings: RawPtr, lengths: RawPtr)
  return if count <= 0_i32 || Ffi.null?(strings)
  tbl = G_GLSL_TABLES_PTR
  ss = shader_slot_ptr(tbl, shader)
  return if Ffi.null?(ss) || Mem.volatile_read_u32(ss) == 0_u32

  ps = Mem.size_of[RawPtr]().to_i64
  mut total: UInt64 = 0_u64
  mut i: Int32 = 0_i32
  while i < count
    s_i = read_ptr_at(Ffi.ptr_add(strings, i.to_i64 * ps))
    if !Ffi.null?(s_i)
      len_i = if !Ffi.null?(lengths)
        lv = Mem.volatile_read_u32(Ffi.ptr_add(lengths, i.to_i64 * 4)).to_i32
        if lv < 0_i32 then cstr_len_bounded(s_i, shb.MAX_GLSL_SOURCE_BYTES) else lv.to_u64 end
      else
        cstr_len_bounded(s_i, shb.MAX_GLSL_SOURCE_BYTES)
      end
      return if len_i > shb.MAX_GLSL_SOURCE_BYTES || len_i > shb.MAX_GLSL_SOURCE_BYTES - total
      total += len_i
    end
    i += 1_i32
  end
  return if total == 0_u64 || total > shb.MAX_GLSL_SOURCE_BYTES

  # Allocate new buffer BEFORE freeing old_p so OOM never leaves a dangling src_ptr (double-free!)
  buf = wheap.win_heap_alloc_zeroed(total + 1_u64, 8_u64)
  return if Ffi.null?(buf)
  old_p = read_ptr_at(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :src_ptr]().to_i64))
  old_l = Mem.volatile_read_u64(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :src_len]().to_i64))
  wheap.win_heap_free(old_p, old_l, 8_u64) if !Ffi.null?(old_p)
  mut pos: UInt64 = 0_u64
  i = 0_i32
  while i < count
    s_i = read_ptr_at(Ffi.ptr_add(strings, i.to_i64 * ps))
    if !Ffi.null?(s_i)
      len_i = if !Ffi.null?(lengths)
        lv = Mem.volatile_read_u32(Ffi.ptr_add(lengths, i.to_i64 * 4)).to_i32
        if lv < 0_i32 then cstr_len_bounded(s_i, shb.MAX_GLSL_SOURCE_BYTES) else lv.to_u64 end
      else
        cstr_len_bounded(s_i, shb.MAX_GLSL_SOURCE_BYTES)
      end
      if len_i > 0_u64 && pos + len_i <= total
        wheap.fs_copy_bytes!(Ffi.ptr_add(buf, pos.to_i64), s_i, len_i)
        pos += len_i
      end
    end
    i += 1_i32
  end
  write_ptr_at(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :src_ptr]().to_i64), buf)
  Mem.volatile_write_u64(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :src_len]().to_i64), total + 1_u64)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_compile_shader_thunk(shader: UInt32)
  tbl = G_GLSL_TABLES_PTR
  ss = shader_slot_ptr(tbl, shader)
  return if Ffi.null?(ss) || Mem.volatile_read_u32(ss) == 0_u32
  src_p = read_ptr_at(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :src_ptr]().to_i64))
  src_l = Mem.volatile_read_u64(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :src_len]().to_i64))
  stype = Mem.volatile_read_u32(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :shader_type]().to_i64))
  Mem.volatile_write_u32(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :compile_status]().to_i64), 0_u32)
  return if Ffi.null?(src_p) || src_l <= 1_u64

  compiled = shb.compile_glsl_to_spirv(src_p, src_l - 1_u64, stype)
  return if !compiled.ok || Ffi.null?(compiled.ptr)
  sess = rast.active_shm_session
  old_h = Mem.volatile_read_u64(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :vk_shader_h]().to_i64))
  if old_h != 0_u64
    shmb.ogl_gpu_destroy_shader!(sess, old_h) if !Ffi.null?(sess)
    Mem.volatile_write_u64(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :vk_shader_h]().to_i64), 0_u64)
  end
  vk_h = shmb.ogl_gpu_create_shader!(sess, compiled.ptr, compiled.byte_len)
  shb.free_compiled_spirv!(compiled.ptr, compiled.byte_len)
  if vk_h != 0_u64
    Mem.volatile_write_u64(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :vk_shader_h]().to_i64), vk_h)
    Mem.volatile_write_u32(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :compile_status]().to_i64), 1_u32)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def gl_get_shaderiv_thunk(shader: UInt32, pname: UInt32, params: RawPtr)
  return if Ffi.null?(params)
  ss = shader_slot_ptr(G_GLSL_TABLES_PTR, shader)
  if Ffi.null?(ss) || Mem.volatile_read_u32(ss) == 0_u32
    Mem.volatile_write_u32(params, 0_u32)
    return
  end
  if pname == GL_COMPILE_STATUS
    Mem.volatile_write_u32(params, Mem.volatile_read_u32(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :compile_status]().to_i64)))
  elsif pname == GL_SHADER_TYPE_ENUM
    Mem.volatile_write_u32(params, Mem.volatile_read_u32(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :shader_type]().to_i64)))
  elsif pname == GL_DELETE_STATUS || pname == GL_INFO_LOG_LENGTH
    Mem.volatile_write_u32(params, 0_u32)
  else
    Mem.volatile_write_u32(params, 0_u32)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def gl_delete_shader_thunk(shader: UInt32)
  ss = shader_slot_ptr(G_GLSL_TABLES_PTR, shader)
  return if Ffi.null?(ss) || Mem.volatile_read_u32(ss) == 0_u32
  sp = read_ptr_at(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :src_ptr]().to_i64))
  sl = Mem.volatile_read_u64(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :src_len]().to_i64))
  vh = Mem.volatile_read_u64(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :vk_shader_h]().to_i64))
  wheap.win_heap_free(sp, sl, 8_u64) if !Ffi.null?(sp)
  shmb.ogl_gpu_destroy_shader!(rast.active_shm_session, vh) if vh != 0_u64
  wheap.fs_zero_bytes!(ss, Mem.size_of[GlShaderSlot]())
end

#[extern_c(no_unwind, system)]
pub trusted def gl_create_program_thunk -> UInt32
  tbl = ensure_tables!
  return 0_u32 if Ffi.null?(tbl)
  mut j: UInt32 = 1_u32
  while j <= MAX_GL_PROGRAMS.to_u32
    ps = prog_slot_ptr(tbl, j)
    if Mem.volatile_read_u32(ps) == 0_u32
      wheap.fs_zero_bytes!(ps, Mem.size_of[GlProgramSlot]())
      Mem.volatile_write_u32(ps, 1_u32)
      return j
    end
    j += 1_u32
  end
  0_u32
end

#[extern_c(no_unwind, system)]
pub trusted def gl_attach_shader_thunk(program: UInt32, shader: UInt32)
  tbl = G_GLSL_TABLES_PTR
  ps = prog_slot_ptr(tbl, program)
  ss = shader_slot_ptr(tbl, shader)
  return if Ffi.null?(ps) || Ffi.null?(ss) || Mem.volatile_read_u32(ps) == 0_u32 || Mem.volatile_read_u32(ss) == 0_u32
  st = Mem.volatile_read_u32(Ffi.ptr_add(ss, Mem.offset_of[GlShaderSlot, :shader_type]().to_i64))
  if st == GL_VERTEX_SHADER
    Mem.volatile_write_u32(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :vs_id]().to_i64), shader)
  elsif st == GL_FRAGMENT_SHADER
    Mem.volatile_write_u32(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :fs_id]().to_i64), shader)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def gl_link_program_thunk(program: UInt32)
  tbl = G_GLSL_TABLES_PTR
  ps = prog_slot_ptr(tbl, program)
  return if Ffi.null?(ps) || Mem.volatile_read_u32(ps) == 0_u32
  Mem.volatile_write_u32(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :link_status]().to_i64), 0_u32)
  vs_id = Mem.volatile_read_u32(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :vs_id]().to_i64))
  fs_id = Mem.volatile_read_u32(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :fs_id]().to_i64))
  vss = shader_slot_ptr(tbl, vs_id)
  fss = shader_slot_ptr(tbl, fs_id)
  return if Ffi.null?(vss) || Ffi.null?(fss)
  vs_h = Mem.volatile_read_u64(Ffi.ptr_add(vss, Mem.offset_of[GlShaderSlot, :vk_shader_h]().to_i64))
  fs_h = Mem.volatile_read_u64(Ffi.ptr_add(fss, Mem.offset_of[GlShaderSlot, :vk_shader_h]().to_i64))
  return if vs_h == 0_u64 || fs_h == 0_u64

  sess = rast.active_shm_session
  old_p = Mem.volatile_read_u64(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :vk_pipe_h]().to_i64))
  if old_p != 0_u64
    shmb.ogl_gpu_destroy_pipeline!(sess, old_p) if !Ffi.null?(sess)
    Mem.volatile_write_u64(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :vk_pipe_h]().to_i64), 0_u64)
  end
  pipe_h = shmb.ogl_gpu_create_program_pipeline!(sess, vs_h, fs_h)
  if pipe_h != 0_u64
    Mem.volatile_write_u64(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :vk_pipe_h]().to_i64), pipe_h)
    Mem.volatile_write_u32(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :link_status]().to_i64), 1_u32)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def gl_get_programiv_thunk(program: UInt32, pname: UInt32, params: RawPtr)
  return if Ffi.null?(params)
  ps = prog_slot_ptr(G_GLSL_TABLES_PTR, program)
  if Ffi.null?(ps) || Mem.volatile_read_u32(ps) == 0_u32
    Mem.volatile_write_u32(params, 0_u32)
    return
  end
  if pname == GL_LINK_STATUS
    Mem.volatile_write_u32(params, Mem.volatile_read_u32(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :link_status]().to_i64)))
  else
    Mem.volatile_write_u32(params, 0_u32)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def gl_use_program_thunk(program: UInt32)
  tbl = ensure_tables!
  return if Ffi.null?(tbl)
  if program != 0_u32
    ps = prog_slot_ptr(tbl, program)
    return if Ffi.null?(ps) || Mem.volatile_read_u32(ps) == 0_u32
  end
  Mem.volatile_write_u32(Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :active_prog]().to_i64), program)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_delete_program_thunk(program: UInt32)
  tbl = G_GLSL_TABLES_PTR
  ps = prog_slot_ptr(tbl, program)
  return if Ffi.null?(ps) || Mem.volatile_read_u32(ps) == 0_u32
  ph = Mem.volatile_read_u64(Ffi.ptr_add(ps, Mem.offset_of[GlProgramSlot, :vk_pipe_h]().to_i64))
  shmb.ogl_gpu_destroy_pipeline!(rast.active_shm_session, ph) if ph != 0_u64
  if Mem.volatile_read_u32(Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :active_prog]().to_i64)) == program
    Mem.volatile_write_u32(Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :active_prog]().to_i64), 0_u32)
  end
  wheap.fs_zero_bytes!(ps, Mem.size_of[GlProgramSlot]())
end

# ============================================================================
# 2. OpenGL 3.0–4.6 Vertex Array Object (VAO) Entrypoints
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def gl_gen_vertex_arrays_thunk(n: Int32, arrays: RawPtr)
  return if n <= 0_i32 || Ffi.null?(arrays)
  tbl = ensure_tables!
  return if Ffi.null?(tbl)
  base = Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :vao_used]().to_i64)
  mut k: Int32 = 0_i32
  while k < n
    mut assigned: UInt32 = 0_u32
    mut s: Int64 = 0
    while s < MAX_GL_VAOS
      if Mem.volatile_read_u32(Ffi.ptr_add(base, s * 4)) == 0_u32
        Mem.volatile_write_u32(Ffi.ptr_add(base, s * 4), 1_u32)
        assigned = (s + 1).to_u32
        break
      end
      s += 1
    end
    Mem.volatile_write_u32(Ffi.ptr_add(arrays, k.to_i64 * 4), assigned)
    k += 1_i32
  end
end

#[extern_c(no_unwind, system)]
pub trusted def gl_bind_vertex_array_thunk(vao: UInt32)
  tbl = ensure_tables!
  return if Ffi.null?(tbl)
  Mem.volatile_write_u32(Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :active_vao]().to_i64), vao)
end

#[extern_c(no_unwind, system)]
pub trusted def gl_delete_vertex_arrays_thunk(n: Int32, arrays: RawPtr)
  return if n <= 0_i32 || Ffi.null?(arrays)
  tbl = G_GLSL_TABLES_PTR
  return if Ffi.null?(tbl)
  base = Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :vao_used]().to_i64)
  mut k: Int32 = 0_i32
  while k < n
    v = Mem.volatile_read_u32(Ffi.ptr_add(arrays, k.to_i64 * 4))
    if v >= 1_u32 && v.to_i64 <= MAX_GL_VAOS
      Mem.volatile_write_u32(Ffi.ptr_add(base, (v - 1_u32).to_i64 * 4), 0_u32)
      if Mem.volatile_read_u32(Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :active_vao]().to_i64)) == v
        Mem.volatile_write_u32(Ffi.ptr_add(tbl, Mem.offset_of[GlGlslTables, :active_vao]().to_i64), 0_u32)
      end
    end
    k += 1_i32
  end
end
