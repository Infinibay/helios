# Helios Shader Compiler — Verified 10-Section Logical SPIR-V 1.5/1.6 Binary Emitter
# Owns:    Deduplicated capabilities/extensions/GLSL.std.450, auto SPIR-V 1.4+ EntryPoint interface,
#          canonical Type/Const interning, hoisted Function OpVariables, structured CFG emission
# Flow:    Frontends (DXBC/GLSL/DXIL) -> SpirvBuilder -> spirv_verify -> Array[UInt32] / Array[UInt8]
# Safety:  100% pure Demantoid; OpMemoryModel Logical GLSL450 ONLY (PhysicalStorageBuffer64 forbidden)

module HeliosShaderSpirvEmit

import spirv_ops as ops
import spirv_types as types
import spirv_verify as verify

pub struct SpirvBuilder
  version: UInt32
  next_id: UInt32
  capabilities: Array[UInt32]
  extensions: Array[String]
  glsl_ext_id: UInt32
  exec_model: UInt32
  entry_fn_id: UInt32
  entry_name: String
  entry_interface_ids: Array[UInt32]
  entry_interface_scs: Array[UInt32]
  exec_modes: Array[UInt32]
  debug_words: Array[UInt32]
  decorations: Array[UInt32]
  tc: types.TypeConstTables
  globals: Array[UInt32]
  fn_header_words: Array[UInt32]
  fn_locals: Array[UInt32]
  fn_body_words: Array[UInt32]
  fn_defined: Bool
  block_terminated: Bool
  extra_fn_words: Array[UInt32]
end

def contains_u32?(arr: Array[UInt32], v: UInt32) -> Bool
  i: Int64 = 0
  while i < arr.size
    return true if arr[i] == v
    i += 1
  end
  false
end

def contains_str?(arr: Array[String], s: StrView) -> Bool
  i: Int64 = 0
  while i < arr.size
    return true if arr[i] == s
    i += 1
  end
  false
end

def push_inst!(mut dst: Array[UInt32], opcode: UInt32, args: Array[UInt32])
  wc = (1 + args.size).to_u32
  dst.push!((wc << 16_u32) | opcode)
  i: Int64 = 0
  while i < args.size
    dst.push!(args[i])
    i += 1
  end
end

def push_inst0!(mut dst: Array[UInt32], opcode: UInt32)
  dst.push!((1_u32 << 16_u32) | opcode)
end

def push_inst1!(mut dst: Array[UInt32], opcode: UInt32, a0: UInt32)
  dst.push!((2_u32 << 16_u32) | opcode)
  dst.push!(a0)
end

def push_inst2!(mut dst: Array[UInt32], opcode: UInt32, a0: UInt32, a1: UInt32)
  dst.push!((3_u32 << 16_u32) | opcode)
  dst.push!(a0)
  dst.push!(a1)
end

def push_inst3!(mut dst: Array[UInt32], opcode: UInt32, a0: UInt32, a1: UInt32, a2: UInt32)
  dst.push!((4_u32 << 16_u32) | opcode)
  dst.push!(a0)
  dst.push!(a1)
  dst.push!(a2)
end

def push_inst4!(mut dst: Array[UInt32], opcode: UInt32, a0: UInt32, a1: UInt32, a2: UInt32, a3: UInt32)
  dst.push!((5_u32 << 16_u32) | opcode)
  dst.push!(a0)
  dst.push!(a1)
  dst.push!(a2)
  dst.push!(a3)
end

def push_inst5!(mut dst: Array[UInt32], opcode: UInt32, a0: UInt32, a1: UInt32, a2: UInt32, a3: UInt32, a4: UInt32)
  dst.push!((6_u32 << 16_u32) | opcode)
  dst.push!(a0)
  dst.push!(a1)
  dst.push!(a2)
  dst.push!(a3)
  dst.push!(a4)
end

def push_inst6!(mut dst: Array[UInt32], opcode: UInt32, a0: UInt32, a1: UInt32, a2: UInt32, a3: UInt32, a4: UInt32, a5: UInt32)
  dst.push!((7_u32 << 16_u32) | opcode)
  dst.push!(a0)
  dst.push!(a1)
  dst.push!(a2)
  dst.push!(a3)
  dst.push!(a4)
  dst.push!(a5)
end

impl SpirvBuilder
  pub def create(exec_model: UInt32, entry_name: StrView = "main", spirv_ver: UInt32 = ops.SPIRV_VERSION_1_5) -> SpirvBuilder
    caps = Array[UInt32].with_capacity(8_u64)
    caps.push!(ops.CAP_SHADER)
    b = SpirvBuilder.new(
      version: spirv_ver,
      next_id: 1_u32,
      capabilities: take caps,
      extensions: Array[String].new,
      glsl_ext_id: 0_u32,
      exec_model: exec_model,
      entry_fn_id: 0_u32,
      entry_name: entry_name.to_string,
      entry_interface_ids: Array[UInt32].with_capacity(16_u64),
      entry_interface_scs: Array[UInt32].with_capacity(16_u64),
      exec_modes: Array[UInt32].with_capacity(16_u64),
      debug_words: Array[UInt32].with_capacity(32_u64),
      decorations: Array[UInt32].with_capacity(64_u64),
      tc: types.TypeConstTables.create,
      globals: Array[UInt32].with_capacity(64_u64),
      fn_header_words: Array[UInt32].with_capacity(16_u64),
      fn_locals: Array[UInt32].with_capacity(64_u64),
      fn_body_words: Array[UInt32].with_capacity(512_u64),
      fn_defined: false,
      block_terminated: false,
      extra_fn_words: Array[UInt32].new
    )
    b
  end

  pub def alloc_id! -> UInt32
    id = @next_id
    @next_id += 1_u32
    id
  end

  pub def version -> UInt32 = @version
  pub def id_bound -> UInt32 = @next_id
  pub def block_terminated? -> Bool = @block_terminated

  pub def upgrade_version!(min_ver: UInt32)
    if @version < min_ver
      @version = min_ver
    end
  end

  # Adds a capability (deduplicated; silently refuses forbidden BDA capability).
  pub def add_capability!(cap: UInt32)
    return if ops.spv_is_forbidden_bda_cap?(cap)
    return if contains_u32?(@capabilities, cap)
    @capabilities.push!(cap)
  end

  pub def add_extension!(ext: StrView)
    return if ext == "SPV_KHR_physical_storage_buffer" || ext == "SPV_EXT_physical_storage_buffer"
    return if contains_str?(@extensions, ext)
    @extensions.push!(ext.to_string)
  end

  pub def ensure_glsl_ext! -> UInt32
    if @glsl_ext_id == 0_u32
      @glsl_ext_id = alloc_id!
    end
    @glsl_ext_id
  end

  pub def add_exec_mode!(mode: UInt32)
    # Entry function ID must be allocated first; ensure_entry_fn! handles it.
    fn_id = ensure_entry_fn_id!
    push_inst2!(mut @exec_modes, ops.OP_EXECUTION_MODE, fn_id, mode)
  end

  pub def add_exec_mode1!(mode: UInt32, arg0: UInt32)
    fn_id = ensure_entry_fn_id!
    push_inst3!(mut @exec_modes, ops.OP_EXECUTION_MODE, fn_id, mode, arg0)
  end

  pub def add_exec_mode3!(mode: UInt32, a0: UInt32, a1: UInt32, a2: UInt32)
    fn_id = ensure_entry_fn_id!
    push_inst5!(mut @exec_modes, ops.OP_EXECUTION_MODE, fn_id, mode, a0, a1, a2)
  end

  pub def ensure_entry_fn_id! -> UInt32
    if @entry_fn_id == 0_u32
      @entry_fn_id = alloc_id!
    end
    @entry_fn_id
  end

  pub def add_entry_interface!(var_id: UInt32, storage_class: UInt32 = ops.SC_INPUT)
    return if contains_u32?(@entry_interface_ids, var_id)
    @entry_interface_ids.push!(var_id)
    @entry_interface_scs.push!(storage_class)
  end

  pub def add_name!(target_id: UInt32, name: StrView)
    nw = ops.spv_encode_utf8_words(name)
    args = Array[UInt32].with_capacity((1 + nw.size).to_u64)
    args.push!(target_id)
    i: Int64 = 0
    while i < nw.size
      args.push!(nw[i])
      i += 1
    end
    push_inst!(mut @debug_words, ops.OP_NAME, args)
  end

  pub def decorate!(target_id: UInt32, dec: UInt32)
    push_inst2!(mut @decorations, ops.OP_DECORATE, target_id, dec)
  end

  pub def decorate1!(target_id: UInt32, dec: UInt32, arg0: UInt32)
    push_inst3!(mut @decorations, ops.OP_DECORATE, target_id, dec, arg0)
  end

  pub def member_decorate!(struct_id: UInt32, member: UInt32, dec: UInt32)
    push_inst3!(mut @decorations, ops.OP_MEMBER_DECORATE, struct_id, member, dec)
  end

  pub def member_decorate1!(struct_id: UInt32, member: UInt32, dec: UInt32, arg0: UInt32)
    push_inst4!(mut @decorations, ops.OP_MEMBER_DECORATE, struct_id, member, dec, arg0)
  end

  # ==========================================================================
  # Canonical Interned Types
  # ==========================================================================

  pub def ty_void! -> UInt32
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_VOID, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_VOID, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst1!(mut @tc.words, ops.OP_TYPE_VOID, id)
    id
  end

  pub def ty_bool! -> UInt32
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_BOOL, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_BOOL, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst1!(mut @tc.words, ops.OP_TYPE_BOOL, id)
    id
  end

  pub def ty_int!(width: UInt32, signed: UInt32) -> UInt32
    if width == 64_u32
      add_capability!(ops.CAP_INT64)
    end
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_INT, width, signed, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_INT, width, signed, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst3!(mut @tc.words, ops.OP_TYPE_INT, id, width, signed)
    id
  end

  pub def ty_u32! -> UInt32 = ty_int!(32_u32, 0_u32)
  pub def ty_i32! -> UInt32 = ty_int!(32_u32, 1_u32)

  pub def ty_float!(width: UInt32) -> UInt32
    if width == 64_u32
      add_capability!(ops.CAP_FLOAT64)
    end
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_FLOAT, width, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_FLOAT, width, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst2!(mut @tc.words, ops.OP_TYPE_FLOAT, id, width)
    id
  end

  pub def ty_f32! -> UInt32 = ty_float!(32_u32)

  pub def ty_vec!(elem_ty: UInt32, count: UInt32) -> UInt32
    return elem_ty if count == 1_u32
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_VECTOR, elem_ty, count, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_VECTOR, elem_ty, count, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst3!(mut @tc.words, ops.OP_TYPE_VECTOR, id, elem_ty, count)
    id
  end

  pub def ty_vec2_f32! -> UInt32 = ty_vec!(ty_f32!, 2_u32)
  pub def ty_vec3_f32! -> UInt32 = ty_vec!(ty_f32!, 3_u32)
  pub def ty_vec4_f32! -> UInt32 = ty_vec!(ty_f32!, 4_u32)
  pub def ty_vec4_u32! -> UInt32 = ty_vec!(ty_u32!, 4_u32)
  pub def ty_vec4_i32! -> UInt32 = ty_vec!(ty_i32!, 4_u32)
  pub def ty_vec4_bool! -> UInt32 = ty_vec!(ty_bool!, 4_u32)

  pub def ty_matrix!(col_ty: UInt32, cols: UInt32) -> UInt32
    add_capability!(ops.CAP_MATRIX)
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_MATRIX, col_ty, cols, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_MATRIX, col_ty, cols, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst3!(mut @tc.words, ops.OP_TYPE_MATRIX, id, col_ty, cols)
    id
  end

  pub def ty_array!(elem_ty: UInt32, len: UInt32, stride: UInt32 = 0_u32) -> UInt32
    len_id = const_u32!(len)
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_ARRAY, elem_ty, len_id, stride, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_ARRAY, elem_ty, len_id, stride, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst3!(mut @tc.words, ops.OP_TYPE_ARRAY, id, elem_ty, len_id)
    if stride > 0_u32
      decorate1!(id, ops.DEC_ARRAY_STRIDE, stride)
    end
    id
  end

  pub def ty_runtime_array!(elem_ty: UInt32, stride: UInt32) -> UInt32
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_RUNTIME_ARRAY, elem_ty, stride, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_RUNTIME_ARRAY, elem_ty, stride, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst2!(mut @tc.words, ops.OP_TYPE_RUNTIME_ARRAY, id, elem_ty)
    if stride > 0_u32
      decorate1!(id, ops.DEC_ARRAY_STRIDE, stride)
    end
    id
  end

  # Structs are always allocated fresh so distinct Block/BufferBlock/Offset decorations never collide.
  pub def ty_struct!(member_tys: Array[UInt32]) -> UInt32
    id = alloc_id!
    args = Array[UInt32].with_capacity((1 + member_tys.size).to_u64)
    args.push!(id)
    i: Int64 = 0
    while i < member_tys.size
      args.push!(member_tys[i])
      i += 1
    end
    @tc.emit_raw!(ops.OP_TYPE_STRUCT, args)
    id
  end

  pub def ty_image!(
    sampled_ty: UInt32,
    dim: UInt32,
    depth: UInt32,
    arrayed: UInt32,
    ms: UInt32,
    sampled: UInt32,
    format: UInt32
  ) -> UInt32
    if dim == ops.DIM_1D
      if sampled == 1_u32 then add_capability!(ops.CAP_SAMPLED_1D) else add_capability!(ops.CAP_IMAGE_1D) end
    elsif dim == ops.DIM_BUFFER
      if sampled == 1_u32 then add_capability!(ops.CAP_SAMPLED_BUFFER) else add_capability!(ops.CAP_IMAGE_BUFFER) end
    elsif dim == ops.DIM_CUBE && arrayed == 1_u32
      add_capability!(ops.CAP_SAMPLED_CUBE_ARRAY)
    end
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_IMAGE, sampled_ty, dim, depth, arrayed, ms, sampled, format, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_IMAGE, sampled_ty, dim, depth, arrayed, ms, sampled, format, take empty, id)
    args = [id, sampled_ty, dim, depth, arrayed, ms, sampled, format]
    @tc.emit_raw!(ops.OP_TYPE_IMAGE, args)
    id
  end

  pub def ty_sampler! -> UInt32
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_SAMPLER, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_SAMPLER, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst1!(mut @tc.words, ops.OP_TYPE_SAMPLER, id)
    id
  end

  pub def ty_sampled_image!(image_ty: UInt32) -> UInt32
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_SAMPLED_IMAGE, image_ty, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_SAMPLED_IMAGE, image_ty, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst2!(mut @tc.words, ops.OP_TYPE_SAMPLED_IMAGE, id, image_ty)
    id
  end

  pub def ty_ptr!(storage_class: UInt32, pointee_ty: UInt32) -> UInt32
    empty = Array[UInt32].new
    match @tc.find_type(types.TK_POINTER, storage_class, pointee_ty, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_type!(types.TK_POINTER, storage_class, pointee_ty, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take empty, id)
    push_inst3!(mut @tc.words, ops.OP_TYPE_POINTER, id, storage_class, pointee_ty)
    id
  end

  pub def ty_fn!(ret_ty: UInt32, param_tys: Array[UInt32]) -> UInt32
    match @tc.find_type(types.TK_FUNCTION, ret_ty, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, param_tys)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    copy_params = Array[UInt32].with_capacity(param_tys.size.to_u64)
    args = Array[UInt32].with_capacity((2 + param_tys.size).to_u64)
    args.push!(id)
    args.push!(ret_ty)
    i: Int64 = 0
    while i < param_tys.size
      copy_params.push!(param_tys[i])
      args.push!(param_tys[i])
      i += 1
    end
    @tc.register_type!(types.TK_FUNCTION, ret_ty, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, take copy_params, id)
    @tc.emit_raw!(ops.OP_TYPE_FUNCTION, args)
    id
  end

  # ==========================================================================
  # Canonical Interned Constants
  # ==========================================================================

  pub def const_bool!(v: Bool) -> UInt32
    bty = ty_bool!
    w0: UInt32 = if v then 1_u32 else 0_u32 end
    empty = Array[UInt32].new
    match @tc.find_const(types.CK_BOOL, bty, w0, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_const!(types.CK_BOOL, bty, w0, 0_u32, take empty, id)
    op = if v then ops.OP_CONSTANT_TRUE else ops.OP_CONSTANT_FALSE end
    push_inst2!(mut @tc.words, op, bty, id)
    id
  end

  pub def const_u32!(val: UInt32) -> UInt32
    uty = ty_u32!
    empty = Array[UInt32].new
    match @tc.find_const(types.CK_SCALAR32, uty, val, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_const!(types.CK_SCALAR32, uty, val, 0_u32, take empty, id)
    push_inst3!(mut @tc.words, ops.OP_CONSTANT, uty, id, val)
    id
  end

  pub def const_i32!(val_bits: UInt32) -> UInt32
    ity = ty_i32!
    empty = Array[UInt32].new
    match @tc.find_const(types.CK_SCALAR32, ity, val_bits, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_const!(types.CK_SCALAR32, ity, val_bits, 0_u32, take empty, id)
    push_inst3!(mut @tc.words, ops.OP_CONSTANT, ity, id, val_bits)
    id
  end

  pub def const_f32_bits!(bits: UInt32) -> UInt32
    fty = ty_f32!
    empty = Array[UInt32].new
    match @tc.find_const(types.CK_SCALAR32, fty, bits, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_const!(types.CK_SCALAR32, fty, bits, 0_u32, take empty, id)
    push_inst3!(mut @tc.words, ops.OP_CONSTANT, fty, id, bits)
    id
  end

  pub def const_f64_bits!(lo: UInt32, hi: UInt32) -> UInt32
    fty = ty_float!(64_u32)
    empty = Array[UInt32].new
    match @tc.find_const(types.CK_SCALAR64, fty, lo, hi, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_const!(types.CK_SCALAR64, fty, lo, hi, take empty, id)
    push_inst4!(mut @tc.words, ops.OP_CONSTANT, fty, id, lo, hi)
    id
  end

  pub def const_composite!(ty_id: UInt32, elems: Array[UInt32]) -> UInt32
    match @tc.find_const(types.CK_COMPOSITE, ty_id, 0_u32, 0_u32, elems)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    copy_e = Array[UInt32].with_capacity(elems.size.to_u64)
    args = Array[UInt32].with_capacity((2 + elems.size).to_u64)
    args.push!(ty_id)
    args.push!(id)
    i: Int64 = 0
    while i < elems.size
      copy_e.push!(elems[i])
      args.push!(elems[i])
      i += 1
    end
    @tc.register_const!(types.CK_COMPOSITE, ty_id, 0_u32, 0_u32, take copy_e, id)
    @tc.emit_raw!(ops.OP_CONSTANT_COMPOSITE, args)
    id
  end

  pub def const_null!(ty_id: UInt32) -> UInt32
    empty = Array[UInt32].new
    match @tc.find_const(types.CK_NULL, ty_id, 0_u32, 0_u32, empty)
      when Some(id) then return id
      when None then ()
    end
    id = alloc_id!
    @tc.register_const!(types.CK_NULL, ty_id, 0_u32, 0_u32, take empty, id)
    push_inst2!(mut @tc.words, ops.OP_CONSTANT_NULL, ty_id, id)
    id
  end

  # ==========================================================================
  # Global Variables (Auto-Registered in SPIR-V 1.4+ EntryPoint Interface)
  # ==========================================================================

  pub def add_global_var!(storage_class: UInt32, pointee_ty: UInt32, init_id: UInt32 = 0_u32) -> UInt32
    ptr_ty = ty_ptr!(storage_class, pointee_ty)
    var_id = alloc_id!
    if init_id == 0_u32
      push_inst3!(mut @globals, ops.OP_VARIABLE, ptr_ty, var_id, storage_class)
    else
      push_inst4!(mut @globals, ops.OP_VARIABLE, ptr_ty, var_id, storage_class, init_id)
    end
    # SPIR-V 1.4+ requires ALL statically referenced global variables in OpEntryPoint;
    # SPIR-V 1.3 only permits Input and Output variables (filtered at finish_words! by final @version).
    add_entry_interface!(var_id, storage_class)
    var_id
  end

  # ==========================================================================
  # Entry Function, Hoisted Locals & Body Instructions
  # ==========================================================================

  pub def begin_entry_fn! -> UInt32
    fn_id = ensure_entry_fn_id!
    void_ty = ty_void!
    empty_p = Array[UInt32].new
    fn_ty = ty_fn!(void_ty, empty_p)
    entry_lbl = alloc_id!
    push_inst4!(mut @fn_header_words, ops.OP_FUNCTION, void_ty, fn_id, 0_u32, fn_ty)
    push_inst1!(mut @fn_header_words, ops.OP_LABEL, entry_lbl)
    @fn_defined = true
    @block_terminated = false
    entry_lbl
  end

  # Declares a function-local variable (hoisted to top of entry block before any non-OpVariable).
  pub def add_local_var!(pointee_ty: UInt32, init_id: UInt32 = 0_u32) -> UInt32
    ptr_ty = ty_ptr!(ops.SC_FUNCTION, pointee_ty)
    var_id = alloc_id!
    if init_id == 0_u32
      push_inst3!(mut @fn_locals, ops.OP_VARIABLE, ptr_ty, var_id, ops.SC_FUNCTION)
    else
      push_inst4!(mut @fn_locals, ops.OP_VARIABLE, ptr_ty, var_id, ops.SC_FUNCTION, init_id)
    end
    var_id
  end

  pub def emit_label!(lbl_id: UInt32)
    push_inst1!(mut @fn_body_words, ops.OP_LABEL, lbl_id)
    @block_terminated = false
  end

  pub def emit_branch!(target_lbl: UInt32)
    return if @block_terminated
    push_inst1!(mut @fn_body_words, ops.OP_BRANCH, target_lbl)
    @block_terminated = true
  end

  pub def emit_branch_cond!(cond_id: UInt32, true_lbl: UInt32, false_lbl: UInt32)
    return if @block_terminated
    push_inst3!(mut @fn_body_words, ops.OP_BRANCH_CONDITIONAL, cond_id, true_lbl, false_lbl)
    @block_terminated = true
  end

  pub def emit_selection_merge!(merge_lbl: UInt32, ctrl: UInt32 = 0_u32)
    return if @block_terminated
    push_inst2!(mut @fn_body_words, ops.OP_SELECTION_MERGE, merge_lbl, ctrl)
  end

  pub def emit_loop_merge!(merge_lbl: UInt32, cont_lbl: UInt32, ctrl: UInt32 = 0_u32)
    return if @block_terminated
    push_inst3!(mut @fn_body_words, ops.OP_LOOP_MERGE, merge_lbl, cont_lbl, ctrl)
  end

  pub def emit_switch!(sel_id: UInt32, default_lbl: UInt32, targets: Array[UInt32])
    return if @block_terminated
    args = Array[UInt32].with_capacity((2 + targets.size).to_u64)
    args.push!(sel_id)
    args.push!(default_lbl)
    i: Int64 = 0
    while i < targets.size
      args.push!(targets[i])
      i += 1
    end
    push_inst!(mut @fn_body_words, ops.OP_SWITCH, args)
    @block_terminated = true
  end

  pub def emit_return!
    return if @block_terminated
    push_inst0!(mut @fn_body_words, ops.OP_RETURN)
    @block_terminated = true
  end

  pub def emit_unreachable!
    return if @block_terminated
    push_inst0!(mut @fn_body_words, ops.OP_UNREACHABLE)
    @block_terminated = true
  end

  # Emits OpDemoteToHelperInvocation (auto-upgrades to SPIR-V 1.6 core!).
  pub def emit_demote!
    return if @block_terminated
    upgrade_version!(ops.SPIRV_VERSION_1_6)
    add_capability!(ops.CAP_DEMOTE_TO_HELPER_INVOCATION)
    push_inst0!(mut @fn_body_words, ops.OP_DEMOTE_TO_HELPER_INVOCATION)
  end

  pub def emit_load!(ty_id: UInt32, ptr_id: UInt32) -> UInt32
    id = alloc_id!
    return id if @block_terminated
    push_inst3!(mut @fn_body_words, ops.OP_LOAD, ty_id, id, ptr_id)
    id
  end

  pub def emit_store!(ptr_id: UInt32, val_id: UInt32)
    return if @block_terminated
    push_inst2!(mut @fn_body_words, ops.OP_STORE, ptr_id, val_id)
  end

  pub def emit_access_chain!(res_ptr_ty: UInt32, base_ptr: UInt32, indices: Array[UInt32]) -> UInt32
    id = alloc_id!
    return id if @block_terminated
    args = Array[UInt32].with_capacity((3 + indices.size).to_u64)
    args.push!(res_ptr_ty)
    args.push!(id)
    args.push!(base_ptr)
    i: Int64 = 0
    while i < indices.size
      args.push!(indices[i])
      i += 1
    end
    push_inst!(mut @fn_body_words, ops.OP_ACCESS_CHAIN, args)
    id
  end

  pub def emit_op1!(opcode: UInt32, ty_id: UInt32, a0: UInt32) -> UInt32
    id = alloc_id!
    return id if @block_terminated
    push_inst3!(mut @fn_body_words, opcode, ty_id, id, a0)
    id
  end

  pub def emit_op2!(opcode: UInt32, ty_id: UInt32, a0: UInt32, a1: UInt32) -> UInt32
    id = alloc_id!
    return id if @block_terminated
    push_inst4!(mut @fn_body_words, opcode, ty_id, id, a0, a1)
    id
  end

  pub def emit_op3!(opcode: UInt32, ty_id: UInt32, a0: UInt32, a1: UInt32, a2: UInt32) -> UInt32
    id = alloc_id!
    return id if @block_terminated
    push_inst5!(mut @fn_body_words, opcode, ty_id, id, a0, a1, a2)
    id
  end

  pub def emit_op4!(opcode: UInt32, ty_id: UInt32, a0: UInt32, a1: UInt32, a2: UInt32, a3: UInt32) -> UInt32
    id = alloc_id!
    return id if @block_terminated
    push_inst6!(mut @fn_body_words, opcode, ty_id, id, a0, a1, a2, a3)
    id
  end

  pub def emit_op_n!(opcode: UInt32, ty_id: UInt32, ops_args: Array[UInt32]) -> UInt32
    id = alloc_id!
    return id if @block_terminated
    args = Array[UInt32].with_capacity((2 + ops_args.size).to_u64)
    args.push!(ty_id)
    args.push!(id)
    i: Int64 = 0
    while i < ops_args.size
      args.push!(ops_args[i])
      i += 1
    end
    push_inst!(mut @fn_body_words, opcode, args)
    id
  end

  pub def emit_void_op!(opcode: UInt32, ops_args: Array[UInt32])
    return if @block_terminated
    push_inst!(mut @fn_body_words, opcode, ops_args)
  end

  pub def emit_glsl1!(glsl_op: UInt32, ty_id: UInt32, a0: UInt32) -> UInt32
    ext_id = ensure_glsl_ext!
    id = alloc_id!
    return id if @block_terminated
    push_inst5!(mut @fn_body_words, ops.OP_EXT_INST, ty_id, id, ext_id, glsl_op, a0)
    id
  end

  pub def emit_glsl2!(glsl_op: UInt32, ty_id: UInt32, a0: UInt32, a1: UInt32) -> UInt32
    ext_id = ensure_glsl_ext!
    id = alloc_id!
    return id if @block_terminated
    push_inst6!(mut @fn_body_words, ops.OP_EXT_INST, ty_id, id, ext_id, glsl_op, a0, a1)
    id
  end

  pub def emit_glsl3!(glsl_op: UInt32, ty_id: UInt32, a0: UInt32, a1: UInt32, a2: UInt32) -> UInt32
    ext_id = ensure_glsl_ext!
    id = alloc_id!
    return id if @block_terminated
    args = [ty_id, id, ext_id, glsl_op, a0, a1, a2]
    push_inst!(mut @fn_body_words, ops.OP_EXT_INST, args)
    id
  end

  pub def emit_composite_construct!(ty_id: UInt32, elems: Array[UInt32]) -> UInt32
    emit_op_n!(ops.OP_COMPOSITE_CONSTRUCT, ty_id, elems)
  end

  pub def emit_composite_extract!(ty_id: UInt32, comp_id: UInt32, idx: UInt32) -> UInt32
    emit_op2!(ops.OP_COMPOSITE_EXTRACT, ty_id, comp_id, idx)
  end

  pub def emit_composite_insert!(ty_id: UInt32, obj_id: UInt32, comp_id: UInt32, idx: UInt32) -> UInt32
    emit_op3!(ops.OP_COMPOSITE_INSERT, ty_id, obj_id, comp_id, idx)
  end

  pub def emit_vector_shuffle!(ty_id: UInt32, v1: UInt32, v2: UInt32, lanes: Array[UInt32]) -> UInt32
    args = Array[UInt32].with_capacity((2 + lanes.size).to_u64)
    args.push!(v1)
    args.push!(v2)
    i: Int64 = 0
    while i < lanes.size
      args.push!(lanes[i])
      i += 1
    end
    emit_op_n!(ops.OP_VECTOR_SHUFFLE, ty_id, args)
  end

  pub def emit_bitcast!(ty_id: UInt32, val_id: UInt32) -> UInt32
    emit_op1!(ops.OP_BITCAST, ty_id, val_id)
  end

  pub def emit_select!(ty_id: UInt32, cond_id: UInt32, t_id: UInt32, f_id: UInt32) -> UInt32
    emit_op3!(ops.OP_SELECT, ty_id, cond_id, t_id, f_id)
  end

  pub def emit_phi!(ty_id: UInt32, pairs: Array[UInt32]) -> UInt32
    emit_op_n!(ops.OP_PHI, ty_id, pairs)
  end

  # ==========================================================================
  # Finalize 10-Section §2.4 Module & Run Self-Verification Gate
  # ==========================================================================

  pub def finish_words! -> Result[Array[UInt32], verify.SpirvCheckError]
    if !@fn_defined
      _ = begin_entry_fn!
    end
    if !@block_terminated
      emit_return!
    end

    out = Array[UInt32].with_capacity(512_u64)

    # Header (5 words)
    out.push!(ops.SPIRV_MAGIC)
    out.push!(@version)
    out.push!(ops.HELIOS_GENERATOR_MAGIC)
    out.push!(@next_id)
    out.push!(0_u32)

    # Section 1: Capabilities
    i: Int64 = 0
    while i < @capabilities.size
      push_inst1!(mut out, ops.OP_CAPABILITY, @capabilities[i])
      i += 1
    end

    # Section 2: Extensions
    i = 0
    while i < @extensions.size
      ew = ops.spv_encode_utf8_words(@extensions[i])
      push_inst!(mut out, ops.OP_EXTENSION, ew)
      i += 1
    end

    # Section 3: ExtInstImport (GLSL.std.450)
    if @glsl_ext_id != 0_u32
      gw = ops.spv_encode_utf8_words("GLSL.std.450")
      args = Array[UInt32].with_capacity((1 + gw.size).to_u64)
      args.push!(@glsl_ext_id)
      j: Int64 = 0
      while j < gw.size
        args.push!(gw[j])
        j += 1
      end
      push_inst!(mut out, ops.OP_EXT_INST_IMPORT, args)
    end

    # Section 4: MemoryModel (HARDCODED Logical GLSL450 — BDA impossible)
    push_inst2!(mut out, ops.OP_MEMORY_MODEL, ops.ADDR_MODEL_LOGICAL, ops.MEM_MODEL_GLSL450)

    # Section 5: EntryPoint
    enw = ops.spv_encode_utf8_words(@entry_name)
    ep_args = Array[UInt32].with_capacity((2 + enw.size + @entry_interface_ids.size).to_u64)
    ep_args.push!(@exec_model)
    ep_args.push!(@entry_fn_id)
    i = 0
    while i < enw.size
      ep_args.push!(enw[i])
      i += 1
    end
    i = 0
    while i < @entry_interface_ids.size
      sc = @entry_interface_scs[i]
      if @version >= ops.SPIRV_VERSION_1_4 || sc == ops.SC_INPUT || sc == ops.SC_OUTPUT
        ep_args.push!(@entry_interface_ids[i])
      end
      i += 1
    end
    push_inst!(mut out, ops.OP_ENTRY_POINT, ep_args)

    # Section 6: ExecutionModes
    append_u32!(mut out, @exec_modes)

    # Section 7: Debug
    append_u32!(mut out, @debug_words)

    # Section 8: Annotations
    append_u32!(mut out, @decorations)

    # Section 9: Types, Constants, Global Variables
    append_u32!(mut out, @tc.words)
    append_u32!(mut out, @globals)

    # Section 10: Functions (extra helper functions + entry function with hoisted locals)
    append_u32!(mut out, @extra_fn_words)
    append_u32!(mut out, @fn_header_words)
    append_u32!(mut out, @fn_locals)
    append_u32!(mut out, @fn_body_words)
    push_inst0!(mut out, ops.OP_FUNCTION_END)

    _ = try verify.validate_spirv_words(out)
    Ok(out)
  end

  pub def finish_bytes! -> Result[Array[UInt8], verify.SpirvCheckError]
    words = try finish_words!
    Ok(spirv_words_to_le_bytes(words))
  end
end

def append_u32!(mut dst: Array[UInt32], src: Array[UInt32])
  i: Int64 = 0
  while i < src.size
    dst.push!(src[i])
    i += 1
  end
end

pub def spirv_words_to_le_bytes(words: Array[UInt32]) -> Array[UInt8]
  out = Array[UInt8].with_capacity((words.size * 4).to_u64)
  i: Int64 = 0
  while i < words.size
    w = words[i]
    out.push!((w & 0xFF_u32).to_u8)
    out.push!(((w >> 8_u32) & 0xFF_u32).to_u8)
    out.push!(((w >> 16_u32) & 0xFF_u32).to_u8)
    out.push!(((w >> 24_u32) & 0xFF_u32).to_u8)
    i += 1
  end
  out
end
