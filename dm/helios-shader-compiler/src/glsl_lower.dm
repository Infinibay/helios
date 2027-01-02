# Helios Shader Compiler — GLSL 1.10–4.60 / ESSL to Logical SPIR-V 1.5/1.6 Lowerer
# Owns:    Full GLSL -> Logical SPIR-V lowering under ABI_GLSL (Set 0/1 <= 2 sets, ZERO BDA!)
#          Supports Push-UBO Default Uniform Block (Set 0 Binding 0), explicit UBO/SSBO/Samplers/Images,
#          gl_InstanceID = InstanceIndex - BaseInstance, [-1,1]->[0,1] Z remap & Y-flip & gl_PointSize hooks,
#          discard -> OpDemoteToHelperInvocation, compute shaders, control flow, swizzles & GLSL built-ins
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs)

module HeliosShaderGlslLower

import spirv_ops as ops
import spirv_verify as verify
import spirv_emit as emit
import binding_abi as abi
import glsl_preproc as preproc
import glsl_lex as lex
import glsl_layout as lay
import glsl_parse as parse
import glsl_sema as sema

pub enum GlslCompileError =
  | PreprocErr(preproc.PreprocError)
  | ParseErr(parse.GlslParseError)
  | VerifyErr(verify.SpirvCheckError)
  | MissingMain
  | UnknownIdentifier(String)
  | UnsupportedConstruct(String)

pub struct GlslCompileOptions
  remap_depth_neg1_to_01: Bool   # Fallback when VK_EXT_depth_clip_control absent
  flip_y_default_fbo: Bool       # Default-FBO Y-flip hook
  emit_default_point_size: Bool  # Emits gl_PointSize = 1.0 in VS
  spirv_ver: UInt32
end

impl GlslCompileOptions
  pub def default -> GlslCompileOptions
    GlslCompileOptions.new(
      remap_depth_neg1_to_01: false,
      flip_y_default_fbo: false,
      emit_default_point_size: false,
      spirv_ver: ops.SPIRV_VERSION_1_5
    )
  end
end

pub struct GlslCompiledShader
  spirv_words: Array[UInt32]
  spirv_bytes: Array[UInt8]
  manifest: abi.ShaderBindingManifest
  reflection: lay.GlslReflection
end

struct VarSlot
  name: String
  gty: UInt32
  var_id: UInt32
  storage_class: UInt32
  is_ubo_member: Bool
  member_idx: UInt32
end

struct BlockMemberSlot
  block_instance: String
  field_name: String
  gty: UInt32
  var_id: UInt32
  storage_class: UInt32
  member_idx: UInt32
  is_array: Bool
end

struct TypedVal
  id: UInt32
  gty: UInt32
end

struct LoopTargets
  cont_lbl: UInt32
  merge_lbl: UInt32
end

struct LowerCtx
  stage: UInt32
  opts: GlslCompileOptions
  b: emit.SpirvBuilder
  manifest: abi.ShaderBindingManifest
  vars: Array[VarSlot]
  block_members: Array[BlockMemberSlot]
  push_ubo_var: UInt32
  bi_pos: UInt32
  bi_point_size: UInt32
  bi_vertex_idx: UInt32
  bi_instance_idx: UInt32
  bi_base_instance: UInt32
  bi_frag_coord: UInt32
  bi_front_facing: UInt32
  bi_frag_depth: UInt32
  bi_global_id: UInt32
  bi_group_id: UInt32
  bi_local_id: UInt32
  bi_local_idx: UInt32
  loops: Array[LoopTargets]
end

def gty_elem_count(gty: UInt32) -> UInt32
  if gty == lay.GTY_VEC2 || gty == lay.GTY_IVEC2 || gty == lay.GTY_UVEC2 then 2_u32
  elsif gty == lay.GTY_VEC3 || gty == lay.GTY_IVEC3 || gty == lay.GTY_UVEC3 then 3_u32
  elsif gty == lay.GTY_VEC4 || gty == lay.GTY_IVEC4 || gty == lay.GTY_UVEC4 then 4_u32
  else 1_u32
  end
end

def gty_scalar(gty: UInt32) -> UInt32
  if gty == lay.GTY_INT || (gty >= lay.GTY_IVEC2 && gty <= lay.GTY_IVEC4)
    lay.GTY_INT
  elsif gty == lay.GTY_UINT || (gty >= lay.GTY_UVEC2 && gty <= lay.GTY_UVEC4)
    lay.GTY_UINT
  elsif gty == lay.GTY_BOOL
    lay.GTY_BOOL
  else
    lay.GTY_FLOAT
  end
end

def make_vec_gty(scalar_gty: UInt32, count: UInt32) -> UInt32
  return scalar_gty if count <= 1_u32
  if scalar_gty == lay.GTY_INT
    if count == 2_u32 then lay.GTY_IVEC2 elsif count == 3_u32 then lay.GTY_IVEC3 else lay.GTY_IVEC4 end
  elsif scalar_gty == lay.GTY_UINT
    if count == 2_u32 then lay.GTY_UVEC2 elsif count == 3_u32 then lay.GTY_UVEC3 else lay.GTY_UVEC4 end
  else
    if count == 2_u32 then lay.GTY_VEC2 elsif count == 3_u32 then lay.GTY_VEC3 else lay.GTY_VEC4 end
  end
end

def swizzle_char_idx(ch: UInt8) -> Option[UInt32]
  if ch == 120_u8 || ch == 114_u8 || ch == 115_u8 then Some(0_u32)      # x / r / s
  elsif ch == 121_u8 || ch == 103_u8 || ch == 116_u8 then Some(1_u32)   # y / g / t
  elsif ch == 122_u8 || ch == 98_u8 || ch == 112_u8 then Some(2_u32)    # z / b / p
  elsif ch == 119_u8 || ch == 97_u8 || ch == 113_u8 then Some(3_u32)    # w / a / q
  else None
  end
end

impl LowerCtx
  def spv_ty!(gty: UInt32) -> UInt32
    if gty == lay.GTY_VOID then @b.ty_void!
    elsif gty == lay.GTY_BOOL then @b.ty_bool!
    elsif gty == lay.GTY_INT then @b.ty_i32!
    elsif gty == lay.GTY_UINT then @b.ty_u32!
    elsif gty == lay.GTY_FLOAT then @b.ty_f32!
    elsif gty == lay.GTY_VEC2 then @b.ty_vec2_f32!
    elsif gty == lay.GTY_VEC3 then @b.ty_vec3_f32!
    elsif gty == lay.GTY_VEC4 then @b.ty_vec4_f32!
    elsif gty == lay.GTY_IVEC2 then @b.ty_vec!(@b.ty_i32!, 2_u32)
    elsif gty == lay.GTY_IVEC3 then @b.ty_vec!(@b.ty_i32!, 3_u32)
    elsif gty == lay.GTY_IVEC4 then @b.ty_vec4_i32!
    elsif gty == lay.GTY_UVEC2 then @b.ty_vec!(@b.ty_u32!, 2_u32)
    elsif gty == lay.GTY_UVEC3 then @b.ty_vec!(@b.ty_u32!, 3_u32)
    elsif gty == lay.GTY_UVEC4 then @b.ty_vec4_u32!
    elsif gty == lay.GTY_MAT2 then @b.ty_matrix!(@b.ty_vec2_f32!, 2_u32)
    elsif gty == lay.GTY_MAT3 then @b.ty_matrix!(@b.ty_vec3_f32!, 3_u32)
    elsif gty == lay.GTY_MAT4 then @b.ty_matrix!(@b.ty_vec4_f32!, 4_u32)
    elsif gty == lay.GTY_SAMPLER2D
      @b.ty_sampled_image!(@b.ty_image!(@b.ty_f32!, ops.DIM_2D, 0_u32, 0_u32, 0_u32, 1_u32, ops.IMG_FMT_UNKNOWN))
    elsif gty == lay.GTY_SAMPLER3D
      @b.ty_sampled_image!(@b.ty_image!(@b.ty_f32!, ops.DIM_3D, 0_u32, 0_u32, 0_u32, 1_u32, ops.IMG_FMT_UNKNOWN))
    elsif gty == lay.GTY_SAMPLERCUBE
      @b.ty_sampled_image!(@b.ty_image!(@b.ty_f32!, ops.DIM_CUBE, 0_u32, 0_u32, 0_u32, 1_u32, ops.IMG_FMT_UNKNOWN))
    elsif gty == lay.GTY_SAMPLER2DARRAY
      @b.ty_sampled_image!(@b.ty_image!(@b.ty_f32!, ops.DIM_2D, 0_u32, 1_u32, 0_u32, 1_u32, ops.IMG_FMT_UNKNOWN))
    elsif gty == lay.GTY_SAMPLER2DSHADOW
      @b.ty_sampled_image!(@b.ty_image!(@b.ty_f32!, ops.DIM_2D, 1_u32, 0_u32, 0_u32, 1_u32, ops.IMG_FMT_UNKNOWN))
    elsif gty == lay.GTY_IMAGE2D
      @b.add_capability!(ops.CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT)
      @b.add_capability!(ops.CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT)
      @b.ty_image!(@b.ty_f32!, ops.DIM_2D, 0_u32, 0_u32, 0_u32, 2_u32, ops.IMG_FMT_UNKNOWN)
    else
      @b.ty_f32!
    end
  end

  def find_var(name: StrView) -> Option[VarSlot]
    i: Int64 = @vars.size.to_i64 - 1
    while i >= 0
      return Some(@vars[i]) if @vars[i].name == name
      i -= 1
    end
    None
  end

  def find_block_member(inst_nm: StrView, field_nm: StrView) -> Option[BlockMemberSlot]
    i: Int64 = 0
    while i < @block_members.size
      bm = @block_members[i]
      if bm.block_instance == inst_nm && bm.field_name == field_nm
        return Some(bm)
      end
      i += 1
    end
    None
  end

  def ensure_bi_pos! -> UInt32
    if @bi_pos == 0_u32
      @bi_pos = @b.add_global_var!(ops.SC_OUTPUT, @b.ty_vec4_f32!)
      @b.decorate1!(@bi_pos, ops.DEC_BUILT_IN, ops.BI_POSITION)
    end
    @bi_pos
  end

  def ensure_bi_point_size! -> UInt32
    if @bi_point_size == 0_u32
      @bi_point_size = @b.add_global_var!(ops.SC_OUTPUT, @b.ty_f32!)
      @b.decorate1!(@bi_point_size, ops.DEC_BUILT_IN, ops.BI_POINT_SIZE)
    end
    @bi_point_size
  end

  def init_unit_decls!(unit: sema.CheckedGlslUnit) -> Result[Unit, GlslCompileError]
    # 1. Execution modes
    if @stage == abi.STAGE_PS
      @b.add_exec_mode!(ops.EXEC_MODE_ORIGIN_UPPER_LEFT)
    elsif @stage == abi.STAGE_CS
      gx = if unit.ast.has_local_size && unit.ast.local_x > 0_u32 then unit.ast.local_x else 1_u32 end
      gy = if unit.ast.has_local_size && unit.ast.local_y > 0_u32 then unit.ast.local_y else 1_u32 end
      gz = if unit.ast.has_local_size && unit.ast.local_z > 0_u32 then unit.ast.local_z else 1_u32 end
      @b.add_exec_mode3!(ops.EXEC_MODE_LOCAL_SIZE, gx, gy, gz)
      @manifest.workgroup_x = gx; @manifest.workgroup_y = gy; @manifest.workgroup_z = gz
    end

    # 2. Synthesized Default Uniform Block (Push-UBO at Set 0, Binding 0)
    if !unit.reflection.uniforms.empty?
      mtys = Array[UInt32].with_capacity(unit.reflection.uniforms.size.to_u64)
      i: Int64 = 0
      while i < unit.reflection.uniforms.size
        u = unit.reflection.uniforms[i]
        mty = if u.array_len > 0_u32
          stride = lay.glsl_array_stride(u.gty, lay.LAYOUT_STD140).to_u32
          @b.ty_array!(spv_ty!(u.gty), u.array_len, stride)
        else
          spv_ty!(u.gty)
        end
        mtys.push!(mty)
        i += 1
      end
      st_ty = @b.ty_struct!(mtys)
      @b.decorate!(st_ty, ops.DEC_BLOCK)
      i = 0
      while i < unit.reflection.uniforms.size
        u = unit.reflection.uniforms[i]
        @b.member_decorate1!(st_ty, u.member_idx, ops.DEC_OFFSET, u.byte_offset)
        if u.gty == lay.GTY_MAT2 || u.gty == lay.GTY_MAT3 || u.gty == lay.GTY_MAT4
          @b.member_decorate!(st_ty, u.member_idx, ops.DEC_COL_MAJOR)
          @b.member_decorate1!(st_ty, u.member_idx, ops.DEC_MATRIX_STRIDE, 16_u32)
        end
        i += 1
      end
      @push_ubo_var = @b.add_global_var!(ops.SC_UNIFORM, st_ty)
      @b.decorate1!(@push_ubo_var, ops.DEC_DESCRIPTOR_SET, 0_u32)
      @b.decorate1!(@push_ubo_var, ops.DEC_BINDING, 0_u32)
      @manifest.add_binding!(0_u32, 0_u32, abi.RES_CBV, 0_u32, 0_u32)

      i = 0
      while i < unit.reflection.uniforms.size
        u = unit.reflection.uniforms[i]
        @vars.push!(VarSlot.new(
          name: u.name.clone, gty: u.gty, var_id: @push_ubo_var,
          storage_class: ops.SC_UNIFORM, is_ubo_member: true, member_idx: u.member_idx
        ))
        i += 1
      end
    end

    # 3. Explicit UBO / SSBO Interface Blocks (Set 0/1)
    i: Int64 = 0
    while i < unit.blocks.size
      blk = unit.blocks[i]
      mtys = Array[UInt32].with_capacity(blk.fields.size.to_u64)
      offs = Array[UInt32].with_capacity(blk.fields.size.to_u64)
      cursor: UInt64 = 0_u64
      j: Int64 = 0
      while j < blk.fields.size
        f = blk.fields[j]
        al = if f.array_len > 0_u32 && blk.layout_mode == lay.LAYOUT_STD140 then 16_u64 else lay.glsl_base_align(f.gty, blk.layout_mode) end
        if cursor > 16777216_u64
          return Err(GlslCompileError::UnsupportedConstruct("interface block exceeds 16 MiB layout limit"))
        end
        off = lay.glsl_align_up(cursor, al)
        offs.push!(off.to_u32)
        stride = lay.glsl_array_stride(f.gty, blk.layout_mode)
        if f.is_runtime_array
          mtys.push!(@b.ty_runtime_array!(spv_ty!(f.gty), stride.to_u32))
          cursor = off + stride
        elsif f.array_len > 0_u32
          mtys.push!(@b.ty_array!(spv_ty!(f.gty), f.array_len, stride.to_u32))
          cursor = off + stride * f.array_len.to_u64
        else
          mtys.push!(spv_ty!(f.gty))
          cursor = off + lay.glsl_type_size(f.gty, blk.layout_mode)
        end
        j += 1
      end
      st_ty = @b.ty_struct!(mtys)
      @b.decorate!(st_ty, ops.DEC_BLOCK)
      j = 0
      while j < blk.fields.size
        f = blk.fields[j]
        @b.member_decorate1!(st_ty, j.to_u32, ops.DEC_OFFSET, offs[j])
        if f.gty == lay.GTY_MAT2 || f.gty == lay.GTY_MAT3 || f.gty == lay.GTY_MAT4
          @b.member_decorate!(st_ty, j.to_u32, ops.DEC_COL_MAJOR)
          m_str: UInt32 = if f.gty == lay.GTY_MAT2 && blk.layout_mode == lay.LAYOUT_STD430 then 8_u32 else 16_u32 end
          @b.member_decorate1!(st_ty, j.to_u32, ops.DEC_MATRIX_STRIDE, m_str)
        end
        if blk.is_readonly
          @b.member_decorate!(st_ty, j.to_u32, ops.DEC_NON_WRITABLE)
        end
        if blk.is_writeonly
          @b.member_decorate!(st_ty, j.to_u32, ops.DEC_NON_READABLE)
        end
        j += 1
      end
      sc = if blk.is_ssbo then ops.SC_STORAGE_BUFFER else ops.SC_UNIFORM end
      var_id = @b.add_global_var!(sc, st_ty)
      @b.decorate1!(var_id, ops.DEC_DESCRIPTOR_SET, blk.set_idx)
      @b.decorate1!(var_id, ops.DEC_BINDING, blk.binding)
      rk = if blk.is_ssbo then abi.RES_UAV else abi.RES_CBV end
      @manifest.add_binding!(blk.set_idx, blk.binding, rk, blk.binding, 0_u32)

      j = 0
      while j < blk.fields.size
        f = blk.fields[j]
        is_arr = f.array_len > 0_u32 || f.is_runtime_array
        @block_members.push!(BlockMemberSlot.new(
          block_instance: blk.instance_name.clone,
          field_name: f.name.clone,
          gty: f.gty,
          var_id: var_id,
          storage_class: sc,
          member_idx: j.to_u32,
          is_array: is_arr
        ))
        if blk.instance_name.byte_len == 0 && !is_arr
          @vars.push!(VarSlot.new(
            name: f.name.clone, gty: f.gty, var_id: var_id,
            storage_class: sc, is_ubo_member: true, member_idx: j.to_u32
          ))
        end
        j += 1
      end
      i += 1
    end

    # 4. Opaque Samplers & Storage Images
    i = 0
    while i < unit.opaques.size
      op = unit.opaques[i]
      ty = spv_ty!(op.gty)
      var_id = @b.add_global_var!(ops.SC_UNIFORM_CONSTANT, ty)
      @b.decorate1!(var_id, ops.DEC_DESCRIPTOR_SET, op.set_idx)
      @b.decorate1!(var_id, ops.DEC_BINDING, op.binding)
      rk = if op.gty == lay.GTY_IMAGE2D then abi.RES_UAV else abi.RES_SRV end
      @manifest.add_binding!(op.set_idx, op.binding, rk, op.binding, 0_u32)
      @vars.push!(VarSlot.new(
        name: op.name.clone, gty: op.gty, var_id: var_id,
        storage_class: ops.SC_UNIFORM_CONSTANT, is_ubo_member: false, member_idx: 0_u32
      ))
      i += 1
    end

    # 5. Stage Inputs & Outputs
    i = 0
    while i < unit.ios.size
      io = unit.ios[i]
      sc = if io.is_input then ops.SC_INPUT else ops.SC_OUTPUT end
      var_id = @b.add_global_var!(sc, spv_ty!(io.gty))
      @b.decorate1!(var_id, ops.DEC_LOCATION, io.location)
      if io.is_flat
        @b.decorate!(var_id, ops.DEC_FLAT)
      elsif io.is_nopersp
        @b.decorate!(var_id, ops.DEC_NO_PERSPECTIVE)
      end
      @vars.push!(VarSlot.new(
        name: io.name.clone, gty: io.gty, var_id: var_id,
        storage_class: sc, is_ubo_member: false, member_idx: 0_u32
      ))
      io_elem = abi.IoSignatureElem.new(
        semantic_name: io.name.clone,
        semantic_index: io.location,
        sys_val: 0_u32,
        comp_type: gty_scalar(io.gty),
        reg_idx: io.location,
        mask: if gty_elem_count(io.gty) == 4_u32 then 0x0F_u32 elsif gty_elem_count(io.gty) == 3_u32 then 0x07_u32 elsif gty_elem_count(io.gty) == 2_u32 then 0x03_u32 else 0x01_u32 end,
        location: io.location,
        component: 0_u32
      )
      if io.is_input
        @manifest.inputs.push!(take io_elem)
      else
        @manifest.outputs.push!(take io_elem)
      end
      i += 1
    end
    Ok(Unit)
  end

  # Broadcasts scalar to match vector type when needed
  def coerce_to_gty!(val: TypedVal, target_gty: UInt32) -> TypedVal
    return val if val.gty == target_gty
    # Scalar & same-width vector numeric conversions (int/uint/float)
    vc = gty_elem_count(val.gty)
    tc = gty_elem_count(target_gty)
    if vc == tc
      vs = gty_scalar(val.gty)
      ts = gty_scalar(target_gty)
      tty = spv_ty!(target_gty)
      if vs == lay.GTY_INT && ts == lay.GTY_FLOAT
        return TypedVal.new(id: @b.emit_op1!(ops.OP_CONVERT_S_TO_F, tty, val.id), gty: target_gty)
      elsif vs == lay.GTY_UINT && ts == lay.GTY_FLOAT
        return TypedVal.new(id: @b.emit_op1!(ops.OP_CONVERT_U_TO_F, tty, val.id), gty: target_gty)
      elsif vs == lay.GTY_FLOAT && ts == lay.GTY_INT
        return TypedVal.new(id: @b.emit_op1!(ops.OP_CONVERT_F_TO_S, tty, val.id), gty: target_gty)
      elsif vs == lay.GTY_FLOAT && ts == lay.GTY_UINT
        return TypedVal.new(id: @b.emit_op1!(ops.OP_CONVERT_F_TO_U, tty, val.id), gty: target_gty)
      elsif vs == lay.GTY_INT && ts == lay.GTY_UINT
        return TypedVal.new(id: @b.emit_bitcast!(tty, val.id), gty: target_gty)
      elsif vs == lay.GTY_UINT && ts == lay.GTY_INT
        return TypedVal.new(id: @b.emit_bitcast!(tty, val.id), gty: target_gty)
      end
    end
    # Scalar -> vector splat
    if vc == 1_u32 && tc > 1_u32
      sc = coerce_to_gty!(val, gty_scalar(target_gty))
      elems = Array[UInt32].with_capacity(tc.to_u64)
      k: UInt32 = 0_u32
      while k < tc
        elems.push!(sc.id)
        k += 1_u32
      end
      return TypedVal.new(id: @b.emit_composite_construct!(spv_ty!(target_gty), elems), gty: target_gty)
    end
    val
  end

  def resolve_lvalue_ptr!(ast: parse.GlslAst, expr_id: Int64) -> Result[(UInt32, UInt32, String), GlslCompileError]
    # Returns (ptr_id, pointee_gty, optional_swizzle)
    e = ast.exprs[expr_id]
    if e.kind == parse.EXPR_IDENT
      if e.name == "gl_Position"
        return Ok((ensure_bi_pos!, lay.GTY_VEC4, ""))
      elsif e.name == "gl_PointSize"
        return Ok((ensure_bi_point_size!, lay.GTY_FLOAT, ""))
      elsif e.name == "gl_FragDepth"
        if @bi_frag_depth == 0_u32
          @b.add_exec_mode!(ops.EXEC_MODE_DEPTH_REPLACING)
          @bi_frag_depth = @b.add_global_var!(ops.SC_OUTPUT, @b.ty_f32!)
          @b.decorate1!(@bi_frag_depth, ops.DEC_BUILT_IN, ops.BI_FRAG_DEPTH)
        end
        return Ok((@bi_frag_depth, lay.GTY_FLOAT, ""))
      end
      match find_var(e.name)
        when Some(v)
          if v.is_ubo_member
            ptr_ty = @b.ty_ptr!(v.storage_class, spv_ty!(v.gty))
            p = @b.emit_access_chain!(ptr_ty, v.var_id, [@b.const_i32!(v.member_idx)])
            return Ok((p, v.gty, ""))
          end
          return Ok((v.var_id, v.gty, ""))
        when None then return Err(GlslCompileError::UnknownIdentifier(e.name.clone))
      end
    elsif e.kind == parse.EXPR_MEMBER
      base = ast.exprs[e.lhs]
      if base.kind == parse.EXPR_IDENT
        match find_block_member(base.name, e.name)
          when Some(bm)
            ptr_ty = @b.ty_ptr!(bm.storage_class, spv_ty!(bm.gty))
            p = @b.emit_access_chain!(ptr_ty, bm.var_id, [@b.const_i32!(bm.member_idx)])
            return Ok((p, bm.gty, ""))
          when None then ()
        end
      end
      (bp, bgty, _) = try resolve_lvalue_ptr!(ast, e.lhs)
      return Ok((bp, bgty, e.name.clone))
    elsif e.kind == parse.EXPR_INDEX
      # SSBO/UBO array indexing: `buf.data[idx]` or `data[idx]`
      base = ast.exprs[e.lhs]
      idx_v = try eval_expr!(ast, e.rhs)
      idx_i = coerce_to_gty!(idx_v, lay.GTY_INT)
      if base.kind == parse.EXPR_MEMBER && ast.exprs[base.lhs].kind == parse.EXPR_IDENT
        inst_nm = ast.exprs[base.lhs].name
        match find_block_member(inst_nm, base.name)
          when Some(bm)
            ptr_ty = @b.ty_ptr!(bm.storage_class, spv_ty!(bm.gty))
            p = @b.emit_access_chain!(ptr_ty, bm.var_id, [@b.const_i32!(bm.member_idx), idx_i.id])
            return Ok((p, bm.gty, ""))
          when None then ()
        end
      elsif base.kind == parse.EXPR_IDENT
        match find_block_member("", base.name)
          when Some(bm)
            ptr_ty = @b.ty_ptr!(bm.storage_class, spv_ty!(bm.gty))
            p = @b.emit_access_chain!(ptr_ty, bm.var_id, [@b.const_i32!(bm.member_idx), idx_i.id])
            return Ok((p, bm.gty, ""))
          when None then ()
        end
      end
      return Err(GlslCompileError::UnsupportedConstruct("index lvalue"))
    else
      Err(GlslCompileError::UnsupportedConstruct("lvalue"))
    end
  end

  def eval_expr!(ast: parse.GlslAst, expr_id: Int64) -> Result[TypedVal, GlslCompileError]
    e = ast.exprs[expr_id]
    if e.kind == parse.EXPR_INT
      return Ok(TypedVal.new(id: @b.const_i32!(e.int_val.to_u32), gty: lay.GTY_INT))
    elsif e.kind == parse.EXPR_UINT
      return Ok(TypedVal.new(id: @b.const_u32!(e.int_val.to_u32), gty: lay.GTY_UINT))
    elsif e.kind == parse.EXPR_FLOAT
      return Ok(TypedVal.new(id: @b.const_f32_bits!(e.f32_bits), gty: lay.GTY_FLOAT))
    elsif e.kind == parse.EXPR_BOOL
      return Ok(TypedVal.new(id: @b.const_bool!(e.int_val != 0), gty: lay.GTY_BOOL))
    elsif e.kind == parse.EXPR_IDENT
      # Built-in GLSL variables
      if e.name == "gl_VertexID"
        if @bi_vertex_idx == 0_u32
          @bi_vertex_idx = @b.add_global_var!(ops.SC_INPUT, @b.ty_i32!)
          @b.decorate1!(@bi_vertex_idx, ops.DEC_BUILT_IN, ops.BI_VERTEX_INDEX)
        end
        return Ok(TypedVal.new(id: @b.emit_load!(@b.ty_i32!, @bi_vertex_idx), gty: lay.GTY_INT))
      elsif e.name == "gl_InstanceID"
        # RFC-0003 Parity Rule: gl_InstanceID = InstanceIndex - BaseInstance
        @b.add_capability!(ops.CAP_DRAW_PARAMETERS)
        if @bi_instance_idx == 0_u32
          @bi_instance_idx = @b.add_global_var!(ops.SC_INPUT, @b.ty_i32!)
          @b.decorate1!(@bi_instance_idx, ops.DEC_BUILT_IN, ops.BI_INSTANCE_INDEX)
        end
        if @bi_base_instance == 0_u32
          @bi_base_instance = @b.add_global_var!(ops.SC_INPUT, @b.ty_i32!)
          @b.decorate1!(@bi_base_instance, ops.DEC_BUILT_IN, ops.BI_BASE_INSTANCE)
        end
        iv = @b.emit_load!(@b.ty_i32!, @bi_instance_idx)
        bv = @b.emit_load!(@b.ty_i32!, @bi_base_instance)
        return Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_I_SUB, @b.ty_i32!, iv, bv), gty: lay.GTY_INT))
      elsif e.name == "gl_FragCoord"
        if @bi_frag_coord == 0_u32
          @bi_frag_coord = @b.add_global_var!(ops.SC_INPUT, @b.ty_vec4_f32!)
          @b.decorate1!(@bi_frag_coord, ops.DEC_BUILT_IN, ops.BI_FRAG_COORD)
        end
        return Ok(TypedVal.new(id: @b.emit_load!(@b.ty_vec4_f32!, @bi_frag_coord), gty: lay.GTY_VEC4))
      elsif e.name == "gl_FrontFacing"
        if @bi_front_facing == 0_u32
          @bi_front_facing = @b.add_global_var!(ops.SC_INPUT, @b.ty_bool!)
          @b.decorate1!(@bi_front_facing, ops.DEC_BUILT_IN, ops.BI_FRONT_FACING)
        end
        return Ok(TypedVal.new(id: @b.emit_load!(@b.ty_bool!, @bi_front_facing), gty: lay.GTY_BOOL))
      elsif e.name == "gl_GlobalInvocationID"
        if @bi_global_id == 0_u32
          @bi_global_id = @b.add_global_var!(ops.SC_INPUT, @b.ty_vec!(@b.ty_u32!, 3_u32))
          @b.decorate1!(@bi_global_id, ops.DEC_BUILT_IN, ops.BI_GLOBAL_INVOCATION_ID)
        end
        return Ok(TypedVal.new(id: @b.emit_load!(@b.ty_vec!(@b.ty_u32!, 3_u32), @bi_global_id), gty: lay.GTY_UVEC3))
      elsif e.name == "gl_WorkGroupID"
        if @bi_group_id == 0_u32
          @bi_group_id = @b.add_global_var!(ops.SC_INPUT, @b.ty_vec!(@b.ty_u32!, 3_u32))
          @b.decorate1!(@bi_group_id, ops.DEC_BUILT_IN, ops.BI_WORKGROUP_ID)
        end
        return Ok(TypedVal.new(id: @b.emit_load!(@b.ty_vec!(@b.ty_u32!, 3_u32), @bi_group_id), gty: lay.GTY_UVEC3))
      elsif e.name == "gl_LocalInvocationID"
        if @bi_local_id == 0_u32
          @bi_local_id = @b.add_global_var!(ops.SC_INPUT, @b.ty_vec!(@b.ty_u32!, 3_u32))
          @b.decorate1!(@bi_local_id, ops.DEC_BUILT_IN, ops.BI_LOCAL_INVOCATION_ID)
        end
        return Ok(TypedVal.new(id: @b.emit_load!(@b.ty_vec!(@b.ty_u32!, 3_u32), @bi_local_id), gty: lay.GTY_UVEC3))
      elsif e.name == "gl_LocalInvocationIndex"
        if @bi_local_idx == 0_u32
          @bi_local_idx = @b.add_global_var!(ops.SC_INPUT, @b.ty_u32!)
          @b.decorate1!(@bi_local_idx, ops.DEC_BUILT_IN, ops.BI_LOCAL_INVOCATION_INDEX)
        end
        return Ok(TypedVal.new(id: @b.emit_load!(@b.ty_u32!, @bi_local_idx), gty: lay.GTY_UINT))
      elsif e.name == "gl_Position"
        p = ensure_bi_pos!
        return Ok(TypedVal.new(id: @b.emit_load!(@b.ty_vec4_f32!, p), gty: lay.GTY_VEC4))
      end

      match find_var(e.name)
        when Some(v)
          if v.is_ubo_member
            ptr_ty = @b.ty_ptr!(v.storage_class, spv_ty!(v.gty))
            p = @b.emit_access_chain!(ptr_ty, v.var_id, [@b.const_i32!(v.member_idx)])
            return Ok(TypedVal.new(id: @b.emit_load!(spv_ty!(v.gty), p), gty: v.gty))
          end
          return Ok(TypedVal.new(id: @b.emit_load!(spv_ty!(v.gty), v.var_id), gty: v.gty))
        when None then return Err(GlslCompileError::UnknownIdentifier(e.name.clone))
      end
    elsif e.kind == parse.EXPR_MEMBER
      # Block member access `u.field` vs vector swizzle `v.xyz`
      base = ast.exprs[e.lhs]
      if base.kind == parse.EXPR_IDENT
        match find_block_member(base.name, e.name)
          when Some(bm)
            ptr_ty = @b.ty_ptr!(bm.storage_class, spv_ty!(bm.gty))
            p = @b.emit_access_chain!(ptr_ty, bm.var_id, [@b.const_i32!(bm.member_idx)])
            return Ok(TypedVal.new(id: @b.emit_load!(spv_ty!(bm.gty), p), gty: bm.gty))
          when None then ()
        end
      end
      v = try eval_expr!(ast, e.lhs)
      sw = e.name
      sc_gty = gty_scalar(v.gty)
      sc_ty = spv_ty!(sc_gty)
      if sw.byte_len == 1
        idx = match swizzle_char_idx(sw[0])
          when Some(k) then k
          when None    then return Err(GlslCompileError::UnsupportedConstruct(sw.clone))
        end
        ex = @b.emit_composite_extract!(sc_ty, v.id, idx)
        return Ok(TypedVal.new(id: ex, gty: sc_gty))
      else
        lanes = Array[UInt32].with_capacity(sw.byte_len.to_u64)
        k: Int64 = 0
        while k < sw.byte_len && k < 4
          idx = match swizzle_char_idx(sw[k])
            when Some(c) then c
            when None    then return Err(GlslCompileError::UnsupportedConstruct(sw.clone))
          end
          lanes.push!(idx)
          k += 1
        end
        res_gty = make_vec_gty(sc_gty, lanes.size.to_u32)
        sh = @b.emit_vector_shuffle!(spv_ty!(res_gty), v.id, v.id, lanes)
        return Ok(TypedVal.new(id: sh, gty: res_gty))
      end
    elsif e.kind == parse.EXPR_INDEX
      (p, pgty, _) = try resolve_lvalue_ptr!(ast, expr_id)
      return Ok(TypedVal.new(id: @b.emit_load!(spv_ty!(pgty), p), gty: pgty))
    elsif e.kind == parse.EXPR_UNARY
      sub = try eval_expr!(ast, e.lhs)
      if e.op == lex.TOK_MINUS
        spv_op = if gty_scalar(sub.gty) == lay.GTY_FLOAT then ops.OP_F_NEGATE else ops.OP_S_NEGATE end
        return Ok(TypedVal.new(id: @b.emit_op1!(spv_op, spv_ty!(sub.gty), sub.id), gty: sub.gty))
      elsif e.op == lex.TOK_BANG
        return Ok(TypedVal.new(id: @b.emit_op1!(ops.OP_LOGICAL_NOT, @b.ty_bool!, sub.id), gty: lay.GTY_BOOL))
      elsif e.op == lex.TOK_TILDE
        return Ok(TypedVal.new(id: @b.emit_op1!(ops.OP_NOT, spv_ty!(sub.gty), sub.id), gty: sub.gty))
      end
      return Ok(sub)
    elsif e.kind == parse.EXPR_BINARY
      return eval_binary!(ast, e.op, e.lhs, e.rhs)
    elsif e.kind == parse.EXPR_TERNARY
      cond = try eval_expr!(ast, e.lhs)
      tv = try eval_expr!(ast, e.rhs)
      fv = try eval_expr!(ast, e.third)
      fvc = coerce_to_gty!(fv, tv.gty)
      return Ok(TypedVal.new(id: @b.emit_select!(spv_ty!(tv.gty), cond.id, tv.id, fvc.id), gty: tv.gty))
    elsif e.kind == parse.EXPR_ASSIGN
      return eval_assign!(ast, e.op, e.lhs, e.rhs)
    elsif e.kind == parse.EXPR_CALL
      return eval_call!(ast, e.name, e.args)
    else
      Err(GlslCompileError::UnsupportedConstruct("expr"))
    end
  end

  def eval_binary!(ast: parse.GlslAst, op: UInt32, lhs_id: Int64, rhs_id: Int64) -> Result[TypedVal, GlslCompileError]
    lv = try eval_expr!(ast, lhs_id)
    rv = try eval_expr!(ast, rhs_id)

    # Matrix * Vector / Matrix * Matrix / Vector * Matrix
    if op == lex.TOK_STAR
      if (lv.gty == lay.GTY_MAT4 && rv.gty == lay.GTY_VEC4) ||
         (lv.gty == lay.GTY_MAT3 && rv.gty == lay.GTY_VEC3) ||
         (lv.gty == lay.GTY_MAT2 && rv.gty == lay.GTY_VEC2)
        return Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_MATRIX_TIMES_VECTOR, spv_ty!(rv.gty), lv.id, rv.id), gty: rv.gty))
      elsif (lv.gty == lay.GTY_VEC4 && rv.gty == lay.GTY_MAT4) ||
            (lv.gty == lay.GTY_VEC3 && rv.gty == lay.GTY_MAT3) ||
            (lv.gty == lay.GTY_VEC2 && rv.gty == lay.GTY_MAT2)
        return Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_VECTOR_TIMES_MATRIX, spv_ty!(lv.gty), lv.id, rv.id), gty: lv.gty))
      elsif lv.gty == rv.gty && (lv.gty == lay.GTY_MAT2 || lv.gty == lay.GTY_MAT3 || lv.gty == lay.GTY_MAT4)
        return Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_MATRIX_TIMES_MATRIX, spv_ty!(lv.gty), lv.id, rv.id), gty: lv.gty))
      end
    end

    # Promote target type (wider vector / float over int)
    res_gty = if gty_elem_count(lv.gty) >= gty_elem_count(rv.gty) then lv.gty else rv.gty end
    if gty_scalar(lv.gty) == lay.GTY_FLOAT || gty_scalar(rv.gty) == lay.GTY_FLOAT
      res_gty = make_vec_gty(lay.GTY_FLOAT, gty_elem_count(res_gty))
    end
    la = coerce_to_gty!(lv, res_gty)
    rb = coerce_to_gty!(rv, res_gty)
    is_flt = gty_scalar(res_gty) == lay.GTY_FLOAT
    is_u = gty_scalar(res_gty) == lay.GTY_UINT
    ty = spv_ty!(res_gty)

    if op == lex.TOK_PLUS
      Ok(TypedVal.new(id: @b.emit_op2!(if is_flt then ops.OP_F_ADD else ops.OP_I_ADD end, ty, la.id, rb.id), gty: res_gty))
    elsif op == lex.TOK_MINUS
      Ok(TypedVal.new(id: @b.emit_op2!(if is_flt then ops.OP_F_SUB else ops.OP_I_SUB end, ty, la.id, rb.id), gty: res_gty))
    elsif op == lex.TOK_STAR
      Ok(TypedVal.new(id: @b.emit_op2!(if is_flt then ops.OP_F_MUL else ops.OP_I_MUL end, ty, la.id, rb.id), gty: res_gty))
    elsif op == lex.TOK_SLASH
      spv_op = if is_flt then ops.OP_F_DIV elsif is_u then ops.OP_U_DIV else ops.OP_S_DIV end
      Ok(TypedVal.new(id: @b.emit_op2!(spv_op, ty, la.id, rb.id), gty: res_gty))
    elsif op == lex.TOK_PERCENT
      spv_op = if is_u then ops.OP_U_MOD else ops.OP_S_REM end
      Ok(TypedVal.new(id: @b.emit_op2!(spv_op, ty, la.id, rb.id), gty: res_gty))
    elsif op == lex.TOK_AMP
      Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_BITWISE_AND, ty, la.id, rb.id), gty: res_gty))
    elsif op == lex.TOK_PIPE
      Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_BITWISE_OR, ty, la.id, rb.id), gty: res_gty))
    elsif op == lex.TOK_CARET
      Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_BITWISE_XOR, ty, la.id, rb.id), gty: res_gty))
    elsif op == lex.TOK_SHL
      Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_SHIFT_LEFT_LOGICAL, ty, la.id, rb.id), gty: res_gty))
    elsif op == lex.TOK_SHR
      Ok(TypedVal.new(id: @b.emit_op2!(if is_u then ops.OP_SHIFT_RIGHT_LOGICAL else ops.OP_SHIFT_RIGHT_ARITHMETIC end, ty, la.id, rb.id), gty: res_gty))
    elsif op == lex.TOK_AND_AND
      Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_LOGICAL_AND, @b.ty_bool!, lv.id, rv.id), gty: lay.GTY_BOOL))
    elsif op == lex.TOK_OR_OR
      Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_LOGICAL_OR, @b.ty_bool!, lv.id, rv.id), gty: lay.GTY_BOOL))
    elsif op == lex.TOK_EQ || op == lex.TOK_NE || op == lex.TOK_LT || op == lex.TOK_LE || op == lex.TOK_GT || op == lex.TOK_GE
      spv_op = if op == lex.TOK_EQ
        if is_flt then ops.OP_F_ORD_EQUAL else ops.OP_I_EQUAL end
      elsif op == lex.TOK_NE
        if is_flt then ops.OP_F_UNORD_NOT_EQUAL else ops.OP_I_NOT_EQUAL end
      elsif op == lex.TOK_LT
        if is_flt then ops.OP_F_ORD_LESS_THAN elsif is_u then ops.OP_U_LESS_THAN else ops.OP_S_LESS_THAN end
      elsif op == lex.TOK_LE
        if is_flt then ops.OP_F_ORD_LESS_THAN_EQUAL elsif is_u then ops.OP_U_LESS_THAN_EQUAL else ops.OP_S_LESS_THAN_EQUAL end
      elsif op == lex.TOK_GT
        if is_flt then ops.OP_F_ORD_GREATER_THAN elsif is_u then ops.OP_U_GREATER_THAN else ops.OP_S_GREATER_THAN end
      else
        if is_flt then ops.OP_F_ORD_GREATER_THAN_EQUAL elsif is_u then ops.OP_U_GREATER_THAN_EQUAL else ops.OP_S_GREATER_THAN_EQUAL end
      end
      ec = gty_elem_count(res_gty)
      if ec > 1_u32
        bvec_ty = @b.ty_vec!(@b.ty_bool!, ec)
        vcmp = @b.emit_op2!(spv_op, bvec_ty, la.id, rb.id)
        red_op = if op == lex.TOK_NE then ops.OP_ANY else ops.OP_ALL end
        Ok(TypedVal.new(id: @b.emit_op1!(red_op, @b.ty_bool!, vcmp), gty: lay.GTY_BOOL))
      else
        Ok(TypedVal.new(id: @b.emit_op2!(spv_op, @b.ty_bool!, la.id, rb.id), gty: lay.GTY_BOOL))
      end
    else
      Err(GlslCompileError::UnsupportedConstruct("binary op"))
    end
  end

  def eval_assign!(ast: parse.GlslAst, op: UInt32, lhs_id: Int64, rhs_id: Int64) -> Result[TypedVal, GlslCompileError]
    (ptr, pgty, swiz) = try resolve_lvalue_ptr!(ast, lhs_id)
    rv = if op == lex.TOK_ASSIGN
      try eval_expr!(ast, rhs_id)
    else
      bin_op = if op == lex.TOK_PLUS_EQ then lex.TOK_PLUS
      elsif op == lex.TOK_MINUS_EQ then lex.TOK_MINUS
      elsif op == lex.TOK_STAR_EQ then lex.TOK_STAR
      else lex.TOK_SLASH
      end
      try eval_binary!(ast, bin_op, lhs_id, rhs_id)
    end

    if swiz.byte_len == 0
      val = coerce_to_gty!(rv, pgty)
      @b.emit_store!(ptr, val.id)
      return Ok(val)
    end

    # Swizzled write (e.g. `v.xy = ...`, `gl_Position.z = ...`)
    old_v = @b.emit_load!(spv_ty!(pgty), ptr)
    sc_gty = gty_scalar(pgty)
    sc_ty = spv_ty!(sc_gty)
    cur = old_v
    if swiz.byte_len == 1
      idx = match swizzle_char_idx(swiz[0])
        when Some(c) then c
        when None    then return Err(GlslCompileError::UnsupportedConstruct(swiz))
      end
      sc = coerce_to_gty!(rv, sc_gty)
      cur = @b.emit_composite_insert!(spv_ty!(pgty), sc.id, cur, idx)
    else
      r_vec = coerce_to_gty!(rv, make_vec_gty(sc_gty, swiz.byte_len.to_u32))
      k: Int64 = 0
      while k < swiz.byte_len && k < 4
        idx = match swizzle_char_idx(swiz[k])
          when Some(c) then c
          when None    then return Err(GlslCompileError::UnsupportedConstruct(swiz))
        end
        elem = @b.emit_composite_extract!(sc_ty, r_vec.id, k.to_u32)
        cur = @b.emit_composite_insert!(spv_ty!(pgty), elem, cur, idx)
        k += 1
      end
    end
    @b.emit_store!(ptr, cur)
    Ok(rv)
  end

  def eval_call!(ast: parse.GlslAst, name: StrView, arg_ids: Array[Int64]) -> Result[TypedVal, GlslCompileError]
    # SSBO atomic built-ins take an lvalue pointer as arg 0!
    if (name == "atomicAdd" || name == "atomicMin" || name == "atomicMax" ||
        name == "atomicAnd" || name == "atomicOr" || name == "atomicXor" ||
        name == "atomicExchange") && arg_ids.size == 2
      (ptr, pgty, _) = try resolve_lvalue_ptr!(ast, arg_ids[0])
      dv = try eval_expr!(ast, arg_ids[1])
      dc = coerce_to_gty!(dv, pgty)
      is_u = pgty == lay.GTY_UINT
      spv_aop = if name == "atomicAdd" then ops.OP_ATOMIC_I_ADD
      elsif name == "atomicMin" then (if is_u then ops.OP_ATOMIC_U_MIN else ops.OP_ATOMIC_S_MIN end)
      elsif name == "atomicMax" then (if is_u then ops.OP_ATOMIC_U_MAX else ops.OP_ATOMIC_S_MAX end)
      elsif name == "atomicAnd" then ops.OP_ATOMIC_AND
      elsif name == "atomicOr" then ops.OP_ATOMIC_OR
      elsif name == "atomicXor" then ops.OP_ATOMIC_XOR
      else ops.OP_ATOMIC_EXCHANGE
      end
      old_v = @b.emit_op4!(spv_aop, spv_ty!(pgty), ptr, @b.const_u32!(ops.SCOPE_DEVICE), @b.const_u32!(ops.SEM_NONE), dc.id)
      return Ok(TypedVal.new(id: old_v, gty: pgty))
    end

    vals = Array[TypedVal].with_capacity(arg_ids.size.to_u64)
    i: Int64 = 0
    while i < arg_ids.size
      v = try eval_expr!(ast, arg_ids[i])
      vals.push!(v)
      i += 1
    end

    # Type constructors: float/int/uint/vec2/vec3/vec4/ivec*/uvec*
    match parse.type_name_to_gty(name)
      when Some(target_gty)
        tc = gty_elem_count(target_gty)
        sc_gty = gty_scalar(target_gty)
        if tc == 1_u32 && vals.size == 1
          return Ok(coerce_to_gty!(vals[0], target_gty))
        elsif tc > 1_u32 && vals.size == 1 && gty_elem_count(vals[0].gty) == 1_u32
          return Ok(coerce_to_gty!(vals[0], target_gty))
        elsif tc > 1_u32
          # Flatten component arguments into vector constructor
          elems = Array[UInt32].with_capacity(tc.to_u64)
          sc_ty = spv_ty!(sc_gty)
          ai: Int64 = 0
          while ai < vals.size && elems.size.to_u32 < tc
            av = vals[ai]
            ac = gty_elem_count(av.gty)
            if ac == 1_u32
              elems.push!(coerce_to_gty!(av, sc_gty).id)
            else
              av_sc = gty_scalar(av.gty)
              av_sc_ty = spv_ty!(av_sc)
              k: UInt32 = 0_u32
              while k < ac && elems.size.to_u32 < tc
                ex = @b.emit_composite_extract!(av_sc_ty, av.id, k)
                co = coerce_to_gty!(TypedVal.new(id: ex, gty: av_sc), sc_gty)
                elems.push!(co.id)
                k += 1_u32
              end
            end
            ai += 1
          end
          if elems.size.to_u32 != tc
            return Err(GlslCompileError::UnsupportedConstruct("vector constructor element count mismatch"))
          end
          return Ok(TypedVal.new(id: @b.emit_composite_construct!(spv_ty!(target_gty), elems), gty: target_gty))
        end
      when None then ()
    end

    # Texture sampling (`texture(sampler, coord [, bias])`, `textureLod`, `texelFetch`)
    if name == "texture" && vals.size >= 2
      if vals[0].gty == lay.GTY_SAMPLER2DSHADOW
        # sampler2DShadow expects (xy, dref=z) -> OpImageSampleDrefImplicitLod returning f32
        xy = @b.emit_vector_shuffle!(@b.ty_vec2_f32!, vals[1].id, vals[1].id, [0_u32, 1_u32])
        dref = @b.emit_composite_extract!(@b.ty_f32!, vals[1].id, 2_u32)
        res = @b.emit_op3!(ops.OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, @b.ty_f32!, vals[0].id, xy, dref)
        return Ok(TypedVal.new(id: res, gty: lay.GTY_FLOAT))
      end
      res = @b.emit_op2!(ops.OP_IMAGE_SAMPLE_IMPLICIT_LOD, @b.ty_vec4_f32!, vals[0].id, vals[1].id)
      return Ok(TypedVal.new(id: res, gty: lay.GTY_VEC4))
    elsif name == "textureLod" && vals.size >= 3
      lod = coerce_to_gty!(vals[2], lay.GTY_FLOAT)
      res = @b.emit_op_n!(ops.OP_IMAGE_SAMPLE_EXPLICIT_LOD, @b.ty_vec4_f32!, [vals[0].id, vals[1].id, ops.IMG_OP_LOD, lod.id])
      return Ok(TypedVal.new(id: res, gty: lay.GTY_VEC4))
    elsif name == "texelFetch" && vals.size >= 3
      dim = if vals[0].gty == lay.GTY_SAMPLER3D then ops.DIM_3D else ops.DIM_2D end
      arr: UInt32 = if vals[0].gty == lay.GTY_SAMPLER2DARRAY then 1_u32 else 0_u32 end
      img_ty = @b.ty_image!(@b.ty_f32!, dim, 0_u32, arr, 0_u32, 1_u32, ops.IMG_FMT_UNKNOWN)
      img = @b.emit_op1!(100_u32, img_ty, vals[0].id) # OpImage
      lod = coerce_to_gty!(vals[2], lay.GTY_INT)
      res = @b.emit_op_n!(ops.OP_IMAGE_FETCH, @b.ty_vec4_f32!, [img, vals[1].id, ops.IMG_OP_LOD, lod.id])
      return Ok(TypedVal.new(id: res, gty: lay.GTY_VEC4))
    elsif name == "imageLoad" && vals.size >= 2
      res = @b.emit_op2!(ops.OP_IMAGE_READ, @b.ty_vec4_f32!, vals[0].id, vals[1].id)
      return Ok(TypedVal.new(id: res, gty: lay.GTY_VEC4))
    elsif name == "imageStore" && vals.size >= 3
      @b.emit_void_op!(ops.OP_IMAGE_WRITE, [vals[0].id, vals[1].id, vals[2].id])
      return Ok(TypedVal.new(id: 0_u32, gty: lay.GTY_VOID))
    elsif name == "barrier"
      @b.emit_void_op!(ops.OP_CONTROL_BARRIER, [@b.const_u32!(ops.SCOPE_WORKGROUP), @b.const_u32!(ops.SCOPE_WORKGROUP), @b.const_u32!(ops.SEM_WORKGROUP_MEMORY | ops.SEM_ACQUIRE_RELEASE)])
      return Ok(TypedVal.new(id: 0_u32, gty: lay.GTY_VOID))
    elsif name == "memoryBarrier" || name == "memoryBarrierBuffer" || name == "memoryBarrierShared" || name == "groupMemoryBarrier"
      sem = if name == "memoryBarrierShared" then ops.SEM_WORKGROUP_MEMORY | ops.SEM_ACQUIRE_RELEASE
      else ops.SEM_UNIFORM_MEMORY | ops.SEM_WORKGROUP_MEMORY | ops.SEM_IMAGE_MEMORY | ops.SEM_ACQUIRE_RELEASE
      end
      scope = if name == "memoryBarrierShared" || name == "groupMemoryBarrier" then ops.SCOPE_WORKGROUP else ops.SCOPE_DEVICE end
      @b.emit_void_op!(ops.OP_MEMORY_BARRIER, [@b.const_u32!(scope), @b.const_u32!(sem)])
      return Ok(TypedVal.new(id: 0_u32, gty: lay.GTY_VOID))
    elsif name == "dot" && vals.size == 2
      return Ok(TypedVal.new(id: @b.emit_op2!(ops.OP_DOT, @b.ty_f32!, vals[0].id, vals[1].id), gty: lay.GTY_FLOAT))
    elsif name == "cross" && vals.size == 2
      return Ok(TypedVal.new(id: @b.emit_glsl2!(ops.GLSL_CROSS, @b.ty_vec3_f32!, vals[0].id, vals[1].id), gty: lay.GTY_VEC3))
    elsif name == "length" && vals.size == 1
      return Ok(TypedVal.new(id: @b.emit_glsl1!(ops.GLSL_LENGTH, @b.ty_f32!, vals[0].id), gty: lay.GTY_FLOAT))
    elsif name == "distance" && vals.size == 2
      return Ok(TypedVal.new(id: @b.emit_glsl2!(ops.GLSL_DISTANCE, @b.ty_f32!, vals[0].id, vals[1].id), gty: lay.GTY_FLOAT))
    elsif name == "normalize" && vals.size == 1
      return Ok(TypedVal.new(id: @b.emit_glsl1!(ops.GLSL_NORMALIZE, spv_ty!(vals[0].gty), vals[0].id), gty: vals[0].gty))
    elsif name == "reflect" && vals.size == 2
      return Ok(TypedVal.new(id: @b.emit_glsl2!(ops.GLSL_REFLECT, spv_ty!(vals[0].gty), vals[0].id, vals[1].id), gty: vals[0].gty))
    elsif name == "mix" && vals.size == 3
      t_v = coerce_to_gty!(vals[2], vals[0].gty)
      return Ok(TypedVal.new(id: @b.emit_glsl3!(ops.GLSL_FMIX, spv_ty!(vals[0].gty), vals[0].id, vals[1].id, t_v.id), gty: vals[0].gty))
    elsif name == "smoothstep" && vals.size == 3
      e0 = coerce_to_gty!(vals[0], vals[2].gty)
      e1 = coerce_to_gty!(vals[1], vals[2].gty)
      return Ok(TypedVal.new(id: @b.emit_glsl3!(49_u32, spv_ty!(vals[2].gty), e0.id, e1.id, vals[2].id), gty: vals[2].gty)) # GLSL SmoothStep
    elsif name == "step" && vals.size == 2
      e0 = coerce_to_gty!(vals[0], vals[1].gty)
      return Ok(TypedVal.new(id: @b.emit_glsl2!(48_u32, spv_ty!(vals[1].gty), e0.id, vals[1].id), gty: vals[1].gty)) # GLSL Step
    elsif name == "fma" && vals.size == 3
      b_v = coerce_to_gty!(vals[1], vals[0].gty)
      c_v = coerce_to_gty!(vals[2], vals[0].gty)
      return Ok(TypedVal.new(id: @b.emit_glsl3!(ops.GLSL_FMA, spv_ty!(vals[0].gty), vals[0].id, b_v.id, c_v.id), gty: vals[0].gty))
    elsif name == "atan" && vals.size == 2
      x_v = coerce_to_gty!(vals[1], vals[0].gty)
      return Ok(TypedVal.new(id: @b.emit_glsl2!(ops.GLSL_ATAN2, spv_ty!(vals[0].gty), vals[0].id, x_v.id), gty: vals[0].gty))
    elsif name == "clamp" && vals.size == 3
      lo = coerce_to_gty!(vals[1], vals[0].gty)
      hi = coerce_to_gty!(vals[2], vals[0].gty)
      sc0 = gty_scalar(vals[0].gty)
      gop = if sc0 == lay.GTY_INT then ops.GLSL_SCLAMP elsif sc0 == lay.GTY_UINT then ops.GLSL_UCLAMP else ops.GLSL_FCLAMP end
      return Ok(TypedVal.new(id: @b.emit_glsl3!(gop, spv_ty!(vals[0].gty), vals[0].id, lo.id, hi.id), gty: vals[0].gty))
    elsif (name == "min" || name == "max" || name == "pow") && vals.size == 2
      b_v = coerce_to_gty!(vals[1], vals[0].gty)
      sc0 = gty_scalar(vals[0].gty)
      gop = if name == "min"
        if sc0 == lay.GTY_INT then ops.GLSL_SMIN elsif sc0 == lay.GTY_UINT then ops.GLSL_UMIN else ops.GLSL_FMIN end
      elsif name == "max"
        if sc0 == lay.GTY_INT then ops.GLSL_SMAX elsif sc0 == lay.GTY_UINT then ops.GLSL_UMAX else ops.GLSL_FMAX end
      else
        ops.GLSL_POW
      end
      return Ok(TypedVal.new(id: @b.emit_glsl2!(gop, spv_ty!(vals[0].gty), vals[0].id, b_v.id), gty: vals[0].gty))
    elsif name == "dFdx" && vals.size == 1
      return Ok(TypedVal.new(id: @b.emit_op1!(ops.OP_DPDX, spv_ty!(vals[0].gty), vals[0].id), gty: vals[0].gty))
    elsif name == "dFdy" && vals.size == 1
      return Ok(TypedVal.new(id: @b.emit_op1!(ops.OP_DPDY, spv_ty!(vals[0].gty), vals[0].id), gty: vals[0].gty))
    elsif name == "fwidth" && vals.size == 1
      return Ok(TypedVal.new(id: @b.emit_op1!(ops.OP_FWIDTH, spv_ty!(vals[0].gty), vals[0].id), gty: vals[0].gty))
    elsif vals.size == 1
      sc0 = gty_scalar(vals[0].gty)
      gop: UInt32 = if name == "abs" then (if sc0 == lay.GTY_INT then ops.GLSL_SABS else ops.GLSL_FABS end)
      elsif name == "sin" then ops.GLSL_SIN
      elsif name == "cos" then ops.GLSL_COS
      elsif name == "tan" then ops.GLSL_TAN
      elsif name == "asin" then ops.GLSL_ASIN
      elsif name == "acos" then ops.GLSL_ACOS
      elsif name == "atan" then ops.GLSL_ATAN
      elsif name == "sqrt" then ops.GLSL_SQRT
      elsif name == "inversesqrt" then ops.GLSL_INV_SQRT
      elsif name == "exp" then ops.GLSL_EXP
      elsif name == "exp2" then ops.GLSL_EXP2
      elsif name == "log" then ops.GLSL_LOG
      elsif name == "log2" then ops.GLSL_LOG2
      elsif name == "floor" then ops.GLSL_FLOOR
      elsif name == "ceil" then ops.GLSL_CEIL
      elsif name == "round" then ops.GLSL_ROUND
      elsif name == "fract" then ops.GLSL_FRACT
      elsif name == "trunc" then ops.GLSL_TRUNC
      elsif name == "sign" then ops.GLSL_FSIGN
      else 0_u32
      end
      if gop != 0_u32
        return Ok(TypedVal.new(id: @b.emit_glsl1!(gop, spv_ty!(vals[0].gty), vals[0].id), gty: vals[0].gty))
      end
    end

    Err(GlslCompileError::UnsupportedConstruct(name.to_string))
  end

  def emit_vs_epilogue_hooks!
    return if @stage != abi.STAGE_VS
    f32_ty = @b.ty_f32!
    v4f = @b.ty_vec4_f32!

    if @bi_pos != 0_u32 && (@opts.remap_depth_neg1_to_01 || @opts.flip_y_default_fbo)
      pos = @b.emit_load!(v4f, @bi_pos)
      cur = pos
      if @opts.flip_y_default_fbo
        y = @b.emit_composite_extract!(f32_ty, cur, 1_u32)
        ny = @b.emit_op1!(ops.OP_F_NEGATE, f32_ty, y)
        cur = @b.emit_composite_insert!(v4f, ny, cur, 1_u32)
      end
      if @opts.remap_depth_neg1_to_01
        # OpenGL [-1, 1] -> Vulkan [0, 1]: z' = (z + w) * 0.5
        z = @b.emit_composite_extract!(f32_ty, cur, 2_u32)
        w = @b.emit_composite_extract!(f32_ty, cur, 3_u32)
        zw = @b.emit_op2!(ops.OP_F_ADD, f32_ty, z, w)
        half = @b.const_f32_bits!(0x3F00_0000_u32)
        nz = @b.emit_op2!(ops.OP_F_MUL, f32_ty, zw, half)
        cur = @b.emit_composite_insert!(v4f, nz, cur, 2_u32)
      end
      @b.emit_store!(@bi_pos, cur)
    end

    if @opts.emit_default_point_size && @bi_point_size == 0_u32
      ps = ensure_bi_point_size!
      @b.emit_store!(ps, @b.const_f32_bits!(0x3F80_0000_u32))
    end
  end

  def lower_stmt!(ast: parse.GlslAst, stmt_id: Int64) -> Result[Unit, GlslCompileError]
    return Ok(Unit) if stmt_id < 0 || @b.block_terminated?
    s = ast.stmts[stmt_id]
    if s.kind == parse.STMT_BLOCK
      saved_len = @vars.size
      i: Int64 = 0
      while i < s.stmts.size
        _ = try lower_stmt!(ast, s.stmts[i])
        i += 1
      end
      while @vars.size > saved_len
        _ = @vars.pop!
      end
      Ok(Unit)
    elsif s.kind == parse.STMT_VAR_DECL
      ty = spv_ty!(s.gty)
      var_id = @b.add_local_var!(ty, @b.const_null!(ty))
      if s.expr_a >= 0
        iv = try eval_expr!(ast, s.expr_a)
        cv = coerce_to_gty!(iv, s.gty)
        @b.emit_store!(var_id, cv.id)
      end
      @vars.push!(VarSlot.new(
        name: s.name.clone, gty: s.gty, var_id: var_id,
        storage_class: ops.SC_FUNCTION, is_ubo_member: false, member_idx: 0_u32
      ))
      Ok(Unit)
    elsif s.kind == parse.STMT_EXPR
      _ = try eval_expr!(ast, s.expr_a)
      Ok(Unit)
    elsif s.kind == parse.STMT_DISCARD
      @b.emit_demote!
      Ok(Unit)
    elsif s.kind == parse.STMT_RETURN
      emit_vs_epilogue_hooks!
      @b.emit_return!
      Ok(Unit)
    elsif s.kind == parse.STMT_IF
      cv = try eval_expr!(ast, s.expr_a)
      then_l = @b.alloc_id!
      else_l = @b.alloc_id!
      merge_l = @b.alloc_id!
      @b.emit_selection_merge!(merge_l)
      @b.emit_branch_cond!(cv.id, then_l, if s.stmt_b >= 0 then else_l else merge_l end)
      @b.emit_label!(then_l)
      _ = try lower_stmt!(ast, s.stmt_a)
      @b.emit_branch!(merge_l)
      if s.stmt_b >= 0
        @b.emit_label!(else_l)
        _ = try lower_stmt!(ast, s.stmt_b)
        @b.emit_branch!(merge_l)
      end
      @b.emit_label!(merge_l)
      Ok(Unit)
    elsif s.kind == parse.STMT_WHILE || s.kind == parse.STMT_FOR
      saved_len = @vars.size
      if s.kind == parse.STMT_FOR && s.stmt_a >= 0
        _ = try lower_stmt!(ast, s.stmt_a)
      end
      hdr_l = @b.alloc_id!
      body_l = @b.alloc_id!
      cont_l = @b.alloc_id!
      merge_l = @b.alloc_id!
      @b.emit_branch!(hdr_l)
      @b.emit_label!(hdr_l)
      if s.expr_a >= 0
        cv = try eval_expr!(ast, s.expr_a)
        @b.emit_loop_merge!(merge_l, cont_l)
        @b.emit_branch_cond!(cv.id, body_l, merge_l)
      else
        @b.emit_loop_merge!(merge_l, cont_l)
        @b.emit_branch!(body_l)
      end
      @b.emit_label!(body_l)
      @loops.push!(LoopTargets.new(cont_lbl: cont_l, merge_lbl: merge_l))
      body_id = if s.kind == parse.STMT_FOR then s.stmt_b else s.stmt_a end
      _ = try lower_stmt!(ast, body_id)
      _ = @loops.pop!
      @b.emit_branch!(cont_l)
      @b.emit_label!(cont_l)
      if s.kind == parse.STMT_FOR && s.expr_b >= 0
        _ = try eval_expr!(ast, s.expr_b)
      end
      @b.emit_branch!(hdr_l)
      @b.emit_label!(merge_l)
      while @vars.size > saved_len
        _ = @vars.pop!
      end
      Ok(Unit)
    elsif s.kind == parse.STMT_BREAK
      if !@loops.empty?
        @b.emit_branch!(@loops[@loops.size - 1].merge_lbl)
      end
      Ok(Unit)
    elsif s.kind == parse.STMT_CONTINUE
      if !@loops.empty?
        @b.emit_branch!(@loops[@loops.size - 1].cont_lbl)
      end
      Ok(Unit)
    else
      Ok(Unit)
    end
  end
end

pub def compile_glsl(
  source: StrView,
  stage: UInt32,
  opts: GlslCompileOptions = GlslCompileOptions.default
) -> Result[GlslCompiledShader, GlslCompileError]
  pp = match preproc.preprocess_glsl(source)
    when Ok(r)  then r
    when Err(e) then return Err(GlslCompileError::PreprocErr(e))
  end
  toks = lex.lex_glsl(pp.source)
  ast = match parse.parse_glsl(take toks)
    when Ok(a)  then a
    when Err(e) then return Err(GlslCompileError::ParseErr(e))
  end
  unit = sema.analyze_glsl(stage, pp.version, pp.profile, take ast)

  em = if stage == abi.STAGE_VS then ops.EXEC_MODEL_VERTEX
  elsif stage == abi.STAGE_PS then ops.EXEC_MODEL_FRAGMENT
  elsif stage == abi.STAGE_CS then ops.EXEC_MODEL_GLCOMPUTE
  elsif stage == abi.STAGE_GS then ops.EXEC_MODEL_GEOMETRY
  elsif stage == abi.STAGE_HS then ops.EXEC_MODEL_TESS_CONTROL
  else ops.EXEC_MODEL_TESS_EVAL
  end

  ctx = LowerCtx.new(
    stage: stage,
    opts: opts,
    b: emit.SpirvBuilder.create(em, "main", opts.spirv_ver),
    manifest: abi.ShaderBindingManifest.create(abi.ABI_GLSL, stage),
    vars: Array[VarSlot].new,
    block_members: Array[BlockMemberSlot].new,
    push_ubo_var: 0_u32,
    bi_pos: 0_u32,
    bi_point_size: 0_u32,
    bi_vertex_idx: 0_u32,
    bi_instance_idx: 0_u32,
    bi_base_instance: 0_u32,
    bi_frag_coord: 0_u32,
    bi_front_facing: 0_u32,
    bi_frag_depth: 0_u32,
    bi_global_id: 0_u32,
    bi_group_id: 0_u32,
    bi_local_id: 0_u32,
    bi_local_idx: 0_u32,
    loops: Array[LoopTargets].new
  )

  _ = try ctx.init_unit_decls!(unit)

  # Find `main()` function
  main_body: Int64 = -1
  i: Int64 = 0
  while i < unit.ast.funcs.size
    if unit.ast.funcs[i].name == "main"
      main_body = unit.ast.funcs[i].body_stmt
      break
    end
    i += 1
  end
  if main_body < 0
    return Err(GlslCompileError::MissingMain)
  end

  _ = ctx.b.begin_entry_fn!
  _ = try ctx.lower_stmt!(unit.ast, main_body)
  if !ctx.b.block_terminated?
    ctx.emit_vs_epilogue_hooks!
    ctx.b.emit_return!
  end

  words = match ctx.b.finish_words!
    when Ok(w)  then w
    when Err(e) then return Err(GlslCompileError::VerifyErr(e))
  end
  bytes = emit.spirv_words_to_le_bytes(words)
  Ok(GlslCompiledShader.new(
    spirv_words: take words,
    spirv_bytes: take bytes,
    manifest: take ctx.manifest,
    reflection: take unit.reflection
  ))
end
