# Helios Shader Compiler — DXBC Tier 0 Lowering (Windows 11 DWM / Basic Desktop)
# Owns:    D3D11 SM 4.0/5.0/5.1 Tier-0 lowering (VS/PS) to Logical SPIR-V 1.5/1.6
#          Enforces D3D11->Vulkan parity: negative-viewport Y-flip, [0,1] depth,
#          SV_InstanceID = InstanceIndex - BaseInstance, abs->neg->op->sat order,
#          movc/if bitcast_u32 != 0 (-0.0 is nonzero), discard -> OpDemoteToHelperInvocation,
#          Location = reg_idx + Component = lsb(mask), <= 4 descriptor sets
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs)

module HeliosShaderDxbcLowerT0

import spirv_ops as ops
import spirv_verify as verify
import spirv_emit as emit
import binding_abi as abi
import dxbc_container as cont
import dxbc_decode as dec
import dxbc_decls as decls

pub enum LowerError =
  | ContainerError(cont.DxbcError)
  | VerifyError(verify.SpirvCheckError)
  | UnsupportedStage(UInt32)
  | UnsupportedOpcode(UInt32)
  | InvalidOperand(UInt32)
  | UnbalancedControlFlow
  | BindingOutOfRange(UInt32)

pub struct LoweredShader
  spirv_words: Array[UInt32]
  spirv_bytes: Array[UInt8]
  manifest: abi.ShaderBindingManifest
end

# ============================================================================
# 1. Internal Lowering Context (Shared with Wave 2 T1/T2 Lowerers)
# ============================================================================

pub const CF_IF: UInt32 = 1_u32
pub const CF_LOOP: UInt32 = 2_u32
pub const CF_SWITCH: UInt32 = 3_u32

pub struct CfFrame
  kind: UInt32
  lbl_a: UInt32    # IF: else_lbl,   LOOP: hdr_lbl,   SWITCH: default_lbl
  lbl_b: UInt32    # IF: merge_lbl,  LOOP: cont_lbl,  SWITCH: merge_lbl
  lbl_c: UInt32    # IF: unused,     LOOP: merge_lbl, SWITCH: unused
  has_else: Bool
  dead: Bool
end

pub def need_ops(inst: dec.DxbcInst, min_count: Int64) -> Result[Unit, LowerError]
  if inst.operands.size < min_count
    return Err(LowerError::InvalidOperand(inst.opcode))
  end
  Ok(Unit)
end

pub struct IoBinding
  reg_idx: UInt32
  first_comp: UInt32
  comp_count: UInt32
  sys_val: UInt32
  comp_type: UInt32
  var_id: UInt32
  aux_var_id: UInt32   # BaseInstance for SV_InstanceID
  elem_ty: UInt32
  vec_ty: UInt32
  shadow_var: UInt32   # Function-local vec4<f32> shadow
end

pub struct CBufferBinding
  slot: UInt32
  var_id: UInt32
  vec4_count: UInt32
end

pub struct SamplerBinding
  slot: UInt32
  var_id: UInt32
end

pub struct ResourceBinding
  slot: UInt32
  dim: UInt32
  spv_dim: UInt32
  arrayed: UInt32
  ms: UInt32
  ret_type: UInt32
  var_id: UInt32
  img_ty: UInt32
  sampled_ty: UInt32
end

pub struct IndexableTempSlot
  reg_idx: UInt32
  var_id: UInt32
  elem_count: UInt32
end

pub struct DxbcLowerCtx
  stage: UInt32
  set_idx: UInt32
  b: emit.SpirvBuilder
  manifest: abi.ShaderBindingManifest
  temps: Array[UInt32]              # r0..rN -> Function vec4<f32> vars
  x_temps: Array[IndexableTempSlot] # x#[] -> Function array<vec4<f32>, N> vars
  in_shadows: Array[UInt32]         # v0..v31 -> Function vec4<f32> shadow vars
  out_shadows: Array[UInt32]        # o0..o31 -> Function vec4<f32> shadow vars
  in_bindings: Array[IoBinding]
  out_bindings: Array[IoBinding]
  depth_out_var: UInt32
  depth_shadow_var: UInt32
  coverage_out_var: UInt32
  coverage_shadow_var: UInt32
  cbuffers: Array[CBufferBinding]
  samplers: Array[SamplerBinding]
  resources: Array[ResourceBinding]
  icb_var: UInt32
  icb_len: UInt32
  ps_a8_rt0_swizzle: Bool
  bi_global_id: UInt32
  bi_group_id: UInt32
  bi_local_id: UInt32
  bi_local_index: UInt32
  bi_tess_coord: UInt32
  bi_inv_id: UInt32
  bi_prim_id: UInt32
  cf_stack: Array[CfFrame]
end

pub def stage_to_exec_model(stage: UInt32) -> Option[UInt32]
  if stage == abi.STAGE_PS
    Some(ops.EXEC_MODEL_FRAGMENT)
  elsif stage == abi.STAGE_VS
    Some(ops.EXEC_MODEL_VERTEX)
  elsif stage == abi.STAGE_GS
    Some(ops.EXEC_MODEL_GEOMETRY)
  elsif stage == abi.STAGE_HS
    Some(ops.EXEC_MODEL_TESS_CONTROL)
  elsif stage == abi.STAGE_DS
    Some(ops.EXEC_MODEL_TESS_EVAL)
  elsif stage == abi.STAGE_CS
    Some(ops.EXEC_MODEL_GLCOMPUTE)
  else
    None
  end
end

pub def res_dim_to_spv(dim: UInt32) -> (UInt32, UInt32, UInt32)
  # Returns (spv_dim, arrayed, ms)
  if dim == decls.RES_DIM_BUFFER
    (ops.DIM_BUFFER, 0_u32, 0_u32)
  elsif dim == decls.RES_DIM_TEXTURE1D
    (ops.DIM_1D, 0_u32, 0_u32)
  elsif dim == decls.RES_DIM_TEXTURE1DARRAY
    (ops.DIM_1D, 1_u32, 0_u32)
  elsif dim == decls.RES_DIM_TEXTURE2D
    (ops.DIM_2D, 0_u32, 0_u32)
  elsif dim == decls.RES_DIM_TEXTURE2DARRAY
    (ops.DIM_2D, 1_u32, 0_u32)
  elsif dim == decls.RES_DIM_TEXTURE2DMS
    (ops.DIM_2D, 0_u32, 1_u32)
  elsif dim == decls.RES_DIM_TEXTURE2DMSARRAY
    (ops.DIM_2D, 1_u32, 1_u32)
  elsif dim == decls.RES_DIM_TEXTURE3D
    (ops.DIM_3D, 0_u32, 0_u32)
  elsif dim == decls.RES_DIM_TEXTURECUBE
    (ops.DIM_CUBE, 0_u32, 0_u32)
  elsif dim == decls.RES_DIM_TEXTURECUBEARRAY
    (ops.DIM_CUBE, 1_u32, 0_u32)
  else
    (ops.DIM_2D, 0_u32, 0_u32)
  end
end

pub def res_coord_count(spv_dim: UInt32, arrayed: UInt32) -> UInt32
  base: UInt32 = if spv_dim == ops.DIM_1D || spv_dim == ops.DIM_BUFFER
    1_u32
  elsif spv_dim == ops.DIM_2D
    2_u32
  else
    3_u32
  end
  base + arrayed
end

def max_reg_in_io(list: Array[decls.IoDecl]) -> UInt32
  m: UInt32 = 0_u32
  i: Int64 = 0
  while i < list.size
    if list[i].reg_idx + 1_u32 > m
      m = list[i].reg_idx + 1_u32
    end
    i += 1
  end
  m
end

impl DxbcLowerCtx
  def ensure_temp!(idx: UInt32) -> UInt32
    v4f = @b.ty_vec4_f32!
    zero = @b.const_null!(v4f)
    while @temps.size.to_u32 <= idx
      @temps.push!(@b.add_local_var!(v4f, zero))
    end
    @temps[idx.to_i64]
  end

  def ensure_in_shadow!(idx: UInt32) -> UInt32
    v4f = @b.ty_vec4_f32!
    zero = @b.const_null!(v4f)
    while @in_shadows.size.to_u32 <= idx
      @in_shadows.push!(@b.add_local_var!(v4f, zero))
    end
    @in_shadows[idx.to_i64]
  end

  def ensure_out_shadow!(idx: UInt32) -> UInt32
    v4f = @b.ty_vec4_f32!
    zero = @b.const_null!(v4f)
    while @out_shadows.size.to_u32 <= idx
      @out_shadows.push!(@b.add_local_var!(v4f, zero))
    end
    @out_shadows[idx.to_i64]
  end

  def comp_type_to_spv_scalar!(ct: UInt32) -> UInt32
    if ct == cont.COMP_UINT32
      @b.ty_u32!
    elsif ct == cont.COMP_SINT32
      @b.ty_i32!
    else
      @b.ty_f32!
    end
  end

  pub def init_declarations!(d: decls.DxbcDecls, prog: dec.DxbcProgram, dual_src_o1: Bool = false) -> Result[Unit, LowerError]
    v4f = @b.ty_vec4_f32!
    zero_v4f = @b.const_null!(v4f)

    # 1. Execution modes
    if @stage == abi.STAGE_PS
      @b.add_exec_mode!(ops.EXEC_MODE_ORIGIN_UPPER_LEFT)
      if d.uses_depth_out
        @b.add_exec_mode!(ops.EXEC_MODE_DEPTH_REPLACING)
      end
      if d.uses_depth_ge
        @b.add_exec_mode!(ops.EXEC_MODE_DEPTH_GREATER)
      end
      if d.uses_depth_le
        @b.add_exec_mode!(ops.EXEC_MODE_DEPTH_LESS)
      end
    end

    # 2. Pre-allocate temp registers r0..rN
    t_cnt = if d.temp_count > 4096_u32 then 4096_u32 else d.temp_count end
    t: UInt32 = 0_u32
    while t < t_cnt
      @temps.push!(@b.add_local_var!(v4f, zero_v4f))
      t += 1_u32
    end

    # 2b. Pre-allocate indexable temp arrays x#[0..N-1]
    xt_i: Int64 = 0
    while xt_i < d.indexable_temps.size
      xt = d.indexable_temps[xt_i]
      ec = if xt.elem_count == 0_u32 then 1_u32 else xt.elem_count end
      arr_ty = @b.ty_array!(v4f, ec, 0_u32)
      zero_arr = @b.const_null!(arr_ty)
      var_id = @b.add_local_var!(arr_ty, zero_arr)
      @x_temps.push!(IndexableTempSlot.new(reg_idx: xt.reg_idx, var_id: var_id, elem_count: ec))
      xt_i += 1
    end

    # 3. Immediate Constant Buffer (ICB) if present
    if prog.icb_words.size >= 4
      n_vecs = (prog.icb_words.size / 4).to_u32
      vec_ids = Array[UInt32].with_capacity(n_vecs.to_u64)
      k: Int64 = 0
      while k < n_vecs.to_i64
        c0 = @b.const_f32_bits!(prog.icb_words[k * 4])
        c1 = @b.const_f32_bits!(prog.icb_words[k * 4 + 1])
        c2 = @b.const_f32_bits!(prog.icb_words[k * 4 + 2])
        c3 = @b.const_f32_bits!(prog.icb_words[k * 4 + 3])
        vec_ids.push!(@b.const_composite!(v4f, [c0, c1, c2, c3]))
        k += 1
      end
      arr_ty = @b.ty_array!(v4f, n_vecs, 0_u32)
      init_arr = @b.const_composite!(arr_ty, vec_ids)
      @icb_var = @b.add_global_var!(ops.SC_PRIVATE, arr_ty, init_arr)
      @icb_len = n_vecs
    end

    # 4. Constant Buffers (cb#)
    i: Int64 = 0
    while i < d.cbuffers.size
      cb = d.cbuffers[i]
      if !abi.dxbc_reg_in_range?(abi.RES_CBV, cb.slot)
        return Err(LowerError::BindingOutOfRange(cb.slot))
      end
      vcount = if cb.vec4_count == 0_u32 then 1_u32 else cb.vec4_count end
      arr_ty = @b.ty_array!(v4f, vcount, 16_u32)
      st_ty = @b.ty_struct!([arr_ty])
      @b.decorate!(st_ty, ops.DEC_BLOCK)
      @b.member_decorate1!(st_ty, 0_u32, ops.DEC_OFFSET, 0_u32)
      var_id = @b.add_global_var!(ops.SC_UNIFORM, st_ty)
      bind = abi.dxbc_binding_index(@stage, abi.RES_CBV, cb.slot)
      @b.decorate1!(var_id, ops.DEC_DESCRIPTOR_SET, @set_idx)
      @b.decorate1!(var_id, ops.DEC_BINDING, bind)
      @cbuffers.push!(CBufferBinding.new(slot: cb.slot, var_id: var_id, vec4_count: vcount))
      @manifest.add_binding!(@set_idx, bind, abi.RES_CBV, cb.slot, 0_u32)
      i += 1
    end

    # 5. Samplers (s#)
    samp_ty = @b.ty_sampler!
    i = 0
    while i < d.samplers.size
      sm = d.samplers[i]
      if !abi.dxbc_reg_in_range?(abi.RES_SAMPLER, sm.slot)
        return Err(LowerError::BindingOutOfRange(sm.slot))
      end
      var_id = @b.add_global_var!(ops.SC_UNIFORM_CONSTANT, samp_ty)
      bind = abi.dxbc_binding_index(@stage, abi.RES_SAMPLER, sm.slot)
      @b.decorate1!(var_id, ops.DEC_DESCRIPTOR_SET, @set_idx)
      @b.decorate1!(var_id, ops.DEC_BINDING, bind)
      @samplers.push!(SamplerBinding.new(slot: sm.slot, var_id: var_id))
      @manifest.add_binding!(@set_idx, bind, abi.RES_SAMPLER, sm.slot, 0_u32)
      i += 1
    end

    # 6. Shader Resource Views / Textures (t#)
    i = 0
    while i < d.resources.size
      rs = d.resources[i]
      if !abi.dxbc_reg_in_range?(abi.RES_SRV, rs.slot)
        return Err(LowerError::BindingOutOfRange(rs.slot))
      end
      (spv_dim, arrayed, ms) = res_dim_to_spv(rs.dim)
      sampled_ty: UInt32 = if rs.ret_type == decls.RET_UINT
        @b.ty_u32!
      elsif rs.ret_type == decls.RET_SINT
        @b.ty_i32!
      else
        @b.ty_f32!
      end
      img_ty = @b.ty_image!(sampled_ty, spv_dim, 0_u32, arrayed, ms, 1_u32, ops.IMG_FMT_UNKNOWN)
      var_id = @b.add_global_var!(ops.SC_UNIFORM_CONSTANT, img_ty)
      bind = abi.dxbc_binding_index(@stage, abi.RES_SRV, rs.slot)
      @b.decorate1!(var_id, ops.DEC_DESCRIPTOR_SET, @set_idx)
      @b.decorate1!(var_id, ops.DEC_BINDING, bind)
      @resources.push!(ResourceBinding.new(
        slot: rs.slot, dim: rs.dim, spv_dim: spv_dim, arrayed: arrayed, ms: ms,
        ret_type: rs.ret_type, var_id: var_id, img_ty: img_ty, sampled_ty: sampled_ty
      ))
      @manifest.add_binding!(@set_idx, bind, abi.RES_SRV, rs.slot, rs.dim)
      i += 1
    end

    # 7. Inputs (v#)
    i = 0
    while i < d.inputs.size
      inp = d.inputs[i]
      shadow = ensure_in_shadow!(inp.reg_idx)
      cc = if inp.comp_count == 0_u32 then 4_u32 else inp.comp_count end

      if @stage == abi.STAGE_PS && inp.sys_val == cont.SV_POSITION
        v_id = @b.add_global_var!(ops.SC_INPUT, v4f)
        @b.decorate1!(v_id, ops.DEC_BUILT_IN, ops.BI_FRAG_COORD)
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: 0_u32, comp_count: 4_u32,
          sys_val: inp.sys_val, comp_type: cont.COMP_FLOAT32,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: @b.ty_f32!, vec_ty: v4f, shadow_var: shadow
        ))
      elsif @stage == abi.STAGE_VS && inp.sys_val == cont.SV_VERTEX_ID
        ity = @b.ty_i32!
        v_id = @b.add_global_var!(ops.SC_INPUT, ity)
        @b.decorate1!(v_id, ops.DEC_BUILT_IN, ops.BI_VERTEX_INDEX)
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: inp.first_comp, comp_count: 1_u32,
          sys_val: inp.sys_val, comp_type: cont.COMP_UINT32,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: ity, vec_ty: ity, shadow_var: shadow
        ))
      elsif @stage == abi.STAGE_VS && inp.sys_val == cont.SV_INSTANCE_ID
        # RFC-0003 Parity Rule: SV_InstanceID = InstanceIndex - BaseInstance
        @b.add_capability!(ops.CAP_DRAW_PARAMETERS)
        ity = @b.ty_i32!
        inst_id = @b.add_global_var!(ops.SC_INPUT, ity)
        @b.decorate1!(inst_id, ops.DEC_BUILT_IN, ops.BI_INSTANCE_INDEX)
        base_id = @b.add_global_var!(ops.SC_INPUT, ity)
        @b.decorate1!(base_id, ops.DEC_BUILT_IN, ops.BI_BASE_INSTANCE)
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: inp.first_comp, comp_count: 1_u32,
          sys_val: inp.sys_val, comp_type: cont.COMP_UINT32,
          var_id: inst_id, aux_var_id: base_id, elem_ty: ity, vec_ty: ity, shadow_var: shadow
        ))
      elsif @stage == abi.STAGE_PS && inp.sys_val == cont.SV_IS_FRONT_FACE
        bty = @b.ty_bool!
        v_id = @b.add_global_var!(ops.SC_INPUT, bty)
        @b.decorate1!(v_id, ops.DEC_BUILT_IN, ops.BI_FRONT_FACING)
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: inp.first_comp, comp_count: 1_u32,
          sys_val: inp.sys_val, comp_type: cont.COMP_UINT32,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: bty, vec_ty: bty, shadow_var: shadow
        ))
      elsif @stage == abi.STAGE_PS && inp.sys_val == cont.SV_SAMPLE_INDEX
        @b.add_capability!(ops.CAP_SAMPLE_RATE_SHADING)
        ity = @b.ty_i32!
        v_id = @b.add_global_var!(ops.SC_INPUT, ity)
        @b.decorate1!(v_id, ops.DEC_BUILT_IN, ops.BI_SAMPLE_ID)
        @b.decorate!(v_id, ops.DEC_FLAT)
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: inp.first_comp, comp_count: 1_u32,
          sys_val: inp.sys_val, comp_type: cont.COMP_UINT32,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: ity, vec_ty: ity, shadow_var: shadow
        ))
      elsif (@stage == abi.STAGE_PS || @stage == abi.STAGE_GS) && inp.sys_val == cont.SV_PRIMITIVE_ID
        @b.add_capability!(ops.CAP_GEOMETRY)
        ity = @b.ty_i32!
        v_id = @b.add_global_var!(ops.SC_INPUT, ity)
        @b.decorate1!(v_id, ops.DEC_BUILT_IN, ops.BI_PRIMITIVE_ID)
        if @stage == abi.STAGE_PS
          @b.decorate!(v_id, ops.DEC_FLAT)
        end
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: inp.first_comp, comp_count: 1_u32,
          sys_val: inp.sys_val, comp_type: cont.COMP_UINT32,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: ity, vec_ty: ity, shadow_var: shadow
        ))
      elsif @stage == abi.STAGE_PS && inp.sys_val == cont.SV_RENDER_TARGET_ARRAY_INDEX
        @b.add_capability!(ops.CAP_GEOMETRY)
        ity = @b.ty_i32!
        v_id = @b.add_global_var!(ops.SC_INPUT, ity)
        @b.decorate1!(v_id, ops.DEC_BUILT_IN, ops.BI_LAYER)
        @b.decorate!(v_id, ops.DEC_FLAT)
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: inp.first_comp, comp_count: 1_u32,
          sys_val: inp.sys_val, comp_type: cont.COMP_UINT32,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: ity, vec_ty: ity, shadow_var: shadow
        ))
      elsif @stage == abi.STAGE_PS && inp.sys_val == cont.SV_VIEWPORT_ARRAY_INDEX
        @b.add_capability!(ops.CAP_GEOMETRY)
        ity = @b.ty_i32!
        v_id = @b.add_global_var!(ops.SC_INPUT, ity)
        @b.decorate1!(v_id, ops.DEC_BUILT_IN, ops.BI_VIEWPORT_INDEX)
        @b.decorate!(v_id, ops.DEC_FLAT)
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: inp.first_comp, comp_count: 1_u32,
          sys_val: inp.sys_val, comp_type: cont.COMP_UINT32,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: ity, vec_ty: ity, shadow_var: shadow
        ))
      elsif @stage == abi.STAGE_GS && inp.sys_val == cont.SV_POSITION
        gs_in_verts: UInt32 = if d.gs_input_prim == 1_u32
          1_u32
        elsif d.gs_input_prim == 2_u32
          2_u32
        elsif d.gs_input_prim == 6_u32
          4_u32
        elsif d.gs_input_prim == 7_u32
          6_u32
        else
          3_u32
        end
        pv_st = @b.ty_struct!([v4f])
        @b.decorate!(pv_st, ops.DEC_BLOCK)
        @b.member_decorate1!(pv_st, 0_u32, ops.DEC_BUILT_IN, ops.BI_POSITION)
        arr_pv = @b.ty_array!(pv_st, gs_in_verts, 0_u32)
        v_id = @b.add_global_var!(ops.SC_INPUT, arr_pv)
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: 0_u32, comp_count: 4_u32,
          sys_val: inp.sys_val, comp_type: cont.COMP_FLOAT32,
          var_id: v_id, aux_var_id: 2_u32, elem_ty: @b.ty_f32!, vec_ty: v4f, shadow_var: shadow
        ))
      elsif @stage == abi.STAGE_GS
        gs_in_verts: UInt32 = if d.gs_input_prim == 1_u32
          1_u32
        elsif d.gs_input_prim == 2_u32
          2_u32
        elsif d.gs_input_prim == 6_u32
          4_u32
        elsif d.gs_input_prim == 7_u32
          6_u32
        else
          3_u32
        end
        ety = comp_type_to_spv_scalar!(inp.comp_type)
        vty = @b.ty_vec!(ety, cc)
        arr_v = @b.ty_array!(vty, gs_in_verts, 0_u32)
        v_id = @b.add_global_var!(ops.SC_INPUT, arr_v)
        @b.decorate1!(v_id, ops.DEC_LOCATION, inp.reg_idx)
        if inp.first_comp > 0_u32
          @b.decorate1!(v_id, ops.DEC_COMPONENT, inp.first_comp)
        end
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: inp.first_comp, comp_count: cc,
          sys_val: inp.sys_val, comp_type: inp.comp_type,
          var_id: v_id, aux_var_id: 1_u32, elem_ty: ety, vec_ty: vty, shadow_var: shadow
        ))
        @manifest.inputs.push!(abi.IoSignatureElem.new(
          semantic_name: inp.semantic_name.clone, semantic_index: inp.semantic_index,
          sys_val: inp.sys_val, comp_type: inp.comp_type, reg_idx: inp.reg_idx,
          mask: inp.mask, location: inp.reg_idx, component: inp.first_comp
        ))
      else
        ety = comp_type_to_spv_scalar!(inp.comp_type)
        vty = @b.ty_vec!(ety, cc)
        v_id = @b.add_global_var!(ops.SC_INPUT, vty)
        @b.decorate1!(v_id, ops.DEC_LOCATION, inp.reg_idx)
        if inp.first_comp > 0_u32
          @b.decorate1!(v_id, ops.DEC_COMPONENT, inp.first_comp)
        end
        if @stage == abi.STAGE_PS
          if inp.interp_mode == decls.INTERP_CONSTANT || inp.comp_type == cont.COMP_UINT32 || inp.comp_type == cont.COMP_SINT32
            @b.decorate!(v_id, ops.DEC_FLAT)
          elsif inp.interp_mode == decls.INTERP_LINEAR_NOPERSPECTIVE
            @b.decorate!(v_id, ops.DEC_NO_PERSPECTIVE)
          elsif inp.interp_mode == decls.INTERP_LINEAR_CENTROID
            @b.decorate!(v_id, ops.DEC_CENTROID)
          elsif inp.interp_mode == decls.INTERP_LINEAR_NOPERSPECTIVE_CENTROID
            @b.decorate!(v_id, ops.DEC_NO_PERSPECTIVE)
            @b.decorate!(v_id, ops.DEC_CENTROID)
          elsif inp.interp_mode == decls.INTERP_LINEAR_SAMPLE
            @b.add_capability!(ops.CAP_SAMPLE_RATE_SHADING)
            @b.decorate!(v_id, ops.DEC_SAMPLE)
          elsif inp.interp_mode == decls.INTERP_LINEAR_NOPERSPECTIVE_SAMPLE
            @b.add_capability!(ops.CAP_SAMPLE_RATE_SHADING)
            @b.decorate!(v_id, ops.DEC_NO_PERSPECTIVE)
            @b.decorate!(v_id, ops.DEC_SAMPLE)
          end
        end
        @in_bindings.push!(IoBinding.new(
          reg_idx: inp.reg_idx, first_comp: inp.first_comp, comp_count: cc,
          sys_val: inp.sys_val, comp_type: inp.comp_type,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: ety, vec_ty: vty, shadow_var: shadow
        ))
        @manifest.inputs.push!(abi.IoSignatureElem.new(
          semantic_name: inp.semantic_name.clone, semantic_index: inp.semantic_index,
          sys_val: inp.sys_val, comp_type: inp.comp_type, reg_idx: inp.reg_idx,
          mask: inp.mask, location: inp.reg_idx, component: inp.first_comp
        ))
      end
      i += 1
    end

    # 8. Outputs (o# and oDepth)
    i = 0
    while i < d.outputs.size
      outp = d.outputs[i]
      shadow = ensure_out_shadow!(outp.reg_idx)
      cc = if outp.comp_count == 0_u32 then 4_u32 else outp.comp_count end

      if (@stage == abi.STAGE_VS || @stage == abi.STAGE_GS || @stage == abi.STAGE_DS) && outp.sys_val == cont.SV_POSITION
        v_id = @b.add_global_var!(ops.SC_OUTPUT, v4f)
        @b.decorate1!(v_id, ops.DEC_BUILT_IN, ops.BI_POSITION)
        @out_bindings.push!(IoBinding.new(
          reg_idx: outp.reg_idx, first_comp: 0_u32, comp_count: 4_u32,
          sys_val: outp.sys_val, comp_type: cont.COMP_FLOAT32,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: @b.ty_f32!, vec_ty: v4f, shadow_var: shadow
        ))
      elsif (@stage == abi.STAGE_VS || @stage == abi.STAGE_GS || @stage == abi.STAGE_DS) && outp.sys_val == cont.SV_RENDER_TARGET_ARRAY_INDEX
        if @stage != abi.STAGE_GS
          @b.add_capability!(ops.CAP_SHADER_LAYER)
        end
        ity = @b.ty_i32!
        v_id = @b.add_global_var!(ops.SC_OUTPUT, ity)
        @b.decorate1!(v_id, ops.DEC_BUILT_IN, ops.BI_LAYER)
        @out_bindings.push!(IoBinding.new(
          reg_idx: outp.reg_idx, first_comp: outp.first_comp, comp_count: 1_u32,
          sys_val: outp.sys_val, comp_type: cont.COMP_UINT32,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: ity, vec_ty: ity, shadow_var: shadow
        ))
      elsif (@stage == abi.STAGE_VS || @stage == abi.STAGE_GS || @stage == abi.STAGE_DS) && outp.sys_val == cont.SV_VIEWPORT_ARRAY_INDEX
        if @stage != abi.STAGE_GS
          @b.add_capability!(ops.CAP_SHADER_VIEWPORT_INDEX)
        end
        ity = @b.ty_i32!
        v_id = @b.add_global_var!(ops.SC_OUTPUT, ity)
        @b.decorate1!(v_id, ops.DEC_BUILT_IN, ops.BI_VIEWPORT_INDEX)
        @out_bindings.push!(IoBinding.new(
          reg_idx: outp.reg_idx, first_comp: outp.first_comp, comp_count: 1_u32,
          sys_val: outp.sys_val, comp_type: cont.COMP_UINT32,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: ity, vec_ty: ity, shadow_var: shadow
        ))
      else
        is_dual = dual_src_o1 && @stage == abi.STAGE_PS && d.outputs.size == 2 && outp.sys_val == cont.SV_TARGET && outp.reg_idx <= 1_u32
        is_a8_rt0 = @ps_a8_rt0_swizzle && @stage == abi.STAGE_PS && outp.sys_val == cont.SV_TARGET && (outp.reg_idx == 0_u32 || is_dual)
        eff_cc = if is_a8_rt0 then 4_u32 else cc end
        eff_fc = if is_a8_rt0 then 0_u32 else outp.first_comp end
        ety = comp_type_to_spv_scalar!(outp.comp_type)
        vty = @b.ty_vec!(ety, eff_cc)
        v_id = @b.add_global_var!(ops.SC_OUTPUT, vty)
        loc = if is_dual
          0_u32
        elsif @stage == abi.STAGE_PS && outp.sys_val == cont.SV_TARGET
          outp.semantic_index
        else
          outp.reg_idx
        end
        @b.decorate1!(v_id, ops.DEC_LOCATION, loc)
        if is_dual
          @b.decorate1!(v_id, ops.DEC_INDEX, outp.reg_idx)
        end
        if eff_fc > 0_u32
          @b.decorate1!(v_id, ops.DEC_COMPONENT, eff_fc)
        end
        @out_bindings.push!(IoBinding.new(
          reg_idx: outp.reg_idx, first_comp: eff_fc, comp_count: eff_cc,
          sys_val: outp.sys_val, comp_type: outp.comp_type,
          var_id: v_id, aux_var_id: 0_u32, elem_ty: ety, vec_ty: vty, shadow_var: shadow
        ))
        @manifest.outputs.push!(abi.IoSignatureElem.new(
          semantic_name: outp.semantic_name.clone, semantic_index: outp.semantic_index,
          sys_val: outp.sys_val, comp_type: outp.comp_type, reg_idx: outp.reg_idx,
          mask: outp.mask, location: loc, component: outp.first_comp
        ))
      end
      i += 1
    end

    if d.uses_depth_out
      fty = @b.ty_f32!
      @depth_out_var = @b.add_global_var!(ops.SC_OUTPUT, fty)
      @b.decorate1!(@depth_out_var, ops.DEC_BUILT_IN, ops.BI_FRAG_DEPTH)
      @depth_shadow_var = @b.add_local_var!(fty, @b.const_f32_bits!(0_u32))
    end

    if d.uses_coverage_out
      uty = @b.ty_u32!
      arr1_u32 = @b.ty_array!(uty, 1_u32, 0_u32)
      @coverage_out_var = @b.add_global_var!(ops.SC_OUTPUT, arr1_u32)
      @b.decorate1!(@coverage_out_var, ops.DEC_BUILT_IN, ops.BI_SAMPLE_MASK)
      @coverage_shadow_var = @b.add_local_var!(uty, @b.const_u32!(0xFFFF_FFFF_u32))
    end

    @manifest.finalize_push_descriptor!
    Ok(Unit)
  end

  # Loads all SPIR-V Input interface variables into local vec4<f32> input shadows.
  pub def emit_prologue!
    f32_ty = @b.ty_f32!
    u32_ty = @b.ty_u32!
    i32_ty = @b.ty_i32!
    v4f = @b.ty_vec4_f32!

    i: Int64 = 0
    while i < @in_bindings.size
      ib = @in_bindings[i]
      cur = @b.emit_load!(v4f, ib.shadow_var)

      if @stage == abi.STAGE_VS && ib.sys_val == cont.SV_INSTANCE_ID
        # SV_InstanceID = InstanceIndex - BaseInstance
        inst_v = @b.emit_load!(i32_ty, ib.var_id)
        base_v = @b.emit_load!(i32_ty, ib.aux_var_id)
        rel_v = @b.emit_op2!(ops.OP_I_SUB, i32_ty, inst_v, base_v)
        as_f = @b.emit_bitcast!(f32_ty, rel_v)
        upd = @b.emit_composite_insert!(v4f, as_f, cur, ib.first_comp)
        @b.emit_store!(ib.shadow_var, upd)
      elsif @stage == abi.STAGE_PS && ib.sys_val == cont.SV_IS_FRONT_FACE
        ff_b = @b.emit_load!(@b.ty_bool!, ib.var_id)
        c_all = @b.const_u32!(0xFFFF_FFFF_u32)
        c_z = @b.const_u32!(0_u32)
        as_u = @b.emit_select!(u32_ty, ff_b, c_all, c_z)
        as_f = @b.emit_bitcast!(f32_ty, as_u)
        upd = @b.emit_composite_insert!(v4f, as_f, cur, ib.first_comp)
        @b.emit_store!(ib.shadow_var, upd)
      else
        loaded: UInt32 = if @stage == abi.STAGE_GS && ib.aux_var_id == 2_u32
          c0 = @b.const_u32!(0_u32)
          ptr_v = @b.ty_ptr!(ops.SC_INPUT, ib.vec_ty)
          elem_p = @b.emit_access_chain!(ptr_v, ib.var_id, [c0, c0])
          @b.emit_load!(ib.vec_ty, elem_p)
        elsif @stage == abi.STAGE_GS && ib.aux_var_id == 1_u32
          c0 = @b.const_u32!(0_u32)
          ptr_v = @b.ty_ptr!(ops.SC_INPUT, ib.vec_ty)
          elem_p = @b.emit_access_chain!(ptr_v, ib.var_id, [c0])
          @b.emit_load!(ib.vec_ty, elem_p)
        else
          @b.emit_load!(ib.vec_ty, ib.var_id)
        end
        if ib.comp_count == 4_u32 && ib.first_comp == 0_u32
          as_v4f = if ib.comp_type == cont.COMP_FLOAT32 then loaded else @b.emit_bitcast!(v4f, loaded) end
          @b.emit_store!(ib.shadow_var, as_v4f)
        else
          upd = cur
          k: UInt32 = 0_u32
          while k < ib.comp_count
            sc = if ib.comp_count == 1_u32 then loaded else @b.emit_composite_extract!(ib.elem_ty, loaded, k) end
            sc_f = if ib.comp_type == cont.COMP_FLOAT32 then sc else @b.emit_bitcast!(f32_ty, sc) end
            upd = @b.emit_composite_insert!(v4f, sc_f, upd, ib.first_comp + k)
            k += 1_u32
          end
          @b.emit_store!(ib.shadow_var, upd)
        end
      end
      i += 1
    end
  end

  # Flushes local vec4<f32> output shadows into SPIR-V Output interface variables before OpReturn.
  # Note: D3D11 negative-viewport Y-flip means NO VS Position.y negation here!
  pub def emit_epilogue!
    f32_ty = @b.ty_f32!
    v4f = @b.ty_vec4_f32!

    i: Int64 = 0
    while i < @out_bindings.size
      ob = @out_bindings[i]
      raw_val = @b.emit_load!(v4f, ob.shadow_var)
      # DXGI_FORMAT_A8_UNORM RTV emulation on VK_FORMAT_R8_UNORM: splat output alpha (.w) into .rgba
      # so Vulkan writes D3D11 .a coverage into the R8 attachment (works on 100% of NVIDIA/AMD/Intel GPUs!).
      val = if @ps_a8_rt0_swizzle && @stage == abi.STAGE_PS && ob.sys_val == cont.SV_TARGET && ob.reg_idx <= 1_u32 && ob.comp_type == cont.COMP_FLOAT32
        a_f = @b.emit_composite_extract!(f32_ty, raw_val, 3_u32)
        @b.emit_composite_construct!(v4f, [a_f, a_f, a_f, a_f])
      else
        raw_val
      end
      if ob.comp_count == 4_u32 && ob.first_comp == 0_u32
        out_v = if ob.comp_type == cont.COMP_FLOAT32 then val else @b.emit_bitcast!(ob.vec_ty, val) end
        @b.emit_store!(ob.var_id, out_v)
      elsif ob.comp_count == 1_u32
        sc_f = @b.emit_composite_extract!(f32_ty, val, ob.first_comp)
        sc = if ob.comp_type == cont.COMP_FLOAT32 then sc_f else @b.emit_bitcast!(ob.elem_ty, sc_f) end
        @b.emit_store!(ob.var_id, sc)
      else
        elems = Array[UInt32].with_capacity(ob.comp_count.to_u64)
        k: UInt32 = 0_u32
        while k < ob.comp_count
          sc_f = @b.emit_composite_extract!(f32_ty, val, ob.first_comp + k)
          sc = if ob.comp_type == cont.COMP_FLOAT32 then sc_f else @b.emit_bitcast!(ob.elem_ty, sc_f) end
          elems.push!(sc)
          k += 1_u32
        end
        packed = @b.emit_composite_construct!(ob.vec_ty, elems)
        @b.emit_store!(ob.var_id, packed)
      end
      i += 1
    end

    if @depth_out_var != 0_u32
      dv = @b.emit_load!(f32_ty, @depth_shadow_var)
      @b.emit_store!(@depth_out_var, dv)
    end

    if @coverage_out_var != 0_u32
      uty = @b.ty_u32!
      cv = @b.emit_load!(uty, @coverage_shadow_var)
      ptr_u32 = @b.ty_ptr!(ops.SC_OUTPUT, uty)
      cp = @b.emit_access_chain!(ptr_u32, @coverage_out_var, [@b.const_i32!(0_u32)])
      @b.emit_store!(cp, cv)
    end
  end

  # ==========================================================================
  # Operand Load (with Swizzle + Strict abs -> neg Modifier Order) & Store
  # ==========================================================================

  def find_cbuffer(slot: UInt32) -> Option[CBufferBinding]
    i: Int64 = 0
    while i < @cbuffers.size
      return Some(@cbuffers[i]) if @cbuffers[i].slot == slot
      i += 1
    end
    None
  end

  pub def find_sampler(slot: UInt32) -> Option[SamplerBinding]
    i: Int64 = 0
    while i < @samplers.size
      return Some(@samplers[i]) if @samplers[i].slot == slot
      i += 1
    end
    None
  end

  pub def find_resource(slot: UInt32) -> Option[ResourceBinding]
    i: Int64 = 0
    while i < @resources.size
      return Some(@resources[i]) if @resources[i].slot == slot
      i += 1
    end
    None
  end

  pub def find_x_temp(reg_idx: UInt32) -> Option[IndexableTempSlot]
    i: Int64 = 0
    while i < @x_temps.size
      return Some(@x_temps[i]) if @x_temps[i].reg_idx == reg_idx
      i += 1
    end
    None
  end

  pub def eval_rel_index!(rel: dec.DxbcRelIndex, imm_off: UInt32) -> UInt32
    i32_ty = @b.ty_i32!
    if !rel.has_rel
      return @b.const_i32!(imm_off)
    end
    v4f = @b.ty_vec4_f32!
    f32_ty = @b.ty_f32!
    reg_var = if rel.oper_type == dec.OPER_TEMP
      ensure_temp!(rel.reg_idx)
    else
      ensure_in_shadow!(rel.reg_idx)
    end
    vec = @b.emit_load!(v4f, reg_var)
    comp_f = @b.emit_composite_extract!(f32_ty, vec, rel.comp)
    comp_i = @b.emit_bitcast!(i32_ty, comp_f)
    if imm_off == 0_u32
      comp_i
    else
      @b.emit_op2!(ops.OP_I_ADD, i32_ty, comp_i, @b.const_i32!(imm_off))
    end
  end

  # Loads raw 4-component f32 vector for an operand (before swizzle/modifiers).
  pub def load_raw_vec4!(op: dec.DxbcOperand) -> Result[UInt32, LowerError]
    v4f = @b.ty_vec4_f32!
    if op.oper_type == dec.OPER_TEMP
      v = ensure_temp!(op.idx0)
      Ok(@b.emit_load!(v4f, v))
    elsif op.oper_type == dec.OPER_INPUT
      in_reg = if op.index_dim >= 2_u32 then op.idx1 else op.idx0 end
      v = ensure_in_shadow!(in_reg)
      Ok(@b.emit_load!(v4f, v))
    elsif op.oper_type == dec.OPER_OUTPUT
      v = ensure_out_shadow!(op.idx0)
      Ok(@b.emit_load!(v4f, v))
    elsif op.oper_type == dec.OPER_INDEXABLE_TEMP
      xt = match find_x_temp(op.idx0)
        when Some(s) then s
        when None    then return Err(LowerError::InvalidOperand(dec.OPER_INDEXABLE_TEMP))
      end
      eidx = eval_rel_index!(op.rel1, op.idx1)
      ptr_v4 = @b.ty_ptr!(ops.SC_FUNCTION, v4f)
      ptr = @b.emit_access_chain!(ptr_v4, xt.var_id, [eidx])
      Ok(@b.emit_load!(v4f, ptr))
    elsif op.oper_type == dec.OPER_IMMEDIATE32 || op.oper_type == dec.OPER_IMMEDIATE64
      if op.oper_type == dec.OPER_IMMEDIATE32 && op.imm_count == 1_u32
        c = @b.const_f32_bits!(op.imm32[0])
        Ok(@b.const_composite!(v4f, [c, c, c, c]))
      else
        c0 = @b.const_f32_bits!(op.imm32[0])
        c1 = @b.const_f32_bits!(op.imm32[1])
        c2 = @b.const_f32_bits!(op.imm32[2])
        c3 = @b.const_f32_bits!(op.imm32[3])
        Ok(@b.const_composite!(v4f, [c0, c1, c2, c3]))
      end
    elsif op.oper_type == dec.OPER_CONSTANT_BUFFER
      cb = match find_cbuffer(op.idx0)
        when Some(c) then c
        when None then return Err(LowerError::InvalidOperand(op.oper_type))
      end
      elem_idx = eval_rel_index!(op.rel1, op.idx1)
      ptr_v4 = @b.ty_ptr!(ops.SC_UNIFORM, v4f)
      ptr = @b.emit_access_chain!(ptr_v4, cb.var_id, [@b.const_i32!(0_u32), elem_idx])
      Ok(@b.emit_load!(v4f, ptr))
    elsif op.oper_type == dec.OPER_IMMEDIATE_CONSTANT_BUFFER
      if @icb_var == 0_u32
        return Err(LowerError::InvalidOperand(op.oper_type))
      end
      elem_idx = eval_rel_index!(op.rel0, op.idx0)
      ptr_v4 = @b.ty_ptr!(ops.SC_PRIVATE, v4f)
      ptr = @b.emit_access_chain!(ptr_v4, @icb_var, [elem_idx])
      Ok(@b.emit_load!(v4f, ptr))
    elsif op.oper_type == dec.OPER_INPUT_THREAD_ID ||
          op.oper_type == dec.OPER_INPUT_THREAD_GROUP_ID ||
          op.oper_type == dec.OPER_INPUT_THREAD_ID_IN_GROUP ||
          op.oper_type == dec.OPER_INPUT_THREAD_ID_IN_GROUP_FLATTENED ||
          op.oper_type == dec.OPER_INPUT_DOMAIN_POINT ||
          op.oper_type == dec.OPER_OUTPUT_CONTROL_POINT_ID ||
          op.oper_type == dec.OPER_INPUT_PRIMITIVEID
      var_id: UInt32 = if op.oper_type == dec.OPER_INPUT_THREAD_ID
        @bi_global_id
      elsif op.oper_type == dec.OPER_INPUT_THREAD_GROUP_ID
        @bi_group_id
      elsif op.oper_type == dec.OPER_INPUT_THREAD_ID_IN_GROUP
        @bi_local_id
      elsif op.oper_type == dec.OPER_INPUT_THREAD_ID_IN_GROUP_FLATTENED
        @bi_local_index
      elsif op.oper_type == dec.OPER_INPUT_DOMAIN_POINT
        @bi_tess_coord
      elsif op.oper_type == dec.OPER_OUTPUT_CONTROL_POINT_ID
        @bi_inv_id
      else
        @bi_prim_id
      end
      if var_id == 0_u32
        return Err(LowerError::InvalidOperand(op.oper_type))
      end
      u32_ty = @b.ty_u32!
      f32_ty = @b.ty_f32!
      v3u = @b.ty_vec!(u32_ty, 3_u32)
      v4u = @b.ty_vec4_u32!
      if op.oper_type == dec.OPER_INPUT_THREAD_ID_IN_GROUP_FLATTENED || op.oper_type == dec.OPER_OUTPUT_CONTROL_POINT_ID
        s = @b.emit_load!(u32_ty, var_id)
        v = @b.emit_composite_construct!(v4u, [s, s, s, s])
        Ok(@b.emit_bitcast!(v4f, v))
      elsif op.oper_type == dec.OPER_INPUT_PRIMITIVEID
        si = @b.emit_load!(@b.ty_i32!, var_id)
        su = @b.emit_bitcast!(u32_ty, si)
        v = @b.emit_composite_construct!(v4u, [su, su, su, su])
        Ok(@b.emit_bitcast!(v4f, v))
      elsif op.oper_type == dec.OPER_INPUT_DOMAIN_POINT
        v3 = @b.emit_load!(@b.ty_vec3_f32!, var_id)
        c0 = @b.emit_composite_extract!(f32_ty, v3, 0_u32)
        c1 = @b.emit_composite_extract!(f32_ty, v3, 1_u32)
        c2 = @b.emit_composite_extract!(f32_ty, v3, 2_u32)
        zf = @b.const_f32_bits!(0_u32)
        Ok(@b.emit_composite_construct!(v4f, [c0, c1, c2, zf]))
      else
        v3 = @b.emit_load!(v3u, var_id)
        c0 = @b.emit_composite_extract!(u32_ty, v3, 0_u32)
        c1 = @b.emit_composite_extract!(u32_ty, v3, 1_u32)
        c2 = @b.emit_composite_extract!(u32_ty, v3, 2_u32)
        zu = @b.const_u32!(0_u32)
        v4 = @b.emit_composite_construct!(v4u, [c0, c1, c2, zu])
        Ok(@b.emit_bitcast!(v4f, v4))
      end
    else
      Err(LowerError::InvalidOperand(op.oper_type))
    end
  end

  pub def load_src_f32!(op: dec.DxbcOperand) -> Result[UInt32, LowerError]
    v4f = @b.ty_vec4_f32!
    raw = try load_raw_vec4!(op)

    # Apply swizzle (skip shuffle if identity xyzw)
    swizzled = if op.oper_type == dec.OPER_IMMEDIATE32 || op.oper_type == dec.OPER_IMMEDIATE64 ||
                  (op.swizzle[0] == 0_u32 && op.swizzle[1] == 1_u32 && op.swizzle[2] == 2_u32 && op.swizzle[3] == 3_u32)
      raw
    else
      @b.emit_vector_shuffle!(v4f, raw, raw, [op.swizzle[0], op.swizzle[1], op.swizzle[2], op.swizzle[3]])
    end

    # Strict D3D11 modifier order: abs -> neg
    res = swizzled
    if op.modifier == dec.MOD_ABS || op.modifier == dec.MOD_ABS_NEG
      res = @b.emit_glsl1!(ops.GLSL_FABS, v4f, res)
    end
    if op.modifier == dec.MOD_NEG || op.modifier == dec.MOD_ABS_NEG
      res = @b.emit_op1!(ops.OP_F_NEGATE, v4f, res)
    end
    Ok(res)
  end

  # Stores a vec4<f32> into a destination operand with optional saturate (`NClamp(v, 0, 1)`) and write mask.
  pub def store_dst_f32!(dst: dec.DxbcOperand, val_in: UInt32, saturate: Bool) -> Result[Unit, LowerError]
    return Ok(Unit) if dst.oper_type == dec.OPER_NULL
    v4f = @b.ty_vec4_f32!
    f32_ty = @b.ty_f32!

    val = if saturate
      z = @b.const_f32_bits!(0_u32)
      o = @b.const_f32_bits!(0x3F80_0000_u32) # 1.0f
      z4 = @b.const_composite!(v4f, [z, z, z, z])
      o4 = @b.const_composite!(v4f, [o, o, o, o])
      @b.emit_glsl3!(ops.GLSL_NCLAMP, v4f, val_in, z4, o4)
    else
      val_in
    end

    if dst.oper_type == dec.OPER_OUTPUT_DEPTH ||
       dst.oper_type == dec.OPER_OUTPUT_DEPTH_GREATER_EQUAL ||
       dst.oper_type == dec.OPER_OUTPUT_DEPTH_LESS_EQUAL
      if @depth_shadow_var != 0_u32
        d0 = @b.emit_composite_extract!(f32_ty, val, 0_u32)
        @b.emit_store!(@depth_shadow_var, d0)
      end
      return Ok(Unit)
    end

    if dst.oper_type == dec.OPER_OUTPUT_COVERAGE_MASK
      if @coverage_shadow_var != 0_u32
        c0 = @b.emit_composite_extract!(f32_ty, val, 0_u32)
        u0 = @b.emit_bitcast!(@b.ty_u32!, c0)
        @b.emit_store!(@coverage_shadow_var, u0)
      end
      return Ok(Unit)
    end

    target_var = if dst.oper_type == dec.OPER_TEMP
      ensure_temp!(dst.idx0)
    elsif dst.oper_type == dec.OPER_OUTPUT
      ensure_out_shadow!(dst.idx0)
    elsif dst.oper_type == dec.OPER_INDEXABLE_TEMP
      xt = match find_x_temp(dst.idx0)
        when Some(s) then s
        when None    then return Err(LowerError::InvalidOperand(dec.OPER_INDEXABLE_TEMP))
      end
      eidx = eval_rel_index!(dst.rel1, dst.idx1)
      ptr_v4 = @b.ty_ptr!(ops.SC_FUNCTION, v4f)
      @b.emit_access_chain!(ptr_v4, xt.var_id, [eidx])
    else
      return Err(LowerError::InvalidOperand(dst.oper_type))
    end

    mask = dst.write_mask & 0x0F_u32
    if mask == 0x0F_u32
      @b.emit_store!(target_var, val)
    elsif mask != 0_u32
      old_v = @b.emit_load!(v4f, target_var)
      l0: UInt32 = if (mask & 1_u32) != 0_u32 then 4_u32 else 0_u32 end
      l1: UInt32 = if (mask & 2_u32) != 0_u32 then 5_u32 else 1_u32 end
      l2: UInt32 = if (mask & 4_u32) != 0_u32 then 6_u32 else 2_u32 end
      l3: UInt32 = if (mask & 8_u32) != 0_u32 then 7_u32 else 3_u32 end
      merged = @b.emit_vector_shuffle!(v4f, old_v, val, [l0, l1, l2, l3])
      @b.emit_store!(target_var, merged)
    end
    Ok(Unit)
  end

  # Evaluates scalar boolean condition testing raw bitcast_u32 != 0 (so -0.0 is NONZERO!).
  def eval_cond_bool!(op: dec.DxbcOperand, test_nonzero: Bool) -> Result[UInt32, LowerError]
    f32_ty = @b.ty_f32!
    u32_ty = @b.ty_u32!
    bty = @b.ty_bool!
    v = try load_src_f32!(op)
    c0 = @b.emit_composite_extract!(f32_ty, v, 0_u32)
    u0 = @b.emit_bitcast!(u32_ty, c0)
    z = @b.const_u32!(0_u32)
    cmp_op = if test_nonzero then ops.OP_I_NOT_EQUAL else ops.OP_I_EQUAL end
    Ok(@b.emit_op2!(cmp_op, bty, u0, z))
  end

  def find_innermost_loop -> Option[CfFrame]
    i: Int64 = @cf_stack.size.to_i64 - 1
    while i >= 0
      if @cf_stack[i].kind == CF_LOOP
        return Some(@cf_stack[i])
      end
      i -= 1
    end
    None
  end

  def find_innermost_break_target -> Option[UInt32]
    i: Int64 = @cf_stack.size.to_i64 - 1
    while i >= 0
      fr = @cf_stack[i]
      if fr.kind == CF_LOOP
        return Some(fr.lbl_c)
      elsif fr.kind == CF_SWITCH
        return Some(fr.lbl_b)
      end
      i -= 1
    end
    None
  end

  # ==========================================================================
  # Tier-0 Instruction Lowering
  # ==========================================================================

  def lower_dot!(inst: dec.DxbcInst, n: UInt32) -> Result[Unit, LowerError]
    _ = try need_ops(inst, 3)
    v4f = @b.ty_vec4_f32!
    f32_ty = @b.ty_f32!
    a = try load_src_f32!(inst.operands[1])
    b_val = try load_src_f32!(inst.operands[2])
    dot_s = if n == 4_u32
      @b.emit_op2!(ops.OP_DOT, f32_ty, a, b_val)
    elsif n == 3_u32
      v3f = @b.ty_vec3_f32!
      a3 = @b.emit_vector_shuffle!(v3f, a, a, [0_u32, 1_u32, 2_u32])
      b3 = @b.emit_vector_shuffle!(v3f, b_val, b_val, [0_u32, 1_u32, 2_u32])
      @b.emit_op2!(ops.OP_DOT, f32_ty, a3, b3)
    else
      v2f = @b.ty_vec2_f32!
      a2 = @b.emit_vector_shuffle!(v2f, a, a, [0_u32, 1_u32])
      b2 = @b.emit_vector_shuffle!(v2f, b_val, b_val, [0_u32, 1_u32])
      @b.emit_op2!(ops.OP_DOT, f32_ty, a2, b2)
    end
    if inst.precise_mask != 0_u32 then @b.decorate!(dot_s, ops.DEC_NO_CONTRACTION) end
    splat = @b.emit_composite_construct!(v4f, [dot_s, dot_s, dot_s, dot_s])
    store_dst_f32!(inst.operands[0], splat, inst.saturate)
  end

  def lower_float_cmp!(inst: dec.DxbcInst, spv_cmp: UInt32) -> Result[Unit, LowerError]
    _ = try need_ops(inst, 3)
    v4f = @b.ty_vec4_f32!
    v4u = @b.ty_vec4_u32!
    v4b = @b.ty_vec4_bool!
    a = try load_src_f32!(inst.operands[1])
    b_val = try load_src_f32!(inst.operands[2])
    cmp = @b.emit_op2!(spv_cmp, v4b, a, b_val)
    t_s = @b.const_u32!(0xFFFF_FFFF_u32)
    f_s = @b.const_u32!(0_u32)
    t4 = @b.const_composite!(v4u, [t_s, t_s, t_s, t_s])
    f4 = @b.const_composite!(v4u, [f_s, f_s, f_s, f_s])
    res_u = @b.emit_select!(v4u, cmp, t4, f4)
    res_f = @b.emit_bitcast!(v4f, res_u)
    store_dst_f32!(inst.operands[0], res_f, false)
  end

  def lower_sample!(inst: dec.DxbcInst, explicit_lod: Bool) -> Result[Unit, LowerError]
    _ = try need_ops(inst, if explicit_lod then 5 else 4 end)
    v4f = @b.ty_vec4_f32!
    f32_ty = @b.ty_f32!
    coord_v4 = try load_src_f32!(inst.operands[1])
    t_op = inst.operands[2]
    s_op = inst.operands[3]
    res_b = match find_resource(t_op.idx0)
      when Some(r) then r
      when None then return Err(LowerError::InvalidOperand(t_op.oper_type))
    end
    samp_b = match find_sampler(s_op.idx0)
      when Some(s) then s
      when None then return Err(LowerError::InvalidOperand(s_op.oper_type))
    end

    cc = res_coord_count(res_b.spv_dim, res_b.arrayed)
    coord = if cc == 1_u32
      @b.emit_composite_extract!(f32_ty, coord_v4, 0_u32)
    elsif cc == 2_u32
      @b.emit_vector_shuffle!(@b.ty_vec2_f32!, coord_v4, coord_v4, [0_u32, 1_u32])
    elsif cc == 3_u32
      @b.emit_vector_shuffle!(@b.ty_vec3_f32!, coord_v4, coord_v4, [0_u32, 1_u32, 2_u32])
    else
      coord_v4
    end

    img = @b.emit_load!(res_b.img_ty, res_b.var_id)
    samp = @b.emit_load!(@b.ty_sampler!, samp_b.var_id)
    si_ty = @b.ty_sampled_image!(res_b.img_ty)
    si = @b.emit_op2!(ops.OP_SAMPLED_IMAGE, si_ty, img, samp)
    res_vec_ty = @b.ty_vec!(res_b.sampled_ty, 4_u32)

    img_op: UInt32 = if explicit_lod then ops.IMG_OP_LOD else ops.IMG_OP_NONE end
    if inst.has_tex_offset
      img_op = img_op | ops.IMG_OP_CONST_OFFSET
    end

    args = Array[UInt32].with_capacity(6_u64)
    args.push!(si)
    args.push!(coord)
    if img_op != ops.IMG_OP_NONE
      args.push!(img_op)
      if explicit_lod
        lod_v4 = try load_src_f32!(inst.operands[4])
        lod_s = @b.emit_composite_extract!(f32_ty, lod_v4, 0_u32)
        args.push!(lod_s)
      end
      if inst.has_tex_offset
        off_c = build_tex_offset_const!(res_b.spv_dim, inst.tex_off_u, inst.tex_off_v, inst.tex_off_w)
        args.push!(off_c)
      end
    end

    spv_op = if explicit_lod then ops.OP_IMAGE_SAMPLE_EXPLICIT_LOD else ops.OP_IMAGE_SAMPLE_IMPLICIT_LOD end
    sampled = @b.emit_op_n!(spv_op, res_vec_ty, args)
    sampled_f = if res_b.ret_type == decls.RET_UINT || res_b.ret_type == decls.RET_SINT
      @b.emit_bitcast!(v4f, sampled)
    else
      sampled
    end
    # Apply resource operand swizzle if non-identity
    swiz = if t_op.swizzle[0] == 0_u32 && t_op.swizzle[1] == 1_u32 && t_op.swizzle[2] == 2_u32 && t_op.swizzle[3] == 3_u32
      sampled_f
    else
      @b.emit_vector_shuffle!(v4f, sampled_f, sampled_f, [t_op.swizzle[0], t_op.swizzle[1], t_op.swizzle[2], t_op.swizzle[3]])
    end
    store_dst_f32!(inst.operands[0], swiz, inst.saturate)
  end

  pub def build_tex_offset_const!(spv_dim: UInt32, u: Int32, v: Int32, w: Int32) -> UInt32
    i32_ty = @b.ty_i32!
    cu = @b.const_i32!(u.to_u32)
    if spv_dim == ops.DIM_1D
      cu
    elsif spv_dim == ops.DIM_2D
      cv = @b.const_i32!(v.to_u32)
      @b.const_composite!(@b.ty_vec!(i32_ty, 2_u32), [cu, cv])
    else
      cv = @b.const_i32!(v.to_u32)
      cw = @b.const_i32!(w.to_u32)
      @b.const_composite!(@b.ty_vec!(i32_ty, 3_u32), [cu, cv, cw])
    end
  end

  def lower_ld!(inst: dec.DxbcInst) -> Result[Unit, LowerError]
    _ = try need_ops(inst, 3)
    v4f = @b.ty_vec4_f32!
    v4i = @b.ty_vec4_i32!
    i32_ty = @b.ty_i32!
    coord_f = try load_src_f32!(inst.operands[1])
    coord_i4 = @b.emit_bitcast!(v4i, coord_f)
    t_op = inst.operands[2]
    res_b = match find_resource(t_op.idx0)
      when Some(r) then r
      when None then return Err(LowerError::InvalidOperand(t_op.oper_type))
    end

    cc = res_coord_count(res_b.spv_dim, res_b.arrayed)
    coord = if cc == 1_u32
      @b.emit_composite_extract!(i32_ty, coord_i4, 0_u32)
    elsif cc == 2_u32
      @b.emit_vector_shuffle!(@b.ty_vec!(i32_ty, 2_u32), coord_i4, coord_i4, [0_u32, 1_u32])
    else
      @b.emit_vector_shuffle!(@b.ty_vec!(i32_ty, 3_u32), coord_i4, coord_i4, [0_u32, 1_u32, 2_u32])
    end

    img = @b.emit_load!(res_b.img_ty, res_b.var_id)
    res_vec_ty = @b.ty_vec!(res_b.sampled_ty, 4_u32)
    args = Array[UInt32].with_capacity(5_u64)
    args.push!(img)
    args.push!(coord)
    if res_b.spv_dim != ops.DIM_BUFFER
      lod_comp: UInt32 = if cc <= 3_u32 then 3_u32 else 3_u32 end
      # In DXBC `ld`, mip level is in `.w` for 2D/2DArray/3D and `.y` for 1D, `.z` for 1DArray.
      mip_idx: UInt32 = if res_b.spv_dim == ops.DIM_1D && res_b.arrayed == 0_u32
        1_u32
      elsif res_b.spv_dim == ops.DIM_1D && res_b.arrayed == 1_u32
        2_u32
      else
        lod_comp
      end
      lod_i = @b.emit_composite_extract!(i32_ty, coord_i4, mip_idx)
      img_op: UInt32 = ops.IMG_OP_LOD | (if inst.has_tex_offset then ops.IMG_OP_CONST_OFFSET else 0_u32 end)
      args.push!(img_op)
      args.push!(lod_i)
      if inst.has_tex_offset
        args.push!(build_tex_offset_const!(res_b.spv_dim, inst.tex_off_u, inst.tex_off_v, inst.tex_off_w))
      end
    end

    fetched = @b.emit_op_n!(ops.OP_IMAGE_FETCH, res_vec_ty, args)
    fetched_f = if res_b.ret_type == decls.RET_UINT || res_b.ret_type == decls.RET_SINT
      @b.emit_bitcast!(v4f, fetched)
    else
      fetched
    end
    swiz = if t_op.swizzle[0] == 0_u32 && t_op.swizzle[1] == 1_u32 && t_op.swizzle[2] == 2_u32 && t_op.swizzle[3] == 3_u32
      fetched_f
    else
      @b.emit_vector_shuffle!(v4f, fetched_f, fetched_f, [t_op.swizzle[0], t_op.swizzle[1], t_op.swizzle[2], t_op.swizzle[3]])
    end
    store_dst_f32!(inst.operands[0], swiz, inst.saturate)
  end

  pub def lower_t0_inst!(inst: dec.DxbcInst) -> Result[Bool, LowerError]
    # Returns Ok(true) if handled by Tier 0, Ok(false) if not a Tier-0 opcode.
    op = inst.opcode
    v4f = @b.ty_vec4_f32!
    v4u = @b.ty_vec4_u32!
    v4b = @b.ty_vec4_bool!

    if op == dec.D3D_OP_NOP
      return Ok(true)
    elsif op == dec.D3D_OP_MOV
      _ = try need_ops(inst, 2)
      src = try load_src_f32!(inst.operands[1])
      _ = try store_dst_f32!(inst.operands[0], src, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_MOVC
      _ = try need_ops(inst, 4)
      # D3D11 semantics: bitcast_u32 != 0 (so -0.0 selects true branch!)
      cond_f = try load_src_f32!(inst.operands[1])
      cond_u = @b.emit_bitcast!(v4u, cond_f)
      z = @b.const_u32!(0_u32)
      z4 = @b.const_composite!(v4u, [z, z, z, z])
      cond_b = @b.emit_op2!(ops.OP_I_NOT_EQUAL, v4b, cond_u, z4)
      a = try load_src_f32!(inst.operands[2])
      b_val = try load_src_f32!(inst.operands[3])
      sel = @b.emit_select!(v4f, cond_b, a, b_val)
      _ = try store_dst_f32!(inst.operands[0], sel, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_SWAPC
      _ = try need_ops(inst, 5)
      cond_f = try load_src_f32!(inst.operands[2])
      cond_u = @b.emit_bitcast!(v4u, cond_f)
      z = @b.const_u32!(0_u32)
      z4 = @b.const_composite!(v4u, [z, z, z, z])
      cond_b = @b.emit_op2!(ops.OP_I_NOT_EQUAL, v4b, cond_u, z4)
      a = try load_src_f32!(inst.operands[3])
      b_val = try load_src_f32!(inst.operands[4])
      out0 = @b.emit_select!(v4f, cond_b, b_val, a)
      out1 = @b.emit_select!(v4f, cond_b, a, b_val)
      _ = try store_dst_f32!(inst.operands[0], out0, inst.saturate)
      _ = try store_dst_f32!(inst.operands[1], out1, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_ADD
      _ = try need_ops(inst, 3)
      a = try load_src_f32!(inst.operands[1])
      b_val = try load_src_f32!(inst.operands[2])
      r = @b.emit_op2!(ops.OP_F_ADD, v4f, a, b_val)
      if inst.precise_mask != 0_u32 then @b.decorate!(r, ops.DEC_NO_CONTRACTION) end
      _ = try store_dst_f32!(inst.operands[0], r, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_MUL
      _ = try need_ops(inst, 3)
      a = try load_src_f32!(inst.operands[1])
      b_val = try load_src_f32!(inst.operands[2])
      r = @b.emit_op2!(ops.OP_F_MUL, v4f, a, b_val)
      if inst.precise_mask != 0_u32 then @b.decorate!(r, ops.DEC_NO_CONTRACTION) end
      _ = try store_dst_f32!(inst.operands[0], r, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_MAD
      _ = try need_ops(inst, 4)
      a = try load_src_f32!(inst.operands[1])
      b_val = try load_src_f32!(inst.operands[2])
      c = try load_src_f32!(inst.operands[3])
      r = @b.emit_glsl3!(ops.GLSL_FMA, v4f, a, b_val, c)
      if inst.precise_mask != 0_u32 then @b.decorate!(r, ops.DEC_NO_CONTRACTION) end
      _ = try store_dst_f32!(inst.operands[0], r, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_DIV
      _ = try need_ops(inst, 3)
      a = try load_src_f32!(inst.operands[1])
      b_val = try load_src_f32!(inst.operands[2])
      r = @b.emit_op2!(ops.OP_F_DIV, v4f, a, b_val)
      if inst.precise_mask != 0_u32 then @b.decorate!(r, ops.DEC_NO_CONTRACTION) end
      _ = try store_dst_f32!(inst.operands[0], r, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_DP2
      _ = try lower_dot!(inst, 2_u32)
      return Ok(true)
    elsif op == dec.D3D_OP_DP3
      _ = try lower_dot!(inst, 3_u32)
      return Ok(true)
    elsif op == dec.D3D_OP_DP4
      _ = try lower_dot!(inst, 4_u32)
      return Ok(true)
    elsif op == dec.D3D_OP_RCP
      _ = try need_ops(inst, 2)
      a = try load_src_f32!(inst.operands[1])
      one = @b.const_f32_bits!(0x3F80_0000_u32)
      one4 = @b.const_composite!(v4f, [one, one, one, one])
      r = @b.emit_op2!(ops.OP_F_DIV, v4f, one4, a)
      if inst.precise_mask != 0_u32 then @b.decorate!(r, ops.DEC_NO_CONTRACTION) end
      _ = try store_dst_f32!(inst.operands[0], r, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_RSQ
      _ = try need_ops(inst, 2)
      a = try load_src_f32!(inst.operands[1])
      r = @b.emit_glsl1!(ops.GLSL_INV_SQRT, v4f, a)
      if inst.precise_mask != 0_u32 then @b.decorate!(r, ops.DEC_NO_CONTRACTION) end
      _ = try store_dst_f32!(inst.operands[0], r, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_SQRT
      _ = try need_ops(inst, 2)
      a = try load_src_f32!(inst.operands[1])
      r = @b.emit_glsl1!(ops.GLSL_SQRT, v4f, a)
      if inst.precise_mask != 0_u32 then @b.decorate!(r, ops.DEC_NO_CONTRACTION) end
      _ = try store_dst_f32!(inst.operands[0], r, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_MIN
      _ = try need_ops(inst, 3)
      # IEEE NaN-handling parity: NMin returns non-NaN operand
      a = try load_src_f32!(inst.operands[1])
      b_val = try load_src_f32!(inst.operands[2])
      r = @b.emit_glsl2!(ops.GLSL_NMIN, v4f, a, b_val)
      _ = try store_dst_f32!(inst.operands[0], r, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_MAX
      _ = try need_ops(inst, 3)
      # IEEE NaN-handling parity: NMax returns non-NaN operand
      a = try load_src_f32!(inst.operands[1])
      b_val = try load_src_f32!(inst.operands[2])
      r = @b.emit_glsl2!(ops.GLSL_NMAX, v4f, a, b_val)
      _ = try store_dst_f32!(inst.operands[0], r, inst.saturate)
      return Ok(true)
    elsif op == dec.D3D_OP_EQ
      _ = try lower_float_cmp!(inst, ops.OP_F_ORD_EQUAL)
      return Ok(true)
    elsif op == dec.D3D_OP_NE
      _ = try lower_float_cmp!(inst, ops.OP_F_UNORD_NOT_EQUAL)
      return Ok(true)
    elsif op == dec.D3D_OP_LT
      _ = try lower_float_cmp!(inst, ops.OP_F_ORD_LESS_THAN)
      return Ok(true)
    elsif op == dec.D3D_OP_GE
      _ = try lower_float_cmp!(inst, ops.OP_F_ORD_GREATER_THAN_EQUAL)
      return Ok(true)
    elsif op == dec.D3D_OP_SAMPLE
      _ = try lower_sample!(inst, false)
      return Ok(true)
    elsif op == dec.D3D_OP_SAMPLE_L
      _ = try lower_sample!(inst, true)
      return Ok(true)
    elsif op == dec.D3D_OP_LD
      _ = try lower_ld!(inst)
      return Ok(true)
    elsif op == dec.D3D_OP_DISCARD
      _ = try need_ops(inst, 1)
      return Ok(true) if @b.block_terminated?
      # RFC-0003 Parity: discard -> OpDemoteToHelperInvocation (keeps quad derivatives valid!)
      cond_b = try eval_cond_bool!(inst.operands[0], inst.test_nonzero)
      demote_lbl = @b.alloc_id!
      next_lbl = @b.alloc_id!
      @b.emit_selection_merge!(next_lbl)
      @b.emit_branch_cond!(cond_b, demote_lbl, next_lbl)
      @b.emit_label!(demote_lbl)
      @b.emit_demote!
      @b.emit_branch!(next_lbl)
      @b.emit_label!(next_lbl)
      return Ok(true)
    elsif op == dec.D3D_OP_IF
      _ = try need_ops(inst, 1)
      if @b.block_terminated?
        @cf_stack.push!(CfFrame.new(kind: CF_IF, lbl_a: 0_u32, lbl_b: 0_u32, lbl_c: 0_u32, has_else: false, dead: true))
        return Ok(true)
      end
      cond_b = try eval_cond_bool!(inst.operands[0], inst.test_nonzero)
      then_lbl = @b.alloc_id!
      else_lbl = @b.alloc_id!
      merge_lbl = @b.alloc_id!
      @b.emit_selection_merge!(merge_lbl)
      @b.emit_branch_cond!(cond_b, then_lbl, else_lbl)
      @b.emit_label!(then_lbl)
      @cf_stack.push!(CfFrame.new(kind: CF_IF, lbl_a: else_lbl, lbl_b: merge_lbl, lbl_c: 0_u32, has_else: false, dead: false))
      return Ok(true)
    elsif op == dec.D3D_OP_ELSE
      if @cf_stack.empty?
        return Err(LowerError::UnbalancedControlFlow)
      end
      top_idx = @cf_stack.size - 1
      fr = @cf_stack[top_idx]
      if fr.kind != CF_IF || fr.has_else
        return Err(LowerError::UnbalancedControlFlow)
      end
      @cf_stack[top_idx] = CfFrame.new(kind: CF_IF, lbl_a: fr.lbl_a, lbl_b: fr.lbl_b, lbl_c: 0_u32, has_else: true, dead: fr.dead)
      return Ok(true) if fr.dead
      @b.emit_branch!(fr.lbl_b)
      @b.emit_label!(fr.lbl_a)
      return Ok(true)
    elsif op == dec.D3D_OP_ENDIF
      if @cf_stack.empty?
        return Err(LowerError::UnbalancedControlFlow)
      end
      fr = @cf_stack[@cf_stack.size - 1]
      _ = @cf_stack.pop!
      if fr.kind != CF_IF
        return Err(LowerError::UnbalancedControlFlow)
      end
      return Ok(true) if fr.dead
      @b.emit_branch!(fr.lbl_b)
      if !fr.has_else
        @b.emit_label!(fr.lbl_a)
        @b.emit_branch!(fr.lbl_b)
      end
      @b.emit_label!(fr.lbl_b)
      return Ok(true)
    elsif op == dec.D3D_OP_LOOP
      if @b.block_terminated?
        @cf_stack.push!(CfFrame.new(kind: CF_LOOP, lbl_a: 0_u32, lbl_b: 0_u32, lbl_c: 0_u32, has_else: false, dead: true))
        return Ok(true)
      end
      hdr_lbl = @b.alloc_id!
      body_lbl = @b.alloc_id!
      cont_lbl = @b.alloc_id!
      merge_lbl = @b.alloc_id!
      @b.emit_branch!(hdr_lbl)
      @b.emit_label!(hdr_lbl)
      @b.emit_loop_merge!(merge_lbl, cont_lbl)
      @b.emit_branch!(body_lbl)
      @b.emit_label!(body_lbl)
      @cf_stack.push!(CfFrame.new(kind: CF_LOOP, lbl_a: hdr_lbl, lbl_b: cont_lbl, lbl_c: merge_lbl, has_else: false, dead: false))
      return Ok(true)
    elsif op == dec.D3D_OP_ENDLOOP
      if @cf_stack.empty?
        return Err(LowerError::UnbalancedControlFlow)
      end
      fr = @cf_stack[@cf_stack.size - 1]
      _ = @cf_stack.pop!
      if fr.kind != CF_LOOP
        return Err(LowerError::UnbalancedControlFlow)
      end
      return Ok(true) if fr.dead
      @b.emit_branch!(fr.lbl_b)
      @b.emit_label!(fr.lbl_b)
      @b.emit_branch!(fr.lbl_a)
      @b.emit_label!(fr.lbl_c)
      return Ok(true)
    elsif op == dec.D3D_OP_BREAK
      tgt = match find_innermost_break_target
        when Some(l) then l
        when None then return Err(LowerError::UnbalancedControlFlow)
      end
      return Ok(true) if @b.block_terminated? || tgt == 0_u32
      @b.emit_branch!(tgt)
      return Ok(true)
    elsif op == dec.D3D_OP_BREAKC
      _ = try need_ops(inst, 1)
      tgt = match find_innermost_break_target
        when Some(l) then l
        when None then return Err(LowerError::UnbalancedControlFlow)
      end
      return Ok(true) if @b.block_terminated? || tgt == 0_u32
      cond_b = try eval_cond_bool!(inst.operands[0], inst.test_nonzero)
      next_lbl = @b.alloc_id!
      @b.emit_selection_merge!(next_lbl)
      @b.emit_branch_cond!(cond_b, tgt, next_lbl)
      @b.emit_label!(next_lbl)
      return Ok(true)
    elsif op == dec.D3D_OP_CONTINUE
      lp = match find_innermost_loop
        when Some(l) then l
        when None then return Err(LowerError::UnbalancedControlFlow)
      end
      return Ok(true) if @b.block_terminated? || lp.dead
      @b.emit_branch!(lp.lbl_b)
      return Ok(true)
    elsif op == dec.D3D_OP_CONTINUEC
      _ = try need_ops(inst, 1)
      lp = match find_innermost_loop
        when Some(l) then l
        when None then return Err(LowerError::UnbalancedControlFlow)
      end
      return Ok(true) if @b.block_terminated? || lp.dead
      cond_b = try eval_cond_bool!(inst.operands[0], inst.test_nonzero)
      next_lbl = @b.alloc_id!
      @b.emit_selection_merge!(next_lbl)
      @b.emit_branch_cond!(cond_b, lp.lbl_b, next_lbl)
      @b.emit_label!(next_lbl)
      return Ok(true)
    elsif op == dec.D3D_OP_RET
      return Ok(true) if @b.block_terminated?
      emit_epilogue!
      @b.emit_return!
      return Ok(true)
    elsif op == dec.D3D_OP_RETC
      _ = try need_ops(inst, 1)
      return Ok(true) if @b.block_terminated?
      cond_b = try eval_cond_bool!(inst.operands[0], inst.test_nonzero)
      ret_lbl = @b.alloc_id!
      next_lbl = @b.alloc_id!
      @b.emit_selection_merge!(next_lbl)
      @b.emit_branch_cond!(cond_b, ret_lbl, next_lbl)
      @b.emit_label!(ret_lbl)
      emit_epilogue!
      @b.emit_return!
      @b.emit_label!(next_lbl)
      return Ok(true)
    else
      Ok(false)
    end
  end
end

def is_decl_op?(op: UInt32) -> Bool
  (op >= dec.D3D_OP_DCL_RESOURCE && op <= dec.D3D_OP_DCL_GLOBAL_FLAGS) ||
  (op >= dec.D3D_OP_DCL_STREAM && op <= dec.D3D_OP_DCL_RESOURCE_STRUCTURED) ||
  op == dec.D3D_OP_DCL_GS_INSTANCE_COUNT
end

pub def compile_dxbc_tier0(dxbc_bytes: Bytes, spirv_ver: UInt32 = ops.SPIRV_VERSION_1_5) -> Result[LoweredShader, LowerError]
  container = match cont.parse_dxbc_container(dxbc_bytes)
    when Ok(c)  then c
    when Err(e) then return Err(LowerError::ContainerError(e))
  end
  sh_idx = match container.shader_chunk_idx
    when Some(i) then i
    when None    then return Err(LowerError::ContainerError(cont.DxbcError::MissingShaderChunk))
  end
  prog = match dec.decode_dxbc_program(dxbc_bytes, container.chunks[sh_idx])
    when Ok(p)  then p
    when Err(e) then return Err(LowerError::ContainerError(e))
  end

  if prog.shader_type > 5_u32
    return Err(LowerError::UnsupportedStage(prog.shader_type))
  end
  em = match stage_to_exec_model(prog.shader_type)
    when Some(m) then m
    when None    then return Err(LowerError::UnsupportedStage(prog.shader_type))
  end

  abi_tag = if prog.shader_type == abi.STAGE_CS then abi.ABI_DXBC_CS else abi.ABI_DXBC_GFX end
  set_idx = abi.dxbc_descriptor_set(prog.shader_type)
  d = decls.collect_decls(container, prog)

  ctx = DxbcLowerCtx.new(
    stage: prog.shader_type,
    set_idx: set_idx,
    b: emit.SpirvBuilder.create(em, "main", spirv_ver),
    manifest: abi.ShaderBindingManifest.create(abi_tag, prog.shader_type),
    temps: Array[UInt32].new,
    x_temps: Array[IndexableTempSlot].new,
    in_shadows: Array[UInt32].new,
    out_shadows: Array[UInt32].new,
    in_bindings: Array[IoBinding].new,
    out_bindings: Array[IoBinding].new,
    depth_out_var: 0_u32,
    depth_shadow_var: 0_u32,
    coverage_out_var: 0_u32,
    coverage_shadow_var: 0_u32,
    cbuffers: Array[CBufferBinding].new,
    samplers: Array[SamplerBinding].new,
    resources: Array[ResourceBinding].new,
    icb_var: 0_u32,
    icb_len: 0_u32,
    ps_a8_rt0_swizzle: false,
    bi_global_id: 0_u32,
    bi_group_id: 0_u32,
    bi_local_id: 0_u32,
    bi_local_index: 0_u32,
    bi_tess_coord: 0_u32,
    bi_inv_id: 0_u32,
    bi_prim_id: 0_u32,
    cf_stack: Array[CfFrame].new
  )

  _ = try ctx.init_declarations!(d, prog)
  _ = ctx.b.begin_entry_fn!
  ctx.emit_prologue!

  i: Int64 = 0
  while i < prog.insts.size
    inst = prog.insts[i]
    if !is_decl_op?(inst.opcode)
      handled = try ctx.lower_t0_inst!(inst)
      if !handled
        return Err(LowerError::UnsupportedOpcode(inst.opcode))
      end
    end
    i += 1
  end

  if !ctx.cf_stack.empty?
    return Err(LowerError::UnbalancedControlFlow)
  end
  if !ctx.b.block_terminated?
    ctx.emit_epilogue!
    ctx.b.emit_return!
  end

  words = match ctx.b.finish_words!
    when Ok(w)  then w
    when Err(e) then return Err(LowerError::VerifyError(e))
  end
  bytes = emit.spirv_words_to_le_bytes(words)
  Ok(LoweredShader.new(spirv_words: take words, spirv_bytes: take bytes, manifest: take ctx.manifest))
end
