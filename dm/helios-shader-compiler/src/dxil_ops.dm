# Helios Shader Compiler — DXIL SM 6.0–6.6 Intrinsic, Wave/Quad & Structured CFG -> Logical SPIR-V Lowerer
# Owns:    Lowers DXIL IR + Root Signature (4-set Logical ABI, ZERO BDA!) + CFG Structurizer
#          to Vulkan 1.3 Logical SPIR-V 1.5/1.6 including:
#            - LoadInput / StoreOutput / CBufferLoadLegacy
#            - CreateHandle / CreateHandleFromHeap (SM 6.6 bindless Set 0/1, ZERO BDA!)
#            - Sample / SampleLevel / BufferLoad / BufferStore / AtomicBinOp / Barrier
#            - Discard -> OpDemoteToHelperInvocation (SPIR-V 1.6)
#            - SM 6.0-6.5 Wave* & Quad* -> GroupNonUniform* Vulkan Subgroups
#            - Stackifier State-Machine Dispatch Loop + SSA Phi Demotion for ANY arbitrary/irreducible CFG!
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs)

module HeliosShaderDxilOps

import spirv_ops as ops
import spirv_verify as verify
import spirv_emit as emit
import binding_abi as abi
import dxbc_container as cont
import llvm_bitstream as bc
import dxil_container as dcont
import dxil_root_sig as rsig
import dxil_ir as ir
import dxil_cfg_structurize as cfg

# Canonical DXIL `@dx.op.*` Opcode Numbers (DirectXShaderCompiler DxilConstants.h)
pub const DXOP_LOAD_INPUT: UInt32 = 4_u32
pub const DXOP_STORE_OUTPUT: UInt32 = 5_u32
pub const DXOP_FABS: UInt32 = 6_u32
pub const DXOP_SATURATE: UInt32 = 7_u32
pub const DXOP_COS: UInt32 = 12_u32
pub const DXOP_SIN: UInt32 = 13_u32
pub const DXOP_EXP2: UInt32 = 21_u32
pub const DXOP_LOG2: UInt32 = 23_u32
pub const DXOP_SQRT: UInt32 = 24_u32
pub const DXOP_RSQRT: UInt32 = 25_u32
pub const DXOP_FMAX: UInt32 = 35_u32
pub const DXOP_FMIN: UInt32 = 36_u32
pub const DXOP_FMAD: UInt32 = 46_u32
pub const DXOP_DOT2: UInt32 = 54_u32
pub const DXOP_DOT3: UInt32 = 55_u32
pub const DXOP_DOT4: UInt32 = 56_u32
pub const DXOP_CREATE_HANDLE: UInt32 = 57_u32
pub const DXOP_CBUFFER_LOAD_LEGACY: UInt32 = 59_u32
pub const DXOP_SAMPLE: UInt32 = 60_u32
pub const DXOP_SAMPLE_LEVEL: UInt32 = 62_u32
pub const DXOP_BUFFER_LOAD: UInt32 = 68_u32
pub const DXOP_BUFFER_STORE: UInt32 = 69_u32
pub const DXOP_ATOMIC_BINOP: UInt32 = 78_u32
pub const DXOP_BARRIER: UInt32 = 80_u32
pub const DXOP_DISCARD: UInt32 = 82_u32
pub const DXOP_DERIV_COARSE_X: UInt32 = 83_u32
pub const DXOP_DERIV_COARSE_Y: UInt32 = 84_u32
pub const DXOP_DERIV_FINE_X: UInt32 = 85_u32
pub const DXOP_DERIV_FINE_Y: UInt32 = 86_u32
pub const DXOP_THREAD_ID: UInt32 = 93_u32
pub const DXOP_GROUP_ID: UInt32 = 94_u32
pub const DXOP_THREAD_ID_IN_GROUP: UInt32 = 95_u32
pub const DXOP_FLATTENED_THREAD_ID_IN_GROUP: UInt32 = 96_u32

# SM 6.0–6.5 Wave & Quad Intrinsics
pub const DXOP_WAVE_IS_FIRST_LANE: UInt32 = 110_u32
pub const DXOP_WAVE_GET_LANE_INDEX: UInt32 = 111_u32
pub const DXOP_WAVE_GET_LANE_COUNT: UInt32 = 112_u32
pub const DXOP_WAVE_ANY_TRUE: UInt32 = 113_u32
pub const DXOP_WAVE_ALL_TRUE: UInt32 = 114_u32
pub const DXOP_WAVE_ACTIVE_ALL_EQUAL: UInt32 = 115_u32
pub const DXOP_WAVE_ACTIVE_BALLOT: UInt32 = 116_u32
pub const DXOP_WAVE_READ_LANE_AT: UInt32 = 117_u32
pub const DXOP_WAVE_READ_LANE_FIRST: UInt32 = 118_u32
pub const DXOP_WAVE_ACTIVE_OP: UInt32 = 119_u32       # subop: 0=Sum, 1=Product, 2=Min, 3=Max
pub const DXOP_WAVE_ACTIVE_BIT: UInt32 = 120_u32      # subop: 0=And, 1=Or, 2=Xor
pub const DXOP_WAVE_PREFIX_OP: UInt32 = 121_u32       # ExclusiveScan
pub const DXOP_QUAD_READ_LANE_AT: UInt32 = 122_u32
pub const DXOP_QUAD_OP: UInt32 = 123_u32              # subop: 0=ReadAcrossX, 1=ReadAcrossY, 2=ReadAcrossDiag
pub const DXOP_RAW_BUFFER_LOAD: UInt32 = 139_u32
pub const DXOP_RAW_BUFFER_STORE: UInt32 = 140_u32
pub const DXOP_CREATE_HANDLE_FROM_BINDING: UInt32 = 217_u32
pub const DXOP_CREATE_HANDLE_FROM_HEAP: UInt32 = 218_u32

pub enum DxilCompileError =
  | ContainerErr(dcont.DxilContainerError)
  | RootSigErr(rsig.RootSigError)
  | BitstreamErr(bc.BitstreamError)
  | IrErr(ir.DxilIrError)
  | VerifyErr(verify.SpirvCheckError)
  | UnsupportedStage(UInt32)

pub struct DxilCompiledShader
  spirv_words: Array[UInt32]
  spirv_bytes: Array[UInt8]
  manifest: abi.ShaderBindingManifest
  cfg_info: cfg.CfgAnalysis
end

struct DxilResVar
  res_class: UInt32
  range_id: UInt32
  var_id: UInt32
  is_bindless_heap: Bool
  is_texture: Bool
  img_ty: UInt32
  shape: UInt32
end

struct DxilHandleBinding
  handle_vid: UInt32
  res_class: UInt32
  var_id: UInt32
  is_texture: Bool
  img_ty: UInt32
  shape: UInt32
end

struct DxilCtx
  stage: UInt32
  b: emit.SpirvBuilder
  manifest: abi.ShaderBindingManifest
  root_sig: rsig.ParsedRootSignature
  val_vars: Array[UInt32]        # SSA value_id -> Function-local variable (dominates all blocks in Stackifier!)
  val_dtys: Array[UInt32]        # SSA value_id -> DTY_*
  const_map: Array[ir.DxilConstVal]
  in_vars: Array[UInt32]
  in_var_kinds: Array[UInt32]    # 0=vec4f, 1=u32 scalar, 2=bool scalar
  out_vars: Array[UInt32]
  out_var_kinds: Array[UInt32]   # 0=vec4f, 1=f32 scalar
  res_vars: Array[DxilResVar]
  handle_bindings: Array[DxilHandleBinding]
  bindless_ssbo_var: UInt32      # Set 0 Bindless CBV/SRV/UAV array (ZERO BDA!)
  bindless_sampler_var: UInt32   # Set 1 Bindless Sampler array (<= 2048)
  push_const_var: UInt32         # <= 128B Push Constants
  bi_global_id: UInt32
  bi_group_id: UInt32
  bi_local_id: UInt32
  bi_local_idx: UInt32
  bi_subgroup_size: UInt32
  bi_subgroup_lane: UInt32
end

impl DxilCtx
  def dty_to_spv!(dty: UInt32) -> UInt32
    if dty == ir.DTY_I1 then @b.ty_bool!
    elsif dty == ir.DTY_I32 || dty == ir.DTY_HANDLE then @b.ty_u32!
    elsif dty == ir.DTY_F64 then @b.ty_float!(64_u32)
    else @b.ty_f32!
    end
  end

  def find_const_bits(vid: UInt32) -> Option[UInt32]
    i: Int64 = 0
    while i < @const_map.size
      return Some(@const_map[i].u32_bits) if @const_map[i].val_id == vid
      i += 1
    end
    None
  end

  def load_val!(vid: UInt32, want_dty: UInt32) -> UInt32
    match find_const_bits(vid)
      when Some(bits)
        if want_dty == ir.DTY_I1
          return @b.const_bool!(bits != 0_u32)
        elsif want_dty == ir.DTY_I32 || want_dty == ir.DTY_HANDLE
          return @b.const_u32!(bits)
        else
          return @b.const_f32_bits!(bits)
        end
      when None then ()
    end

    if vid.to_i64 < @val_vars.size && @val_vars[vid.to_i64] != 0_u32
      src_dty = @val_dtys[vid.to_i64]
      v = @b.emit_load!(dty_to_spv!(src_dty), @val_vars[vid.to_i64])
      if src_dty == want_dty
        return v
      elsif src_dty == ir.DTY_F32 && (want_dty == ir.DTY_I32 || want_dty == ir.DTY_HANDLE)
        return @b.emit_bitcast!(@b.ty_u32!, v)
      elsif (src_dty == ir.DTY_I32 || src_dty == ir.DTY_HANDLE) && want_dty == ir.DTY_F32
        return @b.emit_bitcast!(@b.ty_f32!, v)
      elsif want_dty == ir.DTY_I1 && src_dty != ir.DTY_I1
        u = if src_dty == ir.DTY_F32 then @b.emit_bitcast!(@b.ty_u32!, v) else v end
        return @b.emit_op2!(ops.OP_I_NOT_EQUAL, @b.ty_bool!, u, @b.const_u32!(0_u32))
      end
      return v
    end

    if want_dty == ir.DTY_I1 then @b.const_bool!(false)
    elsif want_dty == ir.DTY_I32 || want_dty == ir.DTY_HANDLE then @b.const_u32!(0_u32)
    else @b.const_f32_bits!(0_u32)
    end
  end

  def prealloc_ssa_vars!(dmod: ir.DxilModule)
    bi: Int64 = 0
    while bi < dmod.blocks.size
      bb = dmod.blocks[bi]
      ii: Int64 = 0
      while ii < bb.insts.size
        inst = bb.insts[ii]
        if inst.val_id != 0_u32 && inst.val_id.to_i64 < @val_vars.size && @val_vars[inst.val_id.to_i64] == 0_u32
          dty = if inst.dty == ir.DTY_VOID then ir.DTY_F32 else inst.dty end
          ty = dty_to_spv!(dty)
          @val_vars[inst.val_id.to_i64] = @b.add_local_var!(ty, @b.const_null!(ty))
          @val_dtys[inst.val_id.to_i64] = dty
        end
        ii += 1
      end
      bi += 1
    end
  end

  def store_val!(vid: UInt32, dty: UInt32, spv_id: UInt32)
    return if vid.to_i64 >= @val_vars.size
    if @val_vars[vid.to_i64] == 0_u32
      ty = dty_to_spv!(dty)
      @val_vars[vid.to_i64] = @b.add_local_var!(ty, @b.const_null!(ty))
      @val_dtys[vid.to_i64] = dty
    end
    target_dty = @val_dtys[vid.to_i64]
    val = if target_dty == dty
      spv_id
    elsif target_dty == ir.DTY_F32 && (dty == ir.DTY_I32 || dty == ir.DTY_HANDLE)
      @b.emit_bitcast!(@b.ty_f32!, spv_id)
    elsif (target_dty == ir.DTY_I32 || target_dty == ir.DTY_HANDLE) && dty == ir.DTY_F32
      @b.emit_bitcast!(@b.ty_u32!, spv_id)
    else
      spv_id
    end
    @b.emit_store!(@val_vars[vid.to_i64], val)
  end

  def ensure_bindless_ssbo! -> UInt32
    if @bindless_ssbo_var == 0_u32
      @b.add_capability!(ops.CAP_RUNTIME_DESCRIPTOR_ARRAY)
      @b.add_capability!(ops.CAP_SHADER_NON_UNIFORM)
      @b.add_capability!(ops.CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING)
      u32_ty = @b.ty_u32!
      rta = @b.ty_runtime_array!(u32_ty, 4_u32)
      st = @b.ty_struct!([rta])
      @b.decorate!(st, ops.DEC_BLOCK)
      @b.member_decorate1!(st, 0_u32, ops.DEC_OFFSET, 0_u32)
      heap_ty = @b.ty_runtime_array!(st, 0_u32)
      @bindless_ssbo_var = @b.add_global_var!(ops.SC_STORAGE_BUFFER, heap_ty)
      @b.decorate1!(@bindless_ssbo_var, ops.DEC_DESCRIPTOR_SET, abi.DXIL_SET_BINDLESS_RES)
      @b.decorate1!(@bindless_ssbo_var, ops.DEC_BINDING, 0_u32)
      @manifest.add_binding!(abi.DXIL_SET_BINDLESS_RES, 0_u32, abi.RES_UAV, 0_u32, 0_u32, 0_u32)
    end
    @bindless_ssbo_var
  end

  def ensure_push_const! -> UInt32
    if @push_const_var == 0_u32
      arr_ty = @b.ty_array!(@b.ty_u32!, 32_u32, 4_u32) # 128 bytes max
      st = @b.ty_struct!([arr_ty])
      @b.decorate!(st, ops.DEC_BLOCK)
      @b.member_decorate1!(st, 0_u32, ops.DEC_OFFSET, 0_u32)
      @push_const_var = @b.add_global_var!(ops.SC_PUSH_CONSTANT, st)
      @manifest.push_constant_bytes = 128_u32
    end
    @push_const_var
  end

  def init_signatures_and_resources!(dmod: ir.DxilModule, isgn: Array[cont.DxbcSigElem], osgn: Array[cont.DxbcSigElem])
    if @stage == abi.STAGE_PS
      @b.add_exec_mode!(ops.EXEC_MODE_ORIGIN_UPPER_LEFT)
    elsif @stage == abi.STAGE_CS
      gx = if dmod.workgroup_x == 0_u32 then 1_u32 else dmod.workgroup_x end
      gy = if dmod.workgroup_y == 0_u32 then 1_u32 else dmod.workgroup_y end
      gz = if dmod.workgroup_z == 0_u32 then 1_u32 else dmod.workgroup_z end
      @b.add_exec_mode3!(ops.EXEC_MODE_LOCAL_SIZE, gx, gy, gz)
      @manifest.workgroup_x = gx; @manifest.workgroup_y = gy; @manifest.workgroup_z = gz
    end

    # Inputs
    v4f = @b.ty_vec4_f32!
    f32_ty = @b.ty_f32!
    u32_ty = @b.ty_u32!
    i: Int64 = 0
    while i < isgn.size
      sg = isgn[i]
      if @stage == abi.STAGE_VS && sg.sys_val == cont.SV_VERTEX_ID
        vid = @b.add_global_var!(ops.SC_INPUT, u32_ty)
        @b.decorate1!(vid, ops.DEC_BUILT_IN, ops.BI_VERTEX_INDEX)
        @in_vars.push!(vid)
        @in_var_kinds.push!(1_u32)
      elsif @stage == abi.STAGE_VS && sg.sys_val == cont.SV_INSTANCE_ID
        vid = @b.add_global_var!(ops.SC_INPUT, u32_ty)
        @b.decorate1!(vid, ops.DEC_BUILT_IN, ops.BI_INSTANCE_INDEX)
        @in_vars.push!(vid)
        @in_var_kinds.push!(1_u32)
      elsif @stage == abi.STAGE_PS && sg.sys_val == cont.SV_IS_FRONT_FACE
        vid = @b.add_global_var!(ops.SC_INPUT, @b.ty_bool!)
        @b.decorate1!(vid, ops.DEC_BUILT_IN, ops.BI_FRONT_FACING)
        @in_vars.push!(vid)
        @in_var_kinds.push!(2_u32)
      elsif @stage == abi.STAGE_PS && sg.sys_val == cont.SV_SAMPLE_INDEX
        @b.add_capability!(ops.CAP_SAMPLE_RATE_SHADING)
        vid = @b.add_global_var!(ops.SC_INPUT, u32_ty)
        @b.decorate1!(vid, ops.DEC_BUILT_IN, ops.BI_SAMPLE_ID)
        @b.decorate!(vid, ops.DEC_FLAT)
        @in_vars.push!(vid)
        @in_var_kinds.push!(1_u32)
      else
        vid = @b.add_global_var!(ops.SC_INPUT, v4f)
        if @stage == abi.STAGE_PS && sg.sys_val == cont.SV_POSITION
          @b.decorate1!(vid, ops.DEC_BUILT_IN, ops.BI_FRAG_COORD)
        else
          @b.decorate1!(vid, ops.DEC_LOCATION, sg.reg_idx)
        end
        @in_vars.push!(vid)
        @in_var_kinds.push!(0_u32)
      end
      @manifest.inputs.push!(abi.IoSignatureElem.new(
        semantic_name: sg.semantic_name.clone,
        semantic_index: sg.semantic_index,
        sys_val: sg.sys_val,
        comp_type: sg.comp_type,
        reg_idx: sg.reg_idx,
        mask: sg.mask,
        location: sg.reg_idx,
        component: 0_u32
      ))
      i += 1
    end

    # Outputs
    i = 0
    while i < osgn.size
      sg = osgn[i]
      if @stage == abi.STAGE_PS && sg.sys_val == cont.SV_DEPTH
        @b.add_exec_mode!(ops.EXEC_MODE_DEPTH_REPLACING)
        vid = @b.add_global_var!(ops.SC_OUTPUT, f32_ty)
        @b.decorate1!(vid, ops.DEC_BUILT_IN, ops.BI_FRAG_DEPTH)
        @out_vars.push!(vid)
        @out_var_kinds.push!(1_u32)
        @manifest.outputs.push!(abi.IoSignatureElem.new(
          semantic_name: sg.semantic_name.clone,
          semantic_index: sg.semantic_index,
          sys_val: sg.sys_val,
          comp_type: sg.comp_type,
          reg_idx: sg.reg_idx,
          mask: sg.mask,
          location: 0_u32,
          component: 0_u32
        ))
      else
        vid = @b.add_global_var!(ops.SC_OUTPUT, v4f)
        loc: UInt32 = if @stage == abi.STAGE_VS && sg.sys_val == cont.SV_POSITION
          @b.decorate1!(vid, ops.DEC_BUILT_IN, ops.BI_POSITION)
          0_u32
        else
          l = if @stage == abi.STAGE_PS && sg.sys_val == cont.SV_TARGET then sg.semantic_index else sg.reg_idx end
          @b.decorate1!(vid, ops.DEC_LOCATION, l)
          l
        end
        @out_vars.push!(vid)
        @out_var_kinds.push!(0_u32)
        @manifest.outputs.push!(abi.IoSignatureElem.new(
          semantic_name: sg.semantic_name.clone,
          semantic_index: sg.semantic_index,
          sys_val: sg.sys_val,
          comp_type: sg.comp_type,
          reg_idx: sg.reg_idx,
          mask: sg.mask,
          location: loc,
          component: 0_u32
        ))
      end
      i += 1
    end

    # Resources bound via 4-Set Logical DxilRootSig ABI (ZERO BDA!)
    rta_u32 = @b.ty_runtime_array!(u32_ty, 4_u32)
    i = 0
    while i < dmod.resources.size
      r = dmod.resources[i]
      (vk_set, vk_bind) = @root_sig.resolve_binding(r.res_class, r.reg_space, r.lower_bound)
      if r.res_class == rsig.RANGE_CBV
        arr_ty = @b.ty_array!(v4f, 64_u32, 16_u32)
        st = @b.ty_struct!([arr_ty])
        @b.decorate!(st, ops.DEC_BLOCK)
        @b.member_decorate1!(st, 0_u32, ops.DEC_OFFSET, 0_u32)
        vid = @b.add_global_var!(ops.SC_UNIFORM, st)
        @b.decorate1!(vid, ops.DEC_DESCRIPTOR_SET, vk_set)
        @b.decorate1!(vid, ops.DEC_BINDING, vk_bind)
        @manifest.add_binding!(vk_set, vk_bind, abi.RES_CBV, r.lower_bound, 0_u32)
        @res_vars.push!(DxilResVar.new(res_class: r.res_class, range_id: r.range_id, var_id: vid, is_bindless_heap: false, is_texture: false, img_ty: 0_u32, shape: r.shape))
      elsif r.res_class == rsig.RANGE_SRV && r.shape >= 1_u32 && r.shape <= 4_u32
        dim = if r.shape == 1_u32 then ops.DIM_1D elsif r.shape == 3_u32 then ops.DIM_3D elsif r.shape == 4_u32 then ops.DIM_CUBE else ops.DIM_2D end
        img_ty = @b.ty_image!(f32_ty, dim, 0_u32, 0_u32, 0_u32, 1_u32, ops.IMG_FMT_UNKNOWN)
        vid = @b.add_global_var!(ops.SC_UNIFORM_CONSTANT, img_ty)
        @b.decorate1!(vid, ops.DEC_DESCRIPTOR_SET, vk_set)
        @b.decorate1!(vid, ops.DEC_BINDING, vk_bind)
        @manifest.add_binding!(vk_set, vk_bind, abi.RES_SRV, r.lower_bound, r.shape)
        @res_vars.push!(DxilResVar.new(res_class: r.res_class, range_id: r.range_id, var_id: vid, is_bindless_heap: false, is_texture: true, img_ty: img_ty, shape: r.shape))
      elsif r.res_class == rsig.RANGE_UAV || r.res_class == rsig.RANGE_SRV
        st = @b.ty_struct!([rta_u32])
        @b.decorate!(st, ops.DEC_BLOCK)
        @b.member_decorate1!(st, 0_u32, ops.DEC_OFFSET, 0_u32)
        if r.res_class == rsig.RANGE_SRV
          @b.member_decorate!(st, 0_u32, ops.DEC_NON_WRITABLE)
        end
        vid = @b.add_global_var!(ops.SC_STORAGE_BUFFER, st)
        @b.decorate1!(vid, ops.DEC_DESCRIPTOR_SET, vk_set)
        @b.decorate1!(vid, ops.DEC_BINDING, vk_bind)
        rk = if r.res_class == rsig.RANGE_SRV then abi.RES_SRV else abi.RES_UAV end
        @manifest.add_binding!(vk_set, vk_bind, rk, r.lower_bound, r.shape)
        @res_vars.push!(DxilResVar.new(res_class: r.res_class, range_id: r.range_id, var_id: vid, is_bindless_heap: false, is_texture: false, img_ty: 0_u32, shape: r.shape))
      elsif r.res_class == rsig.RANGE_SAMPLER
        vid = @b.add_global_var!(ops.SC_UNIFORM_CONSTANT, @b.ty_sampler!)
        @b.decorate1!(vid, ops.DEC_DESCRIPTOR_SET, vk_set)
        @b.decorate1!(vid, ops.DEC_BINDING, vk_bind)
        @manifest.add_binding!(vk_set, vk_bind, abi.RES_SAMPLER, r.lower_bound, 0_u32)
        @res_vars.push!(DxilResVar.new(res_class: r.res_class, range_id: r.range_id, var_id: vid, is_bindless_heap: false, is_texture: false, img_ty: 0_u32, shape: 0_u32))
      end
      i += 1
    end
  end

  def find_res_entry(res_class: UInt32, range_id: UInt32) -> Option[DxilResVar]
    i: Int64 = 0
    while i < @res_vars.size
      if @res_vars[i].res_class == res_class && @res_vars[i].range_id == range_id
        return Some(@res_vars[i])
      end
      i += 1
    end
    None
  end

  def find_handle_binding(handle_vid: UInt32) -> Option[DxilHandleBinding]
    i: Int64 = @handle_bindings.size - 1
    while i >= 0
      if @handle_bindings[i].handle_vid == handle_vid
        return Some(@handle_bindings[i])
      end
      i -= 1
    end
    None
  end

  def emit_buf_elem_ptr!(handle_vid: UInt32, word_idx: UInt32) -> UInt32
    u32_ty = @b.ty_u32!
    ptr_u = @b.ty_ptr!(ops.SC_STORAGE_BUFFER, u32_ty)
    match find_handle_binding(handle_vid)
      when Some(hb)
        if !hb.is_texture && hb.var_id != 0_u32
          return @b.emit_access_chain!(ptr_u, hb.var_id, [@b.const_u32!(0_u32), word_idx])
        end
      when None then ()
    end
    h_idx = load_val!(handle_vid, ir.DTY_HANDLE)
    heap = ensure_bindless_ssbo!
    p = @b.emit_access_chain!(ptr_u, heap, [h_idx, @b.const_u32!(0_u32), word_idx])
    @b.decorate!(p, ops.DEC_NON_UNIFORM)
    p
  end

  def lower_dxop!(inst: ir.DxilInst)
    op = inst.sub_op
    f32_ty = @b.ty_f32!
    u32_ty = @b.ty_u32!
    v4f = @b.ty_vec4_f32!
    v3u = @b.ty_vec!(u32_ty, 3_u32)
    bty = @b.ty_bool!

    if op == DXOP_LOAD_INPUT && inst.args.size >= 4
      in_idx = match find_const_bits(inst.args[1])
        when Some(v) then v.to_i64
        when None    then 0
      end
      col = match find_const_bits(inst.args[3])
        when Some(v) then v & 3_u32
        when None    then 0_u32
      end
      if in_idx >= 0 && in_idx < @in_vars.size
        ikind = @in_var_kinds[in_idx]
        if ikind == 1_u32
          sv = @b.emit_load!(u32_ty, @in_vars[in_idx])
          store_val!(inst.val_id, ir.DTY_I32, sv)
        elsif ikind == 2_u32
          bv = @b.emit_load!(bty, @in_vars[in_idx])
          store_val!(inst.val_id, ir.DTY_I1, bv)
        else
          vec = @b.emit_load!(v4f, @in_vars[in_idx])
          sc = @b.emit_composite_extract!(f32_ty, vec, col)
          store_val!(inst.val_id, ir.DTY_F32, sc)
        end
      end
    elsif op == DXOP_STORE_OUTPUT && inst.args.size >= 5
      out_idx = match find_const_bits(inst.args[1])
        when Some(v) then v.to_i64
        when None    then 0
      end
      col = match find_const_bits(inst.args[3])
        when Some(v) then v & 3_u32
        when None    then 0_u32
      end
      if out_idx >= 0 && out_idx < @out_vars.size
        val = load_val!(inst.args[4], ir.DTY_F32)
        if @out_var_kinds[out_idx] == 1_u32
          @b.emit_store!(@out_vars[out_idx], val)
        else
          ptr_f = @b.ty_ptr!(ops.SC_OUTPUT, f32_ty)
          p = @b.emit_access_chain!(ptr_f, @out_vars[out_idx], [@b.const_u32!(col)])
          @b.emit_store!(p, val)
        end
      end
    elsif op == DXOP_DISCARD && inst.args.size >= 2
      cond = load_val!(inst.args[1], ir.DTY_I1)
      d_lbl = @b.alloc_id!
      n_lbl = @b.alloc_id!
      @b.emit_selection_merge!(n_lbl)
      @b.emit_branch_cond!(cond, d_lbl, n_lbl)
      @b.emit_label!(d_lbl)
      @b.emit_demote!
      @b.emit_branch!(n_lbl)
      @b.emit_label!(n_lbl)
    elsif op == DXOP_CREATE_HANDLE_FROM_HEAP && inst.args.size >= 3
      # SM 6.6 Bindless Resource Heap (Set 0 / Set 1 — ZERO BDA!)
      idx_v = load_val!(inst.args[1], ir.DTY_I32)
      _ = ensure_bindless_ssbo!
      store_val!(inst.val_id, ir.DTY_HANDLE, idx_v)
    elsif (op == DXOP_CREATE_HANDLE || op == DXOP_CREATE_HANDLE_FROM_BINDING) && inst.args.size >= 3
      rclass = match find_const_bits(inst.args[1])
        when Some(c) then c
        when None    then 0_u32
      end
      rid_c = match find_const_bits(inst.args[2])
        when Some(r) then r
        when None    then 0_u32
      end
      match find_res_entry(rclass, rid_c)
        when Some(re)
          @handle_bindings.push!(DxilHandleBinding.new(
            handle_vid: inst.val_id,
            res_class: re.res_class,
            var_id: re.var_id,
            is_texture: re.is_texture,
            img_ty: re.img_ty,
            shape: re.shape
          ))
        when None then ()
      end
      rid = load_val!(inst.args[2], ir.DTY_I32)
      store_val!(inst.val_id, ir.DTY_HANDLE, rid)
    elsif op == DXOP_CBUFFER_LOAD_LEGACY && inst.args.size >= 3
      # Load from bound CBV (Set 2 push_descriptor / Set 0) or Push Constants (<= 128B)
      idx_v = load_val!(inst.args[2], ir.DTY_I32)
      bound_cbv: UInt32 = match find_handle_binding(inst.args[1])
        when Some(hb)
          if hb.res_class == rsig.RANGE_CBV && hb.var_id != 0_u32 then hb.var_id else 0_u32 end
        when None then 0_u32
      end
      if bound_cbv != 0_u32
        ptr_f = @b.ty_ptr!(ops.SC_UNIFORM, f32_ty)
        p = @b.emit_access_chain!(ptr_f, bound_cbv, [@b.const_u32!(0_u32), idx_v, @b.const_u32!(0_u32)])
        v = @b.emit_load!(f32_ty, p)
        store_val!(inst.val_id, ir.DTY_F32, v)
      else
        pc = ensure_push_const!
        ptr_u = @b.ty_ptr!(ops.SC_PUSH_CONSTANT, u32_ty)
        p = @b.emit_access_chain!(ptr_u, pc, [@b.const_u32!(0_u32), idx_v])
        v = @b.emit_load!(u32_ty, p)
        store_val!(inst.val_id, ir.DTY_F32, @b.emit_bitcast!(f32_ty, v))
      end
    elsif op == DXOP_SAMPLE && inst.args.size >= 5
      # DXIL @dx.op.sample(60, srv_h, smp_h, coord_x, coord_y, ...)
      match find_handle_binding(inst.args[1])
        when Some(srv_b)
          match find_handle_binding(inst.args[2])
            when Some(smp_b)
              if srv_b.is_texture && srv_b.var_id != 0_u32 && smp_b.var_id != 0_u32
                img_v = @b.emit_load!(srv_b.img_ty, srv_b.var_id)
                smp_v = @b.emit_load!(@b.ty_sampler!, smp_b.var_id)
                si_ty = @b.ty_sampled_image!(srv_b.img_ty)
                si_v = @b.emit_op2!(ops.OP_SAMPLED_IMAGE, si_ty, img_v, smp_v)
                u_c = load_val!(inst.args[3], ir.DTY_F32)
                v_c = load_val!(inst.args[4], ir.DTY_F32)
                uv = @b.emit_composite_construct!(@b.ty_vec2_f32!, [u_c, v_c])
                rgba = @b.emit_op2!(ops.OP_IMAGE_SAMPLE_IMPLICIT_LOD, v4f, si_v, uv)
                r0 = @b.emit_composite_extract!(f32_ty, rgba, 0_u32)
                store_val!(inst.val_id, ir.DTY_F32, r0)
              end
            when None then ()
          end
        when None then ()
      end
    elsif op == DXOP_SAMPLE_LEVEL && inst.args.size >= 6
      # DXIL @dx.op.sampleLevel(62, srv_h, smp_h, coord_x, coord_y, lod_or_z, ...)
      match find_handle_binding(inst.args[1])
        when Some(srv_b)
          match find_handle_binding(inst.args[2])
            when Some(smp_b)
              if srv_b.is_texture && srv_b.var_id != 0_u32 && smp_b.var_id != 0_u32
                img_v = @b.emit_load!(srv_b.img_ty, srv_b.var_id)
                smp_v = @b.emit_load!(@b.ty_sampler!, smp_b.var_id)
                si_ty = @b.ty_sampled_image!(srv_b.img_ty)
                si_v = @b.emit_op2!(ops.OP_SAMPLED_IMAGE, si_ty, img_v, smp_v)
                u_c = load_val!(inst.args[3], ir.DTY_F32)
                v_c = load_val!(inst.args[4], ir.DTY_F32)
                lod_arg = if inst.args.size >= 11 then inst.args[10] else inst.args[5] end
                lod_v = load_val!(lod_arg, ir.DTY_F32)
                uv = @b.emit_composite_construct!(@b.ty_vec2_f32!, [u_c, v_c])
                rgba = @b.emit_op_n!(ops.OP_IMAGE_SAMPLE_EXPLICIT_LOD, v4f, [si_v, uv, ops.IMG_OP_LOD, lod_v])
                r0 = @b.emit_composite_extract!(f32_ty, rgba, 0_u32)
                store_val!(inst.val_id, ir.DTY_F32, r0)
              end
            when None then ()
          end
        when None then ()
      end
    elsif op == DXOP_BUFFER_LOAD && inst.args.size >= 3
      # DXIL @dx.op.bufferLoad(68, handle, index [, elemOffset])
      idx_w = load_val!(inst.args[2], ir.DTY_I32)
      dw = if inst.args.size >= 4
        eo = load_val!(inst.args[3], ir.DTY_I32)
        eo_w = @b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, eo, @b.const_u32!(2_u32))
        @b.emit_op2!(ops.OP_I_ADD, u32_ty, idx_w, eo_w)
      else
        idx_w
      end
      p = emit_buf_elem_ptr!(inst.args[1], dw)
      v = @b.emit_load!(u32_ty, p)
      if inst.dty == ir.DTY_I32
        store_val!(inst.val_id, ir.DTY_I32, v)
      else
        store_val!(inst.val_id, ir.DTY_F32, @b.emit_bitcast!(f32_ty, v))
      end
    elsif op == DXOP_BUFFER_STORE && inst.args.size >= 5
      # DXIL @dx.op.bufferStore(69, handle, coord0, coord1, val0, ...)
      idx_w = load_val!(inst.args[2], ir.DTY_I32)
      eo = load_val!(inst.args[3], ir.DTY_I32)
      eo_w = @b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, eo, @b.const_u32!(2_u32))
      dw = @b.emit_op2!(ops.OP_I_ADD, u32_ty, idx_w, eo_w)
      val_u = load_val!(inst.args[4], ir.DTY_I32)
      p = emit_buf_elem_ptr!(inst.args[1], dw)
      @b.emit_store!(p, val_u)
    elsif op == DXOP_RAW_BUFFER_LOAD && inst.args.size >= 3
      byte_off = load_val!(inst.args[2], ir.DTY_I32)
      dw = @b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, byte_off, @b.const_u32!(2_u32))
      p = emit_buf_elem_ptr!(inst.args[1], dw)
      v = @b.emit_load!(u32_ty, p)
      if inst.dty == ir.DTY_I32
        store_val!(inst.val_id, ir.DTY_I32, v)
      else
        store_val!(inst.val_id, ir.DTY_F32, @b.emit_bitcast!(f32_ty, v))
      end
    elsif op == DXOP_RAW_BUFFER_STORE && inst.args.size >= 5
      byte_off = load_val!(inst.args[2], ir.DTY_I32)
      val_u = load_val!(inst.args[4], ir.DTY_I32)
      dw = @b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, byte_off, @b.const_u32!(2_u32))
      p = emit_buf_elem_ptr!(inst.args[1], dw)
      @b.emit_store!(p, val_u)
    elsif op == DXOP_ATOMIC_BINOP && inst.args.size >= 7
      # DXIL @dx.op.atomicBinOp(78, handle, atomicOp, coord0, coord1, coord2, newValue)
      aop = match find_const_bits(inst.args[2])
        when Some(a) then a
        when None    then 0_u32
      end
      coord0 = load_val!(inst.args[3], ir.DTY_I32)
      dw = @b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, coord0, @b.const_u32!(2_u32))
      new_v = load_val!(inst.args[6], ir.DTY_I32)
      p = emit_buf_elem_ptr!(inst.args[1], dw)
      spv_aop = if aop == 1_u32 then ops.OP_ATOMIC_AND
      elsif aop == 2_u32 then ops.OP_ATOMIC_OR
      elsif aop == 3_u32 then ops.OP_ATOMIC_XOR
      elsif aop == 4_u32 then ops.OP_ATOMIC_S_MIN
      elsif aop == 5_u32 then ops.OP_ATOMIC_S_MAX
      elsif aop == 6_u32 then ops.OP_ATOMIC_U_MIN
      elsif aop == 7_u32 then ops.OP_ATOMIC_U_MAX
      elsif aop == 8_u32 then ops.OP_ATOMIC_EXCHANGE
      else ops.OP_ATOMIC_I_ADD
      end
      old_v = @b.emit_op4!(spv_aop, u32_ty, p, @b.const_u32!(ops.SCOPE_DEVICE), @b.const_u32!(ops.SEM_NONE), new_v)
      store_val!(inst.val_id, ir.DTY_I32, old_v)
    elsif op == DXOP_DOT2 && inst.args.size >= 5
      v2f = @b.ty_vec2_f32!
      a = @b.emit_composite_construct!(v2f, [load_val!(inst.args[1], ir.DTY_F32), load_val!(inst.args[2], ir.DTY_F32)])
      bv = @b.emit_composite_construct!(v2f, [load_val!(inst.args[3], ir.DTY_F32), load_val!(inst.args[4], ir.DTY_F32)])
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_op2!(ops.OP_DOT, f32_ty, a, bv))
    elsif op == DXOP_DOT3 && inst.args.size >= 7
      v3f = @b.ty_vec3_f32!
      a = @b.emit_composite_construct!(v3f, [load_val!(inst.args[1], ir.DTY_F32), load_val!(inst.args[2], ir.DTY_F32), load_val!(inst.args[3], ir.DTY_F32)])
      bv = @b.emit_composite_construct!(v3f, [load_val!(inst.args[4], ir.DTY_F32), load_val!(inst.args[5], ir.DTY_F32), load_val!(inst.args[6], ir.DTY_F32)])
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_op2!(ops.OP_DOT, f32_ty, a, bv))
    elsif op == DXOP_DOT4 && inst.args.size >= 9
      a = @b.emit_composite_construct!(v4f, [load_val!(inst.args[1], ir.DTY_F32), load_val!(inst.args[2], ir.DTY_F32), load_val!(inst.args[3], ir.DTY_F32), load_val!(inst.args[4], ir.DTY_F32)])
      bv = @b.emit_composite_construct!(v4f, [load_val!(inst.args[5], ir.DTY_F32), load_val!(inst.args[6], ir.DTY_F32), load_val!(inst.args[7], ir.DTY_F32), load_val!(inst.args[8], ir.DTY_F32)])
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_op2!(ops.OP_DOT, f32_ty, a, bv))
    elsif op == DXOP_BARRIER
      @b.emit_void_op!(ops.OP_CONTROL_BARRIER, [
        @b.const_u32!(ops.SCOPE_WORKGROUP),
        @b.const_u32!(ops.SCOPE_WORKGROUP),
        @b.const_u32!(ops.SEM_WORKGROUP_MEMORY | ops.SEM_ACQUIRE_RELEASE)
      ])
    elsif op == DXOP_THREAD_ID && inst.args.size >= 2
      if @bi_global_id == 0_u32
        @bi_global_id = @b.add_global_var!(ops.SC_INPUT, v3u)
        @b.decorate1!(@bi_global_id, ops.DEC_BUILT_IN, ops.BI_GLOBAL_INVOCATION_ID)
      end
      comp = match find_const_bits(inst.args[1])
        when Some(c) then c & 3_u32
        when None    then 0_u32
      end
      v3 = @b.emit_load!(v3u, @bi_global_id)
      store_val!(inst.val_id, ir.DTY_I32, @b.emit_composite_extract!(u32_ty, v3, if comp > 2_u32 then 0_u32 else comp end))
    elsif op == DXOP_GROUP_ID && inst.args.size >= 2
      if @bi_group_id == 0_u32
        @bi_group_id = @b.add_global_var!(ops.SC_INPUT, v3u)
        @b.decorate1!(@bi_group_id, ops.DEC_BUILT_IN, ops.BI_WORKGROUP_ID)
      end
      comp = match find_const_bits(inst.args[1])
        when Some(c) then c & 3_u32
        when None    then 0_u32
      end
      v3 = @b.emit_load!(v3u, @bi_group_id)
      store_val!(inst.val_id, ir.DTY_I32, @b.emit_composite_extract!(u32_ty, v3, if comp > 2_u32 then 0_u32 else comp end))
    elsif op == DXOP_THREAD_ID_IN_GROUP && inst.args.size >= 2
      if @bi_local_id == 0_u32
        @bi_local_id = @b.add_global_var!(ops.SC_INPUT, v3u)
        @b.decorate1!(@bi_local_id, ops.DEC_BUILT_IN, ops.BI_LOCAL_INVOCATION_ID)
      end
      comp = match find_const_bits(inst.args[1])
        when Some(c) then c & 3_u32
        when None    then 0_u32
      end
      v3 = @b.emit_load!(v3u, @bi_local_id)
      store_val!(inst.val_id, ir.DTY_I32, @b.emit_composite_extract!(u32_ty, v3, if comp > 2_u32 then 0_u32 else comp end))
    elsif op == DXOP_FLATTENED_THREAD_ID_IN_GROUP
      if @bi_local_idx == 0_u32
        @bi_local_idx = @b.add_global_var!(ops.SC_INPUT, u32_ty)
        @b.decorate1!(@bi_local_idx, ops.DEC_BUILT_IN, ops.BI_LOCAL_INVOCATION_INDEX)
      end
      store_val!(inst.val_id, ir.DTY_I32, @b.emit_load!(u32_ty, @bi_local_idx))

    # --- SM 6.0–6.5 Wave & Quad Intrinsics -> Vulkan GroupNonUniform* ---
    elsif op == DXOP_WAVE_GET_LANE_COUNT
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM)
      if @bi_subgroup_size == 0_u32
        @bi_subgroup_size = @b.add_global_var!(ops.SC_INPUT, u32_ty)
        @b.decorate1!(@bi_subgroup_size, ops.DEC_BUILT_IN, ops.BI_SUBGROUP_SIZE)
        if @stage == abi.STAGE_PS
          @b.decorate!(@bi_subgroup_size, ops.DEC_FLAT)
        end
      end
      store_val!(inst.val_id, ir.DTY_I32, @b.emit_load!(u32_ty, @bi_subgroup_size))
    elsif op == DXOP_WAVE_GET_LANE_INDEX
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM)
      if @bi_subgroup_lane == 0_u32
        @bi_subgroup_lane = @b.add_global_var!(ops.SC_INPUT, u32_ty)
        @b.decorate1!(@bi_subgroup_lane, ops.DEC_BUILT_IN, ops.BI_SUBGROUP_LOCAL_INVOCATION_ID)
        if @stage == abi.STAGE_PS
          @b.decorate!(@bi_subgroup_lane, ops.DEC_FLAT)
        end
      end
      store_val!(inst.val_id, ir.DTY_I32, @b.emit_load!(u32_ty, @bi_subgroup_lane))
    elsif op == DXOP_WAVE_IS_FIRST_LANE
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM)
      r = @b.emit_op1!(ops.OP_GROUP_NON_UNIFORM_ELECT, bty, @b.const_u32!(ops.SCOPE_SUBGROUP))
      store_val!(inst.val_id, ir.DTY_I1, r)
    elsif op == DXOP_WAVE_ANY_TRUE && inst.args.size >= 2
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM_VOTE)
      c = load_val!(inst.args[1], ir.DTY_I1)
      r = @b.emit_op2!(ops.OP_GROUP_NON_UNIFORM_ANY, bty, @b.const_u32!(ops.SCOPE_SUBGROUP), c)
      store_val!(inst.val_id, ir.DTY_I1, r)
    elsif op == DXOP_WAVE_ALL_TRUE && inst.args.size >= 2
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM_VOTE)
      c = load_val!(inst.args[1], ir.DTY_I1)
      r = @b.emit_op2!(ops.OP_GROUP_NON_UNIFORM_ALL, bty, @b.const_u32!(ops.SCOPE_SUBGROUP), c)
      store_val!(inst.val_id, ir.DTY_I1, r)
    elsif op == DXOP_WAVE_ACTIVE_ALL_EQUAL && inst.args.size >= 2
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM_VOTE)
      v = load_val!(inst.args[1], ir.DTY_I32)
      r = @b.emit_op2!(ops.OP_GROUP_NON_UNIFORM_ALL_EQUAL, bty, @b.const_u32!(ops.SCOPE_SUBGROUP), v)
      store_val!(inst.val_id, ir.DTY_I1, r)
    elsif op == DXOP_WAVE_ACTIVE_BALLOT && inst.args.size >= 2
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM_BALLOT)
      c = load_val!(inst.args[1], ir.DTY_I1)
      b4 = @b.emit_op2!(ops.OP_GROUP_NON_UNIFORM_BALLOT, @b.ty_vec4_u32!, @b.const_u32!(ops.SCOPE_SUBGROUP), c)
      lo = @b.emit_composite_extract!(u32_ty, b4, 0_u32)
      store_val!(inst.val_id, ir.DTY_I32, lo)
    elsif op == DXOP_WAVE_READ_LANE_FIRST && inst.args.size >= 2
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM_BALLOT)
      v = load_val!(inst.args[1], inst.dty)
      r = @b.emit_op2!(ops.OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, dty_to_spv!(inst.dty), @b.const_u32!(ops.SCOPE_SUBGROUP), v)
      store_val!(inst.val_id, inst.dty, r)
    elsif op == DXOP_WAVE_READ_LANE_AT && inst.args.size >= 3
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM_SHUFFLE)
      v = load_val!(inst.args[1], inst.dty)
      lane = load_val!(inst.args[2], ir.DTY_I32)
      r = @b.emit_op3!(ops.OP_GROUP_NON_UNIFORM_SHUFFLE, dty_to_spv!(inst.dty), @b.const_u32!(ops.SCOPE_SUBGROUP), v, lane)
      store_val!(inst.val_id, inst.dty, r)
    elsif (op == DXOP_WAVE_ACTIVE_OP || op == DXOP_WAVE_PREFIX_OP) && inst.args.size >= 3
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM_ARITHMETIC)
      v = load_val!(inst.args[1], inst.dty)
      sub = match find_const_bits(inst.args[2])
        when Some(s) then s
        when None    then 0_u32
      end
      g_op: UInt32 = if op == DXOP_WAVE_PREFIX_OP then 2_u32 else 0_u32 end # 0=Reduce, 2=ExclusiveScan
      spv_op = if inst.dty == ir.DTY_F32
        if sub == 1_u32 then ops.OP_GROUP_NON_UNIFORM_F_MUL
        elsif sub == 2_u32 then ops.OP_GROUP_NON_UNIFORM_F_MIN
        elsif sub == 3_u32 then ops.OP_GROUP_NON_UNIFORM_F_MAX
        else ops.OP_GROUP_NON_UNIFORM_F_ADD
        end
      else
        if sub == 1_u32 then ops.OP_GROUP_NON_UNIFORM_I_MUL
        elsif sub == 2_u32 then ops.OP_GROUP_NON_UNIFORM_U_MIN
        elsif sub == 3_u32 then ops.OP_GROUP_NON_UNIFORM_U_MAX
        else ops.OP_GROUP_NON_UNIFORM_I_ADD
        end
      end
      r = @b.emit_op3!(spv_op, dty_to_spv!(inst.dty), @b.const_u32!(ops.SCOPE_SUBGROUP), g_op, v)
      store_val!(inst.val_id, inst.dty, r)
    elsif op == DXOP_WAVE_ACTIVE_BIT && inst.args.size >= 3
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM_ARITHMETIC)
      v = load_val!(inst.args[1], ir.DTY_I32)
      sub = match find_const_bits(inst.args[2])
        when Some(s) then s
        when None    then 0_u32
      end
      spv_op = if sub == 1_u32
        ops.OP_GROUP_NON_UNIFORM_BITWISE_OR
      elsif sub == 2_u32
        ops.OP_GROUP_NON_UNIFORM_BITWISE_XOR
      else
        ops.OP_GROUP_NON_UNIFORM_BITWISE_AND
      end
      r = @b.emit_op3!(spv_op, u32_ty, @b.const_u32!(ops.SCOPE_SUBGROUP), 0_u32, v)
      store_val!(inst.val_id, ir.DTY_I32, r)
    elsif op == DXOP_QUAD_READ_LANE_AT && inst.args.size >= 3
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM_QUAD)
      v = load_val!(inst.args[1], inst.dty)
      lane = match find_const_bits(inst.args[2])
        when Some(l) then l & 3_u32
        when None    then 0_u32
      end
      r = @b.emit_op3!(ops.OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, dty_to_spv!(inst.dty), @b.const_u32!(ops.SCOPE_SUBGROUP), v, @b.const_u32!(lane))
      store_val!(inst.val_id, inst.dty, r)
    elsif op == DXOP_QUAD_OP && inst.args.size >= 3
      @b.add_capability!(ops.CAP_GROUP_NON_UNIFORM_QUAD)
      v = load_val!(inst.args[1], inst.dty)
      sub = match find_const_bits(inst.args[2])
        when Some(s) then s
        when None    then 0_u32
      end
      dir = if sub == 1_u32 then 1_u32 elsif sub == 2_u32 then 2_u32 else 0_u32 end
      r = @b.emit_op3!(ops.OP_GROUP_NON_UNIFORM_QUAD_SWAP, dty_to_spv!(inst.dty), @b.const_u32!(ops.SCOPE_SUBGROUP), v, @b.const_u32!(dir))
      store_val!(inst.val_id, inst.dty, r)

    # --- Math Intrinsics ---
    elsif op == DXOP_FABS && inst.args.size >= 2
      v = load_val!(inst.args[1], ir.DTY_F32)
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl1!(ops.GLSL_FABS, f32_ty, v))
    elsif op == DXOP_SATURATE && inst.args.size >= 2
      v = load_val!(inst.args[1], ir.DTY_F32)
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl3!(ops.GLSL_NCLAMP, f32_ty, v, @b.const_f32_bits!(0_u32), @b.const_f32_bits!(0x3F80_0000_u32)))
    elsif op == DXOP_SIN && inst.args.size >= 2
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl1!(ops.GLSL_SIN, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    elsif op == DXOP_COS && inst.args.size >= 2
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl1!(ops.GLSL_COS, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    elsif op == DXOP_EXP2 && inst.args.size >= 2
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl1!(ops.GLSL_EXP2, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    elsif op == DXOP_LOG2 && inst.args.size >= 2
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl1!(ops.GLSL_LOG2, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    elsif op == DXOP_SQRT && inst.args.size >= 2
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl1!(ops.GLSL_SQRT, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    elsif op == DXOP_RSQRT && inst.args.size >= 2
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl1!(ops.GLSL_INV_SQRT, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    elsif op == DXOP_FMAX && inst.args.size >= 3
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl2!(ops.GLSL_NMAX, f32_ty, load_val!(inst.args[1], ir.DTY_F32), load_val!(inst.args[2], ir.DTY_F32)))
    elsif op == DXOP_FMIN && inst.args.size >= 3
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl2!(ops.GLSL_NMIN, f32_ty, load_val!(inst.args[1], ir.DTY_F32), load_val!(inst.args[2], ir.DTY_F32)))
    elsif op == DXOP_FMAD && inst.args.size >= 4
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_glsl3!(ops.GLSL_FMA, f32_ty, load_val!(inst.args[1], ir.DTY_F32), load_val!(inst.args[2], ir.DTY_F32), load_val!(inst.args[3], ir.DTY_F32)))
    elsif op == DXOP_DERIV_COARSE_X && inst.args.size >= 2
      @b.add_capability!(ops.CAP_DERIVATIVE_CONTROL)
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_op1!(ops.OP_DPDX_COARSE, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    elsif op == DXOP_DERIV_COARSE_Y && inst.args.size >= 2
      @b.add_capability!(ops.CAP_DERIVATIVE_CONTROL)
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_op1!(ops.OP_DPDY_COARSE, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    elsif op == DXOP_DERIV_FINE_X && inst.args.size >= 2
      @b.add_capability!(ops.CAP_DERIVATIVE_CONTROL)
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_op1!(ops.OP_DPDX_FINE, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    elsif op == DXOP_DERIV_FINE_Y && inst.args.size >= 2
      @b.add_capability!(ops.CAP_DERIVATIVE_CONTROL)
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_op1!(ops.OP_DPDY_FINE, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    end
  end

  def eval_phi_val!(inst: ir.DxilInst, prev_bb_var: UInt32) -> UInt32
    u32_ty = @b.ty_u32!
    bty = @b.ty_bool!
    prev_bb = @b.emit_load!(u32_ty, prev_bb_var)
    cur = load_val!(inst.args[0], inst.dty)
    k: Int64 = 2
    while k + 1 < inst.args.size
      v_k = load_val!(inst.args[k], inst.dty)
      p_k = @b.const_u32!(inst.args[k + 1])
      eq = @b.emit_op2!(ops.OP_I_EQUAL, bty, prev_bb, p_k)
      cur = @b.emit_select!(dty_to_spv!(inst.dty), eq, v_k, cur)
      k += 2
    end
    cur
  end

  def lower_non_term_inst!(inst: ir.DxilInst, prev_bb_var: UInt32)
    f32_ty = @b.ty_f32!
    u32_ty = @b.ty_u32!
    bty = @b.ty_bool!

    if inst.kind == ir.IK_BINOP && inst.args.size >= 2
      if inst.dty == ir.DTY_F32
        a = load_val!(inst.args[0], ir.DTY_F32)
        bv = load_val!(inst.args[1], ir.DTY_F32)
        spv_op = if inst.sub_op == ir.LLVM_FSUB then ops.OP_F_SUB
        elsif inst.sub_op == ir.LLVM_FMUL then ops.OP_F_MUL
        elsif inst.sub_op == ir.LLVM_FDIV then ops.OP_F_DIV
        else ops.OP_F_ADD
        end
        store_val!(inst.val_id, ir.DTY_F32, @b.emit_op2!(spv_op, f32_ty, a, bv))
      else
        a = load_val!(inst.args[0], ir.DTY_I32)
        bv = load_val!(inst.args[1], ir.DTY_I32)
        spv_op = if inst.sub_op == ir.LLVM_SUB then ops.OP_I_SUB
        elsif inst.sub_op == ir.LLVM_MUL then ops.OP_I_MUL
        elsif inst.sub_op == ir.LLVM_UDIV then ops.OP_U_DIV
        elsif inst.sub_op == ir.LLVM_SDIV then ops.OP_S_DIV
        elsif inst.sub_op == ir.LLVM_UREM then ops.OP_U_MOD
        elsif inst.sub_op == ir.LLVM_SREM then ops.OP_S_REM
        elsif inst.sub_op == ir.LLVM_SHL then ops.OP_SHIFT_LEFT_LOGICAL
        elsif inst.sub_op == ir.LLVM_LSHR then ops.OP_SHIFT_RIGHT_LOGICAL
        elsif inst.sub_op == ir.LLVM_ASHR then ops.OP_SHIFT_RIGHT_ARITHMETIC
        elsif inst.sub_op == ir.LLVM_AND then ops.OP_BITWISE_AND
        elsif inst.sub_op == ir.LLVM_OR then ops.OP_BITWISE_OR
        elsif inst.sub_op == ir.LLVM_XOR then ops.OP_BITWISE_XOR
        else ops.OP_I_ADD
        end
        store_val!(inst.val_id, ir.DTY_I32, @b.emit_op2!(spv_op, u32_ty, a, bv))
      end
    elsif inst.kind == ir.IK_CMP && inst.args.size >= 2
      is_fcmp = inst.sub_op < 16_u32
      if is_fcmp
        a = load_val!(inst.args[0], ir.DTY_F32)
        bv = load_val!(inst.args[1], ir.DTY_F32)
        spv_op = if inst.sub_op == ir.FCMP_OEQ then ops.OP_F_ORD_EQUAL
        elsif inst.sub_op == ir.FCMP_OGT then ops.OP_F_ORD_GREATER_THAN
        elsif inst.sub_op == ir.FCMP_OGE then ops.OP_F_ORD_GREATER_THAN_EQUAL
        elsif inst.sub_op == ir.FCMP_OLT then ops.OP_F_ORD_LESS_THAN
        elsif inst.sub_op == ir.FCMP_OLE then ops.OP_F_ORD_LESS_THAN_EQUAL
        else ops.OP_F_ORD_NOT_EQUAL
        end
        store_val!(inst.val_id, ir.DTY_I1, @b.emit_op2!(spv_op, bty, a, bv))
      else
        a = load_val!(inst.args[0], ir.DTY_I32)
        bv = load_val!(inst.args[1], ir.DTY_I32)
        spv_op = if inst.sub_op == ir.ICMP_EQ then ops.OP_I_EQUAL
        elsif inst.sub_op == ir.ICMP_NE then ops.OP_I_NOT_EQUAL
        elsif inst.sub_op == ir.ICMP_UGT then ops.OP_U_GREATER_THAN
        elsif inst.sub_op == ir.ICMP_SGT then ops.OP_S_GREATER_THAN
        elsif inst.sub_op == ir.ICMP_UGE then ops.OP_U_GREATER_THAN_EQUAL
        elsif inst.sub_op == ir.ICMP_SGE then ops.OP_S_GREATER_THAN_EQUAL
        elsif inst.sub_op == ir.ICMP_ULT then ops.OP_U_LESS_THAN
        elsif inst.sub_op == ir.ICMP_SLT then ops.OP_S_LESS_THAN
        elsif inst.sub_op == ir.ICMP_SLE then ops.OP_S_LESS_THAN_EQUAL
        else ops.OP_U_LESS_THAN_EQUAL
        end
        store_val!(inst.val_id, ir.DTY_I1, @b.emit_op2!(spv_op, bty, a, bv))
      end
    elsif inst.kind == ir.IK_CAST && !inst.args.empty?
      # LLVM 3.7 cast opcodes: 3=FPTOUI, 4=FPTOSI, 5=UITOFP, 6=SITOFP, 11=BITCAST
      if inst.sub_op == 3_u32
        v = load_val!(inst.args[0], ir.DTY_F32)
        store_val!(inst.val_id, ir.DTY_I32, @b.emit_op1!(ops.OP_CONVERT_F_TO_U, u32_ty, v))
      elsif inst.sub_op == 4_u32
        v = load_val!(inst.args[0], ir.DTY_F32)
        sv = @b.emit_op1!(ops.OP_CONVERT_F_TO_S, @b.ty_i32!, v)
        store_val!(inst.val_id, ir.DTY_I32, @b.emit_bitcast!(u32_ty, sv))
      elsif inst.sub_op == 5_u32
        v = load_val!(inst.args[0], ir.DTY_I32)
        store_val!(inst.val_id, ir.DTY_F32, @b.emit_op1!(ops.OP_CONVERT_U_TO_F, f32_ty, v))
      elsif inst.sub_op == 6_u32
        v = load_val!(inst.args[0], ir.DTY_I32)
        sv = @b.emit_bitcast!(@b.ty_i32!, v)
        store_val!(inst.val_id, ir.DTY_F32, @b.emit_op1!(ops.OP_CONVERT_S_TO_F, f32_ty, sv))
      else
        v = load_val!(inst.args[0], inst.dty)
        store_val!(inst.val_id, inst.dty, v)
      end
    elsif inst.kind == ir.IK_SELECT && inst.args.size >= 3
      c = load_val!(inst.args[0], ir.DTY_I1)
      tv = load_val!(inst.args[1], inst.dty)
      fv = load_val!(inst.args[2], inst.dty)
      store_val!(inst.val_id, inst.dty, @b.emit_select!(dty_to_spv!(inst.dty), c, tv, fv))
    elsif inst.kind == ir.IK_PHI && inst.args.size >= 2
      # SSA Phi Demotion via `prev_bb_var`: picks exact incoming value based on predecessor block ID!
      cur = eval_phi_val!(inst, prev_bb_var)
      store_val!(inst.val_id, inst.dty, cur)
    elsif inst.kind == ir.IK_DXOP
      lower_dxop!(inst)
    elsif inst.kind == ir.IK_EXTRACTVAL && !inst.args.empty?
      v = load_val!(inst.args[0], ir.DTY_F32)
      store_val!(inst.val_id, ir.DTY_F32, v)
    end
  end
end

# Lowers a decoded DxilModule directly to Logical SPIR-V 1.5/1.6!
# Automatically handles BOTH straight-line/reducible CFGs AND adversarial irreducible multi-entry CFGs
# via our verified Stackifier state-machine dispatch loop + SSA Phi demotion!
pub def lower_dxil_module(
  dmod: ir.DxilModule,
  root_sig: rsig.ParsedRootSignature,
  isgn: Array[cont.DxbcSigElem],
  osgn: Array[cont.DxbcSigElem],
  spirv_ver: UInt32 = ops.SPIRV_VERSION_1_5
) -> Result[DxilCompiledShader, DxilCompileError]
  em = if dmod.stage == abi.STAGE_PS then ops.EXEC_MODEL_FRAGMENT
  elsif dmod.stage == abi.STAGE_VS then ops.EXEC_MODEL_VERTEX
  elsif dmod.stage == abi.STAGE_CS then ops.EXEC_MODEL_GLCOMPUTE
  elsif dmod.stage == abi.STAGE_GS then ops.EXEC_MODEL_GEOMETRY
  elsif dmod.stage == abi.STAGE_HS then ops.EXEC_MODEL_TESS_CONTROL
  elsif dmod.stage == abi.STAGE_DS then ops.EXEC_MODEL_TESS_EVAL
  else return Err(DxilCompileError::UnsupportedStage(dmod.stage))
  end

  cfg_info = cfg.analyze_cfg(dmod.blocks)

  nv = (dmod.num_values + 16_u32).to_u64
  v_vars = Array[UInt32].with_capacity(nv)
  v_dtys = Array[UInt32].with_capacity(nv)
  k: UInt64 = 0_u64
  while k < nv
    v_vars.push!(0_u32)
    v_dtys.push!(ir.DTY_F32)
    k += 1_u64
  end

  ctx = DxilCtx.new(
    stage: dmod.stage,
    b: emit.SpirvBuilder.create(em, "main", spirv_ver),
    manifest: abi.ShaderBindingManifest.create(abi.ABI_DXIL_ROOT_SIG, dmod.stage),
    root_sig: take root_sig,
    val_vars: take v_vars,
    val_dtys: take v_dtys,
    const_map: dmod.consts,
    in_vars: Array[UInt32].new,
    in_var_kinds: Array[UInt32].new,
    out_vars: Array[UInt32].new,
    out_var_kinds: Array[UInt32].new,
    res_vars: Array[DxilResVar].new,
    handle_bindings: Array[DxilHandleBinding].new,
    bindless_ssbo_var: 0_u32,
    bindless_sampler_var: 0_u32,
    push_const_var: 0_u32,
    bi_global_id: 0_u32,
    bi_group_id: 0_u32,
    bi_local_id: 0_u32,
    bi_local_idx: 0_u32,
    bi_subgroup_size: 0_u32,
    bi_subgroup_lane: 0_u32
  )

  ctx.init_signatures_and_resources!(dmod, isgn, osgn)
  _ = ctx.b.begin_entry_fn!
  ctx.prealloc_ssa_vars!(dmod)

  u32_ty = ctx.b.ty_u32!
  state_var = ctx.b.add_local_var!(u32_ty, ctx.b.const_u32!(0_u32))
  prev_bb_var = ctx.b.add_local_var!(u32_ty, ctx.b.const_u32!(0_u32))
  exit_state = dmod.blocks.size.to_u32

  if !cfg_info.needs_state_machine && dmod.blocks.size == 1
    # Fast straight-line single-block emission
    bb0 = dmod.blocks[0]
    i: Int64 = 0
    while i < bb0.insts.size
      inst = bb0.insts[i]
      if inst.kind == ir.IK_RET
        ctx.b.emit_return!
        break
      end
      ctx.lower_non_term_inst!(inst, prev_bb_var)
      i += 1
    end
  elsif !dmod.blocks.empty?
    # Structured Stackifier Dispatch Loop — 100% legal Vulkan 1.3 SPIR-V for ANY CFG
    # (reducible diamonds, nested loops, switches, AND adversarial irreducible multi-entry loops!)
    hdr_lbl = ctx.b.alloc_id!
    body_lbl = ctx.b.alloc_id!
    cont_lbl = ctx.b.alloc_id!
    exit_lbl = ctx.b.alloc_id!
    sw_merge_lbl = ctx.b.alloc_id!

    bb_lbls = Array[UInt32].with_capacity(dmod.blocks.size.to_u64)
    sw_targets = Array[UInt32].with_capacity((dmod.blocks.size * 2).to_u64)
    bi: Int64 = 0
    while bi < dmod.blocks.size
      lbl = ctx.b.alloc_id!
      bb_lbls.push!(lbl)
      sw_targets.push!(bi.to_u32)
      sw_targets.push!(lbl)
      bi += 1
    end

    ctx.b.emit_branch!(hdr_lbl)
    ctx.b.emit_label!(hdr_lbl)
    st_val = ctx.b.emit_load!(u32_ty, state_var)
    still_running = ctx.b.emit_op2!(ops.OP_U_LESS_THAN, ctx.b.ty_bool!, st_val, ctx.b.const_u32!(exit_state))
    ctx.b.emit_loop_merge!(exit_lbl, cont_lbl)
    ctx.b.emit_branch_cond!(still_running, body_lbl, exit_lbl)

    ctx.b.emit_label!(body_lbl)
    ctx.b.emit_selection_merge!(sw_merge_lbl)
    ctx.b.emit_switch!(st_val, sw_merge_lbl, sw_targets)

    bi = 0
    while bi < dmod.blocks.size
      ctx.b.emit_label!(bb_lbls[bi])
      bb = dmod.blocks[bi]
      # Evaluate all leading parallel PHI nodes before committing stores so swap-PHIs never clobber each other!
      phi_vids = Array[UInt32].new
      phi_dtys = Array[UInt32].new
      phi_spvs = Array[UInt32].new
      ii: Int64 = 0
      while ii < bb.insts.size && bb.insts[ii].kind == ir.IK_PHI
        pinst = bb.insts[ii]
        if pinst.args.size >= 2
          phi_vids.push!(pinst.val_id)
          phi_dtys.push!(pinst.dty)
          phi_spvs.push!(ctx.eval_phi_val!(pinst, prev_bb_var))
        end
        ii += 1
      end
      pi: Int64 = 0
      while pi < phi_vids.size
        ctx.store_val!(phi_vids[pi], phi_dtys[pi], phi_spvs[pi])
        pi += 1
      end
      while ii < bb.insts.size
        inst = bb.insts[ii]
        if inst.kind == ir.IK_BR && !inst.args.empty?
          ctx.b.emit_store!(prev_bb_var, ctx.b.const_u32!(bi.to_u32))
          ctx.b.emit_store!(state_var, ctx.b.const_u32!(inst.args[0]))
        elsif inst.kind == ir.IK_COND_BR && inst.args.size >= 3
          c = ctx.load_val!(inst.args[0], ir.DTY_I1)
          nxt = ctx.b.emit_select!(u32_ty, c, ctx.b.const_u32!(inst.args[1]), ctx.b.const_u32!(inst.args[2]))
          ctx.b.emit_store!(prev_bb_var, ctx.b.const_u32!(bi.to_u32))
          ctx.b.emit_store!(state_var, nxt)
        elsif inst.kind == ir.IK_SWITCH && inst.args.size >= 2
          # args = [sel_val_id, def_bb, case0_const_vid, case0_bb, ...]
          sel_v = ctx.load_val!(inst.args[0], ir.DTY_I32)
          nxt = ctx.b.const_u32!(inst.args[1])
          si2: Int64 = 2
          while si2 + 1 < inst.args.size
            c_val = ctx.load_val!(inst.args[si2], ir.DTY_I32)
            c_bb = ctx.b.const_u32!(inst.args[si2 + 1])
            eq = ctx.b.emit_op2!(ops.OP_I_EQUAL, ctx.b.ty_bool!, sel_v, c_val)
            nxt = ctx.b.emit_select!(u32_ty, eq, c_bb, nxt)
            si2 += 2
          end
          ctx.b.emit_store!(prev_bb_var, ctx.b.const_u32!(bi.to_u32))
          ctx.b.emit_store!(state_var, nxt)
        elsif inst.kind == ir.IK_RET
          ctx.b.emit_store!(prev_bb_var, ctx.b.const_u32!(bi.to_u32))
          ctx.b.emit_store!(state_var, ctx.b.const_u32!(exit_state))
        else
          ctx.lower_non_term_inst!(inst, prev_bb_var)
        end
        ii += 1
      end
      ctx.b.emit_branch!(sw_merge_lbl)
      bi += 1
    end

    ctx.b.emit_label!(sw_merge_lbl)
    ctx.b.emit_branch!(cont_lbl)
    ctx.b.emit_label!(cont_lbl)
    ctx.b.emit_branch!(hdr_lbl)
    ctx.b.emit_label!(exit_lbl)
    ctx.b.emit_return!
  end

  if !ctx.b.block_terminated?
    ctx.b.emit_return!
  end

  words = match ctx.b.finish_words!
    when Ok(w)  then w
    when Err(e) then return Err(DxilCompileError::VerifyErr(e))
  end
  bytes = emit.spirv_words_to_le_bytes(words)
  Ok(DxilCompiledShader.new(
    spirv_words: take words,
    spirv_bytes: take bytes,
    manifest: take ctx.manifest,
    cfg_info: take cfg_info
  ))
end

pub def compile_dxil(dxil_container_bytes: Bytes, spirv_ver: UInt32 = ops.SPIRV_VERSION_1_5) -> Result[DxilCompiledShader, DxilCompileError]
  dc = match dcont.parse_dxil_container(dxil_container_bytes)
    when Ok(c)  then c
    when Err(e) then return Err(DxilCompileError::ContainerErr(e))
  end
  root_sig = if dc.has_rts0
    match rsig.parse_rts0(dxil_container_bytes, dc.rts0_offset, dc.rts0_size)
      when Ok(r)  then r
      when Err(e) then return Err(DxilCompileError::RootSigErr(e))
    end
  else
    rsig.ParsedRootSignature.empty
  end
  bc_slice = dxil_container_bytes[dc.bitcode_offset...(dc.bitcode_offset + dc.bitcode_size)]
  tree = match bc.parse_llvm_bitcode(bc_slice)
    when Ok(t)  then t
    when Err(e) then return Err(DxilCompileError::BitstreamErr(e))
  end
  dmod = match ir.decode_dxil_module(tree, dc.shader_type)
    when Ok(m)  then m
    when Err(e) then return Err(DxilCompileError::IrErr(e))
  end
  lower_dxil_module(dmod, take root_sig, dc.isgn, dc.osgn, spirv_ver)
end
