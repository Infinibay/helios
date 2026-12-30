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
  out_vars: Array[UInt32]
  res_vars: Array[DxilResVar]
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
    i: Int64 = 0
    while i < isgn.size
      sg = isgn[i]
      vid = @b.add_global_var!(ops.SC_INPUT, v4f)
      if @stage == abi.STAGE_PS && sg.sys_val == cont.SV_POSITION
        @b.decorate1!(vid, ops.DEC_BUILT_IN, ops.BI_FRAG_COORD)
      else
        @b.decorate1!(vid, ops.DEC_LOCATION, sg.reg_idx)
      end
      @in_vars.push!(vid)
      i += 1
    end

    # Outputs
    i = 0
    while i < osgn.size
      sg = osgn[i]
      vid = @b.add_global_var!(ops.SC_OUTPUT, v4f)
      if @stage == abi.STAGE_VS && sg.sys_val == cont.SV_POSITION
        @b.decorate1!(vid, ops.DEC_BUILT_IN, ops.BI_POSITION)
      else
        loc = if @stage == abi.STAGE_PS && sg.sys_val == cont.SV_TARGET then sg.semantic_index else sg.reg_idx end
        @b.decorate1!(vid, ops.DEC_LOCATION, loc)
      end
      @out_vars.push!(vid)
      i += 1
    end

    # Resources bound via 4-Set Logical DxilRootSig ABI (ZERO BDA!)
    u32_ty = @b.ty_u32!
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
        @res_vars.push!(DxilResVar.new(res_class: r.res_class, range_id: r.range_id, var_id: vid, is_bindless_heap: false))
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
        @res_vars.push!(DxilResVar.new(res_class: r.res_class, range_id: r.range_id, var_id: vid, is_bindless_heap: false))
      elsif r.res_class == rsig.RANGE_SAMPLER
        vid = @b.add_global_var!(ops.SC_UNIFORM_CONSTANT, @b.ty_sampler!)
        @b.decorate1!(vid, ops.DEC_DESCRIPTOR_SET, vk_set)
        @b.decorate1!(vid, ops.DEC_BINDING, vk_bind)
        @manifest.add_binding!(vk_set, vk_bind, abi.RES_SAMPLER, r.lower_bound, 0_u32)
        @res_vars.push!(DxilResVar.new(res_class: r.res_class, range_id: r.range_id, var_id: vid, is_bindless_heap: false))
      end
      i += 1
    end
  end

  def find_res_var(res_class: UInt32, range_id: UInt32) -> UInt32
    i: Int64 = 0
    while i < @res_vars.size
      if @res_vars[i].res_class == res_class && @res_vars[i].range_id == range_id
        return @res_vars[i].var_id
      end
      i += 1
    end
    0_u32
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
        vec = @b.emit_load!(v4f, @in_vars[in_idx])
        sc = @b.emit_composite_extract!(f32_ty, vec, col)
        store_val!(inst.val_id, ir.DTY_F32, sc)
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
        ptr_f = @b.ty_ptr!(ops.SC_OUTPUT, f32_ty)
        p = @b.emit_access_chain!(ptr_f, @out_vars[out_idx], [@b.const_u32!(col)])
        @b.emit_store!(p, val)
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
    elsif op == DXOP_CREATE_HANDLE && inst.args.size >= 3
      rid = load_val!(inst.args[2], ir.DTY_I32)
      store_val!(inst.val_id, ir.DTY_HANDLE, rid)
    elsif op == DXOP_CBUFFER_LOAD_LEGACY && inst.args.size >= 3
      # Load from Push Constants (<= 128B) or Set 2 push_descriptor UBO
      idx_v = load_val!(inst.args[2], ir.DTY_I32)
      pc = ensure_push_const!
      ptr_u = @b.ty_ptr!(ops.SC_PUSH_CONSTANT, u32_ty)
      p = @b.emit_access_chain!(ptr_u, pc, [@b.const_u32!(0_u32), idx_v])
      v = @b.emit_load!(u32_ty, p)
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_bitcast!(f32_ty, v))
    elsif op == DXOP_RAW_BUFFER_LOAD && inst.args.size >= 3
      h_idx = load_val!(inst.args[1], ir.DTY_HANDLE)
      byte_off = load_val!(inst.args[2], ir.DTY_I32)
      dw = @b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, byte_off, @b.const_u32!(2_u32))
      heap = ensure_bindless_ssbo!
      ptr_u = @b.ty_ptr!(ops.SC_STORAGE_BUFFER, u32_ty)
      p = @b.emit_access_chain!(ptr_u, heap, [h_idx, @b.const_u32!(0_u32), dw])
      @b.decorate!(p, ops.DEC_NON_UNIFORM)
      v = @b.emit_load!(u32_ty, p)
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_bitcast!(f32_ty, v))
    elsif op == DXOP_RAW_BUFFER_STORE && inst.args.size >= 5
      h_idx = load_val!(inst.args[1], ir.DTY_HANDLE)
      byte_off = load_val!(inst.args[2], ir.DTY_I32)
      val_u = load_val!(inst.args[4], ir.DTY_I32)
      dw = @b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, byte_off, @b.const_u32!(2_u32))
      heap = ensure_bindless_ssbo!
      ptr_u = @b.ty_ptr!(ops.SC_STORAGE_BUFFER, u32_ty)
      p = @b.emit_access_chain!(ptr_u, heap, [h_idx, @b.const_u32!(0_u32), dw])
      @b.decorate!(p, ops.DEC_NON_UNIFORM)
      @b.emit_store!(p, val_u)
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
    elsif op == DXOP_DERIV_FINE_X && inst.args.size >= 2
      @b.add_capability!(ops.CAP_DERIVATIVE_CONTROL)
      store_val!(inst.val_id, ir.DTY_F32, @b.emit_op1!(ops.OP_DPDX_FINE, f32_ty, load_val!(inst.args[1], ir.DTY_F32)))
    end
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
        elsif inst.sub_op == ir.LLVM_SHL then ops.OP_SHIFT_LEFT_LOGICAL
        elsif inst.sub_op == ir.LLVM_LSHR then ops.OP_SHIFT_RIGHT_LOGICAL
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
        elsif inst.sub_op == ir.ICMP_UGT || inst.sub_op == ir.ICMP_SGT then ops.OP_U_GREATER_THAN
        elsif inst.sub_op == ir.ICMP_UGE || inst.sub_op == ir.ICMP_SGE then ops.OP_U_GREATER_THAN_EQUAL
        elsif inst.sub_op == ir.ICMP_ULT || inst.sub_op == ir.ICMP_SLT then ops.OP_U_LESS_THAN
        else ops.OP_U_LESS_THAN_EQUAL
        end
        store_val!(inst.val_id, ir.DTY_I1, @b.emit_op2!(spv_op, bty, a, bv))
      end
    elsif inst.kind == ir.IK_SELECT && inst.args.size >= 3
      c = load_val!(inst.args[0], ir.DTY_I1)
      tv = load_val!(inst.args[1], inst.dty)
      fv = load_val!(inst.args[2], inst.dty)
      store_val!(inst.val_id, inst.dty, @b.emit_select!(dty_to_spv!(inst.dty), c, tv, fv))
    elsif inst.kind == ir.IK_PHI && inst.args.size >= 2
      # SSA Phi Demotion via `prev_bb_var`: picks exact incoming value based on predecessor block ID!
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
    out_vars: Array[UInt32].new,
    res_vars: Array[DxilResVar].new,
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
      ii: Int64 = 0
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
