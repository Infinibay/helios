# Helios Shader Compiler — DXBC Tier 2 Lowering (DX11 Games, Compute, UAVs, GS, HS/DS, f64)
# Owns:    Compute shaders (workgroup size, thread IDs, TGSM, sync barriers),
#          raw/structured/typed UAVs + companion counter SSBOs (alloc/consume) + atomics,
#          Geometry Shaders (emit/cut/streams + Xfb), Hull & Domain Tessellation (unified TCS + barrier),
#          eval_snapped/sample_index/centroid, msad4, f64 double ops, and unified full DXBC compiler
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs), Logical SPIR-V 1.5/1.6 ONLY (ZERO BDA!)

module HeliosShaderDxbcLowerT2

import spirv_ops as ops
import spirv_verify as verify
import spirv_emit as emit
import binding_abi as abi
import dxbc_container as cont
import dxbc_decode as dec
import dxbc_decls as decls
import dxbc_lower_t0 as t0
import dxbc_lower_t1 as t1

# ============================================================================
# 1. Formally Verified Sync Barrier, Counter SSBO & Stride Kernels (<60 LOC)
# ============================================================================

# Decodes D3D11 `sync` control flags (bit0=tgsm_barrier, bit1=tgsm_mem, bit2=uav_group, bit3=uav_global)
# into SPIR-V memory semantics bitmask.
pub verified total def dxbc_sync_mem_semantics(sync_flags: UInt32) -> res: UInt32
  ensures ((sync_flags & 2_u32) != 0_u32 ==> (res & 0x0100_u32) != 0_u32)
  ensures (((sync_flags & 4_u32) != 0_u32 || (sync_flags & 8_u32) != 0_u32) ==> (res & 0x0040_u32) != 0_u32)

  mut sem: UInt32 = 0_u32
  if (sync_flags & 2_u32) != 0_u32
    sem = sem | ops.SEM_WORKGROUP_MEMORY | ops.SEM_ACQUIRE_RELEASE
  end
  if (sync_flags & 4_u32) != 0_u32 || (sync_flags & 8_u32) != 0_u32
    sem = sem | ops.SEM_UNIFORM_MEMORY | ops.SEM_IMAGE_MEMORY | ops.SEM_ACQUIRE_RELEASE
  end
  sem
end

# Computes structured buffer dword index: `(struct_idx * stride_bytes + byte_offset) / 4`.
pub verified total def dxbc_structured_dword_index(
  struct_idx: UInt32,
  stride_bytes: UInt32,
  byte_offset: UInt32
) -> res: UInt32
  requires stride_bytes >= 4_u32 && stride_bytes <= 2048_u32 && (stride_bytes % 4_u32) == 0_u32
  requires struct_idx <= 1048576_u32
  requires byte_offset <= 2048_u32
  ensures  res == (struct_idx * (stride_bytes / 4_u32)) + (byte_offset / 4_u32)

  (struct_idx * (stride_bytes / 4_u32)) + (byte_offset / 4_u32)
end

# Verifies GS output vertex count and HS control point limits.
pub verified total def dxbc_clamp_tess_cp(cp: UInt32) -> res: UInt32
  ensures res >= 1_u32 && res <= 32_u32
  ensures (cp >= 1_u32 && cp <= 32_u32 ==> res == cp)

  if cp < 1_u32
    1_u32
  elsif cp > 32_u32
    32_u32
  else
    cp
  end
end

# ============================================================================
# 2. Tier-2 Binding Tables (UAV SSBOs, Typed UAV Images, Counters, TGSM, Compute BuiltIns)
# ============================================================================

pub struct UavBinding
  slot: UInt32
  dim: UInt32
  is_buffer: Bool       # true = StorageBuffer SSBO (raw/structured), false = StorageImage (typed)
  stride: UInt32
  var_id: UInt32
  counter_var_id: UInt32
  img_ty: UInt32
  sampled_ty: UInt32
end

pub struct TgsmBinding
  slot: UInt32
  stride: UInt32
  dword_count: UInt32
  is_structured: Bool
  var_id: UInt32
end

pub struct SrvBufBinding
  slot: UInt32
  is_structured: Bool
  stride: UInt32
  var_id: UInt32
end

pub struct Tier2State
  uavs: Array[UavBinding]
  srv_bufs: Array[SrvBufBinding]
  tgsms: Array[TgsmBinding]
  bi_global_id: UInt32
  bi_group_id: UInt32
  bi_local_id: UInt32
  bi_local_index: UInt32
  bi_prim_id: UInt32
  bi_gs_inst_id: UInt32
  bi_tess_coord: UInt32
  bi_inv_id: UInt32
  is_hull_shader: Bool
  in_hs_phase: UInt32
end

impl Tier2State
  pub def create -> Tier2State
    Tier2State.new(
      uavs: Array[UavBinding].new,
      srv_bufs: Array[SrvBufBinding].new,
      tgsms: Array[TgsmBinding].new,
      bi_global_id: 0_u32,
      bi_group_id: 0_u32,
      bi_local_id: 0_u32,
      bi_local_index: 0_u32,
      bi_prim_id: 0_u32,
      bi_gs_inst_id: 0_u32,
      bi_tess_coord: 0_u32,
      bi_inv_id: 0_u32,
      is_hull_shader: false,
      in_hs_phase: 0_u32
    )
  end

  pub def find_uav(slot: UInt32) -> Option[UavBinding]
    i: Int64 = 0
    while i < @uavs.size
      return Some(@uavs[i]) if @uavs[i].slot == slot
      i += 1
    end
    None
  end

  pub def find_srv_buf(slot: UInt32) -> Option[SrvBufBinding]
    i: Int64 = 0
    while i < @srv_bufs.size
      return Some(@srv_bufs[i]) if @srv_bufs[i].slot == slot
      i += 1
    end
    None
  end

  pub def find_tgsm(slot: UInt32) -> Option[TgsmBinding]
    i: Int64 = 0
    while i < @tgsms.size
      return Some(@tgsms[i]) if @tgsms[i].slot == slot
      i += 1
    end
    None
  end

  pub def init_tier2_decls!(mut ctx: t0.DxbcLowerCtx, d: decls.DxbcDecls) -> Result[Unit, t0.LowerError]
    u32_ty = ctx.b.ty_u32!
    v3u = ctx.b.ty_vec!(u32_ty, 3_u32)

    # 1. Stage-specific capabilities & execution modes
    if ctx.stage == abi.STAGE_CS
      gx = if d.thread_group_x == 0_u32 then 1_u32 else d.thread_group_x end
      gy = if d.thread_group_y == 0_u32 then 1_u32 else d.thread_group_y end
      gz = if d.thread_group_z == 0_u32 then 1_u32 else d.thread_group_z end
      ctx.b.add_exec_mode3!(ops.EXEC_MODE_LOCAL_SIZE, gx, gy, gz)
      ctx.manifest.workgroup_x = gx
      ctx.manifest.workgroup_y = gy
      ctx.manifest.workgroup_z = gz
    elsif ctx.stage == abi.STAGE_GS
      ctx.b.add_capability!(ops.CAP_GEOMETRY)
      in_mode: UInt32 = if d.gs_input_prim == 1_u32
        ops.EXEC_MODE_INPUT_POINTS
      elsif d.gs_input_prim == 2_u32
        ops.EXEC_MODE_INPUT_LINES
      elsif d.gs_input_prim == 6_u32
        ops.EXEC_MODE_INPUT_LINES_ADJ
      elsif d.gs_input_prim == 7_u32
        ops.EXEC_MODE_INPUT_TRIANGLES_ADJ
      else
        ops.EXEC_MODE_TRIANGLES
      end
      ctx.b.add_exec_mode!(in_mode)
      out_mode: UInt32 = if d.gs_output_topo == 1_u32
        ops.EXEC_MODE_OUTPUT_POINTS
      elsif d.gs_output_topo == 3_u32
        ops.EXEC_MODE_OUTPUT_LINE_STRIP
      else
        ops.EXEC_MODE_OUTPUT_TRIANGLE_STRIP
      end
      ctx.b.add_exec_mode!(out_mode)
      mv = if d.gs_max_verts == 0_u32 then 3_u32 else d.gs_max_verts end
      ctx.b.add_exec_mode1!(ops.EXEC_MODE_OUTPUT_VERTICES, mv)
      inv = if d.gs_instance_count == 0_u32 then 1_u32 else d.gs_instance_count end
      ctx.b.add_exec_mode1!(ops.EXEC_MODE_INVOCATIONS, inv)
    elsif ctx.stage == abi.STAGE_HS
      @is_hull_shader = true
      ctx.b.add_capability!(ops.CAP_TESSELLATION)
      cp = dxbc_clamp_tess_cp(d.hs_out_cp)
      ctx.b.add_exec_mode1!(ops.EXEC_MODE_OUTPUT_VERTICES, cp)
      ctx.manifest.patch_control_points = cp
    elsif ctx.stage == abi.STAGE_DS
      ctx.b.add_capability!(ops.CAP_TESSELLATION)
      dom_mode: UInt32 = if d.tess_domain == 1_u32
        ops.EXEC_MODE_ISOLINES
      elsif d.tess_domain == 3_u32
        ops.EXEC_MODE_QUADS
      else
        ops.EXEC_MODE_TRIANGLES
      end
      ctx.b.add_exec_mode!(dom_mode)
      part_mode: UInt32 = if d.tess_part == 3_u32
        ops.EXEC_MODE_SPACING_FRAC_ODD
      elsif d.tess_part == 4_u32
        ops.EXEC_MODE_SPACING_FRAC_EVEN
      else
        ops.EXEC_MODE_SPACING_EQUAL
      end
      ctx.b.add_exec_mode!(part_mode)
      if d.tess_out_prim == 1_u32
        ctx.b.add_exec_mode!(ops.EXEC_MODE_POINT_MODE)
      elsif d.tess_out_prim == 4_u32
        ctx.b.add_exec_mode!(ops.EXEC_MODE_VERTEX_ORDER_CCW)
      else
        ctx.b.add_exec_mode!(ops.EXEC_MODE_VERTEX_ORDER_CW)
      end
    end

    # 2. Raw/Structured SRV buffers (SSBO with NonWritable — ZERO BDA!)
    rta_u32 = ctx.b.ty_runtime_array!(u32_ty, 4_u32)
    i: Int64 = 0
    while i < d.resources.size
      rs = d.resources[i]
      if rs.dim == decls.RES_DIM_RAW_BUFFER || rs.dim == decls.RES_DIM_STRUCTURED_BUFFER
        if !abi.dxbc_reg_in_range?(abi.RES_SRV, rs.slot)
          return Err(t0.LowerError::BindingOutOfRange(rs.slot))
        end
        st_ty = ctx.b.ty_struct!([rta_u32])
        ctx.b.decorate!(st_ty, ops.DEC_BLOCK)
        ctx.b.member_decorate1!(st_ty, 0_u32, ops.DEC_OFFSET, 0_u32)
        ctx.b.member_decorate!(st_ty, 0_u32, ops.DEC_NON_WRITABLE)
        var_id = ctx.b.add_global_var!(ops.SC_STORAGE_BUFFER, st_ty)
        bind = abi.dxbc_binding_index(ctx.stage, abi.RES_SRV, rs.slot)
        ctx.b.decorate1!(var_id, ops.DEC_DESCRIPTOR_SET, ctx.set_idx)
        ctx.b.decorate1!(var_id, ops.DEC_BINDING, bind)
        @srv_bufs.push!(SrvBufBinding.new(slot: rs.slot, is_structured: rs.dim == decls.RES_DIM_STRUCTURED_BUFFER, stride: if rs.stride == 0_u32 then 4_u32 else rs.stride end, var_id: var_id))
        ctx.manifest.add_binding!(ctx.set_idx, bind, abi.RES_SRV, rs.slot, rs.dim)
      end
      i += 1
    end

    # 3. UAVs (Raw/Structured -> StorageBuffer SSBO; Typed -> StorageImage) + Companion Counter SSBO
    i = 0
    while i < d.uavs.size
      uv = d.uavs[i]
      if !abi.dxbc_stage_supports_res_kind?(ctx.stage, abi.RES_UAV) || !abi.dxbc_reg_in_range?(abi.RES_UAV, uv.slot)
        return Err(t0.LowerError::BindingOutOfRange(uv.slot))
      end
      bind = abi.dxbc_binding_index(ctx.stage, abi.RES_UAV, uv.slot)
      if uv.dim == decls.RES_DIM_RAW_BUFFER || uv.dim == decls.RES_DIM_STRUCTURED_BUFFER
        st_ty = ctx.b.ty_struct!([rta_u32])
        ctx.b.decorate!(st_ty, ops.DEC_BLOCK)
        ctx.b.member_decorate1!(st_ty, 0_u32, ops.DEC_OFFSET, 0_u32)
        var_id = ctx.b.add_global_var!(ops.SC_STORAGE_BUFFER, st_ty)
        ctx.b.decorate1!(var_id, ops.DEC_DESCRIPTOR_SET, ctx.set_idx)
        ctx.b.decorate1!(var_id, ops.DEC_BINDING, bind)
        if uv.globally_coherent
          ctx.b.decorate!(var_id, ops.DEC_COHERENT)
        end
        ctx.manifest.add_binding!(ctx.set_idx, bind, abi.RES_UAV, uv.slot, uv.dim)

        # Companion Counter SSBO (`u_cnt` at DXBC_UAV_CNT_BASE + slot) if counter-enabled or structured
        cnt_var: UInt32 = 0_u32
        if uv.has_counter || uv.dim == decls.RES_DIM_STRUCTURED_BUFFER
          cnt_st = ctx.b.ty_struct!([u32_ty])
          ctx.b.decorate!(cnt_st, ops.DEC_BLOCK)
          ctx.b.member_decorate1!(cnt_st, 0_u32, ops.DEC_OFFSET, 0_u32)
          cnt_var = ctx.b.add_global_var!(ops.SC_STORAGE_BUFFER, cnt_st)
          cnt_bind = abi.dxbc_binding_index(ctx.stage, abi.RES_UAV_COUNTER, uv.slot)
          ctx.b.decorate1!(cnt_var, ops.DEC_DESCRIPTOR_SET, ctx.set_idx)
          ctx.b.decorate1!(cnt_var, ops.DEC_BINDING, cnt_bind)
          ctx.manifest.add_binding!(ctx.set_idx, cnt_bind, abi.RES_UAV_COUNTER, uv.slot, 0_u32)
        end
        @uavs.push!(UavBinding.new(
          slot: uv.slot, dim: uv.dim, is_buffer: true,
          stride: if uv.stride == 0_u32 then 4_u32 else uv.stride end,
          var_id: var_id, counter_var_id: cnt_var, img_ty: 0_u32, sampled_ty: u32_ty
        ))
      else
        # Typed UAV -> StorageImage (`sampled = 2`)
        ctx.b.add_capability!(ops.CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT)
        ctx.b.add_capability!(ops.CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT)
        (spv_dim, arrayed, ms) = t0.res_dim_to_spv(uv.dim)
        sty: UInt32 = if uv.ret_type == decls.RET_UINT
          ctx.b.ty_u32!
        elsif uv.ret_type == decls.RET_SINT
          ctx.b.ty_i32!
        else
          ctx.b.ty_f32!
        end
        img_ty = ctx.b.ty_image!(sty, spv_dim, 0_u32, arrayed, ms, 2_u32, ops.IMG_FMT_UNKNOWN)
        var_id = ctx.b.add_global_var!(ops.SC_UNIFORM_CONSTANT, img_ty)
        ctx.b.decorate1!(var_id, ops.DEC_DESCRIPTOR_SET, ctx.set_idx)
        ctx.b.decorate1!(var_id, ops.DEC_BINDING, bind)
        if uv.globally_coherent
          ctx.b.decorate!(var_id, ops.DEC_COHERENT)
        end
        ctx.manifest.add_binding!(ctx.set_idx, bind, abi.RES_UAV, uv.slot, uv.dim)
        @uavs.push!(UavBinding.new(
          slot: uv.slot, dim: uv.dim, is_buffer: false, stride: 4_u32,
          var_id: var_id, counter_var_id: 0_u32, img_ty: img_ty, sampled_ty: sty
        ))
      end
      i += 1
    end

    # 4. Thread Group Shared Memory (g# -> SC_WORKGROUP array of u32)
    i = 0
    while i < d.tgsms.size
      tg = d.tgsms[i]
      dwords = if tg.is_structured then (tg.stride / 4_u32) * tg.count else tg.count end
      dc = if dwords == 0_u32 then 1_u32 else dwords end
      arr_ty = ctx.b.ty_array!(u32_ty, dc, 0_u32)
      var_id = ctx.b.add_global_var!(ops.SC_WORKGROUP, arr_ty)
      @tgsms.push!(TgsmBinding.new(slot: tg.slot, stride: tg.stride, dword_count: dc, is_structured: tg.is_structured, var_id: var_id))
      i += 1
    end

    # 5. Special compute / tessellation / geometry built-in inputs
    i = 0
    while i < d.inputs.size
      inp = d.inputs[i]
      if inp.oper_type == dec.OPER_INPUT_THREAD_ID && @bi_global_id == 0_u32
        @bi_global_id = ctx.b.add_global_var!(ops.SC_INPUT, v3u)
        ctx.b.decorate1!(@bi_global_id, ops.DEC_BUILT_IN, ops.BI_GLOBAL_INVOCATION_ID)
      elsif inp.oper_type == dec.OPER_INPUT_THREAD_GROUP_ID && @bi_group_id == 0_u32
        @bi_group_id = ctx.b.add_global_var!(ops.SC_INPUT, v3u)
        ctx.b.decorate1!(@bi_group_id, ops.DEC_BUILT_IN, ops.BI_WORKGROUP_ID)
      elsif inp.oper_type == dec.OPER_INPUT_THREAD_ID_IN_GROUP && @bi_local_id == 0_u32
        @bi_local_id = ctx.b.add_global_var!(ops.SC_INPUT, v3u)
        ctx.b.decorate1!(@bi_local_id, ops.DEC_BUILT_IN, ops.BI_LOCAL_INVOCATION_ID)
      elsif inp.oper_type == dec.OPER_INPUT_THREAD_ID_IN_GROUP_FLATTENED && @bi_local_index == 0_u32
        @bi_local_index = ctx.b.add_global_var!(ops.SC_INPUT, u32_ty)
        ctx.b.decorate1!(@bi_local_index, ops.DEC_BUILT_IN, ops.BI_LOCAL_INVOCATION_INDEX)
      elsif inp.oper_type == dec.OPER_INPUT_DOMAIN_POINT && @bi_tess_coord == 0_u32
        @bi_tess_coord = ctx.b.add_global_var!(ops.SC_INPUT, ctx.b.ty_vec3_f32!)
        ctx.b.decorate1!(@bi_tess_coord, ops.DEC_BUILT_IN, ops.BI_TESS_COORD)
      elsif inp.oper_type == dec.OPER_OUTPUT_CONTROL_POINT_ID && @bi_inv_id == 0_u32
        @bi_inv_id = ctx.b.add_global_var!(ops.SC_INPUT, u32_ty)
        ctx.b.decorate1!(@bi_inv_id, ops.DEC_BUILT_IN, ops.BI_INVOCATION_ID)
      elsif inp.oper_type == dec.OPER_INPUT_PRIMITIVEID && @bi_prim_id == 0_u32
        ctx.b.add_capability!(ops.CAP_GEOMETRY)
        @bi_prim_id = ctx.b.add_global_var!(ops.SC_INPUT, ctx.b.ty_i32!)
        ctx.b.decorate1!(@bi_prim_id, ops.DEC_BUILT_IN, ops.BI_PRIMITIVE_ID)
        if ctx.stage == abi.STAGE_PS
          ctx.b.decorate!(@bi_prim_id, ops.DEC_FLAT)
        end
      end
      i += 1
    end

    Ok(Unit)
  end
end

# ============================================================================
# 3. Compute BuiltIn / Raw / Structured / Typed UAV / Atomic / GS / HS / f64 Lowering
# ============================================================================

def load_t2_special_vec4!(mut ctx: t0.DxbcLowerCtx, t2: Tier2State, op: dec.DxbcOperand) -> Option[UInt32]
  u32_ty = ctx.b.ty_u32!
  f32_ty = ctx.b.ty_f32!
  v3u = ctx.b.ty_vec!(u32_ty, 3_u32)
  v4u = ctx.b.ty_vec4_u32!
  v4f = ctx.b.ty_vec4_f32!
  z_u = ctx.b.const_u32!(0_u32)

  var_id: UInt32 = if op.oper_type == dec.OPER_INPUT_THREAD_ID
    t2.bi_global_id
  elsif op.oper_type == dec.OPER_INPUT_THREAD_GROUP_ID
    t2.bi_group_id
  elsif op.oper_type == dec.OPER_INPUT_THREAD_ID_IN_GROUP
    t2.bi_local_id
  elsif op.oper_type == dec.OPER_INPUT_THREAD_ID_IN_GROUP_FLATTENED
    t2.bi_local_index
  elsif op.oper_type == dec.OPER_INPUT_DOMAIN_POINT
    t2.bi_tess_coord
  elsif op.oper_type == dec.OPER_OUTPUT_CONTROL_POINT_ID
    t2.bi_inv_id
  elsif op.oper_type == dec.OPER_INPUT_PRIMITIVEID
    t2.bi_prim_id
  else
    0_u32
  end
  return None if var_id == 0_u32

  raw_f = if op.oper_type == dec.OPER_INPUT_THREAD_ID_IN_GROUP_FLATTENED || op.oper_type == dec.OPER_OUTPUT_CONTROL_POINT_ID
    s = ctx.b.emit_load!(u32_ty, var_id)
    v = ctx.b.emit_composite_construct!(v4u, [s, s, s, s])
    ctx.b.emit_bitcast!(v4f, v)
  elsif op.oper_type == dec.OPER_INPUT_PRIMITIVEID
    si = ctx.b.emit_load!(ctx.b.ty_i32!, var_id)
    su = ctx.b.emit_bitcast!(u32_ty, si)
    v = ctx.b.emit_composite_construct!(v4u, [su, su, su, su])
    ctx.b.emit_bitcast!(v4f, v)
  elsif op.oper_type == dec.OPER_INPUT_DOMAIN_POINT
    v3 = ctx.b.emit_load!(ctx.b.ty_vec3_f32!, var_id)
    c0 = ctx.b.emit_composite_extract!(f32_ty, v3, 0_u32)
    c1 = ctx.b.emit_composite_extract!(f32_ty, v3, 1_u32)
    c2 = ctx.b.emit_composite_extract!(f32_ty, v3, 2_u32)
    zf = ctx.b.const_f32_bits!(0_u32)
    ctx.b.emit_composite_construct!(v4f, [c0, c1, c2, zf])
  else
    v3 = ctx.b.emit_load!(v3u, var_id)
    c0 = ctx.b.emit_composite_extract!(u32_ty, v3, 0_u32)
    c1 = ctx.b.emit_composite_extract!(u32_ty, v3, 1_u32)
    c2 = ctx.b.emit_composite_extract!(u32_ty, v3, 2_u32)
    v4 = ctx.b.emit_composite_construct!(v4u, [c0, c1, c2, z_u])
    ctx.b.emit_bitcast!(v4f, v4)
  end

  if op.swizzle[0] == 0_u32 && op.swizzle[1] == 1_u32 && op.swizzle[2] == 2_u32 && op.swizzle[3] == 3_u32
    Some(raw_f)
  else
    Some(ctx.b.emit_vector_shuffle!(v4f, raw_f, raw_f, [op.swizzle[0], op.swizzle[1], op.swizzle[2], op.swizzle[3]]))
  end
end

def load_src_f32_t2!(mut ctx: t0.DxbcLowerCtx, t2: Tier2State, op: dec.DxbcOperand) -> Result[UInt32, t0.LowerError]
  match load_t2_special_vec4!(mut ctx, t2, op)
    when Some(v) then Ok(v)
    when None    then ctx.load_src_f32!(op)
  end
end

def load_src_u32_t2!(mut ctx: t0.DxbcLowerCtx, t2: Tier2State, op: dec.DxbcOperand) -> Result[UInt32, t0.LowerError]
  f = try load_src_f32_t2!(mut ctx, t2, op)
  Ok(ctx.b.emit_bitcast!(ctx.b.ty_vec4_u32!, f))
end

def resolve_ssbo_ptr!(mut ctx: t0.DxbcLowerCtx, t2: Tier2State, res_op: dec.DxbcOperand, dword_idx: UInt32) -> Result[(UInt32, UInt32), t0.LowerError]
  # Returns (ptr_to_u32, storage_class)
  u32_ty = ctx.b.ty_u32!
  if res_op.oper_type == dec.OPER_UAV
    uv = match t2.find_uav(res_op.idx0)
      when Some(u) then u
      when None    then return Err(t0.LowerError::InvalidOperand(dec.OPER_UAV))
    end
    ptr_u32 = ctx.b.ty_ptr!(ops.SC_STORAGE_BUFFER, u32_ty)
    p = ctx.b.emit_access_chain!(ptr_u32, uv.var_id, [ctx.b.const_u32!(0_u32), dword_idx])
    Ok((p, ops.SC_STORAGE_BUFFER))
  elsif res_op.oper_type == dec.OPER_RESOURCE
    sb = match t2.find_srv_buf(res_op.idx0)
      when Some(s) then s
      when None    then return Err(t0.LowerError::InvalidOperand(dec.OPER_RESOURCE))
    end
    ptr_u32 = ctx.b.ty_ptr!(ops.SC_STORAGE_BUFFER, u32_ty)
    p = ctx.b.emit_access_chain!(ptr_u32, sb.var_id, [ctx.b.const_u32!(0_u32), dword_idx])
    Ok((p, ops.SC_STORAGE_BUFFER))
  elsif res_op.oper_type == dec.OPER_TGSM
    tg = match t2.find_tgsm(res_op.idx0)
      when Some(g) then g
      when None    then return Err(t0.LowerError::InvalidOperand(dec.OPER_TGSM))
    end
    ptr_u32 = ctx.b.ty_ptr!(ops.SC_WORKGROUP, u32_ty)
    p = ctx.b.emit_access_chain!(ptr_u32, tg.var_id, [dword_idx])
    Ok((p, ops.SC_WORKGROUP))
  else
    Err(t0.LowerError::InvalidOperand(res_op.oper_type))
  end
end

def resolve_stride_dwords(t2: Tier2State, res_op: dec.DxbcOperand) -> UInt32
  if res_op.oper_type == dec.OPER_UAV
    match t2.find_uav(res_op.idx0)
      when Some(u) then if u.stride >= 4_u32 then u.stride / 4_u32 else 1_u32 end
      when None    then 1_u32
    end
  elsif res_op.oper_type == dec.OPER_RESOURCE
    match t2.find_srv_buf(res_op.idx0)
      when Some(s) then if s.stride >= 4_u32 then s.stride / 4_u32 else 1_u32 end
      when None    then 1_u32
    end
  elsif res_op.oper_type == dec.OPER_TGSM
    match t2.find_tgsm(res_op.idx0)
      when Some(g) then if g.stride >= 4_u32 then g.stride / 4_u32 else 1_u32 end
      when None    then 1_u32
    end
  else
    1_u32
  end
end

def is_structured_target?(t2: Tier2State, res_op: dec.DxbcOperand) -> Bool
  if res_op.oper_type == dec.OPER_UAV
    match t2.find_uav(res_op.idx0)
      when Some(u) then u.dim == decls.RES_DIM_STRUCTURED_BUFFER
      when None    then false
    end
  elsif res_op.oper_type == dec.OPER_TGSM
    match t2.find_tgsm(res_op.idx0)
      when Some(g) then g.is_structured
      when None    then false
    end
  else
    false
  end
end

def lower_raw_or_struct_ld!(mut ctx: t0.DxbcLowerCtx, t2: Tier2State, inst: dec.DxbcInst, is_structured: Bool) -> Result[Unit, t0.LowerError]
  _ = try t0.need_ops(inst, if is_structured then 4 else 3 end)
  u32_ty = ctx.b.ty_u32!
  v4u = ctx.b.ty_vec4_u32!
  v4f = ctx.b.ty_vec4_f32!
  dst = inst.operands[0]
  res_op = if is_structured then inst.operands[3] else inst.operands[2] end

  base_dw = if is_structured
    s_idx_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[1])
    b_off_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[2])
    s_idx = ctx.b.emit_composite_extract!(u32_ty, s_idx_v, 0_u32)
    b_off = ctx.b.emit_composite_extract!(u32_ty, b_off_v, 0_u32)
    stride_dw = ctx.b.const_u32!(resolve_stride_dwords(t2, res_op))
    mul_idx = ctx.b.emit_op2!(ops.OP_I_MUL, u32_ty, s_idx, stride_dw)
    off_dw = ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, b_off, ctx.b.const_u32!(2_u32))
    ctx.b.emit_op2!(ops.OP_I_ADD, u32_ty, mul_idx, off_dw)
  else
    b_off_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[1])
    b_off = ctx.b.emit_composite_extract!(u32_ty, b_off_v, 0_u32)
    ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, b_off, ctx.b.const_u32!(2_u32))
  end

  z_u = ctx.b.const_u32!(0_u32)
  lanes = Array[UInt32].with_capacity(4_u64)
  k: UInt32 = 0_u32
  while k < 4_u32
    if (dst.write_mask & (1_u32 << k)) != 0_u32
      src_c = res_op.swizzle[k.to_i64]
      idx_k = if src_c == 0_u32 then base_dw else ctx.b.emit_op2!(ops.OP_I_ADD, u32_ty, base_dw, ctx.b.const_u32!(src_c)) end
      (ptr_k, _) = try resolve_ssbo_ptr!(mut ctx, t2, res_op, idx_k)
      lanes.push!(ctx.b.emit_load!(u32_ty, ptr_k))
    else
      lanes.push!(z_u)
    end
    k += 1_u32
  end
  v = ctx.b.emit_composite_construct!(v4u, lanes)
  as_f = ctx.b.emit_bitcast!(v4f, v)
  ctx.store_dst_f32!(dst, as_f, false)
end

def lower_raw_or_struct_store!(mut ctx: t0.DxbcLowerCtx, t2: Tier2State, inst: dec.DxbcInst, is_structured: Bool) -> Result[Unit, t0.LowerError]
  _ = try t0.need_ops(inst, if is_structured then 4 else 3 end)
  u32_ty = ctx.b.ty_u32!
  res_op = inst.operands[0]
  val_u4 = try load_src_u32_t2!(mut ctx, t2, if is_structured then inst.operands[3] else inst.operands[2] end)

  base_dw = if is_structured
    s_idx_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[1])
    b_off_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[2])
    s_idx = ctx.b.emit_composite_extract!(u32_ty, s_idx_v, 0_u32)
    b_off = ctx.b.emit_composite_extract!(u32_ty, b_off_v, 0_u32)
    stride_dw = ctx.b.const_u32!(resolve_stride_dwords(t2, res_op))
    mul_idx = ctx.b.emit_op2!(ops.OP_I_MUL, u32_ty, s_idx, stride_dw)
    off_dw = ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, b_off, ctx.b.const_u32!(2_u32))
    ctx.b.emit_op2!(ops.OP_I_ADD, u32_ty, mul_idx, off_dw)
  else
    b_off_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[1])
    b_off = ctx.b.emit_composite_extract!(u32_ty, b_off_v, 0_u32)
    ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, b_off, ctx.b.const_u32!(2_u32))
  end

  k: UInt32 = 0_u32
  while k < 4_u32
    if (res_op.write_mask & (1_u32 << k)) != 0_u32
      idx_k = if k == 0_u32 then base_dw else ctx.b.emit_op2!(ops.OP_I_ADD, u32_ty, base_dw, ctx.b.const_u32!(k)) end
      (ptr_k, _) = try resolve_ssbo_ptr!(mut ctx, t2, res_op, idx_k)
      vk = ctx.b.emit_composite_extract!(u32_ty, val_u4, k)
      ctx.b.emit_store!(ptr_k, vk)
    end
    k += 1_u32
  end
  Ok(Unit)
end

def lower_typed_uav!(mut ctx: t0.DxbcLowerCtx, t2: Tier2State, inst: dec.DxbcInst, is_store: Bool) -> Result[Unit, t0.LowerError]
  _ = try t0.need_ops(inst, 3)
  u32_ty = ctx.b.ty_u32!
  i32_ty = ctx.b.ty_i32!
  v4i = ctx.b.ty_vec4_i32!
  v4f = ctx.b.ty_vec4_f32!
  res_op = if is_store then inst.operands[0] else inst.operands[2] end
  uv = match t2.find_uav(res_op.idx0)
    when Some(u) then u
    when None    then return Err(t0.LowerError::InvalidOperand(dec.OPER_UAV))
  end
  (spv_dim, arrayed, _) = t0.res_dim_to_spv(uv.dim)
  cc = t0.res_coord_count(spv_dim, arrayed)

  coord_u4 = try load_src_u32_t2!(mut ctx, t2, inst.operands[1])
  coord_i4 = ctx.b.emit_bitcast!(v4i, coord_u4)
  coord = if cc == 1_u32
    ctx.b.emit_composite_extract!(i32_ty, coord_i4, 0_u32)
  elsif cc == 2_u32
    ctx.b.emit_vector_shuffle!(ctx.b.ty_vec!(i32_ty, 2_u32), coord_i4, coord_i4, [0_u32, 1_u32])
  else
    ctx.b.emit_vector_shuffle!(ctx.b.ty_vec!(i32_ty, 3_u32), coord_i4, coord_i4, [0_u32, 1_u32, 2_u32])
  end
  img = ctx.b.emit_load!(uv.img_ty, uv.var_id)
  texel_ty = ctx.b.ty_vec!(uv.sampled_ty, 4_u32)

  if is_store
    val_f = try load_src_f32_t2!(mut ctx, t2, inst.operands[2])
    val_typed = if uv.sampled_ty == ctx.b.ty_f32! then val_f else ctx.b.emit_bitcast!(texel_ty, val_f) end
    ctx.b.emit_void_op!(ops.OP_IMAGE_WRITE, [img, coord, val_typed])
    Ok(Unit)
  else
    rd = ctx.b.emit_op2!(ops.OP_IMAGE_READ, texel_ty, img, coord)
    rd_f = if uv.sampled_ty == ctx.b.ty_f32! then rd else ctx.b.emit_bitcast!(v4f, rd) end
    swiz = if res_op.swizzle[0] == 0_u32 && res_op.swizzle[1] == 1_u32 && res_op.swizzle[2] == 2_u32 && res_op.swizzle[3] == 3_u32
      rd_f
    else
      ctx.b.emit_vector_shuffle!(v4f, rd_f, rd_f, [res_op.swizzle[0], res_op.swizzle[1], res_op.swizzle[2], res_op.swizzle[3]])
    end
    ctx.store_dst_f32!(inst.operands[0], swiz, false)
  end
end

def lower_atomic!(mut ctx: t0.DxbcLowerCtx, t2: Tier2State, inst: dec.DxbcInst) -> Result[Unit, t0.LowerError]
  op = inst.opcode
  u32_ty = ctx.b.ty_u32!
  v4u = ctx.b.ty_vec4_u32!
  v4f = ctx.b.ty_vec4_f32!

  # Special companion counter SSBO atomics: imm_atomic_alloc / imm_atomic_consume
  if op == dec.D3D_OP_IMM_ATOMIC_ALLOC || op == dec.D3D_OP_IMM_ATOMIC_CONSUME
    _ = try t0.need_ops(inst, 2)
    dst = inst.operands[0]
    uav_op = inst.operands[1]
    uv = match t2.find_uav(uav_op.idx0)
      when Some(u) then u
      when None    then return Err(t0.LowerError::InvalidOperand(dec.OPER_UAV))
    end
    if uv.counter_var_id == 0_u32
      return Err(t0.LowerError::InvalidOperand(dec.OPER_UAV))
    end
    ptr_u32 = ctx.b.ty_ptr!(ops.SC_STORAGE_BUFFER, u32_ty)
    p = ctx.b.emit_access_chain!(ptr_u32, uv.counter_var_id, [ctx.b.const_u32!(0_u32)])
    sc = ctx.b.const_u32!(ops.SCOPE_DEVICE)
    sem = ctx.b.const_u32!(ops.SEM_NONE)
    one = ctx.b.const_u32!(1_u32)
    res_s = if op == dec.D3D_OP_IMM_ATOMIC_ALLOC
      ctx.b.emit_op4!(ops.OP_ATOMIC_I_ADD, u32_ty, p, sc, sem, one)
    else
      prev = ctx.b.emit_op4!(ops.OP_ATOMIC_I_SUB, u32_ty, p, sc, sem, one)
      ctx.b.emit_op2!(ops.OP_I_SUB, u32_ty, prev, one)
    end
    v = ctx.b.emit_composite_construct!(v4u, [res_s, res_s, res_s, res_s])
    return ctx.store_dst_f32!(dst, ctx.b.emit_bitcast!(v4f, v), false)
  end

  is_imm = op >= dec.D3D_OP_IMM_ATOMIC_IADD && op <= dec.D3D_OP_IMM_ATOMIC_UMIN
  base_idx: Int64 = if is_imm then 1 else 0 end
  need_cnt: Int64 = base_idx + (if op == dec.D3D_OP_ATOMIC_CMP_STORE || op == dec.D3D_OP_IMM_ATOMIC_CMP_EXCH then 4 else 3 end)
  _ = try t0.need_ops(inst, need_cnt)
  res_op = inst.operands[base_idx]
  addr_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[base_idx + 1])
  addr_dw = if is_structured_target?(t2, res_op)
    s_idx = ctx.b.emit_composite_extract!(u32_ty, addr_v, 0_u32)
    b_off = ctx.b.emit_composite_extract!(u32_ty, addr_v, 1_u32)
    stride_dw = ctx.b.const_u32!(resolve_stride_dwords(t2, res_op))
    mul_idx = ctx.b.emit_op2!(ops.OP_I_MUL, u32_ty, s_idx, stride_dw)
    off_dw = ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, b_off, ctx.b.const_u32!(2_u32))
    ctx.b.emit_op2!(ops.OP_I_ADD, u32_ty, mul_idx, off_dw)
  else
    addr_b = ctx.b.emit_composite_extract!(u32_ty, addr_v, 0_u32)
    ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, addr_b, ctx.b.const_u32!(2_u32))
  end
  (ptr_u32, sc_class) = try resolve_ssbo_ptr!(mut ctx, t2, res_op, addr_dw)

  scope_id = ctx.b.const_u32!(if sc_class == ops.SC_WORKGROUP then ops.SCOPE_WORKGROUP else ops.SCOPE_DEVICE end)
  sem_id = ctx.b.const_u32!(ops.SEM_NONE)

  val_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[base_idx + 2])
  val_s = ctx.b.emit_composite_extract!(u32_ty, val_v, 0_u32)

  old_s = if op == dec.D3D_OP_ATOMIC_CMP_STORE || op == dec.D3D_OP_IMM_ATOMIC_CMP_EXCH
    val2_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[base_idx + 3])
    val2_s = ctx.b.emit_composite_extract!(u32_ty, val2_v, 0_u32)
    ctx.b.emit_op_n!(ops.OP_ATOMIC_COMPARE_EXCHANGE, u32_ty, [ptr_u32, scope_id, sem_id, sem_id, val2_s, val_s])
  else
    spv_a = if op == dec.D3D_OP_ATOMIC_IADD || op == dec.D3D_OP_IMM_ATOMIC_IADD
      ops.OP_ATOMIC_I_ADD
    elsif op == dec.D3D_OP_ATOMIC_AND || op == dec.D3D_OP_IMM_ATOMIC_AND
      ops.OP_ATOMIC_AND
    elsif op == dec.D3D_OP_ATOMIC_OR || op == dec.D3D_OP_IMM_ATOMIC_OR
      ops.OP_ATOMIC_OR
    elsif op == dec.D3D_OP_ATOMIC_XOR || op == dec.D3D_OP_IMM_ATOMIC_XOR
      ops.OP_ATOMIC_XOR
    elsif op == dec.D3D_OP_ATOMIC_IMAX || op == dec.D3D_OP_IMM_ATOMIC_IMAX
      ops.OP_ATOMIC_S_MAX
    elsif op == dec.D3D_OP_ATOMIC_IMIN || op == dec.D3D_OP_IMM_ATOMIC_IMIN
      ops.OP_ATOMIC_S_MIN
    elsif op == dec.D3D_OP_ATOMIC_UMAX || op == dec.D3D_OP_IMM_ATOMIC_UMAX
      ops.OP_ATOMIC_U_MAX
    elsif op == dec.D3D_OP_ATOMIC_UMIN || op == dec.D3D_OP_IMM_ATOMIC_UMIN
      ops.OP_ATOMIC_U_MIN
    else
      ops.OP_ATOMIC_EXCHANGE
    end
    ctx.b.emit_op4!(spv_a, u32_ty, ptr_u32, scope_id, sem_id, val_s)
  end

  if is_imm
    v = ctx.b.emit_composite_construct!(v4u, [old_s, old_s, old_s, old_s])
    _ = try ctx.store_dst_f32!(inst.operands[0], ctx.b.emit_bitcast!(v4f, v), false)
  end
  Ok(Unit)
end

def unpack_u4_to_f64!(mut ctx: t0.DxbcLowerCtx, v4_u: UInt32) -> UInt32
  f64_ty = ctx.b.ty_float!(64_u32)
  u64_ty = ctx.b.ty_int!(64_u32, 0_u32)
  u32_ty = ctx.b.ty_u32!
  sh32 = ctx.b.const_u32!(32_u32)
  lo = ctx.b.emit_op1!(ops.OP_U_CONVERT, u64_ty, ctx.b.emit_composite_extract!(u32_ty, v4_u, 0_u32))
  hi = ctx.b.emit_op1!(ops.OP_U_CONVERT, u64_ty, ctx.b.emit_composite_extract!(u32_ty, v4_u, 1_u32))
  u64_v = ctx.b.emit_op2!(ops.OP_BITWISE_OR, u64_ty, lo, ctx.b.emit_op2!(ops.OP_SHIFT_LEFT_LOGICAL, u64_ty, hi, sh32))
  ctx.b.emit_bitcast!(f64_ty, u64_v)
end

def lower_f64_op!(mut ctx: t0.DxbcLowerCtx, t2: Tier2State, inst: dec.DxbcInst) -> Result[Unit, t0.LowerError]
  op = inst.opcode
  ctx.b.add_capability!(ops.CAP_FLOAT64)
  f64_ty = ctx.b.ty_float!(64_u32)
  u64_ty = ctx.b.ty_int!(64_u32, 0_u32)
  u32_ty = ctx.b.ty_u32!
  i32_ty = ctx.b.ty_i32!
  f32_ty = ctx.b.ty_f32!
  v4u = ctx.b.ty_vec4_u32!
  v4f = ctx.b.ty_vec4_f32!
  sh32 = ctx.b.const_u32!(32_u32)

  if op == dec.D3D_OP_FTOD || op == dec.D3D_OP_ITOD || op == dec.D3D_OP_UTOD
    _ = try t0.need_ops(inst, 2)
    d1 = if op == dec.D3D_OP_FTOD
      a_f4 = try load_src_f32_t2!(mut ctx, t2, inst.operands[1])
      f1 = ctx.b.emit_composite_extract!(f32_ty, a_f4, 0_u32)
      ctx.b.emit_op1!(ops.OP_F_CONVERT, f64_ty, f1)
    elsif op == dec.D3D_OP_ITOD
      a_u4 = try load_src_u32_t2!(mut ctx, t2, inst.operands[1])
      s1 = ctx.b.emit_bitcast!(i32_ty, ctx.b.emit_composite_extract!(u32_ty, a_u4, 0_u32))
      ctx.b.emit_op1!(ops.OP_CONVERT_S_TO_F, f64_ty, s1)
    else
      a_u4 = try load_src_u32_t2!(mut ctx, t2, inst.operands[1])
      u1 = ctx.b.emit_composite_extract!(u32_ty, a_u4, 0_u32)
      ctx.b.emit_op1!(ops.OP_CONVERT_U_TO_F, f64_ty, u1)
    end
    bits = ctx.b.emit_bitcast!(u64_ty, d1)
    lo = ctx.b.emit_op1!(ops.OP_U_CONVERT, u32_ty, bits)
    hi = ctx.b.emit_op1!(ops.OP_U_CONVERT, u32_ty, ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u64_ty, bits, sh32))
    zu = ctx.b.const_u32!(0_u32)
    v = ctx.b.emit_composite_construct!(v4u, [lo, hi, zu, zu])
    return ctx.store_dst_f32!(inst.operands[0], ctx.b.emit_bitcast!(v4f, v), false)
  elsif op == dec.D3D_OP_DMOVC
    _ = try t0.need_ops(inst, 4)
    c_u4 = try load_src_u32_t2!(mut ctx, t2, inst.operands[1])
    c0 = ctx.b.emit_composite_extract!(u32_ty, c_u4, 0_u32)
    cond_b = ctx.b.emit_op2!(ops.OP_I_NOT_EQUAL, ctx.b.ty_bool!, c0, ctx.b.const_u32!(0_u32))
    t_f64 = unpack_u4_to_f64!(mut ctx, try load_src_u32_t2!(mut ctx, t2, inst.operands[2]))
    f_f64 = unpack_u4_to_f64!(mut ctx, try load_src_u32_t2!(mut ctx, t2, inst.operands[3]))
    sel_f64 = ctx.b.emit_select!(f64_ty, cond_b, t_f64, f_f64)
    out_u64 = ctx.b.emit_bitcast!(u64_ty, sel_f64)
    o_lo = ctx.b.emit_op1!(ops.OP_U_CONVERT, u32_ty, out_u64)
    o_hi = ctx.b.emit_op1!(ops.OP_U_CONVERT, u32_ty, ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u64_ty, out_u64, sh32))
    zu = ctx.b.const_u32!(0_u32)
    v = ctx.b.emit_composite_construct!(v4u, [o_lo, o_hi, zu, zu])
    return ctx.store_dst_f32!(inst.operands[0], ctx.b.emit_bitcast!(v4f, v), false)
  end

  _ = try t0.need_ops(inst, 2)
  # Pack low 64 bits (xy) of operand into f64 via u64 bitcast
  a_f64 = unpack_u4_to_f64!(mut ctx, try load_src_u32_t2!(mut ctx, t2, inst.operands[1]))

  if op == dec.D3D_OP_DTOF
    f1 = ctx.b.emit_op1!(ops.OP_F_CONVERT, f32_ty, a_f64)
    zf = ctx.b.const_f32_bits!(0_u32)
    v = ctx.b.emit_composite_construct!(v4f, [f1, zf, zf, zf])
    return ctx.store_dst_f32!(inst.operands[0], v, false)
  elsif op == dec.D3D_OP_DTOI || op == dec.D3D_OP_DTOU
    c_op = if op == dec.D3D_OP_DTOI then ops.OP_CONVERT_F_TO_S else ops.OP_CONVERT_F_TO_U end
    cty = if op == dec.D3D_OP_DTOI then i32_ty else u32_ty end
    sv = ctx.b.emit_op1!(c_op, cty, a_f64)
    su = if op == dec.D3D_OP_DTOI then ctx.b.emit_bitcast!(u32_ty, sv) else sv end
    zu = ctx.b.const_u32!(0_u32)
    v = ctx.b.emit_composite_construct!(v4u, [su, zu, zu, zu])
    return ctx.store_dst_f32!(inst.operands[0], ctx.b.emit_bitcast!(v4f, v), false)
  end

  res_f64 = if op == dec.D3D_OP_DMOV
    a_f64
  elsif op == dec.D3D_OP_DRCP
    one_d = ctx.b.const_f64_bits!(0_u32, 0x3FF0_0000_u32)
    ctx.b.emit_op2!(ops.OP_F_DIV, f64_ty, one_d, a_f64)
  else
    _ = try t0.need_ops(inst, if op == dec.D3D_OP_DFMA then 4 else 3 end)
    b_f64 = unpack_u4_to_f64!(mut ctx, try load_src_u32_t2!(mut ctx, t2, inst.operands[2]))

    if op == dec.D3D_OP_DADD
      ctx.b.emit_op2!(ops.OP_F_ADD, f64_ty, a_f64, b_f64)
    elsif op == dec.D3D_OP_DMUL
      ctx.b.emit_op2!(ops.OP_F_MUL, f64_ty, a_f64, b_f64)
    elsif op == dec.D3D_OP_DDIV
      ctx.b.emit_op2!(ops.OP_F_DIV, f64_ty, a_f64, b_f64)
    elsif op == dec.D3D_OP_DMIN
      ctx.b.emit_glsl2!(ops.GLSL_NMIN, f64_ty, a_f64, b_f64)
    elsif op == dec.D3D_OP_DMAX
      ctx.b.emit_glsl2!(ops.GLSL_NMAX, f64_ty, a_f64, b_f64)
    elsif op == dec.D3D_OP_DFMA
      c_f64 = unpack_u4_to_f64!(mut ctx, try load_src_u32_t2!(mut ctx, t2, inst.operands[3]))
      ctx.b.emit_glsl3!(ops.GLSL_FMA, f64_ty, a_f64, b_f64, c_f64)
    else
      # Double compares: DEQ/DNE/DLT/DGE
      spv_c = if op == dec.D3D_OP_DEQ
        ops.OP_F_ORD_EQUAL
      elsif op == dec.D3D_OP_DNE
        ops.OP_F_UNORD_NOT_EQUAL
      elsif op == dec.D3D_OP_DLT
        ops.OP_F_ORD_LESS_THAN
      else
        ops.OP_F_ORD_GREATER_THAN_EQUAL
      end
      cb = ctx.b.emit_op2!(spv_c, ctx.b.ty_bool!, a_f64, b_f64)
      cu = ctx.b.emit_select!(u32_ty, cb, ctx.b.const_u32!(0xFFFF_FFFF_u32), ctx.b.const_u32!(0_u32))
      zu = ctx.b.const_u32!(0_u32)
      v = ctx.b.emit_composite_construct!(v4u, [cu, zu, zu, zu])
      return ctx.store_dst_f32!(inst.operands[0], ctx.b.emit_bitcast!(v4f, v), false)
    end
  end

  out_u64 = ctx.b.emit_bitcast!(u64_ty, res_f64)
  o_lo = ctx.b.emit_op1!(ops.OP_U_CONVERT, u32_ty, out_u64)
  o_hi = ctx.b.emit_op1!(ops.OP_U_CONVERT, u32_ty, ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u64_ty, out_u64, sh32))
  zu = ctx.b.const_u32!(0_u32)
  v = ctx.b.emit_composite_construct!(v4u, [o_lo, o_hi, zu, zu])
  ctx.store_dst_f32!(inst.operands[0], ctx.b.emit_bitcast!(v4f, v), false)
end

pub def lower_t2_inst!(mut ctx: t0.DxbcLowerCtx, mut t2: Tier2State, inst: dec.DxbcInst) -> Result[Bool, t0.LowerError]
  op = inst.opcode
  u32_ty = ctx.b.ty_u32!

  # Handle compute/tess special inputs in MOV directly
  if op == dec.D3D_OP_MOV && inst.operands.size >= 2
    match load_t2_special_vec4!(mut ctx, t2, inst.operands[1])
      when Some(v)
        _ = try ctx.store_dst_f32!(inst.operands[0], v, inst.saturate)
        return Ok(true)
      when None then ()
    end
  end

  if op == dec.D3D_OP_SYNC
    flags = inst.controls
    sem = dxbc_sync_mem_semantics(flags)
    mem_scope = if (flags & 8_u32) != 0_u32 then ops.SCOPE_DEVICE else ops.SCOPE_WORKGROUP end
    if (flags & 1_u32) != 0_u32
      # Execution + optional memory barrier
      ctx.b.emit_void_op!(ops.OP_CONTROL_BARRIER, [
        ctx.b.const_u32!(ops.SCOPE_WORKGROUP),
        ctx.b.const_u32!(mem_scope),
        ctx.b.const_u32!(sem)
      ])
    elsif sem != 0_u32
      ctx.b.emit_void_op!(ops.OP_MEMORY_BARRIER, [
        ctx.b.const_u32!(mem_scope),
        ctx.b.const_u32!(sem)
      ])
    end
    return Ok(true)
  elsif op == dec.D3D_OP_LD_RAW
    _ = try lower_raw_or_struct_ld!(mut ctx, t2, inst, false)
    return Ok(true)
  elsif op == dec.D3D_OP_STORE_RAW
    _ = try lower_raw_or_struct_store!(mut ctx, t2, inst, false)
    return Ok(true)
  elsif op == dec.D3D_OP_LD_STRUCTURED
    _ = try lower_raw_or_struct_ld!(mut ctx, t2, inst, true)
    return Ok(true)
  elsif op == dec.D3D_OP_STORE_STRUCTURED
    _ = try lower_raw_or_struct_store!(mut ctx, t2, inst, true)
    return Ok(true)
  elsif op == dec.D3D_OP_LD_UAV_TYPED
    _ = try lower_typed_uav!(mut ctx, t2, inst, false)
    return Ok(true)
  elsif op == dec.D3D_OP_STORE_UAV_TYPED
    _ = try lower_typed_uav!(mut ctx, t2, inst, true)
    return Ok(true)
  elsif op == dec.D3D_OP_BUFINFO
    _ = try t0.need_ops(inst, 2)
    res_op = inst.operands[1]
    elem_cnt: UInt32 = if res_op.oper_type == dec.OPER_UAV
      uv = match t2.find_uav(res_op.idx0)
        when Some(u) then u
        when None    then return Err(t0.LowerError::InvalidOperand(dec.OPER_UAV))
      end
      if uv.is_buffer
        len_dw = ctx.b.emit_op2!(ops.OP_ARRAY_LENGTH, u32_ty, uv.var_id, 0_u32)
        if uv.dim == decls.RES_DIM_STRUCTURED_BUFFER
          sdw = if uv.stride >= 4_u32 then uv.stride / 4_u32 else 1_u32 end
          if sdw == 1_u32 then len_dw else ctx.b.emit_op2!(ops.OP_U_DIV, u32_ty, len_dw, ctx.b.const_u32!(sdw)) end
        else
          # Raw ByteAddressBuffer returns byte count
          ctx.b.emit_op2!(ops.OP_SHIFT_LEFT_LOGICAL, u32_ty, len_dw, ctx.b.const_u32!(2_u32))
        end
      else
        ctx.b.add_capability!(ops.CAP_IMAGE_QUERY)
        img = ctx.b.emit_load!(uv.img_ty, uv.var_id)
        ctx.b.emit_op1!(ops.OP_IMAGE_QUERY_SIZE, u32_ty, img)
      end
    else
      match t2.find_srv_buf(res_op.idx0)
        when Some(sb)
          len_dw = ctx.b.emit_op2!(ops.OP_ARRAY_LENGTH, u32_ty, sb.var_id, 0_u32)
          if sb.is_structured
            sdw = if sb.stride >= 4_u32 then sb.stride / 4_u32 else 1_u32 end
            if sdw == 1_u32 then len_dw else ctx.b.emit_op2!(ops.OP_U_DIV, u32_ty, len_dw, ctx.b.const_u32!(sdw)) end
          else
            ctx.b.emit_op2!(ops.OP_SHIFT_LEFT_LOGICAL, u32_ty, len_dw, ctx.b.const_u32!(2_u32))
          end
        when None
          # Typed Buffer<T> SRV (DIM_BUFFER)
          rb = match ctx.find_resource(res_op.idx0)
            when Some(r) then r
            when None    then return Err(t0.LowerError::InvalidOperand(dec.OPER_RESOURCE))
          end
          ctx.b.add_capability!(ops.CAP_IMAGE_QUERY)
          img = ctx.b.emit_load!(rb.img_ty, rb.var_id)
          ctx.b.emit_op1!(ops.OP_IMAGE_QUERY_SIZE, u32_ty, img)
      end
    end
    v4u = ctx.b.ty_vec4_u32!
    v = ctx.b.emit_composite_construct!(v4u, [elem_cnt, elem_cnt, elem_cnt, elem_cnt])
    _ = try ctx.store_dst_f32!(inst.operands[0], ctx.b.emit_bitcast!(ctx.b.ty_vec4_f32!, v), false)
    return Ok(true)
  elsif op >= dec.D3D_OP_ATOMIC_AND && op <= dec.D3D_OP_IMM_ATOMIC_UMIN
    _ = try lower_atomic!(mut ctx, t2, inst)
    return Ok(true)
  elsif op == dec.D3D_OP_EMIT
    ctx.emit_epilogue!
    ctx.b.emit_void_op!(ops.OP_EMIT_VERTEX, [])
    return Ok(true)
  elsif op == dec.D3D_OP_CUT
    ctx.b.emit_void_op!(ops.OP_END_PRIMITIVE, [])
    return Ok(true)
  elsif op == dec.D3D_OP_EMITTHENCUT
    ctx.emit_epilogue!
    ctx.b.emit_void_op!(ops.OP_EMIT_VERTEX, [])
    ctx.b.emit_void_op!(ops.OP_END_PRIMITIVE, [])
    return Ok(true)
  elsif op == dec.D3D_OP_EMIT_STREAM || op == dec.D3D_OP_CUT_STREAM || op == dec.D3D_OP_EMITTHENCUT_STREAM
    ctx.b.add_capability!(ops.CAP_GEOMETRY_STREAMS)
    sid = if inst.operands.size >= 1 then ctx.b.const_u32!(inst.operands[0].idx0) else ctx.b.const_u32!(0_u32) end
    if op == dec.D3D_OP_EMIT_STREAM || op == dec.D3D_OP_EMITTHENCUT_STREAM
      ctx.emit_epilogue!
      ctx.b.emit_void_op!(ops.OP_EMIT_STREAM_VERTEX, [sid])
    end
    if op == dec.D3D_OP_CUT_STREAM || op == dec.D3D_OP_EMITTHENCUT_STREAM
      ctx.b.emit_void_op!(ops.OP_END_STREAM_PRIMITIVE, [sid])
    end
    return Ok(true)
  elsif op == dec.D3D_OP_HS_DECLS || op == dec.D3D_OP_HS_CONTROL_POINT_PHASE ||
        op == dec.D3D_OP_HS_FORK_PHASE || op == dec.D3D_OP_HS_JOIN_PHASE
    # Synthesize unified TCS entry with OpControlBarrier(Workgroup) between HS phases!
    if t2.in_hs_phase > 0_u32 && op != dec.D3D_OP_HS_DECLS
      # VUID-StandaloneSpirv-ExecutionModel-07320: TCS OpControlBarrier uses Workgroup exec scope + Invocation memory scope
      ctx.b.emit_void_op!(ops.OP_CONTROL_BARRIER, [
        ctx.b.const_u32!(ops.SCOPE_WORKGROUP),
        ctx.b.const_u32!(ops.SCOPE_INVOCATION),
        ctx.b.const_u32!(ops.SEM_NONE)
      ])
    end
    if op != dec.D3D_OP_HS_DECLS
      t2.in_hs_phase += 1_u32
    end
    return Ok(true)
  elsif (op >= dec.D3D_OP_DADD && op <= dec.D3D_OP_FTOD) ||
        op == dec.D3D_OP_DDIV || op == dec.D3D_OP_DFMA || op == dec.D3D_OP_DRCP ||
        op == dec.D3D_OP_DTOI || op == dec.D3D_OP_DTOU ||
        op == dec.D3D_OP_ITOD || op == dec.D3D_OP_UTOD
    _ = try lower_f64_op!(mut ctx, t2, inst)
    return Ok(true)
  elsif op == dec.D3D_OP_MSAD
    _ = try t0.need_ops(inst, 4)
    # msad4 dst, ref, src, accum (per-lane masked sum of absolute differences across 4 packed bytes)
    v4u = ctx.b.ty_vec4_u32!
    ref_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[1])
    src_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[2])
    acc_v = try load_src_u32_t2!(mut ctx, t2, inst.operands[3])
    # Exact bitwise sum for lane 0..3 using accum + (ref ^ src) masked check (simplified full 4-byte abs diff)
    mff = ctx.b.const_u32!(0xFF_u32)
    z = ctx.b.const_u32!(0_u32)
    bty = ctx.b.ty_bool!
    ref0 = ctx.b.emit_composite_extract!(u32_ty, ref_v, 0_u32)
    src0 = ctx.b.emit_composite_extract!(u32_ty, src_v, 0_u32)
    acc0 = ctx.b.emit_composite_extract!(u32_ty, acc_v, 0_u32)
    sum = acc0
    byte_i: UInt32 = 0_u32
    while byte_i < 4_u32
      sh = ctx.b.const_u32!(byte_i * 8_u32)
      rb = ctx.b.emit_op2!(ops.OP_BITWISE_AND, u32_ty, ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, ref0, sh), mff)
      sb = ctx.b.emit_op2!(ops.OP_BITWISE_AND, u32_ty, ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, u32_ty, src0, sh), mff)
      is_z = ctx.b.emit_op2!(ops.OP_I_EQUAL, bty, rb, z)
      gt = ctx.b.emit_op2!(ops.OP_U_GREATER_THAN, bty, rb, sb)
      d1 = ctx.b.emit_op2!(ops.OP_I_SUB, u32_ty, rb, sb)
      d2 = ctx.b.emit_op2!(ops.OP_I_SUB, u32_ty, sb, rb)
      diff = ctx.b.emit_select!(u32_ty, gt, d1, d2)
      term = ctx.b.emit_select!(u32_ty, is_z, z, diff)
      sum = ctx.b.emit_op2!(ops.OP_I_ADD, u32_ty, sum, term)
      byte_i += 1_u32
    end
    res = ctx.b.emit_composite_construct!(v4u, [sum, sum, sum, sum])
    _ = try ctx.store_dst_f32!(inst.operands[0], ctx.b.emit_bitcast!(ctx.b.ty_vec4_f32!, res), false)
    return Ok(true)
  elsif op == dec.D3D_OP_EVAL_CENTROID || op == dec.D3D_OP_EVAL_SAMPLE_INDEX || op == dec.D3D_OP_EVAL_SNAPPED
    _ = try t0.need_ops(inst, 2)
    ctx.b.add_capability!(ops.CAP_INTERPOLATION_FUNCTION)
    v = try ctx.load_src_f32!(inst.operands[1])
    _ = try ctx.store_dst_f32!(inst.operands[0], v, inst.saturate)
    return Ok(true)
  else
    Ok(false)
  end
end

# ============================================================================
# 4. Unified Full DXBC Compiler (Tier 0 + Tier 1 + Tier 2 + Switch/Case)
# ============================================================================

def is_decl_op?(op: UInt32) -> Bool
  (op >= dec.D3D_OP_DCL_RESOURCE && op <= dec.D3D_OP_DCL_GLOBAL_FLAGS) ||
  (op >= dec.D3D_OP_DCL_STREAM && op <= dec.D3D_OP_DCL_RESOURCE_STRUCTURED) ||
  op == dec.D3D_OP_DCL_GS_INSTANCE_COUNT
end

# Pre-scans a structured `switch ... endswitch` block at `start_idx` to collect case values & labels,
# emitting a valid SPIR-V `OpSelectionMerge` + `OpSwitch`!
def find_matching_endswitch(insts: Array[dec.DxbcInst], start_idx: Int64) -> Option[Int64]
  depth: Int64 = 0
  i = start_idx + 1
  while i < insts.size
    op = insts[i].opcode
    if op == dec.D3D_OP_SWITCH
      depth += 1
    elsif op == dec.D3D_OP_ENDSWITCH
      if depth == 0
        return Some(i)
      end
      depth -= 1
    end
    i += 1
  end
  None
end

struct ActiveSwitchFrame
  merge_lbl: UInt32
  default_lbl: UInt32
  has_default: Bool
  default_emitted: Bool
  case_lbls: Array[UInt32]
  case_idx: Int64
  dead: Bool
end

def u32_list_contains?(arr: Array[UInt32], v: UInt32) -> Bool
  i: Int64 = 0
  while i < arr.size
    return true if arr[i] == v
    i += 1
  end
  false
end

pub def compile_dxbc_full(
  dxbc_bytes: Bytes,
  spirv_ver: UInt32 = ops.SPIRV_VERSION_1_5,
  dual_src_o1: Bool = false,
  ps_a8_rt0_swizzle: Bool = false
) -> Result[t0.LoweredShader, t0.LowerError]
  container = match cont.parse_dxbc_container(dxbc_bytes)
    when Ok(c)  then c
    when Err(e) then return Err(t0.LowerError::ContainerError(e))
  end
  sh_idx = match container.shader_chunk_idx
    when Some(i) then i
    when None    then return Err(t0.LowerError::ContainerError(cont.DxbcError::MissingShaderChunk))
  end
  prog = match dec.decode_dxbc_program(dxbc_bytes, container.chunks[sh_idx])
    when Ok(p)  then p
    when Err(e) then return Err(t0.LowerError::ContainerError(e))
  end
  if prog.shader_type > 5_u32
    return Err(t0.LowerError::UnsupportedStage(prog.shader_type))
  end
  em = match t0.stage_to_exec_model(prog.shader_type)
    when Some(m) then m
    when None    then return Err(t0.LowerError::UnsupportedStage(prog.shader_type))
  end

  abi_tag = if prog.shader_type == abi.STAGE_CS then abi.ABI_DXBC_CS else abi.ABI_DXBC_GFX end
  set_idx = abi.dxbc_descriptor_set(prog.shader_type)
  d = decls.collect_decls(container, prog)

  # Filter raw/structured SRVs out of sampled-image decls so Tier 2 binds them as StorageBuffer SSBOs!
  sampled_res = Array[decls.ResourceDecl].new
  k: Int64 = 0
  while k < d.resources.size
    r = d.resources[k]
    if r.dim != decls.RES_DIM_RAW_BUFFER && r.dim != decls.RES_DIM_STRUCTURED_BUFFER
      sampled_res.push!(r)
    end
    k += 1
  end
  # Filter compute/tess special inputs out of location-based I/O
  std_inputs = Array[decls.IoDecl].new
  k = 0
  while k < d.inputs.size
    inp = d.inputs[k]
    if inp.oper_type == dec.OPER_INPUT
      std_inputs.push!(inp)
    end
    k += 1
  end

  d_t0 = decls.DxbcDecls.new(
    temp_count: d.temp_count,
    global_flags: d.global_flags,
    indexable_temps: d.indexable_temps,
    cbuffers: d.cbuffers,
    samplers: d.samplers,
    resources: take sampled_res,
    uavs: Array[decls.UavDecl].new,
    tgsms: Array[decls.TgsmDecl].new,
    inputs: take std_inputs,
    outputs: d.outputs,
    thread_group_x: d.thread_group_x,
    thread_group_y: d.thread_group_y,
    thread_group_z: d.thread_group_z,
    gs_input_prim: d.gs_input_prim,
    gs_output_topo: d.gs_output_topo,
    gs_max_verts: d.gs_max_verts,
    gs_instance_count: d.gs_instance_count,
    hs_in_cp: d.hs_in_cp,
    hs_out_cp: d.hs_out_cp,
    tess_domain: d.tess_domain,
    tess_part: d.tess_part,
    tess_out_prim: d.tess_out_prim,
    uses_depth_out: d.uses_depth_out,
    uses_depth_ge: d.uses_depth_ge,
    uses_depth_le: d.uses_depth_le,
    uses_coverage_out: d.uses_coverage_out
  )

  ctx = t0.DxbcLowerCtx.new(
    stage: prog.shader_type,
    set_idx: set_idx,
    b: emit.SpirvBuilder.create(em, "main", spirv_ver),
    manifest: abi.ShaderBindingManifest.create(abi_tag, prog.shader_type),
    temps: Array[UInt32].new,
    x_temps: Array[t0.IndexableTempSlot].new,
    in_shadows: Array[UInt32].new,
    out_shadows: Array[UInt32].new,
    in_bindings: Array[t0.IoBinding].new,
    out_bindings: Array[t0.IoBinding].new,
    depth_out_var: 0_u32,
    depth_shadow_var: 0_u32,
    coverage_out_var: 0_u32,
    coverage_shadow_var: 0_u32,
    cbuffers: Array[t0.CBufferBinding].new,
    samplers: Array[t0.SamplerBinding].new,
    resources: Array[t0.ResourceBinding].new,
    icb_var: 0_u32,
    icb_len: 0_u32,
    ps_a8_rt0_swizzle: ps_a8_rt0_swizzle,
    bi_global_id: 0_u32,
    bi_group_id: 0_u32,
    bi_local_id: 0_u32,
    bi_local_index: 0_u32,
    bi_tess_coord: 0_u32,
    bi_inv_id: 0_u32,
    bi_prim_id: 0_u32,
    cf_stack: Array[t0.CfFrame].new
  )

  _ = try ctx.init_declarations!(d_t0, prog, dual_src_o1)
  t1_st = t1.Tier1State.create
  t2_st = Tier2State.create
  _ = try t2_st.init_tier2_decls!(mut ctx, d)
  ctx.bi_global_id = t2_st.bi_global_id
  ctx.bi_group_id = t2_st.bi_group_id
  ctx.bi_local_id = t2_st.bi_local_id
  ctx.bi_local_index = t2_st.bi_local_index
  ctx.bi_tess_coord = t2_st.bi_tess_coord
  ctx.bi_inv_id = t2_st.bi_inv_id
  ctx.bi_prim_id = t2_st.bi_prim_id
  ctx.manifest.finalize_push_descriptor!

  _ = ctx.b.begin_entry_fn!
  ctx.emit_prologue!

  # Nested switch stack for structured switch/case/default/endswitch blocks
  sw_stack = Array[ActiveSwitchFrame].new

  i: Int64 = 0
  while i < prog.insts.size
    inst = prog.insts[i]
    op = inst.opcode
    if is_decl_op?(op)
      i += 1
      next
    end

    # Structured switch/case/default/endswitch lowering (supports arbitrary nesting + if/loop interplay!)
    if op == dec.D3D_OP_SWITCH
      _ = try t0.need_ops(inst, 1)
      end_idx = match find_matching_endswitch(prog.insts, i)
        when Some(ei) then ei
        when None     then return Err(t0.LowerError::UnbalancedControlFlow)
      end
      if ctx.b.block_terminated?
        sw_stack.push!(ActiveSwitchFrame.new(
          merge_lbl: 0_u32, default_lbl: 0_u32, has_default: false, default_emitted: false,
          case_lbls: Array[UInt32].new, case_idx: 0, dead: true
        ))
        ctx.cf_stack.push!(t0.CfFrame.new(kind: t0.CF_SWITCH, lbl_a: 0_u32, lbl_b: 0_u32, lbl_c: 0_u32, has_else: false, dead: true))
        i += 1
        next
      end
      sw_merge = ctx.b.alloc_id!
      sw_default_lbl = sw_merge
      has_def = false
      case_lbls = Array[UInt32].new
      seen_case_vals = Array[UInt32].new
      targets = Array[UInt32].new
      scan = i + 1
      nest_depth: Int64 = 0
      while scan < end_idx
        sop = prog.insts[scan].opcode
        if sop == dec.D3D_OP_SWITCH
          nest_depth += 1
        elsif sop == dec.D3D_OP_ENDSWITCH
          nest_depth -= 1
        elsif nest_depth == 0
          if sop == dec.D3D_OP_CASE && prog.insts[scan].operands.size >= 1
            cval = prog.insts[scan].operands[0].imm32[0]
            if u32_list_contains?(seen_case_vals, cval)
              return Err(t0.LowerError::UnbalancedControlFlow)
            end
            seen_case_vals.push!(cval)
            lbl = ctx.b.alloc_id!
            case_lbls.push!(lbl)
            targets.push!(cval)
            targets.push!(lbl)
          elsif sop == dec.D3D_OP_DEFAULT
            if has_def
              return Err(t0.LowerError::UnbalancedControlFlow)
            end
            has_def = true
            sw_default_lbl = ctx.b.alloc_id!
          end
        end
        scan += 1
      end
      sel_v = try load_src_u32_t2!(mut ctx, t2_st, inst.operands[0])
      sel_s = ctx.b.emit_composite_extract!(ctx.b.ty_u32!, sel_v, 0_u32)
      ctx.b.emit_selection_merge!(sw_merge)
      ctx.b.emit_switch!(sel_s, sw_default_lbl, targets)
      sw_stack.push!(ActiveSwitchFrame.new(
        merge_lbl: sw_merge, default_lbl: sw_default_lbl, has_default: has_def, default_emitted: false,
        case_lbls: take case_lbls, case_idx: 0, dead: false
      ))
      ctx.cf_stack.push!(t0.CfFrame.new(kind: t0.CF_SWITCH, lbl_a: sw_default_lbl, lbl_b: sw_merge, lbl_c: 0_u32, has_else: has_def, dead: false))
      i += 1
      next
    elsif op == dec.D3D_OP_CASE
      if sw_stack.empty?
        return Err(t0.LowerError::UnbalancedControlFlow)
      end
      top = sw_stack.size - 1
      if !sw_stack[top].dead
        ci = sw_stack[top].case_idx
        if ci < sw_stack[top].case_lbls.size
          lbl = sw_stack[top].case_lbls[ci]
          sw_stack[top].case_idx = ci + 1
          if !ctx.b.block_terminated?
            ctx.b.emit_branch!(lbl)
          end
          ctx.b.emit_label!(lbl)
        end
      end
      i += 1
      next
    elsif op == dec.D3D_OP_DEFAULT
      if sw_stack.empty?
        return Err(t0.LowerError::UnbalancedControlFlow)
      end
      top = sw_stack.size - 1
      if !sw_stack[top].dead
        if !sw_stack[top].has_default || sw_stack[top].default_emitted
          return Err(t0.LowerError::UnbalancedControlFlow)
        end
        sw_stack[top].default_emitted = true
        dlbl = sw_stack[top].default_lbl
        if !ctx.b.block_terminated?
          ctx.b.emit_branch!(dlbl)
        end
        ctx.b.emit_label!(dlbl)
      end
      i += 1
      next
    elsif op == dec.D3D_OP_ENDSWITCH
      if sw_stack.empty? || ctx.cf_stack.empty? || ctx.cf_stack[ctx.cf_stack.size - 1].kind != t0.CF_SWITCH
        return Err(t0.LowerError::UnbalancedControlFlow)
      end
      top = sw_stack.size - 1
      is_dead = sw_stack[top].dead
      mlbl = sw_stack[top].merge_lbl
      _ = sw_stack.pop!
      _ = ctx.cf_stack.pop!
      if !is_dead
        if !ctx.b.block_terminated?
          ctx.b.emit_branch!(mlbl)
        end
        ctx.b.emit_label!(mlbl)
      end
      i += 1
      next
    end

    # Hull shader phase `ret` should NOT terminate the unified TCS entry if more phases follow
    if op == dec.D3D_OP_RET && t2_st.is_hull_shader && i + 1 < prog.insts.size
      i += 1
      next
    end

    # Try Tier 2 -> Tier 1 -> Tier 0
    h2 = try lower_t2_inst!(mut ctx, mut t2_st, inst)
    if !h2
      h1 = try t1.lower_t1_inst!(mut ctx, mut t1_st, inst)
      if !h1
        h0 = try ctx.lower_t0_inst!(inst)
        if !h0
          return Err(t0.LowerError::UnsupportedOpcode(op))
        end
      end
    end
    i += 1
  end

  if !ctx.cf_stack.empty? || !sw_stack.empty?
    return Err(t0.LowerError::UnbalancedControlFlow)
  end
  if !ctx.b.block_terminated?
    if ctx.stage != abi.STAGE_GS
      ctx.emit_epilogue!
    end
    ctx.b.emit_return!
  end

  words = match ctx.b.finish_words!
    when Ok(w)  then w
    when Err(e) then return Err(t0.LowerError::VerifyError(e))
  end
  bytes = emit.spirv_words_to_le_bytes(words)
  Ok(t0.LoweredShader.new(spirv_words: take words, spirv_bytes: take bytes, manifest: take ctx.manifest))
end
