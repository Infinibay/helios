# Helios Shader Compiler — DXBC Tier 1 Lowering (Chromium / ANGLE / WebGL2 / Skia)
# Owns:    Integer ALU (incl. 2-dest imul/umul/udiv-by-zero-guard, & 31 shifts, uaddc/usubb),
#          integer compares, bitops (bfi/ibfe/ubfe/bfrev/countbits/firstbit_*),
#          transcendentals (sincos/log2/exp2/round_*/frc), conversions (f32<->i/u/f16),
#          derivatives (coarse/fine), extended texture/query ops, switch/case, x#[] indexable temps
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs), Logical SPIR-V 1.5/1.6 ONLY

module HeliosShaderDxbcLowerT1

import spirv_ops as ops
import spirv_emit as emit
import binding_abi as abi
import dxbc_container as cont
import dxbc_decode as dec
import dxbc_decls as decls
import dxbc_lower_t0 as t0

# ============================================================================
# 1. Formally Verified Tier-1 Bitwise & Shift Mask Kernels (<60 LOC each)
# ============================================================================

# D3D11 requires shift counts masked to 5 bits (`& 31`).
pub verified total def dxbc_shift_mask31(raw_shift: UInt32) -> res: UInt32
  ensures res == (raw_shift & 31_u32)
  ensures res < 32_u32

  raw_shift & 31_u32
end

# D3D11 udiv returns 0xFFFFFFFF for both quotient and remainder when divisor == 0.
pub verified total def dxbc_safe_udiv_divisor(d: UInt32) -> res: UInt32
  ensures res >= 1_u32
  ensures (d == 0_u32 ==> res == 1_u32)
  ensures (d != 0_u32 ==> res == d)

  if d == 0_u32 then 1_u32 else d end
end

pub verified total def dxbc_udiv_quot_spec(a: UInt32, b: UInt32) -> res: UInt32
  ensures (b == 0_u32 ==> res == 0xFFFF_FFFF_u32)
  ensures (b != 0_u32 ==> res == a / b)

  if b == 0_u32
    0xFFFF_FFFF_u32
  else
    a / b
  end
end

# SPIR-V OpImageQueryLod takes a non-arrayed coordinate (1 for 1D, 2 for 2D, 3 for 3D/Cube).
pub verified total def dxbc_lod_coord_count(spv_dim: UInt32) -> res: UInt32
  ensures res >= 1_u32 && res <= 3_u32
  ensures (spv_dim == 0_u32 ==> res == 1_u32)
  ensures (spv_dim == 1_u32 ==> res == 2_u32)

  if spv_dim == ops.DIM_1D
    1_u32
  elsif spv_dim == ops.DIM_2D
    2_u32
  else
    3_u32
  end
end

# Masks MSAA sample index into the 16-entry standard D3D11 sample-position LUT.
pub verified total def dxbc_samplepos_lut_index(sample_idx: UInt32) -> res: UInt32
  ensures res == (sample_idx & 15_u32)
  ensures res < 16_u32

  sample_idx & 15_u32
end

# ============================================================================
# 2. Tier-1 Extended Lowering State (Indexable Temps x#[], Switch CFG, Precise)
# ============================================================================

pub struct IndexableTempSlot
  reg_idx: UInt32
  var_id: UInt32
  elem_count: UInt32
end

pub struct SwitchFrame
  sel_id: UInt32
  merge_lbl: UInt32
  default_lbl: UInt32
  has_default: Bool
  case_values: Array[UInt32]
  case_labels: Array[UInt32]
  body_blocks: Array[Array[UInt32]]  # Pre-scanned for structured OpSwitch emission
end

pub struct Tier1State
  x_temps: Array[IndexableTempSlot]
  switch_merge_stack: Array[UInt32]
  in_switch: Bool
end

impl Tier1State
  pub def create -> Tier1State
    Tier1State.new(
      x_temps: Array[IndexableTempSlot].new,
      switch_merge_stack: Array[UInt32].new,
      in_switch: false
    )
  end

  pub def init_indexable_temps!(mut b: emit.SpirvBuilder, d: decls.DxbcDecls)
    v4f = b.ty_vec4_f32!
    i: Int64 = 0
    while i < d.indexable_temps.size
      xt = d.indexable_temps[i]
      ec = if xt.elem_count == 0_u32 then 1_u32 else xt.elem_count end
      arr_ty = b.ty_array!(v4f, ec, 0_u32)
      zero = b.const_null!(arr_ty)
      var_id = b.add_local_var!(arr_ty, zero)
      @x_temps.push!(IndexableTempSlot.new(reg_idx: xt.reg_idx, var_id: var_id, elem_count: ec))
      i += 1
    end
  end

  pub def find_x_temp(reg_idx: UInt32) -> Option[IndexableTempSlot]
    i: Int64 = 0
    while i < @x_temps.size
      return Some(@x_temps[i]) if @x_temps[i].reg_idx == reg_idx
      i += 1
    end
    None
  end
end

# ============================================================================
# 3. Helper Builders for Integer / Bitwise / Extended Ops
# ============================================================================

def load_src_u32!(mut ctx: t0.DxbcLowerCtx, op: dec.DxbcOperand) -> Result[UInt32, t0.LowerError]
  v4u = ctx.b.ty_vec4_u32!
  raw = try ctx.load_raw_vec4!(op)
  swiz = if op.oper_type == dec.OPER_IMMEDIATE32 ||
            (op.swizzle[0] == 0_u32 && op.swizzle[1] == 1_u32 && op.swizzle[2] == 2_u32 && op.swizzle[3] == 3_u32)
    raw
  else
    ctx.b.emit_vector_shuffle!(ctx.b.ty_vec4_f32!, raw, raw, [op.swizzle[0], op.swizzle[1], op.swizzle[2], op.swizzle[3]])
  end
  Ok(ctx.b.emit_bitcast!(v4u, swiz))
end

def load_src_i32!(mut ctx: t0.DxbcLowerCtx, op: dec.DxbcOperand) -> Result[UInt32, t0.LowerError]
  v4i = ctx.b.ty_vec4_i32!
  u = try load_src_u32!(mut ctx, op)
  res = ctx.b.emit_bitcast!(v4i, u)
  if op.modifier == dec.MOD_NEG
    res = ctx.b.emit_op1!(ops.OP_S_NEGATE, v4i, res)
  elsif op.modifier == dec.MOD_ABS
    res = ctx.b.emit_glsl1!(ops.GLSL_SABS, v4i, res)
  elsif op.modifier == dec.MOD_ABS_NEG
    ab = ctx.b.emit_glsl1!(ops.GLSL_SABS, v4i, res)
    res = ctx.b.emit_op1!(ops.OP_S_NEGATE, v4i, ab)
  end
  Ok(res)
end

def store_dst_bits!(mut ctx: t0.DxbcLowerCtx, dst: dec.DxbcOperand, val_bits: UInt32) -> Result[Unit, t0.LowerError]
  return Ok(Unit) if dst.oper_type == dec.OPER_NULL
  v4f = ctx.b.ty_vec4_f32!
  as_f = ctx.b.emit_bitcast!(v4f, val_bits)
  ctx.store_dst_f32!(dst, as_f, false)
end

def emit_vec4_u32_const!(mut b: emit.SpirvBuilder, v: UInt32) -> UInt32
  c = b.const_u32!(v)
  b.const_composite!(b.ty_vec4_u32!, [c, c, c, c])
end

def emit_vec4_i32_const!(mut b: emit.SpirvBuilder, v: UInt32) -> UInt32
  c = b.const_i32!(v)
  b.const_composite!(b.ty_vec4_i32!, [c, c, c, c])
end

def emit_cmp_to_mask!(mut ctx: t0.DxbcLowerCtx, dst: dec.DxbcOperand, cmp_b: UInt32) -> Result[Unit, t0.LowerError]
  v4u = ctx.b.ty_vec4_u32!
  t4 = emit_vec4_u32_const!(mut ctx.b, 0xFFFF_FFFF_u32)
  f4 = emit_vec4_u32_const!(mut ctx.b, 0_u32)
  res = ctx.b.emit_select!(v4u, cmp_b, t4, f4)
  store_dst_bits!(mut ctx, dst, res)
end

# ============================================================================
# 4. Tier-1 Instruction Lowering Dispatcher
# ============================================================================

pub def lower_t1_inst!(mut ctx: t0.DxbcLowerCtx, mut t1: Tier1State, inst: dec.DxbcInst) -> Result[Bool, t0.LowerError]
  op = inst.opcode
  v4f = ctx.b.ty_vec4_f32!
  v4u = ctx.b.ty_vec4_u32!
  v4i = ctx.b.ty_vec4_i32!
  v4b = ctx.b.ty_vec4_bool!
  f32_ty = ctx.b.ty_f32!
  u32_ty = ctx.b.ty_u32!
  i32_ty = ctx.b.ty_i32!

  # Note: OPER_INDEXABLE_TEMP (x#[]) is handled directly in DxbcLowerCtx.load_raw_vec4! / store_dst_f32!
  # so every Tier 0/1/2 instruction automatically supports x#[] with swizzles, abs/neg, masks & saturate.

  # --- Integer ALU ---
  if op == dec.D3D_OP_IADD
    _ = try t0.need_ops(inst, 3)
    a = try load_src_i32!(mut ctx, inst.operands[1])
    bv = try load_src_i32!(mut ctx, inst.operands[2])
    r = ctx.b.emit_op2!(ops.OP_I_ADD, v4i, a, bv)
    if inst.precise_mask != 0_u32 then ctx.b.decorate!(r, ops.DEC_NO_CONTRACTION) end
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_INEG
    _ = try t0.need_ops(inst, 2)
    a = try load_src_i32!(mut ctx, inst.operands[1])
    r = ctx.b.emit_op1!(ops.OP_S_NEGATE, v4i, a)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_IMIN
    _ = try t0.need_ops(inst, 3)
    a = try load_src_i32!(mut ctx, inst.operands[1])
    bv = try load_src_i32!(mut ctx, inst.operands[2])
    r = ctx.b.emit_glsl2!(ops.GLSL_SMIN, v4i, a, bv)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_IMAX
    _ = try t0.need_ops(inst, 3)
    a = try load_src_i32!(mut ctx, inst.operands[1])
    bv = try load_src_i32!(mut ctx, inst.operands[2])
    r = ctx.b.emit_glsl2!(ops.GLSL_SMAX, v4i, a, bv)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_UMIN
    _ = try t0.need_ops(inst, 3)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    bv = try load_src_u32!(mut ctx, inst.operands[2])
    r = ctx.b.emit_glsl2!(ops.GLSL_UMIN, v4u, a, bv)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_UMAX
    _ = try t0.need_ops(inst, 3)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    bv = try load_src_u32!(mut ctx, inst.operands[2])
    r = ctx.b.emit_glsl2!(ops.GLSL_UMAX, v4u, a, bv)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_IMAD
    _ = try t0.need_ops(inst, 4)
    a = try load_src_i32!(mut ctx, inst.operands[1])
    bv = try load_src_i32!(mut ctx, inst.operands[2])
    c = try load_src_i32!(mut ctx, inst.operands[3])
    p = ctx.b.emit_op2!(ops.OP_I_MUL, v4i, a, bv)
    r = ctx.b.emit_op2!(ops.OP_I_ADD, v4i, p, c)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_UMAD
    _ = try t0.need_ops(inst, 4)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    bv = try load_src_u32!(mut ctx, inst.operands[2])
    c = try load_src_u32!(mut ctx, inst.operands[3])
    p = ctx.b.emit_op2!(ops.OP_I_MUL, v4u, a, bv)
    r = ctx.b.emit_op2!(ops.OP_I_ADD, v4u, p, c)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_IMUL || op == dec.D3D_OP_UMUL
    _ = try t0.need_ops(inst, 4)
    # 2-dest nullable: dst_hi, dst_lo, a, b
    is_signed = op == dec.D3D_OP_IMUL
    vty = if is_signed then v4i else v4u end
    a = if is_signed then try load_src_i32!(mut ctx, inst.operands[2]) else try load_src_u32!(mut ctx, inst.operands[2]) end
    bv = if is_signed then try load_src_i32!(mut ctx, inst.operands[3]) else try load_src_u32!(mut ctx, inst.operands[3]) end
    st_ty = ctx.b.ty_struct!([vty, vty])
    ext_op = if is_signed then ops.OP_S_MUL_EXTENDED else ops.OP_U_MUL_EXTENDED end
    pair = ctx.b.emit_op2!(ext_op, st_ty, a, bv)
    lo = ctx.b.emit_composite_extract!(vty, pair, 0_u32)
    hi = ctx.b.emit_composite_extract!(vty, pair, 1_u32)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], hi)
    _ = try store_dst_bits!(mut ctx, inst.operands[1], lo)
    return Ok(true)
  elsif op == dec.D3D_OP_UDIV
    _ = try t0.need_ops(inst, 4)
    # 2-dest nullable with div-by-zero -> 0xFFFFFFFF guard!
    a = try load_src_u32!(mut ctx, inst.operands[2])
    bv = try load_src_u32!(mut ctx, inst.operands[3])
    z4 = emit_vec4_u32_const!(mut ctx.b, 0_u32)
    one4 = emit_vec4_u32_const!(mut ctx.b, 1_u32)
    ff4 = emit_vec4_u32_const!(mut ctx.b, 0xFFFF_FFFF_u32)
    is_zero = ctx.b.emit_op2!(ops.OP_I_EQUAL, v4b, bv, z4)
    safe_b = ctx.b.emit_select!(v4u, is_zero, one4, bv)
    raw_q = ctx.b.emit_op2!(ops.OP_U_DIV, v4u, a, safe_b)
    raw_r = ctx.b.emit_op2!(ops.OP_U_MOD, v4u, a, safe_b)
    q = ctx.b.emit_select!(v4u, is_zero, ff4, raw_q)
    rm = ctx.b.emit_select!(v4u, is_zero, ff4, raw_r)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], q)
    _ = try store_dst_bits!(mut ctx, inst.operands[1], rm)
    return Ok(true)
  elsif op == dec.D3D_OP_UADDC || op == dec.D3D_OP_USUBB
    _ = try t0.need_ops(inst, 4)
    # 2-dest: dst_val, dst_carry_or_borrow, a, b
    a = try load_src_u32!(mut ctx, inst.operands[2])
    bv = try load_src_u32!(mut ctx, inst.operands[3])
    st_ty = ctx.b.ty_struct!([v4u, v4u])
    spv_op = if op == dec.D3D_OP_UADDC then ops.OP_I_ADD_CARRY else ops.OP_I_SUB_BORROW end
    pair = ctx.b.emit_op2!(spv_op, st_ty, a, bv)
    val = ctx.b.emit_composite_extract!(v4u, pair, 0_u32)
    cb = ctx.b.emit_composite_extract!(v4u, pair, 1_u32)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], val)
    _ = try store_dst_bits!(mut ctx, inst.operands[1], cb)
    return Ok(true)
  elsif op == dec.D3D_OP_ISHL || op == dec.D3D_OP_ISHR || op == dec.D3D_OP_USHR
    _ = try t0.need_ops(inst, 3)
    # Strict D3D11 `& 31` shift mask!
    m31 = emit_vec4_u32_const!(mut ctx.b, 31_u32)
    sh_raw = try load_src_u32!(mut ctx, inst.operands[2])
    sh = ctx.b.emit_op2!(ops.OP_BITWISE_AND, v4u, sh_raw, m31)
    if op == dec.D3D_OP_ISHR
      a = try load_src_i32!(mut ctx, inst.operands[1])
      r = ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_ARITHMETIC, v4i, a, sh)
      _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    elsif op == dec.D3D_OP_ISHL
      a = try load_src_u32!(mut ctx, inst.operands[1])
      r = ctx.b.emit_op2!(ops.OP_SHIFT_LEFT_LOGICAL, v4u, a, sh)
      _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    else
      a = try load_src_u32!(mut ctx, inst.operands[1])
      r = ctx.b.emit_op2!(ops.OP_SHIFT_RIGHT_LOGICAL, v4u, a, sh)
      _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    end
    return Ok(true)

  # --- Integer Compares ---
  elsif op == dec.D3D_OP_IEQ
    _ = try t0.need_ops(inst, 3)
    a = try load_src_i32!(mut ctx, inst.operands[1])
    bv = try load_src_i32!(mut ctx, inst.operands[2])
    cmp = ctx.b.emit_op2!(ops.OP_I_EQUAL, v4b, a, bv)
    _ = try emit_cmp_to_mask!(mut ctx, inst.operands[0], cmp)
    return Ok(true)
  elsif op == dec.D3D_OP_INE
    _ = try t0.need_ops(inst, 3)
    a = try load_src_i32!(mut ctx, inst.operands[1])
    bv = try load_src_i32!(mut ctx, inst.operands[2])
    cmp = ctx.b.emit_op2!(ops.OP_I_NOT_EQUAL, v4b, a, bv)
    _ = try emit_cmp_to_mask!(mut ctx, inst.operands[0], cmp)
    return Ok(true)
  elsif op == dec.D3D_OP_ILT
    _ = try t0.need_ops(inst, 3)
    a = try load_src_i32!(mut ctx, inst.operands[1])
    bv = try load_src_i32!(mut ctx, inst.operands[2])
    cmp = ctx.b.emit_op2!(ops.OP_S_LESS_THAN, v4b, a, bv)
    _ = try emit_cmp_to_mask!(mut ctx, inst.operands[0], cmp)
    return Ok(true)
  elsif op == dec.D3D_OP_IGE
    _ = try t0.need_ops(inst, 3)
    a = try load_src_i32!(mut ctx, inst.operands[1])
    bv = try load_src_i32!(mut ctx, inst.operands[2])
    cmp = ctx.b.emit_op2!(ops.OP_S_GREATER_THAN_EQUAL, v4b, a, bv)
    _ = try emit_cmp_to_mask!(mut ctx, inst.operands[0], cmp)
    return Ok(true)
  elsif op == dec.D3D_OP_ULT
    _ = try t0.need_ops(inst, 3)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    bv = try load_src_u32!(mut ctx, inst.operands[2])
    cmp = ctx.b.emit_op2!(ops.OP_U_LESS_THAN, v4b, a, bv)
    _ = try emit_cmp_to_mask!(mut ctx, inst.operands[0], cmp)
    return Ok(true)
  elsif op == dec.D3D_OP_UGE
    _ = try t0.need_ops(inst, 3)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    bv = try load_src_u32!(mut ctx, inst.operands[2])
    cmp = ctx.b.emit_op2!(ops.OP_U_GREATER_THAN_EQUAL, v4b, a, bv)
    _ = try emit_cmp_to_mask!(mut ctx, inst.operands[0], cmp)
    return Ok(true)

  # --- Bitwise & Bit-Manipulation Ops ---
  elsif op == dec.D3D_OP_AND || op == dec.D3D_OP_OR || op == dec.D3D_OP_XOR
    _ = try t0.need_ops(inst, 3)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    bv = try load_src_u32!(mut ctx, inst.operands[2])
    spv_op = if op == dec.D3D_OP_AND then ops.OP_BITWISE_AND elsif op == dec.D3D_OP_OR then ops.OP_BITWISE_OR else ops.OP_BITWISE_XOR end
    r = ctx.b.emit_op2!(spv_op, v4u, a, bv)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_NOT
    _ = try t0.need_ops(inst, 2)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    r = ctx.b.emit_op1!(ops.OP_NOT, v4u, a)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_BFREV
    _ = try t0.need_ops(inst, 2)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    r = ctx.b.emit_op1!(ops.OP_BIT_REVERSE, v4u, a)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_COUNTBITS
    _ = try t0.need_ops(inst, 2)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    r = ctx.b.emit_op1!(ops.OP_BIT_COUNT, v4u, a)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_BFI
    _ = try t0.need_ops(inst, 5)
    # bfi dst, width, offset, insert, base (per-lane OpBitFieldInsert takes scalar offset & count!)
    m31 = ctx.b.const_u32!(31_u32)
    w_v = try load_src_u32!(mut ctx, inst.operands[1])
    o_v = try load_src_u32!(mut ctx, inst.operands[2])
    ins_v = try load_src_u32!(mut ctx, inst.operands[3])
    base_v = try load_src_u32!(mut ctx, inst.operands[4])
    lanes = Array[UInt32].with_capacity(4_u64)
    k: UInt32 = 0_u32
    while k < 4_u32
      wk = ctx.b.emit_op2!(ops.OP_BITWISE_AND, u32_ty, ctx.b.emit_composite_extract!(u32_ty, w_v, k), m31)
      ok = ctx.b.emit_op2!(ops.OP_BITWISE_AND, u32_ty, ctx.b.emit_composite_extract!(u32_ty, o_v, k), m31)
      ik = ctx.b.emit_composite_extract!(u32_ty, ins_v, k)
      bk = ctx.b.emit_composite_extract!(u32_ty, base_v, k)
      lanes.push!(ctx.b.emit_op4!(ops.OP_BIT_FIELD_INSERT, u32_ty, bk, ik, ok, wk))
      k += 1_u32
    end
    res = ctx.b.emit_composite_construct!(v4u, lanes)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], res)
    return Ok(true)
  elsif op == dec.D3D_OP_IBFE || op == dec.D3D_OP_UBFE
    _ = try t0.need_ops(inst, 4)
    is_signed = op == dec.D3D_OP_IBFE
    sty = if is_signed then i32_ty else u32_ty end
    vty = if is_signed then v4i else v4u end
    m31 = ctx.b.const_u32!(31_u32)
    w_v = try load_src_u32!(mut ctx, inst.operands[1])
    o_v = try load_src_u32!(mut ctx, inst.operands[2])
    src_v = if is_signed then try load_src_i32!(mut ctx, inst.operands[3]) else try load_src_u32!(mut ctx, inst.operands[3]) end
    spv_op = if is_signed then ops.OP_BIT_FIELD_S_EXTRACT else ops.OP_BIT_FIELD_U_EXTRACT end
    lanes = Array[UInt32].with_capacity(4_u64)
    k: UInt32 = 0_u32
    while k < 4_u32
      wk = ctx.b.emit_op2!(ops.OP_BITWISE_AND, u32_ty, ctx.b.emit_composite_extract!(u32_ty, w_v, k), m31)
      ok = ctx.b.emit_op2!(ops.OP_BITWISE_AND, u32_ty, ctx.b.emit_composite_extract!(u32_ty, o_v, k), m31)
      sk = ctx.b.emit_composite_extract!(sty, src_v, k)
      lanes.push!(ctx.b.emit_op3!(spv_op, sty, sk, ok, wk))
      k += 1_u32
    end
    res = ctx.b.emit_composite_construct!(vty, lanes)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], res)
    return Ok(true)
  elsif op == dec.D3D_OP_FIRSTBIT_LO
    _ = try t0.need_ops(inst, 2)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    r = ctx.b.emit_glsl1!(ops.GLSL_FIND_ILSB, v4u, a)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_FIRSTBIT_HI || op == dec.D3D_OP_FIRSTBIT_SHI
    _ = try t0.need_ops(inst, 2)
    # D3D11 firstbit_hi counts from MSB (31 - msb_pos), returning 0xFFFFFFFF if no bit found
    is_s = op == dec.D3D_OP_FIRSTBIT_SHI
    a = if is_s then try load_src_i32!(mut ctx, inst.operands[1]) else try load_src_u32!(mut ctx, inst.operands[1]) end
    vty = if is_s then v4i else v4u end
    g_op = if is_s then ops.GLSL_FIND_SMSB else ops.GLSL_FIND_UMSB end
    msb = ctx.b.emit_glsl1!(g_op, vty, a)
    msb_u = if is_s then ctx.b.emit_bitcast!(v4u, msb) else msb end
    c31 = emit_vec4_u32_const!(mut ctx.b, 31_u32)
    ff4 = emit_vec4_u32_const!(mut ctx.b, 0xFFFF_FFFF_u32)
    is_none = ctx.b.emit_op2!(ops.OP_I_EQUAL, v4b, msb_u, ff4)
    from_top = ctx.b.emit_op2!(ops.OP_I_SUB, v4u, c31, msb_u)
    r = ctx.b.emit_select!(v4u, is_none, ff4, from_top)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)

  # --- Transcendentals & Rounding ---
  elsif op == dec.D3D_OP_SINCOS
    _ = try t0.need_ops(inst, 3)
    # 2-dest nullable: dst_sin, dst_cos, angle
    ang = try ctx.load_src_f32!(inst.operands[2])
    if inst.operands[0].oper_type != dec.OPER_NULL
      s = ctx.b.emit_glsl1!(ops.GLSL_SIN, v4f, ang)
      _ = try ctx.store_dst_f32!(inst.operands[0], s, inst.saturate)
    end
    if inst.operands[1].oper_type != dec.OPER_NULL
      c = ctx.b.emit_glsl1!(ops.GLSL_COS, v4f, ang)
      _ = try ctx.store_dst_f32!(inst.operands[1], c, inst.saturate)
    end
    return Ok(true)
  elsif op == dec.D3D_OP_LOG
    _ = try t0.need_ops(inst, 2)
    # Base-2 log!
    a = try ctx.load_src_f32!(inst.operands[1])
    r = ctx.b.emit_glsl1!(ops.GLSL_LOG2, v4f, a)
    _ = try ctx.store_dst_f32!(inst.operands[0], r, inst.saturate)
    return Ok(true)
  elsif op == dec.D3D_OP_EXP
    _ = try t0.need_ops(inst, 2)
    # Base-2 exp!
    a = try ctx.load_src_f32!(inst.operands[1])
    r = ctx.b.emit_glsl1!(ops.GLSL_EXP2, v4f, a)
    _ = try ctx.store_dst_f32!(inst.operands[0], r, inst.saturate)
    return Ok(true)
  elsif op == dec.D3D_OP_ROUND_NE || op == dec.D3D_OP_ROUND_NI || op == dec.D3D_OP_ROUND_PI || op == dec.D3D_OP_ROUND_Z || op == dec.D3D_OP_FRC
    _ = try t0.need_ops(inst, 2)
    a = try ctx.load_src_f32!(inst.operands[1])
    g_op = if op == dec.D3D_OP_ROUND_NE
      ops.GLSL_ROUND_EVEN
    elsif op == dec.D3D_OP_ROUND_NI
      ops.GLSL_FLOOR
    elsif op == dec.D3D_OP_ROUND_PI
      ops.GLSL_CEIL
    elsif op == dec.D3D_OP_ROUND_Z
      ops.GLSL_TRUNC
    else
      ops.GLSL_FRACT
    end
    r = ctx.b.emit_glsl1!(g_op, v4f, a)
    _ = try ctx.store_dst_f32!(inst.operands[0], r, inst.saturate)
    return Ok(true)

  # --- Conversions ---
  elsif op == dec.D3D_OP_FTOI
    _ = try t0.need_ops(inst, 2)
    a = try ctx.load_src_f32!(inst.operands[1])
    r = ctx.b.emit_op1!(ops.OP_CONVERT_F_TO_S, v4i, a)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_FTOU
    _ = try t0.need_ops(inst, 2)
    a = try ctx.load_src_f32!(inst.operands[1])
    r = ctx.b.emit_op1!(ops.OP_CONVERT_F_TO_U, v4u, a)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], r)
    return Ok(true)
  elsif op == dec.D3D_OP_ITOF
    _ = try t0.need_ops(inst, 2)
    a = try load_src_i32!(mut ctx, inst.operands[1])
    r = ctx.b.emit_op1!(ops.OP_CONVERT_S_TO_F, v4f, a)
    _ = try ctx.store_dst_f32!(inst.operands[0], r, inst.saturate)
    return Ok(true)
  elsif op == dec.D3D_OP_UTOF
    _ = try t0.need_ops(inst, 2)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    r = ctx.b.emit_op1!(ops.OP_CONVERT_U_TO_F, v4f, a)
    _ = try ctx.store_dst_f32!(inst.operands[0], r, inst.saturate)
    return Ok(true)
  elsif op == dec.D3D_OP_F32TOF16
    _ = try t0.need_ops(inst, 2)
    a = try ctx.load_src_f32!(inst.operands[1])
    v2f = ctx.b.ty_vec2_f32!
    zf = ctx.b.const_f32_bits!(0_u32)
    mask16 = ctx.b.const_u32!(0xFFFF_u32)
    lanes = Array[UInt32].with_capacity(4_u64)
    k: UInt32 = 0_u32
    while k < 4_u32
      fk = ctx.b.emit_composite_extract!(f32_ty, a, k)
      pair = ctx.b.emit_composite_construct!(v2f, [fk, zf])
      pk = ctx.b.emit_glsl1!(ops.GLSL_PACK_HALF_2X16, u32_ty, pair)
      lanes.push!(ctx.b.emit_op2!(ops.OP_BITWISE_AND, u32_ty, pk, mask16))
      k += 1_u32
    end
    res = ctx.b.emit_composite_construct!(v4u, lanes)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], res)
    return Ok(true)
  elsif op == dec.D3D_OP_F16TOF32
    _ = try t0.need_ops(inst, 2)
    a = try load_src_u32!(mut ctx, inst.operands[1])
    v2f = ctx.b.ty_vec2_f32!
    lanes = Array[UInt32].with_capacity(4_u64)
    k: UInt32 = 0_u32
    while k < 4_u32
      uk = ctx.b.emit_composite_extract!(u32_ty, a, k)
      up = ctx.b.emit_glsl1!(ops.GLSL_UNPACK_HALF_2X16, v2f, uk)
      lanes.push!(ctx.b.emit_composite_extract!(f32_ty, up, 0_u32))
      k += 1_u32
    end
    res = ctx.b.emit_composite_construct!(v4f, lanes)
    _ = try ctx.store_dst_f32!(inst.operands[0], res, inst.saturate)
    return Ok(true)

  # --- Derivatives ---
  elsif op == dec.D3D_OP_DERIV_RTX || op == dec.D3D_OP_DERIV_RTY ||
        op == dec.D3D_OP_DERIV_RTX_COARSE || op == dec.D3D_OP_DERIV_RTX_FINE ||
        op == dec.D3D_OP_DERIV_RTY_COARSE || op == dec.D3D_OP_DERIV_RTY_FINE
    _ = try t0.need_ops(inst, 2)
    a = try ctx.load_src_f32!(inst.operands[1])
    spv_op = if op == dec.D3D_OP_DERIV_RTX
      ops.OP_DPDX
    elsif op == dec.D3D_OP_DERIV_RTY
      ops.OP_DPDY
    elsif op == dec.D3D_OP_DERIV_RTX_COARSE
      ctx.b.add_capability!(ops.CAP_DERIVATIVE_CONTROL)
      ops.OP_DPDX_COARSE
    elsif op == dec.D3D_OP_DERIV_RTX_FINE
      ctx.b.add_capability!(ops.CAP_DERIVATIVE_CONTROL)
      ops.OP_DPDX_FINE
    elsif op == dec.D3D_OP_DERIV_RTY_COARSE
      ctx.b.add_capability!(ops.CAP_DERIVATIVE_CONTROL)
      ops.OP_DPDY_COARSE
    else
      ctx.b.add_capability!(ops.CAP_DERIVATIVE_CONTROL)
      ops.OP_DPDY_FINE
    end
    r = ctx.b.emit_op1!(spv_op, v4f, a)
    _ = try ctx.store_dst_f32!(inst.operands[0], r, inst.saturate)
    return Ok(true)

  # --- Extended Texture & Query Ops ---
  elsif op == dec.D3D_OP_SAMPLE_B || op == dec.D3D_OP_SAMPLE_D || op == dec.D3D_OP_SAMPLE_C || op == dec.D3D_OP_SAMPLE_C_LZ
    _ = try lower_ext_sample!(mut ctx, inst)
    return Ok(true)
  elsif op == dec.D3D_OP_GATHER4 || op == dec.D3D_OP_GATHER4_C ||
        op == dec.D3D_OP_GATHER4_PO || op == dec.D3D_OP_GATHER4_PO_C
    _ = try lower_gather4!(mut ctx, inst)
    return Ok(true)
  elsif op == dec.D3D_OP_LD_MS
    _ = try lower_ld_ms!(mut ctx, inst)
    return Ok(true)
  elsif op == dec.D3D_OP_RESINFO
    _ = try lower_resinfo!(mut ctx, inst)
    return Ok(true)
  elsif op == dec.D3D_OP_SAMPLE_INFO
    _ = try lower_sampleinfo!(mut ctx, inst)
    return Ok(true)
  elsif op == dec.D3D_OP_SAMPLE_POS
    _ = try lower_samplepos!(mut ctx, inst)
    return Ok(true)
  elsif op == dec.D3D_OP_LOD
    _ = try lower_lod_query!(mut ctx, inst)
    return Ok(true)
  elsif op == dec.D3D_OP_CHECK_ACCESS_FULLY_MAPPED
    _ = try t0.need_ops(inst, 1)
    ff4 = emit_vec4_u32_const!(mut ctx.b, 0xFFFF_FFFF_u32)
    _ = try store_dst_bits!(mut ctx, inst.operands[0], ff4)
    return Ok(true)
  else
    Ok(false)
  end
end

def lower_ext_sample!(mut ctx: t0.DxbcLowerCtx, inst: dec.DxbcInst) -> Result[Unit, t0.LowerError]
  op = inst.opcode
  _ = try t0.need_ops(inst, if op == dec.D3D_OP_SAMPLE_D then 6 else 5 end)
  v4f = ctx.b.ty_vec4_f32!
  f32_ty = ctx.b.ty_f32!
  coord_v4 = try ctx.load_src_f32!(inst.operands[1])
  t_op = inst.operands[2]
  s_op = inst.operands[3]
  res_b = match ctx.find_resource(t_op.idx0)
    when Some(r) then r
    when None    then return Err(t0.LowerError::InvalidOperand(t_op.oper_type))
  end
  samp_b = match ctx.find_sampler(s_op.idx0)
    when Some(s) then s
    when None    then return Err(t0.LowerError::InvalidOperand(s_op.oper_type))
  end

  cc = t0.res_coord_count(res_b.spv_dim, res_b.arrayed)
  coord = if cc == 1_u32
    ctx.b.emit_composite_extract!(f32_ty, coord_v4, 0_u32)
  elsif cc == 2_u32
    ctx.b.emit_vector_shuffle!(ctx.b.ty_vec2_f32!, coord_v4, coord_v4, [0_u32, 1_u32])
  elsif cc == 3_u32
    ctx.b.emit_vector_shuffle!(ctx.b.ty_vec3_f32!, coord_v4, coord_v4, [0_u32, 1_u32, 2_u32])
  else
    coord_v4
  end

  img = ctx.b.emit_load!(res_b.img_ty, res_b.var_id)
  samp = ctx.b.emit_load!(ctx.b.ty_sampler!, samp_b.var_id)
  si_ty = ctx.b.ty_sampled_image!(res_b.img_ty)
  si = ctx.b.emit_op2!(ops.OP_SAMPLED_IMAGE, si_ty, img, samp)
  res_vec_ty = ctx.b.ty_vec!(res_b.sampled_ty, 4_u32)

  if op == dec.D3D_OP_SAMPLE_B
    bias_v = try ctx.load_src_f32!(inst.operands[4])
    bias_s = ctx.b.emit_composite_extract!(f32_ty, bias_v, 0_u32)
    img_op: UInt32 = ops.IMG_OP_BIAS | (if inst.has_tex_offset then ops.IMG_OP_CONST_OFFSET else 0_u32 end)
    args = Array[UInt32].with_capacity(6_u64)
    args.push!(si); args.push!(coord); args.push!(img_op); args.push!(bias_s)
    if inst.has_tex_offset
      args.push!(ctx.build_tex_offset_const!(res_b.spv_dim, inst.tex_off_u, inst.tex_off_v, inst.tex_off_w))
    end
    sampled = ctx.b.emit_op_n!(ops.OP_IMAGE_SAMPLE_IMPLICIT_LOD, res_vec_ty, args)
    sampled_f = if res_b.ret_type == decls.RET_UINT || res_b.ret_type == decls.RET_SINT
      ctx.b.emit_bitcast!(v4f, sampled)
    else
      sampled
    end
    swiz = if t_op.swizzle[0] == 0_u32 && t_op.swizzle[1] == 1_u32 && t_op.swizzle[2] == 2_u32 && t_op.swizzle[3] == 3_u32
      sampled_f
    else
      ctx.b.emit_vector_shuffle!(v4f, sampled_f, sampled_f, [t_op.swizzle[0], t_op.swizzle[1], t_op.swizzle[2], t_op.swizzle[3]])
    end
    ctx.store_dst_f32!(inst.operands[0], swiz, inst.saturate)
  elsif op == dec.D3D_OP_SAMPLE_D
    ddx_v = try ctx.load_src_f32!(inst.operands[4])
    ddy_v = try ctx.load_src_f32!(inst.operands[5])
    gdim: UInt32 = if res_b.spv_dim == ops.DIM_1D then 1_u32 elsif res_b.spv_dim == ops.DIM_2D then 2_u32 else 3_u32 end
    ddx = if gdim == 1_u32
      ctx.b.emit_composite_extract!(f32_ty, ddx_v, 0_u32)
    elsif gdim == 2_u32
      ctx.b.emit_vector_shuffle!(ctx.b.ty_vec2_f32!, ddx_v, ddx_v, [0_u32, 1_u32])
    else
      ctx.b.emit_vector_shuffle!(ctx.b.ty_vec3_f32!, ddx_v, ddx_v, [0_u32, 1_u32, 2_u32])
    end
    ddy = if gdim == 1_u32
      ctx.b.emit_composite_extract!(f32_ty, ddy_v, 0_u32)
    elsif gdim == 2_u32
      ctx.b.emit_vector_shuffle!(ctx.b.ty_vec2_f32!, ddy_v, ddy_v, [0_u32, 1_u32])
    else
      ctx.b.emit_vector_shuffle!(ctx.b.ty_vec3_f32!, ddy_v, ddy_v, [0_u32, 1_u32, 2_u32])
    end
    img_op: UInt32 = ops.IMG_OP_GRAD | (if inst.has_tex_offset then ops.IMG_OP_CONST_OFFSET else 0_u32 end)
    args = Array[UInt32].with_capacity(7_u64)
    args.push!(si); args.push!(coord); args.push!(img_op); args.push!(ddx); args.push!(ddy)
    if inst.has_tex_offset
      args.push!(ctx.build_tex_offset_const!(res_b.spv_dim, inst.tex_off_u, inst.tex_off_v, inst.tex_off_w))
    end
    sampled = ctx.b.emit_op_n!(ops.OP_IMAGE_SAMPLE_EXPLICIT_LOD, res_vec_ty, args)
    sampled_f = if res_b.ret_type == decls.RET_UINT || res_b.ret_type == decls.RET_SINT
      ctx.b.emit_bitcast!(v4f, sampled)
    else
      sampled
    end
    swiz = if t_op.swizzle[0] == 0_u32 && t_op.swizzle[1] == 1_u32 && t_op.swizzle[2] == 2_u32 && t_op.swizzle[3] == 3_u32
      sampled_f
    else
      ctx.b.emit_vector_shuffle!(v4f, sampled_f, sampled_f, [t_op.swizzle[0], t_op.swizzle[1], t_op.swizzle[2], t_op.swizzle[3]])
    end
    ctx.store_dst_f32!(inst.operands[0], swiz, inst.saturate)
  elsif op == dec.D3D_OP_SAMPLE_C
    ref_v = try ctx.load_src_f32!(inst.operands[4])
    ref_s = ctx.b.emit_composite_extract!(f32_ty, ref_v, 0_u32)
    args = Array[UInt32].with_capacity(5_u64)
    args.push!(si); args.push!(coord); args.push!(ref_s)
    if inst.has_tex_offset
      args.push!(ops.IMG_OP_CONST_OFFSET)
      args.push!(ctx.build_tex_offset_const!(res_b.spv_dim, inst.tex_off_u, inst.tex_off_v, inst.tex_off_w))
    end
    dref = ctx.b.emit_op_n!(ops.OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, f32_ty, args)
    splat = ctx.b.emit_composite_construct!(v4f, [dref, dref, dref, dref])
    ctx.store_dst_f32!(inst.operands[0], splat, inst.saturate)
  else
    # SAMPLE_C_LZ
    ref_v = try ctx.load_src_f32!(inst.operands[4])
    ref_s = ctx.b.emit_composite_extract!(f32_ty, ref_v, 0_u32)
    z_lod = ctx.b.const_f32_bits!(0_u32)
    img_op: UInt32 = ops.IMG_OP_LOD | (if inst.has_tex_offset then ops.IMG_OP_CONST_OFFSET else 0_u32 end)
    args = Array[UInt32].with_capacity(7_u64)
    args.push!(si); args.push!(coord); args.push!(ref_s); args.push!(img_op); args.push!(z_lod)
    if inst.has_tex_offset
      args.push!(ctx.build_tex_offset_const!(res_b.spv_dim, inst.tex_off_u, inst.tex_off_v, inst.tex_off_w))
    end
    dref = ctx.b.emit_op_n!(ops.OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, f32_ty, args)
    splat = ctx.b.emit_composite_construct!(v4f, [dref, dref, dref, dref])
    ctx.store_dst_f32!(inst.operands[0], splat, inst.saturate)
  end
end

def lower_gather4!(mut ctx: t0.DxbcLowerCtx, inst: dec.DxbcInst) -> Result[Unit, t0.LowerError]
  op = inst.opcode
  is_po = op == dec.D3D_OP_GATHER4_PO || op == dec.D3D_OP_GATHER4_PO_C
  is_cmp = op == dec.D3D_OP_GATHER4_C || op == dec.D3D_OP_GATHER4_PO_C
  min_ops: Int64 = if is_po && is_cmp
    6
  elsif is_po || is_cmp
    5
  else
    4
  end
  _ = try t0.need_ops(inst, min_ops)
  f32_ty = ctx.b.ty_f32!
  i32_ty = ctx.b.ty_i32!
  coord_v4 = try ctx.load_src_f32!(inst.operands[1])
  t_op = if is_po then inst.operands[3] else inst.operands[2] end
  s_op = if is_po then inst.operands[4] else inst.operands[3] end
  res_b = match ctx.find_resource(t_op.idx0)
    when Some(r) then r
    when None    then return Err(t0.LowerError::InvalidOperand(t_op.oper_type))
  end
  samp_b = match ctx.find_sampler(s_op.idx0)
    when Some(s) then s
    when None    then return Err(t0.LowerError::InvalidOperand(s_op.oper_type))
  end

  cc = t0.res_coord_count(res_b.spv_dim, res_b.arrayed)
  coord = if cc == 2_u32
    ctx.b.emit_vector_shuffle!(ctx.b.ty_vec2_f32!, coord_v4, coord_v4, [0_u32, 1_u32])
  elsif cc == 3_u32
    ctx.b.emit_vector_shuffle!(ctx.b.ty_vec3_f32!, coord_v4, coord_v4, [0_u32, 1_u32, 2_u32])
  else
    coord_v4
  end

  img = ctx.b.emit_load!(res_b.img_ty, res_b.var_id)
  samp = ctx.b.emit_load!(ctx.b.ty_sampler!, samp_b.var_id)
  si_ty = ctx.b.ty_sampled_image!(res_b.img_ty)
  si = ctx.b.emit_op2!(ops.OP_SAMPLED_IMAGE, si_ty, img, samp)
  res_vec_ty = ctx.b.ty_vec!(res_b.sampled_ty, 4_u32)

  po_off: UInt32 = 0_u32
  if is_po
    ctx.b.add_capability!(ops.CAP_IMAGE_GATHER_EXTENDED)
    off_i4 = try load_src_i32!(mut ctx, inst.operands[2])
    po_off = ctx.b.emit_vector_shuffle!(ctx.b.ty_vec!(i32_ty, 2_u32), off_i4, off_i4, [0_u32, 1_u32])
  end

  if is_cmp
    ref_v = try ctx.load_src_f32!(if is_po then inst.operands[5] else inst.operands[4] end)
    ref_s = ctx.b.emit_composite_extract!(f32_ty, ref_v, 0_u32)
    args = Array[UInt32].with_capacity(5_u64)
    args.push!(si); args.push!(coord); args.push!(ref_s)
    if is_po
      args.push!(ops.IMG_OP_OFFSET)
      args.push!(po_off)
    elsif inst.has_tex_offset
      args.push!(ops.IMG_OP_CONST_OFFSET)
      args.push!(ctx.build_tex_offset_const!(res_b.spv_dim, inst.tex_off_u, inst.tex_off_v, inst.tex_off_w))
    end
    g = ctx.b.emit_op_n!(ops.OP_IMAGE_DREF_GATHER, ctx.b.ty_vec4_f32!, args)
    ctx.store_dst_f32!(inst.operands[0], g, inst.saturate)
  else
    # DXBC SM 5.0 encodes the gather channel (0..3) in the resource operand's swizzle[0] (e.g. t0.y -> 1).
    comp_c = ctx.b.const_u32!(t_op.swizzle[0])
    args = Array[UInt32].with_capacity(5_u64)
    args.push!(si); args.push!(coord); args.push!(comp_c)
    if is_po
      args.push!(ops.IMG_OP_OFFSET)
      args.push!(po_off)
    elsif inst.has_tex_offset
      args.push!(ops.IMG_OP_CONST_OFFSET)
      args.push!(ctx.build_tex_offset_const!(res_b.spv_dim, inst.tex_off_u, inst.tex_off_v, inst.tex_off_w))
    end
    g = ctx.b.emit_op_n!(ops.OP_IMAGE_GATHER, res_vec_ty, args)
    g_f = if res_b.ret_type == decls.RET_UINT || res_b.ret_type == decls.RET_SINT
      ctx.b.emit_bitcast!(ctx.b.ty_vec4_f32!, g)
    else
      g
    end
    ctx.store_dst_f32!(inst.operands[0], g_f, inst.saturate)
  end
end

def lower_ld_ms!(mut ctx: t0.DxbcLowerCtx, inst: dec.DxbcInst) -> Result[Unit, t0.LowerError]
  _ = try t0.need_ops(inst, 4)
  i32_ty = ctx.b.ty_i32!
  v4i = ctx.b.ty_vec4_i32!
  coord_f = try ctx.load_src_f32!(inst.operands[1])
  coord_i4 = ctx.b.emit_bitcast!(v4i, coord_f)
  t_op = inst.operands[2]
  samp_idx_v = try load_src_i32!(mut ctx, inst.operands[3])
  samp_idx = ctx.b.emit_composite_extract!(i32_ty, samp_idx_v, 0_u32)
  res_b = match ctx.find_resource(t_op.idx0)
    when Some(r) then r
    when None    then return Err(t0.LowerError::InvalidOperand(t_op.oper_type))
  end

  cc = t0.res_coord_count(res_b.spv_dim, res_b.arrayed)
  coord = if cc == 2_u32
    ctx.b.emit_vector_shuffle!(ctx.b.ty_vec!(i32_ty, 2_u32), coord_i4, coord_i4, [0_u32, 1_u32])
  else
    ctx.b.emit_vector_shuffle!(ctx.b.ty_vec!(i32_ty, 3_u32), coord_i4, coord_i4, [0_u32, 1_u32, 2_u32])
  end
  img = ctx.b.emit_load!(res_b.img_ty, res_b.var_id)
  res_vec_ty = ctx.b.ty_vec!(res_b.sampled_ty, 4_u32)
  fetched = ctx.b.emit_op_n!(ops.OP_IMAGE_FETCH, res_vec_ty, [img, coord, ops.IMG_OP_SAMPLE, samp_idx])
  fetched_f = if res_b.ret_type == decls.RET_UINT || res_b.ret_type == decls.RET_SINT
    ctx.b.emit_bitcast!(ctx.b.ty_vec4_f32!, fetched)
  else
    fetched
  end
  ctx.store_dst_f32!(inst.operands[0], fetched_f, inst.saturate)
end

def lower_resinfo!(mut ctx: t0.DxbcLowerCtx, inst: dec.DxbcInst) -> Result[Unit, t0.LowerError]
  _ = try t0.need_ops(inst, 3)
  ctx.b.add_capability!(ops.CAP_IMAGE_QUERY)
  u32_ty = ctx.b.ty_u32!
  f32_ty = ctx.b.ty_f32!
  v4u = ctx.b.ty_vec4_u32!
  v4f = ctx.b.ty_vec4_f32!
  mip_v = try load_src_u32!(mut ctx, inst.operands[1])
  mip_s = ctx.b.emit_composite_extract!(u32_ty, mip_v, 0_u32)
  t_op = inst.operands[2]
  res_b = match ctx.find_resource(t_op.idx0)
    when Some(r) then r
    when None    then return Err(t0.LowerError::InvalidOperand(t_op.oper_type))
  end

  img = ctx.b.emit_load!(res_b.img_ty, res_b.var_id)
  z_u = ctx.b.const_u32!(0_u32)
  # OpImageQuerySizeLod returns uvec2 for Cube (uvec3 for CubeArray), unlike sampling coord count (3/4).
  cc = if res_b.spv_dim == ops.DIM_CUBE
    2_u32 + res_b.arrayed
  else
    t0.res_coord_count(res_b.spv_dim, res_b.arrayed)
  end
  sz_ty = ctx.b.ty_vec!(u32_ty, cc)
  sz = if res_b.spv_dim == ops.DIM_BUFFER || res_b.ms == 1_u32
    ctx.b.emit_op1!(ops.OP_IMAGE_QUERY_SIZE, sz_ty, img)
  else
    ctx.b.emit_op2!(ops.OP_IMAGE_QUERY_SIZE_LOD, sz_ty, img, mip_s)
  end
  lvls = if res_b.spv_dim == ops.DIM_BUFFER || res_b.ms == 1_u32
    ctx.b.const_u32!(1_u32)
  else
    ctx.b.emit_op1!(ops.OP_IMAGE_QUERY_LEVELS, u32_ty, img)
  end

  x_u = if cc == 1_u32 then sz else ctx.b.emit_composite_extract!(u32_ty, sz, 0_u32) end
  y_u = if cc >= 2_u32 then ctx.b.emit_composite_extract!(u32_ty, sz, 1_u32) else z_u end
  z_c = if cc >= 3_u32 then ctx.b.emit_composite_extract!(u32_ty, sz, 2_u32) else z_u end
  res_u = ctx.b.emit_composite_construct!(v4u, [x_u, y_u, z_c, lvls])

  # controls & 3: 0=float, 1=rcpfloat, 2=uint
  ret_mode = inst.controls & 3_u32
  if ret_mode == 2_u32
    store_dst_bits!(mut ctx, inst.operands[0], res_u)
  elsif ret_mode == 1_u32
    one_f = ctx.b.const_f32_bits!(0x3F80_0000_u32)
    z_f = ctx.b.const_f32_bits!(0_u32)
    res_f = ctx.b.emit_op1!(ops.OP_CONVERT_U_TO_F, v4f, res_u)
    rx = ctx.b.emit_op2!(ops.OP_F_DIV, f32_ty, one_f, ctx.b.emit_composite_extract!(f32_ty, res_f, 0_u32))
    ry = if cc >= 2_u32
      ctx.b.emit_op2!(ops.OP_F_DIV, f32_ty, one_f, ctx.b.emit_composite_extract!(f32_ty, res_f, 1_u32))
    else
      z_f
    end
    rz = if cc >= 3_u32
      ctx.b.emit_op2!(ops.OP_F_DIV, f32_ty, one_f, ctx.b.emit_composite_extract!(f32_ty, res_f, 2_u32))
    else
      z_f
    end
    rw = ctx.b.emit_composite_extract!(f32_ty, res_f, 3_u32)
    rcp_v = ctx.b.emit_composite_construct!(v4f, [rx, ry, rz, rw])
    ctx.store_dst_f32!(inst.operands[0], rcp_v, false)
  else
    res_f = ctx.b.emit_op1!(ops.OP_CONVERT_U_TO_F, v4f, res_u)
    ctx.store_dst_f32!(inst.operands[0], res_f, false)
  end
end

def lower_sampleinfo!(mut ctx: t0.DxbcLowerCtx, inst: dec.DxbcInst) -> Result[Unit, t0.LowerError]
  _ = try t0.need_ops(inst, 2)
  u32_ty = ctx.b.ty_u32!
  v4u = ctx.b.ty_vec4_u32!
  v4f = ctx.b.ty_vec4_f32!
  t_op = inst.operands[1]
  s = if t_op.oper_type == dec.OPER_RASTERIZER
    ctx.b.const_u32!(1_u32)
  else
    ctx.b.add_capability!(ops.CAP_IMAGE_QUERY)
    res_b = match ctx.find_resource(t_op.idx0)
      when Some(r) then r
      when None    then return Err(t0.LowerError::InvalidOperand(t_op.oper_type))
    end
    img = ctx.b.emit_load!(res_b.img_ty, res_b.var_id)
    ctx.b.emit_op1!(ops.OP_IMAGE_QUERY_SAMPLES, u32_ty, img)
  end
  v_u = ctx.b.emit_composite_construct!(v4u, [s, s, s, s])
  # controls & 1: 0 = float, 1 = uint
  if (inst.controls & 1_u32) != 0_u32
    store_dst_bits!(mut ctx, inst.operands[0], v_u)
  else
    v_f = ctx.b.emit_op1!(ops.OP_CONVERT_U_TO_F, v4f, v_u)
    ctx.store_dst_f32!(inst.operands[0], v_f, false)
  end
end

def lower_samplepos!(mut ctx: t0.DxbcLowerCtx, inst: dec.DxbcInst) -> Result[Unit, t0.LowerError]
  _ = try t0.need_ops(inst, 3)
  # samplepos dst, srcResource_or_rasterizer, sampleIndex
  # Standard D3D11 MSAA 4x/16x sample position table (pixel-center relative offsets in [-0.5, +0.5]).
  u32_ty = ctx.b.ty_u32!
  f32_ty = ctx.b.ty_f32!
  v2f = ctx.b.ty_vec2_f32!
  v4f = ctx.b.ty_vec4_f32!

  sidx_v = try load_src_u32!(mut ctx, inst.operands[2])
  sidx_raw = ctx.b.emit_composite_extract!(u32_ty, sidx_v, 0_u32)
  sidx = ctx.b.emit_op2!(ops.OP_BITWISE_AND, u32_ty, sidx_raw, ctx.b.const_u32!(15_u32))

  # Standard D3D11 4x MSAA positions repeated across 16 entries (exact D3D11 spec 1/16-pixel grid):
  # 0: (-2/16, -6/16), 1: (6/16, -2/16), 2: (-6/16, 2/16), 3: (2/16, 6/16)
  p_n2 = ctx.b.const_f32_bits!(0xBE00_0000_u32) # -0.125
  p_n6 = ctx.b.const_f32_bits!(0xBEC0_0000_u32) # -0.375
  p_p2 = ctx.b.const_f32_bits!(0x3E00_0000_u32) # +0.125
  p_p6 = ctx.b.const_f32_bits!(0x3EC0_0000_u32) # +0.375
  c0 = ctx.b.const_composite!(v2f, [p_n2, p_n6])
  c1 = ctx.b.const_composite!(v2f, [p_p6, p_n2])
  c2 = ctx.b.const_composite!(v2f, [p_n6, p_p2])
  c3 = ctx.b.const_composite!(v2f, [p_p2, p_p6])
  arr_ty = ctx.b.ty_array!(v2f, 16_u32, 0_u32)
  lut_init = ctx.b.const_composite!(arr_ty, [c0, c1, c2, c3, c0, c1, c2, c3, c0, c1, c2, c3, c0, c1, c2, c3])
  lut_var = ctx.b.add_global_var!(ops.SC_PRIVATE, arr_ty, lut_init)
  ptr_v2 = ctx.b.ty_ptr!(ops.SC_PRIVATE, v2f)
  elem_ptr = ctx.b.emit_access_chain!(ptr_v2, lut_var, [sidx])
  pos2 = ctx.b.emit_load!(v2f, elem_ptr)
  px = ctx.b.emit_composite_extract!(f32_ty, pos2, 0_u32)
  py = ctx.b.emit_composite_extract!(f32_ty, pos2, 1_u32)
  zf = ctx.b.const_f32_bits!(0_u32)
  out_v = ctx.b.emit_composite_construct!(v4f, [px, py, zf, zf])
  ctx.store_dst_f32!(inst.operands[0], out_v, false)
end

def lower_lod_query!(mut ctx: t0.DxbcLowerCtx, inst: dec.DxbcInst) -> Result[Unit, t0.LowerError]
  _ = try t0.need_ops(inst, 4)
  ctx.b.add_capability!(ops.CAP_IMAGE_QUERY)
  f32_ty = ctx.b.ty_f32!
  v2f = ctx.b.ty_vec2_f32!
  v4f = ctx.b.ty_vec4_f32!
  coord_v4 = try ctx.load_src_f32!(inst.operands[1])
  t_op = inst.operands[2]
  s_op = inst.operands[3]
  res_b = match ctx.find_resource(t_op.idx0)
    when Some(r) then r
    when None    then return Err(t0.LowerError::InvalidOperand(t_op.oper_type))
  end
  samp_b = match ctx.find_sampler(s_op.idx0)
    when Some(s) then s
    when None    then return Err(t0.LowerError::InvalidOperand(s_op.oper_type))
  end
  # SPIR-V OpImageQueryLod takes a non-arrayed coordinate (no array layer component).
  cc = dxbc_lod_coord_count(res_b.spv_dim)
  coord = if cc == 1_u32
    ctx.b.emit_composite_extract!(f32_ty, coord_v4, 0_u32)
  elsif cc == 2_u32
    ctx.b.emit_vector_shuffle!(v2f, coord_v4, coord_v4, [0_u32, 1_u32])
  else
    ctx.b.emit_vector_shuffle!(ctx.b.ty_vec3_f32!, coord_v4, coord_v4, [0_u32, 1_u32, 2_u32])
  end
  img = ctx.b.emit_load!(res_b.img_ty, res_b.var_id)
  samp = ctx.b.emit_load!(ctx.b.ty_sampler!, samp_b.var_id)
  si = ctx.b.emit_op2!(ops.OP_SAMPLED_IMAGE, ctx.b.ty_sampled_image!(res_b.img_ty), img, samp)
  q = ctx.b.emit_op2!(ops.OP_IMAGE_QUERY_LOD, v2f, si, coord)
  q0 = ctx.b.emit_composite_extract!(f32_ty, q, 0_u32)
  q1 = ctx.b.emit_composite_extract!(f32_ty, q, 1_u32)
  zf = ctx.b.const_f32_bits!(0_u32)
  v = ctx.b.emit_composite_construct!(v4f, [q0, q1, zf, zf])
  ctx.store_dst_f32!(inst.operands[0], v, false)
end
