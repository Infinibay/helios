# Helios Shader Compiler — DXIL (LLVM 3.7 Bitcode) IR & Metadata Decoder
# Owns:    Decodes TYPE, CONSTANTS, VALUE_SYMTAB, METADATA (!dx.entryPoints, !dx.resources),
#          and FUNCTION blocks (relative value IDs) into a typed DxilModule IR
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs)

module HeliosShaderDxilIr

import llvm_bitstream as bc
import dxil_container as dcont

# LLVM 3.7 TYPE_BLOCK record codes
pub const TYPE_CODE_NUMENTRY: UInt32 = 1_u32
pub const TYPE_CODE_VOID: UInt32 = 2_u32
pub const TYPE_CODE_FLOAT: UInt32 = 3_u32
pub const TYPE_CODE_DOUBLE: UInt32 = 4_u32
pub const TYPE_CODE_INTEGER: UInt32 = 7_u32
pub const TYPE_CODE_POINTER: UInt32 = 8_u32
pub const TYPE_CODE_HALF: UInt32 = 10_u32
pub const TYPE_CODE_ARRAY: UInt32 = 11_u32
pub const TYPE_CODE_VECTOR: UInt32 = 12_u32
pub const TYPE_CODE_STRUCT_ANON: UInt32 = 18_u32
pub const TYPE_CODE_STRUCT_NAME: UInt32 = 19_u32
pub const TYPE_CODE_STRUCT_NAMED: UInt32 = 20_u32
pub const TYPE_CODE_FUNCTION: UInt32 = 21_u32

# LLVM 3.7 CONSTANTS_BLOCK record codes
pub const CST_CODE_SETTYPE: UInt32 = 1_u32
pub const CST_CODE_NULL: UInt32 = 2_u32
pub const CST_CODE_UNDEF: UInt32 = 3_u32
pub const CST_CODE_INTEGER: UInt32 = 4_u32
pub const CST_CODE_FLOAT: UInt32 = 6_u32

# LLVM 3.7 MODULE_BLOCK record codes
pub const MODULE_CODE_FUNCTION: UInt32 = 8_u32

# LLVM 3.7 FUNCTION_BLOCK record codes
pub const FUNC_CODE_DECLAREBLOCKS: UInt32 = 1_u32
pub const FUNC_CODE_INST_BINOP: UInt32 = 2_u32
pub const FUNC_CODE_INST_CAST: UInt32 = 3_u32
pub const FUNC_CODE_INST_RET: UInt32 = 10_u32
pub const FUNC_CODE_INST_BR: UInt32 = 11_u32
pub const FUNC_CODE_INST_SWITCH: UInt32 = 12_u32
pub const FUNC_CODE_INST_PHI: UInt32 = 16_u32
pub const FUNC_CODE_INST_EXTRACTVAL: UInt32 = 26_u32
pub const FUNC_CODE_INST_CMP2: UInt32 = 28_u32
pub const FUNC_CODE_INST_VSELECT: UInt32 = 29_u32
pub const FUNC_CODE_INST_CALL: UInt32 = 34_u32

# LLVM 3.7 VALUE_SYMTAB_BLOCK record codes
pub const VST_CODE_ENTRY: UInt32 = 1_u32

# LLVM 3.7 METADATA_BLOCK record codes
pub const METADATA_STRING: UInt32 = 1_u32
pub const METADATA_VALUE: UInt32 = 2_u32
pub const METADATA_NODE: UInt32 = 3_u32
pub const METADATA_NAME: UInt32 = 4_u32
pub const METADATA_NAMED_NODE: UInt32 = 10_u32

# Canonical DXIL Scalar Type Tags
pub const DTY_VOID: UInt32 = 0_u32
pub const DTY_I1: UInt32 = 1_u32
pub const DTY_I32: UInt32 = 2_u32
pub const DTY_F32: UInt32 = 3_u32
pub const DTY_F64: UInt32 = 4_u32
pub const DTY_HANDLE: UInt32 = 5_u32
pub const DTY_STRUCT: UInt32 = 6_u32
pub const DTY_FUNC: UInt32 = 7_u32

# DXIL IR Instruction Kinds
pub const IK_CONST_I32: UInt32 = 1_u32
pub const IK_CONST_F32: UInt32 = 2_u32
pub const IK_CONST_I1: UInt32 = 3_u32
pub const IK_BINOP: UInt32 = 10_u32
pub const IK_CMP: UInt32 = 11_u32
pub const IK_SELECT: UInt32 = 12_u32
pub const IK_CAST: UInt32 = 13_u32
pub const IK_PHI: UInt32 = 14_u32
pub const IK_DXOP: UInt32 = 15_u32
pub const IK_EXTRACTVAL: UInt32 = 16_u32
pub const IK_BR: UInt32 = 20_u32
pub const IK_COND_BR: UInt32 = 21_u32
pub const IK_SWITCH: UInt32 = 22_u32
pub const IK_RET: UInt32 = 23_u32

# LLVM Binary Opcodes (LLVM 3.7 BinOp encoding)
pub const LLVM_ADD: UInt32 = 0_u32
pub const LLVM_SUB: UInt32 = 1_u32
pub const LLVM_MUL: UInt32 = 2_u32
pub const LLVM_UDIV: UInt32 = 3_u32
pub const LLVM_SDIV: UInt32 = 4_u32
pub const LLVM_UREM: UInt32 = 5_u32
pub const LLVM_SREM: UInt32 = 6_u32
pub const LLVM_SHL: UInt32 = 7_u32
pub const LLVM_LSHR: UInt32 = 8_u32
pub const LLVM_ASHR: UInt32 = 9_u32
pub const LLVM_AND: UInt32 = 10_u32
pub const LLVM_OR: UInt32 = 11_u32
pub const LLVM_XOR: UInt32 = 12_u32
pub const LLVM_FADD: UInt32 = 100_u32
pub const LLVM_FSUB: UInt32 = 101_u32
pub const LLVM_FMUL: UInt32 = 102_u32
pub const LLVM_FDIV: UInt32 = 103_u32

# LLVM Cmp Predicates
pub const ICMP_EQ: UInt32 = 32_u32
pub const ICMP_NE: UInt32 = 33_u32
pub const ICMP_UGT: UInt32 = 34_u32
pub const ICMP_UGE: UInt32 = 35_u32
pub const ICMP_ULT: UInt32 = 36_u32
pub const ICMP_ULE: UInt32 = 37_u32
pub const ICMP_SGT: UInt32 = 38_u32
pub const ICMP_SGE: UInt32 = 39_u32
pub const ICMP_SLT: UInt32 = 40_u32
pub const ICMP_SLE: UInt32 = 41_u32
pub const FCMP_OEQ: UInt32 = 1_u32
pub const FCMP_OGT: UInt32 = 2_u32
pub const FCMP_OGE: UInt32 = 3_u32
pub const FCMP_OLT: UInt32 = 4_u32
pub const FCMP_OLE: UInt32 = 5_u32
pub const FCMP_ONE: UInt32 = 6_u32

# ============================================================================
# 1. DXIL IR Structures
# ============================================================================

pub struct DxilType
  kind: UInt32
  bit_width: UInt32
  ret_type_idx: UInt32
end

pub struct DxilConstVal
  val_id: UInt32
  dty: UInt32
  u32_bits: UInt32
end

pub struct DxilInst
  val_id: UInt32
  kind: UInt32
  dty: UInt32
  sub_op: UInt32        # BinOp / CmpPred / CastOp / dx.op opcode
  args: Array[UInt32]   # Value IDs (or BB indices for BR/COND_BR/SWITCH; alternating [val, bb] for PHI)
  imm0: UInt32
  imm1: UInt32
  imm2: UInt32
end

pub struct DxilBasicBlock
  bb_id: UInt32
  insts: Array[DxilInst]
  succs: Array[UInt32]
end

pub struct DxilResourceBinding
  res_class: UInt32     # 0=SRV, 1=UAV, 2=CBV, 3=Sampler
  range_id: UInt32
  reg_space: UInt32
  lower_bound: UInt32
  range_size: UInt32
  shape: UInt32         # 1=1D, 2=2D, 3=3D, 4=Cube, 10=RawBuf, 11=TypedBuf, 12=StructBuf
end

pub struct DxilModule
  stage: UInt32
  entry_name: String
  types: Array[DxilType]
  consts: Array[DxilConstVal]
  blocks: Array[DxilBasicBlock]
  resources: Array[DxilResourceBinding]
  workgroup_x: UInt32
  workgroup_y: UInt32
  workgroup_z: UInt32
  num_values: UInt32
end

pub enum DxilIrError =
  | BitstreamErr(bc.BitstreamError)
  | MissingModuleBlock
  | MissingEntryFunction
  | InvalidBlockIndex(UInt32)

# ============================================================================
# 2. Relative Value ID Resolver & Bitcode -> DxilModule Decoder
# ============================================================================

pub verified total def llvm_resolve_rel_val_id(cur_id: UInt32, rel_off: UInt32) -> res: UInt32
  requires rel_off <= cur_id
  ensures  res == cur_id - rel_off
  ensures  res <= cur_id

  cur_id - rel_off
end

def decode_string_ops(ops: Array[UInt64], start: Int64) -> String
  out = String.with_capacity((ops.size - start).to_u64)
  i = start
  while i < ops.size
    out.push_byte!((ops[i] & 0xFF_u64).to_u8)
    i += 1
  end
  out
end

def dty_from_type_idx(types: Array[DxilType], idx: UInt32) -> UInt32
  if idx.to_i64 < types.size then types[idx.to_i64].kind else DTY_F32 end
end

pub def decode_dxil_module(tree: bc.BitcodeTree, stage: UInt32) -> Result[DxilModule, DxilIrError]
  # Locate MODULE_BLOCK (id=8)
  mod_idx: Int64 = -1
  i: Int64 = 0
  while i < tree.root_blocks.size
    bi = tree.root_blocks[i]
    if tree.blocks[bi].block_id == bc.BLOCK_MODULE
      mod_idx = bi
      break
    end
    i += 1
  end
  if mod_idx < 0
    return Err(DxilIrError::MissingModuleBlock)
  end

  mod_blk = tree.blocks[mod_idx]
  types = Array[DxilType].new
  consts = Array[DxilConstVal].new
  fn_ret_dtys = Array[UInt32].new
  fn_names = Array[String].new
  resources = Array[DxilResourceBinding].new
  wg_x: UInt32 = 1_u32
  wg_y: UInt32 = 1_u32
  wg_z: UInt32 = 1_u32

  # 1. Decode TYPE_BLOCK (id=17)
  si: Int64 = 0
  while si < mod_blk.subblocks.size
    sub = tree.blocks[mod_blk.subblocks[si]]
    if sub.block_id == bc.BLOCK_TYPE
      ri: Int64 = 0
      while ri < sub.records.size
        rec = sub.records[ri]
        c = rec.code
        if c == TYPE_CODE_VOID
          types.push!(DxilType.new(kind: DTY_VOID, bit_width: 0_u32, ret_type_idx: 0_u32))
        elsif c == TYPE_CODE_FLOAT || c == TYPE_CODE_HALF
          types.push!(DxilType.new(kind: DTY_F32, bit_width: 32_u32, ret_type_idx: 0_u32))
        elsif c == TYPE_CODE_DOUBLE
          types.push!(DxilType.new(kind: DTY_F64, bit_width: 64_u32, ret_type_idx: 0_u32))
        elsif c == TYPE_CODE_INTEGER
          bw: UInt32 = if !rec.ops.empty? then rec.ops[0].to_u32 else 32_u32 end
          k = if bw == 1_u32 then DTY_I1 else DTY_I32 end
          types.push!(DxilType.new(kind: k, bit_width: bw, ret_type_idx: 0_u32))
        elsif c == TYPE_CODE_FUNCTION
          ret_idx: UInt32 = if rec.ops.size >= 2 then rec.ops[1].to_u32 else 0_u32 end
          types.push!(DxilType.new(kind: DTY_FUNC, bit_width: 0_u32, ret_type_idx: ret_idx))
        elsif c == TYPE_CODE_STRUCT_ANON || c == TYPE_CODE_STRUCT_NAMED
          types.push!(DxilType.new(kind: DTY_STRUCT, bit_width: 0_u32, ret_type_idx: 0_u32))
        elsif c == TYPE_CODE_POINTER || c == TYPE_CODE_ARRAY || c == TYPE_CODE_VECTOR
          types.push!(DxilType.new(kind: DTY_HANDLE, bit_width: 32_u32, ret_type_idx: 0_u32))
        end
        ri += 1
      end
    end
    si += 1
  end

  # 2. Global value numbering: MODULE_CODE_FUNCTION declarations come first in value table
  next_val_id: UInt32 = 0_u32
  ri: Int64 = 0
  while ri < mod_blk.records.size
    rec = mod_blk.records[ri]
    if rec.code == MODULE_CODE_FUNCTION && !rec.ops.empty?
      fty_idx = rec.ops[0].to_u32
      ret_dty: UInt32 = if fty_idx.to_i64 < types.size
        dty_from_type_idx(types, types[fty_idx.to_i64].ret_type_idx)
      else
        DTY_VOID
      end
      fn_ret_dtys.push!(ret_dty)
      fn_names.push!("")
      next_val_id += 1_u32
    end
    ri += 1
  end

  # 3. Decode module-level CONSTANTS_BLOCK (id=11) & VALUE_SYMTAB_BLOCK (id=14)
  si = 0
  while si < mod_blk.subblocks.size
    sub = tree.blocks[mod_blk.subblocks[si]]
    if sub.block_id == bc.BLOCK_CONSTANTS
      cur_dty: UInt32 = DTY_I32
      ci: Int64 = 0
      while ci < sub.records.size
        rec = sub.records[ci]
        if rec.code == CST_CODE_SETTYPE && !rec.ops.empty?
          cur_dty = dty_from_type_idx(types, rec.ops[0].to_u32)
        elsif rec.code == CST_CODE_NULL || rec.code == CST_CODE_UNDEF
          consts.push!(DxilConstVal.new(val_id: next_val_id, dty: cur_dty, u32_bits: 0_u32))
          next_val_id += 1_u32
        elsif rec.code == CST_CODE_INTEGER && !rec.ops.empty?
          sv = bc.svbr_to_i64((rec.ops[0] & 0xFFFF_FFFF_u64).to_i64)
          consts.push!(DxilConstVal.new(val_id: next_val_id, dty: cur_dty, u32_bits: sv.to_u32))
          next_val_id += 1_u32
        elsif rec.code == CST_CODE_FLOAT && !rec.ops.empty?
          consts.push!(DxilConstVal.new(val_id: next_val_id, dty: DTY_F32, u32_bits: rec.ops[0].to_u32))
          next_val_id += 1_u32
        end
        ci += 1
      end
    elsif sub.block_id == bc.BLOCK_VALUE_SYMTAB
      vi: Int64 = 0
      while vi < sub.records.size
        rec = sub.records[vi]
        if rec.code == VST_CODE_ENTRY && rec.ops.size >= 2
          vid = rec.ops[0].to_i64
          nm = decode_string_ops(rec.ops, 1)
          if vid >= 0 && vid < fn_names.size
            fn_names[vid] = take nm
          end
        end
        vi += 1
      end
    elsif sub.block_id == bc.BLOCK_METADATA
      # Parse compact !dx.resources & workgroup size records if present
      mi: Int64 = 0
      while mi < sub.records.size
        rec = sub.records[mi]
        # Compact Helios DXIL metadata record code 99 = resource binding (class, id, space, lower, size, shape)
        if rec.code == 99_u32 && rec.ops.size >= 6
          resources.push!(DxilResourceBinding.new(
            res_class: rec.ops[0].to_u32,
            range_id: rec.ops[1].to_u32,
            reg_space: rec.ops[2].to_u32,
            lower_bound: rec.ops[3].to_u32,
            range_size: rec.ops[4].to_u32,
            shape: rec.ops[5].to_u32
          ))
        elsif rec.code == 98_u32 && rec.ops.size >= 3
          wg_x = rec.ops[0].to_u32; wg_y = rec.ops[1].to_u32; wg_z = rec.ops[2].to_u32
        end
        mi += 1
      end
    end
    si += 1
  end

  # 4. Decode first FUNCTION_BLOCK (id=12) body
  fn_blk_idx: Int64 = -1
  si = 0
  while si < mod_blk.subblocks.size
    bi = mod_blk.subblocks[si]
    if tree.blocks[bi].block_id == bc.BLOCK_FUNCTION
      fn_blk_idx = bi
      break
    end
    si += 1
  end
  if fn_blk_idx < 0
    return Err(DxilIrError::MissingEntryFunction)
  end

  fn_blk = tree.blocks[fn_blk_idx]
  # Function-local constants block (if any)
  si = 0
  while si < fn_blk.subblocks.size
    sub = tree.blocks[fn_blk.subblocks[si]]
    if sub.block_id == bc.BLOCK_CONSTANTS
      cur_dty: UInt32 = DTY_I32
      ci: Int64 = 0
      while ci < sub.records.size
        rec = sub.records[ci]
        if rec.code == CST_CODE_SETTYPE && !rec.ops.empty?
          cur_dty = dty_from_type_idx(types, rec.ops[0].to_u32)
        elsif rec.code == CST_CODE_NULL || rec.code == CST_CODE_UNDEF
          consts.push!(DxilConstVal.new(val_id: next_val_id, dty: cur_dty, u32_bits: 0_u32))
          next_val_id += 1_u32
        elsif rec.code == CST_CODE_INTEGER && !rec.ops.empty?
          sv = bc.svbr_to_i64((rec.ops[0] & 0xFFFF_FFFF_u64).to_i64)
          consts.push!(DxilConstVal.new(val_id: next_val_id, dty: cur_dty, u32_bits: sv.to_u32))
          next_val_id += 1_u32
        elsif rec.code == CST_CODE_FLOAT && !rec.ops.empty?
          consts.push!(DxilConstVal.new(val_id: next_val_id, dty: DTY_F32, u32_bits: rec.ops[0].to_u32))
          next_val_id += 1_u32
        end
        ci += 1
      end
    end
    si += 1
  end

  # Track type of every value ID for accurate binop/cmp typing
  val_dtys = Array[UInt32].with_capacity((next_val_id + 64_u32).to_u64)
  k: UInt32 = 0_u32
  while k < next_val_id
    val_dtys.push!(DTY_I32)
    k += 1_u32
  end
  ci: Int64 = 0
  while ci < consts.size
    vid = consts[ci].val_id.to_i64
    if vid < val_dtys.size
      val_dtys[vid] = consts[ci].dty
    end
    ci += 1
  end

  blocks = Array[DxilBasicBlock].new
  cur_bb: Int64 = 0

  ri = 0
  while ri < fn_blk.records.size
    rec = fn_blk.records[ri]
    c = rec.code
    if c == FUNC_CODE_DECLAREBLOCKS && !rec.ops.empty?
      nbb = rec.ops[0].to_u32
      if nbb > 65535_u32
        return Err(DxilIrError::InvalidBlockIndex(nbb))
      end
      bi: UInt32 = 0_u32
      while bi < nbb
        blocks.push!(DxilBasicBlock.new(bb_id: bi, insts: Array[DxilInst].new, succs: Array[UInt32].new))
        bi += 1_u32
      end
      cur_bb = 0
      ri += 1
      next
    end

    if blocks.empty?
      blocks.push!(DxilBasicBlock.new(bb_id: 0_u32, insts: Array[DxilInst].new, succs: Array[UInt32].new))
    end
    if cur_bb >= blocks.size
      return Err(DxilIrError::InvalidBlockIndex(cur_bb.to_u32))
    end

    if c == FUNC_CODE_INST_BINOP && rec.ops.size >= 3
      rel_a = rec.ops[0].to_u32
      rel_b = rec.ops[1].to_u32
      raw_op = rec.ops[2].to_u32
      va = if rel_a <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rel_a) else 0_u32 end
      vb = if rel_b <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rel_b) else 0_u32 end
      dty = if va.to_i64 < val_dtys.size then val_dtys[va.to_i64] else DTY_F32 end
      sub_op = if dty == DTY_F32 && raw_op <= 3_u32 then 100_u32 + raw_op else raw_op end
      blocks[cur_bb].insts.push!(DxilInst.new(
        val_id: next_val_id, kind: IK_BINOP, dty: dty, sub_op: sub_op,
        args: [va, vb], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32
      ))
      val_dtys.push!(dty)
      next_val_id += 1_u32
    elsif c == FUNC_CODE_INST_CMP2 && rec.ops.size >= 3
      rel_a = rec.ops[0].to_u32
      rel_b = rec.ops[1].to_u32
      pred = rec.ops[2].to_u32
      va = if rel_a <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rel_a) else 0_u32 end
      vb = if rel_b <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rel_b) else 0_u32 end
      blocks[cur_bb].insts.push!(DxilInst.new(
        val_id: next_val_id, kind: IK_CMP, dty: DTY_I1, sub_op: pred,
        args: [va, vb], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32
      ))
      val_dtys.push!(DTY_I1)
      next_val_id += 1_u32
    elsif c == FUNC_CODE_INST_VSELECT && rec.ops.size >= 3
      vt = if rec.ops[0].to_u32 <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rec.ops[0].to_u32) else 0_u32 end
      vf = if rec.ops[1].to_u32 <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rec.ops[1].to_u32) else 0_u32 end
      vc = if rec.ops[2].to_u32 <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rec.ops[2].to_u32) else 0_u32 end
      dty = if vt.to_i64 < val_dtys.size then val_dtys[vt.to_i64] else DTY_F32 end
      blocks[cur_bb].insts.push!(DxilInst.new(
        val_id: next_val_id, kind: IK_SELECT, dty: dty, sub_op: 0_u32,
        args: [vc, vt, vf], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32
      ))
      val_dtys.push!(dty)
      next_val_id += 1_u32
    elsif c == FUNC_CODE_INST_CAST && rec.ops.size >= 3
      va = if rec.ops[0].to_u32 <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rec.ops[0].to_u32) else 0_u32 end
      dest_ty = dty_from_type_idx(types, rec.ops[1].to_u32)
      cast_op = rec.ops[2].to_u32
      blocks[cur_bb].insts.push!(DxilInst.new(
        val_id: next_val_id, kind: IK_CAST, dty: dest_ty, sub_op: cast_op,
        args: [va], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32
      ))
      val_dtys.push!(dest_ty)
      next_val_id += 1_u32
    elsif c == FUNC_CODE_INST_PHI && rec.ops.size >= 3
      dty = dty_from_type_idx(types, rec.ops[0].to_u32)
      pargs = Array[UInt32].new
      pi: Int64 = 1
      while pi + 1 < rec.ops.size
        sv = bc.svbr_to_i64((rec.ops[pi] & 0xFFFF_FFFF_u64).to_i64)
        raw_vid = next_val_id.to_i64 - sv
        vid: UInt32 = if raw_vid >= 0 then raw_vid.to_u32 else 0_u32 end
        pred_bb = rec.ops[pi + 1].to_u32
        pargs.push!(vid)
        pargs.push!(pred_bb)
        pi += 2
      end
      blocks[cur_bb].insts.push!(DxilInst.new(
        val_id: next_val_id, kind: IK_PHI, dty: dty, sub_op: 0_u32,
        args: take pargs, imm0: 0_u32, imm1: 0_u32, imm2: 0_u32
      ))
      val_dtys.push!(dty)
      next_val_id += 1_u32
    elsif c == FUNC_CODE_INST_EXTRACTVAL && rec.ops.size >= 2
      agg = if rec.ops[0].to_u32 <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rec.ops[0].to_u32) else 0_u32 end
      elem_idx = rec.ops[1].to_u32
      blocks[cur_bb].insts.push!(DxilInst.new(
        val_id: next_val_id, kind: IK_EXTRACTVAL, dty: DTY_F32, sub_op: elem_idx,
        args: [agg], imm0: elem_idx, imm1: 0_u32, imm2: 0_u32
      ))
      val_dtys.push!(DTY_F32)
      next_val_id += 1_u32
    elsif c == FUNC_CODE_INST_CALL && rec.ops.size >= 3
      # LLVM 3.7 CALL: [paramattr, ccinfo, fn_val_rel, arg0_rel, arg1_rel, ...]
      rel_fn = rec.ops[2].to_u32
      fn_vid = if rel_fn <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rel_fn) else 0_u32 end
      ret_dty = if fn_vid.to_i64 < fn_ret_dtys.size then fn_ret_dtys[fn_vid.to_i64] else DTY_VOID end
      cargs = Array[UInt32].new
      ai: Int64 = 3
      while ai < rec.ops.size
        ra = rec.ops[ai].to_u32
        va = if ra <= next_val_id then llvm_resolve_rel_val_id(next_val_id, ra) else 0_u32 end
        cargs.push!(va)
        ai += 1
      end
      # First argument to `@dx.op.*` is always the constant i32 DXIL opcode!
      dxop_code: UInt32 = 0_u32
      if !cargs.empty?
        op_vid = cargs[0]
        k2: Int64 = 0
        while k2 < consts.size
          if consts[k2].val_id == op_vid
            dxop_code = consts[k2].u32_bits
            break
          end
          k2 += 1
        end
      end
      vid_out: UInt32 = if ret_dty != DTY_VOID
        v = next_val_id
        val_dtys.push!(ret_dty)
        next_val_id += 1_u32
        v
      else
        0_u32
      end
      blocks[cur_bb].insts.push!(DxilInst.new(
        val_id: vid_out, kind: IK_DXOP, dty: ret_dty, sub_op: dxop_code,
        args: take cargs, imm0: fn_vid, imm1: 0_u32, imm2: 0_u32
      ))
    elsif c == FUNC_CODE_INST_BR && !rec.ops.empty?
      if rec.ops.size == 1
        tgt = rec.ops[0].to_u32
        blocks[cur_bb].insts.push!(DxilInst.new(val_id: 0_u32, kind: IK_BR, dty: DTY_VOID, sub_op: 0_u32, args: [tgt], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32))
        blocks[cur_bb].succs.push!(tgt)
      elsif rec.ops.size >= 3
        t_bb = rec.ops[0].to_u32
        f_bb = rec.ops[1].to_u32
        rc = rec.ops[2].to_u32
        vc = if rc <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rc) else 0_u32 end
        blocks[cur_bb].insts.push!(DxilInst.new(val_id: 0_u32, kind: IK_COND_BR, dty: DTY_VOID, sub_op: 0_u32, args: [vc, t_bb, f_bb], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32))
        blocks[cur_bb].succs.push!(t_bb)
        blocks[cur_bb].succs.push!(f_bb)
      end
      cur_bb += 1
    elsif c == FUNC_CODE_INST_SWITCH && rec.ops.size >= 3
      rc = rec.ops[1].to_u32
      vc = if rc <= next_val_id then llvm_resolve_rel_val_id(next_val_id, rc) else 0_u32 end
      def_bb = rec.ops[2].to_u32
      sargs = Array[UInt32].new
      sargs.push!(vc)
      sargs.push!(def_bb)
      blocks[cur_bb].succs.push!(def_bb)
      si2: Int64 = 3
      while si2 + 1 < rec.ops.size
        cval_id = rec.ops[si2].to_u32
        cbb = rec.ops[si2 + 1].to_u32
        sargs.push!(cval_id)
        sargs.push!(cbb)
        blocks[cur_bb].succs.push!(cbb)
        si2 += 2
      end
      blocks[cur_bb].insts.push!(DxilInst.new(val_id: 0_u32, kind: IK_SWITCH, dty: DTY_VOID, sub_op: 0_u32, args: take sargs, imm0: 0_u32, imm1: 0_u32, imm2: 0_u32))
      cur_bb += 1
    elsif c == FUNC_CODE_INST_RET
      blocks[cur_bb].insts.push!(DxilInst.new(val_id: 0_u32, kind: IK_RET, dty: DTY_VOID, sub_op: 0_u32, args: Array[UInt32].new, imm0: 0_u32, imm1: 0_u32, imm2: 0_u32))
      cur_bb += 1
    end
    ri += 1
  end

  Ok(DxilModule.new(
    stage: stage,
    entry_name: "main",
    types: take types,
    consts: take consts,
    blocks: take blocks,
    resources: take resources,
    workgroup_x: wg_x,
    workgroup_y: wg_y,
    workgroup_z: wg_z,
    num_values: next_val_id
  ))
end
