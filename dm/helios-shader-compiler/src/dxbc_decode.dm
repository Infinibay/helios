# Helios Shader Compiler — DXBC SM 4.0 / 5.0 / 5.1 Token Stream Decoder
# Owns:    Full D3D10/11 bytecode opcode, extended-token, CUSTOMDATA (ICB), and 42-type operand decoder
# Flow:    dxbc_container (SHDR/SHEX) -> dxbc_decode -> DxbcProgram -> dxbc_decls / dxbc_lower_t*
# Safety:  100% pure Demantoid; formally verified instruction stepping guarantees zero infinite loops or OOB

module HeliosShaderDxbcDecode

import shader_cache as cache
import dxbc_container as cont

# ============================================================================
# 1. DXBC Opcode Constants (SM 4.0 / 5.0 / 5.1)
# ============================================================================

pub const D3D_OP_ADD: UInt32 = 0_u32
pub const D3D_OP_AND: UInt32 = 1_u32
pub const D3D_OP_BREAK: UInt32 = 2_u32
pub const D3D_OP_BREAKC: UInt32 = 3_u32
pub const D3D_OP_CALL: UInt32 = 4_u32
pub const D3D_OP_CALLC: UInt32 = 5_u32
pub const D3D_OP_CASE: UInt32 = 6_u32
pub const D3D_OP_CONTINUE: UInt32 = 7_u32
pub const D3D_OP_CONTINUEC: UInt32 = 8_u32
pub const D3D_OP_CUT: UInt32 = 9_u32
pub const D3D_OP_DEFAULT: UInt32 = 10_u32
pub const D3D_OP_DERIV_RTX: UInt32 = 11_u32
pub const D3D_OP_DERIV_RTY: UInt32 = 12_u32
pub const D3D_OP_DISCARD: UInt32 = 13_u32
pub const D3D_OP_DIV: UInt32 = 14_u32
pub const D3D_OP_DP2: UInt32 = 15_u32
pub const D3D_OP_DP3: UInt32 = 16_u32
pub const D3D_OP_DP4: UInt32 = 17_u32
pub const D3D_OP_ELSE: UInt32 = 18_u32
pub const D3D_OP_EMIT: UInt32 = 19_u32
pub const D3D_OP_EMITTHENCUT: UInt32 = 20_u32
pub const D3D_OP_ENDIF: UInt32 = 21_u32
pub const D3D_OP_ENDLOOP: UInt32 = 22_u32
pub const D3D_OP_ENDSWITCH: UInt32 = 23_u32
pub const D3D_OP_EQ: UInt32 = 24_u32
pub const D3D_OP_EXP: UInt32 = 25_u32
pub const D3D_OP_FRC: UInt32 = 26_u32
pub const D3D_OP_FTOI: UInt32 = 27_u32
pub const D3D_OP_FTOU: UInt32 = 28_u32
pub const D3D_OP_GE: UInt32 = 29_u32
pub const D3D_OP_IADD: UInt32 = 30_u32
pub const D3D_OP_IF: UInt32 = 31_u32
pub const D3D_OP_IEQ: UInt32 = 32_u32
pub const D3D_OP_IGE: UInt32 = 33_u32
pub const D3D_OP_ILT: UInt32 = 34_u32
pub const D3D_OP_IMAD: UInt32 = 35_u32
pub const D3D_OP_IMAX: UInt32 = 36_u32
pub const D3D_OP_IMIN: UInt32 = 37_u32
pub const D3D_OP_IMUL: UInt32 = 38_u32
pub const D3D_OP_INE: UInt32 = 39_u32
pub const D3D_OP_INEG: UInt32 = 40_u32
pub const D3D_OP_ISHL: UInt32 = 41_u32
pub const D3D_OP_ISHR: UInt32 = 42_u32
pub const D3D_OP_ITOF: UInt32 = 43_u32
pub const D3D_OP_LABEL: UInt32 = 44_u32
pub const D3D_OP_LD: UInt32 = 45_u32
pub const D3D_OP_LD_MS: UInt32 = 46_u32
pub const D3D_OP_LOG: UInt32 = 47_u32
pub const D3D_OP_LOOP: UInt32 = 48_u32
pub const D3D_OP_LT: UInt32 = 49_u32
pub const D3D_OP_MAD: UInt32 = 50_u32
pub const D3D_OP_MIN: UInt32 = 51_u32
pub const D3D_OP_MAX: UInt32 = 52_u32
pub const D3D_OP_CUSTOMDATA: UInt32 = 53_u32
pub const D3D_OP_MOV: UInt32 = 54_u32
pub const D3D_OP_MOVC: UInt32 = 55_u32
pub const D3D_OP_MUL: UInt32 = 56_u32
pub const D3D_OP_NE: UInt32 = 57_u32
pub const D3D_OP_NOP: UInt32 = 58_u32
pub const D3D_OP_NOT: UInt32 = 59_u32
pub const D3D_OP_OR: UInt32 = 60_u32
pub const D3D_OP_RESINFO: UInt32 = 61_u32
pub const D3D_OP_RET: UInt32 = 62_u32
pub const D3D_OP_RETC: UInt32 = 63_u32
pub const D3D_OP_ROUND_NE: UInt32 = 64_u32
pub const D3D_OP_ROUND_NI: UInt32 = 65_u32
pub const D3D_OP_ROUND_PI: UInt32 = 66_u32
pub const D3D_OP_ROUND_Z: UInt32 = 67_u32
pub const D3D_OP_RSQ: UInt32 = 68_u32
pub const D3D_OP_SAMPLE: UInt32 = 69_u32
pub const D3D_OP_SAMPLE_C: UInt32 = 70_u32
pub const D3D_OP_SAMPLE_C_LZ: UInt32 = 71_u32
pub const D3D_OP_SAMPLE_L: UInt32 = 72_u32
pub const D3D_OP_SAMPLE_D: UInt32 = 73_u32
pub const D3D_OP_SAMPLE_B: UInt32 = 74_u32
pub const D3D_OP_SQRT: UInt32 = 75_u32
pub const D3D_OP_SWITCH: UInt32 = 76_u32
pub const D3D_OP_SINCOS: UInt32 = 77_u32
pub const D3D_OP_UDIV: UInt32 = 78_u32
pub const D3D_OP_ULT: UInt32 = 79_u32
pub const D3D_OP_UGE: UInt32 = 80_u32
pub const D3D_OP_UMUL: UInt32 = 81_u32
pub const D3D_OP_UMAD: UInt32 = 82_u32
pub const D3D_OP_UMAX: UInt32 = 83_u32
pub const D3D_OP_UMIN: UInt32 = 84_u32
pub const D3D_OP_USHR: UInt32 = 85_u32
pub const D3D_OP_UTOF: UInt32 = 86_u32
pub const D3D_OP_XOR: UInt32 = 87_u32
pub const D3D_OP_DCL_RESOURCE: UInt32 = 88_u32
pub const D3D_OP_DCL_CONSTANT_BUFFER: UInt32 = 89_u32
pub const D3D_OP_DCL_SAMPLER: UInt32 = 90_u32
pub const D3D_OP_DCL_INDEX_RANGE: UInt32 = 91_u32
pub const D3D_OP_DCL_GS_OUTPUT_PRIM_TOPOLOGY: UInt32 = 92_u32
pub const D3D_OP_DCL_GS_INPUT_PRIMITIVE: UInt32 = 93_u32
pub const D3D_OP_DCL_MAX_OUTPUT_VERTEX_COUNT: UInt32 = 94_u32
pub const D3D_OP_DCL_INPUT: UInt32 = 95_u32
pub const D3D_OP_DCL_INPUT_SGV: UInt32 = 96_u32
pub const D3D_OP_DCL_INPUT_SIV: UInt32 = 97_u32
pub const D3D_OP_DCL_INPUT_PS: UInt32 = 98_u32
pub const D3D_OP_DCL_INPUT_PS_SGV: UInt32 = 99_u32
pub const D3D_OP_DCL_INPUT_PS_SIV: UInt32 = 100_u32
pub const D3D_OP_DCL_OUTPUT: UInt32 = 101_u32
pub const D3D_OP_DCL_OUTPUT_SGV: UInt32 = 102_u32
pub const D3D_OP_DCL_OUTPUT_SIV: UInt32 = 103_u32
pub const D3D_OP_DCL_TEMPS: UInt32 = 104_u32
pub const D3D_OP_DCL_INDEXABLE_TEMP: UInt32 = 105_u32
pub const D3D_OP_DCL_GLOBAL_FLAGS: UInt32 = 106_u32

# SM 4.1 / 5.0+ opcodes
pub const D3D_OP_LOD: UInt32 = 108_u32
pub const D3D_OP_GATHER4: UInt32 = 109_u32
pub const D3D_OP_SAMPLE_POS: UInt32 = 110_u32
pub const D3D_OP_SAMPLE_INFO: UInt32 = 111_u32
pub const D3D_OP_HS_DECLS: UInt32 = 113_u32
pub const D3D_OP_HS_CONTROL_POINT_PHASE: UInt32 = 114_u32
pub const D3D_OP_HS_FORK_PHASE: UInt32 = 115_u32
pub const D3D_OP_HS_JOIN_PHASE: UInt32 = 116_u32
pub const D3D_OP_EMIT_STREAM: UInt32 = 117_u32
pub const D3D_OP_CUT_STREAM: UInt32 = 118_u32
pub const D3D_OP_EMITTHENCUT_STREAM: UInt32 = 119_u32
pub const D3D_OP_INTERFACE_CALL: UInt32 = 120_u32
pub const D3D_OP_BUFINFO: UInt32 = 121_u32
pub const D3D_OP_DERIV_RTX_COARSE: UInt32 = 122_u32
pub const D3D_OP_DERIV_RTX_FINE: UInt32 = 123_u32
pub const D3D_OP_DERIV_RTY_COARSE: UInt32 = 124_u32
pub const D3D_OP_DERIV_RTY_FINE: UInt32 = 125_u32
pub const D3D_OP_GATHER4_C: UInt32 = 126_u32
pub const D3D_OP_GATHER4_PO: UInt32 = 127_u32
pub const D3D_OP_GATHER4_PO_C: UInt32 = 128_u32
pub const D3D_OP_RCP: UInt32 = 129_u32
pub const D3D_OP_F32TOF16: UInt32 = 130_u32
pub const D3D_OP_F16TOF32: UInt32 = 131_u32
pub const D3D_OP_UADDC: UInt32 = 132_u32
pub const D3D_OP_USUBB: UInt32 = 133_u32
pub const D3D_OP_COUNTBITS: UInt32 = 134_u32
pub const D3D_OP_FIRSTBIT_HI: UInt32 = 135_u32
pub const D3D_OP_FIRSTBIT_LO: UInt32 = 136_u32
pub const D3D_OP_FIRSTBIT_SHI: UInt32 = 137_u32
pub const D3D_OP_UBFE: UInt32 = 138_u32
pub const D3D_OP_IBFE: UInt32 = 139_u32
pub const D3D_OP_BFI: UInt32 = 140_u32
pub const D3D_OP_BFREV: UInt32 = 141_u32
pub const D3D_OP_SWAPC: UInt32 = 142_u32
pub const D3D_OP_DCL_STREAM: UInt32 = 143_u32
pub const D3D_OP_DCL_FUNCTION_BODY: UInt32 = 144_u32
pub const D3D_OP_DCL_FUNCTION_TABLE: UInt32 = 145_u32
pub const D3D_OP_DCL_INTERFACE: UInt32 = 146_u32
pub const D3D_OP_DCL_INPUT_CONTROL_POINT_COUNT: UInt32 = 147_u32
pub const D3D_OP_DCL_OUTPUT_CONTROL_POINT_COUNT: UInt32 = 148_u32
pub const D3D_OP_DCL_TESS_DOMAIN: UInt32 = 149_u32
pub const D3D_OP_DCL_TESS_PARTITIONING: UInt32 = 150_u32
pub const D3D_OP_DCL_TESS_OUTPUT_PRIMITIVE: UInt32 = 151_u32
pub const D3D_OP_DCL_HS_MAX_TESSFACTOR: UInt32 = 152_u32
pub const D3D_OP_DCL_HS_FORK_PHASE_INSTANCE_COUNT: UInt32 = 153_u32
pub const D3D_OP_DCL_HS_JOIN_PHASE_INSTANCE_COUNT: UInt32 = 154_u32
pub const D3D_OP_DCL_THREAD_GROUP: UInt32 = 155_u32
pub const D3D_OP_DCL_UAV_TYPED: UInt32 = 156_u32
pub const D3D_OP_DCL_UAV_RAW: UInt32 = 157_u32
pub const D3D_OP_DCL_UAV_STRUCTURED: UInt32 = 158_u32
pub const D3D_OP_DCL_TGSM_RAW: UInt32 = 159_u32
pub const D3D_OP_DCL_TGSM_STRUCTURED: UInt32 = 160_u32
pub const D3D_OP_DCL_RESOURCE_RAW: UInt32 = 161_u32
pub const D3D_OP_DCL_RESOURCE_STRUCTURED: UInt32 = 162_u32
pub const D3D_OP_LD_UAV_TYPED: UInt32 = 163_u32
pub const D3D_OP_STORE_UAV_TYPED: UInt32 = 164_u32
pub const D3D_OP_LD_RAW: UInt32 = 165_u32
pub const D3D_OP_STORE_RAW: UInt32 = 166_u32
pub const D3D_OP_LD_STRUCTURED: UInt32 = 167_u32
pub const D3D_OP_STORE_STRUCTURED: UInt32 = 168_u32
pub const D3D_OP_ATOMIC_AND: UInt32 = 169_u32
pub const D3D_OP_ATOMIC_OR: UInt32 = 170_u32
pub const D3D_OP_ATOMIC_XOR: UInt32 = 171_u32
pub const D3D_OP_ATOMIC_CMP_STORE: UInt32 = 172_u32
pub const D3D_OP_ATOMIC_IADD: UInt32 = 173_u32
pub const D3D_OP_ATOMIC_IMAX: UInt32 = 174_u32
pub const D3D_OP_ATOMIC_IMIN: UInt32 = 175_u32
pub const D3D_OP_ATOMIC_UMAX: UInt32 = 176_u32
pub const D3D_OP_ATOMIC_UMIN: UInt32 = 177_u32
pub const D3D_OP_IMM_ATOMIC_ALLOC: UInt32 = 178_u32
pub const D3D_OP_IMM_ATOMIC_CONSUME: UInt32 = 179_u32
pub const D3D_OP_IMM_ATOMIC_IADD: UInt32 = 180_u32
pub const D3D_OP_IMM_ATOMIC_AND: UInt32 = 181_u32
pub const D3D_OP_IMM_ATOMIC_OR: UInt32 = 182_u32
pub const D3D_OP_IMM_ATOMIC_XOR: UInt32 = 183_u32
pub const D3D_OP_IMM_ATOMIC_EXCH: UInt32 = 184_u32
pub const D3D_OP_IMM_ATOMIC_CMP_EXCH: UInt32 = 185_u32
pub const D3D_OP_IMM_ATOMIC_IMAX: UInt32 = 186_u32
pub const D3D_OP_IMM_ATOMIC_IMIN: UInt32 = 187_u32
pub const D3D_OP_IMM_ATOMIC_UMAX: UInt32 = 188_u32
pub const D3D_OP_IMM_ATOMIC_UMIN: UInt32 = 189_u32
pub const D3D_OP_SYNC: UInt32 = 190_u32
pub const D3D_OP_DADD: UInt32 = 191_u32
pub const D3D_OP_DMAX: UInt32 = 192_u32
pub const D3D_OP_DMIN: UInt32 = 193_u32
pub const D3D_OP_DMUL: UInt32 = 194_u32
pub const D3D_OP_DEQ: UInt32 = 195_u32
pub const D3D_OP_DGE: UInt32 = 196_u32
pub const D3D_OP_DLT: UInt32 = 197_u32
pub const D3D_OP_DNE: UInt32 = 198_u32
pub const D3D_OP_DMOV: UInt32 = 199_u32
pub const D3D_OP_DMOVC: UInt32 = 200_u32
pub const D3D_OP_DTOF: UInt32 = 201_u32
pub const D3D_OP_FTOD: UInt32 = 202_u32
pub const D3D_OP_EVAL_SNAPPED: UInt32 = 203_u32
pub const D3D_OP_EVAL_SAMPLE_INDEX: UInt32 = 204_u32
pub const D3D_OP_EVAL_CENTROID: UInt32 = 205_u32
pub const D3D_OP_DCL_GS_INSTANCE_COUNT: UInt32 = 206_u32
pub const D3D_OP_DDIV: UInt32 = 210_u32
pub const D3D_OP_DFMA: UInt32 = 211_u32
pub const D3D_OP_DRCP: UInt32 = 212_u32
pub const D3D_OP_MSAD: UInt32 = 213_u32
pub const D3D_OP_DTOI: UInt32 = 214_u32
pub const D3D_OP_DTOU: UInt32 = 215_u32
pub const D3D_OP_ITOD: UInt32 = 216_u32
pub const D3D_OP_UTOD: UInt32 = 217_u32
pub const D3D_OP_CHECK_ACCESS_FULLY_MAPPED: UInt32 = 224_u32

# Operand Types (0..41 — all 42 SM 4.0–5.1 operand types)
pub const OPER_TEMP: UInt32 = 0_u32
pub const OPER_INPUT: UInt32 = 1_u32
pub const OPER_OUTPUT: UInt32 = 2_u32
pub const OPER_INDEXABLE_TEMP: UInt32 = 3_u32
pub const OPER_IMMEDIATE32: UInt32 = 4_u32
pub const OPER_IMMEDIATE64: UInt32 = 5_u32
pub const OPER_SAMPLER: UInt32 = 6_u32
pub const OPER_RESOURCE: UInt32 = 7_u32
pub const OPER_CONSTANT_BUFFER: UInt32 = 8_u32
pub const OPER_IMMEDIATE_CONSTANT_BUFFER: UInt32 = 9_u32
pub const OPER_LABEL: UInt32 = 10_u32
pub const OPER_INPUT_PRIMITIVEID: UInt32 = 11_u32
pub const OPER_OUTPUT_DEPTH: UInt32 = 12_u32
pub const OPER_NULL: UInt32 = 13_u32
pub const OPER_RASTERIZER: UInt32 = 14_u32
pub const OPER_OUTPUT_COVERAGE_MASK: UInt32 = 15_u32
pub const OPER_STREAM: UInt32 = 16_u32
pub const OPER_FUNCTION_BODY: UInt32 = 17_u32
pub const OPER_FUNCTION_TABLE: UInt32 = 18_u32
pub const OPER_INTERFACE: UInt32 = 19_u32
pub const OPER_FUNCTION_INPUT: UInt32 = 20_u32
pub const OPER_FUNCTION_OUTPUT: UInt32 = 21_u32
pub const OPER_OUTPUT_CONTROL_POINT_ID: UInt32 = 22_u32
pub const OPER_INPUT_FORK_INSTANCE_ID: UInt32 = 23_u32
pub const OPER_INPUT_JOIN_INSTANCE_ID: UInt32 = 24_u32
pub const OPER_INPUT_CONTROL_POINT: UInt32 = 25_u32
pub const OPER_OUTPUT_CONTROL_POINT: UInt32 = 26_u32
pub const OPER_INPUT_PATCH_CONSTANT: UInt32 = 27_u32
pub const OPER_INPUT_DOMAIN_POINT: UInt32 = 28_u32
pub const OPER_THIS_POINTER: UInt32 = 29_u32
pub const OPER_UAV: UInt32 = 30_u32
pub const OPER_TGSM: UInt32 = 31_u32
pub const OPER_INPUT_THREAD_ID: UInt32 = 32_u32
pub const OPER_INPUT_THREAD_GROUP_ID: UInt32 = 33_u32
pub const OPER_INPUT_THREAD_ID_IN_GROUP: UInt32 = 34_u32
pub const OPER_INPUT_COVERAGE_MASK: UInt32 = 35_u32
pub const OPER_INPUT_THREAD_ID_IN_GROUP_FLATTENED: UInt32 = 36_u32
pub const OPER_INPUT_GS_INSTANCE_ID: UInt32 = 37_u32
pub const OPER_OUTPUT_DEPTH_GREATER_EQUAL: UInt32 = 38_u32
pub const OPER_OUTPUT_DEPTH_LESS_EQUAL: UInt32 = 39_u32
pub const OPER_CYCLE_COUNTER: UInt32 = 40_u32
pub const OPER_OUTPUT_STENCIL_REF: UInt32 = 41_u32

# Selection Modes
pub const SEL_MASK: UInt32 = 0_u32
pub const SEL_SWIZZLE: UInt32 = 1_u32
pub const SEL_SELECT1: UInt32 = 2_u32

# Index Representations
pub const IDX_IMM32: UInt32 = 0_u32
pub const IDX_IMM64: UInt32 = 1_u32
pub const IDX_REL: UInt32 = 2_u32
pub const IDX_IMM32_PLUS_REL: UInt32 = 3_u32
pub const IDX_IMM64_PLUS_REL: UInt32 = 4_u32

# Operand Modifier Flags
pub const MOD_NONE: UInt32 = 0_u32
pub const MOD_NEG: UInt32 = 1_u32
pub const MOD_ABS: UInt32 = 2_u32
pub const MOD_ABS_NEG: UInt32 = 3_u32

# Customdata classes
pub const CUSTOMDATA_COMMENT: UInt32 = 0_u32
pub const CUSTOMDATA_DEBUGINFO: UInt32 = 1_u32
pub const CUSTOMDATA_OPAQUE: UInt32 = 2_u32
pub const CUSTOMDATA_DCL_ICB: UInt32 = 3_u32

# ============================================================================
# 2. Formally Verified DXBC Decoding & Mask Helpers (<60 LOC each)
# ============================================================================

pub verified total def dxbc_inst_step_valid?(pos: UInt64, inst_len: UInt64, total_dwords: UInt64) -> res: Bool
  requires pos <= total_dwords && total_dwords <= 4194304_u64
  ensures  res == (inst_len >= 1_u64 && inst_len <= total_dwords - pos)

  inst_len >= 1_u64 && inst_len <= total_dwords - pos
end

pub verified total def dxbc_decode_opcode(token: UInt32) -> res: UInt32
  ensures res == (token & 0x7FF_u32)
  ensures res <= 2047_u32

  token & 0x7FF_u32
end

pub verified total def dxbc_decode_length(token: UInt32) -> res: UInt32
  ensures res == ((token >> 24_u32) & 0x7F_u32)
  ensures res <= 127_u32

  (token >> 24_u32) & 0x7F_u32
end

# Returns the lowest set component index (0..3) of a 4-bit write mask (for Vulkan `Component = lsb(mask)`).
pub verified total def dxbc_mask_first_comp(mask: UInt32) -> res: UInt32
  ensures res <= 3_u32
  ensures (((mask & 1_u32) != 0_u32) ==> res == 0_u32)
  ensures (((mask & 1_u32) == 0_u32 && (mask & 2_u32) != 0_u32) ==> res == 1_u32)
  ensures (((mask & 1_u32) == 0_u32 && (mask & 2_u32) == 0_u32 && (mask & 4_u32) != 0_u32) ==> res == 2_u32)

  if (mask & 1_u32) != 0_u32
    0_u32
  elsif (mask & 2_u32) != 0_u32
    1_u32
  elsif (mask & 4_u32) != 0_u32
    2_u32
  else
    3_u32
  end
end

pub verified total def dxbc_mask_comp_count(mask: UInt32) -> res: UInt32
  ensures res <= 4_u32

  b0: UInt32 = if (mask & 1_u32) != 0_u32 then 1_u32 else 0_u32 end
  b1: UInt32 = if (mask & 2_u32) != 0_u32 then 1_u32 else 0_u32 end
  b2: UInt32 = if (mask & 4_u32) != 0_u32 then 1_u32 else 0_u32 end
  b3: UInt32 = if (mask & 8_u32) != 0_u32 then 1_u32 else 0_u32 end
  b0 + b1 + b2 + b3
end

# ============================================================================
# 3. Decoded Operand & Instruction Structures
# ============================================================================

pub struct DxbcRelIndex
  has_rel: Bool
  oper_type: UInt32
  reg_idx: UInt32
  comp: UInt32
end

impl DxbcRelIndex
  pub def none -> DxbcRelIndex
    DxbcRelIndex.new(has_rel: false, oper_type: 0_u32, reg_idx: 0_u32, comp: 0_u32)
  end
end

pub struct DxbcOperand
  oper_type: UInt32
  num_comps: UInt32     # 0=0, 1=1, 2=4
  sel_mode: UInt32      # SEL_MASK / SEL_SWIZZLE / SEL_SELECT1
  write_mask: UInt32    # 4-bit xyzw
  swizzle: FixedArray[UInt32, 4]
  modifier: UInt32      # MOD_NONE / MOD_NEG / MOD_ABS / MOD_ABS_NEG
  index_dim: UInt32     # 0..3
  idx0: UInt32
  idx1: UInt32
  idx2: UInt32
  rel0: DxbcRelIndex
  rel1: DxbcRelIndex
  imm32: FixedArray[UInt32, 4]
  imm_count: UInt32
end

pub struct DxbcInst
  opcode: UInt32
  controls: UInt32
  saturate: Bool
  test_nonzero: Bool
  precise_mask: UInt32
  has_tex_offset: Bool
  tex_off_u: Int32
  tex_off_v: Int32
  tex_off_w: Int32
  ext_res_dim: UInt32
  ext_res_ret_type: UInt32
  operands: Array[DxbcOperand]
  raw_extras: Array[UInt32] # Extra raw words for declarations (stride, thread group, sysval, etc.)
end

pub struct DxbcProgram
  shader_type: UInt32   # 0=PS, 1=VS, 2=GS, 3=HS, 4=DS, 5=CS
  major: UInt32
  minor: UInt32
  icb_words: Array[UInt32] # Immediate Constant Buffer 4-component vec4s (4 u32 per entry)
  insts: Array[DxbcInst]
end

# ============================================================================
# 4. Operand & Instruction Stream Decoder
# ============================================================================

def sign_extend_4bit(v: UInt32) -> Int32
  n = v & 0x0F_u32
  if (n & 0x08_u32) != 0_u32
    (n.to_i32) - 16_i32
  else
    n.to_i32
  end
end

def is_decl_opcode?(op: UInt32) -> Bool
  (op >= D3D_OP_DCL_RESOURCE && op <= D3D_OP_DCL_GLOBAL_FLAGS) ||
  (op >= D3D_OP_DCL_STREAM && op <= D3D_OP_DCL_RESOURCE_STRUCTURED) ||
  op == D3D_OP_DCL_GS_INSTANCE_COUNT
end

def decode_rel_index(dwords: Array[UInt32], mut pos: Int64, end_pos: Int64) -> Result[(DxbcRelIndex, Int64), cont.DxbcError]
  if pos >= end_pos
    return Err(cont.DxbcError::InvalidShaderBytecode)
  end
  tok = dwords[pos]
  pos += 1
  op_ty = (tok >> 12_u32) & 0xFF_u32
  num_c = tok & 0x3_u32
  sel_m = (tok >> 2_u32) & 0x3_u32
  comp: UInt32 = if num_c == 2_u32 && sel_m == SEL_SELECT1 then (tok >> 4_u32) & 0x3_u32 else 0_u32 end
  idim = (tok >> 20_u32) & 0x3_u32
  ext = ((tok >> 31_u32) & 1_u32) != 0_u32
  while ext && pos < end_pos
    et = dwords[pos]
    pos += 1
    ext = ((et >> 31_u32) & 1_u32) != 0_u32
  end
  reg_idx: UInt32 = 0_u32
  if idim >= 1_u32
    if pos >= end_pos
      return Err(cont.DxbcError::InvalidShaderBytecode)
    end
    reg_idx = dwords[pos]
    pos += 1
  end
  if idim >= 2_u32
    if pos >= end_pos
      return Err(cont.DxbcError::InvalidShaderBytecode)
    end
    pos += 1
  end
  Ok((DxbcRelIndex.new(has_rel: true, oper_type: op_ty, reg_idx: reg_idx, comp: comp), pos))
end

def decode_operand(dwords: Array[UInt32], start_pos: Int64, end_pos: Int64) -> Result[(DxbcOperand, Int64), cont.DxbcError]
  if start_pos >= end_pos
    return Err(cont.DxbcError::InvalidShaderBytecode)
  end
  pos = start_pos
  tok = dwords[pos]
  pos += 1

  num_comps = tok & 0x3_u32
  sel_mode = (tok >> 2_u32) & 0x3_u32
  oper_type = (tok >> 12_u32) & 0xFF_u32
  index_dim = (tok >> 20_u32) & 0x3_u32
  ext = ((tok >> 31_u32) & 1_u32) != 0_u32

  write_mask: UInt32 = 0x0F_u32
  swizzle: FixedArray[UInt32, 4] = FixedArray.filled(0_u32)
  swizzle[0] = 0_u32; swizzle[1] = 1_u32; swizzle[2] = 2_u32; swizzle[3] = 3_u32

  if num_comps == 2_u32
    if sel_mode == SEL_MASK
      write_mask = (tok >> 4_u32) & 0x0F_u32
    elsif sel_mode == SEL_SWIZZLE
      swizzle[0] = (tok >> 4_u32) & 0x3_u32
      swizzle[1] = (tok >> 6_u32) & 0x3_u32
      swizzle[2] = (tok >> 8_u32) & 0x3_u32
      swizzle[3] = (tok >> 10_u32) & 0x3_u32
    elsif sel_mode == SEL_SELECT1
      c = (tok >> 4_u32) & 0x3_u32
      swizzle[0] = c; swizzle[1] = c; swizzle[2] = c; swizzle[3] = c
      write_mask = 1_u32 << c
    end
  elsif num_comps == 1_u32
    write_mask = 1_u32
    swizzle[0] = 0_u32; swizzle[1] = 0_u32; swizzle[2] = 0_u32; swizzle[3] = 0_u32
  end

  modifier: UInt32 = MOD_NONE
  while ext
    if pos >= end_pos
      return Err(cont.DxbcError::InvalidShaderBytecode)
    end
    et = dwords[pos]
    pos += 1
    etype = et & 0x3F_u32
    if etype == 1_u32 # EXTENDED_OPERAND_MODIFIER
      modifier = (et >> 6_u32) & 0xFF_u32
    end
    ext = ((et >> 31_u32) & 1_u32) != 0_u32
  end

  imm32: FixedArray[UInt32, 4] = FixedArray.filled(0_u32)
  imm_count: UInt32 = 0_u32
  if oper_type == OPER_IMMEDIATE32 || oper_type == OPER_IMMEDIATE64
    cnt: Int64 = if oper_type == OPER_IMMEDIATE64
      # DXBC IMMEDIATE64: 1-comp = 1 double (2 dwords), 4-comp = 2 doubles (4 dwords)
      if num_comps == 2_u32 then 4 elsif num_comps == 1_u32 then 2 else 0 end
    else
      if num_comps == 2_u32 then 4 elsif num_comps == 1_u32 then 1 else 0 end
    end
    if pos + cnt > end_pos
      return Err(cont.DxbcError::InvalidShaderBytecode)
    end
    k: Int64 = 0
    while k < cnt
      if k < 4
        imm32[k] = dwords[pos + k]
      end
      k += 1
    end
    pos += cnt
    imm_count = cnt.to_u32
  end

  idx0: UInt32 = 0_u32
  idx1: UInt32 = 0_u32
  idx2: UInt32 = 0_u32
  rel0 = DxbcRelIndex.none
  rel1 = DxbcRelIndex.none

  d: UInt32 = 0_u32
  while d < index_dim
    rep = (tok >> (22_u32 + d * 3_u32)) & 0x7_u32
    val: UInt32 = 0_u32
    rel = DxbcRelIndex.none
    if rep == IDX_IMM32
      return Err(cont.DxbcError::InvalidShaderBytecode) if pos >= end_pos
      val = dwords[pos]
      pos += 1
    elsif rep == IDX_IMM64
      return Err(cont.DxbcError::InvalidShaderBytecode) if pos + 2 > end_pos
      val = dwords[pos]
      pos += 2
    elsif rep == IDX_REL
      (r, np) = try decode_rel_index(dwords, mut pos, end_pos)
      rel = r
      pos = np
    elsif rep == IDX_IMM32_PLUS_REL
      return Err(cont.DxbcError::InvalidShaderBytecode) if pos >= end_pos
      val = dwords[pos]
      pos += 1
      (r, np) = try decode_rel_index(dwords, mut pos, end_pos)
      rel = r
      pos = np
    elsif rep == IDX_IMM64_PLUS_REL
      return Err(cont.DxbcError::InvalidShaderBytecode) if pos + 2 > end_pos
      val = dwords[pos]
      pos += 2
      (r, np) = try decode_rel_index(dwords, mut pos, end_pos)
      rel = r
      pos = np
    end
    if d == 0_u32
      idx0 = val; rel0 = rel
    elsif d == 1_u32
      idx1 = val; rel1 = rel
    else
      idx2 = val
    end
    d += 1_u32
  end

  Ok((DxbcOperand.new(
    oper_type: oper_type,
    num_comps: num_comps,
    sel_mode: sel_mode,
    write_mask: write_mask,
    swizzle: swizzle,
    modifier: modifier,
    index_dim: index_dim,
    idx0: idx0,
    idx1: idx1,
    idx2: idx2,
    rel0: rel0,
    rel1: rel1,
    imm32: imm32,
    imm_count: imm_count
  ), pos))
end

pub def decode_dxbc_program(data: Bytes, shader_chunk: cont.DxbcChunkRef) -> Result[DxbcProgram, cont.DxbcError]
  if shader_chunk.data_size < 8_u64 || (shader_chunk.data_size % 4_u64) != 0_u64
    return Err(cont.DxbcError::InvalidShaderBytecode)
  end
  total_dwords = shader_chunk.data_size / 4_u64
  if total_dwords > 4194304_u64
    return Err(cont.DxbcError::InvalidShaderBytecode)
  end

  dwords = Array[UInt32].with_capacity(total_dwords)
  w: UInt64 = 0_u64
  while w < total_dwords
    dwords.push!(cache.read_le_u32_bytes(data, shader_chunk.data_offset + w * 4_u64))
    w += 1_u64
  end

  ver_tok = dwords[0]
  declared_len = dwords[1].to_u64
  if declared_len < 2_u64 || declared_len > total_dwords
    return Err(cont.DxbcError::InvalidShaderBytecode)
  end

  shader_type = (ver_tok >> 16_u32) & 0xFFFF_u32
  major = (ver_tok >> 4_u32) & 0x0F_u32
  minor = ver_tok & 0x0F_u32

  icb_words = Array[UInt32].new
  insts = Array[DxbcInst].with_capacity(64_u64)

  pos: UInt64 = 2_u64
  while pos < declared_len
    tok = dwords[pos.to_i64]
    opcode = dxbc_decode_opcode(tok)

    if opcode == D3D_OP_CUSTOMDATA
      if pos + 2_u64 > declared_len
        return Err(cont.DxbcError::InvalidShaderBytecode)
      end
      cd_class = (tok >> 11_u32) & 0x1F_u32
      cd_len = dwords[(pos + 1_u64).to_i64].to_u64
      if cd_len < 2_u64 || !dxbc_inst_step_valid?(pos, cd_len, declared_len)
        return Err(cont.DxbcError::InvalidShaderBytecode)
      end
      if cd_class == CUSTOMDATA_DCL_ICB
        k: UInt64 = 2_u64
        while k < cd_len
          icb_words.push!(dwords[(pos + k).to_i64])
          k += 1_u64
        end
      end
      pos += cd_len
      next
    end

    inst_len = dxbc_decode_length(tok).to_u64
    if !dxbc_inst_step_valid?(pos, inst_len, declared_len)
      return Err(cont.DxbcError::InvalidShaderBytecode)
    end
    end_pos = (pos + inst_len).to_i64
    cur = pos.to_i64 + 1

    controls = (tok >> 11_u32) & 0x1FFF_u32
    saturate = ((tok >> 13_u32) & 1_u32) != 0_u32
    test_nonzero = ((tok >> 18_u32) & 1_u32) != 0_u32
    precise_mask = (tok >> 19_u32) & 0x0F_u32

    has_tex_offset = false
    tex_off_u: Int32 = 0_i32
    tex_off_v: Int32 = 0_i32
    tex_off_w: Int32 = 0_i32
    ext_res_dim: UInt32 = 0_u32
    ext_res_ret_type: UInt32 = 0_u32

    ext = ((tok >> 31_u32) & 1_u32) != 0_u32
    while ext
      return Err(cont.DxbcError::InvalidShaderBytecode) if cur >= end_pos
      et = dwords[cur]
      cur += 1
      etype = et & 0x3F_u32
      if etype == 1_u32 # SAMPLE_CONTROLS
        has_tex_offset = true
        tex_off_u = sign_extend_4bit((et >> 9_u32) & 0x0F_u32)
        tex_off_v = sign_extend_4bit((et >> 13_u32) & 0x0F_u32)
        tex_off_w = sign_extend_4bit((et >> 17_u32) & 0x0F_u32)
      elsif etype == 2_u32 # RESOURCE_DIM
        ext_res_dim = (et >> 6_u32) & 0x1F_u32
      elsif etype == 3_u32 # RESOURCE_RETURN_TYPE
        ext_res_ret_type = (et >> 6_u32) & 0xFFFF_u32
      end
      ext = ((et >> 31_u32) & 1_u32) != 0_u32
    end

    operands = Array[DxbcOperand].new
    raw_extras = Array[UInt32].new

    if is_decl_opcode?(opcode)
      # Special declarations whose trailing tokens are raw immediate DWORDs rather than operands
      if opcode == D3D_OP_DCL_TEMPS || opcode == D3D_OP_DCL_INDEXABLE_TEMP ||
         opcode == D3D_OP_DCL_THREAD_GROUP || opcode == D3D_OP_DCL_MAX_OUTPUT_VERTEX_COUNT ||
         opcode == D3D_OP_DCL_HS_MAX_TESSFACTOR || opcode == D3D_OP_DCL_GS_INSTANCE_COUNT ||
         opcode == D3D_OP_DCL_HS_FORK_PHASE_INSTANCE_COUNT || opcode == D3D_OP_DCL_HS_JOIN_PHASE_INSTANCE_COUNT ||
         opcode == D3D_OP_DCL_GLOBAL_FLAGS || opcode == D3D_OP_DCL_GS_INPUT_PRIMITIVE ||
         opcode == D3D_OP_DCL_GS_OUTPUT_PRIM_TOPOLOGY || opcode == D3D_OP_DCL_INPUT_CONTROL_POINT_COUNT ||
         opcode == D3D_OP_DCL_OUTPUT_CONTROL_POINT_COUNT || opcode == D3D_OP_DCL_TESS_DOMAIN ||
         opcode == D3D_OP_DCL_TESS_PARTITIONING || opcode == D3D_OP_DCL_TESS_OUTPUT_PRIMITIVE
        while cur < end_pos
          raw_extras.push!(dwords[cur])
          cur += 1
        end
      elsif opcode == D3D_OP_DCL_INPUT_SGV || opcode == D3D_OP_DCL_INPUT_SIV ||
            opcode == D3D_OP_DCL_INPUT_PS_SGV || opcode == D3D_OP_DCL_INPUT_PS_SIV ||
            opcode == D3D_OP_DCL_OUTPUT_SGV || opcode == D3D_OP_DCL_OUTPUT_SIV
        # First token is operand, trailing token is SystemValue Name DWORD
        if cur < end_pos
          (op0, next_cur) = try decode_operand(dwords, cur, end_pos)
          operands.push!(op0)
          cur = next_cur
        end
        while cur < end_pos
          raw_extras.push!(dwords[cur])
          cur += 1
        end
      elsif opcode == D3D_OP_DCL_RESOURCE || opcode == D3D_OP_DCL_RESOURCE_RAW ||
            opcode == D3D_OP_DCL_UAV_TYPED || opcode == D3D_OP_DCL_UAV_RAW ||
            opcode == D3D_OP_DCL_UAV_STRUCTURED || opcode == D3D_OP_DCL_RESOURCE_STRUCTURED ||
            opcode == D3D_OP_DCL_TGSM_RAW || opcode == D3D_OP_DCL_TGSM_STRUCTURED ||
            opcode == D3D_OP_DCL_CONSTANT_BUFFER || opcode == D3D_OP_DCL_SAMPLER ||
            opcode == D3D_OP_DCL_INDEX_RANGE
        if cur < end_pos
          (op0, next_cur) = try decode_operand(dwords, cur, end_pos)
          operands.push!(op0)
          cur = next_cur
        end
        while cur < end_pos
          raw_extras.push!(dwords[cur])
          cur += 1
        end
      else
        while cur < end_pos
          (opx, next_cur) = try decode_operand(dwords, cur, end_pos)
          operands.push!(opx)
          cur = next_cur
        end
      end
    else
      while cur < end_pos
        (opx, next_cur) = try decode_operand(dwords, cur, end_pos)
        operands.push!(opx)
        cur = next_cur
      end
    end

    insts.push!(DxbcInst.new(
      opcode: opcode,
      controls: controls,
      saturate: saturate,
      test_nonzero: test_nonzero,
      precise_mask: precise_mask,
      has_tex_offset: has_tex_offset,
      tex_off_u: tex_off_u,
      tex_off_v: tex_off_v,
      tex_off_w: tex_off_w,
      ext_res_dim: ext_res_dim,
      ext_res_ret_type: ext_res_ret_type,
      operands: take operands,
      raw_extras: take raw_extras
    ))
    pos += inst_len
  end

  Ok(DxbcProgram.new(
    shader_type: shader_type,
    major: major,
    minor: minor,
    icb_words: take icb_words,
    insts: take insts
  ))
end
