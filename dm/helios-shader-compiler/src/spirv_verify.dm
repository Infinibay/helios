# Helios Shader Compiler — Formally Verified SPIR-V §2.4 Structural & Logical-Only Verifier
# Owns:    Compile-time proved §2.4 section ordering, SSA ID bounds, instruction framing, and BDA ban
# Flow:    spirv_emit.finish -> spirv_verify.validate_spirv_words -> Validated SPIR-V output
# Safety:  100% pure Demantoid; every kernel <60 LOC under dm verify 4096-branch cap

module HeliosShaderSpirvVerify

import spirv_ops as ops

pub enum SpirvCheckError =
  | InvalidLength(UInt64)
  | TooLarge(UInt64)
  | BadMagic(UInt32)
  | UnsupportedVersion(UInt32)
  | InvalidHeader
  | TruncatedInstruction(UInt64)
  | ForbiddenBdaDetected(UInt32)
  | SectionOrderViolation(UInt32, UInt32)
  | IdOutOfBounds(UInt32, UInt32)
  | MissingMemoryModel

# ============================================================================
# 1. Formally Verified Structural & Safety Kernels (Matches helios-host/cache.dm)
# ============================================================================

pub verified total def spirv_byte_len_valid?(byte_len: UInt64) -> res: Bool
  ensures res == (byte_len >= 20_u64 && byte_len <= 16777216_u64 && (byte_len % 4_u64) == 0_u64)

  byte_len >= ops.MIN_SPIRV_BYTES && byte_len <= ops.MAX_SPIRV_BYTES && (byte_len % 4_u64) == 0_u64
end

pub verified total def spirv_version_supported?(version_word: UInt32) -> res: Bool
  ensures res == (((version_word >> 16_u32) & 0xFF_u32) == 1_u32 && ((version_word >> 8_u32) & 0xFF_u32) <= 6_u32)

  major = (version_word >> 16_u32) & 0xFF_u32
  minor = (version_word >> 8_u32) & 0xFF_u32
  major == 1_u32 && minor <= 6_u32
end

pub verified total def spirv_inst_step_valid?(idx: UInt64, word_count: UInt64, total_words: UInt64) -> res: Bool
  requires idx <= total_words && total_words <= 4194304_u64
  ensures  res == (word_count >= 1_u64 && word_count <= total_words - idx)

  word_count >= 1_u64 && word_count <= total_words - idx
end

pub verified total def spirv_id_in_bound?(id: UInt32, id_bound: UInt32) -> res: Bool
  ensures res == (id >= 1_u32 && id < id_bound)

  id >= 1_u32 && id < id_bound
end

# Maps SPIR-V opcodes to their canonical §2.4 module layout section index (0..=10).
# 0: Capability, 1: Extension, 2: ExtInstImport, 3: MemoryModel, 4: EntryPoint,
# 5: ExecutionMode, 6: Debug (String/Source/Name), 7: Annotations (Decorate),
# 8: Types/Constants/GlobalVars, 9: Functions
pub verified total def spirv_section_rank(opcode: UInt32, in_function: Bool) -> res: UInt32
  ensures res <= 9_u32
  ensures (in_function ==> res == 9_u32)
  ensures (!in_function && opcode == 17_u32 ==> res == 0_u32)
  ensures (!in_function && opcode == 10_u32 ==> res == 1_u32)
  ensures (!in_function && opcode == 11_u32 ==> res == 2_u32)
  ensures (!in_function && opcode == 14_u32 ==> res == 3_u32)
  ensures (!in_function && opcode == 15_u32 ==> res == 4_u32)
  ensures (!in_function && opcode == 16_u32 ==> res == 5_u32)

  return 9_u32 if in_function
  if opcode == ops.OP_CAPABILITY
    0_u32
  elsif opcode == ops.OP_EXTENSION
    1_u32
  elsif opcode == ops.OP_EXT_INST_IMPORT
    2_u32
  elsif opcode == ops.OP_MEMORY_MODEL
    3_u32
  elsif opcode == ops.OP_ENTRY_POINT
    4_u32
  elsif opcode == ops.OP_EXECUTION_MODE
    5_u32
  elsif opcode == ops.OP_STRING || opcode == ops.OP_SOURCE_EXTENSION || opcode == ops.OP_SOURCE ||
        opcode == ops.OP_SOURCE_CONTINUED || opcode == ops.OP_NAME || opcode == ops.OP_MEMBER_NAME
    6_u32
  elsif opcode == ops.OP_DECORATE || opcode == ops.OP_MEMBER_DECORATE ||
        opcode == ops.OP_DECORATION_GROUP || opcode == ops.OP_GROUP_DECORATE ||
        opcode == ops.OP_GROUP_MEMBER_DECORATE
    7_u32
  elsif opcode == ops.OP_FUNCTION
    9_u32
  else
    8_u32
  end
end

pub verified total def spirv_section_monotonic?(prev_sec: UInt32, next_sec: UInt32) -> res: Bool
  requires prev_sec <= 9_u32 && next_sec <= 9_u32
  ensures  res == (prev_sec <= next_sec)

  prev_sec <= next_sec
end

# Detects any forbidden BDA instruction (`OpCapability PhysicalStorageBufferAddresses` or non-Logical `OpMemoryModel`).
pub verified total def spirv_inst_forbids_bda?(opcode: UInt32, arg0: UInt32) -> res: Bool
  ensures (opcode == 17_u32 ==> res == (arg0 == 5347_u32))
  ensures (opcode == 14_u32 ==> res == (arg0 != 0_u32))
  ensures (opcode != 17_u32 && opcode != 14_u32 ==> res == false)

  if opcode == ops.OP_CAPABILITY
    ops.spv_is_forbidden_bda_cap?(arg0)
  elsif opcode == ops.OP_MEMORY_MODEL
    !ops.spv_is_logical_addr_model?(arg0)
  else
    false
  end
end

# ============================================================================
# 2. Runtime Module Structural Validator (Pre-Return Self-Gate)
# ============================================================================

def opcode_result_id_offset(opcode: UInt32) -> Int64
  # Returns word offset (1 or 2) of the Result <id> operand, or 0 if no result ID.
  if opcode == ops.OP_EXT_INST_IMPORT ||
     opcode == ops.OP_TYPE_VOID || opcode == ops.OP_TYPE_BOOL || opcode == ops.OP_TYPE_INT ||
     opcode == ops.OP_TYPE_FLOAT || opcode == ops.OP_TYPE_VECTOR || opcode == ops.OP_TYPE_MATRIX ||
     opcode == ops.OP_TYPE_IMAGE || opcode == ops.OP_TYPE_SAMPLER || opcode == ops.OP_TYPE_SAMPLED_IMAGE ||
     opcode == ops.OP_TYPE_ARRAY || opcode == ops.OP_TYPE_RUNTIME_ARRAY || opcode == ops.OP_TYPE_STRUCT ||
     opcode == ops.OP_TYPE_POINTER || opcode == ops.OP_TYPE_FUNCTION || opcode == ops.OP_LABEL ||
     opcode == ops.OP_STRING || opcode == ops.OP_DECORATION_GROUP
    1
  elsif opcode == ops.OP_CONSTANT_TRUE || opcode == ops.OP_CONSTANT_FALSE || opcode == ops.OP_CONSTANT ||
        opcode == ops.OP_CONSTANT_COMPOSITE || opcode == ops.OP_CONSTANT_NULL ||
        opcode == ops.OP_SPEC_CONSTANT_TRUE || opcode == ops.OP_SPEC_CONSTANT_FALSE ||
        opcode == ops.OP_SPEC_CONSTANT || opcode == ops.OP_FUNCTION || opcode == ops.OP_FUNCTION_PARAMETER ||
        opcode == ops.OP_FUNCTION_CALL || opcode == ops.OP_VARIABLE || opcode == ops.OP_LOAD ||
        opcode == ops.OP_ACCESS_CHAIN || opcode == ops.OP_EXT_INST || opcode == ops.OP_PHI ||
        opcode == ops.OP_UNDEF || opcode == ops.OP_BITCAST || opcode == ops.OP_SELECT ||
        opcode == ops.OP_COMPOSITE_CONSTRUCT || opcode == ops.OP_COMPOSITE_EXTRACT ||
        opcode == ops.OP_COMPOSITE_INSERT || opcode == ops.OP_VECTOR_SHUFFLE ||
        opcode == ops.OP_VECTOR_EXTRACT_DYNAMIC || opcode == ops.OP_VECTOR_INSERT_DYNAMIC ||
        opcode == ops.OP_ARRAY_LENGTH ||
        opcode == ops.OP_SAMPLED_IMAGE || opcode == ops.OP_IMAGE_SAMPLE_IMPLICIT_LOD ||
        opcode == ops.OP_IMAGE_SAMPLE_EXPLICIT_LOD || opcode == ops.OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD ||
        opcode == ops.OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD || opcode == ops.OP_IMAGE_FETCH ||
        opcode == ops.OP_IMAGE_GATHER || opcode == ops.OP_IMAGE_DREF_GATHER || opcode == ops.OP_IMAGE_READ ||
        opcode == ops.OP_IMAGE_QUERY_SIZE_LOD || opcode == ops.OP_IMAGE_QUERY_SIZE ||
        opcode == ops.OP_IMAGE_QUERY_LOD || opcode == ops.OP_IMAGE_QUERY_LEVELS || opcode == ops.OP_IMAGE_QUERY_SAMPLES ||
        opcode == ops.OP_CONVERT_F_TO_U || opcode == ops.OP_CONVERT_F_TO_S ||
        opcode == ops.OP_CONVERT_S_TO_F || opcode == ops.OP_CONVERT_U_TO_F ||
        opcode == ops.OP_U_CONVERT || opcode == ops.OP_S_CONVERT || opcode == ops.OP_F_CONVERT ||
        opcode == ops.OP_F_NEGATE || opcode == ops.OP_S_NEGATE ||
        opcode == ops.OP_I_ADD || opcode == ops.OP_F_ADD || opcode == ops.OP_I_SUB || opcode == ops.OP_F_SUB ||
        opcode == ops.OP_I_MUL || opcode == ops.OP_F_MUL || opcode == ops.OP_U_DIV || opcode == ops.OP_S_DIV ||
        opcode == ops.OP_F_DIV || opcode == ops.OP_U_MOD || opcode == ops.OP_S_REM || opcode == ops.OP_S_MOD ||
        opcode == ops.OP_F_REM || opcode == ops.OP_F_MOD ||
        opcode == ops.OP_VECTOR_TIMES_SCALAR || opcode == ops.OP_MATRIX_TIMES_SCALAR ||
        opcode == ops.OP_VECTOR_TIMES_MATRIX || opcode == ops.OP_MATRIX_TIMES_VECTOR ||
        opcode == ops.OP_MATRIX_TIMES_MATRIX || opcode == ops.OP_DOT ||
        opcode == ops.OP_I_ADD_CARRY || opcode == ops.OP_I_SUB_BORROW ||
        opcode == ops.OP_U_MUL_EXTENDED || opcode == ops.OP_S_MUL_EXTENDED ||
        opcode == ops.OP_ANY || opcode == ops.OP_ALL || opcode == ops.OP_IS_NAN || opcode == ops.OP_IS_INF ||
        (opcode >= ops.OP_LOGICAL_EQUAL && opcode <= ops.OP_BIT_COUNT) ||
        (opcode >= ops.OP_DPDX && opcode <= ops.OP_DPDY_COARSE) ||
        (opcode >= ops.OP_ATOMIC_LOAD && opcode <= ops.OP_ATOMIC_XOR && opcode != ops.OP_ATOMIC_STORE) ||
        (opcode >= ops.OP_GROUP_NON_UNIFORM_ELECT && opcode <= ops.OP_GROUP_NON_UNIFORM_QUAD_SWAP) ||
        opcode == ops.OP_IS_HELPER_INVOCATION_EXT
    2
  else
    0
  end
end

def words_match_utf8_ext?(words: Array[UInt32], start: Int64, word_len: Int64, target: StrView) -> Bool
  enc = ops.spv_encode_utf8_words(target)
  return false if word_len != enc.size
  i: Int64 = 0
  while i < word_len
    return false if words[start + i] != enc[i]
    i += 1
  end
  true
end

pub def validate_spirv_words(words: Array[UInt32]) -> Result[Unit, SpirvCheckError]
  total_words = words.size.to_u64
  byte_len = total_words * 4_u64
  if byte_len < ops.MIN_SPIRV_BYTES
    return Err(SpirvCheckError::InvalidLength(byte_len))
  end
  if byte_len > ops.MAX_SPIRV_BYTES
    return Err(SpirvCheckError::TooLarge(byte_len))
  end
  if words[0] != ops.SPIRV_MAGIC
    return Err(SpirvCheckError::BadMagic(words[0]))
  end
  if !spirv_version_supported?(words[1])
    return Err(SpirvCheckError::UnsupportedVersion(words[1]))
  end
  id_bound = words[3]
  schema = words[4]
  if id_bound == 0_u32 || schema != 0_u32
    return Err(SpirvCheckError::InvalidHeader)
  end

  idx: UInt64 = 5_u64
  prev_sec: UInt32 = 0_u32
  in_fn = false
  saw_mem_model = false

  while idx < total_words
    w0 = words[idx.to_i64]
    wc = (w0 >> 16_u32).to_u64
    opcode = w0 & 0xFFFF_u32
    if !spirv_inst_step_valid?(idx, wc, total_words)
      return Err(SpirvCheckError::TruncatedInstruction(idx))
    end
    arg0: UInt32 = if wc >= 2_u64 then words[(idx + 1_u64).to_i64] else 0_u32 end
    if spirv_inst_forbids_bda?(opcode, arg0)
      return Err(SpirvCheckError::ForbiddenBdaDetected(arg0))
    end
    if opcode == ops.OP_EXTENSION && wc >= 2_u64
      ext_wlen = (wc - 1_u64).to_i64
      ext_start = idx.to_i64 + 1
      if words_match_utf8_ext?(words, ext_start, ext_wlen, "SPV_KHR_physical_storage_buffer") ||
         words_match_utf8_ext?(words, ext_start, ext_wlen, "SPV_EXT_physical_storage_buffer")
        return Err(SpirvCheckError::ForbiddenBdaDetected(ops.CAP_FORBIDDEN_PHYS_SB_ADDRS))
      end
    end
    if opcode == ops.OP_MEMORY_MODEL
      if wc != 3_u64
        return Err(SpirvCheckError::TruncatedInstruction(idx))
      end
      arg1 = words[(idx + 2_u64).to_i64]
      if arg1 != ops.MEM_MODEL_GLSL450
        return Err(SpirvCheckError::ForbiddenBdaDetected(arg1))
      end
      saw_mem_model = true
    end
    sec = spirv_section_rank(opcode, in_fn)
    if !spirv_section_monotonic?(prev_sec, sec)
      return Err(SpirvCheckError::SectionOrderViolation(prev_sec, sec))
    end
    prev_sec = sec
    if opcode == ops.OP_FUNCTION
      in_fn = true
    elsif opcode == ops.OP_FUNCTION_END
      in_fn = false
    end

    res_off = opcode_result_id_offset(opcode)
    if res_off > 0 && wc > res_off.to_u64
      rid = words[idx.to_i64 + res_off]
      if !spirv_id_in_bound?(rid, id_bound)
        return Err(SpirvCheckError::IdOutOfBounds(rid, id_bound))
      end
    end

    idx += wc
  end

  if !saw_mem_model
    return Err(SpirvCheckError::MissingMemoryModel)
  end
  if in_fn
    return Err(SpirvCheckError::TruncatedInstruction(total_words))
  end
  Ok(Unit)
end
