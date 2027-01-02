# Helios Host — Pure-Demantoid BLAKE3, SPIR-V CAS (`SpirvCas`) & Pipeline Cache (`PipelineCas`)
# Owns:    BLAKE3 hashing, structural SPIR-V validation/CAS, hardware-partitioned 80B HLPC pipeline cache
# Flow:    session_vk_objs -> cache.SpirvCas / PipelineCas -> std.crypto + filesystem cache
# Failure: rejects malformed/forged SPIR-V before reaching GPU driver; never ingests untrusted guest pipeline blobs
# Debug:   HELIOS_DEBUG=gpu traces SPIR-V validation rejections and cache misses via helios_proto.debug_trace

module HeliosHostCache

import std.core.endian as endian
import std.crypto as crypto
import std.io.fs as fs
import std.io.path as path
import std.os as os
import helios_proto.events as events

# ============================================================================
# 1. Constants & Error Types
# ============================================================================

pub const SPIRV_MAGIC: UInt32 = 0x0723_0203_u32
pub const MAX_SPIRV_BYTES: UInt64 = 16777216_u64            # 16 MiB
pub const MIN_SPIRV_BYTES: UInt64 = 20_u64                  # 5 words header
pub const MIN_SPIRV_CAS_BYTES: UInt64 = 1048576_u64         # 1 MiB
pub const MAX_VERIFIED_GUEST_BLOBS: UInt64 = 32_u64
pub const MAX_VERIFIED_GUEST_BLOB_BYTES: UInt64 = 33554432_u64 # 32 MiB

const BLAKE3_CHUNK_LEN: UInt64 = 1024_u64
const BLAKE3_BLOCK_LEN: UInt64 = 64_u64
const BLAKE3_CHUNK_START: UInt32 = 1_u32
const BLAKE3_CHUNK_END: UInt32 = 2_u32
const BLAKE3_PARENT: UInt32 = 4_u32
const BLAKE3_ROOT: UInt32 = 8_u32

pub enum SpirvValidationError =
  | InvalidLength(UInt64)
  | TooLarge(UInt64)
  | BadMagic(UInt32)
  | UnsupportedVersion(UInt32)
  | InvalidHeader
  | HashMismatch
  | NotCached

# ============================================================================
# 2. Formally Verified SPIR-V & Cache Capacity Kernels
# ============================================================================

pub verified total def spirv_byte_len_valid?(byte_len: UInt64) -> res: Bool
  ensures res == (byte_len >= 20_u64 && byte_len <= 16777216_u64 && (byte_len % 4_u64) == 0_u64)

  byte_len >= MIN_SPIRV_BYTES && byte_len <= MAX_SPIRV_BYTES && (byte_len % 4_u64) == 0_u64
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

pub verified total def spirv_cas_clamp_max_bytes(requested: UInt64) -> res: UInt64
  ensures res >= 1048576_u64
  ensures (requested >= 1048576_u64 ==> res == requested)
  ensures (requested < 1048576_u64 ==> res == 1048576_u64)

  if requested < MIN_SPIRV_CAS_BYTES
    MIN_SPIRV_CAS_BYTES
  else
    requested
  end
end

pub verified total def cache_blob_size_allowed?(payload_len: UInt64, max_blob_bytes: UInt64) -> res: Bool
  ensures res == (payload_len > 0_u64 && payload_len <= max_blob_bytes)

  payload_len > 0_u64 && payload_len <= max_blob_bytes
end

pub verified total def hlpc_total_file_bytes(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 1073741824_u64
  ensures  res == 80_u64 + payload_len
  ensures  res >= 80_u64

  80_u64 + payload_len
end

# Formally verified 32-byte BLAKE3 digest equality loop (`forall k in 0...32: a[k] == b[k]`).
pub verified total def blake3_digest_eq?(a: FixedArray[UInt8, 32], b: FixedArray[UInt8, 32]) -> res: Bool
  ensures res == (forall k in 0_u64...32_u64: a[k] == b[k])

  mut i: Size = 0_u64
  while i < 32_u64
    invariant i <= 32_u64
    invariant forall k in 0_u64...i: a[k] == b[k]
    decreases 32_u64 - i

    if a[i] != b[i]
      return false
    end
    i += 1_u64
  end
  true
end

# Formally verified SPIR-V instruction stream walker (starting after 5-word header):
# proves strict forward progress and bounded instruction count with `invariant` + `decreases`.
pub verified total def spirv_walk_fixed_insts(total_words: UInt64, inst_words: UInt64) -> res: UInt64
  requires total_words >= 5_u64 && total_words <= 4194304_u64
  requires inst_words >= 1_u64 && inst_words <= 65535_u64
  ensures  res <= total_words - 5_u64

  mut pos: UInt64 = 5_u64
  mut insts: UInt64 = 0_u64
  while pos < total_words && spirv_inst_step_valid?(pos, inst_words, total_words)
    invariant pos >= 5_u64 && pos <= total_words
    invariant insts <= pos - 5_u64
    decreases total_words - pos

    pos += inst_words
    insts += 1_u64
  end
  insts
end

# ============================================================================
# 3. Pure-Demantoid Standard BLAKE3 (Official Spec, Zero Unsafe)
# ============================================================================

def blake3_iv -> FixedArray[UInt32, 8]
  out: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
  out[0] = 0x6A09_E667_u32
  out[1] = 0xBB67_AE85_u32
  out[2] = 0x3C6E_F372_u32
  out[3] = 0xA54F_F53A_u32
  out[4] = 0x510E_527F_u32
  out[5] = 0x9B05_688C_u32
  out[6] = 0x1F83_D9AB_u32
  out[7] = 0x5BE0_CD19_u32
  out
end

def blake3_rotr32(v: UInt32, n: UInt32) -> UInt32
  (v >> n) | (v << (32_u32 - n))
end

def blake3_add32(a: UInt32, b: UInt32) -> UInt32
  ((a.to_u64 + b.to_u64) & 0xFFFF_FFFF_u64).to_u32
end

def blake3_g!(mut st: FixedArray[UInt32, 16], a: Int64, b: Int64, c: Int64, d: Int64, mx: UInt32, my: UInt32)
  st[a] = blake3_add32(blake3_add32(st[a], st[b]), mx)
  st[d] = blake3_rotr32(st[d] ^ st[a], 16_u32)
  st[c] = blake3_add32(st[c], st[d])
  st[b] = blake3_rotr32(st[b] ^ st[c], 12_u32)
  st[a] = blake3_add32(blake3_add32(st[a], st[b]), my)
  st[d] = blake3_rotr32(st[d] ^ st[a], 8_u32)
  st[c] = blake3_add32(st[c], st[d])
  st[b] = blake3_rotr32(st[b] ^ st[c], 7_u32)
end

def blake3_round!(mut st: FixedArray[UInt32, 16], m: FixedArray[UInt32, 16])
  blake3_g!(mut st, 0, 4, 8,  12, m[0],  m[1])
  blake3_g!(mut st, 1, 5, 9,  13, m[2],  m[3])
  blake3_g!(mut st, 2, 6, 10, 14, m[4],  m[5])
  blake3_g!(mut st, 3, 7, 11, 15, m[6],  m[7])
  blake3_g!(mut st, 0, 5, 10, 15, m[8],  m[9])
  blake3_g!(mut st, 1, 6, 11, 12, m[10], m[11])
  blake3_g!(mut st, 2, 7, 8,  13, m[12], m[13])
  blake3_g!(mut st, 3, 4, 9,  14, m[14], m[15])
end

def blake3_permute(m: FixedArray[UInt32, 16]) -> FixedArray[UInt32, 16]
  out: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  out[0]  = m[2]
  out[1]  = m[6]
  out[2]  = m[3]
  out[3]  = m[10]
  out[4]  = m[7]
  out[5]  = m[0]
  out[6]  = m[4]
  out[7]  = m[13]
  out[8]  = m[1]
  out[9]  = m[11]
  out[10] = m[12]
  out[11] = m[5]
  out[12] = m[9]
  out[13] = m[14]
  out[14] = m[15]
  out[15] = m[8]
  out
end

def blake3_compress(
  cv: FixedArray[UInt32, 8],
  block_words: FixedArray[UInt32, 16],
  counter: UInt64,
  block_len: UInt32,
  flags: UInt32
) -> FixedArray[UInt32, 16]
  iv = blake3_iv
  mut st: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  for i in 0...8
    st[i] = cv[i]
  end
  st[8]  = iv[0]
  st[9]  = iv[1]
  st[10] = iv[2]
  st[11] = iv[3]
  st[12] = (counter & 0xFFFF_FFFF_u64).to_u32
  st[13] = (counter >> 32_u64).to_u32
  st[14] = block_len
  st[15] = flags

  mut m = block_words
  for r in 0...7
    blake3_round!(mut st, m)
    if r != 6
      m = blake3_permute(m)
    end
  end

  for k in 0...8
    st[k] = st[k] ^ st[k + 8]
    st[k + 8] = st[k + 8] ^ cv[k]
  end
  st
end

def blake3_first8(st: FixedArray[UInt32, 16]) -> FixedArray[UInt32, 8]
  out: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
  for i in 0...8
    out[i] = st[i]
  end
  out
end

def blake3_block_words_from_slice(input: Bytes, start: UInt64, len: UInt64) -> FixedArray[UInt32, 16]
  mut words: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  if len == 64_u64
    for w in 0_u64...16_u64
      words[w.to_i64] = endian.read_le_u32(input, start + w * 4_u64)
    end
    return words
  end
  mut blk: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  mut i: UInt64 = 0_u64
  while i < len && i < 64_u64
    blk[i.to_i64] = input[start + i]
    i += 1_u64
  end
  for w in 0...16
    b = w * 4
    w0 = blk[b].to_u32
    w1 = blk[b + 1].to_u32 << 8_u32
    w2 = blk[b + 2].to_u32 << 16_u32
    w3 = blk[b + 3].to_u32 << 24_u32
    words[w] = w0 | w1 | w2 | w3
  end
  words
end

struct Blake3Output
  input_cv: FixedArray[UInt32, 8]
  block_words: FixedArray[UInt32, 16]
  counter: UInt64
  block_len: UInt32
  flags: UInt32
end

impl Blake3Output
  def chaining_value -> FixedArray[UInt32, 8]
    blake3_first8(blake3_compress(@input_cv, @block_words, @counter, @block_len, @flags))
  end

  def root_hash -> FixedArray[UInt8, 32]
    words = blake3_first8(blake3_compress(@input_cv, @block_words, 0_u64, @block_len, @flags | BLAKE3_ROOT))
    mut out: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    for i in 0...8
      wv = words[i]
      out[i * 4]     = (wv & 0xFF_u32).to_u8
      out[i * 4 + 1] = ((wv >> 8_u32) & 0xFF_u32).to_u8
      out[i * 4 + 2] = ((wv >> 16_u32) & 0xFF_u32).to_u8
      out[i * 4 + 3] = ((wv >> 24_u32) & 0xFF_u32).to_u8
    end
    out
  end
end

def blake3_parent_output(left: FixedArray[UInt32, 8], right: FixedArray[UInt32, 8]) -> Blake3Output
  mut bw: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  for i in 0...8
    bw[i] = left[i]
    bw[i + 8] = right[i]
  end
  Blake3Output.new(
    input_cv: blake3_iv,
    block_words: bw,
    counter: 0_u64,
    block_len: 64_u32,
    flags: BLAKE3_PARENT
  )
end

def blake3_chunk_output(input: Bytes, chunk_start: UInt64, chunk_len: UInt64, chunk_counter: UInt64) -> Blake3Output
  mut cv = blake3_iv
  if chunk_len == 0_u64
    empty_bw: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
    return Blake3Output.new(
      input_cv: cv,
      block_words: empty_bw,
      counter: chunk_counter,
      block_len: 0_u32,
      flags: BLAKE3_CHUNK_START | BLAKE3_CHUNK_END
    )
  end

  mut pos: UInt64 = 0_u64
  mut blocks_compressed: UInt32 = 0_u32
  while chunk_len - pos > BLAKE3_BLOCK_LEN
    bw = blake3_block_words_from_slice(input, chunk_start + pos, BLAKE3_BLOCK_LEN)
    flags = if blocks_compressed == 0_u32 then BLAKE3_CHUNK_START else 0_u32 end
    cv = blake3_first8(blake3_compress(cv, bw, chunk_counter, 64_u32, flags))
    pos += BLAKE3_BLOCK_LEN
    blocks_compressed += 1_u32
  end

  rem = chunk_len - pos
  last_bw = blake3_block_words_from_slice(input, chunk_start + pos, rem)
  last_flags = BLAKE3_CHUNK_END | (if blocks_compressed == 0_u32 then BLAKE3_CHUNK_START else 0_u32 end)
  Blake3Output.new(
    input_cv: cv,
    block_words: last_bw,
    counter: chunk_counter,
    block_len: rem.to_u32,
    flags: last_flags
  )
end

def blake3_push_cv!(mut stack: Array[UInt32], cv: FixedArray[UInt32, 8])
  for i in 0...8
    stack.push!(cv[i])
  end
end

def blake3_pop_cv!(mut stack: Array[UInt32]) -> FixedArray[UInt32, 8]
  mut cv: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
  mut i: Int64 = 7
  while i >= 0
    if stack.size > 0
      cv[i] = stack[stack.size - 1]
      _ = stack.pop!
    else
      cv[i] = 0_u32
    end
    i -= 1
  end
  cv
end

pub def blake3_hash(input: Bytes) -> FixedArray[UInt8, 32]
  total = input.size
  if total <= BLAKE3_CHUNK_LEN
    return blake3_chunk_output(input, 0_u64, total, 0_u64).root_hash
  end

  mut cv_stack = Array[UInt32].with_capacity(432_u64)
  mut chunk_counter: UInt64 = 0_u64
  mut pos: UInt64 = 0_u64
  while total - pos > BLAKE3_CHUNK_LEN
    mut cv = blake3_chunk_output(input, pos, BLAKE3_CHUNK_LEN, chunk_counter).chaining_value
    mut total_chunks = chunk_counter + 1_u64
    while (total_chunks & 1_u64) == 0_u64 && cv_stack.size >= 8_u64
      left = blake3_pop_cv!(mut cv_stack)
      cv = blake3_parent_output(left, cv).chaining_value
      total_chunks = total_chunks >> 1_u64
    end
    blake3_push_cv!(mut cv_stack, cv)
    chunk_counter += 1_u64
    pos += BLAKE3_CHUNK_LEN
  end

  mut out = blake3_chunk_output(input, pos, total - pos, chunk_counter)
  while cv_stack.size >= 8_u64
    left = blake3_pop_cv!(mut cv_stack)
    out = blake3_parent_output(left, out.chaining_value)
  end
  out.root_hash
end

pub def blake3_hex(input: Bytes) -> String
  crypto.fixed32_to_hex(blake3_hash(input))
end

def fixed32_is_zero?(h: FixedArray[UInt8, 32]) -> Bool
  for i in 0...32
    return false if h[i] != 0_u8
  end
  true
end

def fixed32_eq?(a: FixedArray[UInt8, 32], b: FixedArray[UInt8, 32]) -> Bool
  crypto.ct_eq_fixed32?(a, b)
end

# ============================================================================
# 4. SPIR-V Structural Validation & `SpirvCas`
# ============================================================================

pub def validate_spirv_bytes(bytes: Bytes) -> Result[Array[UInt32], SpirvValidationError]
  len = bytes.size
  if len < MIN_SPIRV_BYTES || (len % 4_u64) != 0_u64
    return Err(SpirvValidationError::InvalidLength(len))
  end
  if len > MAX_SPIRV_BYTES
    return Err(SpirvValidationError::TooLarge(len))
  end

  # Fail-fast header validation before allocating the full `Array[UInt32]`
  hdr_magic = endian.read_le_u32(bytes, 0_u64)
  if hdr_magic != SPIRV_MAGIC
    return Err(SpirvValidationError::BadMagic(hdr_magic))
  end
  hdr_ver = endian.read_le_u32(bytes, 4_u64)
  if !spirv_version_supported?(hdr_ver)
    return Err(SpirvValidationError::UnsupportedVersion(hdr_ver))
  end
  # words[3] = ID bound (> 0), words[4] = schema (must be 0 in SPIR-V 1.x)
  hdr_bound = endian.read_le_u32(bytes, 12_u64)
  hdr_schema = endian.read_le_u32(bytes, 16_u64)
  if hdr_bound == 0_u32 || hdr_schema != 0_u32
    return Err(SpirvValidationError::InvalidHeader)
  end

  word_count_total = len / 4_u64
  mut words = Array[UInt32].with_capacity(word_count_total)
  mut off: UInt64 = 0_u64
  while off < len
    words.push!(endian.read_le_u32(bytes, off))
    off += 4_u64
  end

  # Walk every instruction word-count framing so no truncated instruction reaches the GPU driver
  mut idx: UInt64 = 5_u64
  while idx < word_count_total
    inst_wc = (words[idx] >> 16_u32).to_u64
    if !spirv_inst_step_valid?(idx, inst_wc, word_count_total)
      return Err(SpirvValidationError::InvalidHeader)
    end
    idx += inst_wc
  end

  Ok(words)
end

# RFC-0002 §4.5: Detects SPIR-V `OpCapability PhysicalStorageBufferAddresses` (opcode 17, cap 5347)
# so multi-tenant in-process sessions (`!bda_allowed`) reject raw device-pointer shaders before driver ingestion.
pub def spirv_uses_physical_storage_buffer?(words: Array[UInt32]) -> Bool
  n = words.size.to_u64
  return false if n < 5_u64 || words[0] != SPIRV_MAGIC
  mut idx: UInt64 = 5_u64
  while idx < n
    w = words[idx]
    wc = (w >> 16_u32).to_u64
    opc = w & 0xFFFF_u32
    break if wc == 0_u64 || (idx + wc) > n
    if opc == 17_u32 && wc >= 2_u64 && words[idx + 1_u64] == 5347_u32
      return true
    end
    idx += wc
  end
  false
end

pub struct ValidatedSpirv
  blake3_hash: FixedArray[UInt8, 32]
  words: Array[UInt32]
end

def clone_u32_array(src: Array[UInt32]) -> Array[UInt32]
  n = src.size.to_u64
  mut out = Array[UInt32].with_capacity(n)
  for i in 0_u64...n
    out.push!(src[i])
  end
  out
end

def clone_u8_array(src: Array[UInt8]) -> Array[UInt8]
  n = src.size.to_u64
  mut out = Array[UInt8].with_capacity(n)
  for i in 0_u64...n
    out.push!(src[i])
  end
  out
end

impl Clone for ValidatedSpirv
  pub def clone -> ValidatedSpirv
    ValidatedSpirv.new(
      blake3_hash: @blake3_hash,
      words: clone_u32_array(@words)
    )
  end
end

pub struct SpirvCasStats
  entry_count: UInt64
  used_bytes: UInt64
  hits: UInt64
  misses: UInt64
end

pub struct SpirvCas
  max_bytes: UInt64
  used_bytes: UInt64
  entries: Array[ValidatedSpirv]
  hits: UInt64
  misses: UInt64
end

impl SpirvCas
  pub def create(max_bytes: UInt64) -> SpirvCas
    SpirvCas.new(
      max_bytes: spirv_cas_clamp_max_bytes(max_bytes),
      used_bytes: 0_u64,
      entries: Array[ValidatedSpirv].new,
      hits: 0_u64,
      misses: 0_u64
    )
  end

  def find_idx(hash: FixedArray[UInt8, 32]) -> Option[UInt64]
    n = @entries.size.to_u64
    for i in 0_u64...n
      if fixed32_eq?(@entries[i].blake3_hash, hash)
        return Some(i)
      end
    end
    None
  end

  pub def get(hash: FixedArray[UInt8, 32]) -> Option[ValidatedSpirv]
    match find_idx(hash)
      when Some(i) then Some(@entries[i].clone)
      when None    then None
    end
  end

  pub def stats -> SpirvCasStats
    SpirvCasStats.new(
      entry_count: @entries.size.to_u64,
      used_bytes: @used_bytes,
      hits: @hits,
      misses: @misses
    )
  end

  pub def insert_and_validate!(claimed_hash: FixedArray[UInt8, 32], bytes: Bytes) -> Result[ValidatedSpirv, SpirvValidationError]
    actual_hash = blake3_hash(bytes)
    if !fixed32_is_zero?(claimed_hash) && !fixed32_eq?(claimed_hash, actual_hash)
      return Err(SpirvValidationError::HashMismatch)
    end
    match find_idx(actual_hash)
      when Some(i)
        @hits += 1_u64
        return Ok(@entries[i].clone)
      when None then ()
    end

    words = try validate_spirv_bytes(bytes)
    byte_len = words.size.to_u64 * 4_u64
    @misses += 1_u64

    # FIFO eviction from front while used_bytes + byte_len > max_bytes
    while @used_bytes + byte_len > @max_bytes && !@entries.empty?
      evicted_bytes = @entries[0].words.size.to_u64 * 4_u64
      @used_bytes = if evicted_bytes <= @used_bytes then @used_bytes - evicted_bytes else 0_u64 end
      # Shift left to preserve FIFO order
      n = @entries.size.to_u64
      for k in 1_u64...n
        @entries[k - 1_u64] = @entries[k].clone
      end
      _ = @entries.pop!
    end

    entry = ValidatedSpirv.new(blake3_hash: actual_hash, words: take words)
    @used_bytes += byte_len
    @entries.push!(entry.clone)
    Ok(entry)
  end
end

# ============================================================================
# 5. Layer 2: Hardware-Partitioned Cross-VM `PipelineCas` (80B `HLPC`)
# ============================================================================

pub struct DriverCachePartition
  vendor_id: UInt32
  device_id: UInt32
  driver_version: UInt32
  pipeline_cache_uuid: FixedArray[UInt8, 16]
  robustness_mask: UInt64
  abi_version: UInt32
end

impl DriverCachePartition
  pub def fingerprint_blake3 -> FixedArray[UInt8, 32]
    mut buf = Array[UInt8].with_capacity(40_u64)
    b0 = endian.write_le_u32(@vendor_id)
    b1 = endian.write_le_u32(@device_id)
    b2 = endian.write_le_u32(@driver_version)
    b3 = endian.write_le_u64(@robustness_mask)
    b4 = endian.write_le_u32(@abi_version)
    for i in 0...4; buf.push!(b0[i]); end
    for i in 0...4; buf.push!(b1[i]); end
    for i in 0...4; buf.push!(b2[i]); end
    for i in 0...16; buf.push!(@pipeline_cache_uuid[i]); end
    for i in 0...8; buf.push!(b3[i]); end
    for i in 0...4; buf.push!(b4[i]); end
    blake3_hash(buf.as_bytes)
  end
end

struct VerifiedBlobEntry
  sha256: FixedArray[UInt8, 32]
  payload: Array[UInt8]
end

impl Clone for VerifiedBlobEntry
  def clone -> VerifiedBlobEntry
    VerifiedBlobEntry.new(
      sha256: @sha256,
      payload: clone_u8_array(@payload)
    )
  end
end

pub struct PipelineCas
  partition_fingerprint: FixedArray[UInt8, 32]
  cache_dir: Option[String]
  max_blob_bytes: UInt64
  in_memory_blob: Array[UInt8]
  verified_blobs: Array[VerifiedBlobEntry]
  verified_total_bytes: UInt64
  tmp_seq: UInt64
end

def bytes_equal?(a: Bytes, b: Bytes) -> Bool
  return false if a.size != b.size
  for i in 0_u64...a.size
    return false if a[i] != b[i]
  end
  true
end

pub def decode_verified_hlpc_blob(
  raw: Bytes,
  expected_fp: FixedArray[UInt8, 32],
  max_blob_bytes: UInt64
) -> Option[Array[UInt8]]
  return None if raw.size < 80_u64
  hdr = match events.HeliosCacheBlobHeader.from_le_bytes(raw[0_u64...80_u64])
    when Ok(h)  then h
    when Err(_) then return None
  end
  return None if !fixed32_eq?(hdr.gpu_fingerprint_blake3, expected_fp)
  return None if !cache_blob_size_allowed?(hdr.payload_len, max_blob_bytes)
  return None if raw.size != hlpc_total_file_bytes(hdr.payload_len)
  payload_slice = raw[80_u64...raw.size]
  digest = blake3_hash(payload_slice)
  return None if !fixed32_eq?(digest, hdr.blob_digest_blake3)
  mut out = Array[UInt8].with_capacity(hdr.payload_len)
  for i in 0_u64...hdr.payload_len
    out.push!(payload_slice[i])
  end
  Some(out)
end

pub def encode_hlpc_blob(fp: FixedArray[UInt8, 32], payload: Bytes) -> Array[UInt8]
  hdr = events.HeliosCacheBlobHeader.create(fp, blake3_hash(payload), payload.size)
  hdr_bytes = hdr.to_le_bytes
  mut out = Array[UInt8].with_capacity(80_u64 + payload.size)
  for i in 0...80
    out.push!(hdr_bytes[i])
  end
  for j in 0_u64...payload.size
    out.push!(payload[j])
  end
  out
end

impl PipelineCas
  pub def create(partition: DriverCachePartition, cache_root: Option[String], max_blob_bytes: UInt64) -> PipelineCas
    fp = partition.fingerprint_blake3
    dir_opt = match cache_root
      when Some(root) then Some(path.join(root, crypto.fixed32_to_hex(fp)))
      when None       then None
    end
    mut initial = Array[UInt8].new
    match dir_opt
      when Some(d)
        merged = path.join(d, "merged.hlpc")
        match fs.read_bytes(merged)
          when Ok(raw)
            match decode_verified_hlpc_blob(raw.as_bytes, fp, max_blob_bytes)
              when Some(loaded) then initial = loaded
              when None         then ()
            end
          when Err(_) then ()
        end
      when None then ()
    end
    PipelineCas.new(
      partition_fingerprint: fp,
      cache_dir: take dir_opt,
      max_blob_bytes: max_blob_bytes,
      in_memory_blob: take initial,
      verified_blobs: Array[VerifiedBlobEntry].new,
      verified_total_bytes: 0_u64,
      tmp_seq: 0_u64
    )
  end

  pub def fingerprint -> FixedArray[UInt8, 32] = @partition_fingerprint
  pub def max_blob_bytes -> UInt64 = @max_blob_bytes
  pub def verified_blob_count -> UInt64 = @verified_blobs.size.to_u64

  pub def read_initial_data -> Array[UInt8]
    clone_u8_array(@in_memory_blob)
  end

  pub def register_verified_blob!(payload: Bytes)
    plen = payload.size
    return if !cache_blob_size_allowed?(plen, MAX_VERIFIED_GUEST_BLOB_BYTES)
    digest = crypto.sha256(payload)
    for i in 0_u64...@verified_blobs.size.to_u64
      return if fixed32_eq?(@verified_blobs[i].sha256, digest)
    end
    while (@verified_blobs.size.to_u64 >= MAX_VERIFIED_GUEST_BLOBS || @verified_total_bytes + plen > MAX_VERIFIED_GUEST_BLOB_BYTES) && !@verified_blobs.empty?
      evicted = @verified_blobs[0].payload.size.to_u64
      @verified_total_bytes = if evicted <= @verified_total_bytes then @verified_total_bytes - evicted else 0_u64 end
      n = @verified_blobs.size.to_u64
      for k in 1_u64...n
        @verified_blobs[k - 1_u64] = @verified_blobs[k].clone
      end
      _ = @verified_blobs.pop!
    end
    mut copy = Array[UInt8].with_capacity(plen)
    for j in 0_u64...plen
      copy.push!(payload[j])
    end
    @verified_total_bytes += plen
    @verified_blobs.push!(VerifiedBlobEntry.new(sha256: digest, payload: take copy))
  end

  pub def lookup_verified_blob(sha256: FixedArray[UInt8, 32]) -> Option[Array[UInt8]]
    n = @verified_blobs.size.to_u64
    for i in 0_u64...n
      if fixed32_eq?(@verified_blobs[i].sha256, sha256)
        return Some(clone_u8_array(@verified_blobs[i].payload))
      end
    end
    None
  end

  # Persists a host-driver-generated pipeline cache blob atomically (tmp -> rename).
  pub def store_host_generated_blob!(payload: Bytes) -> Result[Bool, String]
    plen = payload.size
    return Ok(false) if !cache_blob_size_allowed?(plen, @max_blob_bytes)
    if bytes_equal?(@in_memory_blob.as_bytes, payload)
      return Ok(false)
    end
    mut copy = Array[UInt8].with_capacity(plen)
    for i in 0_u64...plen
      copy.push!(payload[i])
    end
    @in_memory_blob = take copy

    match @cache_dir
      when None then Ok(true)
      when Some(dir)
        match fs.mkdir_all(dir, 493_i32)
          when Err(e) then return Err("mkdir_all failed: #{e.message}")
          when Ok(_)  then ()
        end
        encoded = encode_hlpc_blob(@partition_fingerprint, payload)
        seq = @tmp_seq
        @tmp_seq += 1_u64
        pid = os.pid
        tmp_path = path.join(dir, "merged.#{pid}.#{seq}.tmp")
        final_path = path.join(dir, "merged.hlpc")
        match fs.write_bytes(tmp_path, encoded.as_bytes)
          when Err(e) then return Err("write tmp hlpc failed: #{e.message}")
          when Ok(_)  then ()
        end
        match fs.rename(tmp_path, final_path)
          when Err(e) then return Err("rename hlpc failed: #{e.message}")
          when Ok(_)  then Ok(true)
        end
    end
  end
end
