# Helios Shader Compiler — Pure-Demantoid 32-Byte BLAKE3 & 3-Tier HLSC Shader Cache
# Owns:    Official BLAKE3 (bit-exact with helios-host/src/cache.dm), canonical shader cache keys,
#          Tier-1 bounded in-memory LRU, Tier-2 atomic HLSC binary codec (256 MiB quota),
#          Tier-3 host SpirvCas key derivation for OP_VK_CREATE_SHADER_MODULE_BY_HASH (0x0181)
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs — callers handle OS disk I/O cleanly)

module HeliosShaderCache

import spirv_ops as ops
import spirv_verify as verify

pub const COMPILER_ABI_VERSION: UInt32 = 1_u32
pub const HLSC_MAGIC: UInt32 = 0x4353_4C48_u32       # "HLSC" little-endian
pub const HLSC_HEADER_BYTES: UInt64 = 96_u64
pub const HLSC_DEFAULT_DISK_QUOTA: UInt64 = 268435456_u64  # 256 MiB
pub const LRU_MIN_MAX_BYTES: UInt64 = 1048576_u64          # 1 MiB
pub const LRU_DEFAULT_MAX_BYTES: UInt64 = 67108864_u64     # 64 MiB

pub const FRONTEND_TAG_DXBC: UInt32 = 1_u32
pub const FRONTEND_TAG_GLSL: UInt32 = 2_u32
pub const FRONTEND_TAG_DXIL: UInt32 = 3_u32

const BLAKE3_CHUNK_LEN: UInt64 = 1024_u64
const BLAKE3_BLOCK_LEN: UInt64 = 64_u64
const BLAKE3_CHUNK_START: UInt32 = 1_u32
const BLAKE3_CHUNK_END: UInt32 = 2_u32
const BLAKE3_PARENT: UInt32 = 4_u32
const BLAKE3_ROOT: UInt32 = 8_u32

pub enum CacheError =
  | TruncatedHeader
  | BadMagic(UInt32)
  | AbiVersionMismatch(UInt32)
  | KeyMismatch
  | CorruptChecksum
  | PayloadTooLarge(UInt64)
  | InvalidSpirvPayload

# ============================================================================
# 1. Formally Verified BLAKE3, HLSC Framing & LRU Quota Kernels (<60 LOC each)
# ============================================================================

pub verified total def blake3_digest_eq?(a: FixedArray[UInt8, 32], b: FixedArray[UInt8, 32]) -> res: Bool
  ensures res == (forall k in 0_u64...32_u64: a[k] == b[k])

  i: Size = 0_u64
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

pub verified total def hlsc_total_bytes(spirv_len: UInt64, meta_len: UInt64) -> res: UInt64
  requires spirv_len <= 16777216_u64
  requires meta_len <= 1048576_u64
  ensures  res == 96_u64 + spirv_len + meta_len
  ensures  res >= 96_u64

  HLSC_HEADER_BYTES + spirv_len + meta_len
end

pub verified total def hlsc_quota_allows?(current_bytes: UInt64, add_bytes: UInt64, max_quota: UInt64) -> res: Bool
  requires current_bytes <= max_quota
  requires max_quota <= 4294967296_u64
  requires add_bytes <= 33554432_u64
  ensures  res == (add_bytes <= max_quota - current_bytes)

  add_bytes <= max_quota - current_bytes
end

pub verified total def lru_clamp_capacity(requested: UInt64) -> res: UInt64
  ensures res >= 1048576_u64
  ensures (requested >= 1048576_u64 ==> res == requested)
  ensures (requested < 1048576_u64 ==> res == 1048576_u64)

  if requested < LRU_MIN_MAX_BYTES then LRU_MIN_MAX_BYTES else requested end
end

pub verified total def lru_bytes_after_evict_and_add(
  used: UInt64,
  evicted: UInt64,
  added: UInt64,
  cap: UInt64
) -> res: UInt64
  requires evicted <= used && used <= cap && cap <= 4294967296_u64
  requires added <= cap - (used - evicted)
  ensures  res == (used - evicted) + added
  ensures  res <= cap

  (used - evicted) + added
end

# ============================================================================
# 2. Pure-Demantoid Little-Endian Helpers & Hex Encoding (Zero Unsafe/FFI)
# ============================================================================

pub def read_le_u32_arr(buf: Array[UInt8], off: UInt64) -> UInt32
  i = off.to_i64
  b0 = buf[i].to_u32
  b1 = buf[i + 1].to_u32 << 8_u32
  b2 = buf[i + 2].to_u32 << 16_u32
  b3 = buf[i + 3].to_u32 << 24_u32
  b0 | b1 | b2 | b3
end

pub def read_le_u32_bytes(buf: Bytes, off: UInt64) -> UInt32
  b0 = buf[off].to_u32
  b1 = buf[off + 1_u64].to_u32 << 8_u32
  b2 = buf[off + 2_u64].to_u32 << 16_u32
  b3 = buf[off + 3_u64].to_u32 << 24_u32
  b0 | b1 | b2 | b3
end

pub def read_le_u64_bytes(buf: Bytes, off: UInt64) -> UInt64
  lo = read_le_u32_bytes(buf, off).to_u64
  hi = read_le_u32_bytes(buf, off + 4_u64).to_u64
  lo | (hi << 32_u64)
end

pub def push_le_u32!(mut dst: Array[UInt8], v: UInt32)
  dst.push!((v & 0xFF_u32).to_u8)
  dst.push!(((v >> 8_u32) & 0xFF_u32).to_u8)
  dst.push!(((v >> 16_u32) & 0xFF_u32).to_u8)
  dst.push!(((v >> 24_u32) & 0xFF_u32).to_u8)
end

pub def push_le_u64!(mut dst: Array[UInt8], v: UInt64)
  push_le_u32!(mut dst, (v & 0xFFFF_FFFF_u64).to_u32)
  push_le_u32!(mut dst, ((v >> 32_u64) & 0xFFFF_FFFF_u64).to_u32)
end

def nibble_to_hex_byte(n: UInt8) -> UInt8
  if n < 10_u8 then 48_u8 + n else 87_u8 + n end
end

pub def digest32_to_hex(d: FixedArray[UInt8, 32]) -> String
  out = String.with_capacity(64)
  i: Int64 = 0
  while i < 32
    b = d[i]
    out.push_byte!(nibble_to_hex_byte((b >> 4_u8) & 0x0F_u8))
    out.push_byte!(nibble_to_hex_byte(b & 0x0F_u8))
    i += 1
  end
  out
end

# ============================================================================
# 3. Pure-Demantoid Standard BLAKE3 (Bit-Exact Match with helios-host/cache.dm)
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
  st: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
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

  m = block_words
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

def blake3_block_words(input: Bytes, start: UInt64, len: UInt64) -> FixedArray[UInt32, 16]
  words: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  if len == 64_u64
    for w in 0_u64...16_u64
      words[w.to_i64] = read_le_u32_bytes(input, start + w * 4_u64)
    end
    return words
  end
  blk: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  i: UInt64 = 0_u64
  while i < len && i < 64_u64
    blk[i.to_i64] = input[start + i]
    i += 1_u64
  end
  for w in 0...16
    b = w * 4
    words[w] = blk[b].to_u32 | (blk[b + 1].to_u32 << 8_u32) | (blk[b + 2].to_u32 << 16_u32) | (blk[b + 3].to_u32 << 24_u32)
  end
  words
end

struct Blake3Out
  input_cv: FixedArray[UInt32, 8]
  block_words: FixedArray[UInt32, 16]
  counter: UInt64
  block_len: UInt32
  flags: UInt32
end

impl Blake3Out
  def chaining_value -> FixedArray[UInt32, 8]
    blake3_first8(blake3_compress(@input_cv, @block_words, @counter, @block_len, @flags))
  end

  def root_hash -> FixedArray[UInt8, 32]
    words = blake3_first8(blake3_compress(@input_cv, @block_words, 0_u64, @block_len, @flags | BLAKE3_ROOT))
    out: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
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

def blake3_parent(left: FixedArray[UInt32, 8], right: FixedArray[UInt32, 8]) -> Blake3Out
  bw: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  for i in 0...8
    bw[i] = left[i]
    bw[i + 8] = right[i]
  end
  Blake3Out.new(input_cv: blake3_iv, block_words: bw, counter: 0_u64, block_len: 64_u32, flags: BLAKE3_PARENT)
end

def blake3_chunk(input: Bytes, chunk_start: UInt64, chunk_len: UInt64, chunk_counter: UInt64) -> Blake3Out
  cv = blake3_iv
  if chunk_len == 0_u64
    empty_bw: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
    return Blake3Out.new(input_cv: cv, block_words: empty_bw, counter: chunk_counter, block_len: 0_u32, flags: BLAKE3_CHUNK_START | BLAKE3_CHUNK_END)
  end
  pos: UInt64 = 0_u64
  blocks: UInt32 = 0_u32
  while chunk_len - pos > BLAKE3_BLOCK_LEN
    bw = blake3_block_words(input, chunk_start + pos, BLAKE3_BLOCK_LEN)
    flags = if blocks == 0_u32 then BLAKE3_CHUNK_START else 0_u32 end
    cv = blake3_first8(blake3_compress(cv, bw, chunk_counter, 64_u32, flags))
    pos += BLAKE3_BLOCK_LEN
    blocks += 1_u32
  end
  rem = chunk_len - pos
  last_bw = blake3_block_words(input, chunk_start + pos, rem)
  last_flags = BLAKE3_CHUNK_END | (if blocks == 0_u32 then BLAKE3_CHUNK_START else 0_u32 end)
  Blake3Out.new(input_cv: cv, block_words: last_bw, counter: chunk_counter, block_len: rem.to_u32, flags: last_flags)
end

def push_cv!(mut stack: Array[UInt32], cv: FixedArray[UInt32, 8])
  for i in 0...8
    stack.push!(cv[i])
  end
end

def pop_cv!(mut stack: Array[UInt32]) -> FixedArray[UInt32, 8]
  cv: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
  i: Int64 = 7
  while i >= 0
    if stack.size > 0
      cv[i] = stack[stack.size - 1]
      _ = stack.pop!
    end
    i -= 1
  end
  cv
end

pub def blake3_hash(input: Bytes) -> FixedArray[UInt8, 32]
  total = input.size
  if total <= BLAKE3_CHUNK_LEN
    return blake3_chunk(input, 0_u64, total, 0_u64).root_hash
  end
  cv_stack = Array[UInt32].with_capacity(432_u64)
  chunk_counter: UInt64 = 0_u64
  pos: UInt64 = 0_u64
  while total - pos > BLAKE3_CHUNK_LEN
    cv = blake3_chunk(input, pos, BLAKE3_CHUNK_LEN, chunk_counter).chaining_value
    total_chunks = chunk_counter + 1_u64
    while (total_chunks & 1_u64) == 0_u64 && cv_stack.size >= 8
      left = pop_cv!(mut cv_stack)
      cv = blake3_parent(left, cv).chaining_value
      total_chunks = total_chunks >> 1_u64
    end
    push_cv!(mut cv_stack, cv)
    chunk_counter += 1_u64
    pos += BLAKE3_CHUNK_LEN
  end
  out = blake3_chunk(input, pos, total - pos, chunk_counter)
  while cv_stack.size >= 8
    left = pop_cv!(mut cv_stack)
    out = blake3_parent(left, out.chaining_value)
  end
  out.root_hash
end

pub def blake3_hex(input: Bytes) -> String
  digest32_to_hex(blake3_hash(input))
end

# ============================================================================
# 4. Canonical Shader Cache Key & Tier-3 Host CAS Key
# ============================================================================

# Key = BLAKE3(COMPILER_ABI_VERSION || frontend_tag || spirv_ver || caps_mask || binding_abi_hash || compile_options || input_bytes)
pub def compute_shader_cache_key(
  frontend_tag: UInt32,
  spirv_ver: UInt32,
  caps_mask: UInt64,
  binding_abi_hash: FixedArray[UInt8, 32],
  compile_options: UInt64,
  input_bytes: Bytes
) -> FixedArray[UInt8, 32]
  buf = Array[UInt8].with_capacity(60_u64 + input_bytes.size)
  push_le_u32!(mut buf, COMPILER_ABI_VERSION)
  push_le_u32!(mut buf, frontend_tag)
  push_le_u32!(mut buf, spirv_ver)
  push_le_u64!(mut buf, caps_mask)
  for i in 0...32
    buf.push!(binding_abi_hash[i])
  end
  push_le_u64!(mut buf, compile_options)
  j: UInt64 = 0_u64
  while j < input_bytes.size
    buf.push!(input_bytes[j])
    j += 1_u64
  end
  blake3_hash(buf.as_bytes)
end

# Tier-3 Host CAS key for OP_VK_CREATE_SHADER_MODULE_BY_HASH (0x0181): exact BLAKE3 of SPIR-V bytes.
pub def compute_host_spirv_cas_hash(spirv_bytes: Bytes) -> FixedArray[UInt8, 32]
  blake3_hash(spirv_bytes)
end

# ============================================================================
# 5. Tier-2 HLSC Binary Format Codec (96-Byte Header + SPIR-V + Manifest Bytes)
#    Layout:
#      [0..4]   magic ("HLSC")
#      [4..8]   abi_version
#      [8..40]  source_cache_key (32B BLAKE3)
#      [40..72] payload_blake3   (32B BLAKE3 over spirv || meta)
#      [72..80] spirv_len (u64 LE)
#      [80..88] meta_len  (u64 LE)
#      [88..96] reserved  (u64 LE = 0)
# ============================================================================

pub struct HlscEntry
  cache_key: FixedArray[UInt8, 32]
  spirv_cas_hash: FixedArray[UInt8, 32]
  spirv_bytes: Array[UInt8]
  meta_bytes: Array[UInt8]
end

def clone_u8_arr(src: Array[UInt8]) -> Array[UInt8]
  out = Array[UInt8].with_capacity(src.size.to_u64)
  i: Int64 = 0
  while i < src.size
    out.push!(src[i])
    i += 1
  end
  out
end

impl Clone for HlscEntry
  pub def clone -> HlscEntry
    HlscEntry.new(
      cache_key: @cache_key,
      spirv_cas_hash: @spirv_cas_hash,
      spirv_bytes: clone_u8_arr(@spirv_bytes),
      meta_bytes: clone_u8_arr(@meta_bytes)
    )
  end
end

pub def hlsc_encode(
  cache_key: FixedArray[UInt8, 32],
  spirv_bytes: Bytes,
  meta_bytes: Bytes
) -> Array[UInt8]
  payload = Array[UInt8].with_capacity(spirv_bytes.size + meta_bytes.size)
  i: UInt64 = 0_u64
  while i < spirv_bytes.size
    payload.push!(spirv_bytes[i])
    i += 1_u64
  end
  i = 0_u64
  while i < meta_bytes.size
    payload.push!(meta_bytes[i])
    i += 1_u64
  end
  payload_digest = blake3_hash(payload.as_bytes)

  out = Array[UInt8].with_capacity(HLSC_HEADER_BYTES + payload.size.to_u64)
  push_le_u32!(mut out, HLSC_MAGIC)
  push_le_u32!(mut out, COMPILER_ABI_VERSION)
  for k in 0...32
    out.push!(cache_key[k])
  end
  for k in 0...32
    out.push!(payload_digest[k])
  end
  push_le_u64!(mut out, spirv_bytes.size)
  push_le_u64!(mut out, meta_bytes.size)
  push_le_u64!(mut out, 0_u64)
  j: Int64 = 0
  while j < payload.size
    out.push!(payload[j])
    j += 1
  end
  out
end

pub def hlsc_decode(raw: Bytes, expected_key: FixedArray[UInt8, 32]) -> Result[HlscEntry, CacheError]
  if raw.size < HLSC_HEADER_BYTES
    return Err(CacheError::TruncatedHeader)
  end
  magic = read_le_u32_bytes(raw, 0_u64)
  if magic != HLSC_MAGIC
    return Err(CacheError::BadMagic(magic))
  end
  abi_ver = read_le_u32_bytes(raw, 4_u64)
  if abi_ver != COMPILER_ABI_VERSION
    return Err(CacheError::AbiVersionMismatch(abi_ver))
  end

  stored_key: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  stored_digest: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  for k in 0...32
    stored_key[k] = raw[8_u64 + k.to_u64]
    stored_digest[k] = raw[40_u64 + k.to_u64]
  end
  if !blake3_digest_eq?(stored_key, expected_key)
    return Err(CacheError::KeyMismatch)
  end

  spirv_len = read_le_u64_bytes(raw, 72_u64)
  meta_len = read_le_u64_bytes(raw, 80_u64)
  if spirv_len > ops.MAX_SPIRV_BYTES
    return Err(CacheError::PayloadTooLarge(spirv_len))
  end
  if meta_len > 1048576_u64
    return Err(CacheError::PayloadTooLarge(meta_len))
  end
  if !verify.spirv_byte_len_valid?(spirv_len)
    return Err(CacheError::InvalidSpirvPayload)
  end
  total = hlsc_total_bytes(spirv_len, meta_len)
  if raw.size != total
    return Err(CacheError::TruncatedHeader)
  end

  payload_slice = raw[HLSC_HEADER_BYTES...total]
  actual_digest = blake3_hash(payload_slice)
  if !blake3_digest_eq?(actual_digest, stored_digest)
    return Err(CacheError::CorruptChecksum)
  end

  spv = Array[UInt8].with_capacity(spirv_len)
  i: UInt64 = 0_u64
  while i < spirv_len
    spv.push!(raw[HLSC_HEADER_BYTES + i])
    i += 1_u64
  end
  meta = Array[UInt8].with_capacity(meta_len)
  i = 0_u64
  while i < meta_len
    meta.push!(raw[HLSC_HEADER_BYTES + spirv_len + i])
    i += 1_u64
  end

  cas_hash = compute_host_spirv_cas_hash(spv.as_bytes)
  Ok(HlscEntry.new(cache_key: stored_key, spirv_cas_hash: cas_hash, spirv_bytes: take spv, meta_bytes: take meta))
end

# ============================================================================
# 6. Tier-1 Bounded In-Memory LRU Shader Cache
# ============================================================================

struct LruSlot
  entry: HlscEntry
  byte_cost: UInt64
end

impl Clone for LruSlot
  def clone -> LruSlot
    LruSlot.new(entry: @entry.clone, byte_cost: @byte_cost)
  end
end

pub struct MemoryShaderCache
  max_bytes: UInt64
  used_bytes: UInt64
  slots: Array[LruSlot]  # index 0 = LRU (oldest), last = MRU (newest)
  hits: UInt64
  misses: UInt64
  evictions: UInt64
end

impl MemoryShaderCache
  pub def create(max_bytes: UInt64 = LRU_DEFAULT_MAX_BYTES) -> MemoryShaderCache
    MemoryShaderCache.new(
      max_bytes: lru_clamp_capacity(max_bytes),
      used_bytes: 0_u64,
      slots: Array[LruSlot].with_capacity(64_u64),
      hits: 0_u64,
      misses: 0_u64,
      evictions: 0_u64
    )
  end

  pub def used_bytes -> UInt64 = @used_bytes
  pub def max_bytes -> UInt64 = @max_bytes
  pub def entry_count -> UInt64 = @slots.size.to_u64
  pub def hits -> UInt64 = @hits
  pub def misses -> UInt64 = @misses
  pub def evictions -> UInt64 = @evictions

  def find_slot(key: FixedArray[UInt8, 32]) -> Option[Int64]
    i: Int64 = 0
    while i < @slots.size
      if blake3_digest_eq?(@slots[i].entry.cache_key, key)
        return Some(i)
      end
      i += 1
    end
    None
  end

  def touch_slot!(idx: Int64)
    n = @slots.size
    return if idx < 0 || idx >= n - 1
    picked = @slots[idx].clone
    k = idx
    while k + 1 < n
      @slots[k] = @slots[k + 1].clone
      k += 1
    end
    @slots[n - 1] = take picked
  end

  pub def get!(key: FixedArray[UInt8, 32]) -> Option[HlscEntry]
    match find_slot(key)
      when Some(idx)
        @hits += 1_u64
        res = @slots[idx].entry.clone
        touch_slot!(idx)
        Some(res)
      when None
        @misses += 1_u64
        None
    end
  end

  pub def put!(entry: HlscEntry)
    cost = entry.spirv_bytes.size.to_u64 + entry.meta_bytes.size.to_u64
    return if cost > @max_bytes

    match find_slot(entry.cache_key)
      when Some(idx)
        touch_slot!(idx)
        return
      when None then ()
    end

    while cost > @max_bytes - @used_bytes && !@slots.empty?
      ev_cost = @slots[0].byte_cost
      @used_bytes = if ev_cost <= @used_bytes then @used_bytes - ev_cost else 0_u64 end
      n = @slots.size
      k: Int64 = 1
      while k < n
        @slots[k - 1] = @slots[k].clone
        k += 1
      end
      _ = @slots.pop!
      @evictions += 1_u64
    end

    @used_bytes += cost
    @slots.push!(LruSlot.new(entry: entry.clone, byte_cost: cost))
  end
end
