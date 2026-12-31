# Helios Client Core — Freestanding `no_alloc` Standard BLAKE3 Digest (`blake3_hash_ptr`)
# Owns:    Official BLAKE3-256 hash over raw pointers using fixed stack CV stack (depth <= 54, zero heap)
# Flow:    vk_gpu_client.create_shader_module_cached! -> blake3_fs.blake3_hash_ptr -> 0x0181 / 0x0180 CAS
# Failure: total for all valid (ptr, len) inputs; null ptr hashes empty message deterministically
# Debug:   Parity-tested against official BLAKE3 test vectors and helios-host/src/cache.dm

module HeliosClientBlake3
no_alloc

pub const BLAKE3_BLOCK_LEN: UInt64 = 64_u64
pub const BLAKE3_CHUNK_LEN: UInt64 = 1024_u64
pub const BLAKE3_CHUNK_START: UInt32 = 1_u32
pub const BLAKE3_CHUNK_END: UInt32 = 2_u32
pub const BLAKE3_PARENT: UInt32 = 4_u32
pub const BLAKE3_ROOT: UInt32 = 8_u32
pub const BLAKE3_MAX_CV_STACK_DEPTH: UInt64 = 54_u64

# Verified CV-stack slot index helper proving zero out-of-bounds access on FixedArray[UInt32, 432].
pub verified total def blake3_cv_slot_offset(depth: UInt64, word_idx: UInt64) -> res: UInt64
  requires depth < 54_u64
  requires word_idx < 8_u64
  ensures  res < 432_u64

  depth * 8_u64 + word_idx
end

# Verified digest byte-offset mapping for 8 LE UInt32 words -> 32 bytes.
pub verified total def blake3_digest_byte_offset(word_idx: UInt64, byte_lane: UInt64) -> res: UInt64
  requires word_idx < 8_u64
  requires byte_lane < 4_u64
  ensures  res < 32_u64

  word_idx * 4_u64 + byte_lane
end

def blake3_iv -> FixedArray[UInt32, 8]
  mut out: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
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
  mut out: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  out[0]  = m[2];  out[1]  = m[6];  out[2]  = m[3];  out[3]  = m[10]
  out[4]  = m[7];  out[5]  = m[0];  out[6]  = m[4];  out[7]  = m[13]
  out[8]  = m[1];  out[9]  = m[11]; out[10] = m[12]; out[11] = m[5]
  out[12] = m[9];  out[13] = m[14]; out[14] = m[15]; out[15] = m[8]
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
  st[8]  = iv[0]; st[9]  = iv[1]; st[10] = iv[2]; st[11] = iv[3]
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
  mut out: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
  for i in 0...8
    out[i] = st[i]
  end
  out
end

def blake3_block_words_from_ptr(base: RawPtr, start: UInt64, len: UInt64) -> FixedArray[UInt32, 16]
  mut words: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  mut blk: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  n = if len < 64_u64 then len else 64_u64 end
  mut i: UInt64 = 0_u64
  while i < n
    blk[i.to_i64] = trusted(reason: "read byte from caller-validated BLAKE3 input buffer") do
      Mem.volatile_read_u8(Ffi.ptr_add(base, (start + i).to_i64))
    end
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
  Blake3Output.new(input_cv: blake3_iv, block_words: bw, counter: 0_u64, block_len: 64_u32, flags: BLAKE3_PARENT)
end

def blake3_chunk_output_ptr(base: RawPtr, chunk_start: UInt64, chunk_len: UInt64, chunk_counter: UInt64) -> Blake3Output
  mut cv = blake3_iv
  if chunk_len == 0_u64
    empty_bw: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
    return Blake3Output.new(
      input_cv: cv, block_words: empty_bw, counter: chunk_counter,
      block_len: 0_u32, flags: BLAKE3_CHUNK_START | BLAKE3_CHUNK_END
    )
  end
  mut pos: UInt64 = 0_u64
  mut blocks_compressed: UInt32 = 0_u32
  while chunk_len - pos > BLAKE3_BLOCK_LEN
    bw = blake3_block_words_from_ptr(base, chunk_start + pos, BLAKE3_BLOCK_LEN)
    flags = if blocks_compressed == 0_u32 then BLAKE3_CHUNK_START else 0_u32 end
    cv = blake3_first8(blake3_compress(cv, bw, chunk_counter, 64_u32, flags))
    pos += BLAKE3_BLOCK_LEN
    blocks_compressed += 1_u32
  end
  rem = chunk_len - pos
  last_bw = blake3_block_words_from_ptr(base, chunk_start + pos, rem)
  last_flags = BLAKE3_CHUNK_END | (if blocks_compressed == 0_u32 then BLAKE3_CHUNK_START else 0_u32 end)
  Blake3Output.new(input_cv: cv, block_words: last_bw, counter: chunk_counter, block_len: rem.to_u32, flags: last_flags)
end

# Computes the exact standard 32-byte BLAKE3 digest of `data_ptr[0..byte_len]` with zero heap allocation.
pub trusted def blake3_hash_ptr(data_ptr: RawPtr, byte_len: UInt64) -> FixedArray[UInt8, 32]
  eff_len = if Ffi.null?(data_ptr) then 0_u64 else byte_len end
  if eff_len <= BLAKE3_CHUNK_LEN
    return blake3_chunk_output_ptr(data_ptr, 0_u64, eff_len, 0_u64).root_hash
  end
  mut cv_stack: FixedArray[UInt32, 432] = FixedArray.filled(0_u32)
  mut stack_depth: UInt64 = 0_u64
  mut chunk_counter: UInt64 = 0_u64
  mut pos: UInt64 = 0_u64
  while eff_len - pos > BLAKE3_CHUNK_LEN
    mut cv = blake3_chunk_output_ptr(data_ptr, pos, BLAKE3_CHUNK_LEN, chunk_counter).chaining_value
    mut total_chunks = chunk_counter + 1_u64
    while (total_chunks & 1_u64) == 0_u64 && stack_depth > 0_u64
      stack_depth -= 1_u64
      mut left: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
      for i in 0_u64...8_u64
        left[i.to_i64] = cv_stack[blake3_cv_slot_offset(stack_depth, i).to_i64]
      end
      cv = blake3_parent_output(left, cv).chaining_value
      total_chunks = total_chunks >> 1_u64
    end
    if stack_depth < BLAKE3_MAX_CV_STACK_DEPTH
      for i in 0_u64...8_u64
        cv_stack[blake3_cv_slot_offset(stack_depth, i).to_i64] = cv[i.to_i64]
      end
      stack_depth += 1_u64
    end
    chunk_counter += 1_u64
    pos += BLAKE3_CHUNK_LEN
  end
  mut out = blake3_chunk_output_ptr(data_ptr, pos, eff_len - pos, chunk_counter)
  while stack_depth > 0_u64
    stack_depth -= 1_u64
    mut left: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
    for i in 0_u64...8_u64
      left[i.to_i64] = cv_stack[blake3_cv_slot_offset(stack_depth, i).to_i64]
    end
    out = blake3_parent_output(left, out.chaining_value)
  end
  out.root_hash
end
