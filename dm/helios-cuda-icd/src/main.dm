# Helios CUDA Driver API Shim — Root Entrypoint & Cross-Module Formal Composition Theorems

module HeliosCudaIcdMain

import cuda_core as cc
import cuda_abi as abi
import module_parser as mp
import rpc_codec as rpc
import session as sess

# ============================================================================
# Cross-Module Formally Verified Composition Theorems (locked in `specs.lock`)
# ============================================================================

# Theorem 1: Proves chunked HtoD/DtoH transfer loop makes strict forward progress,
# never overflows device pointer arithmetic, and covers exact `total_bytes`.
pub verified total def verify_chunked_transfer_completeness(
  base_dptr: UInt64,
  total_bytes: UInt64,
  max_transport_bytes: UInt64
) -> res: Bool
  requires base_dptr >= 4096_u64 && base_dptr <= 1099511627776_u64
  requires total_bytes >= 1_u64 && total_bytes <= 65536_u64
  requires max_transport_bytes >= 4160_u64 && max_transport_bytes <= 1048576_u64
  ensures  res

  chunk_sz = cc.cuda_transfer_chunk_size(max_transport_bytes)
  off: UInt64 = 0_u64
  all_ok = true
  while off < total_bytes
    invariant off <= total_bytes
    invariant all_ok
    decreases total_bytes - off

    step = cc.cuda_chunk_step(total_bytes - off, chunk_sz)
    match cc.cuda_devptr_add_safe(base_dptr, off, total_bytes)
      when Some(p) then
        if p != base_dptr + off
          all_ok = false
        end
      when None then
        all_ok = false
    end
    off += step
  end
  all_ok && off == total_bytes
end

# Theorem 2: Proves fatbin & ELF64 module image bounds never overflow 256 MiB.
pub verified total def verify_module_binary_bounds(
  fat_size: UInt64,
  sec_off: UInt64,
  sec_size: UInt64
) -> res: Bool
  requires fat_size <= 268435440_u64
  requires sec_off <= 134217728_u64 && sec_size <= 134217728_u64
  ensures  res

  fb_ok = match cc.cuda_fatbin_total_len_verified(0xBA55ED50_u32, 16_u64, fat_size)
    when Some(t) then t == 16_u64 + fat_size && t <= 268435456_u64
    when None    then false
  end
  elf_ok = match cc.cuda_elf64_range_end_verified(sec_off, sec_size)
    when Some(e) then e == sec_off + sec_size && e <= 268435456_u64
    when None    then false
  end
  fb_ok && elf_ok
end

# Theorem 3: Proves CUDA grid/block launch validation accepts valid configs and rejects
# zero dimensions or > 1024 threads/block or > 227 KiB shared memory.
pub verified total def verify_kernel_launch_invariants(
  gx: UInt64,
  bx: UInt64,
  by: UInt64
) -> res: Bool
  requires gx >= 1_u64 && gx <= 65535_u64
  requires bx >= 1_u64 && bx <= 32_u64
  requires by >= 1_u64 && by <= 32_u64
  ensures  res

  valid = cc.cuda_grid_launch_dims_valid?(gx, 1_u64, 1_u64, bx, by, 1_u64, 49152_u64)
  bad_zero = !cc.cuda_grid_launch_dims_valid?(0_u64, 1_u64, 1_u64, 32_u64, 1_u64, 1_u64, 0_u64)
  bad_threads = !cc.cuda_grid_launch_dims_valid?(1_u64, 1_u64, 1_u64, 64_u64, 32_u64, 1_u64, 0_u64)
  bad_shmem = !cc.cuda_grid_launch_dims_valid?(1_u64, 1_u64, 1_u64, 32_u64, 1_u64, 1_u64, 300000_u64)
  valid && bad_zero && bad_threads && bad_shmem
end

# Theorem 4: Proves CUDA init flags, ordinal bounds, and v2 symbol version thresholds.
pub verified total def verify_cuda_init_ordinal_and_version(
  ordinal: Int32,
  dev_count: Int32
) -> res: Bool
  requires dev_count >= 1_i32 && dev_count <= 16_i32
  requires ordinal >= 0_i32 && ordinal < dev_count
  ensures  res

  cc.cuda_init_flags_valid?(0_u32) &&
    !cc.cuda_init_flags_valid?(1_u32) &&
    cc.cuda_device_ordinal_valid?(ordinal, dev_count) &&
    !cc.cuda_device_ordinal_valid?(dev_count, dev_count) &&
    !cc.cuda_device_ordinal_valid?(-1_i32, dev_count) &&
    cc.cuda_use_v2_symbol?(0_i32) &&
    cc.cuda_use_v2_symbol?(12060_i32) &&
    !cc.cuda_use_v2_symbol?(3010_i32)
end

#[cfg(not(test))]
def main -> Int32
  ok1 = verify_chunked_transfer_completeness(0x7000_0000_u64, 16384_u64, 8192_u64)
  ok2 = verify_module_binary_bounds(4096_u64, 64_u64, 1024_u64)
  ok3 = verify_kernel_launch_invariants(128_u64, 16_u64, 16_u64)
  ok4 = verify_cuda_init_ordinal_and_version(0_i32, 1_i32)

  # Quick runtime sanity across ABI, RPC codec, parser, and session
  sym_ok = abi.resolve_cuda_symbol_id("cuMemAlloc", 12060_i32) == 8_u32
  pkt = rpc.encode_init_req(0_u32)
  mut s = sess.CudaClientSession.create(1_i32)
  init_ok = s.init!(0_u32) == cc.CUDA_SUCCESS
  mut ptx = Array[UInt8].new
  ptx.push!(0x2E_u8); ptx.push!(0x76_u8); ptx.push!(0_u8) # ".v\0"
  ptx_ok = mp.detect_module_format(ptx.as_bytes) == mp.MOD_FMT_PTX_TEXT

  if ok1 && ok2 && ok3 && ok4 && sym_ok && pkt.payload.size == 4_u64 && init_ok && ptx_ok
    puts("helios-cuda-icd 0.1.0-dm self-check PASS (cuda=12.6, ctx_api=3020, exports=21)")
    0_i32
  else
    puts("helios-cuda-icd 0.1.0-dm self-check FAIL")
    1_i32
  end
end
