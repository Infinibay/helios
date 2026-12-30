# Helios CUDA ICD — Package Entrypoint & Cross-Module Formal Verification Theorems
# Owns:    Cross-module CUDA ICD proofs locked in helios-cuda-icd/specs.lock
# Flow:    dm verify --check-lock specs.lock src/main.dm -> all helios-cuda-icd submodules
# Failure: self-check exits non-zero on any invariant or probe failure
# Debug:   `dm verify --audit-specs src/main.dm`

module HeliosCudaIcdMain

import std.core.endian as endian
import helios_proto.debug_trace as dt
import cuda_core as cc
import cuda_struct_offsets as cso
import cuda_abi as abi
import module_parser as mp
import rpc_codec as rpc
import rpc_transport as transport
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

# Theorem 5: Proves every device ordinal in `0...dev_count` is accepted by `cuda_device_ordinal_valid?`
# with verified loop `invariant` + `decreases`.
pub verified total def verify_cuda_device_ordinal_sweep?(dev_count: Int32) -> res: Bool
  requires dev_count >= 1_i32 && dev_count <= 16_i32
  ensures  res

  ok = true
  ord: Int32 = 0_i32
  while ord < dev_count
    invariant ord >= 0_i32 && ord <= dev_count
    invariant ok
    decreases dev_count - ord

    if !cc.cuda_device_ordinal_valid?(ord, dev_count)
      ok = false
    end
    ord += 1_i32
  end
  ok && !cc.cuda_device_ordinal_valid?(dev_count, dev_count)
end

# Theorem 6: Proves `batches` repeated CUDA kernel launches with valid grid/block dims pass
# `cuda_grid_launch_dims_valid?` across every batch index (`invariant` + `decreases`).
pub verified total def verify_cuda_batch_launch_configs?(
  batches: UInt64,
  bx: UInt64,
  by: UInt64
) -> res: Bool
  requires batches >= 1_u64 && batches <= 64_u64
  requires bx >= 1_u64 && bx <= 32_u64
  requires by >= 1_u64 && by <= 32_u64
  ensures  res

  ok = true
  i: UInt64 = 0_u64
  while i < batches
    invariant i <= batches
    invariant ok
    decreases batches - i

    if !cc.cuda_grid_launch_dims_valid?(i + 1_u64, 1_u64, 1_u64, bx, by, 1_u64, 49152_u64)
      ok = false
    end
    i += 1_u64
  end
  ok
end

def probe_live_cuda_ptx_kernel!(mut cli: transport.CudaTransportClient, ctx_id: UInt64, dptr: UInt64) -> Int32
  ptx_src = ".version 7.0\n.target sm_52\n.address_size 64\n.visible .entry write_magic(.param .u64 out_ptr) {\n  .reg .u64 %rd1;\n  .reg .u32 %r1;\n  ld.param.u64 %rd1, [out_ptr];\n  mov.u32 %r1, 0xCAFEBABE;\n  st.global.u32 [%rd1], %r1;\n  ret;\n}\n\0"
  mod_id = match cli.live_module_load_data!(ctx_id, ptx_src.as_bytes)
    when Ok(m)  then m
    when Err(e) then puts("helios-cuda-icd live-probe FAIL (cuModuleLoadData=#{dt.cu_result_name(e)})"); return 1_i32
  end
  defer do _ = cli.live_module_unload!(ctx_id, mod_id) end
  func_id = match cli.live_module_get_function!(ctx_id, mod_id, "write_magic")
    when Ok(f)  then f
    when Err(e) then puts("helios-cuda-icd live-probe FAIL (cuModuleGetFunction=#{dt.cu_result_name(e)})"); return 1_i32
  end
  mut p0 = Array[UInt8].with_capacity(8_u64)
  dptr_le = endian.write_le_u64(dptr)
  for k in 0...8
    p0.push!(dptr_le[k])
  end
  mut kparams = Array[Array[UInt8]].new
  kparams.push!(p0)
  mut empty_extra = Array[UInt8].new
  rc_launch = cli.live_launch_kernel!(ctx_id, func_id, 1_u32, 1_u32, 1_u32, 1_u32, 1_u32, 1_u32, 0_u32, 0_u64, kparams, empty_extra.as_bytes)
  if rc_launch != cc.CUDA_SUCCESS
    puts("helios-cuda-icd live-probe FAIL (cuLaunchKernel=#{dt.cu_result_name(rc_launch)})")
    return 1_i32
  end
  rc_sync = cli.live_ctx_synchronize!(ctx_id)
  if rc_sync != cc.CUDA_SUCCESS
    puts("helios-cuda-icd live-probe FAIL (cuCtxSynchronize=#{dt.cu_result_name(rc_sync)})")
    return 1_i32
  end
  out4 = match cli.live_memcpy_dtoh!(ctx_id, dptr, None, 4_u64)
    when Ok(b)  then b
    when Err(e) then puts("helios-cuda-icd live-probe FAIL (post-kernel DtoH=#{dt.cu_result_name(e)})"); return 1_i32
  end
  got_magic = endian.read_le_u32(out4.as_bytes, 0_u64)
  if got_magic != 0xCAFEBABE_u32
    puts("helios-cuda-icd live-probe FAIL (kernel magic=#{got_magic})")
    return 1_i32
  end
  0_i32
end

def run_live_cuda_probe -> Int32
  mut cli = match transport.CudaTransportClient.connect_from_env
    when Ok(c)  then c
    when Err(e) then
      puts("helios-cuda-icd live-probe FAIL (connect): #{e}")
      return 1_i32
  end
  defer do cli.close! end
  rc_init = cli.live_init!(0_u32)
  if rc_init != cc.CUDA_SUCCESS
    puts("helios-cuda-icd live-probe FAIL (cuInit=#{dt.cu_result_name(rc_init)})")
    return 1_i32
  end
  dev_cnt = match cli.live_device_get_count!
    when Ok(n)  then n
    when Err(e) then puts("helios-cuda-icd live-probe FAIL (cuDeviceGetCount=#{dt.cu_result_name(e)})"); return 1_i32
  end
  dev_name = match cli.live_device_get_name!(0_i32)
    when Ok(s)  then s
    when Err(e) then puts("helios-cuda-icd live-probe FAIL (cuDeviceGetName=#{dt.cu_result_name(e)})"); return 1_i32
  end
  total_mem = match cli.live_device_total_mem!(0_i32)
    when Ok(m)  then m
    when Err(e) then puts("helios-cuda-icd live-probe FAIL (cuDeviceTotalMem=#{dt.cu_result_name(e)})"); return 1_i32
  end
  ctx_id = match cli.live_ctx_create!(0_i32, 0_u32)
    when Ok(c)  then c
    when Err(e) then puts("helios-cuda-icd live-probe FAIL (cuCtxCreate=#{dt.cu_result_name(e)})"); return 1_i32
  end
  defer do _ = cli.live_ctx_destroy!(ctx_id) end
  dptr = match cli.live_mem_alloc!(ctx_id, 64_u64)
    when Ok(p)  then p
    when Err(e) then puts("helios-cuda-icd live-probe FAIL (cuMemAlloc=#{dt.cu_result_name(e)})"); return 1_i32
  end
  defer do _ = cli.live_mem_free!(ctx_id, dptr) end
  mut tx = Array[UInt8].with_capacity(64_u64)
  for i in 0...64
    tx.push!(((i * 7 + 13) & 255).to_u8)
  end
  rc_h2d = cli.live_memcpy_htod!(ctx_id, dptr, None, tx.as_bytes)
  if rc_h2d != cc.CUDA_SUCCESS
    puts("helios-cuda-icd live-probe FAIL (cuMemcpyHtoD=#{dt.cu_result_name(rc_h2d)})")
    return 1_i32
  end
  rx = match cli.live_memcpy_dtoh!(ctx_id, dptr, None, 64_u64)
    when Ok(b)  then b
    when Err(e) then puts("helios-cuda-icd live-probe FAIL (cuMemcpyDtoH=#{dt.cu_result_name(e)})"); return 1_i32
  end
  if rx.size != 64_u64
    puts("helios-cuda-icd live-probe FAIL (dtoh size=#{rx.size})")
    return 1_i32
  end
  for j in 0...64
    if rx[j] != tx[j]
      puts("helios-cuda-icd live-probe FAIL (vram mismatch at byte #{j})")
      return 1_i32
    end
  end
  rc_ptx = probe_live_cuda_ptx_kernel!(mut cli, ctx_id, dptr)
  return rc_ptx if rc_ptx != 0_i32
  puts("helios-cuda-icd live-probe PASS (devices=#{dev_cnt}, gpu='#{dev_name}', vram=#{total_mem}, vram_64b=ok, ptx_kernel=0xCAFEBABE)")
  0_i32
end

#[cfg(not(test))]
def main -> Int32
  if Env.args_count >= 2 && Env.arg(1) == "--live-probe"
    return run_live_cuda_probe
  end
  ok1 = verify_chunked_transfer_completeness(0x7000_0000_u64, 16384_u64, 8192_u64)
  ok2 = verify_module_binary_bounds(4096_u64, 64_u64, 1024_u64)
  ok3 = verify_kernel_launch_invariants(128_u64, 16_u64, 16_u64)
  ok4 = verify_cuda_init_ordinal_and_version(0_i32, 1_i32)
  ok5 = verify_cuda_device_ordinal_sweep?(2_i32)
  ok6 = verify_cuda_batch_launch_configs?(8_u64, 16_u64, 16_u64)

  # Quick runtime sanity across ABI, RPC codec, parser, and session
  sym_ok = abi.resolve_cuda_symbol_id("cuMemAlloc", 12060_i32) == 8_u32
  pkt = rpc.encode_init_req(0_u32)
  mut s = sess.CudaClientSession.create(1_i32)
  init_ok = s.init!(0_u32) == cc.CUDA_SUCCESS
  mut ptx = Array[UInt8].new
  ptx.push!(0x2E_u8); ptx.push!(0x76_u8); ptx.push!(0_u8) # ".v\0"
  ptx_ok = mp.detect_module_format(ptx.as_bytes) == mp.MOD_FMT_PTX_TEXT

  if ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && sym_ok && pkt.payload.size == 4_u64 && init_ok && ptx_ok
    puts("helios-cuda-icd 0.1.0-dm self-check PASS (cuda=12.6, ctx_api=3020, exports=85)")
    0_i32
  else
    puts("helios-cuda-icd 0.1.0-dm self-check FAIL")
    1_i32
  end
end
