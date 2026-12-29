# Helios Host Live GPU Tests — 100% Pure-Demantoid Dynamic CUDA Driver API Engine
#
# Executes genuine CUDA workloads on the host physical NVIDIA RTX A5000 via
# `dlopen("libcuda.so.1")` + `dlsym` + native `Ffi.call[UInt32]` (ZERO `.c` files!):
# 1. All 6 verified CUDA contract functions & all 9 canonical `CudaRpcResp` (`0..=8`) encoders
# 2. Live GPU Device Query (`cuInit`, `cuDeviceGetCount`, `cuDeviceGetName`, `cuDeviceTotalMem`,
#    `cuDeviceGetAttribute`, `cuDeviceComputeCapability`, `cuDeviceGetUuid`, `cuDeviceGetPCIBusId`)
# 3. Live Context Limits & `cuMemGetInfo_v2` with `HeliosVramLedger` quota capping + OOM enforcement
# 4. Live VRAM round-trip (`cuMemAlloc_v2`, `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuMemcpyDtoD_v2`,
#    `cuMemsetD8_v2`, `cuMemsetD32_v2`, async HtoD/DtoD/DtoH)
# 5. Live PTX 7.0 Kernel Compilation & Execution (`cuModuleLoadDataEx` -> `cuModuleGetFunction` ->
#    `cuFuncGetParamInfo` -> `cuLaunchKernel` -> `cuCtxSynchronize` -> `cuMemcpyDtoH_v2`)
#    verifying exact GPU-computed outputs (`vals[k] == k * 5 + 11`) for all 64 threads!
# 6. Streams, Events, Elapsed Time, `reclaim_owner_group!`, and deterministic `teardown!`.

module HeliosHostCudaExecLiveTest

import std.test as t
import std.core.endian as endian
import gpu_backend as gpu
import vram_ledger as ledger
import cuda_exec as cu
import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_shm.region as shm_region

# Valid PTX 7.0 kernel for sm_70+ (RTX A5000 is sm_86):
#   extern "C" __global__ void add_mul_kernel(uint32_t *out, uint32_t scale, uint32_t bias) {
#       uint32_t i = threadIdx.x;
#       out[i] = i * scale + bias;
#   }
def build_add_mul_ptx -> String
  mut s = String.with_capacity(512)
  s.push_str!(".version 7.0\n")
  s.push_str!(".target sm_70\n")
  s.push_str!(".address_size 64\n\n")
  s.push_str!(".visible .entry add_mul_kernel(\n")
  s.push_str!("  .param .u64 out_ptr,\n")
  s.push_str!("  .param .u32 scale,\n")
  s.push_str!("  .param .u32 bias\n")
  s.push_str!(")\n{\n")
  s.push_str!("  .reg .u32 %r<6>;\n")
  s.push_str!("  .reg .u64 %rd<4>;\n")
  s.push_str!("  ld.param.u64 %rd1, [out_ptr];\n")
  s.push_str!("  ld.param.u32 %r1, [scale];\n")
  s.push_str!("  ld.param.u32 %r2, [bias];\n")
  s.push_str!("  mov.u32 %r3, %tid.x;\n")
  s.push_str!("  mad.lo.u32 %r4, %r3, %r1, %r2;\n")
  s.push_str!("  mul.wide.u32 %rd2, %r3, 4;\n")
  s.push_str!("  add.s64 %rd3, %rd1, %rd2;\n")
  s.push_str!("  st.global.u32 [%rd3], %r4;\n")
  s.push_str!("  ret;\n")
  s.push_str!("}\n")
  s
end

def read_tag_and_rc(buf: Bytes) -> (UInt8, UInt32)
  mut r = codec.BinReader.from_bytes(buf)
  tag = match r.read_u8! when Ok(v) then v when Err(_) then 255_u8 end
  rc = match r.read_u32! when Ok(v) then v when Err(_) then 999_u32 end
  (tag, rc)
end

def read_rc(buf: Bytes) -> UInt32
  (_tag, rc) = read_tag_and_rc(buf)
  rc
end

def test_cuda_contracts_and_canonical_resp_encoders
  assert(cu.cuda_launch_dims_valid?(1_u32, 1_u32, 1_u32, 64_u32, 1_u32, 1_u32))
  assert(!cu.cuda_launch_dims_valid?(0_u32, 1_u32, 1_u32, 64_u32, 1_u32, 1_u32))
  assert(!cu.cuda_launch_dims_valid?(1_u32, 1_u32, 1_u32, 2048_u32, 1_u32, 1_u32))
  assert(!cu.cuda_launch_dims_valid?(1_u32, 1_u32, 1_u32, 32_u32, 32_u32, 2_u32))
  assert(cu.cuda_alloc_bytes_valid?(4096_u64, cu.CUDA_MAX_ALLOC_BYTES))
  assert(!cu.cuda_alloc_bytes_valid?(0_u64, cu.CUDA_MAX_ALLOC_BYTES))
  assert(cu.cuda_copy_range_valid?(16_u64, 48_u64, 64_u64))
  assert(!cu.cuda_copy_range_valid?(16_u64, 49_u64, 64_u64))
  t.eq!(cu.cuda_memset_d32_bytes(64_u64), 256_u64)
  assert(cu.cuda_resp_tag_valid?(0_u8))
  assert(cu.cuda_resp_tag_valid?(8_u8))
  assert(!cu.cuda_resp_tag_valid?(9_u8))
  assert(cu.cuda_param_count_valid?(256_u64))
  assert(!cu.cuda_param_count_valid?(257_u64))
  t.eq!(cu.cuda_chunk_steps(0_u64), 0_u64)
  t.eq!(cu.cuda_chunk_steps(67108864_u64), 1_u64)
  t.eq!(cu.cuda_chunk_steps(67108865_u64), 2_u64)
  mut psz: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
  psz[0] = 8_u64
  psz[1] = 4_u64
  psz[2] = 1_u64
  t.eq!(cu.cuda_packed_params_size(psz, 3_u64), 24_u64)

  # Exercise all 9 canonical `CudaRpcResp` tags (0..=8)
  r0 = cu.encode_cuda_resp_status(0_u32)
  t.eq!(r0[0], cu.CUDA_RESP_TAG_STATUS); t.eq!(r0.size, 5_u64)
  r1 = cu.encode_cuda_resp_i32(0_u32, -42_i32)
  t.eq!(r1[0], cu.CUDA_RESP_TAG_I32); t.eq!(r1.size, 9_u64)
  r2 = cu.encode_cuda_resp_u64(0_u32, 0xDEAD_BEEF_u64)
  t.eq!(r2[0], cu.CUDA_RESP_TAG_U64); t.eq!(r2.size, 13_u64)
  r3 = cu.encode_cuda_resp_mem_info(0_u32, 1000_u64, 2000_u64)
  t.eq!(r3[0], cu.CUDA_RESP_TAG_MEM_INFO); t.eq!(r3.size, 21_u64)
  r4 = cu.encode_cuda_resp_name(0_u32, "RTX")
  t.eq!(r4[0], cu.CUDA_RESP_TAG_NAME); t.eq!(r4.size, 12_u64)
  r5 = cu.encode_cuda_resp_data(0_u32, "abcd".as_bytes)
  t.eq!(r5[0], cu.CUDA_RESP_TAG_DATA); t.eq!(r5.size, 13_u64)
  r6 = cu.encode_cuda_resp_f32_bits(0_u32, 0x3F80_0000_u32)
  t.eq!(r6[0], cu.CUDA_RESP_TAG_F32); t.eq!(r6.size, 9_u64)
  r7 = cu.encode_cuda_resp_i32_pair(0_u32, 0_i32, -5_i32)
  t.eq!(r7[0], cu.CUDA_RESP_TAG_I32_PAIR); t.eq!(r7.size, 13_u64)
  mut offs = Array[UInt32].new; offs.push!(0_u32); offs.push!(8_u32)
  mut szs = Array[UInt32].new; szs.push!(8_u32); szs.push!(4_u32)
  r8 = cu.encode_cuda_resp_param_info(0_u32, offs, szs)
  t.eq!(r8[0], cu.CUDA_RESP_TAG_PARAM_INFO); t.eq!(r8.size, 29_u64)

  mut empty_tbl = cu.CudaDriverTable.empty
  assert(!empty_tbl.available?)
  empty_tbl.close!

  mut disabled_eng = cu.CudaSessionEngine.create(false)
  assert(!disabled_eng.available?)
  t.eq!(disabled_eng.live_alloc_count, 0_u64)
  t.eq!(disabled_eng.live_context_count, 0_u64)
  mut v0 = ledger.HeliosVramLedger.create(1048576_u64, 4096_u64)
  dis_rep = disabled_eng.dispatch_op!(op.OP_CUDA_INIT, "vm-none", 1_u64, "".as_bytes, mut v0, None)
  (d_tag, d_rc) = read_tag_and_rc(dis_rep.payload.as_bytes)
  t.eq!(d_tag, cu.CUDA_RESP_TAG_STATUS)
  t.eq!(d_rc, gpu.CUDA_ERROR_NO_DEVICE)
  disabled_eng.teardown!("vm-none", mut v0, None)
end

def test_live_rtx_cuda_vram_and_ptx_kernel
  mut drv_check = cu.CudaDriverTable.load
  assert(drv_check.available?)
  drv_check.close!

  mut eng = cu.CudaSessionEngine.create(true)
  assert(eng.available?)

  mut vram = ledger.HeliosVramLedger.create(16_777_216_u64, 1_048_576_u64)
  vram.register_vm!(ledger.VmVramPolicy.new(
    vm_id: "vm-cuda-live",
    hard_limit_bytes: 1_048_576_u64,
    soft_limit_bytes: 524_288_u64,
    overcommit_allowed: false
  ))

  # 1. OP_CUDA_INIT & Device Queries
  mut w_init = codec.BinWriter.create
  w_init.write_u32!(0_u32)
  rep_init = eng.dispatch_op!(op.OP_CUDA_INIT, "vm-cuda-live", 1_u64, w_init.as_bytes, mut vram, None)
  (t0, rc0) = read_tag_and_rc(rep_init.payload.as_bytes)
  t.eq!(t0, cu.CUDA_RESP_TAG_STATUS); t.eq!(rc0, gpu.CUDA_SUCCESS)

  rep_cnt = eng.dispatch_op!(op.OP_CUDA_DEVICE_GET_COUNT, "vm-cuda-live", 1_u64, "".as_bytes, mut vram, None)
  mut r_cnt = codec.BinReader.from_bytes(rep_cnt.payload.as_bytes)
  t.eq!(match r_cnt.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_I32)
  t.eq!(match r_cnt.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  dev_cnt = match r_cnt.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  assert(dev_cnt >= 1_i32)

  mut w_ord = codec.BinWriter.create
  w_ord.write_i32!(0_i32)
  rep_name = eng.dispatch_op!(op.OP_CUDA_DEVICE_GET_NAME, "vm-cuda-live", 1_u64, w_ord.as_bytes, mut vram, None)
  mut r_name = codec.BinReader.from_bytes(rep_name.payload.as_bytes)
  t.eq!(match r_name.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_NAME)
  t.eq!(match r_name.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  gpu_name = match r_name.read_str_capped!(256_u64) when Ok(s) then s.to_string when Err(_) then "" end
  assert(gpu_name.size > 0)

  rep_tot = eng.dispatch_op!(op.OP_CUDA_DEVICE_TOTAL_MEM, "vm-cuda-live", 1_u64, w_ord.as_bytes, mut vram, None)
  mut r_tot = codec.BinReader.from_bytes(rep_tot.payload.as_bytes)
  t.eq!(match r_tot.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_U64)
  t.eq!(match r_tot.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  # Capped by VM hard_limit_bytes (1 MiB)
  t.eq!(match r_tot.read_u64! when Ok(v) then v when Err(_) then 0_u64 end, 1_048_576_u64)

  mut w_attr = codec.BinWriter.create
  w_attr.write_i32!(0_i32); w_attr.write_i32!(75_i32) # COMPUTE_CAPABILITY_MAJOR
  rep_attr = eng.dispatch_op!(op.OP_CUDA_DEVICE_GET_ATTRIBUTE, "vm-cuda-live", 1_u64, w_attr.as_bytes, mut vram, None)
  mut r_attr = codec.BinReader.from_bytes(rep_attr.payload.as_bytes)
  t.eq!(match r_attr.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_I32)
  t.eq!(match r_attr.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  cc_maj = match r_attr.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  assert(cc_maj >= 7_i32)

  (cc_maj_d, cc_min_d) = match eng.device_compute_capability!(0_i32)
    when Ok(p)  then p
    when Err(_) then assert(false); (0_i32, 0_i32)
  end
  assert(cc_maj_d >= 7_i32)

  rep_uuid = eng.dispatch_op!(op.OP_CUDA_DEVICE_GET_UUID, "vm-cuda-live", 1_u64, w_ord.as_bytes, mut vram, None)
  mut r_uuid = codec.BinReader.from_bytes(rep_uuid.payload.as_bytes)
  t.eq!(match r_uuid.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_DATA)
  t.eq!(match r_uuid.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  uuid_bytes = match r_uuid.read_bytes_capped!(32_u64) when Ok(b) then b.size when Err(_) then 0_u64 end
  t.eq!(uuid_bytes, 16_u64)

  rep_pci = eng.dispatch_op!(op.OP_CUDA_DEVICE_GET_PCI_BUS_ID, "vm-cuda-live", 1_u64, w_ord.as_bytes, mut vram, None)
  mut r_pci = codec.BinReader.from_bytes(rep_pci.payload.as_bytes)
  t.eq!(match r_pci.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_NAME)
  t.eq!(match r_pci.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  pci_id = match r_pci.read_str_capped!(64_u64) when Ok(s) then s.to_string when Err(_) then "" end
  assert(pci_id.size > 0)

  # 2. Context creation, limits, priority range, mem_get_info
  mut w_ctx = codec.BinWriter.create
  w_ctx.write_i32!(0_i32); w_ctx.write_u32!(0_u32)
  rep_ctx = eng.dispatch_op!(op.OP_CUDA_CTX_CREATE, "vm-cuda-live", 1_u64, w_ctx.as_bytes, mut vram, None)
  mut r_ctx = codec.BinReader.from_bytes(rep_ctx.payload.as_bytes)
  t.eq!(match r_ctx.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_U64)
  t.eq!(match r_ctx.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  ctx_id = match r_ctx.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  assert(ctx_id > 0_u64)
  t.eq!(eng.live_context_count, 1_u64)

  mut w_glim = codec.BinWriter.create
  w_glim.write_u64!(ctx_id); w_glim.write_u32!(0_u32) # CU_LIMIT_STACK_SIZE
  rep_glim = eng.dispatch_op!(op.OP_CUDA_CTX_GET_LIMIT, "vm-cuda-live", 1_u64, w_glim.as_bytes, mut vram, None)
  mut r_glim = codec.BinReader.from_bytes(rep_glim.payload.as_bytes)
  t.eq!(match r_glim.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_U64)
  t.eq!(match r_glim.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  stack_lim = match r_glim.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  assert(stack_lim > 0_u64)

  mut w_slim = codec.BinWriter.create
  w_slim.write_u64!(ctx_id); w_slim.write_u32!(0_u32); w_slim.write_u64!(stack_lim)
  rep_slim = eng.dispatch_op!(op.OP_CUDA_CTX_SET_LIMIT, "vm-cuda-live", 1_u64, w_slim.as_bytes, mut vram, None)
  (tsl, rcsl) = read_tag_and_rc(rep_slim.payload.as_bytes)
  t.eq!(tsl, cu.CUDA_RESP_TAG_STATUS); t.eq!(rcsl, gpu.CUDA_SUCCESS)

  mut w_cid = codec.BinWriter.create
  w_cid.write_u64!(ctx_id)
  rep_prio = eng.dispatch_op!(op.OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE, "vm-cuda-live", 1_u64, w_cid.as_bytes, mut vram, None)
  (tpr, rcpr) = read_tag_and_rc(rep_prio.payload.as_bytes)
  t.eq!(tpr, cu.CUDA_RESP_TAG_I32_PAIR); t.eq!(rcpr, gpu.CUDA_SUCCESS)

  rep_mi = eng.dispatch_op!(op.OP_CUDA_MEM_GET_INFO, "vm-cuda-live", 1_u64, w_cid.as_bytes, mut vram, None)
  mut r_mi = codec.BinReader.from_bytes(rep_mi.payload.as_bytes)
  t.eq!(match r_mi.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_MEM_INFO)
  t.eq!(match r_mi.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  free_b = match r_mi.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  tot_b = match r_mi.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  t.eq!(tot_b, 1_048_576_u64)
  assert(free_b <= tot_b)

  # 3. Real VRAM Allocation + Quota OOM Enforcement + HtoD / DtoD / MemsetD8 / MemsetD32 / DtoH
  mut w_a1 = codec.BinWriter.create
  w_a1.write_u64!(ctx_id); w_a1.write_u64!(256_u64)
  rep_a1 = eng.dispatch_op!(op.OP_CUDA_MEM_ALLOC, "vm-cuda-live", 1_u64, w_a1.as_bytes, mut vram, None)
  mut r_a1 = codec.BinReader.from_bytes(rep_a1.payload.as_bytes)
  t.eq!(match r_a1.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_U64)
  t.eq!(match r_a1.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  dptr1 = match r_a1.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  assert(dptr1 > 0_u64)

  rep_a2 = eng.dispatch_op!(op.OP_CUDA_MEM_ALLOC, "vm-cuda-live", 1_u64, w_a1.as_bytes, mut vram, None)
  mut r_a2 = codec.BinReader.from_bytes(rep_a2.payload.as_bytes)
  _ = r_a2.read_u8!; _ = r_a2.read_u32!
  dptr2 = match r_a2.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  assert(dptr2 > 0_u64)
  t.eq!(eng.live_alloc_count, 2_u64)
  t.eq!(vram.total_allocated, 512_u64)

  # Quota OOM check: requesting 2 MiB > 1 MiB VM hard limit MUST fail with CUDA_ERROR_OUT_OF_MEMORY
  mut w_oom = codec.BinWriter.create
  w_oom.write_u64!(ctx_id); w_oom.write_u64!(2_097_152_u64)
  rep_oom = eng.dispatch_op!(op.OP_CUDA_MEM_ALLOC, "vm-cuda-live", 1_u64, w_oom.as_bytes, mut vram, None)
  (toom, rcoom) = read_tag_and_rc(rep_oom.payload.as_bytes)
  t.eq!(toom, cu.CUDA_RESP_TAG_U64); t.eq!(rcoom, gpu.CUDA_ERROR_OUT_OF_MEMORY)

  # HtoD -> DtoD -> DtoH round-trip
  mut pat = Array[UInt8].with_capacity(64_u64)
  mut pi: UInt64 = 0_u64
  while pi < 64_u64; pat.push!((pi * 3_u64 + 17_u64).to_u8); pi += 1_u64; end
  mut w_htod = codec.BinWriter.create
  w_htod.write_u64!(ctx_id); w_htod.write_u64!(dptr1); _ = w_htod.write_bytes!(pat.as_bytes)
  rep_htod = eng.dispatch_op!(op.OP_CUDA_MEMCPY_HTOD, "vm-cuda-live", 1_u64, w_htod.as_bytes, mut vram, None)
  t.eq!(read_rc(rep_htod.payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_dtod = codec.BinWriter.create
  w_dtod.write_u64!(ctx_id); w_dtod.write_u64!(dptr2); w_dtod.write_u64!(dptr1); w_dtod.write_u64!(64_u64)
  rep_dtod = eng.dispatch_op!(op.OP_CUDA_MEMCPY_DTOD, "vm-cuda-live", 1_u64, w_dtod.as_bytes, mut vram, None)
  t.eq!(read_rc(rep_dtod.payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_dtoh = codec.BinWriter.create
  w_dtoh.write_u64!(ctx_id); w_dtoh.write_u64!(dptr2); w_dtoh.write_u64!(64_u64)
  rep_dtoh = eng.dispatch_op!(op.OP_CUDA_MEMCPY_DTOH, "vm-cuda-live", 1_u64, w_dtoh.as_bytes, mut vram, None)
  mut r_dtoh = codec.BinReader.from_bytes(rep_dtoh.payload.as_bytes)
  t.eq!(match r_dtoh.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_DATA)
  t.eq!(match r_dtoh.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  got_pat = match r_dtoh.read_bytes_capped!(256_u64) when Ok(b) then b when Err(_) then "".as_bytes end
  t.eq!(got_pat.size, 64_u64)
  t.eq!(got_pat[0], 17_u8)
  t.eq!(got_pat[63], (63_u64 * 3_u64 + 17_u64).to_u8)

  # MemsetD8 & MemsetD32
  mut w_m8 = codec.BinWriter.create
  w_m8.write_u64!(ctx_id); w_m8.write_u64!(dptr2); w_m8.write_u8!(0xA5_u8); w_m8.write_u64!(16_u64)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_MEMSET_D8, "vm-cuda-live", 1_u64, w_m8.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_m32 = codec.BinWriter.create
  w_m32.write_u64!(ctx_id); w_m32.write_u64!(dptr2); w_m32.write_u32!(0xCAFE_BABE_u32); w_m32.write_u64!(4_u64)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_MEMSET_D32, "vm-cuda-live", 1_u64, w_m32.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_dtoh16 = codec.BinWriter.create
  w_dtoh16.write_u64!(ctx_id); w_dtoh16.write_u64!(dptr2); w_dtoh16.write_u64!(16_u64)
  rep_m32 = eng.dispatch_op!(op.OP_CUDA_MEMCPY_DTOH, "vm-cuda-live", 1_u64, w_dtoh16.as_bytes, mut vram, None)
  mut r_m32 = codec.BinReader.from_bytes(rep_m32.payload.as_bytes)
  _ = r_m32.read_u8!; _ = r_m32.read_u32!
  got_m32 = match r_m32.read_bytes_capped!(32_u64) when Ok(b) then b when Err(_) then "".as_bytes end
  t.eq!(endian.read_le_u32(got_m32, 0_u64), 0xCAFE_BABE_u32)
  t.eq!(endian.read_le_u32(got_m32, 12_u64), 0xCAFE_BABE_u32)

  # 4. LIVE RTX A5000 PTX 7.0 KERNEL LAUNCH (`out[i] = i * 5 + 11` for 64 threads!)
  ptx = build_add_mul_ptx
  mut w_mod = codec.BinWriter.create
  w_mod.write_u64!(ctx_id); _ = w_mod.write_bytes!(ptx.as_bytes)
  rep_mod = eng.dispatch_op!(op.OP_CUDA_MODULE_LOAD_DATA, "vm-cuda-live", 1_u64, w_mod.as_bytes, mut vram, None)
  mut r_mod = codec.BinReader.from_bytes(rep_mod.payload.as_bytes)
  t.eq!(match r_mod.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_U64)
  t.eq!(match r_mod.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  mod_id = match r_mod.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  assert(mod_id > 0_u64)

  mut w_fn = codec.BinWriter.create
  w_fn.write_u64!(ctx_id); w_fn.write_u64!(mod_id); _ = w_fn.write_str!("add_mul_kernel")
  rep_fn = eng.dispatch_op!(op.OP_CUDA_MODULE_GET_FUNCTION, "vm-cuda-live", 1_u64, w_fn.as_bytes, mut vram, None)
  mut r_fn = codec.BinReader.from_bytes(rep_fn.payload.as_bytes)
  t.eq!(match r_fn.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_U64)
  t.eq!(match r_fn.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  func_id = match r_fn.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  assert(func_id > 0_u64)

  # Query kernel param info via cuFuncGetParamInfo (tag 8)
  mut w_pi = codec.BinWriter.create
  w_pi.write_u64!(ctx_id); w_pi.write_u64!(func_id)
  rep_pi = eng.dispatch_op!(op.OP_CUDA_FUNC_GET_PARAM_INFO, "vm-cuda-live", 1_u64, w_pi.as_bytes, mut vram, None)
  (tpi, rcpi) = read_tag_and_rc(rep_pi.payload.as_bytes)
  t.eq!(tpi, cu.CUDA_RESP_TAG_PARAM_INFO)
  assert(rcpi == gpu.CUDA_SUCCESS || rcpi == gpu.CUDA_ERROR_NOT_SUPPORTED)

  # Launch kernel via kernelParams: out=dptr1, scale=5, bias=11
  mut w_ln = codec.BinWriter.create
  w_ln.write_u64!(ctx_id); w_ln.write_u64!(func_id)
  w_ln.write_u32!(1_u32); w_ln.write_u32!(1_u32); w_ln.write_u32!(1_u32)   # gridDim
  w_ln.write_u32!(64_u32); w_ln.write_u32!(1_u32); w_ln.write_u32!(1_u32)  # blockDim
  w_ln.write_u32!(0_u32)  # sharedMemBytes
  w_ln.write_u64!(0_u64)  # default stream
  w_ln.write_u32!(3_u32)  # 3 params
  mut p0 = codec.BinWriter.create; p0.write_u64!(dptr1); _ = w_ln.write_bytes!(p0.as_bytes)
  mut p1 = codec.BinWriter.create; p1.write_u32!(5_u32); _ = w_ln.write_bytes!(p1.as_bytes)
  mut p2 = codec.BinWriter.create; p2.write_u32!(11_u32); _ = w_ln.write_bytes!(p2.as_bytes)
  _ = w_ln.write_bytes!("".as_bytes) # empty extra_buffer
  rep_ln = eng.dispatch_op!(op.OP_CUDA_LAUNCH_KERNEL, "vm-cuda-live", 1_u64, w_ln.as_bytes, mut vram, None)
  t.eq!(read_rc(rep_ln.payload.as_bytes), gpu.CUDA_SUCCESS)

  rep_sync = eng.dispatch_op!(op.OP_CUDA_CTX_SYNCHRONIZE, "vm-cuda-live", 1_u64, w_cid.as_bytes, mut vram, None)
  t.eq!(read_rc(rep_sync.payload.as_bytes), gpu.CUDA_SUCCESS)

  # Read back all 64 u32s and verify EVERY SINGLE GPU-computed value!
  mut w_dtoh_k = codec.BinWriter.create
  w_dtoh_k.write_u64!(ctx_id); w_dtoh_k.write_u64!(dptr1); w_dtoh_k.write_u64!(256_u64)
  rep_k = eng.dispatch_op!(op.OP_CUDA_MEMCPY_DTOH, "vm-cuda-live", 1_u64, w_dtoh_k.as_bytes, mut vram, None)
  mut r_k = codec.BinReader.from_bytes(rep_k.payload.as_bytes)
  t.eq!(match r_k.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, cu.CUDA_RESP_TAG_DATA)
  t.eq!(match r_k.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  k_out = match r_k.read_bytes_capped!(512_u64) when Ok(b) then b when Err(_) then "".as_bytes end
  t.eq!(k_out.size, 256_u64)
  mut ki: UInt32 = 0_u32
  while ki < 64_u32
    got_v = endian.read_le_u32(k_out, ki.to_u64 * 4_u64)
    exp_v = ki * 5_u32 + 11_u32
    t.eq!(got_v, exp_v)
    ki += 1_u32
  end
  puts "live RTX CUDA PTX kernel verified on #{gpu_name} (sm_#{cc_maj_d}#{cc_min_d}, pci=#{pci_id}): 64/64 threads exact (out[0]=11, out[63]=326)"

  # Also test cuLaunchKernel via `extra_buffer` (`CU_LAUNCH_PARAM_BUFFER_POINTER`) path: out[i] = i * 2 + 100
  mut extra = codec.BinWriter.create
  extra.write_u64!(dptr2); extra.write_u32!(2_u32); extra.write_u32!(100_u32)
  mut w_ln2 = codec.BinWriter.create
  w_ln2.write_u64!(ctx_id); w_ln2.write_u64!(func_id)
  w_ln2.write_u32!(1_u32); w_ln2.write_u32!(1_u32); w_ln2.write_u32!(1_u32)
  w_ln2.write_u32!(64_u32); w_ln2.write_u32!(1_u32); w_ln2.write_u32!(1_u32)
  w_ln2.write_u32!(0_u32); w_ln2.write_u64!(0_u64)
  w_ln2.write_u32!(0_u32) # 0 kernelParams
  _ = w_ln2.write_bytes!(extra.as_bytes)
  rep_ln2 = eng.dispatch_op!(op.OP_CUDA_LAUNCH_KERNEL, "vm-cuda-live", 1_u64, w_ln2.as_bytes, mut vram, None)
  t.eq!(read_rc(rep_ln2.payload.as_bytes), gpu.CUDA_SUCCESS)
  _ = eng.dispatch_op!(op.OP_CUDA_CTX_SYNCHRONIZE, "vm-cuda-live", 1_u64, w_cid.as_bytes, mut vram, None)
  mut w_dtoh_k2 = codec.BinWriter.create
  w_dtoh_k2.write_u64!(ctx_id); w_dtoh_k2.write_u64!(dptr2); w_dtoh_k2.write_u64!(256_u64)
  rep_k2 = eng.dispatch_op!(op.OP_CUDA_MEMCPY_DTOH, "vm-cuda-live", 1_u64, w_dtoh_k2.as_bytes, mut vram, None)
  mut r_k2 = codec.BinReader.from_bytes(rep_k2.payload.as_bytes)
  _ = r_k2.read_u8!; _ = r_k2.read_u32!
  k2_out = match r_k2.read_bytes_capped!(512_u64) when Ok(b) then b when Err(_) then "".as_bytes end
  t.eq!(endian.read_le_u32(k2_out, 0_u64), 100_u32)
  t.eq!(endian.read_le_u32(k2_out, 63_u64 * 4_u64), 226_u32)

  # 5. Streams, Async Copies & Events
  mut w_sc = codec.BinWriter.create
  w_sc.write_u64!(ctx_id); w_sc.write_u32!(0_u32)
  rep_sc = eng.dispatch_op!(op.OP_CUDA_STREAM_CREATE, "vm-cuda-live", 1_u64, w_sc.as_bytes, mut vram, None)
  mut r_sc = codec.BinReader.from_bytes(rep_sc.payload.as_bytes)
  _ = r_sc.read_u8!; t.eq!(match r_sc.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  stream_id = match r_sc.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  assert(stream_id > 0_u64)

  mut w_ec = codec.BinWriter.create
  w_ec.write_u64!(ctx_id); w_ec.write_u32!(0_u32)
  rep_e1 = eng.dispatch_op!(op.OP_CUDA_EVENT_CREATE, "vm-cuda-live", 1_u64, w_ec.as_bytes, mut vram, None)
  mut r_e1 = codec.BinReader.from_bytes(rep_e1.payload.as_bytes)
  _ = r_e1.read_u8!; _ = r_e1.read_u32!
  ev1 = match r_e1.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  rep_e2 = eng.dispatch_op!(op.OP_CUDA_EVENT_CREATE, "vm-cuda-live", 1_u64, w_ec.as_bytes, mut vram, None)
  mut r_e2 = codec.BinReader.from_bytes(rep_e2.payload.as_bytes)
  _ = r_e2.read_u8!; _ = r_e2.read_u32!
  ev2 = match r_e2.read_u64! when Ok(v) then v when Err(_) then 0_u64 end

  mut w_rec1 = codec.BinWriter.create; w_rec1.write_u64!(ctx_id); w_rec1.write_u64!(ev1); w_rec1.write_u64!(stream_id)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_EVENT_RECORD, "vm-cuda-live", 1_u64, w_rec1.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_ha = codec.BinWriter.create
  w_ha.write_u64!(ctx_id); w_ha.write_u64!(dptr1); w_ha.write_u64!(stream_id); _ = w_ha.write_bytes!(pat.as_bytes)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_MEMCPY_HTOD_ASYNC, "vm-cuda-live", 1_u64, w_ha.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_dda = codec.BinWriter.create
  w_dda.write_u64!(ctx_id); w_dda.write_u64!(dptr2); w_dda.write_u64!(dptr1); w_dda.write_u64!(stream_id); w_dda.write_u64!(64_u64)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_MEMCPY_DTOD_ASYNC, "vm-cuda-live", 1_u64, w_dda.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_dha = codec.BinWriter.create
  w_dha.write_u64!(ctx_id); w_dha.write_u64!(dptr2); w_dha.write_u64!(stream_id); w_dha.write_u64!(64_u64)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_MEMCPY_DTOH_ASYNC, "vm-cuda-live", 1_u64, w_dha.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_rec2 = codec.BinWriter.create; w_rec2.write_u64!(ctx_id); w_rec2.write_u64!(ev2); w_rec2.write_u64!(stream_id)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_EVENT_RECORD, "vm-cuda-live", 1_u64, w_rec2.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_es = codec.BinWriter.create; w_es.write_u64!(ctx_id); w_es.write_u64!(ev2)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_EVENT_SYNCHRONIZE, "vm-cuda-live", 1_u64, w_es.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_EVENT_QUERY, "vm-cuda-live", 1_u64, w_es.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_el = codec.BinWriter.create; w_el.write_u64!(ctx_id); w_el.write_u64!(ev1); w_el.write_u64!(ev2)
  rep_el = eng.dispatch_op!(op.OP_CUDA_EVENT_ELAPSED_TIME, "vm-cuda-live", 1_u64, w_el.as_bytes, mut vram, None)
  (tel, rcel) = read_tag_and_rc(rep_el.payload.as_bytes)
  t.eq!(tel, cu.CUDA_RESP_TAG_F32); t.eq!(rcel, gpu.CUDA_SUCCESS)

  mut w_swe = codec.BinWriter.create; w_swe.write_u64!(ctx_id); w_swe.write_u64!(stream_id); w_swe.write_u64!(ev2); w_swe.write_u32!(0_u32)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_STREAM_WAIT_EVENT, "vm-cuda-live", 1_u64, w_swe.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_sh = codec.BinWriter.create; w_sh.write_u64!(ctx_id); w_sh.write_u64!(stream_id)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_STREAM_SYNCHRONIZE, "vm-cuda-live", 1_u64, w_sh.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_STREAM_QUERY, "vm-cuda-live", 1_u64, w_sh.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  # 6. Cleanup: destroy events, stream, unload module, free allocs, destroy context, teardown
  mut w_ed1 = codec.BinWriter.create; w_ed1.write_u64!(ctx_id); w_ed1.write_u64!(ev1)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_EVENT_DESTROY, "vm-cuda-live", 1_u64, w_ed1.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_EVENT_DESTROY, "vm-cuda-live", 1_u64, w_es.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_STREAM_DESTROY, "vm-cuda-live", 1_u64, w_sh.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_mu = codec.BinWriter.create; w_mu.write_u64!(ctx_id); w_mu.write_u64!(mod_id)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_MODULE_UNLOAD, "vm-cuda-live", 1_u64, w_mu.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)

  mut w_f1 = codec.BinWriter.create; w_f1.write_u64!(ctx_id); w_f1.write_u64!(dptr1)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_MEM_FREE, "vm-cuda-live", 1_u64, w_f1.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)
  mut w_f2 = codec.BinWriter.create; w_f2.write_u64!(ctx_id); w_f2.write_u64!(dptr2)
  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_MEM_FREE, "vm-cuda-live", 1_u64, w_f2.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)
  t.eq!(vram.total_allocated, 0_u64)

  t.eq!(read_rc(eng.dispatch_op!(op.OP_CUDA_CTX_DESTROY, "vm-cuda-live", 1_u64, w_cid.as_bytes, mut vram, None).payload.as_bytes), gpu.CUDA_SUCCESS)
  t.eq!(eng.live_context_count, 0_u64)
  eng.teardown!("vm-cuda-live", mut vram, None)
end

def test_live_pinned_shm_and_async_htod_ring
  mut eng = cu.CudaSessionEngine.create(true)
  assert(eng.available?)
  assert(!eng.pinned_shm_registered?)

  mut vram = ledger.HeliosVramLedger.create(67_108_864_u64, 1_048_576_u64)
  vram.register_vm!(ledger.VmVramPolicy.new(
    vm_id: "vm-cuda-pin",
    hard_limit_bytes: 16_777_216_u64,
    soft_limit_bytes: 8_388_608_u64,
    overcommit_allowed: false
  ))

  mut shm = match shm_region.ShmRegion.create_memfd("cuda-pin-test", 4_194_304_u64)
    when Ok(r)  then r
    when Err(_) then assert(false); eng.teardown!("vm-cuda-pin", mut vram, None); return ()
  end
  _ = eng.register_pinned_shm!(shm.base_ptr, shm.len)

  # Create context + 1 MiB device buffer + stream (triggers deferred cuMemHostRegister_v2!)
  mut w_ctx = codec.BinWriter.create
  w_ctx.write_i32!(0_i32); w_ctx.write_u32!(0_u32)
  rep_ctx = eng.dispatch_op!(op.OP_CUDA_CTX_CREATE, "vm-cuda-pin", 1_u64, w_ctx.as_bytes, mut vram, None)
  mut r_ctx = codec.BinReader.from_bytes(rep_ctx.payload.as_bytes)
  _ = r_ctx.read_u8!; t.eq!(match r_ctx.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  cid = match r_ctx.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  pinned = eng.pinned_shm_registered?
  assert(pinned)

  mut w_alc = codec.BinWriter.create
  w_alc.write_u64!(cid); w_alc.write_u64!(1_048_576_u64)
  # Verify dispatch_no_vram_op! returns None for OP_CUDA_MEM_ALLOC (requires HeliosVramLedger)
  assert(eng.dispatch_no_vram_op!(op.OP_CUDA_MEM_ALLOC, 1_u64, w_alc.as_bytes).none?)
  rep_alc = eng.dispatch_op!(op.OP_CUDA_MEM_ALLOC, "vm-cuda-pin", 1_u64, w_alc.as_bytes, mut vram, None)
  mut r_alc = codec.BinReader.from_bytes(rep_alc.payload.as_bytes)
  _ = r_alc.read_u8!; t.eq!(match r_alc.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  dptr = match r_alc.read_u64! when Ok(v) then v when Err(_) then 0_u64 end

  mut w_sc = codec.BinWriter.create
  w_sc.write_u64!(cid); w_sc.write_u32!(0_u32)
  rep_sc = match eng.dispatch_no_vram_op!(op.OP_CUDA_STREAM_CREATE, 1_u64, w_sc.as_bytes)
    when Some(b) then b
    when None    then assert(false); Array[UInt8].new
  end
  mut r_sc = codec.BinReader.from_bytes(rep_sc.as_bytes)
  _ = r_sc.read_u8!; _ = r_sc.read_u32!
  sid = match r_sc.read_u64! when Ok(v) then v when Err(_) then 0_u64 end

  # Write known pattern into SHM region and DMA directly via memcpy_htod_raw! + 16x async memcpy_htod_async_raw!
  Mem.volatile_write_u32(shm.base_addr, 0xDEAD_C0DE_u32)
  Mem.volatile_write_u32(shm.base_addr + 262140_u64, 0xBEEF_F00D_u32)
  rep_raw = eng.memcpy_htod_raw!(cid, dptr, shm.base_ptr, 262144_u64)
  t.eq!(read_rc(rep_raw.as_bytes), gpu.CUDA_SUCCESS)

  t0 = Clock.monotonic_ns
  for _ai in 0...16
    rep_ar = eng.memcpy_htod_async_raw!(cid, dptr, sid, shm.base_ptr, 262144_u64)
    t.eq!(read_rc(rep_ar.as_bytes), gpu.CUDA_SUCCESS)
  end
  mut w_ss = codec.BinWriter.create; w_ss.write_u64!(cid); w_ss.write_u64!(sid)
  match eng.dispatch_no_vram_op!(op.OP_CUDA_STREAM_SYNCHRONIZE, 1_u64, w_ss.as_bytes)
    when Some(b) then t.eq!(read_rc(b.as_bytes), gpu.CUDA_SUCCESS)
    when None    then assert(false)
  end
  dt_us = (Clock.monotonic_ns - t0) / 1000

  # Verify DtoH bytes match exact pinned SHM pattern
  mut w_dtoh = codec.BinWriter.create
  w_dtoh.write_u64!(cid); w_dtoh.write_u64!(dptr); w_dtoh.write_u64!(262144_u64)
  rep_d = match eng.dispatch_no_vram_op!(op.OP_CUDA_MEMCPY_DTOH, 1_u64, w_dtoh.as_bytes)
    when Some(b) then b
    when None    then assert(false); Array[UInt8].new
  end
  mut rd = codec.BinReader.from_bytes(rep_d.as_bytes)
  _ = rd.read_u8!; t.eq!(match rd.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
  got = match rd.read_bytes_capped!(524288_u64) when Ok(b) then b when Err(_) then "".as_bytes end
  t.eq!(got.size, 262144_u64)
  t.eq!(endian.read_le_u32(got, 0_u64), 0xDEAD_C0DE_u32)
  t.eq!(endian.read_le_u32(got, 262140_u64), 0xBEEF_F00D_u32)

  eng.unregister_pinned_shm!
  assert(!eng.pinned_shm_registered?)
  eng.teardown!("vm-cuda-pin", mut vram, None)
  t.eq!(vram.total_allocated, 0_u64)
  puts "live RTX CUDA pinned-SHM (#{pinned}) + 16x256KiB async HtoD ring (4 MiB in #{dt_us} us) PASS"
end

def main -> Int32
  test_cuda_contracts_and_canonical_resp_encoders
  test_live_rtx_cuda_vram_and_ptx_kernel
  test_live_pinned_shm_and_async_htod_ring
  0_i32
end
