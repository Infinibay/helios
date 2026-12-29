# Helios CUDA Driver API Shim — Core Verified Kernels, ELF64/Fatbin/PTX Parser,
# OP_CUDA_* RPC Codec, Session State & Composition Theorems Test Suite

module HeliosCudaIcdCoreSessionParserTest

import std.test as test
import std.core.endian as endian
import helios_proto.opcodes as op
import src.cuda_core as cc
import src.module_parser as mp
import src.rpc_codec as rpc
import src.session as sess
import src.main as m

def write_u16_at!(mut buf: Array[UInt8], off: Size, v: UInt16)
  b = endian.write_le_u16(v)
  buf[off] = b[0]; buf[off + 1_u64] = b[1]
end

def write_u32_at!(mut buf: Array[UInt8], off: Size, v: UInt32)
  b = endian.write_le_u32(v)
  buf[off] = b[0]; buf[off + 1_u64] = b[1]; buf[off + 2_u64] = b[2]; buf[off + 3_u64] = b[3]
end

def write_u64_at!(mut buf: Array[UInt8], off: Size, v: UInt64)
  b = endian.write_le_u64(v)
  buf[off] = b[0]; buf[off + 1_u64] = b[1]; buf[off + 2_u64] = b[2]; buf[off + 3_u64] = b[3]
  buf[off + 4_u64] = b[4]; buf[off + 5_u64] = b[5]; buf[off + 6_u64] = b[6]; buf[off + 7_u64] = b[7]
end

def test_cuda_core_kernels_stack_and_primary_ctx!
  assert(cc.cuda_init_flags_valid?(0_u32))
  assert(!cc.cuda_init_flags_valid?(1_u32))
  assert(cc.cuda_device_ordinal_valid?(0_i32, 2_i32))
  assert(!cc.cuda_device_ordinal_valid?(2_i32, 2_i32))
  assert(!cc.cuda_device_ordinal_valid?(-1_i32, 2_i32))
  assert(cc.cuda_use_v2_symbol?(0_i32))
  assert(cc.cuda_use_v2_symbol?(12060_i32))
  assert(!cc.cuda_use_v2_symbol?(3010_i32))

  test.eq!(cc.cuda_transfer_chunk_size(65536_u64), 65472_u64)
  test.eq!(cc.cuda_transfer_chunk_size(2048_u64), 4096_u64)
  test.eq!(cc.cuda_chunk_step(10000_u64, 4096_u64), 4096_u64)
  test.eq!(cc.cuda_chunk_step(500_u64, 4096_u64), 500_u64)
  assert(cc.cuda_mem_alloc_size_valid?(256_u64))
  assert(!cc.cuda_mem_alloc_size_valid?(0_u64))
  assert(cc.cuda_handle_id_valid?(1_u64))
  assert(!cc.cuda_handle_id_valid?(0_u64))

  match cc.cuda_devptr_add_safe(0x7000_0000_u64, 512_u64, 4096_u64)
    when Some(p) then test.eq!(p, 0x7000_0200_u64)
    when None    then assert(false)
  end
  assert(cc.cuda_devptr_add_safe(0_u64, 0_u64, 4096_u64).none?)
  assert(cc.cuda_devptr_add_safe(0x7000_0000_u64, 4097_u64, 4096_u64).none?)

  assert(cc.cuda_grid_launch_dims_valid?(16_u64, 1_u64, 1_u64, 32_u64, 8_u64, 1_u64, 4096_u64))
  assert(!cc.cuda_grid_launch_dims_valid?(0_u64, 1_u64, 1_u64, 32_u64, 1_u64, 1_u64, 0_u64))
  assert(!cc.cuda_grid_launch_dims_valid?(1_u64, 1_u64, 1_u64, 64_u64, 32_u64, 1_u64, 0_u64))

  match cc.cuda_fatbin_total_len_verified(cc.FATBIN_MAGIC_MODERN, 16_u64, 1024_u64)
    when Some(l) then test.eq!(l, 1040_u64)
    when None    then assert(false)
  end
  assert(cc.cuda_fatbin_total_len_verified(0xDEADBEEF_u32, 16_u64, 1024_u64).none?)
  match cc.cuda_elf64_range_end_verified(64_u64, 128_u64)
    when Some(e) then test.eq!(e, 192_u64)
    when None    then assert(false)
  end

  # CudaContextStack LIFO + explicit-unbound semantics
  mut stk = cc.CudaContextStack.create
  test.eq!(stk.depth, 0_u64)
  assert(!stk.is_explicitly_unbound?)
  test.eq!(stk.current_ctx, 0_u64)
  test.eq!(stk.effective_ctx(99_u64), 99_u64)
  assert(stk.push_ctx!(10_u64))
  assert(stk.push_ctx!(20_u64))
  test.eq!(stk.depth, 2_u64)
  test.eq!(stk.current_ctx, 20_u64)
  assert(stk.set_current!(30_u64))
  test.eq!(stk.current_ctx, 30_u64)
  test.eq!(stk.pop_ctx!, 30_u64)
  test.eq!(stk.pop_ctx!, 10_u64)
  assert(stk.is_explicitly_unbound?)
  test.eq!(stk.effective_ctx(99_u64), 0_u64) # Explicitly unbound suppresses default_ctx!

  # CudaPrimaryCtxTable refcount & reset
  mut pt = cc.CudaPrimaryCtxTable.create(2_u64)
  assert(!pt.is_active?(0_u64))
  test.eq!(pt.refcount_of(0_u64), 0_u32)
  assert(pt.set_flags!(0_u64, 0x05_u32))
  test.eq!(pt.flags_of(0_u64), 0x05_u32)
  test.eq!(pt.retain!(0_u64, 100_u64), 100_u64)
  test.eq!(pt.retain!(0_u64, 101_u64), 100_u64) # Reuses existing primary ctx
  assert(pt.is_active?(0_u64))
  test.eq!(pt.refcount_of(0_u64), 2_u32)
  test.eq!(pt.release!(0_u64), 0_u64) # Refcount 2 -> 1
  test.eq!(pt.release!(0_u64), 100_u64) # Refcount 1 -> 0 returns destroyed id
  assert(!pt.is_active?(0_u64))
  test.eq!(pt.retain!(1_u64, 200_u64), 200_u64)
  test.eq!(pt.reset!(1_u64), 200_u64)
  assert(!pt.is_active?(1_u64))
end

def test_module_parser_elf64_fatbin_and_ptx!
  # 1. Raw CUDA fatbin (modern magic 0xBA55ED50, header_size=16, fat_size=32 => total 48B)
  mut fb = Array[UInt8].with_capacity(64_u64)
  i = 0
  while i < 64
    fb.push!(0_u8)
    i += 1
  end
  write_u32_at!(mut fb, 0_u64, cc.FATBIN_MAGIC_MODERN)
  write_u16_at!(mut fb, 6_u64, 16_u16)
  write_u64_at!(mut fb, 8_u64, 32_u64)
  test.eq!(mp.detect_module_format(fb.as_bytes), mp.MOD_FMT_FATBIN)
  match mp.parse_fatbin_header_len(fb.as_bytes)
    when Some(l) then test.eq!(l, 48_u64)
    when None    then assert(false)
  end
  fb_out = mp.extract_module_payload(fb.as_bytes) or do assert(false); return end
  test.eq!(fb_out.size, 48_u64)

  # 2. ELF64 cubin with 1 PROGBITS section (128..256) + 1 NOBITS section (ignored!)
  mut elf = Array[UInt8].with_capacity(384_u64)
  j = 0
  while j < 384
    elf.push!(0_u8)
    j += 1
  end
  elf[0] = 0x7F_u8; elf[1] = 0x45_u8; elf[2] = 0x4C_u8; elf[3] = 0x46_u8
  elf[4] = 2_u8; elf[5] = 1_u8
  write_u64_at!(mut elf, 40_u64, 64_u64)  # e_shoff = 64
  write_u16_at!(mut elf, 58_u64, 64_u16)  # e_shentsize = 64
  write_u16_at!(mut elf, 60_u64, 2_u16)   # e_shnum = 2 (64..192)
  # Section 0: PROGBITS (type=1), offset=192, size=64 -> end=256
  write_u32_at!(mut elf, 68_u64, 1_u32)
  write_u64_at!(mut elf, 88_u64, 192_u64)
  write_u64_at!(mut elf, 96_u64, 64_u64)
  # Section 1: SHT_NOBITS (type=8), offset=256, size=4096 -> skipped!
  write_u32_at!(mut elf, 132_u64, 8_u32)
  write_u64_at!(mut elf, 152_u64, 256_u64)
  write_u64_at!(mut elf, 160_u64, 4096_u64)

  test.eq!(mp.detect_module_format(elf.as_bytes), mp.MOD_FMT_ELF64_CUBIN)
  match mp.parse_elf64_cubin_len(elf.as_bytes)
    when Some(l) then test.eq!(l, 256_u64)
    when None    then assert(false)
  end
  elf_out = mp.extract_module_payload(elf.as_bytes) or do assert(false); return end
  test.eq!(elf_out.size, 256_u64)

  # 3. NUL-terminated PTX source
  mut ptx = Array[UInt8].new
  ptx.push!(0x2E_u8); ptx.push!(0x76_u8); ptx.push!(0x38_u8); ptx.push!(0_u8); ptx.push!(0xFF_u8)
  test.eq!(mp.detect_module_format(ptx.as_bytes), mp.MOD_FMT_PTX_TEXT)
  ptx_out = mp.extract_module_payload(ptx.as_bytes) or do assert(false); return end
  test.eq!(ptx_out.size, 4_u64)
end

def test_rpc_codec_and_session!
  # Request encoders
  p_init = rpc.encode_init_req(0_u32)
  test.eq!(p_init.opcode, op.OP_CUDA_INIT)
  test.eq!(p_init.payload.size, 4_u64)
  test.eq!(rpc.encode_device_get_count_req.opcode, op.OP_CUDA_DEVICE_GET_COUNT)
  test.eq!(rpc.encode_device_ordinal_req(op.OP_CUDA_DEVICE_TOTAL_MEM, 0_i32).payload.size, 4_u64)
  test.eq!(rpc.encode_device_get_attribute_req(0_i32, 75_i32).payload.size, 8_u64)
  test.eq!(rpc.encode_ctx_create_req(0_i32, 0_u32).opcode, op.OP_CUDA_CTX_CREATE)
  test.eq!(rpc.encode_ctx_handle_req(op.OP_CUDA_CTX_SYNCHRONIZE, 1_u64).payload.size, 8_u64)
  test.eq!(rpc.encode_mem_alloc_req(1_u64, 4096_u64).payload.size, 16_u64)
  test.eq!(rpc.encode_mem_free_req(1_u64, 0x7000_0000_u64).payload.size, 16_u64)

  mut raw4 = Array[UInt8].new
  raw4.push!(1_u8); raw4.push!(2_u8); raw4.push!(3_u8); raw4.push!(4_u8)
  p_htod = rpc.encode_memcpy_htod_req(1_u64, 0x7000_0000_u64, Some(9_u64), raw4.as_bytes)
  test.eq!(p_htod.opcode, op.OP_CUDA_MEMCPY_HTOD_ASYNC)
  p_dtoh = rpc.encode_memcpy_dtoh_req(1_u64, 0x7000_0000_u64, None, 1024_u64)
  test.eq!(p_dtoh.opcode, op.OP_CUDA_MEMCPY_DTOH)

  # LaunchKernel wire layout: params (u32 count + per-param u32 len + bytes) BEFORE extra_buffer!
  mut kparams = Array[Array[UInt8]].new
  mut p0 = Array[UInt8].new
  p0.push!(0xAA_u8); p0.push!(0xBB_u8)
  kparams.push!(p0)
  p_launch = rpc.encode_launch_kernel_req(1_u64, 5_u64, 16_u32, 1_u32, 1_u32, 32_u32, 1_u32, 1_u32, 0_u32, 0_u64, kparams, raw4.as_bytes)
  test.eq!(p_launch.opcode, op.OP_CUDA_LAUNCH_KERNEL)
  # 52B fixed header + 4B params_count + (4B + 2B) param0 + (4B + 4B) extra_buf = 70 bytes
  test.eq!(p_launch.payload.size, 70_u64)
  test.eq!(endian.read_le_u32(p_launch.payload.as_bytes, 52_u64), 1_u32) # params.len() == 1
  test.eq!(endian.read_le_u32(p_launch.payload.as_bytes, 56_u64), 2_u32) # params[0].len() == 2
  test.eq!(endian.read_le_u32(p_launch.payload.as_bytes, 62_u64), 4_u32) # extra_buf.len() == 4

  # Byte-exact CudaRpcResp round-trips matching Rust `helios-proto/src/cuda.rs` tags 0..=8!
  raw_st = rpc.encode_resp_status(cc.CUDA_SUCCESS)
  test.eq!(raw_st[0], 0_u8) # tag 0 = Status
  r_st = rpc.decode_resp(raw_st.as_bytes) or do assert(false); return end
  test.eq!(r_st.tag, rpc.RESP_TAG_STATUS)
  test.eq!(r_st.cu_result, cc.CUDA_SUCCESS)

  raw_i32 = rpc.encode_resp_i32(cc.CUDA_SUCCESS, 1_i32)
  test.eq!(raw_i32[0], 1_u8) # tag 1 = I32 (matches live RTX A5000 [1, 0,0,0,0, 1,0,0,0])
  r_i32 = rpc.decode_resp(raw_i32.as_bytes) or do assert(false); return end
  test.eq!(r_i32.val_i32_a, 1_i32)

  raw_u64 = rpc.encode_resp_u64(cc.CUDA_SUCCESS, 8589934592_u64)
  test.eq!(raw_u64[0], 2_u8) # tag 2 = U64 (matches live RTX A5000 [2, 0,0,0,0, 0,0,0,0,2,0,0,0])
  r_u64 = rpc.decode_resp(raw_u64.as_bytes) or do assert(false); return end
  test.eq!(r_u64.val_u64_a, 8589934592_u64)

  raw_mi = rpc.encode_resp_mem_info(cc.CUDA_SUCCESS, 4096_u64, 8192_u64)
  test.eq!(raw_mi[0], 3_u8) # tag 3 = MemInfo
  r_mi = rpc.decode_resp(raw_mi.as_bytes) or do assert(false); return end
  test.eq!(r_mi.val_u64_a, 4096_u64)
  test.eq!(r_mi.val_u64_b, 8192_u64)

  raw_nm = rpc.encode_resp_name(cc.CUDA_SUCCESS, "NVIDIA RTX A5000")
  test.eq!(raw_nm[0], 4_u8) # tag 4 = Name
  r_nm = rpc.decode_resp(raw_nm.as_bytes) or do assert(false); return end
  test.eq!(r_nm.name, "NVIDIA RTX A5000")

  raw_dat = rpc.encode_resp_data(cc.CUDA_SUCCESS, raw4.as_bytes)
  test.eq!(raw_dat[0], 5_u8) # tag 5 = Data
  r_dat = rpc.decode_resp(raw_dat.as_bytes) or do assert(false); return end
  test.eq!(r_dat.data.size, 4_u64)

  raw_f32 = rpc.encode_resp_f32_bits(cc.CUDA_SUCCESS, 0x3F800000_u32)
  test.eq!(raw_f32[0], 6_u8) # tag 6 = F32
  r_f32 = rpc.decode_resp(raw_f32.as_bytes) or do assert(false); return end
  test.eq!(r_f32.val_f32_bits, 0x3F800000_u32)

  raw_pair = rpc.encode_resp_i32_pair(cc.CUDA_SUCCESS, 0_i32, -5_i32)
  test.eq!(raw_pair[0], 7_u8) # tag 7 = I32Pair
  r_pair = rpc.decode_resp(raw_pair.as_bytes) or do assert(false); return end
  test.eq!(r_pair.val_i32_a, 0_i32)
  test.eq!(r_pair.val_i32_b, -5_i32)

  mut p_offs = Array[UInt32].new
  p_offs.push!(0_u32); p_offs.push!(8_u32)
  mut p_szs = Array[UInt32].new
  p_szs.push!(8_u32); p_szs.push!(4_u32)
  raw_pi = rpc.encode_resp_param_info(cc.CUDA_SUCCESS, p_offs, p_szs)
  test.eq!(raw_pi[0], 8_u8) # tag 8 = ParamInfo (two sequential length-prefixed arrays!)
  r_pi = rpc.decode_resp(raw_pi.as_bytes) or do assert(false); return end
  test.eq!(r_pi.param_offsets.size, 2_u64)
  test.eq!(r_pi.param_offsets[1], 8_u32)
  test.eq!(r_pi.param_sizes.size, 2_u64)
  test.eq!(r_pi.param_sizes[1], 4_u32)

  # Chunked transfer planner
  spans = sess.plan_chunked_transfer(0x7000_0000_u64, 10000_u64, 4160_u64) or do assert(false); return end
  test.eq!(spans.size, 3_u64) # 4096 + 4096 + 1808 = 10000
  test.eq!(spans[2].byte_len, 1808_u64)
  test.eq!(spans[2].device_ptr, 0x7000_0000_u64 + 8192_u64)

  # CudaClientSession lifecycle
  mut s = sess.CudaClientSession.create(2_i32)
  assert(!s.is_initialized?)
  test.eq!(s.device_count, 2_i32)
  test.eq!(s.init!(1_u32), cc.CUDA_ERROR_INVALID_VALUE)
  test.eq!(s.init!(0_u32), cc.CUDA_SUCCESS)
  assert(s.is_initialized?)

  cid = s.ctx_create!(1_i32) or do assert(false); return end
  match s.ctx_device_ordinal(cid)
    when Some(ord) then test.eq!(ord, 1_i32)
    when None      then assert(false)
  end
  act = s.active_ctx_id or do assert(false); return end
  test.eq!(act, cid)

  dptr = s.mem_alloc!(4096_u64) or do assert(false); return end
  test.eq!(s.alloc_count, 1_u64)
  assert(s.validate_device_range?(dptr, 4096_u64))
  assert(!s.validate_device_range?(dptr, 4097_u64))

  # Kernel launch without cached func_params MUST return CUDA_ERROR_NOT_SUPPORTED when uses_kernel_params=true!
  test.eq!(s.validate_kernel_launch(77_u64, 1_u32, 1_u32, 1_u32, 32_u32, 1_u32, 1_u32, 0_u32, true, 0_u64), cc.CUDA_ERROR_NOT_SUPPORTED)
  mut slots = Array[sess.FuncParamSlot].new
  slots.push!(sess.FuncParamSlot.new(offset: 0_u32, size: 8_u32))
  s.cache_func_params!(77_u64, 55_u64, slots)
  assert(s.has_func_params?(77_u64))
  test.eq!(s.cached_func_count, 1_u64)
  test.eq!(s.validate_kernel_launch(77_u64, 1_u32, 1_u32, 1_u32, 32_u32, 1_u32, 1_u32, 0_u32, true, 0_u64), cc.CUDA_SUCCESS)
  test.eq!(s.evict_module_funcs!(55_u64), 1_u64)
  assert(!s.has_func_params?(77_u64))

  test.eq!(s.mem_free!(dptr), cc.CUDA_SUCCESS)
  test.eq!(s.alloc_count, 0_u64)
  pcid = s.primary_ctx_retain!(0_i32) or do assert(false); return end
  assert(pcid > 0_u64)
  test.eq!(s.primary_ctx_release!(0_i32), cc.CUDA_SUCCESS)
  test.eq!(s.ctx_destroy!(cid), cc.CUDA_SUCCESS)

  # All 4 main.dm composition theorems
  assert(m.verify_chunked_transfer_completeness(0x7000_0000_u64, 12000_u64, 8192_u64))
  assert(m.verify_module_binary_bounds(8192_u64, 64_u64, 512_u64))
  assert(m.verify_kernel_launch_invariants(64_u64, 32_u64, 16_u64))
  assert(m.verify_cuda_init_ordinal_and_version(0_i32, 2_i32))
  assert(m.verify_cuda_device_ordinal_sweep?(4_i32))
  assert(m.verify_cuda_batch_launch_configs?(8_u64, 16_u64, 16_u64))
end

def main -> Int32
  test_cuda_core_kernels_stack_and_primary_ctx!
  test_module_parser_elf64_fatbin_and_ptx!
  test_rpc_codec_and_session!
  0_i32
end
