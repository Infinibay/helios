# Helios Host — CUDA Driver API Stateless Operation Helpers (Queries, Modules & Kernel Launch)
# Owns:    Stateless libcuda.so.1 FFI helpers for device queries, module/function lookup, param info, and cuLaunchKernel packing
# Flow:    cuda_exec -> cuda_exec_ops -> dlopen'd libcuda.so.1 function pointers (via Ffi.call)
# Failure: returns canonical 1-byte tagged CudaRpcResp payloads matching helios-cuda-icd; zero hard libcuda.so.1 link deps
# Debug:   modular split of cuda_exec.dm keeping all CUDA dispatchers <= 650L per file and <= 100L per function

module HeliosHostCudaExecOps

import std.core.endian as endian
import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.codec as codec
import gpu_backend as gpu
import cuda_abi as cabi

pub def cu_ptr_from_u64(addr: UInt64) -> RawPtr
  trusted(reason: "reconstructing opaque CUDA handle pointer from u64") do
    ffi.u64_to_ptr(addr)
  end
end

pub def read_cstr_bytes(buf: Bytes, max_len: UInt64) -> String
  mut out = String.with_capacity(64)
  mut i: UInt64 = 0_u64
  while i < max_len && i < buf.size
    b = buf[i]
    break if b == 0_u8
    out.push_byte!(b)
    i += 1_u64
  end
  out
end

pub def write_u64_at!(mut buf: Array[UInt8], off: UInt64, v: UInt64)
  le = endian.write_le_u64(v)
  for i in 0_u64...8_u64
    buf[off + i] = le[i.to_i64]
  end
end

pub def stamp_dtoh_reply_hdr!(mut resp: Array[UInt8], rc: UInt32, sz: UInt64)
  resp[0] = cabi.CUDA_RESP_TAG_DATA
  r_le = endian.write_le_u32(rc)
  resp[1] = r_le[0]; resp[2] = r_le[1]; resp[3] = r_le[2]; resp[4] = r_le[3]
  l_le = endian.write_le_u32(sz.to_u32)
  resp[5] = l_le[0]; resp[6] = l_le[1]; resp[7] = l_le[2]; resp[8] = l_le[3]
end

pub def resolve_device_handle(drv: cabi.CudaDriverTable, ordinal: Int32) -> Result[Int32, UInt32]
  return Err(gpu.CUDA_ERROR_INVALID_DEVICE) if ordinal < 0_i32
  mut dev_buf = Array[UInt8].filled(4_u64, 0_u8)
  rc = trusted(reason: "cuDeviceGet(&dev, ordinal) on loaded libcuda.so.1") do
    Ffi.call[UInt32](drv.fn_device_get, dev_buf.as_mut_ptr, ordinal)
  end
  return Err(rc) if rc != gpu.CUDA_SUCCESS
  Ok(endian.read_le_u32(dev_buf.as_bytes, 0_u64).to_i32)
end

pub def query_device_compute_capability(drv: cabi.CudaDriverTable, dev: Int32) -> Result[(Int32, Int32), UInt32]
  mut maj_buf = Array[UInt8].filled(4_u64, 0_u8)
  mut min_buf = Array[UInt8].filled(4_u64, 0_u8)
  if !Ffi.null?(drv.fn_device_compute_capability)
    rc = trusted(reason: "cuDeviceComputeCapability") do
      Ffi.call[UInt32](drv.fn_device_compute_capability, maj_buf.as_mut_ptr, min_buf.as_mut_ptr, dev)
    end
    return Err(rc) if rc != gpu.CUDA_SUCCESS
    return Ok((endian.read_le_u32(maj_buf.as_bytes, 0_u64).to_i32, endian.read_le_u32(min_buf.as_bytes, 0_u64).to_i32))
  end
  return Err(gpu.CUDA_ERROR_NOT_SUPPORTED) if Ffi.null?(drv.fn_device_get_attr)
  rc1 = trusted(reason: "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR") do
    Ffi.call[UInt32](drv.fn_device_get_attr, maj_buf.as_mut_ptr, cabi.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)
  end
  return Err(rc1) if rc1 != gpu.CUDA_SUCCESS
  rc2 = trusted(reason: "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR") do
    Ffi.call[UInt32](drv.fn_device_get_attr, min_buf.as_mut_ptr, cabi.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)
  end
  return Err(rc2) if rc2 != gpu.CUDA_SUCCESS
  Ok((endian.read_le_u32(maj_buf.as_bytes, 0_u64).to_i32, endian.read_le_u32(min_buf.as_bytes, 0_u64).to_i32))
end

pub def dispatch_device_query(drv: cabi.CudaDriverTable, opcode: UInt16, mut r: codec.BinReader) -> Array[UInt8]
  if opcode == op.OP_CUDA_DEVICE_GET_COUNT
    mut cnt_buf = Array[UInt8].filled(4_u64, 0_u8)
    rc = trusted(reason: "cuDeviceGetCount") do Ffi.call[UInt32](drv.fn_device_get_count, cnt_buf.as_mut_ptr) end
    return cabi.encode_cuda_resp_i32(rc, endian.read_le_u32(cnt_buf.as_bytes, 0_u64).to_i32)
  elsif opcode == op.OP_CUDA_DEVICE_GET_NAME
    ord = match r.read_i32! when Ok(v) then v when Err(_) then return cabi.encode_cuda_resp_name(gpu.CUDA_ERROR_INVALID_VALUE, "") end
    dev = match resolve_device_handle(drv, ord) when Ok(d) then d when Err(e) then return cabi.encode_cuda_resp_name(e, "") end
    mut name_buf = Array[UInt8].filled(256_u64, 0_u8)
    rc = trusted(reason: "cuDeviceGetName") do Ffi.call[UInt32](drv.fn_device_get_name, name_buf.as_mut_ptr, 256_i32, dev) end
    return cabi.encode_cuda_resp_name(rc, if rc == gpu.CUDA_SUCCESS then read_cstr_bytes(name_buf.as_bytes, 256_u64) else "" end)
  elsif opcode == op.OP_CUDA_DEVICE_GET_ATTRIBUTE
    ord = match r.read_i32! when Ok(v) then v when Err(_) then return cabi.encode_cuda_resp_i32(gpu.CUDA_ERROR_INVALID_VALUE, 0_i32) end
    attr = match r.read_i32! when Ok(v) then v when Err(_) then return cabi.encode_cuda_resp_i32(gpu.CUDA_ERROR_INVALID_VALUE, 0_i32) end
    dev = match resolve_device_handle(drv, ord) when Ok(d) then d when Err(e) then return cabi.encode_cuda_resp_i32(e, 0_i32) end
    mut out_buf = Array[UInt8].filled(4_u64, 0_u8)
    rc = trusted(reason: "cuDeviceGetAttribute") do Ffi.call[UInt32](drv.fn_device_get_attr, out_buf.as_mut_ptr, attr, dev) end
    return cabi.encode_cuda_resp_i32(rc, endian.read_le_u32(out_buf.as_bytes, 0_u64).to_i32)
  elsif opcode == op.OP_CUDA_DEVICE_GET_UUID
    ord = match r.read_i32! when Ok(v) then v when Err(_) then return cabi.encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) end
    dev = match resolve_device_handle(drv, ord) when Ok(d) then d when Err(e) then return cabi.encode_cuda_resp_data(e, "".as_bytes) end
    mut uuid_buf = Array[UInt8].filled(16_u64, 0_u8)
    rc = trusted(reason: "cuDeviceGetUuid") do Ffi.call[UInt32](drv.fn_device_get_uuid, uuid_buf.as_mut_ptr, dev) end
    return cabi.encode_cuda_resp_data(rc, uuid_buf.as_bytes)
  else
    ord = match r.read_i32! when Ok(v) then v when Err(_) then return cabi.encode_cuda_resp_name(gpu.CUDA_ERROR_INVALID_VALUE, "") end
    dev = match resolve_device_handle(drv, ord) when Ok(d) then d when Err(e) then return cabi.encode_cuda_resp_name(e, "") end
    mut bus_buf = Array[UInt8].filled(64_u64, 0_u8)
    rc = trusted(reason: "cuDeviceGetPCIBusId") do Ffi.call[UInt32](drv.fn_device_get_pci_bus_id, bus_buf.as_mut_ptr, 64_i32, dev) end
    return cabi.encode_cuda_resp_name(rc, if rc == gpu.CUDA_SUCCESS then read_cstr_bytes(bus_buf.as_bytes, 64_u64) else "" end)
  end
end

pub def exec_module_load_data(drv: cabi.CudaDriverTable, img: Bytes) -> Result[UInt64, UInt32]
  mut img_buf = Array[UInt8].filled(img.size + 1_u64, 0_u8)
  trusted(reason: "copying CUDA module image into NUL-terminated buffer") do ffi.memmove!(img_buf.as_mut_ptr, img.as_ptr, img.size) end
  mut mod_out = Array[UInt8].filled(8_u64, 0_u8)
  rc = if !Ffi.null?(drv.fn_module_load_data_ex)
    trusted(reason: "cuModuleLoadDataEx") do Ffi.call[UInt32](drv.fn_module_load_data_ex, mod_out.as_mut_ptr, img_buf.as_ptr, 0_u32, Ffi.null, Ffi.null) end
  elsif !Ffi.null?(drv.fn_module_load_data)
    trusted(reason: "cuModuleLoadData") do Ffi.call[UInt32](drv.fn_module_load_data, mod_out.as_mut_ptr, img_buf.as_ptr) end
  else gpu.CUDA_ERROR_NOT_SUPPORTED end
  if rc == gpu.CUDA_SUCCESS then Ok(endian.read_le_u64(mod_out.as_bytes, 0_u64)) else Err(rc) end
end

pub def exec_module_get_function(drv: cabi.CudaDriverTable, raw_mod: UInt64, fname: StrView) -> Result[UInt64, UInt32]
  mut name_c = Array[UInt8].with_capacity(fname.size.to_u64 + 1_u64)
  for ni in 0...fname.size
    name_c.push!(fname.byte_at(ni))
  end
  name_c.push!(0_u8)
  mut fn_out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "cuModuleGetFunction") do Ffi.call[UInt32](drv.fn_module_get_function, fn_out.as_mut_ptr, cu_ptr_from_u64(raw_mod), name_c.as_ptr) end
  if rc == gpu.CUDA_SUCCESS then Ok(endian.read_le_u64(fn_out.as_bytes, 0_u64)) else Err(rc) end
end

pub def exec_func_get_param_info(drv: cabi.CudaDriverTable, fn_ptr: RawPtr) -> Array[UInt8]
  return cabi.encode_cuda_resp_param_info(gpu.CUDA_ERROR_NOT_SUPPORTED, Array[UInt32].new, Array[UInt32].new) if Ffi.null?(drv.fn_func_get_param_info)
  mut offs = Array[UInt32].new; mut szs = Array[UInt32].new
  mut off_buf = Array[UInt8].filled(8_u64, 0_u8); mut sz_buf = Array[UInt8].filled(8_u64, 0_u8)
  for pidx in 0_u64...cabi.CUDA_MAX_KERNEL_PARAMS
    rc_p = trusted(reason: "cuFuncGetParamInfo") do Ffi.call[UInt32](drv.fn_func_get_param_info, fn_ptr, pidx, off_buf.as_mut_ptr, sz_buf.as_mut_ptr) end
    break if rc_p != gpu.CUDA_SUCCESS
    offs.push!(endian.read_le_u64(off_buf.as_bytes, 0_u64).to_u32)
    szs.push!(endian.read_le_u64(sz_buf.as_bytes, 0_u64).to_u32)
  end
  cabi.encode_cuda_resp_param_info(gpu.CUDA_SUCCESS, offs, szs)
end

pub def exec_launch_kernel_extra(
  drv: cabi.CudaDriverTable,
  fn_ptr: RawPtr,
  gx: UInt32, gy: UInt32, gz: UInt32,
  bx: UInt32, by: UInt32, bz: UInt32,
  smem: UInt32,
  st_ptr: RawPtr,
  extra_slice: Bytes
) -> UInt32
  mut extra_sz_box = Array[UInt8].filled(8_u64, 0_u8)
  write_u64_at!(mut extra_sz_box, 0_u64, extra_slice.size)
  mut cfg_ptrs = Array[UInt8].filled(40_u64, 0_u8)
  write_u64_at!(mut cfg_ptrs, 0_u64, cabi.CU_LAUNCH_PARAM_BUFFER_POINTER_TAG)
  write_u64_at!(mut cfg_ptrs, 8_u64, ffi.ptr_to_u64(extra_slice.as_ptr))
  write_u64_at!(mut cfg_ptrs, 16_u64, cabi.CU_LAUNCH_PARAM_BUFFER_SIZE_TAG)
  write_u64_at!(mut cfg_ptrs, 24_u64, ffi.ptr_to_u64(extra_sz_box.as_ptr))
  write_u64_at!(mut cfg_ptrs, 32_u64, cabi.CU_LAUNCH_PARAM_END_TAG)
  trusted(reason: "cuLaunchKernel with CU_LAUNCH_PARAM_BUFFER_POINTER") do
    Ffi.call[UInt32](drv.fn_launch_kernel, fn_ptr, gx, gy, gz, bx, by, bz, smem, st_ptr, Ffi.null, cfg_ptrs.as_mut_ptr)
  end
end
