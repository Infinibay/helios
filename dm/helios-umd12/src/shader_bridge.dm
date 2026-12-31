# Helios D3D12 UMD — Freestanding DXBC/DXIL -> Logical SPIR-V 1.5 Compiler Bridge
# Owns:    Wraps D3D12 DDI raw SM4/SM5 SHEX token streams (pCode from pfnCreate*Shader) into a
#          valid DXBC container OR passes full DXBC/DXIL blobs straight into helios-shader-compiler,
#          emitting HeapAlloc-backed Logical SPIR-V 1.5 + 32-byte BLAKE3 CAS hash (ZERO BDA!).
# Safety:  Uses kernel32!HeapAlloc via helios-client-core #[alloc] (ZERO CRT on Win64/Win32!).

module HeliosUmd12ShaderBridge

import helios_client_core.win_heap as wheap
import helios_shader_compiler.dxbc_container as dxbc_cont
import helios_shader_compiler.dxbc_lower_t2 as dxbc_t2
import helios_shader_compiler.dxil_ops as dxil_ops
import helios_shader_compiler.shader_cache as sc_cache
import helios_shader_compiler.spirv_ops as sc_ops

const DXBC_MAGIC_U32: UInt32 = 0x4342_5844_u32 # "DXBC"
const FOURCC_SHEX_U32: UInt32 = 0x5845_4853_u32 # "SHEX"
const MAX_SHADER_DWORDS: UInt32 = 262144_u32
const MAX_DXBC_BYTES: UInt64 = 4194304_u64

pub struct CompiledSpirvBuf
  ptr: RawPtr
  byte_len: UInt64
  blake3: FixedArray[UInt8, 32]
  ok: Bool
end

impl CompiledSpirvBuf
  pub def failed -> CompiledSpirvBuf
    CompiledSpirvBuf.new(
      ptr: Ffi.null,
      byte_len: 0_u64,
      blake3: FixedArray.filled(0_u8),
      ok: false
    )
  end
end

pub trusted def free_compiled_spirv!(buf_ptr: RawPtr, byte_len: UInt64)
  return if Ffi.null?(buf_ptr)
  wheap.win_heap_free(buf_ptr, byte_len, 8_u64)
end

def push_le_u32!(mut dst: Array[UInt8], v: UInt32)
  dst.push!((v & 0xFF_u32).to_u8)
  dst.push!(((v >> 8_u32) & 0xFF_u32).to_u8)
  dst.push!(((v >> 16_u32) & 0xFF_u32).to_u8)
  dst.push!(((v >> 24_u32) & 0xFF_u32).to_u8)
end

trusted def copy_array_to_win_heap(arr: Array[UInt8]) -> RawPtr
  n = arr.size.to_u64
  return Ffi.null if n == 0_u64
  dst = wheap.win_heap_alloc(n, 8_u64)
  return Ffi.null if Ffi.null?(dst)
  mut i: Int64 = 0
  while i < arr.size
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i), arr[i])
    i += 1
  end
  dst
end

trusted def build_dxbc_from_pcode(p_code: RawPtr) -> Array[UInt8]
  w0 = Mem.volatile_read_u32(p_code)
  if w0 == DXBC_MAGIC_U32
    total_sz = Mem.volatile_read_u32(Ffi.ptr_add(p_code, 24)).to_u64
    return Array[UInt8].new if total_sz < 32_u64 || total_sz > MAX_DXBC_BYTES
    mut out = Array[UInt8].with_capacity(total_sz)
    mut i: UInt64 = 0_u64
    while i < total_sz
      out.push!(Mem.volatile_read_u8(Ffi.ptr_add(p_code, i.to_i64)))
      i += 1_u64
    end
    return out
  end

  # Raw SM4/SM5 SHEX/SHDR token stream passed by D3D12Core.dll to PFND3D12DDI_CREATE_SHADER_0003:
  # pCode[0] = version token, pCode[1] = total DWORD count. Wrap into minimal 1-chunk DXBC container.
  num_dwords = Mem.volatile_read_u32(Ffi.ptr_add(p_code, 4))
  return Array[UInt8].new if num_dwords < 2_u32 || num_dwords > MAX_SHADER_DWORDS
  shex_bytes: UInt32 = num_dwords * 4_u32
  total_bytes: UInt32 = 44_u32 + shex_bytes
  mut out = Array[UInt8].with_capacity(total_bytes.to_u64)
  push_le_u32!(mut out, DXBC_MAGIC_U32)
  # 16-byte digest placeholder (parse_dxbc_container validates header/chunks without requiring MD5)
  mut z: Int64 = 0
  while z < 4
    push_le_u32!(mut out, 0_u32)
    z += 1
  end
  push_le_u32!(mut out, 1_u32)         # version = 1
  push_le_u32!(mut out, total_bytes)   # declared_size
  push_le_u32!(mut out, 1_u32)         # chunk_count = 1
  push_le_u32!(mut out, 36_u32)        # chunk[0] offset = 36
  push_le_u32!(mut out, FOURCC_SHEX_U32)
  push_le_u32!(mut out, shex_bytes)
  mut d: UInt32 = 0_u32
  while d < num_dwords
    push_le_u32!(mut out, Mem.volatile_read_u32(Ffi.ptr_add(p_code, d.to_i64 * 4)))
    d += 1_u32
  end
  out
end

# Compiles D3D12 DDI shader bytecode (raw SHEX/SHDR token stream OR full DXBC/DXIL container)
# into HeapAlloc-backed Logical SPIR-V 1.5 + 32-byte BLAKE3 CAS hash via helios-shader-compiler.
pub trusted def compile_d3d12_shader_to_spirv(p_code: RawPtr) -> CompiledSpirvBuf
  return CompiledSpirvBuf.failed if Ffi.null?(p_code)
  dxbc = build_dxbc_from_pcode(p_code)
  return CompiledSpirvBuf.failed if dxbc.size < 32

  is_dxil = match dxbc_cont.parse_dxbc_container(dxbc.as_bytes)
    when Ok(c)
      match c.dxil_chunk_idx
        when Some(_) then true
        when None    then false
      end
    when Err(_) then false
  end

  if is_dxil
    match dxil_ops.compile_dxil(dxbc.as_bytes, sc_ops.SPIRV_VERSION_1_5)
      when Ok(compiled)
        n = compiled.spirv_bytes.size.to_u64
        return CompiledSpirvBuf.failed if n < 20_u64 || (n % 4_u64) != 0_u64
        h = sc_cache.compute_host_spirv_cas_hash(compiled.spirv_bytes.as_bytes)
        out_ptr = copy_array_to_win_heap(compiled.spirv_bytes)
        return CompiledSpirvBuf.failed if Ffi.null?(out_ptr)
        return CompiledSpirvBuf.new(ptr: out_ptr, byte_len: n, blake3: h, ok: true)
      when Err(_)
        return CompiledSpirvBuf.failed
    end
  end

  match dxbc_t2.compile_dxbc_full(dxbc.as_bytes, sc_ops.SPIRV_VERSION_1_5)
    when Ok(lowered)
      n = lowered.spirv_bytes.size.to_u64
      return CompiledSpirvBuf.failed if n < 20_u64 || (n % 4_u64) != 0_u64
      h = sc_cache.compute_host_spirv_cas_hash(lowered.spirv_bytes.as_bytes)
      out_ptr = copy_array_to_win_heap(lowered.spirv_bytes)
      return CompiledSpirvBuf.failed if Ffi.null?(out_ptr)
      CompiledSpirvBuf.new(ptr: out_ptr, byte_len: n, blake3: h, ok: true)
    when Err(_)
      CompiledSpirvBuf.failed
  end
end
