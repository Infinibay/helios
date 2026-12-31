# Helios OpenGL 4.6 WGL ICD — Freestanding GLSL -> Logical SPIR-V 1.5 Compiler Bridge
# Owns:    Compiles guest GLSL 1.10-4.60 vertex/fragment/compute sources into Vulkan 1.3
#          Logical SPIR-V 1.5 via helios-shader-compiler + computes 32-byte BLAKE3 CAS hash.
# Safety:  Uses kernel32!HeapAlloc via helios-client-core #[alloc] (ZERO CRT on Win64/Win32!).

module HeliosOglShaderBridge

import helios_client_core.win_heap as wheap
import helios_shader_compiler.glsl_lower as glsl_low
import helios_shader_compiler.shader_cache as sc_cache
import helios_shader_compiler.binding_abi as sc_abi
import helios_shader_compiler.spirv_ops as sc_ops

pub const MAX_GLSL_SOURCE_BYTES: UInt64 = 131072_u64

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

# Computes the exact 32-byte BLAKE3 CAS hash for an arbitrary SPIR-V byte buffer.
pub trusted def compute_spirv_blake3_from_ptr(spv_ptr: RawPtr, spv_len: UInt64) -> FixedArray[UInt8, 32]
  return FixedArray.filled(0_u8) if Ffi.null?(spv_ptr) || spv_len == 0_u64 || spv_len > 4194304_u64
  mut tmp = Array[UInt8].with_capacity(spv_len)
  mut i: UInt64 = 0_u64
  while i < spv_len
    tmp.push!(Mem.volatile_read_u8(Ffi.ptr_add(spv_ptr, i.to_i64)))
    i += 1_u64
  end
  sc_cache.compute_host_spirv_cas_hash(tmp.as_bytes)
end

# Compiles GLSL source text from a raw guest buffer into HeapAlloc Logical SPIR-V 1.5 + 32B BLAKE3 CAS hash.
# stage: sc_abi.STAGE_VS (0), sc_abi.STAGE_PS (1), sc_abi.STAGE_CS (5).
pub trusted def compile_glsl_to_spirv(
  src_ptr: RawPtr,
  src_len: UInt64,
  gl_shader_type: UInt32
) -> CompiledSpirvBuf
  return CompiledSpirvBuf.failed if Ffi.null?(src_ptr) || src_len == 0_u64 || src_len > MAX_GLSL_SOURCE_BYTES
  mut src_str = String.with_capacity(src_len)
  mut i: UInt64 = 0_u64
  while i < src_len
    b = Mem.volatile_read_u8(Ffi.ptr_add(src_ptr, i.to_i64))
    break if b == 0_u8
    src_str.push_byte!(b)
    i += 1_u64
  end
  return CompiledSpirvBuf.failed if src_str.byte_len == 0_u64

  stage = if gl_shader_type == 0x8B30_u32
    sc_abi.STAGE_PS
  elsif gl_shader_type == 0x91B9_u32
    sc_abi.STAGE_CS
  else
    sc_abi.STAGE_VS
  end
  mut opts = glsl_low.GlslCompileOptions.default
  opts.spirv_ver = sc_ops.SPIRV_VERSION_1_5

  match glsl_low.compile_glsl(src_str, stage, opts)
    when Ok(compiled)
      n = compiled.spirv_bytes.size.to_u64
      return CompiledSpirvBuf.failed if n < 20_u64 || (n % 4_u64) != 0_u64
      h = sc_cache.compute_host_spirv_cas_hash(compiled.spirv_bytes.as_bytes)
      out_ptr = copy_array_to_win_heap(compiled.spirv_bytes)
      return CompiledSpirvBuf.failed if Ffi.null?(out_ptr)
      CompiledSpirvBuf.new(ptr: out_ptr, byte_len: n, blake3: h, ok: true)
    when Err(_)
      CompiledSpirvBuf.failed
  end
end
