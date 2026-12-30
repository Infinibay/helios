# Helios UMD11 — Live `helios-shader-compiler` Integration Test (DXBC -> Logical SPIR-V + BLAKE3 0x0181)

module HeliosUmd11ShaderTest

import std.test as test
import helios_shader_compiler.shader_cache as sc_cache
import src.hcmd_bridge as u_hcmd
import src.shader_bridge as u_sbridge

def push_u32!(mut out: Array[UInt8], v: UInt32)
  out.push!((v & 0xFF_u32).to_u8)
  out.push!(((v >> 8_u32) & 0xFF_u32).to_u8)
  out.push!(((v >> 16_u32) & 0xFF_u32).to_u8)
  out.push!(((v >> 24_u32) & 0xFF_u32).to_u8)
end

def build_minimal_ps_dxbc -> Array[UInt8]
  mut osgn = Array[UInt8].new
  push_u32!(mut osgn, 0_u32)
  push_u32!(mut osgn, 8_u32)

  mut shdr = Array[UInt8].new
  push_u32!(mut shdr, 0x0000_0040_u32)
  push_u32!(mut shdr, 3_u32)
  push_u32!(mut shdr, (1_u32 << 24_u32) | 62_u32)

  hdr_sz = 32_u32 + 8_u32
  off0 = hdr_sz
  off1 = off0 + 8_u32 + osgn.size.to_u32
  total = off1 + 8_u32 + shdr.size.to_u32

  mut out = Array[UInt8].with_capacity(total.to_u64)
  push_u32!(mut out, 0x43425844_u32) # "DXBC"
  push_u32!(mut out, 0_u32); push_u32!(mut out, 0_u32); push_u32!(mut out, 0_u32); push_u32!(mut out, 0_u32)
  push_u32!(mut out, 1_u32)
  push_u32!(mut out, total)
  push_u32!(mut out, 2_u32)
  push_u32!(mut out, off0)
  push_u32!(mut out, off1)
  push_u32!(mut out, 0x4E47534F_u32) # "OSGN"
  push_u32!(mut out, osgn.size.to_u32)
  for b in osgn
    out.push!(b)
  end
  push_u32!(mut out, 0x52444853_u32) # "SHDR"
  push_u32!(mut out, shdr.size.to_u32)
  for b in shdr
    out.push!(b)
  end
  out
end

def main -> Int32
  test.describe("Helios UMD11 <-> helios-shader-compiler Integration") do |mut s|
    s.it!("verifies <= 4-set descriptor ABI parity across all 6 stages") do
      for st in 0_u32..5_u32
        assert(u_sbridge.verify_shader_abi_parity?(st))
      end
    end

    s.it!("compiles DXBC PS -> Logical SPIR-V + 32B BLAKE3 0x0181 CAS hit") do
      mut lru = sc_cache.MemoryShaderCache.create(4194304_u64)
      dxbc = build_minimal_ps_dxbc
      r1 = match u_sbridge.compile_dxbc_for_umd11!(mut lru, 42_u64, u_hcmd.STAGE_PS, dxbc.as_bytes)
        when Ok(v)  then v
        when Err(_) then assert(false); return
      end
      assert(!r1.from_cache)
      assert(r1.descriptor_set == 0_u32)
      assert(r1.spirv_bytes.size >= 20)
      assert(r1.by_hash_wire_req.opcode == u_hcmd.OP_VK_CREATE_SHADER_MODULE_BY_HASH)
      assert(r1.by_hash_wire_req.payload_len == 40_u16)

      r2 = match u_sbridge.compile_dxbc_for_umd11!(mut lru, 43_u64, u_hcmd.STAGE_PS, dxbc.as_bytes)
        when Ok(v)  then v
        when Err(_) then assert(false); return
      end
      assert(r2.from_cache)
      mut bi: UInt64 = 0_u64
      while bi < 32_u64
        assert(r1.blake3_cas_hash[bi] == r2.blake3_cas_hash[bi])
        assert(r1.by_hash_wire_req.payload[8_u64 + bi] == r2.blake3_cas_hash[bi])
        bi += 1_u64
      end
    end
  end
  0_i32
end
