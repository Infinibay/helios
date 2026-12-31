# Helios UMD11 — Live `helios-shader-compiler` Integration Test (DXBC -> Logical SPIR-V + BLAKE3 0x0181)

module HeliosUmd11ShaderTest

import std.test as test
import helios_shader_compiler.shader_cache as sc_cache
import helios_shader_compiler.dxbc_lower_t2 as sc_t2
import helios_shader_compiler.spirv_ops as sc_ops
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

    s.it!("emits SPIR-V Location 0 + Index 0/1 for DirectWrite ClearType dual-source PS (o0 + o1)") do
      # Build a minimal PS declaring o0 and o1 (SV_TARGET0 & SV_TARGET1)
      mut osgn = Array[UInt8].new
      push_u32!(mut osgn, 2_u32) # 2 entries
      push_u32!(mut osgn, 8_u32)
      str_off = 8_u32 + 48_u32
      # Entry 0: SV_TARGET0, reg=0
      push_u32!(mut osgn, str_off); push_u32!(mut osgn, 0_u32); push_u32!(mut osgn, 64_u32)
      push_u32!(mut osgn, 3_u32); push_u32!(mut osgn, 0_u32); push_u32!(mut osgn, 0x0F0F_u32)
      # Entry 1: SV_TARGET1, reg=1
      push_u32!(mut osgn, str_off); push_u32!(mut osgn, 1_u32); push_u32!(mut osgn, 64_u32)
      push_u32!(mut osgn, 3_u32); push_u32!(mut osgn, 1_u32); push_u32!(mut osgn, 0x0F0F_u32)
      # "SV_TARGET\0\0\0"
      for ch in [83_u8, 86_u8, 95_u8, 84_u8, 65_u8, 82_u8, 71_u8, 69_u8, 84_u8, 0_u8, 0_u8, 0_u8]
        osgn.push!(ch)
      end

      mut shdr = Array[UInt8].new
      push_u32!(mut shdr, 0x0000_0040_u32) # ps_4_0
      push_u32!(mut shdr, 9_u32)           # 9 dwords total
      # dcl_output o0.xyzw (opcode 101, len 3)
      push_u32!(mut shdr, (3_u32 << 24_u32) | 101_u32)
      push_u32!(mut shdr, 0x0010_20F2_u32)
      push_u32!(mut shdr, 0_u32)
      # dcl_output o1.xyzw (opcode 101, len 3)
      push_u32!(mut shdr, (3_u32 << 24_u32) | 101_u32)
      push_u32!(mut shdr, 0x0010_20F2_u32)
      push_u32!(mut shdr, 1_u32)
      push_u32!(mut shdr, (1_u32 << 24_u32) | 62_u32) # ret

      hdr_sz = 32_u32 + 8_u32
      off0 = hdr_sz
      off1 = off0 + 8_u32 + osgn.size.to_u32
      total = off1 + 8_u32 + shdr.size.to_u32
      mut dxbc = Array[UInt8].with_capacity(total.to_u64)
      push_u32!(mut dxbc, 0x43425844_u32)
      push_u32!(mut dxbc, 0_u32); push_u32!(mut dxbc, 0_u32); push_u32!(mut dxbc, 0_u32); push_u32!(mut dxbc, 0_u32)
      push_u32!(mut dxbc, 1_u32); push_u32!(mut dxbc, total); push_u32!(mut dxbc, 2_u32)
      push_u32!(mut dxbc, off0); push_u32!(mut dxbc, off1)
      push_u32!(mut dxbc, 0x4E47534F_u32); push_u32!(mut dxbc, osgn.size.to_u32)
      for b in osgn
        dxbc.push!(b)
      end
      push_u32!(mut dxbc, 0x52444853_u32); push_u32!(mut dxbc, shdr.size.to_u32)
      for b in shdr
        dxbc.push!(b)
      end

      low = match sc_t2.compile_dxbc_full(dxbc.as_bytes, sc_ops.SPIRV_VERSION_1_5, true)
        when Ok(v)  then v
        when Err(_) then assert(false); return
      end
      assert(low.manifest.outputs.size == 2)
      assert(low.manifest.outputs[0].location == 0_u32)
      assert(low.manifest.outputs[1].location == 0_u32)
      # Scan SPIR-V words for OpDecorate (71, wc=4) with DEC_INDEX (32) and operand 1
      mut found_idx1 = false
      mut wi: Int64 = 5
      n_words = low.spirv_bytes.size / 4
      while wi + 3 < n_words
        w0 = low.spirv_bytes[wi * 4].to_u32 | (low.spirv_bytes[wi * 4 + 1].to_u32 << 8_u32) |
             (low.spirv_bytes[wi * 4 + 2].to_u32 << 16_u32) | (low.spirv_bytes[wi * 4 + 3].to_u32 << 24_u32)
        wc = (w0 >> 16_u32).to_i64
        op = w0 & 0xFFFF_u32
        if wc <= 0 then break end
        if op == 71_u32 && wc == 4
          dec = low.spirv_bytes[(wi + 2) * 4].to_u32 | (low.spirv_bytes[(wi + 2) * 4 + 1].to_u32 << 8_u32) |
                (low.spirv_bytes[(wi + 2) * 4 + 2].to_u32 << 16_u32) | (low.spirv_bytes[(wi + 2) * 4 + 3].to_u32 << 24_u32)
          val = low.spirv_bytes[(wi + 3) * 4].to_u32 | (low.spirv_bytes[(wi + 3) * 4 + 1].to_u32 << 8_u32) |
                (low.spirv_bytes[(wi + 3) * 4 + 2].to_u32 << 16_u32) | (low.spirv_bytes[(wi + 3) * 4 + 3].to_u32 << 24_u32)
          if dec == sc_ops.DEC_INDEX && val == 1_u32
            found_idx1 = true
          end
        end
        wi += wc
      end
      assert(found_idx1)
    end
  end
  0_i32
end
