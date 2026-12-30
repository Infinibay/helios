# Helios UMD11 — Shader Compiler Integration Bridge (helios-shader-compiler + 32B BLAKE3 CAS)
# Owns:    DXBC -> Logical SPIR-V 1.5/1.6 compilation via helios_shader_compiler,
#          OP_VK_CREATE_SHADER_MODULE_BY_HASH (0x0181) wire encoding, and binding ABI alignment
# Flow:    UMD11 shader creation -> shader_bridge -> helios_shader_compiler -> hcmd_bridge

module HeliosUmd11ShaderBridge

import helios_shader_compiler.main as sc_main
import helios_shader_compiler.shader_cache as sc_cache
import helios_shader_compiler.binding_abi as sc_abi
import helios_shader_compiler.spirv_ops as sc_ops
import helios_shader_compiler.dxbc_lower_t0 as sc_t0
import hcmd_bridge as u_hcmd

pub struct Umd11CompiledShader
  guest_handle: UInt64
  stage: UInt32
  descriptor_set: UInt32
  spirv_bytes: Array[UInt8]
  blake3_cas_hash: FixedArray[UInt8, 32]
  by_hash_wire_req: u_hcmd.ShaderByHashWireReq
  from_cache: Bool
end

# Verifies UMD11's descriptor set mapping agrees 100% with helios-shader-compiler's binding_abi!
pub verified total def verify_shader_abi_parity?(stage: UInt32) -> res: Bool
  requires stage <= 5_u32
  ensures  res == true

  u_hcmd.umd11_stage_descriptor_set(stage) == sc_abi.dxbc_descriptor_set(stage) &&
  u_hcmd.umd11_stage_descriptor_set(stage) < 4_u32
end

# Compiles DXBC bytecode via helios-shader-compiler (Tier-1 LRU + 32B BLAKE3 CAS) and encodes
# the exact 40-byte OP_VK_CREATE_SHADER_MODULE_BY_HASH (0x0181) packet for helios-host.
pub def compile_dxbc_for_umd11!(
  mut lru: sc_cache.MemoryShaderCache,
  guest_handle: UInt64,
  stage: UInt32,
  dxbc_bytes: Bytes
) -> Result[Umd11CompiledShader, sc_t0.LowerError]
  compiled = try sc_main.compile_dxbc_cached!(mut lru, dxbc_bytes, sc_ops.SPIRV_VERSION_1_5, 0_u64, 0_u64)
  cas_hash = compiled.spirv_cas_hash
  was_cached = compiled.from_cache
  spv = compiled.spirv_bytes
  wire_req = u_hcmd.encode_shader_by_hash_req(guest_handle, cas_hash)
  safe_stage = if stage <= 5_u32 then stage else u_hcmd.STAGE_PS end
  set_idx = u_hcmd.umd11_stage_descriptor_set(safe_stage)
  Ok(Umd11CompiledShader.new(
    guest_handle: guest_handle,
    stage: safe_stage,
    descriptor_set: set_idx,
    spirv_bytes: take spv,
    blake3_cas_hash: cas_hash,
    by_hash_wire_req: wire_req,
    from_cache: was_cached
  ))
end
