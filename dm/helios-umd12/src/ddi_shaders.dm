# Helios D3D12 UMD — Concrete WDDM 2.0 Shader (`T0[15..17, 25]`) & PSO (`T0[33..35]`) DDI
# Owns:    pfnCalcPrivateShaderSize, pfnCreateVertexShader/pfnCreatePixelShader (compiling raw
#          SHEX/DXBC/DXIL via helios-shader-compiler -> Logical SPIR-V 1.5 -> VkGpuClient),
#          pfnDestroyShader, pfnCalcPrivatePipelineStateSize, pfnCreatePipelineState,
#          pfnDestroyPipelineState.

module HeliosUmd12DdiShaders

import abi_types as uabi
import caps_formats as caps
import shm_bridge as shmb
import shader_bridge as shb
import ddi_runtime as rt

#[extern_c(no_unwind, system)]
pub trusted def dev_calc_private_shader_size(_hdev: RawPtr, _p_code: RawPtr, _p_sigs: RawPtr, _p_tess: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, Mem.size_of[rt.Umd12Shader]().to_i64)
end

# Verified vs live Win11 d3d10warp.dll+0x1801dc990: hDrvShader is ARG 4 (%r9), NOT arg 3 (hRootSig)!
#[extern_c(no_unwind, system)]
pub trusted def dev_create_shader(
  hdev: RawPtr, p_code: RawPtr, _h_root_sig: RawPtr, h_drv_shader: RawPtr, _p_sigs: RawPtr, _flags: UInt32
)
  return if Ffi.null?(h_drv_shader)
  rt.zero_mem(h_drv_shader, Mem.size_of[rt.Umd12Shader]())
  rt.write_ptr_at(Ffi.ptr_add(h_drv_shader, Mem.offset_of[rt.Umd12Shader, :dev_ptr]().to_i64), hdev)
  return if Ffi.null?(p_code)
  compiled = shb.compile_d3d12_shader_to_spirv(p_code)
  return if !compiled.ok || Ffi.null?(compiled.ptr)
  sess = rt.dev_shm_session(hdev)
  vk_h = shmb.umd12_gpu_create_shader!(sess, compiled.ptr, compiled.byte_len)
  shb.free_compiled_spirv!(compiled.ptr, compiled.byte_len)
  Mem.volatile_write_u64(Ffi.ptr_add(h_drv_shader, Mem.offset_of[rt.Umd12Shader, :vk_shader_h]().to_i64), vk_h)
end

#[extern_c(no_unwind, system)]
pub trusted def dev_destroy_shader(hdev: RawPtr, h_drv_shader: RawPtr)
  return if Ffi.null?(h_drv_shader)
  vk_h = Mem.volatile_read_u64(Ffi.ptr_add(h_drv_shader, Mem.offset_of[rt.Umd12Shader, :vk_shader_h]().to_i64))
  if vk_h != 0_u64
    shmb.umd12_gpu_destroy_shader!(rt.dev_shm_session(hdev), vk_h)
    Mem.volatile_write_u64(Ffi.ptr_add(h_drv_shader, Mem.offset_of[rt.Umd12Shader, :vk_shader_h]().to_i64), 0_u64)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def dev_calc_private_pso_size(_hdev: RawPtr, _p_arg: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, Mem.size_of[rt.Umd12Pso]().to_i64)
end

# Verified vs live Win11 d3d10warp.dll+0x1801db2f0 (D3D12DDIARG_CREATE_PIPELINE_STATE_0001 = 0xA8 on x64).
#[extern_c(no_unwind, system)]
pub trusted def dev_create_pipeline_state(hdev: RawPtr, p_arg: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(hdev) || Ffi.null?(p_arg)
  ps = Mem.size_of[RawPtr]().to_i64
  h_drv_pso = rt.read_ptr_at(p_arg)
  return uabi.E_INVALIDARG if Ffi.null?(h_drv_pso)
  rt.zero_mem(h_drv_pso, Mem.size_of[rt.Umd12Pso]())
  rt.write_ptr_at(Ffi.ptr_add(h_drv_pso, Mem.offset_of[rt.Umd12Pso, :dev_ptr]().to_i64), hdev)

  h_vs = rt.read_ptr_at(Ffi.ptr_add(p_arg, 2 * ps))
  h_ps = rt.read_ptr_at(Ffi.ptr_add(p_arg, 3 * ps))
  vs_h = if !Ffi.null?(h_vs) then Mem.volatile_read_u64(Ffi.ptr_add(h_vs, Mem.offset_of[rt.Umd12Shader, :vk_shader_h]().to_i64)) else 0_u64 end
  ps_h = if !Ffi.null?(h_ps) then Mem.volatile_read_u64(Ffi.ptr_add(h_ps, Mem.offset_of[rt.Umd12Shader, :vk_shader_h]().to_i64)) else 0_u64 end
  rtv_dxgi = Mem.volatile_read_u32(Ffi.ptr_add(p_arg, 13 * ps + 12))
  vk_fmt = caps.dxgi_format_to_vk(if rtv_dxgi == 0_u32 then 28_u32 else rtv_dxgi end).to_i32
  eff_fmt = if vk_fmt == 0_i32 then 37_i32 else vk_fmt end

  pipe_h = if vs_h != 0_u64 && ps_h != 0_u64
    shmb.umd12_gpu_create_gfx_pso!(rt.dev_shm_session(hdev), vs_h, ps_h, eff_fmt)
  else
    0_u64
  end
  Mem.volatile_write_u64(Ffi.ptr_add(h_drv_pso, Mem.offset_of[rt.Umd12Pso, :vk_pipe_h]().to_i64), pipe_h)
  Mem.volatile_write_u64(Ffi.ptr_add(h_drv_pso, Mem.offset_of[rt.Umd12Pso, :vs_h]().to_i64), vs_h)
  Mem.volatile_write_u64(Ffi.ptr_add(h_drv_pso, Mem.offset_of[rt.Umd12Pso, :ps_h]().to_i64), ps_h)
  Mem.volatile_write_u32(Ffi.ptr_add(h_drv_pso, Mem.offset_of[rt.Umd12Pso, :rtv_vk_fmt]().to_i64), eff_fmt.to_u32)
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dev_destroy_pipeline_state(hdev: RawPtr, h_drv_pso: RawPtr)
  return if Ffi.null?(h_drv_pso)
  pipe_h = Mem.volatile_read_u64(Ffi.ptr_add(h_drv_pso, Mem.offset_of[rt.Umd12Pso, :vk_pipe_h]().to_i64))
  if pipe_h != 0_u64
    shmb.umd12_gpu_destroy_pso!(rt.dev_shm_session(hdev), pipe_h)
    Mem.volatile_write_u64(Ffi.ptr_add(h_drv_pso, Mem.offset_of[rt.Umd12Pso, :vk_pipe_h]().to_i64), 0_u64)
  end
end
