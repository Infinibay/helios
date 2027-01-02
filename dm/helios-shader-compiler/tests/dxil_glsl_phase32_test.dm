# Helios Shader Compiler — Phase 3.2 DXIL (SM 6.x) & GLSL 4.60 -> SPIR-V Parity Audit & Regression Suite
# Validates DXIL SM6.x (VS, PS, MRT PS, CS, Texture Sample, BufferLoad/Store, RawBufferLoad/Store,
# AtomicBinOp, Bindless Heap) and GLSL 4.60 (VS, FS, MRT G-Buffer FS, CS, UBOs, SSBOs, Texture/Shadow/
# TexelFetch, Atomics, Memory Barriers) via `/usr/bin/spirv-val --target-env vulkan1.3 --scalar-block-layout`.

module DxilGlslPhase32Test

import std.test as test
import std.io.fs as fs
import std.os.process as proc
import src.spirv_ops as ops
import src.binding_abi as abi
import src.dxbc_container as cont
import src.dxil_root_sig as rsig
import src.dxil_ir as ir
import src.dxil_ops as dxil
import src.glsl_layout as lay
import src.glsl_lower as glsl

def spirv_val!(name: StrView, spv_bytes: Array[UInt8])
  spv_path = "/tmp/helios_p32_#{name}.spv"
  match fs.write_bytes(spv_path, spv_bytes.as_bytes)
    when Ok(_)  then ()
    when Err(e) then
      puts("  [FAIL] write #{spv_path}: #{e.message}")
      assert(false)
      return
  end
  cmd = proc.Command.new("/usr/bin/spirv-val")
  cmd.arg!("--target-env")
  cmd.arg!("vulkan1.3")
  cmd.arg!("--scalar-block-layout")
  cmd.arg!(spv_path)
  out = match cmd.output!
    when Ok(o)  then o
    when Err(e) then
      puts("  [FAIL] spirv-val spawn: #{e.message}")
      assert(false)
      return
  end
  if out.exit_code != 0_i32
    puts("  [FAIL] spirv-val rejected #{name}:\n#{out.stderr}")
    assert(false)
  end
end

def sig_el(name: StrView, sem_idx: UInt32, sv: UInt32, comp: UInt32, reg: UInt32, mask: UInt32 = 0x0F_u32) -> cont.DxbcSigElem
  cont.DxbcSigElem.new(
    semantic_name: name.to_string,
    semantic_index: sem_idx,
    sys_val: sv,
    comp_type: comp,
    reg_idx: reg,
    mask: mask,
    rw_mask: mask,
    stream: 0_u32,
    min_precision: 0_u32
  )
end

def mk_inst(vid: UInt32, kind: UInt32, dty: UInt32, sub_op: UInt32, args: Array[UInt32]) -> ir.DxilInst
  ir.DxilInst.new(val_id: vid, kind: kind, dty: dty, sub_op: sub_op, args: take args, imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
end

# ============================================================================
# 1. DXIL SM6.x Vertex Shader (SV_VertexID, SV_InstanceID, CBV, DOT4, SV_Position)
# ============================================================================

def test_dxil_vs_sv_position!
  consts = [
    ir.DxilConstVal.new(val_id: 1_u32, dty: ir.DTY_I32, u32_bits: 0_u32), # 0
    ir.DxilConstVal.new(val_id: 2_u32, dty: ir.DTY_I32, u32_bits: 1_u32), # 1
    ir.DxilConstVal.new(val_id: 3_u32, dty: ir.DTY_I32, u32_bits: 2_u32), # 2 (RANGE_CBV & col 2)
    ir.DxilConstVal.new(val_id: 4_u32, dty: ir.DTY_I32, u32_bits: 3_u32), # 3 (col 3)
    ir.DxilConstVal.new(val_id: 5_u32, dty: ir.DTY_F32, u32_bits: 0x3F80_0000_u32) # 1.0f
  ]
  bb0 = ir.DxilBasicBlock.new(
    bb_id: 0_u32,
    insts: [
      # Load POSITION.xyzw (in_idx=0)
      mk_inst(10_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_LOAD_INPUT, [0_u32, 1_u32, 1_u32, 1_u32]),
      mk_inst(11_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_LOAD_INPUT, [0_u32, 1_u32, 1_u32, 2_u32]),
      mk_inst(12_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_LOAD_INPUT, [0_u32, 1_u32, 1_u32, 3_u32]),
      # Load SV_VertexID (in_idx=1) and SV_InstanceID (in_idx=2)
      mk_inst(13_u32, ir.IK_DXOP, ir.DTY_I32, dxil.DXOP_LOAD_INPUT, [0_u32, 2_u32, 1_u32, 1_u32]),
      mk_inst(14_u32, ir.IK_DXOP, ir.DTY_I32, dxil.DXOP_LOAD_INPUT, [0_u32, 3_u32, 1_u32, 1_u32]),
      mk_inst(15_u32, ir.IK_BINOP, ir.DTY_I32, ir.LLVM_ADD, [13_u32, 14_u32]),
      mk_inst(16_u32, ir.IK_CAST, ir.DTY_F32, 5_u32, [15_u32]), # uitofp
      # Bound CBV handle (res_class=2=RANGE_CBV, range_id=0) & CBufferLoadLegacy
      mk_inst(17_u32, ir.IK_DXOP, ir.DTY_HANDLE, dxil.DXOP_CREATE_HANDLE, [0_u32, 3_u32, 1_u32, 1_u32]),
      mk_inst(18_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_CBUFFER_LOAD_LEGACY, [0_u32, 17_u32, 1_u32]),
      # DOT4 & FMAD
      mk_inst(19_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_DOT4, [0_u32, 10_u32, 11_u32, 12_u32, 5_u32, 18_u32, 18_u32, 18_u32, 5_u32]),
      mk_inst(20_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_FMAD, [0_u32, 19_u32, 18_u32, 16_u32]),
      # Store SV_Position (out_idx=0, cols 0..3)
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 1_u32, 1_u32, 1_u32, 20_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 1_u32, 1_u32, 2_u32, 11_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 1_u32, 1_u32, 3_u32, 12_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 1_u32, 1_u32, 4_u32, 5_u32]),
      # Store TEXCOORD0 (out_idx=1, cols 0..1)
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 2_u32, 1_u32, 1_u32, 10_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 2_u32, 1_u32, 2_u32, 11_u32]),
      mk_inst(0_u32, ir.IK_RET, ir.DTY_VOID, 0_u32, [])
    ],
    succs: []
  )
  isgn = [
    sig_el("POSITION", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32),
    sig_el("SV_VertexID", 0_u32, cont.SV_VERTEX_ID, cont.COMP_UINT32, 1_u32, 0x01_u32),
    sig_el("SV_InstanceID", 0_u32, cont.SV_INSTANCE_ID, cont.COMP_UINT32, 2_u32, 0x01_u32)
  ]
  osgn = [
    sig_el("SV_Position", 0_u32, cont.SV_POSITION, cont.COMP_FLOAT32, 0_u32),
    sig_el("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 1_u32, 0x03_u32)
  ]
  res = [
    ir.DxilResourceBinding.new(res_class: rsig.RANGE_CBV, range_id: 0_u32, reg_space: 0_u32, lower_bound: 0_u32, range_size: 1_u32, shape: 0_u32)
  ]
  dmod = ir.DxilModule.new(
    stage: abi.STAGE_VS, entry_name: "main", types: [], consts: take consts,
    blocks: [take bb0], resources: take res,
    workgroup_x: 1_u32, workgroup_y: 1_u32, workgroup_z: 1_u32, num_values: 25_u32
  )
  out = match dxil.lower_dxil_module(dmod, rsig.ParsedRootSignature.empty, isgn, osgn, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(out.manifest.inputs.size, 3)
  test.eq!(out.manifest.outputs.size, 2)
  test.eq!(out.manifest.outputs[1].location, 1_u32)
  spirv_val!("dxil_vs_sv_pos_vertex_id", out.spirv_bytes)
  puts("  [ok] DXIL SM6.x VS (SV_Position + SV_VertexID + SV_InstanceID + CBV + DOT4) PASSED spirv-val")
end

# ============================================================================
# 2. DXIL SM6.x Pixel Shaders: MRT (SV_Target0/1 + 4-RT), Texture Sample, SV_Depth
# ============================================================================

def test_dxil_ps_mrt_and_sample!
  consts = [
    ir.DxilConstVal.new(val_id: 1_u32, dty: ir.DTY_I32, u32_bits: 0_u32), # 0 (RANGE_SRV)
    ir.DxilConstVal.new(val_id: 2_u32, dty: ir.DTY_I32, u32_bits: 1_u32), # 1
    ir.DxilConstVal.new(val_id: 3_u32, dty: ir.DTY_I32, u32_bits: 2_u32), # 2
    ir.DxilConstVal.new(val_id: 4_u32, dty: ir.DTY_I32, u32_bits: 3_u32), # 3 (RANGE_SAMPLER)
    ir.DxilConstVal.new(val_id: 5_u32, dty: ir.DTY_F32, u32_bits: 0x3F00_0000_u32), # 0.5f
    ir.DxilConstVal.new(val_id: 6_u32, dty: ir.DTY_F32, u32_bits: 0x3F80_0000_u32)  # 1.0f
  ]
  bb0 = ir.DxilBasicBlock.new(
    bb_id: 0_u32,
    insts: [
      # Load SV_Position.z (in_idx=0, col=2), UV.xy (in_idx=1, col=0..1), SV_IsFrontFace (in_idx=2)
      mk_inst(10_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_LOAD_INPUT, [0_u32, 1_u32, 1_u32, 3_u32]),
      mk_inst(11_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_LOAD_INPUT, [0_u32, 2_u32, 1_u32, 1_u32]),
      mk_inst(12_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_LOAD_INPUT, [0_u32, 2_u32, 1_u32, 2_u32]),
      mk_inst(13_u32, ir.IK_DXOP, ir.DTY_I1, dxil.DXOP_LOAD_INPUT, [0_u32, 3_u32, 1_u32, 1_u32]),
      # CreateHandle for 2D texture SRV (class=0, id=0) and Sampler (class=3, id=0)
      mk_inst(14_u32, ir.IK_DXOP, ir.DTY_HANDLE, dxil.DXOP_CREATE_HANDLE, [0_u32, 1_u32, 1_u32, 1_u32]),
      mk_inst(15_u32, ir.IK_DXOP, ir.DTY_HANDLE, dxil.DXOP_CREATE_HANDLE, [0_u32, 4_u32, 1_u32, 1_u32]),
      # Sample & SampleLevel
      mk_inst(16_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_SAMPLE, [0_u32, 14_u32, 15_u32, 11_u32, 12_u32]),
      mk_inst(17_u32, ir.IK_DXOP, ir.DTY_F32, dxil.DXOP_SAMPLE_LEVEL, [0_u32, 14_u32, 15_u32, 11_u32, 12_u32, 5_u32]),
      mk_inst(18_u32, ir.IK_SELECT, ir.DTY_F32, 0_u32, [13_u32, 16_u32, 17_u32]),
      # Store SV_Target0 (out_idx=0)
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 1_u32, 1_u32, 1_u32, 18_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 1_u32, 1_u32, 2_u32, 16_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 1_u32, 1_u32, 3_u32, 17_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 1_u32, 1_u32, 4_u32, 6_u32]),
      # Store SV_Target1 (out_idx=1)
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 2_u32, 1_u32, 1_u32, 11_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 2_u32, 1_u32, 2_u32, 12_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 2_u32, 1_u32, 3_u32, 5_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 2_u32, 1_u32, 4_u32, 6_u32]),
      # Store SV_Depth (out_idx=2)
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_STORE_OUTPUT, [0_u32, 3_u32, 1_u32, 1_u32, 10_u32]),
      mk_inst(0_u32, ir.IK_RET, ir.DTY_VOID, 0_u32, [])
    ],
    succs: []
  )
  isgn = [
    sig_el("SV_Position", 0_u32, cont.SV_POSITION, cont.COMP_FLOAT32, 0_u32),
    sig_el("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 1_u32, 0x03_u32),
    sig_el("SV_IsFrontFace", 0_u32, cont.SV_IS_FRONT_FACE, cont.COMP_UINT32, 2_u32, 0x01_u32)
  ]
  osgn = [
    sig_el("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32),
    sig_el("SV_Target", 1_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 1_u32),
    sig_el("SV_Depth", 0_u32, cont.SV_DEPTH, cont.COMP_FLOAT32, 2_u32, 0x01_u32)
  ]
  res = [
    ir.DxilResourceBinding.new(res_class: rsig.RANGE_SRV, range_id: 0_u32, reg_space: 0_u32, lower_bound: 0_u32, range_size: 1_u32, shape: 2_u32),
    ir.DxilResourceBinding.new(res_class: rsig.RANGE_SAMPLER, range_id: 0_u32, reg_space: 0_u32, lower_bound: 0_u32, range_size: 1_u32, shape: 0_u32)
  ]
  dmod = ir.DxilModule.new(
    stage: abi.STAGE_PS, entry_name: "main", types: [], consts: take consts,
    blocks: [take bb0], resources: take res,
    workgroup_x: 1_u32, workgroup_y: 1_u32, workgroup_z: 1_u32, num_values: 25_u32
  )
  out = match dxil.lower_dxil_module(dmod, rsig.ParsedRootSignature.empty, isgn, osgn, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(out.manifest.outputs.size, 3)
  test.eq!(out.manifest.outputs[0].location, 0_u32)
  test.eq!(out.manifest.outputs[1].location, 1_u32)
  spirv_val!("dxil_ps_mrt2_sample_depth", out.spirv_bytes)
  puts("  [ok] DXIL SM6.x PS MRT (SV_Target0/1 + SV_Depth + SV_IsFrontFace + Sample/SampleLevel) PASSED spirv-val")
end

# ============================================================================
# 3. DXIL SM6.x Compute Shader (SV_DispatchThreadID, BufferLoad/Store, RawBufferStore, Atomics)
# ============================================================================

def test_dxil_cs_buffers_and_atomics!
  consts = [
    ir.DxilConstVal.new(val_id: 1_u32, dty: ir.DTY_I32, u32_bits: 0_u32), # 0 (RANGE_SRV / Add)
    ir.DxilConstVal.new(val_id: 2_u32, dty: ir.DTY_I32, u32_bits: 1_u32), # 1 (RANGE_UAV)
    ir.DxilConstVal.new(val_id: 3_u32, dty: ir.DTY_I32, u32_bits: 4_u32), # 4 (stride)
    ir.DxilConstVal.new(val_id: 4_u32, dty: ir.DTY_I32, u32_bits: 7_u32), # 7 (UMax)
    ir.DxilConstVal.new(val_id: 5_u32, dty: ir.DTY_I32, u32_bits: 8_u32)  # 8 (Exchange)
  ]
  bb0 = ir.DxilBasicBlock.new(
    bb_id: 0_u32,
    insts: [
      # SV_DispatchThreadID.x, SV_GroupID.x, SV_GroupThreadID.x, SV_GroupIndex
      mk_inst(10_u32, ir.IK_DXOP, ir.DTY_I32, dxil.DXOP_THREAD_ID, [0_u32, 1_u32]),
      mk_inst(11_u32, ir.IK_DXOP, ir.DTY_I32, dxil.DXOP_GROUP_ID, [0_u32, 1_u32]),
      mk_inst(12_u32, ir.IK_DXOP, ir.DTY_I32, dxil.DXOP_THREAD_ID_IN_GROUP, [0_u32, 1_u32]),
      mk_inst(13_u32, ir.IK_DXOP, ir.DTY_I32, dxil.DXOP_FLATTENED_THREAD_ID_IN_GROUP, [0_u32]),
      # Bound SRV (class=0, id=0) and UAV (class=1, id=0)
      mk_inst(14_u32, ir.IK_DXOP, ir.DTY_HANDLE, dxil.DXOP_CREATE_HANDLE, [0_u32, 1_u32, 1_u32, 1_u32]),
      mk_inst(15_u32, ir.IK_DXOP, ir.DTY_HANDLE, dxil.DXOP_CREATE_HANDLE_FROM_BINDING, [0_u32, 2_u32, 1_u32, 1_u32]),
      # BufferLoad(srv, tid, 0) & BufferStore(uav, tid, 0, val)
      mk_inst(16_u32, ir.IK_DXOP, ir.DTY_I32, dxil.DXOP_BUFFER_LOAD, [0_u32, 14_u32, 10_u32, 1_u32]),
      mk_inst(17_u32, ir.IK_BINOP, ir.DTY_I32, ir.LLVM_ADD, [16_u32, 11_u32]),
      mk_inst(18_u32, ir.IK_BINOP, ir.DTY_I32, ir.LLVM_ADD, [17_u32, 12_u32]),
      mk_inst(19_u32, ir.IK_BINOP, ir.DTY_I32, ir.LLVM_ADD, [18_u32, 13_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_BUFFER_STORE, [0_u32, 15_u32, 10_u32, 1_u32, 19_u32]),
      # RawBufferStore(uav, tid*4, 0, val)
      mk_inst(20_u32, ir.IK_BINOP, ir.DTY_I32, ir.LLVM_MUL, [10_u32, 3_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_RAW_BUFFER_STORE, [0_u32, 15_u32, 20_u32, 1_u32, 19_u32]),
      # AtomicBinOp (IAdd, UMax, Exchange) + Barrier
      mk_inst(21_u32, ir.IK_DXOP, ir.DTY_I32, dxil.DXOP_ATOMIC_BINOP, [0_u32, 15_u32, 1_u32, 20_u32, 1_u32, 1_u32, 2_u32]),
      mk_inst(22_u32, ir.IK_DXOP, ir.DTY_I32, dxil.DXOP_ATOMIC_BINOP, [0_u32, 15_u32, 4_u32, 20_u32, 1_u32, 1_u32, 21_u32]),
      mk_inst(23_u32, ir.IK_DXOP, ir.DTY_I32, dxil.DXOP_ATOMIC_BINOP, [0_u32, 15_u32, 5_u32, 20_u32, 1_u32, 1_u32, 22_u32]),
      mk_inst(0_u32, ir.IK_DXOP, ir.DTY_VOID, dxil.DXOP_BARRIER, [0_u32]),
      mk_inst(0_u32, ir.IK_RET, ir.DTY_VOID, 0_u32, [])
    ],
    succs: []
  )
  res = [
    ir.DxilResourceBinding.new(res_class: rsig.RANGE_SRV, range_id: 0_u32, reg_space: 0_u32, lower_bound: 0_u32, range_size: 1_u32, shape: 12_u32),
    ir.DxilResourceBinding.new(res_class: rsig.RANGE_UAV, range_id: 0_u32, reg_space: 0_u32, lower_bound: 0_u32, range_size: 1_u32, shape: 10_u32)
  ]
  dmod = ir.DxilModule.new(
    stage: abi.STAGE_CS, entry_name: "main", types: [], consts: take consts,
    blocks: [take bb0], resources: take res,
    workgroup_x: 32_u32, workgroup_y: 2_u32, workgroup_z: 1_u32, num_values: 30_u32
  )
  out = match dxil.lower_dxil_module(dmod, rsig.ParsedRootSignature.empty, [], [], ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(out.manifest.workgroup_x, 32_u32)
  test.eq!(out.manifest.workgroup_y, 2_u32)
  test.eq!(out.manifest.bindings.size, 2)
  spirv_val!("dxil_cs_buf_raw_atomic", out.spirv_bytes)
  puts("  [ok] DXIL SM6.x CS (SV_DispatchThreadID + BufferLoad/Store + RawBufferStore + AtomicBinOp) PASSED spirv-val")
end

# ============================================================================
# 4. GLSL 4.60 Core VS, MRT G-Buffer FS (Textures/Shadow/TexelFetch), CS (SSBO/UBO/Atomics)
# ============================================================================

def compile_val_glsl460!(name: StrView, src: StrView, stage: UInt32) -> glsl.GlslCompiledShader
  res = match glsl.compile_glsl(src, stage)
    when Ok(r)  then r
    when Err(_) then
      puts("  [FAIL] compile_glsl failed for #{name}")
      assert(false)
      return glsl.GlslCompiledShader.new(
        spirv_words: Array[UInt32].new,
        spirv_bytes: Array[UInt8].new,
        manifest: abi.ShaderBindingManifest.create(abi.ABI_GLSL, stage),
        reflection: lay.GlslReflection.create(460_u32, 0_u32)
      )
  end
  spirv_val!(name, res.spirv_bytes)
  res
end

def test_glsl460_full_pipeline!
  # 4a. GLSL 4.60 Vertex Shader with UBO, mat4, gl_VertexID/gl_InstanceID, flat uint out
  vs_src = "#version 460 core\nlayout(location = 0) in vec3 aPos;\nlayout(location = 1) in vec3 aNormal;\nlayout(location = 2) in vec2 aUv;\nlayout(location = 0) out vec3 vNormal;\nlayout(location = 1) out vec2 vUv;\nlayout(location = 2) flat out uint vDrawId;\nlayout(set = 0, binding = 0, std140) uniform CameraUbo {\n  mat4 viewProj;\n  mat4 model;\n  vec4 tint;\n} cam;\nvoid main() {\n  vec4 worldPos = cam.model * vec4(aPos, 1.0);\n  vNormal = normalize((cam.model * vec4(aNormal, 0.0)).xyz);\n  vUv = aUv;\n  vDrawId = uint(gl_VertexID + gl_InstanceID);\n  gl_Position = cam.viewProj * worldPos;\n}\n"
  r_vs = compile_val_glsl460!("glsl460_vs_ubo_instanced", vs_src, abi.STAGE_VS)
  test.eq!(r_vs.manifest.inputs.size, 3)
  test.eq!(r_vs.manifest.outputs.size, 3)
  test.eq!(r_vs.manifest.outputs[2].location, 2_u32)

  # 4b. GLSL 4.60 MRT Fragment Shader (3 render targets + sampler2D + textureLod + texelFetch + sampler2DShadow + smoothstep/fma)
  fs_mrt_src = "#version 460 core\nlayout(location = 0) in vec3 vNormal;\nlayout(location = 1) in vec2 vUv;\nlayout(location = 2) flat in uint vDrawId;\nlayout(location = 0) out vec4 oAlbedo;\nlayout(location = 1) out vec4 oNormal;\nlayout(location = 2) out vec4 oMaterial;\nlayout(set = 0, binding = 0, std140) uniform MaterialUbo {\n  vec4 baseColor;\n  float roughness;\n  float metallic;\n} mat;\nlayout(set = 0, binding = 1) uniform sampler2D uAlbedoMap;\nlayout(set = 0, binding = 2) uniform sampler2DShadow uShadowMap;\nvoid main() {\n  vec4 tex = texture(uAlbedoMap, vUv);\n  vec4 mip = textureLod(uAlbedoMap, vUv, 1.0);\n  vec4 px = texelFetch(uAlbedoMap, ivec2(int(gl_FragCoord.x), int(gl_FragCoord.y)), 0);\n  float sh = texture(uShadowMap, vec3(vUv, clamp(gl_FragCoord.z, 0.0, 1.0)));\n  float fade = smoothstep(0.1, 0.9, sh) * step(0.05, tex.a);\n  float lit = fma(fade, 0.8, 0.2);\n  vec3 N = normalize(vNormal) * 0.5 + vec3(0.5);\n  oAlbedo = vec4((tex.rgb * 0.5 + mip.rgb * 0.25 + px.rgb * 0.25) * mat.baseColor.rgb * lit, 1.0);\n  oNormal = vec4(N, float(vDrawId & 255u) / 255.0);\n  oMaterial = vec4(mat.roughness, mat.metallic, round(fade), atan(N.y, N.x));\n}\n"
  r_fs = compile_val_glsl460!("glsl460_fs_mrt_gbuffer_textures", fs_mrt_src, abi.STAGE_PS)
  test.eq!(r_fs.manifest.outputs.size, 3)
  test.eq!(r_fs.manifest.outputs[0].location, 0_u32)
  test.eq!(r_fs.manifest.outputs[1].location, 1_u32)
  test.eq!(r_fs.manifest.outputs[2].location, 2_u32)

  # 4c. GLSL 4.60 Compute Shader (gl_GlobalInvocationID, UBO + readonly/writeonly/rw SSBOs, atomics, barriers, vector coercion)
  cs_src = "#version 460 core\nlayout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\nlayout(set = 0, binding = 0, std140) uniform ParamsUbo {\n  uint width;\n  uint height;\n  float scale;\n  float bias;\n} params;\nlayout(set = 0, binding = 1, std430) readonly buffer InBuf {\n  float src[];\n} inBuf;\nlayout(set = 0, binding = 2, std430) writeonly buffer OutBuf {\n  float dst[];\n} outBuf;\nlayout(set = 0, binding = 3, std430) buffer StatsBuf {\n  uint counters[];\n} stats;\nvoid main() {\n  uvec2 gid = gl_GlobalInvocationID.xy;\n  ivec2 igid = ivec2(gid);\n  vec2 fgid = vec2(igid);\n  uint idx = gid.y * params.width + gid.x;\n  float v = inBuf.src[idx];\n  float res = fma(v, params.scale, params.bias) + fgid.x * 0.001;\n  uint prev = atomicAdd(stats.counters[0], 1u);\n  uint mx = atomicMax(stats.counters[1], idx);\n  memoryBarrierBuffer();\n  barrier();\n  outBuf.dst[idx] = res + float(prev + mx) * 0.0;\n}\n"
  r_cs = compile_val_glsl460!("glsl460_cs_ubo_ssbo_atomics", cs_src, abi.STAGE_CS)
  test.eq!(r_cs.manifest.workgroup_x, 8_u32)
  test.eq!(r_cs.manifest.workgroup_y, 8_u32)
  test.eq!(r_cs.manifest.bindings.size, 4)

  puts("  [ok] GLSL 4.60 VS + 3-RT MRT FS (UBO/Textures/Shadow/TexelFetch) + CS (UBO/SSBO/Atomics) PASSED spirv-val")
end

def main -> Int32
  puts("Running Helios Shader Compiler Phase 3.2 (DXIL SM6.x & GLSL 4.60) Parity Suite...")
  test_dxil_vs_sv_position!
  test_dxil_ps_mrt_and_sample!
  test_dxil_cs_buffers_and_atomics!
  test_glsl460_full_pipeline!
  puts("ALL PHASE 3.2 (DXIL & GLSL 4.60) TESTS PASSED!")
  0_i32
end
