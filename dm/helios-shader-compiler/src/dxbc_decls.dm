# Helios Shader Compiler — DXBC Declaration Collector & Signature Reconciler
# Owns:    Normalizes all dcl_* instructions and reconciles ISGN/OSGN into typed I/O & resource tables
# Flow:    dxbc_container + dxbc_decode -> dxbc_decls.collect_decls -> DxbcDecls -> dxbc_lower_t*
# Safety:  100% pure Demantoid

module HeliosShaderDxbcDecls

import dxbc_container as cont
import dxbc_decode as dec

# Resource Dimension Constants (D3D10_SB_RESOURCE_DIMENSION)
pub const RES_DIM_UNKNOWN: UInt32 = 0_u32
pub const RES_DIM_BUFFER: UInt32 = 1_u32
pub const RES_DIM_TEXTURE1D: UInt32 = 2_u32
pub const RES_DIM_TEXTURE2D: UInt32 = 3_u32
pub const RES_DIM_TEXTURE2DMS: UInt32 = 4_u32
pub const RES_DIM_TEXTURE3D: UInt32 = 5_u32
pub const RES_DIM_TEXTURECUBE: UInt32 = 6_u32
pub const RES_DIM_TEXTURE1DARRAY: UInt32 = 7_u32
pub const RES_DIM_TEXTURE2DARRAY: UInt32 = 8_u32
pub const RES_DIM_TEXTURE2DMSARRAY: UInt32 = 9_u32
pub const RES_DIM_TEXTURECUBEARRAY: UInt32 = 10_u32
pub const RES_DIM_RAW_BUFFER: UInt32 = 11_u32
pub const RES_DIM_STRUCTURED_BUFFER: UInt32 = 12_u32

# Resource Return Types (D3D10_SB_RESOURCE_RETURN_TYPE)
pub const RET_UNORM: UInt32 = 1_u32
pub const RET_SNORM: UInt32 = 2_u32
pub const RET_SINT: UInt32 = 3_u32
pub const RET_UINT: UInt32 = 4_u32
pub const RET_FLOAT: UInt32 = 5_u32

# Interpolation Modes (D3D10_SB_INTERPOLATION_MODE)
pub const INTERP_UNDEFINED: UInt32 = 0_u32
pub const INTERP_CONSTANT: UInt32 = 1_u32
pub const INTERP_LINEAR: UInt32 = 2_u32
pub const INTERP_LINEAR_CENTROID: UInt32 = 3_u32
pub const INTERP_LINEAR_NOPERSPECTIVE: UInt32 = 4_u32
pub const INTERP_LINEAR_NOPERSPECTIVE_CENTROID: UInt32 = 5_u32
pub const INTERP_LINEAR_SAMPLE: UInt32 = 6_u32
pub const INTERP_LINEAR_NOPERSPECTIVE_SAMPLE: UInt32 = 7_u32

pub struct CBufferDecl
  slot: UInt32
  vec4_count: UInt32
  dynamic_indexed: Bool
  space: UInt32
end

pub struct SamplerDecl
  slot: UInt32
  is_comparison: Bool
  space: UInt32
end

pub struct ResourceDecl
  slot: UInt32
  dim: UInt32
  ret_type: UInt32
  sample_count: UInt32
  stride: UInt32
  space: UInt32
end

pub struct UavDecl
  slot: UInt32
  dim: UInt32
  ret_type: UInt32
  stride: UInt32
  globally_coherent: Bool
  has_counter: Bool
  space: UInt32
end

pub struct TgsmDecl
  slot: UInt32
  stride: UInt32
  count: UInt32
  is_structured: Bool
end

pub struct IndexableTempDecl
  reg_idx: UInt32
  elem_count: UInt32
  comp_count: UInt32
end

pub struct IoDecl
  reg_idx: UInt32
  mask: UInt32
  first_comp: UInt32
  comp_count: UInt32
  sys_val: UInt32
  comp_type: UInt32
  interp_mode: UInt32
  oper_type: UInt32   # OPER_INPUT / OPER_OUTPUT / OPER_OUTPUT_DEPTH / OPER_INPUT_THREAD_ID / etc.
  semantic_name: String
  semantic_index: UInt32
end

pub struct DxbcDecls
  temp_count: UInt32
  global_flags: UInt32
  indexable_temps: Array[IndexableTempDecl]
  cbuffers: Array[CBufferDecl]
  samplers: Array[SamplerDecl]
  resources: Array[ResourceDecl]
  uavs: Array[UavDecl]
  tgsms: Array[TgsmDecl]
  inputs: Array[IoDecl]
  outputs: Array[IoDecl]
  thread_group_x: UInt32
  thread_group_y: UInt32
  thread_group_z: UInt32
  gs_input_prim: UInt32
  gs_output_topo: UInt32
  gs_max_verts: UInt32
  gs_instance_count: UInt32
  hs_in_cp: UInt32
  hs_out_cp: UInt32
  tess_domain: UInt32
  tess_part: UInt32
  tess_out_prim: UInt32
  uses_depth_out: Bool
  uses_depth_ge: Bool
  uses_depth_le: Bool
  uses_coverage_out: Bool
end

def find_sig_for_reg(sigs: Array[cont.DxbcSigElem], reg: UInt32, mask: UInt32) -> Option[cont.DxbcSigElem]
  i: Int64 = 0
  while i < sigs.size
    s = sigs[i]
    if s.reg_idx == reg && ((s.mask & mask) != 0_u32 || mask == 0_u32)
      return Some(s)
    end
    i += 1
  end
  None
end

def infer_sys_val_from_name(name: StrView, declared_sv: UInt32) -> UInt32
  return declared_sv if declared_sv != cont.SV_UNDEFINED
  if name == "SV_Position" || name == "SV_POSITION"
    cont.SV_POSITION
  elsif name == "SV_VertexID" || name == "SV_VERTEXID"
    cont.SV_VERTEX_ID
  elsif name == "SV_InstanceID" || name == "SV_INSTANCEID"
    cont.SV_INSTANCE_ID
  elsif name == "SV_IsFrontFace" || name == "SV_ISFRONTFACE"
    cont.SV_IS_FRONT_FACE
  elsif name == "SV_Target" || name == "SV_TARGET"
    cont.SV_TARGET
  elsif name == "SV_Depth" || name == "SV_DEPTH"
    cont.SV_DEPTH
  elsif name == "SV_ClipDistance" || name == "SV_CLIPDISTANCE"
    cont.SV_CLIP_DISTANCE
  elsif name == "SV_CullDistance" || name == "SV_CULLDISTANCE"
    cont.SV_CULL_DISTANCE
  elsif name == "SV_PrimitiveID" || name == "SV_PRIMITIVEID"
    cont.SV_PRIMITIVE_ID
  elsif name == "SV_SampleIndex" || name == "SV_SAMPLEINDEX"
    cont.SV_SAMPLE_INDEX
  elsif name == "SV_RenderTargetArrayIndex" || name == "SV_RENDERTARGETARRAYINDEX"
    cont.SV_RENDER_TARGET_ARRAY_INDEX
  elsif name == "SV_ViewportArrayIndex" || name == "SV_VIEWPORTARRAYINDEX"
    cont.SV_VIEWPORT_ARRAY_INDEX
  else
    cont.SV_UNDEFINED
  end
end

pub def collect_decls(container: cont.DxbcContainer, prog: dec.DxbcProgram) -> DxbcDecls
  temp_count: UInt32 = 0_u32
  global_flags: UInt32 = 0_u32
  indexable_temps = Array[IndexableTempDecl].new
  cbuffers = Array[CBufferDecl].new
  samplers = Array[SamplerDecl].new
  resources = Array[ResourceDecl].new
  uavs = Array[UavDecl].new
  tgsms = Array[TgsmDecl].new
  inputs = Array[IoDecl].new
  outputs = Array[IoDecl].new
  tg_x: UInt32 = 1_u32
  tg_y: UInt32 = 1_u32
  tg_z: UInt32 = 1_u32
  gs_in: UInt32 = 0_u32
  gs_out: UInt32 = 0_u32
  gs_max_v: UInt32 = 0_u32
  gs_inst: UInt32 = 1_u32
  hs_in_cp: UInt32 = 0_u32
  hs_out_cp: UInt32 = 0_u32
  t_dom: UInt32 = 0_u32
  t_part: UInt32 = 0_u32
  t_out: UInt32 = 0_u32
  uses_depth_out = false
  uses_depth_ge = false
  uses_depth_le = false
  uses_coverage_out = false

  is_sm51 = prog.major > 5_u32 || (prog.major == 5_u32 && prog.minor >= 1_u32)

  i: Int64 = 0
  while i < prog.insts.size
    inst = prog.insts[i]
    op = inst.opcode

    if op == dec.D3D_OP_DCL_GLOBAL_FLAGS
      global_flags = inst.controls
    elsif op == dec.D3D_OP_DCL_TEMPS
      if inst.raw_extras.size > 0
        temp_count = inst.raw_extras[0]
      end
    elsif op == dec.D3D_OP_DCL_INDEXABLE_TEMP
      if inst.raw_extras.size >= 3
        indexable_temps.push!(IndexableTempDecl.new(
          reg_idx: inst.raw_extras[0],
          elem_count: inst.raw_extras[1],
          comp_count: inst.raw_extras[2]
        ))
      end
    elsif op == dec.D3D_OP_DCL_CONSTANT_BUFFER
      if inst.operands.size >= 1
        o = inst.operands[0]
        slot = o.idx0
        vcount: UInt32 = if is_sm51 && inst.raw_extras.size >= 1
          inst.raw_extras[0]
        elsif o.index_dim >= 2_u32 && o.idx1 > 0_u32
          o.idx1
        else
          1_u32
        end
        space: UInt32 = if is_sm51 && inst.raw_extras.size >= 2 then inst.raw_extras[1] else 0_u32 end
        cbuffers.push!(CBufferDecl.new(
          slot: slot,
          vec4_count: vcount,
          dynamic_indexed: (inst.controls & 1_u32) != 0_u32,
          space: space
        ))
      end
    elsif op == dec.D3D_OP_DCL_SAMPLER
      if inst.operands.size >= 1
        o = inst.operands[0]
        space: UInt32 = if is_sm51 && inst.raw_extras.size >= 1 then inst.raw_extras[0] else 0_u32 end
        samplers.push!(SamplerDecl.new(
          slot: o.idx0,
          is_comparison: (inst.controls & 1_u32) != 0_u32,
          space: space
        ))
      end
    elsif op == dec.D3D_OP_DCL_RESOURCE
      if inst.operands.size >= 1
        o = inst.operands[0]
        dim = inst.controls & 0x1F_u32
        sample_cnt = (inst.controls >> 5_u32) & 0x7F_u32
        ret_word: UInt32 = if inst.raw_extras.size >= 1 then inst.raw_extras[0] else RET_FLOAT end
        ret_ty = ret_word & 0x0F_u32
        space: UInt32 = if is_sm51 && inst.raw_extras.size >= 2 then inst.raw_extras[1] else 0_u32 end
        resources.push!(ResourceDecl.new(
          slot: o.idx0, dim: dim, ret_type: ret_ty, sample_count: sample_cnt, stride: 0_u32, space: space
        ))
      end
    elsif op == dec.D3D_OP_DCL_RESOURCE_RAW
      if inst.operands.size >= 1
        o = inst.operands[0]
        space: UInt32 = if is_sm51 && inst.raw_extras.size >= 1 then inst.raw_extras[0] else 0_u32 end
        resources.push!(ResourceDecl.new(
          slot: o.idx0, dim: RES_DIM_RAW_BUFFER, ret_type: RET_UINT, sample_count: 0_u32, stride: 4_u32, space: space
        ))
      end
    elsif op == dec.D3D_OP_DCL_RESOURCE_STRUCTURED
      if inst.operands.size >= 1
        o = inst.operands[0]
        stride: UInt32 = if inst.raw_extras.size >= 1 then inst.raw_extras[0] else 4_u32 end
        space: UInt32 = if is_sm51 && inst.raw_extras.size >= 2 then inst.raw_extras[1] else 0_u32 end
        resources.push!(ResourceDecl.new(
          slot: o.idx0, dim: RES_DIM_STRUCTURED_BUFFER, ret_type: RET_UINT, sample_count: 0_u32, stride: stride, space: space
        ))
      end
    elsif op == dec.D3D_OP_DCL_UAV_TYPED || op == dec.D3D_OP_DCL_UAV_RAW || op == dec.D3D_OP_DCL_UAV_STRUCTURED
      if inst.operands.size >= 1
        o = inst.operands[0]
        dim: UInt32 = if op == dec.D3D_OP_DCL_UAV_RAW
          RES_DIM_RAW_BUFFER
        elsif op == dec.D3D_OP_DCL_UAV_STRUCTURED
          RES_DIM_STRUCTURED_BUFFER
        else
          inst.controls & 0x1F_u32
        end
        ret_ty: UInt32 = if op == dec.D3D_OP_DCL_UAV_TYPED && inst.raw_extras.size >= 1
          inst.raw_extras[0] & 0x0F_u32
        else
          RET_UINT
        end
        stride: UInt32 = if op == dec.D3D_OP_DCL_UAV_STRUCTURED && inst.raw_extras.size >= 1
          inst.raw_extras[0]
        else
          4_u32
        end
        coh = ((inst.controls >> 5_u32) & 1_u32) != 0_u32
        has_cnt = ((inst.controls >> 6_u32) & 1_u32) != 0_u32
        space: UInt32 = if is_sm51
          if op == dec.D3D_OP_DCL_UAV_RAW && inst.raw_extras.size >= 1
            inst.raw_extras[0]
          elsif inst.raw_extras.size >= 2
            inst.raw_extras[1]
          else
            0_u32
          end
        else
          0_u32
        end
        uavs.push!(UavDecl.new(
          slot: o.idx0, dim: dim, ret_type: ret_ty, stride: stride,
          globally_coherent: coh, has_counter: has_cnt, space: space
        ))
      end
    elsif op == dec.D3D_OP_DCL_TGSM_RAW
      if inst.operands.size >= 1 && inst.raw_extras.size >= 1
        tgsms.push!(TgsmDecl.new(slot: inst.operands[0].idx0, stride: 4_u32, count: inst.raw_extras[0] / 4_u32, is_structured: false))
      end
    elsif op == dec.D3D_OP_DCL_TGSM_STRUCTURED
      if inst.operands.size >= 1 && inst.raw_extras.size >= 2
        tgsms.push!(TgsmDecl.new(slot: inst.operands[0].idx0, stride: inst.raw_extras[0], count: inst.raw_extras[1], is_structured: true))
      end
    elsif op == dec.D3D_OP_DCL_INPUT || op == dec.D3D_OP_DCL_INPUT_SGV || op == dec.D3D_OP_DCL_INPUT_SIV ||
          op == dec.D3D_OP_DCL_INPUT_PS || op == dec.D3D_OP_DCL_INPUT_PS_SGV || op == dec.D3D_OP_DCL_INPUT_PS_SIV
      if inst.operands.size >= 1
        o = inst.operands[0]
        interp: UInt32 = if op == dec.D3D_OP_DCL_INPUT_PS || op == dec.D3D_OP_DCL_INPUT_PS_SGV || op == dec.D3D_OP_DCL_INPUT_PS_SIV
          inst.controls & 0x0F_u32
        else
          INTERP_UNDEFINED
        end
        sv_decl: UInt32 = if inst.raw_extras.size >= 1 then inst.raw_extras[0] & 0xFFFF_u32 else cont.SV_UNDEFINED end
        in_reg: UInt32 = if o.index_dim >= 2_u32 then o.idx1 else o.idx0 end
        sig_opt = find_sig_for_reg(container.isgn, in_reg, o.write_mask)
        sem_name = ""
        sem_idx: UInt32 = 0_u32
        comp_ty = cont.COMP_FLOAT32
        sv = sv_decl
        match sig_opt
          when Some(sg)
            sem_name = sg.semantic_name.clone
            sem_idx = sg.semantic_index
            comp_ty = sg.comp_type
            sv = infer_sys_val_from_name(sg.semantic_name, if sv != cont.SV_UNDEFINED then sv else sg.sys_val end)
          when None then ()
        end
        inputs.push!(IoDecl.new(
          reg_idx: in_reg,
          mask: o.write_mask,
          first_comp: dec.dxbc_mask_first_comp(o.write_mask),
          comp_count: dec.dxbc_mask_comp_count(o.write_mask),
          sys_val: sv,
          comp_type: comp_ty,
          interp_mode: interp,
          oper_type: o.oper_type,
          semantic_name: take sem_name,
          semantic_index: sem_idx
        ))
      end
    elsif op == dec.D3D_OP_DCL_OUTPUT || op == dec.D3D_OP_DCL_OUTPUT_SGV || op == dec.D3D_OP_DCL_OUTPUT_SIV
      if inst.operands.size >= 1
        o = inst.operands[0]
        if o.oper_type == dec.OPER_OUTPUT_DEPTH
          uses_depth_out = true
        elsif o.oper_type == dec.OPER_OUTPUT_DEPTH_GREATER_EQUAL
          uses_depth_out = true; uses_depth_ge = true
        elsif o.oper_type == dec.OPER_OUTPUT_DEPTH_LESS_EQUAL
          uses_depth_out = true; uses_depth_le = true
        elsif o.oper_type == dec.OPER_OUTPUT_COVERAGE_MASK
          uses_coverage_out = true
        else
          sv_decl: UInt32 = if inst.raw_extras.size >= 1 then inst.raw_extras[0] & 0xFFFF_u32 else cont.SV_UNDEFINED end
          sig_opt = find_sig_for_reg(container.osgn, o.idx0, o.write_mask)
          sem_name = ""
          sem_idx: UInt32 = 0_u32
          comp_ty = cont.COMP_FLOAT32
          sv = sv_decl
          match sig_opt
            when Some(sg)
              sem_name = sg.semantic_name.clone
              sem_idx = sg.semantic_index
              comp_ty = sg.comp_type
              sv = infer_sys_val_from_name(sg.semantic_name, if sv != cont.SV_UNDEFINED then sv else sg.sys_val end)
            when None then ()
          end
          outputs.push!(IoDecl.new(
            reg_idx: o.idx0,
            mask: o.write_mask,
            first_comp: dec.dxbc_mask_first_comp(o.write_mask),
            comp_count: dec.dxbc_mask_comp_count(o.write_mask),
            sys_val: sv,
            comp_type: comp_ty,
            interp_mode: INTERP_UNDEFINED,
            oper_type: o.oper_type,
            semantic_name: take sem_name,
            semantic_index: sem_idx
          ))
        end
      end
    elsif op == dec.D3D_OP_DCL_THREAD_GROUP && inst.raw_extras.size >= 3
      tg_x = inst.raw_extras[0]; tg_y = inst.raw_extras[1]; tg_z = inst.raw_extras[2]
    elsif op == dec.D3D_OP_DCL_GS_INPUT_PRIMITIVE
      gs_in = inst.controls & 0x3F_u32
    elsif op == dec.D3D_OP_DCL_GS_OUTPUT_PRIM_TOPOLOGY
      gs_out = inst.controls & 0x3F_u32
    elsif op == dec.D3D_OP_DCL_MAX_OUTPUT_VERTEX_COUNT && inst.raw_extras.size >= 1
      gs_max_v = inst.raw_extras[0]
    elsif op == dec.D3D_OP_DCL_GS_INSTANCE_COUNT && inst.raw_extras.size >= 1
      gs_inst = inst.raw_extras[0]
    elsif op == dec.D3D_OP_DCL_INPUT_CONTROL_POINT_COUNT
      hs_in_cp = inst.controls & 0x3F_u32
    elsif op == dec.D3D_OP_DCL_OUTPUT_CONTROL_POINT_COUNT
      hs_out_cp = inst.controls & 0x3F_u32
    elsif op == dec.D3D_OP_DCL_TESS_DOMAIN
      t_dom = inst.controls & 0x03_u32
    elsif op == dec.D3D_OP_DCL_TESS_PARTITIONING
      t_part = inst.controls & 0x07_u32
    elsif op == dec.D3D_OP_DCL_TESS_OUTPUT_PRIMITIVE
      t_out = inst.controls & 0x07_u32
    end
    i += 1
  end

  DxbcDecls.new(
    temp_count: temp_count,
    global_flags: global_flags,
    indexable_temps: take indexable_temps,
    cbuffers: take cbuffers,
    samplers: take samplers,
    resources: take resources,
    uavs: take uavs,
    tgsms: take tgsms,
    inputs: take inputs,
    outputs: take outputs,
    thread_group_x: tg_x,
    thread_group_y: tg_y,
    thread_group_z: tg_z,
    gs_input_prim: gs_in,
    gs_output_topo: gs_out,
    gs_max_verts: gs_max_v,
    gs_instance_count: gs_inst,
    hs_in_cp: hs_in_cp,
    hs_out_cp: hs_out_cp,
    tess_domain: t_dom,
    tess_part: t_part,
    tess_out_prim: t_out,
    uses_depth_out: uses_depth_out,
    uses_depth_ge: uses_depth_ge,
    uses_depth_le: uses_depth_le,
    uses_coverage_out: uses_coverage_out
  )
end
