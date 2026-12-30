# Helios Shader Compiler — GLSL Semantic Analyzer, Legacy 1.10/ESSL Rewriter & Default-UBO Synthesizer
# Owns:    Rewrites legacy attribute/varying/gl_FragColor/texture2D, assigns Vulkan Set 0/1 bindings
#          and Locations, builds GlslReflection Default Uniform Block (Push-UBO at Set 0 Binding 0)
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs)

module HeliosShaderGlslSema

import binding_abi as abi
import glsl_layout as lay
import glsl_parse as parse

pub struct CheckedIo
  name: String
  gty: UInt32
  is_input: Bool
  location: UInt32
  is_flat: Bool
  is_nopersp: Bool
end

pub struct CheckedOpaque
  name: String
  gty: UInt32
  set_idx: UInt32
  binding: UInt32
end

pub struct CheckedBlock
  name: String
  instance_name: String
  is_ssbo: Bool
  layout_mode: UInt32
  set_idx: UInt32
  binding: UInt32
  is_readonly: Bool
  is_writeonly: Bool
  fields: Array[parse.BlockField]
end

pub struct CheckedGlslUnit
  stage: UInt32
  version: UInt32
  profile: UInt32
  ios: Array[CheckedIo]
  opaques: Array[CheckedOpaque]
  blocks: Array[CheckedBlock]
  reflection: lay.GlslReflection
  uses_legacy_frag_color: Bool
  ast: parse.GlslAst
end

pub def is_opaque_gty?(gty: UInt32) -> Bool
  gty >= lay.GTY_SAMPLER2D && gty <= lay.GTY_IMAGE2D
end

pub def is_int_gty?(gty: UInt32) -> Bool
  gty == lay.GTY_INT || gty == lay.GTY_UINT ||
  (gty >= lay.GTY_IVEC2 && gty <= lay.GTY_UVEC4)
end

def ast_uses_ident?(exprs: Array[parse.ExprNode], target: StrView) -> Bool
  i: Int64 = 0
  while i < exprs.size
    if exprs[i].kind == parse.EXPR_IDENT && exprs[i].name == target
      return true
    end
    i += 1
  end
  false
end

# Rewrites legacy GLSL 1.10/1.20/ESSL 1.00 function names (`texture2D`, `textureCube`, `texture3D`) -> `texture`.
def rewrite_legacy_calls!(mut exprs: Array[parse.ExprNode])
  i: Int64 = 0
  while i < exprs.size
    if exprs[i].kind == parse.EXPR_CALL
      nm = exprs[i].name
      if nm == "texture2D" || nm == "textureCube" || nm == "texture3D" || nm == "shadow2D"
        exprs[i].name = "texture"
      end
    end
    i += 1
  end
end

pub def analyze_glsl(stage: UInt32, version: UInt32, profile: UInt32, take ast_in: parse.GlslAst) -> CheckedGlslUnit
  ast = take ast_in
  rewrite_legacy_calls!(mut ast.exprs)

  refl = lay.GlslReflection.create(version, profile)
  ios = Array[CheckedIo].new
  opaques = Array[CheckedOpaque].new
  blocks = Array[CheckedBlock].new

  # First pass: collect bare non-opaque uniforms into the synthesized Push-UBO (Set 0, Binding 0)
  i: Int64 = 0
  while i < ast.globals.size
    g = ast.globals[i]
    if !g.is_block && g.qual == parse.QUAL_UNIFORM && !is_opaque_gty?(g.gty)
      _ = refl.add_default_uniform!(g.name, g.gty, g.array_len)
    end
    i += 1
  end

  # Reserve binding 0 on Set 0 if Push-UBO is non-empty!
  next_binding: UInt32 = if refl.uniforms.empty? then 0_u32 else 1_u32 end
  next_in_loc: UInt32 = 0_u32
  next_out_loc: UInt32 = 0_u32

  i = 0
  while i < ast.globals.size
    g = ast.globals[i]
    if g.is_block
      s_idx = if g.layout.has_set && g.layout.set_idx <= 1_u32 then g.layout.set_idx else 0_u32 end
      bind = if g.layout.has_binding
        g.layout.binding
      else
        b_cur = next_binding
        next_binding += 1_u32
        b_cur
      end
      if s_idx == 0_u32 && bind >= next_binding
        next_binding = bind + 1_u32
      end
      blocks.push!(CheckedBlock.new(
        name: g.name.clone,
        instance_name: g.block_instance.clone,
        is_ssbo: g.qual == parse.QUAL_BUFFER,
        layout_mode: if g.qual == parse.QUAL_BUFFER then lay.LAYOUT_STD430 else g.layout.layout_mode end,
        set_idx: s_idx,
        binding: bind,
        is_readonly: g.is_readonly,
        is_writeonly: g.is_writeonly,
        fields: g.block_fields
      ))
    elsif g.qual == parse.QUAL_UNIFORM && is_opaque_gty?(g.gty)
      s_idx = if g.layout.has_set && g.layout.set_idx <= 1_u32 then g.layout.set_idx else 0_u32 end
      bind = if g.layout.has_binding
        g.layout.binding
      else
        b_cur = next_binding
        next_binding += 1_u32
        b_cur
      end
      if s_idx == 0_u32 && bind >= next_binding
        next_binding = bind + 1_u32
      end
      opaques.push!(CheckedOpaque.new(name: g.name.clone, gty: g.gty, set_idx: s_idx, binding: bind))
    elsif g.qual == parse.QUAL_IN || g.qual == parse.QUAL_ATTRIBUTE ||
          (g.qual == parse.QUAL_VARYING && stage == abi.STAGE_PS)
      loc = if g.layout.has_location then g.layout.location else next_in_loc end
      next_in_loc = loc + 1_u32
      flat = g.is_flat || (stage == abi.STAGE_PS && is_int_gty?(g.gty))
      ios.push!(CheckedIo.new(
        name: g.name.clone, gty: g.gty, is_input: true,
        location: loc, is_flat: flat, is_nopersp: g.is_nopersp
      ))
    elsif g.qual == parse.QUAL_OUT || (g.qual == parse.QUAL_VARYING && stage == abi.STAGE_VS)
      loc = if g.layout.has_location then g.layout.location else next_out_loc end
      next_out_loc = loc + 1_u32
      ios.push!(CheckedIo.new(
        name: g.name.clone, gty: g.gty, is_input: false,
        location: loc, is_flat: g.is_flat, is_nopersp: g.is_nopersp
      ))
    end
    i += 1
  end

  # Legacy GLSL 1.10/ESSL 1.00 `gl_FragColor` rewrite -> synthetic Location 0 vec4 output
  uses_fc = stage == abi.STAGE_PS && ast_uses_ident?(ast.exprs, "gl_FragColor")
  if uses_fc
    ios.push!(CheckedIo.new(
      name: "gl_FragColor", gty: lay.GTY_VEC4, is_input: false,
      location: 0_u32, is_flat: false, is_nopersp: false
    ))
  end

  CheckedGlslUnit.new(
    stage: stage,
    version: version,
    profile: profile,
    ios: take ios,
    opaques: take opaques,
    blocks: take blocks,
    reflection: take refl,
    uses_legacy_frag_color: uses_fc,
    ast: take ast
  )
end
