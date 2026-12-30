# Helios Shader Compiler — Wave 3 (M6) Test Suite: Suite D (GLSL 1.10–4.60 & ESSL 1.00–3.20)
# Validates EVERY emitted GLSL->SPIR-V binary with `/usr/bin/spirv-val --target-env vulkan1.3 --scalar-block-layout`

module Wave3M6GlslTest

import std.test as test
import std.io.fs as fs
import std.os.process as proc
import src.spirv_ops as ops
import src.shader_cache as cache
import src.binding_abi as abi
import src.glsl_lex as lex
import src.glsl_layout as lay
import src.glsl_lower as glsl
import src.main as compiler

const SUITE_D_DIR: StrView = "/home/andres/Proyects/Infinibay/helios/tests/shader-corpus/suite_d_glsl"

def compile_and_val_glsl!(
  name: StrView,
  src: StrView,
  stage: UInt32,
  opts: glsl.GlslCompileOptions = glsl.GlslCompileOptions.default
) -> glsl.GlslCompiledShader
  res = match glsl.compile_glsl(src, stage, opts)
    when Ok(r)  then r
    when Err(e) then
      match e
        when glsl.GlslCompileError::PreprocErr(_) then puts("  [FAIL] #{name}: PreprocErr")
        when glsl.GlslCompileError::ParseErr(pe) then
          match pe
            when glsl.parse.GlslParseError::UnexpectedToken(tk, ln) then puts("  [FAIL] #{name}: UnexpectedToken #{tk} line #{ln}")
            when glsl.parse.GlslParseError::ExpectedIdent(ln) then puts("  [FAIL] #{name}: ExpectedIdent line #{ln}")
            when glsl.parse.GlslParseError::UnknownType(t, ln) then puts("  [FAIL] #{name}: UnknownType #{t} line #{ln}")
            when glsl.parse.GlslParseError::TooDeep(ln) then puts("  [FAIL] #{name}: TooDeep line #{ln}")
          end
        when glsl.GlslCompileError::VerifyErr(_) then puts("  [FAIL] #{name}: VerifyErr")
        when glsl.GlslCompileError::MissingMain then puts("  [FAIL] #{name}: MissingMain")
        when glsl.GlslCompileError::UnknownIdentifier(id) then puts("  [FAIL] #{name}: UnknownIdentifier #{id}")
        when glsl.GlslCompileError::UnsupportedConstruct(c) then puts("  [FAIL] #{name}: UnsupportedConstruct #{c}")
      end
      assert(false)
      return glsl.GlslCompiledShader.new(
        spirv_words: Array[UInt32].new,
        spirv_bytes: Array[UInt8].new,
        manifest: abi.ShaderBindingManifest.create(abi.ABI_GLSL, stage),
        reflection: lay.GlslReflection.create(450_u32, 0_u32)
      )
  end
  _ = fs.mkdir_all(SUITE_D_DIR, 493_i32)
  spv_path = "#{SUITE_D_DIR}/#{name}.spv"
  match fs.write_bytes(spv_path, res.spirv_bytes.as_bytes)
    when Ok(_)  then ()
    when Err(e) then
      puts("  [FAIL] write #{spv_path}: #{e.message}")
      assert(false)
      return res
  end
  cmd = proc.Command.new("/usr/bin/spirv-val")
  cmd.arg!("--target-env")
  cmd.arg!("vulkan1.3")
  cmd.arg!("--scalar-block-layout")
  cmd.arg!(spv_path)
  out = match cmd.output!
    when Ok(o)  then o
    when Err(e) then
      puts("  [FAIL] spirv-val spawn failed: #{e.message}")
      assert(false)
      return res
  end
  if out.exit_code != 0_i32
    puts("  [FAIL] spirv-val rejected #{name}:\n#{out.stderr}")
    assert(false)
  end
  res
end

def test_suite_d_glsl_shaders!
  # D01: GLSL 1.10 legacy VS (attribute/varying/bare uniform mat4 + depth remap + Y-flip + gl_PointSize)
  s1 = "#version 110\nattribute vec3 aPos;\nattribute vec2 aUv;\nvarying vec2 vUv;\nuniform mat4 uMvp;\nuniform float uScale;\nvoid main() {\n  vUv = aUv * uScale;\n  gl_Position = uMvp * vec4(aPos, 1.0);\n}\n"
  opts1 = glsl.GlslCompileOptions.new(
    remap_depth_neg1_to_01: true,
    flip_y_default_fbo: true,
    emit_default_point_size: true,
    spirv_ver: ops.SPIRV_VERSION_1_5
  )
  r1 = compile_and_val_glsl!("d01_glsl110_legacy_vs", s1, abi.STAGE_VS, opts1)
  test.eq!(r1.reflection.uniforms.size, 2)
  test.eq!(r1.reflection.uniforms[0].byte_offset, 0_u32)  # mat4 at 0
  test.eq!(r1.reflection.uniforms[1].byte_offset, 64_u32) # float at 64

  # D02: GLSL 1.10 legacy FS (varying + texture2D + gl_FragColor -> Location 0)
  s2 = "#version 110\nvarying vec2 vUv;\nuniform sampler2D uTex;\nuniform vec4 uTint;\nvoid main() {\n  gl_FragColor = texture2D(uTex, vUv) * uTint;\n}\n"
  r2 = compile_and_val_glsl!("d02_glsl110_legacy_fs", s2, abi.STAGE_PS)
  test.eq!(r2.reflection.uniforms.size, 1)

  # D03: ESSL 3.00 PBR fragment shader (preprocessor macros, #if defined(), discard -> SPIR-V 1.6 demote!)
  s3 = "#version 300 es\nprecision highp float;\n#define USE_SPEC 1\n#define DOUBLE_VAL(x) ((x) * 2.0)\nin vec3 vNormal;\nin vec3 vView;\nout vec4 fragColor;\nuniform vec3 uLightDir;\nuniform float uCutoff;\nvoid main() {\n  vec3 N = normalize(vNormal);\n  vec3 L = normalize(uLightDir);\n  float ndl = max(dot(N, L), 0.0);\n#if defined(USE_SPEC) && (1 + 1 == 2)\n  vec3 R = reflect(-L, N);\n  float spec = pow(max(dot(R, normalize(vView)), 0.0), DOUBLE_VAL(8.0));\n  ndl += spec;\n#endif\n  if (ndl < uCutoff) {\n    discard;\n  }\n  fragColor = vec4(clamp(vec3(ndl), 0.0, 1.0), 1.0);\n}\n"
  r3 = compile_and_val_glsl!("d03_essl300_pbr_fs", s3, abi.STAGE_PS)
  test.eq!(r3.spirv_words[1], ops.SPIRV_VERSION_1_6) # discard auto-upgraded to SPIR-V 1.6!

  # D04: GLSL 4.50 Core instanced VS (gl_VertexID, gl_InstanceID = InstanceIndex - BaseInstance, explicit UBO)
  s4 = "#version 450 core\nlayout(location = 0) in vec4 aPos;\nlayout(location = 0) out vec4 vColor;\nlayout(set = 0, binding = 0, std140) uniform FrameUbo {\n  mat4 viewProj;\n  vec4 baseColor;\n} frame;\nvoid main() {\n  float idx = float(gl_VertexID + gl_InstanceID);\n  vColor = frame.baseColor * vec4(idx, 1.0, 1.0, 1.0);\n  gl_Position = frame.viewProj * aPos;\n}\n"
  _ = compile_and_val_glsl!("d04_glsl450_instanced_vs", s4, abi.STAGE_VS)

  # D05: GLSL 4.50 Core FS with loops, if/else, derivatives, swizzled writes, gl_FragCoord/FrontFacing/FragDepth
  s5 = "#version 450 core\nlayout(location = 0) in vec2 vUv;\nlayout(location = 0) out vec4 oColor;\nvoid main() {\n  vec4 acc = vec4(0.0);\n  for (int i = 0; i < 4; i++) {\n    acc.rgb += vec3(float(i) * 0.1);\n    if (i == 2) {\n      continue;\n    }\n  }\n  vec2 dx = dFdx(vUv);\n  vec2 dy = dFdy(vUv);\n  float w = length(dx) + length(dy) + length(fwidth(vUv));\n  acc.a = gl_FrontFacing ? 1.0 : 0.5;\n  gl_FragDepth = clamp(gl_FragCoord.z + w * 0.01, 0.0, 1.0);\n  oColor = acc;\n}\n"
  _ = compile_and_val_glsl!("d05_glsl450_loops_derivs_fs", s5, abi.STAGE_PS)

  # D06: GLSL 4.50 Core Compute Shader (std430 SSBOs + gl_GlobalInvocationID + barrier())
  s6 = "#version 450 core\nlayout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;\nlayout(set = 0, binding = 0, std430) readonly buffer InBuf {\n  float src[];\n} inBuf;\nlayout(set = 0, binding = 1, std430) writeonly buffer OutBuf {\n  float dst[];\n} outBuf;\nvoid main() {\n  uint idx = gl_GlobalInvocationID.x;\n  float v = inBuf.src[idx];\n  barrier();\n  outBuf.dst[idx] = v * 2.0 + 1.0;\n}\n"
  r6 = compile_and_val_glsl!("d06_glsl450_compute_ssbo", s6, abi.STAGE_CS)
  test.eq!(r6.manifest.workgroup_x, 16_u32)

  # D07: GLSL 4.50 Core Compute Storage Image (imageLoad / imageStore)
  s7 = "#version 450 core\nlayout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\nlayout(set = 0, binding = 0) uniform image2D uImg;\nvoid main() {\n  ivec2 p = ivec2(int(gl_GlobalInvocationID.x), int(gl_GlobalInvocationID.y));\n  vec4 c = imageLoad(uImg, p);\n  imageStore(uImg, p, vec4(1.0) - c);\n}\n"
  _ = compile_and_val_glsl!("d07_glsl450_compute_image", s7, abi.STAGE_CS)

  # D08: GLSL 4.60 Core flat uint input + bitwise ops + cached GLSL compile hit/miss
  s8 = "#version 460 core\nlayout(location = 0) flat in uint vObjId;\nlayout(location = 0) out vec4 oColor;\nuniform uint uMask;\nvoid main() {\n  uint m = ((vObjId ^ uMask) & 255u) << 1u;\n  float f = float(m >> 1u) / 255.0;\n  oColor = vec4(f, f, f, 1.0);\n}\n"
  _ = compile_and_val_glsl!("d08_glsl460_flat_uint_fs", s8, abi.STAGE_PS)

  # Verify cached GLSL compilation miss -> hit
  lru = cache.MemoryShaderCache.create
  c1 = match compiler.compile_glsl_cached!(mut lru, s8, abi.STAGE_PS)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(c1.from_cache, false)
  c2 = match compiler.compile_glsl_cached!(mut lru, s8, abi.STAGE_PS)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(c2.from_cache, true)
  test.eq!(cache.blake3_digest_eq?(c1.spirv_cas_hash, c2.spirv_cas_hash), true)
  puts("  [ok] All 8 Suite D (GLSL 1.10–4.60 / ESSL 3.00) shaders PASSED spirv-val")
end

def test_ieee754_f32_literal_bits!
  test.eq!(lex.parse_f32_bits("0.0"), 0x0000_0000_u32)
  test.eq!(lex.parse_f32_bits("1.0"), 0x3F80_0000_u32)
  test.eq!(lex.parse_f32_bits("0.5"), 0x3F00_0000_u32)
  test.eq!(lex.parse_f32_bits("2.0"), 0x4000_0000_u32)
  test.eq!(lex.parse_f32_bits("8.0"), 0x4100_0000_u32)
  test.eq!(lex.parse_f32_bits("0.1"), 0x3DCC_CCCD_u32)
  test.eq!(lex.parse_f32_bits("0.01"), 0x3C23_D70A_u32)
  test.eq!(lex.parse_f32_bits("255.0"), 0x437F_0000_u32)
  test.eq!(lex.parse_f32_bits("2.5e-2"), 0x3CCC_CCCD_u32)
  test.eq!(lex.parse_f32_bits("-1.0"), 0xBF80_0000_u32)
  puts("  [ok] Exact IEEE 754 binary32 literal bit-packing verified (10/10 vectors)")
end

def main -> Int32
  puts("Running Helios Shader Compiler Wave 3 (M6 GLSL/ESSL) Tests...")
  test_ieee754_f32_literal_bits!
  test_suite_d_glsl_shaders!
  puts("ALL WAVE 3 (M6) TESTS PASSED!")
  0_i32
end
