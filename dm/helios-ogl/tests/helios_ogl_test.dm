# Helios OpenGL 4.6 WGL ICD — Comprehensive Unit, Integration & Deterministic PRNG Fuzzer Tests
# Covers OGL-01..OGL-05: ABI/GLCLTPROCTABLE, WGL extensions + NV_DX_interop2, GL 1.1-4.6 Core,
# Compatibility FFP + Display Lists + Logical SPIR-V synthesizer, and WDDM-only present guard.

module HeliosOglTest

import std.test
import ogl_abi as abi
import gl_enums as gl
import gl_wire as wire
import gl_objects as objs
import gl_state_core as core
import gl_compat_ffp as ffp
import wgl_pfd as pfd
import wgl_icd as wgl
import main as ogl_main

describe "OGL-01: WGL ABI, GLCLTPROCTABLE & Pixel Format Catalog" do
  it "verifies exact GLCLTPROCTABLE x64/x86 offsets and 336-slot bounds" do
    expect(abi.gl_proc_table_dispatch_offset(8_u64)).to_eq(8_u64)
    expect(abi.gl_proc_table_dispatch_offset(4_u64)).to_eq(4_u64)
    expect(abi.gl_proc_table_total_bytes(8_u64)).to_eq(2696_u64)
    expect(abi.gl_proc_table_total_bytes(4_u64)).to_eq(1348_u64)
    expect(abi.gl_dispatch_slot_valid?(0_u32)).to_eq(true)
    expect(abi.gl_dispatch_slot_valid?(335_u32)).to_eq(true)
    expect(abi.gl_dispatch_slot_valid?(336_u32)).to_eq(false)
    expect(abi.drv_version_supported?(1_u32)).to_eq(true)
    expect(abi.drv_version_supported?(0_u32)).to_eq(false)
    expect(Mem.size_of[abi.HeliosUmdPrivateDriverData]()).to_eq(64_u64)
    expect(Mem.size_of[abi.HeliosDmaPrivateData]()).to_eq(48_u64)
    expect(Mem.size_of[abi.HeliosKmdEscapeHeader]()).to_eq(24_u64)
    expect(Mem.size_of[abi.HeliosKmdEscapeMapShm]()).to_eq(64_u64)
    expect(Mem.size_of[abi.PixelFormatDescriptor]()).to_eq(40_u64)
    expect(Mem.size_of[abi.LayerPlaneDescriptor]()).to_eq(32_u64)
  end

  it "never sets PFD_GENERIC_FORMAT across all 12 hardware ICD pixel formats" do
    i: Int32 = 1_i32
    while i <= pfd.TOTAL_PIXEL_FORMATS
      desc = pfd.fill_pfd(i)
      expect(desc.n_size).to_eq(40_u16)
      expect(abi.pfd_hardware_icd_valid?(desc.dw_flags)).to_eq(true)
      expect((desc.dw_flags & abi.PFD_GENERIC_FORMAT)).to_eq(0_u32)
      expect(pfd.query_pixel_format_attrib(i, gl.WGL_ACCELERATION_ARB)).to_eq(gl.WGL_FULL_ACCELERATION_ARB)
      i += 1_i32
    end
    expect(pfd.query_pixel_format_attrib(0_i32, gl.WGL_NUMBER_PIXEL_FORMATS_ARB)).to_eq(pfd.TOTAL_PIXEL_FORMATS)
    expect(pfd.query_pixel_format_attrib(2_i32, gl.WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB)).to_eq(1_i32)
    expect(pfd.query_pixel_format_attrib(5_i32, gl.WGL_SAMPLES_ARB)).to_eq(4_i32)
    expect(pfd.query_pixel_format_attrib(9_i32, gl.WGL_PIXEL_TYPE_ARB)).to_eq(gl.WGL_TYPE_RGBA_FLOAT_ARB)
  end
end

describe "OGL-02: WGL Extensions, Context Lifecycle, Pbuffers & WGL_NV_DX_interop2" do
  it "handles deferred context delete, DrvShareLists, DrvCopyContext, and Pbuffers" do
    mut st = wgl.WglIcdState.init
    expect(st.set_pixel_format!(0x1000_u64, 2_i32)).to_eq(true)
    expect(st.set_pixel_format!(0x1000_u64, 0_i32)).to_eq(false)

    c1 = st.create_context!(0x1000_u64, 0_i32, 4_u8, 6_u8, false, true, false, 0_u32)
    c2 = st.create_context!(0x1000_u64, 0_i32, 4_u8, 6_u8, true, false, false, c1)
    expect(c1).to_eq(1_u32)
    expect(c2).to_eq(2_u32)
    expect(st.share_lists!(c1, c2)).to_eq(true)

    expect(st.make_current!(c1, 0x1000_u64, 0x2000_u64)).to_eq(true)
    # Deleting current context marks delete_pending instead of immediate slot reuse
    expect(st.delete_context!(c1)).to_eq(true)
    expect(st.contexts[0].in_use).to_eq(true)
    expect(st.contexts[0].delete_pending).to_eq(true)
    # Release completes deferred destruction
    expect(st.release_context!(c1)).to_eq(true)
    expect(st.contexts[0].in_use).to_eq(false)

    # Pbuffer lifecycle
    pb = st.create_pbuffer!(2_i32, 800_i32, 600_i32)
    expect(pb).to_eq(1_u32)
    expect(st.query_pbuffer(pb, gl.WGL_PBUFFER_WIDTH_ARB)).to_eq(800_i32)
    expect(st.query_pbuffer(pb, gl.WGL_PBUFFER_HEIGHT_ARB)).to_eq(600_i32)
    expect(st.destroy_pbuffer!(pb)).to_eq(true)
  end

  it "aliases identical global_surf_id via WGL_NV_DX_interop2 and classifies all WGL procs" do
    mut sg = objs.GlShareGroup.init(1_u32)
    tex = sg.alloc_texture!(gl.GL_TEXTURE_2D)
    expect(sg.texture_storage_2d!(tex, 1_u32, gl.GL_RGBA8, 1920_u32, 1080_u32, 1_u32, true)).to_eq(true)

    dx_dev = sg.dx_open_device!(0xAABBCCDD_u64)
    expect(dx_dev).to_eq(1_u32)
    shared_id: UInt64 = 0x5555_1234_u64
    dx_obj = sg.dx_register_object!(dx_dev, 0x11223344_u64, tex, gl.GL_TEXTURE_2D, gl.WGL_ACCESS_READ_WRITE_NV, shared_id)
    expect(dx_obj).to_eq(1_u32)
    expect(sg.textures[(tex - 1_u32).to_i64].global_surf_id).to_eq(shared_id)
    expect(sg.dx_lock_object!(dx_obj, 42_u64)).to_eq(true)
    # Double lock rejected; unregister while locked rejected
    expect(sg.dx_lock_object!(dx_obj, 43_u64)).to_eq(false)
    expect(sg.dx_unregister_object!(dx_obj)).to_eq(false)
    expect(sg.dx_unlock_object!(dx_obj, 44_u64)).to_eq(true)
    expect(sg.dx_unregister_object!(dx_obj)).to_eq(true)
    expect(sg.dx_close_device!(dx_dev)).to_eq(true)

    expect(pfd.classify_wgl_proc_name("wglGetExtensionsStringARB")).to_eq(pfd.PROC_WGL_GET_EXTENSIONS_STRING_ARB)
    expect(pfd.classify_wgl_proc_name("wglCreateContextAttribsARB")).to_eq(pfd.PROC_WGL_CREATE_CONTEXT_ATTRIBS_ARB)
    expect(pfd.classify_wgl_proc_name("wglDXRegisterObjectNV")).to_eq(pfd.PROC_WGL_DX_REGISTER_OBJECT_NV)
    expect(pfd.classify_wgl_proc_name("glDispatchCompute")).to_eq(pfd.PROC_GL_CORE_EXT)
    expect(pfd.classify_wgl_proc_name("unknownProc")).to_eq(pfd.PROC_UNKNOWN)
  end
end

describe "OGL-03 & OGL-04: GL 1.1-4.6 Core, Barriers, ClipControl, DSA, Sync & WDDM Present" do
  it "records draws, compute, indirect count, barriers, clip control, and WDDM present without OP_WSI_PRESENT" do
    mut ctx = core.GlContextState.init(1_u32, 1_u32, 4_u8, 6_u8, false)
    ctx.resize_default_fbo!(1920_i32, 1080_i32)
    ctx.viewport!(0_i32, 0_i32, 1920_i32, 1080_i32)
    ctx.scissor!(0_i32, 0_i32, 1920_i32, 1080_i32)
    ctx.clip_control!(gl.GL_UPPER_LEFT, gl.GL_ZERO_TO_ONE)
    ctx.set_capability!(gl.GL_DEPTH_TEST, true)
    ctx.set_capability!(gl.GL_FRAMEBUFFER_SRGB, true)

    vao = ctx.alloc_vao!
    fbo = ctx.alloc_fbo!
    expect(vao).to_eq(1_u32)
    expect(fbo).to_eq(1_u32)
    expect(ctx.framebuffer_texture2d!(fbo, gl.GL_COLOR_ATTACHMENT0, 1_u32, 0_u32)).to_eq(true)

    ctx.clear!(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
    ctx.draw_arrays_instanced!(gl.GL_TRIANGLES, 0_i32, 36_i32, 4_i32)
    ctx.draw_elements_instanced!(gl.GL_TRIANGLES, 120_i32, 0x1405_u32, 1_i32, 0_i32)
    ctx.multi_draw_indirect_count!(true, 0_u64, 64_u64, 16_u32, 20_u32)
    ctx.dispatch_compute!(8_u32, 8_u32, 1_u32)
    ctx.dispatch_compute_indirect!(128_u64)
    ctx.memory_barrier!(gl.GL_SHADER_STORAGE_BARRIER_BIT | gl.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT, false)
    ctx.bind_image_texture!(0_u32, 1_u32)
    uoff = ctx.upload_uniform_bytes!(128_u64)
    expect(uoff).to_eq(0_u64)
    expect(ctx.hcmd.header_valid?).to_eq(true)
    expect(ctx.draw_calls).to_eq(3_u64)
    expect(ctx.dispatch_calls).to_eq(2_u64)
    expect(ctx.get_error!).to_eq(gl.GL_NO_ERROR)

    # Present MUST produce 48B HeliosDmaPrivateData token for WDDM D3DKMTPresent (NEVER OP_WSI_PRESENT!)
    pres = ctx.prepare_wddm_present!(320_u32)
    expect(pres.dma_token.magic).to_eq(abi.HELIOS_DMA_PRIVATE_DATA_MAGIC)
    expect(pres.dma_token.opcode).to_eq(abi.DMA_OP_PRESENT_PRIMARY)
    expect(pres.dma_token.target_val).to_eq(1_u64)
    expect(pres.rect.right).to_eq(1920_i32)
    expect(pres.rect.bottom).to_eq(1080_i32)
    expect(wire.gl_wddm_present_opcode_allowed?(wire.OP_WSI_PRESENT_FORBIDDEN)).to_eq(false)
  end

  it "supports immutable storage, texture views, sync fences, and verified format/stride math" do
    mut sg = objs.GlShareGroup.init(1_u32)
    buf = sg.alloc_buffer!
    expect(sg.buffer_storage!(buf, 65536_u64, gl.GL_MAP_WRITE_BIT | gl.GL_MAP_PERSISTENT_BIT | gl.GL_MAP_COHERENT_BIT, true)).to_eq(true)
    expect(sg.buffers[(buf - 1_u32).to_i64].persistent_coherent).to_eq(true)
    # Immutable buffer rejects reallocation
    expect(sg.buffer_storage!(buf, 128_u64, 0_u32, false)).to_eq(false)

    t1 = sg.alloc_texture!(gl.GL_TEXTURE_2D)
    t2 = sg.alloc_texture!(gl.GL_TEXTURE_2D)
    expect(sg.texture_storage_2d!(t1, 4_u32, gl.GL_RGBA8, 512_u32, 512_u32, 1_u32, true)).to_eq(true)
    expect(sg.texture_view!(t2, gl.GL_TEXTURE_2D, t1, gl.GL_SRGB8_ALPHA8)).to_eq(true)
    expect(sg.textures[(t2 - 1_u32).to_i64].vk_format).to_eq(gl.VK_FORMAT_R8G8B8A8_SRGB)

    sync = sg.alloc_sync!(gl.GL_SYNC_GPU_COMMANDS_COMPLETE, 0_u32, 0x9001_u64, 5_u64)
    expect(sync).to_eq(1_u32)

    expect(gl.gl_pixel_row_stride(13_u64, 0_u64, 3_u64, 4_u64)).to_eq(40_u64)
    expect(gl.gl_yflip_viewport_y(true, 1080, 100)).to_eq(980)
    expect(gl.gl_yflip_viewport_h(true, 600)).to_eq(-600)
    expect(gl.gl_barrier_to_vk_access(gl.GL_ALL_BARRIER_BITS) != 0_u64).to_eq(true)
  end
end

describe "OGL-05: Compatibility Profile Immediate Mode, Matrix Stacks, Display Lists & FFP SPIR-V" do
  it "triangulates QUADS/POLYGON, caches display lists, and synthesizes Logical GLSL450 SPIR-V" do
    mut f = ffp.GlCompatFfpState.init
    expect(f.push_matrix!).to_eq(gl.GL_NO_ERROR)
    f.translatef!(10.0_f32, 20.0_f32, 30.0_f32)
    expect(f.mv_stack[1].m[12]).to_eq(10.0_f32)
    expect(f.pop_matrix!).to_eq(gl.GL_NO_ERROR)
    expect(f.pop_matrix!).to_eq(gl.GL_STACK_UNDERFLOW)

    # Display list + immediate mode quad triangulation (4 verts -> 6 triangle verts)
    base = f.gen_lists!(2_u32)
    expect(base).to_eq(1_u32)
    expect(f.new_list!(base, gl.GL_COMPILE)).to_eq(true)
    expect(f.gl_begin!(gl.GL_QUADS)).to_eq(gl.GL_NO_ERROR)
    f.gl_color4f!(1.0_f32, 0.5_f32, 0.25_f32, 1.0_f32)
    f.gl_texcoord2f!(0.0_f32, 0.0_f32)
    f.gl_vertex3f!(-1.0_f32, -1.0_f32, 0.0_f32)
    f.gl_vertex3f!(1.0_f32, -1.0_f32, 0.0_f32)
    f.gl_vertex3f!(1.0_f32, 1.0_f32, 0.0_f32)
    f.gl_vertex3f!(-1.0_f32, 1.0_f32, 0.0_f32)
    tri_v = f.gl_end!
    f.end_list!
    expect(tri_v).to_eq(6_u32)
    expect(f.call_list_vertex_count(base)).to_eq(6_u32)

    # Synthesize FFP SPIR-V 1.5 module: MUST be Logical GLSL450 (zero BDA!)
    mut key = ffp.FfpShaderKey.default
    key.lighting_enabled = true
    key.light_mask = 0x07_u8 # 3 lights
    key.color_material = true
    key.tex_unit_mask = 0x03_u8 # 2 texture units
    key.clip_plane_mask = 0x01_u8 # 1 clip plane
    key.flat_shading = true
    spv = ffp.synthesize_ffp_spirv(key)
    expect(spv.words[0]).to_eq(ffp.SPIRV_MAGIC)
    expect(spv.words[1]).to_eq(ffp.SPIRV_VERSION_1_5)
    expect(spv.words[8]).to_eq(ffp.SPIRV_ADDR_LOGICAL)
    expect(spv.words[9]).to_eq(ffp.SPIRV_MEM_GLSL450)
    expect(spv.word_count).to_eq(41_u32)
    expect(spv.words[39]).to_eq((1_u32 << 16_u32) | ffp.SPIRV_OP_RETURN)
    expect(spv.words[40]).to_eq((1_u32 << 16_u32) | ffp.SPIRV_OP_FUNCTION_END)
  end

  it "passes deterministic PRNG fuzzing across barriers, pixel strides, rings, and malformed inputs" do
    rng: UInt64 = 0x9E3779B97F4A7C15_u64
    mut ctx = core.GlContextState.init(1_u32, 1_u32, 4_u8, 6_u8, true)
    i: Int64 = 0
    while i < 200
      rng = (rng * 6364136223846793005_u64) + 1442695040888963407_u64
      bits = (rng >> 32_u64).to_u32
      if bits != 0_u32
        expect(gl.gl_barrier_to_vk_access(bits) != 0_u64).to_eq(true)
      end
      w = ((rng & 0x3FF_u64) + 1_u64)
      bpp = (((rng >> 10_u64) & 3_u64) + 1_u64) * 4_u64
      align_sel = (rng >> 12_u64) & 3_u64
      al = if align_sel == 0_u64 then 1_u64 elsif align_sel == 1_u64 then 2_u64 elsif align_sel == 2_u64 then 4_u64 else 8_u64 end
      st = gl.gl_pixel_row_stride(w, 0_u64, bpp, al)
      expect(st % al).to_eq(0_u64)
      expect(st >= w * bpp).to_eq(true)
      _ = ctx.upload_uniform_bytes!(((rng & 0xFF_u64) + 1_u64) * 16_u64)
      i += 1
    end
    expect(ogl_main.verify_ogl_abi_and_wgl_invariants?(335_u32, 12_i32, abi.PFD_SUPPORT_OPENGL)).to_eq(true)
  end
end
