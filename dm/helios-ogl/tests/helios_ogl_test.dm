# Helios OpenGL 4.6 WGL ICD — Comprehensive Unit, Integration & Deterministic PRNG Fuzzer Tests
# Covers OGL-01..OGL-05: ABI/GLCLTPROCTABLE, WGL extensions + NV_DX_interop2, GL 1.1-4.6 Core,
# Compatibility FFP + Display Lists + Logical SPIR-V synthesizer, and WDDM-only present guard.

module HeliosOglTest

import std.test
import ogl_abi as oabi
import gl_enums as gl
import gl_wire as gwire
import gl_objects as objs
import gl_state_core as core
import gl_compat_ffp as ffp
import wgl_pfd as pfd
import wgl_icd as wgl
import dll_gl_raster as rast
import dll_wgl_ext as dwgl
import shader_bridge as shb
import shm_bridge as shmb
import helios_client_core.win_heap as wheap
import helios_client_core.wddm_abi as wabi
import helios_client_core.win_shm_transport as tr
import helios_client_core.vk_gpu_wire as vgw
import main as ogl_main

static mut G_TEST_SHM_VA: UInt64 = 0_u64
static mut G_TEST_SHM_LEN: UInt64 = 262144_u64
static mut G_TEST_ESC_COUNT: UInt32 = 0_u32
static mut G_TEST_FREE_SLOT_SEEN: UInt32 = 0_u32
static mut G_TEST_UNMAP_SEEN: UInt32 = 0_u32
static mut G_TEST_RELEASE_SEEN: UInt32 = 0_u32

def init_ogl_synthetic_shm(base_u64: UInt64)
  trusted(reason: "init synthetic BAR4 SHM superblock, QPC, and BulkArena for OGL bridge test") do
    b = wheap.fs_u64_to_ptr(base_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(b, tr.SB_OFF_MAGIC.to_i64), tr.HELIOS_SHM_MAGIC_U32)
    Mem.volatile_write_u32(Ffi.ptr_add(b, tr.SB_OFF_QUEUE_COUNT.to_i64), 2_u32)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_STATUS_BLOCK_OFFSET.to_i64), 0x1000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_QUEUE_TABLE_OFFSET.to_i64), 0x2000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_BULK_ARENA_OFFSET.to_i64), 0x24000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_BULK_ARENA_SIZE.to_i64), 0xD000_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(b, tr.SB_OFF_MAX_INLINE_PACKET_BYTES.to_i64), 4096_u32)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_ACTIVE_FEATURES.to_i64), 0xFF_u64)
    q1 = 0x2000_u64 + tr.SHM_QUEUE_PAIR_STRIDE
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_CMD_RING_OFFSET).to_i64), 0x4000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_CMD_RING_CAPACITY).to_i64), 65536_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_COMP_RING_OFFSET).to_i64), 0x14000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_COMP_RING_CAPACITY).to_i64), 65536_u64)
    bq1 = 0x24000_u64 + tr.BAH_OFF_QUEUES + tr.BQC_STRIDE
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_G2H + tr.BSAC_OFF_OFFSET).to_i64), 0x29000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_G2H + tr.BSAC_OFF_CAPACITY).to_i64), 16384_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_H2G + tr.BSAC_OFF_OFFSET).to_i64), 0x2D000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_H2G + tr.BSAC_OFF_CAPACITY).to_i64), 16384_u64)
  end
end

#[extern_c(no_unwind, system)]
def mock_ogl_kmt_escape(p_esc: RawPtr) -> Int32
  trusted(reason: "mock gdi32!D3DKMTEscape handler for OGL SHM bridge test") do
    c = Mem.volatile_read_u32(Mem.addr_of(G_TEST_ESC_COUNT))
    Mem.volatile_write_u32(Mem.addr_of(G_TEST_ESC_COUNT), c + 1_u32)
    dp_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_esc, Mem.offset_of[shmb.D3dKmtEscape, :p_private_driver_data]().to_i64))
    dp = wheap.fs_u64_to_ptr(dp_u64)
    opcode = Mem.volatile_read_u32(Ffi.ptr_add(dp, 8))
    if opcode == wabi.ESC_QUERY_SHM_INFO
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 24), Mem.volatile_read_u64(Mem.addr_of(G_TEST_SHM_LEN)))
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 32), 2_u32)
    elsif opcode == wabi.ESC_LEASE_SHM_QUEUE
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 24), 1_u32)
    elsif opcode == wabi.ESC_MAP_SHM_USER
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 40), Mem.volatile_read_u64(Mem.addr_of(G_TEST_SHM_VA)))
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 48), Mem.volatile_read_u64(Mem.addr_of(G_TEST_SHM_LEN)))
    elsif opcode == wabi.ESC_ALLOC_SYNC_SLOT
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 24), 322_u32)
    elsif opcode == wabi.ESC_FREE_SYNC_SLOT
      Mem.volatile_write_u32(Mem.addr_of(G_TEST_FREE_SLOT_SEEN), 1_u32)
    elsif opcode == wabi.ESC_UNMAP_SHM_USER
      Mem.volatile_write_u32(Mem.addr_of(G_TEST_UNMAP_SEEN), 1_u32)
    elsif opcode == wabi.ESC_RELEASE_SHM_QUEUE
      Mem.volatile_write_u32(Mem.addr_of(G_TEST_RELEASE_SEEN), 1_u32)
    end
    Mem.volatile_write_u32(Ffi.ptr_add(dp, 16), 0_u32)
  end
  0_i32
end

describe "OGL-01: WGL ABI, GLCLTPROCTABLE & Pixel Format Catalog" do
  it "verifies exact GLCLTPROCTABLE x64/x86 offsets and 336-slot bounds" do
    expect(oabi.gl_proc_table_dispatch_offset(8_u64)).to_eq(8_u64)
    expect(oabi.gl_proc_table_dispatch_offset(4_u64)).to_eq(4_u64)
    expect(oabi.gl_proc_table_total_bytes(8_u64)).to_eq(2696_u64)
    expect(oabi.gl_proc_table_total_bytes(4_u64)).to_eq(1348_u64)
    expect(oabi.gl_dispatch_slot_valid?(0_u32)).to_eq(true)
    expect(oabi.gl_dispatch_slot_valid?(335_u32)).to_eq(true)
    expect(oabi.gl_dispatch_slot_valid?(336_u32)).to_eq(false)
    expect(oabi.drv_version_supported?(1_u32)).to_eq(true)
    expect(oabi.drv_version_supported?(0_u32)).to_eq(false)
    expect(Mem.size_of[oabi.HeliosUmdPrivateDriverData]()).to_eq(64_u64)
    expect(Mem.size_of[oabi.HeliosDmaPrivateData]()).to_eq(48_u64)
    expect(Mem.size_of[oabi.HeliosKmdEscapeHeader]()).to_eq(24_u64)
    expect(Mem.size_of[oabi.HeliosKmdEscapeMapShm]()).to_eq(64_u64)
    expect(Mem.size_of[oabi.PixelFormatDescriptor]()).to_eq(40_u64)
    expect(Mem.size_of[oabi.LayerPlaneDescriptor]()).to_eq(32_u64)
  end

  it "never sets PFD_GENERIC_FORMAT across all 12 hardware ICD pixel formats" do
    i: Int32 = 1_i32
    while i <= pfd.TOTAL_PIXEL_FORMATS
      desc = pfd.fill_pfd(i)
      expect(desc.n_size).to_eq(40_u16)
      expect(oabi.pfd_hardware_icd_valid?(desc.dw_flags)).to_eq(true)
      expect((desc.dw_flags & oabi.PFD_GENERIC_FORMAT)).to_eq(0_u32)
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
    expect(pres.dma_token.magic).to_eq(oabi.HELIOS_DMA_PRIVATE_DATA_MAGIC)
    expect(pres.dma_token.opcode).to_eq(oabi.DMA_OP_PRESENT_PRIMARY)
    expect(pres.dma_token.target_val).to_eq(1_u64)
    expect(pres.rect.right).to_eq(1920_i32)
    expect(pres.rect.bottom).to_eq(1080_i32)
    expect(gwire.gl_wddm_present_opcode_allowed?(gwire.OP_WSI_PRESENT_FORBIDDEN)).to_eq(false)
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
    expect(spv.word_count).to_eq(ffp.FFP_SPIRV_EXACT_WORDS)
    expect(spv.words[92]).to_eq((1_u32 << 16_u32) | ffp.SPIRV_OP_RETURN)
    expect(spv.words[93]).to_eq((1_u32 << 16_u32) | ffp.SPIRV_OP_FUNCTION_END)

    fs_spv = ffp.synthesize_ffp_fs_spirv(key)
    expect(fs_spv.words[0]).to_eq(ffp.SPIRV_MAGIC)
    expect(fs_spv.words[1]).to_eq(ffp.SPIRV_VERSION_1_5)
    expect(fs_spv.words[8]).to_eq(ffp.SPIRV_ADDR_LOGICAL)
    expect(fs_spv.words[9]).to_eq(ffp.SPIRV_MEM_GLSL450)
    expect(fs_spv.word_count).to_eq(ffp.FFP_FS_SPIRV_EXACT_WORDS)
    expect(fs_spv.words[70]).to_eq((1_u32 << 16_u32) | ffp.SPIRV_OP_RETURN)
    expect(fs_spv.words[71]).to_eq((1_u32 << 16_u32) | ffp.SPIRV_OP_FUNCTION_END)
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
    expect(ogl_main.verify_ogl_abi_and_wgl_invariants?(335_u32, 12_i32, oabi.PFD_SUPPORT_OPENGL)).to_eq(true)
  end
end

describe "OGL-SHM: Live helios-client-core KMD Escape & SPSC CmdRing Transport" do
  it "attaches via D3DKMTEscape, submits HCMD+SyncSharedSurface, builds 48B present token, and detaches cleanly" do
    shm_len: UInt64 = 262144_u64
    shm_ptr = trusted(reason: "allocate synthetic 256 KiB BAR4 SHM buffer") do
      wheap.win_heap_alloc_zeroed(shm_len, 4096_u64)
    end
    expect(Ffi.null?(shm_ptr)).to_eq(false)
    shm_va = trusted(reason: "convert SHM buffer ptr to u64") do wheap.fs_ptr_to_u64(shm_ptr) end
    init_ogl_synthetic_shm(shm_va)
    trusted(reason: "publish mock SHM globals") do
      Mem.volatile_write_u64(Mem.addr_of(G_TEST_SHM_VA), shm_va)
      Mem.volatile_write_u64(Mem.addr_of(G_TEST_SHM_LEN), shm_len)
      Mem.volatile_write_u32(Mem.addr_of(G_TEST_ESC_COUNT), 0_u32)
      Mem.volatile_write_u32(Mem.addr_of(G_TEST_FREE_SLOT_SEEN), 0_u32)
      Mem.volatile_write_u32(Mem.addr_of(G_TEST_UNMAP_SEEN), 0_u32)
      Mem.volatile_write_u32(Mem.addr_of(G_TEST_RELEASE_SEEN), 0_u32)
    end

    pfn_esc = Ffi.fn_addr(mock_ogl_kmt_escape)
    sess_ptr = trusted(reason: "attach OGL SHM session over mock D3DKMTEscape") do
      shmb.attach_ogl_shm_session!(Ffi.null, Ffi.null, Ffi.null, Ffi.null, pfn_esc, Ffi.null)
    end
    expect(Ffi.null?(sess_ptr)).to_eq(false)

    # First CmdRing packet MUST be OP_CTRL_CREATE_CONTEXT (0x0004) from VkGpuClient.init_vk_session!
    op0 = trusted(reason: "read first CmdRing packet opcode") do
      Mem.volatile_read_u16(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 4_u64).to_i64))
    end
    expect(op0).to_eq(vgw.OP_CTRL_CREATE_CONTEXT)

    tok = trusted(reason: "build 48B WDDM present token from live SHM session") do
      shmb.session_flush_and_build_present_token!(sess_ptr, 0x20001_u64, 1_i32)
    end
    expect(tok.valid?).to_eq(true)
    expect(tok.opcode).to_eq(wabi.DMA_OP_PRESENT_PRIMARY)
    expect(tok.global_surf_id).to_eq(0x20001_u64)
    expect(tok.sync_slot).to_eq(322_u32)
    expect(tok.target_val).to_eq(1_u64)

    # Verify CmdRing head advanced past OP_CTRL_CREATE_CONTEXT
    q1 = 0x2000_u64 + tr.SHM_QUEUE_PAIR_STRIDE
    cmd_head = trusted(reason: "read CmdRing head") do
      Mem.volatile_read_u64(Ffi.ptr_add(shm_ptr, (q1 + tr.QPC_OFF_CMD_HEAD).to_i64))
    end
    expect(cmd_head >= 32_u64).to_eq(true)

    trusted(reason: "detach OGL SHM session cleanly") do
      shmb.detach_ogl_shm_session!(sess_ptr)
    end
    free_seen = trusted(reason: "check ESC_FREE_SYNC_SLOT") do Mem.volatile_read_u32(Mem.addr_of(G_TEST_FREE_SLOT_SEEN)) end
    unmap_seen = trusted(reason: "check ESC_UNMAP_SHM_USER") do Mem.volatile_read_u32(Mem.addr_of(G_TEST_UNMAP_SEEN)) end
    rel_seen = trusted(reason: "check ESC_RELEASE_SHM_QUEUE") do Mem.volatile_read_u32(Mem.addr_of(G_TEST_RELEASE_SEEN)) end
    expect(free_seen).to_eq(1_u32)
    expect(unmap_seen).to_eq(1_u32)
    expect(rel_seen).to_eq(1_u32)

    trusted(reason: "free synthetic SHM buffer") do
      wheap.win_heap_free(shm_ptr, shm_len, 4096_u64)
    end
  end
end

describe "OGL-RASTER: Exact 336-Slot x86 __stdcall Table, FFP Triangulation & Real GLSL 4.6 -> SPIR-V 1.5" do
  it "verifies key 336-slot x86 stack sizes, GPU FFP vertex triangulation, and GLSL 4.6 compilation" do
    # Exact x86 __stdcall arg-word counts (stack_bytes / 4) matching libopengl32.a
    expect(rast.gl_slot_arg_words(7)).to_eq(1_u32)    # glBegin@4
    expect(rast.gl_slot_arg_words(29)).to_eq(4_u32)   # glColor4f@16
    expect(rast.gl_slot_arg_words(43)).to_eq(0_u32)   # glEnd@0
    expect(rast.gl_slot_arg_words(128)).to_eq(2_u32)  # glVertex2f@8
    expect(rast.gl_slot_arg_words(203)).to_eq(1_u32)  # glClear@4
    expect(rast.gl_slot_arg_words(206)).to_eq(4_u32)  # glClearColor@16
    expect(rast.gl_slot_arg_words(216)).to_eq(0_u32)  # glFinish@0
    expect(rast.gl_slot_arg_words(256)).to_eq(7_u32)  # glReadPixels@28
    expect(rast.gl_slot_arg_words(275)).to_eq(1_u32)  # glGetString@4
    expect(rast.gl_slot_arg_words(305)).to_eq(4_u32)  # glViewport@16

    # Verify GPU FFP frontend vertex staging & triangulation (NO CPU rasterizer!)
    trusted(reason: "verify FFP immediate-mode vertex staging and triangulation") do
      rast.gl_viewport_thunk(0_i32, 0_i32, 256_i32, 256_i32)
      rast.gl_clear_color_thunk(0.1254902_f32, 0.5019608_f32, 0.7529412_f32, 1.0_f32)
      rast.gl_begin_thunk(gl.GL_TRIANGLES)
      rast.gl_color4f_thunk(1.0_f32, 0.2509804_f32, 0.0_f32, 1.0_f32)
      rast.gl_vertex2f_thunk(0.0_f32, 0.8_f32)
      rast.gl_vertex2f_thunk(0.8_f32, -0.8_f32)
      rast.gl_vertex2f_thunk(-0.8_f32, -0.8_f32)
      expect(rast.finish_immediate_primitive!).to_eq(3_u32)
      rast.destroy_gpu_state!
    end

    # Compile real GLSL 4.60 Core VS + FS via helios-shader-compiler -> Logical SPIR-V 1.5!
    vs_src = "#version 460 core\nlayout(location=0) out vec3 v_col;\nvoid main(){\n  vec2 p = vec2(0.0, 0.0);\n  vec3 c = vec3(1.0, 0.0, 0.0);\n  if (gl_VertexID == 0) { p = vec2(-1.0, -1.0); c = vec3(1.0, 0.0, 0.0); }\n  else if (gl_VertexID == 1) { p = vec2(1.0, -1.0); c = vec3(0.0, 1.0, 0.0); }\n  else { p = vec2(-1.0, 1.0); c = vec3(0.0, 0.0, 1.0); }\n  gl_Position = vec4(p, 0.0, 1.0);\n  v_col = c;\n}\n"
    fs_src = "#version 460 core\nlayout(location=0) in vec3 v_col;\nlayout(location=0) out vec4 o_col;\nvoid main(){ o_col = vec4(v_col, 1.0); }\n"
    trusted(reason: "compile real GLSL 4.60 Core VS and FS to Logical SPIR-V 1.5") do
      vs_spv = shb.compile_glsl_to_spirv(vs_src.as_ptr, vs_src.byte_len.to_u64, 0x8B31_u32)
      fs_spv = shb.compile_glsl_to_spirv(fs_src.as_ptr, fs_src.byte_len.to_u64, 0x8B30_u32)
      expect(vs_spv.ok).to_eq(true)
      expect(fs_spv.ok).to_eq(true)
      expect(vs_spv.byte_len >= 100_u64).to_eq(true)
      expect(fs_spv.byte_len >= 100_u64).to_eq(true)
      expect(Mem.volatile_read_u32(vs_spv.ptr)).to_eq(0x07230203_u32)
      expect(Mem.volatile_read_u32(fs_spv.ptr)).to_eq(0x07230203_u32)
      shb.free_compiled_spirv!(vs_spv.ptr, vs_spv.byte_len)
      shb.free_compiled_spirv!(fs_spv.ptr, fs_spv.byte_len)
    end
  end

  it "covers regressions: WGL context validation, sub-viewport preservation, strip triangulation, GL strings, pbuffers & DX interop locking" do
    # 1. WGL context validation: major==0 rejected, unshared contexts get distinct share_group_id, delete_pending rejected by make_current!
    mut st = wgl.WglIcdState.init
    expect(st.create_context!(0x1000_u64, 0_i32, 0_u8, 0_u8, false, true, false, 0_u32)).to_eq(0_u32)
    c1 = st.create_context!(0x1000_u64, 0_i32, 4_u8, 6_u8, false, true, false, 0_u32)
    c2 = st.create_context!(0x1000_u64, 0_i32, 4_u8, 6_u8, false, true, false, 0_u32)
    expect(c1).to_eq(1_u32)
    expect(c2).to_eq(2_u32)
    expect(st.contexts[0].core_state.share_group_id != st.contexts[1].core_state.share_group_id).to_eq(true)
    expect(st.make_current!(c1, 0x1000_u64, 0x1000_u64)).to_eq(true)
    expect(st.delete_context!(c1)).to_eq(true)
    expect(st.make_current!(c1, 0x1000_u64, 0x1000_u64)).to_eq(false)
    expect(st.release_context!(c1)).to_eq(true)

    # 2. Sub-viewport must NOT shrink an existing larger surface; TRIANGLE_STRIP & QUAD_STRIP triangulation
    trusted(reason: "verify sub-viewport preservation and strip triangulation") do
      rast.destroy_gpu_state!
      rast.gl_viewport_thunk(0_i32, 0_i32, 640_i32, 480_i32)
      rast.gl_viewport_thunk(10_i32, 20_i32, 100_i32, 80_i32)
      mut sw: UInt32 = 0_u32; mut sh: UInt32 = 0_u32
      mut vx: UInt32 = 0_u32; mut vy: UInt32 = 0_u32; mut vw: UInt32 = 0_u32; mut vh: UInt32 = 0_u32
      rast.read_viewport_dims(Mem.addr_of(sw), Mem.addr_of(sh), Mem.addr_of(vx), Mem.addr_of(vy), Mem.addr_of(vw), Mem.addr_of(vh))
      expect(sw).to_eq(640_u32)
      expect(sh).to_eq(480_u32)
      expect(vx).to_eq(10_u32)
      expect(vy).to_eq(20_u32)
      expect(vw).to_eq(100_u32)
      expect(vh).to_eq(80_u32)

      # GL_TRIANGLE_STRIP with 4 verts -> 2 triangles (6 verts)
      rast.gl_begin_thunk(gl.GL_TRIANGLE_STRIP)
      rast.gl_vertex2f_thunk(-1.0_f32, -1.0_f32)
      rast.gl_vertex2f_thunk(1.0_f32, -1.0_f32)
      rast.gl_vertex2f_thunk(-1.0_f32, 1.0_f32)
      rast.gl_vertex2f_thunk(1.0_f32, 1.0_f32)
      expect(rast.finish_immediate_primitive!).to_eq(6_u32)

      # GL_QUAD_STRIP with 6 verts -> 2 quads -> 4 triangles (12 verts)
      rast.gl_begin_thunk(gl.GL_QUAD_STRIP)
      rast.gl_vertex2f_thunk(-1.0_f32, -1.0_f32)
      rast.gl_vertex2f_thunk(-1.0_f32, 1.0_f32)
      rast.gl_vertex2f_thunk(0.0_f32, -1.0_f32)
      rast.gl_vertex2f_thunk(0.0_f32, 1.0_f32)
      rast.gl_vertex2f_thunk(1.0_f32, -1.0_f32)
      rast.gl_vertex2f_thunk(1.0_f32, 1.0_f32)
      expect(rast.finish_immediate_primitive!).to_eq(12_u32)
      rast.destroy_gpu_state!
    end

    # 3. glGetString(GL_EXTENSIONS) returns GL_* (not WGL_*), invalid enum returns NULL
    trusted(reason: "verify glGetString, pbuffer dimensions, and WGL_NV_DX_interop2 lock tracking") do
      ext_p = dwgl.gl_get_string_thunk(gl.GL_EXTENSIONS)
      expect(Ffi.null?(ext_p)).to_eq(false)
      # Must start with "GL_" ('G'=0x47, 'L'=0x4C, '_'=0x5F), never "WGL_"
      expect(Mem.volatile_read_u8(ext_p)).to_eq(0x47_u8)
      expect(Mem.volatile_read_u8(Ffi.ptr_add(ext_p, 1))).to_eq(0x4C_u8)
      expect(Mem.volatile_read_u8(Ffi.ptr_add(ext_p, 2))).to_eq(0x5F_u8)
      expect(Ffi.null?(dwgl.gl_get_string_thunk(0xDEADBEEF_u32))).to_eq(true)

      # Pbuffer real dimensions
      pb = dwgl.wgl_create_pbuffer_arb(Ffi.ptr_add(Ffi.null, 1), 2_i32, 640_i32, 360_i32, Ffi.null)
      expect(Ffi.null?(pb)).to_eq(false)
      mut qv: UInt32 = 0_u32
      expect(dwgl.wgl_query_pbuffer_arb(pb, gl.WGL_PBUFFER_WIDTH_ARB, Mem.addr_of(qv))).to_eq(1_i32)
      expect(qv).to_eq(640_u32)
      expect(dwgl.wgl_query_pbuffer_arb(pb, gl.WGL_PBUFFER_HEIGHT_ARB, Mem.addr_of(qv))).to_eq(1_i32)
      expect(qv).to_eq(360_u32)
      expect(dwgl.wgl_destroy_pbuffer_arb(pb)).to_eq(1_i32)
      expect(dwgl.wgl_query_pbuffer_arb(pb, gl.WGL_PBUFFER_WIDTH_ARB, Mem.addr_of(qv))).to_eq(0_i32)

      # WGL_NV_DX_interop2 lock/unlock state machine
      dx_dev = dwgl.wgl_dx_open_device_nv(Ffi.ptr_add(Ffi.null, 0x100))
      expect(Ffi.null?(dx_dev)).to_eq(false)
      dx_obj = dwgl.wgl_dx_register_object_nv(dx_dev, Ffi.ptr_add(Ffi.null, 0x200), 7_u32, gl.GL_TEXTURE_2D, gl.WGL_ACCESS_READ_WRITE_NV)
      expect(Ffi.null?(dx_obj)).to_eq(false)
      mut objs_arr: FixedArray[RawPtr, 2] = FixedArray.filled(dx_obj)
      # Unlock while unlocked rejected
      expect(dwgl.wgl_dx_unlock_objects_nv(dx_dev, 1_i32, Mem.addr_of(objs_arr))).to_eq(0_i32)
      # Duplicate handle in single lock call rejected
      expect(dwgl.wgl_dx_lock_objects_nv(dx_dev, 2_i32, Mem.addr_of(objs_arr))).to_eq(0_i32)
      # Lock succeeds, double-lock & unregister-while-locked rejected
      expect(dwgl.wgl_dx_lock_objects_nv(dx_dev, 1_i32, Mem.addr_of(objs_arr))).to_eq(1_i32)
      expect(dwgl.wgl_dx_lock_objects_nv(dx_dev, 1_i32, Mem.addr_of(objs_arr))).to_eq(0_i32)
      expect(dwgl.wgl_dx_unregister_object_nv(dx_dev, dx_obj)).to_eq(0_i32)
      # Unlock then unregister & close succeeds
      expect(dwgl.wgl_dx_unlock_objects_nv(dx_dev, 1_i32, Mem.addr_of(objs_arr))).to_eq(1_i32)
      expect(dwgl.wgl_dx_unregister_object_nv(dx_dev, dx_obj)).to_eq(1_i32)
      expect(dwgl.wgl_dx_close_device_nv(dx_dev)).to_eq(1_i32)
    end
  end
end
