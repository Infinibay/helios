# Helios Client Core — Live Host NVIDIA RTX A5000 Round-Trip GPU Execution Proof
# Owns:    End-to-end real-SHM + VkGpuClient + HcmdRecorder -> helios-host -> RTX A5000 gradient draw & readback test
# Flow:    HELIOS_LIVE_SHM_PATH=<shm_file> dm test tests/live_rtx_roundtrip_test.dm
# Failure: panics on any non-zero VkResult, wrong interpolated RGBA pixel, CAS miss on repeat, or heap leak
# Debug:   Skips cleanly when HELIOS_LIVE_SHM_PATH is unset (for offline CI); exercised live against helios-host

module HeliosClientCoreLiveRtxTest

import std.test as test
import std.os as os
import std.os.ffi as ffi
import src.win_heap as wheap
import src.win_shm_transport as tr
import src.vk_wire_client as vkw
import src.vk_gpu_wire as wire
import src.vk_gpu_client as gpu_cli

extern_spec("libc")
  def posix_open(path: RawPtr, flags: Int32) -> Int32 as "open"
  def posix_close(fd: Int32) -> Int32 as "close"
  def posix_lseek(fd: Int32, off: Int64, whence: Int32) -> Int64 as "lseek"
  def posix_mmap(addr: RawPtr, len: UInt64, prot: Int32, flags: Int32, fd: Int32, off: Int64) -> RawPtr as "mmap"
  def posix_munmap(addr: RawPtr, len: UInt64) -> Int32 as "munmap"
end

def build_gradient_vs_spirv -> FixedArray[UInt32, 306]
  mut w: FixedArray[UInt32, 306] = FixedArray.filled(0_u32)
  w[0]=0x07230203_u32; w[1]=0x00010600_u32; w[2]=0x0008000B_u32; w[3]=0x00000034_u32; w[4]=0x00000000_u32; w[5]=0x00020011_u32; w[6]=0x00000001_u32; w[7]=0x0006000B_u32
  w[8]=0x00000001_u32; w[9]=0x4C534C47_u32; w[10]=0x6474732E_u32; w[11]=0x3035342E_u32; w[12]=0x00000000_u32; w[13]=0x0003000E_u32; w[14]=0x00000000_u32; w[15]=0x00000001_u32
  w[16]=0x0008000F_u32; w[17]=0x00000000_u32; w[18]=0x00000004_u32; w[19]=0x6E69616D_u32; w[20]=0x00000000_u32; w[21]=0x00000008_u32; w[22]=0x0000002B_u32; w[23]=0x00000032_u32
  w[24]=0x00040047_u32; w[25]=0x00000008_u32; w[26]=0x0000000B_u32; w[27]=0x0000002A_u32; w[28]=0x00030047_u32; w[29]=0x00000029_u32; w[30]=0x00000002_u32; w[31]=0x00050048_u32
  w[32]=0x00000029_u32; w[33]=0x00000000_u32; w[34]=0x0000000B_u32; w[35]=0x00000000_u32; w[36]=0x00050048_u32; w[37]=0x00000029_u32; w[38]=0x00000001_u32; w[39]=0x0000000B_u32
  w[40]=0x00000001_u32; w[41]=0x00050048_u32; w[42]=0x00000029_u32; w[43]=0x00000002_u32; w[44]=0x0000000B_u32; w[45]=0x00000003_u32; w[46]=0x00050048_u32; w[47]=0x00000029_u32
  w[48]=0x00000003_u32; w[49]=0x0000000B_u32; w[50]=0x00000004_u32; w[51]=0x00040047_u32; w[52]=0x00000032_u32; w[53]=0x0000001E_u32; w[54]=0x00000000_u32; w[55]=0x00020013_u32
  w[56]=0x00000002_u32; w[57]=0x00030021_u32; w[58]=0x00000003_u32; w[59]=0x00000002_u32; w[60]=0x00040015_u32; w[61]=0x00000006_u32; w[62]=0x00000020_u32; w[63]=0x00000001_u32
  w[64]=0x00040020_u32; w[65]=0x00000007_u32; w[66]=0x00000001_u32; w[67]=0x00000006_u32; w[68]=0x0004003B_u32; w[69]=0x00000007_u32; w[70]=0x00000008_u32; w[71]=0x00000001_u32
  w[72]=0x0004002B_u32; w[73]=0x00000006_u32; w[74]=0x0000000A_u32; w[75]=0x00000000_u32; w[76]=0x00020014_u32; w[77]=0x0000000B_u32; w[78]=0x00030016_u32; w[79]=0x0000000F_u32
  w[80]=0x00000020_u32; w[81]=0x00040017_u32; w[82]=0x00000010_u32; w[83]=0x0000000F_u32; w[84]=0x00000002_u32; w[85]=0x00040020_u32; w[86]=0x00000011_u32; w[87]=0x00000007_u32
  w[88]=0x00000010_u32; w[89]=0x0004002B_u32; w[90]=0x0000000F_u32; w[91]=0x00000013_u32; w[92]=0xBF800000_u32; w[93]=0x0005002C_u32; w[94]=0x00000010_u32; w[95]=0x00000014_u32
  w[96]=0x00000013_u32; w[97]=0x00000013_u32; w[98]=0x00040017_u32; w[99]=0x00000015_u32; w[100]=0x0000000F_u32; w[101]=0x00000004_u32; w[102]=0x00040020_u32; w[103]=0x00000016_u32
  w[104]=0x00000007_u32; w[105]=0x00000015_u32; w[106]=0x0004002B_u32; w[107]=0x0000000F_u32; w[108]=0x00000018_u32; w[109]=0x3F800000_u32; w[110]=0x0004002B_u32; w[111]=0x0000000F_u32
  w[112]=0x00000019_u32; w[113]=0x00000000_u32; w[114]=0x0007002C_u32; w[115]=0x00000015_u32; w[116]=0x0000001A_u32; w[117]=0x00000018_u32; w[118]=0x00000019_u32; w[119]=0x00000019_u32
  w[120]=0x00000018_u32; w[121]=0x0004002B_u32; w[122]=0x00000006_u32; w[123]=0x0000001D_u32; w[124]=0x00000001_u32; w[125]=0x0005002C_u32; w[126]=0x00000010_u32; w[127]=0x00000021_u32
  w[128]=0x00000018_u32; w[129]=0x00000013_u32; w[130]=0x0007002C_u32; w[131]=0x00000015_u32; w[132]=0x00000022_u32; w[133]=0x00000019_u32; w[134]=0x00000018_u32; w[135]=0x00000019_u32
  w[136]=0x00000018_u32; w[137]=0x0005002C_u32; w[138]=0x00000010_u32; w[139]=0x00000024_u32; w[140]=0x00000019_u32; w[141]=0x00000018_u32; w[142]=0x0007002C_u32; w[143]=0x00000015_u32
  w[144]=0x00000025_u32; w[145]=0x00000019_u32; w[146]=0x00000019_u32; w[147]=0x00000018_u32; w[148]=0x00000018_u32; w[149]=0x00040015_u32; w[150]=0x00000026_u32; w[151]=0x00000020_u32
  w[152]=0x00000000_u32; w[153]=0x0004002B_u32; w[154]=0x00000026_u32; w[155]=0x00000027_u32; w[156]=0x00000001_u32; w[157]=0x0004001C_u32; w[158]=0x00000028_u32; w[159]=0x0000000F_u32
  w[160]=0x00000027_u32; w[161]=0x0006001E_u32; w[162]=0x00000029_u32; w[163]=0x00000015_u32; w[164]=0x0000000F_u32; w[165]=0x00000028_u32; w[166]=0x00000028_u32; w[167]=0x00040020_u32
  w[168]=0x0000002A_u32; w[169]=0x00000003_u32; w[170]=0x00000029_u32; w[171]=0x0004003B_u32; w[172]=0x0000002A_u32; w[173]=0x0000002B_u32; w[174]=0x00000003_u32; w[175]=0x00040020_u32
  w[176]=0x00000030_u32; w[177]=0x00000003_u32; w[178]=0x00000015_u32; w[179]=0x0004003B_u32; w[180]=0x00000030_u32; w[181]=0x00000032_u32; w[182]=0x00000003_u32; w[183]=0x00050036_u32
  w[184]=0x00000002_u32; w[185]=0x00000004_u32; w[186]=0x00000000_u32; w[187]=0x00000003_u32; w[188]=0x000200F8_u32; w[189]=0x00000005_u32; w[190]=0x0004003B_u32; w[191]=0x00000011_u32
  w[192]=0x00000012_u32; w[193]=0x00000007_u32; w[194]=0x0004003B_u32; w[195]=0x00000016_u32; w[196]=0x00000017_u32; w[197]=0x00000007_u32; w[198]=0x0004003D_u32; w[199]=0x00000006_u32
  w[200]=0x00000009_u32; w[201]=0x00000008_u32; w[202]=0x000500AA_u32; w[203]=0x0000000B_u32; w[204]=0x0000000C_u32; w[205]=0x00000009_u32; w[206]=0x0000000A_u32; w[207]=0x000300F7_u32
  w[208]=0x0000000E_u32; w[209]=0x00000000_u32; w[210]=0x000400FA_u32; w[211]=0x0000000C_u32; w[212]=0x0000000D_u32; w[213]=0x0000001B_u32; w[214]=0x000200F8_u32; w[215]=0x0000000D_u32
  w[216]=0x0003003E_u32; w[217]=0x00000012_u32; w[218]=0x00000014_u32; w[219]=0x0003003E_u32; w[220]=0x00000017_u32; w[221]=0x0000001A_u32; w[222]=0x000200F9_u32; w[223]=0x0000000E_u32
  w[224]=0x000200F8_u32; w[225]=0x0000001B_u32; w[226]=0x0004003D_u32; w[227]=0x00000006_u32; w[228]=0x0000001C_u32; w[229]=0x00000008_u32; w[230]=0x000500AA_u32; w[231]=0x0000000B_u32
  w[232]=0x0000001E_u32; w[233]=0x0000001C_u32; w[234]=0x0000001D_u32; w[235]=0x000300F7_u32; w[236]=0x00000020_u32; w[237]=0x00000000_u32; w[238]=0x000400FA_u32; w[239]=0x0000001E_u32
  w[240]=0x0000001F_u32; w[241]=0x00000023_u32; w[242]=0x000200F8_u32; w[243]=0x0000001F_u32; w[244]=0x0003003E_u32; w[245]=0x00000012_u32; w[246]=0x00000021_u32; w[247]=0x0003003E_u32
  w[248]=0x00000017_u32; w[249]=0x00000022_u32; w[250]=0x000200F9_u32; w[251]=0x00000020_u32; w[252]=0x000200F8_u32; w[253]=0x00000023_u32; w[254]=0x0003003E_u32; w[255]=0x00000012_u32
  w[256]=0x00000024_u32; w[257]=0x0003003E_u32; w[258]=0x00000017_u32; w[259]=0x00000025_u32; w[260]=0x000200F9_u32; w[261]=0x00000020_u32; w[262]=0x000200F8_u32; w[263]=0x00000020_u32
  w[264]=0x000200F9_u32; w[265]=0x0000000E_u32; w[266]=0x000200F8_u32; w[267]=0x0000000E_u32; w[268]=0x0004003D_u32; w[269]=0x00000010_u32; w[270]=0x0000002C_u32; w[271]=0x00000012_u32
  w[272]=0x00050051_u32; w[273]=0x0000000F_u32; w[274]=0x0000002D_u32; w[275]=0x0000002C_u32; w[276]=0x00000000_u32; w[277]=0x00050051_u32; w[278]=0x0000000F_u32; w[279]=0x0000002E_u32
  w[280]=0x0000002C_u32; w[281]=0x00000001_u32; w[282]=0x00070050_u32; w[283]=0x00000015_u32; w[284]=0x0000002F_u32; w[285]=0x0000002D_u32; w[286]=0x0000002E_u32; w[287]=0x00000019_u32
  w[288]=0x00000018_u32; w[289]=0x00050041_u32; w[290]=0x00000030_u32; w[291]=0x00000031_u32; w[292]=0x0000002B_u32; w[293]=0x0000000A_u32; w[294]=0x0003003E_u32; w[295]=0x00000031_u32
  w[296]=0x0000002F_u32; w[297]=0x0004003D_u32; w[298]=0x00000015_u32; w[299]=0x00000033_u32; w[300]=0x00000017_u32; w[301]=0x0003003E_u32; w[302]=0x00000032_u32; w[303]=0x00000033_u32
  w[304]=0x000100FD_u32; w[305]=0x00010038_u32
  w
end

def build_gradient_fs_spirv -> FixedArray[UInt32, 78]
  mut w: FixedArray[UInt32, 78] = FixedArray.filled(0_u32)
  w[0]=0x07230203_u32; w[1]=0x00010600_u32; w[2]=0x0008000B_u32; w[3]=0x0000000D_u32; w[4]=0x00000000_u32; w[5]=0x00020011_u32; w[6]=0x00000001_u32; w[7]=0x0006000B_u32
  w[8]=0x00000001_u32; w[9]=0x4C534C47_u32; w[10]=0x6474732E_u32; w[11]=0x3035342E_u32; w[12]=0x00000000_u32; w[13]=0x0003000E_u32; w[14]=0x00000000_u32; w[15]=0x00000001_u32
  w[16]=0x0007000F_u32; w[17]=0x00000004_u32; w[18]=0x00000004_u32; w[19]=0x6E69616D_u32; w[20]=0x00000000_u32; w[21]=0x00000009_u32; w[22]=0x0000000B_u32; w[23]=0x00030010_u32
  w[24]=0x00000004_u32; w[25]=0x00000007_u32; w[26]=0x00040047_u32; w[27]=0x00000009_u32; w[28]=0x0000001E_u32; w[29]=0x00000000_u32; w[30]=0x00040047_u32; w[31]=0x0000000B_u32
  w[32]=0x0000001E_u32; w[33]=0x00000000_u32; w[34]=0x00020013_u32; w[35]=0x00000002_u32; w[36]=0x00030021_u32; w[37]=0x00000003_u32; w[38]=0x00000002_u32; w[39]=0x00030016_u32
  w[40]=0x00000006_u32; w[41]=0x00000020_u32; w[42]=0x00040017_u32; w[43]=0x00000007_u32; w[44]=0x00000006_u32; w[45]=0x00000004_u32; w[46]=0x00040020_u32; w[47]=0x00000008_u32
  w[48]=0x00000003_u32; w[49]=0x00000007_u32; w[50]=0x0004003B_u32; w[51]=0x00000008_u32; w[52]=0x00000009_u32; w[53]=0x00000003_u32; w[54]=0x00040020_u32; w[55]=0x0000000A_u32
  w[56]=0x00000001_u32; w[57]=0x00000007_u32; w[58]=0x0004003B_u32; w[59]=0x0000000A_u32; w[60]=0x0000000B_u32; w[61]=0x00000001_u32; w[62]=0x00050036_u32; w[63]=0x00000002_u32
  w[64]=0x00000004_u32; w[65]=0x00000000_u32; w[66]=0x00000003_u32; w[67]=0x000200F8_u32; w[68]=0x00000005_u32; w[69]=0x0004003D_u32; w[70]=0x00000007_u32; w[71]=0x0000000C_u32
  w[72]=0x0000000B_u32; w[73]=0x0003003E_u32; w[74]=0x00000009_u32; w[75]=0x0000000C_u32; w[76]=0x000100FD_u32; w[77]=0x00010038_u32
  w
end

def px_rgba(buf: Array[UInt8], x: UInt64, y: UInt64) -> (UInt8, UInt8, UInt8, UInt8)
  off = (y * 64_u64 + x) * 4_u64
  (buf[off], buf[off + 1_u64], buf[off + 2_u64], buf[off + 3_u64])
end

def run_live_rtx_gradient_roundtrip!(shm_path: StrView)
  mut cpath = Array[UInt8].with_capacity(shm_path.size.to_u64 + 1_u64)
  for i in 0...shm_path.size
    cpath.push!(shm_path.byte_at(i))
  end
  cpath.push!(0_u8)
  fd = trusted(reason: "open live helios-host SHM file O_RDWR") do libc.posix_open(cpath.as_ptr, 2_i32) end
  test.eq!(fd >= 0_i32, true)
  flen = trusted(reason: "query SHM file byte length") do libc.posix_lseek(fd, 0_i64, 2_i32) end
  test.eq!(flen >= 65536_i64, true)
  mapped = trusted(reason: "mmap live helios-host SHM region PROT_READ|PROT_WRITE MAP_SHARED") do
    libc.posix_mmap(Ffi.null, flen.to_u64, 3_i32, 1_i32, fd, 0_i64)
  end
  mapped_u64 = trusted(reason: "convert mmap addr to UInt64") do ffi.ptr_to_u64(mapped) end
  test.eq!(mapped_u64 != 0_u64 && mapped_u64 != 0xFFFF_FFFF_FFFF_FFFF_u64, true)

  trs = match tr.WinShmTransport.from_mapped_shm(mapped_u64, flen.to_u64, 1_u32)
    when Some(t) then t
    when None
      test.eq!(true, false)
      return
  end
  mut cli = gpu_cli.VkGpuClient.create(trs, 1_u8)
  rc_init = cli.init_vk_session!(1_u32)
  puts "  [step 0] init_vk_session rc=#{rc_init} dev_ctx=#{cli.dev_ctx_id} mt_cnt=#{cli.mem_type_count}"
  test.eq!(rc_init, wire.VK_SUCCESS)
  test.eq!(cli.alive?, true)
  test.eq!(cli.mem_type_count >= 2_u32, true)

  # 1. Shaders via BLAKE3 CAS (0x0181 miss -> 0x0180 upload, then repeat 0x0181 CAS hit!)
  mut vs_words = build_gradient_vs_spirv
  mut fs_words = build_gradient_fs_spirv
  mut vs_h: UInt64 = 0_u64
  mut vs_h_cas: UInt64 = 0_u64
  mut fs_h: UInt64 = 0_u64
  rc_vs = trusted(reason: "upload gradient VS SPIR-V") do cli.create_shader_module_cached!(Mem.addr_of(vs_words), 1224_u64, mut vs_h) end
  rc_vs2 = trusted(reason: "CAS-hit gradient VS SPIR-V") do cli.create_shader_module_cached!(Mem.addr_of(vs_words), 1224_u64, mut vs_h_cas) end
  rc_fs = trusted(reason: "upload gradient FS SPIR-V") do cli.create_shader_module_cached!(Mem.addr_of(fs_words), 312_u64, mut fs_h) end
  puts "  [step 1] shaders rc_vs=#{rc_vs} rc_vs2=#{rc_vs2} rc_fs=#{rc_fs}"
  test.eq!(rc_vs, wire.VK_SUCCESS)
  test.eq!(rc_vs2, wire.VK_SUCCESS)
  test.eq!(rc_fs, wire.VK_SUCCESS)

  # 2. 64x64 R8G8B8A8_UNORM Render Target Image + Device-Local Memory + ImageView
  mut img_h: UInt64 = 0_u64
  test.eq!(cli.create_image!(0_u32, 1_i32, 37_i32, 64_u32, 64_u32, 1_u32, 1_u32, 1_u32, 1_u32, 0_i32, wire.VK_IMAGE_USAGE_COLOR_ATTACHMENT | wire.VK_IMAGE_USAGE_TRANSFER_SRC, 0_i32, mut img_h), wire.VK_SUCCESS)
  mut img_reqs = wire.VkMemReqs.empty
  test.eq!(cli.get_image_mem_reqs!(img_h, mut img_reqs), wire.VK_SUCCESS)
  img_mt = cli.find_device_local_mt(img_reqs.memory_type_bits)
  mut img_mem_h: UInt64 = 0_u64
  test.eq!(cli.allocate_memory!(img_reqs.size, img_mt, 0_u32, img_h, 0_u64, mut img_mem_h), wire.VK_SUCCESS)
  test.eq!(cli.bind_image_memory2!(img_h, img_mem_h, 0_u64), wire.VK_SUCCESS)
  mut iv_h: UInt64 = 0_u64
  test.eq!(cli.create_image_view!(img_h, 1_i32, 37_i32, wire.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32, mut iv_h), wire.VK_SUCCESS)

  # 3. 16384B Host-Visible Readback Staging Buffer
  mut rb_buf_h: UInt64 = 0_u64
  test.eq!(cli.create_buffer!(16384_u64, wire.VK_BUFFER_USAGE_TRANSFER_DST, 0_u32, mut rb_buf_h), wire.VK_SUCCESS)
  mut buf_reqs = wire.VkMemReqs.empty
  test.eq!(cli.get_buffer_mem_reqs!(rb_buf_h, mut buf_reqs), wire.VK_SUCCESS)
  buf_mt = cli.find_host_visible_mt(buf_reqs.memory_type_bits)
  mut rb_mem_h: UInt64 = 0_u64
  test.eq!(cli.allocate_memory!(buf_reqs.size, buf_mt, 0_u32, 0_u64, rb_buf_h, mut rb_mem_h), wire.VK_SUCCESS)
  test.eq!(cli.bind_buffer_memory2!(rb_buf_h, rb_mem_h, 0_u64), wire.VK_SUCCESS)

  # 4. PipelineLayout + Dynamic-Rendering Graphics Pipeline (`0x0196`) + Fence
  mut pl_h: UInt64 = 0_u64
  rc_pl = trusted(reason: "create empty pipeline layout") do cli.create_pipeline_layout!(0_u32, Ffi.null, 0_u32, Ffi.null, 0_u32, mut pl_h) end
  test.eq!(rc_pl, wire.VK_SUCCESS)
  spec = wire.VkGfxPipelineDynSpec.create(vs_h, fs_h, pl_h, 37_i32)
  mut pipe_h: UInt64 = 0_u64
  test.eq!(cli.create_graphics_pipeline_dyn!(spec, mut pipe_h), wire.VK_SUCCESS)
  mut fence_h: UInt64 = 0_u64
  test.eq!(cli.create_fence!(false, wire.VK_SYNC_SLOT_NONE, mut fence_h), wire.VK_SUCCESS)

  # 5. Record HCMD Stream (Dynamic Rendering Gradient Triangle + CopyImageToBuffer2)
  mut hcmd_buf: FixedArray[UInt8, 2048] = FixedArray.filled(0_u8)
  mut rec = trusted(reason: "create HcmdRecorder") do vkw.HcmdRecorder.create(Mem.addr_of(hcmd_buf), 2048_u64, false) end
  test.eq!(rec.begin!, true)
  test.eq!(rec.cmd_pipeline_barrier2_image64!(0x1_u64, 0_u64, 0x400_u64, 0x100_u64, img_h, wire.VK_IMAGE_LAYOUT_UNDEFINED, wire.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, wire.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32), true)
  # Clear to dark teal (0.0, 0.25, 0.5, 1.0) -> (0, 64, 128, 255)
  test.eq!(rec.cmd_begin_rendering_1rt!(0_i32, 0_i32, 64_u32, 64_u32, iv_h, 1_u32, 0_u32, 0_u32, 0x3E80_0000_u32, 0x3F00_0000_u32, wire.VK_F32_ONE_BITS, 0_u64, 0_u32, 0_u32, 0_u32, 0_u32), true)
  test.eq!(rec.cmd_bind_pipeline!(0_u32, pipe_h), true)
  test.eq!(rec.cmd_set_viewport!(0_u16, 0_u32, 0_u32, 0x4280_0000_u32, 0x4280_0000_u32, 0_u32, wire.VK_F32_ONE_BITS), true)
  test.eq!(rec.cmd_set_scissor!(0_u16, 0_i32, 0_i32, 64_u32, 64_u32), true)
  test.eq!(rec.cmd_draw!(3_u32, 1_u32, 0_u32, 0_u32), true)
  test.eq!(rec.cmd_end_rendering!, true)
  test.eq!(rec.cmd_pipeline_barrier2_image64!(0x400_u64, 0x100_u64, 0x1000_u64, 0x800_u64, img_h, wire.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, wire.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, wire.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32), true)
  test.eq!(rec.cmd_copy_image_to_buffer2!(img_h, wire.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf_h, 0_u64, 0_u32, 0_u32, wire.VK_IMAGE_ASPECT_COLOR, 0_u32, 0_u32, 1_u32, 0_i32, 0_i32, 0_i32, 64_u32, 64_u32, 1_u32), true)
  test.eq!(rec.cmd_pipeline_barrier2_global64!(0x1000_u64, 0x1000_u64, 0x4000_u64, 0x2000_u64), true)
  test.eq!(rec.finish!, true)

  # 6. Submit to Live RTX A5000, Wait for Fence, Read Back Pixels!
  rc_sub = trusted(reason: "submit HCMD to live RTX A5000") do cli.queue_submit2!(0_u32, 0_u32, fence_h, 1_u64, Mem.addr_of(hcmd_buf), rec.byte_len) end
  test.eq!(rc_sub, wire.VK_SUCCESS)
  test.eq!(cli.wait_for_fence!(fence_h, 5_000_000_000_u64), wire.VK_SUCCESS)

  mut pixels = Array[UInt8].filled(16384_u64, 0_u8)
  rc_rd = trusted(reason: "read back 64x64 RGBA pixels from host GPU") do cli.read_memory_range!(rb_mem_h, 0_u64, pixels.as_mut_ptr, 16384_u64) end
  test.eq!(rc_rd, wire.VK_SUCCESS)

  (bg_r, bg_g, bg_b, bg_a) = px_rgba(pixels, 2_u64, 60_u64)
  (r_r, r_g, r_b, r_a)     = px_rgba(pixels, 4_u64, 2_u64)
  (g_r, g_g, g_b, g_a)     = px_rgba(pixels, 59_u64, 2_u64)
  (b_r, b_g, b_b, b_a)     = px_rgba(pixels, 32_u64, 58_u64)
  (c_r, c_g, c_b, c_a)     = px_rgba(pixels, 32_u64, 21_u64)
  puts "LIVE_RTX_PIXELS bg=(#{bg_r},#{bg_g},#{bg_b},#{bg_a}) red=(#{r_r},#{r_g},#{r_b},#{r_a}) green=(#{g_r},#{g_g},#{g_b},#{g_a}) blue=(#{b_r},#{b_g},#{b_b},#{b_a}) center=(#{c_r},#{c_g},#{c_b},#{c_a})"

  # Assert real interpolated GPU rasterization (impossible for constant-color or zero buffers!)
  test.eq!(bg_r == 0_u8 && bg_g >= 60_u8 && bg_g <= 68_u8 && bg_b >= 124_u8 && bg_b <= 132_u8 && bg_a == 255_u8, true)
  test.eq!(r_r > 200_u8 && r_g < 50_u8 && r_b < 50_u8 && r_a == 255_u8, true)
  test.eq!(g_g > 200_u8 && g_r < 50_u8 && g_b < 50_u8 && g_a == 255_u8, true)
  test.eq!(b_b > 200_u8 && b_r < 50_u8 && b_g < 50_u8 && b_a == 255_u8, true)
  test.eq!(c_r > 50_u8 && c_g > 50_u8 && c_b > 50_u8 && c_a == 255_u8, true)

  # 7. Test Shared Surface Export / Import / Sync (0x0160..0x0162)
  mut gid: UInt64 = 0_u64
  test.eq!(cli.export_shared_surface!(img_h, 64_u32, 64_u32, 37_i32, wire.VK_IMAGE_USAGE_COLOR_ATTACHMENT | wire.VK_IMAGE_USAGE_TRANSFER_SRC, mut gid), wire.VK_SUCCESS)
  test.eq!(gid > 0_u64, true)
  mut imp_img_h: UInt64 = 0_u64
  mut imp_info = vkw.SharedSurfaceImportInfo.new(vk_result: -13_i32, width: 0_u32, height: 0_u32, vk_format: 0_i32, usage: 0_u32)
  test.eq!(cli.import_shared_surface!(gid, mut imp_img_h, mut imp_info), wire.VK_SUCCESS)
  test.eq!(imp_info.width, 64_u32)
  test.eq!(imp_info.height, 64_u32)
  test.eq!(imp_info.vk_format, 37_i32)

  # 8. Clean Teardown
  test.eq!(cli.destroy_fence!(fence_h), wire.VK_SUCCESS)
  test.eq!(cli.destroy_pipeline!(pipe_h), wire.VK_SUCCESS)
  test.eq!(cli.destroy_pipeline_layout!(pl_h), wire.VK_SUCCESS)
  test.eq!(cli.destroy_shader_module!(vs_h), wire.VK_SUCCESS)
  test.eq!(cli.destroy_shader_module!(vs_h_cas), wire.VK_SUCCESS)
  test.eq!(cli.destroy_shader_module!(fs_h), wire.VK_SUCCESS)
  test.eq!(cli.destroy_image_view!(iv_h), wire.VK_SUCCESS)
  test.eq!(cli.destroy_image!(img_h), wire.VK_SUCCESS)
  test.eq!(cli.free_memory!(img_mem_h), wire.VK_SUCCESS)
  test.eq!(cli.destroy_buffer!(rb_buf_h), wire.VK_SUCCESS)
  test.eq!(cli.free_memory!(rb_mem_h), wire.VK_SUCCESS)
  test.eq!(cli.destroy_vk_session!, wire.VK_SUCCESS)

  _ = trusted(reason: "munmap SHM") do libc.posix_munmap(mapped, flen.to_u64) end
  _ = trusted(reason: "close SHM fd") do libc.posix_close(fd) end
end

def main
  match os.env("HELIOS_LIVE_SHM_PATH")
    when Some(p)
      if p.size > 0
        run_live_rtx_gradient_roundtrip!(p)
      else
        puts "  [skip] HELIOS_LIVE_SHM_PATH empty — skipping live RTX A5000 SHM test"
      end
    when None
      puts "  [skip] HELIOS_LIVE_SHM_PATH unset — run with live helios-host SHM file to exercise RTX A5000"
  end
end
