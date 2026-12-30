# Helios Shader Compiler — Wave 4 (M8) Test Suite: Suite E (DXIL SM 6.0–6.6, LLVM 3.7 Bitcode,
# 4-Set Root Sig, Bindless Heap, Wave/Quad Ops & Adversarial Irreducible Multi-Entry CFG)
# Validates EVERY emitted SPIR-V binary via `/usr/bin/spirv-val --target-env vulkan1.3 --scalar-block-layout`

module Wave4M8DxilTest

import std.test as test
import std.io.fs as fs
import std.os.process as proc
import src.spirv_ops as ops
import src.shader_cache as cache
import src.binding_abi as abi
import src.dxbc_container as cont
import src.llvm_bitstream as bc
import src.dxil_container as dcont
import src.dxil_root_sig as rsig
import src.dxil_ir as ir
import src.dxil_cfg_structurize as cfg
import src.dxil_ops as dxil
import src.main as compiler
import tests.dxbc_builder_helper as b

const SUITE_E_DIR: StrView = "/home/andres/Proyects/Infinibay/helios/tests/shader-corpus/suite_e_dxil"

def run_spirv_val_e!(name: StrView, spv_bytes: Array[UInt8])
  _ = fs.mkdir_all(SUITE_E_DIR, 493_i32)
  spv_path = "#{SUITE_E_DIR}/#{name}.spv"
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

# ============================================================================
# 1. Tiny LSB-First LLVM 3.7 Bitcode Writer for End-to-End Bitstream Test (E01)
# ============================================================================

struct BitWriter
  bytes: Array[UInt8]
  cur_byte: UInt32
  bit_in_byte: UInt32
end

impl BitWriter
  def create -> BitWriter
    BitWriter.new(bytes: Array[UInt8].with_capacity(256_u64), cur_byte: 0_u32, bit_in_byte: 0_u32)
  end

  def write_bits!(val: UInt64, width: UInt32)
    k: UInt32 = 0_u32
    while k < width
      bit = ((val >> k.to_u64) & 1_u64).to_u32
      @cur_byte = @cur_byte | (bit << @bit_in_byte)
      @bit_in_byte += 1_u32
      if @bit_in_byte == 8_u32
        @bytes.push!(@cur_byte.to_u8)
        @cur_byte = 0_u32
        @bit_in_byte = 0_u32
      end
      k += 1_u32
    end
  end

  def write_vbr!(val_in: UInt64, width: UInt32)
    payload = width - 1_u32
    mask = (1_u64 << payload.to_u64) - 1_u64
    cont_bit = 1_u64 << payload.to_u64
    v = val_in
    while true
      chunk = v & mask
      v = v >> payload.to_u64
      if v == 0_u64
        write_bits!(chunk, width)
        break
      else
        write_bits!(chunk | cont_bit, width)
      end
    end
  end

  def align32!
    if @bit_in_byte > 0_u32
      @bytes.push!(@cur_byte.to_u8)
      @cur_byte = 0_u32
      @bit_in_byte = 0_u32
    end
    while (@bytes.size % 4) != 0
      @bytes.push!(0_u8)
    end
  end

  def write_unabbrev!(alen: UInt32, code: UInt32, ops: Array[UInt64])
    write_bits!(bc.ABBREV_UNABBREV_RECORD.to_u64, alen)
    write_vbr!(code.to_u64, 6_u32)
    write_vbr!(ops.size.to_u64, 6_u32)
    i: Int64 = 0
    while i < ops.size
      write_vbr!(ops[i], 6_u32)
      i += 1
    end
  end

  def enter_subblock!(outer_alen: UInt32, block_id: UInt32, inner_alen: UInt32) -> Int64
    write_bits!(bc.ABBREV_ENTER_SUBBLOCK.to_u64, outer_alen)
    write_vbr!(block_id.to_u64, 8_u32)
    write_vbr!(inner_alen.to_u64, 4_u32)
    align32!
    len_pos = @bytes.size
    write_bits!(0_u64, 32_u32) # placeholder for block length in 32-bit words
    len_pos
  end

  def exit_subblock!(inner_alen: UInt32, len_pos: Int64)
    write_bits!(bc.ABBREV_END_BLOCK.to_u64, inner_alen)
    align32!
    word_len = ((@bytes.size - (len_pos + 4)) / 4).to_u32
    @bytes[len_pos]     = (word_len & 0xFF_u32).to_u8
    @bytes[len_pos + 1] = ((word_len >> 8_u32) & 0xFF_u32).to_u8
    @bytes[len_pos + 2] = ((word_len >> 16_u32) & 0xFF_u32).to_u8
    @bytes[len_pos + 3] = ((word_len >> 24_u32) & 0xFF_u32).to_u8
  end
end

def build_test_rts0 -> Array[UInt8]
  # Serialized Root Signature v1.1 (version=2):
  #   param 0: 32BIT_CONSTANTS (4 dwords, b0 space 0) -> Push Constants (16B)
  #   param 1: Inline CBV (b1 space 0) -> Set 2 push_descriptor
  #   param 2: Descriptor Table (SRV t0..t3 space 0) -> Set 0 bindless heap
  #   1 static sampler (s0 space 0) -> Set 3 static samplers
  out = Array[UInt8].new
  # Header (24B): ver=2, num_params=3, params_off=24, num_ss=1, ss_off=108, flags=0
  cache.push_le_u32!(mut out, 2_u32)
  cache.push_le_u32!(mut out, 3_u32)
  cache.push_le_u32!(mut out, 24_u32)
  cache.push_le_u32!(mut out, 1_u32)
  cache.push_le_u32!(mut out, 108_u32)
  cache.push_le_u32!(mut out, 0_u32)
  # Params table (3 * 12B = 36B at offset 24..60):
  #   p0: RP_32BIT_CONSTANTS, vis=0, off=60 (12B -> 72)
  cache.push_le_u32!(mut out, rsig.RP_32BIT_CONSTANTS); cache.push_le_u32!(mut out, 0_u32); cache.push_le_u32!(mut out, 60_u32)
  #   p1: RP_CBV, vis=0, off=72 (8B -> 80)
  cache.push_le_u32!(mut out, rsig.RP_CBV); cache.push_le_u32!(mut out, 0_u32); cache.push_le_u32!(mut out, 72_u32)
  #   p2: RP_DESCRIPTOR_TABLE, vis=0, off=80 (8B + 24B range -> 112? let's put ss_off=112!)
  cache.push_le_u32!(mut out, rsig.RP_DESCRIPTOR_TABLE); cache.push_le_u32!(mut out, 0_u32); cache.push_le_u32!(mut out, 80_u32)
  # Fix ss_off = 112
  out[16] = 112_u8
  # p0 data at 60 (12B): b0, space 0, 4 dwords
  cache.push_le_u32!(mut out, 0_u32); cache.push_le_u32!(mut out, 0_u32); cache.push_le_u32!(mut out, 4_u32)
  # p1 data at 72 (8B): b1, space 0
  cache.push_le_u32!(mut out, 1_u32); cache.push_le_u32!(mut out, 0_u32)
  # p2 data at 80 (8B): num_ranges=1, ranges_off=88
  cache.push_le_u32!(mut out, 1_u32); cache.push_le_u32!(mut out, 88_u32)
  # range 0 at 88 (24B for v1.1): RANGE_SRV, ndesc=4, base=0, space=0, flags=0, off=0
  cache.push_le_u32!(mut out, rsig.RANGE_SRV); cache.push_le_u32!(mut out, 4_u32); cache.push_le_u32!(mut out, 0_u32)
  cache.push_le_u32!(mut out, 0_u32); cache.push_le_u32!(mut out, 0_u32); cache.push_le_u32!(mut out, 0_u32)
  # Static sampler 0 at 112 (52B): 10 dummy u32s + shader_reg=0, space=0, vis=0
  for k in 0...10
    cache.push_le_u32!(mut out, 0_u32)
  end
  cache.push_le_u32!(mut out, 0_u32); cache.push_le_u32!(mut out, 0_u32); cache.push_le_u32!(mut out, 0_u32)
  out
end

def build_test_dxil_container -> Array[UInt8]
  # Assemble real LLVM 3.7 bitcode for a PS that loads input 0, adds 0.5, stores output 0, returns!
  bw = BitWriter.create
  bw.write_bits!(bc.LLVM_BC_MAGIC.to_u64, 32_u32)
  mod_lp = bw.enter_subblock!(2_u32, bc.BLOCK_MODULE, 3_u32)

  # TYPE_BLOCK: 0=void, 1=f32, 2=i32, 3=fn()->void, 4=fn()->f32
  ty_lp = bw.enter_subblock!(3_u32, bc.BLOCK_TYPE, 3_u32)
  bw.write_unabbrev!(3_u32, ir.TYPE_CODE_VOID, [])
  bw.write_unabbrev!(3_u32, ir.TYPE_CODE_FLOAT, [])
  bw.write_unabbrev!(3_u32, ir.TYPE_CODE_INTEGER, [32_u64])
  bw.write_unabbrev!(3_u32, ir.TYPE_CODE_FUNCTION, [0_u64, 0_u64])
  bw.write_unabbrev!(3_u32, ir.TYPE_CODE_FUNCTION, [0_u64, 1_u64])
  bw.exit_subblock!(3_u32, ty_lp)

  # Declare 3 functions: val 0 = main (void), val 1 = dx.op.loadInput (f32), val 2 = dx.op.storeOutput (void)
  bw.write_unabbrev!(3_u32, ir.MODULE_CODE_FUNCTION, [3_u64])
  bw.write_unabbrev!(3_u32, ir.MODULE_CODE_FUNCTION, [4_u64])
  bw.write_unabbrev!(3_u32, ir.MODULE_CODE_FUNCTION, [3_u64])

  # Module CONSTANTS_BLOCK:
  #   val 3: i32 = 4 (DXOP_LOAD_INPUT, svbr(4)=8)
  #   val 4: i32 = 5 (DXOP_STORE_OUTPUT, svbr(5)=10)
  #   val 5: i32 = 0 (svbr(0)=0)
  #   val 6: f32 = 0.5 (0x3F000000)
  cst_lp = bw.enter_subblock!(3_u32, bc.BLOCK_CONSTANTS, 3_u32)
  bw.write_unabbrev!(3_u32, ir.CST_CODE_SETTYPE, [2_u64])
  bw.write_unabbrev!(3_u32, ir.CST_CODE_INTEGER, [8_u64])
  bw.write_unabbrev!(3_u32, ir.CST_CODE_INTEGER, [10_u64])
  bw.write_unabbrev!(3_u32, ir.CST_CODE_INTEGER, [0_u64])
  bw.write_unabbrev!(3_u32, ir.CST_CODE_SETTYPE, [1_u64])
  bw.write_unabbrev!(3_u32, ir.CST_CODE_FLOAT, [0x3F00_0000_u64])
  bw.exit_subblock!(3_u32, cst_lp)

  # FUNCTION_BLOCK (next_val_id starts at 7):
  fn_lp = bw.enter_subblock!(3_u32, bc.BLOCK_FUNCTION, 3_u32)
  bw.write_unabbrev!(3_u32, ir.FUNC_CODE_DECLAREBLOCKS, [1_u64])
  # val 7 = call dx.op.loadInput(4, 0, 0, 0) -> rel(fn1)=6, rel(c3)=4, rel(c5)=2, rel(c5)=2, rel(c5)=2
  bw.write_unabbrev!(3_u32, ir.FUNC_CODE_INST_CALL, [0_u64, 0_u64, 6_u64, 4_u64, 2_u64, 2_u64, 2_u64])
  # val 8 = fadd val7, val6(0.5) -> next_val_id=8: rel(7)=1, rel(6)=2, op=0 (ADD -> FADD)
  bw.write_unabbrev!(3_u32, ir.FUNC_CODE_INST_BINOP, [1_u64, 2_u64, 0_u64])
  # call dx.op.storeOutput(5, 0, 0, 0, val8) -> next_val_id=9: rel(fn2)=7, rel(c4)=5, rel(c5)=4, rel(c5)=4, rel(c5)=4, rel(8)=1
  bw.write_unabbrev!(3_u32, ir.FUNC_CODE_INST_CALL, [0_u64, 0_u64, 7_u64, 5_u64, 4_u64, 4_u64, 4_u64, 1_u64])
  # ret void
  bw.write_unabbrev!(3_u32, ir.FUNC_CODE_INST_RET, [])
  bw.exit_subblock!(3_u32, fn_lp)

  bw.exit_subblock!(3_u32, mod_lp)
  bc_bytes = bw.bytes

  # Wrap bitcode in 24B DxilProgramHeader
  dxil_chunk = Array[UInt8].with_capacity(24_u64 + bc_bytes.size.to_u64)
  ver_w = (abi.STAGE_PS << 16_u32) | (6_u32 << 4_u32) | 0_u32
  cache.push_le_u32!(mut dxil_chunk, ver_w)
  cache.push_le_u32!(mut dxil_chunk, (6 + bc_bytes.size / 4).to_u32)
  cache.push_le_u32!(mut dxil_chunk, dcont.DXIL_FOURCC_MAGIC)
  cache.push_le_u32!(mut dxil_chunk, 0x0100_u32) # DXIL 1.0
  cache.push_le_u32!(mut dxil_chunk, 16_u32)     # BitcodeOffset relative to DxilMagic
  cache.push_le_u32!(mut dxil_chunk, bc_bytes.size.to_u32)
  i: Int64 = 0
  while i < bc_bytes.size
    dxil_chunk.push!(bc_bytes[i])
    i += 1
  end

  b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([b.sig_elem("COLOR", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_RTS0, data: build_test_rts0),
    b.ChunkSpec.new(fourcc: cont.FOURCC_DXIL, data: take dxil_chunk)
  ])
end

def test_suite_e_dxil_shaders!
  # --------------------------------------------------------------------------
  # E01: End-to-End LLVM 3.7 Bitcode + RTS0 Root Sig v1.1 + DXIL Container
  # --------------------------------------------------------------------------
  dxil_bin = build_test_dxil_container
  e1 = match dxil.compile_dxil(dxil_bin.as_bytes, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  run_spirv_val_e!("e01_dxil_llvm37_bitcode_e2e", e1.spirv_bytes)

  # Exercise top-level cached DXIL compile API (miss -> hit + 32-byte BLAKE3 key)
  sc = cache.MemoryShaderCache.create(1048576_u64)
  e1_cached_miss = match compiler.compile_dxil_cached!(mut sc, dxil_bin.as_bytes, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(e1_cached_miss.from_cache, false)
  test.eq!(e1_cached_miss.spirv_bytes.size, e1.spirv_bytes.size)
  e1_cached_hit = match compiler.compile_dxil_cached!(mut sc, dxil_bin.as_bytes, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(e1_cached_hit.from_cache, true)
  test.eq!(e1_cached_hit.spirv_bytes.size, e1.spirv_bytes.size)
  test.eq!(cache.blake3_digest_eq?(e1_cached_miss.cache_key, e1_cached_hit.cache_key), true)
  test.eq!(cache.blake3_digest_eq?(e1_cached_miss.spirv_cas_hash, e1_cached_hit.spirv_cas_hash), true)
  test.eq!(sc.hits, 1_u64)
  test.eq!(sc.misses, 1_u64)

  # Verify RTS0 4-set mapping directly
  rts_bytes = build_test_rts0
  rs = match rsig.parse_rts0(rts_bytes.as_bytes, 0_u64, rts_bytes.size.to_u64)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(rs.push_constant_bytes, 16_u32)
  (cb_set, cb_bind) = rs.resolve_binding(rsig.RANGE_CBV, 0_u32, 1_u32)
  test.eq!(cb_set, abi.DXIL_SET_INLINE_PUSH_DESC) # Set 2 push_descriptor
  test.eq!(cb_bind, 0_u32)
  (srv_set, srv_bind) = rs.resolve_binding(rsig.RANGE_SRV, 0_u32, 2_u32)
  test.eq!(srv_set, abi.DXIL_SET_BINDLESS_RES)    # Set 0 bindless heap
  test.eq!(srv_bind, 2_u32)
  (smp_set, smp_bind) = rs.resolve_binding(rsig.RANGE_SAMPLER, 0_u32, 0_u32)
  test.eq!(smp_set, abi.DXIL_SET_STATIC_SAMPLERS) # Set 3 static samplers
  test.eq!(smp_bind, 0_u32)

  # --------------------------------------------------------------------------
  # E02: SM 6.6 Bindless Resource Heap (CreateHandleFromHeap + RawBufferLoad/Store + PushConst + Barrier)
  # --------------------------------------------------------------------------
  c2 = [
    ir.DxilConstVal.new(val_id: 1_u32, dty: ir.DTY_I32, u32_bits: 0_u32),
    ir.DxilConstVal.new(val_id: 2_u32, dty: ir.DTY_I32, u32_bits: 1_u32),
    ir.DxilConstVal.new(val_id: 3_u32, dty: ir.DTY_I32, u32_bits: 4_u32)
  ]
  bb_e2 = ir.DxilBasicBlock.new(
    bb_id: 0_u32,
    insts: [
      # val 10 = ThreadId(0)
      ir.DxilInst.new(val_id: 10_u32, kind: ir.IK_DXOP, dty: ir.DTY_I32, sub_op: dxil.DXOP_THREAD_ID, args: [0_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      # val 11 = CreateHandleFromHeap(idx=0, isSampler=0)
      ir.DxilInst.new(val_id: 11_u32, kind: ir.IK_DXOP, dty: ir.DTY_HANDLE, sub_op: dxil.DXOP_CREATE_HANDLE_FROM_HEAP, args: [0_u32, 1_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      # val 12 = CreateHandleFromHeap(idx=1, isSampler=0)
      ir.DxilInst.new(val_id: 12_u32, kind: ir.IK_DXOP, dty: ir.DTY_HANDLE, sub_op: dxil.DXOP_CREATE_HANDLE_FROM_HEAP, args: [0_u32, 2_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      # val 13 = byte_off = tid * 4
      ir.DxilInst.new(val_id: 13_u32, kind: ir.IK_BINOP, dty: ir.DTY_I32, sub_op: ir.LLVM_MUL, args: [10_u32, 3_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      # val 14 = RawBufferLoad(h11, byte_off)
      ir.DxilInst.new(val_id: 14_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_RAW_BUFFER_LOAD, args: [0_u32, 11_u32, 13_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      # val 15 = CBufferLoadLegacy(0, 0) -> PushConstant
      ir.DxilInst.new(val_id: 15_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_CBUFFER_LOAD_LEGACY, args: [0_u32, 1_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      # val 16 = fadd val14, val15
      ir.DxilInst.new(val_id: 16_u32, kind: ir.IK_BINOP, dty: ir.DTY_F32, sub_op: ir.LLVM_FADD, args: [14_u32, 15_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      # Barrier
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_DXOP, dty: ir.DTY_VOID, sub_op: dxil.DXOP_BARRIER, args: [0_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      # RawBufferStore(h12, byte_off, 0, val16)
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_DXOP, dty: ir.DTY_VOID, sub_op: dxil.DXOP_RAW_BUFFER_STORE, args: [0_u32, 12_u32, 13_u32, 1_u32, 16_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_RET, dty: ir.DTY_VOID, sub_op: 0_u32, args: [], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
    ],
    succs: []
  )
  m2 = ir.DxilModule.new(stage: abi.STAGE_CS, entry_name: "main", types: [], consts: take c2, blocks: [take bb_e2], resources: [], workgroup_x: 64_u32, workgroup_y: 1_u32, workgroup_z: 1_u32, num_values: 20_u32)
  e2 = match dxil.lower_dxil_module(m2, rsig.ParsedRootSignature.empty, [], [], ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  run_spirv_val_e!("e02_dxil_sm66_bindless_heap", e2.spirv_bytes)
  test.eq!(e2.manifest.push_constant_bytes, 128_u32)

  # --------------------------------------------------------------------------
  # E03: SM 6.0–6.5 Wave & Quad Ops (GroupNonUniform* Vulkan Subgroups)
  # --------------------------------------------------------------------------
  c3 = [
    ir.DxilConstVal.new(val_id: 1_u32, dty: ir.DTY_I32, u32_bits: 0_u32),
    ir.DxilConstVal.new(val_id: 2_u32, dty: ir.DTY_I32, u32_bits: 1_u32),
    ir.DxilConstVal.new(val_id: 3_u32, dty: ir.DTY_I32, u32_bits: 2_u32),
    ir.DxilConstVal.new(val_id: 4_u32, dty: ir.DTY_F32, u32_bits: 0x3F80_0000_u32)
  ]
  bb_e3 = ir.DxilBasicBlock.new(
    bb_id: 0_u32,
    insts: [
      ir.DxilInst.new(val_id: 10_u32, kind: ir.IK_DXOP, dty: ir.DTY_I32, sub_op: dxil.DXOP_WAVE_GET_LANE_COUNT, args: [0_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 11_u32, kind: ir.IK_DXOP, dty: ir.DTY_I32, sub_op: dxil.DXOP_WAVE_GET_LANE_INDEX, args: [0_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 12_u32, kind: ir.IK_DXOP, dty: ir.DTY_I1, sub_op: dxil.DXOP_WAVE_IS_FIRST_LANE, args: [0_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 13_u32, kind: ir.IK_DXOP, dty: ir.DTY_I1, sub_op: dxil.DXOP_WAVE_ANY_TRUE, args: [0_u32, 12_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 14_u32, kind: ir.IK_DXOP, dty: ir.DTY_I1, sub_op: dxil.DXOP_WAVE_ALL_TRUE, args: [0_u32, 13_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 15_u32, kind: ir.IK_DXOP, dty: ir.DTY_I32, sub_op: dxil.DXOP_WAVE_ACTIVE_BALLOT, args: [0_u32, 14_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 16_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_WAVE_ACTIVE_OP, args: [0_u32, 4_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 17_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_WAVE_PREFIX_OP, args: [0_u32, 16_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 18_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_WAVE_READ_LANE_FIRST, args: [0_u32, 17_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 19_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_WAVE_READ_LANE_AT, args: [0_u32, 18_u32, 11_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 20_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_QUAD_OP, args: [0_u32, 19_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 21_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_QUAD_OP, args: [0_u32, 20_u32, 2_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 22_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_QUAD_OP, args: [0_u32, 21_u32, 3_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_DXOP, dty: ir.DTY_VOID, sub_op: dxil.DXOP_STORE_OUTPUT, args: [0_u32, 1_u32, 1_u32, 1_u32, 22_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_RET, dty: ir.DTY_VOID, sub_op: 0_u32, args: [], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
    ],
    succs: []
  )
  osgn_e3 = [cont.DxbcSigElem.new(semantic_name: "SV_Target", semantic_index: 0_u32, sys_val: cont.SV_TARGET, comp_type: cont.COMP_FLOAT32, reg_idx: 0_u32, mask: 0x0F_u32, rw_mask: 0x0F_u32, stream: 0_u32, min_precision: 0_u32)]
  m3 = ir.DxilModule.new(stage: abi.STAGE_PS, entry_name: "main", types: [], consts: take c3, blocks: [take bb_e3], resources: [], workgroup_x: 1_u32, workgroup_y: 1_u32, workgroup_z: 1_u32, num_values: 25_u32)
  e3 = match dxil.lower_dxil_module(m3, rsig.ParsedRootSignature.empty, [], osgn_e3, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  run_spirv_val_e!("e03_dxil_sm60_wave_quad_ops", e3.spirv_bytes)

  # --------------------------------------------------------------------------
  # E04: DXIL PS Math + Deriv + Discard -> SPIR-V 1.6 OpDemoteToHelperInvocation
  # --------------------------------------------------------------------------
  c4 = [
    ir.DxilConstVal.new(val_id: 1_u32, dty: ir.DTY_I32, u32_bits: 0_u32),
    ir.DxilConstVal.new(val_id: 2_u32, dty: ir.DTY_F32, u32_bits: 0x3F00_0000_u32)
  ]
  bb_e4 = ir.DxilBasicBlock.new(
    bb_id: 0_u32,
    insts: [
      ir.DxilInst.new(val_id: 10_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_LOAD_INPUT, args: [0_u32, 1_u32, 1_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 11_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_FABS, args: [0_u32, 10_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 12_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_SQRT, args: [0_u32, 11_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 13_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_SIN, args: [0_u32, 12_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 14_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_DERIV_FINE_X, args: [0_u32, 13_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 15_u32, kind: ir.IK_CMP, dty: ir.DTY_I1, sub_op: ir.FCMP_OLT, args: [14_u32, 2_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_DXOP, dty: ir.DTY_VOID, sub_op: dxil.DXOP_DISCARD, args: [0_u32, 15_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 16_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_SATURATE, args: [0_u32, 13_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_DXOP, dty: ir.DTY_VOID, sub_op: dxil.DXOP_STORE_OUTPUT, args: [0_u32, 1_u32, 1_u32, 1_u32, 16_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_RET, dty: ir.DTY_VOID, sub_op: 0_u32, args: [], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
    ],
    succs: []
  )
  isgn_e4 = [cont.DxbcSigElem.new(semantic_name: "COLOR", semantic_index: 0_u32, sys_val: cont.SV_UNDEFINED, comp_type: cont.COMP_FLOAT32, reg_idx: 0_u32, mask: 0x0F_u32, rw_mask: 0x0F_u32, stream: 0_u32, min_precision: 0_u32)]
  osgn_e4 = [cont.DxbcSigElem.new(semantic_name: "SV_Target", semantic_index: 0_u32, sys_val: cont.SV_TARGET, comp_type: cont.COMP_FLOAT32, reg_idx: 0_u32, mask: 0x0F_u32, rw_mask: 0x0F_u32, stream: 0_u32, min_precision: 0_u32)]
  m4 = ir.DxilModule.new(stage: abi.STAGE_PS, entry_name: "main", types: [], consts: take c4, blocks: [take bb_e4], resources: [], workgroup_x: 1_u32, workgroup_y: 1_u32, workgroup_z: 1_u32, num_values: 20_u32)
  e4 = match dxil.lower_dxil_module(m4, rsig.ParsedRootSignature.empty, isgn_e4, osgn_e4, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(e4.spirv_words[1], ops.SPIRV_VERSION_1_6)
  run_spirv_val_e!("e04_dxil_ps_discard_demote_math", e4.spirv_bytes)

  # --------------------------------------------------------------------------
  # E05: ADVERSARIAL IRREDUCIBLE MULTI-ENTRY LOOP CFG!
  #   BB0 -> {BB1, BB2}
  #   BB1 -> {BB2}        (Phi merging BB0 and BB2!)
  #   BB2 -> {BB1, BB3}   (Phi merging BB0 and BB1! SCC {BB1, BB2} has 2 external entries -> IRREDUCIBLE!)
  #   BB3 -> Ret
  # --------------------------------------------------------------------------
  c5 = [
    ir.DxilConstVal.new(val_id: 1_u32, dty: ir.DTY_I32, u32_bits: 0_u32),
    ir.DxilConstVal.new(val_id: 2_u32, dty: ir.DTY_F32, u32_bits: 0x3F80_0000_u32), # 1.0
    ir.DxilConstVal.new(val_id: 3_u32, dty: ir.DTY_F32, u32_bits: 0x3F00_0000_u32), # 0.5
    ir.DxilConstVal.new(val_id: 4_u32, dty: ir.DTY_F32, u32_bits: 0x4080_0000_u32)  # 4.0
  ]
  bb0 = ir.DxilBasicBlock.new(
    bb_id: 0_u32,
    insts: [
      ir.DxilInst.new(val_id: 10_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_LOAD_INPUT, args: [0_u32, 1_u32, 1_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 11_u32, kind: ir.IK_CMP, dty: ir.DTY_I1, sub_op: ir.FCMP_OLT, args: [10_u32, 2_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_COND_BR, dty: ir.DTY_VOID, sub_op: 0_u32, args: [11_u32, 1_u32, 2_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
    ],
    succs: [1_u32, 2_u32]
  )
  bb1 = ir.DxilBasicBlock.new(
    bb_id: 1_u32,
    insts: [
      ir.DxilInst.new(val_id: 12_u32, kind: ir.IK_PHI, dty: ir.DTY_F32, sub_op: 0_u32, args: [10_u32, 0_u32, 15_u32, 2_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 13_u32, kind: ir.IK_BINOP, dty: ir.DTY_F32, sub_op: ir.LLVM_FADD, args: [12_u32, 3_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_BR, dty: ir.DTY_VOID, sub_op: 0_u32, args: [2_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
    ],
    succs: [2_u32]
  )
  bb2 = ir.DxilBasicBlock.new(
    bb_id: 2_u32,
    insts: [
      ir.DxilInst.new(val_id: 14_u32, kind: ir.IK_PHI, dty: ir.DTY_F32, sub_op: 0_u32, args: [10_u32, 0_u32, 13_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 15_u32, kind: ir.IK_BINOP, dty: ir.DTY_F32, sub_op: ir.LLVM_FADD, args: [14_u32, 2_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 16_u32, kind: ir.IK_CMP, dty: ir.DTY_I1, sub_op: ir.FCMP_OLT, args: [15_u32, 4_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_COND_BR, dty: ir.DTY_VOID, sub_op: 0_u32, args: [16_u32, 1_u32, 3_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
    ],
    succs: [1_u32, 3_u32]
  )
  bb3 = ir.DxilBasicBlock.new(
    bb_id: 3_u32,
    insts: [
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_DXOP, dty: ir.DTY_VOID, sub_op: dxil.DXOP_STORE_OUTPUT, args: [0_u32, 1_u32, 1_u32, 1_u32, 15_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_RET, dty: ir.DTY_VOID, sub_op: 0_u32, args: [], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
    ],
    succs: []
  )
  isgn_e5 = [cont.DxbcSigElem.new(semantic_name: "COLOR", semantic_index: 0_u32, sys_val: cont.SV_UNDEFINED, comp_type: cont.COMP_FLOAT32, reg_idx: 0_u32, mask: 0x0F_u32, rw_mask: 0x0F_u32, stream: 0_u32, min_precision: 0_u32)]
  osgn_e5 = [cont.DxbcSigElem.new(semantic_name: "SV_Target", semantic_index: 0_u32, sys_val: cont.SV_TARGET, comp_type: cont.COMP_FLOAT32, reg_idx: 0_u32, mask: 0x0F_u32, rw_mask: 0x0F_u32, stream: 0_u32, min_precision: 0_u32)]
  m5 = ir.DxilModule.new(stage: abi.STAGE_PS, entry_name: "main", types: [], consts: take c5, blocks: [take bb0, take bb1, take bb2, take bb3], resources: [], workgroup_x: 1_u32, workgroup_y: 1_u32, workgroup_z: 1_u32, num_values: 20_u32)
  e5 = match dxil.lower_dxil_module(m5, rsig.ParsedRootSignature.empty, isgn_e5, osgn_e5, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  # Proves Tarjan SCC detected the adversarial irreducible 2-entry loop AND structurized it legally!
  test.eq!(e5.cfg_info.irreducible_scc_count, 1_u32)
  test.eq!(e5.cfg_info.has_loops, true)
  test.eq!(e5.cfg_info.needs_state_machine, true)
  run_spirv_val_e!("e05_dxil_adversarial_irreducible_cfg", e5.spirv_bytes)
  puts("  [ok] All 5 Suite E (DXIL SM 6.0–6.6, LLVM 3.7 bitcode, Bindless, Wave/Quad, Irreducible CFG) PASSED spirv-val")
end

def test_malformed_dxil_fuzzer!
  state: UInt64 = 0x517C_C1B7_2722_0A95_u64
  iter: Int64 = 0
  while iter < 300
    state = (state * 6364136223846793005_u64) + 1442695040888963407_u64
    len = state % 192_u64
    buf = Array[UInt8].with_capacity(len)
    if (iter % 2) == 0 && len >= 4_u64
      buf.push!(0x42_u8); buf.push!(0x43_u8); buf.push!(0xC0_u8); buf.push!(0xDE_u8) # "BC\xC0\xDE"
    end
    while buf.size.to_u64 < len
      state = (state * 6364136223846793005_u64) + 1442695040888963407_u64
      buf.push!(((state >> 32_u64) & 0xFF_u64).to_u8)
    end
    _ = bc.parse_llvm_bitcode(buf.as_bytes)
    _ = dxil.compile_dxil(buf.as_bytes)
    iter += 1
  end
  puts("  [ok] Deterministic PRNG fuzzer (300 malformed LLVM 3.7 bitcode & DXIL inputs): 0 panics")
end

def main -> Int32
  puts("Running Helios Shader Compiler Wave 4 (M8 DXIL/CFG/Wave) Tests...")
  test_suite_e_dxil_shaders!
  test_malformed_dxil_fuzzer!
  puts("ALL WAVE 4 (M8) TESTS PASSED!")
  0_i32
end
