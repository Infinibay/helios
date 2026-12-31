# Helios D3D12 UMD — Exact-Arity Win32/Win64 DDI Stubs (freestanding)
# Owns:    Every unused D3D12DDI_DEVICE_FUNCS_CORE_0003, COMMAND_LIST_FUNCS_3D_0003,
#          COMMAND_QUEUE_FUNCS_CORE_0001, and DXGI1_4_DDI_BASE_FUNCTIONS slot stub with
#          100% exact x86 __stdcall stack byte counts (zero ESP corruption on WoW64!).

module HeliosUmd12DdiStubs
freestanding

import abi_types as uabi

# ============================================================================
# 1. Exact-Arity Void Stubs (4B..44B on x86 __stdcall)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def stub_void_4b(_a0: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
pub trusted def stub_void_8b(_a0: RawPtr, _a1: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
pub trusted def stub_void_12b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
pub trusted def stub_void_16b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
pub trusted def stub_void_20b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
pub trusted def stub_void_24b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
pub trusted def stub_void_28b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr, _a6: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
pub trusted def stub_void_32b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr, _a6: RawPtr, _a7: RawPtr)
  ()
end

#[extern_c(no_unwind, system)]
pub trusted def stub_void_44b(
  _a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr,
  _a6: RawPtr, _a7: RawPtr, _a8: RawPtr, _a9: RawPtr, _a10: RawPtr
)
  ()
end

# ============================================================================
# 2. Exact-Arity HRESULT (S_OK) & SIZE_T / UINT Stubs
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def stub_hr_4b(_a0: RawPtr) -> Int32
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def stub_hr_8b(_a0: RawPtr, _a1: RawPtr) -> Int32
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def stub_hr_12b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr) -> Int32
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def stub_hr_16b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr) -> Int32
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def stub_hr_20b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr) -> Int32
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def stub_hr_24b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr) -> Int32
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def stub_sz_8b(_a0: RawPtr, _a1: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, 64)
end

#[extern_c(no_unwind, system)]
pub trusted def stub_sz_12b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, 64)
end

#[extern_c(no_unwind, system)]
pub trusted def stub_sz_16b(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, 64)
end

#[extern_c(no_unwind, system)]
pub trusted def stub_u32_zero_8b(_a0: RawPtr, _a1: RawPtr) -> UInt32
  0_u32
end

# Slot 68: pfnCalcPrivateOpenedHeapAndResourceSizes -> D3D12DDI_HEAP_AND_RESOURCE_SIZES (16B sret x64 / 8B reg x86)
#[extern_c(no_unwind, system)]
pub trusted def stub_calc_opened_heap_res_sizes(_hdev: RawPtr, _p_open: RawPtr) -> uabi.D3D12DDI_HEAP_AND_RESOURCE_SIZES
  uabi.D3D12DDI_HEAP_AND_RESOURCE_SIZES.new(
    heap: Ffi.ptr_add(Ffi.null, 64),
    resource: Ffi.ptr_add(Ffi.null, 96)
  )
end

# Slot 2: pfnGetMipPacking(hDev, hRes, pNumPackedMips, pNumTiles) — 16B x86
#[extern_c(no_unwind, system)]
pub trusted def stub_get_mip_packing(_hdev: RawPtr, _hres: RawPtr, p_mips: RawPtr, p_tiles: RawPtr)
  if !Ffi.null?(p_mips)
    Mem.volatile_write_u32(p_mips, 0_u32)
  end
  if !Ffi.null?(p_tiles)
    Mem.volatile_write_u32(p_tiles, 0_u32)
  end
end

# ============================================================================
# 3. Special 64-bit / Struct-By-Value Command List Stubs (exact x64 & x86 ABI)
# ============================================================================

# Slots 5 & 6: ClearUnorderedAccessView{Uint,Float} (32B x86: 4+8+4+4+4+4+4)
#[extern_c(no_unwind, system)]
pub trusted def stub_cmd_clear_uav(
  _hcl: RawPtr, _gpu_h: UInt64, _cpu_h: RawPtr, _hres: RawPtr, _pval: RawPtr, _nrects: UInt32, _prects: RawPtr
)
  ()
end

# Slot 12: CopyTiles (32B x86: 4+4+4+4+4+8+4)
#[extern_c(no_unwind, system)]
pub trusted def stub_cmd_copy_tiles(
  _hcl: RawPtr, _hres: RawPtr, _pcoord: RawPtr, _psize: RawPtr, _hbuf: RawPtr, _buf_off: UInt64, _flags: UInt32
)
  ()
end

# Slot 16: ExecuteIndirect (44B x86: 4+4+4+16+16; 16B structs passed by hidden ref on x64!)
#[extern_c(no_unwind, system)]
pub trusted def stub_cmd_exec_indirect(
  _hcl: RawPtr,
  _hsig: RawPtr,
  _max_cnt: UInt32,
  _arg_buf: uabi.D3D12DDIARG_BUFFER_PLACEMENT,
  _cnt_buf: uabi.D3D12DDIARG_BUFFER_PLACEMENT
)
  ()
end

# Slot 22: ResolveQueryData (32B x86: 4+4+4+4+4+4+8)
#[extern_c(no_unwind, system)]
pub trusted def stub_cmd_resolve_query(
  _hcl: RawPtr, _hqh: RawPtr, _qtype: UInt32, _start: UInt32, _cnt: UInt32, _hdst: RawPtr, _dst_off: UInt64
)
  ()
end

# Slot 23: SetPredication (20B x86: 4+4+8+4)
#[extern_c(no_unwind, system)]
pub trusted def stub_cmd_set_predication(_hcl: RawPtr, _hres: RawPtr, _off: UInt64, _op: UInt32)
  ()
end

# Slots 33, 34, 39..44: Set*RootDescriptorTable / Set*Root{CBV,SRV,UAV} (16B x86: 4+4+8)
#[extern_c(no_unwind, system)]
pub trusted def stub_cmd_set_root_u64(_hcl: RawPtr, _idx: UInt32, _val: UInt64)
  ()
end

# Slot 49: SetMarker (12B x86: 4+8)
#[extern_c(no_unwind, system)]
pub trusted def stub_cmd_set_marker(_hcl: RawPtr, _val: UInt64)
  ()
end
