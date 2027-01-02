# Helios D3D12 UMD — Freestanding Win64/Win32 DLL Entry & Exact WDDM 2.0 DDI Tables
# Owns:    Loader-lock-safe DllMain, OpenAdapter12, D3D12DDI_ADAPTERFUNCS (8 slots),
#          GetSupportedVersions (0002), GetCaps (1000..1012), FillDdiTable (89/51/7/21 exact slots).
# Imports: STRICTLY kernel32.dll + ntdll.dll ONLY (0 CRT, 0 DME runtime, 0 RWX).

module HeliosUmd12DllEntry
freestanding

import abi_types as uabi
import caps_formats as caps
import adapter as adp
import device_funcs as devf
import shm_bridge as shmb
import ddi_stubs as stubs
import ddi_runtime as rt
import ddi_shaders as shd
import ddi_cmd_exec as cexec

extern_spec("kernel32", link: "kernel32", allocator: :none, cc: :system)
  def disable_thread_library_calls(borrows hinst: RawPtr) -> Int32 as "DisableThreadLibraryCalls"
end

extern_spec("ntdll", link: "ntdll", allocator: :none, cc: :system)
  def nt_yield_execution -> Int32 as "NtYieldExecution"
end

#[repr(C)]
struct Umd12Adapter
  magic: UInt32
  iface_ver: UInt32
  build_ver: UInt32
  pad0: UInt32
  h_rt_adapter: RawPtr
end

static mut G_ACTIVE_DEVICES: UInt32 = 0_u32
static mut G_SHM_SESSION_PTR: RawPtr = Ffi.null

#[panic_handler]
def umd12_panic(_msg: StrView, _file: StrView, _line: Int32) -> Never
  while true
    _ = trusted(reason: "freestanding panic yield via ntdll") do
      ntdll.nt_yield_execution()
    end
  end
end

trusted def write_table_slot(table: RawPtr, slot_idx: Int64, fn_ptr: RawPtr)
  ps = Mem.size_of[RawPtr]().to_i64
  rt.write_ptr_at(Ffi.ptr_add(table, slot_idx * ps), fn_ptr)
end

# ============================================================================
# 1. Preserved sret ABI Verification Functions (16B & 20B sret on x64 & x86)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def umd12_get_resource_allocation_info(
  _hdev: RawPtr,
  num_descs: UInt32,
  _p_descs: RawPtr
) -> uabi.D3D12DDI_RESOURCE_ALLOCATION_INFO
  if num_descs == 0_u32
    return uabi.D3D12DDI_RESOURCE_ALLOCATION_INFO.new(size_in_bytes: 65536_u64, alignment: 65536_u64)
  end
  caps.compute_resource_allocation_info(256_u64, 256_u64, 1_u64, 28_u32, 1_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def umd12_get_custom_heap_properties(
  _hdev: RawPtr,
  node_mask: UInt32,
  heap_type: UInt32
) -> uabi.D3D12DDI_HEAP_PROPERTIES
  devf.compute_custom_heap_properties(node_mask, heap_type)
end

# ============================================================================
# 2. Exact DDI Table Fillers (Every Slot Matches Exact x86 __stdcall Arity!)
# ============================================================================

# Table 0: D3D12DDI_DEVICE_FUNCS_CORE_0003 (89 slots: 0x2C8 x64 / 0x164 x86)
trusted def fill_device_core_0002_table(p_table: RawPtr)
  write_table_slot(p_table, 0, Ffi.fn_addr(rt.dev_check_format_support))
  write_table_slot(p_table, 1, Ffi.fn_addr(rt.dev_check_msaa_levels))
  write_table_slot(p_table, 2, Ffi.fn_addr(stubs.stub_get_mip_packing))
  write_table_slot(p_table, 3, Ffi.fn_addr(stubs.stub_sz_8b))
  write_table_slot(p_table, 4, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 5, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 6, Ffi.fn_addr(stubs.stub_sz_8b))
  write_table_slot(p_table, 7, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 8, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 9, Ffi.fn_addr(stubs.stub_sz_8b))
  write_table_slot(p_table, 10, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 11, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 12, Ffi.fn_addr(stubs.stub_sz_8b))
  write_table_slot(p_table, 13, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 14, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 15, Ffi.fn_addr(shd.dev_calc_private_shader_size))
  write_table_slot(p_table, 16, Ffi.fn_addr(shd.dev_create_shader))
  write_table_slot(p_table, 17, Ffi.fn_addr(shd.dev_create_shader))
  write_table_slot(p_table, 18, Ffi.fn_addr(stubs.stub_void_24b))
  write_table_slot(p_table, 19, Ffi.fn_addr(stubs.stub_void_20b))
  write_table_slot(p_table, 20, Ffi.fn_addr(stubs.stub_sz_12b))
  write_table_slot(p_table, 21, Ffi.fn_addr(stubs.stub_void_20b))
  write_table_slot(p_table, 22, Ffi.fn_addr(stubs.stub_sz_16b))
  write_table_slot(p_table, 23, Ffi.fn_addr(stubs.stub_void_24b))
  write_table_slot(p_table, 24, Ffi.fn_addr(stubs.stub_void_24b))
  write_table_slot(p_table, 25, Ffi.fn_addr(shd.dev_destroy_shader))
  write_table_slot(p_table, 26, Ffi.fn_addr(rt.dev_calc_private_queue_size))
  write_table_slot(p_table, 27, Ffi.fn_addr(rt.dev_create_command_queue))
  write_table_slot(p_table, 28, Ffi.fn_addr(rt.dev_destroy_command_queue))
  write_table_slot(p_table, 29, Ffi.fn_addr(stubs.stub_sz_8b))
  write_table_slot(p_table, 30, Ffi.fn_addr(stubs.stub_hr_8b))
  write_table_slot(p_table, 31, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 32, Ffi.fn_addr(stubs.stub_void_4b))
  write_table_slot(p_table, 33, Ffi.fn_addr(shd.dev_calc_private_pso_size))
  write_table_slot(p_table, 34, Ffi.fn_addr(shd.dev_create_pipeline_state))
  write_table_slot(p_table, 35, Ffi.fn_addr(shd.dev_destroy_pipeline_state))
  write_table_slot(p_table, 36, Ffi.fn_addr(rt.dev_calc_private_cmd_list_size))
  write_table_slot(p_table, 37, Ffi.fn_addr(rt.dev_create_command_list))
  write_table_slot(p_table, 38, Ffi.fn_addr(rt.dev_destroy_command_list))
  write_table_slot(p_table, 39, Ffi.fn_addr(stubs.stub_sz_8b))
  write_table_slot(p_table, 40, Ffi.fn_addr(stubs.stub_hr_12b))
  write_table_slot(p_table, 41, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 42, Ffi.fn_addr(rt.dev_calc_private_desc_heap_size))
  write_table_slot(p_table, 43, Ffi.fn_addr(rt.dev_create_desc_heap))
  write_table_slot(p_table, 44, Ffi.fn_addr(rt.dev_destroy_desc_heap))
  write_table_slot(p_table, 45, Ffi.fn_addr(rt.dev_get_desc_size))
  write_table_slot(p_table, 46, Ffi.fn_addr(rt.dev_get_cpu_desc_start))
  write_table_slot(p_table, 47, Ffi.fn_addr(rt.dev_get_gpu_desc_start))
  write_table_slot(p_table, 48, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 49, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 50, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 51, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 52, Ffi.fn_addr(rt.dev_create_rtv))
  write_table_slot(p_table, 53, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 54, Ffi.fn_addr(stubs.stub_sz_8b))
  write_table_slot(p_table, 55, Ffi.fn_addr(stubs.stub_hr_12b))
  write_table_slot(p_table, 56, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 57, Ffi.fn_addr(stubs.stub_hr_20b))
  write_table_slot(p_table, 58, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 59, Ffi.fn_addr(stubs.stub_sz_16b))
  write_table_slot(p_table, 60, Ffi.fn_addr(stubs.stub_hr_24b))
  write_table_slot(p_table, 61, Ffi.fn_addr(rt.dev_map_heap))
  write_table_slot(p_table, 62, Ffi.fn_addr(rt.dev_unmap_heap))
  write_table_slot(p_table, 63, Ffi.fn_addr(rt.dev_calc_heap_res_sizes))
  write_table_slot(p_table, 64, Ffi.fn_addr(rt.dev_create_heap_and_resource))
  write_table_slot(p_table, 65, Ffi.fn_addr(rt.dev_destroy_heap_and_resource))
  write_table_slot(p_table, 66, Ffi.fn_addr(rt.dev_make_resident))
  write_table_slot(p_table, 67, Ffi.fn_addr(stubs.stub_hr_8b))
  write_table_slot(p_table, 68, Ffi.fn_addr(stubs.stub_calc_opened_heap_res_sizes))
  write_table_slot(p_table, 69, Ffi.fn_addr(stubs.stub_hr_20b))
  write_table_slot(p_table, 70, Ffi.fn_addr(stubs.stub_void_32b))
  write_table_slot(p_table, 71, Ffi.fn_addr(stubs.stub_void_20b))
  write_table_slot(p_table, 72, Ffi.fn_addr(stubs.stub_sz_8b))
  write_table_slot(p_table, 73, Ffi.fn_addr(stubs.stub_hr_12b))
  write_table_slot(p_table, 74, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 75, Ffi.fn_addr(stubs.stub_sz_8b))
  write_table_slot(p_table, 76, Ffi.fn_addr(stubs.stub_hr_12b))
  write_table_slot(p_table, 77, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 78, Ffi.fn_addr(rt.dev_check_res_va))
  write_table_slot(p_table, 79, Ffi.fn_addr(rt.dev_check_res_alloc_info))
  write_table_slot(p_table, 80, Ffi.fn_addr(rt.dev_check_subres_info))
  write_table_slot(p_table, 81, Ffi.fn_addr(rt.dev_check_existing_res_alloc_info))
  write_table_slot(p_table, 82, Ffi.fn_addr(stubs.stub_hr_8b))
  write_table_slot(p_table, 83, Ffi.fn_addr(stubs.stub_hr_8b))
  write_table_slot(p_table, 84, Ffi.fn_addr(rt.dev_get_implicit_adapter_mask))
  write_table_slot(p_table, 85, Ffi.fn_addr(stubs.stub_u32_zero_8b))
  write_table_slot(p_table, 86, Ffi.fn_addr(rt.dev_query_node_map))
  write_table_slot(p_table, 87, Ffi.fn_addr(stubs.stub_hr_16b))
  write_table_slot(p_table, 88, Ffi.fn_addr(stubs.stub_u32_zero_8b))
end

# Table 1: D3D12DDI_COMMAND_LIST_FUNCS_3D_0003 (51 slots: 0x198 x64 / 0xCC x86)
trusted def fill_cmd_list_3d_0002_table(p_table: RawPtr)
  write_table_slot(p_table, 0, Ffi.fn_addr(cexec.cmd_close))
  write_table_slot(p_table, 1, Ffi.fn_addr(cexec.cmd_reset))
  write_table_slot(p_table, 2, Ffi.fn_addr(cexec.cmd_draw_instanced))
  write_table_slot(p_table, 3, Ffi.fn_addr(stubs.stub_void_24b))
  write_table_slot(p_table, 4, Ffi.fn_addr(stubs.stub_void_16b))
  write_table_slot(p_table, 5, Ffi.fn_addr(stubs.stub_cmd_clear_uav))
  write_table_slot(p_table, 6, Ffi.fn_addr(stubs.stub_cmd_clear_uav))
  write_table_slot(p_table, 7, Ffi.fn_addr(cexec.cmd_clear_rtv))
  write_table_slot(p_table, 8, Ffi.fn_addr(stubs.stub_void_28b))
  write_table_slot(p_table, 9, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 10, Ffi.fn_addr(cexec.cmd_copy_texture_region))
  write_table_slot(p_table, 11, Ffi.fn_addr(cexec.cmd_resource_copy))
  write_table_slot(p_table, 12, Ffi.fn_addr(stubs.stub_cmd_copy_tiles))
  if Mem.size_of[RawPtr]() == 4_u64
    write_table_slot(p_table, 13, Ffi.fn_addr(cexec.cmd_copy_buffer_region_x86))
  else
    write_table_slot(p_table, 13, Ffi.fn_addr(cexec.cmd_copy_buffer_region))
  end
  write_table_slot(p_table, 14, Ffi.fn_addr(stubs.stub_void_24b))
  write_table_slot(p_table, 15, Ffi.fn_addr(stubs.stub_void_8b))
  if Mem.size_of[RawPtr]() == 4_u64
    write_table_slot(p_table, 16, Ffi.fn_addr(stubs.stub_void_44b))
  else
    write_table_slot(p_table, 16, Ffi.fn_addr(stubs.stub_cmd_exec_indirect))
  end
  write_table_slot(p_table, 17, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 18, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 19, Ffi.fn_addr(stubs.stub_void_16b))
  write_table_slot(p_table, 20, Ffi.fn_addr(stubs.stub_void_16b))
  write_table_slot(p_table, 21, Ffi.fn_addr(stubs.stub_void_16b))
  write_table_slot(p_table, 22, Ffi.fn_addr(stubs.stub_cmd_resolve_query))
  write_table_slot(p_table, 23, Ffi.fn_addr(stubs.stub_cmd_set_predication))
  write_table_slot(p_table, 24, Ffi.fn_addr(cexec.cmd_ia_set_topology))
  write_table_slot(p_table, 25, Ffi.fn_addr(cexec.cmd_rs_set_viewports))
  write_table_slot(p_table, 26, Ffi.fn_addr(cexec.cmd_rs_set_scissor_rects))
  write_table_slot(p_table, 27, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 28, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 29, Ffi.fn_addr(cexec.cmd_set_pipeline_state))
  write_table_slot(p_table, 30, Ffi.fn_addr(stubs.stub_void_12b))
  write_table_slot(p_table, 31, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 32, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 33, Ffi.fn_addr(stubs.stub_cmd_set_root_u64))
  write_table_slot(p_table, 34, Ffi.fn_addr(stubs.stub_cmd_set_root_u64))
  write_table_slot(p_table, 35, Ffi.fn_addr(stubs.stub_void_16b))
  write_table_slot(p_table, 36, Ffi.fn_addr(stubs.stub_void_16b))
  write_table_slot(p_table, 37, Ffi.fn_addr(stubs.stub_void_20b))
  write_table_slot(p_table, 38, Ffi.fn_addr(stubs.stub_void_20b))
  write_table_slot(p_table, 39, Ffi.fn_addr(stubs.stub_cmd_set_root_u64))
  write_table_slot(p_table, 40, Ffi.fn_addr(stubs.stub_cmd_set_root_u64))
  write_table_slot(p_table, 41, Ffi.fn_addr(stubs.stub_cmd_set_root_u64))
  write_table_slot(p_table, 42, Ffi.fn_addr(stubs.stub_cmd_set_root_u64))
  write_table_slot(p_table, 43, Ffi.fn_addr(stubs.stub_cmd_set_root_u64))
  write_table_slot(p_table, 44, Ffi.fn_addr(stubs.stub_cmd_set_root_u64))
  write_table_slot(p_table, 45, Ffi.fn_addr(stubs.stub_void_8b))
  write_table_slot(p_table, 46, Ffi.fn_addr(stubs.stub_void_16b))
  write_table_slot(p_table, 47, Ffi.fn_addr(stubs.stub_void_16b))
  write_table_slot(p_table, 48, Ffi.fn_addr(cexec.cmd_om_set_render_targets))
  write_table_slot(p_table, 49, Ffi.fn_addr(stubs.stub_cmd_set_marker))
  write_table_slot(p_table, 50, Ffi.fn_addr(stubs.stub_void_4b))
end

# Table 2: D3D12DDI_COMMAND_QUEUE_FUNCS_CORE_0001 (7 slots: 0x38 x64 / 0x1C x86)
trusted def fill_cmd_queue_3d_table(p_table: RawPtr)
  write_table_slot(p_table, 0, Ffi.fn_addr(cexec.queue_execute_command_lists))
  write_table_slot(p_table, 1, Ffi.null)
  write_table_slot(p_table, 2, Ffi.null)
  write_table_slot(p_table, 3, Ffi.fn_addr(stubs.stub_void_44b))
  write_table_slot(p_table, 4, Ffi.fn_addr(stubs.stub_void_28b))
  write_table_slot(p_table, 5, Ffi.fn_addr(cexec.queue_fence_op))
  write_table_slot(p_table, 6, Ffi.fn_addr(cexec.queue_fence_op))
end

# Table 3: DXGI1_4_DDI_BASE_FUNCTIONS (21 slots: 0xA8 x64 / 0x54 x86; all 1-arg HRESULT!)
trusted def fill_dxgi_table(p_table: RawPtr)
  mut i: Int64 = 0
  while i < 21
    write_table_slot(p_table, i, Ffi.fn_addr(stubs.stub_hr_4b))
    i += 1
  end
  write_table_slot(p_table, 0, Ffi.fn_addr(cexec.dxgi_present1))
  write_table_slot(p_table, 16, Ffi.fn_addr(cexec.dxgi_present1))
end

# ============================================================================
# 3. D3D12DDI_ADAPTERFUNCS Callbacks (8 Exact Slots)
# ============================================================================

#[extern_c(no_unwind, system)]
def umd12_calc_private_device_size(_hadapter: RawPtr, _p_args: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, adp.PRIVATE_DEVICE_STATE_BYTES.to_i64)
end

#[extern_c(no_unwind, system)]
trusted def umd12_create_device(hadapter: RawPtr, p_create_args: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(p_create_args)
  ps = Mem.size_of[RawPtr]().to_i64
  # D3D12DDIARG_CREATEDEVICE_0003: hRTDevice(+0), Interface(+ps), Version(+ps+4),
  # pKTCallbacks(+ps+8), hDrvDevice(+2*ps+8), pUMCallbacks(+3*ps+8), Flags(+4*ps+8)
  h_rt_dev = rt.read_ptr_at(p_create_args)
  iface_v = Mem.volatile_read_u32(Ffi.ptr_add(p_create_args, ps))
  build_v = Mem.volatile_read_u32(Ffi.ptr_add(p_create_args, ps + 4))
  p_kt = rt.read_ptr_at(Ffi.ptr_add(p_create_args, ps + 8))
  h_drv_dev = rt.read_ptr_at(Ffi.ptr_add(p_create_args, 2 * ps + 8))
  p_um = rt.read_ptr_at(Ffi.ptr_add(p_create_args, 3 * ps + 8))

  mut h_rt_adp: RawPtr = Ffi.null
  if !Ffi.null?(hadapter)
    Mem.volatile_write_u32(Ffi.ptr_add(hadapter, Mem.offset_of[Umd12Adapter, :iface_ver]().to_i64), iface_v)
    Mem.volatile_write_u32(Ffi.ptr_add(hadapter, Mem.offset_of[Umd12Adapter, :build_ver]().to_i64), build_v)
    h_rt_adp = rt.read_ptr_at(Ffi.ptr_add(hadapter, Mem.offset_of[Umd12Adapter, :h_rt_adapter]().to_i64))
  end

  cur_devs = Mem.volatile_read_u32(Mem.addr_of(G_ACTIVE_DEVICES))
  Mem.volatile_write_u32(Mem.addr_of(G_ACTIVE_DEVICES), cur_devs + 1_u32)
  if Ffi.null?(G_SHM_SESSION_PTR) && !Ffi.null?(p_kt)
    pfn_esc = rt.read_ptr_at(Ffi.ptr_add(p_kt, shmb.D3DDDI_KT_SLOT_ESCAPE_CB * ps))
    if !Ffi.null?(pfn_esc)
      G_SHM_SESSION_PTR = shmb.attach_umd12_shm_session!(pfn_esc, h_rt_adp, h_rt_dev)
    end
  end

  if !Ffi.null?(h_drv_dev)
    rt.zero_mem(h_drv_dev, Mem.size_of[rt.Umd12Device]())
    rt.write_ptr_at(Ffi.ptr_add(h_drv_dev, Mem.offset_of[rt.Umd12Device, :h_rt_device]().to_i64), h_rt_dev)
    rt.write_ptr_at(Ffi.ptr_add(h_drv_dev, Mem.offset_of[rt.Umd12Device, :p_kt_callbacks]().to_i64), p_kt)
    rt.write_ptr_at(Ffi.ptr_add(h_drv_dev, Mem.offset_of[rt.Umd12Device, :p_um_callbacks]().to_i64), p_um)
    rt.write_ptr_at(Ffi.ptr_add(h_drv_dev, Mem.offset_of[rt.Umd12Device, :shm_session]().to_i64), G_SHM_SESSION_PTR)
    Mem.volatile_write_u32(Ffi.ptr_add(h_drv_dev, Mem.offset_of[rt.Umd12Device, :iface_ver]().to_i64), iface_v)
    Mem.volatile_write_u32(Ffi.ptr_add(h_drv_dev, Mem.offset_of[rt.Umd12Device, :build_ver]().to_i64), build_v)
  end
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
trusted def umd12_close_adapter(hadapter: RawPtr) -> Int32
  rt.free_win_mem(hadapter)
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
trusted def umd12_get_supported_versions(_hadapter: RawPtr, p_count: RawPtr, p_versions: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(p_count)
  if Ffi.null?(p_versions)
    Mem.volatile_write_u32(p_count, uabi.D3D12DDI_SUPPORTED_VERSION_COUNT)
    return uabi.S_OK
  end
  cap = Mem.volatile_read_u32(p_count)
  return uabi.E_INSUFFICIENT_BUFFER if cap < uabi.D3D12DDI_SUPPORTED_VERSION_COUNT
  Mem.volatile_write_u64(p_versions, uabi.D3D12DDI_VERSION_0002)
  Mem.volatile_write_u32(p_count, uabi.D3D12DDI_SUPPORTED_VERSION_COUNT)
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
trusted def umd12_get_caps(_hadapter: RawPtr, p_caps_arg: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(p_caps_arg)
  ps = Mem.size_of[RawPtr]().to_i64
  # Exact D3D12DDIARG_GETCAPS: Type(+0), pInfo(+ps), pData(+2*ps), DataSize(+3*ps)
  cap_type = Mem.volatile_read_u32(p_caps_arg)
  p_info = rt.read_ptr_at(Ffi.ptr_add(p_caps_arg, ps))
  p_data = rt.read_ptr_at(Ffi.ptr_add(p_caps_arg, 2 * ps))
  data_sz = Mem.volatile_read_u32(Ffi.ptr_add(p_caps_arg, 3 * ps))
  return uabi.E_INVALIDARG if Ffi.null?(p_data) || data_sz == 0_u32

  rt.zero_mem(p_data, data_sz.to_u64)
  case cap_type
  when caps.D3D12DDICAPS_TYPE_TEXTURE_LAYOUT, caps.D3D12DDICAPS_TYPE_TEXTURE_LAYOUT1
    # 0 device-dependent layouts & 0 swizzle patterns, Supports64KStandardSwizzle=0
    return uabi.E_INVALIDARG if !Ffi.null?(p_info)
    uabi.S_OK
  when caps.D3D12DDICAPS_TYPE_SWIZZLE_PATTERN
    uabi.S_OK
  when caps.D3D12DDICAPS_TYPE_TEXTURE_LAYOUT_SETS
    # D3D12DDI_ROW_MAJOR_LAYOUT_CAPS (20B, verified vs live Win11 d3d10warp.dll+0x18a886 / D3D12Core+0x7f96d)
    if data_sz >= 20_u32
      Mem.volatile_write_u32(p_data, 0x0010_FFFF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_data, 4), 0x0010_0010_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_data, 8), 0x0000_FFFF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_data, 12), 0_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_data, 16), 1_u32)
    end
    uabi.S_OK
  when caps.D3D12DDICAPS_TYPE_MEMORY_ARCHITECTURE
    # Discrete virtual PCIe GPU (4GB VRAM): UMA(+0)=0, IOCoherent(+4)=1 (required on x86/amd64 at D3D12Core+0x7f5ce), CacheCoherent(+8)=0
    return uabi.E_INVALIDARG if data_sz < 12_u32
    Mem.volatile_write_u32(Ffi.ptr_add(p_data, 4), 1_u32)
    uabi.S_OK
  when caps.D3D12DDICAPS_TYPE_SHADER
    # D3D12DDI_SHADER_CAPS_0003 (20B): MinPrecision=0, Doubles=1, StencilRef=1, TypedUAV=1, ROVs=0
    if data_sz >= 20_u32
      Mem.volatile_write_u32(Ffi.ptr_add(p_data, 4), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_data, 8), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_data, 12), 1_u32)
    end
    uabi.S_OK
  when caps.D3D12DDICAPS_TYPE_ARCHITECTURE_INFO
    # TileBasedDeferredRenderer = 0
    uabi.S_OK
  when caps.D3D12DDICAPS_TYPE_D3D12_OPTIONS
    # D3D12DDI_D3D12_OPTIONS_DATA_0003 (28B, verified vs live Win11 D3D12Core.dll+0x9d00a / +0xba7e1):
    #   +0x00: ResourceBindingTier = 2 (TIER_2)
    #   +0x04: ConservativeRasterizationTier = 0
    #   +0x08: TiledResourcesTier = 2 (TIER_2 — required >= 2 for FL 12_0 at D3D12Core.dll+0xBA7E1)
    #   +0x0C: CrossNodeSharingTier = 0
    #   +0x10: CrossAdapterRowMajorTextureSupported = 1
    #   +0x14: OutputMergerLogicOp = 1
    #   +0x18: ResourceHeapTier = 2 (TIER_2)
    return uabi.E_INVALIDARG if data_sz < 28_u32
    Mem.volatile_write_u32(p_data, caps.D3D12_RESOURCE_BINDING_TIER_2)
    Mem.volatile_write_u32(Ffi.ptr_add(p_data, 8), 2_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_data, 16), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_data, 20), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_data, 24), caps.D3D12_RESOURCE_HEAP_TIER_2)
    uabi.S_OK
  when caps.D3D12DDICAPS_TYPE_3DPIPELINESUPPORT
    return uabi.E_INVALIDARG if data_sz < 4_u32
    Mem.volatile_write_u32(p_data, caps.D3D12DDI_3DPIPELINELEVEL_12_0)
    uabi.S_OK
  when caps.D3D12DDICAPS_TYPE_GPUVA_CAPS
    return uabi.E_INVALIDARG if data_sz < 4_u32
    Mem.volatile_write_u32(p_data, 32_u32)
    uabi.S_OK
  when caps.D3D12DDICAPS_TYPE_0011_SHADER_MODELS
    if data_sz == 4_u32
      Mem.volatile_write_u32(p_data, 1_u32)
    end
    uabi.S_OK
  when _
    uabi.E_INVALIDARG
  end
end

#[extern_c(no_unwind, system)]
trusted def umd12_get_optional_ddi_tables(_hadapter: RawPtr, p_count: RawPtr, _p_tables: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(p_count)
  Mem.volatile_write_u32(p_count, 0_u32)
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
trusted def umd12_fill_ddi_table(
  hadapter: RawPtr,
  table_type: UInt32,
  p_table: RawPtr,
  table_size: RawPtr,
  _ddi_version: UInt32,
  h_rt_table: RawPtr
) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(p_table)
  ps = Mem.size_of[RawPtr]()
  return uabi.E_INVALIDARG if ps != 4_u64 && ps != 8_u64
  ts_local = table_size
  supplied_bytes = if ps == 4_u64
    Mem.volatile_read_u32(Mem.addr_of(ts_local)).to_u64
  else
    Mem.volatile_read_u64(Mem.addr_of(ts_local))
  end
  ver64 = if !Ffi.null?(hadapter)
    iv = Mem.volatile_read_u32(Ffi.ptr_add(hadapter, Mem.offset_of[Umd12Adapter, :iface_ver]().to_i64)).to_u64
    bv = Mem.volatile_read_u32(Ffi.ptr_add(hadapter, Mem.offset_of[Umd12Adapter, :build_ver]().to_i64)).to_u64
    cand = (iv << 32_u64) | bv
    if adp.ddi_version_supported?(cand) then cand else uabi.D3D12DDI_VERSION_0002 end
  else
    uabi.D3D12DDI_VERSION_0002
  end

  if !adp.validate_ddi_table_fill_request(table_type, ver64, ps, supplied_bytes)
    return uabi.E_INVALIDARG
  end

  case table_type
  when uabi.D3D12DDI_TABLE_TYPE_DEVICE_CORE
    return uabi.E_INVALIDARG if ver64 != uabi.D3D12DDI_VERSION_0002
    fill_device_core_0002_table(p_table)
  when uabi.D3D12DDI_TABLE_TYPE_COMMAND_LIST_3D
    return uabi.E_INVALIDARG if ver64 != uabi.D3D12DDI_VERSION_0002
    rt.set_cmd_list_3d_hrt_table!(h_rt_table)
    fill_cmd_list_3d_0002_table(p_table)
  when uabi.D3D12DDI_TABLE_TYPE_COMMAND_QUEUE_3D
    fill_cmd_queue_3d_table(p_table)
  when uabi.D3D12DDI_TABLE_TYPE_DXGI
    fill_dxgi_table(p_table)
  when _
    return uabi.E_INVALIDARG
  end
  uabi.S_OK
end

# PFND3D12DDI_DESTROYDEVICE takes ONLY 1 argument: VOID (APIENTRY *)(D3D12DDI_HDEVICE hDrvDevice)
# (x86 __stdcall ret $4 — a 2-arg signature reads caller stack garbage as hdev and corrupts ESP!).
#[extern_c(no_unwind, system)]
trusted def umd12_destroy_device(hdev: RawPtr)
  if !Ffi.null?(hdev)
    rt.write_ptr_at(Ffi.ptr_add(hdev, Mem.offset_of[rt.Umd12Device, :shm_session]().to_i64), Ffi.null)
  end
  cur_devs = Mem.volatile_read_u32(Mem.addr_of(G_ACTIVE_DEVICES))
  next_devs = if cur_devs > 0_u32 then cur_devs - 1_u32 else 0_u32 end
  Mem.volatile_write_u32(Mem.addr_of(G_ACTIVE_DEVICES), next_devs)
  if next_devs == 0_u32 && !Ffi.null?(G_SHM_SESSION_PTR)
    shmb.detach_umd12_shm_session!(G_SHM_SESSION_PTR)
    G_SHM_SESSION_PTR = Ffi.null
  end
end

# ============================================================================
# 4. Exported Entrypoints: Loader-Lock-Safe DllMain & OpenAdapter12
# ============================================================================

#[export("DllMain", cc: "system")]
pub trusted def dll_main(hinst: RawPtr, reason: UInt32, reserved: RawPtr) -> Int32
  if reason == 1_u32
    _ = kernel32.disable_thread_library_calls(hinst)
  elsif reason == 0_u32
    if Ffi.null?(reserved) && !Ffi.null?(G_SHM_SESSION_PTR)
      shmb.detach_umd12_shm_session!(G_SHM_SESSION_PTR)
      G_SHM_SESSION_PTR = Ffi.null
      Mem.volatile_write_u32(Mem.addr_of(G_ACTIVE_DEVICES), 0_u32)
    end
  end
  1_i32
end

#[export("OpenAdapter12", cc: "system")]
pub trusted def open_adapter12(p_open_data: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(p_open_data)
  ps = Mem.size_of[RawPtr]().to_i64
  h_rt_adapter = rt.read_ptr_at(p_open_data)
  p_adapter_funcs = rt.read_ptr_at(Ffi.ptr_add(p_open_data, 3 * ps))
  return uabi.E_INVALIDARG if Ffi.null?(p_adapter_funcs)

  priv = rt.alloc_win_zeroed(Mem.size_of[Umd12Adapter]())
  return uabi.E_OUTOFMEMORY if Ffi.null?(priv)
  Mem.volatile_write_u32(Ffi.ptr_add(priv, Mem.offset_of[Umd12Adapter, :magic]().to_i64), uabi.HELIOS_UMD_PRIVATE_DATA_MAGIC)
  Mem.volatile_write_u32(Ffi.ptr_add(priv, Mem.offset_of[Umd12Adapter, :iface_ver]().to_i64), 0x000C_0002_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(priv, Mem.offset_of[Umd12Adapter, :build_ver]().to_i64), 0x0008_0000_u32)
  rt.write_ptr_at(Ffi.ptr_add(priv, Mem.offset_of[Umd12Adapter, :h_rt_adapter]().to_i64), h_rt_adapter)

  # Write D3D12DDIARG_OPENADAPTER.hAdapter (offset = 1 * ptr_size)
  rt.write_ptr_at(Ffi.ptr_add(p_open_data, ps), priv)

  # Populate all 8 exact slots of D3D12DDI_ADAPTERFUNCS
  write_table_slot(p_adapter_funcs, 0, Ffi.fn_addr(umd12_calc_private_device_size))
  write_table_slot(p_adapter_funcs, 1, Ffi.fn_addr(umd12_create_device))
  write_table_slot(p_adapter_funcs, 2, Ffi.fn_addr(umd12_close_adapter))
  write_table_slot(p_adapter_funcs, 3, Ffi.fn_addr(umd12_get_supported_versions))
  write_table_slot(p_adapter_funcs, 4, Ffi.fn_addr(umd12_get_caps))
  write_table_slot(p_adapter_funcs, 5, Ffi.fn_addr(umd12_get_optional_ddi_tables))
  write_table_slot(p_adapter_funcs, 6, Ffi.fn_addr(umd12_fill_ddi_table))
  write_table_slot(p_adapter_funcs, 7, Ffi.fn_addr(umd12_destroy_device))
  uabi.S_OK
end
