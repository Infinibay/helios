# Helios KMD — Pure-Demantoid Windows x64 WDDM 2.0/2.1 DriverEntry Bootstrap (`KMD-01`)
# Owns:    #[export("DriverEntry")], self-contained ZwLoadDriver(DXGKrnl) + IOCTL_DXGKRNL_INITIALIZE
#          (0x0023003F) registration (ZERO dxgkrnl.sys static imports!), and static WDDM 2.0 (0x5023)
#          DRIVER_INITIALIZATION_DATA population via Ffi.fn_addr.
# Flow:    Windows kernel loader -> DriverEntry -> \Device\DxgKrnl -> DpiInitialize -> all DDI callbacks
# Failure: returns NTSTATUS error cleanly if DXGKrnl load/IOCTL fails; stack frames << 2048 B

module HeliosKmdMain
freestanding
no_alloc

import wddm_abi as abi
import gpuva as gpuva
import shm_wire as wire
import sync_irq as sync
import alloc_state as astate
import vidpn_math as vmath
import nt_ffi as nt
import adapter as adp
import ddi_pnp as dpnp
import ddi_query as dqry
import ddi_vidpn as dvid
import ddi_memory as dmem
import ddi_submit as dsub

# ============================================================================
# 1. Static BSS Registration Buffers (Keeps DriverEntry Stack Frame << 512 B!)
# ============================================================================

#[section(".bss")]
#[align(8)]
static mut G_DRIVER_INIT_DATA: abi.DriverInitializationData

#[section(".bss")]
#[align(8)]
static mut G_BOOT_WBUF: FixedArray[UInt16, 128]

#[section(".bss")]
#[align(8)]
static mut G_BOOT_USTR: abi.UnicodeString

#[section(".bss")]
#[align(8)]
static mut G_BOOT_EVENT: abi.KEvent

#[section(".bss")]
#[align(8)]
static mut G_BOOT_IOSB: abi.IoStatusBlock

# ============================================================================
# 2. Populate Full WDDM 2.0 (`0x5023`) DRIVER_INITIALIZATION_DATA
# ============================================================================

def populate_driver_init_data!
  trusted(reason: "populates static DRIVER_INITIALIZATION_DATA with WDDM 2.0 DDI function pointers via volatile writes") do
    init_addr = nt.ptr_to_u64(Mem.addr_of(G_DRIVER_INIT_DATA))
    nt.zero_mem(init_addr, Mem.size_of[abi.DriverInitializationData]())

    # NOTE: Use Mem.volatile_write_* on init_addr + Mem.offset_of[...] (NEVER G_DRIVER_INIT_DATA.field = ...)
    # so every slot is guaranteed to be stored directly into static BSS memory.
    Mem.volatile_write_u32(
      init_addr + Mem.offset_of[abi.DriverInitializationData, :version](),
      abi.DXGKDDI_INTERFACE_VERSION_WDDM2_0
    )

    # Category A: PnP, Power, ISR/DPC, Children, EDID, BSOD, Node Metadata
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_add_device](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_add_device)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_start_device](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_start_device)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_stop_device](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_stop_device)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_remove_device](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_remove_device)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_dispatch_io_request](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_dispatch_io_request)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_interrupt_routine](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_interrupt_routine)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_dpc_routine](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_dpc_routine)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_child_relations](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_query_child_relations)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_child_status](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_query_child_status)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_device_descriptor](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_query_device_descriptor)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_power_state](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_set_power_state)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_notify_acpi_event](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_notify_acpi_event)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_reset_device](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_reset_device)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_unload](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_unload)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_interface](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_query_interface)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_control_etw_logging](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_control_etw_logging)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_adapter_info](), nt.ptr_to_u64(Ffi.fn_addr(dqry.ddi_query_adapter_info)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_stop_device_and_release_post_display_ownership](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_stop_device_and_release_post_display)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_system_display_enable](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_system_display_enable)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_system_display_write](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_system_display_write)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_notify_surprise_removal](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_notify_surprise_removal)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_get_node_metadata](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_get_node_metadata)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_calibrate_gpu_clock](), nt.ptr_to_u64(Ffi.fn_addr(dpnp.ddi_calibrate_gpu_clock)))

    # Category B: VidPN 60 Hz CVT-RB, VSync & Cursor
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_palette](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_set_palette)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_pointer_position](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_set_pointer_position)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_pointer_shape](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_set_pointer_shape)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_is_supported_vidpn](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_is_supported_vidpn)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_recommend_functional_vidpn](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_recommend_functional_vidpn)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_enum_vidpn_cofunc_modality](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_enum_vidpn_cofunc_modality)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_vidpn_source_visibility](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_set_vidpn_source_visibility)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_commit_vidpn](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_commit_vidpn)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_update_active_vidpn_present_path](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_update_active_vidpn_present_path)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_recommend_monitor_modes](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_recommend_monitor_modes)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_recommend_vidpn_topology](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_recommend_vidpn_topology)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_vidpn_hw_capability](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_query_vidpn_hw_capability)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_get_scan_line](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_get_scan_line)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_control_interrupt](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_control_interrupt)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_control_interrupt2](), nt.ptr_to_u64(Ffi.fn_addr(dvid.ddi_control_interrupt2)))

    # Categories C & D: GPUVA, Shadow Page Tables, Paging, Process & Allocations
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_get_root_page_table_size](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_get_root_page_table_size)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_root_page_table](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_set_root_page_table)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_create_process](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_create_process)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_destroy_process](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_destroy_process)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_flush_heap_transitions](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_flush_heap_transitions)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_build_paging_buffer](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_build_paging_buffer)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_get_standard_allocation_driver_data](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_get_standard_allocation_driver_data)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_create_allocation](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_create_allocation)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_open_allocation](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_open_allocation)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_close_allocation](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_close_allocation)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_destroy_allocation](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_destroy_allocation)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_destroy_allocation2](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_destroy_allocation2)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_describe_allocation](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_describe_allocation)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_update_allocation_property](), nt.ptr_to_u64(Ffi.fn_addr(dmem.ddi_update_allocation_property)))

    # Categories E, F, G & H: Device, Context, SubmitVirtual, Monitored Fences, TDR, Present, DirectFlip & Escape
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_create_device](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_create_device)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_destroy_device](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_destroy_device)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_create_context](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_create_context)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_destroy_context](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_destroy_context)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_render](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_render)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_patch](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_patch)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_submit_command](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_submit_command)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_submit_command_virtual](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_submit_command_virtual)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_signal_monitored_fence](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_signal_monitored_fence)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_preempt_command](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_preempt_command)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_cancel_command](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_cancel_command)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_current_fence](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_query_current_fence)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_engine_status](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_query_engine_status)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_dependent_engine_group](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_query_dependent_engine_group)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_reset_engine](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_reset_engine)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_reset_from_timeout](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_reset_from_timeout)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_restart_from_timeout](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_restart_from_timeout)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_collect_dbg_info](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_collect_dbg_info)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_present](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_present)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_vidpn_source_address](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_set_vidpn_source_address)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_pin_direct_flip_resources](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_pin_direct_flip_resources)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_unpin_direct_flip_resources](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_unpin_direct_flip_resources)))
    Mem.volatile_write_u64(init_addr + Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_escape](), nt.ptr_to_u64(Ffi.fn_addr(dsub.ddi_escape)))
  end
end

# ============================================================================
# 3. Self-Contained DxgkInitialize Bootstrap & #[export("DriverEntry")]
#    Zero dxgkrnl.sys static imports (ntoskrnl.exe + hal.dll ONLY)!
# ============================================================================

const FILE_ALL_ACCESS: UInt32 = 0x001F01FF_u32

def bootstrap_dxgk_initialize(driver_object: RawPtr, registry_path: RawPtr) -> Int32
  trusted(reason: "loads DXGKrnl, queries DpiInitialize via IOCTL_DXGKRNL_INITIALIZE (0x0023003F), and registers WDDM 2.0 KMD") do
    ustr_addr = nt.ptr_to_u64(Mem.addr_of(G_BOOT_USTR))
    wbuf_addr = nt.ptr_to_u64(Mem.addr_of(G_BOOT_WBUF))

    # 1. Ensure dxgkrnl.sys is loaded (STATUS_IMAGE_ALREADY_LOADED is normal)
    nt.init_unicode_from_ascii(ustr_addr, wbuf_addr, 128_u64, "\\Registry\\Machine\\System\\CurrentControlSet\\Services\\DXGKrnl")
    st_load = nt.ntoskrnl.zw_load_driver(nt.u64_to_ptr(ustr_addr))
    if !abi.nt_success?(st_load) && st_load != abi.STATUS_IMAGE_ALREADY_LOADED
      return st_load
    end

    # 2. Open \Device\DxgKrnl device object
    nt.init_unicode_from_ascii(ustr_addr, wbuf_addr, 128_u64, "\\Device\\DxgKrnl")
    mut file_obj: UInt64 = 0_u64
    mut dev_obj: UInt64 = 0_u64
    st_dev = nt.ntoskrnl.io_get_device_object_pointer(
      nt.u64_to_ptr(ustr_addr),
      FILE_ALL_ACCESS,
      Mem.addr_of(file_obj),
      Mem.addr_of(dev_obj)
    )
    return st_dev if !abi.nt_success?(st_dev) || dev_obj == 0_u64

    # 3. Query PFN_DPI_INITIALIZE via internal IOCTL 0x0023003F
    evt_addr = nt.ptr_to_u64(Mem.addr_of(G_BOOT_EVENT))
    iosb_addr = nt.ptr_to_u64(Mem.addr_of(G_BOOT_IOSB))
    nt.zero_mem(iosb_addr, Mem.size_of[abi.IoStatusBlock]())
    nt.ntoskrnl.ke_initialize_event(nt.u64_to_ptr(evt_addr), 0_u32, 0_u8) # NotificationEvent = 0

    mut pfn_dpi_init: UInt64 = 0_u64
    irp = nt.ntoskrnl.io_build_device_ioctl(
      abi.IOCTL_DXGKRNL_INITIALIZE,
      nt.u64_to_ptr(dev_obj),
      Ffi.null,
      0_u32,
      Mem.addr_of(pfn_dpi_init),
      8_u32,
      1_u8, # InternalDeviceIoControl = TRUE
      nt.u64_to_ptr(evt_addr),
      nt.u64_to_ptr(iosb_addr)
    )
    if nt.ptr_to_u64(irp) == 0_u64
      if file_obj != 0_u64
        nt.ntoskrnl.obf_dereference_object(nt.u64_to_ptr(file_obj))
      end
      return abi.STATUS_INSUFFICIENT_RESOURCES
    end

    mut st_io = nt.ntoskrnl.iof_call_driver(nt.u64_to_ptr(dev_obj), irp)
    if st_io == abi.STATUS_PENDING
      _ = nt.ntoskrnl.ke_wait_for_single_object(nt.u64_to_ptr(evt_addr), 0_u32, 0_u8, 0_u8, Ffi.null)
      st_io = Mem.volatile_read_u32(iosb_addr).to_i32
    end

    if file_obj != 0_u64
      nt.ntoskrnl.obf_dereference_object(nt.u64_to_ptr(file_obj))
    end
    return abi.STATUS_UNSUCCESSFUL if !abi.nt_success?(st_io) || pfn_dpi_init == 0_u64

    # 4. Invoke dxgkrnl!DpiInitialize(DriverObject, RegistryPath, &G_DRIVER_INIT_DATA)
    Ffi.call_system[Int32](
      nt.u64_to_ptr(pfn_dpi_init),
      driver_object,
      registry_path,
      Mem.addr_of(G_DRIVER_INIT_DATA)
    )
  end
end

#[export("DriverEntry", cc: "system")]
pub trusted def driver_entry(driver_object: RawPtr, registry_path: RawPtr) -> Int32
  return abi.STATUS_INVALID_PARAMETER if nt.ptr_to_u64(driver_object) == 0_u64 || nt.ptr_to_u64(registry_path) == 0_u64
  nt.resolve_dynamic_nt_apis!
  populate_driver_init_data!
  bootstrap_dxgk_initialize(driver_object, registry_path)
end
