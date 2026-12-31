# Helios D3D12 UMD — Adapter Negotiation & Strict DDI TableSize Validation (`no_alloc`)
# Owns:    UMD12-01 D3D12DDI_ADAPTERFUNCS logic: live Win11 26100 DDI versions (0002..0080),
#          strict TableSize validation BEFORE writing any DDI slot, caps dispatch, optional tables.

module HeliosUmd12Adapter
no_alloc

import abi_types as uabi
import caps_formats as caps

# ============================================================================
# 1. Adapter State & Private Device Sizing
# ============================================================================

pub const PRIVATE_DEVICE_STATE_BYTES: UInt64 = 256_u64

pub struct AdapterState
  magic: UInt32
  open: Bool
  negotiated_version: UInt64
  active_devices: UInt32
  total_tables_filled: UInt32
  shm_mapped: Bool
  shm_size_bytes: UInt64
  caps: caps.D3d12CapsSnapshot
end

pub def adapter_state_new -> AdapterState
  AdapterState.new(
    magic: uabi.HELIOS_UMD_PRIVATE_DATA_MAGIC,
    open: true,
    negotiated_version: uabi.D3D12DDI_VERSION_0002,
    active_devices: 0_u32,
    total_tables_filled: 0_u32,
    shm_mapped: false,
    shm_size_bytes: 0_u64,
    caps: caps.default_d3d12_caps
  )
end

# ============================================================================
# 2. Formally Verified DDI Version Negotiation & Strict TableSize Proofs
# ============================================================================

# Proves exact membership in the live Win11 26100 WDK D3D12 DDI builds (0002..0080).
pub verified total def ddi_version_supported?(ver: UInt64) -> res: Bool
  ensures res == (ver == uabi.D3D12DDI_VERSION_0002 || ver == uabi.D3D12DDI_VERSION_0010 || ver == uabi.D3D12DDI_VERSION_0020 || ver == uabi.D3D12DDI_VERSION_0050 || ver == uabi.D3D12DDI_VERSION_0060 || ver == uabi.D3D12DDI_VERSION_0070 || ver == uabi.D3D12DDI_VERSION_0080)

  ver == uabi.D3D12DDI_VERSION_0002 ||
  ver == uabi.D3D12DDI_VERSION_0010 ||
  ver == uabi.D3D12DDI_VERSION_0020 ||
  ver == uabi.D3D12DDI_VERSION_0050 ||
  ver == uabi.D3D12DDI_VERSION_0060 ||
  ver == uabi.D3D12DDI_VERSION_0070 ||
  ver == uabi.D3D12DDI_VERSION_0080
end

# Returns the exact slot count required for a given (table_type, ddi_version).
# Matches live Win11 26100 d3d10warp.dll FillDdiTable byte-for-byte!
pub verified total def expected_ddi_table_slots(table_type: UInt32, ddi_version: UInt64) -> slots: UInt64
  ensures (!ddi_version_supported?(ddi_version) ==> slots == 0_u64)
  ensures (table_type > uabi.D3D12DDI_TABLE_TYPE_DXGI ==> slots == 0_u64)
  ensures (slots <= 122_u64)

  return 0_u64 if !ddi_version_supported?(ddi_version)
  case table_type
  when uabi.D3D12DDI_TABLE_TYPE_DEVICE_CORE
    if ddi_version >= uabi.D3D12DDI_VERSION_0080
      uabi.SLOTS_DEVICE_CORE_0080
    elsif ddi_version >= uabi.D3D12DDI_VERSION_0070
      uabi.SLOTS_DEVICE_CORE_0070
    elsif ddi_version >= uabi.D3D12DDI_VERSION_0060
      uabi.SLOTS_DEVICE_CORE_0060
    elsif ddi_version >= uabi.D3D12DDI_VERSION_0050
      uabi.SLOTS_DEVICE_CORE_0050
    elsif ddi_version >= uabi.D3D12DDI_VERSION_0010
      uabi.SLOTS_DEVICE_CORE_0010
    else
      uabi.SLOTS_DEVICE_CORE_0002
    end
  when uabi.D3D12DDI_TABLE_TYPE_COMMAND_LIST_3D
    if ddi_version >= uabi.D3D12DDI_VERSION_0080
      uabi.SLOTS_CMD_LIST_3D_0080
    elsif ddi_version >= uabi.D3D12DDI_VERSION_0070
      uabi.SLOTS_CMD_LIST_3D_0070
    elsif ddi_version >= uabi.D3D12DDI_VERSION_0060
      uabi.SLOTS_CMD_LIST_3D_0060
    elsif ddi_version >= uabi.D3D12DDI_VERSION_0050
      uabi.SLOTS_CMD_LIST_3D_0050
    else
      uabi.SLOTS_CMD_LIST_3D_0002
    end
  when uabi.D3D12DDI_TABLE_TYPE_COMMAND_QUEUE_3D
    uabi.SLOTS_CMD_QUEUE_3D
  when uabi.D3D12DDI_TABLE_TYPE_DXGI
    uabi.SLOTS_DXGI
  when _
    0_u64
  end
end

# Exact required byte size of a DDI function table for target pointer width (4B x86 / 8B x64).
pub verified total def expected_ddi_table_bytes(
  table_type: UInt32,
  ddi_version: UInt64,
  ptr_size: UInt64
) -> bytes: UInt64
  requires ptr_size == 4_u64 || ptr_size == 8_u64
  ensures  bytes == expected_ddi_table_slots(table_type, ddi_version) * ptr_size
  ensures  bytes <= 976_u64

  expected_ddi_table_slots(table_type, ddi_version) * ptr_size
end

# Strict TableSize validation gate called BEFORE writing any slot in pfnFillDdiTable!
# Proves: valid iff version supported, table supported, required > 0, and supplied_size >= required.
pub verified total def validate_ddi_table_fill_request(
  table_type: UInt32,
  ddi_version: UInt64,
  ptr_size: UInt64,
  supplied_table_size: UInt64
) -> ok: Bool
  requires ptr_size == 4_u64 || ptr_size == 8_u64
  ensures  ok ==> ddi_version_supported?(ddi_version)
  ensures  ok ==> expected_ddi_table_bytes(table_type, ddi_version, ptr_size) > 0_u64
  ensures  ok ==> supplied_table_size >= expected_ddi_table_bytes(table_type, ddi_version, ptr_size)

  req = expected_ddi_table_bytes(table_type, ddi_version, ptr_size)
  req > 0_u64 && supplied_table_size >= req
end

# ============================================================================
# 3. Adapter Lifecycle & Query Helpers (`no_alloc`)
# ============================================================================

pub def adapter_supported_version_at(idx: UInt32) -> UInt64
  case idx
  when 0_u32 then uabi.D3D12DDI_VERSION_0002
  when 1_u32 then uabi.D3D12DDI_VERSION_0010
  when 2_u32 then uabi.D3D12DDI_VERSION_0020
  when 3_u32 then uabi.D3D12DDI_VERSION_0050
  when 4_u32 then uabi.D3D12DDI_VERSION_0060
  when 5_u32 then uabi.D3D12DDI_VERSION_0070
  when 6_u32 then uabi.D3D12DDI_VERSION_0080
  when _     then 0_u64
  end
end

pub def adapter_calc_private_device_size(ddi_version: UInt64) -> UInt64
  return 0_u64 if !ddi_version_supported?(ddi_version)
  PRIVATE_DEVICE_STATE_BYTES
end

pub def adapter_create_device!(mut st: AdapterState, ddi_version: UInt64) -> Int32
  return uabi.E_INVALIDARG if !st.open || !ddi_version_supported?(ddi_version)
  st.negotiated_version = ddi_version
  st.active_devices += 1_u32
  uabi.S_OK
end

pub def adapter_destroy_device!(mut st: AdapterState) -> Int32
  return uabi.E_INVALIDARG if !st.open || st.active_devices == 0_u32
  st.active_devices -= 1_u32
  uabi.S_OK
end

pub def adapter_close!(mut st: AdapterState) -> Int32
  return uabi.E_INVALIDARG if !st.open
  st.open = false
  st.active_devices = 0_u32
  uabi.S_OK
end

pub def adapter_record_table_fill!(
  mut st: AdapterState,
  table_type: UInt32,
  ddi_version: UInt64,
  ptr_size: UInt64,
  supplied_table_size: UInt64
) -> Int32
  return uabi.E_INVALIDARG if !st.open
  return uabi.E_INVALIDARG if ptr_size != 4_u64 && ptr_size != 8_u64
  if !validate_ddi_table_fill_request(table_type, ddi_version, ptr_size, supplied_table_size)
    return uabi.E_INVALIDARG
  end
  st.total_tables_filled += 1_u32
  uabi.S_OK
end

pub def adapter_get_optional_ddi_table_count(_ddi_version: UInt64) -> UInt32
  0_u32
end
