# Helios D3D12 UMD — Adapter Negotiation & Strict DDI TableSize Validation (`no_alloc`)
# Owns:    UMD12-01 D3D12DDI_ADAPTERFUNCS logic: supported versions (0050/0062/0073/0080/0084),
#          strict TableSize validation BEFORE writing any DDI slot, caps dispatch, optional tables.

module HeliosUmd12Adapter
no_alloc

import abi_types as uabi
import caps_formats as caps

# ============================================================================
# 1. Adapter State & Private Device Sizing
# ============================================================================

pub const PRIVATE_DEVICE_STATE_BYTES: UInt64 = 4096_u64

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
    negotiated_version: uabi.D3D12DDI_BUILD_0084,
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

# Proves exact membership in the 5 supported WDK D3D12 DDI builds (0050/0062/0073/0080/0084).
pub verified total def ddi_version_supported?(ver: UInt64) -> res: Bool
  ensures res == (ver == uabi.D3D12DDI_BUILD_0050 || ver == uabi.D3D12DDI_BUILD_0062 || ver == uabi.D3D12DDI_BUILD_0073 || ver == uabi.D3D12DDI_BUILD_0080 || ver == uabi.D3D12DDI_BUILD_0084)

  ver == uabi.D3D12DDI_BUILD_0050 ||
  ver == uabi.D3D12DDI_BUILD_0062 ||
  ver == uabi.D3D12DDI_BUILD_0073 ||
  ver == uabi.D3D12DDI_BUILD_0080 ||
  ver == uabi.D3D12DDI_BUILD_0084
end

# Returns the exact slot count required for a given (table_type, ddi_version).
# Returns 0 for any unsupported table_type or unsupported ddi_version.
pub verified total def expected_ddi_table_slots(table_type: UInt32, ddi_version: UInt64) -> slots: UInt64
  ensures (!ddi_version_supported?(ddi_version) ==> slots == 0_u64)
  ensures (table_type > uabi.D3D12DDI_TABLE_TYPE_DEVICE_EXT_0075 ==> slots == 0_u64)
  ensures (slots <= 40_u64)

  return 0_u64 if !ddi_version_supported?(ddi_version)
  case table_type
  when uabi.D3D12DDI_TABLE_TYPE_DEVICE_CORE
    if ddi_version >= uabi.D3D12DDI_BUILD_0084
      uabi.SLOTS_DEVICE_CORE_0084
    elsif ddi_version >= uabi.D3D12DDI_BUILD_0073
      uabi.SLOTS_DEVICE_CORE_0073
    else
      uabi.SLOTS_DEVICE_CORE_0050
    end
  when uabi.D3D12DDI_TABLE_TYPE_COMMAND_LIST_3D      then uabi.SLOTS_CMD_LIST_3D
  when uabi.D3D12DDI_TABLE_TYPE_COMMAND_LIST_COMPUTE then uabi.SLOTS_CMD_LIST_COMPUTE
  when uabi.D3D12DDI_TABLE_TYPE_COMMAND_LIST_COPY    then uabi.SLOTS_CMD_LIST_COPY
  when uabi.D3D12DDI_TABLE_TYPE_COMMAND_QUEUE_CORE   then uabi.SLOTS_CMD_QUEUE_CORE
  when uabi.D3D12DDI_TABLE_TYPE_DXGI_BASE_1_6_1      then uabi.SLOTS_DXGI_1_6_1
  when uabi.D3D12DDI_TABLE_TYPE_DEVICE_EXT_0075
    if ddi_version >= uabi.D3D12DDI_BUILD_0073 then uabi.SLOTS_DEVICE_EXT_0075 else 0_u64 end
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
  ensures  bytes <= 320_u64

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
  when 0_u32 then uabi.D3D12DDI_BUILD_0050
  when 1_u32 then uabi.D3D12DDI_BUILD_0062
  when 2_u32 then uabi.D3D12DDI_BUILD_0073
  when 3_u32 then uabi.D3D12DDI_BUILD_0080
  when 4_u32 then uabi.D3D12DDI_BUILD_0084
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

pub def adapter_get_optional_ddi_table_count(ddi_version: UInt64) -> UInt32
  return 0_u32 if !ddi_version_supported?(ddi_version)
  if ddi_version >= uabi.D3D12DDI_BUILD_0073 then 1_u32 else 0_u32 end
end
