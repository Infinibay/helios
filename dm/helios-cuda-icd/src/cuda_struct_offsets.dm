# Helios CUDA ICD — Named CUDA Driver API C-ABI Constants & Offsets (`no_alloc`)
# Owns:    Canonical CUDA error/attribute codes, fatbin/PTX header offsets, and cache/table sizing constants
# Flow:    cuda_abi.dm (Win64 freestanding) & cdylib_cuda.dm (Linux live ICD) -> cuda_struct_offsets
# Failure: pure constants & total verified helpers; never allocates or fails
# Debug:   HELIOS_DEBUG=gpu (verified by tests/cdylib_cuda_test.dm & tests/cuda_abi_test.dm)

module HeliosCudaStructOffsets
no_alloc

# Fatbin header layout (`0xBA55ED50`): magic(4), version(2), header_size(2), size(8)
pub const CUDA_FATBIN_MAGIC: UInt32 = 0xBA55ED50_u32
pub const CUDA_FATBIN_OFF_HDR_SIZE: Int64 = 6
pub const CUDA_FATBIN_OFF_PAYLOAD_SIZE: Int64 = 8
pub const CUDA_MAX_PTX_SCAN_BYTES: Int64 = 16777216

# Static BSS caches & scratch buffer sizes (zero heap allocation on hot paths)
pub const CUDA_SHM_RX_SCRATCH_BYTES: UInt64 = 65536_u64
pub const CUDA_LAUNCH_SCRATCH_BYTES: UInt64 = 4096_u64
pub const CUDA_PINFO_CACHE_SLOTS: Int64 = 64
pub const CUDA_PINFO_MAX_PARAMS: Int64 = 32
pub const CUDA_HOST_ALLOC_TABLE_SLOTS: Int64 = 64
pub const CUDA_CTX_STACK_MAX_DEPTH: UInt64 = 8_u64

# Wire `RESP_TAG_DATA` header layout: tag(1), cu_result(4), data_len(4), payload[data_len]
pub const CUDA_RESP_DATA_HDR_SIZE: UInt64 = 9_u64
pub const CUDA_RESP_DATA_OFF_TAG: UInt64 = 0_u64
pub const CUDA_RESP_DATA_OFF_RESULT: UInt64 = 1_u64
pub const CUDA_RESP_DATA_OFF_LEN: UInt64 = 5_u64

# Wire `OP_CUDA_LAUNCH_KERNEL` fixed header offsets inside static BSS launch scratch
pub const CUDA_LAUNCH_OFF_CTX_ID: Int64 = 0
pub const CUDA_LAUNCH_OFF_FUNC_ID: Int64 = 8
pub const CUDA_LAUNCH_OFF_GX: Int64 = 16
pub const CUDA_LAUNCH_OFF_GY: Int64 = 20
pub const CUDA_LAUNCH_OFF_GZ: Int64 = 24
pub const CUDA_LAUNCH_OFF_BX: Int64 = 28
pub const CUDA_LAUNCH_OFF_BY: Int64 = 32
pub const CUDA_LAUNCH_OFF_BZ: Int64 = 36
pub const CUDA_LAUNCH_OFF_SHARED_MEM: Int64 = 40
pub const CUDA_LAUNCH_OFF_STREAM_ID: Int64 = 44
pub const CUDA_LAUNCH_OFF_PARAM_COUNT: Int64 = 52
pub const CUDA_LAUNCH_HDR_SIZE: Int64 = 56

# Verified helper proving `CUDA_RESP_DATA_HDR_SIZE + step` fits inside an observed BulkArena/inline slice.
pub verified total def cuda_resp_data_slice_ok?(total_slice_len: UInt64, expected_data_len: UInt64) -> res: Bool
  requires expected_data_len <= UInt64::MAX - 9_u64
  ensures  res == (total_slice_len >= 9_u64 + expected_data_len)

  total_slice_len >= 9_u64 + expected_data_len
end
