# Helios CUDA ICD — Pure Verified CUDA Constants, Chunking & Launch Guards (`no_alloc`)
# Owns:    CUDA_SUCCESS/ERROR_* codes, verified chunk sizing, grid/block/fatbin guards
# Flow:    all helios-cuda-icd modules -> cuda_core
# Failure: pure/total verified functions; never allocates or panics
# Debug:   Verified by tests/core_session_parser_test.dm & helios-cuda-icd/specs.lock

module HeliosCudaIcdCore
no_alloc

# ============================================================================
# 1. Canonical CUDA Driver API Constants (`cuda.h` & `helios_proto::cuda`)
# ============================================================================

pub const CUDA_SUCCESS: UInt32 = 0_u32
pub const CUDA_ERROR_INVALID_VALUE: UInt32 = 1_u32
pub const CUDA_ERROR_OUT_OF_MEMORY: UInt32 = 2_u32
pub const CUDA_ERROR_NOT_INITIALIZED: UInt32 = 3_u32
pub const CUDA_ERROR_NO_DEVICE: UInt32 = 100_u32
pub const CUDA_ERROR_INVALID_DEVICE: UInt32 = 101_u32
pub const CUDA_ERROR_INVALID_HANDLE: UInt32 = 400_u32
pub const CUDA_ERROR_NOT_FOUND: UInt32 = 500_u32
pub const CUDA_ERROR_NOT_READY: UInt32 = 600_u32
pub const CUDA_ERROR_NOT_SUPPORTED: UInt32 = 801_u32

# Advertised CUDA Driver API version (`12060` = CUDA 12.6) & Context API version (`3020` = 64-bit dptr)
pub const HELIOS_CUDA_DRIVER_VERSION: Int32 = 12060_i32
pub const HELIOS_CUDA_CTX_API_VERSION: UInt32 = 3020_u32

# Device attributes (`cuda.h`)
pub const CU_DEVICE_ATTR_MAX_THREADS_PER_BLOCK: Int32 = 1_i32
pub const CU_DEVICE_ATTR_COMPUTE_CAPABILITY_MAJOR: Int32 = 75_i32
pub const CU_DEVICE_ATTR_COMPUTE_CAPABILITY_MINOR: Int32 = 76_i32

# `cuLaunchKernel` `extra` sentinel keys (`cuda.h`)
pub const CU_LAUNCH_PARAM_END: UInt64 = 0_u64
pub const CU_LAUNCH_PARAM_BUFFER_POINTER: UInt64 = 1_u64
pub const CU_LAUNCH_PARAM_BUFFER_SIZE: UInt64 = 2_u64

# `CUdriverProcAddressQueryResult` (`cuda.h`)
pub const CU_GET_PROC_ADDRESS_SUCCESS: Int32 = 0_i32
pub const CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND: Int32 = 1_i32

# Module binary magics & safety caps
pub const MAX_MODULE_IMAGE_BYTES: UInt64 = 268435456_u64 # 256 MiB
pub const MAX_LAUNCH_EXTRA_BYTES: UInt64 = 65536_u64     # 64 KiB
pub const MAX_LAUNCH_BLOCK_THREADS: UInt64 = 1024_u64
pub const MAX_LAUNCH_SHARED_MEM: UInt64 = 232448_u64     # 227 KiB (Ada/Ampere max opt-in)
pub const MAX_ALLOC_BYTES: UInt64 = 137438953472_u64     # 128 GiB
pub const FATBIN_MAGIC_MODERN: UInt32 = 0xBA55ED50_u32
pub const FATBIN_MAGIC_LEGACY: UInt32 = 0x1EE55A01_u32
pub const FATBIN_WRAPPER_MAGIC: UInt32 = 0x466243B1_u32
pub const CTX_STACK_CAPACITY: UInt64 = 64_u64
pub const MAX_CUDA_DEVICES: UInt64 = 16_u64

# ============================================================================
# 2. Formally Verified CUDA Driver API Validation & Bounds Kernels
# ============================================================================

# CUDA Driver spec: `cuInit(flags)` MUST reject any non-zero flags with `CUDA_ERROR_INVALID_VALUE`.
pub verified total def cuda_init_flags_valid?(flags: UInt32) -> res: Bool
  ensures res == (flags == 0_u32)
  flags == 0_u32
end

# Validates device ordinal against enumerated device count (`0 <= ordinal < device_count`).
pub verified total def cuda_device_ordinal_valid?(ordinal: Int32, device_count: Int32) -> res: Bool
  ensures res == (ordinal >= 0_i32 && device_count > 0_i32 && ordinal < device_count)
  ordinal >= 0_i32 && device_count > 0_i32 && ordinal < device_count
end

# CUDA 12 `cuGetProcAddress` v2 symbol dispatch rule (`cuda_version == 0 || cuda_version >= 3020`).
pub verified total def cuda_use_v2_symbol?(cuda_version: Int32) -> res: Bool
  ensures res == (cuda_version == 0_i32 || cuda_version >= 3020_i32)
  cuda_version == 0_i32 || cuda_version >= 3020_i32
end

# Computes max payload chunk for HtoD/DtoH transfers leaving 64B framing headroom, floored at 4 KiB.
pub verified total def cuda_transfer_chunk_size(max_transport_bytes: UInt64) -> res: UInt64
  requires max_transport_bytes <= 1073741824_u64
  ensures  res >= 4096_u64
  ensures  max_transport_bytes >= 4160_u64 ==> res == max_transport_bytes - 64_u64
  ensures  max_transport_bytes < 4160_u64 ==> res == 4096_u64

  sub = if max_transport_bytes >= 64_u64 then max_transport_bytes - 64_u64 else 0_u64 end
  if sub >= 4096_u64 then sub else 4096_u64 end
end

# Computes next chunk byte count for a chunked HtoD/DtoH loop, proving strict progress.
pub verified total def cuda_chunk_step(remaining: UInt64, max_chunk: UInt64) -> res: UInt64
  requires remaining >= 1_u64 && max_chunk >= 4096_u64
  ensures  res >= 1_u64 && res <= remaining && res <= max_chunk
  if remaining <= max_chunk then remaining else max_chunk end
end

# Validates `cuMemAlloc_v2` byte size (`1 <= byte_size <= 128 GiB`).
pub verified total def cuda_mem_alloc_size_valid?(byte_size: UInt64) -> res: Bool
  ensures res == (byte_size >= 1_u64 && byte_size <= 137438953472_u64)
  byte_size >= 1_u64 && byte_size <= MAX_ALLOC_BYTES
end

# Proves non-null, in-bounds, overflow-free CUDA device pointer offset arithmetic.
pub verified total def cuda_devptr_add_safe(
  base: UInt64,
  offset: UInt64,
  alloc_size: UInt64
) -> res: UInt64?
  requires base <= 18446744073709551615_u64
  ensures  match res
    when Some(p) then base > 0_u64 && offset <= alloc_size && p >= base && p - base == offset
    when None    then base == 0_u64 || offset > alloc_size || base > UInt64::MAX - offset
  end

  return None if base == 0_u64 || offset > alloc_size
  return None if base > UInt64::MAX - offset
  Some(base + offset)
end

# Validates `cuLaunchKernel` grid/block dimensions and dynamic shared memory bounds.
pub verified total def cuda_grid_launch_dims_valid?(
  grid_x: UInt64,
  grid_y: UInt64,
  grid_z: UInt64,
  block_x: UInt64,
  block_y: UInt64,
  block_z: UInt64,
  shared_mem_bytes: UInt64
) -> res: Bool
  requires grid_x <= 2147483647_u64 && grid_y <= 65535_u64 && grid_z <= 65535_u64
  requires block_x <= 1024_u64 && block_y <= 1024_u64 && block_z <= 64_u64
  ensures  res ==> (grid_x >= 1_u64 && grid_y >= 1_u64 && grid_z >= 1_u64)
  ensures  res ==> (block_x >= 1_u64 && block_y >= 1_u64 && block_z >= 1_u64)
  ensures  res ==> (block_x * block_y * block_z <= 1024_u64)
  ensures  res ==> shared_mem_bytes <= 232448_u64

  return false if grid_x == 0_u64 || grid_y == 0_u64 || grid_z == 0_u64
  return false if block_x == 0_u64 || block_y == 0_u64 || block_z == 0_u64
  return false if shared_mem_bytes > 232448_u64
  return false if block_x * block_y > 1024_u64
  block_x * block_y * block_z <= 1024_u64
end

# Proves raw CUDA fatbin total byte length (`headerSize + fatSize`) is bounded in `[16, 256 MiB]`.
pub verified total def cuda_fatbin_total_len_verified(
  magic: UInt32,
  header_size: UInt64,
  fat_size: UInt64
) -> res: UInt64?
  requires header_size <= 65535_u64
  ensures  match res
    when Some(total) then (magic == 0xBA55ED50_u32 || magic == 0x1EE55A01_u32) && header_size >= 16_u64 && total == header_size + fat_size && total >= 16_u64 && total <= 268435456_u64
    when None        then (magic != 0xBA55ED50_u32 && magic != 0x1EE55A01_u32) || header_size < 16_u64 || fat_size > 268435456_u64 - header_size
  end

  if magic != FATBIN_MAGIC_MODERN && magic != FATBIN_MAGIC_LEGACY
    return None
  end
  return None if header_size < 16_u64
  return None if fat_size > MAX_MODULE_IMAGE_BYTES - header_size
  Some(header_size + fat_size)
end

# Proves ELF64 cubin segment/section range end `offset + size` is overflow-free and `<= 256 MiB`.
pub verified total def cuda_elf64_range_end_verified(
  offset: UInt64,
  size: UInt64
) -> res: UInt64?
  ensures match res
    when Some(end_pos) then offset <= 268435456_u64 && size <= 268435456_u64 - offset && end_pos == offset + size && end_pos <= 268435456_u64
    when None          then offset > 268435456_u64 || size > 268435456_u64 - offset
  end

  return None if offset > MAX_MODULE_IMAGE_BYTES
  return None if size > MAX_MODULE_IMAGE_BYTES - offset
  Some(offset + size)
end

pub verified total def cuda_handle_id_valid?(handle_id: UInt64) -> res: Bool
  ensures res == (handle_id != 0_u64)
  handle_id != 0_u64
end

# ============================================================================
# 3. Formally Verified Thread-Local Context Stack (`CudaContextStack`, `#[repr(C)]`)
# ============================================================================

#[repr(C)]
pub struct CudaContextStack
  depth: UInt64
  explicitly_unbound: UInt8
  _pad0: UInt8
  _pad1: UInt16
  _pad2: UInt32
  entries: FixedArray[UInt64, 64]

  invariant @depth <= 64_u64
  invariant @explicitly_unbound <= 1_u8
end

impl CudaContextStack
  pub verified total def create -> res: CudaContextStack
    ensures res.depth == 0_u64 && res.explicitly_unbound == 0_u8

    CudaContextStack.new(
      depth: 0_u64,
      explicitly_unbound: 0_u8,
      _pad0: 0_u8,
      _pad1: 0_u16,
      _pad2: 0_u32,
      entries: FixedArray.filled(0_u64)
    )
  end

  pub verified total def depth -> res: UInt64
    ensures res == @depth && res <= 64_u64
    @depth
  end

  pub verified total def is_explicitly_unbound? -> res: Bool
    ensures res == (@explicitly_unbound == 1_u8)
    @explicitly_unbound == 1_u8
  end

  pub verified total def current_ctx -> res: UInt64
    ensures @depth == 0_u64 ==> res == 0_u64
    return 0_u64 if @depth == 0_u64
    @entries[@depth - 1_u64]
  end

  pub verified total def push_ctx!(ctx_id: UInt64) -> res: Bool
    ensures ctx_id == 0_u64 ==> !res
    ensures res ==> (@depth >= 1_u64 && @explicitly_unbound == 0_u8)

    return false if ctx_id == 0_u64 || @depth >= 64_u64
    @entries[@depth] = ctx_id
    @depth += 1_u64
    @explicitly_unbound = 0_u8
    true
  end

  pub verified total def pop_ctx! -> res: UInt64
    ensures @depth == 0_u64 ==> @explicitly_unbound == 1_u8

    if @depth == 0_u64
      @explicitly_unbound = 1_u8
      return 0_u64
    end
    @depth -= 1_u64
    val = @entries[@depth]
    @entries[@depth] = 0_u64
    if @depth == 0_u64
      @explicitly_unbound = 1_u8
    end
    val
  end

  pub verified total def set_current!(ctx_id: UInt64) -> res: Bool
    ensures ctx_id != 0_u64 && res ==> (@depth >= 1_u64 && @explicitly_unbound == 0_u8)

    if ctx_id == 0_u64
      if @depth > 0_u64
        @depth -= 1_u64
        @entries[@depth] = 0_u64
      end
      @explicitly_unbound = if @depth == 0_u64 then 1_u8 else 0_u8 end
      return true
    end
    @explicitly_unbound = 0_u8
    if @depth > 0_u64
      @entries[@depth - 1_u64] = ctx_id
      return true
    end
    @entries[0] = ctx_id
    @depth = 1_u64
    true
  end

  # Resolves effective context ID using CUDA Driver fallback rules (`lib.rs:240-268`).
  pub verified total def effective_ctx(default_ctx: UInt64) -> res: UInt64
    ensures @depth == 0_u64 && @explicitly_unbound == 1_u8 ==> res == 0_u64
    ensures @depth == 0_u64 && @explicitly_unbound == 0_u8 ==> res == default_ctx

    if @depth > 0_u64
      top = @entries[@depth - 1_u64]
      return top if top != 0_u64
    end
    return 0_u64 if @explicitly_unbound == 1_u8
    default_ctx
  end
end

# ============================================================================
# 4. Formally Verified Primary Context Table (`CudaPrimaryCtxTable`, `#[repr(C)]`)
# ============================================================================

#[repr(C)]
pub struct CudaPrimaryCtxTable
  device_count: UInt64
  ctx_ids: FixedArray[UInt64, 16]
  refcounts: FixedArray[UInt32, 16]
  flags: FixedArray[UInt32, 16]

  invariant @device_count <= 16_u64
end

impl CudaPrimaryCtxTable
  pub verified total def create(device_count: UInt64) -> res: CudaPrimaryCtxTable
    requires device_count <= 16_u64
    ensures  res.device_count == device_count

    CudaPrimaryCtxTable.new(
      device_count: device_count,
      ctx_ids: FixedArray.filled(0_u64),
      refcounts: FixedArray.filled(0_u32),
      flags: FixedArray.filled(0_u32)
    )
  end

  pub verified total def refcount_of(ordinal: UInt64) -> res: UInt32
    ensures ordinal >= @device_count ==> res == 0_u32
    return 0_u32 if ordinal >= @device_count
    @refcounts[ordinal]
  end

  pub verified total def is_active?(ordinal: UInt64) -> res: Bool
    ensures ordinal >= @device_count ==> !res
    return false if ordinal >= @device_count
    @refcounts[ordinal] > 0_u32 && @ctx_ids[ordinal] != 0_u64
  end

  pub verified total def flags_of(ordinal: UInt64) -> res: UInt32
    ensures ordinal >= @device_count ==> res == 0_u32
    return 0_u32 if ordinal >= @device_count
    @flags[ordinal]
  end

  pub verified total def set_flags!(ordinal: UInt64, new_flags: UInt32) -> res: Bool
    ensures ordinal >= @device_count ==> !res
    return false if ordinal >= @device_count
    @flags[ordinal] = new_flags
    true
  end

  pub verified total def retain!(ordinal: UInt64, new_ctx_id: UInt64) -> res: UInt64
    ensures ordinal >= @device_count ==> res == 0_u64
    ensures new_ctx_id == 0_u64 ==> res == 0_u64

    return 0_u64 if ordinal >= @device_count || new_ctx_id == 0_u64
    if @refcounts[ordinal] == 0_u32
      @ctx_ids[ordinal] = new_ctx_id
      @refcounts[ordinal] = 1_u32
      return new_ctx_id
    end
    if @refcounts[ordinal] < 0xFFFFFFFF_u32
      @refcounts[ordinal] += 1_u32
    end
    @ctx_ids[ordinal]
  end

  # Decrements refcount; returns the `ctx_id` to destroy if refcount reached 0, else 0.
  pub verified total def release!(ordinal: UInt64) -> res: UInt64
    ensures ordinal >= @device_count ==> res == 0_u64

    return 0_u64 if ordinal >= @device_count
    rc = @refcounts[ordinal]
    return 0_u64 if rc == 0_u32
    if rc == 1_u32
      old_id = @ctx_ids[ordinal]
      @ctx_ids[ordinal] = 0_u64
      @refcounts[ordinal] = 0_u32
      return old_id
    end
    @refcounts[ordinal] = rc - 1_u32
    0_u64
  end

  # Force-resets primary context regardless of refcount; returns destroyed `ctx_id` or 0.
  pub verified total def reset!(ordinal: UInt64) -> res: UInt64
    ensures ordinal >= @device_count ==> res == 0_u64

    return 0_u64 if ordinal >= @device_count
    old_id = @ctx_ids[ordinal]
    @ctx_ids[ordinal] = 0_u64
    @refcounts[ordinal] = 0_u32
    old_id
  end
end
