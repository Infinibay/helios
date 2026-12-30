# Helios Host — Real Dynamic CUDA Driver API Execution Engine (`CudaSessionEngine`)
# Owns:    Per-VM CUDA contexts, VRAM allocs (backed by HeliosVramLedger), pinned SHM DMA, 8-slot async HtoD ring, modules/streams/events
# Flow:    session -> cuda_exec.{dispatch_no_vram_op!, dispatch_op!, memcpy_htod*_raw!} -> cuda_abi.CudaDriverTable -> libcuda.so.1
# Failure: non-zero CUresult logs human-readable dt.format_cuda_error (cu_result_name); teardown destroys pinned ring BEFORE cuCtxDestroy_v2
# Debug:   HELIOS_DEBUG=gpu traces CUDA failures and pinned-SHM registration via helios_proto.debug_trace (0 ns when 0)

module HeliosHostCudaExec

import std.core.endian as endian
import std.os.ffi as ffi
import gpu_backend as gpu
import vram_ledger as ledger
import cuda_abi as cabi
import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.events as events
import helios_proto.debug_trace as dt
import helios_shm.layout as shm_layout

# Re-export ABI constants, contracts, encoders, and driver table for caller/test compatibility
pub const CUDA_RESP_TAG_STATUS: UInt8 = cabi.CUDA_RESP_TAG_STATUS
pub const CUDA_RESP_TAG_I32: UInt8 = cabi.CUDA_RESP_TAG_I32
pub const CUDA_RESP_TAG_U64: UInt8 = cabi.CUDA_RESP_TAG_U64
pub const CUDA_RESP_TAG_MEM_INFO: UInt8 = cabi.CUDA_RESP_TAG_MEM_INFO
pub const CUDA_RESP_TAG_NAME: UInt8 = cabi.CUDA_RESP_TAG_NAME
pub const CUDA_RESP_TAG_DATA: UInt8 = cabi.CUDA_RESP_TAG_DATA
pub const CUDA_RESP_TAG_F32: UInt8 = cabi.CUDA_RESP_TAG_F32
pub const CUDA_RESP_TAG_I32_PAIR: UInt8 = cabi.CUDA_RESP_TAG_I32_PAIR
pub const CUDA_RESP_TAG_PARAM_INFO: UInt8 = cabi.CUDA_RESP_TAG_PARAM_INFO
pub const CUDA_MAX_ALLOC_BYTES: UInt64 = cabi.CUDA_MAX_ALLOC_BYTES
pub const CUDA_MAX_TRANSFER_BYTES: UInt64 = cabi.CUDA_MAX_TRANSFER_BYTES
pub const CUDA_MAX_MODULE_BYTES: UInt64 = cabi.CUDA_MAX_MODULE_BYTES
pub const CUDA_MAX_KERNEL_PARAMS: UInt64 = cabi.CUDA_MAX_KERNEL_PARAMS
pub const CUDA_MAX_EXTRA_BYTES: UInt64 = cabi.CUDA_MAX_EXTRA_BYTES
pub const CUDA_MAX_MEMSET_D32_COUNT: UInt64 = cabi.CUDA_MAX_MEMSET_D32_COUNT

pub type CudaDriverTable = cabi.CudaDriverTable

pub def cuda_launch_dims_valid?(gx: UInt32, gy: UInt32, gz: UInt32, bx: UInt32, by: UInt32, bz: UInt32) -> Bool = cabi.cuda_launch_dims_valid?(gx, gy, gz, bx, by, bz)
pub def cuda_alloc_bytes_valid?(bytes: UInt64, max_bytes: UInt64) -> Bool = cabi.cuda_alloc_bytes_valid?(bytes, max_bytes)
pub def cuda_copy_range_valid?(offset: UInt64, len: UInt64, total_size: UInt64) -> Bool = cabi.cuda_copy_range_valid?(offset, len, total_size)
pub def cuda_memset_d32_bytes(count: UInt64) -> UInt64 = cabi.cuda_memset_d32_bytes(count)
pub def cuda_resp_tag_valid?(tag: UInt8) -> Bool = cabi.cuda_resp_tag_valid?(tag)
pub def cuda_param_count_valid?(count: UInt64) -> Bool = cabi.cuda_param_count_valid?(count)
pub def cuda_chunk_steps(total_bytes: UInt64) -> UInt64 = cabi.cuda_chunk_steps(total_bytes)
pub def cuda_packed_params_size(sizes: FixedArray[UInt64, 16], count: Size) -> UInt64 = cabi.cuda_packed_params_size(sizes, count)

pub def encode_cuda_resp_status(cu_result: UInt32) -> Array[UInt8] = cabi.encode_cuda_resp_status(cu_result)
pub def encode_cuda_resp_i32(cu_result: UInt32, value: Int32) -> Array[UInt8] = cabi.encode_cuda_resp_i32(cu_result, value)
pub def encode_cuda_resp_u64(cu_result: UInt32, value: UInt64) -> Array[UInt8] = cabi.encode_cuda_resp_u64(cu_result, value)
pub def encode_cuda_resp_mem_info(cu_result: UInt32, free_bytes: UInt64, total_bytes: UInt64) -> Array[UInt8] = cabi.encode_cuda_resp_mem_info(cu_result, free_bytes, total_bytes)
pub def encode_cuda_resp_name(cu_result: UInt32, name: StrView) -> Array[UInt8] = cabi.encode_cuda_resp_name(cu_result, name)
pub def encode_cuda_resp_data(cu_result: UInt32, data: Bytes) -> Array[UInt8] = cabi.encode_cuda_resp_data(cu_result, data)
pub def encode_cuda_resp_f32_bits(cu_result: UInt32, f32_bits: UInt32) -> Array[UInt8] = cabi.encode_cuda_resp_f32_bits(cu_result, f32_bits)
pub def encode_cuda_resp_i32_pair(cu_result: UInt32, a: Int32, b: Int32) -> Array[UInt8] = cabi.encode_cuda_resp_i32_pair(cu_result, a, b)
pub def encode_cuda_resp_param_info(cu_result: UInt32, offsets: Array[UInt32], sizes: Array[UInt32]) -> Array[UInt8] = cabi.encode_cuda_resp_param_info(cu_result, offsets, sizes)

# ============================================================================
# Internal Handle / Buffer Helpers
# ============================================================================

def cu_ptr_from_u64(addr: UInt64) -> RawPtr
  trusted(reason: "reconstructing opaque CUDA handle pointer from u64") do
    ffi.u64_to_ptr(addr)
  end
end

def read_cstr_bytes(buf: Bytes, max_len: UInt64) -> String
  mut out = String.with_capacity(64)
  mut i: UInt64 = 0_u64
  while i < max_len && i < buf.size
    b = buf[i]
    break if b == 0_u8
    out.push_byte!(b)
    i += 1_u64
  end
  out
end

def write_u64_at!(mut buf: Array[UInt8], off: UInt64, v: UInt64)
  le = endian.write_le_u64(v)
  for i in 0_u64...8_u64
    buf[off + i] = le[i.to_i64]
  end
end

def stamp_dtoh_reply_hdr!(mut resp: Array[UInt8], rc: UInt32, sz: UInt64)
  resp[0] = CUDA_RESP_TAG_DATA
  r_le = endian.write_le_u32(rc)
  resp[1] = r_le[0]; resp[2] = r_le[1]; resp[3] = r_le[2]; resp[4] = r_le[3]
  l_le = endian.write_le_u32(sz.to_u32)
  resp[5] = l_le[0]; resp[6] = l_le[1]; resp[7] = l_le[2]; resp[8] = l_le[3]
end

# ============================================================================
# Per-Session CUDA Resource Tables & `CudaSessionEngine`
# ============================================================================

struct CudaCtxEntry
  ctx_id: UInt64
  raw_ctx: UInt64
  ordinal: Int32
  owner_group_id: UInt64
  alive: Bool
end

struct CudaAllocEntry
  ctx_id: UInt64
  device_ptr: UInt64
  size: UInt64
  owner_group_id: UInt64
  alive: Bool
end

struct CudaModuleEntry
  module_id: UInt64
  ctx_id: UInt64
  raw_module: UInt64
  owner_group_id: UInt64
  alive: Bool
end

struct CudaFuncEntry
  func_id: UInt64
  ctx_id: UInt64
  module_id: UInt64
  raw_func: UInt64
  alive: Bool
end

struct CudaStreamEntry
  stream_id: UInt64
  ctx_id: UInt64
  raw_stream: UInt64
  owner_group_id: UInt64
  alive: Bool
end

struct CudaEventEntry
  event_id: UInt64
  ctx_id: UInt64
  raw_event: UInt64
  owner_group_id: UInt64
  alive: Bool
end

pub struct CudaDispatchReply
  payload: Array[UInt8]
  pressure_event: Option[events.VramPressureEvent]
end

pub struct CudaSessionEngine
  driver: CudaDriverTable
  initialized: Bool
  active_ctx_id: UInt64
  debug_mask: UInt32
  pinned_shm_addr: UInt64
  pinned_shm_len: UInt64
  pending_shm_addr: UInt64
  pending_shm_len: UInt64
  pinned_ring_ptrs: FixedArray[UInt64, 8]
  pinned_ring_caps: FixedArray[UInt64, 8]
  pinned_ring_events: FixedArray[UInt64, 8]
  pinned_ring_busy: FixedArray[Bool, 8]
  pinned_ring_cursor: UInt64
  pinned_ring_ctx_id: UInt64
  dtoh_pinned_ptr: UInt64
  dtoh_pinned_cap: UInt64
  dtoh_pinned_ctx_id: UInt64
  launch_flat_params: Array[UInt8]
  launch_offsets: Array[UInt64]
  launch_ptr_table: Array[UInt8]
  contexts: Array[CudaCtxEntry]
  allocs: Array[CudaAllocEntry]
  modules: Array[CudaModuleEntry]
  funcs: Array[CudaFuncEntry]
  streams: Array[CudaStreamEntry]
  events_tbl: Array[CudaEventEntry]
  next_ctx_id: UInt64
  next_mod_id: UInt64
  next_func_id: UInt64
  next_stream_id: UInt64
  next_event_id: UInt64
end

impl CudaSessionEngine
  pub def create(enable_driver: Bool) -> CudaSessionEngine
    drv = if enable_driver then CudaDriverTable.load else CudaDriverTable.empty end
    CudaSessionEngine.new(
      driver: take drv, initialized: false, active_ctx_id: 0_u64,
      debug_mask: dt.debug_mask_from_env,
      pinned_shm_addr: 0_u64, pinned_shm_len: 0_u64,
      pending_shm_addr: 0_u64, pending_shm_len: 0_u64,
      pinned_ring_ptrs: FixedArray.filled(0_u64), pinned_ring_caps: FixedArray.filled(0_u64),
      pinned_ring_events: FixedArray.filled(0_u64), pinned_ring_busy: FixedArray.filled(false),
      pinned_ring_cursor: 0_u64, pinned_ring_ctx_id: 0_u64,
      dtoh_pinned_ptr: 0_u64, dtoh_pinned_cap: 0_u64, dtoh_pinned_ctx_id: 0_u64,
      launch_flat_params: Array[UInt8].with_capacity(512_u64),
      launch_offsets: Array[UInt64].with_capacity(32_u64),
      launch_ptr_table: Array[UInt8].filled(256_u64, 0_u8),
      contexts: Array[CudaCtxEntry].new, allocs: Array[CudaAllocEntry].new,
      modules: Array[CudaModuleEntry].new, funcs: Array[CudaFuncEntry].new,
      streams: Array[CudaStreamEntry].new, events_tbl: Array[CudaEventEntry].new,
      next_ctx_id: 1_u64, next_mod_id: 1_u64, next_func_id: 1_u64,
      next_stream_id: 1_u64, next_event_id: 1_u64
    )
  end

  pub def available? -> Bool = @driver.available?
  pub def pinned_shm_registered? -> Bool = @pinned_shm_len > 0_u64

  def log_cu_err(cid: UInt64, op_label: StrView, rc: UInt32, detail: StrView)
    return if rc == gpu.CUDA_SUCCESS
    if @debug_mask != 0_u32
      dt.log_error_line(dt.format_cuda_error("helios-host", cid, op_label, rc, detail))
    end
  end

  # ---- Pinned SHM DMA Registration & 8-Slot Pinned Async HtoD Ring ----

  def try_pin_shm_range!(base_addr: UInt64, byte_len: UInt64) -> Bool
    return false if !@driver.available? || Ffi.null?(@driver.fn_mem_host_register)
    return false if base_addr == 0_u64 || byte_len == 0_u64
    return true if @pinned_shm_addr == base_addr && @pinned_shm_len == byte_len
    return false if ensure_init! != gpu.CUDA_SUCCESS
    base_ptr = cu_ptr_from_u64(base_addr)
    rc = trusted(reason: "pinning contiguous VM ShmRegion via cuMemHostRegister_v2(PORTABLE|DEVICEMAP)") do
      Ffi.call[UInt32](@driver.fn_mem_host_register, base_ptr, byte_len, cabi.CU_MEMHOSTREGISTER_PORTABLE | cabi.CU_MEMHOSTREGISTER_DEVICEMAP)
    end
    ok = if rc == gpu.CUDA_SUCCESS
      true
    else
      rc2 = trusted(reason: "pinning contiguous VM ShmRegion via cuMemHostRegister_v2(PORTABLE)") do
        Ffi.call[UInt32](@driver.fn_mem_host_register, base_ptr, byte_len, cabi.CU_MEMHOSTREGISTER_PORTABLE)
      end
      rc2 == gpu.CUDA_SUCCESS
    end
    if ok
      @pinned_shm_addr = base_addr
      @pinned_shm_len = byte_len
      @pending_shm_addr = 0_u64
      @pending_shm_len = 0_u64
      dt.trace_category_line(@debug_mask, dt.TRACE_GPU, "helios-host", "cuda_pin_shm", "pinned len=#{byte_len}")
    end
    ok
  end

  pub def register_pinned_shm!(base_ptr: RawPtr, byte_len: UInt64) -> Bool
    return false if !@driver.available? || Ffi.null?(@driver.fn_mem_host_register)
    return false if Ffi.null?(base_ptr) || byte_len == 0_u64
    base_addr = ffi.ptr_to_u64(base_ptr)
    return true if @pinned_shm_addr == base_addr && @pinned_shm_len == byte_len
    unregister_pinned_shm!
    return true if try_pin_shm_range!(base_addr, byte_len)
    @pending_shm_addr = base_addr
    @pending_shm_len = byte_len
    false
  end

  pub def unregister_pinned_shm!
    @pending_shm_addr = 0_u64
    @pending_shm_len = 0_u64
    return if @pinned_shm_len == 0_u64 || @pinned_shm_addr == 0_u64
    addr = @pinned_shm_addr
    @pinned_shm_addr = 0_u64
    @pinned_shm_len = 0_u64
    if @driver.available? && !Ffi.null?(@driver.fn_mem_host_unregister)
      trusted(reason: "unregistering pinned VM ShmRegion via cuMemHostUnregister") do
        _ = Ffi.call[UInt32](@driver.fn_mem_host_unregister, cu_ptr_from_u64(addr))
      end
    end
  end

  def destroy_pinned_ring!
    if @driver.available? && @pinned_ring_ctx_id != 0_u64 && bind_ctx!(@pinned_ring_ctx_id) == gpu.CUDA_SUCCESS
      for i in 0...8
        if @pinned_ring_events[i] != 0_u64 && !Ffi.null?(@driver.fn_event_destroy)
          trusted(reason: "destroying pinned async ring CUevent while owning CUcontext is alive") do
            _ = Ffi.call[UInt32](@driver.fn_event_destroy, cu_ptr_from_u64(@pinned_ring_events[i]))
          end
        end
        if @pinned_ring_ptrs[i] != 0_u64 && !Ffi.null?(@driver.fn_mem_free_host)
          trusted(reason: "freeing pinned async staging buffer via cuMemFreeHost while owning CUcontext is alive") do
            _ = Ffi.call[UInt32](@driver.fn_mem_free_host, cu_ptr_from_u64(@pinned_ring_ptrs[i]))
          end
        end
      end
    end
    @pinned_ring_ptrs = FixedArray.filled(0_u64)
    @pinned_ring_caps = FixedArray.filled(0_u64)
    @pinned_ring_events = FixedArray.filled(0_u64)
    @pinned_ring_busy = FixedArray.filled(false)
    @pinned_ring_cursor = 0_u64
    @pinned_ring_ctx_id = 0_u64
  end

  def destroy_dtoh_pinned!
    if @driver.available? && @dtoh_pinned_ptr != 0_u64 && @dtoh_pinned_ctx_id != 0_u64 && !Ffi.null?(@driver.fn_mem_free_host)
      if bind_ctx!(@dtoh_pinned_ctx_id) == gpu.CUDA_SUCCESS
        trusted(reason: "freeing reusable pinned DtoH staging buffer via cuMemFreeHost before cuCtxDestroy_v2") do
          _ = Ffi.call[UInt32](@driver.fn_mem_free_host, cu_ptr_from_u64(@dtoh_pinned_ptr))
        end
      end
    end
    @dtoh_pinned_ptr = 0_u64
    @dtoh_pinned_cap = 0_u64
    @dtoh_pinned_ctx_id = 0_u64
  end

  def ensure_dtoh_pinned!(cid: UInt64, needed_bytes: UInt64) -> Option[UInt64]
    return None if !@driver.available? || Ffi.null?(@driver.fn_mem_alloc_host) || needed_bytes == 0_u64 || needed_bytes > CUDA_MAX_TRANSFER_BYTES
    if @dtoh_pinned_ctx_id != 0_u64 && @dtoh_pinned_ctx_id != cid
      destroy_dtoh_pinned!
      return None if bind_ctx!(cid) != gpu.CUDA_SUCCESS
    end
    return Some(@dtoh_pinned_ptr) if @dtoh_pinned_ptr != 0_u64 && @dtoh_pinned_cap >= needed_bytes
    if @dtoh_pinned_ptr != 0_u64 && !Ffi.null?(@driver.fn_mem_free_host)
      trusted(reason: "freeing undersized pinned DtoH staging buffer before grow") do
        _ = Ffi.call[UInt32](@driver.fn_mem_free_host, cu_ptr_from_u64(@dtoh_pinned_ptr))
      end
      @dtoh_pinned_ptr = 0_u64
      @dtoh_pinned_cap = 0_u64
    end
    alloc_sz = if needed_bytes < 65536_u64 then 65536_u64 else needed_bytes end
    mut p_out = Array[UInt8].filled(8_u64, 0_u8)
    rc_a = trusted(reason: "allocating reusable pinned DtoH staging buffer via cuMemAllocHost_v2") do
      Ffi.call[UInt32](@driver.fn_mem_alloc_host, p_out.as_mut_ptr, alloc_sz)
    end
    return None if rc_a != gpu.CUDA_SUCCESS
    @dtoh_pinned_ptr = endian.read_le_u64(p_out.as_bytes, 0_u64)
    @dtoh_pinned_cap = alloc_sz
    @dtoh_pinned_ctx_id = cid
    Some(@dtoh_pinned_ptr)
  end

  def retire_pinned_ring!
    return if !@driver.available? || Ffi.null?(@driver.fn_event_query)
    for i in 0...8
      if @pinned_ring_busy[i] && @pinned_ring_events[i] != 0_u64
        rc = trusted(reason: "non-blocking cuEventQuery on async pinned HtoD staging slot") do
          Ffi.call[UInt32](@driver.fn_event_query, cu_ptr_from_u64(@pinned_ring_events[i]))
        end
        if rc == gpu.CUDA_SUCCESS then @pinned_ring_busy[i] = false end
      end
    end
  end

  def acquire_pinned_ring_slot!(cid: UInt64, needed_bytes: UInt64) -> Option[Int64]
    return None if !@driver.available? || Ffi.null?(@driver.fn_mem_alloc_host) || Ffi.null?(@driver.fn_event_create)
    if @pinned_ring_ctx_id != 0_u64 && @pinned_ring_ctx_id != cid
      destroy_pinned_ring!
      return None if bind_ctx!(cid) != gpu.CUDA_SUCCESS
    end
    if @pinned_ring_ctx_id == 0_u64 then @pinned_ring_ctx_id = cid end
    retire_pinned_ring!
    s = (@pinned_ring_cursor & 7_u64).to_int
    @pinned_ring_cursor = (@pinned_ring_cursor + 1_u64) & 7_u64
    if @pinned_ring_busy[s] && @pinned_ring_events[s] != 0_u64
      _ = trusted(reason: "waiting on recycled pinned async staging slot event") do
        Ffi.call[UInt32](@driver.fn_event_synchronize, cu_ptr_from_u64(@pinned_ring_events[s]))
      end
      @pinned_ring_busy[s] = false
    end
    if @pinned_ring_caps[s] < needed_bytes
      if @pinned_ring_ptrs[s] != 0_u64 && !Ffi.null?(@driver.fn_mem_free_host)
        trusted(reason: "freeing undersized pinned staging slot before grow") do
          _ = Ffi.call[UInt32](@driver.fn_mem_free_host, cu_ptr_from_u64(@pinned_ring_ptrs[s]))
        end
        @pinned_ring_ptrs[s] = 0_u64; @pinned_ring_caps[s] = 0_u64
      end
      alloc_sz = if needed_bytes < 65536_u64 then 65536_u64 else needed_bytes end
      mut p_out = Array[UInt8].filled(8_u64, 0_u8)
      rc_a = trusted(reason: "allocating pinned host staging buffer via cuMemAllocHost_v2") do
        Ffi.call[UInt32](@driver.fn_mem_alloc_host, p_out.as_mut_ptr, alloc_sz)
      end
      return None if rc_a != gpu.CUDA_SUCCESS
      @pinned_ring_ptrs[s] = endian.read_le_u64(p_out.as_bytes, 0_u64)
      @pinned_ring_caps[s] = alloc_sz
    end
    if @pinned_ring_events[s] == 0_u64
      mut ev_out = Array[UInt8].filled(8_u64, 0_u8)
      rc_e = trusted(reason: "creating pinned async ring CUevent(DISABLE_TIMING)") do
        Ffi.call[UInt32](@driver.fn_event_create, ev_out.as_mut_ptr, cabi.CU_EVENT_DISABLE_TIMING)
      end
      return None if rc_e != gpu.CUDA_SUCCESS
      @pinned_ring_events[s] = endian.read_le_u64(ev_out.as_bytes, 0_u64)
    end
    Some(s)
  end

  # ---- O(1) Handle Resolution & Context Binding ----

  pub def live_alloc_count -> UInt64
    mut c: UInt64 = 0_u64
    for i in 0_u64...@allocs.size.to_u64
      if @allocs[i].alive then c += 1_u64 end
    end
    c
  end

  pub def live_context_count -> UInt64
    mut c: UInt64 = 0_u64
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive then c += 1_u64 end
    end
    c
  end

  def ensure_init! -> UInt32
    return gpu.CUDA_ERROR_NO_DEVICE if !@driver.available?
    return gpu.CUDA_SUCCESS if @initialized
    rc = trusted(reason: "invoking cuInit(0) on loaded libcuda.so.1") do
      Ffi.call[UInt32](@driver.fn_init, 0_u32)
    end
    if rc == gpu.CUDA_SUCCESS then @initialized = true end
    rc
  end

  def find_ctx_raw(ctx_id: UInt64) -> Option[UInt64]
    if ctx_id > 0_u64
      idx = ctx_id - 1_u64
      if idx < @contexts.size.to_u64 && @contexts[idx].ctx_id == ctx_id
        if @contexts[idx].alive then return Some(@contexts[idx].raw_ctx) end
        return None
      end
    end
    for i in 0_u64...@contexts.size.to_u64
      return Some(@contexts[i].raw_ctx) if @contexts[i].alive && @contexts[i].ctx_id == ctx_id
    end
    None
  end

  def bind_ctx!(ctx_id: UInt64) -> UInt32
    if @active_ctx_id == ctx_id && ctx_id != 0_u64
      return gpu.CUDA_SUCCESS if find_ctx_raw(ctx_id).some?
      @active_ctx_id = 0_u64
    end
    raw = match find_ctx_raw(ctx_id)
      when Some(p) then p
      when None    then return gpu.CUDA_ERROR_INVALID_HANDLE
    end
    rc = trusted(reason: "binding valid CUcontext via cuCtxSetCurrent") do
      Ffi.call[UInt32](@driver.fn_ctx_set_current, cu_ptr_from_u64(raw))
    end
    if rc == gpu.CUDA_SUCCESS then @active_ctx_id = ctx_id end
    rc
  end

  def resolve_stream_ptr(ctx_id: UInt64, stream_id: UInt64) -> Option[RawPtr]
    return Some(Ffi.null) if stream_id == 0_u64
    idx = stream_id - 1_u64
    if idx < @streams.size.to_u64 && @streams[idx].stream_id == stream_id
      return Some(cu_ptr_from_u64(@streams[idx].raw_stream)) if @streams[idx].alive && @streams[idx].ctx_id == ctx_id
      return None
    end
    for i in 0_u64...@streams.size.to_u64
      return Some(cu_ptr_from_u64(@streams[i].raw_stream)) if @streams[i].alive && @streams[i].ctx_id == ctx_id && @streams[i].stream_id == stream_id
    end
    None
  end

  def resolve_event_ptr(ctx_id: UInt64, event_id: UInt64) -> Option[RawPtr]
    if event_id > 0_u64
      idx = event_id - 1_u64
      if idx < @events_tbl.size.to_u64 && @events_tbl[idx].event_id == event_id
        return Some(cu_ptr_from_u64(@events_tbl[idx].raw_event)) if @events_tbl[idx].alive && @events_tbl[idx].ctx_id == ctx_id
        return None
      end
    end
    for i in 0_u64...@events_tbl.size.to_u64
      return Some(cu_ptr_from_u64(@events_tbl[i].raw_event)) if @events_tbl[i].alive && @events_tbl[i].ctx_id == ctx_id && @events_tbl[i].event_id == event_id
    end
    None
  end

  def resolve_func_ptr(ctx_id: UInt64, func_id: UInt64) -> Option[RawPtr]
    if func_id > 0_u64
      idx = func_id - 1_u64
      if idx < @funcs.size.to_u64 && @funcs[idx].func_id == func_id
        return Some(cu_ptr_from_u64(@funcs[idx].raw_func)) if @funcs[idx].alive && @funcs[idx].ctx_id == ctx_id
        return None
      end
    end
    for i in 0_u64...@funcs.size.to_u64
      return Some(cu_ptr_from_u64(@funcs[i].raw_func)) if @funcs[i].alive && @funcs[i].ctx_id == ctx_id && @funcs[i].func_id == func_id
    end
    None
  end

  def resolve_device_handle(ordinal: Int32) -> Result[Int32, UInt32]
    rc_init = ensure_init!
    return Err(rc_init) if rc_init != gpu.CUDA_SUCCESS
    return Err(gpu.CUDA_ERROR_INVALID_DEVICE) if ordinal < 0_i32
    mut dev_buf = Array[UInt8].filled(4_u64, 0_u8)
    rc = trusted(reason: "cuDeviceGet(&dev, ordinal) on loaded libcuda.so.1") do
      Ffi.call[UInt32](@driver.fn_device_get, dev_buf.as_mut_ptr, ordinal)
    end
    return Err(rc) if rc != gpu.CUDA_SUCCESS
    Ok(endian.read_le_u32(dev_buf.as_bytes, 0_u64).to_i32)
  end

  pub def device_compute_capability!(ordinal: Int32) -> Result[(Int32, Int32), UInt32]
    dev = try resolve_device_handle(ordinal)
    mut maj_buf = Array[UInt8].filled(4_u64, 0_u8)
    mut min_buf = Array[UInt8].filled(4_u64, 0_u8)
    if !Ffi.null?(@driver.fn_device_compute_capability)
      rc = trusted(reason: "invoking cuDeviceComputeCapability(&major, &minor, dev)") do
        Ffi.call[UInt32](@driver.fn_device_compute_capability, maj_buf.as_mut_ptr, min_buf.as_mut_ptr, dev)
      end
      return Err(rc) if rc != gpu.CUDA_SUCCESS
      return Ok((endian.read_le_u32(maj_buf.as_bytes, 0_u64).to_i32, endian.read_le_u32(min_buf.as_bytes, 0_u64).to_i32))
    end
    return Err(gpu.CUDA_ERROR_NOT_SUPPORTED) if Ffi.null?(@driver.fn_device_get_attr)
    rc1 = trusted(reason: "querying CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR") do
      Ffi.call[UInt32](@driver.fn_device_get_attr, maj_buf.as_mut_ptr, cabi.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)
    end
    return Err(rc1) if rc1 != gpu.CUDA_SUCCESS
    rc2 = trusted(reason: "querying CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR") do
      Ffi.call[UInt32](@driver.fn_device_get_attr, min_buf.as_mut_ptr, cabi.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)
    end
    return Err(rc2) if rc2 != gpu.CUDA_SUCCESS
    Ok((endian.read_le_u32(maj_buf.as_bytes, 0_u64).to_i32, endian.read_le_u32(min_buf.as_bytes, 0_u64).to_i32))
  end

  # ---- Zero-Copy Pinned BulkArena HtoD Fast Paths ----

  pub def memcpy_htod_raw!(cid: UInt64, dst: UInt64, src_ptr: RawPtr, byte_len: UInt64) -> Array[UInt8]
    return encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE) if !@driver.available?
    return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) if byte_len > CUDA_MAX_TRANSFER_BYTES
    rc_b = bind_ctx!(cid)
    return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
    return encode_cuda_resp_status(gpu.CUDA_SUCCESS) if byte_len == 0_u64
    rc = trusted(reason: "zero-copy pinned BulkArena cuMemcpyHtoD_v2(dst, shm_ptr, len)") do
      Ffi.call[UInt32](@driver.fn_memcpy_htod, dst, src_ptr, byte_len)
    end
    log_cu_err(cid, "cuMemcpyHtoD_v2", rc, "bytes=#{byte_len}")
    encode_cuda_resp_status(rc)
  end

  pub def memcpy_htod_async_raw!(cid: UInt64, dst: UInt64, sid: UInt64, src_ptr: RawPtr, byte_len: UInt64) -> Array[UInt8]
    return encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE) if !@driver.available?
    return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) if byte_len > CUDA_MAX_TRANSFER_BYTES
    rc_b = bind_ctx!(cid)
    return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
    st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end
    return encode_cuda_resp_status(gpu.CUDA_SUCCESS) if byte_len == 0_u64
    if byte_len <= cabi.CUDA_PINNED_ASYNC_MAX_BYTES
      match acquire_pinned_ring_slot!(cid, byte_len)
        when Some(s)
          p_dst = @pinned_ring_ptrs[s]
          ev_h = @pinned_ring_events[s]
          rc_async = trusted(reason: "copying into pinned async ring and issuing cuMemcpyHtoDAsync_v2 + cuEventRecord") do
            ffi.memmove!(cu_ptr_from_u64(p_dst), src_ptr, byte_len)
            r1 = Ffi.call[UInt32](@driver.fn_memcpy_htod_async, dst, cu_ptr_from_u64(p_dst), byte_len, st_ptr)
            if r1 == gpu.CUDA_SUCCESS then _ = Ffi.call[UInt32](@driver.fn_event_record, cu_ptr_from_u64(ev_h), st_ptr) end
            r1
          end
          if rc_async == gpu.CUDA_SUCCESS then @pinned_ring_busy[s] = true end
          log_cu_err(cid, "cuMemcpyHtoDAsync_v2", rc_async, "ring_slot=#{s} bytes=#{byte_len}")
          return encode_cuda_resp_status(rc_async)
        when None then ()
      end
    end
    rc = trusted(reason: "zero-copy pinned BulkArena cuMemcpyHtoDAsync_v2 + stream sync") do
      r1 = Ffi.call[UInt32](@driver.fn_memcpy_htod_async, dst, src_ptr, byte_len, st_ptr)
      if r1 == gpu.CUDA_SUCCESS then Ffi.call[UInt32](@driver.fn_stream_synchronize, st_ptr) else r1 end
    end
    log_cu_err(cid, "cuMemcpyHtoDAsync_v2(sync)", rc, "bytes=#{byte_len}")
    encode_cuda_resp_status(rc)
  end

  # Zero-alloc pinned DMA DtoH into reusable `cuMemAllocHost_v2` staging buffer (returns raw host address).
  pub def memcpy_dtoh_pinned_raw!(cid: UInt64, src: UInt64, byte_len: UInt64) -> Result[UInt64, UInt32]
    return Err(gpu.CUDA_ERROR_NO_DEVICE) if !@driver.available?
    return Err(gpu.CUDA_ERROR_INVALID_VALUE) if byte_len == 0_u64 || byte_len > CUDA_MAX_TRANSFER_BYTES
    rc_b = bind_ctx!(cid)
    return Err(rc_b) if rc_b != gpu.CUDA_SUCCESS
    p_dst = match ensure_dtoh_pinned!(cid, byte_len)
      when Some(p) then p
      when None    then return Err(gpu.CUDA_ERROR_OUT_OF_MEMORY)
    end
    rc = trusted(reason: "pinned-DMA cuMemcpyDtoH_v2 into reusable cuMemAllocHost_v2 staging buffer") do
      Ffi.call[UInt32](@driver.fn_memcpy_dtoh, cu_ptr_from_u64(p_dst), src, byte_len)
    end
    log_cu_err(cid, "cuMemcpyDtoH_v2(pinned)", rc, "bytes=#{byte_len}")
    if rc == gpu.CUDA_SUCCESS then Ok(p_dst) else Err(rc) end
  end

  pub def memcpy_dtoh_async_pinned_raw!(cid: UInt64, src: UInt64, sid: UInt64, byte_len: UInt64) -> Result[UInt64, UInt32]
    return Err(gpu.CUDA_ERROR_NO_DEVICE) if !@driver.available?
    return Err(gpu.CUDA_ERROR_INVALID_VALUE) if byte_len == 0_u64 || byte_len > CUDA_MAX_TRANSFER_BYTES
    rc_b = bind_ctx!(cid)
    return Err(rc_b) if rc_b != gpu.CUDA_SUCCESS
    st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return Err(gpu.CUDA_ERROR_INVALID_HANDLE) end
    p_dst = match ensure_dtoh_pinned!(cid, byte_len)
      when Some(p) then p
      when None    then return Err(gpu.CUDA_ERROR_OUT_OF_MEMORY)
    end
    rc = trusted(reason: "pinned-DMA cuMemcpyDtoHAsync_v2 + stream sync into reusable cuMemAllocHost_v2 staging buffer") do
      r1 = Ffi.call[UInt32](@driver.fn_memcpy_dtoh_async, cu_ptr_from_u64(p_dst), src, byte_len, st_ptr)
      if r1 == gpu.CUDA_SUCCESS then Ffi.call[UInt32](@driver.fn_stream_synchronize, st_ptr) else r1 end
    end
    log_cu_err(cid, "cuMemcpyDtoHAsync_v2(pinned)", rc, "bytes=#{byte_len}")
    if rc == gpu.CUDA_SUCCESS then Ok(p_dst) else Err(rc) end
  end

  # ---- Focused Category Dispatchers (each <= 80 lines) ----

  def dispatch_device_query_op!(opcode: UInt16, mut r: codec.BinReader) -> Array[UInt8]
    if opcode == op.OP_CUDA_INIT
      flags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      rc = trusted(reason: "invoking cuInit(flags)") do Ffi.call[UInt32](@driver.fn_init, flags) end
      if rc == gpu.CUDA_SUCCESS then @initialized = true end
      return encode_cuda_resp_status(rc)
    elsif opcode == op.OP_CUDA_DEVICE_GET_COUNT
      rc_i = ensure_init!
      return encode_cuda_resp_i32(rc_i, 0_i32) if rc_i != gpu.CUDA_SUCCESS
      mut cnt_buf = Array[UInt8].filled(4_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceGetCount") do Ffi.call[UInt32](@driver.fn_device_get_count, cnt_buf.as_mut_ptr) end
      return encode_cuda_resp_i32(rc, endian.read_le_u32(cnt_buf.as_bytes, 0_u64).to_i32)
    elsif opcode == op.OP_CUDA_DEVICE_GET_NAME
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return encode_cuda_resp_name(gpu.CUDA_ERROR_INVALID_VALUE, "") end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return encode_cuda_resp_name(e, "") end
      mut name_buf = Array[UInt8].filled(256_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceGetName") do Ffi.call[UInt32](@driver.fn_device_get_name, name_buf.as_mut_ptr, 256_i32, dev) end
      return encode_cuda_resp_name(rc, if rc == gpu.CUDA_SUCCESS then read_cstr_bytes(name_buf.as_bytes, 256_u64) else "" end)
    elsif opcode == op.OP_CUDA_DEVICE_GET_ATTRIBUTE
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return encode_cuda_resp_i32(gpu.CUDA_ERROR_INVALID_VALUE, 0_i32) end
      attr = match r.read_i32! when Ok(v) then v when Err(_) then return encode_cuda_resp_i32(gpu.CUDA_ERROR_INVALID_VALUE, 0_i32) end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return encode_cuda_resp_i32(e, 0_i32) end
      mut out_buf = Array[UInt8].filled(4_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceGetAttribute") do Ffi.call[UInt32](@driver.fn_device_get_attr, out_buf.as_mut_ptr, attr, dev) end
      return encode_cuda_resp_i32(rc, endian.read_le_u32(out_buf.as_bytes, 0_u64).to_i32)
    elsif opcode == op.OP_CUDA_DEVICE_GET_UUID
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return encode_cuda_resp_data(e, "".as_bytes) end
      mut uuid_buf = Array[UInt8].filled(16_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceGetUuid") do Ffi.call[UInt32](@driver.fn_device_get_uuid, uuid_buf.as_mut_ptr, dev) end
      return encode_cuda_resp_data(rc, uuid_buf.as_bytes)
    else
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return encode_cuda_resp_name(gpu.CUDA_ERROR_INVALID_VALUE, "") end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return encode_cuda_resp_name(e, "") end
      mut bus_buf = Array[UInt8].filled(64_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceGetPCIBusId") do Ffi.call[UInt32](@driver.fn_device_get_pci_bus_id, bus_buf.as_mut_ptr, 64_i32, dev) end
      return encode_cuda_resp_name(rc, if rc == gpu.CUDA_SUCCESS then read_cstr_bytes(bus_buf.as_bytes, 64_u64) else "" end)
    end
  end

  def dispatch_ctx_local_op!(opcode: UInt16, owner_group_id: UInt64, mut r: codec.BinReader) -> Array[UInt8]
    if opcode == op.OP_CUDA_CTX_CREATE
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      flags = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return encode_cuda_resp_u64(e, 0_u64) end
      mut ctx_out = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuCtxCreate_v2") do Ffi.call[UInt32](@driver.fn_ctx_create, ctx_out.as_mut_ptr, flags, dev) end
      return encode_cuda_resp_u64(rc, 0_u64) if rc != gpu.CUDA_SUCCESS
      cid = @next_ctx_id; @next_ctx_id += 1_u64
      @contexts.push!(CudaCtxEntry.new(ctx_id: cid, raw_ctx: endian.read_le_u64(ctx_out.as_bytes, 0_u64), ordinal: ord, owner_group_id: owner_group_id, alive: true))
      @active_ctx_id = cid
      if @pinned_shm_len == 0_u64 && @pending_shm_len > 0_u64 then _ = try_pin_shm_range!(@pending_shm_addr, @pending_shm_len) end
      return encode_cuda_resp_u64(gpu.CUDA_SUCCESS, cid)
    elsif opcode == op.OP_CUDA_CTX_SYNCHRONIZE
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      rc = trusted(reason: "invoking cuCtxSynchronize") do Ffi.call[UInt32](@driver.fn_ctx_synchronize) end
      log_cu_err(cid, "cuCtxSynchronize", rc, "")
      return encode_cuda_resp_status(rc)
    elsif opcode == op.OP_CUDA_CTX_GET_LIMIT
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      lim = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_u64(rc_b, 0_u64) if rc_b != gpu.CUDA_SUCCESS
      mut val_buf = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuCtxGetLimit") do Ffi.call[UInt32](@driver.fn_ctx_get_limit, val_buf.as_mut_ptr, lim) end
      return encode_cuda_resp_u64(rc, endian.read_le_u64(val_buf.as_bytes, 0_u64))
    elsif opcode == op.OP_CUDA_CTX_SET_LIMIT
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      lim = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      val = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      return encode_cuda_resp_status(trusted(reason: "invoking cuCtxSetLimit") do Ffi.call[UInt32](@driver.fn_ctx_set_limit, lim, val) end)
    else
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_i32_pair(gpu.CUDA_ERROR_INVALID_VALUE, 0_i32, 0_i32) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_i32_pair(rc_b, 0_i32, 0_i32) if rc_b != gpu.CUDA_SUCCESS
      mut lo_buf = Array[UInt8].filled(4_u64, 0_u8)
      mut hi_buf = Array[UInt8].filled(4_u64, 0_u8)
      rc = trusted(reason: "invoking cuCtxGetStreamPriorityRange") do Ffi.call[UInt32](@driver.fn_ctx_get_stream_prio_range, lo_buf.as_mut_ptr, hi_buf.as_mut_ptr) end
      return encode_cuda_resp_i32_pair(rc, endian.read_le_u32(lo_buf.as_bytes, 0_u64).to_i32, endian.read_le_u32(hi_buf.as_bytes, 0_u64).to_i32)
    end
  end

  def dispatch_memcpy_and_memset_op!(opcode: UInt16, mut r: codec.BinReader) -> Array[UInt8]
    if opcode == op.OP_CUDA_MEMCPY_HTOD
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      data = match r.read_bytes_capped!(CUDA_MAX_TRANSFER_BYTES) when Ok(b) then b when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      return memcpy_htod_raw!(cid, dst, data.as_ptr, data.size)
    elsif opcode == op.OP_CUDA_MEMCPY_DTOH
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) end
      src = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) end
      sz = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) end
      return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) if sz > CUDA_MAX_TRANSFER_BYTES
      rc_b = bind_ctx!(cid); return encode_cuda_resp_data(rc_b, "".as_bytes) if rc_b != gpu.CUDA_SUCCESS
      return encode_cuda_resp_data(gpu.CUDA_SUCCESS, "".as_bytes) if sz == 0_u64
      mut resp = Array[UInt8].filled(9_u64 + sz, 0_u8)
      rc = if sz >= 4096_u64
        match memcpy_dtoh_pinned_raw!(cid, src, sz)
          when Ok(p_src)
            trusted(reason: "copying pinned DtoH staging bytes into reply buffer at offset 9") do
              ffi.memmove!(ffi.u64_to_ptr(ffi.ptr_to_u64(resp.as_mut_ptr) + 9_u64), cu_ptr_from_u64(p_src), sz)
            end
            gpu.CUDA_SUCCESS
          when Err(e) then e
        end
      else
        trusted(reason: "small inline cuMemcpyDtoH_v2 directly into reply buffer at offset 9") do
          Ffi.call[UInt32](@driver.fn_memcpy_dtoh, ffi.u64_to_ptr(ffi.ptr_to_u64(resp.as_mut_ptr) + 9_u64), src, sz)
        end
      end
      stamp_dtoh_reply_hdr!(mut resp, rc, sz)
      return take resp
    elsif opcode == op.OP_CUDA_MEMCPY_DTOD
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      src = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      sz = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      return encode_cuda_resp_status(trusted(reason: "invoking cuMemcpyDtoD_v2") do Ffi.call[UInt32](@driver.fn_memcpy_dtod, dst, src, sz) end)
    elsif opcode == op.OP_CUDA_MEMCPY_HTOD_ASYNC
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      data = match r.read_bytes_capped!(CUDA_MAX_TRANSFER_BYTES) when Ok(b) then b when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      return memcpy_htod_async_raw!(cid, dst, sid, data.as_ptr, data.size)
    elsif opcode == op.OP_CUDA_MEMCPY_DTOH_ASYNC
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) end
      src = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) end
      sz = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) end
      return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_VALUE, "".as_bytes) if sz > CUDA_MAX_TRANSFER_BYTES
      rc_b = bind_ctx!(cid); return encode_cuda_resp_data(rc_b, "".as_bytes) if rc_b != gpu.CUDA_SUCCESS
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return encode_cuda_resp_data(gpu.CUDA_ERROR_INVALID_HANDLE, "".as_bytes) end
      return encode_cuda_resp_data(gpu.CUDA_SUCCESS, "".as_bytes) if sz == 0_u64
      mut resp = Array[UInt8].filled(9_u64 + sz, 0_u8)
      rc = if sz >= 4096_u64
        match memcpy_dtoh_async_pinned_raw!(cid, src, sid, sz)
          when Ok(p_src)
            trusted(reason: "copying pinned DtoHAsync staging bytes into reply buffer at offset 9") do
              ffi.memmove!(ffi.u64_to_ptr(ffi.ptr_to_u64(resp.as_mut_ptr) + 9_u64), cu_ptr_from_u64(p_src), sz)
            end
            gpu.CUDA_SUCCESS
          when Err(e) then e
        end
      else
        trusted(reason: "small inline cuMemcpyDtoHAsync_v2 + stream sync into reply buffer at offset 9") do
          r1 = Ffi.call[UInt32](@driver.fn_memcpy_dtoh_async, ffi.u64_to_ptr(ffi.ptr_to_u64(resp.as_mut_ptr) + 9_u64), src, sz, st_ptr)
          if r1 == gpu.CUDA_SUCCESS then Ffi.call[UInt32](@driver.fn_stream_synchronize, st_ptr) else r1 end
        end
      end
      stamp_dtoh_reply_hdr!(mut resp, rc, sz)
      return take resp
    elsif opcode == op.OP_CUDA_MEMCPY_DTOD_ASYNC
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      src = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      sz = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end
      return encode_cuda_resp_status(trusted(reason: "invoking cuMemcpyDtoDAsync_v2") do Ffi.call[UInt32](@driver.fn_memcpy_dtod_async, dst, src, sz, st_ptr) end)
    elsif opcode == op.OP_CUDA_MEMSET_D8
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      val = match r.read_u8! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      cnt = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      return encode_cuda_resp_status(trusted(reason: "invoking cuMemsetD8_v2") do Ffi.call[UInt32](@driver.fn_memset_d8, dst, val, cnt) end)
    else
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      dst = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      val = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      cnt = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) if cnt > CUDA_MAX_MEMSET_D32_COUNT
      _ = cuda_memset_d32_bytes(cnt)
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      return encode_cuda_resp_status(trusted(reason: "invoking cuMemsetD32_v2") do Ffi.call[UInt32](@driver.fn_memset_d32, dst, val, cnt) end)
    end
  end

  def dispatch_launch_kernel!(mut r: codec.BinReader) -> Array[UInt8]
    cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    fid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    gx = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    gy = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    gz = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    bx = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    by = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    bz = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    smem = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    sid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) if !cuda_launch_dims_valid?(gx, gy, gz, bx, by, bz)
    p_cnt = match r.read_u32! when Ok(v) then v.to_u64 when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
    return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) if !cuda_param_count_valid?(p_cnt)

    @launch_flat_params.clear!
    @launch_offsets.clear!
    for _pi in 0_u64...p_cnt
      pb = match r.read_bytes_capped!(4096_u64) when Ok(b) then b when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      while (@launch_flat_params.size.to_u64 % 8_u64) != 0_u64
        @launch_flat_params.push!(0_u8)
      end
      @launch_offsets.push!(@launch_flat_params.size.to_u64)
      for pj in 0_u64...pb.size
        @launch_flat_params.push!(pb[pj])
      end
      if pb.size == 0_u64 then @launch_flat_params.push!(0_u8) end
    end
    extra_slice = match r.read_bytes_capped!(CUDA_MAX_EXTRA_BYTES) when Ok(b) then b when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end

    rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
    fn_ptr = match resolve_func_ptr(cid, fid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end
    st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end

    rc = if extra_slice.size > 0_u64
      mut extra_sz_box = Array[UInt8].filled(8_u64, 0_u8)
      write_u64_at!(mut extra_sz_box, 0_u64, extra_slice.size)
      mut cfg_ptrs = Array[UInt8].filled(40_u64, 0_u8)
      write_u64_at!(mut cfg_ptrs, 0_u64, cabi.CU_LAUNCH_PARAM_BUFFER_POINTER_TAG)
      write_u64_at!(mut cfg_ptrs, 8_u64, ffi.ptr_to_u64(extra_slice.as_ptr))
      write_u64_at!(mut cfg_ptrs, 16_u64, cabi.CU_LAUNCH_PARAM_BUFFER_SIZE_TAG)
      write_u64_at!(mut cfg_ptrs, 24_u64, ffi.ptr_to_u64(extra_sz_box.as_ptr))
      write_u64_at!(mut cfg_ptrs, 32_u64, cabi.CU_LAUNCH_PARAM_END_TAG)
      trusted(reason: "invoking cuLaunchKernel with zero-copy CU_LAUNCH_PARAM_BUFFER_POINTER") do
        Ffi.call[UInt32](@driver.fn_launch_kernel, fn_ptr, gx, gy, gz, bx, by, bz, smem, st_ptr, Ffi.null, cfg_ptrs.as_mut_ptr)
      end
    else
      need_pt = if p_cnt > 0_u64 then p_cnt * 8_u64 else 8_u64 end
      if @launch_ptr_table.size.to_u64 < need_pt then @launch_ptr_table = Array[UInt8].filled(need_pt, 0_u8) end
      if p_cnt > 0_u64
        base_u64 = ffi.ptr_to_u64(@launch_flat_params.as_ptr)
        for ti in 0_u64...p_cnt
          write_u64_at!(mut @launch_ptr_table, ti * 8_u64, base_u64 + @launch_offsets[ti])
        end
      end
      kparams_ptr = if p_cnt > 0_u64 then @launch_ptr_table.as_mut_ptr else Ffi.null end
      trusted(reason: "invoking cuLaunchKernel with reusable packed kernelParams") do
        Ffi.call[UInt32](@driver.fn_launch_kernel, fn_ptr, gx, gy, gz, bx, by, bz, smem, st_ptr, kparams_ptr, Ffi.null)
      end
    end
    log_cu_err(cid, "cuLaunchKernel", rc, "fid=#{fid} grid=(#{gx},#{gy},#{gz})")
    encode_cuda_resp_status(rc)
  end

  def dispatch_module_and_func_op!(opcode: UInt16, owner_group_id: UInt64, mut r: codec.BinReader) -> Array[UInt8]
    if opcode == op.OP_CUDA_LAUNCH_KERNEL
      return dispatch_launch_kernel!(mut r)
    elsif opcode == op.OP_CUDA_MODULE_LOAD_DATA
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      img = match r.read_bytes_capped!(CUDA_MAX_MODULE_BYTES) when Ok(b) then b when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) if img.size == 0_u64
      rc_b = bind_ctx!(cid); return encode_cuda_resp_u64(rc_b, 0_u64) if rc_b != gpu.CUDA_SUCCESS
      mut img_buf = Array[UInt8].filled(img.size + 1_u64, 0_u8)
      trusted(reason: "bulk-copying CUDA module image into NUL-terminated buffer") do ffi.memmove!(img_buf.as_mut_ptr, img.as_ptr, img.size) end
      mut mod_out = Array[UInt8].filled(8_u64, 0_u8)
      rc = if !Ffi.null?(@driver.fn_module_load_data_ex)
        trusted(reason: "invoking cuModuleLoadDataEx") do Ffi.call[UInt32](@driver.fn_module_load_data_ex, mod_out.as_mut_ptr, img_buf.as_ptr, 0_u32, Ffi.null, Ffi.null) end
      elsif !Ffi.null?(@driver.fn_module_load_data)
        trusted(reason: "invoking cuModuleLoadData") do Ffi.call[UInt32](@driver.fn_module_load_data, mod_out.as_mut_ptr, img_buf.as_ptr) end
      else gpu.CUDA_ERROR_NOT_SUPPORTED end
      log_cu_err(cid, "cuModuleLoadData", rc, "bytes=#{img.size}")
      return encode_cuda_resp_u64(rc, 0_u64) if rc != gpu.CUDA_SUCCESS
      mid = @next_mod_id; @next_mod_id += 1_u64
      @modules.push!(CudaModuleEntry.new(module_id: mid, ctx_id: cid, raw_module: endian.read_le_u64(mod_out.as_bytes, 0_u64), owner_group_id: owner_group_id, alive: true))
      return encode_cuda_resp_u64(gpu.CUDA_SUCCESS, mid)
    elsif opcode == op.OP_CUDA_MODULE_UNLOAD
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      mid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      for i in 0_u64...@modules.size.to_u64
        if @modules[i].alive && @modules[i].ctx_id == cid && @modules[i].module_id == mid
          raw_mod = @modules[i].raw_module; @modules[i].alive = false
          for fi in 0_u64...@funcs.size.to_u64
            if @funcs[fi].module_id == mid then @funcs[fi].alive = false end
          end
          return encode_cuda_resp_status(trusted(reason: "invoking cuModuleUnload") do Ffi.call[UInt32](@driver.fn_module_unload, cu_ptr_from_u64(raw_mod)) end)
        end
      end
      return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)
    elsif opcode == op.OP_CUDA_MODULE_GET_FUNCTION
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      mid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      fname = match r.read_str_capped!(512_u64) when Ok(s) then s when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_u64(rc_b, 0_u64) if rc_b != gpu.CUDA_SUCCESS
      mut raw_mod: UInt64 = 0_u64; mut found = false
      for i in 0_u64...@modules.size.to_u64
        if @modules[i].alive && @modules[i].ctx_id == cid && @modules[i].module_id == mid
          raw_mod = @modules[i].raw_module; found = true; break
        end
      end
      return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_HANDLE, 0_u64) if !found
      mut name_c = Array[UInt8].with_capacity(fname.size.to_u64 + 1_u64)
      for ni in 0...fname.size
        name_c.push!(fname.byte_at(ni))
      end
      name_c.push!(0_u8)
      mut fn_out = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuModuleGetFunction") do Ffi.call[UInt32](@driver.fn_module_get_function, fn_out.as_mut_ptr, cu_ptr_from_u64(raw_mod), name_c.as_ptr) end
      return encode_cuda_resp_u64(rc, 0_u64) if rc != gpu.CUDA_SUCCESS
      fid = @next_func_id; @next_func_id += 1_u64
      @funcs.push!(CudaFuncEntry.new(func_id: fid, ctx_id: cid, module_id: mid, raw_func: endian.read_le_u64(fn_out.as_bytes, 0_u64), alive: true))
      return encode_cuda_resp_u64(gpu.CUDA_SUCCESS, fid)
    else
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_param_info(gpu.CUDA_ERROR_INVALID_VALUE, Array[UInt32].new, Array[UInt32].new) end
      fid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_param_info(gpu.CUDA_ERROR_INVALID_VALUE, Array[UInt32].new, Array[UInt32].new) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_param_info(rc_b, Array[UInt32].new, Array[UInt32].new) if rc_b != gpu.CUDA_SUCCESS
      fn_ptr = match resolve_func_ptr(cid, fid) when Some(p) then p when None then return encode_cuda_resp_param_info(gpu.CUDA_ERROR_INVALID_HANDLE, Array[UInt32].new, Array[UInt32].new) end
      return encode_cuda_resp_param_info(gpu.CUDA_ERROR_NOT_SUPPORTED, Array[UInt32].new, Array[UInt32].new) if Ffi.null?(@driver.fn_func_get_param_info)
      mut offs = Array[UInt32].new; mut szs = Array[UInt32].new
      mut off_buf = Array[UInt8].filled(8_u64, 0_u8); mut sz_buf = Array[UInt8].filled(8_u64, 0_u8)
      for pidx in 0_u64...CUDA_MAX_KERNEL_PARAMS
        rc_p = trusted(reason: "invoking cuFuncGetParamInfo") do Ffi.call[UInt32](@driver.fn_func_get_param_info, fn_ptr, pidx, off_buf.as_mut_ptr, sz_buf.as_mut_ptr) end
        break if rc_p != gpu.CUDA_SUCCESS
        offs.push!(endian.read_le_u64(off_buf.as_bytes, 0_u64).to_u32)
        szs.push!(endian.read_le_u64(sz_buf.as_bytes, 0_u64).to_u32)
      end
      return encode_cuda_resp_param_info(gpu.CUDA_SUCCESS, offs, szs)
    end
  end

  def dispatch_stream_and_event_op!(opcode: UInt16, owner_group_id: UInt64, mut r: codec.BinReader) -> Array[UInt8]
    if opcode == op.OP_CUDA_STREAM_CREATE
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      flags = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_u64(rc_b, 0_u64) if rc_b != gpu.CUDA_SUCCESS
      mut st_out = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuStreamCreate") do Ffi.call[UInt32](@driver.fn_stream_create, st_out.as_mut_ptr, flags) end
      return encode_cuda_resp_u64(rc, 0_u64) if rc != gpu.CUDA_SUCCESS
      sid = @next_stream_id; @next_stream_id += 1_u64
      @streams.push!(CudaStreamEntry.new(stream_id: sid, ctx_id: cid, raw_stream: endian.read_le_u64(st_out.as_bytes, 0_u64), owner_group_id: owner_group_id, alive: true))
      return encode_cuda_resp_u64(gpu.CUDA_SUCCESS, sid)
    elsif opcode == op.OP_CUDA_STREAM_DESTROY
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      for i in 0_u64...@streams.size.to_u64
        if @streams[i].alive && @streams[i].ctx_id == cid && @streams[i].stream_id == sid
          raw_st = @streams[i].raw_stream; @streams[i].alive = false
          return encode_cuda_resp_status(trusted(reason: "invoking cuStreamDestroy_v2") do Ffi.call[UInt32](@driver.fn_stream_destroy, cu_ptr_from_u64(raw_st)) end)
        end
      end
      return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)
    elsif opcode == op.OP_CUDA_STREAM_SYNCHRONIZE || opcode == op.OP_CUDA_STREAM_QUERY
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end
      fn_p = if opcode == op.OP_CUDA_STREAM_SYNCHRONIZE then @driver.fn_stream_synchronize else @driver.fn_stream_query end
      return encode_cuda_resp_status(trusted(reason: "invoking cuStreamSynchronize/Query") do Ffi.call[UInt32](fn_p, st_ptr) end)
    elsif opcode == op.OP_CUDA_STREAM_WAIT_EVENT
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      eid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      flags = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end
      ev_ptr = match resolve_event_ptr(cid, eid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end
      return encode_cuda_resp_status(trusted(reason: "invoking cuStreamWaitEvent") do Ffi.call[UInt32](@driver.fn_stream_wait_event, st_ptr, ev_ptr, flags) end)
    elsif opcode == op.OP_CUDA_EVENT_CREATE
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      flags = match r.read_u32! when Ok(v) then v when Err(_) then return encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_u64(rc_b, 0_u64) if rc_b != gpu.CUDA_SUCCESS
      mut ev_out = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuEventCreate") do Ffi.call[UInt32](@driver.fn_event_create, ev_out.as_mut_ptr, flags) end
      return encode_cuda_resp_u64(rc, 0_u64) if rc != gpu.CUDA_SUCCESS
      eid = @next_event_id; @next_event_id += 1_u64
      @events_tbl.push!(CudaEventEntry.new(event_id: eid, ctx_id: cid, raw_event: endian.read_le_u64(ev_out.as_bytes, 0_u64), owner_group_id: owner_group_id, alive: true))
      return encode_cuda_resp_u64(gpu.CUDA_SUCCESS, eid)
    elsif opcode == op.OP_CUDA_EVENT_DESTROY
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      eid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      for i in 0_u64...@events_tbl.size.to_u64
        if @events_tbl[i].alive && @events_tbl[i].ctx_id == cid && @events_tbl[i].event_id == eid
          raw_ev = @events_tbl[i].raw_event; @events_tbl[i].alive = false
          return encode_cuda_resp_status(trusted(reason: "invoking cuEventDestroy_v2") do Ffi.call[UInt32](@driver.fn_event_destroy, cu_ptr_from_u64(raw_ev)) end)
        end
      end
      return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE)
    elsif opcode == op.OP_CUDA_EVENT_RECORD
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      eid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      sid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      ev_ptr = match resolve_event_ptr(cid, eid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end
      st_ptr = match resolve_stream_ptr(cid, sid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end
      return encode_cuda_resp_status(trusted(reason: "invoking cuEventRecord") do Ffi.call[UInt32](@driver.fn_event_record, ev_ptr, st_ptr) end)
    elsif opcode == op.OP_CUDA_EVENT_SYNCHRONIZE || opcode == op.OP_CUDA_EVENT_QUERY
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      eid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_status(rc_b) if rc_b != gpu.CUDA_SUCCESS
      ev_ptr = match resolve_event_ptr(cid, eid) when Some(p) then p when None then return encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE) end
      fn_p = if opcode == op.OP_CUDA_EVENT_SYNCHRONIZE then @driver.fn_event_synchronize else @driver.fn_event_query end
      return encode_cuda_resp_status(trusted(reason: "invoking cuEventSynchronize/Query") do Ffi.call[UInt32](fn_p, ev_ptr) end)
    else
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_f32_bits(gpu.CUDA_ERROR_INVALID_VALUE, 0_u32) end
      s_eid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_f32_bits(gpu.CUDA_ERROR_INVALID_VALUE, 0_u32) end
      e_eid = match r.read_u64! when Ok(v) then v when Err(_) then return encode_cuda_resp_f32_bits(gpu.CUDA_ERROR_INVALID_VALUE, 0_u32) end
      rc_b = bind_ctx!(cid); return encode_cuda_resp_f32_bits(rc_b, 0_u32) if rc_b != gpu.CUDA_SUCCESS
      s_ptr = match resolve_event_ptr(cid, s_eid) when Some(p) then p when None then return encode_cuda_resp_f32_bits(gpu.CUDA_ERROR_INVALID_HANDLE, 0_u32) end
      e_ptr = match resolve_event_ptr(cid, e_eid) when Some(p) then p when None then return encode_cuda_resp_f32_bits(gpu.CUDA_ERROR_INVALID_HANDLE, 0_u32) end
      mut ms_buf = Array[UInt8].filled(4_u64, 0_u8)
      rc = trusted(reason: "invoking cuEventElapsedTime") do Ffi.call[UInt32](@driver.fn_event_elapsed_time, ms_buf.as_mut_ptr, s_ptr, e_ptr) end
      return encode_cuda_resp_f32_bits(rc, endian.read_le_u32(ms_buf.as_bytes, 0_u64))
    end
  end

  def reply_only(p: Array[UInt8]) -> CudaDispatchReply
    CudaDispatchReply.new(payload: p, pressure_event: None)
  end

  # Lock-free fast-path dispatcher for all 35 non-VRAM-ledger `OP_CUDA_*` opcodes.
  pub def dispatch_no_vram_op!(opcode: UInt16, owner_group_id: UInt64, payload: Bytes) -> Option[Array[UInt8]]
    if opcode == op.OP_CUDA_DEVICE_TOTAL_MEM || opcode == op.OP_CUDA_CTX_DESTROY ||
       opcode == op.OP_CUDA_MEM_GET_INFO || opcode == op.OP_CUDA_MEM_ALLOC ||
       opcode == op.OP_CUDA_MEM_FREE
      return None
    end
    return Some(encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE)) if !@driver.available?
    mut r = codec.BinReader.from_bytes(payload)

    if opcode == op.OP_CUDA_INIT || opcode == op.OP_CUDA_DEVICE_GET_COUNT || opcode == op.OP_CUDA_DEVICE_GET_NAME ||
       opcode == op.OP_CUDA_DEVICE_GET_ATTRIBUTE || opcode == op.OP_CUDA_DEVICE_GET_UUID || opcode == op.OP_CUDA_DEVICE_GET_PCI_BUS_ID
      Some(dispatch_device_query_op!(opcode, mut r))
    elsif opcode == op.OP_CUDA_CTX_CREATE || opcode == op.OP_CUDA_CTX_SYNCHRONIZE ||
          opcode == op.OP_CUDA_CTX_GET_LIMIT || opcode == op.OP_CUDA_CTX_SET_LIMIT || opcode == op.OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE
      Some(dispatch_ctx_local_op!(opcode, owner_group_id, mut r))
    elsif opcode == op.OP_CUDA_MEMCPY_HTOD || opcode == op.OP_CUDA_MEMCPY_DTOH || opcode == op.OP_CUDA_MEMCPY_DTOD ||
          opcode == op.OP_CUDA_MEMCPY_HTOD_ASYNC || opcode == op.OP_CUDA_MEMCPY_DTOH_ASYNC || opcode == op.OP_CUDA_MEMCPY_DTOD_ASYNC ||
          opcode == op.OP_CUDA_MEMSET_D8 || opcode == op.OP_CUDA_MEMSET_D32
      Some(dispatch_memcpy_and_memset_op!(opcode, mut r))
    elsif opcode == op.OP_CUDA_MODULE_LOAD_DATA || opcode == op.OP_CUDA_MODULE_UNLOAD ||
          opcode == op.OP_CUDA_MODULE_GET_FUNCTION || opcode == op.OP_CUDA_FUNC_GET_PARAM_INFO || opcode == op.OP_CUDA_LAUNCH_KERNEL
      Some(dispatch_module_and_func_op!(opcode, owner_group_id, mut r))
    elsif opcode == op.OP_CUDA_STREAM_CREATE || opcode == op.OP_CUDA_STREAM_DESTROY || opcode == op.OP_CUDA_STREAM_SYNCHRONIZE ||
          opcode == op.OP_CUDA_STREAM_QUERY || opcode == op.OP_CUDA_STREAM_WAIT_EVENT || opcode == op.OP_CUDA_EVENT_CREATE ||
          opcode == op.OP_CUDA_EVENT_DESTROY || opcode == op.OP_CUDA_EVENT_RECORD || opcode == op.OP_CUDA_EVENT_SYNCHRONIZE ||
          opcode == op.OP_CUDA_EVENT_QUERY || opcode == op.OP_CUDA_EVENT_ELAPSED_TIME
      Some(dispatch_stream_and_event_op!(opcode, owner_group_id, mut r))
    else
      Some(encode_cuda_resp_status(gpu.CUDA_ERROR_NOT_SUPPORTED))
    end
  end

  def mark_ctx_children_dead!(cid: UInt64)
    for mi in 0_u64...@modules.size.to_u64
      if @modules[mi].ctx_id == cid then @modules[mi].alive = false end
    end
    for fi in 0_u64...@funcs.size.to_u64
      if @funcs[fi].ctx_id == cid then @funcs[fi].alive = false end
    end
    for si in 0_u64...@streams.size.to_u64
      if @streams[si].ctx_id == cid then @streams[si].alive = false end
    end
    for ei in 0_u64...@events_tbl.size.to_u64
      if @events_tbl[ei].ctx_id == cid then @events_tbl[ei].alive = false end
    end
  end

  # Dispatches all 40 `OP_CUDA_*` opcodes (`0x0A01..=0x0A28`) including the 5 `HeliosVramLedger` opcodes.
  pub def dispatch_op!(
    opcode: UInt16, vm_id: StrView, owner_group_id: UInt64, payload: Bytes,
    mut vram: ledger.HeliosVramLedger, sb: Option[shm_layout.StatusBlockView]
  ) -> CudaDispatchReply
    match dispatch_no_vram_op!(opcode, owner_group_id, payload)
      when Some(p) then return reply_only(p)
      when None    then ()
    end
    return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE)) if !@driver.available?
    mut r = codec.BinReader.from_bytes(payload)

    if opcode == op.OP_CUDA_DEVICE_TOTAL_MEM
      ord = match r.read_i32! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      dev = match resolve_device_handle(ord) when Ok(d) then d when Err(e) then return reply_only(encode_cuda_resp_u64(e, 0_u64)) end
      mut mem_buf = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuDeviceTotalMem_v2") do Ffi.call[UInt32](@driver.fn_device_total_mem, mem_buf.as_mut_ptr, dev) end
      phys_total = endian.read_le_u64(mem_buf.as_bytes, 0_u64)
      reported = match vram.snapshot(vm_id)
        when Some(snap) then if snap.hard_limit_bytes > 0_u64 && snap.hard_limit_bytes < phys_total then snap.hard_limit_bytes else phys_total end
        when None       then phys_total
      end
      return reply_only(encode_cuda_resp_u64(rc, reported))
    elsif opcode == op.OP_CUDA_CTX_DESTROY
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      for i in 0_u64...@contexts.size.to_u64
        if @contexts[i].alive && @contexts[i].ctx_id == cid
          if @pinned_ring_ctx_id == cid then destroy_pinned_ring! end
          if @dtoh_pinned_ctx_id == cid then destroy_dtoh_pinned! end
          raw_ctx = @contexts[i].raw_ctx
          @contexts[i].alive = false
          if @active_ctx_id == cid then @active_ctx_id = 0_u64 end
          for ai in 0_u64...@allocs.size.to_u64
            if @allocs[ai].alive && @allocs[ai].ctx_id == cid
              @allocs[ai].alive = false
              _ = vram.release!(vm_id, @allocs[ai].size)
            end
          end
          mark_ctx_children_dead!(cid)
          match sb when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv) when None then () end
          rc = trusted(reason: "invoking cuCtxDestroy_v2") do Ffi.call[UInt32](@driver.fn_ctx_destroy, cu_ptr_from_u64(raw_ctx)) end
          return reply_only(encode_cuda_resp_status(rc))
        end
      end
      return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE))
    elsif opcode == op.OP_CUDA_MEM_GET_INFO
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_mem_info(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64, 0_u64)) end
      rc_b = bind_ctx!(cid); return reply_only(encode_cuda_resp_mem_info(rc_b, 0_u64, 0_u64)) if rc_b != gpu.CUDA_SUCCESS
      mut free_buf = Array[UInt8].filled(8_u64, 0_u8); mut tot_buf = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuMemGetInfo_v2") do Ffi.call[UInt32](@driver.fn_mem_get_info, free_buf.as_mut_ptr, tot_buf.as_mut_ptr) end
      phys_free = endian.read_le_u64(free_buf.as_bytes, 0_u64); phys_tot = endian.read_le_u64(tot_buf.as_bytes, 0_u64)
      match vram.snapshot(vm_id)
        when Some(snap)
          if snap.hard_limit_bytes > 0_u64
            vm_tot = if snap.hard_limit_bytes < phys_tot then snap.hard_limit_bytes else phys_tot end
            vm_rem = if snap.used_bytes < vm_tot then vm_tot - snap.used_bytes else 0_u64 end
            return reply_only(encode_cuda_resp_mem_info(rc, if vm_rem < phys_free then vm_rem else phys_free end, vm_tot))
          end
        when None then ()
      end
      return reply_only(encode_cuda_resp_mem_info(rc, phys_free, phys_tot))
    elsif opcode == op.OP_CUDA_MEM_ALLOC
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      bytes = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) end
      return reply_only(encode_cuda_resp_u64(gpu.CUDA_ERROR_INVALID_VALUE, 0_u64)) if !cuda_alloc_bytes_valid?(bytes, CUDA_MAX_ALLOC_BYTES)
      rc_b = bind_ctx!(cid); return reply_only(encode_cuda_resp_u64(rc_b, 0_u64)) if rc_b != gpu.CUDA_SUCCESS
      outcome = match vram.try_reserve!(vm_id, bytes) when Ok(o) then o when Err(_) then return reply_only(encode_cuda_resp_u64(gpu.CUDA_ERROR_OUT_OF_MEMORY, 0_u64)) end
      mut dptr_buf = Array[UInt8].filled(8_u64, 0_u8)
      rc = trusted(reason: "invoking cuMemAlloc_v2") do Ffi.call[UInt32](@driver.fn_mem_alloc, dptr_buf.as_mut_ptr, bytes) end
      if rc != gpu.CUDA_SUCCESS
        _ = vram.release!(vm_id, bytes)
        log_cu_err(cid, "cuMemAlloc_v2", rc, "bytes=#{bytes}")
        return reply_only(encode_cuda_resp_u64(rc, 0_u64))
      end
      dptr = endian.read_le_u64(dptr_buf.as_bytes, 0_u64)
      @allocs.push!(CudaAllocEntry.new(ctx_id: cid, device_ptr: dptr, size: bytes, owner_group_id: owner_group_id, alive: true))
      match sb when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv) when None then () end
      return CudaDispatchReply.new(payload: encode_cuda_resp_u64(gpu.CUDA_SUCCESS, dptr), pressure_event: outcome.pressure_event)
    else
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      dptr = match r.read_u64! when Ok(v) then v when Err(_) then return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)) end
      rc_b = bind_ctx!(cid); return reply_only(encode_cuda_resp_status(rc_b)) if rc_b != gpu.CUDA_SUCCESS
      for i in 0_u64...@allocs.size.to_u64
        if @allocs[i].alive && @allocs[i].ctx_id == cid && @allocs[i].device_ptr == dptr
          sz = @allocs[i].size; @allocs[i].alive = false
          rc = trusted(reason: "invoking cuMemFree_v2") do Ffi.call[UInt32](@driver.fn_mem_free, dptr) end
          _ = vram.release!(vm_id, sz)
          match sb when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv) when None then () end
          return reply_only(encode_cuda_resp_status(rc))
        end
      end
      return reply_only(encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_HANDLE))
    end
  end

  pub def reclaim_owner_group!(vm_id: StrView, owner_group_id: UInt64, mut vram: ledger.HeliosVramLedger, sb: Option[shm_layout.StatusBlockView]) -> UInt64
    mut reclaimed: UInt64 = 0_u64
    mut freed_bytes: UInt64 = 0_u64
    for ai in 0_u64...@allocs.size.to_u64
      if @allocs[ai].alive && @allocs[ai].owner_group_id == owner_group_id
        cid = @allocs[ai].ctx_id; dptr = @allocs[ai].device_ptr; sz = @allocs[ai].size
        @allocs[ai].alive = false
        if @driver.available? && bind_ctx!(cid) == gpu.CUDA_SUCCESS
          trusted(reason: "freeing leaked CUDA allocation on owner_group reclaim") do _ = Ffi.call[UInt32](@driver.fn_mem_free, dptr) end
        end
        freed_bytes += sz; reclaimed += 1_u64
      end
    end
    for ci in 0_u64...@contexts.size.to_u64
      if @contexts[ci].alive && @contexts[ci].owner_group_id == owner_group_id
        cid = @contexts[ci].ctx_id
        if @pinned_ring_ctx_id == cid then destroy_pinned_ring! end
        if @dtoh_pinned_ctx_id == cid then destroy_dtoh_pinned! end
        raw_ctx = @contexts[ci].raw_ctx
        @contexts[ci].alive = false
        if @active_ctx_id == cid then @active_ctx_id = 0_u64 end
        mark_ctx_children_dead!(cid)
        if @driver.available?
          trusted(reason: "destroying leaked CUDA context on owner_group reclaim") do _ = Ffi.call[UInt32](@driver.fn_ctx_destroy, cu_ptr_from_u64(raw_ctx)) end
        end
        reclaimed += 1_u64
      end
    end
    if freed_bytes > 0_u64
      _ = vram.release!(vm_id, freed_bytes)
      match sb when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv) when None then () end
    end
    reclaimed
  end

  pub def teardown!(vm_id: StrView, mut vram: ledger.HeliosVramLedger, sb: Option[shm_layout.StatusBlockView])
    destroy_pinned_ring!
    destroy_dtoh_pinned!
    unregister_pinned_shm!
    @active_ctx_id = 0_u64
    mut freed_bytes: UInt64 = 0_u64
    for ai in 0_u64...@allocs.size.to_u64
      if @allocs[ai].alive
        cid = @allocs[ai].ctx_id; dptr = @allocs[ai].device_ptr
        freed_bytes += @allocs[ai].size; @allocs[ai].alive = false
        if @driver.available? && bind_ctx!(cid) == gpu.CUDA_SUCCESS
          trusted(reason: "freeing CUDA allocation on session teardown") do _ = Ffi.call[UInt32](@driver.fn_mem_free, dptr) end
        end
      end
    end
    for ci in 0_u64...@contexts.size.to_u64
      if @contexts[ci].alive
        raw_ctx = @contexts[ci].raw_ctx; @contexts[ci].alive = false
        if @driver.available?
          trusted(reason: "destroying CUDA context on session teardown") do _ = Ffi.call[UInt32](@driver.fn_ctx_destroy, cu_ptr_from_u64(raw_ctx)) end
        end
      end
    end
    if freed_bytes > 0_u64
      _ = vram.release!(vm_id, freed_bytes)
      match sb when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv) when None then () end
    end
    @driver.close!
  end
end
