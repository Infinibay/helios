# Helios CUDA ICD — Context Stack & Handle Table State Machine
# Owns:    In-memory CUDA context stack, primary context refcounts, stream/event handles
# Flow:    tests & session logic -> session -> cuda_core
# Failure: enforces context binding and handle validity without panicking
# Debug:   Verified by tests/core_session_parser_test.dm

module HeliosCudaIcdSession

import cuda_core as cc

pub struct CtxOrdinalEntry
  ctx_id: UInt64
  ordinal: Int32
end

pub struct DeviceAllocRecord
  dptr: UInt64
  byte_size: UInt64
  ctx_id: UInt64
end

pub struct FuncParamSlot
  offset: UInt32
  size: UInt32
end

pub struct CachedFuncParams
  func_id: UInt64
  module_id: UInt64
  slots: Array[FuncParamSlot]
end

pub struct TransferChunkSpan
  byte_offset: UInt64
  byte_len: UInt64
  device_ptr: UInt64
end

# Plans chunked HtoD/DtoH transfers using verified `cuda_transfer_chunk_size` & `cuda_devptr_add_safe`.
pub def plan_chunked_transfer(
  base_dptr: UInt64,
  total_bytes: UInt64,
  max_transport_bytes: UInt64
) -> Result[Array[TransferChunkSpan], UInt32]
  mut spans = Array[TransferChunkSpan].new
  return Ok(spans) if total_bytes == 0_u64
  return Err(cc.CUDA_ERROR_INVALID_VALUE) if base_dptr == 0_u64

  clamped_max = if max_transport_bytes <= 1073741824_u64 then max_transport_bytes else 1073741824_u64 end
  max_chunk = cc.cuda_transfer_chunk_size(clamped_max)

  off: UInt64 = 0_u64
  while off < total_bytes
    rem = total_bytes - off
    step = cc.cuda_chunk_step(rem, max_chunk)
    ptr = match cc.cuda_devptr_add_safe(base_dptr, off, total_bytes)
      when Some(p) then p
      when None    then return Err(cc.CUDA_ERROR_INVALID_VALUE)
    end
    spans.push!(TransferChunkSpan.new(
      byte_offset: off,
      byte_len: step,
      device_ptr: ptr
    ))
    off += step
  end
  Ok(spans)
end

pub struct CudaClientSession
  initialized: Bool
  device_count: Int32
  default_ctx: UInt64
  next_handle_id: UInt64
  next_dptr: UInt64
  ctx_stack: cc.CudaContextStack
  primary_ctxs: cc.CudaPrimaryCtxTable
  ctx_ordinals: Array[CtxOrdinalEntry]
  allocs: Array[DeviceAllocRecord]
  func_params: Array[CachedFuncParams]
end

impl CudaClientSession
  pub def create(device_count: Int32) -> CudaClientSession
    safe_cnt = if device_count < 0_i32 then 0_i32 elsif device_count > 16_i32 then 16_i32 else device_count end
    CudaClientSession.new(
      initialized: false,
      device_count: safe_cnt,
      default_ctx: 0_u64,
      next_handle_id: 1_u64,
      next_dptr: 0x0000_7000_0000_0000_u64,
      ctx_stack: cc.CudaContextStack.create,
      primary_ctxs: cc.CudaPrimaryCtxTable.create(safe_cnt.to_u64),
      ctx_ordinals: Array[CtxOrdinalEntry].new,
      allocs: Array[DeviceAllocRecord].new,
      func_params: Array[CachedFuncParams].new
    )
  end

  pub def is_initialized? -> Bool = @initialized
  pub def device_count -> Int32 = @device_count
  pub def alloc_count -> UInt64 = @allocs.size.to_u64
  pub def cached_func_count -> UInt64 = @func_params.size.to_u64

  pub def init!(flags: UInt32) -> UInt32
    return cc.CUDA_ERROR_INVALID_VALUE if !cc.cuda_init_flags_valid?(flags)
    return cc.CUDA_ERROR_NO_DEVICE if @device_count <= 0_i32
    @initialized = true
    cc.CUDA_SUCCESS
  end

  pub def active_ctx_id -> Result[UInt64, UInt32]
    return Err(cc.CUDA_ERROR_NOT_INITIALIZED) if !@initialized
    cid = @ctx_stack.effective_ctx(@default_ctx)
    if cid == 0_u64 then Err(cc.CUDA_ERROR_INVALID_HANDLE) else Ok(cid) end
  end

  pub def ctx_create!(ordinal: Int32) -> Result[UInt64, UInt32]
    return Err(cc.CUDA_ERROR_NOT_INITIALIZED) if !@initialized
    return Err(cc.CUDA_ERROR_INVALID_DEVICE) if !cc.cuda_device_ordinal_valid?(ordinal, @device_count)
    cid = @next_handle_id
    @next_handle_id += 1_u64
    return Err(cc.CUDA_ERROR_OUT_OF_MEMORY) if !@ctx_stack.push_ctx!(cid)
    @default_ctx = cid
    @ctx_ordinals.push!(CtxOrdinalEntry.new(ctx_id: cid, ordinal: ordinal))
    Ok(cid)
  end

  pub def ctx_destroy!(ctx_id: UInt64) -> UInt32
    return cc.CUDA_ERROR_NOT_INITIALIZED if !@initialized
    return cc.CUDA_ERROR_INVALID_HANDLE if !cc.cuda_handle_id_valid?(ctx_id)
    found = false
    i: Size = 0_u64
    while i < @ctx_ordinals.size
      if @ctx_ordinals[i].ctx_id == ctx_id
        last = @ctx_ordinals.pop!
        if i < @ctx_ordinals.size
          @ctx_ordinals[i] = last
        end
        found = true
        break
      end
      i += 1_u64
    end
    return cc.CUDA_ERROR_INVALID_HANDLE if !found
    if @ctx_stack.current_ctx == ctx_id
      _ = @ctx_stack.pop_ctx!
    end
    if @default_ctx == ctx_id
      @default_ctx = if !@ctx_ordinals.empty? then @ctx_ordinals[0].ctx_id else 0_u64 end
    end
    cc.CUDA_SUCCESS
  end

  pub def ctx_device_ordinal(ctx_id: UInt64) -> Option[Int32]
    i: Size = 0_u64
    while i < @ctx_ordinals.size
      return Some(@ctx_ordinals[i].ordinal) if @ctx_ordinals[i].ctx_id == ctx_id
      i += 1_u64
    end
    None
  end

  pub def primary_ctx_retain!(ordinal: Int32) -> Result[UInt64, UInt32]
    return Err(cc.CUDA_ERROR_NOT_INITIALIZED) if !@initialized
    return Err(cc.CUDA_ERROR_INVALID_DEVICE) if !cc.cuda_device_ordinal_valid?(ordinal, @device_count)
    cand = @next_handle_id
    cid = @primary_ctxs.retain!(ordinal.to_u64, cand)
    if cid == cand
      @next_handle_id += 1_u64
      @ctx_ordinals.push!(CtxOrdinalEntry.new(ctx_id: cid, ordinal: ordinal))
    end
    @default_ctx = cid
    Ok(cid)
  end

  pub def primary_ctx_release!(ordinal: Int32) -> UInt32
    return cc.CUDA_ERROR_NOT_INITIALIZED if !@initialized
    return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(ordinal, @device_count)
    destroyed = @primary_ctxs.release!(ordinal.to_u64)
    if destroyed != 0_u64
      _ = ctx_destroy!(destroyed)
    end
    cc.CUDA_SUCCESS
  end

  pub def mem_alloc!(byte_size: UInt64) -> Result[UInt64, UInt32]
    cid = try active_ctx_id
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if !cc.cuda_mem_alloc_size_valid?(byte_size)
    aligned = ((byte_size + 255_u64) / 256_u64) * 256_u64
    dptr = @next_dptr
    @next_dptr += aligned
    @allocs.push!(DeviceAllocRecord.new(dptr: dptr, byte_size: byte_size, ctx_id: cid))
    Ok(dptr)
  end

  pub def mem_free!(dptr: UInt64) -> UInt32
    return cc.CUDA_ERROR_NOT_INITIALIZED if !@initialized
    return cc.CUDA_SUCCESS if dptr == 0_u64
    i: Size = 0_u64
    while i < @allocs.size
      if @allocs[i].dptr == dptr
        last = @allocs.pop!
        if i < @allocs.size
          @allocs[i] = last
        end
        return cc.CUDA_SUCCESS
      end
      i += 1_u64
    end
    cc.CUDA_ERROR_INVALID_VALUE
  end

  pub def validate_device_range?(dptr: UInt64, byte_count: UInt64) -> Bool
    return true if byte_count == 0_u64
    return false if dptr == 0_u64
    i: Size = 0_u64
    while i < @allocs.size
      a = @allocs[i]
      if dptr >= a.dptr && dptr - a.dptr <= a.byte_size
        rem = a.byte_size - (dptr - a.dptr)
        return byte_count <= rem
      end
      i += 1_u64
    end
    false
  end

  pub def cache_func_params!(func_id: UInt64, module_id: UInt64, slots: Array[FuncParamSlot])
    i: Size = 0_u64
    while i < @func_params.size
      if @func_params[i].func_id == func_id
        @func_params[i].module_id = module_id
        @func_params[i].slots = slots
        return
      end
      i += 1_u64
    end
    @func_params.push!(CachedFuncParams.new(func_id: func_id, module_id: module_id, slots: slots))
  end

  pub def has_func_params?(func_id: UInt64) -> Bool
    i: Size = 0_u64
    while i < @func_params.size
      return true if @func_params[i].func_id == func_id
      i += 1_u64
    end
    false
  end

  # Evicts all cached function param layouts owned by `module_id` on `cuModuleUnload`.
  pub def evict_module_funcs!(module_id: UInt64) -> UInt64
    mut kept = Array[CachedFuncParams].with_capacity(@func_params.size)
    evicted: UInt64 = 0_u64
    i: Size = 0_u64
    while i < @func_params.size
      fp = @func_params[i]
      if fp.module_id == module_id
        evicted += 1_u64
      else
        kept.push!(fp)
      end
      i += 1_u64
    end
    @func_params = kept
    evicted
  end

  # Validates a `cuLaunchKernel` call (active ctx, grid/block/shmem dims, and param layout safety).
  # Matches Rust `execution.rs:240-244`: rejects `uses_kernel_params` without cached param info!
  pub def validate_kernel_launch(
    func_id: UInt64,
    gx: UInt32,
    gy: UInt32,
    gz: UInt32,
    bx: UInt32,
    by: UInt32,
    bz: UInt32,
    shared_mem_bytes: UInt32,
    uses_kernel_params: Bool,
    extra_buf_len: UInt64
  ) -> UInt32
    _cid = match active_ctx_id
      when Ok(c)  then c
      when Err(e) then return e
    end
    return cc.CUDA_ERROR_INVALID_HANDLE if !cc.cuda_handle_id_valid?(func_id)
    return cc.CUDA_ERROR_INVALID_VALUE if extra_buf_len > cc.MAX_LAUNCH_EXTRA_BYTES
    if gx.to_u64 > 2147483647_u64 || gy.to_u64 > 65535_u64 || gz.to_u64 > 65535_u64 ||
       bx.to_u64 > 1024_u64 || by.to_u64 > 1024_u64 || bz.to_u64 > 64_u64
      return cc.CUDA_ERROR_INVALID_VALUE
    end
    if !cc.cuda_grid_launch_dims_valid?(
      gx.to_u64, gy.to_u64, gz.to_u64,
      bx.to_u64, by.to_u64, bz.to_u64,
      shared_mem_bytes.to_u64
    )
      return cc.CUDA_ERROR_INVALID_VALUE
    end
    if extra_buf_len == 0_u64 && uses_kernel_params && !has_func_params?(func_id)
      return cc.CUDA_ERROR_NOT_SUPPORTED
    end
    cc.CUDA_SUCCESS
  end
end
