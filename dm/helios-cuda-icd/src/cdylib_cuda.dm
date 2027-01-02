# Helios CUDA Driver API Shim — Live Shared-Library (`libhelios_cuda_icd.so`) C-ABI Entrypoint
# Owns:    All 85 exported CUDA Driver API (`cu*`) symbols, context stack, ParamInfo cache, zero-alloc SHM launch/DtoH
# Flow:    libcuda.so.1 callers -> cdylib_cuda -> rpc_transport (SHM BulkArena / TCP) -> helios-host
# Failure: returns canonical CUresult error codes; logs structured `helios_proto.debug_trace` diagnostics when enabled
# Debug:   HELIOS_DEBUG=rpc,shm,gpu (parsed once at cuInit -> 0 ns hot-path cost when 0)

module HeliosCudaIcdCdylib

import std.os.ffi as ffi
import std.core.endian as endian
import helios_proto.opcodes as op
import helios_proto.debug_trace as dt
import cuda_core as cc
import cuda_struct_offsets as cso
import module_parser as mp
import rpc_codec as rpc
import rpc_transport as transport

def cstr_eq?(cstr_ptr: RawPtr, expected: StrView) -> Bool
  return false if Ffi.null?(cstr_ptr)
  n = expected.size
  for i in 0...n
    return false if Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, i)) != expected.byte_at(i)
  end
  Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, n)) == 0_u8
end

# ============================================================================
# 1. Global Thread-Safe Live CUDA Runtime State (Zero Heap Boxing, Zero Leaks)
# ============================================================================

const CUDA_LOCK_UNLOCKED: Int32 = 0_i32
const CUDA_LOCK_LOCKED: Int32 = 1_i32
const CUDA_ERROR_INVALID_IMAGE: UInt32 = 200_u32
const CUDA_ERROR_INVALID_CONTEXT: UInt32 = 201_u32
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: Int32 = 75_i32
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: Int32 = 76_i32

static mut G_CUDA_LOCK: Int32 = 0_i32
static mut G_CUDA_TRANSPORT_KIND: UInt32 = 0_u32
static mut G_CUDA_TCP_FD: Int32 = -1_i32
static mut G_CUDA_SHM_BROKER_FD: Int32 = -1_i32
static mut G_CUDA_SHM_BAR2_FD: Int32 = -1_i32
static mut G_CUDA_SHM_BASE: UInt64 = 0_u64
static mut G_CUDA_SHM_LEN: UInt64 = 0_u64
static mut G_CUDA_SHM_QID: UInt32 = 0_u32
static mut G_CUDA_SHM_MAX_INLINE: UInt32 = 0_u32
static mut G_CUDA_SHM_QT_OFF: UInt64 = 0_u64
static mut G_CUDA_SHM_CMD_OFF: UInt64 = 0_u64
static mut G_CUDA_SHM_CMD_CAP: UInt64 = 0_u64
static mut G_CUDA_SHM_COMP_OFF: UInt64 = 0_u64
static mut G_CUDA_SHM_COMP_CAP: UInt64 = 0_u64
static mut G_CUDA_SHM_BA_OFF: UInt64 = 0_u64
static mut G_CUDA_SHM_BA_SZ: UInt64 = 0_u64
static mut G_CUDA_SHM_G2H_OFF: UInt64 = 0_u64
static mut G_CUDA_SHM_G2H_CAP: UInt64 = 0_u64
static mut G_CUDA_SHM_H2G_OFF: UInt64 = 0_u64
static mut G_CUDA_SHM_H2G_CAP: UInt64 = 0_u64
static mut G_CUDA_NEXT_SEQ: UInt64 = 2_u64
static mut G_CUDA_ACTIVE_FEATS: UInt64 = 0_u64
static mut G_CUDA_INITIALIZED: UInt32 = 0_u32
static mut G_CUDA_DEV_COUNT: Int32 = 0_i32

# Active context stack (depth 0..8) + primary context IDs (up to 16 devices)
static mut G_CTX_STACK: FixedArray[UInt64, 8] = FixedArray.filled(0_u64)
static mut G_CTX_DEPTH: UInt64 = 0_u64
static mut G_CTX_UNBOUND: UInt32 = 0_u32
static mut G_PRIMARY_CTXS: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
static mut G_PRIMARY_REFS: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
static mut G_PRIMARY_FLAGS: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)

# Host pinned memory tracking table (for `cuMemAllocHost` / `cuMemFreeHost` via `CAllocBuf`)
static mut G_HOST_PTRS: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_HOST_SIZES: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)

# Reusable 64 KiB BSS scratch for zero-alloc SHM completion ring pops & 4 KiB BSS launch packer (under `G_CUDA_LOCK`)
static mut G_CUDA_SHM_RX_SCRATCH: FixedArray[UInt8, 65536] = FixedArray.filled(0_u8)
static mut G_CUDA_LAUNCH_SCRATCH: FixedArray[UInt8, 4096] = FixedArray.filled(0_u8)
static mut G_CUDA_DEBUG_MASK: UInt32 = 0_u32

# Per-function `CudaParamInfo` cache (up to 64 functions x 32 params -> 0 repeated ParamInfo RTTs)
static mut G_PINFO_FIDS: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_PINFO_COUNTS: FixedArray[UInt32, 64] = FixedArray.filled(0_u32)
static mut G_PINFO_SIZES: FixedArray[UInt32, 2048] = FixedArray.filled(0_u32)
static mut G_PINFO_NEXT_SLOT: UInt32 = 0_u32

def find_cached_param_slot(fid: UInt64) -> Int64
  trusted(reason: "find cached CUDA function parameter slot without heap allocation") do
    for slot in 0...cso.CUDA_PINFO_CACHE_SLOTS
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_PINFO_FIDS), slot * 8)) == fid
        return slot
      end
    end
    -1
  end
end

def lookup_cached_param_sizes(fid: UInt64) -> Option[Array[UInt32]]
  trusted(reason: "lookup cached CUDA function parameter sizes table") do
    for slot in 0...64
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_PINFO_FIDS), slot * 8)) == fid
        cnt = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PINFO_COUNTS), slot * 4))
        mut szs = Array[UInt32].with_capacity(cnt.to_size)
        base_idx = slot * 32
        for k in 0...cnt.to_i64
          szs.push!(Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PINFO_SIZES), (base_idx + k) * 4)))
        end
        return Some(szs)
      end
    end
    None
  end
end

def store_cached_param_sizes!(fid: UInt64, sizes: Array[UInt32])
  return if sizes.size > 32_u64
  trusted(reason: "cache CUDA function parameter sizes in fixed static table") do
    slot = (Mem.volatile_read_u32(Mem.addr_of(G_PINFO_NEXT_SLOT)) & 63_u32).to_i64
    Mem.volatile_write_u32(Mem.addr_of(G_PINFO_NEXT_SLOT), ((slot + 1) & 63).to_u32)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_PINFO_FIDS), slot * 8), fid)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PINFO_COUNTS), slot * 4), sizes.size.to_u32)
    base_idx = slot * 32
    for k in 0...sizes.size.to_i64
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PINFO_SIZES), (base_idx + k) * 4), sizes[k])
    end
  end
end

def clear_cached_param_sizes!
  trusted(reason: "clear CUDA function parameter cache on module unload or shutdown") do
    for slot in 0...64
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_PINFO_FIDS), slot * 8), 0_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PINFO_COUNTS), slot * 4), 0_u32)
    end
  end
end

def lock_cuda!
  trusted(reason: "atomic CAS spinlock protecting live CUDA ICD global transport state") do
    p = Mem.addr_of(G_CUDA_LOCK)
    while !Atomic.cas_i32(p, CUDA_LOCK_UNLOCKED, CUDA_LOCK_LOCKED)
      Cpu.spin_hint
    end
  end
end

def unlock_cuda!
  trusted(reason: "release atomic spinlock on live CUDA ICD global transport state") do
    Atomic.store_i32_release(Mem.addr_of(G_CUDA_LOCK), CUDA_LOCK_UNLOCKED)
  end
end

def write_cstr_out(dst: RawPtr, max_len: Int32, text: StrView) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(dst) || max_len <= 0_i32
  limit = max_len.to_i64 - 1
  n = if text.size < limit then text.size else limit end
  if n > 0
    trusted(reason: "copy bounded CUDA C string into caller buffer") do
      ffi.memmove!(dst, text.as_ptr, n.to_u64)
    end
  end
  Mem.volatile_write_u8(Ffi.ptr_add(dst, n), 0_u8)
  cc.CUDA_SUCCESS
end

def write_ptr_out(dst: RawPtr, val: RawPtr)
  return if Ffi.null?(dst)
  v = val
  Mem.volatile_write_u64(dst, Mem.volatile_read_u64(Mem.addr_of(v)))
end

def ptr_to_id(p: RawPtr) -> UInt64
  v = p
  Mem.volatile_read_u64(Mem.addr_of(v))
end

def current_ctx_id -> UInt64
  trusted(reason: "read current bound CUDA context id from stack") do
    return 0_u64 if Mem.volatile_read_u32(Mem.addr_of(G_CTX_UNBOUND)) != 0_u32
    d = Mem.volatile_read_u64(Mem.addr_of(G_CTX_DEPTH))
    return 0_u64 if d == 0_u64 || d > 8_u64
    Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CTX_STACK), (d - 1_u64).to_i64 * 8))
  end
end

def push_ctx_id!(cid: UInt64)
  trusted(reason: "push CUDA context id onto current stack") do
    d = Mem.volatile_read_u64(Mem.addr_of(G_CTX_DEPTH))
    if d < 8_u64
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CTX_STACK), d.to_i64 * 8), cid)
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_DEPTH), d + 1_u64)
    else
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CTX_STACK), 7 * 8), cid)
    end
    Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 0_u32)
  end
end

def set_current_ctx_id!(cid: UInt64)
  trusted(reason: "replace top CUDA context id on current stack per cuCtxSetCurrent") do
    d = Mem.volatile_read_u64(Mem.addr_of(G_CTX_DEPTH))
    if d == 0_u64
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_STACK), cid)
      Mem.volatile_write_u64(Mem.addr_of(G_CTX_DEPTH), 1_u64)
    else
      idx = if d <= 8_u64 then (d - 1_u64).to_i64 else 7 end
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CTX_STACK), idx * 8), cid)
    end
    Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 0_u32)
  end
end

def pop_ctx_id! -> UInt64
  trusted(reason: "pop top CUDA context id from current stack") do
    d = Mem.volatile_read_u64(Mem.addr_of(G_CTX_DEPTH))
    return 0_u64 if d == 0_u64
    top = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CTX_STACK), (d - 1_u64).to_i64 * 8))
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_DEPTH), d - 1_u64)
    if d == 1_u64
      Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 1_u32)
    end
    top
  end
end

def store_cuda_raw_shm!(r: transport.CudaShmRawTransport, next_seq: UInt64)
  trusted(reason: "cache persistent CUDA SHM BAR2 mapping & broker descriptors") do
    Mem.volatile_write_u32(Mem.addr_of(G_CUDA_TRANSPORT_KIND), transport.TRANSPORT_SHM)
    Mem.volatile_write_u32(Mem.addr_of(G_CUDA_SHM_BROKER_FD), r.broker_fd.to_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_CUDA_SHM_BAR2_FD), r.shm_fd.to_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_BASE), r.shm_base)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_LEN), r.shm_len)
    Mem.volatile_write_u32(Mem.addr_of(G_CUDA_SHM_QID), r.queue_id)
    Mem.volatile_write_u32(Mem.addr_of(G_CUDA_SHM_MAX_INLINE), r.max_inline)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_QT_OFF), r.qt_off)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_CMD_OFF), r.cmd_off)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_CMD_CAP), r.cmd_cap)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_COMP_OFF), r.comp_off)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_COMP_CAP), r.comp_cap)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_BA_OFF), r.ba_off)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_BA_SZ), r.ba_sz)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_G2H_OFF), r.g2h_off)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_G2H_CAP), r.g2h_cap)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_H2G_OFF), r.h2g_off)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_H2G_CAP), r.h2g_cap)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_ACTIVE_FEATS), r.active_features)
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_NEXT_SEQ), next_seq)
  end
end

def load_cuda_raw_shm -> transport.CudaShmRawTransport
  trusted(reason: "read cached persistent CUDA SHM mapping & geometry") do
    transport.CudaShmRawTransport.new(
      broker_fd: Mem.volatile_read_u32(Mem.addr_of(G_CUDA_SHM_BROKER_FD)).to_i32,
      shm_fd: Mem.volatile_read_u32(Mem.addr_of(G_CUDA_SHM_BAR2_FD)).to_i32,
      shm_base: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_BASE)),
      shm_len: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_LEN)),
      queue_id: Mem.volatile_read_u32(Mem.addr_of(G_CUDA_SHM_QID)),
      max_inline: Mem.volatile_read_u32(Mem.addr_of(G_CUDA_SHM_MAX_INLINE)),
      qt_off: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_QT_OFF)),
      cmd_off: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_CMD_OFF)),
      cmd_cap: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_CMD_CAP)),
      comp_off: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_COMP_OFF)),
      comp_cap: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_COMP_CAP)),
      ba_off: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_BA_OFF)),
      ba_sz: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_BA_SZ)),
      g2h_off: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_G2H_OFF)),
      g2h_cap: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_G2H_CAP)),
      h2g_off: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_H2G_OFF)),
      h2g_cap: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_SHM_H2G_CAP)),
      active_features: Mem.volatile_read_u64(Mem.addr_of(G_CUDA_ACTIVE_FEATS))
    )
  end
end

def borrow_live_client -> Option[transport.CudaTransportClient]
  kind = trusted(reason: "read active CUDA transport kind") do
    Mem.volatile_read_u32(Mem.addr_of(G_CUDA_TRANSPORT_KIND))
  end
  seq = trusted(reason: "read CUDA RPC seq") do Mem.volatile_read_u64(Mem.addr_of(G_CUDA_NEXT_SEQ)) end
  if kind == transport.TRANSPORT_SHM
    scratch_addr = trusted(reason: "address of static 64 KiB BSS CUDA SHM rx scratch under G_CUDA_LOCK") do
      ffi.ptr_to_u64(Mem.addr_of(G_CUDA_SHM_RX_SCRATCH))
    end
    return Some(transport.CudaTransportClient.from_raw_shm_with_scratch(load_cuda_raw_shm, seq, scratch_addr, 65536_u64))
  end
  fd = trusted(reason: "read cached CUDA TCP socket fd") do
    Mem.volatile_read_u32(Mem.addr_of(G_CUDA_TCP_FD)).to_i32
  end
  return None if fd < 0_i32
  feats = trusted(reason: "read CUDA active features") do Mem.volatile_read_u64(Mem.addr_of(G_CUDA_ACTIVE_FEATS)) end
  Some(transport.CudaTransportClient.from_raw_tcp_fd(fd, seq, feats))
end

def return_live_client!(mut cli: transport.CudaTransportClient)
  seq = cli.next_seq_id
  _ = cli.into_raw_tcp_fd!
  trusted(reason: "store updated CUDA RPC seq") do
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_NEXT_SEQ), seq)
  end
end

def ensure_connected_and_init!(flags: UInt32) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if !cc.cuda_init_flags_valid?(flags)
  mask = dt.debug_mask_from_env
  trusted(reason: "cache HELIOS_DEBUG bitmask once at cuInit") do
    Mem.volatile_write_u32(Mem.addr_of(G_CUDA_DEBUG_MASK), mask)
  end
  kind = trusted(reason: "check existing CUDA transport kind") do
    Mem.volatile_read_u32(Mem.addr_of(G_CUDA_TRANSPORT_KIND))
  end
  if kind == transport.TRANSPORT_DISCONNECTED
    # 1. Try guest-agent SHM broker (`/run/helios/guest-broker.sock` or `HELIOS_BROKER_SOCKET`) first
    match transport.connect_raw_shm_from_env
      when Ok(raw) then
        mut cli = transport.CudaTransportClient.from_raw_shm(raw, 1_u64)
        rc = cli.live_init!(flags)
        if rc != cc.CUDA_SUCCESS
          _ = cli.into_raw_tcp_fd!
          transport.raw_shm_close!(raw)
          return rc
        end
        cnt = match cli.live_device_get_count!
          when Ok(n)  then n
          when Err(_) then 0_i32
        end
        seq = cli.next_seq_id
        _ = cli.into_raw_tcp_fd!
        store_cuda_raw_shm!(raw, seq)
        trusted(reason: "record CUDA SHM device count & initialized flag") do
          Mem.volatile_write_u32(Mem.addr_of(G_CUDA_DEV_COUNT), cnt.to_u32)
          Mem.volatile_write_u32(Mem.addr_of(G_CUDA_INITIALIZED), 1_u32)
        end
        return cc.CUDA_SUCCESS
      when Err(_) then
    end

    # 2. Fallback to TCP (`HELIOS_HOST_ADDR` or default 127.0.0.1:9456)
    match transport.CudaTransportClient.connect_from_env
      when Ok(c) then
        mut cli = c
        rc = cli.live_init!(flags)
        if rc != cc.CUDA_SUCCESS
          cli.close!
          return rc
        end
        cnt = match cli.live_device_get_count!
          when Ok(n)  then n
          when Err(_) then 0_i32
        end
        seq = cli.next_seq_id
        feats = cli.active_features
        new_fd = cli.into_raw_tcp_fd!
        trusted(reason: "cache live CUDA TCP fd and device count") do
          Mem.volatile_write_u32(Mem.addr_of(G_CUDA_TRANSPORT_KIND), transport.TRANSPORT_TCP)
          Mem.volatile_write_u32(Mem.addr_of(G_CUDA_TCP_FD), new_fd.to_u32)
          Mem.volatile_write_u64(Mem.addr_of(G_CUDA_NEXT_SEQ), seq)
          Mem.volatile_write_u64(Mem.addr_of(G_CUDA_ACTIVE_FEATS), feats)
          Mem.volatile_write_u32(Mem.addr_of(G_CUDA_DEV_COUNT), cnt.to_u32)
          Mem.volatile_write_u32(Mem.addr_of(G_CUDA_INITIALIZED), 1_u32)
        end
        return cc.CUDA_SUCCESS
      when Err(_) then
        return cc.CUDA_ERROR_NO_DEVICE
    end
  end
  trusted(reason: "mark CUDA initialized") do
    Mem.volatile_write_u32(Mem.addr_of(G_CUDA_INITIALIZED), 1_u32)
  end
  cc.CUDA_SUCCESS
end

def is_cuda_init? -> Bool
  trusted(reason: "read CUDA initialized flag") do
    Mem.volatile_read_u32(Mem.addr_of(G_CUDA_INITIALIZED)) != 0_u32
  end
end

# ============================================================================
# 2. Exported CUDA Driver API C-ABI Surface (All 85 Exact Rust `cu*` Symbols)
# ============================================================================

#[export("cuInit")]
#[extern_c(no_unwind)]
pub def live_cu_init(flags: UInt32) -> UInt32
  lock_cuda!
  rc = ensure_connected_and_init!(flags)
  unlock_cuda!
  rc
end

#[export("cuDriverGetVersion")]
#[extern_c(no_unwind)]
pub def live_cu_driver_get_version(p_ver: RawPtr) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_ver)
  Mem.volatile_write_u32(p_ver, cc.HELIOS_CUDA_DRIVER_VERSION.to_u32)
  cc.CUDA_SUCCESS
end

#[export("cuGetErrorName")]
#[extern_c(no_unwind)]
pub def live_cu_get_error_name(err: UInt32, pp_str: RawPtr) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(pp_str)
  msg = if err == cc.CUDA_SUCCESS then "CUDA_SUCCESS\0"
  elsif err == cc.CUDA_ERROR_INVALID_VALUE then "CUDA_ERROR_INVALID_VALUE\0"
  elsif err == cc.CUDA_ERROR_OUT_OF_MEMORY then "CUDA_ERROR_OUT_OF_MEMORY\0"
  elsif err == cc.CUDA_ERROR_NOT_INITIALIZED then "CUDA_ERROR_NOT_INITIALIZED\0"
  elsif err == cc.CUDA_ERROR_NO_DEVICE then "CUDA_ERROR_NO_DEVICE\0"
  elsif err == cc.CUDA_ERROR_INVALID_DEVICE then "CUDA_ERROR_INVALID_DEVICE\0"
  elsif err == CUDA_ERROR_INVALID_CONTEXT then "CUDA_ERROR_INVALID_CONTEXT\0"
  elsif err == cc.CUDA_ERROR_INVALID_HANDLE then "CUDA_ERROR_INVALID_HANDLE\0"
  elsif err == cc.CUDA_ERROR_NOT_FOUND then "CUDA_ERROR_NOT_FOUND\0"
  elsif err == cc.CUDA_ERROR_NOT_READY then "CUDA_ERROR_NOT_READY\0"
  elsif err == cc.CUDA_ERROR_NOT_SUPPORTED then "CUDA_ERROR_NOT_SUPPORTED\0"
  else "CUDA_ERROR_UNKNOWN\0"
  end
  write_ptr_out(pp_str, msg.as_ptr)
  cc.CUDA_SUCCESS
end

#[export("cuGetErrorString")]
#[extern_c(no_unwind)]
pub def live_cu_get_error_string(err: UInt32, pp_str: RawPtr) -> UInt32
  live_cu_get_error_name(err, pp_str)
end

#[export("cuDeviceGetCount")]
#[extern_c(no_unwind)]
pub def live_cu_device_get_count(p_count: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_count)
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_device_get_count!
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(cnt) then
      trusted(reason: "cache live CUDA device count") do
        Mem.volatile_write_u32(Mem.addr_of(G_CUDA_DEV_COUNT), cnt.to_u32)
      end
      Mem.volatile_write_u32(p_count, cnt.to_u32)
      cc.CUDA_SUCCESS
    when Err(e) then e
  end
end

#[export("cuDeviceGet")]
#[extern_c(no_unwind)]
pub def live_cu_device_get(p_dev: RawPtr, ordinal: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_dev)
  cnt = trusted(reason: "read cached CUDA device count") do
    Mem.volatile_read_u32(Mem.addr_of(G_CUDA_DEV_COUNT)).to_i32
  end
  return cc.CUDA_ERROR_INVALID_DEVICE if !cc.cuda_device_ordinal_valid?(ordinal, cnt)
  Mem.volatile_write_u32(p_dev, ordinal.to_u32)
  cc.CUDA_SUCCESS
end

#[export("cuDeviceGetName")]
#[extern_c(no_unwind)]
pub def live_cu_device_get_name(dst: RawPtr, max_len: Int32, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(dst) || max_len <= 0_i32
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_device_get_name!(dev)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(name) then write_cstr_out(dst, max_len, name)
    when Err(e)   then e
  end
end

#[export("cuDeviceGetUuid")]
#[extern_c(no_unwind)]
pub def live_cu_device_get_uuid(p_uuid: RawPtr, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_uuid)
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_device_get_uuid!(dev)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(bytes) then
      n = if bytes.size < 16_u64 then bytes.size.to_i64 else 16 end
      for i in 0...n
        Mem.volatile_write_u8(Ffi.ptr_add(p_uuid, i), bytes[i])
      end
      cc.CUDA_SUCCESS
    when Err(e) then e
  end
end

#[export("cuDeviceGetUuid_v2")]
#[extern_c(no_unwind)]
pub def live_cu_device_get_uuid_v2(p_uuid: RawPtr, dev: Int32) -> UInt32
  live_cu_device_get_uuid(p_uuid, dev)
end

#[export("cuDeviceGetPCIBusId")]
#[extern_c(no_unwind)]
pub def live_cu_device_get_pci_bus_id(dst: RawPtr, max_len: Int32, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(dst) || max_len <= 0_i32
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_device_get_pci_bus_id!(dev)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(s)  then write_cstr_out(dst, max_len, s)
    when Err(e) then e
  end
end

#[export("cuDeviceGetAttribute")]
#[extern_c(no_unwind)]
pub def live_cu_device_get_attribute(p_val: RawPtr, attr: Int32, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_val)
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_device_get_attribute!(dev, attr)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(v)  then Mem.volatile_write_u32(p_val, v.to_u32); cc.CUDA_SUCCESS
    when Err(e) then e
  end
end

#[export("cuDeviceComputeCapability")]
#[extern_c(no_unwind)]
pub def live_cu_device_compute_capability(p_maj: RawPtr, p_min: RawPtr, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_maj) || Ffi.null?(p_min)
  rc1 = live_cu_device_get_attribute(p_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)
  return rc1 if rc1 != cc.CUDA_SUCCESS
  live_cu_device_get_attribute(p_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)
end

#[export("cuDeviceTotalMem_v2")]
#[extern_c(no_unwind)]
pub def live_cu_device_total_mem_v2(p_bytes: RawPtr, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_bytes)
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_device_total_mem!(dev)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(sz) then Mem.volatile_write_u64(p_bytes, sz); cc.CUDA_SUCCESS
    when Err(e) then e
  end
end

#[export("cuDeviceTotalMem")]
#[extern_c(no_unwind)]
pub def live_cu_device_total_mem(p_bytes: RawPtr, dev: Int32) -> UInt32
  live_cu_device_total_mem_v2(p_bytes, dev)
end

#[export("cuCtxCreate_v2")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_create_v2(p_ctx: RawPtr, flags: UInt32, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_ctx)
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_ctx_create!(dev, flags)
  return_live_client!(mut cli)
  match res
    when Ok(cid) then
      push_ctx_id!(cid)
      Mem.volatile_write_u64(p_ctx, cid)
      unlock_cuda!
      cc.CUDA_SUCCESS
    when Err(e) then
      unlock_cuda!
      e
  end
end

#[export("cuCtxCreate")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_create(p_ctx: RawPtr, flags: UInt32, dev: Int32) -> UInt32
  live_cu_ctx_create_v2(p_ctx, flags, dev)
end

#[export("cuCtxDestroy_v2")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_destroy_v2(ctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = ptr_to_id(ctx)
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_ctx_destroy!(cid)
  return_live_client!(mut cli)
  if current_ctx_id == cid
    _ = pop_ctx_id!
  end
  unlock_cuda!
  rc
end

#[export("cuCtxDestroy")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_destroy(ctx: RawPtr) -> UInt32
  live_cu_ctx_destroy_v2(ctx)
end

#[export("cuCtxSetCurrent")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_set_current(ctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = ptr_to_id(ctx)
  lock_cuda!
  if cid == 0_u64
    _ = pop_ctx_id!
    trusted(reason: "unbind current CUDA context") do
      Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 1_u32)
    end
  else
    set_current_ctx_id!(cid)
  end
  unlock_cuda!
  cc.CUDA_SUCCESS
end

#[export("cuCtxGetCurrent")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_get_current(p_ctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_ctx)
  lock_cuda!
  cid = current_ctx_id
  unlock_cuda!
  Mem.volatile_write_u64(p_ctx, cid)
  cc.CUDA_SUCCESS
end

#[export("cuCtxPushCurrent_v2")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_push_current_v2(ctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = ptr_to_id(ctx)
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  push_ctx_id!(cid)
  unlock_cuda!
  cc.CUDA_SUCCESS
end

#[export("cuCtxPushCurrent")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_push_current(ctx: RawPtr) -> UInt32
  live_cu_ctx_push_current_v2(ctx)
end

#[export("cuCtxPopCurrent_v2")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_pop_current_v2(p_ctx: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  lock_cuda!
  popped = pop_ctx_id!
  unlock_cuda!
  if !Ffi.null?(p_ctx)
    Mem.volatile_write_u64(p_ctx, popped)
  end
  cc.CUDA_SUCCESS
end

#[export("cuCtxPopCurrent")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_pop_current(p_ctx: RawPtr) -> UInt32
  live_cu_ctx_pop_current_v2(p_ctx)
end

#[export("cuCtxGetDevice")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_get_device(p_dev: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_dev)
  return CUDA_ERROR_INVALID_CONTEXT if current_ctx_id == 0_u64
  Mem.volatile_write_u32(p_dev, 0_u32)
  cc.CUDA_SUCCESS
end

#[export("cuCtxGetApiVersion")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_get_api_version(_ctx: RawPtr, p_ver: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_ver)
  Mem.volatile_write_u32(p_ver, cc.HELIOS_CUDA_CTX_API_VERSION)
  cc.CUDA_SUCCESS
end

#[export("cuCtxGetLimit")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_get_limit(p_val: RawPtr, limit: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_val)
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_ctx_get_limit!(cid, limit)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(v)  then Mem.volatile_write_u64(p_val, v); cc.CUDA_SUCCESS
    when Err(e) then e
  end
end

#[export("cuCtxSetLimit")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_set_limit(limit: UInt32, value: UInt64) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_ctx_set_limit!(cid, limit, value)
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuCtxGetStreamPriorityRange")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_get_stream_priority_range(p_least: RawPtr, p_greatest: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_ctx_get_stream_priority_range!(cid)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(pr) then
      if !Ffi.null?(p_least) then Mem.volatile_write_u32(p_least, pr.least_priority.to_u32) end
      if !Ffi.null?(p_greatest) then Mem.volatile_write_u32(p_greatest, pr.greatest_priority.to_u32) end
      cc.CUDA_SUCCESS
    when Err(e) then e
  end
end

#[export("cuCtxSynchronize")]
#[extern_c(no_unwind)]
pub def live_cu_ctx_synchronize -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_ctx_synchronize!(cid)
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuDevicePrimaryCtxRetain")]
#[extern_c(no_unwind)]
pub def live_cu_device_primary_ctx_retain(p_ctx: RawPtr, dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_ctx)
  return cc.CUDA_ERROR_INVALID_DEVICE if dev < 0_i32 || dev >= 16_i32
  lock_cuda!
  existing = trusted(reason: "read cached primary context id") do
    Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_CTXS), dev.to_i64 * 8))
  end
  if existing != 0_u64
    trusted(reason: "increment primary context refcount") do
      r = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_REFS), dev.to_i64 * 4))
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_REFS), dev.to_i64 * 4), r + 1_u32)
    end
    Mem.volatile_write_u64(p_ctx, existing)
    unlock_cuda!
    return cc.CUDA_SUCCESS
  end
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  flags = trusted(reason: "read primary context flags") do
    Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_FLAGS), dev.to_i64 * 4))
  end
  res = cli.live_ctx_create!(dev, flags)
  return_live_client!(mut cli)
  match res
    when Ok(cid) then
      trusted(reason: "store primary context id and refcount=1") do
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_CTXS), dev.to_i64 * 8), cid)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_REFS), dev.to_i64 * 4), 1_u32)
      end
      Mem.volatile_write_u64(p_ctx, cid)
      unlock_cuda!
      cc.CUDA_SUCCESS
    when Err(e) then
      unlock_cuda!
      e
  end
end

#[export("cuDevicePrimaryCtxRelease_v2")]
#[extern_c(no_unwind)]
pub def live_cu_device_primary_ctx_release_v2(dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_DEVICE if dev < 0_i32 || dev >= 16_i32
  lock_cuda!
  refs = trusted(reason: "read primary context refcount") do
    Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_REFS), dev.to_i64 * 4))
  end
  if refs <= 1_u32
    cid = trusted(reason: "read primary context id before release") do
      Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_CTXS), dev.to_i64 * 8))
    end
    if cid != 0_u64
      if c = borrow_live_client
        mut cli = c
        _ = cli.live_ctx_destroy!(cid)
        return_live_client!(mut cli)
      end
    end
    trusted(reason: "clear primary context slot") do
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_CTXS), dev.to_i64 * 8), 0_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_REFS), dev.to_i64 * 4), 0_u32)
    end
  else
    trusted(reason: "decrement primary context refcount") do
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_REFS), dev.to_i64 * 4), refs - 1_u32)
    end
  end
  unlock_cuda!
  cc.CUDA_SUCCESS
end

#[export("cuDevicePrimaryCtxRelease")]
#[extern_c(no_unwind)]
pub def live_cu_device_primary_ctx_release(dev: Int32) -> UInt32
  live_cu_device_primary_ctx_release_v2(dev)
end

#[export("cuDevicePrimaryCtxGetState")]
#[extern_c(no_unwind)]
pub def live_cu_device_primary_ctx_get_state(dev: Int32, p_flags: RawPtr, p_active: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_DEVICE if dev < 0_i32 || dev >= 16_i32
  trusted(reason: "read primary context state") do
    if !Ffi.null?(p_flags)
      Mem.volatile_write_u32(p_flags, Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_FLAGS), dev.to_i64 * 4)))
    end
    if !Ffi.null?(p_active)
      act = if Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_REFS), dev.to_i64 * 4)) > 0_u32 then 1_u32 else 0_u32 end
      Mem.volatile_write_u32(p_active, act)
    end
  end
  cc.CUDA_SUCCESS
end

#[export("cuDevicePrimaryCtxSetFlags_v2")]
#[extern_c(no_unwind)]
pub def live_cu_device_primary_ctx_set_flags_v2(dev: Int32, flags: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_DEVICE if dev < 0_i32 || dev >= 16_i32
  trusted(reason: "store primary context flags") do
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_FLAGS), dev.to_i64 * 4), flags)
  end
  cc.CUDA_SUCCESS
end

#[export("cuDevicePrimaryCtxSetFlags")]
#[extern_c(no_unwind)]
pub def live_cu_device_primary_ctx_set_flags(dev: Int32, flags: UInt32) -> UInt32
  live_cu_device_primary_ctx_set_flags_v2(dev, flags)
end

#[export("cuDevicePrimaryCtxReset_v2")]
#[extern_c(no_unwind)]
pub def live_cu_device_primary_ctx_reset_v2(dev: Int32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_DEVICE if dev < 0_i32 || dev >= 16_i32
  trusted(reason: "force primary context refcount to 1 before release") do
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_REFS), dev.to_i64 * 4), 1_u32)
  end
  live_cu_device_primary_ctx_release_v2(dev)
end

#[export("cuDevicePrimaryCtxReset")]
#[extern_c(no_unwind)]
pub def live_cu_device_primary_ctx_reset(dev: Int32) -> UInt32
  live_cu_device_primary_ctx_reset_v2(dev)
end

#[export("cuMemGetInfo_v2")]
#[extern_c(no_unwind)]
pub def live_cu_mem_get_info_v2(p_free: RawPtr, p_total: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_mem_get_info!(cid)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(mi) then
      if !Ffi.null?(p_free) then Mem.volatile_write_u64(p_free, mi.free_bytes) end
      if !Ffi.null?(p_total) then Mem.volatile_write_u64(p_total, mi.total_bytes) end
      cc.CUDA_SUCCESS
    when Err(e) then e
  end
end

#[export("cuMemGetInfo")]
#[extern_c(no_unwind)]
pub def live_cu_mem_get_info(p_free: RawPtr, p_total: RawPtr) -> UInt32
  live_cu_mem_get_info_v2(p_free, p_total)
end

#[export("cuMemAlloc_v2")]
#[extern_c(no_unwind)]
pub def live_cu_mem_alloc_v2(p_dptr: RawPtr, byte_size: UInt64) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_dptr) || byte_size == 0_u64
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_mem_alloc!(cid, byte_size)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(dptr) then Mem.volatile_write_u64(p_dptr, dptr); cc.CUDA_SUCCESS
    when Err(e)   then e
  end
end

#[export("cuMemAlloc")]
#[extern_c(no_unwind)]
pub def live_cu_mem_alloc(p_dptr: RawPtr, byte_size: UInt64) -> UInt32
  live_cu_mem_alloc_v2(p_dptr, byte_size)
end

#[export("cuMemFree_v2")]
#[extern_c(no_unwind)]
pub def live_cu_mem_free_v2(dptr: UInt64) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_SUCCESS if dptr == 0_u64
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_mem_free!(cid, dptr)
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuMemFree")]
#[extern_c(no_unwind)]
pub def live_cu_mem_free(dptr: UInt64) -> UInt32
  live_cu_mem_free_v2(dptr)
end

#[export("cuMemAllocHost_v2")]
#[extern_c(no_unwind)]
pub def live_cu_mem_alloc_host_v2(pp: RawPtr, byte_size: UInt64) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(pp) || byte_size == 0_u64
  match ffi.CAllocBuf.alloc(byte_size.to_size)
    when Some(b) then
      mut buf = b
      raw_p = trusted(reason: "detach CAllocBuf pointer for cuMemAllocHost") do buf.into_raw! end
      p_u64 = ffi.ptr_to_u64(raw_p)
      lock_cuda!
      trusted(reason: "record cuMemAllocHost buffer in table") do
        for i in 0...64
          if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_HOST_PTRS), i * 8)) == 0_u64
            Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_HOST_PTRS), i * 8), p_u64)
            Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_HOST_SIZES), i * 8), byte_size)
            break
          end
        end
      end
      unlock_cuda!
      write_ptr_out(pp, raw_p)
      cc.CUDA_SUCCESS
    when None then cc.CUDA_ERROR_OUT_OF_MEMORY
  end
end

#[export("cuMemAllocHost")]
#[extern_c(no_unwind)]
pub def live_cu_mem_alloc_host(pp: RawPtr, byte_size: UInt64) -> UInt32
  live_cu_mem_alloc_host_v2(pp, byte_size)
end

#[export("cuMemHostAlloc")]
#[extern_c(no_unwind)]
pub def live_cu_mem_host_alloc(pp: RawPtr, byte_size: UInt64, _flags: UInt32) -> UInt32
  live_cu_mem_alloc_host_v2(pp, byte_size)
end

#[export("cuMemFreeHost")]
#[extern_c(no_unwind)]
pub def live_cu_mem_free_host(p: RawPtr) -> UInt32
  return cc.CUDA_SUCCESS if Ffi.null?(p)
  target = ptr_to_id(p)
  lock_cuda!
  trusted(reason: "free cuMemAllocHost buffer") do
    for i in 0...64
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_HOST_PTRS), i * 8)) == target
        sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_HOST_SIZES), i * 8))
        if _b = ffi.CAllocBuf.from_raw(p, sz.to_size)
        end
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_HOST_PTRS), i * 8), 0_u64)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_HOST_SIZES), i * 8), 0_u64)
        break
      end
    end
  end
  unlock_cuda!
  cc.CUDA_SUCCESS
end

def do_memcpy_htod!(dst_dptr: UInt64, src_host: RawPtr, byte_count: UInt64, stream_opt: Option[UInt64]) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_SUCCESS if byte_count == 0_u64
  return cc.CUDA_ERROR_INVALID_VALUE if dst_dptr == 0_u64 || Ffi.null?(src_host)
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  kind = trusted(reason: "check active CUDA transport kind for single-copy HtoD") do
    Mem.volatile_read_u32(Mem.addr_of(G_CUDA_TRANSPORT_KIND))
  end
  if kind == transport.TRANSPORT_SHM
    seq = trusted(reason: "read CUDA RPC seq for single-copy SHM HtoD") do
      Mem.volatile_read_u64(Mem.addr_of(G_CUDA_NEXT_SEQ))
    end
    res = transport.raw_shm_send_cuda_htod_raw!(load_cuda_raw_shm, cid, dst_dptr, stream_opt, src_host, byte_count, seq)
    match res
      when Ok(next_seq) then
        trusted(reason: "update CUDA RPC seq after SHM HtoD") do
          Mem.volatile_write_u64(Mem.addr_of(G_CUDA_NEXT_SEQ), next_seq)
        end
        unlock_cuda!
        return cc.CUDA_SUCCESS
      when Err(e) then
        trusted(reason: "advance CUDA RPC seq past failed multi-chunk SHM HtoD to avoid seq_id reuse") do
          Mem.volatile_write_u64(Mem.addr_of(G_CUDA_NEXT_SEQ), seq + (byte_count / 4096_u64) + 16_u64)
        end
        unlock_cuda!
        return e
    end
  end
  mut buf = Array[UInt8].with_capacity(byte_count.to_size)
  buf.resize!(byte_count.to_size)
  trusted(reason: "copy cuMemcpyHtoD host buffer into TCP RPC payload") do
    ffi.memmove!(buf.as_mut_ptr, src_host, byte_count)
  end
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_memcpy_htod!(cid, dst_dptr, stream_opt, buf.as_bytes)
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuMemcpyHtoD_v2")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_htod_v2(dst_dptr: UInt64, src_host: RawPtr, byte_count: UInt64) -> UInt32
  do_memcpy_htod!(dst_dptr, src_host, byte_count, None)
end

#[export("cuMemcpyHtoD")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_htod(dst_dptr: UInt64, src_host: RawPtr, byte_count: UInt64) -> UInt32
  do_memcpy_htod!(dst_dptr, src_host, byte_count, None)
end

#[export("cuMemcpyHtoDAsync_v2")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_htod_async_v2(dst_dptr: UInt64, src_host: RawPtr, byte_count: UInt64, stream: RawPtr) -> UInt32
  do_memcpy_htod!(dst_dptr, src_host, byte_count, Some(ptr_to_id(stream)))
end

#[export("cuMemcpyHtoDAsync")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_htod_async(dst_dptr: UInt64, src_host: RawPtr, byte_count: UInt64, stream: RawPtr) -> UInt32
  do_memcpy_htod!(dst_dptr, src_host, byte_count, Some(ptr_to_id(stream)))
end

def do_memcpy_dtoh!(dst_host: RawPtr, src_dptr: UInt64, byte_count: UInt64, stream_opt: Option[UInt64]) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_SUCCESS if byte_count == 0_u64
  return cc.CUDA_ERROR_INVALID_VALUE if src_dptr == 0_u64 || Ffi.null?(dst_host)
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  kind = trusted(reason: "check active CUDA transport kind for zero-copy single-copy SHM DtoH") do
    Mem.volatile_read_u32(Mem.addr_of(G_CUDA_TRANSPORT_KIND))
  end
  if kind == transport.TRANSPORT_SHM
    seq = trusted(reason: "read CUDA RPC seq for single-copy SHM DtoH") do
      Mem.volatile_read_u64(Mem.addr_of(G_CUDA_NEXT_SEQ))
    end
    scratch_addr = trusted(reason: "address of static 64 KiB BSS CUDA rx scratch") do
      ffi.ptr_to_u64(Mem.addr_of(G_CUDA_SHM_RX_SCRATCH))
    end
    res = transport.raw_shm_recv_cuda_dtoh_raw!(
      load_cuda_raw_shm, cid, src_dptr, stream_opt, dst_host, byte_count, seq, scratch_addr, cso.CUDA_SHM_RX_SCRATCH_BYTES
    )
    match res
      when Ok(next_seq) then
        trusted(reason: "update CUDA RPC seq after SHM DtoH") do
          Mem.volatile_write_u64(Mem.addr_of(G_CUDA_NEXT_SEQ), next_seq)
        end
        unlock_cuda!
        return cc.CUDA_SUCCESS
      when Err(e) then
        trusted(reason: "advance CUDA RPC seq past failed multi-chunk SHM DtoH to avoid seq_id reuse") do
          Mem.volatile_write_u64(Mem.addr_of(G_CUDA_NEXT_SEQ), seq + (byte_count / 4096_u64) + 16_u64)
        end
        dmask = trusted(reason: "read cached CUDA debug mask") do Mem.volatile_read_u32(Mem.addr_of(G_CUDA_DEBUG_MASK)) end
        if dt.trace_enabled?(dmask, dt.TRACE_GPU)
          dt.log_error_line(dt.format_cuda_error("helios-cuda-icd", cid, "cuMemcpyDtoH", e, "bytes=#{byte_count}"))
        end
        unlock_cuda!
        return e
    end
  end
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_memcpy_dtoh!(cid, src_dptr, stream_opt, byte_count)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(bytes) then
      n = if bytes.size.to_u64 < byte_count then bytes.size.to_i64 else byte_count.to_i64 end
      if n > 0
        trusted(reason: "copy cuMemcpyDtoH response bytes into caller host buffer") do
          ffi.memmove!(dst_host, bytes.as_ptr, n.to_u64)
        end
      end
      cc.CUDA_SUCCESS
    when Err(e) then e
  end
end

#[export("cuMemcpyDtoH_v2")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_dtoh_v2(dst_host: RawPtr, src_dptr: UInt64, byte_count: UInt64) -> UInt32
  do_memcpy_dtoh!(dst_host, src_dptr, byte_count, None)
end

#[export("cuMemcpyDtoH")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_dtoh(dst_host: RawPtr, src_dptr: UInt64, byte_count: UInt64) -> UInt32
  do_memcpy_dtoh!(dst_host, src_dptr, byte_count, None)
end

#[export("cuMemcpyDtoHAsync_v2")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_dtoh_async_v2(dst_host: RawPtr, src_dptr: UInt64, byte_count: UInt64, stream: RawPtr) -> UInt32
  do_memcpy_dtoh!(dst_host, src_dptr, byte_count, Some(ptr_to_id(stream)))
end

#[export("cuMemcpyDtoHAsync")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_dtoh_async(dst_host: RawPtr, src_dptr: UInt64, byte_count: UInt64, stream: RawPtr) -> UInt32
  do_memcpy_dtoh!(dst_host, src_dptr, byte_count, Some(ptr_to_id(stream)))
end

def do_memcpy_dtod!(dst_dptr: UInt64, src_dptr: UInt64, byte_count: UInt64, stream_opt: Option[UInt64]) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_SUCCESS if byte_count == 0_u64
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_memcpy_dtod!(cid, dst_dptr, src_dptr, stream_opt, byte_count)
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuMemcpyDtoD_v2")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_dtod_v2(dst: UInt64, src: UInt64, n: UInt64) -> UInt32
  do_memcpy_dtod!(dst, src, n, None)
end

#[export("cuMemcpyDtoD")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_dtod(dst: UInt64, src: UInt64, n: UInt64) -> UInt32
  do_memcpy_dtod!(dst, src, n, None)
end

#[export("cuMemcpyDtoDAsync_v2")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_dtod_async_v2(dst: UInt64, src: UInt64, n: UInt64, stream: RawPtr) -> UInt32
  do_memcpy_dtod!(dst, src, n, Some(ptr_to_id(stream)))
end

#[export("cuMemcpyDtoDAsync")]
#[extern_c(no_unwind)]
pub def live_cu_memcpy_dtod_async(dst: UInt64, src: UInt64, n: UInt64, stream: RawPtr) -> UInt32
  do_memcpy_dtod!(dst, src, n, Some(ptr_to_id(stream)))
end

#[export("cuMemsetD8_v2")]
#[extern_c(no_unwind)]
pub def live_cu_memset_d8_v2(dst: UInt64, val: UInt8, count: UInt64) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_memset_d8!(cid, dst, val, count)
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuMemsetD8")]
#[extern_c(no_unwind)]
pub def live_cu_memset_d8(dst: UInt64, val: UInt8, count: UInt64) -> UInt32
  live_cu_memset_d8_v2(dst, val, count)
end

#[export("cuMemsetD32_v2")]
#[extern_c(no_unwind)]
pub def live_cu_memset_d32_v2(dst: UInt64, val: UInt32, count: UInt64) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_memset_d32!(cid, dst, val, count)
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuMemsetD32")]
#[extern_c(no_unwind)]
pub def live_cu_memset_d32(dst: UInt64, val: UInt32, count: UInt64) -> UInt32
  live_cu_memset_d32_v2(dst, val, count)
end

def read_module_image_bytes(image: RawPtr) -> Option[Array[UInt8]]
  return None if Ffi.null?(image)
  # Probe first 64 bytes to detect fatbin / ELF64 / NUL-terminated PTX
  m0 = Mem.volatile_read_u8(image)
  m1 = Mem.volatile_read_u8(Ffi.ptr_add(image, 1))
  m2 = Mem.volatile_read_u8(Ffi.ptr_add(image, 2))
  m3 = Mem.volatile_read_u8(Ffi.ptr_add(image, 3))
  magic = m0.to_u32 | (m1.to_u32 << 8_u32) | (m2.to_u32 << 16_u32) | (m3.to_u32 << 24_u32)
  mut img_ptr = image
  mut img_len: UInt64 = 0_u64
  if magic == 0x466243B1_u32
    # NVIDIA __fatBinC_Wrapper_t: { u32 magic, u32 version, void* data, void* filename_or_fatbins }
    inner_u64 = Mem.volatile_read_u64(Ffi.ptr_add(image, 8))
    return None if inner_u64 == 0_u64
    img_ptr = trusted(reason: "dereference __fatBinC_Wrapper_t.data pointer") do ffi.u64_to_ptr(inner_u64) end
    m0 = Mem.volatile_read_u8(img_ptr)
    m1 = Mem.volatile_read_u8(Ffi.ptr_add(img_ptr, 1))
    m2 = Mem.volatile_read_u8(Ffi.ptr_add(img_ptr, 2))
    m3 = Mem.volatile_read_u8(Ffi.ptr_add(img_ptr, 3))
    magic = m0.to_u32 | (m1.to_u32 << 8_u32) | (m2.to_u32 << 16_u32) | (m3.to_u32 << 24_u32)
  end
  if magic == cso.CUDA_FATBIN_MAGIC
    hdr_sz = Mem.volatile_read_u16(Ffi.ptr_add(img_ptr, cso.CUDA_FATBIN_OFF_HDR_SIZE)).to_u64
    fat_sz = Mem.volatile_read_u64(Ffi.ptr_add(img_ptr, cso.CUDA_FATBIN_OFF_PAYLOAD_SIZE))
    match cc.cuda_fatbin_total_len_verified(magic, hdr_sz, fat_sz)
      when Some(t) then img_len = t
      when None    then return None
    end
  elsif magic == 0x464C457F_u32
    # ELF64 cubin: compute full image size from ELF64 header, section table, and section extents
    e_class = Mem.volatile_read_u8(Ffi.ptr_add(img_ptr, 4))
    return None if e_class != 2_u8
    e_phoff = Mem.volatile_read_u64(Ffi.ptr_add(img_ptr, 32))
    e_shoff = Mem.volatile_read_u64(Ffi.ptr_add(img_ptr, 40))
    e_phentsize = Mem.volatile_read_u16(Ffi.ptr_add(img_ptr, 54)).to_u64
    e_phnum = Mem.volatile_read_u16(Ffi.ptr_add(img_ptr, 56)).to_u64
    e_shentsize = Mem.volatile_read_u16(Ffi.ptr_add(img_ptr, 58)).to_u64
    e_shnum = Mem.volatile_read_u16(Ffi.ptr_add(img_ptr, 60)).to_u64
    mut max_end: UInt64 = 64_u64
    if e_phoff > 0_u64 && e_phentsize > 0_u64 && e_phnum > 0_u64 && e_phnum <= 256_u64
      ph_end = e_phoff + e_phentsize * e_phnum
      if ph_end > max_end then max_end = ph_end end
    end
    if e_shoff > 0_u64 && e_shentsize >= 64_u64 && e_shnum > 0_u64 && e_shnum <= 4096_u64
      sh_tbl_end = e_shoff + e_shentsize * e_shnum
      if sh_tbl_end > max_end then max_end = sh_tbl_end end
      if sh_tbl_end <= 67108864_u64
        for si in 0_u64...e_shnum
          sh_base = e_shoff + si * e_shentsize
          sh_type = Mem.volatile_read_u32(Ffi.ptr_add(img_ptr, (sh_base + 4_u64).to_i64))
          next if sh_type == 8_u32 # SHT_NOBITS occupies no file bytes
          sh_off = Mem.volatile_read_u64(Ffi.ptr_add(img_ptr, (sh_base + 24_u64).to_i64))
          sh_sz = Mem.volatile_read_u64(Ffi.ptr_add(img_ptr, (sh_base + 32_u64).to_i64))
          if sh_off <= 67108864_u64 && sh_sz <= 67108864_u64
            sec_end = sh_off + sh_sz
            if sec_end > max_end then max_end = sec_end end
          end
        end
      end
    end
    return None if max_end == 0_u64 || max_end > 67108864_u64
    img_len = max_end
  else
    # NUL-terminated PTX text (capped at 16 MiB)
    mut len: Int64 = 0
    while len < cso.CUDA_MAX_PTX_SCAN_BYTES
      b = Mem.volatile_read_u8(Ffi.ptr_add(img_ptr, len))
      len += 1
      break if b == 0_u8
    end
    img_len = len.to_u64
  end
  return None if img_len == 0_u64
  mut out = Array[UInt8].with_capacity(img_len.to_size)
  out.resize!(img_len.to_size)
  trusted(reason: "copy cuModuleLoadData image into RPC buffer") do
    ffi.memmove!(out.as_mut_ptr, img_ptr, img_len)
  end
  Some(out)
end

#[export("cuModuleLoadData")]
#[extern_c(no_unwind)]
pub def live_cu_module_load_data(p_mod: RawPtr, image: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_mod) || Ffi.null?(image)
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  img = match read_module_image_bytes(image)
    when Some(b) then b
    when None    then return CUDA_ERROR_INVALID_IMAGE
  end
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_module_load_data!(cid, img.as_bytes)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(mid) then Mem.volatile_write_u64(p_mod, mid); cc.CUDA_SUCCESS
    when Err(e)  then e
  end
end

#[export("cuModuleLoadDataEx")]
#[extern_c(no_unwind)]
pub def live_cu_module_load_data_ex(p_mod: RawPtr, image: RawPtr, _nopts: UInt32, _opts: RawPtr, _optvals: RawPtr) -> UInt32
  live_cu_module_load_data(p_mod, image)
end

#[export("cuModuleLoadFatBinary")]
#[extern_c(no_unwind)]
pub def live_cu_module_load_fat_binary(p_mod: RawPtr, image: RawPtr) -> UInt32
  live_cu_module_load_data(p_mod, image)
end

#[export("cuModuleUnload")]
#[extern_c(no_unwind)]
pub def live_cu_module_unload(hmod: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  mid = ptr_to_id(hmod)
  return cc.CUDA_ERROR_INVALID_HANDLE if mid == 0_u64
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_module_unload!(cid, mid)
  return_live_client!(mut cli)
  clear_cached_param_sizes!
  unlock_cuda!
  rc
end

def read_cstr_owned(p: RawPtr) -> String
  return "".to_string if Ffi.null?(p)
  mut s = String.with_capacity(64)
  for i in 0...4096
    b = Mem.volatile_read_u8(Ffi.ptr_add(p, i))
    break if b == 0_u8
    s.push_byte!(b)
  end
  s
end

#[export("cuModuleGetFunction")]
#[extern_c(no_unwind)]
pub def live_cu_module_get_function(p_func: RawPtr, hmod: RawPtr, p_name: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_func) || Ffi.null?(p_name)
  mid = ptr_to_id(hmod)
  return cc.CUDA_ERROR_INVALID_HANDLE if mid == 0_u64
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  name = read_cstr_owned(p_name)
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_module_get_function!(cid, mid, name)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(fid) then Mem.volatile_write_u64(p_func, fid); cc.CUDA_SUCCESS
    when Err(e)  then e
  end
end

# Zero-allocation fast-path SHM kernel launch packer (packs directly into 4 KiB BSS G_CUDA_LAUNCH_SCRATCH).
def try_fast_shm_launch_kernel!(
  cid: UInt64,
  fid: UInt64,
  gx: UInt32, gy: UInt32, gz: UInt32,
  bx: UInt32, by: UInt32, bz: UInt32,
  shared_mem: UInt32,
  stream_id: UInt64,
  kernel_params: RawPtr,
  cache_slot: Int64
) -> Option[UInt32]
  cnt: UInt32 = if Ffi.null?(kernel_params)
    0_u32
  elsif cache_slot >= 0
    trusted(reason: "read cached param count for zero-alloc launch") do
      Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PINFO_COUNTS), cache_slot * 4))
    end
  else
    return None
  end
  mut pos: Int64 = cso.CUDA_LAUNCH_HDR_SIZE
  base = trusted(reason: "pack OP_CUDA_LAUNCH_KERNEL header into static 4 KiB BSS scratch") do
    p = Mem.addr_of(G_CUDA_LAUNCH_SCRATCH)
    Mem.volatile_write_u64(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_CTX_ID), cid)
    Mem.volatile_write_u64(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_FUNC_ID), fid)
    Mem.volatile_write_u32(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_GX), gx)
    Mem.volatile_write_u32(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_GY), gy)
    Mem.volatile_write_u32(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_GZ), gz)
    Mem.volatile_write_u32(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_BX), bx)
    Mem.volatile_write_u32(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_BY), by)
    Mem.volatile_write_u32(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_BZ), bz)
    Mem.volatile_write_u32(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_SHARED_MEM), shared_mem)
    Mem.volatile_write_u64(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_STREAM_ID), stream_id)
    Mem.volatile_write_u32(Ffi.ptr_add(p, cso.CUDA_LAUNCH_OFF_PARAM_COUNT), cnt)
    p
  end
  if cnt > 0_u32
    base_idx = cache_slot * cso.CUDA_PINFO_MAX_PARAMS
    for pi in 0...cnt.to_i64
      arg_sz = trusted(reason: "read cached param size for zero-alloc launch") do
        Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_PINFO_SIZES), (base_idx + pi) * 4)).to_u64
      end
      return None if pos.to_u64 + 8_u64 + arg_sz > cso.CUDA_LAUNCH_SCRATCH_BYTES
      arg_ptr_u64 = Mem.volatile_read_u64(Ffi.ptr_add(kernel_params, pi * 8))
      return Some(cc.CUDA_ERROR_INVALID_VALUE) if arg_ptr_u64 == 0_u64
      Mem.volatile_write_u32(Ffi.ptr_add(base, pos), arg_sz.to_u32)
      pos += 4
      if arg_sz > 0_u64
        trusted(reason: "copy kernelParams[i] directly into BSS launch scratch") do
          ffi.memmove!(Ffi.ptr_add(base, pos), ffi.u64_to_ptr(arg_ptr_u64), arg_sz)
        end
        pos += arg_sz.to_i64
      end
    end
  end
  Mem.volatile_write_u32(Ffi.ptr_add(base, pos), 0_u32) # extra_buffer len = 0
  pos += 4
  seq = trusted(reason: "allocate next CUDA seq for zero-alloc SHM launch") do
    s = Mem.volatile_read_u64(Mem.addr_of(G_CUDA_NEXT_SEQ))
    Mem.volatile_write_u64(Mem.addr_of(G_CUDA_NEXT_SEQ), s + 1_u64)
    s
  end
  scratch_addr = trusted(reason: "address of BSS launch scratch") do ffi.ptr_to_u64(base) end
  Some(transport.raw_shm_send_cuda_raw_ptr!(load_cuda_raw_shm, op.OP_CUDA_LAUNCH_KERNEL, seq, scratch_addr, pos.to_u64))
end

def parse_launch_extra_buffer(extra: RawPtr) -> Option[Array[UInt8]]
  return None if Ffi.null?(extra)
  mut buf_u64: UInt64 = 0_u64
  mut size_u64: UInt64 = 0_u64
  mut idx: Int64 = 0
  while idx < 32
    tag = Mem.volatile_read_u64(Ffi.ptr_add(extra, idx * 8))
    break if tag == 0_u64 # CU_LAUNCH_PARAM_END
    val = Mem.volatile_read_u64(Ffi.ptr_add(extra, (idx + 1) * 8))
    if tag == 1_u64 # CU_LAUNCH_PARAM_BUFFER_POINTER
      buf_u64 = val
    elsif tag == 2_u64 # CU_LAUNCH_PARAM_BUFFER_SIZE
      if val != 0_u64
        size_u64 = Mem.volatile_read_u64(trusted(reason: "read CU_LAUNCH_PARAM_BUFFER_SIZE size_t*") do ffi.u64_to_ptr(val) end)
      end
    end
    idx += 2
  end
  return None if buf_u64 == 0_u64 || size_u64 == 0_u64 || size_u64 > 65536_u64
  mut out = Array[UInt8].with_capacity(size_u64.to_size)
  out.resize!(size_u64.to_size)
  trusted(reason: "copy CU_LAUNCH_PARAM_BUFFER_POINTER extra buffer for cuLaunchKernel") do
    ffi.memmove!(out.as_mut_ptr, ffi.u64_to_ptr(buf_u64), size_u64)
  end
  Some(out)
end

#[export("cuLaunchKernel")]
#[extern_c(no_unwind)]
pub def live_cu_launch_kernel(
  f: RawPtr,
  gx: UInt32, gy: UInt32, gz: UInt32,
  bx: UInt32, by: UInt32, bz: UInt32,
  shared_mem: UInt32,
  hstream: RawPtr,
  kernel_params: RawPtr,
  extra: RawPtr
) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  fid = ptr_to_id(f)
  return cc.CUDA_ERROR_INVALID_HANDLE if fid == 0_u64
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  return cc.CUDA_ERROR_INVALID_VALUE if gx > 2147483647_u32 || gy > 65535_u32 || gz > 65535_u32 || bz > 64_u32
  return cc.CUDA_ERROR_INVALID_VALUE if !cc.cuda_grid_launch_dims_valid?(
    gx.to_u64, gy.to_u64, gz.to_u64, bx.to_u64, by.to_u64, bz.to_u64, shared_mem.to_u64
  )
  extra_opt = if Ffi.null?(kernel_params) && !Ffi.null?(extra) then parse_launch_extra_buffer(extra) else None end
  has_extra = extra_opt.some?
  lock_cuda!
  kind = trusted(reason: "check SHM transport for zero-alloc launch fast path") do
    Mem.volatile_read_u32(Mem.addr_of(G_CUDA_TRANSPORT_KIND))
  end
  stream_id = ptr_to_id(hstream)
  if kind == transport.TRANSPORT_SHM && !has_extra
    cslot = if Ffi.null?(kernel_params) then -1 else find_cached_param_slot(fid) end
    if Ffi.null?(kernel_params) || cslot >= 0
      if fast_rc = try_fast_shm_launch_kernel!(cid, fid, gx, gy, gz, bx, by, bz, shared_mem, stream_id, kernel_params, cslot)
        unlock_cuda!
        return fast_rc
      end
    end
  end
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  pkt = if eb = extra_opt
    rpc.encode_launch_kernel_req(cid, fid, gx, gy, gz, bx, by, bz, shared_mem, stream_id, Array[Array[UInt8]].new, eb.as_bytes)
  else
    mut p_sizes = Array[UInt32].new
    if !Ffi.null?(kernel_params)
      match lookup_cached_param_sizes(fid)
        when Some(cached) then
          p_sizes = cached
        when None then
          pinfo = match cli.live_func_get_param_info!(cid, fid)
            when Ok(pi) then pi
            when Err(e) then return_live_client!(mut cli); unlock_cuda!; return e
          end
          store_cached_param_sizes!(fid, pinfo.sizes)
          p_sizes = pinfo.sizes
      end
    end
    match rpc.encode_launch_kernel_raw_ptrs(
      cid, fid, gx, gy, gz, bx, by, bz, shared_mem, stream_id, p_sizes.size.to_u32, p_sizes, kernel_params
    )
      when Ok(w)  then w
      when Err(e) then return_live_client!(mut cli); unlock_cuda!; return e
    end
  end
  rc = cli.call_cuda_async!(pkt)
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuStreamCreate")]
#[extern_c(no_unwind)]
pub def live_cu_stream_create(p_stream: RawPtr, flags: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_stream)
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_stream_create!(cid, flags)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(sid) then Mem.volatile_write_u64(p_stream, sid); cc.CUDA_SUCCESS
    when Err(e)  then e
  end
end

#[export("cuStreamDestroy_v2")]
#[extern_c(no_unwind)]
pub def live_cu_stream_destroy_v2(hstream: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_stream_destroy!(cid, ptr_to_id(hstream))
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuStreamDestroy")]
#[extern_c(no_unwind)]
pub def live_cu_stream_destroy(hstream: RawPtr) -> UInt32
  live_cu_stream_destroy_v2(hstream)
end

#[export("cuStreamSynchronize")]
#[extern_c(no_unwind)]
pub def live_cu_stream_synchronize(hstream: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_stream_synchronize!(cid, ptr_to_id(hstream))
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuStreamWaitEvent")]
#[extern_c(no_unwind)]
pub def live_cu_stream_wait_event(hstream: RawPtr, hevent: RawPtr, flags: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_stream_wait_event!(cid, ptr_to_id(hstream), ptr_to_id(hevent), flags)
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuStreamQuery")]
#[extern_c(no_unwind)]
pub def live_cu_stream_query(hstream: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_stream_query!(cid, ptr_to_id(hstream))
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuEventCreate")]
#[extern_c(no_unwind)]
pub def live_cu_event_create(p_event: RawPtr, flags: UInt32) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_event)
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_event_create!(cid, flags)
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(eid) then Mem.volatile_write_u64(p_event, eid); cc.CUDA_SUCCESS
    when Err(e)  then e
  end
end

#[export("cuEventDestroy_v2")]
#[extern_c(no_unwind)]
pub def live_cu_event_destroy_v2(hevent: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_event_destroy!(cid, ptr_to_id(hevent))
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuEventDestroy")]
#[extern_c(no_unwind)]
pub def live_cu_event_destroy(hevent: RawPtr) -> UInt32
  live_cu_event_destroy_v2(hevent)
end

#[export("cuEventRecord")]
#[extern_c(no_unwind)]
pub def live_cu_event_record(hevent: RawPtr, hstream: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_event_record!(cid, ptr_to_id(hevent), ptr_to_id(hstream))
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuEventSynchronize")]
#[extern_c(no_unwind)]
pub def live_cu_event_synchronize(hevent: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_event_synchronize!(cid, ptr_to_id(hevent))
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuEventQuery")]
#[extern_c(no_unwind)]
pub def live_cu_event_query(hevent: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  rc = cli.live_event_query!(cid, ptr_to_id(hevent))
  return_live_client!(mut cli)
  unlock_cuda!
  rc
end

#[export("cuEventElapsedTime")]
#[extern_c(no_unwind)]
pub def live_cu_event_elapsed_time(p_ms: RawPtr, hstart: RawPtr, hend: RawPtr) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if !is_cuda_init?
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_ms)
  cid = current_ctx_id
  return CUDA_ERROR_INVALID_CONTEXT if cid == 0_u64
  lock_cuda!
  mut cli = match borrow_live_client
    when Some(c) then c
    when None    then unlock_cuda!; return cc.CUDA_ERROR_NO_DEVICE
  end
  res = cli.live_event_elapsed_time!(cid, ptr_to_id(hstart), ptr_to_id(hend))
  return_live_client!(mut cli)
  unlock_cuda!
  match res
    when Ok(bits) then Mem.volatile_write_u32(p_ms, bits); cc.CUDA_SUCCESS
    when Err(e)   then e
  end
end

def lookup_live_cuda_proc(p_sym: RawPtr, cuda_ver: Int32) -> RawPtr
  v2 = cc.cuda_use_v2_symbol?(cuda_ver)
  if cstr_eq?(p_sym, "cuInit") then return Ffi.ptr_add(live_cu_init, 0)
  elsif cstr_eq?(p_sym, "cuDriverGetVersion") then return Ffi.ptr_add(live_cu_driver_get_version, 0)
  elsif cstr_eq?(p_sym, "cuGetErrorName") then return Ffi.ptr_add(live_cu_get_error_name, 0)
  elsif cstr_eq?(p_sym, "cuGetErrorString") then return Ffi.ptr_add(live_cu_get_error_string, 0)
  elsif cstr_eq?(p_sym, "cuDeviceGetCount") then return Ffi.ptr_add(live_cu_device_get_count, 0)
  elsif cstr_eq?(p_sym, "cuDeviceGet") then return Ffi.ptr_add(live_cu_device_get, 0)
  elsif cstr_eq?(p_sym, "cuDeviceGetName") then return Ffi.ptr_add(live_cu_device_get_name, 0)
  elsif cstr_eq?(p_sym, "cuDeviceGetUuid") || cstr_eq?(p_sym, "cuDeviceGetUuid_v2") then return Ffi.ptr_add(live_cu_device_get_uuid_v2, 0)
  elsif cstr_eq?(p_sym, "cuDeviceGetPCIBusId") then return Ffi.ptr_add(live_cu_device_get_pci_bus_id, 0)
  elsif cstr_eq?(p_sym, "cuDeviceComputeCapability") then return Ffi.ptr_add(live_cu_device_compute_capability, 0)
  elsif cstr_eq?(p_sym, "cuDeviceTotalMem") || cstr_eq?(p_sym, "cuDeviceTotalMem_v2") then return Ffi.ptr_add(if v2 then live_cu_device_total_mem_v2 else live_cu_device_total_mem end, 0)
  elsif cstr_eq?(p_sym, "cuDeviceGetAttribute") then return Ffi.ptr_add(live_cu_device_get_attribute, 0)
  elsif cstr_eq?(p_sym, "cuCtxCreate") || cstr_eq?(p_sym, "cuCtxCreate_v2") then return Ffi.ptr_add(live_cu_ctx_create_v2, 0)
  elsif cstr_eq?(p_sym, "cuCtxDestroy") || cstr_eq?(p_sym, "cuCtxDestroy_v2") then return Ffi.ptr_add(live_cu_ctx_destroy_v2, 0)
  elsif cstr_eq?(p_sym, "cuCtxSetCurrent") then return Ffi.ptr_add(live_cu_ctx_set_current, 0)
  elsif cstr_eq?(p_sym, "cuCtxGetCurrent") then return Ffi.ptr_add(live_cu_ctx_get_current, 0)
  elsif cstr_eq?(p_sym, "cuCtxPushCurrent") || cstr_eq?(p_sym, "cuCtxPushCurrent_v2") then return Ffi.ptr_add(live_cu_ctx_push_current_v2, 0)
  elsif cstr_eq?(p_sym, "cuCtxPopCurrent") || cstr_eq?(p_sym, "cuCtxPopCurrent_v2") then return Ffi.ptr_add(live_cu_ctx_pop_current_v2, 0)
  elsif cstr_eq?(p_sym, "cuCtxGetDevice") then return Ffi.ptr_add(live_cu_ctx_get_device, 0)
  elsif cstr_eq?(p_sym, "cuCtxGetApiVersion") then return Ffi.ptr_add(live_cu_ctx_get_api_version, 0)
  elsif cstr_eq?(p_sym, "cuCtxGetLimit") then return Ffi.ptr_add(live_cu_ctx_get_limit, 0)
  elsif cstr_eq?(p_sym, "cuCtxSetLimit") then return Ffi.ptr_add(live_cu_ctx_set_limit, 0)
  elsif cstr_eq?(p_sym, "cuCtxGetStreamPriorityRange") then return Ffi.ptr_add(live_cu_ctx_get_stream_priority_range, 0)
  elsif cstr_eq?(p_sym, "cuCtxSynchronize") then
    f_sync: Fn() -> UInt32 = live_cu_ctx_synchronize
    return Ffi.ptr_add(f_sync, 0)
  elsif cstr_eq?(p_sym, "cuDevicePrimaryCtxRetain") then return Ffi.ptr_add(live_cu_device_primary_ctx_retain, 0)
  elsif cstr_eq?(p_sym, "cuDevicePrimaryCtxRelease") || cstr_eq?(p_sym, "cuDevicePrimaryCtxRelease_v2") then return Ffi.ptr_add(live_cu_device_primary_ctx_release_v2, 0)
  elsif cstr_eq?(p_sym, "cuDevicePrimaryCtxGetState") then return Ffi.ptr_add(live_cu_device_primary_ctx_get_state, 0)
  elsif cstr_eq?(p_sym, "cuDevicePrimaryCtxSetFlags") || cstr_eq?(p_sym, "cuDevicePrimaryCtxSetFlags_v2") then return Ffi.ptr_add(live_cu_device_primary_ctx_set_flags_v2, 0)
  elsif cstr_eq?(p_sym, "cuDevicePrimaryCtxReset") || cstr_eq?(p_sym, "cuDevicePrimaryCtxReset_v2") then return Ffi.ptr_add(live_cu_device_primary_ctx_reset_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemAlloc") || cstr_eq?(p_sym, "cuMemAlloc_v2") then return Ffi.ptr_add(live_cu_mem_alloc_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemFree") || cstr_eq?(p_sym, "cuMemFree_v2") then return Ffi.ptr_add(live_cu_mem_free_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemAllocHost") || cstr_eq?(p_sym, "cuMemAllocHost_v2") then return Ffi.ptr_add(live_cu_mem_alloc_host_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemHostAlloc") then return Ffi.ptr_add(live_cu_mem_host_alloc, 0)
  elsif cstr_eq?(p_sym, "cuMemFreeHost") then return Ffi.ptr_add(live_cu_mem_free_host, 0)
  elsif cstr_eq?(p_sym, "cuMemcpyHtoD") || cstr_eq?(p_sym, "cuMemcpyHtoD_v2") then return Ffi.ptr_add(live_cu_memcpy_htod_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemcpyHtoDAsync") || cstr_eq?(p_sym, "cuMemcpyHtoDAsync_v2") then return Ffi.ptr_add(live_cu_memcpy_htod_async_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemcpyDtoH") || cstr_eq?(p_sym, "cuMemcpyDtoH_v2") then return Ffi.ptr_add(live_cu_memcpy_dtoh_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemcpyDtoHAsync") || cstr_eq?(p_sym, "cuMemcpyDtoHAsync_v2") then return Ffi.ptr_add(live_cu_memcpy_dtoh_async_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemcpyDtoD") || cstr_eq?(p_sym, "cuMemcpyDtoD_v2") then return Ffi.ptr_add(live_cu_memcpy_dtod_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemcpyDtoDAsync") || cstr_eq?(p_sym, "cuMemcpyDtoDAsync_v2") then return Ffi.ptr_add(live_cu_memcpy_dtod_async_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemsetD8") || cstr_eq?(p_sym, "cuMemsetD8_v2") then return Ffi.ptr_add(live_cu_memset_d8_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemsetD32") || cstr_eq?(p_sym, "cuMemsetD32_v2") then return Ffi.ptr_add(live_cu_memset_d32_v2, 0)
  elsif cstr_eq?(p_sym, "cuMemGetInfo") || cstr_eq?(p_sym, "cuMemGetInfo_v2") then return Ffi.ptr_add(live_cu_mem_get_info_v2, 0)
  elsif cstr_eq?(p_sym, "cuModuleLoadData") then return Ffi.ptr_add(live_cu_module_load_data, 0)
  elsif cstr_eq?(p_sym, "cuModuleLoadDataEx") then return Ffi.ptr_add(live_cu_module_load_data_ex, 0)
  elsif cstr_eq?(p_sym, "cuModuleLoadFatBinary") then return Ffi.ptr_add(live_cu_module_load_fat_binary, 0)
  elsif cstr_eq?(p_sym, "cuModuleUnload") then return Ffi.ptr_add(live_cu_module_unload, 0)
  elsif cstr_eq?(p_sym, "cuModuleGetFunction") then return Ffi.ptr_add(live_cu_module_get_function, 0)
  elsif cstr_eq?(p_sym, "cuLaunchKernel") then return Ffi.ptr_add(live_cu_launch_kernel, 0)
  elsif cstr_eq?(p_sym, "cuStreamCreate") then return Ffi.ptr_add(live_cu_stream_create, 0)
  elsif cstr_eq?(p_sym, "cuStreamDestroy") || cstr_eq?(p_sym, "cuStreamDestroy_v2") then return Ffi.ptr_add(live_cu_stream_destroy_v2, 0)
  elsif cstr_eq?(p_sym, "cuStreamSynchronize") then return Ffi.ptr_add(live_cu_stream_synchronize, 0)
  elsif cstr_eq?(p_sym, "cuStreamWaitEvent") then return Ffi.ptr_add(live_cu_stream_wait_event, 0)
  elsif cstr_eq?(p_sym, "cuStreamQuery") then return Ffi.ptr_add(live_cu_stream_query, 0)
  elsif cstr_eq?(p_sym, "cuEventCreate") then return Ffi.ptr_add(live_cu_event_create, 0)
  elsif cstr_eq?(p_sym, "cuEventDestroy") || cstr_eq?(p_sym, "cuEventDestroy_v2") then return Ffi.ptr_add(live_cu_event_destroy_v2, 0)
  elsif cstr_eq?(p_sym, "cuEventRecord") then return Ffi.ptr_add(live_cu_event_record, 0)
  elsif cstr_eq?(p_sym, "cuEventSynchronize") then return Ffi.ptr_add(live_cu_event_synchronize, 0)
  elsif cstr_eq?(p_sym, "cuEventQuery") then return Ffi.ptr_add(live_cu_event_query, 0)
  elsif cstr_eq?(p_sym, "cuEventElapsedTime") then return Ffi.ptr_add(live_cu_event_elapsed_time, 0)
  elsif cstr_eq?(p_sym, "cuGetProcAddress") then return Ffi.ptr_add(live_cu_get_proc_address, 0)
  elsif cstr_eq?(p_sym, "cuGetProcAddress_v2") then return Ffi.ptr_add(live_cu_get_proc_address_v2, 0)
  end
  Ffi.null
end

#[export("cuGetProcAddress")]
#[extern_c(no_unwind)]
pub def live_cu_get_proc_address(p_sym: RawPtr, pp_fn: RawPtr, cuda_ver: Int32, _flags: UInt64) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if Ffi.null?(p_sym) || Ffi.null?(pp_fn)
  fp = lookup_live_cuda_proc(p_sym, cuda_ver)
  if Ffi.null?(fp)
    write_ptr_out(pp_fn, Ffi.null)
    return cc.CUDA_ERROR_NOT_FOUND
  end
  write_ptr_out(pp_fn, fp)
  cc.CUDA_SUCCESS
end

#[export("cuGetProcAddress_v2")]
#[extern_c(no_unwind)]
pub def live_cu_get_proc_address_v2(p_sym: RawPtr, pp_fn: RawPtr, cuda_ver: Int32, flags: UInt64, p_status: RawPtr) -> UInt32
  rc = live_cu_get_proc_address(p_sym, pp_fn, cuda_ver, flags)
  if rc == cc.CUDA_SUCCESS
    if !Ffi.null?(p_status) then Mem.volatile_write_u32(p_status, 0_u32) end
    return cc.CUDA_SUCCESS
  end
  if rc == cc.CUDA_ERROR_NOT_FOUND
    if !Ffi.null?(p_status) then Mem.volatile_write_u32(p_status, 1_u32) end # CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND
    return cc.CUDA_SUCCESS
  end
  if !Ffi.null?(p_status) then Mem.volatile_write_u32(p_status, 1_u32) end
  rc
end

# Clean teardown helper for unit tests and graceful process shutdown.
pub def live_cuda_shutdown!
  lock_cuda!
  trusted(reason: "close cached CUDA SHM/TCP transport and reset global live state") do
    kind = Mem.volatile_read_u32(Mem.addr_of(G_CUDA_TRANSPORT_KIND))
    if kind == transport.TRANSPORT_SHM
      transport.raw_shm_close!(load_cuda_raw_shm)
      Mem.volatile_write_u32(Mem.addr_of(G_CUDA_SHM_BROKER_FD), (-1_i32).to_u32)
      Mem.volatile_write_u32(Mem.addr_of(G_CUDA_SHM_BAR2_FD), (-1_i32).to_u32)
      Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_BASE), 0_u64)
      Mem.volatile_write_u64(Mem.addr_of(G_CUDA_SHM_LEN), 0_u64)
    end
    fd = Mem.volatile_read_u32(Mem.addr_of(G_CUDA_TCP_FD)).to_i32
    if fd >= 0_i32
      mut cli = transport.CudaTransportClient.from_raw_tcp_fd(fd, 2_u64, 0_u64)
      cli.close!
      Mem.volatile_write_u32(Mem.addr_of(G_CUDA_TCP_FD), (-1_i32).to_u32)
    end
    Mem.volatile_write_u32(Mem.addr_of(G_CUDA_TRANSPORT_KIND), transport.TRANSPORT_DISCONNECTED)
    Mem.volatile_write_u32(Mem.addr_of(G_CUDA_INITIALIZED), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_CUDA_DEV_COUNT), 0_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_CTX_DEPTH), 0_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_CTX_UNBOUND), 0_u32)
    for i in 0...16
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_CTXS), i * 8), 0_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_PRIMARY_REFS), i * 4), 0_u32)
    end
  end
  clear_cached_param_sizes!
  unlock_cuda!
end
