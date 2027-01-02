# Helios CUDA ICD — Live Transport Client (SHM Broker + BulkArena Zero-Copy + TCP HMAC-SHA256)
# Owns:    SHM broker handshake, zero-alloc async launch push, single-copy BulkArena HtoD/DtoH, TCP fallback
# Flow:    cdylib_cuda -> rpc_transport -> helios-shm (Ring + BulkArena) / TCP -> helios-host
# Failure: maps transport/protocol faults to canonical CUresult codes with `helios_proto.debug_trace` diagnostics
# Debug:   HELIOS_DEBUG=rpc,shm,gpu (0 ns hot-path cost when disabled)

module HeliosCudaIcdTransport

import std.net as net
import std.os as os
import std.os.ffi as ffi
import std.os.time as ostime
import std.sync.thread as sthread
import std.core.endian as endian
import helios_shm.constants as shm_c
import helios_shm.layout as shm_layout
import helios_shm.geometry as shm_geom
import helios_shm.doorbell as shm_db
import helios_shm.ring as shm_ring
import helios_shm.arena as shm_arena
import helios_shm.region as shm_reg
import helios_proto.opcodes as op
import helios_proto.codec as pcodec
import helios_proto.auth as pauth
import helios_proto.stream as pstream
import helios_proto.debug_trace as dt
import helios_guest_agent.protocol as ga_proto
import helios_guest_agent.unix_server as ga_unix
import cuda_core as cc
import cuda_struct_offsets as cso
import rpc_codec as rpc

const CU_SHM_PROT_RW: Int32 = 3_i32
const CU_SHM_MAP_SHARED: Int32 = 1_i32
const SHM_PKT_HDR_SIZE: UInt64 = 32_u64
const DTOH_REQ_OFF_DPTR: Int64 = 8
const DTOH_REQ_OFF_STREAM_OR_LEN: Int64 = 16
const DTOH_REQ_OFF_ASYNC_LEN: Int64 = 24

def broker_status_name(status: UInt32) -> StrView
  if status == ga_proto.BROKER_STATUS_GRANTED then "GRANTED"
  elsif status == ga_proto.BROKER_STATUS_OVERFLOW_VSOCK then "OVERFLOW_VSOCK"
  else "DENIED"
  end
end

extern_spec("libc")
  def cu_tr_mmap(addr: RawPtr, len: Size, prot: Int32, flags: Int32, fd: Int32, offset: Int64) -> RawPtr as "mmap"
  def cu_tr_munmap(addr: RawPtr, len: Size) -> Int32 as "munmap"
  def cu_tr_dup(fd: Int32) -> Int32 as "dup"
  def cu_tr_close(fd: Int32) -> Int32 as "close"
end

pub const TRANSPORT_DISCONNECTED: UInt32 = 0_u32
pub const TRANSPORT_TCP: UInt32 = 1_u32
pub const TRANSPORT_SHM: UInt32 = 2_u32

pub const DEFAULT_TCP_HOST: StrView = "127.0.0.1"
pub const DEFAULT_TCP_PORT: Int64 = 9456
pub const DEFAULT_BROKER_SOCKET: StrView = "/run/helios/guest-broker.sock"
pub const DEFAULT_TCP_TIMEOUT_MS: Int64 = 15000
pub const DEFAULT_TCP_MAX_CHUNK_BYTES: UInt64 = 4194304_u64  # 4 MiB per TCP chunk
pub const DEFAULT_SHM_MAX_CHUNK_BYTES: UInt64 = 245760_u64   # 240 KiB inline ring chunk

pub struct HostPortParsed
  host: String
  port: Int64
end

pub struct CudaMemInfo
  free_bytes: UInt64
  total_bytes: UInt64
end

pub struct CudaPriorityRange
  least_priority: Int32
  greatest_priority: Int32
end

pub struct CudaParamInfo
  offsets: Array[UInt32]
  sizes: Array[UInt32]
end

pub def parse_host_port(addr: StrView) -> Result[HostPortParsed, String]
  return Err("empty host:port address") if addr.empty?
  colon: Int64 = -1
  i = addr.size - 1
  while i >= 0
    if addr.byte_at(i) == 58_u8 # ':'
      colon = i
      break
    end
    i -= 1
  end
  return Err("missing ':' port separator in #{addr}") if colon <= 0 || colon + 1 >= addr.size
  host = addr.slice(0, colon)
  port_s = addr.slice(colon + 1, addr.size)
  mut port: Int64 = 0
  k = 0
  while k < port_s.size
    b = port_s.byte_at(k)
    return Err("invalid port digit in #{addr}") if b < 48_u8 || b > 57_u8
    port = port * 10 + (b - 48_u8).to_i64
    return Err("port out of range in #{addr}") if port > 65535
    k += 1
  end
  return Err("port must be >= 1 in #{addr}") if port <= 0
  Ok(HostPortParsed.new(host: host.to_string, port: port))
end

# Encodes an authenticated `OP_CTRL_AUTH_HELLO` stream frame (HMAC-SHA256 + CRC32C)
# wire-compatible with `helios-host`'s `StreamRunner` handshake.
pub def encode_auth_hello_frame(
  secret: StrView,
  vm_id: StrView,
  jti: StrView,
  expires_unix_s: UInt64,
  seq_id: UInt64
) -> Result[Array[UInt8], String]
  sig_hex = pauth.sign_auth_ticket(secret.as_bytes, vm_id, jti, expires_unix_s)
  hello = pauth.AuthHelloReq.new(
    client_kind: pauth.ClientKind::GpuGuest,
    protocol_version: op.HELIOS_PROTO_VERSION,
    vm_id: vm_id.to_string,
    jti: jti.to_string,
    expires_unix_s: expires_unix_s,
    ticket_hmac_hex: sig_hex,
    requested_features: op.FEAT_CUDA_PROXY
  )
  mut bw = pcodec.BinWriter.with_capacity(256_u64)
  match hello.encode(mut bw)
    when Ok(_)  then
    when Err(_) then return Err("failed to encode AuthHelloReq")
  end
  match pstream.encode_stream_packet(
    op.OP_CTRL_AUTH_HELLO,
    op.FLAG_SYNC_REPLY,
    seq_id,
    0_u64,
    bw.as_bytes,
    true
  )
    when Ok(f)  then Ok(f)
    when Err(_) then Err("failed to frame OP_CTRL_AUTH_HELLO")
  end
end

def read_stream_frame!(stream: net.TcpStream, max_packet_len: UInt32) -> Result[Array[UInt8], String]
  hdr_raw = match stream.read_exact!(32)
    when Ok(h)  then h
    when Err(e) then return Err("tcp read header failed: #{e.message}")
  end
  total_len = endian.read_le_u32(hdr_raw.as_bytes, 0_u64).to_u64
  payload_len = endian.read_le_u32(hdr_raw.as_bytes, 24_u64).to_u64
  if total_len < 32_u64 || total_len != 32_u64 + payload_len || total_len > max_packet_len.to_u64
    return Err("invalid stream frame length total=#{total_len} payload=#{payload_len}")
  end
  mut full = Array[UInt8].with_capacity(total_len.to_size)
  full.extend_bytes!(hdr_raw.as_bytes)
  if payload_len > 0_u64
    body = match stream.read_exact!(payload_len.to_i64)
      when Ok(b)  then b
      when Err(e) then return Err("tcp read payload failed: #{e.message}")
    end
    full.extend_bytes!(body.as_bytes)
  end
  Ok(full)
end

pub struct CudaShmRawTransport
  broker_fd: Int32
  shm_fd: Int32
  shm_base: UInt64
  shm_len: UInt64
  queue_id: UInt32
  max_inline: UInt32
  qt_off: UInt64
  cmd_off: UInt64
  cmd_cap: UInt64
  comp_off: UInt64
  comp_cap: UInt64
  ba_off: UInt64
  ba_sz: UInt64
  g2h_off: UInt64
  g2h_cap: UInt64
  h2g_off: UInt64
  h2g_cap: UInt64
  active_features: UInt64
end

pub def resolve_cuda_broker_socket_from_env -> Option[String]
  mode = match os.env("HELIOS_TRANSPORT")
    when Some(m) then m
    when None    then "auto".to_string
  end
  return None if mode == "tcp"
  explicit_sock = match os.env("HELIOS_BROKER_SOCKET")
    when Some(s) then if !s.empty? then Some(s) else None end
    when None    then
      match os.env("HELIOS_BROKER_SOCK")
        when Some(s2) then if !s2.empty? then Some(s2) else None end
        when None     then None
      end
  end
  if mode == "shm"
    return match explicit_sock
      when Some(s) then Some(s)
      when None    then Some(DEFAULT_BROKER_SOCKET.to_string)
    end
  end
  if s = explicit_sock
    return Some(s)
  end
  has_host_addr = match os.env("HELIOS_HOST_ADDR")
    when Some(a) then !a.empty?
    when None    then false
  end
  if has_host_addr
    None
  else
    Some(DEFAULT_BROKER_SOCKET.to_string)
  end
end

def close_mapped_cuda_shm!(base_ptr: RawPtr, shm_len: UInt64, bar2_fd: Int32)
  trusted(reason: "munmap & close CUDA SHM BAR2 mapping on connect error") do
    _ = libc.cu_tr_munmap(base_ptr, shm_len.to_size)
    _ = libc.cu_tr_close(bar2_fd)
  end
end

def parse_mapped_cuda_shm(
  base_ptr: RawPtr, base_u64: UInt64, shm_len: UInt64, qid: UInt32, bar2_fd: Int32, dup_broker_fd: Int32
) -> Result[CudaShmRawTransport, String]
  sb = shm_layout.SuperblockView.from_addr(base_u64)
  qt_off = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, shm_c.SB_OFF_QUEUE_TABLE_OFFSET.to_i64))
  max_inline = Mem.volatile_read_u32(Ffi.ptr_add(base_ptr, shm_c.SB_OFF_MAX_INLINE_PACKET_BYTES.to_i64))
  ba_off = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, shm_c.SB_OFF_BULK_ARENA_OFFSET.to_i64))
  ba_sz = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, shm_c.SB_OFF_BULK_ARENA_SIZE.to_i64))
  ctrl_off = qt_off + qid.to_u64 * shm_c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  cmd_off = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, (ctrl_off + shm_c.QPC_OFF_CMD_RING_OFFSET).to_i64))
  cmd_cap = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, (ctrl_off + shm_c.QPC_OFF_CMD_RING_CAPACITY).to_i64))
  comp_off = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, (ctrl_off + shm_c.QPC_OFF_COMP_RING_OFFSET).to_i64))
  comp_cap = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, (ctrl_off + shm_c.QPC_OFF_COMP_RING_CAPACITY).to_i64))
  mut g2h_off: UInt64 = 0_u64
  mut g2h_cap: UInt64 = 0_u64
  mut h2g_off: UInt64 = 0_u64
  mut h2g_cap: UInt64 = 0_u64
  if ba_sz >= shm_c.BULK_ARENA_HEADER_SIZE && ba_off <= shm_len - ba_sz
    bq_off = ba_off + shm_c.BAH_OFF_QUEUES + qid.to_u64 * shm_c.BQC_STRIDE
    g2h_off = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, (bq_off + shm_c.BQC_OFF_G2H + shm_c.BSAC_OFF_OFFSET).to_i64))
    g2h_cap = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, (bq_off + shm_c.BQC_OFF_G2H + shm_c.BSAC_OFF_CAPACITY).to_i64))
    h2g_off = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, (bq_off + shm_c.BQC_OFF_H2G + shm_c.BSAC_OFF_OFFSET).to_i64))
    h2g_cap = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, (bq_off + shm_c.BQC_OFF_H2G + shm_c.BSAC_OFF_CAPACITY).to_i64))
  end
  Ok(CudaShmRawTransport.new(
    broker_fd: dup_broker_fd, shm_fd: bar2_fd, shm_base: base_u64, shm_len: shm_len,
    queue_id: qid, max_inline: max_inline, qt_off: qt_off, cmd_off: cmd_off, cmd_cap: cmd_cap,
    comp_off: comp_off, comp_cap: comp_cap, ba_off: ba_off, ba_sz: ba_sz,
    g2h_off: g2h_off, g2h_cap: g2h_cap, h2g_off: h2g_off, h2g_cap: h2g_cap,
    active_features: sb.load_active_features
  ))
end

pub def connect_raw_shm(socket_path: StrView) -> Result[CudaShmRawTransport, String]
  stream = match net.UnixStream.connect(socket_path)
    when Ok(s)  then s
    when Err(e) then return Err("unix connect #{socket_path} failed: #{e.message}")
  end
  recv = match ga_unix.recv_lease_reply(stream.fd)
    when Ok(r)  then r
    when Err(e) then stream.close!; return Err("recv_lease_reply failed: #{e}")
  end
  reply = recv.reply
  if !reply.valid_magic? || reply.status != ga_proto.BROKER_STATUS_GRANTED
    if fd = recv.fd then ga_unix.close_raw_fd(fd) end
    stream.close!
    return Err("broker lease denied: #{broker_status_name(reply.status)} (#{reply.status})")
  end
  bar2_fd = match recv.fd
    when Some(f) then f
    when None    then stream.close!; return Err("broker GRANTED without SCM_RIGHTS fd")
  end
  shm_len = reply.shm_len
  if shm_len < shm_c.PAGE_SIZE * 4_u64 || (shm_len % shm_c.PAGE_SIZE) != 0_u64
    ga_unix.close_raw_fd(bar2_fd); stream.close!
    return Err("invalid SHM length #{shm_len}")
  end
  base_ptr = trusted(reason: "mmap SCM_RIGHTS SHM BAR2 fd for persistent CUDA cdylib") do
    libc.cu_tr_mmap(Ffi.null, shm_len.to_size, CU_SHM_PROT_RW, CU_SHM_MAP_SHARED, bar2_fd, 0)
  end
  base_u64 = ffi.ptr_to_u64(base_ptr)
  if base_u64 == 0_u64 || base_u64 == 0xFFFFFFFFFFFFFFFF_u64
    ga_unix.close_raw_fd(bar2_fd); stream.close!
    return Err("mmap SHM BAR2 fd failed")
  end
  if Mem.volatile_read_u32(base_ptr) != shm_c.HELIOS_SHM_MAGIC_U32
    close_mapped_cuda_shm!(base_ptr, shm_len, bar2_fd); stream.close!
    return Err("bad SHM superblock magic")
  end
  hst = shm_layout.SuperblockView.from_addr(base_u64).load_host_state
  if hst != shm_c.HOST_STATE_ACTIVE && hst != shm_c.HOST_STATE_READY
    close_mapped_cuda_shm!(base_ptr, shm_len, bar2_fd); stream.close!
    return Err("SHM host_state=#{hst} not ACTIVE/READY")
  end
  q_count = Mem.volatile_read_u32(Ffi.ptr_add(base_ptr, shm_c.SB_OFF_QUEUE_COUNT.to_i64))
  qid = reply.queue_start
  if q_count == 0_u32 || qid >= q_count
    close_mapped_cuda_shm!(base_ptr, shm_len, bar2_fd); stream.close!
    return Err("leased queue_id out of range")
  end
  dup_broker_fd = trusted(reason: "dup broker unix socket fd to keep CUDA SHM lease alive") do
    libc.cu_tr_dup(stream.fd)
  end
  stream.close!
  if dup_broker_fd < 0_i32
    close_mapped_cuda_shm!(base_ptr, shm_len, bar2_fd)
    return Err("dup(broker_fd) failed")
  end
  parse_mapped_cuda_shm(base_ptr, base_u64, shm_len, qid, bar2_fd, dup_broker_fd)
end

pub def connect_raw_shm_from_env -> Result[CudaShmRawTransport, String]
  sock = match resolve_cuda_broker_socket_from_env
    when Some(s) then s
    when None    then return Err("CUDA SHM broker disabled by environment")
  end
  connect_raw_shm(sock)
end

def cuda_shm_adaptive_wait_step(
  start_ns: Int64,
  deadline: Int64,
  mut spin_iters: UInt32,
  mut yield_iters: UInt32,
  mut sleep_ns: UInt64
) -> Bool
  # Phase 1: 150 us active Cpu.spin_hint (clock polled every 16 iterations -> sub-us RTT)
  if yield_iters == 0_u32
    spin_iters += 1_u32
    if (spin_iters & 15_u32) != 0_u32
      Cpu.spin_hint
      return true
    end
    now = ostime.monotonic_ns
    return false if now >= deadline
    if now - start_ns < 150000
      Cpu.spin_hint
      return true
    end
    yield_iters = 1_u32
    sthread.yield_now!
    return true
  end
  # Phase 2: 16 short yields before sleeping
  if yield_iters < 16_u32
    yield_iters += 1_u32
    return false if ostime.monotonic_ns >= deadline
    sthread.yield_now!
    return true
  end
  # Phase 3: Progressive sleep (50 us -> 200 us -> 1 ms) when idle
  return false if ostime.monotonic_ns >= deadline
  sthread.sleep_ns(sleep_ns)
  if sleep_ns < 1000000_u64
    nxt = sleep_ns * 2_u64
    sleep_ns = if nxt > 1000000_u64 then 1000000_u64 else nxt end
  end
  true
end

pub def cuda_shm_max_chunk_bytes(raw: CudaShmRawTransport) -> UInt64
  min_cap = if raw.g2h_cap < raw.h2g_cap then raw.g2h_cap else raw.h2g_cap end
  if raw.ba_sz >= shm_c.BULK_ARENA_HEADER_SIZE && min_cap >= 16384_u64
    half = (min_cap / 2_u64) - 256_u64
    if half > DEFAULT_TCP_MAX_CHUNK_BYTES then DEFAULT_TCP_MAX_CHUNK_BYTES else half end
  else
    comp_max = if raw.comp_cap > 0_u64 then shm_geom.max_inline_packet_for_cap(raw.comp_cap) else raw.max_inline.to_u64 end
    eff_in = if raw.max_inline.to_u64 < comp_max then raw.max_inline.to_u64 else comp_max end
    if eff_in > 256_u64
      eff_in - 256_u64
    elsif eff_in == 0_u64
      DEFAULT_SHM_MAX_CHUNK_BYTES
    else
      4096_u64
    end
  end
end

def discard_cuda_h2g_bulk_ref!(raw: CudaShmRawTransport, flags: UInt16, plen: UInt64, rx_addr: UInt64, rx_cap: UInt64)
  return if (flags & op.FLAG_BULK_REF) == 0_u16
  return if raw.ba_sz == 0_u64 || raw.h2g_cap == 0_u64 || plen != 16_u64 || SHM_PKT_HDR_SIZE + 16_u64 > rx_cap
  mut bref_raw: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  trusted(reason: "copy 16B BulkArenaRef from discarded completion to commit H2G FIFO tail") do
    ffi.memmove!(Mem.addr_of(bref_raw), ffi.u64_to_ptr(rx_addr + SHM_PKT_HDR_SIZE), 16_u64)
  end
  bref = shm_layout.BulkArenaRef.from_le_bytes(bref_raw)
  q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
  match shm_arena.BulkArenaConsumer.create(q_ctrl + shm_c.BQC_OFF_H2G, raw.shm_base + raw.h2g_off, raw.h2g_cap)
    when Ok(c) then
      mut brx = c
      match brx.peek_slice_ptr(bref)
        when Ok(sl) then _ = brx.commit_tail!(sl)
        when Err(_) then
      end
    when Err(_) then
  end
end

# Zero-alloc fire-and-forget inline SHM push directly from caller raw pointer (used by fast cuLaunchKernel!).
pub def raw_shm_send_cuda_raw_ptr!(
  raw: CudaShmRawTransport,
  opcode: UInt16,
  seq: UInt64,
  payload_addr: UInt64,
  payload_len: UInt64
) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if raw.shm_base == 0_u64 || raw.shm_len == 0_u64
  inline_max = if raw.max_inline > 32_u32 then raw.max_inline.to_u64 - 32_u64 else 0_u64 end
  return cc.CUDA_ERROR_INVALID_VALUE if payload_len > inline_max
  ctrl = raw.shm_base + raw.qt_off + raw.queue_id.to_u64 * shm_c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  db_cfg = shm_db.DoorbellConfig.for_guest_session(shm_db.DoorbellMode.from_raw(0_u32), 200000_u64)
  mut cmd_tx = match shm_ring.RingProducer.create(
    ctrl, raw.shm_base + raw.cmd_off, raw.cmd_cap, raw.max_inline, raw.queue_id,
    shm_ring.RingDirection::Cmd, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(p)  then p
    when Err(_) then return cc.CUDA_ERROR_NOT_INITIALIZED
  end
  match cmd_tx.try_push_raw!(opcode, 0_u16, seq, 0_u64, payload_addr, payload_len)
    when Ok(pushed) then
      if pushed
        cc.CUDA_SUCCESS
      else
        match cmd_tx.push_blocking_raw!(opcode, 0_u16, seq, 0_u64, payload_addr, payload_len, true, 15000000000_u64)
          when Ok(_)  then cc.CUDA_SUCCESS
          when Err(_) then cc.CUDA_ERROR_NOT_READY
        end
      end
    when Err(_) then cc.CUDA_ERROR_NOT_READY
  end
end

def copy_cuda_dtoh_reply_chunk!(
  raw: CudaShmRawTransport, flags: UInt16, plen: UInt64, rx_addr: UInt64, rx_cap: UInt64, dst_p: RawPtr, step: UInt64
) -> UInt32
  return cc.CUDA_ERROR_INVALID_VALUE if SHM_PKT_HDR_SIZE + plen > rx_cap
  return cc.CUDA_ERROR_NOT_SUPPORTED if (flags & op.FLAG_ERROR) != 0_u16
  if (flags & op.FLAG_BULK_REF) != 0_u16
    return cc.CUDA_ERROR_INVALID_VALUE if raw.ba_sz == 0_u64 || raw.h2g_cap == 0_u64 || plen != 16_u64
    mut bref_raw: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    trusted(reason: "copy 16B BulkArenaRef from rx scratch for zero-copy DtoH") do
      ffi.memmove!(Mem.addr_of(bref_raw), ffi.u64_to_ptr(rx_addr + SHM_PKT_HDR_SIZE), 16_u64)
    end
    bref = shm_layout.BulkArenaRef.from_le_bytes(bref_raw)
    q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
    mut brx = match shm_arena.BulkArenaConsumer.create(q_ctrl + shm_c.BQC_OFF_H2G, raw.shm_base + raw.h2g_off, raw.h2g_cap)
      when Ok(c)  then c
      when Err(_) then return cc.CUDA_ERROR_INVALID_VALUE
    end
    sl = match brx.peek_slice_ptr(bref)
      when Ok(s)  then s
      when Err(_) then return cc.CUDA_ERROR_INVALID_VALUE
    end
    if sl.len < cso.CUDA_RESP_DATA_HDR_SIZE
      _ = brx.commit_tail!(sl)
      return cc.CUDA_ERROR_INVALID_VALUE
    end
    tag = Mem.volatile_read_u8(sl.addr + cso.CUDA_RESP_DATA_OFF_TAG)
    rc_u32 = Mem.volatile_read_u32(sl.addr + cso.CUDA_RESP_DATA_OFF_RESULT)
    dlen = Mem.volatile_read_u32(sl.addr + cso.CUDA_RESP_DATA_OFF_LEN).to_u64
    if tag != rpc.RESP_TAG_DATA || rc_u32 != cc.CUDA_SUCCESS
      _ = brx.commit_tail!(sl)
      err_rc = if rc_u32 != cc.CUDA_SUCCESS then rc_u32 else cc.CUDA_ERROR_INVALID_VALUE end
      return err_rc
    end
    if !cso.cuda_resp_data_slice_ok?(sl.len, step) || dlen != step
      _ = brx.commit_tail!(sl)
      return cc.CUDA_ERROR_INVALID_VALUE
    end
    trusted(reason: "single-copy H2G BulkArena DtoH directly into caller host pointer") do
      ffi.memmove!(dst_p, ffi.u64_to_ptr(sl.addr + cso.CUDA_RESP_DATA_HDR_SIZE), step)
    end
    _ = brx.commit_tail!(sl)
    return cc.CUDA_SUCCESS
  end
  return cc.CUDA_ERROR_INVALID_VALUE if plen < cso.CUDA_RESP_DATA_HDR_SIZE
  p_base = rx_addr + SHM_PKT_HDR_SIZE
  tag = Mem.volatile_read_u8(p_base + cso.CUDA_RESP_DATA_OFF_TAG)
  rc_u32 = Mem.volatile_read_u32(p_base + cso.CUDA_RESP_DATA_OFF_RESULT)
  dlen = Mem.volatile_read_u32(p_base + cso.CUDA_RESP_DATA_OFF_LEN).to_u64
  if tag != rpc.RESP_TAG_DATA || rc_u32 != cc.CUDA_SUCCESS
    err_rc = if rc_u32 != cc.CUDA_SUCCESS then rc_u32 else cc.CUDA_ERROR_INVALID_VALUE end
    return err_rc
  end
  return cc.CUDA_ERROR_INVALID_VALUE if !cso.cuda_resp_data_slice_ok?(plen, step) || dlen != step
  trusted(reason: "single-copy inline SHM DtoH directly into caller host pointer") do
    ffi.memmove!(dst_p, ffi.u64_to_ptr(p_base + cso.CUDA_RESP_DATA_HDR_SIZE), step)
  end
  cc.CUDA_SUCCESS
end

# Single-copy zero-alloc DtoH transfer directly from SHM inline/H2G BulkArena into caller `dst_host: RawPtr`!
pub def raw_shm_recv_cuda_dtoh_raw!(
  raw: CudaShmRawTransport,
  ctx_id: UInt64,
  src_dptr: UInt64,
  stream_opt: Option[UInt64],
  dst_host: RawPtr,
  byte_count: UInt64,
  mut seq: UInt64,
  scratch_addr: UInt64,
  scratch_cap: UInt64
) -> Result[UInt64, UInt32]
  return Ok(seq) if byte_count == 0_u64
  return Err(cc.CUDA_ERROR_NOT_INITIALIZED) if raw.shm_base == 0_u64 || raw.shm_len == 0_u64
  ctrl = raw.shm_base + raw.qt_off + raw.queue_id.to_u64 * shm_c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  db_cfg = shm_db.DoorbellConfig.for_guest_session(shm_db.DoorbellMode.from_raw(0_u32), 200000_u64)
  mut cmd_tx = match shm_ring.RingProducer.create(
    ctrl, raw.shm_base + raw.cmd_off, raw.cmd_cap, raw.max_inline, raw.queue_id,
    shm_ring.RingDirection::Cmd, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(p)  then p
    when Err(_) then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
  end
  comp_max = shm_geom.max_inline_packet_for_cap(raw.comp_cap).to_u32
  mut comp_rx = match shm_ring.RingConsumer.create(
    ctrl, raw.shm_base + raw.comp_off, raw.comp_cap, comp_max, raw.queue_id,
    shm_ring.RingDirection::Comp, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(c)  then c
    when Err(_) then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
  end
  use_scratch = scratch_addr != 0_u64 && scratch_cap >= comp_max.to_u64
  mut fallback_rx = if use_scratch then Array[UInt8].new else Array[UInt8].with_capacity(comp_max.to_size) end
  if !use_scratch then fallback_rx.resize!(comp_max.to_size) end
  rx_addr = if use_scratch then scratch_addr else ffi.ptr_to_u64(fallback_rx.as_mut_ptr) end
  rx_cap = if use_scratch then scratch_cap else fallback_rx.size.to_u64 end
  opcode = if stream_opt.some? then op.OP_CUDA_MEMCPY_DTOH_ASYNC else op.OP_CUDA_MEMCPY_DTOH end
  max_chunk = cc.cuda_transfer_chunk_size(cuda_shm_max_chunk_bytes(raw))
  mut req_fixed: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  req_addr = trusted(reason: "stack 32B request buffer for zero-alloc DtoH command") do ffi.ptr_to_u64(Mem.addr_of(req_fixed)) end
  mut off: UInt64 = 0_u64
  while off < byte_count
    step = cc.cuda_chunk_step(byte_count - off, max_chunk)
    dptr = match cc.cuda_devptr_add_safe(src_dptr, off, byte_count)
      when Some(p) then p
      when None    then return Err(cc.CUDA_ERROR_INVALID_VALUE)
    end
    req_len: UInt64 = trusted(reason: "encode DtoH request into 32B stack buffer") do
      p = Mem.addr_of(req_fixed)
      Mem.volatile_write_u64(p, ctx_id)
      Mem.volatile_write_u64(Ffi.ptr_add(p, DTOH_REQ_OFF_DPTR), dptr)
      if sid = stream_opt
        Mem.volatile_write_u64(Ffi.ptr_add(p, DTOH_REQ_OFF_STREAM_OR_LEN), sid)
        Mem.volatile_write_u64(Ffi.ptr_add(p, DTOH_REQ_OFF_ASYNC_LEN), step)
        32_u64
      else
        Mem.volatile_write_u64(Ffi.ptr_add(p, DTOH_REQ_OFF_STREAM_OR_LEN), step)
        24_u64
      end
    end
    cur_seq = seq
    seq += 1_u64
    match cmd_tx.push_blocking_raw!(opcode, op.FLAG_SYNC_REPLY, cur_seq, 0_u64, req_addr, req_len, true, 15000000000_u64)
      when Ok(_)  then
      when Err(_) then return Err(cc.CUDA_ERROR_NOT_READY)
    end
    start_ns = ostime.monotonic_ns
    deadline = start_ns + 15000000000
    mut spins: UInt32 = 0_u32
    mut yields: UInt32 = 0_u32
    mut slp: UInt64 = 50000_u64
    mut got_reply = false
    while true
      match comp_rx.try_pop_into!(rx_addr, rx_cap)
        when Ok(pkt_opt) then
          match pkt_opt
            when Some(hdr) then
              if (hdr.flags & op.FLAG_ASYNC_EVENT) == 0_u16 && hdr.seq_id == cur_seq
                rc_copy = copy_cuda_dtoh_reply_chunk!(raw, hdr.flags, hdr.payload_len.to_u64, rx_addr, rx_cap, Ffi.ptr_add(dst_host, off.to_i64), step)
                return Err(rc_copy) if rc_copy != cc.CUDA_SUCCESS
                got_reply = true
                break
              else
                discard_cuda_h2g_bulk_ref!(raw, hdr.flags, hdr.payload_len.to_u64, rx_addr, rx_cap)
              end
            when None then
              break if !cuda_shm_adaptive_wait_step(start_ns, deadline, mut spins, mut yields, mut slp)
          end
        when Err(_) then return Err(cc.CUDA_ERROR_INVALID_VALUE)
      end
    end
    return Err(cc.CUDA_ERROR_NOT_READY) if !got_reply
    off += step
  end
  Ok(seq)
end

# Fire-and-forget async SHM push (NO `FLAG_SYNC_REPLY`, zero completion wait).
pub def raw_shm_send_cuda_async!(
  raw: CudaShmRawTransport,
  pkt: rpc.CudaWirePacket,
  seq: UInt64
) -> UInt32
  return cc.CUDA_ERROR_NOT_INITIALIZED if raw.shm_base == 0_u64 || raw.shm_len == 0_u64
  ctrl = raw.shm_base + raw.qt_off + raw.queue_id.to_u64 * shm_c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  db_cfg = shm_db.DoorbellConfig.for_guest_session(shm_db.DoorbellMode.from_raw(0_u32), 200000_u64)
  mut cmd_tx = match shm_ring.RingProducer.create(
    ctrl, raw.shm_base + raw.cmd_off, raw.cmd_cap, raw.max_inline, raw.queue_id,
    shm_ring.RingDirection::Cmd, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(p)  then p
    when Err(_) then return cc.CUDA_ERROR_NOT_INITIALIZED
  end
  payload = pkt.payload.as_bytes
  inline_max = if raw.max_inline > 32_u32 then raw.max_inline.to_u64 - 32_u64 else 0_u64 end
  if payload.size <= inline_max
    match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, pkt.opcode, 0_u16, seq, 0_u64, payload, true, 15000000000_u64)
      when Ok(_)  then cc.CUDA_SUCCESS
      when Err(_) then cc.CUDA_ERROR_NOT_READY
    end
  else
    return cc.CUDA_ERROR_INVALID_VALUE if raw.ba_sz == 0_u64 || raw.g2h_cap == 0_u64
    q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
    mut btx = match shm_arena.BulkArenaProducer.create(q_ctrl + shm_c.BQC_OFF_G2H, raw.shm_base + raw.g2h_off, raw.g2h_cap)
      when Ok(p)  then p
      when Err(_) then return cc.CUDA_ERROR_NOT_INITIALIZED
    end
    bref = match shm_reg.arena_write_blocking_bytes!(mut btx, payload, true, 15000000000_u64)
      when Ok(r)  then r
      when Err(_) then return cc.CUDA_ERROR_NOT_READY
    end
    ref_fixed = op.encode_bulk_ref(bref)
    mut ref_arr = Array[UInt8].with_capacity(16_u64)
    ref_arr.resize!(16_u64)
    trusted(reason: "copy 16-byte BulkArenaRef into ref_arr for async CUDA send") do
      ffi.memmove!(ref_arr.as_mut_ptr, Mem.addr_of(ref_fixed), 16_u64)
    end
    match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, pkt.opcode, op.FLAG_BULK_REF, seq, 0_u64, ref_arr.as_bytes, true, 15000000000_u64)
      when Ok(_)  then cc.CUDA_SUCCESS
      when Err(_) then cc.CUDA_ERROR_NOT_READY
    end
  end
end

def wait_cuda_htod_sync_reply!(mut comp_rx: shm_ring.RingConsumer, cur_seq: UInt64, mut rx_buf: Array[UInt8]) -> UInt32
  start_ns = ostime.monotonic_ns
  deadline = start_ns + 15000000000
  mut spins: UInt32 = 0_u32
  mut yields: UInt32 = 0_u32
  mut slp: UInt64 = 50000_u64
  while true
    match shm_reg.ring_try_pop_array!(mut comp_rx, mut rx_buf)
      when Ok(pkt_opt) then
        match pkt_opt
          when Some(rhdr) then
            if (rhdr.flags & op.FLAG_ASYNC_EVENT) == 0_u16 && rhdr.seq_id == cur_seq
              return cc.CUDA_ERROR_INVALID_VALUE if rx_buf.size < SHM_PKT_HDR_SIZE
              return cc.CUDA_ERROR_NOT_SUPPORTED if (rhdr.flags & op.FLAG_ERROR) != 0_u16
              r = match rpc.decode_resp(rx_buf.as_bytes.slice(SHM_PKT_HDR_SIZE, rx_buf.size))
                when Ok(v)  then v
                when Err(e) then return e
              end
              return r.cu_result
            end
          when None then
            break if !cuda_shm_adaptive_wait_step(start_ns, deadline, mut spins, mut yields, mut slp)
        end
      when Err(_) then return cc.CUDA_ERROR_INVALID_VALUE
    end
  end
  cc.CUDA_ERROR_NOT_READY
end

# Single-copy HtoD transfer directly from caller `src_host: RawPtr` into SHM BulkArena.
pub def raw_shm_send_cuda_htod_raw!(
  raw: CudaShmRawTransport,
  ctx_id: UInt64,
  dst_dptr: UInt64,
  stream_opt: Option[UInt64],
  src_host: RawPtr,
  byte_count: UInt64,
  mut seq: UInt64
) -> Result[UInt64, UInt32]
  return Ok(seq) if byte_count == 0_u64
  return Err(cc.CUDA_ERROR_NOT_INITIALIZED) if raw.shm_base == 0_u64 || raw.shm_len == 0_u64
  ctrl = raw.shm_base + raw.qt_off + raw.queue_id.to_u64 * shm_c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  db_cfg = shm_db.DoorbellConfig.for_guest_session(shm_db.DoorbellMode.from_raw(0_u32), 200000_u64)
  mut cmd_tx = match shm_ring.RingProducer.create(
    ctrl, raw.shm_base + raw.cmd_off, raw.cmd_cap, raw.max_inline, raw.queue_id,
    shm_ring.RingDirection::Cmd, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(p)  then p
    when Err(_) then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
  end
  comp_max = shm_geom.max_inline_packet_for_cap(raw.comp_cap).to_u32
  mut comp_rx = match shm_ring.RingConsumer.create(
    ctrl, raw.shm_base + raw.comp_off, raw.comp_cap, comp_max, raw.queue_id,
    shm_ring.RingDirection::Comp, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(c)  then c
    when Err(_) then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
  end
  is_async = stream_opt.some?
  opcode = if is_async then op.OP_CUDA_MEMCPY_HTOD_ASYNC else op.OP_CUDA_MEMCPY_HTOD end
  max_chunk = cc.cuda_transfer_chunk_size(cuda_shm_max_chunk_bytes(raw))
  inline_max = if raw.max_inline > SHM_PKT_HDR_SIZE.to_u32 then raw.max_inline.to_u64 - SHM_PKT_HDR_SIZE else 0_u64 end
  has_bulk = raw.ba_sz >= shm_c.BULK_ARENA_HEADER_SIZE && raw.g2h_cap >= 131072_u64
  mut rx_buf = Array[UInt8].with_capacity(256_u64)
  mut ref_arr = Array[UInt8].with_capacity(16_u64)
  ref_arr.resize!(16_u64)
  mut off: UInt64 = 0_u64
  while off < byte_count
    step = cc.cuda_chunk_step(byte_count - off, max_chunk)
    dptr = match cc.cuda_devptr_add_safe(dst_dptr, off, byte_count)
      when Some(p) then p
      when None    then return Err(cc.CUDA_ERROR_INVALID_VALUE)
    end
    hdr = rpc.encode_memcpy_htod_header(ctx_id, dptr, stream_opt, step.to_u32)
    chunk_ptr = Ffi.ptr_add(src_host, off.to_i64)
    cur_seq = seq
    seq += 1_u64
    sync_flag: UInt16 = if is_async then 0_u16 else op.FLAG_SYNC_REPLY end
    if hdr.size + step <= inline_max
      mut inline_pkt = Array[UInt8].with_capacity((hdr.size + step).to_size)
      inline_pkt.extend_bytes!(hdr.as_bytes)
      old_len = inline_pkt.size
      inline_pkt.resize!(old_len + step.to_size)
      trusted(reason: "copy inline HtoD chunk from caller host pointer") do
        ffi.memmove!(Ffi.ptr_add(inline_pkt.as_mut_ptr, old_len.to_i64), chunk_ptr, step)
      end
      match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, opcode, sync_flag, cur_seq, 0_u64, inline_pkt.as_bytes, true, 15000000000_u64)
        when Ok(_)  then
        when Err(_) then return Err(cc.CUDA_ERROR_NOT_READY)
      end
    else
      return Err(cc.CUDA_ERROR_INVALID_VALUE) if !has_bulk
      q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
      mut btx = match shm_arena.BulkArenaProducer.create(q_ctrl + shm_c.BQC_OFF_G2H, raw.shm_base + raw.g2h_off, raw.g2h_cap)
        when Ok(p)  then p
        when Err(_) then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
      end
      bref = match shm_reg.arena_write_header_and_raw_blocking!(mut btx, hdr.as_bytes, chunk_ptr, step, true, 15000000000_u64)
        when Ok(r)  then r
        when Err(_) then return Err(cc.CUDA_ERROR_NOT_READY)
      end
      ref_fixed = op.encode_bulk_ref(bref)
      trusted(reason: "copy BulkArenaRef for single-copy HtoD") do
        ffi.memmove!(ref_arr.as_mut_ptr, Mem.addr_of(ref_fixed), 16_u64)
      end
      match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, opcode, sync_flag | op.FLAG_BULK_REF, cur_seq, 0_u64, ref_arr.as_bytes, true, 15000000000_u64)
        when Ok(_)  then
        when Err(_) then return Err(cc.CUDA_ERROR_NOT_READY)
      end
    end
    if !is_async
      rc_wait = wait_cuda_htod_sync_reply!(mut comp_rx, cur_seq, mut rx_buf)
      return Err(rc_wait) if rc_wait != cc.CUDA_SUCCESS
    end
    off += step
  end
  Ok(seq)
end

def decode_cuda_shm_rpc_reply!(
  raw: CudaShmRawTransport, flags: UInt16, plen: UInt64, rx_addr: UInt64, rx_cap: UInt64
) -> Result[rpc.CudaRpcRespDecoded, UInt32]
  return Err(cc.CUDA_ERROR_INVALID_VALUE) if SHM_PKT_HDR_SIZE + plen > rx_cap
  return Err(cc.CUDA_ERROR_NOT_SUPPORTED) if (flags & op.FLAG_ERROR) != 0_u16
  mut inline_arr = Array[UInt8].with_capacity(plen.to_size)
  if plen > 0_u64
    inline_arr.resize!(plen.to_size)
    trusted(reason: "copy inline CUDA reply from reusable rx scratch") do
      ffi.memmove!(inline_arr.as_mut_ptr, ffi.u64_to_ptr(rx_addr + SHM_PKT_HDR_SIZE), plen)
    end
  end
  if (flags & op.FLAG_BULK_REF) != 0_u16
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if raw.ba_sz == 0_u64 || raw.h2g_cap == 0_u64
    bref = match op.decode_bulk_ref(inline_arr.as_bytes)
      when Some(r) then r
      when None    then return Err(cc.CUDA_ERROR_INVALID_VALUE)
    end
    q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
    mut brx = match shm_arena.BulkArenaConsumer.create(q_ctrl + shm_c.BQC_OFF_H2G, raw.shm_base + raw.h2g_off, raw.h2g_cap)
      when Ok(c)  then c
      when Err(_) then return Err(cc.CUDA_ERROR_INVALID_VALUE)
    end
    mut bulk_arr = Array[UInt8].new
    match shm_reg.arena_read_copy_out_array!(mut brx, bref, mut bulk_arr)
      when Ok(_)  then return rpc.decode_resp(bulk_arr.as_bytes)
      when Err(_) then return Err(cc.CUDA_ERROR_INVALID_VALUE)
    end
  end
  rpc.decode_resp(inline_arr.as_bytes)
end

pub def raw_shm_call_cuda_rpc_into_scratch!(
  raw: CudaShmRawTransport,
  pkt: rpc.CudaWirePacket,
  seq: UInt64,
  scratch_addr: UInt64,
  scratch_cap: UInt64
) -> Result[rpc.CudaRpcRespDecoded, UInt32]
  return Err(cc.CUDA_ERROR_NOT_INITIALIZED) if raw.shm_base == 0_u64 || raw.shm_len == 0_u64
  ctrl = raw.shm_base + raw.qt_off + raw.queue_id.to_u64 * shm_c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  db_cfg = shm_db.DoorbellConfig.for_guest_session(shm_db.DoorbellMode.from_raw(0_u32), 200000_u64)
  mut cmd_tx = match shm_ring.RingProducer.create(
    ctrl, raw.shm_base + raw.cmd_off, raw.cmd_cap, raw.max_inline, raw.queue_id,
    shm_ring.RingDirection::Cmd, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(p)  then p
    when Err(_) then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
  end
  comp_max = shm_geom.max_inline_packet_for_cap(raw.comp_cap).to_u32
  mut comp_rx = match shm_ring.RingConsumer.create(
    ctrl, raw.shm_base + raw.comp_off, raw.comp_cap, comp_max, raw.queue_id,
    shm_ring.RingDirection::Comp, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(c)  then c
    when Err(_) then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
  end
  payload = pkt.payload.as_bytes
  inline_max = if raw.max_inline > SHM_PKT_HDR_SIZE.to_u32 then raw.max_inline.to_u64 - SHM_PKT_HDR_SIZE else 0_u64 end
  if payload.size <= inline_max
    match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, pkt.opcode, op.FLAG_SYNC_REPLY, seq, 0_u64, payload, true, 15000000000_u64)
      when Ok(_)  then
      when Err(_) then return Err(cc.CUDA_ERROR_NOT_READY)
    end
  else
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if raw.ba_sz == 0_u64 || raw.g2h_cap == 0_u64
    q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
    mut btx = match shm_arena.BulkArenaProducer.create(q_ctrl + shm_c.BQC_OFF_G2H, raw.shm_base + raw.g2h_off, raw.g2h_cap)
      when Ok(p)  then p
      when Err(_) then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
    end
    bref = match shm_reg.arena_write_blocking_bytes!(mut btx, payload, true, 15000000000_u64)
      when Ok(r)  then r
      when Err(_) then return Err(cc.CUDA_ERROR_NOT_READY)
    end
    ref_fixed = op.encode_bulk_ref(bref)
    mut ref_arr = Array[UInt8].with_capacity(16_u64)
    ref_arr.resize!(16_u64)
    trusted(reason: "copy 16-byte BulkArenaRef into ref_arr") do
      ffi.memmove!(ref_arr.as_mut_ptr, Mem.addr_of(ref_fixed), 16_u64)
    end
    match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, pkt.opcode, op.FLAG_SYNC_REPLY | op.FLAG_BULK_REF, seq, 0_u64, ref_arr.as_bytes, true, 15000000000_u64)
      when Ok(_)  then
      when Err(_) then return Err(cc.CUDA_ERROR_NOT_READY)
    end
  end
  use_scratch = scratch_addr != 0_u64 && scratch_cap >= comp_max.to_u64
  mut fallback_rx = if use_scratch then Array[UInt8].new else Array[UInt8].with_capacity(comp_max.to_size) end
  if !use_scratch then fallback_rx.resize!(comp_max.to_size) end
  rx_addr = if use_scratch then scratch_addr else ffi.ptr_to_u64(fallback_rx.as_mut_ptr) end
  rx_cap = if use_scratch then scratch_cap else fallback_rx.size.to_u64 end
  start_ns = ostime.monotonic_ns
  deadline = start_ns + 15000000000
  mut spins: UInt32 = 0_u32
  mut yields: UInt32 = 0_u32
  mut slp: UInt64 = 50000_u64
  while true
    match comp_rx.try_pop_into!(rx_addr, rx_cap)
      when Ok(pkt_opt) then
        match pkt_opt
          when Some(hdr) then
            if (hdr.flags & op.FLAG_ASYNC_EVENT) == 0_u16 && hdr.seq_id == seq
              return decode_cuda_shm_rpc_reply!(raw, hdr.flags, hdr.payload_len.to_u64, rx_addr, rx_cap)
            else
              discard_cuda_h2g_bulk_ref!(raw, hdr.flags, hdr.payload_len.to_u64, rx_addr, rx_cap)
            end
          when None then
            break if !cuda_shm_adaptive_wait_step(start_ns, deadline, mut spins, mut yields, mut slp)
        end
      when Err(_) then return Err(cc.CUDA_ERROR_INVALID_VALUE)
    end
  end
  Err(cc.CUDA_ERROR_NOT_READY)
end

pub def raw_shm_call_cuda_rpc!(
  raw: CudaShmRawTransport,
  pkt: rpc.CudaWirePacket,
  seq: UInt64
) -> Result[rpc.CudaRpcRespDecoded, UInt32]
  raw_shm_call_cuda_rpc_into_scratch!(raw, pkt, seq, 0_u64, 0_u64)
end

pub def raw_shm_close!(raw: CudaShmRawTransport)
  trusted(reason: "munmap persistent CUDA SHM BAR2 mapping and close SHM + broker fds") do
    if raw.shm_base != 0_u64 && raw.shm_len > 0_u64
      _ = libc.cu_tr_munmap(ffi.u64_to_ptr(raw.shm_base), raw.shm_len.to_size)
    end
    if raw.shm_fd >= 0_i32
      _ = libc.cu_tr_close(raw.shm_fd)
    end
    if raw.broker_fd >= 0_i32
      _ = libc.cu_tr_close(raw.broker_fd)
    end
  end
end

pub struct CudaTransportClient
  kind: UInt32
  tcp_stream: Option[net.TcpStream]
  broker_stream: Option[net.UnixStream]
  shm_session: Option[shm_reg.ShmGuestSession]
  queue_channel: Option[shm_reg.GuestQueueChannel]
  raw_shm: Option[CudaShmRawTransport]
  shm_rx_scratch_addr: UInt64
  shm_rx_scratch_cap: UInt64
  next_seq_id: UInt64
  max_transfer_bytes: UInt64
  active_features: UInt64
end

impl CudaTransportClient
  # Connects to `helios-host` over TCP and completes HMAC-SHA256 `OP_CTRL_AUTH_HELLO` handshake.
  pub def connect_tcp(
    host: StrView,
    port: Int64,
    vm_id: StrView,
    secret: StrView
  ) -> Result[CudaTransportClient, String]
    stream = match net.TcpStream.connect_timeout(host, port, DEFAULT_TCP_TIMEOUT_MS)
      when Ok(s)  then s
      when Err(e) then return Err("tcp connect #{host}:#{port} failed: #{e.message}")
    end
    _ = stream.set_nodelay!(true)
    _ = stream.set_timeouts!(DEFAULT_TCP_TIMEOUT_MS, DEFAULT_TCP_TIMEOUT_MS)

    now_s = ostime.now_secs.to_u64
    mono_ns = ostime.monotonic_ns.to_u64
    expires_s = now_s + 300_u64
    jti = "cuda-dm-#{os.pid}-#{mono_ns}"
    frame = match encode_auth_hello_frame(secret, vm_id, jti, expires_s, 1_u64)
      when Ok(f)  then f
      when Err(e) then
        stream.close!
        return Err(e)
    end
    match stream.write_all!(frame.as_bytes)
      when Ok(_)  then
      when Err(e) then
        stream.close!
        return Err("failed to send OP_CTRL_AUTH_HELLO: #{e.message}")
    end

    resp_raw = match read_stream_frame!(stream, pstream.DEFAULT_PRE_AUTH_LIMIT)
      when Ok(b)  then b
      when Err(e) then
        stream.close!
        return Err("failed to read OP_CTRL_AUTH_ACK: #{e}")
    end
    step = match pstream.decode_stream_packet_view(resp_raw.as_bytes, pstream.DEFAULT_PRE_AUTH_LIMIT, false)
      when Ok(s)  then s
      when Err(_) then
        stream.close!
        return Err("failed to decode OP_CTRL_AUTH_ACK frame")
    end
    if step.opcode != op.OP_CTRL_AUTH_ACK && step.opcode != op.OP_CTRL_AUTH_HELLO
      stream.close!
      return Err("expected OP_CTRL_AUTH_ACK/HELLO, got #{dt.opcode_name(step.opcode)} (#{step.opcode})")
    end
    mut br = pcodec.BinReader.new(step.payload)
    ack = match pauth.AuthAckResp.decode(mut br)
      when Ok(a)  then a
      when Err(_) then
        stream.close!
        return Err("failed to decode AuthAckResp")
    end
    if !ack.accepted
      stream.close!
      return Err("helios-host auth rejected (#{ack.error_code}): #{ack.message}")
    end

    Ok(CudaTransportClient.new(
      kind: TRANSPORT_TCP,
      tcp_stream: Some(stream),
      broker_stream: None,
      shm_session: None,
      queue_channel: None,
      raw_shm: None,
      shm_rx_scratch_addr: 0_u64,
      shm_rx_scratch_cap: 0_u64,
      next_seq_id: 2_u64,
      max_transfer_bytes: DEFAULT_TCP_MAX_CHUNK_BYTES,
      active_features: ack.active_features
    ))
  end

  # Connects to `helios-guest-agent` Unix broker, receives `SCM_RIGHTS` BAR2 FD,
  # and attaches the leased lock-free SHM `GuestQueueChannel`.
  pub def connect_shm_broker(socket_path: StrView) -> Result[CudaTransportClient, String]
    stream = match net.UnixStream.connect(socket_path)
      when Ok(s)  then s
      when Err(e) then return Err("unix connect failed: #{e.message}")
    end
    recv = match ga_unix.recv_lease_reply(stream.fd)
      when Ok(r)  then r
      when Err(e) then
        stream.close!
        return Err("recv_lease_reply failed: #{e}")
    end
    reply = recv.reply
    if !reply.valid_magic? || reply.status != ga_proto.BROKER_STATUS_GRANTED
      if fd = recv.fd
        ga_unix.close_raw_fd(fd)
      end
      stream.close!
      return Err("broker lease denied: #{broker_status_name(reply.status)} (#{reply.status})")
    end
    bar2_fd = match recv.fd
      when Some(f) then f
      when None    then
        stream.close!
        return Err("broker GRANTED without SCM_RIGHTS fd")
    end
    region = match shm_reg.ShmRegion.from_raw_fd(bar2_fd, reply.shm_len)
      when Ok(r)  then r
      when Err(_) then
        ga_unix.close_raw_fd(bar2_fd)
        stream.close!
        return Err("ShmRegion.from_raw_fd failed")
    end
    mut sess = match shm_reg.ShmGuestSession.attach_existing(take region)
      when Ok(s)  then s
      when Err(_) then
        stream.close!
        return Err("ShmGuestSession.attach_existing failed")
    end
    qch = match sess.take_queue_channel!(reply.queue_start)
      when Ok(ch) then ch
      when Err(_) then
        stream.close!
        return Err("take_queue_channel failed")
    end
    Ok(CudaTransportClient.new(
      kind: TRANSPORT_SHM,
      tcp_stream: None,
      broker_stream: Some(stream),
      shm_session: Some(sess),
      queue_channel: Some(qch),
      raw_shm: None,
      shm_rx_scratch_addr: 0_u64,
      shm_rx_scratch_cap: 0_u64,
      next_seq_id: 1_u64,
      max_transfer_bytes: DEFAULT_SHM_MAX_CHUNK_BYTES,
      active_features: op.FEAT_COHERENT_SHM | op.FEAT_CUDA_PROXY
    ))
  end

  # Connects using `HELIOS_TRANSPORT`, `HELIOS_BROKER_SOCKET`/`HELIOS_BROKER_SOCK`,
  # `HELIOS_HOST_ADDR`, `HELIOS_VM_ID`, and `HELIOS_AUTH_SECRET` (or `TOKENKEY`).
  # Defaults to `/run/helios/guest-broker.sock` SHM broker when `HELIOS_HOST_ADDR` is unset.
  pub def connect_from_env -> Result[CudaTransportClient, String]
    mode = match os.env("HELIOS_TRANSPORT")
      when Some(m) then m
      when None    then "auto".to_string
    end
    if mode == "shm"
      sock = match resolve_cuda_broker_socket_from_env
        when Some(s) then s
        when None    then DEFAULT_BROKER_SOCKET.to_string
      end
      return connect_shm_broker(sock)
    end
    if mode == "auto"
      if sock = resolve_cuda_broker_socket_from_env
        match connect_shm_broker(sock)
          when Ok(c)  then return Ok(c)
          when Err(_) then
        end
      end
    end
    addr_str = match os.env("HELIOS_HOST_ADDR")
      when Some(a) then if !a.empty? then a else "#{DEFAULT_TCP_HOST}:#{DEFAULT_TCP_PORT}" end
      when None    then "#{DEFAULT_TCP_HOST}:#{DEFAULT_TCP_PORT}"
    end
    hp = try parse_host_port(addr_str)
    vm_id = match os.env("HELIOS_VM_ID")
      when Some(v) then if !v.empty? then v else "helios-cuda-dm".to_string end
      when None    then "helios-cuda-dm".to_string
    end
    secret = match os.env("HELIOS_AUTH_SECRET")
      when Some(s) then s
      when None then
        match os.env("TOKENKEY")
          when Some(t) then t
          when None    then "".to_string
        end
    end
    connect_tcp(hp.host, hp.port, vm_id, secret)
  end

  pub def kind -> UInt32 = @kind
  pub def active_features -> UInt64 = @active_features
  pub def connected? -> Bool = @kind != TRANSPORT_DISCONNECTED

  # Executes a synchronous `OP_CUDA_*` RPC over the active TCP or SHM transport.
  pub def call_cuda_rpc!(pkt: rpc.CudaWirePacket) -> Result[rpc.CudaRpcRespDecoded, UInt32]
    seq = @next_seq_id
    @next_seq_id += 1_u64

    if @kind == TRANSPORT_TCP
      stream = match @tcp_stream
        when Some(s) then s
        when None    then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
      end
      wire = match pstream.encode_stream_packet(
        pkt.opcode,
        op.FLAG_SYNC_REPLY,
        seq,
        0_u64,
        pkt.payload.as_bytes,
        true
      )
        when Ok(w)  then w
        when Err(_) then return Err(cc.CUDA_ERROR_INVALID_VALUE)
      end
      match stream.write_all!(wire.as_bytes)
        when Ok(_)  then
        when Err(_) then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
      end
      resp_raw = match read_stream_frame!(stream, pstream.DEFAULT_POST_AUTH_LIMIT)
        when Ok(b)  then b
        when Err(_) then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
      end
      step = match pstream.decode_stream_packet_view(resp_raw.as_bytes, pstream.DEFAULT_POST_AUTH_LIMIT, false)
        when Ok(s)  then s
        when Err(_) then return Err(cc.CUDA_ERROR_INVALID_VALUE)
      end
      if (step.flags & op.FLAG_ERROR) != 0_u16
        return Err(cc.CUDA_ERROR_NOT_SUPPORTED)
      end
      return rpc.decode_resp(step.payload)
    elsif @kind == TRANSPORT_SHM
      if raw = @raw_shm
        return raw_shm_call_cuda_rpc_into_scratch!(raw, pkt, seq, @shm_rx_scratch_addr, @shm_rx_scratch_cap)
      end
      mut ch = match @queue_channel
        when Some(c) then c
        when None    then return Err(cc.CUDA_ERROR_NOT_INITIALIZED)
      end
      pushed = match shm_reg.ring_try_push_bytes!(mut ch.cmd_tx, pkt.opcode, op.FLAG_SYNC_REPLY, seq, 0_u64, pkt.payload.as_bytes)
        when Ok(ok) then ok
        when Err(_) then
          @queue_channel = Some(ch)
          return Err(cc.CUDA_ERROR_INVALID_VALUE)
      end
      if !pushed
        @queue_channel = Some(ch)
        return Err(cc.CUDA_ERROR_NOT_READY)
      end
      mut rx_buf = Array[UInt8].with_capacity(4096_u64)
      start_ns = ostime.monotonic_ns
      deadline = start_ns + 5000000000
      mut spins: UInt32 = 0_u32
      mut yields: UInt32 = 0_u32
      mut slp: UInt64 = 50000_u64
      while true
        match shm_reg.ring_try_pop_array!(mut ch.comp_rx, mut rx_buf)
          when Ok(pkt_opt) then
            match pkt_opt
              when Some(hdr) then
                if hdr.seq_id == seq
                  @queue_channel = Some(ch)
                  if (hdr.flags & op.FLAG_ERROR) != 0_u16
                    return Err(cc.CUDA_ERROR_NOT_SUPPORTED)
                  end
                  if rx_buf.size < 32_u64
                    return Err(cc.CUDA_ERROR_INVALID_VALUE)
                  end
                  return rpc.decode_resp(rx_buf.as_bytes.slice(32_u64, rx_buf.size))
                end
              when None then
                break if !cuda_shm_adaptive_wait_step(start_ns, deadline, mut spins, mut yields, mut slp)
            end
          when Err(_) then
            @queue_channel = Some(ch)
            return Err(cc.CUDA_ERROR_INVALID_VALUE)
        end
      end
      @queue_channel = Some(ch)
      return Err(cc.CUDA_ERROR_NOT_READY)
    end
    Err(cc.CUDA_ERROR_NOT_INITIALIZED)
  end

  # Fire-and-forget async RPC on SHM (`flags` without `FLAG_SYNC_REPLY`), sync fallback on TCP.
  pub def call_cuda_async!(pkt: rpc.CudaWirePacket) -> UInt32
    if @kind == TRANSPORT_SHM
      if raw = @raw_shm
        seq = @next_seq_id
        @next_seq_id += 1_u64
        return raw_shm_send_cuda_async!(raw, pkt, seq)
      end
    end
    match call_cuda_rpc!(pkt)
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  # ==========================================================================
  # High-Level Live CUDA Driver API RPC Methods
  # ==========================================================================

  pub def live_init!(flags: UInt32) -> UInt32
    return cc.CUDA_ERROR_INVALID_VALUE if !cc.cuda_init_flags_valid?(flags)
    match call_cuda_rpc!(rpc.encode_init_req(flags))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_device_get_count! -> Result[Int32, UInt32]
    r = try call_cuda_rpc!(rpc.encode_device_get_count_req)
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_i32_a)
  end

  pub def live_device_get_name!(ordinal: Int32) -> Result[String, UInt32]
    r = try call_cuda_rpc!(rpc.encode_device_ordinal_req(op.OP_CUDA_DEVICE_GET_NAME, ordinal))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.name)
  end

  pub def live_device_get_uuid!(ordinal: Int32) -> Result[Array[UInt8], UInt32]
    r = try call_cuda_rpc!(rpc.encode_device_ordinal_req(op.OP_CUDA_DEVICE_GET_UUID, ordinal))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.data)
  end

  pub def live_device_get_pci_bus_id!(ordinal: Int32) -> Result[String, UInt32]
    r = try call_cuda_rpc!(rpc.encode_device_ordinal_req(op.OP_CUDA_DEVICE_GET_PCI_BUS_ID, ordinal))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.name)
  end

  pub def live_device_total_mem!(ordinal: Int32) -> Result[UInt64, UInt32]
    r = try call_cuda_rpc!(rpc.encode_device_ordinal_req(op.OP_CUDA_DEVICE_TOTAL_MEM, ordinal))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_u64_a)
  end

  pub def live_device_get_attribute!(ordinal: Int32, attribute: Int32) -> Result[Int32, UInt32]
    r = try call_cuda_rpc!(rpc.encode_device_get_attribute_req(ordinal, attribute))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_i32_a)
  end

  pub def live_ctx_create!(ordinal: Int32, flags: UInt32) -> Result[UInt64, UInt32]
    r = try call_cuda_rpc!(rpc.encode_ctx_create_req(ordinal, flags))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_u64_a)
  end

  pub def live_ctx_destroy!(ctx_id: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_ctx_handle_req(op.OP_CUDA_CTX_DESTROY, ctx_id))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_ctx_synchronize!(ctx_id: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_ctx_handle_req(op.OP_CUDA_CTX_SYNCHRONIZE, ctx_id))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_ctx_get_limit!(ctx_id: UInt64, limit: UInt32) -> Result[UInt64, UInt32]
    r = try call_cuda_rpc!(rpc.encode_ctx_get_limit_req(ctx_id, limit))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_u64_a)
  end

  pub def live_ctx_set_limit!(ctx_id: UInt64, limit: UInt32, value: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_ctx_set_limit_req(ctx_id, limit, value))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_ctx_get_stream_priority_range!(ctx_id: UInt64) -> Result[CudaPriorityRange, UInt32]
    r = try call_cuda_rpc!(rpc.encode_ctx_handle_req(op.OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE, ctx_id))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(CudaPriorityRange.new(least_priority: r.val_i32_a, greatest_priority: r.val_i32_b))
  end

  pub def live_mem_get_info!(ctx_id: UInt64) -> Result[CudaMemInfo, UInt32]
    r = try call_cuda_rpc!(rpc.encode_ctx_handle_req(op.OP_CUDA_MEM_GET_INFO, ctx_id))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(CudaMemInfo.new(free_bytes: r.val_u64_a, total_bytes: r.val_u64_b))
  end

  pub def live_mem_alloc!(ctx_id: UInt64, byte_size: UInt64) -> Result[UInt64, UInt32]
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if !cc.cuda_mem_alloc_size_valid?(byte_size)
    r = try call_cuda_rpc!(rpc.encode_mem_alloc_req(ctx_id, byte_size))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_u64_a)
  end

  pub def live_mem_free!(ctx_id: UInt64, dptr: UInt64) -> UInt32
    return cc.CUDA_SUCCESS if dptr == 0_u64
    call_cuda_async!(rpc.encode_mem_free_req(ctx_id, dptr))
  end

  # Chunked host-to-device transfer using formally verified chunk sizing (`cuda_transfer_chunk_size`).
  pub def live_memcpy_htod!(
    ctx_id: UInt64,
    dst_dptr: UInt64,
    stream_id: Option[UInt64],
    data: Bytes
  ) -> UInt32
    total = data.size
    return cc.CUDA_SUCCESS if total == 0_u64
    max_chunk = cc.cuda_transfer_chunk_size(@max_transfer_bytes)
    mut off: UInt64 = 0_u64
    while off < total
      step = cc.cuda_chunk_step(total - off, max_chunk)
      dptr = match cc.cuda_devptr_add_safe(dst_dptr, off, total)
        when Some(p) then p
        when None    then return cc.CUDA_ERROR_INVALID_VALUE
      end
      chunk_slice = data.slice(off.to_size, (off + step).to_size)
      match call_cuda_rpc!(rpc.encode_memcpy_htod_req(ctx_id, dptr, stream_id, chunk_slice))
        when Ok(r) then
          return r.cu_result if r.cu_result != cc.CUDA_SUCCESS
        when Err(e) then
          return e
      end
      off += step
    end
    cc.CUDA_SUCCESS
  end

  # Chunked device-to-host transfer using formally verified chunk sizing.
  pub def live_memcpy_dtoh!(
    ctx_id: UInt64,
    src_dptr: UInt64,
    stream_id: Option[UInt64],
    byte_size: UInt64
  ) -> Result[Array[UInt8], UInt32]
    mut out = Array[UInt8].with_capacity(byte_size.to_size)
    return Ok(out) if byte_size == 0_u64
    max_chunk = cc.cuda_transfer_chunk_size(@max_transfer_bytes)
    mut off: UInt64 = 0_u64
    while off < byte_size
      step = cc.cuda_chunk_step(byte_size - off, max_chunk)
      dptr = match cc.cuda_devptr_add_safe(src_dptr, off, byte_size)
        when Some(p) then p
        when None    then return Err(cc.CUDA_ERROR_INVALID_VALUE)
      end
      r = try call_cuda_rpc!(rpc.encode_memcpy_dtoh_req(ctx_id, dptr, stream_id, step))
      return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
      return Err(cc.CUDA_ERROR_INVALID_VALUE) if r.data.size != step.to_size
      if r.data.size > 0_u64
        out.extend_bytes!(r.data.as_bytes)
      end
      off += step
    end
    Ok(out)
  end

  pub def live_memcpy_dtod!(
    ctx_id: UInt64,
    dst_dptr: UInt64,
    src_dptr: UInt64,
    stream_id: Option[UInt64],
    byte_size: UInt64
  ) -> UInt32
    pkt = rpc.encode_memcpy_dtod_req(ctx_id, dst_dptr, src_dptr, stream_id, byte_size)
    if stream_id.some?
      call_cuda_async!(pkt)
    else
      match call_cuda_rpc!(pkt)
        when Ok(r)  then r.cu_result
        when Err(e) then e
      end
    end
  end

  pub def live_memset_d8!(ctx_id: UInt64, dst_dptr: UInt64, value: UInt8, count: UInt64) -> UInt32
    call_cuda_async!(rpc.encode_memset_d8_req(ctx_id, dst_dptr, value, count))
  end

  pub def live_memset_d32!(ctx_id: UInt64, dst_dptr: UInt64, value: UInt32, count: UInt64) -> UInt32
    call_cuda_async!(rpc.encode_memset_d32_req(ctx_id, dst_dptr, value, count))
  end

  pub def live_module_load_data!(ctx_id: UInt64, image: Bytes) -> Result[UInt64, UInt32]
    r = try call_cuda_rpc!(rpc.encode_module_load_data_req(ctx_id, image))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_u64_a)
  end

  pub def live_module_unload!(ctx_id: UInt64, module_id: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_module_unload_req(ctx_id, module_id))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_module_get_function!(ctx_id: UInt64, module_id: UInt64, name: StrView) -> Result[UInt64, UInt32]
    r = try call_cuda_rpc!(rpc.encode_module_get_function_req(ctx_id, module_id, name))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_u64_a)
  end

  pub def live_func_get_param_info!(ctx_id: UInt64, func_id: UInt64) -> Result[CudaParamInfo, UInt32]
    r = try call_cuda_rpc!(rpc.encode_func_get_param_info_req(ctx_id, func_id))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(CudaParamInfo.new(offsets: r.param_offsets, sizes: r.param_sizes))
  end

  pub def live_launch_kernel!(
    ctx_id: UInt64,
    func_id: UInt64,
    gx: UInt32,
    gy: UInt32,
    gz: UInt32,
    bx: UInt32,
    by: UInt32,
    bz: UInt32,
    shared_mem_bytes: UInt32,
    stream_id: UInt64,
    params: Array[Array[UInt8]],
    extra_buf: Bytes
  ) -> UInt32
    if gx > 2147483647_u32 || gy > 65535_u32 || gz > 65535_u32 || bz > 64_u32 ||
       !cc.cuda_grid_launch_dims_valid?(
      gx.to_u64, gy.to_u64, gz.to_u64,
      bx.to_u64, by.to_u64, bz.to_u64,
      shared_mem_bytes.to_u64
    )
      return cc.CUDA_ERROR_INVALID_VALUE
    end
    pkt = rpc.encode_launch_kernel_req(
      ctx_id, func_id, gx, gy, gz, bx, by, bz, shared_mem_bytes, stream_id, params, extra_buf
    )
    call_cuda_async!(pkt)
  end

  pub def live_stream_create!(ctx_id: UInt64, flags: UInt32) -> Result[UInt64, UInt32]
    r = try call_cuda_rpc!(rpc.encode_stream_create_req(ctx_id, flags))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_u64_a)
  end

  pub def live_stream_destroy!(ctx_id: UInt64, stream_id: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_stream_handle_req(op.OP_CUDA_STREAM_DESTROY, ctx_id, stream_id))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_stream_synchronize!(ctx_id: UInt64, stream_id: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_stream_handle_req(op.OP_CUDA_STREAM_SYNCHRONIZE, ctx_id, stream_id))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_stream_wait_event!(ctx_id: UInt64, stream_id: UInt64, event_id: UInt64, flags: UInt32) -> UInt32
    call_cuda_async!(rpc.encode_stream_wait_event_req(ctx_id, stream_id, event_id, flags))
  end

  pub def live_stream_query!(ctx_id: UInt64, stream_id: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_stream_handle_req(op.OP_CUDA_STREAM_QUERY, ctx_id, stream_id))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_event_create!(ctx_id: UInt64, flags: UInt32) -> Result[UInt64, UInt32]
    r = try call_cuda_rpc!(rpc.encode_event_create_req(ctx_id, flags))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_u64_a)
  end

  pub def live_event_destroy!(ctx_id: UInt64, event_id: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_event_handle_req(op.OP_CUDA_EVENT_DESTROY, ctx_id, event_id))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_event_record!(ctx_id: UInt64, event_id: UInt64, stream_id: UInt64) -> UInt32
    call_cuda_async!(rpc.encode_event_record_req(ctx_id, event_id, stream_id))
  end

  pub def live_event_synchronize!(ctx_id: UInt64, event_id: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_event_handle_req(op.OP_CUDA_EVENT_SYNCHRONIZE, ctx_id, event_id))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_event_query!(ctx_id: UInt64, event_id: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_event_handle_req(op.OP_CUDA_EVENT_QUERY, ctx_id, event_id))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_event_elapsed_time!(ctx_id: UInt64, start_event_id: UInt64, end_event_id: UInt64) -> Result[UInt32, UInt32]
    r = try call_cuda_rpc!(rpc.encode_event_elapsed_time_req(ctx_id, start_event_id, end_event_id))
    return Err(r.cu_result) if r.cu_result != cc.CUDA_SUCCESS
    Ok(r.val_f32_bits)
  end

  # Reconstructs a live TCP `CudaTransportClient` from an already-authenticated socket fd.
  pub def from_raw_tcp_fd(fd: Int32, next_seq_id: UInt64, active_features: UInt64) -> CudaTransportClient
    CudaTransportClient.new(
      kind: TRANSPORT_TCP,
      tcp_stream: Some(net.TcpStream.new(fd: fd)),
      broker_stream: None,
      shm_session: None,
      queue_channel: None,
      raw_shm: None,
      shm_rx_scratch_addr: 0_u64,
      shm_rx_scratch_cap: 0_u64,
      next_seq_id: next_seq_id,
      max_transfer_bytes: DEFAULT_TCP_MAX_CHUNK_BYTES,
      active_features: active_features
    )
  end

  # Reconstructs a non-owning SHM `CudaTransportClient` borrowing a persistent `CudaShmRawTransport`.
  pub def from_raw_shm(raw: CudaShmRawTransport, next_seq_id: UInt64) -> CudaTransportClient
    CudaTransportClient.from_raw_shm_with_scratch(raw, next_seq_id, 0_u64, 0_u64)
  end

  pub def from_raw_shm_with_scratch(
    raw: CudaShmRawTransport,
    next_seq_id: UInt64,
    scratch_addr: UInt64,
    scratch_cap: UInt64
  ) -> CudaTransportClient
    CudaTransportClient.new(
      kind: TRANSPORT_SHM,
      tcp_stream: None,
      broker_stream: None,
      shm_session: None,
      queue_channel: None,
      raw_shm: Some(raw),
      shm_rx_scratch_addr: scratch_addr,
      shm_rx_scratch_cap: scratch_cap,
      next_seq_id: next_seq_id,
      max_transfer_bytes: cuda_shm_max_chunk_bytes(raw),
      active_features: raw.active_features
    )
  end

  # Detaches ownership of the TCP socket fd without closing it on Drop.
  pub def into_raw_tcp_fd! -> Int32
    fd = match @tcp_stream
      when Some(s) then
        mut st = s
        st.into_raw_fd!
      when None    then -1_i32
    end
    @tcp_stream = None
    @raw_shm = None
    @kind = TRANSPORT_DISCONNECTED
    fd
  end

  pub def close!
    @queue_channel = None
    @shm_session = None
    @raw_shm = None
    if s = @tcp_stream
      s.close!
    end
    @tcp_stream = None
    if bs = @broker_stream
      bs.close!
    end
    @broker_stream = None
    @kind = TRANSPORT_DISCONNECTED
  end
end
