# Helios Vulkan ICD — Live SHM Broker (BulkArena + BSS Scratch) & TCP Stream Transport
# Owns:    ShmRawTransport, VkTcpTransport, adaptive 3-phase spin-wait, single-copy async flush
# Flow:    cdylib_vk_state & VkLiveSession -> transport -> helios-shm / TCP -> helios-host
# Failure: returns descriptive Err(String) on timeout, CRC mismatch, or disconnect
# Debug:   HELIOS_DEBUG=rpc,shm (verified by tests/cdylib_vk_test.dm & tests/transport_abi_test.dm)

module HeliosVkIcdTransport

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

const VK_SHM_PROT_RW: Int32 = 3_i32
const VK_SHM_MAP_SHARED: Int32 = 1_i32
const SHM_PKT_HDR_SIZE: UInt64 = 32_u64
const VK_READ_HDR_SIZE: UInt64 = 8_u64
const VK_READ_OFF_LEN: UInt64 = 4_u64

def broker_status_name(status: UInt32) -> StrView
  if status == ga_proto.BROKER_STATUS_GRANTED then "GRANTED"
  elsif status == ga_proto.BROKER_STATUS_OVERFLOW_VSOCK then "OVERFLOW_VSOCK"
  else "DENIED"
  end
end

def broker_chunk_status_name(status: UInt32) -> StrView
  if status == ga_proto.BROKER_CHUNK_STATUS_GRANTED then "CHUNK_GRANTED"
  elsif status == ga_proto.BROKER_CHUNK_STATUS_EXHAUSTED then "CHUNK_EXHAUSTED"
  else "UNKNOWN_CHUNK_STATUS"
  end
end

extern_spec("libc")
  def vk_tr_mmap(addr: RawPtr, len: Size, prot: Int32, flags: Int32, fd: Int32, offset: Int64) -> RawPtr as "mmap"
  def vk_tr_munmap(addr: RawPtr, len: Size) -> Int32 as "munmap"
  def vk_tr_dup(fd: Int32) -> Int32 as "dup"
  def vk_tr_close(fd: Int32) -> Int32 as "close"
end

pub const TRANSPORT_DISCONNECTED: UInt32 = 0_u32
pub const TRANSPORT_SHM_LEASED: UInt32 = 1_u32
pub const TRANSPORT_OVERFLOW_VSOCK: UInt32 = 2_u32
pub const TRANSPORT_TCP_STREAM: UInt32 = 3_u32

pub const DEFAULT_VK_TCP_HOST: StrView = "127.0.0.1"
pub const DEFAULT_VK_TCP_PORT: Int64 = 9456
pub const DEFAULT_VK_TCP_TIMEOUT_MS: Int64 = 15000
pub const DEFAULT_VK_BROKER_SOCKET: StrView = "/run/helios/guest-broker.sock"

pub struct ChunkLeaseGrant
  slab_id: UInt16
  chunk_count: UInt16
  base_offset: UInt32
  size_bytes: UInt64
end

pub struct HostPortParsed
  host: String
  port: Int64
end

pub def parse_host_port(addr: StrView) -> Result[HostPortParsed, String]
  return Err("empty host:port address") if addr.empty?
  colon: Int64 = -1
  i = addr.size - 1
  while i >= 0
    if addr.byte_at(i) == 58_u8
      colon = i
      break
    end
    i -= 1
  end
  return Err("missing ':' separator in #{addr}") if colon <= 0 || colon + 1 >= addr.size
  host = addr.slice(0, colon)
  port_s = addr.slice(colon + 1, addr.size)
  mut port: Int64 = 0
  for k in 0...port_s.size
    b = port_s.byte_at(k)
    return Err("invalid port digit in #{addr}") if b < 48_u8 || b > 57_u8
    port = port * 10 + (b - 48_u8).to_i64
    return Err("port out of range in #{addr}") if port > 65535
  end
  return Err("port must be >= 1 in #{addr}") if port <= 0
  Ok(HostPortParsed.new(host: host.to_string, port: port))
end

# Encodes an authenticated `OP_CTRL_AUTH_HELLO` stream frame (HMAC-SHA256 + CRC32C)
# wire-compatible with live `helios-host` `StreamRunner`.
pub def encode_vk_auth_hello_frame(
  secret: StrView,
  vm_id: StrView,
  jti: StrView,
  expires_unix_s: UInt64,
  seq_id: UInt64
) -> Result[Array[UInt8], String]
  sig_hex = pauth.sign_auth_ticket(secret.as_bytes, vm_id, jti, expires_unix_s)
  req_feats = op.FEAT_COHERENT_SHM | op.FEAT_TIMELINE_SLOTS | op.FEAT_BULK_ARENA | op.FEAT_ZERO_COPY_PRESENT
  hello = pauth.AuthHelloReq.new(
    client_kind: pauth.ClientKind::GpuGuest,
    protocol_version: op.HELIOS_PROTO_VERSION,
    vm_id: vm_id.to_string,
    jti: jti.to_string,
    expires_unix_s: expires_unix_s,
    ticket_hmac_hex: sig_hex,
    requested_features: req_feats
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

# Decompresses a `FLAG_COMPRESSED` (0x0020) Helios LZ4-block stream payload (4-byte LE
# uncompressed length prefix + LZ4 block), matching `helios-proto/src/vulkan/stream_compress.rs`.
pub def decompress_lz4_stream_payload(src: Bytes, max_uncompressed: UInt64) -> Result[Array[UInt8], String]
  return Err("lz4 payload shorter than 4 bytes") if src.size < 4_u64
  expected_len = endian.read_le_u32(src, 0_u64).to_u64
  return Err("lz4 uncompressed length #{expected_len} exceeds cap #{max_uncompressed}") if expected_len > max_uncompressed
  mut out = Array[UInt8].with_capacity(expected_len.to_size)
  pos: UInt64 = 4_u64
  src_len = src.size.to_u64
  while pos < src_len
    token = src.byte_at(pos.to_size)
    pos += 1_u64
    mut lit_len = (token >> 4_u8).to_u64
    if lit_len == 15_u64
      while true
        return Err("lz4 truncated literal ext length") if pos >= src_len
        b = src.byte_at(pos.to_size)
        pos += 1_u64
        lit_len += b.to_u64
        return Err("lz4 literal length overflow") if lit_len > expected_len
        break if b != 255_u8
      end
    end
    return Err("lz4 literals out of bounds") if lit_len > src_len - pos
    return Err("lz4 literal output overflow") if out.size.to_u64 + lit_len > expected_len
    if lit_len > 0_u64
      out.extend_bytes!(src.slice(pos.to_size, (pos + lit_len).to_size))
    end
    pos += lit_len
    break if pos == src_len
    return Err("lz4 truncated match offset") if pos + 2_u64 > src_len
    off = src.byte_at(pos.to_size).to_u64 | (src.byte_at((pos + 1_u64).to_size).to_u64 << 8_u64)
    pos += 2_u64
    return Err("lz4 invalid match offset #{off}") if off == 0_u64 || off > out.size.to_u64
    mut match_len = (token & 0x0F_u8).to_u64 + 4_u64
    if (token & 0x0F_u8) == 15_u8
      while true
        return Err("lz4 truncated match ext length") if pos >= src_len
        b = src.byte_at(pos.to_size)
        pos += 1_u64
        match_len += b.to_u64
        return Err("lz4 match length overflow") if match_len > expected_len
        break if b != 255_u8
      end
    end
    return Err("lz4 match output overflow") if out.size.to_u64 + match_len > expected_len
    start = out.size.to_u64 - off
    for mi in 0...match_len.to_i64
      out.push!(out[(start + mi.to_u64).to_size])
    end
  end
  return Err("lz4 decoded length #{out.size} != expected #{expected_len}") if out.size.to_u64 != expected_len
  Ok(out)
end

def read_tcp_stream_frame!(stream: net.TcpStream, max_packet_len: UInt32) -> Result[Array[UInt8], String]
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

# ============================================================================
# 1. Guest-Agent SHM Broker Client (`SCM_RIGHTS` + `GuestQueueChannel`)
# ============================================================================

pub struct BrokerClientSession
  kind: UInt32
  broker_stream: Option[net.UnixStream]
  shm_session: Option[shm_reg.ShmGuestSession]
  queue_start: UInt32
  queue_count: UInt32
  slab_start: UInt32
  slab_count: UInt32
  shm_len: UInt64
  next_req_id: UInt16
  queue_channel: Option[shm_reg.GuestQueueChannel]
end

impl BrokerClientSession
  pub def connect(socket_path: StrView) -> Result[BrokerClientSession, String]
    stream = match net.UnixStream.connect(socket_path)
      when Ok(s)  then s
      when Err(e) then return Err("unix connect failed: #{e.message}")
    end

    recv = match ga_unix.recv_lease_reply(stream.fd)
      when Ok(r)  then r
      when Err(e) then return Err("recv_lease_reply failed: #{e}")
    end

    reply = recv.reply
    if !reply.valid_magic?
      if fd = recv.fd
        ga_unix.close_raw_fd(fd)
      end
      return Err("invalid broker lease reply magic")
    end

    if reply.status == ga_proto.BROKER_STATUS_OVERFLOW_VSOCK
      if fd = recv.fd
        ga_unix.close_raw_fd(fd)
      end
      return Ok(BrokerClientSession.new(
        kind: TRANSPORT_OVERFLOW_VSOCK,
        broker_stream: Some(stream),
        shm_session: None,
        queue_start: 0_u32,
        queue_count: 0_u32,
        slab_start: ga_proto.BROKER_ONDEMAND_SLAB_MARKER,
        slab_count: 0_u32,
        shm_len: 0_u64,
        next_req_id: 1_u16,
        queue_channel: None
      ))
    end

    if reply.status != ga_proto.BROKER_STATUS_GRANTED
      if fd = recv.fd
        ga_unix.close_raw_fd(fd)
      end
      return Err("broker lease failed: #{broker_status_name(reply.status)} (#{reply.status})")
    end

    bar2_fd = match recv.fd
      when Some(f) then f
      when None    then return Err("broker lease GRANTED but missing SCM_RIGHTS BAR2 fd")
    end

    region = match shm_reg.ShmRegion.from_raw_fd(bar2_fd, reply.shm_len)
      when Ok(r)  then r
      when Err(_) then
        ga_unix.close_raw_fd(bar2_fd)
        return Err("ShmRegion.from_raw_fd failed")
    end

    mut sess = match shm_reg.ShmGuestSession.attach_existing(take region)
      when Ok(s)  then s
      when Err(_) then return Err("ShmGuestSession.attach_existing failed")
    end

    qch = match sess.take_queue_channel!(reply.queue_start)
      when Ok(ch) then ch
      when Err(_) then return Err("take_queue_channel failed for leased queue #{reply.queue_start}")
    end

    Ok(BrokerClientSession.new(
      kind: TRANSPORT_SHM_LEASED,
      broker_stream: Some(stream),
      shm_session: Some(sess),
      queue_start: reply.queue_start,
      queue_count: reply.queue_count,
      slab_start: reply.slab_start,
      slab_count: reply.slab_count,
      shm_len: reply.shm_len,
      next_req_id: 1_u16,
      queue_channel: Some(qch)
    ))
  end

  pub def kind -> UInt32 = @kind
  pub def is_shm? -> Bool = @kind == TRANSPORT_SHM_LEASED
  pub def is_overflow_vsock? -> Bool = @kind == TRANSPORT_OVERFLOW_VSOCK
  pub def queue_start -> UInt32 = @queue_start
  pub def queue_count -> UInt32 = @queue_count
  pub def shm_len -> UInt64 = @shm_len

  pub def request_chunk!(min_bytes: UInt64) -> Result[ChunkLeaseGrant, String]
    return Err("not connected on SHM transport") if @kind != TRANSPORT_SHM_LEASED
    fd = match @broker_stream
      when Some(s) then s.fd
      when None    then return Err("broker socket closed")
    end
    req_id = @next_req_id
    @next_req_id = if @next_req_id == 65535_u16 then 1_u16 else @next_req_id + 1_u16 end
    clamped_bytes = if min_bytes > 0xFFFFFFFF_u64 then 0xFFFFFFFF_u32 else min_bytes.to_u32 end
    req = ga_proto.BrokerChunkReq.acquire(clamped_bytes, req_id)
    if !ga_unix.write_all_16(fd, req.to_le_bytes)
      return Err("failed to write chunk acquire RPC")
    end
    resp_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    rc = ga_unix.read_exact_16(fd, mut resp_buf)
    if rc != 1_i32
      return Err("failed to read chunk acquire reply")
    end
    resp = ga_proto.BrokerChunkResp.from_le_bytes(resp_buf)
    if !resp.valid_magic? || resp.req_id != req_id
      return Err("invalid chunk acquire reply header")
    end
    if resp.status != ga_proto.BROKER_CHUNK_STATUS_GRANTED
      return Err("broker chunk acquire denied: #{broker_chunk_status_name(resp.status)} (#{resp.status})")
    end
    Ok(ChunkLeaseGrant.new(
      slab_id: resp.slab_id,
      chunk_count: resp.chunk_count,
      base_offset: resp.base_offset,
      size_bytes: resp.chunk_count.to_u64 * ga_proto.SUB_SLAB_CHUNK_SIZE
    ))
  end

  pub def release_chunk!(slab_id: UInt16, chunk_count: UInt16, base_offset: UInt32) -> Result[Unit, String]
    return Err("not connected on SHM transport") if @kind != TRANSPORT_SHM_LEASED
    fd = match @broker_stream
      when Some(s) then s.fd
      when None    then return Err("broker socket closed")
    end
    req_id = @next_req_id
    @next_req_id = if @next_req_id == 65535_u16 then 1_u16 else @next_req_id + 1_u16 end
    req = ga_proto.BrokerChunkReq.release(slab_id, chunk_count, base_offset, req_id)
    if !ga_unix.write_all_16(fd, req.to_le_bytes)
      return Err("failed to write chunk release RPC")
    end
    resp_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    rc = ga_unix.read_exact_16(fd, mut resp_buf)
    if rc != 1_i32
      return Err("failed to read chunk release reply")
    end
    resp = ga_proto.BrokerChunkResp.from_le_bytes(resp_buf)
    if !resp.valid_magic? || resp.req_id != req_id || resp.status != ga_proto.BROKER_CHUNK_STATUS_GRANTED
      return Err("broker chunk release failed: #{broker_chunk_status_name(resp.status)} (#{resp.status})")
    end
    Ok(Unit)
  end

  pub def send_ring_packet!(opcode: UInt16, seq: UInt64, context_id: UInt64, payload: Bytes) -> Result[Bool, String]
    return Err("no SHM queue channel") if @kind != TRANSPORT_SHM_LEASED
    mut ch = match @queue_channel
      when Some(c) then c
      when None    then return Err("queue channel already closed")
    end
    res = shm_reg.ring_try_push_bytes!(mut ch.cmd_tx, opcode, 0_u16, seq, context_id, payload)
    @queue_channel = Some(ch)
    match res
      when Ok(pushed) then Ok(pushed)
      when Err(_)     then Err("SHM ring push_inline failed")
    end
  end

  pub def poll_ring_reply!(mut out_buf: Array[UInt8]) -> Result[Option[shm_layout.HeliosPacketHeader], String]
    return Ok(None) if @kind != TRANSPORT_SHM_LEASED
    mut ch = match @queue_channel
      when Some(c) then c
      when None    then return Ok(None)
    end
    res = shm_reg.ring_try_pop_array!(mut ch.comp_rx, mut out_buf)
    @queue_channel = Some(ch)
    match res
      when Ok(opt) then Ok(opt)
      when Err(_)  then Err("SHM ring try_pop fault")
    end
  end

  pub def close!
    @queue_channel = None
    @shm_session = None
    if s = @broker_stream
      s.close!
    end
    @broker_stream = None
    @kind = TRANSPORT_DISCONNECTED
  end
end

# ============================================================================
# 1b. Persistent Raw-Descriptor SHM Transport (Zero-Leak Cdylib Global State)
# ============================================================================

pub struct ShmRawTransport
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
  coh_heap_off: UInt64
  coh_heap_sz: UInt64
  slab_size: UInt64
  slab_count: UInt32
  active_features: UInt64
end

pub def resolve_broker_socket_from_env -> Option[String]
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
      when None    then Some(DEFAULT_VK_BROKER_SOCKET.to_string)
    end
  end
  if s = explicit_sock
    return Some(s)
  end
  # Auto mode: when HELIOS_HOST_ADDR is unset, default to guest-agent SHM broker.
  has_host_addr = match os.env("HELIOS_HOST_ADDR")
    when Some(a) then !a.empty?
    when None    then false
  end
  if has_host_addr
    None
  else
    Some(DEFAULT_VK_BROKER_SOCKET.to_string)
  end
end

def close_mapped_shm_fd!(base_ptr: RawPtr, shm_len: UInt64, bar2_fd: Int32)
  trusted(reason: "munmap & close SHM BAR2 fd on connect error") do
    _ = libc.vk_tr_munmap(base_ptr, shm_len.to_size)
    _ = libc.vk_tr_close(bar2_fd)
  end
end

def parse_mapped_raw_shm(
  base_ptr: RawPtr, base_u64: UInt64, shm_len: UInt64, qid: UInt32, bar2_fd: Int32, dup_broker_fd: Int32
) -> Result[ShmRawTransport, String]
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
  coh_heap_off = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, shm_c.SB_OFF_COHERENT_HEAP_OFFSET.to_i64))
  coh_heap_sz = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, shm_c.SB_OFF_COHERENT_HEAP_SIZE.to_i64))
  ss = shm_geom.compute_super_slab_geometry(coh_heap_sz)
  Ok(ShmRawTransport.new(
    broker_fd: dup_broker_fd, shm_fd: bar2_fd, shm_base: base_u64, shm_len: shm_len,
    queue_id: qid, max_inline: max_inline, qt_off: qt_off, cmd_off: cmd_off, cmd_cap: cmd_cap,
    comp_off: comp_off, comp_cap: comp_cap, ba_off: ba_off, ba_sz: ba_sz,
    g2h_off: g2h_off, g2h_cap: g2h_cap, h2g_off: h2g_off, h2g_cap: h2g_cap,
    coh_heap_off: coh_heap_off, coh_heap_sz: coh_heap_sz,
    slab_size: ss.slab_size, slab_count: ss.slab_count,
    active_features: sb.load_active_features
  ))
end

pub def connect_raw_shm(socket_path: StrView) -> Result[ShmRawTransport, String]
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
    when None    then stream.close!; return Err("broker lease GRANTED without SCM_RIGHTS fd")
  end
  shm_len = reply.shm_len
  if shm_len < shm_c.PAGE_SIZE * 4_u64 || (shm_len % shm_c.PAGE_SIZE) != 0_u64
    ga_unix.close_raw_fd(bar2_fd); stream.close!
    return Err("invalid SHM region length #{shm_len}")
  end
  base_ptr = trusted(reason: "mmap SCM_RIGHTS SHM BAR2 fd for persistent cdylib queue access") do
    libc.vk_tr_mmap(Ffi.null, shm_len.to_size, VK_SHM_PROT_RW, VK_SHM_MAP_SHARED, bar2_fd, 0)
  end
  base_u64 = ffi.ptr_to_u64(base_ptr)
  if base_u64 == 0_u64 || base_u64 == 0xFFFFFFFFFFFFFFFF_u64
    ga_unix.close_raw_fd(bar2_fd); stream.close!
    return Err("mmap SHM BAR2 fd failed")
  end
  if Mem.volatile_read_u32(base_ptr) != shm_c.HELIOS_SHM_MAGIC_U32
    close_mapped_shm_fd!(base_ptr, shm_len, bar2_fd); stream.close!
    return Err("bad SHM superblock magic (expected HLOS)")
  end
  hst = shm_layout.SuperblockView.from_addr(base_u64).load_host_state
  if hst != shm_c.HOST_STATE_ACTIVE && hst != shm_c.HOST_STATE_READY
    close_mapped_shm_fd!(base_ptr, shm_len, bar2_fd); stream.close!
    return Err("SHM host_state=#{hst} not ACTIVE/READY")
  end
  q_count = Mem.volatile_read_u32(Ffi.ptr_add(base_ptr, shm_c.SB_OFF_QUEUE_COUNT.to_i64))
  qid = reply.queue_start
  if q_count == 0_u32 || qid >= q_count
    close_mapped_shm_fd!(base_ptr, shm_len, bar2_fd); stream.close!
    return Err("leased queue_id=#{qid} >= queue_count=#{q_count}")
  end
  dup_broker_fd = trusted(reason: "dup broker unix socket fd to keep guest-agent lease alive") do
    libc.vk_tr_dup(stream.fd)
  end
  stream.close!
  if dup_broker_fd < 0_i32
    close_mapped_shm_fd!(base_ptr, shm_len, bar2_fd)
    return Err("dup(broker_fd) failed")
  end
  parse_mapped_raw_shm(base_ptr, base_u64, shm_len, qid, bar2_fd, dup_broker_fd)
end

pub def connect_raw_shm_from_env -> Result[ShmRawTransport, String]
  sock = match resolve_broker_socket_from_env
    when Some(s) then s
    when None    then return Err("SHM broker disabled by environment")
  end
  connect_raw_shm(sock)
end

def vk_shm_adaptive_wait_step(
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
  # Phase 2: 16 short yields before progressive sleep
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

# On-demand 16-byte COHERENT_SHM super-slab chunk lease acquire over raw broker Unix fd.
pub def raw_shm_request_chunk!(
  raw: ShmRawTransport,
  req_id: UInt16,
  min_bytes: UInt64
) -> Result[ChunkLeaseGrant, String]
  return Err("SHM broker fd not open") if raw.broker_fd < 0_i32
  clamped = if min_bytes > 0xFFFFFFFF_u64 then 0xFFFFFFFF_u32 else min_bytes.to_u32 end
  req = ga_proto.BrokerChunkReq.acquire(clamped, req_id)
  return Err("failed to write raw chunk acquire RPC") if !ga_unix.write_all_16(raw.broker_fd, req.to_le_bytes)
  resp_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  return Err("failed to read raw chunk acquire reply") if ga_unix.read_exact_16(raw.broker_fd, mut resp_buf) != 1_i32
  resp = ga_proto.BrokerChunkResp.from_le_bytes(resp_buf)
  return Err("invalid raw chunk acquire reply") if !resp.valid_magic? || resp.req_id != req_id
  return Err("raw chunk acquire denied: #{broker_chunk_status_name(resp.status)} (#{resp.status})") if resp.status != ga_proto.BROKER_CHUNK_STATUS_GRANTED
  Ok(ChunkLeaseGrant.new(
    slab_id: resp.slab_id,
    chunk_count: resp.chunk_count,
    base_offset: resp.base_offset,
    size_bytes: resp.chunk_count.to_u64 * ga_proto.SUB_SLAB_CHUNK_SIZE
  ))
end

# On-demand 16-byte COHERENT_SHM super-slab chunk release over raw broker Unix fd.
pub def raw_shm_release_chunk!(
  raw: ShmRawTransport,
  req_id: UInt16,
  slab_id: UInt16,
  chunk_count: UInt16,
  base_offset: UInt32
) -> Result[Unit, String]
  return Err("SHM broker fd not open") if raw.broker_fd < 0_i32
  req = ga_proto.BrokerChunkReq.release(slab_id, chunk_count, base_offset, req_id)
  return Err("failed to write raw chunk release RPC") if !ga_unix.write_all_16(raw.broker_fd, req.to_le_bytes)
  resp_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  return Err("failed to read raw chunk release reply") if ga_unix.read_exact_16(raw.broker_fd, mut resp_buf) != 1_i32
  resp = ga_proto.BrokerChunkResp.from_le_bytes(resp_buf)
  return Err("raw chunk release failed") if !resp.valid_magic? || resp.req_id != req_id || resp.status != ga_proto.BROKER_CHUNK_STATUS_GRANTED
  Ok(Unit)
end

# Fire-and-forget async SHM push (NO `FLAG_SYNC_REPLY`, zero completion wait).
pub def raw_shm_send_async!(
  raw: ShmRawTransport,
  opcode: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload: Bytes
) -> Result[Unit, String]
  return Err("SHM transport not mapped") if raw.shm_base == 0_u64 || raw.shm_len == 0_u64
  ctrl = raw.shm_base + raw.qt_off + raw.queue_id.to_u64 * shm_c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  db_cfg = shm_db.DoorbellConfig.for_guest_session(shm_db.DoorbellMode.from_raw(0_u32), 200000_u64)
  mut cmd_tx = match shm_ring.RingProducer.create(
    ctrl,
    raw.shm_base + raw.cmd_off,
    raw.cmd_cap,
    raw.max_inline,
    raw.queue_id,
    shm_ring.RingDirection::Cmd,
    db_cfg,
    shm_db.DoorbellKicker.disabled
  )
    when Ok(p)  then p
    when Err(_) then return Err("SHM RingProducer.create failed")
  end
  inline_max = if raw.max_inline > 32_u32 then raw.max_inline.to_u64 - 32_u64 else 0_u64 end
  if payload.size <= inline_max
    match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, opcode, 0_u16, seq_id, context_id, payload, true, 15000000000_u64)
      when Ok(_)  then Ok(Unit)
      when Err(_) then Err("SHM async inline cmd push failed")
    end
  else
    return Err("payload exceeds inline cap without BulkArena") if raw.ba_sz == 0_u64 || raw.g2h_cap == 0_u64
    q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
    mut btx = match shm_arena.BulkArenaProducer.create(q_ctrl + shm_c.BQC_OFF_G2H, raw.shm_base + raw.g2h_off, raw.g2h_cap)
      when Ok(p)  then p
      when Err(_) then return Err("SHM BulkArenaProducer.create failed")
    end
    bref = match shm_reg.arena_write_blocking_bytes!(mut btx, payload, true, 15000000000_u64)
      when Ok(r)  then r
      when Err(_) then return Err("SHM BulkArena G2H async write failed")
    end
    ref_fixed = op.encode_bulk_ref(bref)
    mut ref_arr = Array[UInt8].with_capacity(16_u64)
    ref_arr.resize!(16_u64)
    trusted(reason: "copy 16-byte BulkArenaRef into ref_arr for async Vulkan send") do
      ffi.memmove!(ref_arr.as_mut_ptr, Mem.addr_of(ref_fixed), 16_u64)
    end
    match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, opcode, op.FLAG_BULK_REF, seq_id, context_id, ref_arr.as_bytes, true, 15000000000_u64)
      when Ok(_)  then Ok(Unit)
      when Err(_) then Err("SHM async bulk-ref cmd push failed")
    end
  end
end

# Single-copy async SHM send writing `header` + `payload_ptr[0..payload_len]` straight into BulkArena.
pub def raw_shm_send_header_and_raw_async!(
  raw: ShmRawTransport,
  opcode: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  header: Bytes,
  payload_ptr: RawPtr,
  payload_len: UInt64
) -> Result[Unit, String]
  return Err("SHM transport not mapped") if raw.shm_base == 0_u64 || raw.shm_len == 0_u64
  ctrl = raw.shm_base + raw.qt_off + raw.queue_id.to_u64 * shm_c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  db_cfg = shm_db.DoorbellConfig.for_guest_session(shm_db.DoorbellMode.from_raw(0_u32), 200000_u64)
  mut cmd_tx = match shm_ring.RingProducer.create(
    ctrl,
    raw.shm_base + raw.cmd_off,
    raw.cmd_cap,
    raw.max_inline,
    raw.queue_id,
    shm_ring.RingDirection::Cmd,
    db_cfg,
    shm_db.DoorbellKicker.disabled
  )
    when Ok(p)  then p
    when Err(_) then return Err("SHM RingProducer.create failed")
  end
  inline_max = if raw.max_inline > 32_u32 then raw.max_inline.to_u64 - 32_u64 else 0_u64 end
  total = header.size + payload_len
  if total <= inline_max
    mut inline_pkt = Array[UInt8].with_capacity(total.to_size)
    if header.size > 0_u64
      inline_pkt.extend_bytes!(header)
    end
    if payload_len > 0_u64
      old_len = inline_pkt.size
      inline_pkt.resize!(old_len + payload_len.to_size)
      trusted(reason: "copy inline Vulkan range payload from mapped shadow ptr") do
        ffi.memmove!(Ffi.ptr_add(inline_pkt.as_mut_ptr, old_len.to_i64), payload_ptr, payload_len)
      end
    end
    match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, opcode, 0_u16, seq_id, context_id, inline_pkt.as_bytes, true, 15000000000_u64)
      when Ok(_)  then Ok(Unit)
      when Err(_) then Err("SHM async inline header+raw push failed")
    end
  else
    return Err("header+raw exceeds inline cap without BulkArena") if raw.ba_sz == 0_u64 || raw.g2h_cap == 0_u64
    q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
    mut btx = match shm_arena.BulkArenaProducer.create(q_ctrl + shm_c.BQC_OFF_G2H, raw.shm_base + raw.g2h_off, raw.g2h_cap)
      when Ok(p)  then p
      when Err(_) then return Err("SHM BulkArenaProducer.create failed")
    end
    bref = match shm_reg.arena_write_header_and_raw_blocking!(mut btx, header, payload_ptr, payload_len, true, 15000000000_u64)
      when Ok(r)  then r
      when Err(_) then return Err("SHM BulkArena G2H header+raw write failed")
    end
    ref_fixed = op.encode_bulk_ref(bref)
    mut ref_arr = Array[UInt8].with_capacity(16_u64)
    ref_arr.resize!(16_u64)
    trusted(reason: "copy 16-byte BulkArenaRef for single-copy Vulkan flush") do
      ffi.memmove!(ref_arr.as_mut_ptr, Mem.addr_of(ref_fixed), 16_u64)
    end
    match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, opcode, op.FLAG_BULK_REF, seq_id, context_id, ref_arr.as_bytes, true, 15000000000_u64)
      when Ok(_)  then Ok(Unit)
      when Err(_) then Err("SHM async bulk-ref header+raw push failed")
    end
  end
end

def shm_push_sync_request!(
  raw: ShmRawTransport,
  mut cmd_tx: shm_ring.RingProducer,
  opcode: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload: Bytes
) -> Result[Unit, String]
  inline_max_payload = if raw.max_inline > SHM_PKT_HDR_SIZE.to_u32 then raw.max_inline.to_u64 - SHM_PKT_HDR_SIZE else 0_u64 end
  if payload.size <= inline_max_payload
    match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, opcode, op.FLAG_SYNC_REPLY, seq_id, context_id, payload, true, 15000000000_u64)
      when Ok(_)  then return Ok(Unit)
      when Err(_) then return Err("SHM inline cmd push failed for #{dt.opcode_name(opcode)}")
    end
  end
  return Err("payload exceeds inline cap without BulkArena") if raw.ba_sz == 0_u64 || raw.g2h_cap == 0_u64
  q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
  mut btx = match shm_arena.BulkArenaProducer.create(q_ctrl + shm_c.BQC_OFF_G2H, raw.shm_base + raw.g2h_off, raw.g2h_cap)
    when Ok(p)  then p
    when Err(_) then return Err("SHM BulkArenaProducer.create failed")
  end
  bref = match shm_reg.arena_write_blocking_bytes!(mut btx, payload, true, 15000000000_u64)
    when Ok(r)  then r
    when Err(_) then return Err("SHM BulkArena G2H write failed")
  end
  ref_fixed = op.encode_bulk_ref(bref)
  mut ref_arr = Array[UInt8].with_capacity(16_u64)
  ref_arr.resize!(16_u64)
  trusted(reason: "copy 16-byte BulkArenaRef into ref_arr") do
    ffi.memmove!(ref_arr.as_mut_ptr, Mem.addr_of(ref_fixed), 16_u64)
  end
  match shm_reg.ring_push_blocking_bytes!(
    mut cmd_tx, opcode, op.FLAG_SYNC_REPLY | op.FLAG_BULK_REF, seq_id, context_id, ref_arr.as_bytes, true, 15000000000_u64
  )
    when Ok(_)  then Ok(Unit)
    when Err(_) then Err("SHM bulk-ref cmd push failed for #{dt.opcode_name(opcode)}")
  end
end

def shm_decode_reply_payload!(
  raw: ShmRawTransport, opcode: UInt16, flags: UInt16, plen: UInt64, rx_addr: UInt64, rx_cap: UInt64
) -> Result[Array[UInt8], String]
  return Err("SHM reply exceeds rx buffer") if SHM_PKT_HDR_SIZE + plen > rx_cap
  mut rep_arr = Array[UInt8].new
  if (flags & op.FLAG_BULK_REF) != 0_u16
    return Err("SHM reply FLAG_BULK_REF without H2G BulkArena") if raw.ba_sz == 0_u64 || raw.h2g_cap == 0_u64
    mut bref_arr = Array[UInt8].with_capacity(plen.to_size)
    bref_arr.resize!(plen.to_size)
    trusted(reason: "copy 16-byte BulkArenaRef from rx scratch") do
      ffi.memmove!(bref_arr.as_mut_ptr, ffi.u64_to_ptr(rx_addr + SHM_PKT_HDR_SIZE), plen)
    end
    bref = match op.decode_bulk_ref(bref_arr.as_bytes)
      when Some(r) then r
      when None    then return Err("SHM reply invalid BulkArenaRef")
    end
    q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
    mut brx = match shm_arena.BulkArenaConsumer.create(q_ctrl + shm_c.BQC_OFF_H2G, raw.shm_base + raw.h2g_off, raw.h2g_cap)
      when Ok(c)  then c
      when Err(_) then return Err("SHM BulkArenaConsumer.create failed")
    end
    match shm_reg.arena_read_copy_out_array!(mut brx, bref, mut rep_arr)
      when Ok(_)  then
      when Err(_) then return Err("SHM BulkArena H2G read failed")
    end
  elsif plen > 0_u64
    rep_arr.resize!(plen.to_size)
    trusted(reason: "copy inline SHM reply payload from reusable scratch") do
      ffi.memmove!(rep_arr.as_mut_ptr, ffi.u64_to_ptr(rx_addr + SHM_PKT_HDR_SIZE), plen)
    end
  end
  if (flags & op.FLAG_ERROR) != 0_u16
    return Err("SHM host returned FLAG_ERROR for #{dt.opcode_name(opcode)} (#{opcode})")
  end
  if (flags & op.FLAG_COMPRESSED) != 0_u16
    return decompress_lz4_stream_payload(rep_arr.as_bytes, pstream.DEFAULT_POST_AUTH_LIMIT.to_u64)
  end
  Ok(rep_arr)
end

pub def raw_shm_call_rpc_into_scratch!(
  raw: ShmRawTransport,
  opcode: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload: Bytes,
  scratch_addr: UInt64,
  scratch_cap: UInt64
) -> Result[Array[UInt8], String]
  return Err("SHM transport not mapped") if raw.shm_base == 0_u64 || raw.shm_len == 0_u64
  ctrl = raw.shm_base + raw.qt_off + raw.queue_id.to_u64 * shm_c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  db_cfg = shm_db.DoorbellConfig.for_guest_session(shm_db.DoorbellMode.from_raw(0_u32), 200000_u64)
  mut cmd_tx = match shm_ring.RingProducer.create(
    ctrl, raw.shm_base + raw.cmd_off, raw.cmd_cap, raw.max_inline,
    raw.queue_id, shm_ring.RingDirection::Cmd, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(p)  then p
    when Err(_) then return Err("SHM RingProducer.create failed")
  end
  comp_max = shm_geom.max_inline_packet_for_cap(raw.comp_cap).to_u32
  mut comp_rx = match shm_ring.RingConsumer.create(
    ctrl, raw.shm_base + raw.comp_off, raw.comp_cap, comp_max,
    raw.queue_id, shm_ring.RingDirection::Comp, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(c)  then c
    when Err(_) then return Err("SHM RingConsumer.create failed")
  end
  match shm_push_sync_request!(raw, mut cmd_tx, opcode, seq_id, context_id, payload)
    when Ok(_)  then
    when Err(e) then return Err(e)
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
            if (hdr.flags & op.FLAG_ASYNC_EVENT) == 0_u16 && hdr.seq_id == seq_id
              return shm_decode_reply_payload!(raw, opcode, hdr.flags, hdr.payload_len.to_u64, rx_addr, rx_cap)
            else
              discard_vk_h2g_bulk_ref!(raw, hdr.flags, hdr.payload_len.to_u64, rx_addr, rx_cap)
            end
          when None then
            break if !vk_shm_adaptive_wait_step(start_ns, deadline, mut spins, mut yields, mut slp)
        end
      when Err(_) then return Err("SHM comp_rx ring fault")
    end
  end
  Err("SHM RPC timeout waiting for #{dt.opcode_name(opcode)} seq=#{seq_id}")
end

def discard_vk_h2g_bulk_ref!(raw: ShmRawTransport, flags: UInt16, plen: UInt64, rx_addr: UInt64, rx_cap: UInt64)
  return if (flags & op.FLAG_BULK_REF) == 0_u16
  return if raw.ba_sz == 0_u64 || raw.h2g_cap == 0_u64 || plen != 16_u64 || SHM_PKT_HDR_SIZE + 16_u64 > rx_cap
  mut bref_raw: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  trusted(reason: "copy 16B BulkArenaRef from discarded VK completion to commit H2G FIFO tail") do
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

pub def raw_shm_call_rpc!(
  raw: ShmRawTransport,
  opcode: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload: Bytes
) -> Result[Array[UInt8], String]
  raw_shm_call_rpc_into_scratch!(raw, opcode, seq_id, context_id, payload, 0_u64, 0_u64)
end

# Computes the largest safe single-chunk byte count that fits both G2H and H2G BulkArena `max_slice_len`
# (`cap / 2`) with 256B headroom for RPC framing headers (eliminates `PACKET_TOO_LARGE` on 4 MiB+8B readbacks).
pub def vk_shm_max_chunk_bytes(raw: ShmRawTransport) -> UInt64
  if raw.ba_sz == 0_u64 || raw.g2h_cap < 8192_u64 || raw.h2g_cap < 8192_u64
    fb = if raw.max_inline > 128_u32 then raw.max_inline.to_u64 - 128_u64 else 1024_u64 end
    return fb
  end
  m = if raw.g2h_cap < raw.h2g_cap then raw.g2h_cap else raw.h2g_cap end
  half = m / 2_u64
  raw_chunk = half - 256_u64
  if raw_chunk > 4194048_u64 then 4194048_u64 else raw_chunk end
end

def shm_copy_vk_read_reply_into_ptr!(
  raw: ShmRawTransport, flags: UInt16, plen: UInt64, rx_addr: UInt64, rx_cap: UInt64, dst_ptr: RawPtr, dst_cap: UInt64
) -> Result[Int32, String]
  return Err("SHM vk read reply exceeds rx buffer") if SHM_PKT_HDR_SIZE + plen > rx_cap
  if (flags & op.FLAG_ERROR) != 0_u16
    discard_vk_h2g_bulk_ref!(raw, flags, plen, rx_addr, rx_cap)
    return Err("SHM host returned FLAG_ERROR for OP_VK_READ_MEMORY_RANGE")
  end
  if (flags & op.FLAG_COMPRESSED) != 0_u16
    dec = try shm_decode_reply_payload!(raw, op.OP_VK_READ_MEMORY_RANGE, flags, plen, rx_addr, rx_cap)
    return Err("SHM compressed vk read reply shorter than 8B header") if dec.size < VK_READ_HDR_SIZE
    vk_rc = endian.read_le_i32(dec.as_bytes, 0_u64)
    dlen = endian.read_le_u32(dec.as_bytes, VK_READ_OFF_LEN).to_u64
    avail = dec.size - VK_READ_HDR_SIZE
    n_copy = if dlen < avail then dlen else avail end
    capped = if n_copy < dst_cap then n_copy else dst_cap end
    if vk_rc == 0_i32 && capped > 0_u64 && !Ffi.null?(dst_ptr)
      trusted(reason: "copy decompressed VK readback into mapped HostShadow") do
        ffi.memmove!(dst_ptr, Ffi.ptr_add(dec.as_ptr, VK_READ_HDR_SIZE.to_i64), capped)
      end
    end
    return Ok(vk_rc)
  end
  if (flags & op.FLAG_BULK_REF) != 0_u16
    return Err("SHM vk read FLAG_BULK_REF without H2G BulkArena") if raw.ba_sz == 0_u64 || raw.h2g_cap == 0_u64 || plen != 16_u64
    mut bref_raw: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    trusted(reason: "copy 16B BulkArenaRef from rx scratch for zero-copy VK readback") do
      ffi.memmove!(Mem.addr_of(bref_raw), ffi.u64_to_ptr(rx_addr + SHM_PKT_HDR_SIZE), 16_u64)
    end
    bref = shm_layout.BulkArenaRef.from_le_bytes(bref_raw)
    q_ctrl = raw.shm_base + raw.ba_off + shm_c.BAH_OFF_QUEUES + raw.queue_id.to_u64 * shm_c.BQC_STRIDE
    mut brx = match shm_arena.BulkArenaConsumer.create(q_ctrl + shm_c.BQC_OFF_H2G, raw.shm_base + raw.h2g_off, raw.h2g_cap)
      when Ok(c)  then c
      when Err(_) then return Err("SHM BulkArenaConsumer.create failed")
    end
    sl = match brx.peek_slice_ptr(bref)
      when Ok(s)  then s
      when Err(_) then return Err("SHM BulkArena H2G peek failed")
    end
    if sl.len < VK_READ_HDR_SIZE
      _ = brx.commit_tail!(sl)
      return Err("SHM vk read bulk reply shorter than 8B header")
    end
    vk_rc = Mem.volatile_read_u32(sl.addr).to_i32
    dlen = Mem.volatile_read_u32(sl.addr + VK_READ_OFF_LEN).to_u64
    avail = sl.len - VK_READ_HDR_SIZE
    n_copy = if dlen < avail then dlen else avail end
    capped = if n_copy < dst_cap then n_copy else dst_cap end
    if vk_rc == 0_i32 && capped > 0_u64 && !Ffi.null?(dst_ptr)
      trusted(reason: "single-copy H2G BulkArena VK readback directly into mapped HostShadow") do
        ffi.memmove!(dst_ptr, ffi.u64_to_ptr(sl.addr + VK_READ_HDR_SIZE), capped)
      end
    end
    _ = brx.commit_tail!(sl)
    return Ok(vk_rc)
  end
  return Err("SHM inline vk read reply shorter than 8B header") if plen < VK_READ_HDR_SIZE
  vk_rc = Mem.volatile_read_u32(rx_addr + SHM_PKT_HDR_SIZE).to_i32
  dlen = Mem.volatile_read_u32(rx_addr + SHM_PKT_HDR_SIZE + VK_READ_OFF_LEN).to_u64
  avail = plen - VK_READ_HDR_SIZE
  n_copy = if dlen < avail then dlen else avail end
  capped = if n_copy < dst_cap then n_copy else dst_cap end
  if vk_rc == 0_i32 && capped > 0_u64 && !Ffi.null?(dst_ptr)
    trusted(reason: "single-copy inline VK readback directly into mapped HostShadow") do
      ffi.memmove!(dst_ptr, ffi.u64_to_ptr(rx_addr + SHM_PKT_HDR_SIZE + VK_READ_HDR_SIZE), capped)
    end
  end
  Ok(vk_rc)
end

# Zero-copy single-copy `OP_VK_READ_MEMORY_RANGE` reply consumer directly into `dst_ptr`.
pub def raw_shm_read_vk_memory_chunk_into_ptr!(
  raw: ShmRawTransport,
  seq_id: UInt64,
  context_id: UInt64,
  req_payload: Bytes,
  dst_ptr: RawPtr,
  dst_cap: UInt64,
  scratch_addr: UInt64,
  scratch_cap: UInt64
) -> Result[Int32, String]
  return Err("SHM transport not mapped") if raw.shm_base == 0_u64 || raw.shm_len == 0_u64
  ctrl = raw.shm_base + raw.qt_off + raw.queue_id.to_u64 * shm_c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  db_cfg = shm_db.DoorbellConfig.for_guest_session(shm_db.DoorbellMode.from_raw(0_u32), 200000_u64)
  mut cmd_tx = match shm_ring.RingProducer.create(
    ctrl, raw.shm_base + raw.cmd_off, raw.cmd_cap, raw.max_inline,
    raw.queue_id, shm_ring.RingDirection::Cmd, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(p)  then p
    when Err(_) then return Err("SHM RingProducer.create failed")
  end
  comp_max = shm_geom.max_inline_packet_for_cap(raw.comp_cap).to_u32
  mut comp_rx = match shm_ring.RingConsumer.create(
    ctrl, raw.shm_base + raw.comp_off, raw.comp_cap, comp_max,
    raw.queue_id, shm_ring.RingDirection::Comp, db_cfg, shm_db.DoorbellKicker.disabled
  )
    when Ok(c)  then c
    when Err(_) then return Err("SHM RingConsumer.create failed")
  end
  match shm_reg.ring_push_blocking_bytes!(mut cmd_tx, op.OP_VK_READ_MEMORY_RANGE, op.FLAG_SYNC_REPLY, seq_id, context_id, req_payload, true, 15000000000_u64)
    when Ok(_)  then
    when Err(_) then return Err("SHM OP_VK_READ_MEMORY_RANGE push failed")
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
            if (hdr.flags & op.FLAG_ASYNC_EVENT) == 0_u16 && hdr.seq_id == seq_id
              return shm_copy_vk_read_reply_into_ptr!(raw, hdr.flags, hdr.payload_len.to_u64, rx_addr, rx_cap, dst_ptr, dst_cap)
            else
              discard_vk_h2g_bulk_ref!(raw, hdr.flags, hdr.payload_len.to_u64, rx_addr, rx_cap)
            end
          when None then
            break if !vk_shm_adaptive_wait_step(start_ns, deadline, mut spins, mut yields, mut slp)
        end
      when Err(_) then return Err("SHM comp_rx ring fault during OP_VK_READ_MEMORY_RANGE")
    end
  end
  Err("SHM OP_VK_READ_MEMORY_RANGE timeout waiting for seq=#{seq_id}")
end

pub def raw_shm_close!(raw: ShmRawTransport)
  trusted(reason: "munmap persistent SHM BAR2 mapping and close SHM + broker fds") do
    if raw.shm_base != 0_u64 && raw.shm_len > 0_u64
      _ = libc.vk_tr_munmap(ffi.u64_to_ptr(raw.shm_base), raw.shm_len.to_size)
    end
    if raw.shm_fd >= 0_i32
      _ = libc.vk_tr_close(raw.shm_fd)
    end
    if raw.broker_fd >= 0_i32
      _ = libc.vk_tr_close(raw.broker_fd)
    end
  end
end

# ============================================================================
# 2. Live TCP Stream Transport (`HELIOS_HOST_ADDR` + HMAC-SHA256 + CRC32C)
# ============================================================================

pub struct VkTcpTransport
  kind: UInt32
  tcp_stream: Option[net.TcpStream]
  next_seq_id: UInt64
  active_features: UInt64
end

impl VkTcpTransport
  pub def connect_tcp(
    host: StrView,
    port: Int64,
    vm_id: StrView,
    secret: StrView
  ) -> Result[VkTcpTransport, String]
    stream = match net.TcpStream.connect_timeout(host, port, DEFAULT_VK_TCP_TIMEOUT_MS)
      when Ok(s)  then s
      when Err(e) then return Err("tcp connect #{host}:#{port} failed: #{e.message}")
    end
    _ = stream.set_nodelay!(true)
    _ = stream.set_timeouts!(DEFAULT_VK_TCP_TIMEOUT_MS, DEFAULT_VK_TCP_TIMEOUT_MS)

    now_s = ostime.now_secs.to_u64
    mono_ns = ostime.monotonic_ns.to_u64
    expires_s = now_s + 300_u64
    jti = "vk-dm-#{os.pid}-#{mono_ns}"
    frame = match encode_vk_auth_hello_frame(secret, vm_id, jti, expires_s, 1_u64)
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

    resp_raw = match read_tcp_stream_frame!(stream, pstream.DEFAULT_PRE_AUTH_LIMIT)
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
    # Production Rust `helios-host` StreamRunner echoes `OP_CTRL_AUTH_HELLO` on AuthAckResp replies;
    # accept both `OP_CTRL_AUTH_ACK` (0x0002) and `OP_CTRL_AUTH_HELLO` (0x0001).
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

    Ok(VkTcpTransport.new(
      kind: TRANSPORT_TCP_STREAM,
      tcp_stream: Some(stream),
      next_seq_id: 2_u64,
      active_features: ack.active_features
    ))
  end

  pub def connect_from_env -> Result[VkTcpTransport, String]
    addr_s = match os.env("HELIOS_HOST_ADDR")
      when Some(v) then if v.empty? then "127.0.0.1:9456" else v end
      when None    then "127.0.0.1:9456"
    end
    hp = match parse_host_port(addr_s)
      when Ok(p)  then p
      when Err(e) then return Err(e)
    end
    vm_id = match os.env("HELIOS_VM_ID")
      when Some(v) then if v.empty? then "helios-vk-icd-dm" else v end
      when None    then "helios-vk-icd-dm"
    end
    secret = match os.env("HELIOS_AUTH_SECRET")
      when Some(v) then if v.empty? then "helios-dev-secret" else v end
      when None    then "helios-dev-secret"
    end
    connect_tcp(hp.host, hp.port, vm_id, secret)
  end

  pub def kind -> UInt32 = @kind
  pub def is_connected? -> Bool = @kind == TRANSPORT_TCP_STREAM && @tcp_stream.some?
  pub def active_features -> UInt64 = @active_features
  pub def next_seq_id -> UInt64 = @next_seq_id

  # Reconstructs a `VkTcpTransport` borrowing an already-authenticated TCP socket fd (zero alloc).
  pub def from_raw_fd(fd: Int32, next_seq_id: UInt64, active_features: UInt64) -> VkTcpTransport
    VkTcpTransport.new(
      kind: TRANSPORT_TCP_STREAM,
      tcp_stream: Some(net.TcpStream.new(fd: fd)),
      next_seq_id: next_seq_id,
      active_features: active_features
    )
  end

  # Detaches ownership of the underlying TCP socket fd without closing it on Drop.
  pub def into_raw_fd! -> Int32
    fd = match @tcp_stream
      when Some(s) then
        mut st = s
        st.into_raw_fd!
      when None    then -1_i32
    end
    @tcp_stream = None
    @kind = TRANSPORT_DISCONNECTED
    fd
  end

  # Sends a synchronous Vulkan RPC packet over TCP and returns the verified reply payload bytes.
  pub def call_rpc!(opcode: UInt16, context_id: UInt64, payload: Bytes) -> Result[Array[UInt8], String]
    stream = match @tcp_stream
      when Some(s) then s
      when None    then return Err("VkTcpTransport not connected")
    end
    seq_id = @next_seq_id
    @next_seq_id += 1_u64
    frame = match pstream.encode_stream_packet(
      opcode,
      op.FLAG_SYNC_REPLY,
      seq_id,
      context_id,
      payload,
      true
    )
      when Ok(f)  then f
      when Err(_) then return Err("encode_stream_packet failed for #{dt.opcode_name(opcode)}")
    end
    match stream.write_all!(frame.as_bytes)
      when Ok(_)  then
      when Err(e) then return Err("tcp write failed for #{dt.opcode_name(opcode)}: #{e.message}")
    end
    mut skipped: UInt32 = 0_u32
    while skipped < 64_u32
      resp_raw = match read_tcp_stream_frame!(stream, pstream.DEFAULT_POST_AUTH_LIMIT)
        when Ok(b)  then b
        when Err(e) then return Err("tcp read reply failed for #{dt.opcode_name(opcode)}: #{e}")
      end
      step = match pstream.decode_stream_packet_view(resp_raw.as_bytes, pstream.DEFAULT_POST_AUTH_LIMIT, false)
        when Ok(s)  then s
        when Err(_) then return Err("decode_stream_packet_view failed for #{dt.opcode_name(opcode)}")
      end
      if (step.flags & op.FLAG_ASYNC_EVENT) != 0_u16 || step.seq_id != seq_id
        skipped += 1_u32
        next
      end
      if (step.flags & op.FLAG_ERROR) != 0_u16
        return Err("host returned FLAG_ERROR for #{dt.opcode_name(opcode)} seq=#{seq_id}")
      end
      if (step.flags & op.FLAG_COMPRESSED) != 0_u16
        return decompress_lz4_stream_payload(step.payload, pstream.DEFAULT_POST_AUTH_LIMIT.to_u64)
      end
      mut out = Array[UInt8].with_capacity(step.payload.size)
      if step.payload.size > 0_u64
        out.extend_bytes!(step.payload)
      end
      return Ok(out)
    end
    Err("tcp reply exceeded async skip cap waiting for #{dt.opcode_name(opcode)} seq=#{seq_id}")
  end

  # Sends a fire-and-forget async Vulkan RPC packet over TCP (flags = 0).
  pub def send_async!(opcode: UInt16, context_id: UInt64, payload: Bytes) -> Result[UInt64, String]
    stream = match @tcp_stream
      when Some(s) then s
      when None    then return Err("VkTcpTransport not connected")
    end
    seq_id = @next_seq_id
    @next_seq_id += 1_u64
    frame = match pstream.encode_stream_packet(
      opcode,
      0_u16,
      seq_id,
      context_id,
      payload,
      true
    )
      when Ok(f)  then f
      when Err(_) then return Err("encode_stream_packet failed for async #{dt.opcode_name(opcode)}")
    end
    match stream.write_all!(frame.as_bytes)
      when Ok(_)  then Ok(seq_id)
      when Err(e) then Err("tcp async write failed for #{dt.opcode_name(opcode)}: #{e.message}")
    end
  end

  pub def close!
    if s = @tcp_stream
      s.close!
    end
    @tcp_stream = None
    @kind = TRANSPORT_DISCONNECTED
  end
end
