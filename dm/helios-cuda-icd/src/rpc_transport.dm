# Helios CUDA Driver API Shim — Live TCP (`HELIOS_HOST_ADDR` + HMAC-SHA256 `OP_CTRL_AUTH_HELLO`)
# & `helios-guest-agent` SHM (`SCM_RIGHTS` + `GuestQueueChannel`) RPC Transport Client
#
# Executes real `OP_CUDA_*` (`0x0A01..=0x0A28`) RPC calls against live `infinibay-helios-host`
# over Castagnoli CRC32C framed TCP streams (`helios_proto.stream`) or shared-memory rings
# (`helios_shm.region`), including verified chunked HtoD/DtoH transfers.

module HeliosCudaIcdTransport

import std.net as net
import std.os as os
import std.os.time as ostime
import std.sync.thread as sthread
import std.core.endian as endian
import helios_shm.layout as shm_layout
import helios_shm.region as shm_reg
import helios_proto.opcodes as op
import helios_proto.codec as pcodec
import helios_proto.auth as pauth
import helios_proto.stream as pstream
import helios_guest_agent.protocol as ga_proto
import helios_guest_agent.unix_server as ga_unix
import cuda_core as cc
import rpc_codec as rpc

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
  hi: Size = 0_u64
  while hi < 32_u64
    full.push!(hdr_raw[hi])
    hi += 1_u64
  end
  if payload_len > 0_u64
    body = match stream.read_exact!(payload_len.to_i64)
      when Ok(b)  then b
      when Err(e) then return Err("tcp read payload failed: #{e.message}")
    end
    bi: Size = 0_u64
    while bi < body.size
      full.push!(body[bi])
      bi += 1_u64
    end
  end
  Ok(full)
end

pub struct CudaTransportClient
  kind: UInt32
  tcp_stream: Option[net.TcpStream]
  broker_stream: Option[net.UnixStream]
  shm_session: Option[shm_reg.ShmGuestSession]
  queue_channel: Option[shm_reg.GuestQueueChannel]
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
      return Err("expected OP_CTRL_AUTH_ACK/OP_CTRL_AUTH_HELLO, got opcode=#{step.opcode}")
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
      return Err("helios-host auth rejected (code=#{ack.error_code}): #{ack.message}")
    end

    Ok(CudaTransportClient.new(
      kind: TRANSPORT_TCP,
      tcp_stream: Some(stream),
      broker_stream: None,
      shm_session: None,
      queue_channel: None,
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
      return Err("broker lease denied status=#{reply.status}")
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
      next_seq_id: 1_u64,
      max_transfer_bytes: DEFAULT_SHM_MAX_CHUNK_BYTES,
      active_features: op.FEAT_COHERENT_SHM | op.FEAT_CUDA_PROXY
    ))
  end

  # Connects using `HELIOS_TRANSPORT`, `HELIOS_BROKER_SOCKET`, `HELIOS_HOST_ADDR`,
  # `HELIOS_VM_ID`, and `HELIOS_AUTH_SECRET` (or `TOKENKEY`) environment variables.
  pub def connect_from_env -> Result[CudaTransportClient, String]
    mode = match os.env("HELIOS_TRANSPORT")
      when Some(m) then m
      when None    then "auto".to_string
    end
    if mode == "shm"
      sock = match os.env("HELIOS_BROKER_SOCKET")
        when Some(s) then if !s.empty? then s else DEFAULT_BROKER_SOCKET.to_string end
        when None    then DEFAULT_BROKER_SOCKET.to_string
      end
      return connect_shm_broker(sock)
    end
    if mode == "auto"
      if sock = os.env("HELIOS_BROKER_SOCKET")
        if !sock.empty?
          match connect_shm_broker(sock)
            when Ok(c)  then return Ok(c)
            when Err(_) then
          end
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
      deadline = ostime.monotonic_ns + 5000000000
      while ostime.monotonic_ns < deadline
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
                sthread.yield_now!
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
    match call_cuda_rpc!(rpc.encode_mem_free_req(ctx_id, dptr))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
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
      i: Size = 0_u64
      while i < r.data.size
        out.push!(r.data[i])
        i += 1_u64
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
    match call_cuda_rpc!(rpc.encode_memcpy_dtod_req(ctx_id, dst_dptr, src_dptr, stream_id, byte_size))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_memset_d8!(ctx_id: UInt64, dst_dptr: UInt64, value: UInt8, count: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_memset_d8_req(ctx_id, dst_dptr, value, count))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
  end

  pub def live_memset_d32!(ctx_id: UInt64, dst_dptr: UInt64, value: UInt32, count: UInt64) -> UInt32
    match call_cuda_rpc!(rpc.encode_memset_d32_req(ctx_id, dst_dptr, value, count))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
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
    if !cc.cuda_grid_launch_dims_valid?(
      gx.to_u64, gy.to_u64, gz.to_u64,
      bx.to_u64, by.to_u64, bz.to_u64,
      shared_mem_bytes.to_u64
    )
      return cc.CUDA_ERROR_INVALID_VALUE
    end
    pkt = rpc.encode_launch_kernel_req(
      ctx_id, func_id, gx, gy, gz, bx, by, bz, shared_mem_bytes, stream_id, params, extra_buf
    )
    match call_cuda_rpc!(pkt)
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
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
    match call_cuda_rpc!(rpc.encode_stream_wait_event_req(ctx_id, stream_id, event_id, flags))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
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
    match call_cuda_rpc!(rpc.encode_event_record_req(ctx_id, event_id, stream_id))
      when Ok(r)  then r.cu_result
      when Err(e) then e
    end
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
      next_seq_id: next_seq_id,
      max_transfer_bytes: DEFAULT_TCP_MAX_CHUNK_BYTES,
      active_features: active_features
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
    @kind = TRANSPORT_DISCONNECTED
    fd
  end

  pub def close!
    @queue_channel = None
    @shm_session = None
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
