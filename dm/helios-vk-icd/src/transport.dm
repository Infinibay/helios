# Helios Vulkan 1.3 ICD — Guest-Agent Broker `SCM_RIGHTS` Client & SHM Transport
#
# Connects to `helios-guest-agent`'s Unix socket (`/run/helios/guest-broker.sock`), receives
# the 32-byte `BrokerLeaseReply` + `SCM_RIGHTS` BAR2 FD, maps the shared SHM region via
# `helios_shm.region.ShmRegion.from_raw_fd`, attaches `ShmGuestSession.attach_existing`,
# takes the leased `GuestQueueChannel`, and performs 16-byte on-demand sub-slab chunk
# ACQUIRE/RELEASE RPCs (with clean `OverflowVsock` fallback when queues are saturated).

module HeliosVkIcdTransport

import std.net as net
import helios_shm.layout as shm_layout
import helios_shm.region as shm_reg
import helios_guest_agent.protocol as ga_proto
import helios_guest_agent.unix_server as ga_unix

pub const TRANSPORT_SHM_LEASED: UInt32 = 1_u32
pub const TRANSPORT_OVERFLOW_VSOCK: UInt32 = 2_u32
pub const TRANSPORT_DISCONNECTED: UInt32 = 0_u32

pub struct ChunkLeaseGrant
  slab_id: UInt16
  chunk_count: UInt16
  base_offset: UInt32
  size_bytes: UInt64
end

pub struct BrokerClientSession
  kind: UInt32
  broker_stream: Option[net.UnixStream]
  queue_start: UInt32
  queue_count: UInt32
  slab_start: UInt32
  slab_count: UInt32
  shm_len: UInt64
  next_req_id: UInt16
  queue_channel: Option[shm_reg.GuestQueueChannel]
end

impl BrokerClientSession
  # Connects to `helios-guest-agent` Unix broker, receives `BrokerLeaseReply` + optional
  # `SCM_RIGHTS` BAR2 FD, and attaches the leased SHM queue channel (or falls back cleanly
  # to `TRANSPORT_OVERFLOW_VSOCK` when broker reports `BROKER_STATUS_OVERFLOW_VSOCK`).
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
      return Err("broker lease failed with status=#{reply.status}")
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

  # Requests an on-demand 8/16/32 MiB sub-slab chunk from `helios-guest-agent` via 16B `HLBC` RPC.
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
      return Err("broker chunk acquire denied status=#{resp.status}")
    end
    Ok(ChunkLeaseGrant.new(
      slab_id: resp.slab_id,
      chunk_count: resp.chunk_count,
      base_offset: resp.base_offset,
      size_bytes: resp.chunk_count.to_u64 * ga_proto.SUB_SLAB_CHUNK_SIZE
    ))
  end

  # Returns a previously acquired sub-slab chunk to `helios-guest-agent` via 16B `HLBC` RPC.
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
      return Err("broker chunk release failed status=#{resp.status}")
    end
    Ok(Unit)
  end

  # Pushes an inline packet onto the leased `GuestQueueChannel` cmd ring.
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

  # Non-blocking poll of the leased `GuestQueueChannel` comp ring.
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
    if s = @broker_stream
      s.close!
    end
    @broker_stream = None
    @kind = TRANSPORT_DISCONNECTED
  end
end
