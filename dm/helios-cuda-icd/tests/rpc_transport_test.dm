# Helios CUDA Driver API Shim — All 40 OP_CUDA_* Encoders + Loopback TCP (HMAC-SHA256 + CRC32C)
# & Real SHM Broker (`SCM_RIGHTS` + `GuestQueueChannel`) End-to-End Transport Test Suite

module HeliosCudaIcdRpcTransportTest

import std.test as test
import std.net as net
import std.os as os
import std.os.ffi as ffi
import std.io.fs as fs
import std.sync.thread as sthread
import std.core.endian as endian
import helios_shm.constants as shm_c
import helios_shm.geometry as shm_geom
import helios_shm.region as shm_reg
import helios_proto.opcodes as op
import helios_proto.codec as pcodec
import helios_proto.auth as pauth
import helios_proto.stream as pstream
import helios_guest_agent.unix_server as ga_unix
import src.cuda_core as cc
import src.rpc_codec as rpc
import src.rpc_transport as tr

const MIB: UInt64 = 1048576_u64

def read_frame_srv!(stream: net.TcpStream) -> Result[Array[UInt8], String]
  hdr = match stream.read_exact!(32)
    when Ok(h)  then h
    when Err(_) then return Err("eof")
  end
  total = endian.read_le_u32(hdr.as_bytes, 0_u64).to_u64
  plen = total - 32_u64
  mut out = Array[UInt8].with_capacity(total.to_size)
  i: Size = 0_u64
  while i < 32_u64
    out.push!(hdr[i])
    i += 1_u64
  end
  if plen > 0_u64
    body = match stream.read_exact!(plen.to_i64)
      when Ok(b)  then b
      when Err(_) then return Err("eof body")
    end
    j: Size = 0_u64
    while j < body.size
      out.push!(body[j])
      j += 1_u64
    end
  end
  Ok(out)
end

def dispatch_mock_cuda_op(opcode: UInt16, payload: Bytes) -> Array[UInt8]
  if opcode == op.OP_CUDA_INIT || opcode == op.OP_CUDA_CTX_DESTROY ||
     opcode == op.OP_CUDA_CTX_SYNCHRONIZE || opcode == op.OP_CUDA_CTX_SET_LIMIT ||
     opcode == op.OP_CUDA_MEM_FREE || opcode == op.OP_CUDA_MEMCPY_HTOD ||
     opcode == op.OP_CUDA_MEMCPY_HTOD_ASYNC || opcode == op.OP_CUDA_MEMCPY_DTOD ||
     opcode == op.OP_CUDA_MEMCPY_DTOD_ASYNC || opcode == op.OP_CUDA_MEMSET_D8 ||
     opcode == op.OP_CUDA_MEMSET_D32 || opcode == op.OP_CUDA_MODULE_UNLOAD ||
     opcode == op.OP_CUDA_LAUNCH_KERNEL || opcode == op.OP_CUDA_STREAM_DESTROY ||
     opcode == op.OP_CUDA_STREAM_SYNCHRONIZE || opcode == op.OP_CUDA_STREAM_WAIT_EVENT ||
     opcode == op.OP_CUDA_STREAM_QUERY || opcode == op.OP_CUDA_EVENT_DESTROY ||
     opcode == op.OP_CUDA_EVENT_RECORD || opcode == op.OP_CUDA_EVENT_SYNCHRONIZE ||
     opcode == op.OP_CUDA_EVENT_QUERY
    rpc.encode_resp_status(cc.CUDA_SUCCESS)
  elsif opcode == op.OP_CUDA_DEVICE_GET_COUNT
    rpc.encode_resp_i32(cc.CUDA_SUCCESS, 1_i32)
  elsif opcode == op.OP_CUDA_DEVICE_GET_ATTRIBUTE
    rpc.encode_resp_i32(cc.CUDA_SUCCESS, 1024_i32)
  elsif opcode == op.OP_CUDA_DEVICE_GET_NAME
    rpc.encode_resp_name(cc.CUDA_SUCCESS, "NVIDIA RTX A5000")
  elsif opcode == op.OP_CUDA_DEVICE_GET_PCI_BUS_ID
    rpc.encode_resp_name(cc.CUDA_SUCCESS, "0000:01:00.0")
  elsif opcode == op.OP_CUDA_DEVICE_GET_UUID
    mut u = Array[UInt8].with_capacity(16_u64)
    i = 0; while i < 16; u.push!((i + 1).to_u8); i += 1; end
    rpc.encode_resp_data(cc.CUDA_SUCCESS, u.as_bytes)
  elsif opcode == op.OP_CUDA_DEVICE_TOTAL_MEM
    rpc.encode_resp_u64(cc.CUDA_SUCCESS, 25769803776_u64)
  elsif opcode == op.OP_CUDA_CTX_CREATE
    rpc.encode_resp_u64(cc.CUDA_SUCCESS, 101_u64)
  elsif opcode == op.OP_CUDA_CTX_GET_LIMIT
    rpc.encode_resp_u64(cc.CUDA_SUCCESS, 4096_u64)
  elsif opcode == op.OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE
    rpc.encode_resp_i32_pair(cc.CUDA_SUCCESS, 0_i32, -5_i32)
  elsif opcode == op.OP_CUDA_MEM_GET_INFO
    rpc.encode_resp_mem_info(cc.CUDA_SUCCESS, 24000000000_u64, 25769803776_u64)
  elsif opcode == op.OP_CUDA_MEM_ALLOC
    rpc.encode_resp_u64(cc.CUDA_SUCCESS, 0x0000_7000_1000_0000_u64)
  elsif opcode == op.OP_CUDA_MEMCPY_DTOH || opcode == op.OP_CUDA_MEMCPY_DTOH_ASYNC
    sz_off: Size = if opcode == op.OP_CUDA_MEMCPY_DTOH_ASYNC then 24_u64 else 16_u64 end
    n = endian.read_le_u64(payload, sz_off)
    mut d = Array[UInt8].with_capacity(n.to_size)
    k: UInt64 = 0_u64
    while k < n
      d.push!((0xA0_u64 + (k & 0x0F_u64)).to_u8)
      k += 1_u64
    end
    rpc.encode_resp_data(cc.CUDA_SUCCESS, d.as_bytes)
  elsif opcode == op.OP_CUDA_MODULE_LOAD_DATA
    rpc.encode_resp_u64(cc.CUDA_SUCCESS, 201_u64)
  elsif opcode == op.OP_CUDA_MODULE_GET_FUNCTION
    rpc.encode_resp_u64(cc.CUDA_SUCCESS, 301_u64)
  elsif opcode == op.OP_CUDA_FUNC_GET_PARAM_INFO
    mut offs = Array[UInt32].new; offs.push!(0_u32); offs.push!(8_u32)
    mut szs = Array[UInt32].new; szs.push!(8_u32); szs.push!(4_u32)
    rpc.encode_resp_param_info(cc.CUDA_SUCCESS, offs, szs)
  elsif opcode == op.OP_CUDA_STREAM_CREATE
    rpc.encode_resp_u64(cc.CUDA_SUCCESS, 401_u64)
  elsif opcode == op.OP_CUDA_EVENT_CREATE
    rpc.encode_resp_u64(cc.CUDA_SUCCESS, 501_u64)
  elsif opcode == op.OP_CUDA_EVENT_ELAPSED_TIME
    rpc.encode_resp_f32_bits(cc.CUDA_SUCCESS, 0x3FC00000_u32) # 1.5f
  else
    rpc.encode_resp_status(cc.CUDA_ERROR_NOT_SUPPORTED)
  end
end

def serve_one_tcp_client!(listener: net.TcpListener, secret: StrView)
  stream = match listener.accept!
    when Ok((s, _peer)) then s
    when Err(_)         then return
  end
  defer do stream.close! end

  # 1. Authenticate OP_CTRL_AUTH_HELLO
  raw_hello = match read_frame_srv!(stream)
    when Ok(b)  then b
    when Err(_) then return
  end
  fv = match pstream.decode_stream_packet_view(raw_hello.as_bytes, pstream.DEFAULT_PRE_AUTH_LIMIT, true)
    when Ok(v)  then v
    when Err(_) then return
  end
  mut br = pcodec.BinReader.new(fv.payload)
  hello = match pauth.AuthHelloReq.decode(mut br)
    when Ok(h)  then h
    when Err(_) then return
  end
  valid = pauth.verify_auth_ticket(secret.as_bytes, hello.vm_id, hello.jti, hello.expires_unix_s, hello.ticket_hmac_hex)
  ack = pauth.AuthAckResp.new(
    accepted: valid,
    active_features: op.FEAT_CUDA_PROXY,
    error_code: if valid then 0_u32 else 6_u32 end,
    message: if valid then "ok".to_string else "denied".to_string end
  )
  mut aw = pcodec.BinWriter.with_capacity(64_u64)
  _ = ack.encode(mut aw)
  ack_wire = match pstream.encode_stream_packet(op.OP_CTRL_AUTH_ACK, 0_u16, fv.seq_id, 0_u64, aw.as_bytes, true)
    when Ok(w)  then w
    when Err(_) then return
  end
  _ = stream.write_all!(ack_wire.as_bytes)
  return if !valid

  # 2. Serve OP_CUDA_* RPC loop until peer disconnects
  while true
    raw_req = match read_frame_srv!(stream)
      when Ok(b)  then b
      when Err(_) then break
    end
    req_v = match pstream.decode_stream_packet_view(raw_req.as_bytes, pstream.DEFAULT_POST_AUTH_LIMIT, true)
      when Ok(v)  then v
      when Err(_) then break
    end
    resp_payload = dispatch_mock_cuda_op(req_v.opcode, req_v.payload)
    resp_wire = match pstream.encode_stream_packet(req_v.opcode, 0_u16, req_v.seq_id, 0_u64, resp_payload.as_bytes, true)
      when Ok(w)  then w
      when Err(_) then break
    end
    match stream.write_all!(resp_wire.as_bytes)
      when Ok(_)  then
      when Err(_) then break
    end
  end
end

def test_all_new_rpc_encoders_and_helpers!
  # All 16 new OP_CUDA_* request encoders
  test.eq!(rpc.encode_memcpy_dtod_req(1_u64, 2_u64, 3_u64, None, 64_u64).opcode, op.OP_CUDA_MEMCPY_DTOD)
  test.eq!(rpc.encode_memcpy_dtod_req(1_u64, 2_u64, 3_u64, Some(9_u64), 64_u64).opcode, op.OP_CUDA_MEMCPY_DTOD_ASYNC)
  test.eq!(rpc.encode_memset_d8_req(1_u64, 2_u64, 0xFF_u8, 32_u64).payload.size, 25_u64)
  test.eq!(rpc.encode_memset_d32_req(1_u64, 2_u64, 0x12345678_u32, 8_u64).payload.size, 28_u64)
  mut img = Array[UInt8].new; img.push!(0x2E_u8); img.push!(0_u8)
  test.eq!(rpc.encode_module_load_data_req(1_u64, img.as_bytes).opcode, op.OP_CUDA_MODULE_LOAD_DATA)
  test.eq!(rpc.encode_module_unload_req(1_u64, 7_u64).payload.size, 16_u64)
  test.eq!(rpc.encode_module_get_function_req(1_u64, 7_u64, "kmain").opcode, op.OP_CUDA_MODULE_GET_FUNCTION)
  test.eq!(rpc.encode_func_get_param_info_req(1_u64, 9_u64).opcode, op.OP_CUDA_FUNC_GET_PARAM_INFO)
  test.eq!(rpc.encode_stream_create_req(1_u64, 0_u32).payload.size, 12_u64)
  test.eq!(rpc.encode_stream_handle_req(op.OP_CUDA_STREAM_QUERY, 1_u64, 5_u64).payload.size, 16_u64)
  test.eq!(rpc.encode_stream_wait_event_req(1_u64, 5_u64, 6_u64, 0_u32).payload.size, 28_u64)
  test.eq!(rpc.encode_event_create_req(1_u64, 0_u32).payload.size, 12_u64)
  test.eq!(rpc.encode_event_handle_req(op.OP_CUDA_EVENT_QUERY, 1_u64, 6_u64).payload.size, 16_u64)
  test.eq!(rpc.encode_event_record_req(1_u64, 6_u64, 5_u64).payload.size, 24_u64)
  test.eq!(rpc.encode_event_elapsed_time_req(1_u64, 6_u64, 7_u64).payload.size, 24_u64)
  test.eq!(rpc.encode_ctx_get_limit_req(1_u64, 0_u32).payload.size, 12_u64)
  test.eq!(rpc.encode_ctx_set_limit_req(1_u64, 0_u32, 4096_u64).payload.size, 20_u64)

  # HostPort & AuthHello frame helpers
  hp = tr.parse_host_port("127.0.0.1:9456") or do assert(false); return end
  test.eq!(hp.host, "127.0.0.1")
  test.eq!(hp.port, 9456)
  assert(tr.parse_host_port("bad_addr").err?)
  frame = tr.encode_auth_hello_frame("sec", "vm-1", "jti-1", 1900000000_u64, 1_u64) or do assert(false); return end
  assert(frame.size > 32_u64)
end

def test_loopback_tcp_all_live_cuda_rpcs!
  listener = net.TcpListener.bind("127.0.0.1", 0) or do assert(false); return end
  port = listener.local_port or do assert(false); return end
  secret = "helios-test-secret-0123456789"

  task_scope do |scope|
    srv = scope.spawn(take listener) do |take l|
      serve_one_tcp_client!(l, secret)
      l.close!
    end

    mut client = tr.CudaTransportClient.connect_tcp("127.0.0.1", port, "vm-e2e", secret) or do
      assert(false)
      return
    end
    assert(client.connected?)
    test.eq!(client.kind, tr.TRANSPORT_TCP)
    test.eq!(client.active_features, op.FEAT_CUDA_PROXY)

    # Exercise direct `call_cuda_rpc!` and EVERY `live_*!` RPC method over authenticated CRC32C TCP!
    raw_init = client.call_cuda_rpc!(rpc.encode_init_req(0_u32)) or do assert(false); return end
    test.eq!(raw_init.cu_result, cc.CUDA_SUCCESS)
    test.eq!(client.live_init!(0_u32), cc.CUDA_SUCCESS)
    cnt = client.live_device_get_count! or do assert(false); return end
    test.eq!(cnt, 1_i32)
    dname = client.live_device_get_name!(0_i32) or do assert(false); return end
    test.eq!(dname, "NVIDIA RTX A5000")
    uuid = client.live_device_get_uuid!(0_i32) or do assert(false); return end
    test.eq!(uuid.size, 16_u64)
    pci = client.live_device_get_pci_bus_id!(0_i32) or do assert(false); return end
    test.eq!(pci, "0000:01:00.0")
    tmem = client.live_device_total_mem!(0_i32) or do assert(false); return end
    test.eq!(tmem, 25769803776_u64)
    attr = client.live_device_get_attribute!(0_i32, cc.CU_DEVICE_ATTR_MAX_THREADS_PER_BLOCK) or do assert(false); return end
    test.eq!(attr, 1024_i32)

    cid = client.live_ctx_create!(0_i32, 0_u32) or do assert(false); return end
    test.eq!(cid, 101_u64)
    test.eq!(client.live_ctx_set_limit!(cid, 0_u32, 4096_u64), cc.CUDA_SUCCESS)
    lim = client.live_ctx_get_limit!(cid, 0_u32) or do assert(false); return end
    test.eq!(lim, 4096_u64)
    pr = client.live_ctx_get_stream_priority_range!(cid) or do assert(false); return end
    test.eq!(pr.least_priority, 0_i32)
    test.eq!(pr.greatest_priority, -5_i32)
    mi = client.live_mem_get_info!(cid) or do assert(false); return end
    test.eq!(mi.total_bytes, 25769803776_u64)

    dptr = client.live_mem_alloc!(cid, 64_u64) or do assert(false); return end
    test.eq!(dptr, 0x0000_7000_1000_0000_u64)
    mut tx = Array[UInt8].with_capacity(64_u64)
    i = 0; while i < 64; tx.push!((i + 1).to_u8); i += 1; end
    test.eq!(client.live_memcpy_htod!(cid, dptr, None, tx.as_bytes), cc.CUDA_SUCCESS)
    rx = client.live_memcpy_dtoh!(cid, dptr, None, 64_u64) or do assert(false); return end
    test.eq!(rx.size, 64_u64)
    test.eq!(rx[0], 0xA0_u8)
    test.eq!(client.live_memcpy_dtod!(cid, dptr, dptr, None, 64_u64), cc.CUDA_SUCCESS)
    test.eq!(client.live_memset_d8!(cid, dptr, 0x55_u8, 64_u64), cc.CUDA_SUCCESS)
    test.eq!(client.live_memset_d32!(cid, dptr, 0x11223344_u32, 16_u64), cc.CUDA_SUCCESS)

    mut ptx = Array[UInt8].new; ptx.push!(0x2E_u8); ptx.push!(0x76_u8); ptx.push!(0_u8)
    mid = client.live_module_load_data!(cid, ptx.as_bytes) or do assert(false); return end
    test.eq!(mid, 201_u64)
    fid = client.live_module_get_function!(cid, mid, "vec_add") or do assert(false); return end
    test.eq!(fid, 301_u64)
    pinfo = client.live_func_get_param_info!(cid, fid) or do assert(false); return end
    test.eq!(pinfo.offsets.size, 2_u64)
    mut kparams = Array[Array[UInt8]].new
    mut extra = Array[UInt8].new
    test.eq!(client.live_launch_kernel!(cid, fid, 1_u32, 1_u32, 1_u32, 32_u32, 1_u32, 1_u32, 0_u32, 0_u64, kparams, extra.as_bytes), cc.CUDA_SUCCESS)

    sid = client.live_stream_create!(cid, 0_u32) or do assert(false); return end
    eid1 = client.live_event_create!(cid, 0_u32) or do assert(false); return end
    eid2 = client.live_event_create!(cid, 0_u32) or do assert(false); return end
    test.eq!(client.live_event_record!(cid, eid1, sid), cc.CUDA_SUCCESS)
    test.eq!(client.live_stream_wait_event!(cid, sid, eid1, 0_u32), cc.CUDA_SUCCESS)
    test.eq!(client.live_stream_query!(cid, sid), cc.CUDA_SUCCESS)
    test.eq!(client.live_stream_synchronize!(cid, sid), cc.CUDA_SUCCESS)
    test.eq!(client.live_event_record!(cid, eid2, sid), cc.CUDA_SUCCESS)
    test.eq!(client.live_event_synchronize!(cid, eid2), cc.CUDA_SUCCESS)
    test.eq!(client.live_event_query!(cid, eid2), cc.CUDA_SUCCESS)
    el = client.live_event_elapsed_time!(cid, eid1, eid2) or do assert(false); return end
    test.eq!(el, 0x3FC00000_u32)

    test.eq!(client.live_event_destroy!(cid, eid1), cc.CUDA_SUCCESS)
    test.eq!(client.live_event_destroy!(cid, eid2), cc.CUDA_SUCCESS)
    test.eq!(client.live_stream_destroy!(cid, sid), cc.CUDA_SUCCESS)
    test.eq!(client.live_module_unload!(cid, mid), cc.CUDA_SUCCESS)
    test.eq!(client.live_mem_free!(cid, dptr), cc.CUDA_SUCCESS)
    test.eq!(client.live_ctx_synchronize!(cid), cc.CUDA_SUCCESS)
    test.eq!(client.live_ctx_destroy!(cid), cc.CUDA_SUCCESS)

    client.close!
    assert(!client.connected?)
    srv.join
  end
end

def test_shm_broker_and_connect_from_env!
  region = shm_reg.ShmRegion.create_memfd("helios-cuda-shm-test", 4_u64 * MIB) or do assert(false); return end
  host_reg = region.clone_region
  cfg = shm_geom.ShmLayoutConfig.compact_for_testing(1_u32)
  mut host_sess = shm_reg.ShmHostSession.init(take host_reg, cfg) or do assert(false); return end
  mut host_ch = host_sess.take_queue_channel!(0_u32) or do assert(false); return end

  # Complete initial SHM guest handshake
  init_reg = region.clone_region
  task_scope do |hs_scope|
    gt = hs_scope.spawn(take init_reg) do |take ir|
      _gs = shm_reg.ShmGuestSession.attach(
        take ir,
        shm_c.FEAT_COHERENT_SHM | shm_c.FEAT_BULK_ARENA | shm_c.FEAT_MULTI_QUEUE,
        1_u32,
        5000000000_u64
      ) or do assert(false); return end
    end
    _w = host_sess.wait_guest_handshake(5000000000_u64) or do assert(false); return end
    gt.join
  end

  pid = os.pid
  sock_path = "/tmp/helios-cuda-shm-broker-#{pid}.sock"
  _ = fs.remove_file(sock_path)
  stop_flag: Int32 = 0_i32
  stop_addr = ffi.ptr_to_u64(Mem.addr_of(mut stop_flag))

  srv_reg = region.clone_region
  task_scope do |scope|
    srv = scope.spawn(take srv_reg) do |take sr|
      _res = ga_unix.serve_region(sock_path, take sr, 1_u32, 2_u32, stop_addr)
    end

    pump = scope.spawn(take host_ch) do |take hc_in|
      mut hc = take hc_in
      mut rx = Array[UInt8].with_capacity(4096_u64)
      mut served: UInt32 = 0_u32
      mut spins: UInt32 = 0_u32
      while served < 2_u32 && spins < 500000_u32
        match shm_reg.ring_try_pop_array!(mut hc.cmd_rx, mut rx)
          when Ok(opt) then
            match opt
              when Some(hdr) then
                body = rx.as_bytes.slice(32_u64, rx.size)
                resp = dispatch_mock_cuda_op(hdr.opcode, body)
                _push_res = shm_reg.ring_try_push_bytes!(mut hc.comp_tx, hdr.opcode, 0_u16, hdr.seq_id, 0_u64, resp.as_bytes)
                served += 1_u32
              when None then
                sthread.yield_now!
                spins += 1_u32
            end
          when Err(_) then break
        end
      end
    end

    wi = 0
    while wi < 100 && !fs.exists?(sock_path)
      sthread.sleep_ms(5)
      wi += 1
    end
    assert(fs.exists?(sock_path))

    mut shm_client = tr.CudaTransportClient.connect_shm_broker(sock_path) or do assert(false); return end
    test.eq!(shm_client.kind, tr.TRANSPORT_SHM)
    test.eq!(shm_client.live_init!(0_u32), cc.CUDA_SUCCESS)
    cnt = shm_client.live_device_get_count! or do assert(false); return end
    test.eq!(cnt, 1_i32)
    shm_client.close!
    pump.join
    Atomic.store_i32_release(stop_addr, 1_i32)
    # Poke broker socket once so accept wakes up and observes stop_flag
    _poke = net.UnixStream.connect(sock_path)
    srv.join
  end
  _ = fs.remove_file(sock_path)

  # Exercise `connect_from_env` cleanly (unreachable port -> deterministic Err)
  _ = os.set_env!("HELIOS_TRANSPORT", "tcp")
  _ = os.set_env!("HELIOS_HOST_ADDR", "127.0.0.1:1")
  assert(tr.CudaTransportClient.connect_from_env.err?)

  # Verify raw TCP fd handoff roundtrip for cdylib global state persistence
  mut raw_c = tr.CudaTransportClient.from_raw_tcp_fd(88_i32, 13_u64, 7_u64)
  test.eq!(raw_c.next_seq_id, 13_u64)
  test.eq!(raw_c.active_features, 7_u64)
  test.eq!(raw_c.into_raw_tcp_fd!, 88_i32)
end

def main -> Int32
  test_all_new_rpc_encoders_and_helpers!
  test_loopback_tcp_all_live_cuda_rpcs!
  test_shm_broker_and_connect_from_env!
  0_i32
end
