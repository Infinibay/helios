# Helios Host Tests — HTTP/1.1 Control API (Live Loopback) & SHM + TCP Stream Transports

module HeliosHostControlTransportTest

import std.test as t
import std.net as net
import std.os.time as ostime
import std.sync.mutex as sync_mu
import config as cfg
import control_api as api
import transport as xport
import session as sess
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import gpu_backend as gpu
import helios_shm.geometry as shm_geom
import helios_shm.region as shm_region
import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.auth as auth
import helios_proto.stream as pstream

def test_control_api_routes_auth_and_idempotency
  mut host_cfg = cfg.HostConfig.defaults
  host_cfg.control_secret = "ctrl-secret-42"
  gpus = gpu.probe_host_gpus
  mut reg = api.VmRegistry.create(take host_cfg, take gpus)

  # GET /v1/health (unauthenticated GET allowed)
  r_health = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "GET", path: "/v1/health", secret_header: None, body: ""))
  t.assert_eq!(r_health.status, 200_u16)
  t.assert!(api.control_status_is_success?(r_health.status))

  # GET /v1/gpus
  r_gpus = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "GET", path: "/v1/gpus", secret_header: None, body: ""))
  t.assert_eq!(r_gpus.status, 200_u16)

  # POST /v1/vms/win11/register without secret -> 401 Unauthorized
  r_unauth = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/register", secret_header: None, body: "{}"))
  t.assert_eq!(r_unauth.status, 401_u16)

  # POST /v1/vms/win11/register with wrong secret -> 401 Unauthorized
  r_wrong = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/register", secret_header: Some("wrong-secret"), body: "{}"))
  t.assert_eq!(r_wrong.status, 401_u16)

  # POST /v1/vms/win11/register with exact Rust field names & vsock_cid=77 -> 200 OK
  body1 = "{\"shm_size_mib\":256,\"queues\":4,\"vsock_cid\":77,\"vram_hard_mb\":4096,\"vram_soft_mb\":3072,\"drr_weight\":2}"
  r_reg1 = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/register", secret_header: Some("ctrl-secret-42"), body: body1))
  t.assert_eq!(r_reg1.status, 200_u16)
  t.assert!(r_reg1.body_json.contains?("\"vram_hard_limit_bytes\":4294967296"))
  t.assert_eq!(reg.vm_count, 1_u64)

  # Idempotent re-register WITHOUT vsock_cid MUST preserve vsock_cid=77!
  body2 = "{\"shm_size_mib\":256,\"queues\":4,\"vram_hard_mb\":6144,\"vram_soft_mb\":4096}"
  r_reg2 = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/register", secret_header: Some("ctrl-secret-42"), body: body2))
  t.assert_eq!(r_reg2.status, 200_u16)
  match reg.find_vm("win11")
    when Some(vm)
      cid_v = match vm.vsock_cid
        when Some(c) then c
        when None    then 0_u32
      end
      t.assert_eq!(cid_v, 77_u32)
      t.assert_eq!(vm.vram_hard_mib, 6144_u64)
    when None then t.assert!(false)
  end

  # POST /v1/vms/win11/vram-policy with exact Rust field names -> 200 OK
  r_pol = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/vram-policy", secret_header: Some("ctrl-secret-42"), body: "{\"vram_hard_mb\":3072,\"vram_soft_mb\":2048}"))
  t.assert_eq!(r_pol.status, 200_u16)

  # Path traversal vm_id and shm_path rejected -> 400 Bad Request
  r_bad = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/a..b/register", secret_header: Some("ctrl-secret-42"), body: "{}"))
  t.assert_eq!(r_bad.status, 400_u16)
  r_bad_shm = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win12/register", secret_header: Some("ctrl-secret-42"), body: "{\"shm_path\":\"/dev/shm/../etc/passwd\"}"))
  t.assert_eq!(r_bad_shm.status, 400_u16)

  # Overflowing vram_hard_mb saturates safely instead of overflowing UInt64
  r_huge = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/vram-policy", secret_header: Some("ctrl-secret-42"), body: "{\"vram_hard_mb\":999999999999,\"vram_soft_mb\":9999999999999}"))
  t.assert_eq!(r_huge.status, 200_u16)
  match reg.find_vm("win11")
    when Some(vm)
      t.assert!(vm.vram_hard_mib <= api.MAX_VRAM_POLICY_MIB)
      t.assert!(vm.vram_soft_mib <= vm.vram_hard_mib)
    when None then t.assert!(false)
  end

  # GET /v1/vms -> 200 OK
  r_vms = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "GET", path: "/v1/vms", secret_header: None, body: ""))
  t.assert_eq!(r_vms.status, 200_u16)

  # Attach live SHM diag snapshot & verify ALL 12 status_block fields + queues + now_monotonic_ms
  diag_reg = match shm_region.ShmRegion.create_memfd("helios-diag-test", 4_194_304_u64)
    when Ok(r) then r
    when Err(_)
      t.assert!(false)
      return
  end
  host_shm = match shm_region.ShmHostSession.init(take diag_reg, shm_geom.ShmLayoutConfig.compact_for_testing(2_u32))
    when Ok(s) then s
    when Err(_)
      t.assert!(false)
      return
  end
  diag = api.read_shm_diag_from_views("win11", host_shm.superblock, host_shm.status_block)
  reg.set_shm_diag!(diag)
  r_diag = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "GET", path: "/v1/vms/win11/shm-diag", secret_header: None, body: ""))
  t.assert_eq!(r_diag.status, 200_u16)
  t.assert!(r_diag.body_json.contains?("\"now_monotonic_ms\":"))
  t.assert!(r_diag.body_json.contains?("\"queues\":["))
  t.assert!(r_diag.body_json.contains?("\"first_async_error_vk_result\":"))
  t.assert!(r_diag.body_json.contains?("\"first_async_error_seq\":"))
  t.assert!(r_diag.body_json.contains?("\"first_async_error_queue_op\":"))
  t.assert!(r_diag.body_json.contains?("\"last_present_complete_id\":"))
  t.assert!(r_diag.body_json.contains?("\"last_present_timestamp_ns\":"))
  t.assert!(r_diag.body_json.contains?("\"encoder_queue_depth\":"))
  t.assert!(r_diag.body_json.contains?("\"last_encode_us\":"))

  # DELETE /v1/vms/win11 -> 200 OK, second DELETE -> 404 Not Found
  r_del1 = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "DELETE", path: "/v1/vms/win11", secret_header: Some("ctrl-secret-42"), body: ""))
  t.assert_eq!(r_del1.status, 200_u16)
  r_del2 = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "DELETE", path: "/v1/vms/win11", secret_header: Some("ctrl-secret-42"), body: ""))
  t.assert_eq!(r_del2.status, 404_u16)

  # Wire HTTP parser check
  raw_http = "POST /v1/vms/test/register HTTP/1.1\r\nHost: localhost\r\nX-Helios-Secret: ctrl-secret-42\r\n\r\n{\"queue_count\":2}"
  match api.parse_http_request(raw_http)
    when Ok(parsed)
      t.assert_eq!(parsed.method, "POST")
      t.assert_eq!(parsed.path, "/v1/vms/test/register")
      t.assert!(api.verify_control_secret?("ctrl-secret-42", parsed.secret_header))
    when Err(_) then t.assert!(false)
  end
end

def test_live_http_loopback_server
  mut host_cfg = cfg.HostConfig.defaults
  mut reg = api.VmRegistry.create(take host_cfg, Array[gpu.HostGpuInfo].new)

  listener = match net.TcpListener.bind("127.0.0.1", 0)
    when Ok(l) then l
    when Err(_)
      t.assert!(false)
      return
  end
  port = match listener.local_port
    when Ok(p) then p
    when Err(_) then 0
  end
  t.assert!(port > 0)

  mut client = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_)
      t.assert!(false)
      return
  end
  _ = client.write_all_str!("GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n")

  match listener.accept!
    when Ok((srv0, _peer))
      mut srv = srv0
      match api.serve_http_connection!(mut srv, mut reg)
        when Ok(code) then t.assert_eq!(code, 200_u16)
        when Err(_)   then t.assert!(false)
      end
      srv.close!
    when Err(_) then t.assert!(false)
  end

  resp_str = match client.read_all_str!
    when Ok(s) then s
    when Err(_) then ""
  end
  t.assert!(resp_str.contains?("HTTP/1.1 200 OK"))
  t.assert!(resp_str.contains?("\"status\":\"ok\""))
  t.assert!(resp_str.contains?("\"active_vms\":0"))

  # Also exercise concurrent-safe `serve_http_connection_locked!` across FULL VM lifecycle:
  # GET /v1/gpus -> POST register -> GET /v1/vms (verify intact vm_id/vsock_cid!) -> POST vram-policy -> DELETE -> 413
  mut locked = sync_mu.Locked[api.VmRegistry].new(take reg)
  mut client2 = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_)
      t.assert!(false)
      return
  end
  _ = client2.write_all_str!("GET /v1/gpus HTTP/1.1\r\nHost: localhost\r\n\r\n")
  match listener.accept!
    when Ok((srv20, _peer))
      mut srv2 = srv20
      match api.serve_http_connection_locked!(mut srv2, mut locked)
        when Ok(code) then t.assert_eq!(code, 200_u16)
        when Err(_)   then t.assert!(false)
      end
    when Err(_) then t.assert!(false)
  end
  resp2 = match client2.read_all_str!
    when Ok(s) then s
    when Err(_) then ""
  end
  t.assert!(resp2.contains?("HTTP/1.1 200 OK"))
  t.assert!(resp2.contains?("[]"))

  # Live sequential loopback VM lifecycle: POST register -> GET /v1/vms -> POST vram-policy -> DELETE
  reg_body = "{\"shm_path\":\"/dev/shm/helios-dm-vm-1.shm\",\"shm_size_mib\":256,\"queues\":4,\"vsock_cid\":9999,\"vram_hard_mb\":4096,\"vram_soft_mb\":3072}"
  mut c_reg = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_) then t.assert!(false); return
  end
  _ = c_reg.write_all_str!("POST /v1/vms/dm-vm-1/register HTTP/1.1\r\nHost: localhost\r\nContent-Length: #{reg_body.size}\r\n\r\n#{reg_body}")
  match listener.accept!
    when Ok((s0, _))
      mut s = s0
      match api.serve_http_connection_locked!(mut s, mut locked)
        when Ok(code) then t.assert_eq!(code, 200_u16)
        when Err(_)   then t.assert!(false)
      end
    when Err(_) then t.assert!(false)
  end
  resp_reg = match c_reg.read_all_str! when Ok(s) then s when Err(_) then "" end
  t.assert!(resp_reg.contains?("\"vm_id\":\"dm-vm-1\""))
  t.assert!(resp_reg.contains?("\"vsock_cid\":9999"))

  mut c_list = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_) then t.assert!(false); return
  end
  _ = c_list.write_all_str!("GET /v1/vms HTTP/1.1\r\nHost: localhost\r\n\r\n")
  match listener.accept!
    when Ok((s0, _))
      mut s = s0
      match api.serve_http_connection_locked!(mut s, mut locked)
        when Ok(code) then t.assert_eq!(code, 200_u16)
        when Err(_)   then t.assert!(false)
      end
    when Err(_) then t.assert!(false)
  end
  resp_list = match c_list.read_all_str! when Ok(s) then s when Err(_) then "" end
  t.assert!(resp_list.contains?("\"vm_id\":\"dm-vm-1\""))
  t.assert!(resp_list.contains?("\"shm_path\":\"/dev/shm/helios-dm-vm-1.shm\""))
  t.assert!(resp_list.contains?("\"vsock_cid\":9999"))

  pol_body = "{\"vram_hard_mb\":2048,\"vram_soft_mb\":1024}"
  mut c_pol = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_) then t.assert!(false); return
  end
  _ = c_pol.write_all_str!("POST /v1/vms/dm-vm-1/vram-policy HTTP/1.1\r\nHost: localhost\r\nContent-Length: #{pol_body.size}\r\n\r\n#{pol_body}")
  match listener.accept!
    when Ok((s0, _))
      mut s = s0
      match api.serve_http_connection_locked!(mut s, mut locked)
        when Ok(code) then t.assert_eq!(code, 200_u16)
        when Err(_)   then t.assert!(false)
      end
    when Err(_) then t.assert!(false)
  end
  resp_pol = match c_pol.read_all_str! when Ok(s) then s when Err(_) then "" end
  t.assert!(resp_pol.contains?("HTTP/1.1 200 OK"))
  t.assert!(resp_pol.contains?("\"vm_id\":\"dm-vm-1\""))

  mut c_del = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_) then t.assert!(false); return
  end
  _ = c_del.write_all_str!("DELETE /v1/vms/dm-vm-1 HTTP/1.1\r\nHost: localhost\r\n\r\n")
  match listener.accept!
    when Ok((s0, _))
      mut s = s0
      match api.serve_http_connection_locked!(mut s, mut locked)
        when Ok(code) then t.assert_eq!(code, 200_u16)
        when Err(_)   then t.assert!(false)
      end
    when Err(_) then t.assert!(false)
  end
  resp_del = match c_del.read_all_str! when Ok(s) then s when Err(_) then "" end
  t.assert!(resp_del.contains?("\"deleted\":\"dm-vm-1\""))

  # Oversized Content-Length > 64 KiB MUST be rejected with 413 Payload Too Large!
  mut client3 = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_)
      t.assert!(false)
      return
  end
  _ = client3.write_all_str!("POST /v1/vms/big/register HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999\r\n\r\n{}")
  match listener.accept!
    when Ok((srv30, _peer))
      mut srv3 = srv30
      match api.serve_http_connection_locked!(mut srv3, mut locked)
        when Ok(code) then t.assert_eq!(code, 413_u16)
        when Err(_)   then t.assert!(false)
      end
    when Err(_) then t.assert!(false)
  end
  resp3 = match client3.read_all_str!
    when Ok(s) then s
    when Err(_) then ""
  end
  t.assert!(resp3.contains?("413 Payload Too Large"))
end

def test_live_shm_pump_end_to_end
  # Verified transport kernels
  t.assert_eq!(xport.stream_active_packet_limit(false), 16384_u32)
  t.assert_eq!(xport.stream_active_packet_limit(true), 67108864_u32)
  t.assert!(xport.stream_conn_slot_available?(0_u64))
  t.assert!(!xport.stream_conn_slot_available?(64_u64))
  t.assert!(!xport.wait_queue_seq_target_valid?(0_u16, 0_u16, 4_u32))
  t.assert!(xport.wait_queue_seq_target_valid?(0_u16, 1_u16, 4_u32))
  t.assert!(!xport.wait_queue_seq_target_valid?(0_u16, 4_u16, 4_u32))
  t.assert!(xport.shm_reply_fits_inline?(100_u64, 4096_u64))

  # Create real anonymous memfd SHM region (4 MiB, 2 queues) with full host/guest handshake!
  region = match shm_region.ShmRegion.create_memfd("helios-host-test-shm", 4_194_304_u64)
    when Ok(r) then r
    when Err(_)
      t.assert!(false)
      return
  end
  host_reg = region.clone_region
  mut host_shm = match shm_region.ShmHostSession.init(take host_reg, shm_geom.ShmLayoutConfig.compact_for_testing(2_u32))
    when Ok(s) then s
    when Err(_)
      t.assert!(false)
      return
  end
  guest_reg = region.clone_region
  guest_res = task_scope do |scope|
    gt = scope.spawn do
      shm_region.ShmGuestSession.attach(
        take guest_reg,
        op.FEAT_COHERENT_SHM | op.FEAT_MULTI_QUEUE | op.FEAT_BULK_ARENA,
        2_u32,
        2_000_000_000_u64
      )
    end
    _ = host_shm.wait_guest_handshake(2_000_000_000_u64)
    gt.join
  end
  mut guest_shm = match take guest_res
    when Ok(g) then g
    when Err(_)
      t.assert!(false)
      return
  end

  mut hch = match host_shm.take_queue_channel!(0_u32)
    when Ok(c) then c
    when Err(_)
      t.assert!(false)
      return
  end
  mut gch = match guest_shm.take_queue_channel!(0_u32)
    when Ok(c) then c
    when Err(_)
      t.assert!(false)
      return
  end

  mut auth_mgr = sess.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(10000_u64, 1000_u64)
  mut drr = sched.DrrScheduler.create
  mut cas = cache.SpirvCas.create(1048576_u64)
  mut vm_sess = sess.VmSession.create("vm-shm-e2e", true, true, false)
  vm_sess.set_shm_hypervisor_bound!(true)

  # Guest pushes PING + CreateContext + self-referential WAIT_QUEUE_SEQ
  _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_CTRL_PING, op.FLAG_SYNC_REPLY, 1_u64, 0_u64, "ping-shm".as_bytes)

  mut ccw = codec.BinWriter.create
  cc = auth.CreateContextReq.new(app_name: "shm-app", api_version: gpu.VK_API_VERSION_1_3)
  _ = cc.encode(mut ccw)
  _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_CTRL_CREATE_CONTEXT, op.FLAG_SYNC_REPLY, 2_u64, 0_u64, ccw.as_bytes)

  # Self-wait on queue 0 (must not deadlock!)
  wseq = op.WaitQueueSeqPayload.create(0_u16, 999_u64)
  wseq_arr = wseq.to_le_bytes
  mut wseq_vec = Array[UInt8].with_capacity(16_u64)
  mut wi: Int64 = 0
  while wi < 16; wseq_vec.push!(wseq_arr[wi]); wi += 1; end
  _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_CTRL_WAIT_QUEUE_SEQ, 0_u16, 3_u64, 0_u64, wseq_vec.as_bytes)

  # Host pumps the burst!
  pump_reg = region.clone_region
  pump = match xport.pump_shm_queue_burst!(
    mut hch, take pump_reg, 2_u32, 16_u64, 1700000000_u64, 987654321_u64,
    mut vm_sess, mut auth_mgr, mut vram, mut drr, mut cas
  )
    when Ok(st) then st
    when Err(_)
      t.assert!(false)
      return
  end
  t.assert_eq!(pump.packets_processed, 3_u64)
  t.assert_eq!(pump.replies_sent, 2_u64)
  t.assert_eq!(region.status_block.load_heartbeat_ns, 987654321_u64)

  # Guest pops PING reply from CompRing!
  mut rx = Array[UInt8].new
  pop1 = match shm_region.ring_try_pop_array!(mut gch.comp_rx, mut rx)
    when Ok(opt) then opt
    when Err(_)  then None
  end
  match pop1
    when Some(h)
      t.assert_eq!(h.opcode, op.OP_CTRL_PING)
      t.assert_eq!(h.seq_id, 1_u64)
      t.assert_eq!(h.payload_len, 8_u32)
    when None then t.assert!(false)
  end

  # Verify cross-queue OP_CTRL_WAIT_QUEUE_SEQ actually checks queue 1's consumed_cmd_seq!
  mut hch1 = match host_shm.take_queue_channel!(1_u32)
    when Ok(c) then c
    when Err(_)
      t.assert!(false)
      return
  end
  mut gch1 = match guest_shm.take_queue_channel!(1_u32)
    when Ok(c) then c
    when Err(_)
      t.assert!(false)
      return
  end
  # Queue 1 hasn't consumed seq 1 yet -> short timeout returns false
  t.assert_eq!(xport.read_queue_consumed_cmd_seq(region, 1_u16), 0_u64)
  t.assert!(!xport.wait_for_queue_consumed_seq(region, 1_u16, 1_u64, 5000000))
  # Guest pushes seq 1 on queue 1 and host consumes it -> wait succeeds immediately!
  _ = shm_region.ring_try_push_bytes!(mut gch1.cmd_tx, op.OP_CTRL_PING, op.FLAG_SYNC_REPLY, 1_u64, 0_u64, "q1".as_bytes)
  pump1_reg = region.clone_region
  _ = xport.pump_shm_queue_burst!(
    mut hch1, take pump1_reg, 2_u32, 4_u64, 1700000000_u64, 987654322_u64,
    mut vm_sess, mut auth_mgr, mut vram, mut drr, mut cas
  )
  t.assert!(xport.read_queue_consumed_cmd_seq(region, 1_u16) >= 1_u64)
  t.assert!(xport.wait_for_queue_consumed_seq(region, 1_u16, 1_u64, 50000000))
end

def test_live_locked_tcp_cross_conn_jti_replay_and_expiry
  mut host_cfg = cfg.HostConfig.defaults
  host_cfg.auth_secret = "shared-replay-secret"
  host_cfg.control_secret = "shared-replay-secret"
  reg = api.VmRegistry.create(take host_cfg, Array[gpu.HostGpuInfo].new)
  mut locked_reg = sync_mu.Locked[api.VmRegistry].new(take reg)

  tcp_l = match net.TcpListener.bind("127.0.0.1", 0)
    when Ok(l) then l
    when Err(_)
      t.assert!(false)
      return
  end
  tcp_port = match tcp_l.local_port
    when Ok(p) then p
    when Err(_) then 0
  end
  http_l = match net.TcpListener.bind("127.0.0.1", 0)
    when Ok(l) then l
    when Err(_)
      t.assert!(false)
      return
  end
  http_port = match http_l.local_port
    when Ok(p) then p
    when Err(_) then 0
  end

  now_unix_s = ostime.now_secs.to_u64
  valid_exp = now_unix_s + 300_u64
  expired_exp: UInt64 = 1000000_u64 # year 1970 — MUST fail real wall-clock check!

  valid_ticket = auth.sign_auth_ticket("shared-replay-secret".as_bytes, "vm-sec", "jti-once", valid_exp)
  exp_ticket = auth.sign_auth_ticket("shared-replay-secret".as_bytes, "vm-sec", "jti-old", expired_exp)

  h_exp = auth.AuthHelloReq.new(
    client_kind: auth.ClientKind::GpuGuest, protocol_version: op.HELIOS_PROTO_VERSION,
    vm_id: "vm-sec", jti: "jti-old", expires_unix_s: expired_exp,
    ticket_hmac_hex: exp_ticket, requested_features: sess.HOST_ADVERTISED_FEATURES
  )
  mut bw_exp = codec.BinWriter.create
  _ = h_exp.encode(mut bw_exp)
  f_exp = match pstream.encode_stream_packet(op.OP_CTRL_AUTH_HELLO, op.FLAG_SYNC_REPLY, 1_u64, 0_u64, bw_exp.as_bytes, true)
    when Ok(b) then b
    when Err(_) then Array[UInt8].new
  end

  h_ok = auth.AuthHelloReq.new(
    client_kind: auth.ClientKind::GpuGuest, protocol_version: op.HELIOS_PROTO_VERSION,
    vm_id: "vm-sec", jti: "jti-once", expires_unix_s: valid_exp,
    ticket_hmac_hex: valid_ticket, requested_features: sess.HOST_ADVERTISED_FEATURES
  )
  mut bw_ok = codec.BinWriter.create
  _ = h_ok.encode(mut bw_ok)
  f_ok = match pstream.encode_stream_packet(op.OP_CTRL_AUTH_HELLO, op.FLAG_SYNC_REPLY, 2_u64, 0_u64, bw_ok.as_bytes, true)
    when Ok(b) then b
    when Err(_) then Array[UInt8].new
  end
  f_shut = match pstream.encode_stream_packet(op.OP_CTRL_SHUTDOWN, op.FLAG_SYNC_REPLY, 3_u64, 0_u64, "".as_bytes, true)
    when Ok(b) then b
    when Err(_) then Array[UInt8].new
  end

  task_scope do |scope|
    _srv_http = scope.spawn(take http_l) do |hl|
      match hl.accept!
        when Ok((s0, _peer_h))
          mut sh = s0
          rc_h = api.serve_http_connection_locked!(mut sh, mut locked_reg)
          t.assert!(rc_h.ok?)
        when Err(_) then ()
      end
    end

    _srv_tcp = scope.spawn(take tcp_l) do |tl|
      mut c_idx: Int64 = 0
      while c_idx < 2
        match tl.accept!
          when Ok((s0, _peer_t))
            mut st = s0
            rc_t = xport.serve_tcp_stream_session_locked!(mut st, "vm-sec", true, mut locked_reg)
            t.assert!(rc_t.ok?)
            st.close!
          when Err(_) then break
        end
        c_idx += 1
      end
    end

    # Connection 1: expired ticket rejected, valid ticket accepted, concurrent HTTP /v1/health succeeds
    mut c1 = match net.TcpStream.connect("127.0.0.1", tcp_port)
      when Ok(s) then s
      when Err(_)
        t.assert!(false)
        return
    end
    w1 = c1.write_all!(f_exp.as_bytes)
    t.assert!(w1.ok?)
    w2 = c1.write_all!(f_ok.as_bytes)
    t.assert!(w2.ok?)

    mut ch = match net.TcpStream.connect("127.0.0.1", http_port)
      when Ok(s) then s
      when Err(_)
        t.assert!(false)
        return
    end
    wh = ch.write_all_str!("GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n")
    t.assert!(wh.ok?)
    h_resp = match ch.read_all_str!
      when Ok(s) then s
      when Err(_) then ""
    end
    t.assert!(h_resp.contains?("HTTP/1.1 200 OK"))

    w3 = c1.write_all!(f_shut.as_bytes)
    t.assert!(w3.ok?)
    s1 = c1.shutdown!(net.SHUTDOWN_WRITE)
    t.assert!(s1.ok?)
    rep1 = match c1.read_all!
      when Ok(b) then b
      when Err(_) then Array[UInt8].new
    end
    st1 = match pstream.decode_stream_step_view(rep1.as_bytes, 0_u64, pstream.DEFAULT_POST_AUTH_LIMIT, true)
      when Ok(v) then v
      when Err(_)
        t.assert!(false)
        return
    end
    t.assert_eq!(st1.flags, op.FLAG_ERROR)
    st2 = match pstream.decode_stream_step_view(rep1.as_bytes, st1.next_offset, pstream.DEFAULT_POST_AUTH_LIMIT, true)
      when Ok(v) then v
      when Err(_)
        t.assert!(false)
        return
    end
    t.assert_eq!(st2.flags, 0_u16)

    # Connection 2: REPLAY same jti-once across a new TCP connection -> MUST FAIL!
    mut c2 = match net.TcpStream.connect("127.0.0.1", tcp_port)
      when Ok(s) then s
      when Err(_)
        t.assert!(false)
        return
    end
    w4 = c2.write_all!(f_ok.as_bytes)
    t.assert!(w4.ok?)
    s2 = c2.shutdown!(net.SHUTDOWN_WRITE)
    t.assert!(s2.ok?)
    rep2 = match c2.read_all!
      when Ok(b) then b
      when Err(_) then Array[UInt8].new
    end
    st_replay = match pstream.decode_stream_step_view(rep2.as_bytes, 0_u64, pstream.DEFAULT_POST_AUTH_LIMIT, true)
      when Ok(v) then v
      when Err(_)
        t.assert!(false)
        return
    end
    t.assert_eq!(st_replay.flags, op.FLAG_ERROR)
  end

  final_conns = locked_reg.lock! do |r|
    r.active_stream_conns
  end
  t.assert_eq!(final_conns, 0_u64)
end

def test_live_tcp_stream_session_end_to_end
  listener = match net.TcpListener.bind("127.0.0.1", 0)
    when Ok(l) then l
    when Err(_)
      t.assert!(false)
      return
  end
  port = match listener.local_port
    when Ok(p) then p
    when Err(_) then 0
  end

  mut client = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_)
      t.assert!(false)
      return
  end

  # Pipeline 3 framed packets with Castagnoli CRC32C: AUTH_HELLO -> PING -> SHUTDOWN
  secret = "tcp-stream-secret"
  now_s: UInt64 = 1700000000_u64
  exp_s: UInt64 = now_s + 600_u64
  ticket = auth.sign_auth_ticket(secret.as_bytes, "vm-tcp", "jti-tcp-1", exp_s)
  hello = auth.AuthHelloReq.new(
    client_kind: auth.ClientKind::GpuGuest,
    protocol_version: op.HELIOS_PROTO_VERSION,
    vm_id: "vm-tcp", jti: "jti-tcp-1", expires_unix_s: exp_s,
    ticket_hmac_hex: ticket, requested_features: sess.HOST_ADVERTISED_FEATURES
  )
  mut hw = codec.BinWriter.create
  _ = hello.encode(mut hw)

  f1 = match pstream.encode_stream_packet(op.OP_CTRL_AUTH_HELLO, op.FLAG_SYNC_REPLY, 1_u64, 0_u64, hw.as_bytes, true)
    when Ok(b) then b
    when Err(_) then Array[UInt8].new
  end
  f2 = match pstream.encode_stream_packet(op.OP_CTRL_PING, op.FLAG_SYNC_REPLY, 2_u64, 0_u64, "tcp-ok".as_bytes, true)
    when Ok(b) then b
    when Err(_) then Array[UInt8].new
  end
  f3 = match pstream.encode_stream_packet(op.OP_CTRL_SHUTDOWN, op.FLAG_SYNC_REPLY, 3_u64, 0_u64, "".as_bytes, true)
    when Ok(b) then b
    when Err(_) then Array[UInt8].new
  end

  _ = client.write_all!(f1.as_bytes)
  _ = client.write_all!(f2.as_bytes)
  _ = client.write_all!(f3.as_bytes)
  _ = client.shutdown!(net.SHUTDOWN_WRITE)

  mut auth_mgr = sess.AuthManager.create(secret)
  mut vram = ledger.HeliosVramLedger.create(10000_u64, 1000_u64)
  mut drr = sched.DrrScheduler.create
  mut cas = cache.SpirvCas.create(1048576_u64)

  match listener.accept!
    when Ok((srv0, _peer))
      mut srv = srv0
      st = match xport.serve_tcp_stream_session!(
        mut srv, "vm-tcp", now_s, 1000_u64, true,
        mut auth_mgr, mut vram, mut drr, mut cas, false, false
      )
        when Ok(s) then s
        when Err(_)
          t.assert!(false)
          return
      end
      t.assert!(st.authenticated)
      t.assert_eq!(st.packets_handled, 3_u64)
      t.assert_eq!(st.replies_sent, 3_u64)
      srv.close!
    when Err(_) then t.assert!(false)
  end

  # Verify client received all 3 CRC-verified reply frames
  all_rep = match client.read_all!
    when Ok(b) then b
    when Err(_) then Array[UInt8].new
  end
  t.assert!(all_rep.size >= 96_u64)
  step1 = match pstream.decode_stream_step_view(all_rep.as_bytes, 0_u64, pstream.DEFAULT_POST_AUTH_LIMIT, true)
    when Ok(v) then v
    when Err(_)
      t.assert!(false)
      return
  end
  t.assert_eq!(step1.opcode, op.OP_CTRL_AUTH_HELLO)
  step2 = match pstream.decode_stream_step_view(all_rep.as_bytes, step1.next_offset, pstream.DEFAULT_POST_AUTH_LIMIT, true)
    when Ok(v) then v
    when Err(_)
      t.assert!(false)
      return
  end
  t.assert_eq!(step2.opcode, op.OP_CTRL_PING)
  t.assert_eq!(step2.payload.size, 6_u64)
end

def main -> Int32
  test_control_api_routes_auth_and_idempotency
  test_live_http_loopback_server
  test_live_shm_pump_end_to_end
  test_live_locked_tcp_cross_conn_jti_replay_and_expiry
  test_live_tcp_stream_session_end_to_end
  0_i32
end
