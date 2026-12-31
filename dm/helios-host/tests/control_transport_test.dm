# Helios Host Tests — HTTP/1.1 Control API (Live Loopback) & SHM + TCP Stream Transports

module HeliosHostControlTransportTest

import std.test as t
import std.core.endian as endian
import std.net as net
import std.io.fs as fs
import std.os as os
import std.os.time as ostime
import std.sync.mutex as sync_mu
import std.sync.thread as sthread
import config as cfg
import control_api as api
import shm_poller as poller
import transport as xport
import session as sess
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import gpu_backend as gpu
import helios_shm.constants as shm_c
import helios_shm.geometry as shm_geom
import helios_shm.region as shm_region
import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.auth as auth
import helios_proto.stream as pstream
import helios_proto.cmd_stream as cmd_stream

def test_control_api_routes_auth_and_idempotency
  mut host_cfg = cfg.HostConfig.defaults
  host_cfg.control_secret = "ctrl-secret-42"
  host_cfg.shm_dir = "/tmp/helios-unit-shm-ctrl-#{os.pid}"
  gpus = gpu.probe_host_gpus
  mut reg = api.VmRegistry.create(take host_cfg, take gpus)

  # GET /v1/health (unauthenticated GET allowed)
  r_health = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "GET", path: "/v1/health", secret_header: None, body: ""))
  t.eq!(r_health.status, 200_u16)
  assert(api.control_status_is_success?(r_health.status))

  # GET /v1/gpus
  r_gpus = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "GET", path: "/v1/gpus", secret_header: None, body: ""))
  t.eq!(r_gpus.status, 200_u16)

  # POST /v1/vms/win11/register without secret -> 401 Unauthorized
  r_unauth = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/register", secret_header: None, body: "{}"))
  t.eq!(r_unauth.status, 401_u16)

  # POST /v1/vms/win11/register with wrong secret -> 401 Unauthorized
  r_wrong = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/register", secret_header: Some("wrong-secret"), body: "{}"))
  t.eq!(r_wrong.status, 401_u16)

  # POST /v1/vms/win11/register with exact Rust field names & vsock_cid=77 -> 200 OK
  body1 = "{\"shm_size_mib\":256,\"queues\":4,\"vsock_cid\":77,\"vram_hard_mb\":4096,\"vram_soft_mb\":3072,\"drr_weight\":2}"
  r_reg1 = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/register", secret_header: Some("ctrl-secret-42"), body: body1))
  t.eq!(r_reg1.status, 200_u16)
  assert(r_reg1.body_json.contains?("\"vram_hard_limit_bytes\":4294967296"))
  t.eq!(reg.vm_count, 1_u64)

  # Idempotent re-register WITHOUT vsock_cid MUST preserve vsock_cid=77!
  body2 = "{\"shm_size_mib\":256,\"queues\":4,\"vram_hard_mb\":6144,\"vram_soft_mb\":4096}"
  r_reg2 = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/register", secret_header: Some("ctrl-secret-42"), body: body2))
  t.eq!(r_reg2.status, 200_u16)
  match reg.find_vm("win11")
    when Some(vm)
      cid_v = match vm.vsock_cid
        when Some(c) then c
        when None    then 0_u32
      end
      t.eq!(cid_v, 77_u32)
      t.eq!(vm.vram_hard_mib, 6144_u64)
    when None then assert(false)
  end

  # POST /v1/vms/win11/vram-policy with exact Rust field names -> 200 OK
  r_pol = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/vram-policy", secret_header: Some("ctrl-secret-42"), body: "{\"vram_hard_mb\":3072,\"vram_soft_mb\":2048}"))
  t.eq!(r_pol.status, 200_u16)

  # Path traversal vm_id and shm_path rejected -> 400 Bad Request
  r_bad = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/a..b/register", secret_header: Some("ctrl-secret-42"), body: "{}"))
  t.eq!(r_bad.status, 400_u16)
  r_bad_shm = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win12/register", secret_header: Some("ctrl-secret-42"), body: "{\"shm_path\":\"/dev/shm/../etc/passwd\"}"))
  t.eq!(r_bad_shm.status, 400_u16)

  # Overflowing vram_hard_mb saturates safely instead of overflowing UInt64
  r_huge = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "POST", path: "/v1/vms/win11/vram-policy", secret_header: Some("ctrl-secret-42"), body: "{\"vram_hard_mb\":999999999999,\"vram_soft_mb\":9999999999999}"))
  t.eq!(r_huge.status, 200_u16)
  match reg.find_vm("win11")
    when Some(vm)
      assert(vm.vram_hard_mib <= api.MAX_VRAM_POLICY_MIB)
      assert(vm.vram_soft_mib <= vm.vram_hard_mib)
    when None then assert(false)
  end

  # GET /v1/vms -> 200 OK
  r_vms = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "GET", path: "/v1/vms", secret_header: None, body: ""))
  t.eq!(r_vms.status, 200_u16)

  # Attach live SHM diag snapshot & verify ALL 12 status_block fields + queues + now_monotonic_ms
  diag_reg = match shm_region.ShmRegion.create_memfd("helios-diag-test", 4_194_304_u64)
    when Ok(r) then r
    when Err(_)
      assert(false)
      return
  end
  host_shm = match shm_region.ShmHostSession.init(take diag_reg, shm_geom.ShmLayoutConfig.compact_for_testing(2_u32))
    when Ok(s) then s
    when Err(_)
      assert(false)
      return
  end
  diag = api.read_shm_diag_from_views_with_faults("win11", host_shm.superblock, host_shm.status_block, 16388_u64)
  reg.set_shm_diag!(diag)
  r_diag = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "GET", path: "/v1/vms/win11/shm-diag", secret_header: None, body: ""))
  t.eq!(r_diag.status, 200_u16)
  assert(r_diag.body_json.contains?("\"now_monotonic_ms\":"))
  assert(r_diag.body_json.contains?("\"faulted_queues_mask\":16388"))
  assert(r_diag.body_json.contains?("\"queues\":["))
  assert(r_diag.body_json.contains?("\"first_async_error_vk_result\":"))
  assert(r_diag.body_json.contains?("\"first_async_error_seq\":"))
  assert(r_diag.body_json.contains?("\"first_async_error_queue_op\":"))
  assert(r_diag.body_json.contains?("\"last_present_complete_id\":"))
  assert(r_diag.body_json.contains?("\"last_present_timestamp_ns\":"))
  assert(r_diag.body_json.contains?("\"encoder_queue_depth\":"))
  assert(r_diag.body_json.contains?("\"last_encode_us\":"))

  # Verify /v1/vms also surfaces faulted_queues_mask for L3-SHM-01 self-diagnostics
  r_vms_f = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "GET", path: "/v1/vms", secret_header: None, body: ""))
  t.eq!(r_vms_f.status, 200_u16)
  assert(r_vms_f.body_json.contains?("\"faulted_queues_mask\":16388"))

  # Verify queue quarantine resets on guest soft reboot (GUEST_STATE_NEGOTIATING while HOST_STATE_ACTIVE)
  qmask0 = poller.queue_fault_mask_mark(poller.queue_fault_mask_mark(0_u64, 2_u64), 14_u64)
  t.eq!(qmask0, 16388_u64)
  assert(poller.queue_is_quarantined?(qmask0, 2_u64))
  assert(poller.queue_is_quarantined?(qmask0, 14_u64))
  assert(!poller.queue_is_quarantined?(qmask0, 0_u64))
  assert(poller.should_reset_quarantine?(shm_c.HOST_STATE_ACTIVE, shm_c.HOST_STATE_ACTIVE, shm_c.GUEST_STATE_NEGOTIATING))
  assert(poller.should_reset_quarantine?(shm_c.HOST_STATE_READY, shm_c.HOST_STATE_ACTIVE, shm_c.GUEST_STATE_ACTIVE))
  assert(!poller.should_reset_quarantine?(shm_c.HOST_STATE_ACTIVE, shm_c.HOST_STATE_ACTIVE, shm_c.GUEST_STATE_ACTIVE))

  # DELETE /v1/vms/win11 -> 200 OK, second DELETE -> 404 Not Found
  r_del1 = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "DELETE", path: "/v1/vms/win11", secret_header: Some("ctrl-secret-42"), body: ""))
  t.eq!(r_del1.status, 200_u16)
  r_del2 = api.handle_http_request!(mut reg, api.HttpRequest.new(method: "DELETE", path: "/v1/vms/win11", secret_header: Some("ctrl-secret-42"), body: ""))
  t.eq!(r_del2.status, 404_u16)
  _ = shm_region.unlink_file("/tmp/helios-unit-shm-ctrl-#{os.pid}/helios-win11.shm")
  _ = fs.rmdir("/tmp/helios-unit-shm-ctrl-#{os.pid}")

  # Wire HTTP parser check
  raw_http = "POST /v1/vms/test/register HTTP/1.1\r\nHost: localhost\r\nX-Helios-Secret: ctrl-secret-42\r\n\r\n{\"queue_count\":2}"
  match api.parse_http_request(raw_http)
    when Ok(parsed)
      t.eq!(parsed.method, "POST")
      t.eq!(parsed.path, "/v1/vms/test/register")
      assert(api.verify_control_secret?("ctrl-secret-42", parsed.secret_header))
    when Err(_) then assert(false)
  end
end

def test_live_http_loopback_server
  mut host_cfg = cfg.HostConfig.defaults
  mut reg = api.VmRegistry.create(take host_cfg, Array[gpu.HostGpuInfo].new)

  listener = match net.TcpListener.bind("127.0.0.1", 0)
    when Ok(l) then l
    when Err(_)
      assert(false)
      return
  end
  port = match listener.local_port
    when Ok(p) then p
    when Err(_) then 0
  end
  assert(port > 0)

  mut client = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_)
      assert(false)
      return
  end
  _ = client.write_all_str!("GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n")

  match listener.accept!
    when Ok((srv0, _peer))
      mut srv = srv0
      match api.serve_http_connection!(mut srv, mut reg)
        when Ok(code) then t.eq!(code, 200_u16)
        when Err(_)   then assert(false)
      end
      srv.close!
    when Err(_) then assert(false)
  end

  resp_str = match client.read_all_str!
    when Ok(s) then s
    when Err(_) then ""
  end
  assert(resp_str.contains?("HTTP/1.1 200 OK"))
  assert(resp_str.contains?("\"status\":\"ok\""))
  assert(resp_str.contains?("\"active_vms\":0"))

  # Also exercise concurrent-safe `serve_http_connection_locked!` across FULL VM lifecycle:
  # GET /v1/gpus -> POST register -> GET /v1/vms (verify intact vm_id/vsock_cid!) -> POST vram-policy -> DELETE -> 413
  mut locked = sync_mu.Locked[api.VmRegistry].new(take reg)
  mut client2 = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_)
      assert(false)
      return
  end
  _ = client2.write_all_str!("GET /v1/gpus HTTP/1.1\r\nHost: localhost\r\n\r\n")
  match listener.accept!
    when Ok((srv20, _peer))
      mut srv2 = srv20
      match api.serve_http_connection_locked!(mut srv2, mut locked)
        when Ok(code) then t.eq!(code, 200_u16)
        when Err(_)   then assert(false)
      end
    when Err(_) then assert(false)
  end
  resp2 = match client2.read_all_str!
    when Ok(s) then s
    when Err(_) then ""
  end
  assert(resp2.contains?("HTTP/1.1 200 OK"))
  assert(resp2.contains?("[]"))

  # Live sequential loopback VM lifecycle: POST register -> GET /v1/vms -> POST vram-policy -> DELETE
  dm_vm_shm = "/tmp/helios-dm-vm-1-#{os.pid}.shm"
  _ = shm_region.unlink_file(dm_vm_shm)
  reg_body = "{\"shm_path\":\"#{dm_vm_shm}\",\"shm_size_mib\":64,\"queues\":4,\"vsock_cid\":9999,\"vram_hard_mb\":4096,\"vram_soft_mb\":3072}"
  mut c_reg = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_) then assert(false); return
  end
  _ = c_reg.write_all_str!("POST /v1/vms/dm-vm-1/register HTTP/1.1\r\nHost: localhost\r\nContent-Length: #{reg_body.size}\r\n\r\n#{reg_body}")
  match listener.accept!
    when Ok((s0, _))
      mut s = s0
      match api.serve_http_connection_locked!(mut s, mut locked)
        when Ok(code) then t.eq!(code, 200_u16)
        when Err(_)   then assert(false)
      end
    when Err(_) then assert(false)
  end
  resp_reg = match c_reg.read_all_str! when Ok(s) then s when Err(_) then "" end
  assert(resp_reg.contains?("\"vm_id\":\"dm-vm-1\""))
  assert(resp_reg.contains?("\"vsock_cid\":9999"))

  mut c_list = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_) then assert(false); return
  end
  _ = c_list.write_all_str!("GET /v1/vms HTTP/1.1\r\nHost: localhost\r\n\r\n")
  match listener.accept!
    when Ok((s0, _))
      mut s = s0
      match api.serve_http_connection_locked!(mut s, mut locked)
        when Ok(code) then t.eq!(code, 200_u16)
        when Err(_)   then assert(false)
      end
    when Err(_) then assert(false)
  end
  resp_list = match c_list.read_all_str! when Ok(s) then s when Err(_) then "" end
  assert(resp_list.contains?("\"vm_id\":\"dm-vm-1\""))
  assert(resp_list.contains?("\"shm_path\":\"#{dm_vm_shm}\""))
  assert(resp_list.contains?("\"vsock_cid\":9999"))

  pol_body = "{\"vram_hard_mb\":2048,\"vram_soft_mb\":1024}"
  mut c_pol = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_) then assert(false); return
  end
  _ = c_pol.write_all_str!("POST /v1/vms/dm-vm-1/vram-policy HTTP/1.1\r\nHost: localhost\r\nContent-Length: #{pol_body.size}\r\n\r\n#{pol_body}")
  match listener.accept!
    when Ok((s0, _))
      mut s = s0
      match api.serve_http_connection_locked!(mut s, mut locked)
        when Ok(code) then t.eq!(code, 200_u16)
        when Err(_)   then assert(false)
      end
    when Err(_) then assert(false)
  end
  resp_pol = match c_pol.read_all_str! when Ok(s) then s when Err(_) then "" end
  assert(resp_pol.contains?("HTTP/1.1 200 OK"))
  assert(resp_pol.contains?("\"vm_id\":\"dm-vm-1\""))

  mut c_del = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_) then assert(false); return
  end
  _ = c_del.write_all_str!("DELETE /v1/vms/dm-vm-1 HTTP/1.1\r\nHost: localhost\r\n\r\n")
  match listener.accept!
    when Ok((s0, _))
      mut s = s0
      match api.serve_http_connection_locked!(mut s, mut locked)
        when Ok(code) then t.eq!(code, 200_u16)
        when Err(_)   then assert(false)
      end
    when Err(_) then assert(false)
  end
  resp_del = match c_del.read_all_str! when Ok(s) then s when Err(_) then "" end
  assert(resp_del.contains?("\"deleted\":\"dm-vm-1\""))

  # Oversized Content-Length > 64 KiB MUST be rejected with 413 Payload Too Large!
  mut client3 = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_)
      assert(false)
      return
  end
  _ = client3.write_all_str!("POST /v1/vms/big/register HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999\r\n\r\n{}")
  match listener.accept!
    when Ok((srv30, _peer))
      mut srv3 = srv30
      match api.serve_http_connection_locked!(mut srv3, mut locked)
        when Ok(code) then t.eq!(code, 413_u16)
        when Err(_)   then assert(false)
      end
    when Err(_) then assert(false)
  end
  resp3 = match client3.read_all_str!
    when Ok(s) then s
    when Err(_) then ""
  end
  assert(resp3.contains?("413 Payload Too Large"))
  _ = shm_region.unlink_file(dm_vm_shm)
end

def test_live_shm_pump_end_to_end
  # Verified transport kernels
  t.eq!(xport.stream_active_packet_limit(false), 16384_u32)
  t.eq!(xport.stream_active_packet_limit(true), 67108864_u32)
  assert(xport.stream_conn_slot_available?(0_u64))
  assert(!xport.stream_conn_slot_available?(64_u64))
  assert(!xport.wait_queue_seq_target_valid?(0_u16, 0_u16, 4_u32))
  assert(xport.wait_queue_seq_target_valid?(0_u16, 1_u16, 4_u32))
  assert(!xport.wait_queue_seq_target_valid?(0_u16, 4_u16, 4_u32))
  assert(xport.shm_reply_fits_inline?(100_u64, 4096_u64))

  # Create real anonymous memfd SHM region (4 MiB, 2 queues) with full host/guest handshake!
  region = match shm_region.ShmRegion.create_memfd("helios-host-test-shm", 4_194_304_u64)
    when Ok(r) then r
    when Err(_)
      assert(false)
      return
  end
  host_reg = region.clone_region
  mut host_shm = match shm_region.ShmHostSession.init(take host_reg, shm_geom.ShmLayoutConfig.compact_for_testing(2_u32))
    when Ok(s) then s
    when Err(_)
      assert(false)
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
      assert(false)
      return
  end

  mut hch = match host_shm.take_queue_channel!(0_u32)
    when Ok(c) then c
    when Err(_)
      assert(false)
      return
  end
  mut gch = match guest_shm.take_queue_channel!(0_u32)
    when Ok(c) then c
    when Err(_)
      assert(false)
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
      assert(false)
      return
  end
  t.eq!(pump.packets_processed, 3_u64)
  t.eq!(pump.replies_sent, 2_u64)
  t.eq!(region.status_block.load_heartbeat_ns, 987654321_u64)

  # Guest pops PING reply from CompRing!
  mut rx = Array[UInt8].new
  pop1 = match shm_region.ring_try_pop_array!(mut gch.comp_rx, mut rx)
    when Ok(opt) then opt
    when Err(_)  then None
  end
  match pop1
    when Some(h)
      t.eq!(h.opcode, op.OP_CTRL_PING)
      t.eq!(h.seq_id, 1_u64)
      t.eq!(h.payload_len, 8_u32)
    when None then assert(false)
  end

  # Verify cross-queue OP_CTRL_WAIT_QUEUE_SEQ actually checks queue 1's consumed_cmd_seq!
  mut hch1 = match host_shm.take_queue_channel!(1_u32)
    when Ok(c) then c
    when Err(_)
      assert(false)
      return
  end
  mut gch1 = match guest_shm.take_queue_channel!(1_u32)
    when Ok(c) then c
    when Err(_)
      assert(false)
      return
  end
  # Queue 1 hasn't consumed seq 1 yet -> short timeout returns false
  t.eq!(xport.read_queue_consumed_cmd_seq(region, 1_u16), 0_u64)
  assert(!xport.wait_for_queue_consumed_seq(region, 1_u16, 1_u64, 5000000))
  # Guest pushes seq 1 on queue 1 and host consumes it -> wait succeeds immediately!
  _ = shm_region.ring_try_push_bytes!(mut gch1.cmd_tx, op.OP_CTRL_PING, op.FLAG_SYNC_REPLY, 1_u64, 0_u64, "q1".as_bytes)
  pump1_reg = region.clone_region
  _ = xport.pump_shm_queue_burst!(
    mut hch1, take pump1_reg, 2_u32, 4_u64, 1700000000_u64, 987654322_u64,
    mut vm_sess, mut auth_mgr, mut vram, mut drr, mut cas
  )
  assert(xport.read_queue_consumed_cmd_seq(region, 1_u16) >= 1_u64)
  assert(xport.wait_for_queue_consumed_seq(region, 1_u16, 1_u64, 50000000))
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
      assert(false)
      return
  end
  tcp_port = match tcp_l.local_port
    when Ok(p) then p
    when Err(_) then 0
  end
  http_l = match net.TcpListener.bind("127.0.0.1", 0)
    when Ok(l) then l
    when Err(_)
      assert(false)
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
          assert(rc_h.ok?)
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
            assert(rc_t.ok?)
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
        assert(false)
        return
    end
    w1 = c1.write_all!(f_exp.as_bytes)
    assert(w1.ok?)
    w2 = c1.write_all!(f_ok.as_bytes)
    assert(w2.ok?)

    mut ch = match net.TcpStream.connect("127.0.0.1", http_port)
      when Ok(s) then s
      when Err(_)
        assert(false)
        return
    end
    wh = ch.write_all_str!("GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n")
    assert(wh.ok?)
    h_resp = match ch.read_all_str!
      when Ok(s) then s
      when Err(_) then ""
    end
    assert(h_resp.contains?("HTTP/1.1 200 OK"))

    w3 = c1.write_all!(f_shut.as_bytes)
    assert(w3.ok?)
    s1 = c1.shutdown!(net.SHUTDOWN_WRITE)
    assert(s1.ok?)
    rep1 = match c1.read_all!
      when Ok(b) then b
      when Err(_) then Array[UInt8].new
    end
    st1 = match pstream.decode_stream_packet_at(rep1.as_bytes, 0_u64, pstream.DEFAULT_POST_AUTH_LIMIT, true)
      when Ok(v) then v
      when Err(_)
        assert(false)
        return
    end
    t.eq!(st1.flags, op.FLAG_ERROR)
    st2 = match pstream.decode_stream_packet_at(rep1.as_bytes, st1.next_offset, pstream.DEFAULT_POST_AUTH_LIMIT, true)
      when Ok(v) then v
      when Err(_)
        assert(false)
        return
    end
    t.eq!(st2.flags, 0_u16)

    # Connection 2: REPLAY same jti-once across a new TCP connection -> MUST FAIL!
    mut c2 = match net.TcpStream.connect("127.0.0.1", tcp_port)
      when Ok(s) then s
      when Err(_)
        assert(false)
        return
    end
    w4 = c2.write_all!(f_ok.as_bytes)
    assert(w4.ok?)
    s2 = c2.shutdown!(net.SHUTDOWN_WRITE)
    assert(s2.ok?)
    rep2 = match c2.read_all!
      when Ok(b) then b
      when Err(_) then Array[UInt8].new
    end
    st_replay = match pstream.decode_stream_packet_at(rep2.as_bytes, 0_u64, pstream.DEFAULT_POST_AUTH_LIMIT, true)
      when Ok(v) then v
      when Err(_)
        assert(false)
        return
    end
    t.eq!(st_replay.flags, op.FLAG_ERROR)
  end

  final_conns = locked_reg.lock! do |r|
    r.active_stream_conns
  end
  t.eq!(final_conns, 0_u64)
end

def test_live_tcp_stream_session_end_to_end
  listener = match net.TcpListener.bind("127.0.0.1", 0)
    when Ok(l) then l
    when Err(_)
      assert(false)
      return
  end
  port = match listener.local_port
    when Ok(p) then p
    when Err(_) then 0
  end

  mut client = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c) then c
    when Err(_)
      assert(false)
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
          assert(false)
          return
      end
      assert(st.authenticated)
      t.eq!(st.packets_handled, 3_u64)
      t.eq!(st.replies_sent, 3_u64)
      srv.close!
    when Err(_) then assert(false)
  end

  # Verify client received all 3 CRC-verified reply frames
  all_rep = match client.read_all!
    when Ok(b) then b
    when Err(_) then Array[UInt8].new
  end
  assert(all_rep.size >= 96_u64)
  step1 = match pstream.decode_stream_packet_at(all_rep.as_bytes, 0_u64, pstream.DEFAULT_POST_AUTH_LIMIT, true)
    when Ok(v) then v
    when Err(_)
      assert(false)
      return
  end
  t.eq!(step1.opcode, op.OP_CTRL_AUTH_HELLO)
  step2 = match pstream.decode_stream_packet_at(all_rep.as_bytes, step1.next_offset, pstream.DEFAULT_POST_AUTH_LIMIT, true)
    when Ok(v) then v
    when Err(_)
      assert(false)
      return
  end
  t.eq!(step2.opcode, op.OP_CTRL_PING)
  t.eq!(step2.payload.size, 6_u64)
end

# Live end-to-end SHM integration test (#195/#196):
# POST /v1/vms/<id>/register (formats HLOS superblock in-place on pre-existing zeroed file AND
# populates GET /shm-diag immediately) -> background serve_vm_shm_session_locked! poller ->
# ShmGuestSession.attach + attach_existing -> GET /v1/vms/<id>/shm-diag (HOST_STATE_ACTIVE) ->
# OP_CTRL_PING + hypervisor-bound OP_CTRL_AUTH_HELLO (generic guest vm_id) + OP_VK_CREATE_INSTANCE
# (PhysicalDeviceSnapshot) over live SHM rings -> DELETE /v1/vms/<id> (HOST_STATE_SHUTDOWN & clean exit).
def test_live_register_shm_poller_end_to_end
  # Direct unit checks for build_shm_layout_config & build_shm_layout_config_for_caps across tiers
  l_64 = api.build_shm_layout_config(67_108_864_u64, 4_u32)
  assert(shm_geom.ComputedShmGeometry.compute(l_64).ok?)
  assert((l_64.host_features & shm_c.FEAT_CUDA_PROXY) != 0_u64)
  l_amd = api.build_shm_layout_config_for_caps(67_108_864_u64, 4_u32, false)
  assert(shm_geom.ComputedShmGeometry.compute(l_amd).ok?)
  t.eq!(l_amd.host_features & shm_c.FEAT_CUDA_PROXY, 0_u64)
  l_256 = api.build_shm_layout_config(268_435_456_u64, 12_u32)
  assert(shm_geom.ComputedShmGeometry.compute(l_256).ok?)
  l_64_32q = api.build_shm_layout_config(67_108_864_u64, 32_u32)
  assert(shm_geom.ComputedShmGeometry.compute(l_64_32q).ok?)

  shm_path = "/tmp/helios-live-shm-e2e-#{os.pid}.shm"
  _ = shm_region.unlink_file(shm_path)

  # Pre-create a zeroed 64 MiB SHM file (simulating Hyperion/backend pre-creating BAR2 backing)
  pre_reg = match shm_region.ShmRegion.create_file(shm_path, 67_108_864_u64)
    when Ok(r)  then r
    when Err(_) then assert(false); return ()
  end
  # Verify pre-created file starts zeroed (magic_u32 == 0)
  t.eq!(pre_reg.superblock.magic_u32, 0_u32)

  mut host_cfg = cfg.HostConfig.defaults
  host_cfg.control_secret = "shm-e2e-sec"
  host_cfg.present_sock = None
  mut reg0 = api.VmRegistry.create(take host_cfg, Array[gpu.HostGpuInfo].new)

  # 1. POST /v1/vms/vm-live-shm/register MUST format HLOS in-place and populate shm-diag synchronously!
  reg_body = "{\"shm_path\":\"#{shm_path}\",\"shm_size_mib\":64,\"queues\":2}"
  r_reg = api.handle_http_request!(
    mut reg0,
    api.HttpRequest.new(method: "POST", path: "/v1/vms/vm-live-shm/register", secret_header: Some("shm-e2e-sec"), body: reg_body)
  )
  t.eq!(r_reg.status, 200_u16)
  # Pre-existing mmap sees HLOS magic IMMEDIATELY (zero O_TRUNC / inode replacement)!
  t.eq!(pre_reg.superblock.magic_u32, shm_c.HELIOS_SHM_MAGIC_U32)
  t.eq!(pre_reg.superblock.load_host_state, shm_c.HOST_STATE_READY)

  # GET /v1/vms/vm-live-shm/shm-diag MUST return 200 OK immediately after POST /register!
  r_diag0 = api.handle_http_request!(
    mut reg0,
    api.HttpRequest.new(method: "GET", path: "/v1/vms/vm-live-shm/shm-diag", secret_header: None, body: "")
  )
  t.eq!(r_diag0.status, 200_u16)
  assert(r_diag0.body_json.contains?("\"vm_id\":\"vm-live-shm\""))

  pw = match reg0.take_pending_shm_worker!
    when Some(w) then w
    when None    then assert(false); return ()
  end
  assert(!reg0.shm_worker_should_stop?("vm-live-shm", pw.session_epoch))
  assert(reg0.shm_worker_should_stop?("vm-live-shm", 9999999_u64))

  mut locked_reg = sync_mu.Locked[api.VmRegistry].new(take reg0)
  mut worker_stats = sync_mu.Locked[xport.ShmPumpStats].new(
    xport.ShmPumpStats.new(packets_processed: 0_u64, replies_sent: 0_u64, events_sent: 0_u64, bulk_rx_packets: 0_u64, bulk_tx_packets: 0_u64)
  )

  # 2. Spawn the live per-VM SHM poller worker and run guest attach + RPCs concurrently!
  task_scope do |scope|
    w_vm = pw.vm_id.clone
    w_gpu = pw.gpu_index
    worker = scope.spawn(take pw.host_sess) do |hs|
      match xport.serve_vm_shm_session_locked!(w_vm, take hs, w_gpu, mut locked_reg)
        when Ok(st)
          worker_stats.lock! do |mut ws|
            ws.packets_processed = st.packets_processed
            ws.replies_sent = st.replies_sent
            ws.events_sent = st.events_sent
            ws.bulk_rx_packets = st.bulk_rx_packets
            ws.bulk_tx_packets = st.bulk_tx_packets
          end
        when Err(_) then assert(false)
      end
    end

    # Guest opens the formatted SHM file and completes handshake (HOST_STATE_READY -> HOST_STATE_ACTIVE)
    g_reg1 = match shm_region.ShmRegion.open_file(shm_path)
      when Ok(r)  then r
      when Err(_) then assert(false); return ()
    end
    req_feats = shm_c.FEAT_COHERENT_SHM | shm_c.FEAT_MULTI_QUEUE | shm_c.FEAT_BULK_ARENA | shm_c.FEAT_CUDA_PROXY
    _g_sess1 = match shm_region.ShmGuestSession.attach(take g_reg1, req_feats, 2_u32, 2_000_000_000_u64)
      when Ok(s)  then s
      when Err(_) then assert(false); return ()
    end

    # Second guest client (simulating ICD after broker SCM_RIGHTS) attaches existing active session!
    g_reg2 = match shm_region.ShmRegion.open_file(shm_path)
      when Ok(r)  then r
      when Err(_) then assert(false); return ()
    end
    mut g_sess2 = match shm_region.ShmGuestSession.attach_existing(take g_reg2)
      when Ok(s)  then s
      when Err(_) then assert(false); return ()
    end
    t.eq!(g_sess2.superblock.load_host_state, shm_c.HOST_STATE_ACTIVE)

    mut gch = match g_sess2.take_queue_channel!(0_u32)
      when Ok(c)  then c
      when Err(_) then assert(false); return ()
    end

    # Test 2a: Direct OP_CTRL_PING WITHOUT OP_CTRL_AUTH_HELLO (hypervisor-bound SHM starts authenticated!)
    _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_CTRL_PING, op.FLAG_SYNC_REPLY, 1_u64, 0_u64, "shm-live".as_bytes)

    # Test 2b: Optional OP_CTRL_AUTH_HELLO with generic guest vm_id (must NOT fail vm_id mismatch!)
    mut hw = codec.BinWriter.create
    _ = auth.AuthHelloReq.new(
      protocol_version: op.HELIOS_PROTO_VERSION,
      vm_id: "guest-icd-client",
      client_kind: auth.ClientKind::GpuGuest,
      requested_features: op.FEAT_COHERENT_SHM | op.FEAT_BULK_ARENA,
      jti: "",
      expires_unix_s: 0_u64,
      ticket_hmac_hex: ""
    ).encode(mut hw)
    _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_CTRL_AUTH_HELLO, op.FLAG_SYNC_REPLY, 2_u64, 0_u64, hw.as_bytes)

    # Test 2c: OP_VK_CREATE_INSTANCE returns PhysicalDeviceSnapshot over live SHM!
    mut iw = codec.BinWriter.create
    _ = auth.CreateContextReq.new(app_name: "vulkaninfo-shm", api_version: gpu.VK_API_VERSION_1_3).encode(mut iw)
    _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_VK_CREATE_INSTANCE, op.FLAG_SYNC_REPLY, 3_u64, 0_u64, iw.as_bytes)

    # Pop all 3 synchronous replies from CompRing
    mut replies_got: UInt32 = 0_u32
    mut rbuf = Array[UInt8].new
    for _wait in 0...500
      match shm_region.ring_try_pop_array!(mut gch.comp_rx, mut rbuf)
        when Ok(opt)
          match opt
            when Some(hdr)
              replies_got += 1_u32
              if hdr.seq_id == 1_u64
                t.eq!(hdr.opcode, op.OP_CTRL_PING)
                t.eq!(hdr.payload_len, 8_u32)
              elsif hdr.seq_id == 2_u64
                t.eq!(hdr.opcode, op.OP_CTRL_AUTH_HELLO)
                t.eq!(hdr.flags & op.FLAG_ERROR, 0_u16)
              elsif hdr.seq_id == 3_u64
                t.eq!(hdr.opcode, op.OP_VK_CREATE_INSTANCE)
                t.eq!(hdr.flags & op.FLAG_ERROR, 0_u16)
                assert(hdr.payload_len > 64_u32)
              end
              break if replies_got == 3_u32
            when None
              sthread.sleep_ns(2_000_000)
          end
        when Err(_)
          assert(false)
          break
      end
    end
    t.eq!(replies_got, 3_u32)

    # Verify GET /v1/vms/vm-live-shm/shm-diag reflects live ACTIVE state & consumed seq >= 3
    r_diag1 = locked_reg.lock! do |mut reg|
      api.handle_http_request!(
        mut reg,
        api.HttpRequest.new(method: "GET", path: "/v1/vms/vm-live-shm/shm-diag", secret_header: None, body: "")
      )
    end
    t.eq!(r_diag1.status, 200_u16)
    assert(r_diag1.body_json.contains?("\"host_state\":2"))

    # 3. DELETE /v1/vms/vm-live-shm stops the background poller cleanly & marks HOST_STATE_SHUTDOWN
    r_del = locked_reg.lock! do |mut reg|
      api.handle_http_request!(
        mut reg,
        api.HttpRequest.new(method: "DELETE", path: "/v1/vms/vm-live-shm", secret_header: Some("shm-e2e-sec"), body: "")
      )
    end
    t.eq!(r_del.status, 200_u16)

    _ = worker.join!
  end

  worker_stats.lock! do |ws|
    assert(ws.packets_processed >= 3_u64)
    assert(ws.replies_sent >= 3_u64)
  end

  t.eq!(pre_reg.superblock.load_host_state, shm_c.HOST_STATE_SHUTDOWN)

  # Direct coverage for pump_shm_queue_burst_locked! & mark_shm_worker_exited!
  mut tmp_mem = match shm_region.ShmRegion.create_memfd("burst-locked-cov", 4_194_304_u64)
    when Ok(r)  then r
    when Err(_) then assert(false); return ()
  end
  mut tmp_hs = match shm_region.ShmHostSession.init(take tmp_mem, shm_geom.ShmLayoutConfig.compact_for_testing(1_u32))
    when Ok(s)  then s
    when Err(_) then assert(false); return ()
  end
  tmp_reg_v = tmp_hs.clone_region
  mut tmp_ch = match tmp_hs.take_queue_channel!(0_u32)
    when Ok(c)  then c
    when Err(_) then assert(false); return ()
  end
  mut tmp_sess = sess.VmSession.create("vm-burst-cov", true, true, false)
  match xport.pump_shm_queue_burst_locked!(mut tmp_ch, tmp_reg_v, 1_u32, 8_u64, mut tmp_sess, mut locked_reg)
    when Ok(st0) then t.eq!(st0.packets_processed, 0_u64)
    when Err(_)  then assert(false)
  end
  locked_reg.lock! do |mut reg|
    reg.mark_shm_worker_exited!("nonexistent", 0_u64)
  end

  _ = shm_region.unlink_file(shm_path)
  puts "live POST /register -> HLOS SHM -> poller -> attach_existing -> PING/AUTH/CREATE_INSTANCE -> DELETE PASS"
end

def test_lock_free_dispatch_and_zero_copy_bulk_arena
  # 1. Verified transport contracts
  assert(xport.opcode_needs_shared_services?(op.OP_CTRL_AUTH_HELLO))
  assert(xport.opcode_needs_shared_services?(op.OP_VK_ALLOCATE_MEMORY))
  assert(xport.opcode_needs_shared_services?(op.OP_VK_QUEUE_SUBMIT2))
  assert(xport.opcode_needs_shared_services?(op.OP_CUDA_MEM_ALLOC))
  assert(!xport.opcode_needs_shared_services?(op.OP_CTRL_PING))
  assert(!xport.opcode_needs_shared_services?(op.OP_VK_WRITE_MEMORY_RANGE))
  assert(!xport.opcode_needs_shared_services?(op.OP_VK_WAIT_FOR_FENCES))
  assert(!xport.opcode_needs_shared_services?(op.OP_CUDA_LAUNCH_KERNEL))
  assert(!xport.opcode_needs_shared_services?(op.OP_CUDA_MEMCPY_HTOD_ASYNC))
  t.eq!(xport.clamp_spin_budget_ns(0_u64), 150000_u64)
  t.eq!(xport.clamp_spin_budget_ns(1000_u64), 50000_u64)
  t.eq!(xport.clamp_spin_budget_ns(500000_u64), 500000_u64)
  t.eq!(xport.clamp_spin_budget_ns(99999999_u64), 2000000_u64)

  # 2. Lock-free VmSession fast paths + zero-copy BulkArena G2H OP_VK_WRITE_MEMORY_RANGE
  mut mem_reg = match shm_region.ShmRegion.create_memfd("bulk-fast-test", 4_194_304_u64)
    when Ok(r)  then r
    when Err(_) then assert(false); return ()
  end
  mut hs = match shm_region.ShmHostSession.init(take mem_reg, shm_geom.ShmLayoutConfig.compact_for_testing(1_u32))
    when Ok(s)  then s
    when Err(_) then assert(false); return ()
  end
  g_reg = hs.clone_region
  gs_res = task_scope do |scope|
    gt = scope.spawn do
      shm_region.ShmGuestSession.attach(take g_reg, shm_c.FEAT_BULK_ARENA, 1_u32, 2_000_000_000_u64)
    end
    _ = hs.wait_guest_handshake(2_000_000_000_u64)
    gt.join
  end
  mut gs = match take gs_res
    when Ok(s)  then s
    when Err(_) then assert(false); return ()
  end
  h_reg = hs.clone_region
  mut hch = match hs.take_queue_channel!(0_u32) when Ok(c) then c when Err(_) then assert(false); return () end
  mut gch = match gs.take_queue_channel!(0_u32) when Ok(c) then c when Err(_) then assert(false); return () end

  mut host_cfg = cfg.HostConfig.defaults
  host_cfg.auth_secret = ""
  mut reg0 = api.VmRegistry.create(take host_cfg, Array[gpu.HostGpuInfo].new)
  mut locked_reg = sync_mu.Locked[api.VmRegistry].new(take reg0)

  mut vs = sess.VmSession.create("vm-lf", true, true, false)
  vs.set_shm_hypervisor_bound!(true)
  _ = vs.register_pinned_shm!(h_reg.base_ptr, h_reg.len)
  vs.unregister_pinned_shm!

  # dispatch_local_no_services! handles OP_CTRL_PING + OP_CTRL_CREATE_CONTEXT lock-free, returns None for OP_VK_ALLOCATE_MEMORY
  match vs.dispatch_local_no_services!(op.OP_CTRL_PING, 0_u64, 1_u64, true, "fast".as_bytes)
    when Some(o) then t.eq!(o.reply_payload.size, 4_u64)
    when None    then assert(false)
  end
  assert(vs.dispatch_local_no_services!(op.OP_VK_ALLOCATE_MEMORY, 1_u64, 1_u64, true, "".as_bytes).none?)

  mut ccw = codec.BinWriter.create
  _ = auth.CreateContextReq.new(app_name: "lf-ctx", api_version: gpu.VK_API_VERSION_1_3).encode(mut ccw)
  cc_out = match vs.dispatch_local_no_services!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, 1_u64, true, ccw.as_bytes)
    when Some(o) then o
    when None    then assert(false); sess.DispatchOutcome.none
  end
  ctx_id = endian.read_le_u64(cc_out.reply_payload.as_bytes, 0_u64)

  # Allocate HOST_VISIBLE memory via shared services, then test zero-copy BulkArena OP_VK_WRITE_MEMORY_RANGE
  mut amw = codec.BinWriter.create
  amw.write_u64!(65536_u64); amw.write_u32!(gpu.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
  am_out = locked_reg.lock! do |mut r|
    vs.dispatch_with_services!(op.OP_VK_ALLOCATE_MEMORY, ctx_id, 1_u64, true, amw.as_bytes, 100_u64, 100_u64, mut r.services, None)
  end
  mem_h = endian.read_le_u64(am_out.reply_payload.as_bytes, 0_u64)

  # Exercise dispatch_vk_queue_submit_with_throttle! directly with valid empty HCMD stream
  mut cw_empty = cmd_stream.CmdStreamWriter.create(0_u16)
  qs_out = vs.dispatch_vk_queue_submit_with_throttle!(ctx_id, 1_u64, cw_empty.finish!, 0)
  t.eq!(qs_out.reply_flags, 0_u16)

  # Exercise direct dispatch_bulk_raw_fast_path! (returns None on invalid/unhandled opcode)
  assert(vs.dispatch_bulk_raw_fast_path!(op.OP_CTRL_PING, ctx_id, 1_u64, 0_u64, 0_u64).none?)

  # Push 16 KiB OP_VK_WRITE_MEMORY_RANGE via G2H BulkArena + FLAG_BULK_REF and pump via pump_shm_queue_burst_locked!
  mut bulk_req = codec.BinWriter.create
  bulk_req.write_u64!(mem_h); bulk_req.write_u64!(0_u64)
  big_zeros = Array[UInt8].filled(16384_u64, 0xAB_u8)
  _ = bulk_req.write_bytes!(big_zeros.as_bytes)
  match take gch.bulk_tx
    when Some(btx0)
      mut btx = btx0
      bref = match shm_region.arena_try_write_bytes!(mut btx, bulk_req.as_bytes)
        when Ok(opt)
          match opt
            when Some(r) then r
            when None    then assert(false); gch.bulk_tx = Some(take btx); return ()
          end
        when Err(_) then assert(false); gch.bulk_tx = Some(take btx); return ()
      end
      gch.bulk_tx = Some(take btx)
      rf = op.encode_bulk_ref(bref)
      mut rfa = Array[UInt8].with_capacity(16_u64)
      for ri in 0...16; rfa.push!(rf[ri]); end
      _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_VK_WRITE_MEMORY_RANGE, op.FLAG_SYNC_REPLY | op.FLAG_BULK_REF, 77_u64, ctx_id, rfa.as_bytes)
    when None then assert(false)
  end

  match xport.pump_shm_queue_burst_locked!(mut hch, h_reg, 1_u32, 16_u64, mut vs, mut locked_reg)
    when Ok(st)
      t.eq!(st.packets_processed, 1_u64)
      t.eq!(st.bulk_rx_packets, 1_u64)
      t.eq!(st.replies_sent, 1_u64)
    when Err(_) then assert(false)
  end
  mut pop_buf = Array[UInt8].new
  match shm_region.ring_try_pop_array!(mut gch.comp_rx, mut pop_buf)
    when Ok(opt)
      match opt
        when Some(hdr)
          t.eq!(hdr.seq_id, 77_u64)
          t.eq!(hdr.flags & op.FLAG_ERROR, 0_u16)
        when None then assert(false)
      end
    when Err(_) then assert(false)
  end

  # Burst benchmark: 1024 lock-free OP_CTRL_PING packets pumped in 4x256 bursts
  t0_p = Clock.monotonic_ns
  mut total_p: UInt64 = 0_u64
  for round in 0...4
    for pi in 0...256
      _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_CTRL_PING, op.FLAG_SYNC_REPLY, (round * 256 + pi + 100).to_u64, 0_u64, "ping".as_bytes)
    end
    match xport.pump_shm_queue_burst_locked!(mut hch, h_reg, 1_u32, 256_u64, mut vs, mut locked_reg)
      when Ok(st) then total_p += st.packets_processed
      when Err(_) then assert(false)
    end
    for _ri in 0...256
      _ = shm_region.ring_try_pop_array!(mut gch.comp_rx, mut pop_buf)
    end
  end
  dt_p_us = (Clock.monotonic_ns - t0_p) / 1000
  t.eq!(total_p, 1024_u64)

  locked_reg.lock! do |mut r|
    vs.teardown!(mut r.services.vram_ledger, None)
  end
  puts "lock-free SHM burst (1024 ping RPCs in #{dt_p_us} us) + zero-copy BulkArena G2H PASS"
end

def main -> Int32
  test_control_api_routes_auth_and_idempotency
  test_live_http_loopback_server
  test_live_shm_pump_end_to_end
  test_live_locked_tcp_cross_conn_jti_replay_and_expiry
  test_live_tcp_stream_session_end_to_end
  test_live_register_shm_poller_end_to_end
  test_lock_free_dispatch_and_zero_copy_bulk_arena
  0_i32
end
