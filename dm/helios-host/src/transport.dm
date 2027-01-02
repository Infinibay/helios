# Helios Host — TCP Stream Transport Runner & SHM Poller Facade
# Owns:    Wire-compatible TCP Helios GPU stream framing (16 KiB pre-auth -> 64 MiB post-auth, CRC32C) & SHM poller re-exports
# Flow:    TCP listener -> transport.serve_tcp_stream_session* -> VmSession (lock-free hot path); SHM -> shm_poller.*
# Failure: oversized frames / CRC32C mismatches / EOF log structured context and deterministically teardown VmSession + release conn slot
# Debug:   HELIOS_DEBUG=rpc|shm traces stream frames and SHM bursts via helios_proto.debug_trace (0 ns when 0)

module HeliosHostTransport

import std.net as net
import std.core.endian as endian
import std.os.ffi as ffi
import std.os.time as ostime
import std.sync.mutex as sync_mu
import helios_shm.region as shm_region
import helios_proto.opcodes as op
import helios_proto.stream as pstream
import helios_proto.debug_trace as dt
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import session as sess
import control_api as api
import shm_poller as shmp

# ============================================================================
# 1. Constants, SHM Poller Re-Exports & Verified TCP Stream Kernels
# ============================================================================

pub const MAX_STREAM_CONNS: UInt64 = 64_u64
pub const SHM_MAX_BURST_PACKETS: UInt64 = shmp.SHM_MAX_BURST_PACKETS
pub const WAIT_QUEUE_SEQ_TIMEOUT_NS: Int64 = shmp.WAIT_QUEUE_SEQ_TIMEOUT_NS
pub const DEFAULT_SPIN_BUDGET_NS: Int64 = shmp.DEFAULT_SPIN_BUDGET_NS
pub const MIN_SPIN_BUDGET_NS: Int64 = shmp.MIN_SPIN_BUDGET_NS
pub const MAX_SPIN_BUDGET_NS: Int64 = shmp.MAX_SPIN_BUDGET_NS
pub const DIAG_THROTTLE_NS: Int64 = shmp.DIAG_THROTTLE_NS

pub type ShmPumpStats = shmp.ShmPumpStats

pub def read_queue_consumed_cmd_seq(region: shm_region.ShmRegion, target_queue: UInt16) -> UInt64 = shmp.read_queue_consumed_cmd_seq(region, target_queue)
pub def wait_for_queue_consumed_seq(region: shm_region.ShmRegion, target_queue: UInt16, target_seq: UInt64, timeout_ns: Int64) -> Bool = shmp.wait_for_queue_consumed_seq(region, target_queue, target_seq, timeout_ns)
pub def wait_queue_seq_target_valid?(self_qid: UInt16, target_qid: UInt16, queue_count: UInt32) -> Bool = shmp.wait_queue_seq_target_valid?(self_qid, target_qid, queue_count)
pub def shm_reply_fits_inline?(payload_len: UInt64, max_inline_packet_bytes: UInt64) -> Bool = shmp.shm_reply_fits_inline?(payload_len, max_inline_packet_bytes)
pub def opcode_needs_shared_services?(opcode: UInt16) -> Bool = shmp.opcode_needs_shared_services?(opcode)
pub def clamp_spin_budget_ns(raw_ns: UInt64) -> UInt64 = shmp.clamp_spin_budget_ns(raw_ns)

pub def pump_shm_queue_burst!(
  mut ch: shm_region.HostQueueChannel, region: shm_region.ShmRegion, queue_count: UInt32,
  max_burst: UInt64, now_unix_s: UInt64, now_mono_ns: UInt64,
  mut vm_sess: sess.VmSession, mut auth_mgr: sess.AuthManager,
  mut vram: ledger.HeliosVramLedger, mut drr: sched.DrrScheduler, mut spirv_cas: cache.SpirvCas
) -> Result[ShmPumpStats, String]
  shmp.pump_shm_queue_burst!(mut ch, region, queue_count, max_burst, now_unix_s, now_mono_ns, mut vm_sess, mut auth_mgr, mut vram, mut drr, mut spirv_cas)
end

pub def pump_shm_queue_burst_locked!(
  mut ch: shm_region.HostQueueChannel, region: shm_region.ShmRegion, queue_count: UInt32,
  max_burst: UInt64, mut vm_sess: sess.VmSession, mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> Result[ShmPumpStats, String]
  shmp.pump_shm_queue_burst_locked!(mut ch, region, queue_count, max_burst, mut vm_sess, mut locked_reg)
end

pub def serve_vm_shm_session_locked!(
  vm_id: StrView, take host_sess_in: shm_region.ShmHostSession, gpu_index: UInt32,
  mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> Result[ShmPumpStats, String]
  shmp.serve_vm_shm_session_locked!(vm_id, take host_sess_in, gpu_index, mut locked_reg)
end

pub verified total def stream_active_packet_limit(authenticated: Bool) -> res: UInt32
  ensures (authenticated ==> res == 67108864_u32)
  ensures (!authenticated ==> res == 16384_u32)

  if authenticated then pstream.DEFAULT_POST_AUTH_LIMIT else pstream.DEFAULT_PRE_AUTH_LIMIT end
end

pub verified total def stream_conn_slot_available?(active_conns: UInt64) -> res: Bool
  ensures res == (active_conns < 64_u64)

  active_conns < MAX_STREAM_CONNS
end

# ============================================================================
# 2. Wire-Compatible TCP Stream Connection Runner (`serve_tcp_stream_session*`)
# ============================================================================

pub struct TcpStreamStats
  packets_handled: UInt64
  replies_sent: UInt64
  events_sent: UInt64
  authenticated: Bool
end

def read_one_stream_frame!(mut stream: net.TcpStream, max_packet_len: UInt32) -> Result[Option[Array[UInt8]], String]
  hdr_arr = match stream.read_exact!(32)
    when Ok(b)  then b
    when Err(_) then return Ok(None) # clean EOF / peer disconnect
  end
  total_len = endian.read_le_u32(hdr_arr.as_bytes, 0_u64)
  if total_len < 32_u32 || total_len > max_packet_len
    return Err("stream packet total_len #{total_len} out of bounds [32..=#{max_packet_len}]")
  end
  payload_len = (total_len - 32_u32).to_i64
  mut frame = Array[UInt8].filled(total_len.to_u64, 0_u8)
  trusted(reason: "copying 32-byte Helios stream header into sized frame buffer") do
    ffi.memmove!(frame.as_mut_ptr, hdr_arr.as_ptr, 32_u64)
  end
  if payload_len > 0
    body = match stream.read_exact!(payload_len)
      when Ok(b)  then b
      when Err(_) then return Err("unexpected EOF reading stream payload")
    end
    trusted(reason: "copying Helios stream payload bytes into sized frame buffer at offset 32") do
      dst_p = ffi.u64_to_ptr(ffi.ptr_to_u64(frame.as_mut_ptr) + 32_u64)
      ffi.memmove!(dst_p, body.as_ptr, payload_len.to_u64)
    end
  end
  Ok(Some(frame))
end

def write_tcp_outcome!(
  mut stream: net.TcpStream,
  opcode: UInt16,
  req_flags: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  outcome: sess.DispatchOutcome,
  enable_crc: Bool,
  mut stats: TcpStreamStats
) -> Result[Unit, String]
  match outcome.async_event
    when Some(evt)
      enc_evt = match pstream.encode_stream_packet(evt.opcode, op.FLAG_ASYNC_EVENT, 0_u64, context_id, evt.payload.as_bytes, enable_crc)
        when Ok(b)  then b
        when Err(_) then return Err("failed to encode async event stream packet")
      end
      match stream.write_all!(enc_evt.as_bytes)
        when Ok(_)  then stats.events_sent += 1_u64
        when Err(e) then return Err("stream event write failed: #{e.message}")
      end
    when None then ()
  end
  if (req_flags & op.FLAG_SYNC_REPLY) != 0_u16 && outcome.has_reply
    enc_rep = match pstream.encode_stream_packet(opcode, outcome.reply_flags, seq_id, context_id, outcome.reply_payload.as_bytes, enable_crc)
      when Ok(b)  then b
      when Err(_) then return Err("failed to encode reply stream packet")
    end
    match stream.write_all!(enc_rep.as_bytes)
      when Ok(_)  then stats.replies_sent += 1_u64
      when Err(e) then return Err("stream reply write failed: #{e.message}")
    end
  end
  Ok(Unit)
end

def dispatch_tcp_locked_packet!(
  opcode: UInt16,
  context_id: UInt64,
  payload: Bytes,
  mut vm_sess: sess.VmSession,
  mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> sess.DispatchOutcome
  if !shmp.opcode_needs_shared_services?(opcode)
    match vm_sess.dispatch_local_no_services!(opcode, context_id, 1_u64, false, payload)
      when Some(o) then return o
      when None    then ()
    end
  elsif opcode == op.OP_VK_QUEUE_SUBMIT2
    now_mono_ns = Clock.monotonic_ns.to_u64
    throttle_ns = locked_reg.lock! do |mut reg|
      reg.services.drr.admit_submission!(vm_sess.vm_id, now_mono_ns).throttle_ns
    end
    return vm_sess.dispatch_vk_queue_submit_with_throttle!(context_id, 1_u64, payload, throttle_ns)
  end
  now_unix_s = ostime.now_secs.to_u64
  now_mono_ns = Clock.monotonic_ns.to_u64
  locked_reg.lock! do |mut reg|
    vm_sess.dispatch_with_services!(opcode, context_id, 1_u64, false, payload, now_unix_s, now_mono_ns, mut reg.services, None)
  end
end

pub def serve_tcp_stream_session!(
  mut stream: net.TcpStream, vm_id: StrView, now_unix_s: UInt64, now_mono_ns: UInt64, enable_crc: Bool,
  mut auth_mgr: sess.AuthManager, mut vram: ledger.HeliosVramLedger, mut drr: sched.DrrScheduler,
  mut spirv_cas: cache.SpirvCas, bda_allowed: Bool, cuda_available: Bool
) -> Result[TcpStreamStats, String]
  _ = stream.set_nodelay!(true)
  mut vm_sess = sess.VmSession.create(vm_id, bda_allowed, false, cuda_available)
  mut stats = TcpStreamStats.new(packets_handled: 0_u64, replies_sent: 0_u64, events_sent: 0_u64, authenticated: false)

  while !vm_sess.shutdown_requested?
    max_len = stream_active_packet_limit(vm_sess.is_authenticated?)
    frame_opt = match read_one_stream_frame!(mut stream, max_len)
      when Ok(opt) then opt
      when Err(e)
        vm_sess.teardown!(mut vram, None)
        return Err(e)
    end
    frame = match frame_opt
      when Some(f) then f
      when None    then break
    end
    decoded = match pstream.decode_stream_packet_view(frame.as_bytes, max_len, enable_crc)
      when Ok(v)  then v
      when Err(_)
        vm_sess.teardown!(mut vram, None)
        return Err("invalid Helios stream frame or CRC32C mismatch")
    end
    stats.packets_handled += 1_u64
    outcome = vm_sess.dispatch_packet!(decoded.opcode, decoded.context_id, 1_u64, false, decoded.payload, now_unix_s, now_mono_ns, mut auth_mgr, mut vram, mut drr, mut spirv_cas, None)
    stats.authenticated = vm_sess.is_authenticated?
    match write_tcp_outcome!(mut stream, decoded.opcode, decoded.flags, decoded.seq_id, decoded.context_id, take outcome, enable_crc, mut stats)
      when Ok(_)  then ()
      when Err(e)
        vm_sess.teardown!(mut vram, None)
        return Err(e)
    end
  end

  vm_sess.teardown!(mut vram, None)
  Ok(stats)
end

pub def serve_tcp_stream_session_locked!(
  mut stream: net.TcpStream,
  vm_id: StrView,
  enable_crc: Bool,
  mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> Result[TcpStreamStats, String]
  acquired = locked_reg.lock! do |mut reg|
    reg.try_acquire_stream_slot!
  end
  return Err("max concurrent stream connections reached (64)") if !acquired
  defer {
    locked_reg.lock! do |mut reg|
      reg.release_stream_slot!
    end
  }

  _ = stream.set_nodelay!(true)
  (bda_allowed, cuda_ok, has_real_gpus, pref_gpu) = locked_reg.lock! do |reg|
    (reg.host_cfg.bda_allowed?, reg.cuda_available, reg.gpu_count > 0_u64, reg.host_cfg.gpu_index)
  end
  mut vm_sess = sess.VmSession.create(vm_id, bda_allowed, false, cuda_ok)
  if has_real_gpus then _ = vm_sess.enable_real_vulkan!(pref_gpu) end
  mut stats = TcpStreamStats.new(packets_handled: 0_u64, replies_sent: 0_u64, events_sent: 0_u64, authenticated: false)
  debug_mask = dt.debug_mask_from_env

  while !vm_sess.shutdown_requested?
    max_len = stream_active_packet_limit(vm_sess.is_authenticated?)
    frame = match read_one_stream_frame!(mut stream, max_len)
      when Ok(opt)
        match opt
          when Some(f) then f
          when None    then break
        end
      when Err(e)
        locked_reg.lock! do |mut reg| vm_sess.teardown!(mut reg.services.vram_ledger, None) end
        return Err(e)
    end
    decoded = match pstream.decode_stream_packet_view(frame.as_bytes, max_len, enable_crc)
      when Ok(v) then v
      when Err(_)
        dt.log_error_line("[ERROR] helios-host [tcp vm=#{vm_id}]: invalid Helios stream frame or CRC32C mismatch")
        locked_reg.lock! do |mut reg| vm_sess.teardown!(mut reg.services.vram_ledger, None) end
        return Err("invalid Helios stream frame or CRC32C mismatch")
    end
    if debug_mask != 0_u32
      dt.trace_rpc_line(debug_mask, "helios-host", decoded.context_id, decoded.opcode, decoded.seq_id, "tcp vm=#{vm_id}")
    end
    stats.packets_handled += 1_u64
    outcome = dispatch_tcp_locked_packet!(decoded.opcode, decoded.context_id, decoded.payload, mut vm_sess, mut locked_reg)
    stats.authenticated = vm_sess.is_authenticated?
    match write_tcp_outcome!(mut stream, decoded.opcode, decoded.flags, decoded.seq_id, decoded.context_id, take outcome, enable_crc, mut stats)
      when Ok(_) then ()
      when Err(e)
        locked_reg.lock! do |mut reg| vm_sess.teardown!(mut reg.services.vram_ledger, None) end
        return Err(e)
    end
  end

  locked_reg.lock! do |mut reg|
    vm_sess.teardown!(mut reg.services.vram_ledger, None)
  end
  Ok(stats)
end
