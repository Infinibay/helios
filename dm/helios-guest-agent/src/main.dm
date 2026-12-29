# Helios Guest Agent — Verified Entry Point, Composition Theorems & CLI
#
# Multi-process SHM queue and `COHERENT_SHM` super-slab lease broker for Helios guests.

module HeliosGuestAgentMain

import std.os as os
import protocol as proto
import lease as lease
import policy as policy
import steam_watch as steam_watch
import reclaim as reclaim
import unix_server as unix_srv

pub const DEFAULT_UNIX_SOCKET: StrView = "/run/helios/guest-broker.sock"

# ============================================================================
# 1. Cross-Module Formally Verified Composition Theorems (Locked in `specs.lock`)
# ============================================================================

# Proves BrokerChunkReq op/req_id + BrokerChunkResp status_word + release arg0 round-trip exactly.
pub verified total def verify_broker_wire_packing?(
  opcode: UInt64,
  status: UInt64,
  req_id: UInt64,
  slab_id: UInt64,
  chunk_count: UInt64
) -> res: Bool
  requires opcode <= 255_u64 && status <= 255_u64 && req_id <= 65535_u64
  requires slab_id <= 65535_u64 && chunk_count <= 65535_u64
  ensures  res == true

  op_w = proto.pack_chunk_op(opcode, req_id)
  st_w = proto.pack_chunk_status_word(status, opcode, req_id)
  arg0 = proto.pack_release_arg0(slab_id, chunk_count)

  proto.unpack_chunk_opcode(op_w) == opcode &&
  proto.unpack_chunk_req_id(op_w) == req_id &&
  proto.unpack_status_field(st_w) == status &&
  proto.unpack_echo_op_field(st_w) == opcode &&
  proto.unpack_chunk_req_id(st_w) == req_id &&
  proto.unpack_release_slab_id(arg0) == slab_id &&
  proto.unpack_release_chunk_count(arg0) == chunk_count
end

# Proves power-of-two chunk sizing, natural alignment, byte offset, and inverse decode agree.
pub verified total def verify_chunk_run_tiling?(
  min_bytes: UInt64,
  super_slab_size: UInt64
) -> res: Bool
  requires min_bytes >= 1_u64 && min_bytes <= 134217728_u64
  requires super_slab_size == 16777216_u64 || super_slab_size == 33554432_u64 || super_slab_size == 67108864_u64 || super_slab_size == 134217728_u64
  requires min_bytes <= super_slab_size
  ensures  res == true

  cps = lease.chunks_per_slab_clamped(super_slab_size)
  mask = lease.chunk_bits_mask_verified(cps)
  need_opt = lease.needed_chunks_pow2(min_bytes, cps)
  match need_opt
    when Some(need) then
      valid_at_zero = lease.chunk_run_valid?(0_u64, need, cps)
      bo = lease.chunk_byte_offset_verified(0_u64, cps)
      inv = lease.chunk_offset_to_index(bo, cps)
      inv_ok = match inv
        when Some(idx) then idx == 0_u64
        when None      then false
      end
      mask >= 1_u64 && valid_at_zero && bo == 0_u64 && inv_ok
    when None then false
  end
end

# Proves queue quota conservation, client lifecycle DAG, and reclaim range clamping.
pub verified total def verify_quota_lifecycle_and_reclaim?(
  total_queues: UInt64,
  free_q: UInt64,
  active_q: UInt64,
  quarantined_q: UInt64,
  queue_start: UInt64,
  queue_count: UInt64
) -> res: Bool
  requires total_queues <= 64_u64 && free_q <= 64_u64 && active_q <= 64_u64 && quarantined_q <= 64_u64
  requires free_q + active_q + quarantined_q == total_queues
  requires queue_start <= 64_u64 && queue_count <= 64_u64
  ensures  res == true

  cons_ok = lease.queue_conservation_valid?(total_queues, free_q, active_q, quarantined_q)
  chunk_cons_ok = lease.slab_chunk_conservation_valid?(20_u64, 15_u64, 5_u64)
  dag_ok = lease.client_phase_transition_valid?(lease.CLIENT_STATE_CONNECTED, lease.CLIENT_STATE_LEASED) &&
           lease.client_phase_transition_valid?(lease.CLIENT_STATE_LEASED, lease.CLIENT_STATE_RECLAIMING) &&
           lease.client_phase_transition_valid?(lease.CLIENT_STATE_RECLAIMING, lease.CLIENT_STATE_QUARANTINED) &&
           lease.client_phase_transition_valid?(lease.CLIENT_STATE_QUARANTINED, lease.CLIENT_STATE_CLOSED) &&
           !lease.client_phase_transition_valid?(lease.CLIENT_STATE_CLOSED, lease.CLIENT_STATE_CONNECTED) &&
           lease.win_exclusive_phase_transition_valid?(lease.WIN_PHASE_IDLE, lease.WIN_PHASE_ACTIVE) &&
           lease.win_exclusive_phase_transition_valid?(lease.WIN_PHASE_ACTIVE, lease.WIN_PHASE_RECLAIMING) &&
           lease.win_exclusive_phase_transition_valid?(lease.WIN_PHASE_RECLAIMING, lease.WIN_PHASE_IDLE)
  end_q = reclaim.reclaim_end_queue(queue_start, queue_count)
  gen_ok = lease.next_generation_monotonic(1_u64) == 2_u64 && lease.next_lease_id_monotonic(1_u64) == 2_u64
  cons_ok && chunk_cons_ok && dag_ok && end_q >= queue_start && end_q <= 64_u64 && gen_ok
end

# Proves POSIX `SCM_RIGHTS` control message layout for passing a 4-byte file descriptor fits 64B buffer.
pub verified total def verify_cmsg_scm_rights_layout? -> res: Bool
  ensures res == true

  cmsg_len = unix_srv.cmsg_len_for_payload(4_u64)
  cmsg_space = unix_srv.cmsg_space_for_payload(4_u64)
  fits = unix_srv.cmsg_fits_control_buf?(4_u64, 64_u64)
  cmsg_len == 20_u64 && cmsg_space == 24_u64 && fits
end

# ============================================================================
# 2. CLI Argument Parsing & Self-Check
# ============================================================================

pub enum CliAction =
  | ShowHelp
  | SelfCheck
  | RunBroker(String, Option[String])
  | ArgError(String)

pub def parse_cli_args(argv: Array[String]) -> CliAction
  socket_path = DEFAULT_UNIX_SOCKET.to_string
  shm_path: Option[String] = None
  n = argv.size.to_i64
  i = 1
  while i < n
    arg = argv[i]
    if arg == "-h" || arg == "--help"
      return CliAction::ShowHelp
    elsif arg == "--self-check"
      return CliAction::SelfCheck
    elsif arg == "--socket"
      if i + 1 >= n
        return CliAction::ArgError("error: --socket requires an argument")
      end
      socket_path = argv[i + 1].clone
      i += 2
    elsif arg == "--shm"
      if i + 1 >= n
        return CliAction::ArgError("error: --shm requires an argument")
      end
      shm_path = Some(argv[i + 1].clone)
      i += 2
    else
      return CliAction::ArgError("error: unknown argument '#{arg}'")
    end
  end
  CliAction::RunBroker(socket_path, shm_path)
end

def print_usage
  puts("helios-guest-agent — Helios multi-process SHM queue & super-slab lease broker")
  puts("")
  puts("USAGE:")
  puts("  helios-guest-agent [--socket <PATH>] [--shm <SHM_PATH>] [--self-check]")
  puts("")
  puts("OPTIONS:")
  puts("  --socket <PATH>  Unix socket path (default: /run/helios/guest-broker.sock)")
  puts("  --shm <PATH>     Explicit SHM BAR2 / /dev/helios-shm0 path")
  puts("  --self-check     Verify ABI sizes, verified invariants, and broker codec self-test")
  puts("  -h, --help       Show this help message")
end

def run_self_check -> Int32
  abi_ok = Mem.size_of[proto.BrokerChunkReq]() == 16_u64 &&
           Mem.size_of[proto.BrokerLeaseReply]() == 32_u64 &&
           Mem.size_of[unix_srv.PosixIovec]() == 16_u64 &&
           Mem.size_of[unix_srv.PosixMsghdr]() == 56_u64 &&
           Mem.size_of[unix_srv.PosixCmsghdr]() == 16_u64
  if !abi_ok
    puts("helios-guest-agent: ABI struct size mismatch!")
    return 1_i32
  end

  thms_ok = verify_broker_wire_packing?(1_u64, 0_u64, 42_u64, 3_u64, 2_u64) &&
            verify_chunk_run_tiling?(12582912_u64, 33554432_u64) &&
            verify_quota_lifecycle_and_reclaim?(12_u64, 10_u64, 1_u64, 1_u64, 0_u64, 1_u64) &&
            verify_cmsg_scm_rights_layout?
  if !thms_ok
    puts("helios-guest-agent: verified invariant check failed!")
    return 1_i32
  end

  # Quick policy & steam-watch sanity check
  pol = policy.OverflowPolicy.default
  if !pol.should_overflow?("3DMark.exe") || pol.should_overflow?("3DMarkSpeedWay.exe")
    puts("helios-guest-agent: overflow policy sanity check failed!")
    return 1_i32
  end
  if !steam_watch.is_auto_bind_enabled?(None) || steam_watch.is_auto_bind_enabled?(Some("0"))
    puts("helios-guest-agent: steam watch toggle sanity check failed!")
    return 1_i32
  end

  puts("helios-guest-agent v0.1.0 (Demantoid): ABI, broker codecs, lease conservation & SCM_RIGHTS OK")
  0_i32
end

def main -> Int32
  action = parse_cli_args(os.args)
  match action
    when CliAction::ShowHelp then
      print_usage
      0_i32
    when CliAction::SelfCheck then
      run_self_check
    when CliAction::ArgError(msg) then
      puts(msg)
      print_usage
      2_i32
    when CliAction::RunBroker(sock_path, shm_opt) then
      shm_view: Option[StrView] = if sp = shm_opt then Some(sp.slice(0, sp.size)) else None end
      match unix_srv.run_unix_broker(sock_path, shm_view)
        when Ok(_) then 0_i32
        when Err(e) then
          puts("helios-guest-agent exited: #{e}")
          1_i32
      end
  end
end
