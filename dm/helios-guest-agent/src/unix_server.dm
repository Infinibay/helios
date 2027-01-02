# Helios Guest Agent — Linux Unix Domain Socket (`SCM_RIGHTS`) SHM Broker Server
# Owns:    `/run/helios/guest-broker.sock` listener, BAR2/memfd FD passing, chunk RPC loop
# Flow:    guest ICDs -> unix_server -> lease.dm & helios-shm
# Failure: closes client FDs cleanly on disconnect and reclaims leased queues/slabs
# Debug:   HELIOS_DEBUG=shm (verified by tests/server_e2e_test.dm)

module HeliosGuestAgentUnixServer

import std.os as os
import std.os.ffi as ffi
import std.os.sys as sys
import std.io.fs as fs
import std.io.path as path
import std.net as net
import std.sync.mutex as mutex
import std.sync.thread as thread
import helios_shm.constants as shm_c
import helios_shm.geometry as shm_geom
import helios_shm.region as shm_reg
import protocol as proto
import lease as lease
import reclaim as reclaim

# ============================================================================
# 1. Minimal Audited `libc` FFI Surface for POSIX `SCM_RIGHTS` (`sendmsg`/`recvmsg`)
# ============================================================================

pub const POSIX_SOL_SOCKET: Int32 = 1_i32
pub const POSIX_SCM_RIGHTS: Int32 = 1_i32
pub const POSIX_MSG_NOSIGNAL: Int32 = 0x4000_i32
pub const POSIX_EINTR: Int32 = 4_i32
pub const POSIX_EAGAIN: Int32 = 11_i32

# Exact Linux 64-bit (x86_64 / aarch64) POSIX ABI structs for sendmsg/recvmsg + SCM_RIGHTS.
#[repr(C)]
pub struct PosixIovec
  iov_base: RawPtr
  iov_len: Size
end

#[repr(C)]
pub struct PosixMsghdr
  msg_name: RawPtr
  msg_namelen: UInt32
  _pad_namelen: UInt32
  msg_iov: RawPtr
  msg_iovlen: Size
  msg_control: RawPtr
  msg_controllen: Size
  msg_flags: Int32
  _pad_flags: Int32
end

#[repr(C)]
pub struct PosixCmsghdr
  cmsg_len: Size
  cmsg_level: Int32
  cmsg_type: Int32
end

extern_spec("libc")
  def c_sendmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "sendmsg"
  def c_recvmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "recvmsg"
  def c_read_raw(fd: Int32, buf: RawPtr, count: Size) -> Int64 as "read"
  def c_write_raw(fd: Int32, buf: RawPtr, count: Size) -> Int64 as "write"
  def c_close_fd(fd: Int32) -> Int32 as "close"
end

# ============================================================================
# 2. Formally Verified POSIX `CMSG_*` 64-Bit Alignment & Control-Buffer Bounds
# ============================================================================

pub verified total def cmsg_align_64(n: UInt64) -> res: UInt64
  requires n <= 4096_u64
  ensures  res >= n && res < n + 8_u64 && (res % 8_u64) == 0_u64
  ensures  (n % 8_u64) == 0_u64 ==> res == n

  rem = n % 8_u64
  if rem == 0_u64 then n else n + (8_u64 - rem) end
end

pub verified total def cmsg_len_for_payload(payload_bytes: UInt64) -> res: UInt64
  requires payload_bytes <= 1024_u64
  ensures  res == 16_u64 + payload_bytes && res >= 16_u64 && res <= 1040_u64

  16_u64 + payload_bytes
end

pub verified total def cmsg_space_for_payload(payload_bytes: UInt64) -> res: UInt64
  requires payload_bytes <= 1024_u64
  ensures  res >= 16_u64 + payload_bytes && (res % 8_u64) == 0_u64 && res <= 1048_u64

  16_u64 + cmsg_align_64(payload_bytes)
end

pub verified total def cmsg_fits_control_buf?(payload_bytes: UInt64, buf_bytes: UInt64) -> res: Bool
  requires payload_bytes <= 1024_u64 && buf_bytes <= 4096_u64
  ensures  res ==> cmsg_space_for_payload(payload_bytes) <= buf_bytes

  cmsg_space_for_payload(payload_bytes) <= buf_bytes
end

# ============================================================================
# 3. `SCM_RIGHTS` Lease Reply Send / Receive & Exact 16-Byte Chunk RPC I/O
# ============================================================================

const CMSG_OFF_LEVEL: UInt64 = 8_u64
const CMSG_OFF_TYPE: UInt64  = 12_u64
const CMSG_OFF_DATA: UInt64  = 16_u64

# Sends the 32-byte `BrokerLeaseReply` over a Unix stream FD, optionally attaching an FD via `SCM_RIGHTS`.
pub def send_lease_reply(
  stream_fd: Int32,
  reply: proto.BrokerLeaseReply,
  fd_to_pass: Option[Int32]
) -> Result[Unit, String]
  return Err("invalid stream fd") if stream_fd < 0_i32
  bytes = reply.to_le_bytes
  iov = PosixIovec.new(
    iov_base: Mem.addr_of(bytes),
    iov_len: proto.BROKER_LEASE_REPLY_SIZE
  )
  cmsg_buf: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  ctrl_ptr = Ffi.null
  ctrl_len: Size = 0_u64

  if fd = fd_to_pass
    space = cmsg_space_for_payload(4_u64) # 24 bytes on 64-bit Linux
    cmsg_len = cmsg_len_for_payload(4_u64) # 20 bytes on 64-bit Linux
    if !cmsg_fits_control_buf?(4_u64, 64_u64)
      return Err("cmsg control buffer too small")
    end
    ctrl_ptr = Mem.addr_of(mut cmsg_buf)
    ctrl_len = space
    base_u64 = ffi.ptr_to_u64(ctrl_ptr)
    # Write PosixCmsghdr { cmsg_len: 20, cmsg_level: SOL_SOCKET, cmsg_type: SCM_RIGHTS } + fd at +16
    Mem.volatile_write_u64(base_u64, cmsg_len)
    Mem.volatile_write_u32(base_u64 + CMSG_OFF_LEVEL, POSIX_SOL_SOCKET.to_u32)
    Mem.volatile_write_u32(base_u64 + CMSG_OFF_TYPE, POSIX_SCM_RIGHTS.to_u32)
    Mem.volatile_write_u32(base_u64 + CMSG_OFF_DATA, fd.to_u32)
  end

  msg = PosixMsghdr.new(
    msg_name: Ffi.null,
    msg_namelen: 0_u32,
    _pad_namelen: 0_u32,
    msg_iov: Mem.addr_of(mut iov),
    msg_iovlen: 1_u64,
    msg_control: ctrl_ptr,
    msg_controllen: ctrl_len,
    msg_flags: 0_i32,
    _pad_flags: 0_i32
  )

  while true
    rc = trusted(reason: "POSIX sendmsg on valid Unix socket with bounded 32B iovec and optional 24B SCM_RIGHTS cmsg") do
      libc.c_sendmsg(stream_fd, Mem.addr_of(msg), POSIX_MSG_NOSIGNAL)
    end
    if rc >= 0
      if rc.to_u64 != proto.BROKER_LEASE_REPLY_SIZE
        return Err("short sendmsg lease reply: #{rc}")
      end
      return Ok(Unit)
    end
    err = sys.errno
    if err == POSIX_EINTR
      next
    end
    return Err("sendmsg failed: #{sys.strerror(err)}")
  end
  Ok(Unit)
end

pub struct RecvLeaseResult
  reply: proto.BrokerLeaseReply
  fd: Option[Int32]
end

# Receives a 32-byte `BrokerLeaseReply` and optional `SCM_RIGHTS` FD from a Unix stream FD.
pub def recv_lease_reply(stream_fd: Int32) -> Result[RecvLeaseResult, String]
  return Err("invalid stream fd") if stream_fd < 0_i32
  buf: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  iov = PosixIovec.new(
    iov_base: Mem.addr_of(mut buf),
    iov_len: proto.BROKER_LEASE_REPLY_SIZE
  )
  cmsg_buf: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  ctrl_ptr = Mem.addr_of(mut cmsg_buf)
  msg = PosixMsghdr.new(
    msg_name: Ffi.null,
    msg_namelen: 0_u32,
    _pad_namelen: 0_u32,
    msg_iov: Mem.addr_of(mut iov),
    msg_iovlen: 1_u64,
    msg_control: ctrl_ptr,
    msg_controllen: 64_u64,
    msg_flags: 0_i32,
    _pad_flags: 0_i32
  )

  n: Int64 = -1
  while true
    n = trusted(reason: "POSIX recvmsg on valid Unix socket with bounded 32B iovec and 64B cmsg buffer") do
      libc.c_recvmsg(stream_fd, Mem.addr_of(mut msg), 0_i32)
    end
    if n >= 0
      break
    end
    err = sys.errno
    if err == POSIX_EINTR
      next
    end
    return Err("recvmsg failed: #{sys.strerror(err)}")
  end

  got_fd: Option[Int32] = None
  clen = msg.msg_controllen
  base_u64 = ffi.ptr_to_u64(ctrl_ptr)
  off: UInt64 = 0_u64
  while off + 16_u64 <= clen && off < 64_u64
    hdr_len = Mem.volatile_read_u64(base_u64 + off)
    break if hdr_len < 16_u64 || hdr_len > clen - off
    lvl = Mem.volatile_read_u32(base_u64 + off + CMSG_OFF_LEVEL).to_i32
    typ = Mem.volatile_read_u32(base_u64 + off + CMSG_OFF_TYPE).to_i32
    if lvl == POSIX_SOL_SOCKET && typ == POSIX_SCM_RIGHTS && hdr_len >= 20_u64
      fd_off = CMSG_OFF_DATA
      while fd_off + 4_u64 <= hdr_len && off + fd_off + 4_u64 <= 64_u64
        raw_fd = Mem.volatile_read_u32(base_u64 + off + fd_off).to_i32
        if raw_fd >= 0_i32
          if n.to_u64 == proto.BROKER_LEASE_REPLY_SIZE && got_fd.none?
            got_fd = Some(raw_fd)
          else
            close_raw_fd(raw_fd)
          end
        end
        fd_off += 4_u64
      end
    end
    step = cmsg_align_64(if hdr_len <= 64_u64 then hdr_len else 64_u64 end)
    break if step == 0_u64
    off += step
  end

  if n.to_u64 != proto.BROKER_LEASE_REPLY_SIZE
    if fd_v = got_fd
      close_raw_fd(fd_v)
    end
    return Err("short recvmsg lease reply: #{n}")
  end

  Ok(RecvLeaseResult.new(reply: proto.BrokerLeaseReply.from_le_bytes(buf), fd: got_fd))
end

pub def close_raw_fd(fd: Int32)
  return if fd < 0_i32
  _ = trusted(reason: "close owned raw POSIX fd received via SCM_RIGHTS") do
    libc.c_close_fd(fd)
  end
end

# Reads exactly 16 bytes from `fd` into `buf`.
# Returns: `1_i32` = got 16B; `0_i32` = EOF/fatal error; `-1_i32` = timeout/EAGAIN (retryable).
pub def read_exact_16(fd: Int32, mut buf: FixedArray[UInt8, 16]) -> Int32
  return 0_i32 if fd < 0_i32
  base_u64 = ffi.ptr_to_u64(Mem.addr_of(mut buf))
  got: Size = 0_u64
  mut partial_eagain: UInt32 = 0_u32
  while got < 16_u64
    rem = 16_u64 - got
    n = trusted(reason: "POSIX read into bounded 16-byte stack FixedArray at valid offset got < 16") do
      dst_ptr = ffi.u64_to_ptr(base_u64 + got)
      libc.c_read_raw(fd, dst_ptr, rem)
    end
    if n > 0
      got += n.to_size
      partial_eagain = 0_u32
    elsif n == 0
      return 0_i32
    else
      err = sys.errno
      if err == POSIX_EINTR
        next
      elsif err == POSIX_EAGAIN
        if got == 0_u64
          return -1_i32
        end
        partial_eagain += 1_u32
        return 0_i32 if partial_eagain > 4_u32
        next
      else
        return 0_i32
      end
    end
  end
  1_i32
end

# Writes all 16 bytes of `buf` to `fd`. Returns `true` on complete write.
pub def write_all_16(fd: Int32, buf: FixedArray[UInt8, 16]) -> Bool
  return false if fd < 0_i32
  base_u64 = ffi.ptr_to_u64(Mem.addr_of(buf))
  sent: Size = 0_u64
  while sent < 16_u64
    rem = 16_u64 - sent
    n = trusted(reason: "POSIX write from bounded 16-byte stack FixedArray at valid offset sent < 16") do
      src_ptr = ffi.u64_to_ptr(base_u64 + sent)
      libc.c_write_raw(fd, src_ptr, rem)
    end
    if n > 0
      sent += n.to_size
    elsif n == 0
      return false
    else
      err = sys.errno
      if err == POSIX_EINTR
        next
      else
        return false
      end
    end
  end
  true
end

# ============================================================================
# 4. SHM Device Discovery & OVMF 64-Bit Uncachable MTRR Write-Back Fix
# ============================================================================

def trim_ascii_str(s: StrView) -> StrView
  n = s.size
  lo = 0
  while lo < n
    b = s.byte_at(lo)
    break if !(b == 32_u8 || b == 9_u8 || b == 10_u8 || b == 13_u8)
    lo += 1
  end
  hi = n
  while hi > lo
    b = s.byte_at(hi - 1)
    break if !(b == 32_u8 || b == 9_u8 || b == 10_u8 || b == 13_u8)
    hi -= 1
  end
  s.slice(lo, hi)
end

def ascii_eq_ignore_case?(a: StrView, b: StrView) -> Bool
  na = a.size
  return false if na != b.size
  i = 0
  while i < na
    ba = a.byte_at(i)
    bb = b.byte_at(i)
    la = if ba >= 65_u8 && ba <= 90_u8 then ba + 32_u8 else ba end
    lb = if bb >= 65_u8 && bb <= 90_u8 then bb + 32_u8 else bb end
    return false if la != lb
    i += 1
  end
  true
end

pub def parse_hex_u64(raw: StrView) -> Option[UInt64]
  s = trim_ascii_str(raw)
  s = if s.starts_with?("0x") || s.starts_with?("0X") then s.slice(2, s.size) else s end
  n = s.size
  return None if n == 0 || n > 16
  acc: UInt64 = 0_u64
  i = 0
  while i < n
    b = s.byte_at(i)
    d: UInt64 = if b >= 48_u8 && b <= 57_u8
      (b - 48_u8).to_u64
    elsif b >= 97_u8 && b <= 102_u8
      (b - 87_u8).to_u64
    elsif b >= 65_u8 && b <= 70_u8
      (b - 55_u8).to_u64
    else
      return None
    end
    acc = (acc << 4_u64) | d
    i += 1
  end
  Some(acc)
end

pub def parse_dec_u64(raw: StrView) -> Option[UInt64]
  s = trim_ascii_str(raw)
  n = s.size
  return None if n == 0
  acc: UInt64 = 0_u64
  i = 0
  while i < n
    b = s.byte_at(i)
    return None if b < 48_u8 || b > 57_u8
    d = (b - 48_u8).to_u64
    return None if acc > (UInt64::MAX - d) / 10_u64
    acc = acc * 10_u64 + d
    i += 1
  end
  Some(acc)
end

# Extracts PCI BAR2 physical base address (>= 4 GiB) from sysfs `/sys/bus/pci/devices/*/resource` line 2.
pub def parse_pci_bar2_phys(resource_text: StrView) -> Option[UInt64]
  n = resource_text.size
  line_idx = 0
  start = 0
  i = 0
  while i <= n
    at_end = i == n
    is_nl = if at_end then true else resource_text.byte_at(i) == 10_u8 end
    if is_nl
      if line_idx == 2
        line = trim_ascii_str(resource_text.slice(start, i))
        # First whitespace-separated token is BAR2 start address
        k = 0
        ln = line.size
        while k < ln && line.byte_at(k) != 32_u8 && line.byte_at(k) != 9_u8
          k += 1
        end
        if addr = parse_hex_u64(line.slice(0, k))
          if addr >= 4294967296_u64
            return Some(addr)
          end
        end
        return None
      end
      line_idx += 1
      start = i + 1
    end
    i += 1
  end
  None
end

def find_substr(hay: StrView, needle: StrView) -> Int64
  hn = hay.size
  nn = needle.size
  return 0 if nn == 0
  return -1 if nn > hn
  i = 0
  while i <= hn - nn
    matched = true
    j = 0
    while j < nn
      if hay.byte_at(i + j) != needle.byte_at(j)
        matched = false
        break
      end
      j += 1
    end
    return i if matched
    i += 1
  end
  -1
end

# Parses one `/proc/mtrr` line and returns `Some(reg_num)` iff it is a 64-bit `uncachable`
# MTRR entry covering `bar2_addr`.
pub def parse_mtrr_uncachable_reg(line: StrView, bar2_addr: UInt64) -> Option[UInt32]
  return None if find_substr(line, "uncachable") < 0
  return None if !line.starts_with?("reg")
  colon = find_substr(line, ":")
  return None if colon <= 3
  reg_num = match parse_dec_u64(line.slice(3, colon))
    when Some(v) then v
    when None    then return None
  end
  base_pos = find_substr(line, "base=0x")
  return None if base_pos < 0
  b_start = base_pos + 7
  b_end = b_start
  while b_end < line.size && line.byte_at(b_end) != 32_u8 && line.byte_at(b_end) != 9_u8
    b_end += 1
  end
  base = match parse_hex_u64(line.slice(b_start, b_end))
    when Some(v) then v
    when None    then return None
  end
  return None if base < 4294967296_u64

  size_pos = find_substr(line, "size=")
  return None if size_pos < 0
  s_start = size_pos + 5
  tail = line.slice(s_start, line.size)
  gb_pos = find_substr(tail, "GB")
  mb_pos = find_substr(tail, "MB")
  kb_pos = find_substr(tail, "KB")
  mut unit_pos: Int64 = -1
  mut unit_mult: UInt64 = 0_u64
  if gb_pos > 0 && (unit_pos < 0 || gb_pos < unit_pos)
    unit_pos = gb_pos; unit_mult = 1073741824_u64
  end
  if mb_pos > 0 && (unit_pos < 0 || mb_pos < unit_pos)
    unit_pos = mb_pos; unit_mult = 1048576_u64
  end
  if kb_pos > 0 && (unit_pos < 0 || kb_pos < unit_pos)
    unit_pos = kb_pos; unit_mult = 1024_u64
  end
  return None if unit_pos <= 0
  size_val = match parse_dec_u64(line.slice(s_start, s_start + unit_pos))
    when Some(v) then v
    when None    then return None
  end
  bytes = if size_val > UInt64::MAX / unit_mult then UInt64::MAX else size_val * unit_mult end
  end_addr = if base > UInt64::MAX - bytes then UInt64::MAX else base + bytes end
  if bar2_addr >= base && bar2_addr < end_addr && reg_num <= 4294967295_u64
    Some(reg_num.to_u32)
  else
    None
  end
end

# Discovers the guest SHM path: explicit -> `HELIOS_SHM_PATH` -> `/dev/helios-shm0` ->
# PCI `1af4:1110` (`resource2_wc` preferred over `resource2`).
pub def discover_shm_path(explicit: Option[StrView]) -> Option[String]
  if p = explicit
    if !p.empty? && fs.exists?(p)
      return Some(p.to_string)
    end
  end
  if env_p = os.env("HELIOS_SHM_PATH")
    if !env_p.empty? && fs.exists?(env_p)
      return Some(env_p)
    end
  end
  if fs.exists?("/dev/helios-shm0")
    return Some("/dev/helios-shm0")
  end
  match fs.read_dir("/sys/bus/pci/devices")
    when Ok(entries) then
      en = entries.size.to_i64
      ei = 0
      while ei < en
        dev_dir = entries[ei].path
        v_str = match fs.read_string(path.join(dev_dir, "vendor"))
          when Ok(s)  then s
          when Err(_) then ""
        end
        d_str = match fs.read_string(path.join(dev_dir, "device"))
          when Ok(s)  then s
          when Err(_) then ""
        end
        if ascii_eq_ignore_case?(trim_ascii_str(v_str), "0x1af4") &&
           ascii_eq_ignore_case?(trim_ascii_str(d_str), "0x1110")
          res2_wc = path.join(dev_dir, "resource2_wc")
          return Some(res2_wc) if fs.exists?(res2_wc)
          res2 = path.join(dev_dir, "resource2")
          return Some(res2) if fs.exists?(res2)
        end
        ei += 1
      end
    when Err(_) then
  end
  None
end

# Disables any 64-bit uncachable OVMF MTRR covering ivshmem BAR2 for Write-Back `/dev/helios-shm0`.
pub def ensure_writeback_mtrr_for_ivshmem
  bar2_phys: Option[UInt64] = None
  match fs.read_dir("/sys/bus/pci/devices")
    when Ok(entries) then
      en = entries.size.to_i64
      ei = 0
      while ei < en
        dev_dir = entries[ei].path
        v_str = match fs.read_string(path.join(dev_dir, "vendor"))
          when Ok(s)  then s
          when Err(_) then ""
        end
        d_str = match fs.read_string(path.join(dev_dir, "device"))
          when Ok(s)  then s
          when Err(_) then ""
        end
        if ascii_eq_ignore_case?(trim_ascii_str(v_str), "0x1af4") &&
           ascii_eq_ignore_case?(trim_ascii_str(d_str), "0x1110")
          match fs.read_string(path.join(dev_dir, "resource"))
            when Ok(res_txt) then
              if addr = parse_pci_bar2_phys(res_txt)
                bar2_phys = Some(addr)
                break
              end
            when Err(_) then
          end
        end
        ei += 1
      end
    when Err(_) then
  end

  bar2_addr = match bar2_phys
    when Some(a) then a
    when None    then return
  end
  mtrr_txt = match fs.read_string("/proc/mtrr")
    when Ok(s)  then s
    when Err(_) then return
  end

  n = mtrr_txt.size
  start = 0
  i = 0
  while i <= n
    at_end = i == n
    is_nl = if at_end then true else mtrr_txt.byte_at(i) == 10_u8 end
    if is_nl
      line = mtrr_txt.slice(start, i)
      if reg_num = parse_mtrr_uncachable_reg(line, bar2_addr)
        _ = fs.write_string("/proc/mtrr", "disable=#{reg_num}\n")
      end
      start = i + 1
    end
    i += 1
  end
end

# ============================================================================
# 5. Host-Restart Auto-Reattach & Multi-Process Unix Socket Broker Server
# ============================================================================

# Detects a `helios-host` restart (`HOST_STATE_READY` or changed `session_epoch`),
# completes the new handshake, refreshes superblock geometry, and resets `LeaseManager`.
pub def maybe_reattach_on_host_restart!(
  region: shm_reg.ShmRegion,
  mut mgr: mutex.Locked[lease.LeaseManager],
  mut current_epoch: UInt64,
  broker_gen_addr: UInt64,
  mut total_slabs_out: UInt32
) -> Bool
  sb = region.superblock
  state = sb.load_host_state
  epoch = sb.session_epoch
  needs_reattach = state == shm_c.HOST_STATE_READY ||
                   (state == shm_c.HOST_STATE_ACTIVE && epoch != 0_u64 && epoch != current_epoch)
  return false if !needs_reattach

  req_feats = shm_c.FEAT_COHERENT_SHM |
              shm_c.FEAT_BULK_ARENA |
              shm_c.FEAT_DOORBELL_EVENTFD |
              shm_c.FEAT_ZERO_COPY_PRESENT |
              shm_c.FEAT_MULTI_QUEUE |
              shm_c.FEAT_TIMELINE_SLOTS |
              shm_c.FEAT_CUDA_PROXY |
              shm_c.FEAT_VRAM_PRESSURE
  reg_c = region.clone_region
  sess_res = if state == shm_c.HOST_STATE_READY
    shm_reg.ShmGuestSession.attach(take reg_c, req_feats, 12_u32, 5000000000_u64)
  else
    shm_reg.ShmGuestSession.attach_existing(take reg_c)
  end

  match sess_res
    when Ok(sess) then
      new_epoch = sess.attached_session_epoch
      new_queues = sess.geometry.queue_count
      ss = shm_geom.compute_super_slab_geometry(sess.geometry.coherent_heap_size)
      eff_slab_sz = if ss.slab_size < proto.SUB_SLAB_CHUNK_SIZE then proto.SUB_SLAB_CHUNK_SIZE else ss.slab_size end
      current_epoch = new_epoch
      total_slabs_out = ss.slab_count
      new_gen: UInt64 = 1_u64
      mgr.lock! do |mut m|
        m.set_shm_len!(region.len)
        new_gen = m.reset_geometry!(new_queues, ss.slab_count, eff_slab_sz)
      end
      Atomic.store_u64_release(broker_gen_addr, new_gen)
      true
    when Err(_) then
      false
  end
end

# Serves 16-byte on-demand chunk acquire/release RPCs until EOF or host restart.
# Returns `true` if the loop exited because `broker_gen_addr` changed (host restarted).
def serve_unix_chunk_loop!(
  stream_fd: Int32,
  lease_id: UInt64,
  my_gen: UInt64,
  broker_gen_addr: UInt64,
  mut mgr: mutex.Locked[lease.LeaseManager]
) -> Bool
  req_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  while true
    return true if Atomic.load_u64_acquire(broker_gen_addr) != my_gen
    rc = read_exact_16(stream_fd, mut req_buf)
    if rc < 0_i32
      # 250ms SO_RCVTIMEO / EAGAIN -> loop back to re-check generation
      next
    elsif rc == 0_i32
      return false
    end
    return true if Atomic.load_u64_acquire(broker_gen_addr) != my_gen
    req = proto.BrokerChunkReq.from_le_bytes(req_buf)
    next if !req.valid_magic?
    resp = proto.BrokerChunkResp.zero
    mgr.lock! do |mut m|
      resp = m.handle_chunk_request!(lease_id, req)
    end
    return false if !write_all_16(stream_fd, resp.to_le_bytes)
  end
  false
end

# Serves one accepted Unix broker client connection until EOF, error, or host-restart generation change.
def handle_client_connection!(
  take stream: net.UnixStream,
  region: shm_reg.ShmRegion,
  bar2_fd: Int32,
  mut mgr: mutex.Locked[lease.LeaseManager],
  my_epoch: UInt64,
  my_gen: UInt64,
  broker_gen_addr: UInt64
)
  _ = sys.fcntl_nonblock(stream.fd, false)
  _ = stream.set_timeouts!(250, 250)

  # Acquire an on-demand lease atomically iff generation still matches `my_gen`.
  acq_aborted = false
  has_lease = false
  lease_id: UInt64 = 0_u64
  reply = proto.BrokerLeaseReply.overflow(region.len)

  mgr.lock! do |mut m|
    match m.acquire_ondemand_for_generation!(my_gen)
      when None then
        acq_aborted = true
      when Some(acq) then
        reply = acq.reply
        if lid = acq.lease_id
          has_lease = true
          lease_id = lid
        end
    end
  end
  return if acq_aborted

  # Guarantee deterministic release/quarantine on every exit path once a lease is held.
  quarantine_flag = false
  defer do
    if has_lease
      mgr.lock! do |mut m|
        m.release_with_quarantine!(lease_id, quarantine_flag)
      end
    end
  end

  # Guard against generation bump racing between acquire and send
  gen_still_valid = true
  mgr.lock! do |mut m|
    gen_still_valid = m.generation == my_gen
  end
  return if !gen_still_valid

  fd_opt: Option[Int32] = if has_lease && bar2_fd >= 0_i32 then Some(bar2_fd) else None end
  return if send_lease_reply(stream.fd, reply, fd_opt).err?
  return if !has_lease

  host_restarted = serve_unix_chunk_loop!(stream.fd, lease_id, my_gen, broker_gen_addr, mut mgr)
  if !host_restarted && Atomic.load_u64_acquire(broker_gen_addr) == my_gen
    failed = reclaim.reclaim_queues_for_epoch(
      region,
      reply.queue_start,
      reply.queue_count,
      Some(my_epoch)
    )
    quarantine_flag = true if !failed.empty?
  end
end

# Serves broker clients on `socket_path` backed by `region` until `stop_addr` becomes non-zero.
pub def serve_region_with_slab_size(
  socket_path: StrView,
  take region: shm_reg.ShmRegion,
  total_queues: UInt32,
  total_slabs: UInt32,
  super_slab_size: UInt64,
  stop_addr: UInt64
) -> Result[Unit, String]
  parent = path.dirname(socket_path)
  if !parent.empty? && parent != "."
    _ = fs.mkdir_all(parent, 0o755_i32)
  end
  _ = fs.remove_file(socket_path)

  listener = match net.UnixListener.bind(socket_path)
    when Ok(l)  then l
    when Err(e) then return Err("unix bind failed: #{e.message}")
  end
  defer { _ = fs.remove_file(socket_path) }

  # Allow all local guest desktop users to request a disjoint SHM queue/slab lease.
  _ = fs.chmod(socket_path, 0o666_i32)
  if sys.fcntl_nonblock(listener.fd, true).err?
    return Err("failed to set nonblocking mode on Unix listener")
  end

  bar2_fd = region.raw_fd
  lm = lease.LeaseManager.create_with_slab_size(total_queues, total_slabs, super_slab_size, region.len)
  mgr = mutex.Locked[lease.LeaseManager].new(take lm)
  current_epoch = region.superblock.session_epoch
  cur_slabs = total_slabs
  broker_gen: UInt64 = 1_u64
  broker_gen_addr = ffi.ptr_to_u64(Mem.addr_of(mut broker_gen))

  task_scope do |scope|
    while Atomic.load_i32_acquire(stop_addr) == 0_i32
      _ = maybe_reattach_on_host_restart!(
        region,
        mut mgr,
        mut current_epoch,
        broker_gen_addr,
        mut cur_slabs
      )

      # Poll listener up to 5 ms so stop_flag and host-restart checks remain responsive
      pr = sys.poll_fd(listener.fd, sys.POLLIN, 5_i32)
      ready = match pr
        when Ok(ev) then (ev & sys.POLLIN) != 0_i32
        when Err(_) then false
      end
      if !ready
        next
      end

      match listener.accept!
        when Ok(stream) then
          _ = maybe_reattach_on_host_restart!(
            region,
            mut mgr,
            mut current_epoch,
            broker_gen_addr,
            mut cur_slabs
          )
          reg_c = region.clone_region
          my_ep = current_epoch
          my_g = Atomic.load_u64_acquire(broker_gen_addr)
          _ = scope.spawn(take stream, take reg_c) do |take st, take rc|
            handle_client_connection!(take st, rc, bar2_fd, mut mgr, my_ep, my_g, broker_gen_addr)
          end
        when Err(_) then
          thread.sleep_ms(5)
      end
    end
  end

  Ok(Unit)
end

pub def serve_region(
  socket_path: StrView,
  take region: shm_reg.ShmRegion,
  total_queues: UInt32,
  total_slabs: UInt32,
  stop_addr: UInt64
) -> Result[Unit, String]
  serve_region_with_slab_size(
    socket_path,
    take region,
    total_queues,
    total_slabs,
    33554432_u64,
    stop_addr
  )
end

# Production entry point: discovers SHM, acquires `ShmOwnerLock`, attaches session, and serves broker.
pub def run_unix_broker(socket_path: StrView, explicit_shm: Option[StrView]) -> Result[Unit, String]
  shm_path = match discover_shm_path(explicit_shm)
    when Some(p) then p
    when None    then return Err("no Helios SHM BAR2 or /dev/helios-shm0 found")
  end
  if shm_path == "/dev/helios-shm0"
    ensure_writeback_mtrr_for_ivshmem
  end

  parent = path.dirname(socket_path)
  lock_dir = if parent.empty? || parent == "." then "/tmp" else parent.to_string end
  _ = fs.mkdir_all(lock_dir, 0o755_i32)
  lock_path = path.join(lock_dir, "helios-shm-owner.lock")
  owner_lock_opt = match shm_reg.ShmOwnerLock.try_acquire(lock_path)
    when Ok(opt) then opt
    when Err(_)  then return Err("failed to acquire SHM owner lock")
  end
  owner_lock = match owner_lock_opt
    when Some(l) then l
    when None    then return Err("another Helios process already owns SHM")
  end
  defer { owner_lock.release! }

  region = match shm_reg.ShmRegion.open_file(shm_path)
    when Ok(r)  then r
    when Err(_) then return Err("open SHM failed: #{shm_path}")
  end

  req_feats = shm_c.FEAT_COHERENT_SHM |
              shm_c.FEAT_BULK_ARENA |
              shm_c.FEAT_DOORBELL_EVENTFD |
              shm_c.FEAT_ZERO_COPY_PRESENT |
              shm_c.FEAT_MULTI_QUEUE |
              shm_c.FEAT_TIMELINE_SLOTS |
              shm_c.FEAT_CUDA_PROXY |
              shm_c.FEAT_VRAM_PRESSURE
  r1 = region.clone_region
  sess = match shm_reg.ShmGuestSession.attach_existing(take r1)
    when Ok(s)  then s
    when Err(_) then
      r2 = region.clone_region
      match shm_reg.ShmGuestSession.attach(take r2, req_feats, 8_u32, 10000000000_u64)
        when Ok(s2) then s2
        when Err(_) then return Err("SHM attach/handshake failed")
      end
  end

  total_queues = sess.geometry.queue_count
  ss = shm_geom.compute_super_slab_geometry(sess.geometry.coherent_heap_size)
  eff_slab_sz = if ss.slab_size < proto.SUB_SLAB_CHUNK_SIZE then proto.SUB_SLAB_CHUNK_SIZE else ss.slab_size end

  stop_flag: Int32 = 0_i32
  stop_addr = ffi.ptr_to_u64(Mem.addr_of(mut stop_flag))
  serve_region_with_slab_size(
    socket_path,
    take region,
    total_queues,
    ss.slab_count,
    eff_slab_sz,
    stop_addr
  )
end
