# Helios SHM — Shared-Memory Region Mapping, Host/Guest Handshake & Channels
# Owns:    ShmRegion (memfd/BAR2 mmap), ShmHostSession, ShmGuestSession, queue channels
# Flow:    helios-host / helios-guest-agent / ICDs -> region -> ring & arena
# Failure: validates superblock & geometry before exposing channels; unmaps on drop
# Debug:   HELIOS_DEBUG=shm (invalid superblocks return descriptive ShmError::InvalidSuperblock)

module HeliosShmRegion

import constants as c
import layout as layout
import geometry as geom
import doorbell as db
import ring as ring
import arena as arena
import std.os as os
import std.os.sys as sys
import std.os.ffi as ffi
import std.io.fs as fs
import std.core.cpu as cpu

# ============================================================================
# 1. POSIX Syscalls for SHM File Backing, memfd, ftruncate, lseek, flock, mmap
# ============================================================================

const POSIX_O_RDWR: Int32 = 2_i32
const POSIX_O_CREAT: Int32 = 64_i32
const POSIX_O_TRUNC: Int32 = 512_i32
const POSIX_O_CLOEXEC: Int32 = 524288_i32
const POSIX_PROT_RW: Int32 = 3_i32   # PROT_READ | PROT_WRITE
const POSIX_MAP_SHARED: Int32 = 1_i32
const POSIX_SEEK_SET: Int32 = 0_i32
const POSIX_SEEK_END: Int32 = 2_i32
const POSIX_LOCK_EX: Int32 = 2_i32
const POSIX_LOCK_NB: Int32 = 4_i32
const POSIX_EAGAIN: Int32 = 11_i32

extern_spec("libc")
  def shm_c_open(path: ffi.CStr, flags: Int32, mode: UInt32) -> Int32 as "open"
  def shm_c_close(fd: Int32) -> Int32 as "close"
  def shm_c_ftruncate(fd: Int32, len: Int64) -> Int32 as "ftruncate"
  def shm_c_lseek(fd: Int32, offset: Int64, whence: Int32) -> Int64 as "lseek"
  def shm_c_flock(fd: Int32, op: Int32) -> Int32 as "flock"
  def shm_c_mmap(addr: RawPtr, len: Size, prot: Int32, flags: Int32, fd: Int32, offset: Int64) -> RawPtr as "mmap"
  def shm_c_munmap(addr: RawPtr, len: Size) -> Int32 as "munmap"
  def shm_c_unlink(path: ffi.CStr) -> Int32 as "unlink"
end

# ============================================================================
# 2. Top-Level ShmError & Conversions
# ============================================================================

pub enum ShmError =
  | Io(String)
  | InvalidConfig(String)
  | InvalidSuperblock(String)
  | QueueAlreadyClaimed(UInt32)
  | InvalidPacket(String)
  | PacketTooLarge(UInt64, UInt64)
  | Timeout
  | InvalidState(UInt32)
  | Fault(ring.ShmFault)

pub def from_geom_err(e: geom.GeometryError) -> ShmError
  match e
    when geom.GeometryError::InvalidQueueCount    then ShmError::InvalidConfig("queue_count out of 1..=64")
    when geom.GeometryError::InvalidTotalSize     then ShmError::InvalidConfig("total_shm_size must be page-aligned and <= 4 GiB")
    when geom.GeometryError::InvalidCmdRingCap    then ShmError::InvalidConfig("cmd_ring_capacity must be power of two >= 64 KiB")
    when geom.GeometryError::InvalidCompRingCap   then ShmError::InvalidConfig("comp_ring_capacity must be power of two >= 64 KiB")
    when geom.GeometryError::InvalidCoherentAlign then ShmError::InvalidConfig("coherent_heap_align must be a power of two")
    when geom.GeometryError::BulkPerQueueTooSmall then ShmError::InvalidConfig("bulk_per_queue_bytes too small (each direction needs >= 8 KiB)")
    when geom.GeometryError::Overflow             then ShmError::InvalidConfig("SHM geometry arithmetic overflow")
    when geom.GeometryError::ShmTooSmall          then ShmError::InvalidConfig("SHM region too small for configured rings and bulk arena")
  end
end

pub def from_push_err(e: ring.RingPushErr) -> ShmError
  match e
    when ring.RingPushErr::InvalidPacket            then ShmError::InvalidPacket("invalid SHM packet or forbidden flag/opcode")
    when ring.RingPushErr::PacketTooLarge(sz, max)  then ShmError::PacketTooLarge(sz, max)
    when ring.RingPushErr::Timeout                  then ShmError::Timeout
    when ring.RingPushErr::Fault(f)                 then ShmError::Fault(f)
  end
end

# Verified session-epoch non-zero fallback helper
pub verified total def ensure_nonzero_epoch(mixed: UInt64, fallback: UInt64) -> res: UInt64
  ensures res >= 1_u64
  ensures (mixed != 0_u64 ==> res == mixed)

  if mixed != 0_u64
    mixed
  elsif fallback != 0_u64
    fallback
  else
    1_u64
  end
end

pub def generate_unique_session_epoch -> UInt64
  nanos = Clock.monotonic_ns.to_u64
  pid_hi = os.pid.to_u64.rotl(32_u64)
  cyc = cpu.cycles
  mixed = nanos ^ pid_hi ^ (cyc * 0x9E3779B97F4A7C15_u64)
  ensure_nonzero_epoch(mixed, nanos)
end

# ============================================================================
# 3. ShmOwnerLock — Exclusive Non-Blocking OS Guest SHM Owner Lock (`flock`)
# ============================================================================

pub struct ShmOwnerLock
  fd: Int32
end

impl Drop for ShmOwnerLock
  def drop!
    release!
  end
end

impl ShmOwnerLock
  pub def try_acquire(lock_path: StrView) -> Result[Option[ShmOwnerLock], ShmError]
    owned = lock_path.to_string
    flags = POSIX_O_RDWR | POSIX_O_CREAT | POSIX_O_CLOEXEC
    fd = trusted(reason: "owned.as_cstr guarantees NUL-terminated path for POSIX open(2)") do
      libc.shm_c_open(owned.as_cstr, flags, 0o600_u32)
    end
    if fd < 0_i32
      return Err(ShmError::Io(sys.strerror(sys.errno)))
    end
    rc = trusted(reason: "fd is a valid open descriptor for non-blocking exclusive flock(2)") do
      libc.shm_c_flock(fd, POSIX_LOCK_EX | POSIX_LOCK_NB)
    end
    if rc == 0_i32
      Ok(Some(ShmOwnerLock.new(fd: fd)))
    else
      e = sys.errno
      trusted(reason: "closing lock fd on failed flock") do
        _ = libc.shm_c_close(fd)
      end
      if e == POSIX_EAGAIN
        Ok(None)
      else
        Err(ShmError::Io(sys.strerror(e)))
      end
    end
  end

  pub def held? -> Bool = @fd >= 0_i32

  pub def release!
    if @fd >= 0_i32
      fd = @fd
      @fd = -1_i32
      trusted(reason: "closing owned flock fd releases OS lock exactly once") do
        _ = libc.shm_c_close(fd)
      end
    end
  end
end

# ============================================================================
# 4. ShmRegion — Reference-Counted Mapped Shared-Memory Region (`Shared[ShmBacking]`)
#    Uses Demantoid's built-in atomic ARC `Shared[T]`: safe to clone across threads,
#    munmaps + closes fd deterministically once when the final ShmRegion drops.
# ============================================================================

struct ShmBacking
  base_ptr: RawPtr
  base_addr: UInt64
  len: UInt64
  fd: Int32
end

impl Drop for ShmBacking
  def drop!
    if !Ffi.null?(@base_ptr) && @len > 0_u64
      p = @base_ptr
      l = @len
      @base_ptr = Ffi.null
      @base_addr = 0_u64
      @len = 0_u64
      trusted(reason: "final ShmBacking Drop unmaps MAP_SHARED region once") do
        _ = libc.shm_c_munmap(p, l)
      end
    end
    if @fd >= 0_i32
      f = @fd
      @fd = -1_i32
      trusted(reason: "final ShmBacking Drop closes backing fd once") do
        _ = libc.shm_c_close(f)
      end
    end
  end
end

pub struct ShmRegion
  backing: Shared[ShmBacking]
end

def is_map_failed?(p: RawPtr) -> Bool
  return true if Ffi.null?(p)
  addr = ffi.ptr_to_u64(p)
  addr == 0xFFFFFFFFFFFFFFFF_u64
end

def parse_u64_sysfs(text: StrView) -> Option[UInt64]
  n = text.size
  s = 0
  while s < n && (text[s] == 32_u8 || text[s] == 9_u8 || text[s] == 10_u8 || text[s] == 13_u8)
    s += 1
  end
  e = n
  while e > s && (text[e - 1] == 32_u8 || text[e - 1] == 9_u8 || text[e - 1] == 10_u8 || text[e - 1] == 13_u8)
    e -= 1
  end
  return None if s >= e

  # Check 0x / 0X prefix
  if e - s > 2 && text[s] == 48_u8 && (text[s + 1] == 120_u8 || text[s + 1] == 88_u8)
    acc: UInt64 = 0_u64
    i = s + 2
    while i < e
      ch = text[i]
      digit: UInt64 = if ch >= 48_u8 && ch <= 57_u8
        (ch - 48_u8).to_u64
      elsif ch >= 97_u8 && ch <= 102_u8
        (ch - 97_u8 + 10_u8).to_u64
      elsif ch >= 65_u8 && ch <= 70_u8
        (ch - 65_u8 + 10_u8).to_u64
      else
        return None
      end
      acc = (acc << 4_u64) | digit
      i += 1
    end
    return Some(acc)
  end

  acc_dec: UInt64 = 0_u64
  i = s
  while i < e
    ch = text[i]
    return None if ch < 48_u8 || ch > 57_u8
    acc_dec = acc_dec * 10_u64 + (ch - 48_u8).to_u64
    i += 1
  end
  Some(acc_dec)
end

impl ShmRegion
  def map_fd(fd: Int32, len: UInt64) -> Result[ShmRegion, ShmError]
    if len < c.PAGE_SIZE * 4_u64 || (len % c.PAGE_SIZE) != 0_u64
      trusted(reason: "close invalid-length fd") do
        _ = libc.shm_c_close(fd)
      end
      return Err(ShmError::InvalidConfig("SHM mapping length must be page-aligned and >= 16 KiB"))
    end

    ptr = trusted(reason: "fd is a valid open descriptor backed by at least len bytes for MAP_SHARED mmap") do
      libc.shm_c_mmap(Ffi.null, len, POSIX_PROT_RW, POSIX_MAP_SHARED, fd, 0)
    end
    if is_map_failed?(ptr)
      err_s = sys.strerror(sys.errno)
      trusted(reason: "close fd after mmap failure") do
        _ = libc.shm_c_close(fd)
      end
      return Err(ShmError::Io(err_s))
    end

    backing = Shared.new(ShmBacking.new(
      base_ptr: ptr,
      base_addr: ffi.ptr_to_u64(ptr),
      len: len,
      fd: fd
    ))
    Ok(ShmRegion.new(backing: take backing))
  end

  # Creates an anonymous Linux `memfd` shared memory region (ideal for tests, IPC & FD passing).
  pub def create_memfd(name: StrView, size: UInt64) -> Result[ShmRegion, ShmError]
    if (size % c.PAGE_SIZE) != 0_u64 || size < c.PAGE_SIZE * 4_u64
      return Err(ShmError::InvalidConfig("invalid memfd size"))
    end
    owned_fd = match sys.memfd_create(name, sys.MFD_CLOEXEC)
      when Ok(f)  then f
      when Err(e) then return Err(ShmError::Io(e.message))
    end
    raw_fd = owned_fd.into_raw!
    rc = trusted(reason: "ftruncate sizes newly created memfd to page-aligned size") do
      libc.shm_c_ftruncate(raw_fd, size.to_i64)
    end
    if rc != 0_i32
      err_s = sys.strerror(sys.errno)
      trusted(reason: "close memfd on ftruncate failure") do
        _ = libc.shm_c_close(raw_fd)
      end
      return Err(ShmError::Io(err_s))
    end
    ShmRegion.map_fd(raw_fd, size)
  end

  # Creates (or truncates) a host SHM file with restrictive 0600 permissions and maps it.
  pub def create_file(path: StrView, size: UInt64) -> Result[ShmRegion, ShmError]
    if (size % c.PAGE_SIZE) != 0_u64 || size < c.PAGE_SIZE * 4_u64
      return Err(ShmError::InvalidConfig("invalid SHM file size"))
    end
    owned = path.to_string
    flags = POSIX_O_RDWR | POSIX_O_CREAT | POSIX_O_TRUNC | POSIX_O_CLOEXEC
    raw_fd = trusted(reason: "owned.as_cstr guarantees NUL-terminated path for SHM file creation") do
      libc.shm_c_open(owned.as_cstr, flags, 0o600_u32)
    end
    if raw_fd < 0_i32
      return Err(ShmError::Io(sys.strerror(sys.errno)))
    end
    rc = trusted(reason: "ftruncate sizes newly created SHM file to page-aligned size") do
      libc.shm_c_ftruncate(raw_fd, size.to_i64)
    end
    if rc != 0_i32
      err_s = sys.strerror(sys.errno)
      trusted(reason: "close SHM file fd on ftruncate failure") do
        _ = libc.shm_c_close(raw_fd)
      end
      return Err(ShmError::Io(err_s))
    end
    ShmRegion.map_fd(raw_fd, size)
  end

  # Opens an existing SHM file, `/dev/helios-shm0`, `ivshmem-plain` BAR2, or `/dev/uio*`.
  pub def open_file(path: StrView) -> Result[ShmRegion, ShmError]
    owned = path.to_string
    flags = POSIX_O_RDWR | POSIX_O_CLOEXEC
    raw_fd = trusted(reason: "owned.as_cstr guarantees NUL-terminated path for opening SHM file") do
      libc.shm_c_open(owned.as_cstr, flags, 0_u32)
    end
    if raw_fd < 0_i32
      return Err(ShmError::Io(sys.strerror(sys.errno)))
    end

    seek_end = trusted(reason: "lseek(SEEK_END) queries backing file/device byte length") do
      end_pos = libc.shm_c_lseek(raw_fd, 0, POSIX_SEEK_END)
      if end_pos > 0
        _ = libc.shm_c_lseek(raw_fd, 0, POSIX_SEEK_SET)
      end
      end_pos
    end

    raw_len: UInt64 = if seek_end > 0
      seek_end.to_u64
    else
      # Fallback for char devices without SEEK_END support: check sysfs
      last_slash = -1
      idx = 0
      while idx < path.size
        if path[idx] == 47_u8
          last_slash = idx
        end
        idx += 1
      end
      dev_name = if last_slash >= 0 then path[(last_slash + 1)...path.size] else path end
      misc_sysfs = "/sys/class/misc/#{dev_name}/size"
      uio_sysfs = "/sys/class/uio/#{dev_name}/maps/map0/size"
      txt = match fs.read_string(misc_sysfs)
        when Ok(s)  then s
        when Err(_) then
          match fs.read_string(uio_sysfs)
            when Ok(s2) then s2
            when Err(e) then
              trusted(reason: "close fd after sysfs fallback failure") do
                _ = libc.shm_c_close(raw_fd)
              end
              return Err(ShmError::Io(e.message))
          end
      end
      match parse_u64_sysfs(txt)
        when Some(v) then v
        when None    then
          trusted(reason: "close fd after bad sysfs size") do
            _ = libc.shm_c_close(raw_fd)
          end
          return Err(ShmError::InvalidConfig("bad sysfs SHM device size"))
      end
    end

    aligned_len = c.align_down_4096_u64(raw_len)
    ShmRegion.map_fd(raw_fd, aligned_len)
  end

  # Maps an already-open Unix file descriptor (takes ownership of `raw_fd`).
  pub def from_raw_fd(raw_fd: Int32, len: UInt64) -> Result[ShmRegion, ShmError]
    if raw_fd < 0_i32
      return Err(ShmError::InvalidConfig("invalid negative file descriptor"))
    end
    ShmRegion.map_fd(raw_fd, len)
  end

  # O(1) atomic ARC clone of this region handle.
  pub def clone_region -> ShmRegion
    ShmRegion.new(backing: @backing.clone)
  end

  pub def base_ptr -> RawPtr = @backing.base_ptr
  pub def base_addr -> UInt64 = @backing.base_addr
  pub def len -> UInt64 = @backing.len
  pub def empty? -> Bool = @backing.len == 0_u64
  pub def raw_fd -> Int32 = @backing.fd
  pub def strong_count -> Int64 = @backing.strong_count
  pub def multi_process_capable? -> Bool = Target.is_unix?
  pub def cached_wb? -> Bool = Target.is_unix?

  pub def superblock -> layout.SuperblockView
    layout.SuperblockView.from_addr(@backing.base_addr)
  end

  pub def status_block -> layout.StatusBlockView
    layout.StatusBlockView.from_addr(@backing.base_addr + 0x1000_u64)
  end
end

pub def unlink_file(path: StrView) -> Bool
  owned = path.to_string
  rc = trusted(reason: "owned.as_cstr guarantees NUL-terminated path for POSIX unlink(2)") do
    libc.shm_c_unlink(owned.as_cstr)
  end
  rc == 0_i32
end

# ============================================================================
# 5. Per-Queue SPSC Channel Bundles
# ============================================================================

pub struct HostQueueChannel
  queue_id: UInt32
  cmd_rx: ring.RingConsumer
  comp_tx: ring.RingProducer
  bulk_rx: Option[arena.BulkArenaConsumer]
  bulk_tx: Option[arena.BulkArenaProducer]
end

pub struct GuestQueueChannel
  queue_id: UInt32
  cmd_tx: ring.RingProducer
  comp_rx: ring.RingConsumer
  bulk_tx: Option[arena.BulkArenaProducer]
  bulk_rx: Option[arena.BulkArenaConsumer]
end

# ============================================================================
# 6. ShmHostSession (Host Authority — Caches Geometry Privately, Never Re-Reads SHM)
# ============================================================================

pub struct ShmHostSession
  region: ShmRegion
  geometry: geom.ComputedShmGeometry
  host_features: UInt64
  session_epoch: UInt64
  doorbell_cfg: db.DoorbellConfig
  queues_taken: FixedArray[Bool, 64]
end

const BULK_MAX_SLICE_DIVISOR_DEFAULT: UInt32 = 2_u32

def write_queue_table_geometry(base: UInt64, g: geom.ComputedShmGeometry)
  q: UInt32 = 0_u32
  while q < g.queue_count
    qg = g.queues[q.to_size]
    ctrl = base + g.queue_table_offset + q.to_u64 * c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
    Mem.volatile_write_u32(ctrl + c.QPC_OFF_QUEUE_ID, qg.queue_id)
    Mem.volatile_write_u32(ctrl + c.QPC_OFF_QUEUE_ROLE, qg.queue_role)
    Mem.volatile_write_u64(ctrl + c.QPC_OFF_CMD_RING_OFFSET, qg.cmd_ring_offset)
    Mem.volatile_write_u64(ctrl + c.QPC_OFF_CMD_RING_CAPACITY, qg.cmd_ring_capacity)
    Mem.volatile_write_u64(ctrl + c.QPC_OFF_COMP_RING_OFFSET, qg.comp_ring_offset)
    Mem.volatile_write_u64(ctrl + c.QPC_OFF_COMP_RING_CAPACITY, qg.comp_ring_capacity)
    Mem.volatile_write_u32(ctrl + c.QPC_OFF_HOST_DOORBELL_VECTOR, qg.queue_id)
    Mem.volatile_write_u32(ctrl + c.QPC_OFF_GUEST_DOORBELL_VECTOR, qg.queue_id)
    q += 1_u32
  end
end

def write_bulk_arena_header(base: UInt64, g: geom.ComputedShmGeometry)
  hdr = base + g.bulk_arena_offset
  Mem.volatile_write_u32(hdr + c.BAH_OFF_MAGIC, c.HELIOS_BULK_ARENA_MAGIC_U32)
  Mem.volatile_write_u32(hdr + c.BAH_OFF_VERSION, c.HELIOS_PROTO_VERSION)
  Mem.volatile_write_u32(hdr + c.BAH_OFF_QUEUE_COUNT, g.queue_count)
  Mem.volatile_write_u32(hdr + c.BAH_OFF_MAX_SLICE_DIVISOR, BULK_MAX_SLICE_DIVISOR_DEFAULT)
  Mem.volatile_write_u64(hdr + c.BAH_OFF_TOTAL_ARENA_SIZE, g.bulk_arena_size)
  Mem.volatile_write_u64(hdr + c.BAH_OFF_DATA_OFFSET_REL, c.BULK_ARENA_HEADER_SIZE)
  bq_idx: UInt32 = 0_u32
  while bq_idx < g.queue_count
    qg = g.queues[bq_idx.to_size]
    slot = hdr + c.BAH_OFF_QUEUES + bq_idx.to_u64 * c.BQC_STRIDE
    Mem.volatile_write_u64(slot + c.BQC_OFF_G2H + c.BSAC_OFF_OFFSET, qg.g2h_arena_offset)
    Mem.volatile_write_u64(slot + c.BQC_OFF_G2H + c.BSAC_OFF_CAPACITY, qg.g2h_arena_capacity)
    Mem.volatile_write_u64(slot + c.BQC_OFF_H2G + c.BSAC_OFF_OFFSET, qg.h2g_arena_offset)
    Mem.volatile_write_u64(slot + c.BQC_OFF_H2G + c.BSAC_OFF_CAPACITY, qg.h2g_arena_capacity)
    bq_idx += 1_u32
  end
end

def write_superblock_geometry(
  base: UInt64,
  g: geom.ComputedShmGeometry,
  effective_host_features: UInt64,
  epoch: UInt64
)
  Mem.volatile_write_u32(base + c.SB_OFF_MAGIC, c.HELIOS_SHM_MAGIC_U32)
  Mem.volatile_write_u32(base + c.SB_OFF_VERSION, c.HELIOS_PROTO_VERSION)
  Mem.volatile_write_u64(base + c.SB_OFF_TOTAL_SHM_SIZE, g.total_shm_size)
  Mem.volatile_write_u64(base + c.SB_OFF_HOST_FEATURES, effective_host_features)
  Mem.volatile_write_u32(base + c.SB_OFF_QUEUE_COUNT, g.queue_count)
  Mem.volatile_write_u32(base + c.SB_OFF_QUEUE_CTRL_STRIDE, c.QUEUE_PAIR_CONTROL_STRIDE)
  Mem.volatile_write_u64(base + c.SB_OFF_STATUS_BLOCK_OFFSET, g.status_block_offset)
  Mem.volatile_write_u64(base + c.SB_OFF_STATUS_BLOCK_SIZE, g.status_block_size)
  Mem.volatile_write_u64(base + c.SB_OFF_QUEUE_TABLE_OFFSET, g.queue_table_offset)
  Mem.volatile_write_u64(base + c.SB_OFF_QUEUE_TABLE_SIZE, g.queue_table_size)
  Mem.volatile_write_u64(base + c.SB_OFF_RINGS_OFFSET, g.rings_offset)
  Mem.volatile_write_u64(base + c.SB_OFF_RINGS_SIZE, g.rings_size)
  Mem.volatile_write_u64(base + c.SB_OFF_BULK_ARENA_OFFSET, g.bulk_arena_offset)
  Mem.volatile_write_u64(base + c.SB_OFF_BULK_ARENA_SIZE, g.bulk_arena_size)
  Mem.volatile_write_u64(base + c.SB_OFF_COHERENT_HEAP_OFFSET, g.coherent_heap_offset)
  Mem.volatile_write_u64(base + c.SB_OFF_COHERENT_HEAP_SIZE, g.coherent_heap_size)
  Mem.volatile_write_u32(base + c.SB_OFF_COHERENT_HEAP_ALIGN, g.coherent_heap_align)
  Mem.volatile_write_u32(base + c.SB_OFF_MAX_INLINE_PACKET_BYTES, g.max_inline_packet_bytes)
  Mem.volatile_write_u64(base + c.SB_OFF_SESSION_EPOCH, epoch)
end

impl ShmHostSession
  pub def init(take region: ShmRegion, cfg_in: geom.ShmLayoutConfig) -> Result[ShmHostSession, ShmError]
    cfg = cfg_in with { total_shm_size: region.len }
    g = match geom.ComputedShmGeometry.compute(cfg)
      when Ok(ok_g) then ok_g
      when Err(e)   then return Err(from_geom_err(e))
    end

    base = region.base_addr
    meta_end = g.queue_table_offset + g.queue_table_size
    Mem.volatile_zero(base, meta_end)
    if g.bulk_arena_size > 0_u64
      Mem.volatile_zero(base + g.bulk_arena_offset, c.BULK_ARENA_HEADER_SIZE)
    end

    write_queue_table_geometry(base, g)
    if g.bulk_arena_size > 0_u64
      write_bulk_arena_header(base, g)
    end

    clear_coh = if g.coherent_heap_size == 0_u64 then c.FEAT_COHERENT_SHM else 0_u64 end
    clear_bulk = if g.bulk_arena_size == 0_u64 then c.FEAT_BULK_ARENA else 0_u64 end
    effective_host_features = cfg.host_features & ((clear_coh | clear_bulk) ^ 0xFFFFFFFFFFFFFFFF_u64)
    epoch = if cfg.session_epoch == 0_u64 then generate_unique_session_epoch else cfg.session_epoch end
    write_superblock_geometry(base, g, effective_host_features, epoch)

    sb = region.superblock
    sb.store_host_doorbell_mode_relaxed!(cfg.doorbell_mode)
    sb.store_host_spin_budget_ns_relaxed!(cfg.spin_budget_ns)
    sb.store_host_state_relaxed!(c.HOST_STATE_INIT)
    db.wc_store_fence
    # Publish READY with Release so all geometry fields happen-before guest Acquire load.
    sb.store_host_state_release!(c.HOST_STATE_READY)
    db.wc_store_fence

    default_db = db.DoorbellConfig.default
    db_cfg = default_db with {
      mode: db.DoorbellMode.from_raw(cfg.doorbell_mode),
      spin_budget_ns: cfg.spin_budget_ns
    }

    Ok(ShmHostSession.new(
      region: take region,
      geometry: g,
      host_features: effective_host_features,
      session_epoch: epoch,
      doorbell_cfg: db_cfg,
      queues_taken: FixedArray.filled(false)
    ))
  end

  pub def session_epoch -> UInt64 = @session_epoch
  pub def geometry -> geom.ComputedShmGeometry = @geometry
  pub def status_block -> layout.StatusBlockView = @region.status_block
  pub def superblock -> layout.SuperblockView = @region.superblock
  pub def clone_region -> ShmRegion = @region.clone_region

  pub def mark_shutdown!
    sb = @region.superblock
    if sb.session_epoch == @session_epoch
      sb.store_host_state_release!(c.HOST_STATE_SHUTDOWN)
      db.wc_store_fence
    end
  end

  pub def coherent_heap_raw -> Option[(UInt64, UInt64, UInt64)]
    return None if @geometry.coherent_heap_size == 0_u64
    Some((@region.base_addr + @geometry.coherent_heap_offset, @geometry.coherent_heap_offset, @geometry.coherent_heap_size))
  end

  pub def poll_guest_handshake -> Option[UInt64]
    sb = @region.superblock
    gstate = sb.load_guest_state
    if gstate != c.GUEST_STATE_NEGOTIATING && gstate != c.GUEST_STATE_ACTIVE
      return None
    end
    guest_feats = sb.load_guest_features
    active = @host_features & guest_feats
    sb.store_active_features_relaxed!(active)
    sb.store_host_state_release!(c.HOST_STATE_ACTIVE)
    db.wc_store_fence
    Some(active)
  end

  pub def wait_guest_handshake(timeout_ns: UInt64) -> Result[UInt64, ShmError]
    start_ns = Clock.monotonic_ns
    delta = if timeout_ns > 9223372036854775807_u64 then 9223372036854775807 else timeout_ns.to_i64 end
    deadline = if start_ns <= Int64::MAX - delta then start_ns + delta else Int64::MAX end
    while true
      match poll_guest_handshake
        when Some(active) then return Ok(active)
        when None then
      end
      if Clock.monotonic_ns >= deadline
        return Err(ShmError::Timeout)
      end
      db.sleep_high_res_ns(100000_u64) # 100 us
    end
    Err(ShmError::Timeout)
  end

  pub def take_queue_channel!(
    queue_id: UInt32,
    kicker: db.DoorbellKicker = db.DoorbellKicker.disabled
  ) -> Result[HostQueueChannel, ShmError]
    if queue_id >= @geometry.queue_count
      return Err(ShmError::InvalidConfig("queue_id out of range"))
    end
    idx = queue_id.to_size
    if @queues_taken[idx]
      return Err(ShmError::QueueAlreadyClaimed(queue_id))
    end

    qg = @geometry.queues[idx]
    base = @region.base_addr
    ctrl = base + @geometry.queue_table_offset + queue_id.to_u64 * c.QUEUE_PAIR_CONTROL_STRIDE.to_u64

    cmd_rx = match ring.RingConsumer.create(
      ctrl,
      base + qg.cmd_ring_offset,
      qg.cmd_ring_capacity,
      @geometry.max_inline_packet_bytes,
      queue_id,
      ring.RingDirection::Cmd,
      @doorbell_cfg,
      kicker
    )
      when Ok(r)  then r
      when Err(f) then return Err(ShmError::Fault(f))
    end

    comp_max = geom.max_inline_packet_for_cap(qg.comp_ring_capacity).to_u32
    comp_tx = match ring.RingProducer.create(
      ctrl,
      base + qg.comp_ring_offset,
      qg.comp_ring_capacity,
      comp_max,
      queue_id,
      ring.RingDirection::Comp,
      @doorbell_cfg,
      kicker
    )
      when Ok(p)  then p
      when Err(f) then return Err(ShmError::Fault(f))
    end

    bulk_rx: Option[arena.BulkArenaConsumer] = None
    bulk_tx: Option[arena.BulkArenaProducer] = None
    if @geometry.bulk_arena_size > 0_u64
      q_ctrl = base + @geometry.bulk_arena_offset + c.BAH_OFF_QUEUES + queue_id.to_u64 * c.BQC_STRIDE
      brx = match arena.BulkArenaConsumer.create(
        q_ctrl + c.BQC_OFF_G2H,
        base + qg.g2h_arena_offset,
        qg.g2h_arena_capacity
      )
        when Ok(c_rx) then c_rx
        when Err(f)   then return Err(ShmError::Fault(f))
      end
      btx = match arena.BulkArenaProducer.create(
        q_ctrl + c.BQC_OFF_H2G,
        base + qg.h2g_arena_offset,
        qg.h2g_arena_capacity
      )
        when Ok(c_tx) then c_tx
        when Err(f)   then return Err(ShmError::Fault(f))
      end
      bulk_rx = Some(brx)
      bulk_tx = Some(btx)
    end

    @queues_taken[idx] = true
    Ok(HostQueueChannel.new(
      queue_id: queue_id,
      cmd_rx: cmd_rx,
      comp_tx: comp_tx,
      bulk_rx: bulk_rx,
      bulk_tx: bulk_tx
    ))
  end
end

# ============================================================================
# 7. ShmGuestSession (Validates Superblock Geometry & Completes Handshake)
# ============================================================================

pub struct ShmGuestSession
  region: ShmRegion
  geometry: geom.ComputedShmGeometry
  active_features: UInt64
  attached_session_epoch: UInt64
  doorbell_cfg: db.DoorbellConfig
  queues_taken: FixedArray[Bool, 64]
end

def validate_superblock_header(sb: layout.SuperblockView, mapped_len: UInt64, base: UInt64) -> Result[Unit, ShmError]
  if sb.magic_u32 != c.HELIOS_SHM_MAGIC_U32
    return Err(ShmError::InvalidSuperblock("bad SHM magic (expected HLOS)"))
  end
  if (sb.version >> 16_u32).to_u16 != c.HELIOS_PROTO_MAJOR
    return Err(ShmError::InvalidSuperblock("unsupported protocol major version"))
  end
  total_shm_size = sb.total_shm_size
  if total_shm_size == 0_u64 || total_shm_size > mapped_len
    return Err(ShmError::InvalidSuperblock("superblock total_shm_size exceeds mapped len"))
  end
  queue_count = sb.queue_count
  if queue_count == 0_u32 || queue_count > c.MAX_QUEUES || sb.queue_ctrl_stride != c.QUEUE_PAIR_CONTROL_STRIDE
    return Err(ShmError::InvalidSuperblock("invalid queue_count or stride"))
  end
  max_inline = sb.max_inline_packet_bytes
  if max_inline < 32_u32 || max_inline > c.MAX_INLINE_PACKET_CAP
    return Err(ShmError::InvalidSuperblock("invalid max_inline_packet_bytes"))
  end
  required_qt_size = queue_count.to_u64 * c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  qt_off = sb.queue_table_offset
  qt_sz = sb.queue_table_size
  if qt_off != 0x2000_u64 || qt_sz < required_qt_size || qt_sz > mapped_len - qt_off
    return Err(ShmError::InvalidSuperblock("queue table out of bounds"))
  end
  ba_off = sb.bulk_arena_offset
  ba_sz = sb.bulk_arena_size
  if ba_sz > 0_u64
    if (ba_off % c.PAGE_SIZE) != 0_u64 || ba_sz < c.BULK_ARENA_HEADER_SIZE || ba_off > mapped_len || ba_sz > mapped_len - ba_off
      return Err(ShmError::InvalidSuperblock("bulk arena out of bounds"))
    end
    if Mem.volatile_read_u32(base + ba_off + c.BAH_OFF_MAGIC) != c.HELIOS_BULK_ARENA_MAGIC_U32
      return Err(ShmError::InvalidSuperblock("bad BulkArenaHeader magic (expected HLBA)"))
    end
  end
  coh_off = sb.coherent_heap_offset
  coh_sz = sb.coherent_heap_size
  if coh_sz > 0_u64 && (coh_off > mapped_len || coh_sz > mapped_len - coh_off)
    return Err(ShmError::InvalidSuperblock("coherent_heap out of bounds"))
  end
  Ok(Unit)
end

def parse_queue_ring_and_bulk_entry(
  base: UInt64,
  mapped_len: UInt64,
  qt_off: UInt64,
  ba_off: UInt64,
  bulk_enabled: Bool,
  max_inline: UInt32,
  q: UInt32
) -> Result[geom.QueueRingGeometry, ShmError]
  ctrl = base + qt_off + q.to_u64 * c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  q_role = Mem.volatile_read_u32(ctrl + c.QPC_OFF_QUEUE_ROLE)
  cmd_off = Mem.volatile_read_u64(ctrl + c.QPC_OFF_CMD_RING_OFFSET)
  cmd_cap = Mem.volatile_read_u64(ctrl + c.QPC_OFF_CMD_RING_CAPACITY)
  comp_off = Mem.volatile_read_u64(ctrl + c.QPC_OFF_COMP_RING_OFFSET)
  comp_cap = Mem.volatile_read_u64(ctrl + c.QPC_OFF_COMP_RING_CAPACITY)

  if !c.valid_ring_capacity?(cmd_cap) || !c.valid_ring_capacity?(comp_cap)
    return Err(ShmError::InvalidSuperblock("invalid ring capacity"))
  end
  if max_inline.to_u64 > cmd_cap / 4_u64
    return Err(ShmError::InvalidSuperblock("max_inline_packet_bytes exceeds cmd_ring_capacity / 4"))
  end
  if cmd_off > mapped_len || cmd_cap > mapped_len - cmd_off || comp_off > mapped_len || comp_cap > mapped_len - comp_off
    return Err(ShmError::InvalidSuperblock("ring buffer out of bounds"))
  end

  mut g2h_off: UInt64 = 0_u64
  mut g2h_cap: UInt64 = 0_u64
  mut h2g_off: UInt64 = 0_u64
  mut h2g_cap: UInt64 = 0_u64
  if bulk_enabled
    bq = base + ba_off + c.BAH_OFF_QUEUES + q.to_u64 * c.BQC_STRIDE
    go = Mem.volatile_read_u64(bq + c.BQC_OFF_G2H + c.BSAC_OFF_OFFSET)
    gc = Mem.volatile_read_u64(bq + c.BQC_OFF_G2H + c.BSAC_OFF_CAPACITY)
    ho = Mem.volatile_read_u64(bq + c.BQC_OFF_H2G + c.BSAC_OFF_OFFSET)
    hc = Mem.volatile_read_u64(bq + c.BQC_OFF_H2G + c.BSAC_OFF_CAPACITY)
    if gc < c.BULK_MIN_SUB_ARENA_SIZE || gc > c.SHM_MAX_SIZE || (gc % c.PAGE_SIZE) != 0_u64 ||
       hc < c.BULK_MIN_SUB_ARENA_SIZE || hc > c.SHM_MAX_SIZE || (hc % c.PAGE_SIZE) != 0_u64 ||
       go > mapped_len || gc > mapped_len - go || ho > mapped_len || hc > mapped_len - ho
      return Err(ShmError::InvalidSuperblock("bulk sub-arena out of bounds or invalid capacity"))
    end
    g2h_off = go
    g2h_cap = gc
    h2g_off = ho
    h2g_cap = hc
  end

  Ok(geom.QueueRingGeometry.new(
    queue_id: q,
    queue_role: q_role,
    cmd_ring_offset: cmd_off,
    cmd_ring_capacity: cmd_cap,
    comp_ring_offset: comp_off,
    comp_ring_capacity: comp_cap,
    g2h_arena_offset: g2h_off,
    g2h_arena_capacity: g2h_cap,
    h2g_arena_offset: h2g_off,
    h2g_arena_capacity: h2g_cap
  ))
end

def parse_and_validate_geometry(region: ShmRegion) -> Result[geom.ComputedShmGeometry, ShmError]
  len = region.len
  base = region.base_addr
  sb = region.superblock
  try validate_superblock_header(sb, len, base)

  queue_count = sb.queue_count
  queue_table_offset = sb.queue_table_offset
  bulk_arena_offset = sb.bulk_arena_offset
  bulk_arena_size = sb.bulk_arena_size
  max_inline_packet_bytes = sb.max_inline_packet_bytes
  bulk_enabled = bulk_arena_size > 0_u64

  queues: FixedArray[geom.QueueRingGeometry, 64] = FixedArray.filled(geom.QueueRingGeometry.zero)
  mut q: UInt32 = 0_u32
  while q < queue_count
    queues[q.to_size] = try parse_queue_ring_and_bulk_entry(
      base, len, queue_table_offset, bulk_arena_offset, bulk_enabled, max_inline_packet_bytes, q
    )
    q += 1_u32
  end

  Ok(geom.ComputedShmGeometry.new(
    total_shm_size: sb.total_shm_size,
    queue_count: queue_count,
    status_block_offset: sb.status_block_offset,
    status_block_size: sb.status_block_size,
    queue_table_offset: queue_table_offset,
    queue_table_size: sb.queue_table_size,
    rings_offset: sb.rings_offset,
    rings_size: sb.rings_size,
    bulk_arena_offset: bulk_arena_offset,
    bulk_arena_size: bulk_arena_size,
    coherent_heap_offset: sb.coherent_heap_offset,
    coherent_heap_size: sb.coherent_heap_size,
    coherent_heap_align: sb.coherent_heap_align,
    max_inline_packet_bytes: max_inline_packet_bytes,
    queues: queues
  ))
end

impl ShmGuestSession
  pub def attach(
    take region: ShmRegion,
    requested_features: UInt64,
    requested_queues: UInt32,
    timeout_ns: UInt64
  ) -> Result[ShmGuestSession, ShmError]
    start_ns = Clock.monotonic_ns
    delta = if timeout_ns > 9223372036854775807_u64 then 9223372036854775807 else timeout_ns.to_i64 end
    deadline = if start_ns <= Int64::MAX - delta then start_ns + delta else Int64::MAX end
    sb = region.superblock

    initial_host_state: UInt32 = c.HOST_STATE_INIT
    while true
      st = sb.load_host_state
      if st == c.HOST_STATE_READY || st == c.HOST_STATE_ACTIVE
        initial_host_state = st
        break
      end
      if st == c.HOST_STATE_FAULTED || st == c.HOST_STATE_SHUTDOWN
        return Err(ShmError::InvalidState(st))
      end
      if Clock.monotonic_ns >= deadline
        return Err(ShmError::Timeout)
      end
      db.sleep_high_res_ns(100000_u64)
    end

    g = try parse_and_validate_geometry(region)
    attached_epoch = sb.session_epoch
    sb.store_guest_pid_hash_relaxed!(os.pid.to_u64)

    if initial_host_state == c.HOST_STATE_READY
      req_q = if requested_queues < 1_u32
        1_u32
      elsif requested_queues > g.queue_count
        g.queue_count
      else
        requested_queues
      end
      sb.store_guest_requested_queues_relaxed!(req_q)
      sb.store_guest_features_relaxed!(requested_features)
      os_kind = if Target.is_windows?
        c.GUEST_OS_WINDOWS
      elsif Target.is_unix?
        c.GUEST_OS_LINUX
      else
        c.GUEST_OS_UNKNOWN
      end
      sb.store_guest_os_kind_relaxed!(os_kind)
      db.wc_store_fence
      sb.store_guest_state_release!(c.GUEST_STATE_NEGOTIATING)
      db.wc_store_fence

      while true
        st = sb.load_host_state
        if st == c.HOST_STATE_ACTIVE
          break
        end
        if st == c.HOST_STATE_FAULTED || st == c.HOST_STATE_SHUTDOWN
          return Err(ShmError::InvalidState(st))
        end
        if Clock.monotonic_ns >= deadline
          return Err(ShmError::Timeout)
        end
        db.sleep_high_res_ns(100000_u64)
      end
    end

    active_feats = sb.load_active_features
    db.wc_store_fence
    sb.store_guest_state_release!(c.GUEST_STATE_ACTIVE)
    db.wc_store_fence

    db_cfg = db.DoorbellConfig.for_guest_session(
      db.DoorbellMode.from_raw(sb.load_host_doorbell_mode),
      sb.load_host_spin_budget_ns
    )

    Ok(ShmGuestSession.new(
      region: take region,
      geometry: g,
      active_features: active_feats,
      attached_session_epoch: attached_epoch,
      doorbell_cfg: db_cfg,
      queues_taken: FixedArray.filled(false)
    ))
  end

  pub def attach_existing(take region: ShmRegion) -> Result[ShmGuestSession, ShmError]
    sb = region.superblock
    st = sb.load_host_state
    if st != c.HOST_STATE_ACTIVE
      return Err(ShmError::InvalidState(st))
    end
    g = try parse_and_validate_geometry(region)
    attached_epoch = sb.session_epoch
    active_feats = sb.load_active_features
    db_cfg = db.DoorbellConfig.for_guest_session(
      db.DoorbellMode.from_raw(sb.load_host_doorbell_mode),
      sb.load_host_spin_budget_ns
    )
    Ok(ShmGuestSession.new(
      region: take region,
      geometry: g,
      active_features: active_feats,
      attached_session_epoch: attached_epoch,
      doorbell_cfg: db_cfg,
      queues_taken: FixedArray.filled(false)
    ))
  end

  pub def geometry -> geom.ComputedShmGeometry = @geometry
  pub def active_features -> UInt64 = @active_features
  pub def attached_session_epoch -> UInt64 = @attached_session_epoch
  pub def status_block -> layout.StatusBlockView = @region.status_block
  pub def superblock -> layout.SuperblockView = @region.superblock
  pub def multi_process_capable? -> Bool = @region.multi_process_capable?
  pub def cached_wb? -> Bool = @region.cached_wb?

  pub def host_session_stale? -> Bool
    sb = @region.superblock
    st = sb.load_host_state
    return true if st != c.HOST_STATE_ACTIVE && st != c.HOST_STATE_READY
    sb.session_epoch != @attached_session_epoch
  end

  pub def coherent_heap_raw -> Option[(UInt64, UInt64, UInt64)]
    return None if @geometry.coherent_heap_size == 0_u64
    Some((@region.base_addr + @geometry.coherent_heap_offset, @geometry.coherent_heap_offset, @geometry.coherent_heap_size))
  end

  pub def take_queue_channel!(
    queue_id: UInt32,
    kicker: db.DoorbellKicker = db.DoorbellKicker.disabled
  ) -> Result[GuestQueueChannel, ShmError]
    if queue_id >= @geometry.queue_count
      return Err(ShmError::InvalidConfig("queue_id out of range"))
    end
    idx = queue_id.to_size
    if @queues_taken[idx]
      return Err(ShmError::QueueAlreadyClaimed(queue_id))
    end

    qg = @geometry.queues[idx]
    base = @region.base_addr
    ctrl = base + @geometry.queue_table_offset + queue_id.to_u64 * c.QUEUE_PAIR_CONTROL_STRIDE.to_u64

    cmd_tx = match ring.RingProducer.create(
      ctrl,
      base + qg.cmd_ring_offset,
      qg.cmd_ring_capacity,
      @geometry.max_inline_packet_bytes,
      queue_id,
      ring.RingDirection::Cmd,
      @doorbell_cfg,
      kicker
    )
      when Ok(p)  then p
      when Err(f) then return Err(ShmError::Fault(f))
    end

    comp_max = geom.max_inline_packet_for_cap(qg.comp_ring_capacity).to_u32
    comp_rx = match ring.RingConsumer.create(
      ctrl,
      base + qg.comp_ring_offset,
      qg.comp_ring_capacity,
      comp_max,
      queue_id,
      ring.RingDirection::Comp,
      @doorbell_cfg,
      kicker
    )
      when Ok(r)  then r
      when Err(f) then return Err(ShmError::Fault(f))
    end

    bulk_tx: Option[arena.BulkArenaProducer] = None
    bulk_rx: Option[arena.BulkArenaConsumer] = None
    if @geometry.bulk_arena_size > 0_u64
      q_ctrl = base + @geometry.bulk_arena_offset + c.BAH_OFF_QUEUES + queue_id.to_u64 * c.BQC_STRIDE
      btx = match arena.BulkArenaProducer.create(
        q_ctrl + c.BQC_OFF_G2H,
        base + qg.g2h_arena_offset,
        qg.g2h_arena_capacity
      )
        when Ok(p)  then p
        when Err(f) then return Err(ShmError::Fault(f))
      end
      brx = match arena.BulkArenaConsumer.create(
        q_ctrl + c.BQC_OFF_H2G,
        base + qg.h2g_arena_offset,
        qg.h2g_arena_capacity
      )
        when Ok(r)  then r
        when Err(f) then return Err(ShmError::Fault(f))
      end
      bulk_tx = Some(btx)
      bulk_rx = Some(brx)
    end

    @queues_taken[idx] = true
    Ok(GuestQueueChannel.new(
      queue_id: queue_id,
      cmd_tx: cmd_tx,
      comp_rx: comp_rx,
      bulk_tx: bulk_tx,
      bulk_rx: bulk_rx
    ))
  end
end

# ============================================================================
# 8. Ergonomic `Bytes` / `Array[UInt8]` Wrappers for Ring & Bulk Arena
# ============================================================================

pub def ring_try_push_bytes!(
  mut prod: ring.RingProducer,
  opcode: UInt16,
  flags: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload: Bytes
) -> Result[Bool, ShmError]
  src_addr = if payload.size == 0_u64 then 0_u64 else ffi.ptr_to_u64(payload.as_ptr) end
  match prod.try_push_raw!(opcode, flags, seq_id, context_id, src_addr, payload.size)
    when Ok(v)  then Ok(v)
    when Err(e) then Err(from_push_err(e))
  end
end

pub def ring_push_blocking_bytes!(
  mut prod: ring.RingProducer,
  opcode: UInt16,
  flags: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload: Bytes,
  has_timeout: Bool,
  timeout_ns: UInt64
) -> Result[Unit, ShmError]
  src_addr = if payload.size == 0_u64 then 0_u64 else ffi.ptr_to_u64(payload.as_ptr) end
  match prod.push_blocking_raw!(opcode, flags, seq_id, context_id, src_addr, payload.size, has_timeout, timeout_ns)
    when Ok(_)  then Ok(Unit)
    when Err(e) then Err(from_push_err(e))
  end
end

pub def ring_try_pop_array!(
  mut cons: ring.RingConsumer,
  mut out_buf: Array[UInt8]
) -> Result[Option[layout.HeliosPacketHeader], ring.ShmFault]
  need_cap = cons.max_inline_packet_bytes.to_u64
  if out_buf.size < need_cap
    out_buf.resize!(need_cap)
  end
  dst_addr = ffi.ptr_to_u64(out_buf.as_mut_ptr)
  res = try cons.try_pop_into!(dst_addr, out_buf.size)
  match res
    when Some(hdr) then
      out_buf.resize!(c.HELIOS_PACKET_HEADER_SIZE + hdr.payload_len.to_u64)
      Ok(Some(hdr))
    when None then
      out_buf.resize!(0_u64)
      Ok(None)
  end
end

pub def ring_pop_blocking_array!(
  mut cons: ring.RingConsumer,
  mut out_buf: Array[UInt8],
  has_timeout: Bool,
  timeout_ns: UInt64
) -> Result[Option[layout.HeliosPacketHeader], ring.ShmFault]
  need_cap = cons.max_inline_packet_bytes.to_u64
  if out_buf.size < need_cap
    out_buf.resize!(need_cap)
  end
  dst_addr = ffi.ptr_to_u64(out_buf.as_mut_ptr)
  res = try cons.pop_blocking_into!(dst_addr, out_buf.size, has_timeout, timeout_ns)
  match res
    when Some(hdr) then
      out_buf.resize!(c.HELIOS_PACKET_HEADER_SIZE + hdr.payload_len.to_u64)
      Ok(Some(hdr))
    when None then
      out_buf.resize!(0_u64)
      Ok(None)
  end
end

pub def arena_try_write_bytes!(
  mut prod: arena.BulkArenaProducer,
  data: Bytes
) -> Result[Option[layout.BulkArenaRef], ShmError]
  src_addr = if data.size == 0_u64 then 0_u64 else ffi.ptr_to_u64(data.as_ptr) end
  match prod.try_write_raw!(src_addr, data.size)
    when Ok(opt) then Ok(opt)
    when Err(e)  then Err(from_push_err(e))
  end
end

pub def arena_write_blocking_bytes!(
  mut prod: arena.BulkArenaProducer,
  data: Bytes,
  has_timeout: Bool,
  timeout_ns: UInt64
) -> Result[layout.BulkArenaRef, ShmError]
  src_addr = if data.size == 0_u64 then 0_u64 else ffi.ptr_to_u64(data.as_ptr) end
  match prod.write_blocking_raw!(src_addr, data.size, has_timeout, timeout_ns)
    when Ok(r)  then Ok(r)
    when Err(e) then Err(from_push_err(e))
  end
end

pub def arena_read_copy_out_array!(
  mut cons: arena.BulkArenaConsumer,
  arena_ref: layout.BulkArenaRef,
  mut out_buf: Array[UInt8]
) -> Result[Unit, ring.ShmFault]
  len_u64 = arena_ref.len.to_u64
  if len_u64 == 0_u64 || len_u64 > cons.max_slice_len.to_u64
    return Err(ring.ShmFault::InvalidArenaRef)
  end
  out_buf.resize!(len_u64)
  dst_addr = ffi.ptr_to_u64(out_buf.as_mut_ptr)
  _ = try cons.read_copy_out_raw!(arena_ref, dst_addr, len_u64)
  Ok(Unit)
end

pub def arena_peek_slice(
  cons: arena.BulkArenaConsumer,
  arena_ref: layout.BulkArenaRef
) -> Result[arena.BulkArenaSlice, ring.ShmFault]
  cons.peek_slice_ptr(arena_ref)
end

pub def arena_commit_tail!(
  mut cons: arena.BulkArenaConsumer,
  slice: arena.BulkArenaSlice
) -> Result[Unit, ring.ShmFault]
  cons.commit_tail!(slice)
end

pub def arena_write_header_and_raw_blocking!(
  mut prod: arena.BulkArenaProducer,
  header: Bytes,
  payload_ptr: RawPtr,
  payload_len: UInt64,
  has_timeout: Bool,
  timeout_ns: UInt64
) -> Result[layout.BulkArenaRef, ShmError]
  h_addr = if header.size == 0_u64 then 0_u64 else ffi.ptr_to_u64(header.as_ptr) end
  p_addr = if payload_len == 0_u64 then 0_u64 else ffi.ptr_to_u64(payload_ptr) end
  match prod.write_header_and_raw_ptr!(h_addr, header.size, p_addr, payload_len, has_timeout, timeout_ns)
    when Ok(r)  then Ok(r)
    when Err(e) then Err(from_push_err(e))
  end
end
