# Helios Host — WSI Sync Slot Pool, Adaptive Readback Delta & HPRS `SOCK_SEQPACKET` Client
# Owns:    WsiSyncSlotPool (slots 384..480), HostSwapchainEntry dirty-row/RLE4 delta, Unix SEQPACKET+SCM_RIGHTS PresentIpcClient
# Flow:    session_wsi -> present_ipc -> infinigpu-host HPRS Unix socket (zero-copy DirectPresent or ReadbackShm)
# Failure: disconnects cleanly on EPIPE/timeout and returns Err so session_wsi falls back to PCIe readback
# Debug:   HELIOS_DEBUG=wsi traces HPRS registration, PresentSlot ACKs, and dirty-row/RLE4 compression

module HeliosHostPresentIpc

import helios_shm.constants as shm_c
import helios_shm.layout as shm_layout
import helios_proto.present as present
import std.os.ffi as ffi
import std.os.sys as sys
import std.core.endian as endian

# ============================================================================
# 1. Constants & Vulkan Format / DRM FourCC Mapping
# ============================================================================

pub const WSI_SYNC_SLOT_START: UInt16 = 384_u16
pub const WSI_SYNC_SLOT_END: UInt16 = 480_u16
pub const WSI_SYNC_SLOT_PAIRS: UInt64 = 48_u64

pub const VK_FORMAT_R5G6B5_UNORM_PACK16: Int32 = 4_i32
pub const VK_FORMAT_R8G8B8A8_UNORM: Int32 = 37_i32
pub const VK_FORMAT_R8G8B8A8_SRGB: Int32 = 43_i32
pub const VK_FORMAT_B8G8R8A8_UNORM: Int32 = 44_i32
pub const VK_FORMAT_B8G8R8A8_SRGB: Int32 = 50_i32
pub const VK_FORMAT_A2B10G10R10_UNORM_PACK32: Int32 = 64_i32
pub const VK_FORMAT_R16G16B16A16_UNORM: Int32 = 91_i32
pub const VK_FORMAT_R16G16B16A16_SFLOAT: Int32 = 97_i32

# Little-endian DRM FourCC codes
pub const DRM_FOURCC_XR24: UInt32 = 0x3432_5258_u32  # "XR24"
pub const DRM_FOURCC_XB24: UInt32 = 0x3432_4258_u32  # "XB24"
pub const DRM_FOURCC_AB30: UInt32 = 0x3033_4241_u32  # "AB30"
pub const DRM_FOURCC_AB4H: UInt32 = 0x4834_4241_u32  # "AB4H"

pub const FULL_DIRTY_BYPASS_FRAMES: UInt32 = 60_u32
pub const RLE4_SKIP_FRAMES: UInt32 = 15_u32
pub const RLE4_MIN_DIRTY_BYTES: UInt64 = 65536_u64

# ============================================================================
# 2. Formally Verified WSI Slot, Format, Mode & Dirty-Row Kernels
# ============================================================================

pub verified total def wsi_sync_pair_valid?(acquire_slot: UInt16, present_slot: UInt16) -> res: Bool
  ensures res == (acquire_slot >= 384_u16 && acquire_slot <= 478_u16 && (acquire_slot % 2_u16) == 0_u16 && present_slot == acquire_slot + 1_u16)

  acquire_slot >= 384_u16 && acquire_slot <= 478_u16 && (acquire_slot % 2_u16) == 0_u16 && present_slot == acquire_slot + 1_u16
end

pub verified total def vk_format_bpp(vk_format: Int32) -> res: UInt32
  ensures res == 2_u32 || res == 4_u32 || res == 8_u32
  ensures (vk_format == 4_i32 ==> res == 2_u32)
  ensures ((vk_format == 91_i32 || vk_format == 97_i32) ==> res == 8_u32)

  if vk_format == VK_FORMAT_R16G16B16A16_SFLOAT || vk_format == VK_FORMAT_R16G16B16A16_UNORM
    8_u32
  elsif vk_format == VK_FORMAT_R5G6B5_UNORM_PACK16
    2_u32
  else
    4_u32
  end
end

pub verified total def vk_format_to_drm_fourcc(vk_format: Int32) -> res: UInt32
  ensures (vk_format == 37_i32 || vk_format == 43_i32 ==> res == 0x3432_4258_u32)
  ensures (vk_format == 64_i32 ==> res == 0x3033_4241_u32)
  ensures (vk_format == 97_i32 ==> res == 0x4834_4241_u32)

  if vk_format == VK_FORMAT_R8G8B8A8_UNORM || vk_format == VK_FORMAT_R8G8B8A8_SRGB
    DRM_FOURCC_XB24
  elsif vk_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32
    DRM_FOURCC_AB30
  elsif vk_format == VK_FORMAT_R16G16B16A16_SFLOAT
    DRM_FOURCC_AB4H
  else
    DRM_FOURCC_XR24
  end
end

pub verified total def readback_row_bytes(width: UInt32, bpp: UInt32) -> res: UInt64
  requires width >= 1_u32 && width <= 16384_u32
  requires bpp == 2_u32 || bpp == 4_u32 || bpp == 8_u32
  ensures  res >= 2_u64 && res <= 131072_u64
  ensures  (bpp == 4_u32 ==> res == width.to_u64 * 4_u64)

  width.to_u64 * bpp.to_u64
end

pub verified total def dirty_exceeds_80_percent?(dirty_rows: UInt64, height: UInt64) -> res: Bool
  requires height >= 1_u64 && height <= 16384_u64
  requires dirty_rows <= height
  ensures  res == (dirty_rows * 5_u64 > height * 4_u64)

  dirty_rows * 5_u64 > height * 4_u64
end

pub verified total def effective_present_mode_code(
  requested_mode: UInt32,
  ipc_connected: Bool,
  has_shm_heap: Bool
) -> res: UInt32
  ensures res <= 2_u32
  ensures (requested_mode == 0_u32 && ipc_connected ==> res == 0_u32)
  ensures (requested_mode == 0_u32 && !ipc_connected && has_shm_heap ==> res == 1_u32)
  ensures (requested_mode == 0_u32 && !ipc_connected && !has_shm_heap ==> res == 2_u32)
  ensures (requested_mode == 1_u32 && !has_shm_heap ==> res == 2_u32)

  if requested_mode == 0_u32
    if ipc_connected
      0_u32
    elsif has_shm_heap
      1_u32
    else
      2_u32
    end
  elsif requested_mode == 1_u32
    if has_shm_heap then 1_u32 else 2_u32 end
  else
    2_u32
  end
end

# ============================================================================
# 3. `WsiSyncSlotPool` — Session-Wide Disjoint Sync Slot Pair & Surface ID Pool
# ============================================================================

pub struct WsiSyncPair
  acquire_slot: UInt16
  present_slot: UInt16
end

pub struct WsiSyncSlotPool
  free_pairs: Array[WsiSyncPair]
  next_surface_id: UInt64
end

impl WsiSyncSlotPool
  pub def create -> WsiSyncSlotPool
    mut pairs = Array[WsiSyncPair].with_capacity(WSI_SYNC_SLOT_PAIRS)
    mut slot: UInt16 = WSI_SYNC_SLOT_START
    while (slot.to_u64 + 1_u64) < shm_c.SYNC_SLOT_COUNT
      pairs.push!(WsiSyncPair.new(acquire_slot: slot, present_slot: slot + 1_u16))
      slot = slot + 2_u16
    end
    WsiSyncSlotPool.new(free_pairs: take pairs, next_surface_id: 1_u64)
  end

  pub def available_pairs -> UInt64 = @free_pairs.size.to_u64

  pub def alloc_pair! -> Option[WsiSyncPair]
    return None if @free_pairs.empty?
    p = @free_pairs[@free_pairs.size - 1]
    _ = @free_pairs.pop!
    Some(p)
  end

  pub def free_pair!(pair: WsiSyncPair) -> Bool
    return false if !wsi_sync_pair_valid?(pair.acquire_slot, pair.present_slot)
    mut i: UInt64 = 0_u64
    n = @free_pairs.size.to_u64
    while i < n
      if @free_pairs[i].acquire_slot == pair.acquire_slot
        return false
      end
      i += 1_u64
    end
    @free_pairs.push!(pair)
    true
  end

  pub def alloc_surface_id! -> UInt64
    id = @next_surface_id
    @next_surface_id = if @next_surface_id == UInt64::MAX then 1_u64 else @next_surface_id + 1_u64 end
    id
  end
end

# ============================================================================
# 4. `HostSwapchainEntry` & Adaptive `ReadbackShmDelta`
# ============================================================================

pub struct ReadbackShmDelta
  pixel_encoding: UInt8
  dirty_y_start: UInt32
  dirty_y_end: UInt32
  shm_payload_len: UInt32
end

pub struct HostSwapchainEntry
  surface_id: UInt64
  width: UInt32
  height: UInt32
  vk_format: Int32
  image_count: UInt32
  mode: present.PresentMode
  acquire_sync_slot: UInt16
  present_sync_slot: UInt16
  next_present_id: UInt64
  last_completed_present_id: UInt64
  prev_readback_frame: Array[UInt8]
  consecutive_full_dirty: UInt32
  dirty_diff_bypass_countdown: UInt32
  rle_skip_countdown: UInt32
end

def clone_u8_buf(src: Array[UInt8]) -> Array[UInt8]
  n = src.size.to_u64
  return Array[UInt8].new if n == 0_u64
  mut out = Array[UInt8].filled(n, 0_u8)
  trusted(reason: "bulk-copying owned frame buffer with identical byte length") do
    ffi.memmove!(out.as_mut_ptr, src.as_ptr, n)
  end
  out
end

impl Clone for HostSwapchainEntry
  pub def clone -> HostSwapchainEntry
    HostSwapchainEntry.new(
      surface_id: @surface_id,
      width: @width,
      height: @height,
      vk_format: @vk_format,
      image_count: @image_count,
      mode: @mode,
      acquire_sync_slot: @acquire_sync_slot,
      present_sync_slot: @present_sync_slot,
      next_present_id: @next_present_id,
      last_completed_present_id: @last_completed_present_id,
      prev_readback_frame: clone_u8_buf(@prev_readback_frame),
      consecutive_full_dirty: @consecutive_full_dirty,
      dirty_diff_bypass_countdown: @dirty_diff_bypass_countdown,
      rle_skip_countdown: @rle_skip_countdown
    )
  end
end

def rows_equal?(a: Bytes, b: Bytes, off: UInt64, row_bytes: UInt64) -> Bool
  return true if row_bytes == 0_u64
  end_off = off + row_bytes
  ffi.c_memcmp(a[off...end_off], b[off...end_off], row_bytes) == 0_i32
end

impl HostSwapchainEntry
  pub def create(
    surface_id: UInt64,
    width: UInt32,
    height: UInt32,
    vk_format: Int32,
    image_count: UInt32,
    mode: present.PresentMode,
    sync_pair: WsiSyncPair
  ) -> HostSwapchainEntry
    HostSwapchainEntry.new(
      surface_id: surface_id,
      width: width,
      height: height,
      vk_format: vk_format,
      image_count: image_count,
      mode: mode,
      acquire_sync_slot: sync_pair.acquire_slot,
      present_sync_slot: sync_pair.present_slot,
      next_present_id: 1_u64,
      last_completed_present_id: 0_u64,
      prev_readback_frame: Array[UInt8].new,
      consecutive_full_dirty: 0_u32,
      dirty_diff_bypass_countdown: 0_u32,
      rle_skip_countdown: 0_u32
    )
  end

  pub def alloc_present_id! -> UInt64
    id = @next_present_id
    @next_present_id += 1_u64
    id
  end

  def snapshot_full_readback_frame!(frame_buf: Array[UInt8], total_bytes: UInt64)
    @prev_readback_frame = Array[UInt8].filled(total_bytes, 0_u8)
    if total_bytes > 0_u64
      trusted(reason: "snapshotting full readback frame into identically sized prev_readback_frame") do
        ffi.memmove!(@prev_readback_frame.as_mut_ptr, frame_buf.as_ptr, total_bytes)
      end
    end
    @consecutive_full_dirty = 0_u32
  end

  def try_encode_rle4_dirty_span!(
    mut frame_buf: Array[UInt8],
    bpp: UInt32,
    dirty_y_start: UInt64,
    dirty_y_end: UInt64,
    row_bytes: UInt64,
    allow_rle4: Bool
  ) -> ReadbackShmDelta
    dirty_bs = dirty_y_start * row_bytes
    dirty_be = dirty_y_end * row_bytes
    dirty_bytes = dirty_be - dirty_bs
    if allow_rle4 && bpp == 4_u32 && dirty_bytes >= RLE4_MIN_DIRTY_BYTES
      if @rle_skip_countdown > 0_u32
        @rle_skip_countdown = @rle_skip_countdown - 1_u32
      else
        dirty_slice = @prev_readback_frame.as_bytes[dirty_bs...dirty_be]
        match present.compress_pixels_rle4_with_ratio(dirty_slice, 2_u64, 3_u64)
          when Some(rle)
            rle_len = rle.size.to_u64
            if rle_len <= frame_buf.size.to_u64
              if rle_len > 0_u64
                trusted(reason: "copying RLE4-compressed payload into frame_buf[0..rle_len)") do
                  ffi.memmove!(frame_buf.as_mut_ptr, rle.as_ptr, rle_len)
                end
              end
              return ReadbackShmDelta.new(
                pixel_encoding: present.PIXEL_ENCODING_RLE4,
                dirty_y_start: dirty_y_start.to_u32,
                dirty_y_end: dirty_y_end.to_u32,
                shm_payload_len: rle_len.to_u32
              )
            end
          when None
            @rle_skip_countdown = RLE4_SKIP_FRAMES
        end
      end
    end
    ReadbackShmDelta.new(
      pixel_encoding: present.PIXEL_ENCODING_RAW,
      dirty_y_start: dirty_y_start.to_u32,
      dirty_y_end: dirty_y_end.to_u32,
      shm_payload_len: 0_u32
    )
  end

  # Computes dirty-row vertical span and optional RLE4 compression for ReadbackShm frames.
  pub def compute_readback_shm_delta!(mut frame_buf: Array[UInt8], allow_rle4: Bool) -> ReadbackShmDelta
    full_raw = ReadbackShmDelta.new(pixel_encoding: present.PIXEL_ENCODING_RAW, dirty_y_start: 0_u32, dirty_y_end: @height, shm_payload_len: 0_u32)
    return full_raw if @width == 0_u32 || @height == 0_u32 || @width > 16384_u32 || @height > 16384_u32
    bpp = vk_format_bpp(@vk_format)
    row_bytes = readback_row_bytes(@width, bpp)
    h = @height.to_u64
    total_bytes = row_bytes * h
    return full_raw if frame_buf.size.to_u64 < total_bytes
    if @dirty_diff_bypass_countdown > 0_u32
      @dirty_diff_bypass_countdown = @dirty_diff_bypass_countdown - 1_u32
      return full_raw
    end

    mut dirty_y_start: UInt64 = 0_u64
    mut dirty_y_end: UInt64 = h
    if @prev_readback_frame.size.to_u64 != total_bytes
      snapshot_full_readback_frame!(frame_buf, total_bytes)
    else
      mut y0: UInt64 = h
      for y in 0_u64...h
        if !rows_equal?(frame_buf.as_bytes, @prev_readback_frame.as_bytes, y * row_bytes, row_bytes)
          y0 = y
          break
        end
      end
      if y0 == h
        @consecutive_full_dirty = 0_u32
        return ReadbackShmDelta.new(pixel_encoding: present.PIXEL_ENCODING_RAW, dirty_y_start: 0_u32, dirty_y_end: 0_u32, shm_payload_len: 0_u32)
      end
      mut y1: UInt64 = y0 + 1_u64
      mut rev_y: UInt64 = h
      while rev_y > y0 + 1_u64
        rev_y -= 1_u64
        if !rows_equal?(frame_buf.as_bytes, @prev_readback_frame.as_bytes, rev_y * row_bytes, row_bytes)
          y1 = rev_y + 1_u64
          break
        end
      end
      if dirty_exceeds_80_percent?(y1 - y0, h)
        @consecutive_full_dirty = @consecutive_full_dirty + 1_u32
        if @consecutive_full_dirty >= 3_u32
          @consecutive_full_dirty = 0_u32
          @dirty_diff_bypass_countdown = FULL_DIRTY_BYPASS_FRAMES
          @prev_readback_frame = Array[UInt8].new
          return full_raw
        end
      else
        @consecutive_full_dirty = 0_u32
      end
      bs = y0 * row_bytes
      be = y1 * row_bytes
      if be > bs
        trusted(reason: "copying dirty row span [bs..be) into identically sized prev_readback_frame") do
          dst_p = ffi.u64_to_ptr(ffi.ptr_to_u64(@prev_readback_frame.as_mut_ptr) + bs)
          src_p = ffi.u64_to_ptr(ffi.ptr_to_u64(frame_buf.as_ptr) + bs)
          ffi.memmove!(dst_p, src_p, be - bs)
        end
      end
      dirty_y_start = y0
      dirty_y_end = y1
    end
    try_encode_rle4_dirty_span!(mut frame_buf, bpp, dirty_y_start, dirty_y_end, row_bytes, allow_rle4)
  end
end

# ============================================================================
# 5. Unix `SOCK_SEQPACKET` + `SCM_RIGHTS` Present IPC Client (Linux TCB)
# ============================================================================

const POSIX_AF_UNIX: Int32 = 1_i32
const POSIX_SOCK_SEQPACKET: Int32 = 5_i32
const POSIX_SOCK_CLOEXEC: Int32 = 524288_i32
const POSIX_SOL_SOCKET: Int32 = 1_i32
const POSIX_SO_RCVTIMEO: Int32 = 20_i32
const POSIX_SO_SNDTIMEO: Int32 = 21_i32
const POSIX_SCM_RIGHTS: Int32 = 1_i32
const POSIX_MSG_NOSIGNAL: Int32 = 16384_i32
const POSIX_EPIPE: Int32 = 32_i32
const POSIX_ECONNRESET: Int32 = 104_i32
const POSIX_ENOTCONN: Int32 = 107_i32

extern_spec("libc")
  def hprs_c_socket(domain: Int32, sock_type: Int32, protocol: Int32) -> Int32 as "socket"
  def hprs_c_connect(fd: Int32, addr: RawPtr, addrlen: UInt32) -> Int32 as "connect"
  def hprs_c_setsockopt(fd: Int32, level: Int32, optname: Int32, optval: RawPtr, optlen: UInt32) -> Int32 as "setsockopt"
  def hprs_c_send(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "send"
  def hprs_c_sendmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "sendmsg"
  def hprs_c_recv(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "recv"
  def hprs_c_close(fd: Int32) -> Int32 as "close"
end

pub def close_exported_fd!(fd: Int32)
  if fd >= 0_i32
    trusted(reason: "closing exported Vulkan OPAQUE_FD after SCM_RIGHTS handoff") do
      _ = libc.hprs_c_close(fd)
    end
  end
end

def is_broken_pipe_errno?(e: Int32) -> Bool
  e == POSIX_EPIPE || e == POSIX_ECONNRESET || e == POSIX_ENOTCONN
end

def connect_seqpacket_fd(sock_path: StrView) -> Result[Int32, String]
  plen = sock_path.size
  if plen == 0 || plen >= 107
    return Err("present IPC unix path invalid length: #{plen}")
  end
  fd = trusted(reason: "POSIX AF_UNIX SOCK_SEQPACKET socket creation") do
    libc.hprs_c_socket(POSIX_AF_UNIX, POSIX_SOCK_SEQPACKET | POSIX_SOCK_CLOEXEC, 0_i32)
  end
  if fd < 0_i32
    return Err("socket(AF_UNIX, SOCK_SEQPACKET) failed: #{sys.strerror(sys.errno)}")
  end

  # Configure 2-second bounded SO_RCVTIMEO / SO_SNDTIMEO (`struct timeval` = 16 bytes on LP64)
  mut tv = Array[UInt8].filled(16_u64, 0_u8)
  sec_le = endian.write_le_u64(2_u64)
  for i in 0...8
    tv[i] = sec_le[i]
  end
  trusted(reason: "tv is a 16-byte Linux struct timeval for setsockopt SO_RCVTIMEO/SO_SNDTIMEO") do
    _ = libc.hprs_c_setsockopt(fd, POSIX_SOL_SOCKET, POSIX_SO_RCVTIMEO, tv.as_ptr, 16_u32)
    _ = libc.hprs_c_setsockopt(fd, POSIX_SOL_SOCKET, POSIX_SO_SNDTIMEO, tv.as_ptr, 16_u32)
  end

  # Build Linux `struct sockaddr_un` (2-byte sun_family + 108-byte NUL-terminated sun_path = 110 bytes)
  mut sa = Array[UInt8].filled(110_u64, 0_u8)
  sa[0] = 1_u8  # AF_UNIX LE low byte
  sa[1] = 0_u8
  for k in 0...plen
    sa[2 + k] = sock_path.byte_at(k)
  end
  addrlen = (2 + plen + 1).to_u32

  rc = trusted(reason: "sa is a NUL-terminated Linux sockaddr_un matching addrlen") do
    libc.hprs_c_connect(fd, sa.as_ptr, addrlen)
  end
  if rc < 0_i32
    e = sys.errno
    trusted(reason: "closing failed SEQPACKET socket fd") do
      _ = libc.hprs_c_close(fd)
    end
    return Err("connect(#{sock_path}) failed: #{sys.strerror(e)}")
  end
  Ok(fd)
end

pub struct PresentIpcClient
  path: Option[String]
  fd: Int32
end

impl Drop for PresentIpcClient
  def drop!
    close!
  end
end

impl PresentIpcClient
  pub def connect_optional(sock_path: Option[String]) -> PresentIpcClient
    mut fd: Int32 = -1_i32
    match sock_path
      when Some(p)
        match connect_seqpacket_fd(p)
          when Ok(f)  then fd = f
          when Err(_) then fd = -1_i32
        end
      when None then ()
    end
    owned_path = match sock_path
      when Some(p) then Some(p.clone)
      when None    then None
    end
    PresentIpcClient.new(path: take owned_path, fd: fd)
  end

  pub def close!
    if @fd >= 0_i32
      f = @fd
      @fd = -1_i32
      trusted(reason: "closing owned PresentIpcClient fd once") do
        _ = libc.hprs_c_close(f)
      end
    end
  end

  pub def try_reconnect! -> Bool
    close!
    match @path
      when Some(p)
        match connect_seqpacket_fd(p)
          when Ok(f)
            @fd = f
            true
          when Err(_) then false
        end
      when None then false
    end
  end

  pub def connected? -> Bool
    @fd >= 0_i32
  end

  pub def effective_mode(requested: present.PresentMode, has_shm_heap: Bool) -> present.PresentMode
    req_code = present.present_mode_to_u8(requested).to_u32
    eff = effective_present_mode_code(req_code, @fd >= 0_i32, has_shm_heap)
    match present.present_mode_from_u8(eff.to_u8)
      when Ok(m)  then m
      when Err(_) then present.PresentMode::ReadbackStream
    end
  end

  def send_raw!(data: Bytes) -> Result[Unit, String]
    if @fd < 0_i32 && !try_reconnect!
      return Err("present IPC socket not connected")
    end
    mut attempt: Int64 = 0
    while attempt < 2
      n = trusted(reason: "sending framed HPRS message over valid SEQPACKET fd") do
        libc.hprs_c_send(@fd, data.as_ptr, data.size, POSIX_MSG_NOSIGNAL)
      end
      if n == data.size.to_i64
        return Ok(Unit)
      end
      e = sys.errno
      if attempt == 0 && is_broken_pipe_errno?(e) && try_reconnect!
        attempt += 1
        next
      end
      if is_broken_pipe_errno?(e)
        close!
      end
      return Err("present IPC send failed: #{sys.strerror(e)}")
    end
    Err("present IPC send failed after retry")
  end

  # Sends a 168-byte HPRS `RegisterSwapchainImage` message together with an exported
  # Vulkan `OPAQUE_FD` via Linux `sendmsg(SCM_RIGHTS)` for zero-copy VRAM -> NVENC.
  pub def send_register_swapchain_image!(reg: shm_layout.RegisterSwapchainImage, export_fd: Int32) -> Result[Unit, String]
    if @fd < 0_i32 && !try_reconnect!
      return Err("present IPC socket not connected")
    end
    raw_arr = present.register_swapchain_image_to_le_bytes(reg)
    mut payload = Array[UInt8].filled(168_u64, 0_u8)
    for i in 0...168
      payload[i] = raw_arr[i]
    end
    if export_fd < 0_i32
      return send_raw!(payload.as_bytes)
    end

    # struct iovec (16B on LP64): iov_base@0 (u64), iov_len@8 (u64)
    mut iov = Array[UInt8].filled(16_u64, 0_u8)
    base_le = endian.write_le_u64(ffi.ptr_to_u64(payload.as_ptr))
    len_le = endian.write_le_u64(168_u64)
    for k in 0...8
      iov[k] = base_le[k]
      iov[8 + k] = len_le[k]
    end

    # struct cmsghdr + 1 int fd (CMSG_SPACE(4) = 24B on LP64):
    # cmsg_len@0 (u64=20), cmsg_level@8 (i32=SOL_SOCKET), cmsg_type@12 (i32=SCM_RIGHTS), fd@16 (i32)
    mut cmsg = Array[UInt8].filled(24_u64, 0_u8)
    clen_le = endian.write_le_u64(20_u64)
    for k in 0...8
      cmsg[k] = clen_le[k]
    end
    sol_le = endian.write_le_u32(POSIX_SOL_SOCKET.to_u32)
    scm_le = endian.write_le_u32(POSIX_SCM_RIGHTS.to_u32)
    fd_le = endian.write_le_u32(export_fd.to_u32)
    for k in 0...4
      cmsg[8 + k] = sol_le[k]
      cmsg[12 + k] = scm_le[k]
      cmsg[16 + k] = fd_le[k]
    end

    # struct msghdr (56B on LP64):
    # msg_iov@16 (u64), msg_iovlen@24 (u64=1), msg_control@32 (u64), msg_controllen@40 (u64=24)
    mut mh = Array[UInt8].filled(56_u64, 0_u8)
    iov_p_le = endian.write_le_u64(ffi.ptr_to_u64(iov.as_ptr))
    one_le = endian.write_le_u64(1_u64)
    cmsg_p_le = endian.write_le_u64(ffi.ptr_to_u64(cmsg.as_ptr))
    cmsg_l_le = endian.write_le_u64(24_u64)
    for k in 0...8
      mh[16 + k] = iov_p_le[k]
      mh[24 + k] = one_le[k]
      mh[32 + k] = cmsg_p_le[k]
      mh[40 + k] = cmsg_l_le[k]
    end

    mut attempt: Int64 = 0
    while attempt < 2
      n = trusted(reason: "sending 168B HPRS RegisterSwapchainImage + SCM_RIGHTS FD via sendmsg") do
        libc.hprs_c_sendmsg(@fd, mh.as_ptr, POSIX_MSG_NOSIGNAL)
      end
      if n == 168
        return Ok(Unit)
      end
      e = sys.errno
      if attempt == 0 && is_broken_pipe_errno?(e) && try_reconnect!
        attempt += 1
        next
      end
      if is_broken_pipe_errno?(e)
        close!
      end
      return Err("present IPC sendmsg failed: #{sys.strerror(e)}")
    end
    Err("present IPC sendmsg failed after retry")
  end

  pub def send_present_slot!(slot: shm_layout.PresentSlot) -> Result[Option[shm_layout.PresentAck], String]
    raw_arr = present.present_slot_to_le_bytes(slot)
    mut vec = Array[UInt8].with_capacity(64_u64)
    for i in 0...64
      vec.push!(raw_arr[i])
    end
    try send_raw!(vec.as_bytes)

    mut rx = Array[UInt8].filled(48_u64, 0_u8)
    n = trusted(reason: "receiving 48-byte HPRS PresentAck over valid SEQPACKET fd") do
      libc.hprs_c_recv(@fd, rx.as_mut_ptr, 48_u64, 0_i32)
    end
    if n < 0
      e = sys.errno
      if is_broken_pipe_errno?(e)
        close!
      end
      return Err("present IPC recv failed: #{sys.strerror(e)}")
    end
    if n < 48
      return Ok(None)
    end
    match present.present_ack_from_le_bytes(rx.as_bytes)
      when Ok(ack) then Ok(Some(ack))
      when Err(_)  then Ok(None)
    end
  end

  pub def send_unregister_surface!(msg: shm_layout.UnregisterSurface) -> Result[Unit, String]
    raw_arr = present.unregister_surface_to_le_bytes(msg)
    mut vec = Array[UInt8].with_capacity(24_u64)
    for i in 0...24
      vec.push!(raw_arr[i])
    end
    send_raw!(vec.as_bytes)
  end

  # Sends a 32-byte HPRS `SetCursorHeader` followed by raw RGBA cursor pixels (`HOST-07`).
  pub def send_set_cursor!(hdr: shm_layout.SetCursorHeader, rgba: Bytes) -> Result[Unit, String]
    raw_hdr = present.set_cursor_header_to_le_bytes(hdr)
    total = 32_u64 + rgba.size
    mut vec = Array[UInt8].with_capacity(total)
    for i in 0...32
      vec.push!(raw_hdr[i])
    end
    for k in 0_u64...rgba.size
      vec.push!(rgba[k])
    end
    send_raw!(vec.as_bytes)
  end
end
