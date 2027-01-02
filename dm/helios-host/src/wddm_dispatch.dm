# Helios Host — WDDM 2.0+ KMD Wire Dispatcher (0x0B00..0x0B08) & Hyperion IRQ/Doorbell Link
# Owns:    WddmIrqLink (HIRQ SCM_RIGHTS [kmd_db, present_db, fence_efd]), WddmScanoutState (0xFFFF_0001), OP_WDDM_* handlers
# Flow:    shm_poller / session -> wddm_dispatch -> shared_res / vk_exec / present_ipc / StatusBlockView CL3
# Failure: invalid handles/extents return VK_ERROR_UNKNOWN; IRQ socket disconnect degrades gracefully without panicking
# Debug:   HIRQ wire protocol aligned with hyperion-wddm (#595): 16B header + 3 SCM_RIGHTS eventfds

module HeliosHostWddmDispatch

import std.core.endian as endian
import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.present as present
import helios_shm.constants as shm_c
import helios_shm.layout as shm_layout
import gpu_backend as gpu
import slab as slab
import vram_ledger as ledger
import present_ipc as pipc
import vk_abi as abi
import vk_structs as vs
import vk_exec as vk_exec
import vk_dxvk_ffi as dffi
import vk_dxvk_state as dxstate
import shared_res as shres
import session_auth as sa

pub const HIRQ_MAGIC_U32: UInt32 = 0x51524948_u32 # "HIRQ" LE
pub const HIRQ_VERSION_1: UInt32 = 1_u32

const POSIX_AF_UNIX: Int32 = 1_i32
const POSIX_SOCK_STREAM: Int32 = 1_i32
const POSIX_SOCK_CLOEXEC: Int32 = 524288_i32
const POSIX_SOL_SOCKET: Int32 = 1_i32
const POSIX_SCM_RIGHTS: Int32 = 1_i32
const POSIX_POLLIN: Int16 = 1_i16
const POSIX_MSG_DONTWAIT: Int32 = 64_i32

extern_spec("libc")
  def wddm_c_socket(domain: Int32, sock_type: Int32, protocol: Int32) -> Int32 as "socket"
  def wddm_c_connect(fd: Int32, addr: RawPtr, addrlen: UInt32) -> Int32 as "connect"
  def wddm_c_recvmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "recvmsg"
  def wddm_c_read(fd: Int32, buf: RawPtr, count: Size) -> Int64 as "read"
  def wddm_c_write(fd: Int32, buf: RawPtr, count: Size) -> Int64 as "write"
  def wddm_c_poll(fds: RawPtr, nfds: UInt64, timeout_ms: Int32) -> Int32 as "poll"
  def wddm_c_close(fd: Int32) -> Int32 as "close"
  def wddm_c_stat(path: RawPtr, statbuf: RawPtr) -> Int32 as "stat"
end

extern_spec("vkwddmf", link: "vulkan")
  def vk_get_fmt_props2(pdev: RawPtr, fmt: Int32, p_props2: RawPtr) as "vkGetPhysicalDeviceFormatProperties2"
  def vk_get_img_fmt_props(pdev: RawPtr, fmt: Int32, img_type: UInt32, tiling: UInt32, usage: UInt32, flags: UInt32, p_out: RawPtr) -> Int32 as "vkGetPhysicalDeviceImageFormatProperties"
end

# ============================================================================
# 1. Verified WDDM Sync-Token & Coalesced IRQ Policy Kernels
# ============================================================================

pub verified total def wddm_hirq_header_valid?(magic: UInt32, version: UInt32, fd_count: UInt32) -> res: Bool
  ensures res == (magic == 0x51524948_u32 && version == 1_u32 && fd_count == 3_u32)

  magic == HIRQ_MAGIC_U32 && version == HIRQ_VERSION_1 && fd_count == 3_u32
end

pub verified total def wddm_should_pulse_fence_irq?(irq_was_armed: Bool, fence_efd_valid: Bool) -> res: Bool
  ensures res == (irq_was_armed && fence_efd_valid)
  ensures (!irq_was_armed ==> res == false)
  ensures (!fence_efd_valid ==> res == false)

  irq_was_armed && fence_efd_valid
end

# ============================================================================
# 2. Hyperion IRQ & Doorbell Socket Client (`HOST-02`, #595 `HIRQ` Protocol)
# ============================================================================

pub struct WddmIrqLink
  kmd_doorbell_efd: Int32
  present_doorbell_efd: Int32
  helios_fence_efd: Int32
  irq_pulses_sent: UInt64
  sock_inode: UInt64
  last_stat_ns: Int64
end

def stat_path_inode(path: StrView) -> UInt64
  plen = path.size
  return 0_u64 if plen == 0 || plen >= 255
  mut pbuf = Array[UInt8].filled((plen + 1).to_u64, 0_u8)
  for i in 0...plen
    pbuf[i] = path.byte_at(i)
  end
  mut stbuf = Array[UInt8].filled(256_u64, 0_u8)
  rc = trusted(reason: "stat() on Hyperion HIRQ unix socket to detect VM reboot/restart inode change") do
    libc.wddm_c_stat(pbuf.as_ptr, stbuf.as_mut_ptr)
  end
  return 0_u64 if rc != 0_i32
  # Linux x86_64 struct stat: st_dev at +0 (8B), st_ino at +8 (8B)
  endian.read_le_u64(stbuf.as_bytes, 8_u64)
end

def close_fd_if_open!(fd: Int32)
  if fd >= 0_i32
    trusted(reason: "closing WDDM eventfd/socket descriptor") do _ = libc.wddm_c_close(fd) end
  end
end

impl WddmIrqLink
  pub def empty -> WddmIrqLink
    WddmIrqLink.new(
      kmd_doorbell_efd: -1_i32,
      present_doorbell_efd: -1_i32,
      helios_fence_efd: -1_i32,
      irq_pulses_sent: 0_u64,
      sock_inode: 0_u64,
      last_stat_ns: 0
    )
  end

  pub def from_fds(kmd_db: Int32, present_db: Int32, fence_efd: Int32) -> WddmIrqLink
    WddmIrqLink.new(
      kmd_doorbell_efd: kmd_db,
      present_doorbell_efd: present_db,
      helios_fence_efd: fence_efd,
      irq_pulses_sent: 0_u64,
      sock_inode: 0_u64,
      last_stat_ns: Clock.monotonic_ns
    )
  end

  pub def connected? -> Bool = @helios_fence_efd >= 0_i32
  pub def has_doorbells? -> Bool = @kmd_doorbell_efd >= 0_i32 || @present_doorbell_efd >= 0_i32

  # Returns true when the underlying Hyperion HIRQ unix socket inode changed (guest reboot / VM restart)
  # or disappeared, signaling that held eventfds are orphaned and must be reconnected.
  pub def needs_reconnect!(sock_path: StrView, force: Bool) -> Bool
    return true if !connected?
    return false if @sock_inode == 0_u64
    now_ns = Clock.monotonic_ns
    if !force && (now_ns - @last_stat_ns) < 250_000_000
      return false
    end
    @last_stat_ns = now_ns
    cur_ino = stat_path_inode(sock_path)
    cur_ino == 0_u64 || cur_ino != @sock_inode
  end

  # Connects AF_UNIX SOCK_STREAM to `/run/hyperion/<vm_id>.helios-irq.sock` and receives
  # 16B `HIRQ` v1 header + 3 SCM_RIGHTS eventfds `[kmd_doorbell_efd, present_doorbell_efd, helios_fence_efd]`.
  pub def connect_hirq(sock_path: StrView) -> Result[WddmIrqLink, String]
    plen = sock_path.size
    return Err("invalid irq_sock_path length") if plen == 0 || plen >= 107
    fd = trusted(reason: "AF_UNIX SOCK_STREAM socket for HIRQ handshake") do
      libc.wddm_c_socket(POSIX_AF_UNIX, POSIX_SOCK_STREAM | POSIX_SOCK_CLOEXEC, 0_i32)
    end
    return Err("socket() failed for HIRQ") if fd < 0_i32
    mut sa_un = Array[UInt8].filled(110_u64, 0_u8)
    sa_un[0] = 1_u8; sa_un[1] = 0_u8
    for i in 0...plen
      sa_un[2 + i] = sock_path.byte_at(i)
    end
    rc = trusted(reason: "connect() to Hyperion HIRQ unix socket") do
      libc.wddm_c_connect(fd, sa_un.as_ptr, (2 + plen + 1).to_u32)
    end
    if rc < 0_i32
      close_fd_if_open!(fd)
      return Err("connect() to HIRQ socket failed")
    end
    mut hdr = Array[UInt8].filled(16_u64, 0_u8)
    mut iov = Array[UInt8].filled(16_u64, 0_u8)
    abi.put_u64!(mut iov, 0, ffi.ptr_to_u64(hdr.as_mut_ptr))
    abi.put_u64!(mut iov, 8, 16_u64)
    # CMSG_SPACE(3 * 4) = 16 + 16 = 32 bytes on LP64
    mut cmsg = Array[UInt8].filled(48_u64, 0_u8)
    mut mh = Array[UInt8].filled(56_u64, 0_u8)
    abi.put_u64!(mut mh, 16, ffi.ptr_to_u64(iov.as_ptr))
    abi.put_u64!(mut mh, 24, 1_u64)
    abi.put_u64!(mut mh, 32, ffi.ptr_to_u64(cmsg.as_mut_ptr))
    abi.put_u64!(mut mh, 40, 48_u64)
    n = trusted(reason: "recvmsg() HIRQ 16B header + 3 SCM_RIGHTS eventfds") do
      libc.wddm_c_recvmsg(fd, mh.as_mut_ptr, 0_i32)
    end
    close_fd_if_open!(fd)
    return Err("HIRQ recvmsg short read") if n < 16
    hb = hdr.as_bytes
    magic = endian.read_le_u32(hb, 0_u64)
    ver = endian.read_le_u32(hb, 4_u64)
    fdc = endian.read_le_u32(hb, 8_u64)
    return Err("HIRQ header mismatch") if !wddm_hirq_header_valid?(magic, ver, fdc)
    cb = cmsg.as_bytes
    c_len = endian.read_le_u64(cb, 0_u64)
    c_lvl = endian.read_le_i32(cb, 8_u64)
    c_typ = endian.read_le_i32(cb, 12_u64)
    if c_lvl != POSIX_SOL_SOCKET || c_typ != POSIX_SCM_RIGHTS || c_len < 28_u64
      return Err("HIRQ missing 3 SCM_RIGHTS eventfds")
    end
    kmd_db = endian.read_le_i32(cb, 16_u64)
    pres_db = endian.read_le_i32(cb, 20_u64)
    fence_fd = endian.read_le_i32(cb, 24_u64)
    mut lnk = WddmIrqLink.from_fds(kmd_db, pres_db, fence_fd)
    lnk.sock_inode = stat_path_inode(sock_path)
    Ok(take lnk)
  end

  # Coalesced fence IRQ pulse: atomically exchanges `kmd_irq_armed` -> 0 ONLY when `helios_fence_efd` is connected,
  # and writes `1_u64` to `helios_fence_efd`.
  pub def signal_fence_irq_coalesced!(sb: Option[shm_layout.StatusBlockView]) -> Bool
    return false if @helios_fence_efd < 0_i32
    armed = match sb
      when Some(sv) then mut s = sv; s.consume_kmd_irq_armed!
      when None     then true
    end
    return false if !wddm_should_pulse_fence_irq?(armed, @helios_fence_efd >= 0_i32)
    one = endian.write_le_u64(1_u64)
    n = trusted(reason: "writing 8B eventfd pulse to helios_fence_efd") do
      libc.wddm_c_write(@helios_fence_efd, one.as_ptr, 8_u64)
    end
    if n == 8
      @irq_pulses_sent += 1_u64
      true
    else
      false
    end
  end

  # Polls `[kmd_doorbell_efd, present_doorbell_efd]` up to `timeout_ms` and drains any signaled counter.
  pub def poll_and_drain_doorbells!(timeout_ms: Int32) -> Bool
    return false if !has_doorbells?
    mut pfds = Array[UInt8].filled(16_u64, 0_u8)
    mut cnt: UInt64 = 0_u64
    if @kmd_doorbell_efd >= 0_i32
      abi.put_u32!(mut pfds, 0, @kmd_doorbell_efd.to_u32)
      pfds[4] = POSIX_POLLIN.to_u8; pfds[5] = 0_u8
      cnt += 1_u64
    end
    if @present_doorbell_efd >= 0_i32
      off = cnt.to_int * 8
      abi.put_u32!(mut pfds, off, @present_doorbell_efd.to_u32)
      pfds[off + 4] = POSIX_POLLIN.to_u8; pfds[off + 5] = 0_u8
      cnt += 1_u64
    end
    rc = trusted(reason: "poll() on KMD/present doorbell eventfds") do
      libc.wddm_c_poll(pfds.as_mut_ptr, cnt, timeout_ms)
    end
    return false if rc <= 0_i32
    mut tmp = Array[UInt8].filled(8_u64, 0_u8)
    for i in 0_u64...cnt
      off = i.to_int * 8
      revents = endian.read_le_u16(pfds.as_bytes, (off + 6).to_u64)
      if (revents & 1_u16) != 0_u16
        fd = endian.read_le_i32(pfds.as_bytes, off.to_u64)
        trusted(reason: "draining non-blocking doorbell eventfd counter") do
          _ = libc.wddm_c_read(fd, tmp.as_mut_ptr, 8_u64)
        end
      end
    end
    true
  end

  pub def close!
    close_fd_if_open!(@kmd_doorbell_efd)
    close_fd_if_open!(@present_doorbell_efd)
    close_fd_if_open!(@helios_fence_efd)
    @kmd_doorbell_efd = -1_i32
    @present_doorbell_efd = -1_i32
    @helios_fence_efd = -1_i32
    @sock_inode = 0_u64
    @last_stat_ns = 0
  end
end

# ============================================================================
# 3. Persistent Desktop Scanout State (`0xFFFF_0001`) & OP_WDDM_* Handlers
# ============================================================================

pub struct WddmScanoutState
  active: Bool
  width: UInt32
  height: UInt32
  vk_format: Int32
  direct_exported: Bool
  export_buf: UInt64
  export_mem: UInt64
  present_seq: UInt64
  vsync_seq: UInt64
  engine0_fence: UInt64
  engine1_fence: UInt64
end

impl WddmScanoutState
  pub def empty -> WddmScanoutState
    WddmScanoutState.new(
      active: false, width: 0_u32, height: 0_u32, vk_format: 44_i32,
      direct_exported: false, export_buf: 0_u64, export_mem: 0_u64,
      present_seq: 0_u64, vsync_seq: 0_u64, engine0_fence: 0_u64, engine1_fence: 0_u64
    )
  end

  pub def teardown!(mut vk_dev: vk_exec.VkExecDevice, mut present_ipc: pipc.PresentIpcClient)
    if @direct_exported && present_ipc.connected?
      _ = present_ipc.send_unregister_surface!(present.unregister_surface_new(0_u16, 0_u32, shm_c.WDDM_DESKTOP_SURFACE_ID))
    end
    if vk_dev.alive? && (@export_buf != 0_u64 || @export_mem != 0_u64)
      vk_dev.destroy_exported_linear_surface!(@export_buf, @export_mem)
    end
    @export_buf = 0_u64; @export_mem = 0_u64
    @direct_exported = false; @active = false
  end
end

def wddm_rc_reply(rc: Int32) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def wddm_rc_u64_reply(rc: Int32, val: UInt64) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  w.write_u64!(val)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def handle_wddm_create_standard_surface!(
  vm_id: StrView,
  mut vk_dev: vk_exec.VkExecDevice,
  mut shared_res: shres.SharedResourceTable,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView],
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  w_px = match r.read_u32! when Ok(v) then v when Err(_) then return wddm_rc_u64_reply(slab.VK_ERROR_UNKNOWN, 0_u64) end
  h_px = match r.read_u32! when Ok(v) then v when Err(_) then return wddm_rc_u64_reply(slab.VK_ERROR_UNKNOWN, 0_u64) end
  vk_fmt = match r.read_i32! when Ok(v) then v when Err(_) then 44_i32 end
  raw_u = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return wddm_rc_u64_reply(slab.VK_ERROR_UNKNOWN, 0_u64) if !abi.vk_image_extent_valid?(w_px, h_px, 1_u32)
  eff_u = raw_u | abi.VK_IMAGE_USAGE_TRANSFER_SRC | abi.VK_IMAGE_USAGE_TRANSFER_DST | abi.VK_IMAGE_USAGE_SAMPLED | abi.VK_IMAGE_USAGE_COLOR_ATTACHMENT
  mut vk_img: UInt64 = 0_u64; mut vk_mem: UInt64 = 0_u64; mut msz: UInt64 = 0_u64
  if vk_dev.alive?
    desc = vs.VkImageDesc.new(
      width: w_px, height: h_px, depth: 1_u32, image_type: 1_u32,
      vk_format: vk_fmt.to_u32, mip_levels: 1_u32, array_layers: 1_u32,
      samples: 1_u32, tiling: 0_u32, usage: eff_u, flags: 0x0000_0008_u32
    )
    vk_img = match vk_dev.create_image_ext!(desc)
      when Ok(im)  then im
      when Err(rc) then return wddm_rc_u64_reply(rc, 0_u64)
    end
    reqs = vk_dev.get_image_mem_reqs(vk_img)
    if reqs.size > 0_u64
      match vram.try_reserve!(vm_id, reqs.size)
        when Err(_)
          vk_dev.destroy_image!(vk_img)
          return wddm_rc_u64_reply(abi.VK_ERROR_OUT_OF_DEVICE_MEMORY, 0_u64)
        when Ok(_)
          msz = reqs.size
          match vk_dev.allocate_memory!(reqs.size, reqs.memory_type_bits, abi.VK_MEM_PROP_DEVICE_LOCAL, 0_u64)
            when Ok(mem)
              vk_mem = mem
              _ = vk_dev.bind_image_memory2!(vk_img, mem, 0_u64)
            when Err(rc_m)
              vk_dev.destroy_image!(vk_img)
              _ = vram.release!(vm_id, msz)
              return wddm_rc_u64_reply(rc_m, 0_u64)
          end
      end
    end
  end
  match sb when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv) when None then () end
  gid = shared_res.register_image!(vk_img, vk_mem, msz, w_px, h_px, vk_fmt, eff_u, true, 1_u32, 0_u32)
  wddm_rc_u64_reply(gpu.VK_SUCCESS, gid)
end

def ensure_wddm_scanout_exported!(
  vm_id: StrView,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  mut scanout: WddmScanoutState,
  w_px: UInt32,
  h_px: UInt32,
  vk_fmt: Int32
) -> Bool
  return false if !abi.vk_image_extent_valid?(w_px, h_px, 1_u32) || !vk_dev.alive? || !vk_dev.supports_external_memory_fd?
  if !present_ipc.connected? then _ = present_ipc.try_reconnect! end
  return false if !present_ipc.connected?
  bpp = pipc.vk_format_bpp(vk_fmt)
  match vk_dev.create_exported_linear_surface!(w_px, h_px, bpp)
    when Ok(exp)
      mut magic: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
      magic[0] = present.HELIOS_PRESENT_MAGIC_0; magic[1] = present.HELIOS_PRESENT_MAGIC_1
      magic[2] = present.HELIOS_PRESENT_MAGIC_2; magic[3] = present.HELIOS_PRESENT_MAGIC_3
      mut vm_id_fixed: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
      vn = if vm_id.size < 63 then vm_id.size else 63 end
      for vi in 0...vn
        vm_id_fixed[vi] = vm_id.byte_at(vi)
      end
      pad3: FixedArray[UInt8, 3] = FixedArray.filled(0_u8)
      reg_msg = shm_layout.RegisterSwapchainImage.new(
        magic: magic, msg_type: present.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
        flags: present.REG_FLAG_OPAQUE_FD | present.REG_FLAG_HAS_DEVICE_UUID,
        vm_id_hash: 0_u32, vm_id: vm_id_fixed, surface_id: shm_c.WDDM_DESKTOP_SURFACE_ID, image_index: 0_u32,
        width: w_px, height: h_px, vk_format: vk_fmt,
        drm_fourcc: pipc.vk_format_to_drm_fourcc(vk_fmt), _pad_fourcc: 0_u32,
        drm_modifier: 0_u64, stride: exp.stride, plane_count: 1_u8, _pad_stride: pad3,
        offset: 0_u64, allocation_size: exp.allocation_size,
        memory_type_index: exp.memory_type_index, gpu_index: vk_dev.gpu_index, device_uuid: vk_dev.device_uuid
      )
      send_res = present_ipc.send_register_swapchain_image!(reg_msg, exp.fd)
      pipc.close_exported_fd!(exp.fd)
      match send_res
        when Ok(_)
          scanout.export_buf = exp.buf; scanout.export_mem = exp.mem
          scanout.width = w_px; scanout.height = h_px; scanout.vk_format = vk_fmt
          scanout.active = true; scanout.direct_exported = true
          true
        when Err(_)
          vk_dev.destroy_exported_linear_surface!(exp.buf, exp.mem)
          false
      end
    when Err(_) then false
  end
end

def handle_wddm_set_scanout_mode!(
  vm_id: StrView,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  mut scanout: WddmScanoutState,
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  w_px = match r.read_u32! when Ok(v) then v when Err(_) then return wddm_rc_reply(slab.VK_ERROR_UNKNOWN) end
  h_px = match r.read_u32! when Ok(v) then v when Err(_) then return wddm_rc_reply(slab.VK_ERROR_UNKNOWN) end
  vk_fmt = match r.read_i32! when Ok(v) then v when Err(_) then 44_i32 end
  return wddm_rc_reply(slab.VK_ERROR_UNKNOWN) if !abi.vk_image_extent_valid?(w_px, h_px, 1_u32)
  scanout.teardown!(mut vk_dev, mut present_ipc)
  direct_ok = ensure_wddm_scanout_exported!(vm_id, mut vk_dev, mut present_ipc, mut scanout, w_px, h_px, vk_fmt)
  scanout.active = true; scanout.width = w_px; scanout.height = h_px
  scanout.vk_format = vk_fmt; scanout.direct_exported = direct_ok
  mut w = codec.BinWriter.create
  w.write_i32!(gpu.VK_SUCCESS)
  w.write_u8!(if direct_ok then 1_u8 else 0_u8 end)
  w.write_u64!(shm_c.WDDM_DESKTOP_SURFACE_ID)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

pub def wddm_dirql_flip_pending?(guest_present_id: UInt64, host_present_seq: UInt64, active_surf_id: UInt32) -> Bool
  active_surf_id != 0_u32 && guest_present_id > host_present_seq
end

pub def present_primary_by_gid!(
  vm_id: StrView,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  shared_res: shres.SharedResourceTable,
  mut scanout: WddmScanoutState,
  sb: Option[shm_layout.StatusBlockView],
  gid: UInt64,
  req_pid: UInt64,
  extra_flags: UInt16
) -> Result[UInt64, Int32]
  entry = match shared_res.get_entry(gid)
    when Some(e) then e
    when None    then return Err(slab.VK_ERROR_UNKNOWN)
  end
  pid = if req_pid > 0_u64 then req_pid else scanout.present_seq + 1_u64 end
  if pid > scanout.present_seq then scanout.present_seq = pid end
  scanout.vsync_seq += 1_u64
  if vk_dev.alive? && entry.last_write_timeline_sem != 0_u64 && entry.last_write_val > 0_u64
    mut sems = Array[UInt64].new; sems.push!(entry.last_write_timeline_sem)
    mut vals = Array[UInt64].new; vals.push!(entry.last_write_val)
    _ = vk_dev.wait_semaphores!(sems, vals, 0_u32, 25_000_000_u64)
  end
  if vk_dev.alive? && entry.vk_image != 0_u64
    if !scanout.direct_exported || scanout.export_buf == 0_u64 || !present_ipc.connected?
      exp_w = if scanout.active && scanout.width > 0_u32 then scanout.width else entry.width end
      exp_h = if scanout.active && scanout.height > 0_u32 then scanout.height else entry.height end
      exp_fmt = if scanout.active then scanout.vk_format else entry.vk_format end
      if scanout.export_buf != 0_u64 || scanout.export_mem != 0_u64
        was_active = scanout.active
        scanout.teardown!(mut vk_dev, mut present_ipc)
        scanout.active = was_active; scanout.width = exp_w; scanout.height = exp_h; scanout.vk_format = exp_fmt
      end
      _ = ensure_wddm_scanout_exported!(vm_id, mut vk_dev, mut present_ipc, mut scanout, exp_w, exp_h, exp_fmt)
    end
    if scanout.direct_exported && present_ipc.connected? && scanout.export_buf != 0_u64
      cp_w = if entry.width > 0_u32 && entry.width <= scanout.width then entry.width else scanout.width end
      cp_h = if entry.height > 0_u32 && entry.height <= scanout.height then entry.height else scanout.height end
      _ = vk_dev.copy_image_to_buffer_with_waits!(entry.vk_image, scanout.export_buf, cp_w, cp_h, dffi.VK_IMAGE_LAYOUT_GENERAL, Array[abi.VkSemSubmitEntry].new)
      pflags = extra_flags | shm_c.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP
      slot_msg = present.present_slot_new(pflags, 0_u32, shm_c.WDDM_DESKTOP_SURFACE_ID, 0_u32, 0_u64, pid, pid, 0_u64)
      match present_ipc.send_present_slot!(slot_msg)
        when Ok(opt)
          match opt
            when Some(ack)
              if ack.status == present.PRESENT_ACK_STATUS_SURFACE_NOT_FOUND
                # infinigpu-host restarted and lost its registered surface table: re-export and retry once.
                was_active = scanout.active
                ew = scanout.width; eh = scanout.height; ef = scanout.vk_format
                scanout.teardown!(mut vk_dev, mut present_ipc)
                scanout.active = was_active; scanout.width = ew; scanout.height = eh; scanout.vk_format = ef
                if ensure_wddm_scanout_exported!(vm_id, mut vk_dev, mut present_ipc, mut scanout, ew, eh, ef) && scanout.export_buf != 0_u64
                  _ = vk_dev.copy_image_to_buffer_with_waits!(entry.vk_image, scanout.export_buf, cp_w, cp_h, dffi.VK_IMAGE_LAYOUT_GENERAL, Array[abi.VkSemSubmitEntry].new)
                  _ = present_ipc.send_present_slot!(slot_msg)
                end
              end
            when None then ()
          end
        when Err(_) then if !present_ipc.connected? then scanout.direct_exported = false end
      end
    end
  end
  match sb
    when Some(sv)
      mut s = sv
      # Never overwrite a newer concurrent guest DIRQL flip published in SHM CL3
      if pid >= s.load_kmd_active_present_id
        s.store_kmd_active_primary_surface_id!(gid.to_u32)
        s.store_kmd_active_present_id!(pid)
      end
      _ = s.advance_kmd_vsync_seq!(scanout.vsync_seq)
    when None then ()
  end
  Ok(pid)
end

# Dispatches any DIRQL DxgkDdiSetVidPnSourceAddress VSync flip published by helios_kmd.sys
# into SHM CL3 (`kmd_active_primary_surface_id`, `kmd_active_present_id`) + `present_doorbell_efd`.
pub def poll_dirql_present_flip!(
  vm_id: StrView,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  shared_res: shres.SharedResourceTable,
  mut scanout: WddmScanoutState,
  sb: Option[shm_layout.StatusBlockView]
) -> Bool
  sv = match sb
    when Some(v) then v
    when None    then return false
  end
  guest_pid = sv.load_kmd_active_present_id
  active_sid = sv.load_kmd_active_primary_surface_id
  return false if !wddm_dirql_flip_pending?(guest_pid, scanout.present_seq, active_sid)
  match present_primary_by_gid!(
    vm_id, mut vk_dev, mut present_ipc, shared_res, mut scanout, sb,
    active_sid.to_u64, guest_pid, shm_c.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP
  )
    when Ok(_)  then true
    when Err(_)
      # Avoid hot-spinning if guest published an already-released/unknown surface ID
      if guest_pid > scanout.present_seq then scanout.present_seq = guest_pid end
      false
  end
end

def handle_wddm_present_primary!(
  vm_id: StrView,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  shared_res: shres.SharedResourceTable,
  mut scanout: WddmScanoutState,
  sb: Option[shm_layout.StatusBlockView],
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  gid = match r.read_u64! when Ok(v) then v when Err(_) then return wddm_rc_u64_reply(slab.VK_ERROR_UNKNOWN, 0_u64) end
  req_pid = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  extra_flags = match r.read_u16! when Ok(v) then v when Err(_) then 0_u16 end
  match present_primary_by_gid!(vm_id, mut vk_dev, mut present_ipc, shared_res, mut scanout, sb, gid, req_pid, extra_flags)
    when Ok(pid) then wddm_rc_u64_reply(gpu.VK_SUCCESS, pid)
    when Err(rc) then wddm_rc_u64_reply(rc, 0_u64)
  end
end

def advance_kmd_fence_and_irq!(
  node_ordinal: UInt32,
  sync_slot: UInt16,
  fence_val: UInt64,
  mut scanout: WddmScanoutState,
  mut irq_link: WddmIrqLink,
  sb: Option[shm_layout.StatusBlockView]
)
  if node_ordinal == 1_u32
    if fence_val > scanout.engine1_fence then scanout.engine1_fence = fence_val end
  else
    if fence_val > scanout.engine0_fence then scanout.engine0_fence = fence_val end
  end
  match sb
    when Some(sv)
      mut s = sv
      if node_ordinal == 1_u32
        _ = s.advance_kmd_fence_node1_completed!(fence_val)
      else
        _ = s.advance_kmd_fence_completed!(fence_val)
      end
    when None then ()
  end
  dxstate.sb_write_slot!(sb, sync_slot, fence_val)
  _ = irq_link.signal_fence_irq_coalesced!(sb)
end

# Dispatches all KMD WDDM wire opcodes `0x0B00..0x0B08` (RFC-0003 HOST-04).
pub def dispatch_wddm_op!(
  opcode: UInt16,
  vm_id: StrView,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  mut shared_res: shres.SharedResourceTable,
  shared_syncs: shres.SharedSyncTable,
  mut scanout: WddmScanoutState,
  mut irq_link: WddmIrqLink,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView],
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_WDDM_CREATE_STANDARD_SURFACE
    Some(handle_wddm_create_standard_surface!(vm_id, mut vk_dev, mut shared_res, mut vram, sb, payload))
  elsif opcode == op.OP_WDDM_PIN_SHARED_SURFACE
    mut r = codec.BinReader.from_bytes(payload)
    gid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(wddm_rc_reply(slab.VK_ERROR_UNKNOWN)) end
    Some(wddm_rc_reply(if shared_res.pin_kmd_ref!(gid) then gpu.VK_SUCCESS else slab.VK_ERROR_UNKNOWN end))
  elsif opcode == op.OP_WDDM_RELEASE_SHARED_SURFACE
    mut r = codec.BinReader.from_bytes(payload)
    gid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(wddm_rc_reply(slab.VK_ERROR_UNKNOWN)) end
    match shared_res.release_kmd_ref!(gid)
      when Some(act)
        if act.owns_vk_image && vk_dev.alive?
          if act.vk_image != 0_u64 then vk_dev.destroy_image!(act.vk_image) end
          if act.vk_memory != 0_u64 then vk_dev.free_memory!(act.vk_memory) end
        end
        if act.mem_size_bytes > 0_u64
          _ = vram.release!(vm_id, act.mem_size_bytes)
          match sb when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv) when None then () end
        end
      when None then ()
    end
    Some(wddm_rc_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_WDDM_SET_SCANOUT_MODE
    Some(handle_wddm_set_scanout_mode!(vm_id, mut vk_dev, mut present_ipc, mut scanout, payload))
  elsif opcode == op.OP_WDDM_PRESENT_PRIMARY
    Some(handle_wddm_present_primary!(vm_id, mut vk_dev, mut present_ipc, shared_res, mut scanout, sb, payload))
  elsif opcode == op.OP_WDDM_SUBMIT_DMA_BATCH
    mut r = codec.BinReader.from_bytes(payload)
    node_ord = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    slot = match r.read_u16! when Ok(v) then v when Err(_) then 0xFFFF_u16 end
    _pad = match r.read_u16! when Ok(v) then v when Err(_) then 0_u16 end
    fence_val = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    host_sem_id = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    target_val = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    # If guest KMD restarted (StartDevice zeroed CL3 completed fence), sync local monotonic tracker cleanly
    match sb
      when Some(sv)
        if node_ord == 1_u32
          if sv.load_kmd_fence_node1_completed == 0_u64 && scanout.engine1_fence > 0_u64
            scanout.engine1_fence = 0_u64
          end
        else
          if sv.load_kmd_fence_completed == 0_u64 && scanout.engine0_fence > 0_u64
            scanout.engine0_fence = 0_u64
          end
        end
      when None then ()
    end
    if vk_dev.alive? && host_sem_id != 0_u64 && target_val > 0_u64
      vk_s = shared_syncs.get_vk_semaphore(host_sem_id)
      if vk_s != 0_u64
        mut sems = Array[UInt64].new; sems.push!(vk_s)
        mut vals = Array[UInt64].new; vals.push!(target_val)
        _ = vk_dev.wait_semaphores!(sems, vals, 0_u32, 25_000_000_u64)
      end
    end
    advance_kmd_fence_and_irq!(node_ord, slot, fence_val, mut scanout, mut irq_link, sb)
    Some(wddm_rc_u64_reply(gpu.VK_SUCCESS, fence_val))
  elsif opcode == op.OP_WDDM_SIGNAL_FENCE
    mut r = codec.BinReader.from_bytes(payload)
    node_ord = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    slot = match r.read_u16! when Ok(v) then v when Err(_) then 0xFFFF_u16 end
    _pad = match r.read_u16! when Ok(v) then v when Err(_) then 0_u16 end
    fence_val = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    advance_kmd_fence_and_irq!(node_ord, slot, fence_val, mut scanout, mut irq_link, sb)
    Some(wddm_rc_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_WDDM_PREEMPT_ENGINE || opcode == op.OP_WDDM_RESET_ENGINE
    mut r = codec.BinReader.from_bytes(payload)
    node_ord = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    fence_val = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    if vk_dev.alive?
      _ = if opcode == op.OP_WDDM_RESET_ENGINE then vk_dev.device_wait_idle! else vk_dev.queue_wait_idle! end
    end
    if opcode == op.OP_WDDM_PREEMPT_ENGINE
      # PreemptionFenceId is in its own namespace (NOT a DMA SubmissionFenceId) —
      # NEVER overwrite CL3 kmd_fence_completed with it; only pulse the KMD IRQ so
      # ddi_interrupt_routine emits DXGK_INTERRUPT_DMA_PREEMPTED cleanly!
      _ = irq_link.signal_fence_irq_coalesced!(sb)
    elsif fence_val == 0_u64
      # Explicit KMD StartDevice / boot-epoch fence reset -> zero CL3 & host tracker cleanly
      if node_ord == 1_u32
        scanout.engine1_fence = 0_u64
        match sb when Some(sv) then mut s = sv; s.store_kmd_fence_node1_completed!(0_u64) when None then () end
      else
        scanout.engine0_fence = 0_u64
        match sb when Some(sv) then mut s = sv; s.store_kmd_fence_completed!(0_u64) when None then () end
      end
    else
      advance_kmd_fence_and_irq!(node_ord, 0xFFFF_u16, fence_val, mut scanout, mut irq_link, sb)
    end
    Some(wddm_rc_reply(gpu.VK_SUCCESS))
  else
    None
  end
end

# ============================================================================
# 5. Live Format & Image-Format Property Queries (`HOST-07`, `0x0102`/`0x0103`)
# ============================================================================

pub def dispatch_format_props_op!(
  opcode: UInt16,
  vk_dev: vk_exec.VkExecDevice,
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_VK_GET_FORMAT_PROPS
    mut r = codec.BinReader.from_bytes(payload)
    fmt = match r.read_i32! when Ok(v) then v when Err(_) then return Some(wddm_rc_reply(slab.VK_ERROR_UNKNOWN)) end
    mut lin: UInt64 = 0_u64
    mut opt: UInt64 = 0_u64
    mut buf: UInt64 = 0_u64
    if vk_dev.alive? && vk_dev.phys_dev_raw != 0_u64
      mut fp3 = Array[UInt8].filled(40_u64, 0_u8)
      abi.put_u32!(mut fp3, abi.VK_OFF_STYPE, abi.VK_STYPE_FORMAT_PROPERTIES_3)
      mut fp2 = Array[UInt8].filled(32_u64, 0_u8)
      abi.put_u32!(mut fp2, abi.VK_OFF_STYPE, abi.VK_STYPE_FORMAT_PROPERTIES_2)
      abi.put_u64!(mut fp2, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(fp3.as_mut_ptr))
      trusted(reason: "querying live VkFormatProperties2+3 for OP_VK_GET_FORMAT_PROPS") do
        vkwddmf.vk_get_fmt_props2(ffi.u64_to_ptr(vk_dev.phys_dev_raw), fmt, fp2.as_mut_ptr)
      end
      b2 = fp2.as_bytes
      b3 = fp3.as_bytes
      lin = endian.read_le_u64(b3, 16_u64) | endian.read_le_u32(b2, 16_u64).to_u64
      opt = endian.read_le_u64(b3, 24_u64) | endian.read_le_u32(b2, 20_u64).to_u64
      buf = endian.read_le_u64(b3, 32_u64) | endian.read_le_u32(b2, 24_u64).to_u64
    else
      for i in 0_u64...vk_dev.snapshot_data.format_properties.size.to_u64
        fe = vk_dev.snapshot_data.format_properties[i]
        if fe.format == fmt
          lin = fe.linear_features
          opt = fe.optimal_features
          buf = fe.buffer_features
          break
        end
      end
    end
    mut w = codec.BinWriter.create
    w.write_i32!(gpu.VK_SUCCESS)
    w.write_u64!(lin)
    w.write_u64!(opt)
    w.write_u64!(buf)
    Some(sa.DispatchOutcome.ok_reply(w.to_array))
  elsif opcode == op.OP_VK_GET_IMAGE_FORMAT_PROPS
    mut r = codec.BinReader.from_bytes(payload)
    fmt = match r.read_i32! when Ok(v) then v when Err(_) then return Some(wddm_rc_reply(slab.VK_ERROR_UNKNOWN)) end
    img_type = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
    tiling = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    usage = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    flags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    mut out_buf = Array[UInt8].filled(32_u64, 0_u8)
    mut rc = slab.VK_ERROR_UNKNOWN
    if vk_dev.alive? && vk_dev.phys_dev_raw != 0_u64
      rc = trusted(reason: "querying live VkImageFormatProperties for OP_VK_GET_IMAGE_FORMAT_PROPS") do
        vkwddmf.vk_get_img_fmt_props(ffi.u64_to_ptr(vk_dev.phys_dev_raw), fmt, img_type, tiling, usage, flags, out_buf.as_mut_ptr)
      end
    end
    ob = out_buf.as_bytes
    mut w = codec.BinWriter.create
    w.write_i32!(rc)
    w.write_u32!(endian.read_le_u32(ob, 0_u64))
    w.write_u32!(endian.read_le_u32(ob, 4_u64))
    w.write_u32!(endian.read_le_u32(ob, 8_u64))
    w.write_u32!(endian.read_le_u32(ob, 12_u64))
    w.write_u32!(endian.read_le_u32(ob, 16_u64))
    w.write_u32!(endian.read_le_u32(ob, 20_u64))
    w.write_u64!(endian.read_le_u64(ob, 24_u64))
    Some(sa.DispatchOutcome.ok_reply(w.to_array))
  else
    None
  end
end
