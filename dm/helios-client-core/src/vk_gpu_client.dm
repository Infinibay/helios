# Helios Client Core — Reusable Freestanding `VkGpuClient` over `WinShmTransport` (`no_alloc`)
# Owns:    Canonical DXVK 2.6+ (`dxvk_proto_mode`) Vulkan 1.3 RPC client shared by helios_{umd11,ogl,umd12}
# Flow:    helios_{umd11,ogl,umd12} -> VkGpuClient -> WinShmTransport -> helios-host -> Physical RTX GPU
# Failure: returns negative VkResult on any transport/host/GPU error; zero CRT, zero heap leaks
# Debug:   Verified end-to-end against live helios-host RTX A5000 (gradient triangle draw + GPU readback)

module HeliosClientVkGpuClient
no_alloc

import helios_proto.handle as ph
import win_heap as wheap
import win_shm_transport as tr
import vk_wire_client as vkw
import blake3_fs as b3
import vk_gpu_wire as wire

pub const VK_GPU_DEFAULT_MAX_SPINS: UInt32 = 5000_u32
pub const VK_GPU_SCRATCH_REQ_CAP: UInt64 = 65536_u64
pub const VK_GPU_SCRATCH_RESP_CAP: UInt64 = 32768_u64
pub const VK_GPU_SYNC_BLK_SIZE: UInt64 = 64_u64

pub struct VkGpuClient
  tr: tr.WinShmTransport
  halloc: vkw.ClientHandleAllocator
  inst_ctx_id: UInt64
  dev_ctx_id: UInt64
  device_h: UInt64
  device_slot: UInt8
  initialized: Bool
  coherent_shm_active: Bool
  bda_active: Bool
  shm_slab_size: UInt64
  shm_slab_count: UInt32
  mem_type_count: UInt32
  mem_type_props: FixedArray[UInt32, 32]
  rpc_max_spins: UInt32
  sync_blk_ptr: RawPtr
end

impl VkGpuClient
  pub def create(transport: tr.WinShmTransport, device_slot: UInt8) -> VkGpuClient
    eff_slot = if device_slot == 0_u8 then 1_u8 else device_slot end
    mut props: FixedArray[UInt32, 32] = FixedArray.filled(0_u32)
    props[0] = wire.VK_MEM_PROP_DEVICE_LOCAL
    props[1] = wire.VK_MEM_PROP_HOST_VISIBLE | wire.VK_MEM_PROP_HOST_COHERENT
    VkGpuClient.new(
      tr: transport,
      halloc: vkw.ClientHandleAllocator.create(eff_slot),
      inst_ctx_id: 0_u64, dev_ctx_id: 0_u64, device_h: 0_u64, device_slot: eff_slot,
      initialized: false, coherent_shm_active: false, bda_active: false,
      shm_slab_size: 0_u64, shm_slab_count: 0_u32,
      mem_type_count: 2_u32, mem_type_props: props,
      rpc_max_spins: VK_GPU_DEFAULT_MAX_SPINS,
      sync_blk_ptr: Ffi.null
    )
  end

  pub def alive? -> Bool = @initialized && @dev_ctx_id != 0_u64
  pub def context_id -> UInt64 = @dev_ctx_id

  # Allocates a unique 64-bit HeliosHandle; atomic across value-copied clients once initialized.
  pub def alloc_handle!(type_tag: UInt8) -> UInt64
    if !Ffi.null?(@sync_blk_ptr)
      slot_addr = trusted(reason: "atomic handle slot address in 64B sync block") do
        wheap.fs_ptr_to_u64(@sync_blk_ptr) + 8_u64
      end
      mut cur = Atomic.load_i32_relaxed(slot_addr)
      while true
        eff = if cur <= 0_i32 then 1_i32 else cur end
        nxt = if eff >= 0x7FFF_FFFE_i32 then 1_i32 else eff + 1_i32 end
        if Atomic.cas_i32(slot_addr, cur, nxt)
          return (type_tag.to_u64 << 56_u64) | (@device_slot.to_u64 << 48_u64) | (1_u64 << 32_u64) | eff.to_u32.to_u64
        end
        cur = Atomic.load_i32_relaxed(slot_addr)
      end
    end
    @halloc.alloc!(type_tag).raw
  end

  pub def set_rpc_max_spins!(spins: UInt32)
    @rpc_max_spins = if spins < 64_u32 then 64_u32 else spins end
  end

  # Selects the best host memory type index matching `type_bits` and `required_props`.
  pub def find_memory_type(type_bits: UInt32, required_props: UInt32) -> Option[UInt32]
    n = if @mem_type_count > 32_u32 then 32_u32 else @mem_type_count end
    for i in 0_u32...n
      if (type_bits & (1_u32 << i)) != 0_u32 && (@mem_type_props[i.to_i64] & required_props) == required_props
        return Some(i)
      end
    end
    None
  end

  pub def find_device_local_mt(type_bits: UInt32) -> UInt32
    match find_memory_type(type_bits, wire.VK_MEM_PROP_DEVICE_LOCAL)
      when Some(i) then i
      when None
        for b in 0_u32...32_u32
          return b if (type_bits & (1_u32 << b)) != 0_u32
        end
        0_u32
    end
  end

  pub def find_host_visible_mt(type_bits: UInt32) -> UInt32
    match find_memory_type(type_bits, wire.VK_MEM_PROP_HOST_VISIBLE | wire.VK_MEM_PROP_HOST_COHERENT | wire.VK_MEM_PROP_HOST_CACHED)
      when Some(i) then i
      when None
        match find_memory_type(type_bits, wire.VK_MEM_PROP_HOST_VISIBLE | wire.VK_MEM_PROP_HOST_COHERENT)
          when Some(j) then j
          when None
            match find_memory_type(type_bits, wire.VK_MEM_PROP_HOST_VISIBLE)
              when Some(k) then k
              when None    then 0_u32
            end
        end
    end
  end

  def call_vk_rc!(opcode: UInt16, req_ptr: RawPtr, req_len: UInt64) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    mut resp: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    mut rlen: UInt64 = 0_u64
    tr_rc = trusted(reason: "synchronous DXVK RPC expecting 4B VkResultResp") do
      @tr.call_rpc_sync!(opcode, @dev_ctx_id, req_ptr, req_len, Mem.addr_of(resp), 16_u64, @rpc_max_spins, mut rlen)
    end
    return wire.VK_ERROR_DEVICE_LOST if tr_rc != tr.SHM_TR_OK || rlen < 4_u64
    trusted(reason: "decode i32 VkResult from reply") do Mem.volatile_read_u32(Mem.addr_of(resp)).to_i32 end
  end

  def call_vk_rc_2part!(opcode: UInt16, hdr_ptr: RawPtr, hdr_len: UInt64, body_ptr: RawPtr, body_len: UInt64) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    mut resp: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    mut rlen: UInt64 = 0_u64
    tr_rc = trusted(reason: "2-part synchronous DXVK RPC expecting 4B VkResultResp") do
      @tr.call_rpc_sync_2part!(opcode, @dev_ctx_id, hdr_ptr, hdr_len, body_ptr, body_len, Mem.addr_of(resp), 16_u64, @rpc_max_spins, mut rlen)
    end
    return wire.VK_ERROR_DEVICE_LOST if tr_rc != tr.SHM_TR_OK || rlen < 4_u64
    trusted(reason: "decode i32 VkResult from 2-part reply") do Mem.volatile_read_u32(Mem.addr_of(resp)).to_i32 end
  end

  def destroy_handle_u64!(opcode: UInt16, h: UInt64) -> Int32
    return wire.VK_SUCCESS if h == 0_u64
    mut req: FixedArray[UInt64, 1] = FixedArray.filled(h)
    trusted(reason: "send 8B handle destroy RPC") do call_vk_rc!(opcode, Mem.addr_of(req), 8_u64) end
  end

  # ---- 1. Session Lifecycle (`OP_CTRL_CREATE_CONTEXT 0x0004` -> `OP_VK_CREATE_DEVICE 0x0105`) ----

  pub def init_vk_session!(app_tag: UInt32) -> Int32
    return wire.VK_SUCCESS if @initialized
    # Allocate 64B cache-line-aligned shared atomic sync block:
    #   +0 (i32): fallback rpc_lock (wired automatically if caller left rpc_lock_addr == 0)
    #   +8 (i32): atomic handle slot counter (prevents handle collisions across value copies)
    mut alloc_sync_here = false
    mut own_lock_wired = false
    if Ffi.null?(@sync_blk_ptr)
      @sync_blk_ptr = trusted(reason: "alloc 64B freestanding atomic sync block") do
        wheap.win_heap_alloc_zeroed(VK_GPU_SYNC_BLK_SIZE, 64_u64)
      end
      return wire.VK_ERROR_OUT_OF_HOST_MEMORY if Ffi.null?(@sync_blk_ptr)
      alloc_sync_here = true
      trusted(reason: "init atomic handle slot counter to 1") do
        Atomic.store_i32_release(wheap.fs_ptr_to_u64(@sync_blk_ptr) + 8_u64, 1_i32)
      end
    end
    if @tr.rpc_lock_addr == 0_u64
      sync_va = trusted(reason: "wire fallback rpc_lock_addr from sync block") do
        wheap.fs_ptr_to_u64(@sync_blk_ptr)
      end
      @tr.set_rpc_lock_addr!(sync_va)
      own_lock_wired = true
    end
    resp_buf = trusted(reason: "alloc temporary 32 KiB CreateContext reply buffer") do
      wheap.win_heap_alloc_zeroed(VK_GPU_SCRATCH_RESP_CAP, 64_u64)
    end
    if Ffi.null?(resp_buf)
      if own_lock_wired then @tr.set_rpc_lock_addr!(0_u64) end
      if alloc_sync_here
        trusted(reason: "free sync block on OOM") do wheap.win_heap_free(@sync_blk_ptr, VK_GPU_SYNC_BLK_SIZE, 64_u64) end
        @sync_blk_ptr = Ffi.null
      end
      return wire.VK_ERROR_OUT_OF_HOST_MEMORY
    end

    # Step 1: OP_CTRL_CREATE_CONTEXT (0x0004) with ctx_id = 0
    mut c_buf: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    mut cw = trusted(reason: "init WireBuf for CreateContextReq") do wire.WireBuf.create(Mem.addr_of(c_buf), 32_u64) end
    cw.write_u32!(10_u32) # "helios-umd"
    cw.write_u8!(104_u8); cw.write_u8!(101_u8); cw.write_u8!(108_u8); cw.write_u8!(105_u8); cw.write_u8!(111_u8)
    cw.write_u8!(115_u8); cw.write_u8!(45_u8); cw.write_u8!(117_u8); cw.write_u8!(109_u8); cw.write_u8!(100_u8)
    cw.write_u32!(wire.VK_API_VERSION_1_3)
    mut rlen: UInt64 = 0_u64
    rc0 = trusted(reason: "call OP_CTRL_CREATE_CONTEXT") do
      @tr.call_rpc_sync!(wire.OP_CTRL_CREATE_CONTEXT, 0_u64, Mem.addr_of(c_buf), cw.byte_len, resp_buf, VK_GPU_SCRATCH_RESP_CAP, @rpc_max_spins, mut rlen)
    end
    mut inst_cid: UInt64 = 0_u64
    mut mt_cnt: UInt32 = 2_u32
    mut mt_props = @mem_type_props
    parsed = if rc0 == tr.SHM_TR_OK
      trusted(reason: "parse inst_ctx_id and memory types from CreateContextResp") do
        wire.parse_create_context_reply(resp_buf, rlen, mut inst_cid, mut mt_cnt, mut mt_props)
      end
    else
      false
    end
    if !parsed || inst_cid == 0_u64 || inst_cid > 0x00FF_FFFF_FFFF_FFFF_u64
      trusted(reason: "free temp reply buffer on CreateContext failure") do wheap.win_heap_free(resp_buf, VK_GPU_SCRATCH_RESP_CAP, 64_u64) end
      if own_lock_wired then @tr.set_rpc_lock_addr!(0_u64) end
      if alloc_sync_here
        trusted(reason: "free sync block on CreateContext failure") do wheap.win_heap_free(@sync_blk_ptr, VK_GPU_SYNC_BLK_SIZE, 64_u64) end
        @sync_blk_ptr = Ffi.null
      end
      return wire.VK_ERROR_INITIALIZATION_FAILED
    end
    @inst_ctx_id = inst_cid
    @mem_type_count = mt_cnt
    @mem_type_props = mt_props

    # Step 2: OP_VK_CREATE_DEVICE (0x0105) -> enables `dxvk_proto_mode = true` on host!
    @device_h = alloc_handle!(ph.HANDLE_TYPE_DEVICE)
    @dev_ctx_id = wire.dxvk_device_context_id(@inst_ctx_id, @device_slot)
    _ = app_tag
    mut d_buf: FixedArray[UInt8, 48] = FixedArray.filled(0_u8)
    mut dw = trusted(reason: "init WireBuf for CreateDeviceReq") do wire.WireBuf.create(Mem.addr_of(d_buf), 48_u64) end
    dw.write_u64!(@device_h)
    dw.write_u32!(0_u32) # physical_device_index
    dw.write_u32!(0_u32) # enabled_extensions len
    dw.write_u32!(1_u32); dw.write_u32!(0_u32); dw.write_u32!(1_u32) # 1 queue family (qfi=0, qcnt=1)
    dw.write_bool!(true) # request_bda
    mut d_rlen: UInt64 = 0_u64
    rc1 = trusted(reason: "call OP_VK_CREATE_DEVICE (0x0105)") do
      @tr.call_rpc_sync!(wire.OP_VK_CREATE_DEVICE, @dev_ctx_id, Mem.addr_of(d_buf), dw.byte_len, resp_buf, 64_u64, @rpc_max_spins, mut d_rlen)
    end
    mut dev_rc = wire.VK_ERROR_INITIALIZATION_FAILED
    if rc1 == tr.SHM_TR_OK && d_rlen >= 18_u64
      vk_rc = trusted(reason: "read CreateDeviceResp vk_result") do Mem.volatile_read_u32(resp_buf).to_i32 end
      dev_rc = vk_rc
      if vk_rc == wire.VK_SUCCESS
        @coherent_shm_active = trusted(reason: "read CreateDeviceResp coh_active") do Mem.volatile_read_u8(Ffi.ptr_add(resp_buf, 4)) != 0_u8 end
        @shm_slab_size = trusted(reason: "read CreateDeviceResp slab_size") do Mem.volatile_read_u64(Ffi.ptr_add(resp_buf, 5)) end
        @shm_slab_count = trusted(reason: "read CreateDeviceResp slab_count") do Mem.volatile_read_u32(Ffi.ptr_add(resp_buf, 13)) end
        @bda_active = trusted(reason: "read CreateDeviceResp bda_active") do Mem.volatile_read_u8(Ffi.ptr_add(resp_buf, 17)) != 0_u8 end
        @tr.set_context_id!(@dev_ctx_id.to_u32)
        @initialized = true
      end
    end
    trusted(reason: "free temporary CreateContext/CreateDevice reply buffer") do
      wheap.win_heap_free(resp_buf, VK_GPU_SCRATCH_RESP_CAP, 64_u64)
    end
    if dev_rc != wire.VK_SUCCESS
      # Clean up the already-created host instance context so failed CreateDevice never leaks it!
      if @inst_ctx_id != 0_u64
        mut c_resp: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
        mut c_rlen: UInt64 = 0_u64
        _ = trusted(reason: "destroy leaked host instance context on CreateDevice failure") do
          @tr.call_rpc_sync!(wire.OP_CTRL_DESTROY_CONTEXT, @inst_ctx_id, Ffi.null, 0_u64, Mem.addr_of(c_resp), 16_u64, @rpc_max_spins, mut c_rlen)
        end
      end
      @inst_ctx_id = 0_u64
      @dev_ctx_id = 0_u64
      @device_h = 0_u64
      if own_lock_wired then @tr.set_rpc_lock_addr!(0_u64) end
      if alloc_sync_here
        trusted(reason: "free sync block on CreateDevice failure") do wheap.win_heap_free(@sync_blk_ptr, VK_GPU_SYNC_BLK_SIZE, 64_u64) end
        @sync_blk_ptr = Ffi.null
      end
    end
    dev_rc
  end

  pub def destroy_vk_session! -> Int32
    if @initialized || @dev_ctx_id != 0_u64 || @inst_ctx_id != 0_u64
      mut resp: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
      mut rlen: UInt64 = 0_u64
      if @dev_ctx_id != 0_u64
        _ = trusted(reason: "destroy Vulkan device context") do
          @tr.call_rpc_sync!(wire.OP_VK_DESTROY_DEVICE, @dev_ctx_id, Ffi.null, 0_u64, Mem.addr_of(resp), 16_u64, @rpc_max_spins, mut rlen)
        end
      end
      if @inst_ctx_id != 0_u64
        _ = trusted(reason: "destroy Vulkan instance context") do
          @tr.call_rpc_sync!(wire.OP_CTRL_DESTROY_CONTEXT, @inst_ctx_id, Ffi.null, 0_u64, Mem.addr_of(resp), 16_u64, @rpc_max_spins, mut rlen)
        end
      end
      @initialized = false
      @dev_ctx_id = 0_u64
      @inst_ctx_id = 0_u64
    end
    if !Ffi.null?(@sync_blk_ptr)
      sync_va = trusted(reason: "check if rpc_lock_addr points to sync_blk_ptr") do
        wheap.fs_ptr_to_u64(@sync_blk_ptr)
      end
      if @tr.rpc_lock_addr == sync_va
        @tr.set_rpc_lock_addr!(0_u64)
      end
      trusted(reason: "free 64B atomic sync block") do
        wheap.win_heap_free(@sync_blk_ptr, VK_GPU_SYNC_BLK_SIZE, 64_u64)
      end
      @sync_blk_ptr = Ffi.null
    end
    wire.VK_SUCCESS
  end

  # ---- 2. Buffers & Device Memory ----

  pub def create_buffer!(size: UInt64, usage: UInt32, flags: UInt32, mut out_buf_h: UInt64) -> Int32
    h = alloc_handle!(ph.HANDLE_TYPE_BUFFER)
    mut buf: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode CreateBuffer(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 32_u64) end
    w.write_u64!(h); w.write_u32!(flags); w.write_u64!(size); w.write_u32!(usage); w.write_u32!(0_u32); w.write_u32!(0_u32)
    rc = trusted(reason: "call OP_VK_CREATE_BUFFER") do call_vk_rc!(wire.OP_VK_CREATE_BUFFER, Mem.addr_of(buf), w.byte_len) end
    if rc == wire.VK_SUCCESS then out_buf_h = h end
    rc
  end

  pub def destroy_buffer!(buf_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_BUFFER, buf_h)

  pub def create_buffer_view!(buf_h: UInt64, vk_format: Int32, offset: UInt64, range: UInt64, mut out_bv_h: UInt64) -> Int32
    h = alloc_handle!(ph.HANDLE_TYPE_BUFFER_VIEW)
    mut buf: FixedArray[UInt8, 40] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode CreateBufferView(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 40_u64) end
    w.write_u64!(h); w.write_u32!(0_u32); w.write_u64!(buf_h); w.write_i32!(vk_format); w.write_u64!(offset); w.write_u64!(range)
    rc = trusted(reason: "call OP_VK_CREATE_BUFFER_VIEW") do call_vk_rc!(wire.OP_VK_CREATE_BUFFER_VIEW, Mem.addr_of(buf), w.byte_len) end
    if rc == wire.VK_SUCCESS then out_bv_h = h end
    rc
  end

  pub def destroy_buffer_view!(bv_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_BUFFER_VIEW, bv_h)

  pub def get_buffer_mem_reqs!(buf_h: UInt64, mut out_reqs: wire.VkMemReqs) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    mut req: FixedArray[UInt64, 1] = FixedArray.filled(buf_h)
    mut resp: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    mut rlen: UInt64 = 0_u64
    tr_rc = trusted(reason: "call OP_VK_GET_BUFFER_MEM_REQS") do
      @tr.call_rpc_sync!(wire.OP_VK_GET_BUFFER_MEM_REQS, @dev_ctx_id, Mem.addr_of(req), 8_u64, Mem.addr_of(resp), 32_u64, @rpc_max_spins, mut rlen)
    end
    return wire.VK_ERROR_DEVICE_LOST if tr_rc != tr.SHM_TR_OK || rlen < 24_u64
    rp = Mem.addr_of(resp)
    vrc = trusted(reason: "decode GetBufferMemReqs reply") do Mem.volatile_read_u32(rp).to_i32 end
    sz = trusted(reason: "decode GetBufferMemReqs size") do Mem.volatile_read_u64(Ffi.ptr_add(rp, 4)) end
    al = trusted(reason: "decode GetBufferMemReqs align") do Mem.volatile_read_u64(Ffi.ptr_add(rp, 12)) end
    mt = trusted(reason: "decode GetBufferMemReqs type_bits") do Mem.volatile_read_u32(Ffi.ptr_add(rp, 20)) end
    out_reqs = wire.VkMemReqs.new(vk_result: vrc, size: sz, alignment: al, memory_type_bits: mt)
    vrc
  end

  pub def allocate_memory!(
    size: UInt64, mem_type_idx: UInt32, alloc_flags: UInt32,
    dedicated_img: UInt64, dedicated_buf: UInt64, mut out_mem_h: UInt64
  ) -> Int32
    h = alloc_handle!(ph.HANDLE_TYPE_DEVICE_MEMORY)
    mut buf: FixedArray[UInt8, 40] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode AllocateMemory(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 40_u64) end
    w.write_u64!(h); w.write_u64!(size); w.write_u32!(mem_type_idx); w.write_u32!(alloc_flags)
    w.write_u64!(dedicated_img); w.write_u64!(dedicated_buf)
    rc = trusted(reason: "call OP_VK_ALLOCATE_MEMORY") do call_vk_rc!(wire.OP_VK_ALLOCATE_MEMORY, Mem.addr_of(buf), w.byte_len) end
    if rc == wire.VK_SUCCESS then out_mem_h = h end
    rc
  end

  pub def free_memory!(mem_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_FREE_MEMORY, mem_h)

  pub def bind_buffer_memory2!(buf_h: UInt64, mem_h: UInt64, offset: UInt64) -> Int32
    mut buf: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode BindBufferMemory2(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 32_u64) end
    w.write_u32!(1_u32); w.write_u64!(buf_h); w.write_u64!(mem_h); w.write_u64!(offset)
    trusted(reason: "call OP_VK_BIND_BUFFER_MEMORY2") do call_vk_rc!(wire.OP_VK_BIND_BUFFER_MEMORY2, Mem.addr_of(buf), w.byte_len) end
  end

  trusted def write_memory_range_chunk!(mem_h: UInt64, offset: UInt64, data_ptr: RawPtr, data_len: UInt64) -> Int32
    mut hdr = vkw.encode_write_memory_range_hdr(mem_h, offset, data_len.to_u32)
    call_vk_rc_2part!(wire.OP_VK_WRITE_MEMORY_RANGE, Mem.addr_of(hdr), 20_u64, data_ptr, data_len)
  end

  pub trusted def write_memory_range!(mem_h: UInt64, offset: UInt64, data_ptr: RawPtr, data_len: UInt64) -> Int32
    return wire.VK_SUCCESS if data_len == 0_u64
    return wire.VK_ERROR_UNKNOWN if Ffi.null?(data_ptr) || data_len > 67108800_u64
    max_chunk = wire.safe_shm_io_chunk_bytes(@tr.g2h_cap, 20_u64)
    if data_len <= max_chunk
      return write_memory_range_chunk!(mem_h, offset, data_ptr, data_len)
    end
    mut pos: UInt64 = 0_u64
    mut rc = wire.VK_SUCCESS
    while pos < data_len
      chunk = wire.shm_io_chunk_step(data_len - pos, max_chunk)
      rc = write_memory_range_chunk!(mem_h, offset + pos, Ffi.ptr_add(data_ptr, pos.to_i64), chunk)
      break if rc != wire.VK_SUCCESS
      pos += chunk
    end
    rc
  end

  trusted def read_memory_range_chunk!(mem_h: UInt64, offset: UInt64, out_ptr: RawPtr, byte_len: UInt64) -> Int32
    mut req = vkw.encode_read_memory_range_req(mem_h, offset, byte_len)
    need_cap = wire.read_memory_icd_reply_bytes(byte_len)
    mut stack_rbuf: FixedArray[UInt8, 2048] = FixedArray.filled(0_u8)
    use_heap = need_cap > 2048_u64
    rbuf = if use_heap then wheap.win_heap_alloc(need_cap, 64_u64) else Mem.addr_of(stack_rbuf) end
    return wire.VK_ERROR_OUT_OF_HOST_MEMORY if Ffi.null?(rbuf)
    mut rlen: UInt64 = 0_u64
    tr_rc = @tr.call_rpc_sync!(wire.OP_VK_READ_MEMORY_RANGE, @dev_ctx_id, Mem.addr_of(req), 24_u64, rbuf, need_cap, @rpc_max_spins, mut rlen)
    mut res_rc = wire.VK_ERROR_DEVICE_LOST
    if tr_rc == tr.SHM_TR_OK && rlen >= 8_u64
      vrc = Mem.volatile_read_u32(rbuf).to_i32
      dlen = Mem.volatile_read_u32(Ffi.ptr_add(rbuf, 4)).to_u64
      res_rc = vrc
      if vrc == wire.VK_SUCCESS && rlen >= 8_u64 + dlen
        copy_n = if dlen <= byte_len then dlen else byte_len end
        if copy_n > 0_u64 then wheap.fs_copy_bytes!(out_ptr, Ffi.ptr_add(rbuf, 8), copy_n) end
      end
    end
    if use_heap then wheap.win_heap_free(rbuf, need_cap, 64_u64) end
    res_rc
  end

  pub trusted def read_memory_range!(mem_h: UInt64, offset: UInt64, out_ptr: RawPtr, byte_len: UInt64) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    return wire.VK_SUCCESS if byte_len == 0_u64
    return wire.VK_ERROR_UNKNOWN if Ffi.null?(out_ptr) || byte_len > 67108856_u64
    max_chunk = wire.safe_shm_io_chunk_bytes(@tr.h2g_cap, 8_u64)
    if byte_len <= max_chunk
      return read_memory_range_chunk!(mem_h, offset, out_ptr, byte_len)
    end
    mut pos: UInt64 = 0_u64
    mut rc = wire.VK_SUCCESS
    while pos < byte_len
      chunk = wire.shm_io_chunk_step(byte_len - pos, max_chunk)
      rc = read_memory_range_chunk!(mem_h, offset + pos, Ffi.ptr_add(out_ptr, pos.to_i64), chunk)
      break if rc != wire.VK_SUCCESS
      pos += chunk
    end
    rc
  end

  # ---- 3. Images, ImageViews, Samplers & Shared Surfaces (0x0160..0x0162) ----

  pub def create_image!(
    flags: UInt32, image_type: Int32, vk_format: Int32,
    width: UInt32, height: UInt32, depth: UInt32, mip_levels: UInt32, array_layers: UInt32,
    samples: UInt32, tiling: Int32, usage: UInt32, initial_layout: Int32, mut out_img_h: UInt64
  ) -> Int32
    h = alloc_handle!(ph.HANDLE_TYPE_IMAGE)
    mut buf: FixedArray[UInt8, 80] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode CreateImage(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 80_u64) end
    wire.encode_create_image!(mut w, h, flags, image_type, vk_format, width, height, depth, mip_levels, array_layers, samples, tiling, usage, initial_layout)
    rc = trusted(reason: "call OP_VK_CREATE_IMAGE") do call_vk_rc!(wire.OP_VK_CREATE_IMAGE, Mem.addr_of(buf), w.byte_len) end
    if rc == wire.VK_SUCCESS then out_img_h = h end
    rc
  end

  pub def destroy_image!(img_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_IMAGE, img_h)

  pub def get_image_mem_reqs!(img_h: UInt64, mut out_reqs: wire.VkMemReqs) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    mut req: FixedArray[UInt64, 1] = FixedArray.filled(img_h)
    mut resp: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    mut rlen: UInt64 = 0_u64
    tr_rc = trusted(reason: "call OP_VK_GET_IMAGE_MEM_REQS") do
      @tr.call_rpc_sync!(wire.OP_VK_GET_IMAGE_MEM_REQS, @dev_ctx_id, Mem.addr_of(req), 8_u64, Mem.addr_of(resp), 32_u64, @rpc_max_spins, mut rlen)
    end
    return wire.VK_ERROR_DEVICE_LOST if tr_rc != tr.SHM_TR_OK || rlen < 24_u64
    rp = Mem.addr_of(resp)
    vrc = trusted(reason: "decode GetImageMemReqs rc") do Mem.volatile_read_u32(rp).to_i32 end
    sz = trusted(reason: "decode GetImageMemReqs size") do Mem.volatile_read_u64(Ffi.ptr_add(rp, 4)) end
    al = trusted(reason: "decode GetImageMemReqs align") do Mem.volatile_read_u64(Ffi.ptr_add(rp, 12)) end
    mt = trusted(reason: "decode GetImageMemReqs type_bits") do Mem.volatile_read_u32(Ffi.ptr_add(rp, 20)) end
    out_reqs = wire.VkMemReqs.new(vk_result: vrc, size: sz, alignment: al, memory_type_bits: mt)
    vrc
  end

  pub def bind_image_memory2!(img_h: UInt64, mem_h: UInt64, offset: UInt64) -> Int32
    mut buf: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode BindImageMemory2(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 32_u64) end
    w.write_u32!(1_u32); w.write_u64!(img_h); w.write_u64!(mem_h); w.write_u64!(offset)
    trusted(reason: "call OP_VK_BIND_IMAGE_MEMORY2") do call_vk_rc!(wire.OP_VK_BIND_IMAGE_MEMORY2, Mem.addr_of(buf), w.byte_len) end
  end

  pub def create_image_view_swizzled!(
    img_h: UInt64, view_type: Int32, vk_format: Int32,
    swz_r: Int32, swz_g: Int32, swz_b: Int32, swz_a: Int32,
    aspect_mask: UInt32, base_mip: UInt32, level_count: UInt32, base_layer: UInt32, layer_count: UInt32,
    mut out_view_h: UInt64
  ) -> Int32
    h = alloc_handle!(ph.HANDLE_TYPE_IMAGE_VIEW)
    mut buf: FixedArray[UInt8, 80] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode CreateImageView(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 80_u64) end
    w.write_u64!(h); w.write_u32!(0_u32); w.write_u64!(img_h); w.write_i32!(view_type); w.write_i32!(vk_format)
    w.write_i32!(swz_r); w.write_i32!(swz_g); w.write_i32!(swz_b); w.write_i32!(swz_a)
    w.write_u32!(aspect_mask); w.write_u32!(base_mip); w.write_u32!(level_count); w.write_u32!(base_layer); w.write_u32!(layer_count)
    w.write_u32!(0_u32); w.write_u32!(0_u32); w.write_u64!(0_u64)
    rc = trusted(reason: "call OP_VK_CREATE_IMAGE_VIEW") do call_vk_rc!(wire.OP_VK_CREATE_IMAGE_VIEW, Mem.addr_of(buf), w.byte_len) end
    if rc == wire.VK_SUCCESS then out_view_h = h end
    rc
  end

  pub def create_image_view!(
    img_h: UInt64, view_type: Int32, vk_format: Int32, aspect_mask: UInt32,
    base_mip: UInt32, level_count: UInt32, base_layer: UInt32, layer_count: UInt32,
    mut out_view_h: UInt64
  ) -> Int32
    create_image_view_swizzled!(
      img_h, view_type, vk_format, 0_i32, 0_i32, 0_i32, 0_i32,
      aspect_mask, base_mip, level_count, base_layer, layer_count, mut out_view_h
    )
  end

  pub def destroy_image_view!(view_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_IMAGE_VIEW, view_h)

  pub def create_sampler!(
    mag_filter: Int32, min_filter: Int32, mipmap_mode: Int32,
    addr_u: Int32, addr_v: Int32, addr_w: Int32, aniso_enable: Bool, max_aniso_bits: UInt32,
    compare_enable: Bool, compare_op: Int32, min_lod_bits: UInt32, max_lod_bits: UInt32,
    border_color: Int32, mut out_samp_h: UInt64
  ) -> Int32
    h = alloc_handle!(ph.HANDLE_TYPE_SAMPLER)
    mut buf: FixedArray[UInt8, 88] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode CreateSampler(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 88_u64) end
    wire.encode_create_sampler!(mut w, h, mag_filter, min_filter, mipmap_mode, addr_u, addr_v, addr_w, aniso_enable, max_aniso_bits, compare_enable, compare_op, min_lod_bits, max_lod_bits, border_color)
    rc = trusted(reason: "call OP_VK_CREATE_SAMPLER") do call_vk_rc!(wire.OP_VK_CREATE_SAMPLER, Mem.addr_of(buf), w.byte_len) end
    if rc == wire.VK_SUCCESS then out_samp_h = h end
    rc
  end

  pub def destroy_sampler!(samp_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_SAMPLER, samp_h)

  pub def export_shared_surface!(img_h: UInt64, width: UInt32, height: UInt32, vk_format: Int32, usage: UInt32, mut out_global_surf_id: UInt64) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    mut req = vkw.encode_export_shared_surface_req(img_h, width, height, vk_format, usage)
    mut resp: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    mut rlen: UInt64 = 0_u64
    tr_rc = trusted(reason: "call OP_VK_EXPORT_SHARED_SURFACE") do
      @tr.call_rpc_sync!(wire.OP_VK_EXPORT_SHARED_SURFACE, @dev_ctx_id, Mem.addr_of(req), 24_u64, Mem.addr_of(resp), 16_u64, @rpc_max_spins, mut rlen)
    end
    return wire.VK_ERROR_DEVICE_LOST if tr_rc != tr.SHM_TR_OK
    match trusted(reason: "decode SharedIdReply") do vkw.decode_shared_id_reply(Mem.addr_of(resp), rlen) end
      when Some(rep)
        if rep.vk_result == wire.VK_SUCCESS then out_global_surf_id = rep.global_id end
        rep.vk_result
      when None then wire.VK_ERROR_UNKNOWN
    end
  end

  pub def import_shared_surface!(global_surf_id: UInt64, mut out_img_h: UInt64, mut out_info: vkw.SharedSurfaceImportInfo) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    h = alloc_handle!(ph.HANDLE_TYPE_IMAGE)
    mut req = vkw.encode_import_shared_surface_req(h, global_surf_id)
    mut resp: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
    mut rlen: UInt64 = 0_u64
    tr_rc = trusted(reason: "call OP_VK_IMPORT_SHARED_SURFACE") do
      @tr.call_rpc_sync!(wire.OP_VK_IMPORT_SHARED_SURFACE, @dev_ctx_id, Mem.addr_of(req), 16_u64, Mem.addr_of(resp), 24_u64, @rpc_max_spins, mut rlen)
    end
    return wire.VK_ERROR_DEVICE_LOST if tr_rc != tr.SHM_TR_OK
    match trusted(reason: "decode SharedSurfaceImportInfo") do vkw.decode_import_shared_surface_resp(Mem.addr_of(resp), rlen) end
      when Some(info)
        out_info = info
        if info.vk_result == wire.VK_SUCCESS then out_img_h = h end
        info.vk_result
      when None then wire.VK_ERROR_UNKNOWN
    end
  end

  pub def sync_shared_surface!(global_surf_id: UInt64, sem_h: UInt64, target_val: UInt64) -> Int32
    mut req = vkw.encode_sync_shared_surface_req(global_surf_id, sem_h, target_val)
    trusted(reason: "call OP_VK_SYNC_SHARED_SURFACE") do call_vk_rc!(wire.OP_VK_SYNC_SHARED_SURFACE, Mem.addr_of(req), 24_u64) end
  end

  # ---- 4. Shaders (BLAKE3 CAS 0x0181 -> 0x0180), Descriptors & Pipelines ----

  pub trusted def create_shader_module_cached!(spirv_ptr: RawPtr, spirv_len: UInt64, mut out_shader_h: UInt64) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    return wire.VK_ERROR_UNKNOWN if Ffi.null?(spirv_ptr) || spirv_len < 20_u64 || (spirv_len % 4_u64) != 0_u64
    h = alloc_handle!(ph.HANDLE_TYPE_SHADER_MODULE)
    digest = b3.blake3_hash_ptr(spirv_ptr, spirv_len)
    mut hash_req = vkw.encode_create_shader_by_hash_req(h, digest)
    rc_cas = call_vk_rc!(wire.OP_VK_CREATE_SHADER_MODULE_BY_HASH, Mem.addr_of(hash_req), 40_u64)
    if rc_cas == wire.VK_SUCCESS
      out_shader_h = h
      return wire.VK_SUCCESS
    end
    # CAS miss -> upload full SPIR-V via 2-part RPC (`u64 h | blake3[32] | u32 len` + `spirv[len]`)
    mut hdr: FixedArray[UInt8, 44] = FixedArray.filled(0_u8)
    mut hw = wire.WireBuf.create(Mem.addr_of(hdr), 44_u64)
    hw.write_u64!(h)
    for i in 0...32
      hw.write_u8!(digest[i])
    end
    hw.write_u32!(spirv_len.to_u32)
    rc_up = call_vk_rc_2part!(wire.OP_VK_CREATE_SHADER_MODULE, Mem.addr_of(hdr), 44_u64, spirv_ptr, spirv_len)
    if rc_up == wire.VK_SUCCESS then out_shader_h = h end
    rc_up
  end

  pub def destroy_shader_module!(shader_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_SHADER_MODULE, shader_h)

  pub trusted def create_desc_set_layout!(flags: UInt32, bindings_ptr: RawPtr, binding_count: UInt32, mut out_dsl_h: UInt64) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    return wire.VK_ERROR_UNKNOWN if binding_count > 64_u32 || (binding_count > 0_u32 && Ffi.null?(bindings_ptr))
    h = alloc_handle!(ph.HANDLE_TYPE_DESCRIPTOR_SET_LAYOUT)
    mut buf: FixedArray[UInt8, 1600] = FixedArray.filled(0_u8)
    mut w = wire.WireBuf.create(Mem.addr_of(buf), 1600_u64)
    w.write_u64!(h); w.write_u32!(flags); w.write_u32!(binding_count)
    for i in 0_u32...binding_count
      off = (i.to_u64 * 16_u64).to_i64
      w.write_u32!(Mem.volatile_read_u32(Ffi.ptr_add(bindings_ptr, off)))
      w.write_i32!(Mem.volatile_read_u32(Ffi.ptr_add(bindings_ptr, off + 4)).to_i32)
      w.write_u32!(Mem.volatile_read_u32(Ffi.ptr_add(bindings_ptr, off + 8)))
      w.write_u32!(Mem.volatile_read_u32(Ffi.ptr_add(bindings_ptr, off + 12)))
      w.write_u32!(0_u32); w.write_u32!(0_u32) # binding_flags=0, imm_samplers_len=0
    end
    w.write_u32!(0_u32) # mutable_descriptor_type_lists len=0
    return wire.VK_ERROR_OUT_OF_HOST_MEMORY if !w.ok?
    rc = call_vk_rc!(wire.OP_VK_CREATE_DESC_SET_LAYOUT, Mem.addr_of(buf), w.byte_len)
    if rc == wire.VK_SUCCESS then out_dsl_h = h end
    rc
  end

  pub def destroy_desc_set_layout!(dsl_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_DESC_SET_LAYOUT, dsl_h)

  pub trusted def create_desc_pool!(flags: UInt32, max_sets: UInt32, sizes_ptr: RawPtr, size_count: UInt32, mut out_pool_h: UInt64) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    return wire.VK_ERROR_UNKNOWN if size_count > 64_u32 || (size_count > 0_u32 && Ffi.null?(sizes_ptr))
    h = alloc_handle!(ph.HANDLE_TYPE_DESCRIPTOR_POOL)
    mut buf: FixedArray[UInt8, 544] = FixedArray.filled(0_u8)
    mut w = wire.WireBuf.create(Mem.addr_of(buf), 544_u64)
    w.write_u64!(h); w.write_u32!(flags); w.write_u32!(max_sets); w.write_u32!(size_count)
    for i in 0_u32...size_count
      off = (i.to_u64 * 8_u64).to_i64
      w.write_i32!(Mem.volatile_read_u32(Ffi.ptr_add(sizes_ptr, off)).to_i32)
      w.write_u32!(Mem.volatile_read_u32(Ffi.ptr_add(sizes_ptr, off + 4)))
    end
    w.write_u32!(0_u32) # mutable_descriptor_type_lists len=0
    return wire.VK_ERROR_OUT_OF_HOST_MEMORY if !w.ok?
    rc = call_vk_rc!(wire.OP_VK_CREATE_DESC_POOL, Mem.addr_of(buf), w.byte_len)
    if rc == wire.VK_SUCCESS then out_pool_h = h end
    rc
  end

  pub def destroy_desc_pool!(pool_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_DESC_POOL, pool_h)

  pub trusted def allocate_desc_sets!(pool_h: UInt64, dsl_ptr: RawPtr, set_count: UInt32, out_sets_ptr: RawPtr) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    return wire.VK_ERROR_UNKNOWN if set_count == 0_u32 || set_count > 64_u32 || Ffi.null?(dsl_ptr) || Ffi.null?(out_sets_ptr)
    mut buf: FixedArray[UInt8, 1088] = FixedArray.filled(0_u8)
    mut w = wire.WireBuf.create(Mem.addr_of(buf), 1088_u64)
    w.write_u64!(pool_h); w.write_u32!(set_count)
    for i in 0_u32...set_count
      sh = alloc_handle!(ph.HANDLE_TYPE_DESCRIPTOR_SET)
      Mem.volatile_write_u64(Ffi.ptr_add(out_sets_ptr, (i.to_u64 * 8_u64).to_i64), sh)
      w.write_u64!(sh)
    end
    w.write_u32!(set_count)
    for i in 0_u32...set_count
      w.write_u64!(Mem.volatile_read_u64(Ffi.ptr_add(dsl_ptr, (i.to_u64 * 8_u64).to_i64)))
    end
    w.write_u32!(0_u32) # variable_descriptor_counts len=0
    return wire.VK_ERROR_OUT_OF_HOST_MEMORY if !w.ok?
    call_vk_rc!(wire.OP_VK_ALLOCATE_DESC_SETS, Mem.addr_of(buf), w.byte_len)
  end

  pub def allocate_desc_set!(pool_h: UInt64, dsl_h: UInt64, mut out_set_h: UInt64) -> Int32
    mut dsl: FixedArray[UInt64, 1] = FixedArray.filled(dsl_h)
    mut out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    rc = trusted(reason: "allocate single descriptor set") do allocate_desc_sets!(pool_h, Mem.addr_of(dsl), 1_u32, Mem.addr_of(out)) end
    if rc == wire.VK_SUCCESS then out_set_h = out[0] end
    rc
  end

  pub def update_desc_set_buffer!(
    dst_set: UInt64, dst_binding: UInt32, dst_array_elem: UInt32, desc_type: Int32,
    buf_h: UInt64, offset: UInt64, range: UInt64
  ) -> Int32
    mut buf: FixedArray[UInt8, 96] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode UpdateDescriptorSets buffer write") do wire.WireBuf.create(Mem.addr_of(buf), 96_u64) end
    w.write_u32!(1_u32) # 1 write
    w.write_u64!(dst_set); w.write_u32!(dst_binding); w.write_u32!(dst_array_elem); w.write_u32!(1_u32); w.write_i32!(desc_type)
    w.write_u32!(0_u32) # 0 images
    w.write_u32!(1_u32); w.write_u64!(buf_h); w.write_u64!(offset); w.write_u64!(range)
    w.write_u32!(0_u32); w.write_u32!(0_u32); w.write_u32!(0_u32) # tcnt, iub_len, ascnt
    w.write_u32!(0_u32) # 0 copies
    trusted(reason: "call OP_VK_UPDATE_DESC_SETS (buffer)") do call_vk_rc!(wire.OP_VK_UPDATE_DESC_SETS, Mem.addr_of(buf), w.byte_len) end
  end

  pub def update_desc_set_image!(
    dst_set: UInt64, dst_binding: UInt32, dst_array_elem: UInt32, desc_type: Int32,
    sampler_h: UInt64, image_view_h: UInt64, image_layout: Int32
  ) -> Int32
    mut buf: FixedArray[UInt8, 96] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode UpdateDescriptorSets image write") do wire.WireBuf.create(Mem.addr_of(buf), 96_u64) end
    w.write_u32!(1_u32) # 1 write
    w.write_u64!(dst_set); w.write_u32!(dst_binding); w.write_u32!(dst_array_elem); w.write_u32!(1_u32); w.write_i32!(desc_type)
    w.write_u32!(1_u32); w.write_u64!(sampler_h); w.write_u64!(image_view_h); w.write_i32!(image_layout)
    w.write_u32!(0_u32) # 0 buffers
    w.write_u32!(0_u32); w.write_u32!(0_u32); w.write_u32!(0_u32) # tcnt, iub_len, ascnt
    w.write_u32!(0_u32) # 0 copies
    trusted(reason: "call OP_VK_UPDATE_DESC_SETS (image)") do call_vk_rc!(wire.OP_VK_UPDATE_DESC_SETS, Mem.addr_of(buf), w.byte_len) end
  end

  pub def update_desc_set_texel_buf!(
    dst_set: UInt64, dst_binding: UInt32, dst_array_elem: UInt32, desc_type: Int32, bv_h: UInt64
  ) -> Int32
    mut buf: FixedArray[UInt8, 80] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode UpdateDescriptorSets texel buffer view write") do wire.WireBuf.create(Mem.addr_of(buf), 80_u64) end
    w.write_u32!(1_u32) # 1 write
    w.write_u64!(dst_set); w.write_u32!(dst_binding); w.write_u32!(dst_array_elem); w.write_u32!(1_u32); w.write_i32!(desc_type)
    w.write_u32!(0_u32) # 0 images
    w.write_u32!(0_u32) # 0 buffers
    w.write_u32!(1_u32); w.write_u64!(bv_h) # 1 texel buffer view
    w.write_u32!(0_u32); w.write_u32!(0_u32) # iub_len, ascnt
    w.write_u32!(0_u32) # 0 copies
    trusted(reason: "call OP_VK_UPDATE_DESC_SETS (texel buffer)") do call_vk_rc!(wire.OP_VK_UPDATE_DESC_SETS, Mem.addr_of(buf), w.byte_len) end
  end

  pub trusted def update_desc_sets!(req_ptr: RawPtr, req_len: UInt64) -> Int32
    call_vk_rc!(wire.OP_VK_UPDATE_DESC_SETS, req_ptr, req_len)
  end

  pub trusted def create_pipeline_layout!(
    flags: UInt32, set_layouts_ptr: RawPtr, set_layout_count: UInt32,
    push_ranges_ptr: RawPtr, push_range_count: UInt32, mut out_layout_h: UInt64
  ) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    return wire.VK_ERROR_UNKNOWN if set_layout_count > 64_u32 || push_range_count > 64_u32
    h = alloc_handle!(ph.HANDLE_TYPE_PIPELINE_LAYOUT)
    mut buf: FixedArray[UInt8, 1344] = FixedArray.filled(0_u8)
    mut w = wire.WireBuf.create(Mem.addr_of(buf), 1344_u64)
    w.write_u64!(h); w.write_u32!(flags); w.write_u32!(set_layout_count)
    if set_layout_count > 0_u32 && !Ffi.null?(set_layouts_ptr)
      for i in 0_u32...set_layout_count
        w.write_u64!(Mem.volatile_read_u64(Ffi.ptr_add(set_layouts_ptr, (i.to_u64 * 8_u64).to_i64)))
      end
    end
    w.write_u32!(push_range_count)
    if push_range_count > 0_u32 && !Ffi.null?(push_ranges_ptr)
      for i in 0_u32...push_range_count
        off = (i.to_u64 * 12_u64).to_i64
        w.write_u32!(Mem.volatile_read_u32(Ffi.ptr_add(push_ranges_ptr, off)))
        w.write_u32!(Mem.volatile_read_u32(Ffi.ptr_add(push_ranges_ptr, off + 4)))
        w.write_u32!(Mem.volatile_read_u32(Ffi.ptr_add(push_ranges_ptr, off + 8)))
      end
    end
    return wire.VK_ERROR_OUT_OF_HOST_MEMORY if !w.ok?
    rc = call_vk_rc!(wire.OP_VK_CREATE_PIPELINE_LAYOUT, Mem.addr_of(buf), w.byte_len)
    if rc == wire.VK_SUCCESS then out_layout_h = h end
    rc
  end

  pub def destroy_pipeline_layout!(layout_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_PIPELINE_LAYOUT, layout_h)

  pub def create_graphics_pipeline_dyn!(spec: wire.VkGfxPipelineDynSpec, mut out_pipe_h: UInt64) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    h = alloc_handle!(ph.HANDLE_TYPE_PIPELINE)
    mut buf: FixedArray[UInt8, 2048] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode CreateGraphicsPipelines(DXVK dynamic rendering)") do wire.WireBuf.create(Mem.addr_of(buf), 2048_u64) end
    wire.encode_create_gfx_pipeline_dyn!(mut w, h, spec)
    return wire.VK_ERROR_OUT_OF_HOST_MEMORY if !w.ok?
    rc = trusted(reason: "call OP_VK_CREATE_GRAPHICS_PIPELINES") do call_vk_rc!(wire.OP_VK_CREATE_GRAPHICS_PIPELINES, Mem.addr_of(buf), w.byte_len) end
    if rc == wire.VK_SUCCESS then out_pipe_h = h end
    rc
  end

  pub def create_compute_pipeline!(cs_shader_h: UInt64, layout_h: UInt64, mut out_pipe_h: UInt64) -> Int32
    return wire.VK_ERROR_DEVICE_LOST if !@initialized
    h = alloc_handle!(ph.HANDLE_TYPE_PIPELINE)
    mut buf: FixedArray[UInt8, 128] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode CreateComputePipelines(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 128_u64) end
    wire.encode_create_compute_pipeline!(mut w, h, cs_shader_h, layout_h)
    rc = trusted(reason: "call OP_VK_CREATE_COMPUTE_PIPELINES") do call_vk_rc!(wire.OP_VK_CREATE_COMPUTE_PIPELINES, Mem.addr_of(buf), w.byte_len) end
    if rc == wire.VK_SUCCESS then out_pipe_h = h end
    rc
  end

  pub def destroy_pipeline!(pipe_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_PIPELINE, pipe_h)

  # ---- 5. Sync (Fences, Semaphores) & `OP_VK_QUEUE_SUBMIT2` (0x0200) ----

  pub def create_fence!(signaled: Bool, sync_slot: UInt16, mut out_fence_h: UInt64) -> Int32
    h = alloc_handle!(ph.HANDLE_TYPE_FENCE)
    mut buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode CreateFence(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 16_u64) end
    w.write_u64!(h); w.write_bool!(signaled); w.write_u16!(sync_slot)
    rc = trusted(reason: "call OP_VK_CREATE_FENCE") do call_vk_rc!(wire.OP_VK_CREATE_FENCE, Mem.addr_of(buf), w.byte_len) end
    if rc == wire.VK_SUCCESS then out_fence_h = h end
    rc
  end

  pub def destroy_fence!(fence_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_FENCE, fence_h)

  pub trusted def reset_fences!(fences_ptr: RawPtr, fence_count: UInt32) -> Int32
    return wire.VK_SUCCESS if fence_count == 0_u32
    return wire.VK_ERROR_UNKNOWN if fence_count > 64_u32 || Ffi.null?(fences_ptr)
    mut buf: FixedArray[UInt8, 528] = FixedArray.filled(0_u8)
    mut w = wire.WireBuf.create(Mem.addr_of(buf), 528_u64)
    w.write_u32!(fence_count)
    for i in 0_u32...fence_count
      w.write_u64!(Mem.volatile_read_u64(Ffi.ptr_add(fences_ptr, (i.to_u64 * 8_u64).to_i64)))
    end
    call_vk_rc!(wire.OP_VK_RESET_FENCES, Mem.addr_of(buf), w.byte_len)
  end

  pub def reset_fence!(fence_h: UInt64) -> Int32
    mut f: FixedArray[UInt64, 1] = FixedArray.filled(fence_h)
    trusted(reason: "reset single fence") do reset_fences!(Mem.addr_of(f), 1_u32) end
  end

  # Loops over host 25ms clamped wait slices until signaled or timeout expires.
  pub trusted def wait_for_fences!(fences_ptr: RawPtr, fence_count: UInt32, wait_all: Bool, timeout_ns: UInt64) -> Int32
    return wire.VK_SUCCESS if fence_count == 0_u32
    return wire.VK_ERROR_UNKNOWN if fence_count > 64_u32 || Ffi.null?(fences_ptr)
    mut buf: FixedArray[UInt8, 544] = FixedArray.filled(0_u8)
    mut w = wire.WireBuf.create(Mem.addr_of(buf), 544_u64)
    w.write_u32!(fence_count)
    for i in 0_u32...fence_count
      w.write_u64!(Mem.volatile_read_u64(Ffi.ptr_add(fences_ptr, (i.to_u64 * 8_u64).to_i64)))
    end
    w.write_bool!(wait_all)
    w.write_u64!(timeout_ns)
    max_iters = if timeout_ns == 0_u64 then 1_u32 elsif timeout_ns >= 10_000_000_000_u64 then 400_u32 else ((timeout_ns / 25_000_000_u64) + 2_u64).to_u32 end
    mut it: UInt32 = 0_u32
    while it < max_iters
      rc = call_vk_rc!(wire.OP_VK_WAIT_FOR_FENCES, Mem.addr_of(buf), w.byte_len)
      return rc if rc != wire.VK_TIMEOUT
      it += 1_u32
    end
    wire.VK_TIMEOUT
  end

  pub def wait_for_fence!(fence_h: UInt64, timeout_ns: UInt64) -> Int32
    mut f: FixedArray[UInt64, 1] = FixedArray.filled(fence_h)
    trusted(reason: "wait for single fence") do wait_for_fences!(Mem.addr_of(f), 1_u32, true, timeout_ns) end
  end

  pub def create_semaphore!(is_timeline: Bool, initial_val: UInt64, sync_slot: UInt16, mut out_sem_h: UInt64) -> Int32
    h = alloc_handle!(ph.HANDLE_TYPE_SEMAPHORE)
    mut buf: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
    mut w = trusted(reason: "encode CreateSemaphore(DXVK)") do wire.WireBuf.create(Mem.addr_of(buf), 24_u64) end
    w.write_u64!(h); w.write_bool!(is_timeline); w.write_u64!(initial_val); w.write_u16!(sync_slot)
    rc = trusted(reason: "call OP_VK_CREATE_SEMAPHORE") do call_vk_rc!(wire.OP_VK_CREATE_SEMAPHORE, Mem.addr_of(buf), w.byte_len) end
    if rc == wire.VK_SUCCESS then out_sem_h = h end
    rc
  end

  pub def destroy_semaphore!(sem_h: UInt64) -> Int32 = destroy_handle_u64!(wire.OP_VK_DESTROY_SEMAPHORE, sem_h)

  pub trusted def queue_submit2_with_sems!(
    qf_idx: UInt32, q_idx: UInt32, fence_h: UInt64, fence_epoch: UInt64,
    wait_sem: UInt64, wait_val: UInt64, wait_stage: UInt64,
    sig_sem: UInt64, sig_val: UInt64, sig_stage: UInt64,
    hcmd_ptr: RawPtr, hcmd_len: UInt64
  ) -> Int32
    return wire.VK_ERROR_UNKNOWN if Ffi.null?(hcmd_ptr) || hcmd_len < vkw.HCMD_HEADER_SIZE || hcmd_len > 16777216_u64
    mut hdr: FixedArray[UInt8, 96] = FixedArray.filled(0_u8)
    mut w = wire.WireBuf.create(Mem.addr_of(hdr), 96_u64)
    wire.encode_queue_submit2_hdr!(mut w, qf_idx, q_idx, fence_h, fence_epoch, wait_sem, wait_val, wait_stage, sig_sem, sig_val, sig_stage, hcmd_len.to_u32)
    call_vk_rc_2part!(wire.OP_VK_QUEUE_SUBMIT2, Mem.addr_of(hdr), w.byte_len, hcmd_ptr, hcmd_len)
  end

  pub trusted def queue_submit2!(
    qf_idx: UInt32, q_idx: UInt32, fence_h: UInt64, fence_epoch: UInt64,
    hcmd_ptr: RawPtr, hcmd_len: UInt64
  ) -> Int32
    queue_submit2_with_sems!(qf_idx, q_idx, fence_h, fence_epoch, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64, hcmd_ptr, hcmd_len)
  end
end
