# Helios Vulkan ICD — Live WSI Swapchain (OP_WSI_* + Real Host Images & Acquire Fence Signaling)
# Owns:    vkCreate/DestroySwapchainKHR, vkGetSwapchainImagesKHR, vkAcquireNextImage[2]KHR, vkQueuePresentKHR
# Flow:    cdylib_vk -> cdylib_vk_wsi -> cdylib_vk_state -> helios_proto.present -> helios-host session_wsi
# Failure: returns standard VkResult error codes; falls back to offline handles when disconnected
# Debug:   HELIOS_DEBUG=wsi,rpc (signals real host acquire fences/semaphores via OP_VK_QUEUE_SUBMIT2)

module HeliosVkIcdCdylibWsi

import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.codec as pcodec
import helios_proto.handle as ph
import helios_proto.present as pp
import shadow_core as sc
import vk_session as vks
import vk_struct_offsets as vko
import cdylib_vk_state as st

const MAX_SWAPCHAINS: Int64 = 8
const MAX_SC_IMAGES: Int64 = 4
const VK_IMG_USAGE_WSI_EXTRA: UInt32 = 0x11_u32 # TRANSFER_SRC | COLOR_ATTACHMENT

static mut G_SC_HANDLES: FixedArray[UInt64, 8] = FixedArray.filled(0_u64)
static mut G_SC_IMG_CNTS: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
static mut G_SC_NEXT_IDX: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
static mut G_SC_IMGS: FixedArray[UInt64, 32] = FixedArray.filled(0_u64)
static mut G_SC_MEMS: FixedArray[UInt64, 32] = FixedArray.filled(0_u64)

def find_sc_slot(sc_h: UInt64) -> Int64
  return -1 if sc_h == 0_u64
  trusted(reason: "search 8-slot live WSI swapchain table") do
    for i in 0...MAX_SWAPCHAINS
      return i if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_SC_HANDLES), i * 8)) == sc_h
    end
    -1
  end
end

def alloc_sc_slot -> Int64
  trusted(reason: "allocate free WSI swapchain slot") do
    for i in 0...MAX_SWAPCHAINS
      return i if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_SC_HANDLES), i * 8)) == 0_u64
    end
    -1
  end
end

def create_and_bind_wsi_image_locked!(w: UInt32, h: UInt32, fmt: UInt32, usage: UInt32) -> (UInt64, UInt64)
  dev_ctx = st.dev_ctx_id
  return (st.next_obj_handle, 0_u64) if !st.live_connected?
  ireq = vks.encode_create_image_ext_req(w, h, fmt, usage | VK_IMG_USAGE_WSI_EXTRA, 1_u32, 1_u32, 1_u32, 1_u32, 1_u32, 0_u32)
  mut img_h: UInt64 = 0_u64
  match st.live_call_rpc!(op.OP_VK_CREATE_IMAGE, dev_ctx, ireq.as_bytes)
    when Ok(rep) then
      match vks.decode_u64_handle_resp(rep.as_bytes)
        when Ok(rh) then img_h = rh
        when Err(_) then
      end
    when Err(_) then
  end
  return (st.next_obj_handle, 0_u64) if img_h == 0_u64
  mut alloc_sz: UInt64 = w.to_u64 * h.to_u64 * 4_u64
  mut mt_bits: UInt32 = 1_u32
  match st.live_call_rpc!(op.OP_VK_GET_IMAGE_MEM_REQS, dev_ctx, vks.encode_destroy_handle_req(img_h).as_bytes)
    when Ok(rep) then
      match vks.decode_raw_mem_reqs_resp(rep.as_bytes)
        when Ok(mr) then
          if mr.size > 0_u64 then alloc_sz = mr.size end
          if mr.memory_type_bits != 0_u32 then mt_bits = mr.memory_type_bits end
        when Err(_) then
      end
    when Err(_) then
  end
  mut mt_idx: UInt32 = 0_u32
  for bi in 0_u32...32_u32
    if (mt_bits & (1_u32 << bi)) != 0_u32
      mt_idx = bi
      break
    end
  end
  mem_h = match ph.HeliosHandle.pack(ph.HandleType::DeviceMemory, st.dev_slot_u8, 1_u16, st.next_mem_slot!)
    when Some(hh) then hh.raw
    when None     then st.next_obj_handle
  end
  mreq = vks.encode_allocate_memory_req(mem_h, alloc_sz, mt_idx, 0_u32, 0_u64, 0_u64)
  _ = st.live_call_rpc!(op.OP_VK_ALLOCATE_MEMORY, dev_ctx, mreq.as_bytes)
  breq = vks.encode_bind_image_memory_req(img_h, mem_h, 0_u64)
  _ = st.live_send_async!(op.OP_VK_BIND_IMAGE_MEMORY2, dev_ctx, breq.as_bytes)
  st.record_img_slot!(img_h, alloc_sz, 4096_u64, mt_bits, w, h, fmt)
  (img_h, mem_h)
end

def signal_acquire_sync_locked!(sem_h: UInt64, fence_h: UInt64)
  return if !st.live_connected? || (sem_h == 0_u64 && fence_h == 0_u64)
  mut bw = pcodec.BinWriter.with_capacity(64_u64)
  bw.write_u32!(0_u32) # qf_idx
  bw.write_u32!(0_u32) # q_idx
  bw.write_u64!(fence_h)
  bw.write_u64!(0_u64) # fence_epoch
  bw.write_u32!(0_u32) # wait_cnt
  if sem_h != 0_u64
    bw.write_u32!(1_u32) # sig_cnt
    bw.write_u64!(sem_h)
    bw.write_u64!(0_u64)
    bw.write_u64!(0xFFFF_u64)
  else
    bw.write_u32!(0_u32)
  end
  bw.write_u32!(0_u32) # cs_cnt = 0 (empty submit that signals fence + semaphore on real host queue!)
  _ = st.live_call_rpc!(op.OP_VK_QUEUE_SUBMIT2, st.dev_ctx_id, bw.buf.as_bytes)
end

#[extern_c(no_unwind)]
def live_vk_create_swapchain_khr(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_sc: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_sc)
  st.acquire_lock!
  mut img_cnt: UInt32 = 2_u32
  mut fmt: UInt32 = vko.VK_FORMAT_B8G8R8A8_UNORM
  mut w: UInt32 = 1280_u32
  mut h: UInt32 = 720_u32
  mut usage: UInt32 = 0x10_u32
  if !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    mc = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SC_CI_OFF_MIN_IMG_CNT))
    img_cnt = if mc < 2_u32 then 2_u32 elsif mc > 4_u32 then 4_u32 else mc end
    f = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SC_CI_OFF_FORMAT))
    if f != 0_u32 then fmt = f end
    cw = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SC_CI_OFF_EXTENT_W))
    ch = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SC_CI_OFF_EXTENT_H))
    if cw > 0_u32 then w = cw end
    if ch > 0_u32 then h = ch end
    u = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SC_CI_OFF_USAGE))
    if u != 0_u32 then usage = u end
  end
  slot = alloc_sc_slot
  if slot < 0
    st.release_lock!
    return sc.VK_ERROR_OUT_OF_HOST_MEMORY
  end
  mut handles = Array[ph.HeliosHandle].with_capacity(img_cnt.to_size)
  for i in 0...img_cnt.to_i64
    (ih, mh) = create_and_bind_wsi_image_locked!(w, h, fmt, usage)
    trusted(reason: "store swapchain image & memory handles") do
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_SC_IMGS), (slot * MAX_SC_IMAGES + i) * 8), ih)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_SC_MEMS), (slot * MAX_SC_IMAGES + i) * 8), mh)
    end
    handles.push!(ph.HeliosHandle.from_raw(ih))
  end
  mut sc_h: UInt64 = 0_u64
  if st.live_connected?
    req = pp.WsiCreateSwapchainReq.new(
      swapchain_handle: ph.HeliosHandle.from_raw(0_u64),
      old_swapchain: ph.HeliosHandle.from_raw(0_u64),
      image_handles: handles,
      width: w,
      height: h,
      vk_format: fmt.to_i32,
      image_usage: usage | VK_IMG_USAGE_WSI_EXTRA,
      present_mode_vk: 2_i32,
      helios_present_mode: pp.PresentMode::ReadbackStream,
      view_formats: Array[Int32].new,
      allow_direct_export: true
    )
    mut bw = pcodec.BinWriter.with_capacity(64_u64)
    req.encode(mut bw)
    match st.live_call_rpc!(op.OP_WSI_CREATE_SWAPCHAIN, st.dev_ctx_id, bw.buf.as_bytes)
      when Ok(rep) then
        mut br = pcodec.BinReader.from_bytes(rep.as_bytes)
        match pp.WsiCreateSwapchainResp.decode(mut br)
          when Ok(_) then
            match br.read_u64!
              when Ok(rh) then sc_h = rh
              when Err(_) then
            end
          when Err(_) then
        end
      when Err(_) then
    end
  end
  if sc_h == 0_u64 then sc_h = st.next_obj_handle end
  trusted(reason: "record active swapchain slot") do
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_SC_HANDLES), slot * 8), sc_h)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SC_IMG_CNTS), slot * 4), img_cnt)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SC_NEXT_IDX), slot * 4), 0_u32)
  end
  Mem.volatile_write_u64(p_sc, sc_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_swapchain_khr(_dev: RawPtr, sc_h: UInt64, _p_alloc: RawPtr)
  return if sc_h == 0_u64
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if st.live_connected?
    req = pp.WsiDestroySwapchainReq.new(swapchain_handle: ph.HeliosHandle.from_raw(sc_h))
    mut bw = pcodec.BinWriter.with_capacity(16_u64)
    req.encode(mut bw)
    _ = st.live_send_async!(op.OP_WSI_DESTROY_SWAPCHAIN, dev_ctx, bw.buf.as_bytes)
  end
  slot = find_sc_slot(sc_h)
  if slot >= 0
    cnt = trusted(reason: "read swapchain image count") do Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SC_IMG_CNTS), slot * 4)) end
    for i in 0...cnt.to_i64
      ih = trusted(reason: "read swapchain image handle") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_SC_IMGS), (slot * MAX_SC_IMAGES + i) * 8)) end
      mh = trusted(reason: "read swapchain memory handle") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_SC_MEMS), (slot * MAX_SC_IMAGES + i) * 8)) end
      if dev_ctx != 0_u64 && ih != 0_u64 then _ = st.live_send_async!(op.OP_VK_DESTROY_IMAGE, dev_ctx, vks.encode_destroy_handle_req(ih).as_bytes) end
      if dev_ctx != 0_u64 && mh != 0_u64 then _ = st.live_send_async!(op.OP_VK_FREE_MEMORY, dev_ctx, vks.encode_destroy_handle_req(mh).as_bytes) end
    end
    trusted(reason: "clear destroyed swapchain slot") do
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_SC_HANDLES), slot * 8), 0_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SC_IMG_CNTS), slot * 4), 0_u32)
    end
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_get_swapchain_images_khr(_dev: RawPtr, sc_h: UInt64, p_cnt: RawPtr, p_imgs: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  st.acquire_lock!
  slot = find_sc_slot(sc_h)
  total: UInt32 = if slot >= 0
    trusted(reason: "read swapchain image count") do Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SC_IMG_CNTS), slot * 4)) end
  else
    2_u32
  end
  if Ffi.null?(p_imgs)
    Mem.volatile_write_u32(p_cnt, total)
    st.release_lock!
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_cnt)
  to_w = if cap < total then cap else total end
  for i in 0...to_w.to_i64
    ih = if slot >= 0
      trusted(reason: "read swapchain image handle") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_SC_IMGS), (slot * MAX_SC_IMAGES + i) * 8)) end
    else
      0x9000_u64 + i.to_u64
    end
    Mem.volatile_write_u64(Ffi.ptr_add(p_imgs, i * 8), ih)
  end
  Mem.volatile_write_u32(p_cnt, to_w)
  st.release_lock!
  if to_w < total then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_acquire_next_image_khr(_dev: RawPtr, sc_h: UInt64, _timeout: UInt64, sem_h: UInt64, fence_h: UInt64, p_idx: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_idx)
  st.acquire_lock!
  slot = find_sc_slot(sc_h)
  mut idx: UInt32 = 0_u32
  if slot >= 0
    cnt = trusted(reason: "read swapchain image count") do Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SC_IMG_CNTS), slot * 4)) end
    cur = trusted(reason: "read swapchain next index") do Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SC_NEXT_IDX), slot * 4)) end
    eff_cnt = if cnt == 0_u32 then 1_u32 else cnt end
    idx = cur % eff_cnt
    trusted(reason: "advance swapchain next index") do
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SC_NEXT_IDX), slot * 4), (idx + 1_u32) % eff_cnt)
    end
  else
    idx = st.next_swapchain_idx!
  end
  signal_acquire_sync_locked!(sem_h, fence_h)
  Mem.volatile_write_u32(p_idx, idx)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_acquire_next_image2_khr(dev: RawPtr, p_info: RawPtr, p_idx: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_info) || Ffi.null?(p_idx)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  sc_h = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_ACQ2_OFF_SWAPCHAIN))
  sem_h = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_ACQ2_OFF_SEMAPHORE))
  fence_h = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_ACQ2_OFF_FENCE))
  live_vk_acquire_next_image_khr(dev, sc_h, 0xFFFFFFFFFFFFFFFF_u64, sem_h, fence_h, p_idx)
end

#[extern_c(no_unwind)]
def live_vk_queue_present_khr(queue: RawPtr, p_info: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_info)
  st.acquire_lock!
  qf_idx = st.queue_family_from_ptr(queue)
  q_idx = st.queue_index_from_ptr(queue)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  w_cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_PRESENT_OFF_WAIT_CNT))
  p_wsems_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_PRESENT_OFF_PWAIT_SEMS))
  sc_cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_PRESENT_OFF_SC_CNT))
  p_scs_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_PRESENT_OFF_PSCS))
  p_idxs_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_PRESENT_OFF_PINDICES))
  p_res_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_PRESENT_OFF_PRESULTS))
  if st.live_connected? && w_cnt > 0_u32 && p_wsems_u64 != 0_u64
    # Consume binary wait semaphores cleanly on the target host queue before OP_WSI_PRESENT
    safe_w = if w_cnt > 8_u32 then 8_u32 else w_cnt end
    mut sbw = pcodec.BinWriter.with_capacity(64_u64 + safe_w.to_u64 * 24_u64)
    sbw.write_u32!(qf_idx); sbw.write_u32!(q_idx)
    sbw.write_u64!(0_u64); sbw.write_u64!(0_u64)
    sbw.write_u32!(safe_w)
    pw = trusted(reason: "read VkPresentInfoKHR.pWaitSemaphores") do ffi.u64_to_ptr(p_wsems_u64) end
    for wi in 0...safe_w.to_i64
      sbw.write_u64!(Mem.volatile_read_u64(Ffi.ptr_add(pw, wi * 8)))
      sbw.write_u64!(0_u64)
      sbw.write_u64!(0xFFFF_u64)
    end
    sbw.write_u32!(0_u32); sbw.write_u32!(0_u32)
    _ = st.live_call_rpc!(op.OP_VK_QUEUE_SUBMIT2, st.dev_ctx_id, sbw.buf.as_bytes)
  end
  mut overall_rc: Int32 = sc.VK_SUCCESS
  if st.live_connected? && sc_cnt > 0_u32 && p_scs_u64 != 0_u64 && p_idxs_u64 != 0_u64
    p_scs = trusted(reason: "read VkPresentInfoKHR.pSwapchains") do ffi.u64_to_ptr(p_scs_u64) end
    p_idxs = trusted(reason: "read VkPresentInfoKHR.pImageIndices") do ffi.u64_to_ptr(p_idxs_u64) end
    safe_sc = if sc_cnt > 8_u32 then 8_u32 else sc_cnt end
    for si in 0...safe_sc.to_i64
      sc_h = Mem.volatile_read_u64(Ffi.ptr_add(p_scs, si * 8))
      img_idx = Mem.volatile_read_u32(Ffi.ptr_add(p_idxs, si * 4))
      preq = pp.WsiPresentReq.new(
        swapchain_handle: ph.HeliosHandle.from_raw(sc_h),
        queue_family_index: qf_idx,
        queue_index: q_idx,
        image_index: img_idx,
        mode: pp.PresentMode::ReadbackStream,
        flags: 0_u16,
        present_id: 0_u64,
        guest_submit_ns: 0_u64,
        readback_buffer_handle: ph.HeliosHandle.from_raw(0_u64),
        wait_semaphores: Array[ph.HeliosHandle].new
      )
      mut bw = pcodec.BinWriter.with_capacity(32_u64)
      preq.encode(mut bw)
      mut item_rc: Int32 = sc.VK_SUCCESS
      match st.live_call_rpc!(op.OP_WSI_PRESENT, st.dev_ctx_id, bw.buf.as_bytes)
        when Ok(rep) then
          if rep.size >= 4_u64
            mut br = pcodec.BinReader.from_bytes(rep.as_bytes)
            match br.read_i32!
              when Ok(rc_v) then item_rc = rc_v
              when Err(_)   then
            end
          end
        when Err(_) then item_rc = sc.VK_ERROR_DEVICE_LOST
      end
      if item_rc != sc.VK_SUCCESS && overall_rc == sc.VK_SUCCESS then overall_rc = item_rc end
      if p_res_u64 != 0_u64
        trusted(reason: "write VkResult to VkPresentInfoKHR.pResults[i]") do
          Mem.volatile_write_u32(Ffi.ptr_add(ffi.u64_to_ptr(p_res_u64), si * 4), item_rc.to_u32)
        end
      end
    end
  end
  st.release_lock!
  overall_rc
end

pub def resolve_wsi_proc(p_name: RawPtr) -> RawPtr
  if st.cstr_eq?(p_name, "vkCreateSwapchainKHR") then return Ffi.ptr_add(live_vk_create_swapchain_khr, 0)
  elsif st.cstr_eq?(p_name, "vkDestroySwapchainKHR") then return Ffi.ptr_add(live_vk_destroy_swapchain_khr, 0)
  elsif st.cstr_eq?(p_name, "vkGetSwapchainImagesKHR") then return Ffi.ptr_add(live_vk_get_swapchain_images_khr, 0)
  elsif st.cstr_eq?(p_name, "vkAcquireNextImageKHR") then return Ffi.ptr_add(live_vk_acquire_next_image_khr, 0)
  elsif st.cstr_eq?(p_name, "vkAcquireNextImage2KHR") then return Ffi.ptr_add(live_vk_acquire_next_image2_khr, 0)
  elsif st.cstr_eq?(p_name, "vkQueuePresentKHR") then return Ffi.ptr_add(live_vk_queue_present_khr, 0)
  end
  Ffi.null
end
