# Helios Host — WSI Swapchain & Zero-Copy DirectPresent HPRS Dispatchers
# Owns:    OP_WSI_CREATE_SWAPCHAIN, OP_WSI_DESTROY_SWAPCHAIN, OP_WSI_PRESENT, linear VRAM surface export (SCM_RIGHTS)
# Flow:    session -> session_wsi -> vk_exec + present_ipc + WsiSyncSlotPool
# Failure: falls back cleanly from DirectPresent to PCIe readback if HPRS socket or external_memory_fd export is unavailable
# Debug:   HELIOS_DEBUG=wsi traces swapchain DirectPresent export, HPRS PresentSlot ACKs, and readback fallbacks

module HeliosHostSessionWsi

import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.present as present
import helios_proto.debug_trace as dt
import helios_shm.layout as shm_layout
import slab as slab
import present_ipc as pipc
import vk_exec as vk_exec
import session_auth as sa
import session_resources as res

def clear_context_exported_surface!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice)
  return if contexts[ctx_idx].wsi_export_buf == 0_u64 && contexts[ctx_idx].wsi_export_mem == 0_u64
  if vk_dev.alive?
    vk_dev.destroy_exported_linear_surface!(contexts[ctx_idx].wsi_export_buf, contexts[ctx_idx].wsi_export_mem)
  end
  contexts[ctx_idx].wsi_export_buf = 0_u64
  contexts[ctx_idx].wsi_export_mem = 0_u64
  contexts[ctx_idx].wsi_export_surface_id = 0_u64
end

def try_export_direct_present_surface!(
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  surface_id: UInt64,
  width: UInt32,
  height: UInt32,
  vk_format: Int32,
  debug_mask: UInt32
) -> Bool
  return false if !vk_dev.alive? || !vk_dev.supports_external_memory_fd? || width < 1_u32 || height < 1_u32
  clear_context_exported_surface!(mut contexts, ctx_idx, mut vk_dev)
  bpp_exp = pipc.vk_format_bpp(vk_format)
  match vk_dev.create_exported_linear_surface!(width, height, bpp_exp)
    when Ok(exp)
      mut magic: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
      magic[0] = present.HELIOS_PRESENT_MAGIC_0
      magic[1] = present.HELIOS_PRESENT_MAGIC_1
      magic[2] = present.HELIOS_PRESENT_MAGIC_2
      magic[3] = present.HELIOS_PRESENT_MAGIC_3
      mut vm_id_fixed: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
      vn = if vm_id.size < 63 then vm_id.size else 63 end
      for vi in 0...vn
        vm_id_fixed[vi] = vm_id.byte_at(vi)
      end
      pad3: FixedArray[UInt8, 3] = FixedArray.filled(0_u8)
      reg_msg = shm_layout.RegisterSwapchainImage.new(
        magic: magic,
        msg_type: present.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
        flags: present.REG_FLAG_OPAQUE_FD | present.REG_FLAG_HAS_DEVICE_UUID,
        vm_id_hash: contexts[ctx_idx].context_id,
        vm_id: vm_id_fixed,
        surface_id: surface_id,
        image_index: 0_u32,
        width: width,
        height: height,
        vk_format: vk_format,
        drm_fourcc: pipc.vk_format_to_drm_fourcc(vk_format),
        _pad_fourcc: 0_u32,
        drm_modifier: 0_u64,
        stride: exp.stride,
        plane_count: 1_u8,
        _pad_stride: pad3,
        offset: 0_u64,
        allocation_size: exp.allocation_size,
        memory_type_index: exp.memory_type_index,
        gpu_index: vk_dev.gpu_index,
        device_uuid: vk_dev.device_uuid
      )
      send_res = present_ipc.send_register_swapchain_image!(reg_msg, exp.fd)
      pipc.close_exported_fd!(exp.fd)
      match send_res
        when Ok(_)
          contexts[ctx_idx].wsi_export_buf = exp.buf
          contexts[ctx_idx].wsi_export_mem = exp.mem
          contexts[ctx_idx].wsi_export_surface_id = surface_id
          dt.trace_category_line(debug_mask, dt.TRACE_WSI, "helios-host/wsi", "direct-present", "exported linear VRAM surface #{surface_id} (#{width}x#{height})")
          true
        when Err(_)
          vk_dev.destroy_exported_linear_surface!(exp.buf, exp.mem)
          false
      end
    when Err(rc)
      dt.trace_category_line(debug_mask, dt.TRACE_WSI, "helios-host/wsi", "direct-present", "export skipped: #{dt.vk_result_name(rc)}")
      false
  end
end

def dispatch_wsi_create_swapchain!(
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  mut wsi_pool: pipc.WsiSyncSlotPool,
  has_shm_heap: Bool,
  debug_mask: UInt32,
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  req = match present.WsiCreateSwapchainReq.decode(mut r)
    when Ok(v)  then v
    when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed WsiCreateSwapchainReq")
  end
  sync_pair = match wsi_pool.alloc_pair!
    when Some(p) then p
    when None    then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_OUT_OF_HOST_MEMORY, op.HeliosErrorCode::HandleCapExceeded, "WSI sync slot pool exhausted")
  end
  surface_id = wsi_pool.alloc_surface_id!
  req_mode_u32 = present.present_mode_to_u8(req.helios_present_mode).to_u32
  eff_code = pipc.effective_present_mode_code(req_mode_u32, present_ipc.connected?, has_shm_heap)
  eff_mode = match present.present_mode_from_u8(eff_code.to_u8)
    when Ok(m)  then m
    when Err(_) then present.PresentMode::ReadbackStream
  end
  img_cnt = req.image_handles.size.to_u32
  if req.image_handles.size > 0_u64
    match contexts[ctx_idx].images.get_clone(req.image_handles[0])
      when Ok(im)
        if im.vk_handle != 0_u64 then contexts[ctx_idx].wsi_vk_image = im.vk_handle end
      when Err(_) then ()
    end
  end
  direct_exported = if eff_code == 0_u32
    try_export_direct_present_surface!(vm_id, mut contexts, ctx_idx, mut vk_dev, mut present_ipc, surface_id, req.width, req.height, req.vk_format, debug_mask)
  else
    false
  end
  entry = pipc.HostSwapchainEntry.create(surface_id, req.width, req.height, req.vk_format, img_cnt, eff_mode, sync_pair)
  match contexts[ctx_idx].swapchains.insert!(take entry)
    when Ok(h)
      resp = present.WsiCreateSwapchainResp.new(
        vk_result: 0_i32,
        timeline_sync_slot: sync_pair.acquire_slot,
        present_id_sync_slot: sync_pair.present_slot,
        image_count: img_cnt,
        direct_present_capable: eff_code == 0_u32 || direct_exported
      )
      mut w = codec.BinWriter.create
      resp.encode(mut w)
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      clear_context_exported_surface!(mut contexts, ctx_idx, mut vk_dev)
      _ = wsi_pool.free_pair!(sync_pair)
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "swapchain handle cap exceeded")
  end
end

def dispatch_wsi_destroy_swapchain!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  mut wsi_pool: pipc.WsiSyncSlotPool,
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  req = match present.WsiDestroySwapchainReq.decode(mut r)
    when Ok(v)  then v
    when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed WsiDestroySwapchainReq")
  end
  match contexts[ctx_idx].swapchains.remove!(req.swapchain_handle)
    when Ok(entry)
      if present_ipc.connected?
        _ = present_ipc.send_unregister_surface!(present.unregister_surface_new(0_u16, contexts[ctx_idx].context_id, entry.surface_id))
      end
      clear_context_exported_surface!(mut contexts, ctx_idx, mut vk_dev)
      _ = wsi_pool.free_pair!(pipc.WsiSyncPair.new(acquire_slot: entry.acquire_sync_slot, present_slot: entry.present_sync_slot))
      contexts[ctx_idx].wsi_vk_image = 0_u64
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e)
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid swapchain handle")
  end
end

def dispatch_wsi_present!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  req = match present.WsiPresentReq.decode(mut r)
    when Ok(v)  then v
    when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed WsiPresentReq")
  end
  mut entry = match contexts[ctx_idx].swapchains.get_clone(req.swapchain_handle)
    when Ok(e)  then e
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid swapchain handle")
  end
  pid = if req.present_id > 0_u64 then req.present_id else entry.alloc_present_id! end
  entry.last_completed_present_id = pid
  surface_id = entry.surface_id
  w_px = entry.width
  h_px = entry.height
  bpp = pipc.vk_format_bpp(entry.vk_format)
  stride = w_px * bpp
  _ = contexts[ctx_idx].swapchains.replace!(req.swapchain_handle, take entry)

  want_direct = match req.mode when present.PresentMode::DirectZeroCopy then true when _ then false end
  mut direct_present_acked = false
  if want_direct && present_ipc.connected?
    exp_buf = contexts[ctx_idx].wsi_export_buf
    if vk_dev.alive? && contexts[ctx_idx].wsi_vk_image != 0_u64 && exp_buf != 0_u64
      _ = vk_dev.copy_image_to_exported_surface!(contexts[ctx_idx].wsi_vk_image, exp_buf, w_px, h_px, vk_exec.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    end
    slot_msg = present.present_slot_new(0_u16, contexts[ctx_idx].context_id, surface_id, 0_u32, 0_u64, pid, pid, 0_u64)
    match present_ipc.send_present_slot!(slot_msg)
      when Ok(ack_opt)
        match ack_opt
          when Some(ack)
            if ack.status == present.PRESENT_ACK_STATUS_OK && exp_buf != 0_u64
              direct_present_acked = true
            elsif ack.status == present.PRESENT_ACK_STATUS_SURFACE_NOT_FOUND
              contexts[ctx_idx].wsi_export_surface_id = 0_u64
            end
          when None then ()
        end
      when Err(_) then ()
    end
  end

  mut pixels = Array[UInt8].new
  if !direct_present_acked && vk_dev.alive? && contexts[ctx_idx].wsi_vk_image != 0_u64
    match vk_dev.readback_image_rgba!(contexts[ctx_idx].wsi_vk_image, w_px, h_px, bpp, vk_exec.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
      when Ok(px) then pixels = take px
      when Err(_) then ()
    end
  end

  resp = present.WsiPresentResp.new(
    vk_result: 0_i32,
    width: w_px,
    height: h_px,
    stride: stride,
    stream_pixels: take pixels,
    pixel_encoding: present.PIXEL_ENCODING_RAW,
    dirty_y_start: 0_u32,
    dirty_y_end: if h_px > 0_u32 then h_px else 0_u32 end,
    shm_payload_len: 0_u32
  )
  mut w = codec.BinWriter.create
  _ = resp.encode(mut w)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

# Forwards `OP_WSI_SET_CURSOR` over HPRS `present_ipc.send_set_cursor!` (`HOST-07`).
pub def forward_wsi_set_cursor!(
  ctx_id: UInt64,
  mut present_ipc: pipc.PresentIpcClient,
  payload: Bytes
) -> Int32
  return gpu.VK_SUCCESS if payload.size == 0_u64
  mut r = codec.BinReader.from_bytes(payload)
  req = match present.WsiSetCursorReq.decode(mut r)
    when Ok(v)  then v
    when Err(_) then return slab.VK_ERROR_UNKNOWN
  end
  if req.visible
    return slab.VK_ERROR_UNKNOWN if !present.cursor_dims_valid?(req.width, req.height)
    return slab.VK_ERROR_UNKNOWN if req.rgba.size != present.cursor_rgba_byte_len(req.width.to_u64, req.height.to_u64)
  end
  if present_ipc.connected?
    flags = if req.visible then present.CURSOR_FLAG_VISIBLE else 0_u16 end
    hdr = present.set_cursor_header_new(flags, ctx_id, req.swapchain_handle.raw, req.width, req.height, req.hotspot_x, req.hotspot_y)
    _ = present_ipc.send_set_cursor!(hdr, req.rgba.as_bytes)
  end
  gpu.VK_SUCCESS
end

# Dispatches all `OP_WSI_*` swapchain/present operations.
pub def dispatch_wsi_op!(
  opcode: UInt16,
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  mut wsi_pool: pipc.WsiSyncSlotPool,
  has_shm_heap: Bool,
  debug_mask: UInt32,
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_WSI_CREATE_SWAPCHAIN
    Some(dispatch_wsi_create_swapchain!(vm_id, mut contexts, ctx_idx, mut vk_dev, mut present_ipc, mut wsi_pool, has_shm_heap, debug_mask, payload))
  elsif opcode == op.OP_WSI_DESTROY_SWAPCHAIN
    Some(dispatch_wsi_destroy_swapchain!(mut contexts, ctx_idx, mut vk_dev, mut present_ipc, mut wsi_pool, payload))
  elsif opcode == op.OP_WSI_PRESENT
    Some(dispatch_wsi_present!(mut contexts, ctx_idx, mut vk_dev, mut present_ipc, payload))
  elsif opcode == op.OP_WSI_SET_CURSOR
    rc = forward_wsi_set_cursor!(contexts[ctx_idx].context_id, mut present_ipc, payload)
    mut w = codec.BinWriter.create; w.write_i32!(rc)
    Some(sa.DispatchOutcome.ok_reply(w.to_array))
  else
    None
  end
end
