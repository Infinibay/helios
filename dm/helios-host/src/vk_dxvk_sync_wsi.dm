# Helios Host — DXVK 2.6+ Sync (Semaphore, Event, QueryPool) & WSI Swapchain Handlers
# Owns:    dxvk_proto_mode dispatch for Semaphores, Events, QueryPools, CalibratedTimestamps, and OP_WSI_* swapchains
# Flow:    session -> vk_dxvk_sync_wsi -> vk_dxvk_ffi / vk_exec / present_ipc / vram_ledger
# Failure: enforces <= 25ms wait slices, strips VK_QUERY_RESULT_WAIT_BIT, rolls back swapchain images on error
# Debug:   HELIOS_DEBUG=wsi traces DXVK swapchain image creation, HPRS DirectPresent, and readback fallback

module HeliosHostVkDxvkSyncWsi

import std.os.time as time
import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.present as present
import helios_proto.debug_trace as dt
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
import session_auth as sa
import session_resources as res
import session_wsi as swsi

def vk_res_reply(rc: Int32) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def log_err(ctx_id: UInt64, label: StrView, rc: Int32, detail: StrView)
  dt.log_error_line(dt.format_vk_error("helios-host/dxvk-sync", ctx_id, label, rc, detail))
end

def dispatch_dxvk_create_semaphore!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, sb: Option[shm_layout.StatusBlockView], payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  sh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  is_tl = match r.read_bool! when Ok(v) then v when Err(_) then false end
  init_v = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  sync_slot = match r.read_u16! when Ok(v) then v when Err(_) then 0xFFFF_u16 end
  mut vk_s: UInt64 = 0_u64
  if vk_dev.alive?
    vk_s = match vk_dev.create_semaphore_typed!(is_tl, init_v)
      when Ok(s) then s
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateSemaphore(DXVK)", rc, "semaphore failed")
        return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.semaphores.put!(sh, vk_s)
  contexts[ctx_idx].dxvk.sem_is_timeline.put!(sh, if is_tl then 1_u64 else 0_u64 end)
  if sync_slot < 480_u16
    contexts[ctx_idx].dxvk.sem_sync_slots.put!(sh, sync_slot.to_u64 + 1_u64)
    if is_tl then dxstate.sb_reset_slot!(sb, sync_slot, init_v) end
  end
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_wait_semaphores!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, sb: Option[shm_layout.StatusBlockView], payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  scnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if scnt > 1024_u32
  mut guest_sems = Array[UInt64].with_capacity(scnt.to_u64)
  mut host_sems = Array[UInt64].with_capacity(scnt.to_u64)
  for _i in 0_u32...scnt
    sh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    guest_sems.push!(sh)
    host_sems.push!(contexts[ctx_idx].dxvk.semaphores.get(sh))
  end
  vcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if vcnt != scnt
  mut vals = Array[UInt64].with_capacity(vcnt.to_u64)
  for _i in 0_u32...vcnt
    vals.push!(match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end)
  end
  raw_to = match r.read_u64! when Ok(v) then v when Err(_) then 1_000_000_000_u64 end
  eff_to = vk_exec.vk_clamp_wait_slice_ns(raw_to)
  mut live_s = Array[UInt64].new
  mut live_v = Array[UInt64].new
  for i in 0_u64...host_sems.size
    if host_sems[i] != 0_u64
      live_s.push!(host_sems[i]); live_v.push!(vals[i])
    end
  end
  if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
  rc = if vk_dev.alive? && live_s.size > 0_u64 then vk_dev.wait_semaphores!(live_s, live_v, flags, eff_to) else gpu.VK_SUCCESS end
  if vk_dev.alive?
    for i in 0_u64...guest_sems.size
      enc_s = contexts[ctx_idx].dxvk.sem_sync_slots.get(guest_sems[i])
      if enc_s > 0_u64 && host_sems[i] != 0_u64
        match vk_dev.get_semaphore_counter_value(host_sems[i])
          when Ok(cur_v) then dxstate.sb_write_slot!(sb, (enc_s - 1_u64).to_u16, cur_v)
          when Err(_)    then ()
        end
      end
    end
  end
  vk_res_reply(rc)
end

def dispatch_dxvk_get_sem_counter(contexts: Array[res.VmContextEntry], ctx_idx: UInt64, vk_dev: vk_exec.VkExecDevice, sb: Option[shm_layout.StatusBlockView], payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  sh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  vk_s = contexts[ctx_idx].dxvk.semaphores.get(sh)
  enc_s = contexts[ctx_idx].dxvk.sem_sync_slots.get(sh)
  mut w = codec.BinWriter.create
  if vk_dev.alive? && vk_s != 0_u64
    match vk_dev.get_semaphore_counter_value(vk_s)
      when Ok(v)
        if enc_s > 0_u64 then dxstate.sb_write_slot!(sb, (enc_s - 1_u64).to_u16, v) end
        w.write_i32!(gpu.VK_SUCCESS); w.write_u64!(v)
      when Err(rc) then w.write_i32!(rc); w.write_u64!(0_u64)
    end
  else
    w.write_i32!(gpu.VK_SUCCESS); w.write_u64!(0_u64)
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_dxvk_create_event!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  eh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  fl = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  mut vk_e: UInt64 = 0_u64
  if vk_dev.alive?
    vk_e = match dffi.create_event_ext!(vk_dev.device_ptr, fl)
      when Ok(e) then e
      when Err(rc) then return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.events.put!(eh, vk_e)
  if vk_e != 0_u64 then contexts[ctx_idx].replay_table.add_event!(eh, vk_e) end
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_create_query_pool!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  qh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  fl = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  qt = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  qc = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  ps = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  mut vk_q: UInt64 = 0_u64
  if vk_dev.alive?
    vk_q = match dffi.create_query_pool_ext!(vk_dev.device_ptr, fl, qt, qc, ps)
      when Ok(q) then q
      when Err(rc) then return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.query_pools.put!(qh, vk_q)
  contexts[ctx_idx].dxvk.query_counts.put!(qh, qc.to_u64)
  if vk_q != 0_u64
    contexts[ctx_idx].replay_table.add_query_pool!(qh, vk_q)
    contexts[ctx_idx].replay_table.add_query_count!(qh, qc.to_u64)
  end
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_get_query_results!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  qh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  first = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  cnt = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  dsz = match r.read_u64! when Ok(v) then v when Err(_) then 8_u64 end
  stride = match r.read_u64! when Ok(v) then v when Err(_) then 8_u64 end
  fl = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  vk_q = contexts[ctx_idx].dxvk.query_pools.get(qh)
  eff_sz = if dsz > 65536_u64 then 65536_u64 else dsz end
  mut w = codec.BinWriter.create
  if vk_dev.alive? && vk_q != 0_u64
    # Bounded non-blocking query poll (strips VK_QUERY_RESULT_WAIT_BIT inside vk_exec).
    (rc, data) = vk_dev.get_query_pool_results_raw!(vk_q, first, cnt, eff_sz, stride, fl)
    w.write_i32!(rc)
    _ = w.write_bytes!(data.as_bytes)
  else
    w.write_i32!(gpu.VK_SUCCESS)
    _ = w.write_bytes!(Array[UInt8].filled(eff_sz, 0_u8).as_bytes)
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

pub def dispatch_dxvk_sync_op!(
  opcode: UInt16,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  sb: Option[shm_layout.StatusBlockView],
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_VK_CREATE_SEMAPHORE
    Some(dispatch_dxvk_create_semaphore!(mut contexts, ctx_idx, mut vk_dev, sb, payload))
  elsif opcode == op.OP_VK_DESTROY_SEMAPHORE
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.semaphores.remove_val!(h)
    _ = contexts[ctx_idx].dxvk.sem_sync_slots.remove_val!(h)
    _ = contexts[ctx_idx].dxvk.sem_is_timeline.remove_val!(h)
    contexts[ctx_idx].dxvk.scrub_pending_semaphore!(old)
    mut is_shared_sem = false
    mut keep_sh = Array[UInt64].new
    for smi in 0_u64...contexts[ctx_idx].dxvk.imported_shared_sem_handles.size.to_u64
      sh_i = contexts[ctx_idx].dxvk.imported_shared_sem_handles[smi]
      if sh_i == h
        is_shared_sem = true
      else
        keep_sh.push!(sh_i)
      end
    end
    if is_shared_sem
      contexts[ctx_idx].dxvk.imported_shared_sem_handles = take keep_sh
    elsif vk_dev.alive? && old != 0_u64
      vk_dev.destroy_semaphore!(old)
    end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_SIGNAL_SEMAPHORE
    mut r = codec.BinReader.from_bytes(payload)
    sh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    val = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    vk_s = contexts[ctx_idx].dxvk.semaphores.get(sh)
    rc = if vk_dev.alive? && vk_s != 0_u64 then vk_dev.signal_semaphore!(vk_s, val) else gpu.VK_SUCCESS end
    if rc == gpu.VK_SUCCESS
      enc_s = contexts[ctx_idx].dxvk.sem_sync_slots.get(sh)
      if enc_s > 0_u64 then dxstate.sb_write_slot!(sb, (enc_s - 1_u64).to_u16, val) end
    end
    Some(vk_res_reply(rc))
  elsif opcode == op.OP_VK_WAIT_SEMAPHORES
    Some(dispatch_dxvk_wait_semaphores!(mut contexts, ctx_idx, mut vk_dev, sb, payload))
  elsif opcode == op.OP_VK_GET_SEMAPHORE_COUNTER
    Some(dispatch_dxvk_get_sem_counter(contexts, ctx_idx, vk_dev, sb, payload))
  elsif opcode == op.OP_VK_CREATE_EVENT
    Some(dispatch_dxvk_create_event!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_EVENT
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.events.remove_val!(h); _ = contexts[ctx_idx].replay_table.events.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_event!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_SET_EVENT || opcode == op.OP_VK_RESET_EVENT || opcode == op.OP_VK_GET_EVENT_STATUS
    mut r = codec.BinReader.from_bytes(payload)
    eh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    vk_e = contexts[ctx_idx].dxvk.events.get(eh)
    rc = if vk_dev.alive? && vk_e != 0_u64
      if opcode == op.OP_VK_SET_EVENT then vk_dev.set_event!(vk_e)
      elsif opcode == op.OP_VK_RESET_EVENT then vk_dev.reset_event!(vk_e)
      else vk_dev.get_event_status(vk_e) end
    else
      if opcode == op.OP_VK_GET_EVENT_STATUS then 2_i32 else gpu.VK_SUCCESS end
    end
    Some(vk_res_reply(rc))
  elsif opcode == op.OP_VK_CREATE_QUERY_POOL
    Some(dispatch_dxvk_create_query_pool!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_QUERY_POOL
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.query_pools.remove_val!(h); _ = contexts[ctx_idx].replay_table.query_pools.remove_val!(h); _ = contexts[ctx_idx].replay_table.query_counts.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_query_pool!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_RESET_QUERY_POOL
    mut r = codec.BinReader.from_bytes(payload)
    qh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    first = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    cnt = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
    vk_q = contexts[ctx_idx].dxvk.query_pools.get(qh)
    if vk_dev.alive? && vk_q != 0_u64 then vk_dev.reset_query_pool!(vk_q, first, cnt) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_GET_QUERY_POOL_RESULTS
    Some(dispatch_dxvk_get_query_results!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_GET_CALIBRATEABLE_TIME_DOMAINS
    mut w = codec.BinWriter.create
    w.write_i32!(gpu.VK_SUCCESS); w.write_u32!(1_u32); w.write_i32!(1_i32)
    Some(sa.DispatchOutcome.ok_reply(w.to_array))
  elsif opcode == op.OP_VK_GET_CALIBRATED_TIMESTAMPS
    mut r = codec.BinReader.from_bytes(payload)
    dcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    eff_c = if dcnt > 32_u32 then 32_u32 else dcnt end
    now_ns = time.monotonic_ns.to_u64
    mut w = codec.BinWriter.create
    w.write_i32!(gpu.VK_SUCCESS); w.write_u32!(eff_c)
    for _i in 0_u32...eff_c
      w.write_u64!(now_ns)
    end
    w.write_u64!(1000_u64)
    Some(sa.DispatchOutcome.ok_reply(w.to_array))
  else
    None
  end
end

# ---- DXVK WSI Swapchain Handlers (pre-assigned guest swapchain & image handles) ----

def try_export_dxvk_hprs_surface!(
  vm_id: StrView,
  ctx_id: UInt32,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  surface_id: UInt64,
  width: UInt32,
  height: UInt32,
  vk_format: Int32
) -> (Bool, UInt64, UInt64)
  return (false, 0_u64, 0_u64) if !vk_dev.alive? || !vk_dev.supports_external_memory_fd? || !present_ipc.connected? || width < 1_u32 || height < 1_u32
  bpp_exp = pipc.vk_format_bpp(vk_format)
  match vk_dev.create_exported_linear_surface!(width, height, bpp_exp)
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
        vm_id_hash: ctx_id, vm_id: vm_id_fixed, surface_id: surface_id, image_index: 0_u32,
        width: width, height: height, vk_format: vk_format,
        drm_fourcc: pipc.vk_format_to_drm_fourcc(vk_format), _pad_fourcc: 0_u32,
        drm_modifier: 0_u64, stride: exp.stride, plane_count: 1_u8, _pad_stride: pad3,
        offset: 0_u64, allocation_size: exp.allocation_size,
        memory_type_index: exp.memory_type_index, gpu_index: vk_dev.gpu_index, device_uuid: vk_dev.device_uuid
      )
      send_res = present_ipc.send_register_swapchain_image!(reg_msg, exp.fd)
      pipc.close_exported_fd!(exp.fd)
      match send_res
        when Ok(_)  then (true, exp.buf, exp.mem)
        when Err(_)
          vk_dev.destroy_exported_linear_surface!(exp.buf, exp.mem)
          (false, 0_u64, 0_u64)
      end
    when Err(_) then (false, 0_u64, 0_u64)
  end
end

def rollback_dxvk_sc_allocs!(
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut vram: ledger.HeliosVramLedger,
  img_hs: Array[UInt64],
  vk_imgs: Array[UInt64],
  vk_mems: Array[UInt64],
  mem_szs: Array[UInt64]
)
  for i in 0_u64...img_hs.size
    _ = contexts[ctx_idx].dxvk.images.remove_val!(img_hs[i]); _ = contexts[ctx_idx].replay_table.images.remove_val!(img_hs[i])
  end
  for i in 0_u64...vk_imgs.size
    if vk_dev.alive? && vk_imgs[i] != 0_u64 then vk_dev.destroy_image!(vk_imgs[i]) end
  end
  for i in 0_u64...vk_mems.size
    if vk_dev.alive? && vk_mems[i] != 0_u64 then vk_dev.free_memory!(vk_mems[i]) end
    if i < mem_szs.size && mem_szs[i] > 0_u64 then _ = vram.release!(vm_id, mem_szs[i]) end
  end
end

def create_dxvk_swapchain!(
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  mut wsi_pool: pipc.WsiSyncSlotPool,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView],
  has_shm_heap: Bool,
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  req = match present.WsiCreateSwapchainReq.decode(mut r)
    when Ok(v) then v
    when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed WsiCreateSwapchainReq")
  end
  sync_pair = match wsi_pool.alloc_pair!
    when Some(p) then p
    when None then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_OUT_OF_HOST_MEMORY, op.HeliosErrorCode::HandleCapExceeded, "WSI sync slot pool exhausted")
  end
  surface_id = wsi_pool.alloc_surface_id!
  img_cnt = req.image_handles.size.to_u32
  mut img_hs = Array[UInt64].with_capacity(req.image_handles.size)
  mut vk_imgs = Array[UInt64].with_capacity(req.image_handles.size)
  mut vk_mems = Array[UInt64].with_capacity(req.image_handles.size)
  mut mem_szs = Array[UInt64].with_capacity(req.image_handles.size)
  eff_usage = req.image_usage | abi.VK_IMAGE_USAGE_TRANSFER_SRC | abi.VK_IMAGE_USAGE_TRANSFER_DST | abi.VK_IMAGE_USAGE_COLOR_ATTACHMENT
  for i in 0_u64...req.image_handles.size
    gh = req.image_handles[i].raw
    mut vh: UInt64 = 0_u64; mut vm: UInt64 = 0_u64; mut msz: UInt64 = 0_u64
    if vk_dev.alive?
      desc = vs.VkImageDesc.new(
        width: req.width, height: req.height, depth: 1_u32, image_type: 1_u32,
        vk_format: req.vk_format.to_u32, mip_levels: 1_u32, array_layers: 1_u32,
        samples: 1_u32, tiling: 0_u32, usage: eff_usage, flags: 0x8_u32
      )
      match vk_dev.create_image_ext!(desc)
        when Ok(im)
          vh = im
          reqs = vk_dev.get_image_mem_reqs(im)
          if reqs.size > 0_u64
            match vram.try_reserve!(vm_id, reqs.size)
              when Ok(_)
                msz = reqs.size
                match vk_dev.allocate_memory!(reqs.size, reqs.memory_type_bits, abi.VK_MEM_PROP_DEVICE_LOCAL, 0_u64)
                  when Ok(mem)
                    vm = mem
                    _ = vk_dev.bind_image_memory2!(im, mem, 0_u64)
                  when Err(rc_m)
                    vk_dev.destroy_image!(im)
                    _ = vram.release!(vm_id, msz)
                    rollback_dxvk_sc_allocs!(vm_id, mut contexts, ctx_idx, mut vk_dev, mut vram, img_hs, vk_imgs, vk_mems, mem_szs)
                    _ = wsi_pool.free_pair!(sync_pair)
                    return vk_res_reply(rc_m)
                end
              when Err(_)
                vk_dev.destroy_image!(im)
                rollback_dxvk_sc_allocs!(vm_id, mut contexts, ctx_idx, mut vk_dev, mut vram, img_hs, vk_imgs, vk_mems, mem_szs)
                _ = wsi_pool.free_pair!(sync_pair)
                return sa.DispatchOutcome.err_reply(abi.VK_ERROR_OUT_OF_DEVICE_MEMORY, op.HeliosErrorCode::VramQuotaExceeded, "swapchain image exceeds VRAM quota")
            end
          end
        when Err(rc_i)
          rollback_dxvk_sc_allocs!(vm_id, mut contexts, ctx_idx, mut vk_dev, mut vram, img_hs, vk_imgs, vk_mems, mem_szs)
          _ = wsi_pool.free_pair!(sync_pair)
          return vk_res_reply(rc_i)
      end
    end
    img_hs.push!(gh); vk_imgs.push!(vh); vk_mems.push!(vm); mem_szs.push!(msz)
    contexts[ctx_idx].dxvk.images.put!(gh, vh)
    if vh != 0_u64 then contexts[ctx_idx].replay_table.add_image!(gh, vh) end
  end
  match sb when Some(sv) then _ = vram.mirror_to_status_block(vm_id, sv) when None then () end
  req_mode_u32 = present.present_mode_to_u8(req.helios_present_mode).to_u32
  eff_code = pipc.effective_present_mode_code(req_mode_u32, present_ipc.connected?, has_shm_heap)
  (direct_exported, exp_buf, exp_mem) = if eff_code == 0_u32
    try_export_dxvk_hprs_surface!(vm_id, contexts[ctx_idx].context_id, mut vk_dev, mut present_ipc, surface_id, req.width, req.height, req.vk_format)
  else (false, 0_u64, 0_u64) end
  contexts[ctx_idx].dxvk.swapchains.push!(dxstate.DxvkSwapchainEntry.new(
    alive: true, guest_handle: req.swapchain_handle.raw, surface_id: surface_id,
    width: req.width, height: req.height, vk_format: req.vk_format,
    acquire_sync_slot: sync_pair.acquire_slot, present_sync_slot: sync_pair.present_slot,
    last_present_id: 0_u64, encode_done_val: 0_u64, image_handles: take img_hs, vk_images: take vk_imgs,
    vk_mems: take vk_mems, mem_sizes: take mem_szs, direct_exported: direct_exported,
    export_buf: exp_buf, export_mem: exp_mem
  ))
  dxstate.sb_reset_slot!(sb, sync_pair.acquire_slot, 0_u64)
  dxstate.sb_reset_slot!(sb, sync_pair.present_slot, 0_u64)
  resp = present.WsiCreateSwapchainResp.new(
    vk_result: 0_i32, timeline_sync_slot: sync_pair.acquire_slot,
    present_id_sync_slot: sync_pair.present_slot, image_count: img_cnt, direct_present_capable: direct_exported
  )
  mut w = codec.BinWriter.create; resp.encode(mut w)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def find_icd_vk_buf(contexts: Array[res.VmContextEntry], ctx_idx: UInt64, guest_h: UInt64) -> UInt64
  return 0_u64 if guest_h == 0_u64
  for i in 0_u64...contexts[ctx_idx].icd_buffers.size.to_u64
    if contexts[ctx_idx].icd_buffers[i].alive && contexts[ctx_idx].icd_buffers[i].guest_handle == guest_h
      return contexts[ctx_idx].icd_buffers[i].vk_handle
    end
  end
  0_u64
end

def present_dxvk_swapchain!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  sb: Option[shm_layout.StatusBlockView],
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  req = match present.WsiPresentReq.decode(mut r)
    when Ok(v) then v
    when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN)
  end
  si = match contexts[ctx_idx].dxvk.find_swapchain_idx(req.swapchain_handle.raw)
    when Some(idx) then idx
    when None then return vk_res_reply(slab.VK_ERROR_UNKNOWN)
  end
  w_px = contexts[ctx_idx].dxvk.swapchains[si].width
  h_px = contexts[ctx_idx].dxvk.swapchains[si].height
  fmt = contexts[ctx_idx].dxvk.swapchains[si].vk_format
  surface_id = contexts[ctx_idx].dxvk.swapchains[si].surface_id
  direct_exp = contexts[ctx_idx].dxvk.swapchains[si].direct_exported
  exp_buf = contexts[ctx_idx].dxvk.swapchains[si].export_buf
  acq_slot = contexts[ctx_idx].dxvk.swapchains[si].acquire_sync_slot
  pres_slot = contexts[ctx_idx].dxvk.swapchains[si].present_sync_slot
  bpp = pipc.vk_format_bpp(fmt)
  stride = w_px * bpp
  img_idx = req.image_index.to_u64
  vk_img = if img_idx < contexts[ctx_idx].dxvk.swapchains[si].vk_images.size then contexts[ctx_idx].dxvk.swapchains[si].vk_images[img_idx] else 0_u64 end
  pid = if req.present_id > 0_u64 then req.present_id else contexts[ctx_idx].dxvk.swapchains[si].last_present_id + 1_u64 end
  contexts[ctx_idx].dxvk.swapchains[si].last_present_id = pid
  # FramePacer / ReadbackShm timeline slots advance by 2*k (2, 4, 6, ...).
  enc_val = contexts[ctx_idx].dxvk.swapchains[si].encode_done_val + 2_u64
  contexts[ctx_idx].dxvk.swapchains[si].encode_done_val = enc_val
  mut wait_sems = Array[abi.VkSemSubmitEntry].new
  for wi in 0_u64...req.wait_semaphores.size
    vh = contexts[ctx_idx].dxvk.semaphores.get(req.wait_semaphores[wi].raw)
    if vh != 0_u64 then wait_sems.push!(abi.VkSemSubmitEntry.new(semaphore: vh, value: 0_u64, stage_mask: 0x0001_0000_u64)) end
  end
  want_direct = match req.mode when present.PresentMode::DirectZeroCopy then true when _ then false end
  mut direct_acked = false
  if want_direct && direct_exp && present_ipc.connected? && exp_buf != 0_u64 && vk_dev.alive? && vk_img != 0_u64
    _ = vk_dev.copy_image_to_buffer_with_waits!(vk_img, exp_buf, w_px, h_px, dffi.VK_IMAGE_LAYOUT_GENERAL, wait_sems)
    wait_sems = Array[abi.VkSemSubmitEntry].new
    slot_msg = present.present_slot_new(0_u16, contexts[ctx_idx].context_id, surface_id, 0_u32, 0_u64, pid, pid, 0_u64)
    match present_ipc.send_present_slot!(slot_msg)
      when Ok(opt)
        match opt
          when Some(ack)
            if ack.status == present.PRESENT_ACK_STATUS_OK
              direct_acked = true
            elsif ack.status == present.PRESENT_ACK_STATUS_SURFACE_NOT_FOUND
              contexts[ctx_idx].dxvk.swapchains[si].direct_exported = false
            end
          when None then ()
        end
      when Err(_) then if !present_ipc.connected? then contexts[ctx_idx].dxvk.swapchains[si].direct_exported = false end
    end
  end
  mut pixels = Array[UInt8].new; mut shm_len: UInt32 = 0_u32
  if !direct_acked && vk_dev.alive? && vk_img != 0_u64
    rb_buf = find_icd_vk_buf(contexts, ctx_idx, req.readback_buffer_handle.raw)
    if rb_buf != 0_u64
      rc_cp = vk_dev.copy_image_to_buffer_with_waits!(vk_img, rb_buf, w_px, h_px, dffi.VK_IMAGE_LAYOUT_GENERAL, wait_sems)
      if rc_cp == gpu.VK_SUCCESS then shm_len = stride * h_px else log_err(contexts[ctx_idx].context_id, "WsiPresent(DXVK)", rc_cp, "ReadbackShm copy failed") end
    else
      match vk_dev.readback_image_rgba_with_waits!(vk_img, w_px, h_px, bpp, dffi.VK_IMAGE_LAYOUT_GENERAL, wait_sems)
        when Ok(px) then pixels = take px
        when Err(_) then ()
      end
    end
  end
  dxstate.sb_write_slot!(sb, acq_slot, enc_val)
  if pid > 0_u64 then dxstate.sb_write_slot!(sb, pres_slot, pid) end
  resp = present.WsiPresentResp.new(
    vk_result: 0_i32, width: w_px, height: h_px, stride: stride,
    stream_pixels: take pixels, pixel_encoding: present.PIXEL_ENCODING_RAW,
    dirty_y_start: 0_u32, dirty_y_end: h_px, shm_payload_len: shm_len
  )
  mut w = codec.BinWriter.create; _ = resp.encode(mut w)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def acquire_dxvk_sync!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  sb: Option[shm_layout.StatusBlockView],
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  req = match present.WsiAcquireSyncReq.decode(mut r)
    when Ok(v)  then v
    when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN)
  end
  vk_sem = if req.semaphore_handle.raw != 0_u64 then contexts[ctx_idx].dxvk.semaphores.get(req.semaphore_handle.raw) else 0_u64 end
  mut vk_fence: UInt64 = 0_u64
  mut fence_slot: UInt16 = 0xFFFF_u16
  if req.fence_handle.raw != 0_u64
    for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
      if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == req.fence_handle.raw
        vk_fence = contexts[ctx_idx].icd_fences[fi].vk_handle
        fence_slot = contexts[ctx_idx].icd_fences[fi].sync_slot
        contexts[ctx_idx].icd_fences[fi].pending_epoch = req.fence_epoch
        contexts[ctx_idx].icd_fences[fi].signaled = true
        break
      end
    end
  end
  if vk_dev.alive? && (vk_sem != 0_u64 || vk_fence != 0_u64)
    rc_sig = vk_dev.signal_acquire_sync!(vk_sem, vk_fence)
    if rc_sig != gpu.VK_SUCCESS
      log_err(contexts[ctx_idx].context_id, "WsiAcquireSync(DXVK)", rc_sig, "acquire semaphore/fence signal failed")
      return vk_res_reply(rc_sig)
    end
    if vk_fence != 0_u64
      if vk_dev.wait_for_fence!(vk_fence, vk_exec.vk_clamp_wait_slice_ns(25_000_000_u64)) == gpu.VK_SUCCESS
        dxstate.sb_write_slot!(sb, fence_slot, req.fence_epoch)
      elsif fence_slot < 480_u16
        contexts[ctx_idx].dxvk.pending_retires.push!(dxstate.DxvkPendingSyncRetire.new(
          vk_fence: vk_fence, fence_slot: fence_slot, fence_epoch: req.fence_epoch,
          sem_vk: Array[UInt64].new, sem_slots: Array[UInt16].new, sem_vals: Array[UInt64].new
        ))
      end
    end
  elsif fence_slot < 480_u16
    dxstate.sb_write_slot!(sb, fence_slot, req.fence_epoch)
  end
  vk_res_reply(gpu.VK_SUCCESS)
end

def wait_dxvk_present(contexts: Array[res.VmContextEntry], ctx_idx: UInt64, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  req = match present.WsiWaitForPresentReq.decode(mut r)
    when Ok(v)  then v
    when Err(_) then return vk_res_reply(gpu.VK_SUCCESS)
  end
  rc = match contexts[ctx_idx].dxvk.find_swapchain_idx(req.swapchain_handle.raw)
    when Some(si)
      if contexts[ctx_idx].dxvk.swapchains[si].last_present_id >= req.present_id then gpu.VK_SUCCESS else vk_exec.VK_TIMEOUT end
    when None then -1000001004_i32
  end
  vk_res_reply(rc)
end

pub def dispatch_dxvk_wsi_service_op!(
  opcode: UInt16,
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  mut wsi_pool: pipc.WsiSyncSlotPool,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView],
  has_shm_heap: Bool,
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_WSI_CREATE_SWAPCHAIN
    Some(create_dxvk_swapchain!(vm_id, mut contexts, ctx_idx, mut vk_dev, mut present_ipc, mut wsi_pool, mut vram, sb, has_shm_heap, payload))
  elsif opcode == op.OP_WSI_DESTROY_SWAPCHAIN
    mut r = codec.BinReader.from_bytes(payload)
    sh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    match contexts[ctx_idx].dxvk.find_swapchain_idx(sh)
      when Some(si)
        surf_id = contexts[ctx_idx].dxvk.swapchains[si].surface_id
        for ih in 0_u64...contexts[ctx_idx].dxvk.swapchains[si].image_handles.size
          gh = contexts[ctx_idx].dxvk.swapchains[si].image_handles[ih]
          _ = contexts[ctx_idx].dxvk.images.remove_val!(gh); _ = contexts[ctx_idx].replay_table.images.remove_val!(gh)
        end
        if present_ipc.connected? && contexts[ctx_idx].dxvk.swapchains[si].direct_exported
          _ = present_ipc.send_unregister_surface!(present.unregister_surface_new(0_u16, contexts[ctx_idx].context_id, surf_id))
        end
        dxstate.destroy_dxvk_swapchain_entry!(vm_id, mut contexts[ctx_idx].dxvk.swapchains[si], mut vk_dev, mut wsi_pool, mut vram, sb)
      when None then ()
    end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  else
    None
  end
end

pub def dispatch_dxvk_wsi_op!(
  opcode: UInt16,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut present_ipc: pipc.PresentIpcClient,
  sb: Option[shm_layout.StatusBlockView],
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_WSI_ACQUIRE_SYNC
    Some(acquire_dxvk_sync!(mut contexts, ctx_idx, mut vk_dev, sb, payload))
  elsif opcode == op.OP_WSI_WAIT_FOR_PRESENT
    Some(wait_dxvk_present(contexts, ctx_idx, payload))
  elsif opcode == op.OP_WSI_SET_CURSOR
    Some(vk_res_reply(swsi.forward_wsi_set_cursor!(contexts[ctx_idx].context_id, mut present_ipc, payload)))
  elsif opcode == op.OP_WSI_PRESENT
    Some(present_dxvk_swapchain!(mut contexts, ctx_idx, mut vk_dev, mut present_ipc, sb, payload))
  else
    None
  end
end
