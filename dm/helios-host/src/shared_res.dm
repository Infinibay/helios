# Helios Host — VM-Scoped SharedResourceTable & SharedSyncTable (RFC-0003 HOST-03)
# Owns:    Cross-process SharedHostImage (kmd_refs + ctx_refs) & SharedHostTimeline tables + opcodes 0x0160..0x0164
# Flow:    session -> shared_res.dispatch_shared_vk_op! / wddm_dispatch -> vk_exec / vram_ledger
# Failure: invalid IDs return VK_ERROR_UNKNOWN; host VkImage destroyed iff kmd_refs + ctx_refs == 0
# Debug:   verified refcount conservation kernels locked in specs.lock (0 sorry, 0 --audit-specs findings)

module HeliosHostSharedRes

import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_shm.layout as shm_layout
import gpu_backend as gpu
import slab as slab
import vram_ledger as ledger
import vk_abi as abi
import vk_exec as vk_exec
import vk_dxvk_state as dxstate
import session_auth as sa
import session_resources as res

# ============================================================================
# 1. Formally Verified Refcount Conservation & Lifetime Kernels
# ============================================================================

pub verified total def shared_total_refs(kmd_refs: UInt32, ctx_refs: UInt32) -> res: UInt64
  ensures res == kmd_refs.to_u64 + ctx_refs.to_u64

  kmd_refs.to_u64 + ctx_refs.to_u64
end

pub verified total def shared_should_destroy?(kmd_refs: UInt32, ctx_refs: UInt32) -> res: Bool
  ensures res == (kmd_refs == 0_u32 && ctx_refs == 0_u32)
  ensures (kmd_refs > 0_u32 ==> res == false)
  ensures (ctx_refs > 0_u32 ==> res == false)

  kmd_refs == 0_u32 && ctx_refs == 0_u32
end

pub verified total def shared_inc_ref(cur: UInt32) -> res: UInt32
  requires cur < 0xFFFF_FFFF_u32
  ensures  res == cur + 1_u32
  ensures  res > 0_u32

  cur + 1_u32
end

pub verified total def shared_dec_ref(cur: UInt32) -> res: UInt32
  ensures (cur == 0_u32 ==> res == 0_u32)
  ensures (cur > 0_u32 ==> res == cur - 1_u32)
  ensures res <= cur

  if cur > 0_u32 then cur - 1_u32 else 0_u32 end
end

pub verified total def shared_ref_roundtrip_conserved?(init_kmd: UInt32, init_ctx: UInt32) -> res: Bool
  requires init_kmd < 0xFFFF_FFFE_u32
  requires init_ctx < 0xFFFF_FFFE_u32
  ensures  res == true

  k1 = shared_inc_ref(init_kmd)
  c1 = shared_inc_ref(init_ctx)
  k2 = shared_dec_ref(k1)
  c2 = shared_dec_ref(c1)
  k2 == init_kmd && c2 == init_ctx && !shared_should_destroy?(k1, 0_u32) && !shared_should_destroy?(0_u32, c1)
end

# ============================================================================
# 2. VM-Scoped SharedResourceTable & SharedSyncTable
# ============================================================================

pub struct SharedHostImage
  alive: Bool
  global_surf_id: UInt64
  vk_image: UInt64
  vk_memory: UInt64
  mem_size_bytes: UInt64
  width: UInt32
  height: UInt32
  vk_format: Int32
  usage: UInt32
  kmd_refs: UInt32
  ctx_refs: UInt32
  last_write_timeline_sem: UInt64
  last_write_val: UInt64
  owns_vk_image: Bool
end

pub struct SharedDestroyAction
  vk_image: UInt64
  vk_memory: UInt64
  mem_size_bytes: UInt64
  owns_vk_image: Bool
end

pub struct SharedResourceTable
  next_id: UInt64
  entries: Array[SharedHostImage]
end

impl SharedResourceTable
  pub def create -> SharedResourceTable
    SharedResourceTable.new(next_id: 1_u64, entries: Array[SharedHostImage].new)
  end

  pub def live_count -> UInt64
    mut cnt: UInt64 = 0_u64
    for i in 0_u64...@entries.size.to_u64
      if @entries[i].alive then cnt += 1_u64 end
    end
    cnt
  end

  pub def find_idx(global_surf_id: UInt64) -> Option[UInt64]
    return None if global_surf_id == 0_u64
    for i in 0_u64...@entries.size.to_u64
      if @entries[i].alive && @entries[i].global_surf_id == global_surf_id
        return Some(i)
      end
    end
    None
  end

  pub def get_entry(global_surf_id: UInt64) -> Option[SharedHostImage]
    match find_idx(global_surf_id)
      when Some(i) then Some(@entries[i])
      when None    then None
    end
  end

  pub def find_owned_gid_by_vk_image(vk_img: UInt64) -> Option[UInt64]
    return None if vk_img == 0_u64
    for i in 0_u64...@entries.size.to_u64
      if @entries[i].alive && @entries[i].owns_vk_image && @entries[i].vk_image == vk_img
        return Some(@entries[i].global_surf_id)
      end
    end
    None
  end

  pub def is_owned_vk_memory?(vk_mem: UInt64) -> Bool
    return false if vk_mem == 0_u64
    for i in 0_u64...@entries.size.to_u64
      if @entries[i].alive && @entries[i].owns_vk_image && @entries[i].vk_memory == vk_mem
        return true
      end
    end
    false
  end

  pub def register_image!(
    vk_image: UInt64,
    vk_memory: UInt64,
    mem_size_bytes: UInt64,
    width: UInt32,
    height: UInt32,
    vk_format: Int32,
    usage: UInt32,
    owns_vk_image: Bool,
    initial_kmd_refs: UInt32,
    initial_ctx_refs: UInt32
  ) -> UInt64
    gid = @next_id
    @next_id += 1_u64
    @entries.push!(SharedHostImage.new(
      alive: true,
      global_surf_id: gid,
      vk_image: vk_image,
      vk_memory: vk_memory,
      mem_size_bytes: mem_size_bytes,
      width: width,
      height: height,
      vk_format: vk_format,
      usage: usage,
      kmd_refs: initial_kmd_refs,
      ctx_refs: initial_ctx_refs,
      last_write_timeline_sem: 0_u64,
      last_write_val: 0_u64,
      owns_vk_image: owns_vk_image
    ))
    gid
  end

  pub def pin_kmd_ref!(global_surf_id: UInt64) -> Bool
    match find_idx(global_surf_id)
      when Some(i)
        if @entries[i].kmd_refs < 0xFFFF_FFFF_u32
          @entries[i].kmd_refs = shared_inc_ref(@entries[i].kmd_refs)
        end
        true
      when None then false
    end
  end

  pub def release_kmd_ref!(global_surf_id: UInt64) -> Option[SharedDestroyAction]
    idx = match find_idx(global_surf_id) when Some(i) then i when None then return None end
    @entries[idx].kmd_refs = shared_dec_ref(@entries[idx].kmd_refs)
    if shared_should_destroy?(@entries[idx].kmd_refs, @entries[idx].ctx_refs)
      @entries[idx].alive = false
      return Some(SharedDestroyAction.new(
        vk_image: @entries[idx].vk_image,
        vk_memory: @entries[idx].vk_memory,
        mem_size_bytes: @entries[idx].mem_size_bytes,
        owns_vk_image: @entries[idx].owns_vk_image
      ))
    end
    None
  end

  pub def import_ctx_ref!(global_surf_id: UInt64) -> Option[SharedHostImage]
    idx = match find_idx(global_surf_id) when Some(i) then i when None then return None end
    if @entries[idx].ctx_refs < 0xFFFF_FFFF_u32
      @entries[idx].ctx_refs = shared_inc_ref(@entries[idx].ctx_refs)
    end
    Some(@entries[idx])
  end

  pub def release_ctx_ref!(global_surf_id: UInt64) -> Option[SharedDestroyAction]
    idx = match find_idx(global_surf_id) when Some(i) then i when None then return None end
    @entries[idx].ctx_refs = shared_dec_ref(@entries[idx].ctx_refs)
    if shared_should_destroy?(@entries[idx].kmd_refs, @entries[idx].ctx_refs)
      @entries[idx].alive = false
      return Some(SharedDestroyAction.new(
        vk_image: @entries[idx].vk_image,
        vk_memory: @entries[idx].vk_memory,
        mem_size_bytes: @entries[idx].mem_size_bytes,
        owns_vk_image: @entries[idx].owns_vk_image
      ))
    end
    None
  end

  pub def update_last_write!(global_surf_id: UInt64, vk_timeline_sem: UInt64, val: UInt64) -> Bool
    idx = match find_idx(global_surf_id) when Some(i) then i when None then return false end
    @entries[idx].last_write_timeline_sem = vk_timeline_sem
    if val > @entries[idx].last_write_val
      @entries[idx].last_write_val = val
    end
    true
  end

  pub def collect_pending_waits(surf_ids: Array[UInt64]) -> Array[abi.VkSemSubmitEntry]
    mut waits = Array[abi.VkSemSubmitEntry].new
    for i in 0_u64...surf_ids.size.to_u64
      match find_idx(surf_ids[i])
        when Some(idx)
          sem = @entries[idx].last_write_timeline_sem
          val = @entries[idx].last_write_val
          if sem != 0_u64 && val > 0_u64
            mut dup = false
            for w in 0_u64...waits.size.to_u64
              if waits[w].semaphore == sem
                if val > waits[w].value then waits[w].value = val end
                dup = true
                break
              end
            end
            if !dup
              waits.push!(abi.VkSemSubmitEntry.new(semaphore: sem, value: val, stage_mask: 0x0001_0000_u64))
            end
          end
        when None then ()
      end
    end
    waits
  end

  pub def destroy_all!(vm_id: StrView, mut vk_dev: vk_exec.VkExecDevice, mut vram: ledger.HeliosVramLedger)
    for i in 0_u64...@entries.size.to_u64
      if @entries[i].alive
        @entries[i].alive = false
        if @entries[i].owns_vk_image && vk_dev.alive?
          if @entries[i].vk_image != 0_u64 then vk_dev.destroy_image!(@entries[i].vk_image) end
          if @entries[i].vk_memory != 0_u64 then vk_dev.free_memory!(@entries[i].vk_memory) end
        end
        if @entries[i].mem_size_bytes > 0_u64
          _ = vram.release!(vm_id, @entries[i].mem_size_bytes)
        end
      end
    end
    @entries = Array[SharedHostImage].new
  end
end

pub struct SharedHostTimeline
  alive: Bool
  global_sync_id: UInt64
  vk_semaphore: UInt64
  current_val: UInt64
  ref_count: UInt32
  owns_vk_sem: Bool
end

pub struct SharedSyncTable
  next_id: UInt64
  entries: Array[SharedHostTimeline]
end

impl SharedSyncTable
  pub def create -> SharedSyncTable
    SharedSyncTable.new(next_id: 1_u64, entries: Array[SharedHostTimeline].new)
  end

  pub def find_idx(global_sync_id: UInt64) -> Option[UInt64]
    return None if global_sync_id == 0_u64
    for i in 0_u64...@entries.size.to_u64
      if @entries[i].alive && @entries[i].global_sync_id == global_sync_id
        return Some(i)
      end
    end
    None
  end

  pub def export_timeline!(vk_sem: UInt64, init_val: UInt64, owns_vk_sem: Bool) -> UInt64
    gid = @next_id
    @next_id += 1_u64
    @entries.push!(SharedHostTimeline.new(
      alive: true, global_sync_id: gid, vk_semaphore: vk_sem,
      current_val: init_val, ref_count: 1_u32, owns_vk_sem: owns_vk_sem
    ))
    gid
  end

  pub def import_timeline!(global_sync_id: UInt64) -> Option[UInt64]
    idx = match find_idx(global_sync_id) when Some(i) then i when None then return None end
    if @entries[idx].ref_count < 0xFFFF_FFFF_u32
      @entries[idx].ref_count = shared_inc_ref(@entries[idx].ref_count)
    end
    Some(@entries[idx].vk_semaphore)
  end

  pub def get_vk_semaphore(global_sync_id: UInt64) -> UInt64
    match find_idx(global_sync_id)
      when Some(i) then @entries[i].vk_semaphore
      when None    then 0_u64
    end
  end

  pub def destroy_all!(mut vk_dev: vk_exec.VkExecDevice)
    for i in 0_u64...@entries.size.to_u64
      if @entries[i].alive
        @entries[i].alive = false
        if @entries[i].owns_vk_sem && vk_dev.alive? && @entries[i].vk_semaphore != 0_u64
          vk_dev.destroy_semaphore!(@entries[i].vk_semaphore)
        end
      end
    end
    @entries = Array[SharedHostTimeline].new
  end
end

# ============================================================================
# 3. UMD Shared Surface & Sync Opcode Dispatcher (0x0160..0x0164)
# ============================================================================

def vk_res_only(rc: Int32) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def vk_res_u64(rc: Int32, val: UInt64) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  w.write_u64!(val)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def remove_one_u64!(mut arr: Array[UInt64], target: UInt64) -> Bool
  for i in 0_u64...arr.size.to_u64
    if arr[i] == target
      last = arr.size.to_u64 - 1_u64
      if i != last then arr[i] = arr[last] end
      _ = arr.pop!
      return true
    end
  end
  false
end

pub def destroy_image_with_shared_check!(
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut shared_res: SharedResourceTable,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView],
  guest_h: UInt64,
  vk_img: UInt64
)
  match shared_res.find_owned_gid_by_vk_image(vk_img)
    when Some(gid)
      _ = remove_one_u64!(mut contexts[ctx_idx].dxvk.imported_shared_surfs, gid)
      _ = remove_one_u64!(mut contexts[ctx_idx].dxvk.imported_shared_img_handles, guest_h)
      match shared_res.release_ctx_ref!(gid)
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
    when None
      if vk_dev.alive? && vk_img != 0_u64 then vk_dev.destroy_image!(vk_img) end
  end
end

pub def dispatch_shared_vk_op!(
  opcode: UInt16,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  mut shared_res: SharedResourceTable,
  mut shared_syncs: SharedSyncTable,
  sb: Option[shm_layout.StatusBlockView],
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_VK_EXPORT_SHARED_SURFACE
    mut r = codec.BinReader.from_bytes(payload)
    ih = match r.read_u64! when Ok(v) then v when Err(_) then return Some(vk_res_u64(slab.VK_ERROR_UNKNOWN, 0_u64)) end
    w_px = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    h_px = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    fmt = match r.read_i32! when Ok(v) then v when Err(_) then 37_i32 end
    usg = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    mut vk_img = contexts[ctx_idx].dxvk.images.get(ih)
    if vk_img == 0_u64
      match contexts[ctx_idx].images.get_clone(handle.HeliosHandle.from_raw(ih))
        when Ok(im) then vk_img = im.vk_handle
        when Err(_) then ()
      end
    end
    match shared_res.find_owned_gid_by_vk_image(vk_img)
      when Some(existing_gid)
        return Some(vk_res_u64(gpu.VK_SUCCESS, existing_gid))
      when None then ()
    end
    mut bound_mem = contexts[ctx_idx].dxvk.image_bound_mems.get(ih)
    mut bound_sz = contexts[ctx_idx].dxvk.image_bound_mem_sizes.get(ih)
    if bound_mem != 0_u64 && shared_res.is_owned_vk_memory?(bound_mem)
      bound_mem = 0_u64; bound_sz = 0_u64
    end
    if bound_mem != 0_u64
      for mi in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
        if contexts[ctx_idx].icd_memories[mi].alive && !contexts[ctx_idx].icd_memories[mi].is_shm_suballoc && contexts[ctx_idx].icd_memories[mi].vk_handle == bound_mem
          contexts[ctx_idx].icd_memories[mi].owned_by_shared = true
          break
        end
      end
    end
    owns = vk_img != 0_u64
    gid = shared_res.register_image!(vk_img, bound_mem, bound_sz, w_px, h_px, fmt, usg, owns, 0_u32, 1_u32)
    if owns
      contexts[ctx_idx].dxvk.imported_shared_surfs.push!(gid)
      contexts[ctx_idx].dxvk.imported_shared_img_handles.push!(ih)
    end
    Some(vk_res_u64(gpu.VK_SUCCESS, gid))
  elsif opcode == op.OP_VK_IMPORT_SHARED_SURFACE
    mut r = codec.BinReader.from_bytes(payload)
    gh = match r.read_u64! when Ok(v) then v when Err(_) then return Some(vk_res_only(slab.VK_ERROR_UNKNOWN)) end
    gid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(vk_res_only(slab.VK_ERROR_UNKNOWN)) end
    entry = match shared_res.import_ctx_ref!(gid)
      when Some(e) then e
      when None    then return Some(vk_res_only(slab.VK_ERROR_UNKNOWN))
    end
    contexts[ctx_idx].dxvk.images.put!(gh, entry.vk_image)
    if entry.vk_image != 0_u64 then contexts[ctx_idx].replay_table.add_image!(gh, entry.vk_image) end
    contexts[ctx_idx].dxvk.imported_shared_surfs.push!(gid)
    contexts[ctx_idx].dxvk.imported_shared_img_handles.push!(gh)
    mut w = codec.BinWriter.create
    w.write_i32!(gpu.VK_SUCCESS)
    w.write_u32!(entry.width); w.write_u32!(entry.height)
    w.write_i32!(entry.vk_format); w.write_u32!(entry.usage)
    Some(sa.DispatchOutcome.ok_reply(w.to_array))
  elsif opcode == op.OP_VK_SYNC_SHARED_SURFACE
    mut r = codec.BinReader.from_bytes(payload)
    gid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(vk_res_only(slab.VK_ERROR_UNKNOWN)) end
    sh = match r.read_u64! when Ok(v) then v when Err(_) then return Some(vk_res_only(slab.VK_ERROR_UNKNOWN)) end
    tval = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    mut vk_s = shared_syncs.get_vk_semaphore(sh)
    if vk_s == 0_u64 then vk_s = contexts[ctx_idx].dxvk.semaphores.get(sh) end
    ok = shared_res.update_last_write!(gid, vk_s, tval)
    Some(vk_res_only(if ok then gpu.VK_SUCCESS else slab.VK_ERROR_UNKNOWN end))
  elsif opcode == op.OP_VK_EXPORT_SHARED_SYNC
    mut r = codec.BinReader.from_bytes(payload)
    sh = match r.read_u64! when Ok(v) then v when Err(_) then return Some(vk_res_u64(slab.VK_ERROR_UNKNOWN, 0_u64)) end
    init_v = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    mut vk_s = contexts[ctx_idx].dxvk.semaphores.get(sh)
    mut owns = false
    if vk_s == 0_u64 && vk_dev.alive?
      match vk_dev.create_semaphore_typed!(true, init_v)
        when Ok(s)   then vk_s = s; owns = true
        when Err(rc) then return Some(vk_res_u64(rc, 0_u64))
      end
    elsif vk_s != 0_u64
      mut already_shared = false
      for smi in 0_u64...contexts[ctx_idx].dxvk.imported_shared_sem_handles.size.to_u64
        if contexts[ctx_idx].dxvk.imported_shared_sem_handles[smi] == sh
          already_shared = true
          break
        end
      end
      if !already_shared
        owns = true
        contexts[ctx_idx].dxvk.imported_shared_sem_handles.push!(sh)
      end
    end
    gid = shared_syncs.export_timeline!(vk_s, init_v, owns)
    Some(vk_res_u64(gpu.VK_SUCCESS, gid))
  elsif opcode == op.OP_VK_IMPORT_SHARED_SYNC
    mut r = codec.BinReader.from_bytes(payload)
    gh = match r.read_u64! when Ok(v) then v when Err(_) then return Some(vk_res_only(slab.VK_ERROR_UNKNOWN)) end
    gid = match r.read_u64! when Ok(v) then v when Err(_) then return Some(vk_res_only(slab.VK_ERROR_UNKNOWN)) end
    sync_slot = match r.read_u16! when Ok(v) then v when Err(_) then 0xFFFF_u16 end
    vk_s = match shared_syncs.import_timeline!(gid)
      when Some(s) then s
      when None    then return Some(vk_res_only(slab.VK_ERROR_UNKNOWN))
    end
    contexts[ctx_idx].dxvk.semaphores.put!(gh, vk_s)
    contexts[ctx_idx].dxvk.sem_is_timeline.put!(gh, 1_u64)
    contexts[ctx_idx].dxvk.imported_shared_sem_handles.push!(gh)
    if sync_slot < 480_u16
      contexts[ctx_idx].dxvk.sem_sync_slots.put!(gh, sync_slot.to_u64 + 1_u64)
      dxstate.sb_reset_slot!(sb, sync_slot, 0_u64)
    end
    Some(vk_res_only(gpu.VK_SUCCESS))
  else
    None
  end
end
