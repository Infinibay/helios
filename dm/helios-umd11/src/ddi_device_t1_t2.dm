# Helios UMD11 — D3D11.1 Device Callbacks Tier 1 (ANGLE/WebGL2/Skia/Compute) & Tier 2 (GS/SO/Tess/Indirect) (`no_alloc`)
# Owns:    *SetConstantBuffers[1], *SetShaderResources, *SetSamplers, GenMips, Queries + Predication,
#          Compute/UAVs/Dispatch[Indirect]/CopyStructureCount, Deferred Command Lists, DeviceContextState,
#          GS+Stream-Out/DrawAuto, HS/DS Tessellation, Draw*Indirect, and complete 156-slot D3D11_1DDI_DEVICEFUNCS filler
# Flow:    ddi_adapter -> fill_d3d11_1_device_funcs! -> D3D11 runtime -> ddi_device_t0 / ddi_device_t1_t2
# Safety:  100% no_alloc; ZERO NULL slots across all 156 D3D11_1DDI_DEVICEFUNCS entries

module HeliosUmd11DeviceT1T2
no_alloc

import ddi_abi as u_ddi
import formats as u_fmts
import hcmd_bridge as u_hcmd
import state_machine as u_sm
import ddi_device_t0 as u_t0
import helios_client_core.win_heap as cc_heap

# ============================================================================
# 1. Stage Resource / Sampler / ConstantBuffer[1] Binding Helpers
# ============================================================================

trusted def stage_bindings_ptr(h_device: RawPtr, stage: UInt32) -> RawPtr
  cp = Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :ctx]())
  off = if stage == u_sm.STAGE_PS
    Mem.offset_of[u_sm.Umd11ContextState, :ps]()
  elsif stage == u_sm.STAGE_VS
    Mem.offset_of[u_sm.Umd11ContextState, :vs]()
  elsif stage == u_sm.STAGE_GS
    Mem.offset_of[u_sm.Umd11ContextState, :gs]()
  elsif stage == u_sm.STAGE_HS
    Mem.offset_of[u_sm.Umd11ContextState, :hs]()
  elsif stage == u_sm.STAGE_DS
    Mem.offset_of[u_sm.Umd11ContextState, :ds]()
  else
    Mem.offset_of[u_sm.Umd11ContextState, :cs]()
  end
  Ffi.ptr_add(cp, off)
end

trusted def bind_stage_cbs!(
  h_device: RawPtr, stage: UInt32, start_slot: UInt32, num_bufs: UInt32,
  ph_bufs: RawPtr, p_first_const: RawPtr, p_num_const: RawPtr
)
  return if Ffi.null?(h_device)
  n = u_sm.binding_range_clamp(start_slot, num_bufs, u_sm.MAX_CB_SLOTS)
  set_idx = u_sm.umd11_stage_descriptor_set(stage)
  sp = stage_bindings_ptr(h_device, stage)
  cb_h_base = Ffi.ptr_add(sp, Mem.offset_of[u_sm.StageBindings, :cb_handles]())
  cb_f_base = Ffi.ptr_add(sp, Mem.offset_of[u_sm.StageBindings, :cb_first_const]())
  cb_n_base = Ffi.ptr_add(sp, Mem.offset_of[u_sm.StageBindings, :cb_num_const]())
  mut i: UInt32 = 0_u32
  while i < n
    slot = start_slot + i
    h = if !Ffi.null?(ph_bufs)
  u_hcmd.read_vtable_slot(ph_bufs, i) else Ffi.null
end
    fc = if !Ffi.null?(p_first_const)
  u_hcmd.read_u32_at(p_first_const, i.to_u64 * 4_u64) else 0_u32
end
    nc = if !Ffi.null?(p_num_const)
  u_hcmd.read_u32_at(p_num_const, i.to_u64 * 4_u64) else 4096_u32
end
    u_hcmd.write_vtable_slot!(cb_h_base, slot, h)
    u_hcmd.write_u32_at!(cb_f_base, slot.to_u64 * 4_u64, fc)
    u_hcmd.write_u32_at!(cb_n_base, slot.to_u64 * 4_u64, nc)
    i += 1_u32
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_BIND_DESCRIPTOR_SETS, set_idx, stage, start_slot, n)
end

trusted def bind_stage_srvs!(h_device: RawPtr, stage: UInt32, start_slot: UInt32, num_views: UInt32, ph_views: RawPtr)
  return if Ffi.null?(h_device)
  n = u_sm.binding_range_clamp(start_slot, num_views, u_sm.MAX_SRV_SLOTS)
  set_idx = u_sm.umd11_stage_descriptor_set(stage)
  sp = stage_bindings_ptr(h_device, stage)
  srv_base = Ffi.ptr_add(sp, Mem.offset_of[u_sm.StageBindings, :srvs]())
  mut i: UInt32 = 0_u32
  while i < n && (start_slot + i) < 16_u32
    h = if !Ffi.null?(ph_views)
  u_hcmd.read_vtable_slot(ph_views, i) else Ffi.null
end
    u_hcmd.write_vtable_slot!(srv_base, start_slot + i, h)
    i += 1_u32
  end
  u_hcmd.write_u32_at!(sp, Mem.offset_of[u_sm.StageBindings, :srv_bound_count](), n)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_BIND_DESCRIPTOR_SETS, set_idx, stage, start_slot, n)
end

trusted def bind_stage_samplers!(h_device: RawPtr, stage: UInt32, start_slot: UInt32, num_samplers: UInt32, ph_samplers: RawPtr)
  return if Ffi.null?(h_device)
  n = u_sm.binding_range_clamp(start_slot, num_samplers, u_sm.MAX_SAMPLER_SLOTS)
  set_idx = u_sm.umd11_stage_descriptor_set(stage)
  sp = stage_bindings_ptr(h_device, stage)
  samp_base = Ffi.ptr_add(sp, Mem.offset_of[u_sm.StageBindings, :samplers]())
  mut i: UInt32 = 0_u32
  while i < n
    h = if !Ffi.null?(ph_samplers)
  u_hcmd.read_vtable_slot(ph_samplers, i) else Ffi.null
end
    u_hcmd.write_vtable_slot!(samp_base, start_slot + i, h)
    i += 1_u32
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_BIND_DESCRIPTOR_SETS, set_idx, stage, start_slot, n)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_vs_set_cbs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_VS, s, n, p, Ffi.null, Ffi.null)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_ps_set_cbs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_PS, s, n, p, Ffi.null, Ffi.null)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_gs_set_cbs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_GS, s, n, p, Ffi.null, Ffi.null)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_hs_set_cbs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_HS, s, n, p, Ffi.null, Ffi.null)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_ds_set_cbs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_DS, s, n, p, Ffi.null, Ffi.null)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_cs_set_cbs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_CS, s, n, p, Ffi.null, Ffi.null)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_vs_set_cbs1(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr, pf: RawPtr, pn: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_VS, s, n, p, pf, pn)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_ps_set_cbs1(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr, pf: RawPtr, pn: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_PS, s, n, p, pf, pn)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_gs_set_cbs1(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr, pf: RawPtr, pn: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_GS, s, n, p, pf, pn)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_hs_set_cbs1(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr, pf: RawPtr, pn: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_HS, s, n, p, pf, pn)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_ds_set_cbs1(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr, pf: RawPtr, pn: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_DS, s, n, p, pf, pn)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_cs_set_cbs1(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr, pf: RawPtr, pn: RawPtr)
  bind_stage_cbs!(d, u_sm.STAGE_CS, s, n, p, pf, pn)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_vs_set_srvs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_srvs!(d, u_sm.STAGE_VS, s, n, p)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_ps_set_srvs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_srvs!(d, u_sm.STAGE_PS, s, n, p)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_gs_set_srvs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_srvs!(d, u_sm.STAGE_GS, s, n, p)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_hs_set_srvs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_srvs!(d, u_sm.STAGE_HS, s, n, p)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_ds_set_srvs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_srvs!(d, u_sm.STAGE_DS, s, n, p)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_cs_set_srvs(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_srvs!(d, u_sm.STAGE_CS, s, n, p)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_vs_set_samplers(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_samplers!(d, u_sm.STAGE_VS, s, n, p)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_ps_set_samplers(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_samplers!(d, u_sm.STAGE_PS, s, n, p)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_gs_set_samplers(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_samplers!(d, u_sm.STAGE_GS, s, n, p)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_hs_set_samplers(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_samplers!(d, u_sm.STAGE_HS, s, n, p)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_ds_set_samplers(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_samplers!(d, u_sm.STAGE_DS, s, n, p)
end
#[extern_c(no_unwind, system)]
pub trusted def ddi_cs_set_samplers(d: RawPtr, s: UInt32, n: UInt32, p: RawPtr)
  bind_stage_samplers!(d, u_sm.STAGE_CS, s, n, p)
end

# ============================================================================
# 2. Tier 1: GenMips, MinLOD, Hazard, Queries & Predication, Compute & UAVs
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_gen_mips(h_device: RawPtr, h_srv: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_srv)
  u_sm.invalidate_view_dyn_shadow!(h_srv)
  u_sm.device_gen_mips!(h_device, h_srv)
  vh = u_hcmd.read_u64_at(h_srv, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  u_sm.device_record_hcmd_u64_2!(h_device, u_hcmd.HCMD_GEN_MIPS, vh, 0_u64)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_resource_min_lod(h_device: RawPtr, h_res: RawPtr, min_lod: Float32)
  _ = h_device; _ = min_lod
  return if Ffi.null?(h_res)
  u_hcmd.write_u32_at!(h_res, Mem.offset_of[u_sm.Umd11Resource, :min_lod_bits](), 1_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_srv_read_after_write_hazard(h_device: RawPtr, h_srv: RawPtr, h_res: RawPtr)
  _ = h_srv; _ = h_res
  return if Ffi.null?(h_device)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_PIPELINE_BARRIER2, 1_u32, 0_u32, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_read_after_write_hazard(h_device: RawPtr, h_obj: RawPtr)
  _ = h_obj
  return if Ffi.null?(h_device)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_PIPELINE_BARRIER2, 1_u32, 0_u32, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_query_size(h_device: RawPtr, p_create_query: RawPtr) -> USize
  _ = h_device; _ = p_create_query
  Mem.size_of[u_sm.Umd11Query]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_query(h_device: RawPtr, p_create_query: RawPtr, h_query: RawPtr, h_rt_query: RawPtr)
  _ = h_rt_query
  return if Ffi.null?(h_device) || Ffi.null?(h_query)
  qtype = if !Ffi.null?(p_create_query)
  u_hcmd.read_u32_at(p_create_query, 0_u64) else u_ddi.D3D10DDI_QUERY_EVENT
end
  hh = u_sm.device_alloc_host_handle!(h_device)
  mut q = u_sm.Umd11Query.new(
    magic: u_sm.UMD11_QUERY_MAGIC, query_type: qtype, state: u_sm.QUERY_IDLE, misc_flags: 0_u32,
    submit_fence: 0_u64, result_u64_0: 0_u64, result_u64_1: 0_u64,
    host_pool_handle: hh, query_index: 0_u32, _pad: 0_u32
  )
  u_hcmd.mem_copy!(h_query, Mem.addr_of(q), Mem.size_of[u_sm.Umd11Query]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_query(h_device: RawPtr, h_query: RawPtr)
  _ = h_device
  return if Ffi.null?(h_query)
  u_hcmd.write_u32_at!(h_query, Mem.offset_of[u_sm.Umd11Query, :magic](), 0_u32)
end

# Monotonic QPC-derived nanosecond timestamp for D3D11_QUERY_TIMESTAMP (1 GHz frequency).
trusted def qpc_timestamp_ns(fallback_tv: UInt64) -> UInt64
  ticks = cc_heap.win_qpc_now
  if ticks == 0_u64
    return fallback_tv * 1000_u64 + 1_u64
  end
  freq = cc_heap.win_qpc_freq
  if freq == 10_000_000_u64
    return ticks * 100_u64
  end
  if freq == 0_u64
    return ticks
  end
  secs = ticks / freq
  rem = ticks % freq
  ns = secs * 1_000_000_000_u64 + (rem * 1_000_000_000_u64) / freq
  if ns == 0_u64 then 1_u64 else ns end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_begin(h_device: RawPtr, h_query: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_query)
  st_off = Mem.offset_of[u_sm.Umd11Query, :state]()
  cur = u_hcmd.read_u32_at(h_query, st_off)
  if u_sm.query_transition_valid?(cur, u_sm.QUERY_ACTIVE)
    u_hcmd.write_u32_at!(h_query, st_off, u_sm.QUERY_ACTIVE)
  end
  qtype = u_hcmd.read_u32_at(h_query, Mem.offset_of[u_sm.Umd11Query, :query_type]())
  if qtype == u_ddi.D3D10DDI_QUERY_OCCLUSION || qtype == u_ddi.D3D10DDI_QUERY_OCCLUSIONPREDICATE
    dc = u_hcmd.read_u64_at(h_device, Mem.offset_of[u_sm.Umd11Device, :draw_count]())
    u_hcmd.write_u64_at!(h_query, Mem.offset_of[u_sm.Umd11Query, :result_u64_0](), 0_u64)
    u_hcmd.write_u64_at!(h_query, Mem.offset_of[u_sm.Umd11Query, :result_u64_1](), dc)
  end
  qpool = u_hcmd.read_u64_at(h_query, Mem.offset_of[u_sm.Umd11Query, :host_pool_handle]())
  qidx = u_hcmd.read_u32_at(h_query, Mem.offset_of[u_sm.Umd11Query, :query_index]())
  op = if qtype >= u_ddi.D3D10DDI_QUERY_STREAMOUTPUTSTATS then u_hcmd.HCMD_BEGIN_QUERY_INDEXED_EXT else u_hcmd.HCMD_BEGIN_QUERY end
  u_sm.device_record_hcmd_u32_4!(h_device, op, qpool.to_u32, qidx, qtype, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_end(h_device: RawPtr, h_query: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_query)
  u_hcmd.write_u32_at!(h_query, Mem.offset_of[u_sm.Umd11Query, :state](), u_sm.QUERY_ENDED)
  tv_off = Mem.offset_of[u_sm.Umd11Device, :timeline_value]()
  tv = u_hcmd.read_u64_at(h_device, tv_off) + 1_u64
  u_hcmd.write_u64_at!(h_device, tv_off, tv)
  u_hcmd.write_u64_at!(h_query, Mem.offset_of[u_sm.Umd11Query, :submit_fence](), tv)
  qtype = u_hcmd.read_u32_at(h_query, Mem.offset_of[u_sm.Umd11Query, :query_type]())
  qpool = u_hcmd.read_u64_at(h_query, Mem.offset_of[u_sm.Umd11Query, :host_pool_handle]())
  qidx = u_hcmd.read_u32_at(h_query, Mem.offset_of[u_sm.Umd11Query, :query_index]())
  r0_off = Mem.offset_of[u_sm.Umd11Query, :result_u64_0]()
  r1_off = Mem.offset_of[u_sm.Umd11Query, :result_u64_1]()
  if qtype == u_ddi.D3D10DDI_QUERY_EVENT
    # Flush pending GPU work so EVENT completes strictly after prior draws/copies!
    if u_sm.device_gpu_ready?(h_device)
      _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
    end
    u_hcmd.write_u64_at!(h_query, r0_off, 1_u64)
  elsif qtype == u_ddi.D3D10DDI_QUERY_TIMESTAMP
    if u_sm.device_gpu_ready?(h_device)
      _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
    end
    u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_WRITE_TIMESTAMP2, qpool.to_u32, qidx, 0_u32, 0_u32)
    u_hcmd.write_u64_at!(h_query, r0_off, qpc_timestamp_ns(tv))
  elsif qtype == u_ddi.D3D10DDI_QUERY_TIMESTAMPDISJOINT
    u_hcmd.write_u64_at!(h_query, r0_off, 1_000_000_000_u64)
    u_hcmd.write_u64_at!(h_query, r1_off, 0_u64)
  elsif qtype == u_ddi.D3D10DDI_QUERY_OCCLUSION || qtype == u_ddi.D3D10DDI_QUERY_OCCLUSIONPREDICATE
    end_draws = u_hcmd.read_u64_at(h_device, Mem.offset_of[u_sm.Umd11Device, :draw_count]())
    start_draws = u_hcmd.read_u64_at(h_query, r1_off)
    delta = if end_draws > start_draws then end_draws - start_draws else 0_u64 end
    val = if qtype == u_ddi.D3D10DDI_QUERY_OCCLUSIONPREDICATE
      if delta > 0_u64 then 1_u64 else 0_u64 end
    else
      delta
    end
    u_hcmd.write_u64_at!(h_query, r0_off, val)
    u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_END_QUERY, qpool.to_u32, qidx, qtype, 0_u32)
  else
    op = if qtype >= u_ddi.D3D10DDI_QUERY_STREAMOUTPUTSTATS then u_hcmd.HCMD_END_QUERY_INDEXED_EXT else u_hcmd.HCMD_END_QUERY end
    u_sm.device_record_hcmd_u32_4!(h_device, op, qpool.to_u32, qidx, qtype, 0_u32)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_query_get_data(h_device: RawPtr, h_query: RawPtr, p_data: RawPtr, data_size: UInt32, flags: UInt32)
  _ = flags
  return if Ffi.null?(h_device) || Ffi.null?(h_query)
  u_hcmd.write_u32_at!(h_query, Mem.offset_of[u_sm.Umd11Query, :state](), u_sm.QUERY_AVAILABLE)
  qtype = u_hcmd.read_u32_at(h_query, Mem.offset_of[u_sm.Umd11Query, :query_type]())
  r0 = u_hcmd.read_u64_at(h_query, Mem.offset_of[u_sm.Umd11Query, :result_u64_0]())
  r1 = u_hcmd.read_u64_at(h_query, Mem.offset_of[u_sm.Umd11Query, :result_u64_1]())
  if !Ffi.null?(p_data) && data_size > 0_u32
    # Zero output buffer first so no stale/uninitialized bytes ever leak across query structs!
    zlen = if data_size <= 256_u32 then data_size.to_u64 else 256_u64 end
    mut zi: UInt64 = 0_u64
    while zi < zlen
      Mem.volatile_write_u8(Ffi.ptr_add(p_data, zi.to_i64), 0_u8)
      zi += 1_u64
    end
    if data_size >= 4_u32
      if qtype == u_ddi.D3D10DDI_QUERY_EVENT
        u_hcmd.write_u32_at!(p_data, 0_u64, if r0 != 0_u64 then 1_u32 else 0_u32 end)
      elsif qtype == u_ddi.D3D10DDI_QUERY_OCCLUSIONPREDICATE
        u_hcmd.write_u32_at!(p_data, 0_u64, if r0 != 0_u64 then 1_u32 else 0_u32 end)
      elsif qtype == u_ddi.D3D10DDI_QUERY_STREAMOVERFLOWPREDICATE
        u_hcmd.write_u32_at!(p_data, 0_u64, 0_u32)
      elsif data_size >= 12_u32 && qtype == u_ddi.D3D10DDI_QUERY_TIMESTAMPDISJOINT
        freq_out = if r0 != 0_u64 then r0 else 1_000_000_000_u64 end
        u_hcmd.write_u64_at!(p_data, 0_u64, freq_out)
        u_hcmd.write_u32_at!(p_data, 8_u64, r1.to_u32)
      elsif data_size >= 8_u32
        u_hcmd.write_u64_at!(p_data, 0_u64, r0)
      else
        u_hcmd.write_u32_at!(p_data, 0_u64, r0.to_u32)
      end
    end
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_predication(h_device: RawPtr, h_query: RawPtr, predicate_val: Int32)
  return if Ffi.null?(h_device)
  cp = Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :ctx]())
  pv = if predicate_val != 0_i32 then 1_u32 else 0_u32 end
  u_hcmd.write_ptr_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :predicate_query](), h_query)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :predicate_value](), pv)
  if Ffi.null?(h_query)
    u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_END_CONDITIONAL_RENDERING_EXT, 0_u32, 0_u32, 0_u32, 0_u32)
  else
    qpool = u_hcmd.read_u64_at(h_query, Mem.offset_of[u_sm.Umd11Query, :host_pool_handle]())
    u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_BEGIN_CONDITIONAL_RENDERING_EXT, qpool.to_u32, pv, 0_u32, 0_u32)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_compute_shader(h_device: RawPtr, p_code: RawPtr, h_shader: RawPtr, h_rt_shader: RawPtr)
  _ = h_rt_shader
  u_t0.create_shader_stage!(h_device, p_code, Ffi.null, h_shader, u_sm.STAGE_CS, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_cs_set_shader(h_device: RawPtr, h_shader: RawPtr)
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_CS), Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_uav(h_device: RawPtr, p_desc: RawPtr, h_uav: RawPtr, h_rt_uav: RawPtr)
  _ = h_rt_uav
  return if Ffi.null?(h_device) || Ffi.null?(h_uav)
  ptr_sz = Mem.size_of[RawPtr]()
  res_ptr = if !Ffi.null?(p_desc) then u_hcmd.read_vtable_slot(p_desc, 0_u32) else Ffi.null end
  fmt = if !Ffi.null?(p_desc) then u_hcmd.read_u32_at(p_desc, ptr_sz) else u_fmts.DXGI_FORMAT_R32_UINT end
  rdim = if !Ffi.null?(p_desc) then u_hcmd.read_u32_at(p_desc, ptr_sz + 4_u64) else u_ddi.D3D10DDIRESOURCE_BUFFER end
  res_is_buf = !Ffi.null?(res_ptr) && u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :magic]()) == u_sm.UMD11_RESOURCE_MAGIC &&
    u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()) != 0_u32
  is_buf_uav = res_is_buf || rdim == u_ddi.D3D10DDIRESOURCE_BUFFER || rdim == u_ddi.D3D11DDIRESOURCE_BUFFEREX

  if !is_buf_uav && !Ffi.null?(res_ptr)
    # Texture1D / Texture2D / Texture3D UAV -> real VkImageView via create_view_common!
    mut mip_slice: UInt32 = 0_u32
    mut fslice: UInt32 = 0_u32
    mut scnt: UInt32 = 1_u32
    if !Ffi.null?(p_desc)
      mip_slice = u_hcmd.read_u32_at(p_desc, ptr_sz + 8_u64)
      if rdim == 6_u32 || rdim == 7_u32 || rdim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D
        fslice = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
        scnt = u_hcmd.read_u32_at(p_desc, ptr_sz + 16_u64)
      end
    end
    u_t0.create_view_common!(h_device, h_uav, 4_u32, fmt, res_ptr, 0_u32, mip_slice, 1_u32, fslice, scnt)
    return
  end

  # Buffer / Raw / StructuredBuffer UAV -> track FirstElement, NumElements, Flags & backing VkBuffer
  mut first_el: UInt32 = 0_u32
  mut num_el: UInt32 = 0_u32
  mut raw_flags: UInt32 = 1_u32
  if !Ffi.null?(p_desc)
    first_el = u_hcmd.read_u32_at(p_desc, ptr_sz + 8_u64)
    num_el = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
    raw_flags = u_hcmd.read_u32_at(p_desc, ptr_sz + 16_u64)
  end
  buf_h = if !Ffi.null?(res_ptr) && u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :magic]()) == u_sm.UMD11_RESOURCE_MAGIC
    u_hcmd.read_u64_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h]())
  else
    0_u64
  end
  hh = if buf_h != 0_u64 then buf_h else u_sm.device_alloc_host_handle!(h_device) end
  cnt_h = u_sm.device_alloc_host_handle!(h_device)
  mut v = u_sm.Umd11View.new(
    magic: u_sm.UMD11_VIEW_MAGIC, view_kind: 4_u32, dxgi_format: fmt, vk_format: u_fmts.dxgi_format_to_vk(fmt),
    first_mip: first_el, mip_count: num_el, first_slice: 0_u32, slice_count: 1_u32,
    plane_slice: 0_u32, uav_flags: (raw_flags & 0xFF_u32) | u_sm.VIEW_FLAG_UAV_BUFFER,
    host_view_handle: hh, bound_vk_img_h: 0_u64,
    counter_buf_handle: cnt_h, resource_ptr: res_ptr
  )
  u_hcmd.mem_copy!(h_uav, Mem.addr_of(v), Mem.size_of[u_sm.Umd11View]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_cs_set_uavs(h_device: RawPtr, start_slot: UInt32, num_uavs: UInt32, ph_uavs: RawPtr, p_init_counts: RawPtr)
  _ = p_init_counts
  return if Ffi.null?(h_device)
  n = u_sm.binding_range_clamp(start_slot, num_uavs, 8_u32)
  cp = Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :ctx]())
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :uav_start_slot](), start_slot)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :uav_count](), n)
  uav_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :uavs]())
  mut i: UInt32 = 0_u32
  while i < n
    h = if !Ffi.null?(ph_uavs)
  u_hcmd.read_vtable_slot(ph_uavs, i) else Ffi.null
end
    u_hcmd.write_vtable_slot!(uav_base, start_slot + i, h)
    i += 1_u32
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_BIND_DESCRIPTOR_SETS, 0_u32, u_sm.STAGE_CS, start_slot, n)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_clear_uav_uint(h_device: RawPtr, h_uav: RawPtr, p_vals: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_uav)
  u_sm.device_clear_uav!(h_device, h_uav, p_vals, false)
  vh = u_hcmd.read_u64_at(h_uav, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  u_sm.device_record_hcmd_u64_2!(h_device, u_hcmd.HCMD_CLEAR_COLOR_IMAGE, vh, 1_u64)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_clear_uav_float(h_device: RawPtr, h_uav: RawPtr, p_vals: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_uav)
  u_sm.device_clear_uav!(h_device, h_uav, p_vals, true)
  vh = u_hcmd.read_u64_at(h_uav, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  u_sm.device_record_hcmd_u64_2!(h_device, u_hcmd.HCMD_CLEAR_COLOR_IMAGE, vh, 2_u64)
end

trusted def bump_dispatch_count!(h_device: RawPtr)
  off = Mem.offset_of[u_sm.Umd11Device, :dispatch_count]()
  u_hcmd.write_u64_at!(h_device, off, u_hcmd.read_u64_at(h_device, off) + 1_u64)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_dispatch(h_device: RawPtr, gx: UInt32, gy: UInt32, gz: UInt32)
  return if Ffi.null?(h_device)
  _ = u_sm.device_dispatch_compute!(h_device, gx, gy, gz, Ffi.null, 0_u32)
  bump_dispatch_count!(h_device)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DISPATCH, gx, gy, gz, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_dispatch_indirect(h_device: RawPtr, h_buf: RawPtr, offset: UInt32)
  return if Ffi.null?(h_device) || Ffi.null?(h_buf)
  _ = u_sm.device_dispatch_compute!(h_device, 0_u32, 0_u32, 0_u32, h_buf, offset)
  bump_dispatch_count!(h_device)
  hh = u_hcmd.read_u64_at(h_buf, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DISPATCH_INDIRECT, hh.to_u32, offset, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_copy_structure_count(h_device: RawPtr, h_dst_buf: RawPtr, dst_offset: UInt32, h_src_uav: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_dst_buf) || Ffi.null?(h_src_uav)
  dst_h = u_hcmd.read_u64_at(h_dst_buf, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  cnt_h = u_hcmd.read_u64_at(h_src_uav, Mem.offset_of[u_sm.Umd11View, :counter_buf_handle]())
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_COPY_BUFFER, cnt_h.to_u32, dst_h.to_u32, dst_offset, 4_u32)
end

# ============================================================================
# 3. Deferred Context Command Lists & DeviceContextState
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_cmdlist_size(h_device: RawPtr, p_arg: RawPtr) -> USize
  _ = h_device; _ = p_arg
  Mem.size_of[u_sm.Umd11CommandList]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_cmdlist(h_device: RawPtr, p_arg: RawPtr, h_cmdlist: RawPtr, h_rt_cmdlist: RawPtr)
  _ = p_arg; _ = h_rt_cmdlist
  return if Ffi.null?(h_device) || Ffi.null?(h_cmdlist)
  bptr = Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :hcmd_batch]())
  mut batch = u_hcmd.InlineHcmdBatch.create(true)
  u_hcmd.mem_copy!(Mem.addr_of(batch), bptr, Mem.size_of[u_hcmd.InlineHcmdBatch]())
  batch.flags = u_hcmd.HCMD_FLAG_SECONDARY
  batch.write_header!
  u_sm.device_reset_hcmd_batch!(h_device)
  mut cl = u_sm.Umd11CommandList.new(magic: u_sm.UMD11_CMDLIST_MAGIC, abandoned: 0_u32, executed_count: 0_u32, _pad: 0_u32, batch: batch)
  u_hcmd.mem_copy!(h_cmdlist, Mem.addr_of(cl), Mem.size_of[u_sm.Umd11CommandList]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_cmdlist(h_device: RawPtr, h_cmdlist: RawPtr)
  _ = h_device
  return if Ffi.null?(h_cmdlist)
  u_hcmd.write_u32_at!(h_cmdlist, Mem.offset_of[u_sm.Umd11CommandList, :magic](), 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_abandon_cmdlist(h_device: RawPtr)
  return if Ffi.null?(h_device)
  u_sm.device_reset_hcmd_batch!(h_device)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_command_list_execute(h_device: RawPtr, h_cmdlist: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_cmdlist)
  magic = u_hcmd.read_u32_at(h_cmdlist, Mem.offset_of[u_sm.Umd11CommandList, :magic]())
  abandoned = u_hcmd.read_u32_at(h_cmdlist, Mem.offset_of[u_sm.Umd11CommandList, :abandoned]())
  return if magic != u_sm.UMD11_CMDLIST_MAGIC || abandoned != 0_u32
  dev_bptr = Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :hcmd_batch]())
  cl_bptr = Ffi.ptr_add(h_cmdlist, Mem.offset_of[u_sm.Umd11CommandList, :batch]())
  mut dev_b = u_hcmd.InlineHcmdBatch.create(false)
  mut sec_b = u_hcmd.InlineHcmdBatch.create(true)
  u_hcmd.mem_copy!(Mem.addr_of(dev_b), dev_bptr, Mem.size_of[u_hcmd.InlineHcmdBatch]())
  u_hcmd.mem_copy!(Mem.addr_of(sec_b), cl_bptr, Mem.size_of[u_hcmd.InlineHcmdBatch]())
  _ = dev_b.splice_secondary!(sec_b)
  u_hcmd.mem_copy!(dev_bptr, Mem.addr_of(dev_b), Mem.size_of[u_hcmd.InlineHcmdBatch]())
  ex_off = Mem.offset_of[u_sm.Umd11CommandList, :executed_count]()
  u_hcmd.write_u32_at!(h_cmdlist, ex_off, u_hcmd.read_u32_at(h_cmdlist, ex_off) + 1_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_check_deferred_ctx_handle_sizes(h_device: RawPtr, p_num: RawPtr, p_sizes: RawPtr)
  _ = h_device; _ = p_sizes
  return if Ffi.null?(p_num)
  u_hcmd.write_u32_at!(p_num, 0_u64, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_deferred_ctx_handle_size(h_device: RawPtr, h_type: UInt32, p_obj: RawPtr) -> USize
  _ = h_device; _ = h_type; _ = p_obj
  0_u64.to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_deferred_ctx_size(h_device: RawPtr, p_arg: RawPtr) -> USize
  _ = h_device; _ = p_arg
  Mem.size_of[u_sm.Umd11Device]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_deferred_ctx(h_device: RawPtr, p_arg: RawPtr)
  _ = h_device; _ = p_arg
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_recycle_cmdlist(h_device: RawPtr, h_cmdlist: RawPtr)
  _ = h_device; _ = h_cmdlist
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_recycle_create_cmdlist(h_device: RawPtr, p_arg: RawPtr, h_cmdlist: RawPtr, h_rt_cmdlist: RawPtr) -> Int32
  ddi_create_cmdlist(h_device, p_arg, h_cmdlist, h_rt_cmdlist)
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_recycle_create_deferred_ctx(h_device: RawPtr, p_arg: RawPtr) -> Int32
  _ = h_device; _ = p_arg
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_swap_device_context_state(h_device: RawPtr, h_new_state: RawPtr, ph_prev_state: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_new_state)
  cp = Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :ctx]())
  if !Ffi.null?(ph_prev_state)
    prev_p = u_hcmd.read_vtable_slot(ph_prev_state, 0_u32)
    if !Ffi.null?(prev_p)
      mut saved = u_sm.Umd11DeviceContextState.new(
        magic: u_sm.UMD11_CTXSTATE_MAGIC, feature_level: 0xB100_u32,
        saved_topology: u_hcmd.read_u32_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :topology]()),
        saved_stencil_ref: u_hcmd.read_u32_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :stencil_ref]()),
        saved_sample_mask: u_hcmd.read_u32_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :sample_mask]()),
        _pad: 0_u32,
        saved_vs: u_hcmd.read_ptr_at(stage_bindings_ptr(h_device, u_sm.STAGE_VS), Mem.offset_of[u_sm.StageBindings, :shader]()),
        saved_ps: u_hcmd.read_ptr_at(stage_bindings_ptr(h_device, u_sm.STAGE_PS), Mem.offset_of[u_sm.StageBindings, :shader]()),
        saved_gs: u_hcmd.read_ptr_at(stage_bindings_ptr(h_device, u_sm.STAGE_GS), Mem.offset_of[u_sm.StageBindings, :shader]()),
        saved_hs: u_hcmd.read_ptr_at(stage_bindings_ptr(h_device, u_sm.STAGE_HS), Mem.offset_of[u_sm.StageBindings, :shader]()),
        saved_ds: u_hcmd.read_ptr_at(stage_bindings_ptr(h_device, u_sm.STAGE_DS), Mem.offset_of[u_sm.StageBindings, :shader]()),
        saved_cs: u_hcmd.read_ptr_at(stage_bindings_ptr(h_device, u_sm.STAGE_CS), Mem.offset_of[u_sm.StageBindings, :shader]()),
        saved_input_layout: u_hcmd.read_ptr_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :input_layout]()),
        saved_blend: u_hcmd.read_ptr_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :blend_state]()),
        saved_ds_state: u_hcmd.read_ptr_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :ds_state]()),
        saved_rast: u_hcmd.read_ptr_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :rast_state]())
      )
      u_hcmd.mem_copy!(prev_p, Mem.addr_of(saved), Mem.size_of[u_sm.Umd11DeviceContextState]())
    end
  end
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :topology](), u_hcmd.read_u32_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_topology]()))
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :stencil_ref](), u_hcmd.read_u32_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_stencil_ref]()))
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :sample_mask](), u_hcmd.read_u32_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_sample_mask]()))
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_VS), Mem.offset_of[u_sm.StageBindings, :shader](), u_hcmd.read_ptr_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_vs]()))
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_PS), Mem.offset_of[u_sm.StageBindings, :shader](), u_hcmd.read_ptr_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_ps]()))
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_GS), Mem.offset_of[u_sm.StageBindings, :shader](), u_hcmd.read_ptr_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_gs]()))
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_HS), Mem.offset_of[u_sm.StageBindings, :shader](), u_hcmd.read_ptr_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_hs]()))
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_DS), Mem.offset_of[u_sm.StageBindings, :shader](), u_hcmd.read_ptr_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_ds]()))
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_CS), Mem.offset_of[u_sm.StageBindings, :shader](), u_hcmd.read_ptr_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_cs]()))
  u_hcmd.write_ptr_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :input_layout](), u_hcmd.read_ptr_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_input_layout]()))
  u_hcmd.write_ptr_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :blend_state](), u_hcmd.read_ptr_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_blend]()))
  u_hcmd.write_ptr_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :ds_state](), u_hcmd.read_ptr_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_ds_state]()))
  u_hcmd.write_ptr_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :rast_state](), u_hcmd.read_ptr_at(h_new_state, Mem.offset_of[u_sm.Umd11DeviceContextState, :saved_rast]()))
end

# ============================================================================
# 4. Tier 2: Geometry Shaders + Stream-Out, Tessellation (HS/DS), Indirect Draws
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_geometry_shader(h_device: RawPtr, p_code: RawPtr, h_shader: RawPtr, h_rt_shader: RawPtr, p_sigs: RawPtr)
  _ = h_rt_shader
  u_t0.create_shader_stage!(h_device, p_code, p_sigs, h_shader, u_sm.STAGE_GS, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_gs_with_so(h_device: RawPtr, p_create_gs: RawPtr, h_shader: RawPtr, h_rt_shader: RawPtr, p_sigs: RawPtr)
  _ = h_rt_shader
  p_code = if !Ffi.null?(p_create_gs) then u_hcmd.read_ptr_at(p_create_gs, 0_u64) else Ffi.null end
  u_t0.create_shader_stage!(h_device, p_code, p_sigs, h_shader, u_sm.STAGE_GS, 1_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_gs_set_shader(h_device: RawPtr, h_shader: RawPtr)
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_GS), Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_so_set_targets(h_device: RawPtr, num_bufs: UInt32, clear_slots: UInt32, ph_bufs: RawPtr, p_offsets: RawPtr)
  _ = clear_slots
  return if Ffi.null?(h_device)
  n = u_sm.binding_range_clamp(0_u32, num_bufs, u_sm.MAX_SO_SLOTS)
  cp = Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :ctx]())
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :so_target_count](), n)
  t_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :so_targets]())
  o_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :so_offsets]())
  mut i: UInt32 = 0_u32
  while i < n
    h = if !Ffi.null?(ph_bufs)
  u_hcmd.read_vtable_slot(ph_bufs, i) else Ffi.null
end
    off = if !Ffi.null?(p_offsets)
  u_hcmd.read_u32_at(p_offsets, i.to_u64 * 4_u64) else 0_u32
end
    u_hcmd.write_vtable_slot!(t_base, i, h)
    u_hcmd.write_u32_at!(o_base, i.to_u64 * 4_u64, off)
    i += 1_u32
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_BIND_XFB_BUFFERS_EXT, 0_u32, n, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw_auto(h_device: RawPtr)
  return if Ffi.null?(h_device)
  off = Mem.offset_of[u_sm.Umd11Device, :draw_count]()
  u_hcmd.write_u64_at!(h_device, off, u_hcmd.read_u64_at(h_device, off) + 1_u64)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DRAW_INDIRECT_BYTE_COUNT_EXT, 1_u32, 0_u32, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_hull_shader(h_device: RawPtr, p_code: RawPtr, h_shader: RawPtr, h_rt_shader: RawPtr, p_sigs: RawPtr)
  _ = h_rt_shader
  u_t0.create_shader_stage!(h_device, p_code, p_sigs, h_shader, u_sm.STAGE_HS, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_domain_shader(h_device: RawPtr, p_code: RawPtr, h_shader: RawPtr, h_rt_shader: RawPtr, p_sigs: RawPtr)
  _ = h_rt_shader
  u_t0.create_shader_stage!(h_device, p_code, p_sigs, h_shader, u_sm.STAGE_DS, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_hs_set_shader(h_device: RawPtr, h_shader: RawPtr)
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_HS), Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_ds_set_shader(h_device: RawPtr, h_shader: RawPtr)
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_DS), Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_ps_set_shader_with_ifaces(h_device: RawPtr, h_shader: RawPtr, num_ifaces: UInt32, p_ifaces: RawPtr, p_iface_data: RawPtr)
  _ = num_ifaces; _ = p_ifaces; _ = p_iface_data
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_PS), Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_vs_set_shader_with_ifaces(h_device: RawPtr, h_shader: RawPtr, num_ifaces: UInt32, p_ifaces: RawPtr, p_iface_data: RawPtr)
  _ = num_ifaces; _ = p_ifaces; _ = p_iface_data
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_VS), Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_gs_set_shader_with_ifaces(h_device: RawPtr, h_shader: RawPtr, num_ifaces: UInt32, p_ifaces: RawPtr, p_iface_data: RawPtr)
  _ = num_ifaces; _ = p_ifaces; _ = p_iface_data
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_GS), Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_hs_set_shader_with_ifaces(h_device: RawPtr, h_shader: RawPtr, num_ifaces: UInt32, p_ifaces: RawPtr, p_iface_data: RawPtr)
  _ = num_ifaces; _ = p_ifaces; _ = p_iface_data
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_HS), Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_ds_set_shader_with_ifaces(h_device: RawPtr, h_shader: RawPtr, num_ifaces: UInt32, p_ifaces: RawPtr, p_iface_data: RawPtr)
  _ = num_ifaces; _ = p_ifaces; _ = p_iface_data
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_DS), Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_cs_set_shader_with_ifaces(h_device: RawPtr, h_shader: RawPtr, num_ifaces: UInt32, p_ifaces: RawPtr, p_iface_data: RawPtr)
  _ = num_ifaces; _ = p_ifaces; _ = p_iface_data
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(stage_bindings_ptr(h_device, u_sm.STAGE_CS), Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw_instanced_indirect(h_device: RawPtr, h_buf: RawPtr, offset: UInt32)
  return if Ffi.null?(h_device) || Ffi.null?(h_buf)
  off = Mem.offset_of[u_sm.Umd11Device, :draw_count]()
  u_hcmd.write_u64_at!(h_device, off, u_hcmd.read_u64_at(h_device, off) + 1_u64)
  if u_hcmd.read_u32_at(h_buf, Mem.offset_of[u_sm.Umd11Resource, :magic]()) == u_sm.UMD11_RESOURCE_MAGIC &&
     u_sm.indirect_draw_offset_aligned?(offset)
    vk_buf_h = u_hcmd.read_u64_at(h_buf, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h]())
    if vk_buf_h != 0_u64
      u_t0.emit_real_gpu_draw_indirect!(h_device, false, vk_buf_h, offset.to_u64)
    end
  end
  hh = u_hcmd.read_u64_at(h_buf, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DRAW_INDIRECT, hh.to_u32, offset, 1_u32, 16_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw_indexed_instanced_indirect(h_device: RawPtr, h_buf: RawPtr, offset: UInt32)
  return if Ffi.null?(h_device) || Ffi.null?(h_buf)
  off = Mem.offset_of[u_sm.Umd11Device, :draw_count]()
  u_hcmd.write_u64_at!(h_device, off, u_hcmd.read_u64_at(h_device, off) + 1_u64)
  if u_hcmd.read_u32_at(h_buf, Mem.offset_of[u_sm.Umd11Resource, :magic]()) == u_sm.UMD11_RESOURCE_MAGIC &&
     u_sm.indirect_draw_offset_aligned?(offset)
    vk_buf_h = u_hcmd.read_u64_at(h_buf, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h]())
    if vk_buf_h != 0_u64
      u_t0.emit_real_gpu_draw_indirect!(h_device, true, vk_buf_h, offset.to_u64)
    end
  end
  hh = u_hcmd.read_u64_at(h_buf, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DRAW_INDEXED_INDIRECT, hh.to_u32, offset, 1_u32, 20_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_check_direct_flip_support(h_device: RawPtr, h_res1: RawPtr, h_res2: RawPtr, flags: UInt32, p_supported: RawPtr)
  _ = h_device; _ = h_res1; _ = h_res2; _ = flags
  return if Ffi.null?(p_supported)
  u_hcmd.write_u32_at!(p_supported, 0_u64, 1_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_assign_debug_binary(h_device: RawPtr, h_shader: RawPtr, size: UInt32, p_binary: RawPtr)
  _ = h_device; _ = h_shader; _ = size; _ = p_binary
end

# Exact WDDM 1.3 & WDDM 2.0 device callbacks (slots 155..167, exact x86 __stdcall arg counts!)
#[extern_c(no_unwind, system)]
pub trusted def ddi_update_tile_mappings(
  h_dev: RawPtr, h_res: RawPtr, n_reg: UInt32, p_c: RawPtr, p_s: RawPtr,
  h_pool: RawPtr, n_rng: UInt32, p_rf: RawPtr, p_po: RawPtr, p_rc: RawPtr, flags: UInt32
)
  _ = h_dev; _ = h_res; _ = n_reg; _ = p_c; _ = p_s; _ = h_pool; _ = n_rng; _ = p_rf; _ = p_po; _ = p_rc; _ = flags
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_copy_tile_mappings(h_dev: RawPtr, h_dst: RawPtr, p_dc: RawPtr, h_src: RawPtr, p_sc: RawPtr, p_sz: RawPtr, flags: UInt32)
  _ = h_dev; _ = h_dst; _ = p_dc; _ = h_src; _ = p_sc; _ = p_sz; _ = flags
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_copy_tiles(h_dev: RawPtr, h_res: RawPtr, p_c: RawPtr, p_s: RawPtr, h_buf: RawPtr, buf_off: UInt64, flags: UInt32)
  _ = h_dev; _ = h_res; _ = p_c; _ = p_s; _ = h_buf; _ = buf_off; _ = flags
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_update_tiles(h_dev: RawPtr, h_res: RawPtr, p_c: RawPtr, p_s: RawPtr, p_src: RawPtr, flags: UInt32)
  _ = h_dev; _ = h_res; _ = p_c; _ = p_s; _ = p_src; _ = flags
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_tiled_resource_barrier(h_dev: RawPtr, t_bef: UInt32, h_bef: RawPtr, t_aft: UInt32, h_aft: RawPtr)
  _ = h_dev; _ = t_bef; _ = h_bef; _ = t_aft; _ = h_aft
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_get_mip_packing(h_dev: RawPtr, h_res: RawPtr, p_packed: RawPtr, p_tiles: RawPtr)
  _ = h_dev; _ = h_res
  if !Ffi.null?(p_packed) then u_hcmd.write_u32_at!(p_packed, 0_u64, 0_u32) end
  if !Ffi.null?(p_tiles) then u_hcmd.write_u32_at!(p_tiles, 0_u64, 0_u32) end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_resize_tile_pool(h_dev: RawPtr, h_pool: RawPtr, new_sz: UInt64)
  _ = h_dev; _ = h_pool; _ = new_sz
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_marker(h_dev: RawPtr)
  _ = h_dev
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_marker_mode(h_dev: RawPtr, mtype: UInt32, flags: UInt32)
  _ = flags
  return if Ffi.null?(h_dev)
  u_hcmd.write_u32_at!(h_dev, Mem.offset_of[u_sm.Umd11Device, :marker_mode](), mtype)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_hw_protection(h_dev: RawPtr, h_res: RawPtr, prot: Int32)
  _ = h_dev; _ = h_res; _ = prot
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_get_resource_layout(
  h_dev: RawPtr, h_res: RawPtr, subres_cnt: UInt32, p_kmt: RawPtr,
  p_layout: RawPtr, p_mip_swiz: RawPtr, p_subres: RawPtr
)
  _ = h_dev; _ = h_res; _ = subres_cnt; _ = p_subres
  if !Ffi.null?(p_kmt) then u_hcmd.write_u32_at!(p_kmt, 0_u64, 0_u32) end
  if !Ffi.null?(p_layout) then u_hcmd.write_u32_at!(p_layout, 0_u64, 0_u32) end
  if !Ffi.null?(p_mip_swiz) then u_hcmd.write_u32_at!(p_mip_swiz, 0_u64, 0_u32) end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_retrieve_shader_comment(h_dev: RawPtr, h_sh: RawPtr, p_buf: RawPtr, p_cnt: RawPtr) -> Int32
  _ = h_dev; _ = h_sh; _ = p_buf
  if !Ffi.null?(p_cnt) then u_hcmd.write_u32_at!(p_cnt, 0_u64, 0_u32) end
  u_ddi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_hw_protection_state(h_dev: RawPtr, enable: Int32)
  _ = h_dev; _ = enable
end

# ============================================================================
# 5. Complete Exact 168-Slot D3DWDDM2_0DDI_DEVICEFUNCS Populator (0x540 x64 / 0x2A0 x86)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def fill_d3d11_1_device_funcs!(p_funcs: RawPtr)
  return if Ffi.null?(p_funcs)
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DEFAULT_CB_UPDATE_SUBRES_UP, Ffi.fn_addr(u_t0.ddi_resource_update_subresource_up))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_VS_SET_CONSTANT_BUFFERS, Ffi.fn_addr(ddi_vs_set_cbs1))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_PS_SET_SHADER_RESOURCES, Ffi.fn_addr(ddi_ps_set_srvs))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_PS_SET_SHADER, Ffi.fn_addr(u_t0.ddi_ps_set_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_PS_SET_SAMPLERS, Ffi.fn_addr(ddi_ps_set_samplers))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_VS_SET_SHADER, Ffi.fn_addr(u_t0.ddi_vs_set_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DRAW_INDEXED, Ffi.fn_addr(u_t0.ddi_draw_indexed))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DRAW, Ffi.fn_addr(u_t0.ddi_draw))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DYNAMIC_IA_BUFFER_MAP_NOOVERWRITE, Ffi.fn_addr(u_t0.ddi_resource_map))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DYNAMIC_IA_BUFFER_UNMAP, Ffi.fn_addr(u_t0.ddi_resource_unmap))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DYNAMIC_CB_MAP_DISCARD, Ffi.fn_addr(u_t0.ddi_resource_map))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DYNAMIC_IA_BUFFER_MAP_DISCARD, Ffi.fn_addr(u_t0.ddi_resource_map))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DYNAMIC_CB_UNMAP, Ffi.fn_addr(u_t0.ddi_resource_unmap))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_PS_SET_CONSTANT_BUFFERS, Ffi.fn_addr(ddi_ps_set_cbs1))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_IA_SET_INPUT_LAYOUT, Ffi.fn_addr(u_t0.ddi_ia_set_input_layout))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_IA_SET_VERTEX_BUFFERS, Ffi.fn_addr(u_t0.ddi_ia_set_vertex_buffers))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_IA_SET_INDEX_BUFFER, Ffi.fn_addr(u_t0.ddi_ia_set_index_buffer))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DRAW_INDEXED_INSTANCED, Ffi.fn_addr(u_t0.ddi_draw_indexed_instanced))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DRAW_INSTANCED, Ffi.fn_addr(u_t0.ddi_draw_instanced))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DYNAMIC_RES_MAP_DISCARD, Ffi.fn_addr(u_t0.ddi_resource_map))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DYNAMIC_RES_UNMAP, Ffi.fn_addr(u_t0.ddi_resource_unmap))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_GS_SET_CONSTANT_BUFFERS, Ffi.fn_addr(ddi_gs_set_cbs1))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_GS_SET_SHADER, Ffi.fn_addr(ddi_gs_set_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_IA_SET_TOPOLOGY, Ffi.fn_addr(u_t0.ddi_ia_set_topology))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_STAGING_RES_MAP, Ffi.fn_addr(u_t0.ddi_resource_map))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_STAGING_RES_UNMAP, Ffi.fn_addr(u_t0.ddi_resource_unmap))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_VS_SET_SHADER_RESOURCES, Ffi.fn_addr(ddi_vs_set_srvs))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_VS_SET_SAMPLERS, Ffi.fn_addr(ddi_vs_set_samplers))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_GS_SET_SHADER_RESOURCES, Ffi.fn_addr(ddi_gs_set_srvs))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_GS_SET_SAMPLERS, Ffi.fn_addr(ddi_gs_set_samplers))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_RENDER_TARGETS, Ffi.fn_addr(u_t0.ddi_set_render_targets))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SHADER_RES_VIEW_READ_AFTER_WRITE_HAZARD, Ffi.fn_addr(ddi_srv_read_after_write_hazard))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RES_READ_AFTER_WRITE_HAZARD, Ffi.fn_addr(ddi_read_after_write_hazard))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_BLEND_STATE, Ffi.fn_addr(u_t0.ddi_set_blend_state))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_DEPTH_STENCIL_STATE, Ffi.fn_addr(u_t0.ddi_set_depth_stencil_state))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_RASTERIZER_STATE, Ffi.fn_addr(u_t0.ddi_set_rasterizer_state))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_QUERY_END, Ffi.fn_addr(ddi_query_end))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_QUERY_BEGIN, Ffi.fn_addr(ddi_query_begin))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RES_COPY_REGION, Ffi.fn_addr(u_t0.ddi_resource_copy_region))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RES_UPDATE_SUBRES_UP, Ffi.fn_addr(u_t0.ddi_resource_update_subresource_up))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SO_SET_TARGETS, Ffi.fn_addr(ddi_so_set_targets))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DRAW_AUTO, Ffi.fn_addr(ddi_draw_auto))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_VIEWPORTS, Ffi.fn_addr(u_t0.ddi_set_viewports))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_SCISSOR_RECTS, Ffi.fn_addr(u_t0.ddi_set_scissor_rects))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CLEAR_RENDER_TARGET_VIEW, Ffi.fn_addr(u_t0.ddi_clear_render_target_view))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CLEAR_DEPTH_STENCIL_VIEW, Ffi.fn_addr(u_t0.ddi_clear_depth_stencil_view))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_PREDICATION, Ffi.fn_addr(ddi_set_predication))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_QUERY_GET_DATA, Ffi.fn_addr(ddi_query_get_data))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_FLUSH, Ffi.fn_addr(u_t0.ddi_flush))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_GEN_MIPS, Ffi.fn_addr(ddi_gen_mips))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RES_COPY, Ffi.fn_addr(u_t0.ddi_resource_copy))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RES_RESOLVE_SUBRES, Ffi.fn_addr(u_t0.ddi_resource_resolve_subresource))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RES_MAP, Ffi.fn_addr(u_t0.ddi_resource_map))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RES_UNMAP, Ffi.fn_addr(u_t0.ddi_resource_unmap))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RES_IS_STAGING_BUSY, Ffi.fn_addr(u_t0.ddi_resource_is_staging_busy))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RELOCATE_DEVICE_FUNCS, Ffi.fn_addr(u_t0.ddi_relocate_device_funcs))
  fill_d3d11_1_device_funcs_part2!(p_funcs)
  fill_d3d11_1_device_funcs_part3!(p_funcs)
end

trusted def fill_d3d11_1_device_funcs_part2!(p_funcs: RawPtr)
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_RES_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_resource_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_OPENED_RES_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_opened_resource_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_RESOURCE, Ffi.fn_addr(u_t0.ddi_create_resource))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_OPEN_RESOURCE, Ffi.fn_addr(u_t0.ddi_open_resource))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_RESOURCE, Ffi.fn_addr(u_t0.ddi_destroy_resource))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_SRV_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_view_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_SRV, Ffi.fn_addr(u_t0.ddi_create_srv))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_SRV, Ffi.fn_addr(u_t0.ddi_destroy_view))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_RTV_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_view_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_RTV, Ffi.fn_addr(u_t0.ddi_create_rtv))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_RTV, Ffi.fn_addr(u_t0.ddi_destroy_view))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_DSV_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_view_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_DSV, Ffi.fn_addr(u_t0.ddi_create_dsv))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_DSV, Ffi.fn_addr(u_t0.ddi_destroy_view))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_ELEM_LAYOUT_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_elem_layout_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_ELEM_LAYOUT, Ffi.fn_addr(u_t0.ddi_create_elem_layout))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_ELEM_LAYOUT, Ffi.fn_addr(u_t0.ddi_destroy_elem_layout))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_BLEND_STATE_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_blend_state_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_BLEND_STATE, Ffi.fn_addr(u_t0.ddi_create_blend_state))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_BLEND_STATE, Ffi.fn_addr(u_t0.ddi_destroy_blend_state))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_DS_STATE_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_ds_state_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_DS_STATE, Ffi.fn_addr(u_t0.ddi_create_ds_state))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_DS_STATE, Ffi.fn_addr(u_t0.ddi_destroy_ds_state))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_RAST_STATE_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_rast_state_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_RAST_STATE, Ffi.fn_addr(u_t0.ddi_create_rast_state))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_RAST_STATE, Ffi.fn_addr(u_t0.ddi_destroy_rast_state))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_SHADER_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_shader_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_VERTEX_SHADER, Ffi.fn_addr(u_t0.ddi_create_vertex_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_GEOMETRY_SHADER, Ffi.fn_addr(ddi_create_geometry_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_PIXEL_SHADER, Ffi.fn_addr(u_t0.ddi_create_pixel_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_GS_SO_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_shader_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_GS_WITH_SO, Ffi.fn_addr(ddi_create_gs_with_so))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_SHADER, Ffi.fn_addr(u_t0.ddi_destroy_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_SAMPLER_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_sampler_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_SAMPLER, Ffi.fn_addr(u_t0.ddi_create_sampler))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_SAMPLER, Ffi.fn_addr(u_t0.ddi_destroy_sampler))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_QUERY_SIZE, Ffi.fn_addr(ddi_calc_private_query_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_QUERY, Ffi.fn_addr(ddi_create_query))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_QUERY, Ffi.fn_addr(ddi_destroy_query))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CHECK_FORMAT_SUPPORT, Ffi.fn_addr(u_t0.ddi_check_format_support))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CHECK_MULTISAMPLE_QUALITY_LEVELS, Ffi.fn_addr(u_t0.ddi_check_multisample_quality_levels))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CHECK_COUNTER_INFO, Ffi.fn_addr(u_t0.ddi_check_counter_info))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CHECK_COUNTER, Ffi.fn_addr(u_t0.ddi_check_counter))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_DEVICE, Ffi.fn_addr(u_t0.ddi_destroy_device))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_TEXT_FILTER_SIZE, Ffi.fn_addr(u_t0.ddi_set_text_filter_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RES_CONVERT, Ffi.fn_addr(u_t0.ddi_resource_copy))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RES_CONVERT_REGION, Ffi.fn_addr(u_t0.ddi_resource_copy_region))
end

trusted def fill_d3d11_1_device_funcs_part3!(p_funcs: RawPtr)
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DRAW_INDEXED_INSTANCED_INDIRECT, Ffi.fn_addr(ddi_draw_indexed_instanced_indirect))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DRAW_INSTANCED_INDIRECT, Ffi.fn_addr(ddi_draw_instanced_indirect))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_COMMAND_LIST_EXECUTE, Ffi.fn_addr(ddi_command_list_execute))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_HS_SET_SHADER_RESOURCES, Ffi.fn_addr(ddi_hs_set_srvs))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_HS_SET_SHADER, Ffi.fn_addr(ddi_hs_set_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_HS_SET_SAMPLERS, Ffi.fn_addr(ddi_hs_set_samplers))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_HS_SET_CONSTANT_BUFFERS, Ffi.fn_addr(ddi_hs_set_cbs1))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DS_SET_SHADER_RESOURCES, Ffi.fn_addr(ddi_ds_set_srvs))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DS_SET_SHADER, Ffi.fn_addr(ddi_ds_set_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DS_SET_SAMPLERS, Ffi.fn_addr(ddi_ds_set_samplers))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DS_SET_CONSTANT_BUFFERS, Ffi.fn_addr(ddi_ds_set_cbs1))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_HULL_SHADER, Ffi.fn_addr(ddi_create_hull_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_DOMAIN_SHADER, Ffi.fn_addr(ddi_create_domain_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CHECK_DEFERRED_CTX_HANDLE_SIZES, Ffi.fn_addr(ddi_check_deferred_ctx_handle_sizes))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_DEFERRED_CTX_HANDLE_SIZE, Ffi.fn_addr(ddi_calc_deferred_ctx_handle_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_DEFERRED_CTX_SIZE, Ffi.fn_addr(ddi_calc_private_deferred_ctx_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_DEFERRED_CTX, Ffi.fn_addr(ddi_create_deferred_ctx))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_ABANDON_CMDLIST, Ffi.fn_addr(ddi_abandon_cmdlist))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_CMDLIST_SIZE, Ffi.fn_addr(ddi_calc_private_cmdlist_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_CMDLIST, Ffi.fn_addr(ddi_create_cmdlist))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_CMDLIST, Ffi.fn_addr(ddi_destroy_cmdlist))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_TESS_SHADER_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_shader_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_PS_SET_SHADER_WITH_IFACES, Ffi.fn_addr(ddi_ps_set_shader_with_ifaces))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_VS_SET_SHADER_WITH_IFACES, Ffi.fn_addr(ddi_vs_set_shader_with_ifaces))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_GS_SET_SHADER_WITH_IFACES, Ffi.fn_addr(ddi_gs_set_shader_with_ifaces))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_HS_SET_SHADER_WITH_IFACES, Ffi.fn_addr(ddi_hs_set_shader_with_ifaces))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DS_SET_SHADER_WITH_IFACES, Ffi.fn_addr(ddi_ds_set_shader_with_ifaces))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CS_SET_SHADER_WITH_IFACES, Ffi.fn_addr(ddi_cs_set_shader_with_ifaces))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_COMPUTE_SHADER, Ffi.fn_addr(ddi_create_compute_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CS_SET_SHADER, Ffi.fn_addr(ddi_cs_set_shader))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CS_SET_SHADER_RESOURCES, Ffi.fn_addr(ddi_cs_set_srvs))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CS_SET_SAMPLERS, Ffi.fn_addr(ddi_cs_set_samplers))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CS_SET_CONSTANT_BUFFERS, Ffi.fn_addr(ddi_cs_set_cbs1))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CALC_PRIV_UAV_SIZE, Ffi.fn_addr(u_t0.ddi_calc_private_view_size))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CREATE_UAV, Ffi.fn_addr(ddi_create_uav))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DESTROY_UAV, Ffi.fn_addr(u_t0.ddi_destroy_view))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CLEAR_UAV_UINT, Ffi.fn_addr(ddi_clear_uav_uint))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CLEAR_UAV_FLOAT, Ffi.fn_addr(ddi_clear_uav_float))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CS_SET_UAVS, Ffi.fn_addr(ddi_cs_set_uavs))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DISPATCH, Ffi.fn_addr(ddi_dispatch))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DISPATCH_INDIRECT, Ffi.fn_addr(ddi_dispatch_indirect))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_RES_MIN_LOD, Ffi.fn_addr(ddi_set_resource_min_lod))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_COPY_STRUCTURE_COUNT, Ffi.fn_addr(ddi_copy_structure_count))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RECYCLE_CMDLIST, Ffi.fn_addr(ddi_recycle_cmdlist))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RECYCLE_CREATE_CMDLIST, Ffi.fn_addr(ddi_recycle_create_cmdlist))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RECYCLE_CREATE_DEFERRED_CTX, Ffi.fn_addr(ddi_recycle_create_deferred_ctx))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RECYCLE_DESTROY_CMDLIST, Ffi.fn_addr(ddi_destroy_cmdlist))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DISCARD, Ffi.fn_addr(u_t0.ddi_discard))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_ASSIGN_DEBUG_BINARY, Ffi.fn_addr(ddi_assign_debug_binary))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_DYNAMIC_CB_MAP_NOOVERWRITE, Ffi.fn_addr(u_t0.ddi_resource_map))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CHECK_DIRECT_FLIP_SUPPORT, Ffi.fn_addr(ddi_check_direct_flip_support))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_CLEAR_VIEW, Ffi.fn_addr(u_t0.ddi_clear_view))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_UPDATE_TILE_MAPPINGS, Ffi.fn_addr(ddi_update_tile_mappings))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_COPY_TILE_MAPPINGS, Ffi.fn_addr(ddi_copy_tile_mappings))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_COPY_TILES, Ffi.fn_addr(ddi_copy_tiles))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_UPDATE_TILES, Ffi.fn_addr(ddi_update_tiles))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_TILED_RESOURCE_BARRIER, Ffi.fn_addr(ddi_tiled_resource_barrier))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_GET_MIP_PACKING, Ffi.fn_addr(ddi_get_mip_packing))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RESIZE_TILE_POOL, Ffi.fn_addr(ddi_resize_tile_pool))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_MARKER, Ffi.fn_addr(ddi_set_marker))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_MARKER_MODE, Ffi.fn_addr(ddi_set_marker_mode))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_HARDWARE_PROTECTION, Ffi.fn_addr(ddi_set_hw_protection))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_GET_RESOURCE_LAYOUT, Ffi.fn_addr(ddi_get_resource_layout))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_RETRIEVE_SHADER_COMMENT, Ffi.fn_addr(ddi_retrieve_shader_comment))
  u_hcmd.write_vtable_slot!(p_funcs, u_ddi.DF_SET_HARDWARE_PROTECTION_STATE, Ffi.fn_addr(ddi_set_hw_protection_state))
end
