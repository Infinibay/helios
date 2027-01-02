# Helios Host — Vulkan HCMD Command-Stream Replay Engine & O(1) Handle Map
# Owns:    VkHandleMap (open-addressed power-of-2 hash table), VkReplayTable, full HCMD -> VkCommandBuffer recorder
# Flow:    vk_exec -> vk_replay.record_hcmd_into_cb! -> libvulkan vkCmd* recording
# Failure: guards unpaired draws/dispatches/render passes cleanly; halts on malformed HCMD streams with VK_ERROR_UNKNOWN
# Debug:   HELIOS_DEBUG=gpu traces HCMD replay failures with named VkResult codes

module HeliosHostVkReplay

import std.core.endian as endian
import std.os.ffi as ffi
import helios_proto.cmd_stream as cmd_stream
import vk_abi as abi
import vk_structs as vs

extern_spec("vkcmd", link: "vulkan")
  def begin_cmd_buffer(cb: RawPtr, p_bi: RawPtr) -> Int32 as "vkBeginCommandBuffer"
  def end_cmd_buffer(cb: RawPtr) -> Int32 as "vkEndCommandBuffer"
  def cmd_bind_pipeline(cb: RawPtr, bp: UInt32, pipe: UInt64) as "vkCmdBindPipeline"
  def cmd_bind_desc_sets(cb: RawPtr, bp: UInt32, layout: UInt64, first: UInt32, cnt: UInt32, p_sets: RawPtr, dyn_cnt: UInt32, p_dyn: RawPtr) as "vkCmdBindDescriptorSets"
  def cmd_bind_vertex_buffers(cb: RawPtr, first: UInt32, cnt: UInt32, p_bufs: RawPtr, p_offs: RawPtr) as "vkCmdBindVertexBuffers"
  def cmd_bind_index_buffer(cb: RawPtr, buf: UInt64, off: UInt64, idx_type: UInt32) as "vkCmdBindIndexBuffer"
  def cmd_push_constants(cb: RawPtr, layout: UInt64, stages: UInt32, off: UInt32, size: UInt32, p_vals: RawPtr) as "vkCmdPushConstants"
  def cmd_dispatch(cb: RawPtr, gx: UInt32, gy: UInt32, gz: UInt32) as "vkCmdDispatch"
  def cmd_dispatch_indirect(cb: RawPtr, buf: UInt64, off: UInt64) as "vkCmdDispatchIndirect"
  def cmd_copy_buffer(cb: RawPtr, src: UInt64, dst: UInt64, cnt: UInt32, p_regs: RawPtr) as "vkCmdCopyBuffer"
  def cmd_update_buffer(cb: RawPtr, dst_buf: UInt64, dst_off: UInt64, data_sz: UInt64, p_data: RawPtr) as "vkCmdUpdateBuffer"
  def cmd_copy_image(cb: RawPtr, src_img: UInt64, src_lay: UInt32, dst_img: UInt64, dst_lay: UInt32, cnt: UInt32, p_regs: RawPtr) as "vkCmdCopyImage"
  def cmd_blit_image(cb: RawPtr, src_img: UInt64, src_lay: UInt32, dst_img: UInt64, dst_lay: UInt32, cnt: UInt32, p_regs: RawPtr, filter: UInt32) as "vkCmdBlitImage"
  def cmd_copy_buf_to_img(cb: RawPtr, src_buf: UInt64, dst_img: UInt64, dst_layout: UInt32, cnt: UInt32, p_regs: RawPtr) as "vkCmdCopyBufferToImage"
  def cmd_copy_img_to_buf(cb: RawPtr, src_img: UInt64, src_layout: UInt32, dst_buf: UInt64, cnt: UInt32, p_regs: RawPtr) as "vkCmdCopyImageToBuffer"
  def cmd_pipeline_barrier(cb: RawPtr, src_st: UInt32, dst_st: UInt32, dep: UInt32, mc: UInt32, pm: RawPtr, bc: UInt32, pb: RawPtr, ic: UInt32, pi: RawPtr) as "vkCmdPipelineBarrier"
  def cmd_set_event(cb: RawPtr, ev: UInt64, stage_mask: UInt32) as "vkCmdSetEvent"
  def cmd_reset_event(cb: RawPtr, ev: UInt64, stage_mask: UInt32) as "vkCmdResetEvent"
  def cmd_wait_events(cb: RawPtr, ev_cnt: UInt32, p_evs: RawPtr, src_st: UInt32, dst_st: UInt32, mc: UInt32, pm: RawPtr, bc: UInt32, pb: RawPtr, ic: UInt32, pi: RawPtr) as "vkCmdWaitEvents"
  def cmd_begin_render_pass(cb: RawPtr, p_bi: RawPtr, contents: UInt32) as "vkCmdBeginRenderPass"
  def cmd_end_render_pass(cb: RawPtr) as "vkCmdEndRenderPass"
  def cmd_draw(cb: RawPtr, vc: UInt32, ic: UInt32, fv: UInt32, fi: UInt32) as "vkCmdDraw"
  def cmd_draw_indexed(cb: RawPtr, ic: UInt32, instc: UInt32, fi: UInt32, vo: Int32, finst: UInt32) as "vkCmdDrawIndexed"
  def cmd_draw_indirect(cb: RawPtr, buf: UInt64, off: UInt64, draw_cnt: UInt32, stride: UInt32) as "vkCmdDrawIndirect"
  def cmd_draw_indexed_indirect(cb: RawPtr, buf: UInt64, off: UInt64, draw_cnt: UInt32, stride: UInt32) as "vkCmdDrawIndexedIndirect"
  def cmd_fill_buffer(cb: RawPtr, dst: UInt64, off: UInt64, size: UInt64, data: UInt32) as "vkCmdFillBuffer"
  def cmd_clear_color_image(cb: RawPtr, img: UInt64, layout: UInt32, p_col: RawPtr, rc: UInt32, p_ranges: RawPtr) as "vkCmdClearColorImage"
  def cmd_set_viewport(cb: RawPtr, first: UInt32, cnt: UInt32, p_vps: RawPtr) as "vkCmdSetViewport"
  def cmd_set_scissor(cb: RawPtr, first: UInt32, cnt: UInt32, p_scs: RawPtr) as "vkCmdSetScissor"
  def cmd_set_depth_bias(cb: RawPtr, const_f: Float32, clamp_f: Float32, slope_f: Float32) as "vkCmdSetDepthBias"
  def cmd_set_line_width(cb: RawPtr, line_w: Float32) as "vkCmdSetLineWidth"
  def cmd_set_blend_constants(cb: RawPtr, p_rgba: RawPtr) as "vkCmdSetBlendConstants"
  def cmd_set_stencil_compare_mask(cb: RawPtr, face: UInt32, mask: UInt32) as "vkCmdSetStencilCompareMask"
  def cmd_set_stencil_write_mask(cb: RawPtr, face: UInt32, mask: UInt32) as "vkCmdSetStencilWriteMask"
  def cmd_set_stencil_reference(cb: RawPtr, face: UInt32, ref_val: UInt32) as "vkCmdSetStencilReference"
  def cmd_reset_query_pool(cb: RawPtr, qp: UInt64, first: UInt32, cnt: UInt32) as "vkCmdResetQueryPool"
  def cmd_begin_query(cb: RawPtr, qp: UInt64, query: UInt32, flags: UInt32) as "vkCmdBeginQuery"
  def cmd_end_query(cb: RawPtr, qp: UInt64, query: UInt32) as "vkCmdEndQuery"
  def cmd_write_timestamp(cb: RawPtr, stage: UInt32, qp: UInt64, query: UInt32) as "vkCmdWriteTimestamp"
end

def u32_bits_to_f32(bits: UInt32) -> Float32
  mut arr = Array[Float32].filled(1_u64, 0.0_f32); le = endian.write_le_u32(bits)
  trusted(reason: "bitcasting IEEE-754 UInt32 bits into Float32") do ffi.memmove!(arr.as_mut_ptr, le.as_ptr, 4_u64) end
  arr[0]
end

pub struct VkHandleMap
  cap: UInt64
  count: UInt64
  keys: Array[UInt64]
  vals: Array[UInt64]
end

def vk_handle_hash(k: UInt64, mask: UInt64) -> UInt64 = ((k ^ (k >> 16_u64) ^ (k >> 32_u64)) * 11400714819323198485_u64) & mask

impl VkHandleMap
  pub def create -> VkHandleMap = VkHandleMap.new(cap: 0_u64, count: 0_u64, keys: Array[UInt64].new, vals: Array[UInt64].new)

  def grow!(new_cap: UInt64)
    mut nk = Array[UInt64].filled(new_cap, 0_u64)
    mut nv = Array[UInt64].filled(new_cap, 0_u64)
    mask = new_cap - 1_u64
    for i in 0_u64...@cap
      k = @keys[i]
      if k != 0_u64
        mut idx = vk_handle_hash(k, mask)
        while nk[idx] != 0_u64
          idx = (idx + 1_u64) & mask
        end
        nk[idx] = k; nv[idx] = @vals[i]
      end
    end
    @cap = new_cap; @keys = take nk; @vals = take nv
  end

  pub def put!(guest_h: UInt64, host_h: UInt64)
    return if guest_h == 0_u64
    if @cap == 0_u64 then grow!(32_u64)
    elsif (@count + 1_u64) * 2_u64 >= @cap then grow!(@cap * 2_u64) end
    mask = @cap - 1_u64
    mut idx = vk_handle_hash(guest_h, mask)
    while true
      cur = @keys[idx]
      if cur == 0_u64
        @keys[idx] = guest_h; @vals[idx] = host_h; @count += 1_u64; return
      elsif cur == guest_h
        @vals[idx] = host_h; return
      end
      idx = (idx + 1_u64) & mask
    end
  end

  pub def get(guest_h: UInt64) -> UInt64
    return 0_u64 if guest_h == 0_u64 || @cap == 0_u64
    mask = @cap - 1_u64
    mut idx = vk_handle_hash(guest_h, mask)
    mut probes: UInt64 = 0_u64
    while probes < @cap
      cur = @keys[idx]
      return 0_u64 if cur == 0_u64
      return @vals[idx] if cur == guest_h
      idx = (idx + 1_u64) & mask; probes += 1_u64
    end
    0_u64
  end

  pub def remove_val!(guest_h: UInt64) -> UInt64
    return 0_u64 if guest_h == 0_u64 || @cap == 0_u64
    mask = @cap - 1_u64
    mut idx = vk_handle_hash(guest_h, mask)
    mut probes: UInt64 = 0_u64
    while probes < @cap
      cur = @keys[idx]
      return 0_u64 if cur == 0_u64
      if cur == guest_h
        old = @vals[idx]
        mut hole = idx
        @keys[hole] = 0_u64
        @vals[hole] = 0_u64
        if @count > 0_u64 then @count -= 1_u64 end
        # Knuth Algorithm R backward-shift deletion: preserves probe chains without permanent tombstones.
        mut scan = (hole + 1_u64) & mask
        mut steps: UInt64 = 0_u64
        while steps < @cap && @keys[scan] != 0_u64
          nat = vk_handle_hash(@keys[scan], mask)
          dist_hole = ((hole + @cap) - nat) & mask
          dist_scan = ((scan + @cap) - nat) & mask
          if dist_hole < dist_scan
            @keys[hole] = @keys[scan]
            @vals[hole] = @vals[scan]
            @keys[scan] = 0_u64
            @vals[scan] = 0_u64
            hole = scan
          end
          scan = (scan + 1_u64) & mask
          steps += 1_u64
        end
        return old
      end
      idx = (idx + 1_u64) & mask; probes += 1_u64
    end
    0_u64
  end

  pub def collect_non_zero_vals -> Array[UInt64]
    mut out = Array[UInt64].new
    for i in 0_u64...@cap
      if @keys[i] != 0_u64 && @vals[i] != 0_u64 then out.push!(@vals[i]) end
    end
    out
  end
end

pub struct VkReplayTable
  pipelines: VkHandleMap
  pipeline_layouts: VkHandleMap
  desc_sets: VkHandleMap
  buffers: VkHandleMap
  images: VkHandleMap
  image_views: VkHandleMap
  samplers: VkHandleMap
  buffer_views: VkHandleMap
  render_passes: VkHandleMap
  framebuffers: VkHandleMap
  query_pools: VkHandleMap
  query_counts: VkHandleMap
  events: VkHandleMap
  dsl_dyn_counts: VkHandleMap
  desc_set_dyn_counts: VkHandleMap
end

impl VkReplayTable
  pub def create -> VkReplayTable
    VkReplayTable.new(
      pipelines: VkHandleMap.create, pipeline_layouts: VkHandleMap.create, desc_sets: VkHandleMap.create,
      buffers: VkHandleMap.create, images: VkHandleMap.create, image_views: VkHandleMap.create,
      samplers: VkHandleMap.create, buffer_views: VkHandleMap.create, render_passes: VkHandleMap.create,
      framebuffers: VkHandleMap.create, query_pools: VkHandleMap.create, query_counts: VkHandleMap.create,
      events: VkHandleMap.create, dsl_dyn_counts: VkHandleMap.create, desc_set_dyn_counts: VkHandleMap.create
    )
  end

  pub def add_pipeline!(guest_h: UInt64, host_h: UInt64) = @pipelines.put!(guest_h, host_h)
  pub def add_pipeline_layout!(guest_h: UInt64, host_h: UInt64) = @pipeline_layouts.put!(guest_h, host_h)
  pub def add_desc_set!(guest_h: UInt64, host_h: UInt64) = @desc_sets.put!(guest_h, host_h)
  pub def add_dsl_dyn_count!(guest_h: UInt64, dyn_cnt: UInt64) = @dsl_dyn_counts.put!(guest_h, dyn_cnt)
  pub def get_dsl_dyn_count(guest_h: UInt64) -> UInt64 = @dsl_dyn_counts.get(guest_h)
  pub def add_desc_set_dyn_count!(guest_h: UInt64, dyn_cnt: UInt64) = @desc_set_dyn_counts.put!(guest_h, dyn_cnt)
  pub def add_buffer!(guest_h: UInt64, host_h: UInt64) = @buffers.put!(guest_h, host_h)
  pub def add_image!(guest_h: UInt64, host_h: UInt64) = @images.put!(guest_h, host_h)
  pub def add_image_view!(guest_h: UInt64, host_h: UInt64) = @image_views.put!(guest_h, host_h)
  pub def add_sampler!(guest_h: UInt64, host_h: UInt64) = @samplers.put!(guest_h, host_h)
  pub def add_buffer_view!(guest_h: UInt64, host_h: UInt64) = @buffer_views.put!(guest_h, host_h)
  pub def add_render_pass!(guest_h: UInt64, host_h: UInt64) = @render_passes.put!(guest_h, host_h)
  pub def add_framebuffer!(guest_h: UInt64, host_h: UInt64) = @framebuffers.put!(guest_h, host_h)
  pub def add_query_pool!(guest_h: UInt64, host_h: UInt64) = @query_pools.put!(guest_h, host_h)
  pub def add_query_count!(guest_h: UInt64, cnt: UInt64) = @query_counts.put!(guest_h, cnt)
  pub def add_event!(guest_h: UInt64, host_h: UInt64) = @events.put!(guest_h, host_h)
end

# ============================================================================
# 2. Per-Family HCMD Recording Helpers
# ============================================================================

struct HcmdCounters
  dispatches: UInt64
  draws: UInt64
  copies: UInt64
  clears: UInt64
  in_render_pass: Bool
  gfx_pipeline_bound: Bool
  compute_pipeline_bound: Bool
  err_rc: Int32
end

def record_bind_descriptor_sets!(cb_ptr: RawPtr, p: Bytes, table: VkReplayTable)
  return if p.size < 24_u64
  bp = endian.read_le_u32(p, 0_u64)
  first_set = endian.read_le_u32(p, 4_u64)
  host_pl = table.pipeline_layouts.get(endian.read_le_u64(p, 8_u64))
  set_cnt = endian.read_le_u32(p, 16_u64)
  raw_dyn_cnt = endian.read_le_u32(p, 20_u64)
  return if host_pl == 0_u64 || set_cnt == 0_u32 || set_cnt > 16_u32
  sets_end = 24_u64 + set_cnt.to_u64 * 8_u64
  return if p.size < sets_end
  mut hs_buf = Array[UInt8].filled(set_cnt.to_u64 * 8_u64, 0_u8)
  mut expected_dyn: UInt32 = 0_u32
  for si in 0_u32...set_cnt
    g_set = endian.read_le_u64(p, 24_u64 + si.to_u64 * 8_u64)
    hs = table.desc_sets.get(g_set)
    return if hs == 0_u64
    abi.put_u64!(mut hs_buf, si.to_int * 8, hs)
    expected_dyn += table.desc_set_dyn_counts.get(g_set).to_u32
  end
  provided_dyn = if raw_dyn_cnt <= 64_u32 && p.size >= sets_end + raw_dyn_cnt.to_u64 * 4_u64 then raw_dyn_cnt else 0_u32 end
  eff_dyn = if provided_dyn < expected_dyn then expected_dyn else provided_dyn end
  if eff_dyn > 0_u32 && eff_dyn <= 64_u32
    mut dyn_buf = Array[UInt8].filled(eff_dyn.to_u64 * 4_u64, 0_u8)
    for di in 0_u32...provided_dyn
      abi.put_u32!(mut dyn_buf, di.to_int * 4, endian.read_le_u32(p, sets_end + di.to_u64 * 4_u64))
    end
    trusted(reason: "vkCmdBindDescriptorSets with dynamic offsets") do vkcmd.cmd_bind_desc_sets(cb_ptr, bp, host_pl, first_set, set_cnt, hs_buf.as_ptr, eff_dyn, dyn_buf.as_ptr) end
  else
    trusted(reason: "vkCmdBindDescriptorSets") do vkcmd.cmd_bind_desc_sets(cb_ptr, bp, host_pl, first_set, set_cnt, hs_buf.as_ptr, 0_u32, Ffi.null) end
  end
end

def record_bind_and_push!(cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: VkReplayTable, mut c: HcmdCounters) -> Bool
  if opc == cmd_stream.CMD_OP_BIND_PIPELINE
    match cmd_stream.CmdBindPipelineArgs.from_le_bytes(p)
      when Ok(args)
        host_p = table.pipelines.get(args.pipeline.raw)
        if host_p != 0_u64
          trusted(reason: "vkCmdBindPipeline") do vkcmd.cmd_bind_pipeline(cb_ptr, args.bind_point, host_p) end
          if args.bind_point == abi.VK_PIPELINE_BIND_POINT_GRAPHICS then c.gfx_pipeline_bound = true
          elsif args.bind_point == abi.VK_PIPELINE_BIND_POINT_COMPUTE then c.compute_pipeline_bound = true end
        end
      when Err(_) then c.err_rc = abi.VK_ERROR_UNKNOWN
    end
    return true
  elsif opc == cmd_stream.CMD_OP_BIND_DESCRIPTOR_SETS
    record_bind_descriptor_sets!(cb_ptr, p, table)
    return true
  elsif opc == cmd_stream.CMD_OP_PUSH_CONSTANTS && p.size >= 24_u64
    host_pl = table.pipeline_layouts.get(endian.read_le_u64(p, 0_u64))
    psize = endian.read_le_u32(p, 16_u64)
    if host_pl != 0_u64 && psize > 0_u32 && p.size >= 24_u64 + psize.to_u64
      mut pc_data = Array[UInt8].with_capacity(psize.to_u64)
      for pi in 0_u64...psize.to_u64
        pc_data.push!(p[24_u64 + pi])
      end
      trusted(reason: "vkCmdPushConstants") do vkcmd.cmd_push_constants(cb_ptr, host_pl, endian.read_le_u32(p, 8_u64), endian.read_le_u32(p, 12_u64), psize, pc_data.as_ptr) end
    end
    return true
  elsif opc == cmd_stream.CMD_OP_BIND_VERTEX_BUFFERS && p.size >= 8_u64
    first_b = endian.read_le_u32(p, 0_u64); bcnt = endian.read_le_u32(p, 4_u64)
    if bcnt > 0_u32 && bcnt <= 16_u32 && p.size >= 8_u64 + bcnt.to_u64 * 16_u64
      mut hbufs = Array[UInt8].filled(bcnt.to_u64 * 8_u64, 0_u8)
      mut hoffs = Array[UInt8].filled(bcnt.to_u64 * 8_u64, 0_u8)
      mut all_ok = true
      for bi in 0_u32...bcnt
        hb = table.buffers.get(endian.read_le_u64(p, 8_u64 + bi.to_u64 * 16_u64))
        if hb == 0_u64 then all_ok = false end
        abi.put_u64!(mut hbufs, bi.to_int * 8, hb)
        abi.put_u64!(mut hoffs, bi.to_int * 8, endian.read_le_u64(p, 16_u64 + bi.to_u64 * 16_u64))
      end
      if all_ok then trusted(reason: "vkCmdBindVertexBuffers") do vkcmd.cmd_bind_vertex_buffers(cb_ptr, first_b, bcnt, hbufs.as_ptr, hoffs.as_ptr) end end
    end
    return true
  elsif opc == cmd_stream.CMD_OP_BIND_INDEX_BUFFER && p.size >= 20_u64
    hb = table.buffers.get(endian.read_le_u64(p, 0_u64))
    if hb != 0_u64 then trusted(reason: "vkCmdBindIndexBuffer") do vkcmd.cmd_bind_index_buffer(cb_ptr, hb, endian.read_le_u64(p, 8_u64), endian.read_le_u32(p, 16_u64)) end end
    return true
  end
  false
end

def record_compute_and_draw!(cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: VkReplayTable, mut c: HcmdCounters) -> Bool
  if opc == cmd_stream.CMD_OP_DISPATCH
    match cmd_stream.CmdDispatchArgs.from_le_bytes(p)
      when Ok(args)
        if abi.vk_dispatch_groups_valid?(args.group_count_x, args.group_count_y, args.group_count_z)
          if c.compute_pipeline_bound
            trusted(reason: "vkCmdDispatch") do vkcmd.cmd_dispatch(cb_ptr, args.group_count_x, args.group_count_y, args.group_count_z) end
            c.dispatches += 1_u64
          end
        else c.err_rc = abi.VK_ERROR_UNKNOWN end
      when Err(_) then c.err_rc = abi.VK_ERROR_UNKNOWN
    end
    return true
  elsif opc == cmd_stream.CMD_OP_DISPATCH_INDIRECT
    if p.size >= 16_u64 && c.compute_pipeline_bound
      h_buf = table.buffers.get(endian.read_le_u64(p, 0_u64))
      if h_buf != 0_u64
        trusted(reason: "vkCmdDispatchIndirect") do vkcmd.cmd_dispatch_indirect(cb_ptr, h_buf, endian.read_le_u64(p, 8_u64)) end
        c.dispatches += 1_u64
      end
    end
    return true
  elsif opc == cmd_stream.CMD_OP_DRAW
    match cmd_stream.CmdDrawArgs.from_le_bytes(p)
      when Ok(args)
        if c.in_render_pass && c.gfx_pipeline_bound
          trusted(reason: "vkCmdDraw") do vkcmd.cmd_draw(cb_ptr, args.vertex_count, args.instance_count, args.first_vertex, args.first_instance) end
          c.draws += 1_u64
        end
      when Err(_) then c.err_rc = abi.VK_ERROR_UNKNOWN
    end
    return true
  elsif opc == cmd_stream.CMD_OP_DRAW_INDEXED
    match cmd_stream.CmdDrawIndexedArgs.from_le_bytes(p)
      when Ok(args)
        if c.in_render_pass && c.gfx_pipeline_bound
          trusted(reason: "vkCmdDrawIndexed") do vkcmd.cmd_draw_indexed(cb_ptr, args.index_count, args.instance_count, args.first_index, args.vertex_offset, args.first_instance) end
          c.draws += 1_u64
        end
      when Err(_) then c.err_rc = abi.VK_ERROR_UNKNOWN
    end
    return true
  elsif (opc == cmd_stream.CMD_OP_DRAW_INDIRECT || opc == cmd_stream.CMD_OP_DRAW_INDEXED_INDIRECT) && p.size >= 24_u64
    if c.in_render_pass && c.gfx_pipeline_bound
      h_buf = table.buffers.get(endian.read_le_u64(p, 0_u64))
      if h_buf != 0_u64
        off = endian.read_le_u64(p, 8_u64); dcnt = endian.read_le_u32(p, 16_u64); stride = endian.read_le_u32(p, 20_u64)
        if opc == cmd_stream.CMD_OP_DRAW_INDIRECT
          trusted(reason: "vkCmdDrawIndirect") do vkcmd.cmd_draw_indirect(cb_ptr, h_buf, off, dcnt, stride) end
        else
          trusted(reason: "vkCmdDrawIndexedIndirect") do vkcmd.cmd_draw_indexed_indirect(cb_ptr, h_buf, off, dcnt, stride) end
        end
        c.draws += 1_u64
      end
    end
    return true
  end
  false
end

def record_copy_and_blit_image!(cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: VkReplayTable, mut c: HcmdCounters) -> Bool
  if opc == cmd_stream.CMD_OP_COPY_IMAGE2 && p.size >= 32_u64
    h_src = table.images.get(endian.read_le_u64(p, 0_u64)); h_dst = table.images.get(endian.read_le_u64(p, 8_u64))
    cw = endian.read_le_u32(p, 24_u64); ch = endian.read_le_u32(p, 28_u64)
    asp = if p.size >= 36_u64 then endian.read_le_u32(p, 32_u64) else abi.VK_IMAGE_ASPECT_COLOR_BIT end
    cd = if p.size >= 40_u64 then endian.read_le_u32(p, 36_u64) else 1_u32 end
    if h_src != 0_u64 && h_dst != 0_u64 && abi.vk_image_extent_valid?(cw, ch, if cd == 0_u32 then 1_u32 else cd end)
      ic = if p.size >= 88_u64
        vs.build_image_copy_ext(
          asp, endian.read_le_u32(p, 40_u64), endian.read_le_u32(p, 44_u64), endian.read_le_u32(p, 48_u64),
          endian.read_le_i32(p, 52_u64), endian.read_le_i32(p, 56_u64), endian.read_le_i32(p, 60_u64),
          endian.read_le_u32(p, 64_u64), endian.read_le_u32(p, 68_u64), endian.read_le_u32(p, 72_u64),
          endian.read_le_i32(p, 76_u64), endian.read_le_i32(p, 80_u64), endian.read_le_i32(p, 84_u64), cw, ch, cd
        )
      else abi.build_image_copy(cw, ch, asp) end
      trusted(reason: "vkCmdCopyImage") do vkcmd.cmd_copy_image(cb_ptr, h_src, endian.read_le_u32(p, 16_u64), h_dst, endian.read_le_u32(p, 20_u64), 1_u32, ic.as_ptr) end
      c.copies += 1_u64
    end
    return true
  elsif opc == cmd_stream.CMD_OP_BLIT_IMAGE2 && p.size >= 40_u64
    h_src = table.images.get(endian.read_le_u64(p, 0_u64)); h_dst = table.images.get(endian.read_le_u64(p, 8_u64))
    sw = endian.read_le_u32(p, 24_u64); sh = endian.read_le_u32(p, 28_u64); dw = endian.read_le_u32(p, 32_u64); dh = endian.read_le_u32(p, 36_u64)
    asp = if p.size >= 44_u64 then endian.read_le_u32(p, 40_u64) else abi.VK_IMAGE_ASPECT_COLOR_BIT end
    flt = if p.size >= 48_u64 then endian.read_le_u32(p, 44_u64) else 0_u32 end
    if h_src != 0_u64 && h_dst != 0_u64
      ib = if p.size >= 96_u64
        smip = if p.size >= 100_u64 then endian.read_le_u32(p, 96_u64) else 0_u32 end
        dmip = if p.size >= 104_u64 then endian.read_le_u32(p, 100_u64) else 0_u32 end
        slay = if p.size >= 108_u64 then endian.read_le_u32(p, 104_u64) else 0_u32 end
        dlay = if p.size >= 112_u64 then endian.read_le_u32(p, 108_u64) else 0_u32 end
        lcnt = if p.size >= 116_u64 then endian.read_le_u32(p, 112_u64) else 1_u32 end
        vs.build_image_blit_ext(
          asp, smip, slay, dmip, dlay, lcnt,
          endian.read_le_i32(p, 48_u64), endian.read_le_i32(p, 52_u64), endian.read_le_i32(p, 56_u64),
          endian.read_le_i32(p, 60_u64), endian.read_le_i32(p, 64_u64), endian.read_le_i32(p, 68_u64),
          endian.read_le_i32(p, 72_u64), endian.read_le_i32(p, 76_u64), endian.read_le_i32(p, 80_u64),
          endian.read_le_i32(p, 84_u64), endian.read_le_i32(p, 88_u64), endian.read_le_i32(p, 92_u64)
        )
      else abi.build_image_blit(sw, sh, dw, dh, asp) end
      trusted(reason: "vkCmdBlitImage") do vkcmd.cmd_blit_image(cb_ptr, h_src, endian.read_le_u32(p, 16_u64), h_dst, endian.read_le_u32(p, 20_u64), 1_u32, ib.as_ptr, flt) end
      c.copies += 1_u64
    end
    return true
  end
  false
end

def record_buf_img_copy!(cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: VkReplayTable, mut c: HcmdCounters)
  return if p.size < 32_u64
  lay = endian.read_le_u32(p, 16_u64); cw = endian.read_le_u32(p, 20_u64); ch = endian.read_le_u32(p, 24_u64); asp = endian.read_le_u32(p, 28_u64)
  cd = if p.size >= 76_u64 then endian.read_le_u32(p, 72_u64) else 1_u32 end
  return if !abi.vk_image_extent_valid?(cw, ch, if cd == 0_u32 then 1_u32 else cd end)
  bic = if p.size >= 76_u64
    vs.build_buffer_image_copy_ext(
      endian.read_le_u64(p, 32_u64), endian.read_le_u32(p, 40_u64), endian.read_le_u32(p, 44_u64),
      asp, endian.read_le_u32(p, 48_u64), endian.read_le_u32(p, 52_u64), endian.read_le_u32(p, 56_u64),
      endian.read_le_i32(p, 60_u64), endian.read_le_i32(p, 64_u64), endian.read_le_i32(p, 68_u64), cw, ch, cd
    )
  else abi.build_buffer_image_copy(cw, ch, asp) end
  if opc == cmd_stream.CMD_OP_COPY_BUFFER_TO_IMAGE2
    h_src = table.buffers.get(endian.read_le_u64(p, 0_u64)); h_img = table.images.get(endian.read_le_u64(p, 8_u64))
    if h_src != 0_u64 && h_img != 0_u64
      trusted(reason: "vkCmdCopyBufferToImage") do vkcmd.cmd_copy_buf_to_img(cb_ptr, h_src, h_img, lay, 1_u32, bic.as_ptr) end
      c.copies += 1_u64
    end
  else
    h_img = table.images.get(endian.read_le_u64(p, 0_u64)); h_dst = table.buffers.get(endian.read_le_u64(p, 8_u64))
    if h_img != 0_u64 && h_dst != 0_u64
      trusted(reason: "vkCmdCopyImageToBuffer") do vkcmd.cmd_copy_img_to_buf(cb_ptr, h_img, lay, h_dst, 1_u32, bic.as_ptr) end
      c.copies += 1_u64
    end
  end
end

def record_transfer_and_clear!(cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: VkReplayTable, mut c: HcmdCounters) -> Bool
  return true if record_copy_and_blit_image!(cb_ptr, opc, p, table, mut c)
  if opc == cmd_stream.CMD_OP_COPY_BUFFER2 && p.size >= 40_u64
    h_src = table.buffers.get(endian.read_le_u64(p, 0_u64)); h_dst = table.buffers.get(endian.read_le_u64(p, 8_u64))
    ob = if p.size >= 48_u64 then 24_u64 else 16_u64 end
    c_sz = endian.read_le_u64(p, ob + 16_u64)
    if h_src != 0_u64 && h_dst != 0_u64 && c_sz > 0_u64
      mut reg = Array[UInt8].filled(24_u64, 0_u8)
      abi.put_u64!(mut reg, 0, endian.read_le_u64(p, ob)); abi.put_u64!(mut reg, 8, endian.read_le_u64(p, ob + 8_u64)); abi.put_u64!(mut reg, 16, c_sz)
      trusted(reason: "vkCmdCopyBuffer") do vkcmd.cmd_copy_buffer(cb_ptr, h_src, h_dst, 1_u32, reg.as_ptr) end
      c.copies += 1_u64
    end
    return true
  elsif opc == cmd_stream.CMD_OP_UPDATE_BUFFER && p.size >= 24_u64
    h_dst = table.buffers.get(endian.read_le_u64(p, 0_u64)); d_len = endian.read_le_u32(p, 16_u64).to_u64
    if h_dst != 0_u64 && d_len > 0_u64 && d_len <= 65536_u64 && (d_len % 4_u64) == 0_u64 && p.size >= 24_u64 + d_len
      mut ubuf = Array[UInt8].filled(d_len, 0_u8)
      trusted(reason: "vkCmdUpdateBuffer") do
        ffi.memmove!(ubuf.as_mut_ptr, ffi.u64_to_ptr(ffi.ptr_to_u64(p.as_ptr) + 24_u64), d_len)
        vkcmd.cmd_update_buffer(cb_ptr, h_dst, endian.read_le_u64(p, 8_u64), d_len, ubuf.as_ptr)
      end
      c.copies += 1_u64
    end
    return true
  elsif opc == cmd_stream.CMD_OP_FILL_BUFFER && p.size >= 28_u64
    h_dst = table.buffers.get(endian.read_le_u64(p, 0_u64)); f_sz = endian.read_le_u64(p, 16_u64)
    if h_dst != 0_u64 && f_sz > 0_u64
      trusted(reason: "vkCmdFillBuffer") do vkcmd.cmd_fill_buffer(cb_ptr, h_dst, endian.read_le_u64(p, 8_u64), f_sz, endian.read_le_u32(p, 24_u64)) end
      c.clears += 1_u64
    end
    return true
  elsif opc == cmd_stream.CMD_OP_CLEAR_COLOR_IMAGE && p.size >= 32_u64
    h_img = table.images.get(endian.read_le_u64(p, 0_u64))
    if h_img != 0_u64
      mut col = Array[UInt8].filled(16_u64, 0_u8)
      abi.put_u32!(mut col, 0, endian.read_le_u32(p, 12_u64)); abi.put_u32!(mut col, 4, endian.read_le_u32(p, 16_u64))
      abi.put_u32!(mut col, 8, endian.read_le_u32(p, 20_u64)); abi.put_u32!(mut col, 12, endian.read_le_u32(p, 24_u64))
      asp = endian.read_le_u32(p, 28_u64)
      mut rng = Array[UInt8].filled(20_u64, 0_u8)
      abi.put_u32!(mut rng, 0, if asp == 0_u32 then abi.VK_IMAGE_ASPECT_COLOR_BIT else asp end)
      if p.size >= 48_u64
        abi.put_u32!(mut rng, 4, endian.read_le_u32(p, 32_u64)); abi.put_u32!(mut rng, 8, endian.read_le_u32(p, 36_u64))
        abi.put_u32!(mut rng, 12, endian.read_le_u32(p, 40_u64)); abi.put_u32!(mut rng, 16, endian.read_le_u32(p, 44_u64))
      else
        abi.put_u32!(mut rng, 8, abi.VK_REMAINING_MIP_LEVELS); abi.put_u32!(mut rng, 16, abi.VK_REMAINING_ARRAY_LAYERS)
      end
      trusted(reason: "vkCmdClearColorImage") do vkcmd.cmd_clear_color_image(cb_ptr, h_img, endian.read_le_u32(p, 8_u64), col.as_ptr, 1_u32, rng.as_ptr) end
      c.clears += 1_u64
    end
    return true
  elsif opc == cmd_stream.CMD_OP_COPY_BUFFER_TO_IMAGE2 || opc == cmd_stream.CMD_OP_COPY_IMAGE_TO_BUFFER2
    record_buf_img_copy!(cb_ptr, opc, p, table, mut c)
    return true
  end
  false
end

def record_render_pass_begin!(cb_ptr: RawPtr, p: Bytes, table: VkReplayTable, mut c: HcmdCounters)
  h_rp = table.render_passes.get(endian.read_le_u64(p, 0_u64)); h_fb = table.framebuffers.get(endian.read_le_u64(p, 8_u64))
  return if h_rp == 0_u64 || h_fb == 0_u64
  has_dc = p.size >= 52_u64 && endian.read_le_u32(p, 40_u64) != 0_u32
  mut cv = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut cv, 0, endian.read_le_u32(p, 24_u64)); abi.put_u32!(mut cv, 4, endian.read_le_u32(p, 28_u64))
  abi.put_u32!(mut cv, 8, endian.read_le_u32(p, 32_u64)); abi.put_u32!(mut cv, 12, endian.read_le_u32(p, 36_u64))
  if has_dc
    abi.put_u32!(mut cv, 16, endian.read_le_u32(p, 44_u64)); abi.put_u32!(mut cv, 20, endian.read_le_u32(p, 48_u64))
  end
  mut rpbi = Array[UInt8].filled(64_u64, 0_u8)
  abi.put_u32!(mut rpbi, abi.VK_OFF_STYPE, abi.VK_STYPE_RENDER_PASS_BEGIN_INFO)
  abi.put_u64!(mut rpbi, 16, h_rp); abi.put_u64!(mut rpbi, 24, h_fb)
  abi.put_u32!(mut rpbi, 40, endian.read_le_u32(p, 16_u64)); abi.put_u32!(mut rpbi, 44, endian.read_le_u32(p, 20_u64))
  abi.put_u32!(mut rpbi, 48, if has_dc then 2_u32 else 1_u32 end)
  abi.put_u64!(mut rpbi, 56, ffi.ptr_to_u64(cv.as_ptr))
  trusted(reason: "vkCmdBeginRenderPass") do vkcmd.cmd_begin_render_pass(cb_ptr, rpbi.as_ptr, 0_u32) end
  c.in_render_pass = true
end

def record_dynamic_states!(cb_ptr: RawPtr, opc: UInt16, p: Bytes) -> Bool
  if opc == cmd_stream.CMD_OP_SET_VIEWPORT_WITH_COUNT && p.size >= 32_u64
    vcnt = endian.read_le_u32(p, 0_u64)
    if vcnt > 0_u32 && vcnt <= 16_u32 && p.size >= 8_u64 + vcnt.to_u64 * 24_u64
      mut vp_buf = Array[UInt8].with_capacity(vcnt.to_u64 * 24_u64)
      for vi in 0_u64...vcnt.to_u64 * 24_u64
        vp_buf.push!(p[8_u64 + vi])
      end
      trusted(reason: "vkCmdSetViewport") do vkcmd.cmd_set_viewport(cb_ptr, 0_u32, vcnt, vp_buf.as_ptr) end
    end
    return true
  elsif opc == cmd_stream.CMD_OP_SET_SCISSOR_WITH_COUNT && p.size >= 24_u64
    scnt = endian.read_le_u32(p, 0_u64)
    if scnt > 0_u32 && scnt <= 16_u32 && p.size >= 8_u64 + scnt.to_u64 * 16_u64
      mut sc_buf = Array[UInt8].with_capacity(scnt.to_u64 * 16_u64)
      for sci in 0_u64...scnt.to_u64 * 16_u64
        sc_buf.push!(p[8_u64 + sci])
      end
      trusted(reason: "vkCmdSetScissor") do vkcmd.cmd_set_scissor(cb_ptr, 0_u32, scnt, sc_buf.as_ptr) end
    end
    return true
  elsif opc == cmd_stream.CMD_OP_SET_DEPTH_BIAS && p.size >= 12_u64
    cf = u32_bits_to_f32(endian.read_le_u32(p, 0_u64)); clf = u32_bits_to_f32(endian.read_le_u32(p, 4_u64)); sf = u32_bits_to_f32(endian.read_le_u32(p, 8_u64))
    trusted(reason: "vkCmdSetDepthBias") do vkcmd.cmd_set_depth_bias(cb_ptr, cf, clf, sf) end
    return true
  elsif opc == cmd_stream.CMD_OP_SET_LINE_WIDTH && p.size >= 4_u64
    lw = u32_bits_to_f32(endian.read_le_u32(p, 0_u64))
    trusted(reason: "vkCmdSetLineWidth") do vkcmd.cmd_set_line_width(cb_ptr, lw) end
    return true
  elsif opc == cmd_stream.CMD_OP_SET_BLEND_CONSTANTS && p.size >= 16_u64
    mut bc = Array[UInt8].filled(16_u64, 0_u8)
    for bi in 0_u64...16_u64
      bc[bi.to_int] = p[bi]
    end
    trusted(reason: "vkCmdSetBlendConstants") do vkcmd.cmd_set_blend_constants(cb_ptr, bc.as_ptr) end
    return true
  elsif opc == cmd_stream.CMD_OP_SET_STENCIL_MASK_REF && p.size >= 12_u64
    kind = endian.read_le_u32(p, 0_u64); face = endian.read_le_u32(p, 4_u64); val = endian.read_le_u32(p, 8_u64)
    if kind == 0_u32 then trusted(reason: "vkCmdSetStencilCompareMask") do vkcmd.cmd_set_stencil_compare_mask(cb_ptr, face, val) end
    elsif kind == 1_u32 then trusted(reason: "vkCmdSetStencilWriteMask") do vkcmd.cmd_set_stencil_write_mask(cb_ptr, face, val) end
    else trusted(reason: "vkCmdSetStencilReference") do vkcmd.cmd_set_stencil_reference(cb_ptr, face, val) end end
    return true
  end
  false
end

def record_barrier_pass_and_state!(cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: VkReplayTable, timestamps_ok: Bool, mut c: HcmdCounters)
  return if record_dynamic_states!(cb_ptr, opc, p)
  if opc == cmd_stream.CMD_OP_PIPELINE_BARRIER2 && p.size >= 16_u64
    src_st = abi.vk_stage_mask_nonzero(endian.read_le_u32(p, 0_u64)); dst_st = abi.vk_stage_mask_nonzero(endian.read_le_u32(p, 4_u64))
    src_ac = endian.read_le_u32(p, 8_u64); dst_ac = endian.read_le_u32(p, 12_u64)
    if p.size >= 32_u64
      h_img = table.images.get(endian.read_le_u64(p, 16_u64))
      if h_img != 0_u64
        asp = if p.size >= 36_u64 then endian.read_le_u32(p, 32_u64) else abi.VK_IMAGE_ASPECT_COLOR_BIT end
        bmip = if p.size >= 40_u64 then endian.read_le_u32(p, 36_u64) else 0_u32 end
        lcnt = if p.size >= 44_u64 then endian.read_le_u32(p, 40_u64) else abi.VK_REMAINING_MIP_LEVELS end
        blay = if p.size >= 48_u64 then endian.read_le_u32(p, 44_u64) else 0_u32 end
        acnt = if p.size >= 52_u64 then endian.read_le_u32(p, 48_u64) else abi.VK_REMAINING_ARRAY_LAYERS end
        ib = vs.build_image_memory_barrier_ext(h_img, src_ac, dst_ac, endian.read_le_u32(p, 24_u64), endian.read_le_u32(p, 28_u64), asp, bmip, lcnt, blay, acnt)
        trusted(reason: "vkCmdPipelineBarrier(image)") do vkcmd.cmd_pipeline_barrier(cb_ptr, src_st, dst_st, 0_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 1_u32, ib.as_ptr) end
      end
    else
      mut mb = Array[UInt8].filled(24_u64, 0_u8)
      abi.put_u32!(mut mb, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_BARRIER); abi.put_u32!(mut mb, 16, src_ac); abi.put_u32!(mut mb, 20, dst_ac)
      trusted(reason: "vkCmdPipelineBarrier(global)") do vkcmd.cmd_pipeline_barrier(cb_ptr, src_st, dst_st, 0_u32, 1_u32, mb.as_ptr, 0_u32, Ffi.null, 0_u32, Ffi.null) end
    end
  elsif opc == cmd_stream.CMD_OP_BEGIN_RENDER_PASS2 && p.size >= 40_u64
    record_render_pass_begin!(cb_ptr, p, table, mut c)
  elsif opc == cmd_stream.CMD_OP_END_RENDER_PASS2
    if c.in_render_pass
      trusted(reason: "vkCmdEndRenderPass") do vkcmd.cmd_end_render_pass(cb_ptr) end
      c.in_render_pass = false
    end
  elsif opc == cmd_stream.CMD_OP_RESET_QUERY_POOL && p.size >= 16_u64
    h_qp = table.query_pools.get(endian.read_le_u64(p, 0_u64)); cnt_q = endian.read_le_u32(p, 12_u64)
    if h_qp != 0_u64 && cnt_q > 0_u32 then trusted(reason: "vkCmdResetQueryPool") do vkcmd.cmd_reset_query_pool(cb_ptr, h_qp, endian.read_le_u32(p, 8_u64), cnt_q) end end
  elsif opc == cmd_stream.CMD_OP_BEGIN_END_QUERY && p.size >= 16_u64
    h_qp = table.query_pools.get(endian.read_le_u64(p, 0_u64))
    if h_qp != 0_u64
      q_idx = endian.read_le_u32(p, 8_u64); fop = endian.read_le_u32(p, 12_u64)
      if (fop & 0x8000_0000_u32) == 0_u32
        trusted(reason: "vkCmdBeginQuery") do vkcmd.cmd_begin_query(cb_ptr, h_qp, q_idx, fop & 0x7FFF_FFFF_u32) end
      else
        trusted(reason: "vkCmdEndQuery") do vkcmd.cmd_end_query(cb_ptr, h_qp, q_idx) end
      end
    end
  elsif opc == cmd_stream.CMD_OP_WRITE_TIMESTAMP2 && timestamps_ok && p.size >= 16_u64
    h_qp = table.query_pools.get(endian.read_le_u64(p, 0_u64))
    if h_qp != 0_u64 then trusted(reason: "vkCmdWriteTimestamp") do vkcmd.cmd_write_timestamp(cb_ptr, abi.vk_stage_mask_nonzero(endian.read_le_u32(p, 8_u64)), h_qp, endian.read_le_u32(p, 12_u64)) end end
  elsif opc == cmd_stream.CMD_OP_SET_EVENT2 && p.size >= 12_u64
    h_ev = table.events.get(endian.read_le_u64(p, 0_u64))
    if h_ev != 0_u64 then trusted(reason: "vkCmdSetEvent") do vkcmd.cmd_set_event(cb_ptr, h_ev, abi.vk_stage_mask_nonzero(endian.read_le_u32(p, 8_u64))) end end
  elsif opc == cmd_stream.CMD_OP_RESET_EVENT2 && p.size >= 12_u64
    h_ev = table.events.get(endian.read_le_u64(p, 0_u64))
    if h_ev != 0_u64 then trusted(reason: "vkCmdResetEvent") do vkcmd.cmd_reset_event(cb_ptr, h_ev, abi.vk_stage_mask_nonzero(endian.read_le_u32(p, 8_u64))) end end
  elsif opc == cmd_stream.CMD_OP_WAIT_EVENTS2 && p.size >= 16_u64
    h_ev = table.events.get(endian.read_le_u64(p, 0_u64))
    if h_ev != 0_u64
      mut ev_buf = Array[UInt8].filled(8_u64, 0_u8); abi.put_u64!(mut ev_buf, 0, h_ev)
      # Include global VkMemoryBarrier so GPU L2 writes before SetEvent are visible after WaitEvents!
      mut mb = Array[UInt8].filled(24_u64, 0_u8)
      abi.put_u32!(mut mb, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_BARRIER)
      abi.put_u32!(mut mb, 16, abi.VK_ACCESS_MEMORY_WRITE_BIT | abi.VK_ACCESS_SHADER_WRITE_BIT | abi.VK_ACCESS_TRANSFER_WRITE_BIT)
      abi.put_u32!(mut mb, 20, abi.VK_ACCESS_MEMORY_READ_BIT | abi.VK_ACCESS_MEMORY_WRITE_BIT | abi.VK_ACCESS_SHADER_READ_BIT | abi.VK_ACCESS_TRANSFER_READ_BIT)
      trusted(reason: "vkCmdWaitEvents with global memory barrier") do
        vkcmd.cmd_wait_events(cb_ptr, 1_u32, ev_buf.as_ptr, abi.vk_stage_mask_nonzero(endian.read_le_u32(p, 8_u64)), abi.vk_stage_mask_nonzero(endian.read_le_u32(p, 12_u64)), 1_u32, mb.as_ptr, 0_u32, Ffi.null, 0_u32, Ffi.null)
      end
    end
  end
end

# Decodes an HCMD binary command stream and records genuine Vulkan commands into `cb_ptr`.
pub def record_hcmd_into_cb!(cb_ptr: RawPtr, hcmd_bytes: Bytes, table: VkReplayTable, timestamps_ok: Bool) -> abi.HcmdReplayStats
  mut sr = match cmd_stream.CmdStreamReader.from_bytes(hcmd_bytes)
    when Ok(s)  then s
    when Err(_) then return abi.HcmdReplayStats.new(vk_result: abi.VK_ERROR_UNKNOWN, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
  end
  bi = abi.build_cmd_buf_begin_one_time
  rc_begin = trusted(reason: "vkBeginCommandBuffer") do vkcmd.begin_cmd_buffer(cb_ptr, bi.as_ptr) end
  return abi.HcmdReplayStats.new(vk_result: rc_begin, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64) if rc_begin != abi.VK_SUCCESS
  mut recs: UInt64 = 0_u64
  mut c = HcmdCounters.new(dispatches: 0_u64, draws: 0_u64, copies: 0_u64, clears: 0_u64, in_render_pass: false, gfx_pipeline_bound: false, compute_pipeline_bound: false, err_rc: abi.VK_SUCCESS)
  while recs < abi.MAX_HCMD_REPLAY_RECORDS
    rec_opt = match sr.next_record! when Ok(o) then o when Err(_) then c.err_rc = abi.VK_ERROR_UNKNOWN; break end
    rec = match rec_opt when Some(r) then r when None then break end
    recs += 1_u64
    if !record_bind_and_push!(cb_ptr, rec.opcode, rec.payload, table, mut c)
      if !record_compute_and_draw!(cb_ptr, rec.opcode, rec.payload, table, mut c)
        if !record_transfer_and_clear!(cb_ptr, rec.opcode, rec.payload, table, mut c)
          record_barrier_pass_and_state!(cb_ptr, rec.opcode, rec.payload, table, timestamps_ok, mut c)
        end
      end
    end
    break if c.err_rc != abi.VK_SUCCESS
  end
  if c.in_render_pass then trusted(reason: "closing dangling render pass") do vkcmd.cmd_end_render_pass(cb_ptr) end end
  rc_end = trusted(reason: "vkEndCommandBuffer") do vkcmd.end_cmd_buffer(cb_ptr) end
  final_rc = if c.err_rc != abi.VK_SUCCESS then c.err_rc else rc_end end
  abi.HcmdReplayStats.new(vk_result: final_rc, records_replayed: recs, dispatches_executed: c.dispatches, draws_executed: c.draws, copies_executed: c.copies, clears_executed: c.clears)
end
