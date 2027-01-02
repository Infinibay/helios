# Helios Host — DXVK 2.6+ HCMD Binary Command Stream Replay Engine (Draw/Bind/Sync/Render)
# Owns:    CmdRecCursor (8B-aligned POD/slice reader matching cmd_stream/records.rs) & HCMD 0x0001..0x0029 replay
# Flow:    vk_exec -> vk_dxvk_replay.record_dxvk_hcmd_into_cb! -> vk_dxvk_replay_ext / vk_dxvk_ffi
# Failure: halts cleanly on malformed HCMD streams; forward-compatibly skips optional unknown records
# Debug:   handles full Vulkan 1.3 dynamic rendering, sync2 barriers/events, push descriptors, indirect draws

module HeliosHostVkDxvkReplay

import std.core.endian as endian
import std.os.ffi as ffi
import helios_proto.cmd_stream as cmd_stream
import helios_proto.codec as codec
import vk_abi as abi
import vk_replay as replay
import vk_dxvk_ffi as dffi
import vk_dxvk_replay_ext as drext

pub view struct CmdRecCursor
  buf: Bytes
  pos: UInt64
end

def align8(v: UInt64) -> UInt64 = (v + 7_u64) & 0xFFFF_FFFF_FFFF_FFF8_u64

impl CmdRecCursor
  pub def from_bytes(b: Bytes) -> CmdRecCursor = CmdRecCursor.new(buf: b, pos: 0_u64)
  pub def rem -> UInt64 = if @pos >= @buf.size then 0_u64 else @buf.size - @pos end

  pub def take_pod!(sz: UInt64) -> Option[UInt64]
    return None if sz > rem
    off = @pos
    @pos += sz
    Some(off)
  end

  pub def take_slice!(elem_sz: UInt64, max_cnt: UInt64) -> Option[(UInt64, UInt64)]
    return None if rem < 8_u64
    cnt = endian.read_le_u32(@buf, @pos).to_u64
    @pos += 8_u64
    return None if cnt > max_cnt
    blen = cnt * elem_sz
    return None if blen > rem
    off = @pos
    nxt = align8(@pos + blen)
    @pos = if nxt > @buf.size then @buf.size else nxt end
    Some((off, cnt))
  end

  pub def take_bytes!(max_len: UInt64) -> Option[(UInt64, UInt64)]
    take_slice!(1_u64, max_len)
  end
end

def replay_push_descriptors!(dev_ptr: RawPtr, cb_ptr: RawPtr, p: Bytes, off: UInt64, len: UInt64, bp: UInt32, layout: UInt64, set_idx: UInt32, table: replay.VkReplayTable)
  pfn_u64 = dffi.resolve_dev_pfn(dev_ptr, "vkCmdPushDescriptorSetKHR")
  return if pfn_u64 == 0_u64 || len == 0_u64
  mut raw_arr = Array[UInt8].with_capacity(len)
  for k in 0_u64...len
    raw_arr.push!(p[off + k])
  end
  mut r = codec.BinReader.from_bytes(raw_arr.as_bytes)
  wcnt = match r.read_u32! when Ok(v) then v when Err(_) then return end
  return if wcnt == 0_u32 || wcnt > 64_u32
  mut wr_buf = Array[UInt8].filled(wcnt.to_u64 * 64_u64, 0_u8)
  mut keep = Array[Array[UInt8]].new
  mut actual: UInt32 = 0_u32
  for _wi in 0_u32...wcnt
    _ds = match r.read_u64! when Ok(v) then v when Err(_) then return end
    dst_b = match r.read_u32! when Ok(v) then v when Err(_) then return end
    dst_ae = match r.read_u32! when Ok(v) then v when Err(_) then return end
    dcnt = match r.read_u32! when Ok(v) then v when Err(_) then return end
    dty = match r.read_i32! when Ok(v) then v when Err(_) then return end
    icnt = match r.read_u32! when Ok(v) then v when Err(_) then return end
    return if icnt > 4096_u32
    mut ib = Array[UInt8].filled(if icnt == 0_u32 then 24_u64 else icnt.to_u64 * 24_u64 end, 0_u8)
    for ii in 0_u32...icnt
      sh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      ivh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      ilay = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
      abi.put_u64!(mut ib, ii.to_int * 24, table.samplers.get(sh))
      abi.put_u64!(mut ib, ii.to_int * 24 + 8, table.image_views.get(ivh))
      abi.put_u32!(mut ib, ii.to_int * 24 + 16, ilay.to_u32)
    end
    bcnt = match r.read_u32! when Ok(v) then v when Err(_) then return end
    return if bcnt > 4096_u32
    mut bb = Array[UInt8].filled(if bcnt == 0_u32 then 24_u64 else bcnt.to_u64 * 24_u64 end, 0_u8)
    for bi in 0_u32...bcnt
      bh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      bo = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      br = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      abi.put_u64!(mut bb, bi.to_int * 24, table.buffers.get(bh))
      abi.put_u64!(mut bb, bi.to_int * 24 + 8, bo)
      abi.put_u64!(mut bb, bi.to_int * 24 + 16, br)
    end
    tcnt = match r.read_u32! when Ok(v) then v when Err(_) then return end
    return if tcnt > 4096_u32
    mut tb = Array[UInt8].filled(if tcnt == 0_u32 then 8_u64 else tcnt.to_u64 * 8_u64 end, 0_u8)
    for ti in 0_u32...tcnt
      bvh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      abi.put_u64!(mut tb, ti.to_int * 8, table.buffer_views.get(bvh))
    end
    _iub = match r.read_bytes_capped!(65536_u64) when Ok(b) then b when Err(_) then return end
    ascnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return if ascnt > 4096_u32
    for _ai in 0_u32...ascnt
      _ = r.read_u64!
    end
    if dcnt > 0_u32
      wo = actual.to_int * 64
      abi.put_u32!(mut wr_buf, wo, abi.VK_STYPE_WRITE_DESCRIPTOR_SET)
      abi.put_u32!(mut wr_buf, wo + 24, dst_b); abi.put_u32!(mut wr_buf, wo + 28, dst_ae)
      abi.put_u32!(mut wr_buf, wo + 32, dcnt); abi.put_u32!(mut wr_buf, wo + 36, dty.to_u32)
      if icnt > 0_u32 then abi.put_u64!(mut wr_buf, wo + 40, ffi.ptr_to_u64(ib.as_ptr)) end
      if bcnt > 0_u32 then abi.put_u64!(mut wr_buf, wo + 48, ffi.ptr_to_u64(bb.as_ptr)) end
      if tcnt > 0_u32 then abi.put_u64!(mut wr_buf, wo + 56, ffi.ptr_to_u64(tb.as_ptr)) end
      actual += 1_u32
    end
    keep.push!(take ib); keep.push!(take bb); keep.push!(take tb)
  end
  if actual > 0_u32
    trusted(reason: "vkCmdPushDescriptorSetKHR") do
      Ffi.call[Unit](abi.u64_to_raw(pfn_u64), cb_ptr, bp, layout, set_idx, actual, wr_buf.as_ptr)
    end
  end
  _ = keep.size
end

struct DxvkReplayScope
  in_dyn_rendering: Bool
  in_render_pass: Bool
  gfx_pipe_bound: Bool
  compute_pipe_bound: Bool
end

def replay_dxvk_draws!(cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: replay.VkReplayTable, mut c: drext.DxvkCounters, scope: DxvkReplayScope)
  mut cur = CmdRecCursor.from_bytes(p)
  if opc == cmd_stream.CMD_OP_DRAW
    return if !scope.gfx_pipe_bound || (!scope.in_dyn_rendering && !scope.in_render_pass)
    match cur.take_pod!(16_u64)
      when Some(o)
        trusted(reason: "vkCmdDraw") do replay.vkcmd.cmd_draw(cb_ptr, endian.read_le_u32(p, o), endian.read_le_u32(p, o + 4_u64), endian.read_le_u32(p, o + 8_u64), endian.read_le_u32(p, o + 12_u64)) end
        c.draws += 1_u64
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_DRAW_INDEXED
    return if !scope.gfx_pipe_bound || (!scope.in_dyn_rendering && !scope.in_render_pass)
    match cur.take_pod!(24_u64)
      when Some(o)
        trusted(reason: "vkCmdDrawIndexed") do replay.vkcmd.cmd_draw_indexed(cb_ptr, endian.read_le_u32(p, o), endian.read_le_u32(p, o + 4_u64), endian.read_le_u32(p, o + 8_u64), endian.read_le_i32(p, o + 12_u64), endian.read_le_u32(p, o + 16_u64)) end
        c.draws += 1_u64
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_DRAW_INDIRECT || opc == cmd_stream.CMD_OP_DRAW_INDEXED_INDIRECT
    return if !scope.gfx_pipe_bound || (!scope.in_dyn_rendering && !scope.in_render_pass)
    match cur.take_pod!(24_u64)
      when Some(o)
        vb = table.buffers.get(endian.read_le_u64(p, o))
        if vb != 0_u64
          if opc == cmd_stream.CMD_OP_DRAW_INDIRECT
            trusted(reason: "vkCmdDrawIndirect") do replay.vkcmd.cmd_draw_indirect(cb_ptr, vb, endian.read_le_u64(p, o + 8_u64), endian.read_le_u32(p, o + 16_u64), endian.read_le_u32(p, o + 20_u64)) end
          else
            trusted(reason: "vkCmdDrawIndexedIndirect") do replay.vkcmd.cmd_draw_indexed_indirect(cb_ptr, vb, endian.read_le_u64(p, o + 8_u64), endian.read_le_u32(p, o + 16_u64), endian.read_le_u32(p, o + 20_u64)) end
          end
          c.draws += 1_u64
        end
      when None then ()
    end
  elsif opc == 0x0005_u16 || opc == 0x0006_u16
    return if !scope.gfx_pipe_bound || (!scope.in_dyn_rendering && !scope.in_render_pass)
    match cur.take_pod!(40_u64)
      when Some(o)
        vb = table.buffers.get(endian.read_le_u64(p, o)); cb = table.buffers.get(endian.read_le_u64(p, o + 16_u64))
        if vb != 0_u64 && cb != 0_u64
          if opc == 0x0005_u16
            trusted(reason: "vkCmdDrawIndirectCount") do dffi.vkdxvk.cmd_draw_indirect_count(cb_ptr, vb, endian.read_le_u64(p, o + 8_u64), cb, endian.read_le_u64(p, o + 24_u64), endian.read_le_u32(p, o + 32_u64), endian.read_le_u32(p, o + 36_u64)) end
          else
            trusted(reason: "vkCmdDrawIndexedIndirectCount") do dffi.vkdxvk.cmd_draw_indexed_indirect_count(cb_ptr, vb, endian.read_le_u64(p, o + 8_u64), cb, endian.read_le_u64(p, o + 24_u64), endian.read_le_u32(p, o + 32_u64), endian.read_le_u32(p, o + 36_u64)) end
          end
          c.draws += 1_u64
        end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_DISPATCH
    return if !scope.compute_pipe_bound
    match cur.take_pod!(12_u64)
      when Some(o)
        gx = endian.read_le_u32(p, o); gy = endian.read_le_u32(p, o + 4_u64); gz = endian.read_le_u32(p, o + 8_u64)
        if gx > 0_u32 && gy > 0_u32 && gz > 0_u32
          trusted(reason: "vkCmdDispatch") do replay.vkcmd.cmd_dispatch(cb_ptr, gx, gy, gz) end
          c.dispatches += 1_u64
        end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_DISPATCH_INDIRECT
    return if !scope.compute_pipe_bound
    match cur.take_pod!(16_u64)
      when Some(o)
        vb = table.buffers.get(endian.read_le_u64(p, o))
        if vb != 0_u64
          trusted(reason: "vkCmdDispatchIndirect") do replay.vkcmd.cmd_dispatch_indirect(cb_ptr, vb, endian.read_le_u64(p, o + 8_u64)) end
          c.dispatches += 1_u64
        end
      when None then ()
    end
  elsif opc == 0x0009_u16
    return if !scope.compute_pipe_bound
    match cur.take_slice!(4_u64, 6_u64)
      when Some((o, cnt))
        if cnt == 6_u64
          trusted(reason: "vkCmdDispatchBase") do dffi.vkdxvk.cmd_dispatch_base(cb_ptr, endian.read_le_u32(p, o), endian.read_le_u32(p, o + 4_u64), endian.read_le_u32(p, o + 8_u64), endian.read_le_u32(p, o + 12_u64), endian.read_le_u32(p, o + 16_u64), endian.read_le_u32(p, o + 20_u64)) end
          c.dispatches += 1_u64
        end
      when None then ()
    end
  end
end

def replay_dxvk_bind_desc!(dev_ptr: RawPtr, cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: replay.VkReplayTable, mut scope: DxvkReplayScope)
  mut cur = CmdRecCursor.from_bytes(p)
  if opc == cmd_stream.CMD_OP_BIND_PIPELINE
    match cur.take_pod!(16_u64)
      when Some(o)
        bp = endian.read_le_u32(p, o + 8_u64)
        pipe = table.pipelines.get(endian.read_le_u64(p, o))
        if bp == 0_u32 then scope.gfx_pipe_bound = (pipe != 0_u64) elsif bp == 1_u32 then scope.compute_pipe_bound = (pipe != 0_u64) end
        if pipe != 0_u64 then trusted(reason: "vkCmdBindPipeline") do replay.vkcmd.cmd_bind_pipeline(cb_ptr, bp, pipe) end end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_BIND_DESCRIPTOR_SETS
    match cur.take_pod!(16_u64)
      when Some(ho)
        layout = table.pipeline_layouts.get(endian.read_le_u64(p, ho))
        bp = endian.read_le_u32(p, ho + 8_u64); first_set = endian.read_le_u32(p, ho + 12_u64)
        s_opt = cur.take_slice!(8_u64, 64_u64); d_opt = cur.take_slice!(4_u64, 4096_u64)
        match s_opt
          when Some((so, scnt))
            if layout != 0_u64 && scnt > 0_u64
              mut sb = Array[UInt8].filled(scnt * 8_u64, 0_u8); mut all_ok = true
              for i in 0_u64...scnt
                ds = table.desc_sets.get(endian.read_le_u64(p, so + i * 8_u64))
                if ds == 0_u64 then all_ok = false; break end
                abi.put_u64!(mut sb, i.to_int * 8, ds)
              end
              if all_ok
                mut dcnt: UInt32 = 0_u32; mut db = Array[UInt8].filled(4_u64, 0_u8)
                match d_opt
                  when Some((do_off, d_n))
                    if d_n > 0_u64
                      dcnt = d_n.to_u32; db = Array[UInt8].filled(d_n * 4_u64, 0_u8)
                      for di in 0_u64...d_n
                        abi.put_u32!(mut db, di.to_int * 4, endian.read_le_u32(p, do_off + di * 4_u64))
                      end
                    end
                  when None then ()
                end
                trusted(reason: "vkCmdBindDescriptorSets(DXVK)") do replay.vkcmd.cmd_bind_desc_sets(cb_ptr, bp, layout, first_set, scnt.to_u32, sb.as_ptr, dcnt, if dcnt > 0_u32 then db.as_ptr else Ffi.null end) end
              end
            end
          when None then ()
        end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_PUSH_CONSTANTS
    match cur.take_pod!(24_u64)
      when Some(ho)
        layout = table.pipeline_layouts.get(endian.read_le_u64(p, ho))
        stages = endian.read_le_u32(p, ho + 8_u64); pc_off = endian.read_le_u32(p, ho + 12_u64)
        match cur.take_bytes!(1024_u64)
          when Some((bo, blen))
            if layout != 0_u64 && blen > 0_u64
              mut data = Array[UInt8].with_capacity(blen)
              for k in 0_u64...blen
                data.push!(p[bo + k])
              end
              trusted(reason: "vkCmdPushConstants(DXVK)") do replay.vkcmd.cmd_push_constants(cb_ptr, layout, stages, pc_off, blen.to_u32, data.as_ptr) end
            end
          when None then ()
        end
      when None then ()
    end
  elsif opc == 0x0013_u16
    match cur.take_pod!(16_u64)
      when Some(ho)
        layout = table.pipeline_layouts.get(endian.read_le_u64(p, ho))
        bp = endian.read_le_u32(p, ho + 8_u64); set_idx = endian.read_le_u32(p, ho + 12_u64)
        match cur.take_bytes!(65536_u64)
          when Some((bo, blen))
            if layout != 0_u64 then replay_push_descriptors!(dev_ptr, cb_ptr, p, bo, blen, bp, layout, set_idx, table) end
          when None then ()
        end
      when None then ()
    end
  end
end

def replay_dxvk_bind_vb_ib!(cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: replay.VkReplayTable)
  mut cur = CmdRecCursor.from_bytes(p)
  if opc == cmd_stream.CMD_OP_BIND_VERTEX_BUFFERS || opc == cmd_stream.CMD_OP_BIND_VERTEX_BUFFERS2
    match cur.take_pod!(8_u64)
      when Some(ho)
        first_b = endian.read_le_u32(p, ho)
        h_opt = cur.take_slice!(8_u64, 32_u64); o_opt = cur.take_slice!(8_u64, 32_u64)
        sz_opt = if opc == cmd_stream.CMD_OP_BIND_VERTEX_BUFFERS2 then cur.take_slice!(8_u64, 32_u64) else None end
        st_opt = if opc == cmd_stream.CMD_OP_BIND_VERTEX_BUFFERS2 then cur.take_slice!(8_u64, 32_u64) else None end
        match (h_opt, o_opt)
          when (Some((ho2, hcnt)), Some((oo2, ocnt)))
            if hcnt > 0_u64 && hcnt == ocnt
              mut bb = Array[UInt8].filled(hcnt * 8_u64, 0_u8); mut ob = Array[UInt8].filled(hcnt * 8_u64, 0_u8)
              for i in 0_u64...hcnt
                gh = endian.read_le_u64(p, ho2 + i * 8_u64)
                abi.put_u64!(mut bb, i.to_int * 8, if gh == 0_u64 then 0_u64 else table.buffers.get(gh) end)
                abi.put_u64!(mut ob, i.to_int * 8, endian.read_le_u64(p, oo2 + i * 8_u64))
              end
              if opc == cmd_stream.CMD_OP_BIND_VERTEX_BUFFERS2
                mut szb = Array[UInt8].filled(hcnt * 8_u64, 0_u8); mut has_sz = false
                match sz_opt when Some((so, sn)) then if sn == hcnt then has_sz = true; for i in 0_u64...hcnt
                  abi.put_u64!(mut szb, i.to_int * 8, endian.read_le_u64(p, so + i * 8_u64))
                end end when None then () end
                mut stb = Array[UInt8].filled(hcnt * 8_u64, 0_u8); mut has_st = false
                match st_opt when Some((sto, stn)) then if stn == hcnt then has_st = true; for i in 0_u64...hcnt
                  abi.put_u64!(mut stb, i.to_int * 8, endian.read_le_u64(p, sto + i * 8_u64))
                end end when None then () end
                trusted(reason: "vkCmdBindVertexBuffers2(DXVK)") do dffi.vkdxvk.cmd_bind_vertex_buffers2(cb_ptr, first_b, hcnt.to_u32, bb.as_ptr, ob.as_ptr, if has_sz then szb.as_ptr else Ffi.null end, if has_st then stb.as_ptr else Ffi.null end) end
              else
                trusted(reason: "vkCmdBindVertexBuffers(DXVK)") do replay.vkcmd.cmd_bind_vertex_buffers(cb_ptr, first_b, hcnt.to_u32, bb.as_ptr, ob.as_ptr) end
              end
            end
          when _ then ()
        end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_BIND_INDEX_BUFFER || opc == cmd_stream.CMD_OP_BIND_INDEX_BUFFER2
    match cur.take_pod!(32_u64)
      when Some(o)
        bh = endian.read_le_u64(p, o); vb = if bh == 0_u64 then 0_u64 else table.buffers.get(bh) end
        if vb != 0_u64 then trusted(reason: "vkCmdBindIndexBuffer(DXVK)") do replay.vkcmd.cmd_bind_index_buffer(cb_ptr, vb, endian.read_le_u64(p, o + 8_u64), endian.read_le_u32(p, o + 24_u64)) end end
      when None then ()
    end
  end
end

def build_dep_info_barriers!(
  mut cur: CmdRecCursor,
  p: Bytes,
  table: replay.VkReplayTable,
  mut mem_buf: Array[UInt8],
  mut buf_buf: Array[UInt8],
  mut img_buf: Array[UInt8]
) -> (UInt32, UInt32, UInt32)
  mut mc: UInt32 = 0_u32; mut bc: UInt32 = 0_u32; mut ic: UInt32 = 0_u32
  match cur.take_slice!(32_u64, 4096_u64)
    when Some((mo, mn))
      if mn > 0_u64
        mem_buf = Array[UInt8].filled(mn * 48_u64, 0_u8)
        for i in 0_u64...mn
          so = mo + i * 32_u64; doff = i.to_int * 48
          abi.put_u32!(mut mem_buf, doff, dffi.STYPE_MEMORY_BARRIER_2)
          abi.put_u64!(mut mem_buf, doff + 16, endian.read_le_u64(p, so))
          abi.put_u64!(mut mem_buf, doff + 24, endian.read_le_u64(p, so + 8_u64))
          abi.put_u64!(mut mem_buf, doff + 32, endian.read_le_u64(p, so + 16_u64))
          abi.put_u64!(mut mem_buf, doff + 40, endian.read_le_u64(p, so + 24_u64))
        end
        mc = mn.to_u32
      end
    when None then ()
  end
  match cur.take_slice!(64_u64, 16384_u64)
    when Some((bo, bn))
      if bn > 0_u64
        buf_buf = Array[UInt8].filled(bn * 80_u64, 0_u8)
        for i in 0_u64...bn
          so = bo + i * 64_u64
          vb = table.buffers.get(endian.read_le_u64(p, so + 40_u64))
          if vb != 0_u64
            doff = bc.to_int * 80
            abi.put_u32!(mut buf_buf, doff, dffi.STYPE_BUFFER_MEMORY_BARRIER_2)
            abi.put_u64!(mut buf_buf, doff + 16, endian.read_le_u64(p, so))
            abi.put_u64!(mut buf_buf, doff + 24, endian.read_le_u64(p, so + 8_u64))
            abi.put_u64!(mut buf_buf, doff + 32, endian.read_le_u64(p, so + 16_u64))
            abi.put_u64!(mut buf_buf, doff + 40, endian.read_le_u64(p, so + 24_u64))
            abi.put_u32!(mut buf_buf, doff + 48, endian.read_le_u32(p, so + 32_u64))
            abi.put_u32!(mut buf_buf, doff + 52, endian.read_le_u32(p, so + 36_u64))
            abi.put_u64!(mut buf_buf, doff + 56, vb)
            abi.put_u64!(mut buf_buf, doff + 64, endian.read_le_u64(p, so + 48_u64))
            abi.put_u64!(mut buf_buf, doff + 72, endian.read_le_u64(p, so + 56_u64))
            bc += 1_u32
          end
        end
      end
    when None then ()
  end
  match cur.take_slice!(80_u64, 16384_u64)
    when Some((io, in_n))
      if in_n > 0_u64
        img_buf = Array[UInt8].filled(in_n * 96_u64, 0_u8)
        for i in 0_u64...in_n
          so = io + i * 80_u64
          vi = table.images.get(endian.read_le_u64(p, so + 48_u64))
          if vi != 0_u64
            doff = ic.to_int * 96
            abi.put_u32!(mut img_buf, doff, dffi.STYPE_IMAGE_MEMORY_BARRIER_2)
            abi.put_u64!(mut img_buf, doff + 16, endian.read_le_u64(p, so))
            abi.put_u64!(mut img_buf, doff + 24, endian.read_le_u64(p, so + 8_u64))
            abi.put_u64!(mut img_buf, doff + 32, endian.read_le_u64(p, so + 16_u64))
            abi.put_u64!(mut img_buf, doff + 40, endian.read_le_u64(p, so + 24_u64))
            abi.put_u32!(mut img_buf, doff + 48, dffi.sanitize_headless_layout(endian.read_le_u32(p, so + 32_u64)))
            abi.put_u32!(mut img_buf, doff + 52, dffi.sanitize_headless_layout(endian.read_le_u32(p, so + 36_u64)))
            abi.put_u32!(mut img_buf, doff + 56, endian.read_le_u32(p, so + 40_u64))
            abi.put_u32!(mut img_buf, doff + 60, endian.read_le_u32(p, so + 44_u64))
            abi.put_u64!(mut img_buf, doff + 64, vi)
            for k in 0...5
              abi.put_u32!(mut img_buf, doff + 72 + k * 4, endian.read_le_u32(p, so + 56_u64 + k.to_u64 * 4_u64))
            end
            ic += 1_u32
          end
        end
      end
    when None then ()
  end
  (mc, bc, ic)
end

def pack_rendering_att!(p: Bytes, so: UInt64, table: replay.VkReplayTable, mut dst: Array[UInt8], doff: Int64) -> UInt64
  iv_g = endian.read_le_u64(p, so); riv_g = endian.read_le_u64(p, so + 8_u64)
  vk_iv = if iv_g == 0_u64 then 0_u64 else table.image_views.get(iv_g) end
  abi.put_u32!(mut dst, doff, dffi.STYPE_RENDERING_ATTACHMENT_INFO)
  abi.put_u64!(mut dst, doff + 16, vk_iv)
  abi.put_u32!(mut dst, doff + 24, dffi.sanitize_headless_layout(endian.read_le_u32(p, so + 16_u64)))
  abi.put_u32!(mut dst, doff + 28, endian.read_le_u32(p, so + 20_u64))
  abi.put_u64!(mut dst, doff + 32, if riv_g == 0_u64 then 0_u64 else table.image_views.get(riv_g) end)
  abi.put_u32!(mut dst, doff + 40, dffi.sanitize_headless_layout(endian.read_le_u32(p, so + 24_u64)))
  abi.put_u32!(mut dst, doff + 44, endian.read_le_u32(p, so + 28_u64))
  abi.put_u32!(mut dst, doff + 48, endian.read_le_u32(p, so + 32_u64))
  for k in 0...4
    abi.put_u32!(mut dst, doff + 52 + k * 4, endian.read_le_u32(p, so + 40_u64 + k.to_u64 * 4_u64))
  end
  vk_iv
end

def replay_dxvk_wait_events2!(cb_ptr: RawPtr, mut cur: CmdRecCursor, p: Bytes, table: replay.VkReplayTable)
  dep_cnt = match cur.take_pod!(8_u64) when Some(o) then endian.read_le_u32(p, o).to_u64 when None then return end
  return if dep_cnt == 0_u64 || dep_cnt > 64_u64
  match cur.take_slice!(8_u64, 64_u64)
    when Some((eo, ecnt))
      return if ecnt == 0_u64 || ecnt != dep_cnt
      mut evb = Array[UInt8].filled(ecnt * 8_u64, 0_u8)
      mut deps = Array[UInt8].filled(ecnt * 64_u64, 0_u8)
      mut keep = Array[Array[UInt8]].new
      mut ok = true
      for i in 0_u64...ecnt
        ev = table.events.get(endian.read_le_u64(p, eo + i * 8_u64))
        if ev == 0_u64 then ok = false end
        abi.put_u64!(mut evb, i.to_int * 8, ev)
        mut mb = Array[UInt8].new; mut bb = Array[UInt8].new; mut ib = Array[UInt8].new
        (mc, bc, ic) = build_dep_info_barriers!(mut cur, p, table, mut mb, mut bb, mut ib)
        doff = i.to_int * 64
        abi.put_u32!(mut deps, doff, dffi.STYPE_DEPENDENCY_INFO)
        abi.put_u32!(mut deps, doff + 20, mc); if mc > 0_u32 then abi.put_u64!(mut deps, doff + 24, ffi.ptr_to_u64(mb.as_ptr)) end
        abi.put_u32!(mut deps, doff + 32, bc); if bc > 0_u32 then abi.put_u64!(mut deps, doff + 40, ffi.ptr_to_u64(bb.as_ptr)) end
        abi.put_u32!(mut deps, doff + 48, ic); if ic > 0_u32 then abi.put_u64!(mut deps, doff + 56, ffi.ptr_to_u64(ib.as_ptr)) end
        keep.push!(take mb); keep.push!(take bb); keep.push!(take ib)
      end
      if ok then trusted(reason: "vkCmdWaitEvents2(DXVK)") do dffi.vkdxvk.cmd_wait_events2(cb_ptr, ecnt.to_u32, evb.as_ptr, deps.as_ptr) end end
      _ = keep.size
    when None then ()
  end
end

def replay_dxvk_begin_rendering!(cb_ptr: RawPtr, mut cur: CmdRecCursor, p: Bytes, table: replay.VkReplayTable, mut scope: DxvkReplayScope)
  match cur.take_pod!(32_u64)
    when Some(ho)
      flags = endian.read_le_u32(p, ho) & (0xFFFF_FFFF_u32 ^ 1_u32)
      lcnt = endian.read_le_u32(p, ho + 4_u64); vmask = endian.read_le_u32(p, ho + 8_u64)
      has_d = p[ho + 12_u64] != 0_u8; has_s = p[ho + 13_u64] != 0_u8
      match cur.take_slice!(56_u64, 32_u64)
        when Some((co, ccnt))
          mut cols = Array[UInt8].filled(if ccnt == 0_u64 then 72_u64 else ccnt * 72_u64 end, 0_u8)
          mut all_cols_ok = true
          for i in 0_u64...ccnt
            att_off = co + i * 56_u64
            iv_g = endian.read_le_u64(p, att_off)
            vk_iv = pack_rendering_att!(p, att_off, table, mut cols, i.to_int * 72)
            if iv_g != 0_u64 && vk_iv == 0_u64 then all_cols_ok = false end
          end
          mut d_att = Array[UInt8].filled(72_u64, 0_u8); mut s_att = Array[UInt8].filled(72_u64, 0_u8)
          mut eff_d = false; mut eff_s = false
          if has_d then match cur.take_pod!(56_u64) when Some(doff) then eff_d = pack_rendering_att!(p, doff, table, mut d_att, 0) != 0_u64 when None then () end end
          if has_s then match cur.take_pod!(56_u64) when Some(soff) then eff_s = pack_rendering_att!(p, soff, table, mut s_att, 0) != 0_u64 when None then () end end
          return if ccnt > 0_u64 && !all_cols_ok
          mut ri = Array[UInt8].filled(72_u64, 0_u8)
          abi.put_u32!(mut ri, 0, dffi.STYPE_RENDERING_INFO); abi.put_u32!(mut ri, 16, flags)
          for k in 0...4
            abi.put_u32!(mut ri, 20 + k * 4, endian.read_le_u32(p, ho + 16_u64 + k.to_u64 * 4_u64))
          end
          abi.put_u32!(mut ri, 36, if lcnt == 0_u32 then 1_u32 else lcnt end); abi.put_u32!(mut ri, 40, vmask); abi.put_u32!(mut ri, 44, ccnt.to_u32)
          if ccnt > 0_u64 then abi.put_u64!(mut ri, 48, ffi.ptr_to_u64(cols.as_ptr)) end
          if eff_d then abi.put_u64!(mut ri, 56, ffi.ptr_to_u64(d_att.as_ptr)) end
          if eff_s then abi.put_u64!(mut ri, 64, ffi.ptr_to_u64(s_att.as_ptr)) end
          trusted(reason: "vkCmdBeginRendering(DXVK)") do dffi.vkdxvk.cmd_begin_rendering(cb_ptr, ri.as_ptr) end
          scope.in_dyn_rendering = true
        when None then ()
      end
    when None then ()
  end
end

def replay_dxvk_sync_render!(cb_ptr: RawPtr, opc: UInt16, rflags: UInt16, p: Bytes, table: replay.VkReplayTable, mut scope: DxvkReplayScope)
  mut cur = CmdRecCursor.from_bytes(p)
  if opc == cmd_stream.CMD_OP_PIPELINE_BARRIER2
    mut mb = Array[UInt8].new; mut bb = Array[UInt8].new; mut ib = Array[UInt8].new
    (mc, bc, ic) = build_dep_info_barriers!(mut cur, p, table, mut mb, mut bb, mut ib)
    mut dep = Array[UInt8].filled(64_u64, 0_u8)
    abi.put_u32!(mut dep, 0, dffi.STYPE_DEPENDENCY_INFO); abi.put_u32!(mut dep, 16, rflags.to_u32)
    abi.put_u32!(mut dep, 20, mc); if mc > 0_u32 then abi.put_u64!(mut dep, 24, ffi.ptr_to_u64(mb.as_ptr)) end
    abi.put_u32!(mut dep, 32, bc); if bc > 0_u32 then abi.put_u64!(mut dep, 40, ffi.ptr_to_u64(bb.as_ptr)) end
    abi.put_u32!(mut dep, 48, ic); if ic > 0_u32 then abi.put_u64!(mut dep, 56, ffi.ptr_to_u64(ib.as_ptr)) end
    trusted(reason: "vkCmdPipelineBarrier2(DXVK)") do dffi.vkdxvk.cmd_pipeline_barrier2(cb_ptr, dep.as_ptr) end
  elsif opc == cmd_stream.CMD_OP_SET_EVENT2
    match cur.take_pod!(8_u64)
      when Some(o)
        ev = table.events.get(endian.read_le_u64(p, o))
        mut mb = Array[UInt8].new; mut bb = Array[UInt8].new; mut ib = Array[UInt8].new
        (mc, bc, ic) = build_dep_info_barriers!(mut cur, p, table, mut mb, mut bb, mut ib)
        if ev != 0_u64
          mut dep = Array[UInt8].filled(64_u64, 0_u8); abi.put_u32!(mut dep, 0, dffi.STYPE_DEPENDENCY_INFO)
          abi.put_u32!(mut dep, 20, mc); if mc > 0_u32 then abi.put_u64!(mut dep, 24, ffi.ptr_to_u64(mb.as_ptr)) end
          abi.put_u32!(mut dep, 32, bc); if bc > 0_u32 then abi.put_u64!(mut dep, 40, ffi.ptr_to_u64(bb.as_ptr)) end
          abi.put_u32!(mut dep, 48, ic); if ic > 0_u32 then abi.put_u64!(mut dep, 56, ffi.ptr_to_u64(ib.as_ptr)) end
          trusted(reason: "vkCmdSetEvent2(DXVK)") do dffi.vkdxvk.cmd_set_event2(cb_ptr, ev, dep.as_ptr) end
        end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_RESET_EVENT2
    match cur.take_pod!(16_u64)
      when Some(o)
        ev = table.events.get(endian.read_le_u64(p, o))
        if ev != 0_u64 then trusted(reason: "vkCmdResetEvent2(DXVK)") do dffi.vkdxvk.cmd_reset_event2(cb_ptr, ev, endian.read_le_u64(p, o + 8_u64)) end end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_WAIT_EVENTS2
    replay_dxvk_wait_events2!(cb_ptr, mut cur, p, table)
  elsif opc == cmd_stream.CMD_OP_BEGIN_RENDERING
    replay_dxvk_begin_rendering!(cb_ptr, mut cur, p, table, mut scope)
  elsif opc == cmd_stream.CMD_OP_END_RENDERING
    if scope.in_dyn_rendering
      trusted(reason: "vkCmdEndRendering(DXVK)") do dffi.vkdxvk.cmd_end_rendering(cb_ptr) end
      scope.in_dyn_rendering = false
    end
  elsif opc == cmd_stream.CMD_OP_BEGIN_RENDER_PASS2
    match cur.take_pod!(40_u64)
      when Some(ho)
        rp = table.render_passes.get(endian.read_le_u64(p, ho)); fb = table.framebuffers.get(endian.read_le_u64(p, ho + 8_u64))
        match cur.take_slice!(16_u64, 64_u64)
          when Some((co, ccnt))
            if rp != 0_u64 && fb != 0_u64
              mut cv = Array[UInt8].filled(if ccnt == 0_u64 then 16_u64 else ccnt * 16_u64 end, 0_u8)
              for i in 0_u64...ccnt
                for k in 0...4
                  abi.put_u32!(mut cv, i.to_int * 16 + k * 4, endian.read_le_u32(p, co + i * 16_u64 + k.to_u64 * 4_u64))
                end
              end
              mut bi = Array[UInt8].filled(64_u64, 0_u8); abi.put_u32!(mut bi, 0, abi.VK_STYPE_RENDER_PASS_BEGIN_INFO)
              abi.put_u64!(mut bi, 16, rp); abi.put_u64!(mut bi, 24, fb)
              for k in 0...4
                abi.put_u32!(mut bi, 32 + k * 4, endian.read_le_u32(p, ho + 16_u64 + k.to_u64 * 4_u64))
              end
              abi.put_u32!(mut bi, 48, ccnt.to_u32); if ccnt > 0_u64 then abi.put_u64!(mut bi, 56, ffi.ptr_to_u64(cv.as_ptr)) end
              trusted(reason: "vkCmdBeginRenderPass(DXVK)") do replay.vkcmd.cmd_begin_render_pass(cb_ptr, bi.as_ptr, 0_u32) end
              scope.in_render_pass = true
            end
          when None then ()
        end
      when None then ()
    end
  elsif opc == 0x0027_u16
    if scope.in_render_pass then trusted(reason: "vkCmdNextSubpass(DXVK)") do dffi.vkdxvk.cmd_next_subpass(cb_ptr, 0_u32) end end
  elsif opc == cmd_stream.CMD_OP_END_RENDER_PASS2
    if scope.in_render_pass
      trusted(reason: "vkCmdEndRenderPass(DXVK)") do replay.vkcmd.cmd_end_render_pass(cb_ptr) end
      scope.in_render_pass = false
    end
  elsif opc == 0x0029_u16
    return if !scope.in_render_pass && !scope.in_dyn_rendering
    _ = cur.take_pod!(8_u64)
    a_opt = cur.take_slice!(24_u64, 32_u64); r_opt = cur.take_slice!(24_u64, 64_u64)
    match (a_opt, r_opt)
      when (Some((ao, ac)), Some((ro, rc_n)))
        if ac > 0_u64 && rc_n > 0_u64
          mut ab = Array[UInt8].with_capacity(ac * 24_u64); mut rb = Array[UInt8].with_capacity(rc_n * 24_u64)
          for k in 0_u64...(ac * 24_u64)
            ab.push!(p[ao + k])
          end
          for k in 0_u64...(rc_n * 24_u64)
            rb.push!(p[ro + k])
          end
          trusted(reason: "vkCmdClearAttachments(DXVK)") do dffi.vkdxvk.cmd_clear_attachments(cb_ptr, ac.to_u32, ab.as_ptr, rc_n.to_u32, rb.as_ptr) end
        end
      when _ then ()
    end
  end
end

pub def record_dxvk_hcmd_into_cb!(
  dev_ptr: RawPtr,
  cb_ptr: RawPtr,
  hcmd_bytes: Bytes,
  table: replay.VkReplayTable,
  supports_timestamps: Bool
) -> abi.HcmdReplayStats
  mut bi = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut bi, abi.VK_OFF_STYPE, abi.VK_STYPE_COMMAND_BUFFER_BEGIN_INFO)
  abi.put_u32!(mut bi, abi.VK_OFF_FLAGS, 1_u32)
  rc_b = trusted(reason: "vkBeginCommandBuffer(DXVK)") do replay.vkcmd.begin_cmd_buffer(cb_ptr, bi.as_ptr) end
  return abi.HcmdReplayStats.new(vk_result: rc_b, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64) if rc_b != abi.VK_SUCCESS
  mut sr = match cmd_stream.CmdStreamReader.from_bytes(hcmd_bytes)
    when Ok(r)  then r
    when Err(_)
      _ = trusted(reason: "vkEndCommandBuffer(DXVK err)") do replay.vkcmd.end_cmd_buffer(cb_ptr) end
      return abi.HcmdReplayStats.new(vk_result: abi.VK_ERROR_UNKNOWN, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
  end
  mut c = drext.DxvkCounters.new(dispatches: 0_u64, draws: 0_u64, copies: 0_u64, clears: 0_u64)
  mut scope = DxvkReplayScope.new(in_dyn_rendering: false, in_render_pass: false, gfx_pipe_bound: false, compute_pipe_bound: false)
  mut recs: UInt64 = 0_u64
  while recs < 65536_u64
    match sr.next_record!
      when Ok(opt)
        match opt
          when None then break
          when Some(rec)
            recs += 1_u64
            opc = rec.header.opcode
            if opc >= 0x0001_u16 && opc <= 0x0009_u16
              replay_dxvk_draws!(cb_ptr, opc, rec.payload, table, mut c, scope)
            elsif opc >= 0x0010_u16 && opc <= 0x0013_u16
              replay_dxvk_bind_desc!(dev_ptr, cb_ptr, opc, rec.payload, table, mut scope)
            elsif opc >= 0x0014_u16 && opc <= 0x0017_u16
              replay_dxvk_bind_vb_ib!(cb_ptr, opc, rec.payload, table)
            elsif opc >= 0x0020_u16 && opc <= 0x0029_u16
              replay_dxvk_sync_render!(cb_ptr, opc, rec.header.flags, rec.payload, table, mut scope)
            elsif opc >= 0x0030_u16 && opc <= 0x0039_u16
              drext.replay_dxvk_transfer!(cb_ptr, opc, rec.payload, table, mut c)
            else
              drext.replay_dxvk_state_and_queries!(dev_ptr, cb_ptr, opc, rec.header.flags, rec.payload, table, supports_timestamps)
            end
        end
      when Err(_)
        if scope.in_dyn_rendering then trusted(reason: "closing dangling dynamic rendering on err") do dffi.vkdxvk.cmd_end_rendering(cb_ptr) end end
        if scope.in_render_pass then trusted(reason: "closing dangling render pass on err") do replay.vkcmd.cmd_end_render_pass(cb_ptr) end end
        _ = trusted(reason: "vkEndCommandBuffer(DXVK rec err)") do replay.vkcmd.end_cmd_buffer(cb_ptr) end
        return abi.HcmdReplayStats.new(vk_result: abi.VK_ERROR_UNKNOWN, records_replayed: recs, dispatches_executed: c.dispatches, draws_executed: c.draws, copies_executed: c.copies, clears_executed: c.clears)
    end
  end
  if scope.in_dyn_rendering then trusted(reason: "closing dangling dynamic rendering") do dffi.vkdxvk.cmd_end_rendering(cb_ptr) end end
  if scope.in_render_pass then trusted(reason: "closing dangling render pass") do replay.vkcmd.cmd_end_render_pass(cb_ptr) end end
  rc_e = trusted(reason: "vkEndCommandBuffer(DXVK)") do replay.vkcmd.end_cmd_buffer(cb_ptr) end
  abi.HcmdReplayStats.new(vk_result: rc_e, records_replayed: recs, dispatches_executed: c.dispatches, draws_executed: c.draws, copies_executed: c.copies, clears_executed: c.clears)
end
