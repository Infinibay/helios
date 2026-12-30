# Helios Host — DXVK 2.6+ HCMD Transfer, Clear, Dynamic State (EDS1/2/3) & Query Replay
# Owns:    HCMD 0x0030..0x006F replay matching cmd_stream/records.rs (multi-region copies/blits/resolves, EDS1/2/3, queries)
# Flow:    vk_dxvk_replay -> vk_dxvk_replay_ext -> vk_dxvk_ffi / vk_replay.vkcmd
# Failure: bounds-checks all slice counts and query indices; optional extension states no-op cleanly if unsupported
# Debug:   modular <= 450L companion to vk_dxvk_replay.dm keeping every function <= 100 non-blank LOC

module HeliosHostVkDxvkReplayExt

import std.core.endian as endian
import std.os.ffi as ffi
import helios_proto.cmd_stream as cmd_stream
import helios_proto.debug_trace as dt
import vk_abi as abi
import vk_replay as replay
import vk_dxvk_ffi as dffi

pub struct DxvkCounters
  dispatches: UInt64
  draws: UInt64
  copies: UInt64
  clears: UInt64
end

def align8(v: UInt64) -> UInt64 = (v + 7_u64) & 0xFFFF_FFFF_FFFF_FFF8_u64

def take_slice_ext(p: Bytes, pos: UInt64, elem_sz: UInt64, max_cnt: UInt64) -> Option[(UInt64, UInt64, UInt64)]
  return None if pos + 8_u64 > p.size
  cnt = endian.read_le_u32(p, pos).to_u64
  return None if cnt > max_cnt
  data_off = pos + 8_u64
  blen = cnt * elem_sz
  return None if data_off + blen > p.size
  nxt = align8(data_off + blen)
  Some((data_off, cnt, if nxt > p.size then p.size else nxt end))
end

def u32_bits_to_f32(bits: UInt32) -> Float32
  mut arr = Array[Float32].filled(1_u64, 0.0_f32)
  le = endian.write_le_u32(bits)
  trusted(reason: "bitcasting IEEE-754 UInt32 bits to Float32") do ffi.memmove!(arr.as_mut_ptr, le.as_ptr, 4_u64) end
  arr[0]
end

def replay_dxvk_copy_blit!(cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: replay.VkReplayTable, mut c: DxvkCounters) -> Bool
  if opc == cmd_stream.CMD_OP_COPY_BUFFER2 && p.size >= 24_u64
    src = table.buffers.get(endian.read_le_u64(p, 0_u64)); dst = table.buffers.get(endian.read_le_u64(p, 8_u64))
    match take_slice_ext(p, 16_u64, 24_u64, 16384_u64)
      when Some((ro, cnt, _))
        if src != 0_u64 && dst != 0_u64 && cnt > 0_u64
          mut rb = Array[UInt8].with_capacity(cnt * 24_u64)
          for k in 0_u64...(cnt * 24_u64)
            rb.push!(p[ro + k])
          end
          trusted(reason: "vkCmdCopyBuffer(DXVK)") do replay.vkcmd.cmd_copy_buffer(cb_ptr, src, dst, cnt.to_u32, rb.as_ptr) end
          c.copies += 1_u64
        end
      when None then ()
    end
    return true
  elsif opc == cmd_stream.CMD_OP_COPY_IMAGE2 && p.size >= 32_u64
    src = table.images.get(endian.read_le_u64(p, 0_u64)); dst = table.images.get(endian.read_le_u64(p, 8_u64))
    slay = dffi.sanitize_headless_layout(endian.read_le_u32(p, 16_u64)); dlay = dffi.sanitize_headless_layout(endian.read_le_u32(p, 20_u64))
    match take_slice_ext(p, 24_u64, 80_u64, 16384_u64)
      when Some((ro, cnt, _))
        if src != 0_u64 && dst != 0_u64 && cnt > 0_u64
          mut rb = Array[UInt8].filled(cnt * 68_u64, 0_u8)
          for i in 0_u64...cnt
            so = ro + i * 80_u64; doff = i.to_int * 68
            for k in 0...7
              abi.put_u32!(mut rb, doff + k * 4, endian.read_le_u32(p, so + k.to_u64 * 4_u64))
            end
            for k in 0...7
              abi.put_u32!(mut rb, doff + 28 + k * 4, endian.read_le_u32(p, so + 32_u64 + k.to_u64 * 4_u64))
            end
            for k in 0...3
              abi.put_u32!(mut rb, doff + 56 + k * 4, endian.read_le_u32(p, so + 64_u64 + k.to_u64 * 4_u64))
            end
          end
          trusted(reason: "vkCmdCopyImage(DXVK)") do replay.vkcmd.cmd_copy_image(cb_ptr, src, slay, dst, dlay, cnt.to_u32, rb.as_ptr) end
          c.copies += 1_u64
        end
      when None then ()
    end
    return true
  elsif (opc == cmd_stream.CMD_OP_COPY_BUFFER_TO_IMAGE2 || opc == cmd_stream.CMD_OP_COPY_IMAGE_TO_BUFFER2) && p.size >= 32_u64
    buf = table.buffers.get(endian.read_le_u64(p, 0_u64)); img = table.images.get(endian.read_le_u64(p, 8_u64))
    ilay = dffi.sanitize_headless_layout(endian.read_le_u32(p, 16_u64))
    match take_slice_ext(p, 24_u64, 64_u64, 16384_u64)
      when Some((ro, cnt, _))
        if buf != 0_u64 && img != 0_u64 && cnt > 0_u64
          mut rb = Array[UInt8].filled(cnt * 56_u64, 0_u8)
          for i in 0_u64...cnt
            so = ro + i * 64_u64; doff = i.to_int * 56
            abi.put_u64!(mut rb, doff, endian.read_le_u64(p, so))
            for k in 0...9
              abi.put_u32!(mut rb, doff + 8 + k * 4, endian.read_le_u32(p, so + 8_u64 + k.to_u64 * 4_u64))
            end
            for k in 0...3
              abi.put_u32!(mut rb, doff + 44 + k * 4, endian.read_le_u32(p, so + 48_u64 + k.to_u64 * 4_u64))
            end
          end
          if opc == cmd_stream.CMD_OP_COPY_BUFFER_TO_IMAGE2
            trusted(reason: "vkCmdCopyBufferToImage(DXVK)") do replay.vkcmd.cmd_copy_buf_to_img(cb_ptr, buf, img, ilay, cnt.to_u32, rb.as_ptr) end
          else
            trusted(reason: "vkCmdCopyImageToBuffer(DXVK)") do replay.vkcmd.cmd_copy_img_to_buf(cb_ptr, img, ilay, buf, cnt.to_u32, rb.as_ptr) end
          end
          c.copies += 1_u64
        end
      when None then ()
    end
    return true
  elsif opc == cmd_stream.CMD_OP_BLIT_IMAGE2 && p.size >= 40_u64
    src = table.images.get(endian.read_le_u64(p, 0_u64)); dst = table.images.get(endian.read_le_u64(p, 8_u64))
    slay = dffi.sanitize_headless_layout(endian.read_le_u32(p, 16_u64)); dlay = dffi.sanitize_headless_layout(endian.read_le_u32(p, 20_u64)); flt = endian.read_le_u32(p, 24_u64)
    match take_slice_ext(p, 32_u64, 80_u64, 16384_u64)
      when Some((ro, cnt, _))
        if src != 0_u64 && dst != 0_u64 && cnt > 0_u64
          mut rb = Array[UInt8].with_capacity(cnt * 80_u64)
          for k in 0_u64...(cnt * 80_u64)
            rb.push!(p[ro + k])
          end
          trusted(reason: "vkCmdBlitImage(DXVK)") do replay.vkcmd.cmd_blit_image(cb_ptr, src, slay, dst, dlay, cnt.to_u32, rb.as_ptr, flt) end
          c.copies += 1_u64
        end
      when None then ()
    end
    return true
  end
  false
end

pub def replay_dxvk_transfer!(cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: replay.VkReplayTable, mut c: DxvkCounters)
  return if replay_dxvk_copy_blit!(cb_ptr, opc, p, table, mut c)
  if opc == 0x0035_u16 && p.size >= 32_u64
    src = table.images.get(endian.read_le_u64(p, 0_u64)); dst = table.images.get(endian.read_le_u64(p, 8_u64))
    slay = dffi.sanitize_headless_layout(endian.read_le_u32(p, 16_u64)); dlay = dffi.sanitize_headless_layout(endian.read_le_u32(p, 20_u64))
    match take_slice_ext(p, 24_u64, 80_u64, 16384_u64)
      when Some((ro, cnt, _))
        if src != 0_u64 && dst != 0_u64 && cnt > 0_u64
          mut rb = Array[UInt8].filled(cnt * 68_u64, 0_u8)
          for i in 0_u64...cnt
            so = ro + i * 80_u64; doff = i.to_int * 68
            for k in 0...7
              abi.put_u32!(mut rb, doff + k * 4, endian.read_le_u32(p, so + k.to_u64 * 4_u64))
            end
            for k in 0...7
              abi.put_u32!(mut rb, doff + 28 + k * 4, endian.read_le_u32(p, so + 32_u64 + k.to_u64 * 4_u64))
            end
            for k in 0...3
              abi.put_u32!(mut rb, doff + 56 + k * 4, endian.read_le_u32(p, so + 64_u64 + k.to_u64 * 4_u64))
            end
          end
          trusted(reason: "vkCmdResolveImage(DXVK)") do dffi.vkdxvk.cmd_resolve_image(cb_ptr, src, slay, dst, dlay, cnt.to_u32, rb.as_ptr) end
          c.copies += 1_u64
        end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_FILL_BUFFER && p.size >= 28_u64
    dst = table.buffers.get(endian.read_le_u64(p, 0_u64))
    if dst != 0_u64
      trusted(reason: "vkCmdFillBuffer(DXVK)") do replay.vkcmd.cmd_fill_buffer(cb_ptr, dst, endian.read_le_u64(p, 8_u64), endian.read_le_u64(p, 16_u64), endian.read_le_u32(p, 24_u64)) end
      c.clears += 1_u64
    end
  elsif opc == cmd_stream.CMD_OP_UPDATE_BUFFER && p.size >= 24_u64
    dst = table.buffers.get(endian.read_le_u64(p, 0_u64)); off = endian.read_le_u64(p, 8_u64)
    match take_slice_ext(p, 16_u64, 1_u64, 65536_u64)
      when Some((bo, blen, _))
        if dst != 0_u64 && blen > 0_u64 && (blen % 4_u64) == 0_u64 && (off % 4_u64) == 0_u64
          mut db = Array[UInt8].with_capacity(blen)
          for k in 0_u64...blen
            db.push!(p[bo + k])
          end
          trusted(reason: "vkCmdUpdateBuffer(DXVK)") do replay.vkcmd.cmd_update_buffer(cb_ptr, dst, off, blen, db.as_ptr) end
          c.copies += 1_u64
        end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_CLEAR_COLOR_IMAGE && p.size >= 40_u64
    img = table.images.get(endian.read_le_u64(p, 0_u64)); ilay = dffi.sanitize_headless_layout(endian.read_le_u32(p, 8_u64))
    mut col = Array[UInt8].filled(16_u64, 0_u8)
    for k in 0...4
      abi.put_u32!(mut col, k * 4, endian.read_le_u32(p, 16_u64 + k.to_u64 * 4_u64))
    end
    match take_slice_ext(p, 32_u64, 24_u64, 64_u64)
      when Some((ro, cnt, _))
        if img != 0_u64 && cnt > 0_u64
          mut rng = Array[UInt8].filled(cnt * 20_u64, 0_u8)
          for i in 0_u64...cnt
            for k in 0...5
              abi.put_u32!(mut rng, i.to_int * 20 + k * 4, endian.read_le_u32(p, ro + i * 24_u64 + k.to_u64 * 4_u64))
            end
          end
          trusted(reason: "vkCmdClearColorImage(DXVK)") do replay.vkcmd.cmd_clear_color_image(cb_ptr, img, ilay, col.as_ptr, cnt.to_u32, rng.as_ptr) end
          c.clears += 1_u64
        end
      when None then ()
    end
  elsif opc == 0x0039_u16 && p.size >= 32_u64
    img = table.images.get(endian.read_le_u64(p, 0_u64)); ilay = dffi.sanitize_headless_layout(endian.read_le_u32(p, 8_u64))
    mut ds_v = Array[UInt8].filled(8_u64, 0_u8)
    abi.put_u32!(mut ds_v, 0, endian.read_le_u32(p, 12_u64)); abi.put_u32!(mut ds_v, 4, endian.read_le_u32(p, 16_u64))
    match take_slice_ext(p, 24_u64, 24_u64, 64_u64)
      when Some((ro, cnt, _))
        if img != 0_u64 && cnt > 0_u64
          mut rng = Array[UInt8].filled(cnt * 20_u64, 0_u8)
          for i in 0_u64...cnt
            for k in 0...5
              abi.put_u32!(mut rng, i.to_int * 20 + k * 4, endian.read_le_u32(p, ro + i * 24_u64 + k.to_u64 * 4_u64))
            end
          end
          trusted(reason: "vkCmdClearDepthStencilImage(DXVK)") do dffi.vkdxvk.cmd_clear_depth_stencil_image(cb_ptr, img, ilay, ds_v.as_ptr, cnt.to_u32, rng.as_ptr) end
          c.clears += 1_u64
        end
      when None then ()
    end
  end
end

pub def replay_dxvk_state_and_queries!(dev_ptr: RawPtr, cb_ptr: RawPtr, opc: UInt16, rflags: UInt16, p: Bytes, table: replay.VkReplayTable, supports_ts: Bool)
  if opc == cmd_stream.CMD_OP_SET_VIEWPORT_WITH_COUNT
    match take_slice_ext(p, 0_u64, 24_u64, 16_u64)
      when Some((vo, cnt, _))
        if cnt > 0_u64
          mut vb = Array[UInt8].with_capacity(cnt * 24_u64)
          for k in 0_u64...(cnt * 24_u64)
            vb.push!(p[vo + k])
          end
          if rflags == 0xFFFF_u16
            trusted(reason: "vkCmdSetViewportWithCount(DXVK)") do dffi.vkdxvk.cmd_set_viewport_with_count(cb_ptr, cnt.to_u32, vb.as_ptr) end
          else
            trusted(reason: "vkCmdSetViewport(DXVK)") do replay.vkcmd.cmd_set_viewport(cb_ptr, rflags.to_u32, cnt.to_u32, vb.as_ptr) end
          end
        end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_SET_SCISSOR_WITH_COUNT
    match take_slice_ext(p, 0_u64, 16_u64, 16_u64)
      when Some((so, cnt, _))
        if cnt > 0_u64
          mut sb = Array[UInt8].with_capacity(cnt * 16_u64)
          for k in 0_u64...(cnt * 16_u64)
            sb.push!(p[so + k])
          end
          if rflags == 0xFFFF_u16
            trusted(reason: "vkCmdSetScissorWithCount(DXVK)") do dffi.vkdxvk.cmd_set_scissor_with_count(cb_ptr, cnt.to_u32, sb.as_ptr) end
          else
            trusted(reason: "vkCmdSetScissor(DXVK)") do replay.vkcmd.cmd_set_scissor(cb_ptr, rflags.to_u32, cnt.to_u32, sb.as_ptr) end
          end
        end
      when None then ()
    end
  elsif opc == cmd_stream.CMD_OP_SET_BLEND_CONSTANTS && p.size >= 16_u64
    mut bc = Array[UInt8].with_capacity(16_u64)
    for k in 0_u64...16_u64
      bc.push!(p[k])
    end
    trusted(reason: "vkCmdSetBlendConstants(DXVK)") do replay.vkcmd.cmd_set_blend_constants(cb_ptr, bc.as_ptr) end
  elsif opc == cmd_stream.CMD_OP_SET_LINE_WIDTH && p.size >= 4_u64
    trusted(reason: "vkCmdSetLineWidth(DXVK)") do replay.vkcmd.cmd_set_line_width(cb_ptr, u32_bits_to_f32(endian.read_le_u32(p, 0_u64))) end
  elsif opc == cmd_stream.CMD_OP_SET_DEPTH_BIAS && p.size >= 12_u64
    trusted(reason: "vkCmdSetDepthBias(DXVK)") do replay.vkcmd.cmd_set_depth_bias(cb_ptr, u32_bits_to_f32(endian.read_le_u32(p, 0_u64)), u32_bits_to_f32(endian.read_le_u32(p, 4_u64)), u32_bits_to_f32(endian.read_le_u32(p, 8_u64))) end
  elsif opc == 0x003F_u16 && p.size >= 8_u64
    trusted(reason: "vkCmdSetDepthBounds(DXVK)") do dffi.vkdxvk.cmd_set_depth_bounds(cb_ptr, u32_bits_to_f32(endian.read_le_u32(p, 0_u64)), u32_bits_to_f32(endian.read_le_u32(p, 4_u64))) end
  elsif opc == cmd_stream.CMD_OP_SET_STENCIL_MASK_REF && p.size >= 12_u64
    face = endian.read_le_u32(p, 0_u64); val = endian.read_le_u32(p, 4_u64); kind = endian.read_le_u32(p, 8_u64)
    if kind == 0_u32 then trusted(reason: "vkCmdSetStencilCompareMask(DXVK)") do replay.vkcmd.cmd_set_stencil_compare_mask(cb_ptr, face, val) end
    elsif kind == 1_u32 then trusted(reason: "vkCmdSetStencilWriteMask(DXVK)") do replay.vkcmd.cmd_set_stencil_write_mask(cb_ptr, face, val) end
    else trusted(reason: "vkCmdSetStencilReference(DXVK)") do replay.vkcmd.cmd_set_stencil_reference(cb_ptr, face, val) end end
  elsif opc == 0x0041_u16 && p.size >= 8_u64
    fld = endian.read_le_u32(p, 0_u64); val = endian.read_le_u32(p, 4_u64)
    if fld == 0_u32 then trusted(reason: "vkCmdSetCullMode") do dffi.vkdxvk.cmd_set_cull_mode(cb_ptr, val) end
    elsif fld == 1_u32 then trusted(reason: "vkCmdSetFrontFace") do dffi.vkdxvk.cmd_set_front_face(cb_ptr, val) end
    else trusted(reason: "vkCmdSetPrimitiveTopology") do dffi.vkdxvk.cmd_set_primitive_topology(cb_ptr, val) end end
  elsif opc == 0x0042_u16 && p.size >= 24_u64
    fld = endian.read_le_u32(p, 0_u64); vof = endian.read_le_u32(p, 4_u64)
    if fld == 0_u32 then trusted(reason: "vkCmdSetDepthTestEnable") do dffi.vkdxvk.cmd_set_depth_test_enable(cb_ptr, if vof != 0_u32 then 1_u32 else 0_u32 end) end
    elsif fld == 1_u32 then trusted(reason: "vkCmdSetDepthWriteEnable") do dffi.vkdxvk.cmd_set_depth_write_enable(cb_ptr, if vof != 0_u32 then 1_u32 else 0_u32 end) end
    elsif fld == 2_u32 then trusted(reason: "vkCmdSetDepthCompareOp") do dffi.vkdxvk.cmd_set_depth_compare_op(cb_ptr, vof) end
    elsif fld == 3_u32 then trusted(reason: "vkCmdSetDepthBoundsTestEnable") do dffi.vkdxvk.cmd_set_depth_bounds_test_enable(cb_ptr, if vof != 0_u32 then 1_u32 else 0_u32 end) end
    elsif fld == 4_u32 then trusted(reason: "vkCmdSetStencilTestEnable") do dffi.vkdxvk.cmd_set_stencil_test_enable(cb_ptr, if vof != 0_u32 then 1_u32 else 0_u32 end) end
    else trusted(reason: "vkCmdSetStencilOp") do dffi.vkdxvk.cmd_set_stencil_op(cb_ptr, vof, endian.read_le_u32(p, 8_u64), endian.read_le_u32(p, 12_u64), endian.read_le_u32(p, 16_u64), endian.read_le_u32(p, 20_u64)) end end
  elsif opc == 0x0043_u16 && p.size >= 8_u64
    fld = endian.read_le_u32(p, 0_u64); val = endian.read_le_u32(p, 4_u64)
    if fld == 0_u32 then trusted(reason: "vkCmdSetRasterizerDiscardEnable") do dffi.vkdxvk.cmd_set_rasterizer_discard_enable(cb_ptr, if val != 0_u32 then 1_u32 else 0_u32 end) end
    elsif fld == 1_u32 then trusted(reason: "vkCmdSetDepthBiasEnable") do dffi.vkdxvk.cmd_set_depth_bias_enable(cb_ptr, if val != 0_u32 then 1_u32 else 0_u32 end) end
    elsif fld == 2_u32 then trusted(reason: "vkCmdSetPrimitiveRestartEnable") do dffi.vkdxvk.cmd_set_primitive_restart_enable(cb_ptr, if val != 0_u32 then 1_u32 else 0_u32 end) end end
  elsif opc == cmd_stream.CMD_OP_RESET_QUERY_POOL && p.size >= 16_u64
    qp = table.query_pools.get(endian.read_le_u64(p, 0_u64))
    if qp != 0_u64 then trusted(reason: "vkCmdResetQueryPool(DXVK)") do replay.vkcmd.cmd_reset_query_pool(cb_ptr, qp, endian.read_le_u32(p, 8_u64), endian.read_le_u32(p, 12_u64)) end end
  elsif opc == cmd_stream.CMD_OP_BEGIN_END_QUERY && p.size >= 16_u64
    qp = table.query_pools.get(endian.read_le_u64(p, 0_u64))
    if qp != 0_u64
      if rflags == 0_u16 then trusted(reason: "vkCmdBeginQuery(DXVK)") do replay.vkcmd.cmd_begin_query(cb_ptr, qp, endian.read_le_u32(p, 8_u64), endian.read_le_u32(p, 12_u64)) end
      else trusted(reason: "vkCmdEndQuery(DXVK)") do replay.vkcmd.cmd_end_query(cb_ptr, qp, endian.read_le_u32(p, 8_u64)) end end
    end
  elsif opc == cmd_stream.CMD_OP_WRITE_TIMESTAMP2 && p.size >= 24_u64 && supports_ts
    st = endian.read_le_u64(p, 0_u64); qp = table.query_pools.get(endian.read_le_u64(p, 8_u64)); q = endian.read_le_u32(p, 16_u64)
    if qp != 0_u64 then trusted(reason: "vkCmdWriteTimestamp2(DXVK)") do dffi.vkdxvk.cmd_write_timestamp2(cb_ptr, st, qp, q) end end
  elsif opc == 0x0047_u16 && p.size >= 48_u64
    qp = table.query_pools.get(endian.read_le_u64(p, 0_u64)); dst = table.buffers.get(endian.read_le_u64(p, 8_u64))
    if qp != 0_u64 && dst != 0_u64
      trusted(reason: "vkCmdCopyQueryPoolResults(DXVK)") do dffi.vkdxvk.cmd_copy_query_pool_results(cb_ptr, qp, endian.read_le_u32(p, 32_u64), endian.read_le_u32(p, 36_u64), dst, endian.read_le_u64(p, 16_u64), endian.read_le_u64(p, 24_u64), endian.read_le_u32(p, 40_u64)) end
    end
  elsif replay_dxvk_xfb_and_cond!(dev_ptr, cb_ptr, opc, p, table)
    ()
  else
    replay_dxvk_eds3_state!(dev_ptr, cb_ptr, opc, p)
  end
end

# Replays VK_EXT_transform_feedback (0x004A..0x004F) & VK_EXT_conditional_rendering (0x005E/0x005F) (HOST-08).
def replay_dxvk_xfb_and_cond!(dev_ptr: RawPtr, cb_ptr: RawPtr, opc: UInt16, p: Bytes, table: replay.VkReplayTable) -> Bool
  if opc == 0x004A_u16 && p.size >= 16_u64
    first = endian.read_le_u32(p, 0_u64); cnt = endian.read_le_u32(p, 4_u64)
    if cnt > 0_u32 && cnt <= 4_u32 && p.size >= 8_u64 + cnt.to_u64 * 24_u64
      pfn = dffi.resolve_dev_pfn(dev_ptr, "vkCmdBindTransformFeedbackBuffersEXT")
      if pfn != 0_u64
        mut bufs = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
        mut offs = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
        mut szs = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
        for i in 0_u64...cnt.to_u64
          base = 8_u64 + i * 24_u64
          abi.put_u64!(mut bufs, i.to_int * 8, table.buffers.get(endian.read_le_u64(p, base)))
          abi.put_u64!(mut offs, i.to_int * 8, endian.read_le_u64(p, base + 8_u64))
          abi.put_u64!(mut szs, i.to_int * 8, endian.read_le_u64(p, base + 16_u64))
        end
        trusted(reason: "vkCmdBindTransformFeedbackBuffersEXT") do
          Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, first, cnt, bufs.as_ptr, offs.as_ptr, szs.as_ptr)
        end
      end
    end
    return true
  elsif (opc == 0x004B_u16 || opc == 0x004C_u16) && p.size >= 8_u64
    first = endian.read_le_u32(p, 0_u64); cnt = endian.read_le_u32(p, 4_u64)
    fn_n = if opc == 0x004B_u16 then "vkCmdBeginTransformFeedbackEXT" else "vkCmdEndTransformFeedbackEXT" end
    pfn = dffi.resolve_dev_pfn(dev_ptr, fn_n)
    if pfn != 0_u64 && cnt <= 4_u32
      if cnt > 0_u32 && p.size >= 8_u64 + cnt.to_u64 * 16_u64
        mut cbs = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
        mut cofs = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
        for i in 0_u64...cnt.to_u64
          abi.put_u64!(mut cbs, i.to_int * 8, table.buffers.get(endian.read_le_u64(p, 8_u64 + i * 16_u64)))
          abi.put_u64!(mut cofs, i.to_int * 8, endian.read_le_u64(p, 16_u64 + i * 16_u64))
        end
        trusted(reason: "vkCmdBegin/EndTransformFeedbackEXT") do
          Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, first, cnt, cbs.as_ptr, cofs.as_ptr)
        end
      else
        trusted(reason: "vkCmdBegin/EndTransformFeedbackEXT(null counters)") do
          Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, first, 0_u32, Ffi.null, Ffi.null)
        end
      end
    end
    return true
  elsif (opc == 0x004D_u16 || opc == 0x004E_u16) && p.size >= 20_u64
    qp = table.query_pools.get(endian.read_le_u64(p, 0_u64))
    q_i = endian.read_le_u32(p, 8_u64); fl = endian.read_le_u32(p, 12_u64); idx = endian.read_le_u32(p, 16_u64)
    if qp != 0_u64
      if opc == 0x004D_u16
        pfn = dffi.resolve_dev_pfn(dev_ptr, "vkCmdBeginQueryIndexedEXT")
        if pfn != 0_u64 then trusted(reason: "vkCmdBeginQueryIndexedEXT") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, qp, q_i, fl, idx) end end
      else
        pfn = dffi.resolve_dev_pfn(dev_ptr, "vkCmdEndQueryIndexedEXT")
        if pfn != 0_u64 then trusted(reason: "vkCmdEndQueryIndexedEXT") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, qp, q_i, idx) end end
      end
    end
    return true
  elsif opc == 0x004F_u16 && p.size >= 32_u64
    cbuf = table.buffers.get(endian.read_le_u64(p, 8_u64))
    pfn = dffi.resolve_dev_pfn(dev_ptr, "vkCmdDrawIndirectByteCountEXT")
    if pfn != 0_u64 && cbuf != 0_u64
      trusted(reason: "vkCmdDrawIndirectByteCountEXT") do
        Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, endian.read_le_u32(p, 0_u64), endian.read_le_u32(p, 4_u64), cbuf, endian.read_le_u64(p, 16_u64), endian.read_le_u32(p, 24_u64), endian.read_le_u32(p, 28_u64))
      end
    end
    return true
  elsif opc == 0x005E_u16 && p.size >= 20_u64
    buf = table.buffers.get(endian.read_le_u64(p, 0_u64))
    pfn = dffi.resolve_dev_pfn(dev_ptr, "vkCmdBeginConditionalRenderingEXT")
    if pfn != 0_u64 && buf != 0_u64
      mut info = Array[UInt8].filled(40_u64, 0_u8)
      abi.put_u32!(mut info, abi.VK_OFF_STYPE, dffi.STYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT)
      abi.put_u64!(mut info, 16, buf)
      abi.put_u64!(mut info, 24, endian.read_le_u64(p, 8_u64))
      abi.put_u32!(mut info, 32, endian.read_le_u32(p, 16_u64))
      trusted(reason: "vkCmdBeginConditionalRenderingEXT") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, info.as_ptr) end
    end
    return true
  elsif opc == 0x005F_u16
    pfn = dffi.resolve_dev_pfn(dev_ptr, "vkCmdEndConditionalRenderingEXT")
    if pfn != 0_u64 then trusted(reason: "vkCmdEndConditionalRenderingEXT") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr) end end
    return true
  end
  false
end

def call_eds3_u32!(dev_ptr: RawPtr, cb_ptr: RawPtr, fn_name: StrView, val: UInt32)
  pfn = dffi.resolve_dev_pfn(dev_ptr, fn_name)
  if pfn != 0_u64 then trusted(reason: "EDS3 dynamic state u32") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, val) end end
end

def replay_dxvk_eds3_slices!(dev_ptr: RawPtr, cb_ptr: RawPtr, opc: UInt16, p: Bytes) -> Bool
  if opc == 0x0052_u16 && p.size >= 16_u64
    samples = endian.read_le_u32(p, 0_u64)
    eff_s = if samples == 0_u32 then 1_u32 else samples end
    match take_slice_ext(p, 8_u64, 4_u64, 8_u64)
      when Some((mo, cnt, _))
        pfn = dffi.resolve_dev_pfn(dev_ptr, "vkCmdSetSampleMaskEXT")
        if pfn != 0_u64 && cnt > 0_u64
          mut mb = Array[UInt8].with_capacity(cnt * 4_u64)
          for k in 0_u64...(cnt * 4_u64)
            mb.push!(p[mo + k])
          end
          trusted(reason: "vkCmdSetSampleMaskEXT") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, eff_s, mb.as_ptr) end
        end
      when None then ()
    end
    return true
  elsif (opc == 0x0056_u16 || opc == 0x0058_u16) && p.size >= 16_u64
    first = endian.read_le_u32(p, 0_u64)
    match take_slice_ext(p, 8_u64, 4_u64, 32_u64)
      when Some((vo, cnt, _))
        fn_n = if opc == 0x0056_u16 then "vkCmdSetColorBlendEnableEXT" else "vkCmdSetColorWriteMaskEXT" end
        pfn = dffi.resolve_dev_pfn(dev_ptr, fn_n)
        if pfn != 0_u64 && cnt > 0_u64
          mut vb = Array[UInt8].filled(cnt * 4_u64, 0_u8)
          for i in 0_u64...cnt
            raw_v = endian.read_le_u32(p, vo + i * 4_u64)
            abi.put_u32!(mut vb, i.to_int * 4, if opc == 0x0056_u16 then (if raw_v != 0_u32 then 1_u32 else 0_u32 end) else raw_v end)
          end
          trusted(reason: "EDS3 color blend/write mask") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, first, cnt.to_u32, vb.as_ptr) end
        end
      when None then ()
    end
    return true
  elsif opc == 0x0057_u16 && p.size >= 16_u64
    first = endian.read_le_u32(p, 0_u64)
    match take_slice_ext(p, 8_u64, 24_u64, 32_u64)
      when Some((eo, cnt, _))
        pfn = dffi.resolve_dev_pfn(dev_ptr, "vkCmdSetColorBlendEquationEXT")
        if pfn != 0_u64 && cnt > 0_u64
          mut eb = Array[UInt8].with_capacity(cnt * 24_u64)
          for k in 0_u64...(cnt * 24_u64)
            eb.push!(p[eo + k])
          end
          trusted(reason: "vkCmdSetColorBlendEquationEXT") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, first, cnt.to_u32, eb.as_ptr) end
        end
      when None then ()
    end
    return true
  elsif opc == 0x0059_u16 && p.size >= 8_u64
    match take_slice_ext(p, 0_u64, 4_u64, 32_u64)
      when Some((vo, cnt, _))
        pfn = dffi.resolve_dev_pfn(dev_ptr, "vkCmdSetColorWriteEnableEXT")
        if pfn != 0_u64 && cnt > 0_u64
          mut vb = Array[UInt8].filled(cnt * 4_u64, 0_u8)
          for i in 0_u64...cnt
            abi.put_u32!(mut vb, i.to_int * 4, if endian.read_le_u32(p, vo + i * 4_u64) != 0_u32 then 1_u32 else 0_u32 end)
          end
          trusted(reason: "vkCmdSetColorWriteEnableEXT") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, cnt.to_u32, vb.as_ptr) end
        end
      when None then ()
    end
    return true
  end
  false
end

def replay_dxvk_eds3_state!(dev_ptr: RawPtr, cb_ptr: RawPtr, opc: UInt16, p: Bytes)
  return if replay_dxvk_eds3_slices!(dev_ptr, cb_ptr, opc, p)
  if opc == 0x0050_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetPolygonModeEXT", endian.read_le_u32(p, 0_u64))
  elsif opc == 0x0051_u16 && p.size >= 4_u64
    v = endian.read_le_u32(p, 0_u64)
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetRasterizationSamplesEXT", if v == 0_u32 then 1_u32 else v end)
  elsif opc == 0x0053_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetAlphaToCoverageEnableEXT", if endian.read_le_u32(p, 0_u64) != 0_u32 then 1_u32 else 0_u32 end)
  elsif opc == 0x0054_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetAlphaToOneEnableEXT", if endian.read_le_u32(p, 0_u64) != 0_u32 then 1_u32 else 0_u32 end)
  elsif opc == 0x0055_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetLogicOpEnableEXT", if endian.read_le_u32(p, 0_u64) != 0_u32 then 1_u32 else 0_u32 end)
  elsif opc == 0x005A_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetDepthClampEnableEXT", if endian.read_le_u32(p, 0_u64) != 0_u32 then 1_u32 else 0_u32 end)
  elsif opc == 0x005B_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetDepthClipEnableEXT", if endian.read_le_u32(p, 0_u64) != 0_u32 then 1_u32 else 0_u32 end)
  elsif opc == 0x005C_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetProvokingVertexModeEXT", endian.read_le_u32(p, 0_u64))
  elsif opc == 0x005D_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetLineRasterizationModeEXT", endian.read_le_u32(p, 0_u64))
  elsif opc == 0x0060_u16 || opc == 0x0061_u16 || opc == 0x0062_u16
    ()
  elsif opc == 0x0063_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetDepthClipNegativeOneToOneEXT", if endian.read_le_u32(p, 0_u64) != 0_u32 then 1_u32 else 0_u32 end)
  elsif opc == 0x0064_u16 && p.size >= 8_u64
    fac = endian.read_le_u32(p, 0_u64); pat = endian.read_le_u32(p, 4_u64) & 0xFFFF_u32
    eff_f = if fac == 0_u32 then 1_u32 elsif fac > 256_u32 then 256_u32 else fac end
    pfn_k = dffi.resolve_dev_pfn(dev_ptr, "vkCmdSetLineStippleKHR")
    pfn = if pfn_k != 0_u64 then pfn_k else dffi.resolve_dev_pfn(dev_ptr, "vkCmdSetLineStippleEXT") end
    if pfn != 0_u64 then trusted(reason: "vkCmdSetLineStipple") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, eff_f, pat.to_u16) end end
  elsif opc == 0x0065_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetLineStippleEnableEXT", if endian.read_le_u32(p, 0_u64) != 0_u32 then 1_u32 else 0_u32 end)
  elsif opc == 0x0066_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetTessellationDomainOriginEXT", endian.read_le_u32(p, 0_u64))
  elsif opc == 0x0067_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetRasterizationStreamEXT", endian.read_le_u32(p, 0_u64))
  elsif opc == 0x0068_u16 && p.size >= 4_u64
    call_eds3_u32!(dev_ptr, cb_ptr, "vkCmdSetConservativeRasterizationModeEXT", endian.read_le_u32(p, 0_u64))
  elsif opc == 0x0069_u16 && p.size >= 4_u64
    pfn = dffi.resolve_dev_pfn(dev_ptr, "vkCmdSetExtraPrimitiveOverestimationSizeEXT")
    if pfn != 0_u64 then trusted(reason: "vkCmdSetExtraPrimitiveOverestimationSizeEXT") do Ffi.call[Unit](abi.u64_to_raw(pfn), cb_ptr, u32_bits_to_f32(endian.read_le_u32(p, 0_u64))) end end
  else
    dt.log_error_line("[helios-host/dxvk-replay] WARN: unhandled HCMD opcode 0x#{opc} (payload=#{p.size} B)")
  end
end
