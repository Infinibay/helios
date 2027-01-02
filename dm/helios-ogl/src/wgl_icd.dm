# Helios OpenGL 4.6 WGL ICD — WGL Context Registry & Lifecycle Engine (`no_alloc`)
# Owns:    WGL context lifecycle (deferred delete, DrvShareLists, DrvCopyContext),
#          Pbuffers, DC pixel format bindings, and WDDM present orchestration.
# Safety:  100% pure no_alloc Demantoid; delegates pixel formats/procs to wgl_pfd.

module HeliosWglIcd
no_alloc

import ogl_abi as oabi
import gl_enums as gl
import gl_wire as gwire
import gl_objects as objs
import gl_state_core as core
import gl_compat_ffp as ffp
import wgl_pfd as pfd

pub const MAX_WGL_CONTEXTS: Int64 = 4
pub const MAX_WGL_PBUFFERS: Int64 = 16
pub const MAX_WGL_DC_SLOTS: Int64 = 32

pub struct WglContextSlot
  in_use: Bool
  handle_id: UInt32
  is_current: Bool
  delete_pending: Bool
  bound_hdc: UInt64
  read_hdc: UInt64
  layer_plane: Int32
  pixel_format: Int32
  core_state: core.GlContextState
  ffp_state: ffp.GlCompatFfpState
end

impl WglContextSlot
  pub def empty -> WglContextSlot
    WglContextSlot.new(
      in_use: false,
      handle_id: 0_u32,
      is_current: false,
      delete_pending: false,
      bound_hdc: 0_u64,
      read_hdc: 0_u64,
      layer_plane: 0_i32,
      pixel_format: 1_i32,
      core_state: core.GlContextState.init(0_u32, 0_u32, 4_u8, 6_u8, true),
      ffp_state: ffp.GlCompatFfpState.init
    )
  end
end

pub struct WglPbufferSlot
  in_use: Bool
  handle_id: UInt32
  pixel_format: Int32
  width: Int32
  height: Int32
  dc_checked_out: Bool
  global_surf_id: UInt64
end

impl WglPbufferSlot
  pub def empty -> WglPbufferSlot
    WglPbufferSlot.new(
      in_use: false, handle_id: 0_u32, pixel_format: 1_i32,
      width: 0_i32, height: 0_i32, dc_checked_out: false, global_surf_id: 0_u64
    )
  end
end

pub struct WglDcFormatEntry
  in_use: Bool
  hdc_key: UInt64
  pixel_format: Int32
end

impl WglDcFormatEntry
  pub def empty -> WglDcFormatEntry
    WglDcFormatEntry.new(in_use: false, hdc_key: 0_u64, pixel_format: 1_i32)
  end
end

pub struct WglIcdState
  callback_proc_count: Int32
  default_swap_interval: Int32
  share_group: objs.GlShareGroup
  contexts: FixedArray[WglContextSlot, 4]
  pbuffers: FixedArray[WglPbufferSlot, 16]
  dc_formats: FixedArray[WglDcFormatEntry, 32]
  notify_events: UInt64
end

impl WglIcdState
  pub def init -> WglIcdState
    WglIcdState.new(
      callback_proc_count: 0_i32,
      default_swap_interval: 1_i32,
      share_group: objs.GlShareGroup.init(1_u32),
      contexts: FixedArray.filled(WglContextSlot.empty),
      pbuffers: FixedArray.filled(WglPbufferSlot.empty),
      dc_formats: FixedArray.filled(WglDcFormatEntry.empty),
      notify_events: 0_u64
    )
  end

  pub def set_pixel_format!(hdc_key: UInt64, i_pixel_format: Int32) -> Bool
    return false if hdc_key == 0_u64 || !oabi.wgl_pfd_index_valid?(i_pixel_format, pfd.TOTAL_PIXEL_FORMATS)
    i: Int64 = 0
    free_slot: Int64 = -1
    while i < MAX_WGL_DC_SLOTS
      if @dc_formats[i].in_use && @dc_formats[i].hdc_key == hdc_key
        @dc_formats[i].pixel_format = i_pixel_format
        return true
      end
      if !@dc_formats[i].in_use && free_slot < 0
        free_slot = i
      end
      i += 1
    end
    return false if free_slot < 0
    @dc_formats[free_slot] = WglDcFormatEntry.new(in_use: true, hdc_key: hdc_key, pixel_format: i_pixel_format)
    true
  end

  pub def get_dc_pixel_format(hdc_key: UInt64) -> Int32
    i: Int64 = 0
    while i < MAX_WGL_DC_SLOTS
      if @dc_formats[i].in_use && @dc_formats[i].hdc_key == hdc_key
        return @dc_formats[i].pixel_format
      end
      i += 1
    end
    1_i32
  end

  pub def create_context!(
    hdc_key: UInt64,
    layer_plane: Int32,
    major: UInt8,
    minor: UInt8,
    compat: Bool,
    robust: Bool,
    no_error: Bool,
    share_ctx_id: UInt32
  ) -> UInt32
    return 0_u32 if major == 0_u8 || major > 4_u8 || (major == 4_u8 && minor > 6_u8)
    pf = get_dc_pixel_format(hdc_key)
    i: Int64 = 0
    while i < MAX_WGL_CONTEXTS
      if !@contexts[i].in_use
        id = (i + 1).to_u32
        share_id: UInt32 = if share_ctx_id >= 1_u32 && share_ctx_id <= MAX_WGL_CONTEXTS.to_u32
          si = (share_ctx_id - 1_u32).to_i64
          if @contexts[si].in_use then @contexts[si].core_state.share_group_id else id end
        else
          id
        end
        mut cs = core.GlContextState.init(id, share_id, major, minor, compat)
        cs.robust_access = robust
        cs.no_error_mode = no_error
        cs.swap_interval = @default_swap_interval
        @contexts[i] = WglContextSlot.new(
          in_use: true,
          handle_id: id,
          is_current: false,
          delete_pending: false,
          bound_hdc: hdc_key,
          read_hdc: hdc_key,
          layer_plane: layer_plane,
          pixel_format: pf,
          core_state: cs,
          ffp_state: ffp.GlCompatFfpState.init
        )
        return id
      end
      i += 1
    end
    0_u32
  end

  pub def delete_context!(ctx_id: UInt32) -> Bool
    return false if ctx_id == 0_u32 || ctx_id > MAX_WGL_CONTEXTS.to_u32
    idx = (ctx_id - 1_u32).to_i64
    return false if !@contexts[idx].in_use
    if @contexts[idx].is_current
      @contexts[idx].delete_pending = true
      true
    else
      @contexts[idx] = WglContextSlot.empty
      true
    end
  end

  pub def make_current!(ctx_id: UInt32, draw_hdc: UInt64, read_hdc: UInt64) -> Bool
    return false if ctx_id == 0_u32 || ctx_id > MAX_WGL_CONTEXTS.to_u32
    idx = (ctx_id - 1_u32).to_i64
    return false if !@contexts[idx].in_use || @contexts[idx].delete_pending
    @contexts[idx].is_current = true
    @contexts[idx].bound_hdc = draw_hdc
    @contexts[idx].read_hdc = read_hdc
    true
  end

  pub def release_context!(ctx_id: UInt32) -> Bool
    return false if ctx_id == 0_u32 || ctx_id > MAX_WGL_CONTEXTS.to_u32
    idx = (ctx_id - 1_u32).to_i64
    return false if !@contexts[idx].in_use
    @contexts[idx].is_current = false
    if @contexts[idx].delete_pending
      @contexts[idx] = WglContextSlot.empty
    end
    true
  end

  pub def share_lists!(ctx1: UInt32, ctx2: UInt32) -> Bool
    return false if ctx1 == 0_u32 || ctx1 > MAX_WGL_CONTEXTS.to_u32
    return false if ctx2 == 0_u32 || ctx2 > MAX_WGL_CONTEXTS.to_u32
    i1 = (ctx1 - 1_u32).to_i64
    i2 = (ctx2 - 1_u32).to_i64
    return false if !@contexts[i1].in_use || !@contexts[i2].in_use
    @contexts[i2].core_state.share_group_id = @contexts[i1].core_state.share_group_id
    true
  end

  pub def copy_context!(src_id: UInt32, dst_id: UInt32, mask: UInt32) -> Bool
    return false if src_id == 0_u32 || src_id > MAX_WGL_CONTEXTS.to_u32
    return false if dst_id == 0_u32 || dst_id > MAX_WGL_CONTEXTS.to_u32
    si = (src_id - 1_u32).to_i64
    di = (dst_id - 1_u32).to_i64
    return false if !@contexts[si].in_use || !@contexts[di].in_use
    if (mask & 0x00000800_u32) != 0_u32
      @contexts[di].core_state.vp_x = @contexts[si].core_state.vp_x
      @contexts[di].core_state.vp_y = @contexts[si].core_state.vp_y
      @contexts[di].core_state.vp_w = @contexts[si].core_state.vp_w
      @contexts[di].core_state.vp_h = @contexts[si].core_state.vp_h
    end
    if (mask & 0x00002000_u32) != 0_u32
      @contexts[di].core_state.enable_bits = @contexts[si].core_state.enable_bits
    end
    true
  end

  pub def create_pbuffer!(pf: Int32, width: Int32, height: Int32) -> UInt32
    return 0_u32 if !oabi.wgl_pfd_index_valid?(pf, pfd.TOTAL_PIXEL_FORMATS) || width <= 0_i32 || height <= 0_i32
    i: Int64 = 0
    while i < MAX_WGL_PBUFFERS
      if !@pbuffers[i].in_use
        id = (i + 1).to_u32
        @pbuffers[i] = WglPbufferSlot.new(
          in_use: true, handle_id: id, pixel_format: pf, width: width, height: height,
          dc_checked_out: false, global_surf_id: 0x3_0000_u64 + id.to_u64
        )
        return id
      end
      i += 1
    end
    0_u32
  end

  pub def destroy_pbuffer!(pb_id: UInt32) -> Bool
    return false if pb_id == 0_u32 || pb_id > MAX_WGL_PBUFFERS.to_u32
    idx = (pb_id - 1_u32).to_i64
    return false if !@pbuffers[idx].in_use
    @pbuffers[idx] = WglPbufferSlot.empty
    true
  end

  pub def query_pbuffer(pb_id: UInt32, attrib: Int32) -> Int32
    return 0_i32 if pb_id == 0_u32 || pb_id > MAX_WGL_PBUFFERS.to_u32
    idx = (pb_id - 1_u32).to_i64
    return 0_i32 if !@pbuffers[idx].in_use
    if attrib == gl.WGL_PBUFFER_WIDTH_ARB
      @pbuffers[idx].width
    elsif attrib == gl.WGL_PBUFFER_HEIGHT_ARB
      @pbuffers[idx].height
    else
      0_i32
    end
  end

  pub def swap_buffers_for_hdc!(hdc_key: UInt64, sync_slot: UInt32) -> oabi.DrvPresentBuffersInfo
    i: Int64 = 0
    while i < MAX_WGL_CONTEXTS
      if @contexts[i].in_use && @contexts[i].bound_hdc == hdc_key
        return @contexts[i].core_state.prepare_wddm_present!(sync_slot)
      end
      i += 1
    end
    gwire.build_wddm_present_info(0_u32, sync_slot, 1280_i32, 720_i32, @default_swap_interval, true, 0_u64, 0_u64, 0_u64, sync_slot, 0_u32)
  end
end
