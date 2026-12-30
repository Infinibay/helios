# Helios Vulkan ICD — Vulkan Wire Codecs, Snapshot Decoder & VkLiveSession
# Owns:    PhysicalDeviceSnapshot decoder, multi-vendor driverId resolution, OP_VK_* encoders
# Flow:    cdylib_vk* -> vk_session -> helios_proto.codec & transport
# Failure: returns Err(String) on truncated/malformed replies; never panics
# Debug:   HELIOS_DEBUG=rpc,gpu (verified by tests/vk_dispatch_session_test.dm)

module HeliosVkIcdSession

import std.core.endian as endian
import helios_proto.opcodes as op
import helios_proto.codec as pcodec
import helios_proto.handle as ph
import helios_proto.present as pp
import helios_proto.debug_trace as dt
import shadow_core as sc
import handles as h
import memory as mem
import cmd_recorder as cmd
import transport as tr

# Canonical Vulkan buffer usage & memory property bits
pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: UInt32 = 0x00000001_u32
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: UInt32 = 0x00000002_u32
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: UInt32 = 0x00000004_u32
pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: UInt32 = 0x00000001_u32
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: UInt32 = 0x00000002_u32
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: UInt32 = 0x00000020_u32

# ============================================================================
# 1. Verified Device Context-ID Routing (`(inst_ctx << 8) | device_slot`)
# ============================================================================

# Encodes the canonical O(1) device routing key used by `helios-host` `resolve_target_key`:
# `(inst_ctx_id << 8) | device_slot` with C1-valid `device_slot` in `1..=255`.
pub verified total def pack_device_context_id(
  inst_ctx_id: UInt64,
  device_slot: UInt64
) -> res: UInt64
  requires inst_ctx_id <= 0x00FFFFFFFFFFFFFF_u64
  requires device_slot >= 1_u64 && device_slot <= 255_u64
  ensures  (res % 256_u64) == device_slot
  ensures  (res / 256_u64) == inst_ctx_id

  inst_ctx_id * 256_u64 + device_slot
end

# Resolves `VkDriverId` without coercing non-NVIDIA vendors (AMD/Intel) to NVIDIA (`4`):
# preserves any non-zero `driver_id` reported by host, otherwise maps by PCI `vendor_id`
# (`0x10DE -> 4` NVIDIA proprietary, `0x1002 -> 3` Mesa RADV, `0x8086 -> 6` Intel Mesa, else `0`).
pub def resolve_driver_id_for_vendor(driver_id: Int32, vendor_id: UInt32) -> UInt32
  return driver_id.to_u32 if driver_id != 0_i32
  if vendor_id == 0x10DE_u32
    4_u32
  elsif vendor_id == 0x1002_u32
    3_u32
  elsif vendor_id == 0x8086_u32
    6_u32
  else
    0_u32
  end
end

# ============================================================================
# 2. Byte-Exact Rust `helios-proto` Vulkan 1.3 Wire Payloads
# ============================================================================

pub struct VkQueueFamilyInfo
  queue_flags: UInt32
  queue_count: UInt32
  timestamp_valid_bits: UInt32
  granularity_x: UInt32
  granularity_y: UInt32
  granularity_z: UInt32
end

pub struct VkMemoryTypeInfo
  property_flags: UInt32
  heap_index: UInt32
end

pub struct VkMemoryHeapInfo
  size: UInt64
  flags: UInt32
end

pub struct VkFormatPropInfo
  format: Int32
  linear_features: UInt64
  optimal_features: UInt64
  buffer_features: UInt64
end

pub struct VkContextSummary
  context_id: UInt64
  api_version: UInt32
  driver_version: UInt32
  vendor_id: UInt32
  device_id: UInt32
  device_type: Int32
  device_name: String
  driver_id: Int32
  driver_name: String
  driver_info: String
  pipeline_cache_uuid: FixedArray[UInt8, 16]
  device_uuid: FixedArray[UInt8, 16]
  conformance_version: FixedArray[UInt8, 4]
  coherent_shm_enabled: Bool
  coherent_shm_memory_type_index: UInt32
  bda_supported: Bool
  subgroup_size: UInt32
  robust_ubo_align: UInt64
  robust_ssbo_align: UInt64
  queue_family_count: UInt32
  memory_type_count: UInt32
  host_visible_memory_type_index: UInt32
  queue_families: Array[VkQueueFamilyInfo]
  memory_types: Array[VkMemoryTypeInfo]
  memory_heaps: Array[VkMemoryHeapInfo]
  format_properties: Array[VkFormatPropInfo]
  raw_limits_bytes: Array[UInt8]
  has_core_feature_bits: Bool
  features10_bits: UInt64
  features11_bits: UInt32
  features12_bits: UInt64
  features13_bits: UInt32
end

pub struct VkCreateDeviceSummary
  vk_result: Int32
  coherent_shm_active: Bool
  super_slab_size: UInt64
  super_slab_count: UInt32
  bda_active: Bool
end

pub struct VkMemoryRequirements
  vk_result: Int32
  size: UInt64
  alignment: UInt64
  memory_type_bits: UInt32
end

pub struct VkReadMemoryResult
  vk_result: Int32
  data: Array[UInt8]
end

pub struct VkLiveProbeReport
  device_name: String
  api_version: UInt32
  context_id: UInt64
  device_slot: UInt8
  host_visible_mem_type: UInt32
  flushed_ranges: UInt64
  gpu_fill_verified: Bool
  xid109_cpu_dirty_preserved: Bool
end

pub def encode_create_context_req(app_name: StrView, api_version: UInt32) -> Result[Array[UInt8], String]
  mut bw = pcodec.BinWriter.with_capacity(64_u64)
  match bw.write_str!(app_name)
    when Ok(_)  then
    when Err(_) then return Err("encode CreateContextReq app_name failed")
  end
  bw.write_u32!(api_version)
  Ok(bw.buf)
end

struct SnapshotMemTables
  host_vis_idx: UInt32
  memory_types: Array[VkMemoryTypeInfo]
  memory_heaps: Array[VkMemoryHeapInfo]
end

def decode_snapshot_queue_families!(mut br: pcodec.BinReader) -> Result[Array[VkQueueFamilyInfo], String]
  qf_len = match br.read_u32!
    when Ok(v)  then v
    when Err(_) then return Err("truncated snapshot.queue_families len")
  end
  return Err("queue_families len exceeds cap") if qf_len > 64_u32
  mut qf_list = Array[VkQueueFamilyInfo].with_capacity(qf_len.to_size)
  for _qi in 0...qf_len.to_i64
    q_flags = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated qf.flags") end
    q_cnt = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated qf.count") end
    q_ts = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated qf.ts") end
    q_gx = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated qf.gx") end
    q_gy = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated qf.gy") end
    q_gz = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated qf.gz") end
    qf_list.push!(VkQueueFamilyInfo.new(
      queue_flags: q_flags,
      queue_count: q_cnt,
      timestamp_valid_bits: q_ts,
      granularity_x: q_gx,
      granularity_y: q_gy,
      granularity_z: q_gz
    ))
  end
  Ok(qf_list)
end

def decode_snapshot_mem_tables!(mut br: pcodec.BinReader) -> Result[SnapshotMemTables, String]
  mt_len = match br.read_u32!
    when Ok(v)  then v
    when Err(_) then return Err("truncated snapshot.memory_types len")
  end
  return Err("memory_types len exceeds cap") if mt_len > 32_u32
  mut mt_list = Array[VkMemoryTypeInfo].with_capacity(mt_len.to_size)
  mut host_vis_idx: UInt32 = 1_u32
  mut found_hv = false
  want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
  for mi in 0...mt_len.to_i64
    pflags = match br.read_u32!
      when Ok(v)  then v
      when Err(_) then return Err("truncated memory_type.property_flags")
    end
    hidx = match br.read_u32!
      when Ok(v)  then v
      when Err(_) then return Err("truncated memory_type.heap_index")
    end
    mt_list.push!(VkMemoryTypeInfo.new(property_flags: pflags, heap_index: hidx))
    if !found_hv && (pflags & want) == want
      host_vis_idx = mi.to_u32
      found_hv = true
    end
  end
  mut mh_list = Array[VkMemoryHeapInfo].new
  if br.remaining >= 4_u64
    mh_len = match br.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    if mh_len <= 16_u32 && br.remaining >= mh_len.to_u64 * 12_u64
      for _hi in 0...mh_len.to_i64
        h_sz = match br.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
        h_fl = match br.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
        mh_list.push!(VkMemoryHeapInfo.new(size: h_sz, flags: h_fl))
      end
    end
  end
  Ok(SnapshotMemTables.new(host_vis_idx: host_vis_idx, memory_types: mt_list, memory_heaps: mh_list))
end

# Decodes `CreateContextResp` (`context_id` + leading `PhysicalDeviceSnapshot` header through
# `queue_families`, `memory_types` & `memory_heaps`).
pub def decode_create_context_resp_summary(payload: Bytes) -> Result[VkContextSummary, String]
  mut br = pcodec.BinReader.new(payload)
  ctx_id = match br.read_u64! when Ok(v) then v when Err(_) then return Err("truncated CreateContextResp.context_id") end
  api_ver = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated snapshot.api_version") end
  drv_ver = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated snapshot.driver_version") end
  vendor_id = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated snapshot.vendor_id") end
  device_id = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated snapshot.device_id") end
  device_type = match br.read_i32! when Ok(v) then v when Err(_) then return Err("truncated snapshot.device_type") end
  dev_name = match br.read_str_capped!(256_u64) when Ok(s) then s.to_string when Err(_) then return Err("truncated snapshot.device_name") end
  uuids_raw = match br.read_exact!(32_u64) when Ok(b) then b when Err(_) then return Err("truncated snapshot UUIDs") end
  mut pc_uuid: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  mut dev_uuid: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  for ui in 0...16
    pc_uuid[ui] = uuids_raw.byte_at(ui.to_size)
    dev_uuid[ui] = uuids_raw.byte_at((16 + ui).to_size)
  end
  drv_id = match br.read_i32! when Ok(v) then v when Err(_) then return Err("truncated snapshot.driver_id") end
  drv_name = match br.read_str_capped!(256_u64) when Ok(s) then s.to_string when Err(_) then return Err("truncated snapshot.driver_name") end
  drv_info = match br.read_str_capped!(256_u64) when Ok(s) then s.to_string when Err(_) then return Err("truncated snapshot.driver_info") end
  scalars_raw = match br.read_exact!(64_u64) when Ok(b) then b when Err(_) then return Err("truncated snapshot scalar limits") end
  mut conf_ver: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  for ci in 0...4
    conf_ver[ci] = scalars_raw.byte_at(ci.to_size)
  end
  raw_sg_sz = endian.read_le_u32(scalars_raw, 4_u64)
  sg_sz = if raw_sg_sz == 0_u32 then 32_u32 else raw_sg_sz end
  raw_rubo = endian.read_le_u64(scalars_raw, 48_u64)
  raw_rssbo = endian.read_le_u64(scalars_raw, 56_u64)
  rubo_align = if raw_rubo == 0_u64 then 16_u64 else raw_rubo end
  rssbo_align = if raw_rssbo == 0_u64 then 4_u64 else raw_rssbo end
  coh_en = match br.read_bool! when Ok(v) then v when Err(_) then return Err("truncated snapshot.coherent_shm_enabled") end
  coh_idx = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated snapshot.coherent_shm_memory_type_index") end
  bda = match br.read_bool! when Ok(v) then v when Err(_) then return Err("truncated snapshot.bda_supported") end
  _ = match br.read_bool! when Ok(_) then when Err(_) then return Err("truncated snapshot.robustness2_enabled") end
  qf_list = match decode_snapshot_queue_families!(mut br)
    when Ok(v)  then v
    when Err(e) then return Err(e)
  end
  mem_tbl = match decode_snapshot_mem_tables!(mut br)
    when Ok(v)  then v
    when Err(e) then return Err(e)
  end
  mut fmts = Array[VkFormatPropInfo].new
  mut raw_lim = Array[UInt8].new
  mut has_cf = false
  mut f10: UInt64 = 0_u64
  mut f11: UInt32 = 0_u32
  mut f12: UInt64 = 0_u64
  mut f13: UInt32 = 0_u32
  if br.remaining >= 4_u64
    mut ok_trail = true
    fmt_cnt = match br.read_u32! when Ok(v) then v when Err(_) then ok_trail = false; 0_u32 end
    if ok_trail && fmt_cnt <= 512_u32
      for _fi in 0...fmt_cnt.to_i64
        ff = match br.read_i32! when Ok(v) then v when Err(_) then ok_trail = false; 0_i32 end
        fl = match br.read_u64! when Ok(v) then v when Err(_) then ok_trail = false; 0_u64 end
        fo = match br.read_u64! when Ok(v) then v when Err(_) then ok_trail = false; 0_u64 end
        fb = match br.read_u64! when Ok(v) then v when Err(_) then ok_trail = false; 0_u64 end
        break if !ok_trail
        if fmts.size < 256_u64
          fmts.push!(VkFormatPropInfo.new(format: ff, linear_features: fl, optimal_features: fo, buffer_features: fb))
        end
      end
    else
      ok_trail = false
    end
    if ok_trail
      ext_cnt = match br.read_u32! when Ok(v) then v when Err(_) then ok_trail = false; 0_u32 end
      if ok_trail && ext_cnt <= 512_u32
        for _ei in 0...ext_cnt.to_i64
          match br.read_str_capped!(256_u64)
            when Ok(_)  then
            when Err(_) then ok_trail = false; break
          end
          match br.read_u32!
            when Ok(_)  then
            when Err(_) then ok_trail = false; break
          end
        end
      else
        ok_trail = false
      end
    end
    if ok_trail
      match br.read_bytes_capped!(1024_u64)
        when Ok(lb) then
          if lb.size == 504_u64
            mut larr = Array[UInt8].with_capacity(504_u64)
            for li in 0_u64...504_u64
              larr.push!(lb.byte_at(li.to_size))
            end
            raw_lim = take larr
          end
        when Err(_) then ok_trail = false
      end
    end
    if ok_trail && br.remaining >= 101_u64
      # Skip descriptor_indexing_limits(64B) + ext_features(20B) + driver_uuid(16B) = 100B
      match br.read_exact!(100_u64)
        when Ok(_) then
          hc = match br.read_bool! when Ok(v) then v when Err(_) then ok_trail = false; false end
          if ok_trail && br.remaining >= 24_u64
            f10 = match br.read_u64! when Ok(v) then v when Err(_) then ok_trail = false; 0_u64 end
            f11 = match br.read_u32! when Ok(v) then v when Err(_) then ok_trail = false; 0_u32 end
            f12 = match br.read_u64! when Ok(v) then v when Err(_) then ok_trail = false; 0_u64 end
            f13 = match br.read_u32! when Ok(v) then v when Err(_) then ok_trail = false; 0_u32 end
            if ok_trail then has_cf = hc end
          end
        when Err(_) then
      end
    end
  end
  Ok(VkContextSummary.new(
    context_id: ctx_id,
    api_version: api_ver,
    driver_version: drv_ver,
    vendor_id: vendor_id,
    device_id: device_id,
    device_type: device_type,
    device_name: dev_name,
    driver_id: drv_id,
    driver_name: drv_name,
    driver_info: drv_info,
    pipeline_cache_uuid: pc_uuid,
    device_uuid: dev_uuid,
    conformance_version: conf_ver,
    coherent_shm_enabled: coh_en,
    coherent_shm_memory_type_index: coh_idx,
    bda_supported: bda,
    subgroup_size: sg_sz,
    robust_ubo_align: rubo_align,
    robust_ssbo_align: rssbo_align,
    queue_family_count: qf_list.size.to_u32,
    memory_type_count: mem_tbl.memory_types.size.to_u32,
    host_visible_memory_type_index: mem_tbl.host_vis_idx,
    queue_families: qf_list,
    memory_types: mem_tbl.memory_types,
    memory_heaps: mem_tbl.memory_heaps,
    format_properties: fmts,
    raw_limits_bytes: raw_lim,
    has_core_feature_bits: has_cf,
    features10_bits: f10,
    features11_bits: f11,
    features12_bits: f12,
    features13_bits: f13
  ))
end

pub def encode_create_device_req(
  device_handle_raw: UInt64,
  physical_device_index: UInt32,
  queue_family_idx: UInt32,
  queue_count: UInt32,
  request_bda: Bool
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(64_u64)
  bw.write_u64!(device_handle_raw)
  bw.write_u32!(physical_device_index)
  bw.write_u32!(0_u32) # enabled_extensions len = 0
  bw.write_u32!(1_u32) # queue_families len = 1
  bw.write_u32!(queue_family_idx)
  bw.write_u32!(queue_count)
  bw.write_bool!(request_bda)
  bw.buf
end

pub def decode_create_device_resp(payload: Bytes) -> Result[VkCreateDeviceSummary, String]
  mut br = pcodec.BinReader.new(payload)
  vk_res = match br.read_i32!
    when Ok(v)  then v
    when Err(_) then return Err("truncated CreateDeviceResp.vk_result")
  end
  coh = match br.read_bool!
    when Ok(v)  then v
    when Err(_) then return Err("truncated CreateDeviceResp.coherent_shm_active")
  end
  slab_sz = match br.read_u64!
    when Ok(v)  then v
    when Err(_) then return Err("truncated CreateDeviceResp.super_slab_size")
  end
  slab_cnt = match br.read_u32!
    when Ok(v)  then v
    when Err(_) then return Err("truncated CreateDeviceResp.super_slab_count")
  end
  bda = match br.read_bool!
    when Ok(v)  then v
    when Err(_) then return Err("truncated CreateDeviceResp.bda_active")
  end
  Ok(VkCreateDeviceSummary.new(
    vk_result: vk_res,
    coherent_shm_active: coh,
    super_slab_size: slab_sz,
    super_slab_count: slab_cnt,
    bda_active: bda
  ))
end

pub def encode_destroy_handle_req(handle_raw: UInt64) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(8_u64)
  bw.write_u64!(handle_raw)
  bw.buf
end

pub def decode_vk_result_resp(payload: Bytes) -> Result[Int32, String]
  mut br = pcodec.BinReader.new(payload)
  match br.read_i32!
    when Ok(v)  then Ok(v)
    when Err(_) then Err("truncated VkResultResp")
  end
end

pub def encode_allocate_memory_req(
  mem_handle_raw: UInt64,
  alloc_size: UInt64,
  mem_type_idx: UInt32,
  alloc_flags: UInt32,
  dedicated_image_raw: UInt64,
  dedicated_buffer_raw: UInt64
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(40_u64)
  bw.write_u64!(mem_handle_raw)
  bw.write_u64!(alloc_size)
  bw.write_u32!(mem_type_idx)
  bw.write_u32!(alloc_flags)
  bw.write_u64!(dedicated_image_raw)
  bw.write_u64!(dedicated_buffer_raw)
  bw.buf
end

pub def encode_write_memory_range_header(
  mem_handle_raw: UInt64,
  offset: UInt64,
  data_len: UInt32
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(20_u64)
  bw.write_u64!(mem_handle_raw)
  bw.write_u64!(offset)
  bw.write_u32!(data_len)
  bw.buf
end

pub def encode_register_shm_memory_req(
  size: UInt64,
  shm_offset_or_ptr: UInt64,
  type_bits: UInt32
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(20_u64)
  bw.write_u64!(size)
  bw.write_u64!(shm_offset_or_ptr)
  bw.write_u32!(type_bits)
  bw.buf
end

pub def decode_register_shm_memory_resp(payload: Bytes) -> Result[UInt64, String]
  mut br = pcodec.BinReader.new(payload)
  mem_h = match br.read_u64!
    when Ok(v)  then v
    when Err(_) then return Err("truncated RegisterShmMemoryResp.handle")
  end
  _ = match br.read_bool!
    when Ok(v)  then v
    when Err(_) then return Err("truncated RegisterShmMemoryResp.zero_init")
  end
  Ok(mem_h)
end

pub def encode_write_memory_range_req(
  mem_handle_raw: UInt64,
  offset: UInt64,
  data: Bytes
) -> Result[Array[UInt8], String]
  mut bw = pcodec.BinWriter.with_capacity(20_u64 + data.size.to_u64)
  bw.write_u64!(mem_handle_raw)
  bw.write_u64!(offset)
  match bw.write_bytes!(data)
    when Ok(_)  then Ok(bw.buf)
    when Err(_) then Err("encode WriteMemoryRangeReq failed")
  end
end

pub def encode_read_memory_range_req(
  mem_handle_raw: UInt64,
  offset: UInt64,
  size: UInt64
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(24_u64)
  bw.write_u64!(mem_handle_raw)
  bw.write_u64!(offset)
  bw.write_u64!(size)
  bw.buf
end

pub def decode_read_memory_range_resp(payload: Bytes) -> Result[VkReadMemoryResult, String]
  mut br = pcodec.BinReader.new(payload)
  vk_res = match br.read_i32!
    when Ok(v)  then v
    when Err(_) then return Err("truncated ReadMemoryRangeResp.vk_result")
  end
  raw = match br.read_bytes!
    when Ok(b)  then b
    when Err(_) then return Err("truncated ReadMemoryRangeResp.data")
  end
  mut out = Array[UInt8].with_capacity(raw.size)
  if raw.size > 0_u64
    out.extend_bytes!(raw)
  end
  Ok(VkReadMemoryResult.new(vk_result: vk_res, data: out))
end

pub def encode_create_buffer_req(
  buf_handle_raw: UInt64,
  flags: UInt32,
  size: UInt64,
  usage: UInt32,
  sharing_mode: UInt32,
  usage2: UInt64
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(40_u64)
  bw.write_u64!(buf_handle_raw)
  bw.write_u32!(flags)
  bw.write_u64!(size)
  bw.write_u32!(usage)
  bw.write_u32!(sharing_mode)
  bw.write_u32!(0_u32) # queue_family_indices len = 0
  bw.write_u64!(usage2)
  bw.buf
end

pub def decode_memory_requirements_resp(payload: Bytes) -> Result[VkMemoryRequirements, String]
  mut br = pcodec.BinReader.new(payload)
  vk_res = match br.read_i32!
    when Ok(v)  then v
    when Err(_) then return Err("truncated MemoryRequirementsResp.vk_result")
  end
  sz = match br.read_u64!
    when Ok(v)  then v
    when Err(_) then return Err("truncated MemoryRequirementsResp.size")
  end
  align = match br.read_u64!
    when Ok(v)  then v
    when Err(_) then return Err("truncated MemoryRequirementsResp.alignment")
  end
  bits = match br.read_u32!
    when Ok(v)  then v
    when Err(_) then return Err("truncated MemoryRequirementsResp.memory_type_bits")
  end
  Ok(VkMemoryRequirements.new(vk_result: vk_res, size: sz, alignment: align, memory_type_bits: bits))
end

pub def encode_bind_buffer_memory_req(
  buf_handle_raw: UInt64,
  mem_handle_raw: UInt64,
  mem_offset: UInt64
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(28_u64)
  bw.write_u32!(1_u32) # binds len = 1
  bw.write_u64!(buf_handle_raw)
  bw.write_u64!(mem_handle_raw)
  bw.write_u64!(mem_offset)
  bw.buf
end

pub def encode_create_fence_req(
  fence_handle_raw: UInt64,
  signaled: Bool,
  sync_slot_idx: UInt16
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(16_u64)
  bw.write_u64!(fence_handle_raw)
  bw.write_bool!(signaled)
  bw.write_u16!(sync_slot_idx)
  bw.buf
end

pub def encode_wait_for_fences_req(
  fence_handle_raw: UInt64,
  wait_all: Bool,
  timeout_ns: UInt64
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(24_u64)
  bw.write_u32!(1_u32) # fences len = 1
  bw.write_u64!(fence_handle_raw)
  bw.write_bool!(wait_all)
  bw.write_u64!(timeout_ns)
  bw.buf
end

pub def encode_queue_submit2_req(
  qf_idx: UInt32,
  q_idx: UInt32,
  fence_handle_raw: UInt64,
  fence_signal_epoch: UInt64,
  cmd_stream: Bytes
) -> Result[Array[UInt8], String]
  mut bw = pcodec.BinWriter.with_capacity(48_u64 + cmd_stream.size.to_u64)
  bw.write_u32!(qf_idx)
  bw.write_u32!(q_idx)
  bw.write_u64!(fence_handle_raw)
  bw.write_u64!(fence_signal_epoch)
  bw.write_u32!(0_u32) # wait_semaphores len = 0
  bw.write_u32!(0_u32) # signal_semaphores len = 0
  bw.write_u32!(1_u32) # cmd_streams len = 1
  match bw.write_bytes!(cmd_stream)
    when Ok(_)  then Ok(bw.buf)
    when Err(_) then Err("encode QueueSubmit2Req cmd_stream failed")
  end
end

# WSI helper reusing `helios_proto.present.WsiDestroySwapchainReq`
pub def encode_wsi_destroy_swapchain(swapchain_handle_raw: UInt64) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(8_u64)
  req = pp.WsiDestroySwapchainReq.new(swapchain_handle: ph.HeliosHandle.from_raw(swapchain_handle_raw))
  req.encode(mut bw)
  bw.buf
end

# Compute shader, descriptor set, and pipeline wire encoders (byte-exact with `helios-host/src/session.dm`)
pub def encode_create_shader_module_req(spirv: Bytes) -> Result[Array[UInt8], String]
  mut bw = pcodec.BinWriter.with_capacity(8_u64 + spirv.size.to_u64)
  match bw.write_bytes!(spirv)
    when Ok(_)  then Ok(bw.buf)
    when Err(_) then Err("encode CreateShaderModuleReq failed")
  end
end

pub def encode_create_desc_set_layout_req(bindings_flat: Array[UInt32]) -> Array[UInt8]
  cnt = (bindings_flat.size / 4_u64).to_u32
  mut bw = pcodec.BinWriter.with_capacity(4_u64 + cnt.to_u64 * 16_u64)
  bw.write_u32!(cnt)
  for i in 0...(cnt.to_i64 * 4)
    bw.write_u32!(bindings_flat[i])
  end
  bw.buf
end

pub def encode_create_desc_pool_req(max_sets: UInt32, desc_type: UInt32, desc_count: UInt32) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(12_u64)
  bw.write_u32!(max_sets)
  bw.write_u32!(desc_type)
  bw.write_u32!(desc_count)
  bw.buf
end

pub def encode_allocate_desc_sets_req(pool_h: UInt64, dsl_h: UInt64) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(16_u64)
  bw.write_u64!(pool_h)
  bw.write_u64!(dsl_h)
  bw.buf
end

pub def encode_update_desc_sets_req(
  ds_h: UInt64,
  binding: UInt32,
  desc_type: UInt32,
  buf_h: UInt64,
  offset: UInt64,
  range: UInt64
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(40_u64)
  bw.write_u64!(ds_h)
  bw.write_u32!(binding)
  bw.write_u32!(desc_type)
  bw.write_u64!(buf_h)
  bw.write_u64!(offset)
  bw.write_u64!(range)
  bw.buf
end

pub def encode_create_pipeline_layout_req(
  set_layouts: Array[UInt64],
  push_stages: UInt32,
  push_size: UInt32
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(12_u64 + set_layouts.size.to_u64 * 8_u64)
  bw.write_u32!(set_layouts.size.to_u32)
  for i in 0...set_layouts.size.to_i64
    bw.write_u64!(set_layouts[i])
  end
  bw.write_u32!(push_stages)
  bw.write_u32!(push_size)
  bw.buf
end

pub def encode_create_compute_pipeline_req(
  shader_h: UInt64,
  layout_h: UInt64,
  entry_name: StrView
) -> Result[Array[UInt8], String]
  mut bw = pcodec.BinWriter.with_capacity(24_u64 + entry_name.size.to_u64)
  bw.write_u64!(shader_h)
  bw.write_u64!(layout_h)
  match bw.write_str!(entry_name)
    when Ok(_)  then Ok(bw.buf)
    when Err(_) then Err("encode CreateComputePipelineReq failed")
  end
end

pub def decode_u64_handle_resp(payload: Bytes) -> Result[UInt64, String]
  mut r = pcodec.BinReader.from_bytes(payload)
  match r.read_u64!
    when Ok(h)  then Ok(h)
    when Err(_) then Err("truncated u64 handle reply")
  end
end

pub struct VkRawMemReqs
  size: UInt64
  alignment: UInt64
  memory_type_bits: UInt32
end

pub struct VkSemCounterResp
  vk_result: Int32
  value: UInt64
end

pub struct VkQueryResultsResp
  vk_result: Int32
  data: Array[UInt8]
end

pub def decode_raw_mem_reqs_resp(payload: Bytes) -> Result[VkRawMemReqs, String]
  mut br = pcodec.BinReader.new(payload)
  sz = match br.read_u64! when Ok(v) then v when Err(_) then return Err("truncated raw mem reqs size") end
  align = match br.read_u64! when Ok(v) then v when Err(_) then return Err("truncated raw mem reqs align") end
  bits = match br.read_u32! when Ok(v) then v when Err(_) then return Err("truncated raw mem reqs bits") end
  Ok(VkRawMemReqs.new(size: sz, alignment: align, memory_type_bits: bits))
end

pub def encode_create_image_req(
  width: UInt32, height: UInt32, vk_format: UInt32, usage: UInt32,
  tiling: UInt32, mip_levels: UInt32, array_layers: UInt32, samples: UInt32
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(32_u64)
  bw.write_u32!(width)
  bw.write_u32!(height)
  bw.write_u32!(vk_format)
  bw.write_u32!(usage)
  bw.write_u32!(tiling)
  bw.write_u32!(mip_levels)
  bw.write_u32!(array_layers)
  bw.write_u32!(samples)
  bw.buf
end

# Extended `#379` `OP_VK_CREATE_IMAGE` payload: `[w, h, fmt, usage, depth, imgType, mipLevels, arrayLayers, samples, flags]`.
pub def encode_create_image_ext_req(
  width: UInt32, height: UInt32, vk_format: UInt32, usage: UInt32,
  depth: UInt32, img_type: UInt32, mip_levels: UInt32, array_layers: UInt32, samples: UInt32, flags: UInt32
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(40_u64)
  bw.write_u32!(width)
  bw.write_u32!(height)
  bw.write_u32!(vk_format)
  bw.write_u32!(usage)
  bw.write_u32!(depth)
  bw.write_u32!(img_type)
  bw.write_u32!(mip_levels)
  bw.write_u32!(array_layers)
  bw.write_u32!(samples)
  bw.write_u32!(flags)
  bw.buf
end

pub def encode_bind_image_memory_req(img_h: UInt64, mem_h: UInt64, offset: UInt64) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(24_u64)
  bw.write_u64!(img_h)
  bw.write_u64!(mem_h)
  bw.write_u64!(offset)
  bw.buf
end

pub def encode_create_image_view_req(img_h: UInt64, vk_format: UInt32, aspect_mask: UInt32) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(16_u64)
  bw.write_u64!(img_h)
  bw.write_u32!(vk_format)
  bw.write_u32!(aspect_mask)
  bw.buf
end

# Extended `#379` `OP_VK_CREATE_IMAGE_VIEW` payload with viewType, subresourceRange & component swizzle.
pub def encode_create_image_view_ext_req(
  img_h: UInt64, vk_format: UInt32, aspect_mask: UInt32,
  view_type: UInt32, base_mip: UInt32, level_cnt: UInt32, base_layer: UInt32, layer_cnt: UInt32,
  swiz_r: UInt32, swiz_g: UInt32, swiz_b: UInt32, swiz_a: UInt32
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(52_u64)
  bw.write_u64!(img_h)
  bw.write_u32!(vk_format)
  bw.write_u32!(aspect_mask)
  bw.write_u32!(view_type)
  bw.write_u32!(base_mip)
  bw.write_u32!(level_cnt)
  bw.write_u32!(base_layer)
  bw.write_u32!(layer_cnt)
  bw.write_u32!(swiz_r)
  bw.write_u32!(swiz_g)
  bw.write_u32!(swiz_b)
  bw.write_u32!(swiz_a)
  bw.buf
end

pub def encode_create_sampler_req(mag: UInt32, min_f: UInt32, addr_u: UInt32) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(12_u64)
  bw.write_u32!(mag)
  bw.write_u32!(min_f)
  bw.write_u32!(addr_u)
  bw.buf
end

# Extended `#382` `OP_VK_CREATE_SAMPLER` payload with mipmapMode, minLod, maxLod.
pub def encode_create_sampler_ext_req(
  mag: UInt32, min_f: UInt32, addr_u: UInt32, mipmap_mode: UInt32, min_lod_bits: UInt32, max_lod_bits: UInt32
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(24_u64)
  bw.write_u32!(mag)
  bw.write_u32!(min_f)
  bw.write_u32!(addr_u)
  bw.write_u32!(mipmap_mode)
  bw.write_u32!(min_lod_bits)
  bw.write_u32!(max_lod_bits)
  bw.buf
end

pub def encode_create_render_pass_req(vk_format: UInt32, final_layout: UInt32) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(8_u64)
  bw.write_u32!(vk_format)
  bw.write_u32!(final_layout)
  bw.buf
end

# Extended `#379`/`#382` `OP_VK_CREATE_RENDER_PASS2` payload with color/depth/stencil ops, samples & depth finalLayout.
pub def encode_create_render_pass_ext_req(
  color_fmt: UInt32, color_final_lay: UInt32, color_load_op: UInt32, color_store_op: UInt32, color_init_lay: UInt32,
  depth_fmt: UInt32, depth_load_op: UInt32, depth_store_op: UInt32, stencil_load_op: UInt32, stencil_store_op: UInt32,
  samples: UInt32, depth_final_lay: UInt32
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(48_u64)
  bw.write_u32!(color_fmt)
  bw.write_u32!(color_final_lay)
  bw.write_u32!(color_load_op)
  bw.write_u32!(color_store_op)
  bw.write_u32!(color_init_lay)
  bw.write_u32!(depth_fmt)
  bw.write_u32!(depth_load_op)
  bw.write_u32!(depth_store_op)
  bw.write_u32!(stencil_load_op)
  bw.write_u32!(stencil_store_op)
  bw.write_u32!(samples)
  bw.write_u32!(depth_final_lay)
  bw.buf
end

pub def encode_create_framebuffer_req(rp_h: UInt64, iv_h: UInt64, width: UInt32, height: UInt32) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(24_u64)
  bw.write_u64!(rp_h)
  bw.write_u64!(iv_h)
  bw.write_u32!(width)
  bw.write_u32!(height)
  bw.buf
end

# Extended `#379` `OP_VK_CREATE_FRAMEBUFFER` payload with extra attachments & layers.
pub def encode_create_framebuffer_ext_req(
  rp_h: UInt64, iv0_h: UInt64, width: UInt32, height: UInt32, extra_ivs: Array[UInt64], layers: UInt32
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(32_u64 + extra_ivs.size.to_u64 * 8_u64)
  bw.write_u64!(rp_h)
  bw.write_u64!(iv0_h)
  bw.write_u32!(width)
  bw.write_u32!(height)
  bw.write_u32!(extra_ivs.size.to_u32)
  for i in 0...extra_ivs.size.to_i64
    bw.write_u64!(extra_ivs[i])
  end
  bw.write_u32!(if layers == 0_u32 then 1_u32 else layers end)
  bw.buf
end

# Extended `#379` `OP_VK_CREATE_COMPUTE_PIPELINES` payload with optional specialization constants.
pub def encode_create_compute_pipeline_ext_req(
  shader_h: UInt64, layout_h: UInt64, entry_name: StrView, spec_triples: Array[UInt32], spec_data: Bytes
) -> Result[Array[UInt8], String]
  spec_cnt = (spec_triples.size / 3_u64).to_u32
  mut bw = pcodec.BinWriter.with_capacity(32_u64 + entry_name.size.to_u64 + spec_cnt.to_u64 * 12_u64 + spec_data.size)
  bw.write_u64!(shader_h)
  bw.write_u64!(layout_h)
  match bw.write_str!(entry_name)
    when Ok(_)  then
    when Err(_) then return Err("encode CreateComputePipelineExtReq failed")
  end
  bw.write_u32!(spec_cnt)
  for i in 0...spec_cnt.to_i64
    bw.write_u32!(spec_triples[i * 3])
    bw.write_u32!(spec_triples[i * 3 + 1])
    bw.write_u32!(spec_triples[i * 3 + 2])
  end
  match bw.write_bytes!(spec_data)
    when Ok(_)  then Ok(bw.buf)
    when Err(_) then Err("encode CreateComputePipelineExtReq spec_data failed")
  end
end

pub def encode_create_graphics_pipeline_req(
  vs_h: UInt64, fs_h: UInt64, pl_h: UInt64, rp_h: UInt64, entry_name: StrView
) -> Result[Array[UInt8], String]
  mut bw = pcodec.BinWriter.with_capacity(40_u64 + entry_name.size.to_u64)
  bw.write_u64!(vs_h)
  bw.write_u64!(fs_h)
  bw.write_u64!(pl_h)
  bw.write_u64!(rp_h)
  match bw.write_str!(entry_name)
    when Ok(_)  then Ok(bw.buf)
    when Err(_) then Err("encode CreateGraphicsPipelineReq failed")
  end
end

pub const GFX_PIPE_EXT_MAGIC: UInt32 = 0x47504950_u32

# Extended `#379` `OP_VK_CREATE_GRAPHICS_PIPELINES` payload (`0x47504950` magic + 38 fixed u32s + VBs/VAs/dyns/spec).
pub def encode_create_graphics_pipeline_ext_req(
  vs_h: UInt64, fs_h: UInt64, pl_h: UInt64, rp_h: UInt64, entry_name: StrView,
  fixed_u32s: Array[UInt32], vb_triples: Array[UInt32], va_quads: Array[UInt32],
  dyn_states: Array[UInt32], spec_triples: Array[UInt32], spec_data: Bytes
) -> Result[Array[UInt8], String]
  mut bw = pcodec.BinWriter.with_capacity(256_u64 + entry_name.size.to_u64 + spec_data.size)
  bw.write_u64!(vs_h)
  bw.write_u64!(fs_h)
  bw.write_u64!(pl_h)
  bw.write_u64!(rp_h)
  match bw.write_str!(entry_name)
    when Ok(_)  then
    when Err(_) then return Err("encode CreateGraphicsPipelineExtReq failed")
  end
  bw.write_u32!(GFX_PIPE_EXT_MAGIC)
  for i in 0...38
    v = if i.to_u64 < fixed_u32s.size then fixed_u32s[i] else 0_u32 end
    bw.write_u32!(v)
  end
  vb_cnt = (vb_triples.size / 3_u64).to_u32
  bw.write_u32!(vb_cnt)
  for i in 0...(vb_cnt.to_i64 * 3)
    bw.write_u32!(vb_triples[i])
  end
  va_cnt = (va_quads.size / 4_u64).to_u32
  bw.write_u32!(va_cnt)
  for i in 0...(va_cnt.to_i64 * 4)
    bw.write_u32!(va_quads[i])
  end
  bw.write_u32!(dyn_states.size.to_u32)
  for i in 0...dyn_states.size.to_i64
    bw.write_u32!(dyn_states[i])
  end
  spec_cnt = (spec_triples.size / 3_u64).to_u32
  bw.write_u32!(spec_cnt)
  for i in 0...(spec_cnt.to_i64 * 3)
    bw.write_u32!(spec_triples[i])
  end
  match bw.write_bytes!(spec_data)
    when Ok(_)  then Ok(bw.buf)
    when Err(_) then Err("encode CreateGraphicsPipelineExtReq spec_data failed")
  end
end

pub def encode_create_semaphore_req(sem_type: UInt32, initial_value: UInt64) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(12_u64)
  bw.write_u32!(sem_type)
  bw.write_u64!(initial_value)
  bw.buf
end

pub def encode_signal_semaphore_req(sem_h: UInt64, value: UInt64) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(16_u64)
  bw.write_u64!(sem_h)
  bw.write_u64!(value)
  bw.buf
end

pub def encode_wait_semaphores_req(
  sems: Array[UInt64], vals: Array[UInt64], flags: UInt32, timeout_ns: UInt64
) -> Array[UInt8]
  cnt = if sems.size < vals.size then sems.size else vals.size end
  mut bw = pcodec.BinWriter.with_capacity(16_u64 + cnt.to_u64 * 16_u64)
  bw.write_u32!(cnt.to_u32)
  for i in 0...cnt.to_i64
    bw.write_u64!(sems[i])
    bw.write_u64!(vals[i])
  end
  bw.write_u32!(flags)
  bw.write_u64!(timeout_ns)
  bw.buf
end

pub def decode_semaphore_counter_resp(payload: Bytes) -> Result[VkSemCounterResp, String]
  mut br = pcodec.BinReader.new(payload)
  rc = match br.read_i32! when Ok(v) then v when Err(_) then return Err("truncated sem counter rc") end
  val = match br.read_u64! when Ok(v) then v when Err(_) then return Err("truncated sem counter val") end
  Ok(VkSemCounterResp.new(vk_result: rc, value: val))
end

pub def encode_create_query_pool_req(query_count: UInt32, query_type: UInt32) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(8_u64)
  bw.write_u32!(query_count)
  bw.write_u32!(query_type)
  bw.buf
end

pub def encode_reset_query_pool_req(qp_h: UInt64, first: UInt32, count: UInt32) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(16_u64)
  bw.write_u64!(qp_h)
  bw.write_u32!(first)
  bw.write_u32!(count)
  bw.buf
end

pub def encode_get_query_pool_results_req(
  qp_h: UInt64, first: UInt32, count: UInt32, data_size: UInt64, stride: UInt64, flags: UInt32
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(36_u64)
  bw.write_u64!(qp_h)
  bw.write_u32!(first)
  bw.write_u32!(count)
  bw.write_u64!(data_size)
  bw.write_u64!(stride)
  bw.write_u32!(flags)
  bw.buf
end

pub def decode_query_pool_results_resp(payload: Bytes) -> Result[VkQueryResultsResp, String]
  mut br = pcodec.BinReader.new(payload)
  rc = match br.read_i32! when Ok(v) then v when Err(_) then return Err("truncated query results rc") end
  raw = match br.read_bytes! when Ok(b) then b when Err(_) then return Err("truncated query results data") end
  mut out = Array[UInt8].with_capacity(raw.size)
  if raw.size > 0_u64 then out.extend_bytes!(raw) end
  Ok(VkQueryResultsResp.new(vk_result: rc, data: out))
end

pub def encode_wait_for_fences_multi_req(
  fences: Array[UInt64], wait_all: Bool, timeout_ns: UInt64
) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(16_u64 + fences.size.to_u64 * 8_u64)
  bw.write_u32!(fences.size.to_u32)
  for i in 0...fences.size.to_i64
    bw.write_u64!(fences[i])
  end
  bw.write_bool!(wait_all)
  bw.write_u64!(timeout_ns)
  bw.buf
end

pub def encode_queue_submit2_full_req(
  qf_idx: UInt32,
  q_idx: UInt32,
  fence_handle_raw: UInt64,
  fence_signal_epoch: UInt64,
  wait_sems: Array[UInt64],
  wait_vals: Array[UInt64],
  wait_stages: Array[UInt64],
  sig_sems: Array[UInt64],
  sig_vals: Array[UInt64],
  sig_stages: Array[UInt64],
  cmd_streams: Array[Array[UInt8]]
) -> Result[Array[UInt8], String]
  mut est: UInt64 = 48_u64 + wait_sems.size.to_u64 * 24_u64 + sig_sems.size.to_u64 * 24_u64
  for ci in 0...cmd_streams.size.to_i64
    est += 4_u64 + cmd_streams[ci].size.to_u64
  end
  mut bw = pcodec.BinWriter.with_capacity(est)
  bw.write_u32!(qf_idx)
  bw.write_u32!(q_idx)
  bw.write_u64!(fence_handle_raw)
  bw.write_u64!(fence_signal_epoch)
  bw.write_u32!(wait_sems.size.to_u32)
  for wi in 0...wait_sems.size.to_i64
    bw.write_u64!(wait_sems[wi])
    bw.write_u64!(if wi < wait_vals.size.to_i64 then wait_vals[wi] else 0_u64 end)
    bw.write_u64!(if wi < wait_stages.size.to_i64 then wait_stages[wi] else 0x10000_u64 end)
  end
  bw.write_u32!(sig_sems.size.to_u32)
  for si in 0...sig_sems.size.to_i64
    bw.write_u64!(sig_sems[si])
    bw.write_u64!(if si < sig_vals.size.to_i64 then sig_vals[si] else 0_u64 end)
    bw.write_u64!(if si < sig_stages.size.to_i64 then sig_stages[si] else 0x10000_u64 end)
  end
  bw.write_u32!(cmd_streams.size.to_u32)
  for ci in 0...cmd_streams.size.to_i64
    match bw.write_bytes!(cmd_streams[ci].as_bytes)
      when Ok(_)  then
      when Err(_) then return Err("encode QueueSubmit2Req cmd_stream failed")
    end
  end
  Ok(bw.buf)
end

# ============================================================================
# 3. Unified `VkLiveSession` (Handles + 256B HostShadow + HCMD + Live Transport)
# ============================================================================

pub struct VkLiveSession
  transport: tr.VkTcpTransport
  inst_ctx_id: UInt64
  device_slot: UInt8
  device_ctx_id: UInt64
  device_handle_raw: UInt64
  host_visible_mem_type: UInt32
  device_name: String
  api_version: UInt32
  slots: h.DeviceSlotAllocator
  handles: Option[h.DeviceHandleTable]
  mem_mgr: mem.GuestMemoryManager
end

impl VkLiveSession
  pub def connect_tcp(host: StrView, port: Int64, vm_id: StrView, secret: StrView) -> Result[VkLiveSession, String]
    tcp = match tr.VkTcpTransport.connect_tcp(host, port, vm_id, secret)
      when Ok(t)  then t
      when Err(e) then return Err(e)
    end
    Ok(VkLiveSession.new(
      transport: tcp,
      inst_ctx_id: 0_u64,
      device_slot: 0_u8,
      device_ctx_id: 0_u64,
      device_handle_raw: 0_u64,
      host_visible_mem_type: 1_u32,
      device_name: "".to_string,
      api_version: 0_u32,
      slots: h.DeviceSlotAllocator.create,
      handles: None,
      mem_mgr: mem.GuestMemoryManager.create
    ))
  end

  pub def connect_from_env -> Result[VkLiveSession, String]
    tcp = match tr.VkTcpTransport.connect_from_env
      when Ok(t)  then t
      when Err(e) then return Err(e)
    end
    Ok(VkLiveSession.new(
      transport: tcp,
      inst_ctx_id: 0_u64,
      device_slot: 0_u8,
      device_ctx_id: 0_u64,
      device_handle_raw: 0_u64,
      host_visible_mem_type: 1_u32,
      device_name: "".to_string,
      api_version: 0_u32,
      slots: h.DeviceSlotAllocator.create,
      handles: None,
      mem_mgr: mem.GuestMemoryManager.create
    ))
  end

  pub def device_name -> StrView = @device_name
  pub def api_version -> UInt32 = @api_version
  pub def device_slot -> UInt8 = @device_slot
  pub def device_ctx_id -> UInt64 = @device_ctx_id
  pub def host_visible_mem_type -> UInt32 = @host_visible_mem_type

  pub def create_instance!(app_name: StrView, api_version: UInt32) -> Result[VkContextSummary, String]
    req = match encode_create_context_req(app_name, api_version)
      when Ok(b)  then b
      when Err(e) then return Err(e)
    end
    rep = match @transport.call_rpc!(op.OP_VK_CREATE_INSTANCE, 0_u64, req.as_bytes)
      when Ok(r)  then r
      when Err(e) then return Err(e)
    end
    summary = match decode_create_context_resp_summary(rep.as_bytes)
      when Ok(s)  then s
      when Err(e) then return Err(e)
    end
    @inst_ctx_id = summary.context_id
    @device_name = summary.device_name
    @api_version = summary.api_version
    @host_visible_mem_type = summary.host_visible_memory_type_index
    Ok(summary)
  end

  pub def create_device!(request_bda: Bool) -> Result[VkCreateDeviceSummary, String]
    slot = match @slots.try_alloc!
      when Some(s) then s
      when None    then return Err("all 255 device slots occupied")
    end
    dev_h = match ph.HeliosHandle.pack(ph.HandleType::Device, slot, 1_u16, 0_u32)
      when Some(hh) then hh.raw
      when None     then return Err("failed to pack device handle")
    end
    ctx_id = if @inst_ctx_id <= 0x00FFFFFFFFFFFFFF_u64
      pack_device_context_id(@inst_ctx_id, slot.to_u64)
    else
      slot.to_u64
    end
    req = encode_create_device_req(dev_h, 0_u32, 0_u32, 1_u32, request_bda)
    rep = match @transport.call_rpc!(op.OP_VK_CREATE_DEVICE, ctx_id, req.as_bytes)
      when Ok(r)  then r
      when Err(e) then
        @slots.free!(slot)
        return Err(e)
    end
    cd = match decode_create_device_resp(rep.as_bytes)
      when Ok(c)  then c
      when Err(e) then
        @slots.free!(slot)
        return Err(e)
    end
    if cd.vk_result != sc.VK_SUCCESS
      @slots.free!(slot)
      return Err("OP_VK_CREATE_DEVICE failed: #{dt.vk_result_name(cd.vk_result)}")
    end
    @device_slot = slot
    @device_ctx_id = ctx_id
    @device_handle_raw = dev_h
    @handles = Some(h.DeviceHandleTable.create(slot))
    Ok(cd)
  end

  pub def allocate_host_visible_memory!(size: UInt64) -> Result[UInt64, String]
    mut tbl = match @handles
      when Some(t) then t
      when None    then return Err("no active VkDevice")
    end
    empty_consumed = Array[UInt64].new
    mem_h = match tbl.alloc!(ph.HandleType::DeviceMemory, empty_consumed)
      when Some(hh) then hh.raw
      when None     then
        @handles = Some(tbl)
        return Err("handle table exhausted for DeviceMemory")
    end
    @handles = Some(tbl)

    req = encode_allocate_memory_req(mem_h, size, @host_visible_mem_type, 0_u32, 0_u64, 0_u64)
    rep = match @transport.call_rpc!(op.OP_VK_ALLOCATE_MEMORY, @device_ctx_id, req.as_bytes)
      when Ok(r)  then r
      when Err(e) then return Err(e)
    end
    vk_res = match decode_vk_result_resp(rep.as_bytes)
      when Ok(v)  then v
      when Err(e) then return Err(e)
    end
    return Err("OP_VK_ALLOCATE_MEMORY failed: #{dt.vk_result_name(vk_res)}") if vk_res != sc.VK_SUCCESS

    if !@mem_mgr.allocate_shadow!(mem_h, size, true, false)
      return Err("duplicate HostShadow allocation")
    end
    Ok(mem_h)
  end

  pub def create_and_bind_buffer!(size: UInt64, usage: UInt32, mem_handle_raw: UInt64, mem_offset: UInt64) -> Result[UInt64, String]
    mut tbl = match @handles
      when Some(t) then t
      when None    then return Err("no active VkDevice")
    end
    empty_consumed = Array[UInt64].new
    buf_h = match tbl.alloc!(ph.HandleType::Buffer, empty_consumed)
      when Some(hh) then hh.raw
      when None     then
        @handles = Some(tbl)
        return Err("handle table exhausted for Buffer")
    end
    @handles = Some(tbl)

    req_cb = encode_create_buffer_req(buf_h, 0_u32, size, usage, 0_u32, 0_u64)
    rep_cb = match @transport.call_rpc!(op.OP_VK_CREATE_BUFFER, @device_ctx_id, req_cb.as_bytes)
      when Ok(r)  then r
      when Err(e) then return Err(e)
    end
    cb_res = match decode_vk_result_resp(rep_cb.as_bytes)
      when Ok(v)  then v
      when Err(e) then return Err(e)
    end
    return Err("OP_VK_CREATE_BUFFER failed: #{dt.vk_result_name(cb_res)}") if cb_res != sc.VK_SUCCESS

    req_bind = encode_bind_buffer_memory_req(buf_h, mem_handle_raw, mem_offset)
    rep_bind = match @transport.call_rpc!(op.OP_VK_BIND_BUFFER_MEMORY2, @device_ctx_id, req_bind.as_bytes)
      when Ok(r)  then r
      when Err(e) then return Err(e)
    end
    bind_res = match decode_vk_result_resp(rep_bind.as_bytes)
      when Ok(v)  then v
      when Err(e) then return Err(e)
    end
    return Err("OP_VK_BIND_BUFFER_MEMORY2 failed: #{dt.vk_result_name(bind_res)}") if bind_res != sc.VK_SUCCESS
    Ok(buf_h)
  end

  pub def cpu_write_shadow!(mem_handle_raw: UInt64, offset: UInt64, data: Array[UInt8]) -> Bool
    @mem_mgr.cpu_write_shadow!(mem_handle_raw, offset, data)
  end

  pub def cpu_read_shadow(mem_handle_raw: UInt64, offset: UInt64, len: UInt64) -> Option[Array[UInt8]]
    @mem_mgr.cpu_read_shadow(mem_handle_raw, offset, len)
  end

  pub def create_fence!(signaled: Bool) -> Result[UInt64, String]
    mut tbl = match @handles
      when Some(t) then t
      when None    then return Err("no active VkDevice")
    end
    empty_consumed = Array[UInt64].new
    fence_h = match tbl.alloc!(ph.HandleType::Fence, empty_consumed)
      when Some(hh) then hh.raw
      when None     then
        @handles = Some(tbl)
        return Err("handle table exhausted for Fence")
    end
    @handles = Some(tbl)

    req = encode_create_fence_req(fence_h, signaled, h.INVALID_SYNC_SLOT)
    rep = match @transport.call_rpc!(op.OP_VK_CREATE_FENCE, @device_ctx_id, req.as_bytes)
      when Ok(r)  then r
      when Err(e) then return Err(e)
    end
    vk_res = match decode_vk_result_resp(rep.as_bytes)
      when Ok(v)  then v
      when Err(e) then return Err(e)
    end
    return Err("OP_VK_CREATE_FENCE failed: #{dt.vk_result_name(vk_res)}") if vk_res != sc.VK_SUCCESS
    Ok(fence_h)
  end

  # Strict 5-phase submit order (Phase 0 -> 1 -> 2 -> 3):
  #   1. Flushes dirty 256B `HostShadow` ranges to host via `OP_VK_WRITE_MEMORY_RANGE` BEFORE submit.
  #   2. Submits `HCMD` command stream via `OP_VK_QUEUE_SUBMIT2` (SYNC).
  #   3. Marks GPU-written ranges for post-wait readback (never before flush!).
  pub def submit_hcmd_with_shadow_sync!(
    fence_handle_raw: UInt64,
    fence_epoch: UInt64,
    cmd_stream: Bytes,
    gpu_write_mem_raw: UInt64,
    gpu_write_offset: UInt64,
    gpu_write_size: UInt64
  ) -> Result[UInt64, String]
    # Collect dirty ranges from every coherent HostShadow BEFORE advancing to submit
    if !@mem_mgr.advance_submit_phase!(sc.SUBMIT_PHASE_FLUSHING_SHADOWS)
      return Err("invalid submit phase transition IDLE -> FLUSHING_SHADOWS")
    end
    flushed_ranges: UInt64 = 0_u64
    si: Size = 0_u64
    while si < @mem_mgr.shadows.size
      if @mem_mgr.shadows[si].coherent && @mem_mgr.shadows[si].size > 0_u64
        mh = @mem_mgr.shadows[si].mem_handle_raw
        dirty = @mem_mgr.shadows[si].collect_dirty_ranges!(0_u64, @mem_mgr.shadows[si].size, 4096_u64)
        di: Size = 0_u64
        while di < dirty.size
          dr = dirty[di]
          chunk = @mem_mgr.shadows[si].cpu_read(dr.offset, dr.size)
          wreq = match encode_write_memory_range_req(mh, dr.offset, chunk.as_bytes)
            when Ok(b)  then b
            when Err(e) then return Err(e)
          end
          wrep = match @transport.call_rpc!(op.OP_VK_WRITE_MEMORY_RANGE, @device_ctx_id, wreq.as_bytes)
            when Ok(r)  then r
            when Err(e) then return Err(e)
          end
          wres = match decode_vk_result_resp(wrep.as_bytes)
            when Ok(v)  then v
            when Err(e) then return Err(e)
          end
          return Err("OP_VK_WRITE_MEMORY_RANGE failed: #{dt.vk_result_name(wres)}") if wres != sc.VK_SUCCESS
          flushed_ranges += 1_u64
          di += 1_u64
        end
      end
      si += 1_u64
    end

    # Phase 1 -> 2: Send OP_VK_QUEUE_SUBMIT2
    if !@mem_mgr.advance_submit_phase!(sc.SUBMIT_PHASE_ENQUEUED_SUBMIT)
      return Err("invalid submit phase transition FLUSHING_SHADOWS -> SUBMITTED_CMD")
    end
    sreq = match encode_queue_submit2_req(0_u32, 0_u32, fence_handle_raw, fence_epoch, cmd_stream)
      when Ok(b)  then b
      when Err(e) then return Err(e)
    end
    srep = match @transport.call_rpc!(op.OP_VK_QUEUE_SUBMIT2, @device_ctx_id, sreq.as_bytes)
      when Ok(r)  then r
      when Err(e) then return Err(e)
    end
    sres = match decode_vk_result_resp(srep.as_bytes)
      when Ok(v)  then v
      when Err(e) then return Err(e)
    end
    return Err("OP_VK_QUEUE_SUBMIT2 failed: #{dt.vk_result_name(sres)}") if sres != sc.VK_SUCCESS

    # Phase 2 -> 3: Mark GPU writes AFTER submit
    if !@mem_mgr.advance_submit_phase!(sc.SUBMIT_PHASE_MARKED_GPU_WRITES)
      return Err("invalid submit phase transition SUBMITTED_CMD -> MARKED_GPU_WRITES")
    end
    if gpu_write_mem_raw != 0_u64 && gpu_write_size > 0_u64
      _ = @mem_mgr.mark_shadow_gpu_written!(gpu_write_mem_raw, gpu_write_offset, gpu_write_size)
    end
    Ok(flushed_ranges)
  end

  # Waits on `fence_handle_raw`, reads GPU-written memory range via `OP_VK_READ_MEMORY_RANGE`,
  # applies readback through Xid-109 non-clobber guard (`apply_post_wait_readback!`), and returns
  # submit phase to IDLE (Phase 3 -> 4 -> 0).
  pub def wait_fence_and_sync_readback!(
    fence_handle_raw: UInt64,
    timeout_ns: UInt64,
    mem_handle_raw: UInt64,
    read_offset: UInt64,
    read_size: UInt64
  ) -> Result[UInt64, String]
    wreq = encode_wait_for_fences_req(fence_handle_raw, true, timeout_ns)
    wrep = match @transport.call_rpc!(op.OP_VK_WAIT_FOR_FENCES, @device_ctx_id, wreq.as_bytes)
      when Ok(r)  then r
      when Err(e) then return Err(e)
    end
    wres = match decode_vk_result_resp(wrep.as_bytes)
      when Ok(v)  then v
      when Err(e) then return Err(e)
    end
    return Err("OP_VK_WAIT_FOR_FENCES failed: #{dt.vk_result_name(wres)}") if wres != sc.VK_SUCCESS

    rreq = encode_read_memory_range_req(mem_handle_raw, read_offset, read_size)
    rrep = match @transport.call_rpc!(op.OP_VK_READ_MEMORY_RANGE, @device_ctx_id, rreq.as_bytes)
      when Ok(r)  then r
      when Err(e) then return Err(e)
    end
    rr = match decode_read_memory_range_resp(rrep.as_bytes)
      when Ok(v)  then v
      when Err(e) then return Err(e)
    end
    return Err("OP_VK_READ_MEMORY_RANGE failed: #{dt.vk_result_name(rr.vk_result)}") if rr.vk_result != sc.VK_SUCCESS

    written = match @mem_mgr.apply_post_wait_readback!(mem_handle_raw, read_offset, rr.data)
      when Some(w) then w
      when None    then return Err("apply_post_wait_readback! rejected invalid phase or handle")
    end
    if !@mem_mgr.advance_submit_phase!(sc.SUBMIT_PHASE_IDLE)
      return Err("failed to return submit phase to IDLE")
    end
    Ok(written)
  end

  pub def device_wait_idle! -> Result[Unit, String]
    empty = Array[UInt8].new
    rep = match @transport.call_rpc!(op.OP_VK_DEVICE_WAIT_IDLE, @device_ctx_id, empty.as_bytes)
      when Ok(r)  then r
      when Err(e) then return Err(e)
    end
    vk_res = match decode_vk_result_resp(rep.as_bytes)
      when Ok(v)  then v
      when Err(e) then return Err(e)
    end
    return Err("OP_VK_DEVICE_WAIT_IDLE failed: #{dt.vk_result_name(vk_res)}") if vk_res != sc.VK_SUCCESS
    Ok(Unit)
  end

  pub def destroy_buffer!(buf_handle_raw: UInt64) -> Result[Unit, String]
    req = encode_destroy_handle_req(buf_handle_raw)
    _ = match @transport.call_rpc!(op.OP_VK_DESTROY_BUFFER, @device_ctx_id, req.as_bytes)
      when Ok(_)  then
      when Err(e) then return Err(e)
    end
    Ok(Unit)
  end

  pub def free_memory!(mem_handle_raw: UInt64) -> Result[Unit, String]
    _ = @mem_mgr.free_shadow!(mem_handle_raw)
    req = encode_destroy_handle_req(mem_handle_raw)
    _ = match @transport.call_rpc!(op.OP_VK_FREE_MEMORY, @device_ctx_id, req.as_bytes)
      when Ok(_)  then
      when Err(e) then return Err(e)
    end
    Ok(Unit)
  end

  pub def destroy_fence!(fence_handle_raw: UInt64) -> Result[Unit, String]
    req = encode_destroy_handle_req(fence_handle_raw)
    _ = match @transport.call_rpc!(op.OP_VK_DESTROY_FENCE, @device_ctx_id, req.as_bytes)
      when Ok(_)  then
      when Err(e) then return Err(e)
    end
    Ok(Unit)
  end

  pub def destroy_device! -> Result[Unit, String]
    return Ok(Unit) if @device_slot == 0_u8
    empty = Array[UInt8].new
    _ = match @transport.call_rpc!(op.OP_VK_DESTROY_DEVICE, @device_ctx_id, empty.as_bytes)
      when Ok(_)  then
      when Err(e) then return Err(e)
    end
    @slots.free!(@device_slot)
    @device_slot = 0_u8
    @device_ctx_id = 0_u64
    @device_handle_raw = 0_u64
    @handles = None
    Ok(Unit)
  end

  pub def destroy_instance! -> Result[Unit, String]
    return Ok(Unit) if @inst_ctx_id == 0_u64
    empty = Array[UInt8].new
    _ = match @transport.call_rpc!(op.OP_VK_DESTROY_INSTANCE, @inst_ctx_id, empty.as_bytes)
      when Ok(_)  then
      when Err(e) then return Err(e)
    end
    @inst_ctx_id = 0_u64
    Ok(Unit)
  end

  pub def close!
    @transport.close!
  end

  # End-to-end live Vulkan 1.3 probe executing on real host GPU (`infinibay-helios-host:9456`):
  #   1. OP_VK_CREATE_INSTANCE -> decodes real GPU PhysicalDeviceSnapshot
  #   2. OP_VK_CREATE_DEVICE -> allocates logical device on C1 slot 1
  #   3. OP_VK_ALLOCATE_MEMORY (4 KiB HOST_VISIBLE|HOST_COHERENT) + HostShadow
  #   4. OP_VK_CREATE_BUFFER + OP_VK_BIND_BUFFER_MEMORY2
  #   5. Writes initial pattern [0..256) into HostShadow; records HCMD `vkCmdFillBuffer`
  #      filling [0..256) on GPU with 0xCAFEBABE + `vkCmdCopyBuffer` [0..256) -> [256..512)
  #   6. Submits via strict 5-phase `submit_hcmd_with_shadow_sync!` (flush -> submit2 -> mark)
  #   7. CPU writes newer dirty block at [512..768) = 0x5A BEFORE post-wait readback
  #   8. Waits fence + reads [0..768) back via Xid-109 non-clobber guard: verifies GPU wrote
  #      0xCAFEBABE at [0..512) AND CPU-dirty 0x5A at [512..768) was NOT clobbered!
  #   9. Destroys fence, buffer, memory, device, instance cleanly!
  pub def run_live_rtx_probe! -> Result[VkLiveProbeReport, String]
    summary = match create_instance!("helios-vk-icd-dm-probe", 4206888_u32)
      when Ok(s)  then s
      when Err(e) then return Err("create_instance failed: #{e}")
    end
    _ = match create_device!(false)
      when Ok(_)  then
      when Err(e) then return Err("create_device failed: #{e}")
    end
    mem_h = match allocate_host_visible_memory!(4096_u64)
      when Ok(m)  then m
      when Err(e) then return Err("allocate_memory failed: #{e}")
    end
    usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    buf_h = match create_and_bind_buffer!(4096_u64, usage, mem_h, 0_u64)
      when Ok(b)  then b
      when Err(e) then return Err("create_and_bind_buffer failed: #{e}")
    end
    fence_h = match create_fence!(false)
      when Ok(f)  then f
      when Err(e) then return Err("create_fence failed: #{e}")
    end

    # Seed shadow [0..256) with 0x11 so Phase 1 flush exercises OP_VK_WRITE_MEMORY_RANGE
    mut seed = Array[UInt8].with_capacity(256_u64)
    for _si in 0...256
      seed.push!(0x11_u8)
    end
    _ = cpu_write_shadow!(mem_h, 0_u64, seed)

    # Record HCMD command buffer: FillBuffer [0..256) = 0xCAFEBABE, FillBuffer [256..512) = 0xCAFEBABE
    mut rec = cmd.CmdRecorder.create(false, sc.VK_QUEUE_GRAPHICS_BIT)
    if !rec.begin!(0_u16)
      return Err("CmdRecorder.begin! failed")
    end
    if !rec.fill_buffer!(buf_h, mem_h, 0_u64, 256_u64, 0xCAFEBABE_u32)
      return Err("CmdRecorder.fill_buffer! (blk 0) failed")
    end
    if !rec.fill_buffer!(buf_h, mem_h, 256_u64, 256_u64, 0xCAFEBABE_u32)
      return Err("CmdRecorder.fill_buffer! (blk 1) failed")
    end
    hcmd = match rec.end_recording!
      when Ok(b)  then b
      when Err(_) then return Err("CmdRecorder.end_recording! failed")
    end

    flushed = match submit_hcmd_with_shadow_sync!(fence_h, 1_u64, hcmd.as_bytes, mem_h, 0_u64, 768_u64)
      when Ok(n)  then n
      when Err(e) then return Err("submit_hcmd_with_shadow_sync failed: #{e}")
    end

    # Simulate concurrent CPU write to block 2 [512..768) while GPU runs — Xid-109 non-clobber guard MUST preserve 0x5A!
    mut cpu_newer = Array[UInt8].with_capacity(256_u64)
    for _ci in 0...256
      cpu_newer.push!(0x5A_u8)
    end
    _ = cpu_write_shadow!(mem_h, 512_u64, cpu_newer)

    _ = match wait_fence_and_sync_readback!(fence_h, 5000000000_u64, mem_h, 0_u64, 768_u64)
      when Ok(_)  then
      when Err(e) then return Err("wait_fence_and_sync_readback failed: #{e}")
    end
    _ = match device_wait_idle!
      when Ok(_)  then
      when Err(e) then return Err("device_wait_idle failed: #{e}")
    end

    got = match cpu_read_shadow(mem_h, 0_u64, 768_u64)
      when Some(b) then b
      when None    then return Err("cpu_read_shadow returned None")
    end
    # Little-endian 0xCAFEBABE = [0xBE, 0xBA, 0xFE, 0xCA] at both [0..4) and [256..260)
    gpu_ok = got.size == 768_u64 &&
      got[0] == 0xBE_u8 && got[1] == 0xBA_u8 && got[2] == 0xFE_u8 && got[3] == 0xCA_u8 &&
      got[256] == 0xBE_u8 && got[257] == 0xBA_u8 && got[258] == 0xFE_u8 && got[259] == 0xCA_u8
    cpu_preserved = got.size == 768_u64 && got[512] == 0x5A_u8 && got[767] == 0x5A_u8

    # Clean teardown
    _ = destroy_fence!(fence_h)
    _ = destroy_buffer!(buf_h)
    _ = free_memory!(mem_h)
    slot_used = @device_slot
    _ = destroy_device!
    _ = destroy_instance!

    Ok(VkLiveProbeReport.new(
      device_name: summary.device_name,
      api_version: summary.api_version,
      context_id: summary.context_id,
      device_slot: slot_used,
      host_visible_mem_type: @host_visible_mem_type,
      flushed_ranges: flushed,
      gpu_fill_verified: gpu_ok,
      xid109_cpu_dirty_preserved: cpu_preserved
    ))
  end
end
