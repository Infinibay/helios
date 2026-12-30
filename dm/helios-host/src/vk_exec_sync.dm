# Helios Host — Vulkan Synchronization, Events, QueryPools & QueueSubmit2 Submodule
# Owns:    Raw VkDevice FFI calls for fences, binary/timeline semaphores, events, OCCLUSION/TIMESTAMP query pools, and vkQueueSubmit[2]
# Flow:    vk_exec -> vk_exec_sync -> libvulkan.so.1
# Failure: bounds vkGetQueryPoolResults WAIT_BIT so unwritten queries never hang the NVIDIA driver; returns exact VkResult codes
# Debug:   modular <= 350L split of vk_exec.dm keeping all sync/query logic self-contained

module HeliosHostVkExecSync

import std.core.endian as endian
import std.os.ffi as ffi
import std.os.time as time
import gpu_backend as gpu
import vk_abi as abi

extern_spec("vksync", link: "vulkan")
  def queue_submit(queue: RawPtr, cnt: UInt32, p_submits: RawPtr, fence: UInt64) -> Int32 as "vkQueueSubmit"
  def queue_submit2(queue: RawPtr, cnt: UInt32, p_submits: RawPtr, fence: UInt64) -> Int32 as "vkQueueSubmit2"
  def queue_wait_idle(queue: RawPtr) -> Int32 as "vkQueueWaitIdle"
  def device_wait_idle(dev: RawPtr) -> Int32 as "vkDeviceWaitIdle"
  def create_fence(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_fence: RawPtr) -> Int32 as "vkCreateFence"
  def destroy_fence(dev: RawPtr, fence: UInt64, p_alloc: RawPtr) as "vkDestroyFence"
  def wait_for_fences(dev: RawPtr, cnt: UInt32, p_fences: RawPtr, wait_all: UInt32, timeout: UInt64) -> Int32 as "vkWaitForFences"
  def reset_fences(dev: RawPtr, cnt: UInt32, p_fences: RawPtr) -> Int32 as "vkResetFences"
  def get_fence_status(dev: RawPtr, fence: UInt64) -> Int32 as "vkGetFenceStatus"
  def create_semaphore(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_sem: RawPtr) -> Int32 as "vkCreateSemaphore"
  def destroy_semaphore(dev: RawPtr, sem: UInt64, p_alloc: RawPtr) as "vkDestroySemaphore"
  def signal_semaphore(dev: RawPtr, p_info: RawPtr) -> Int32 as "vkSignalSemaphore"
  def wait_semaphores(dev: RawPtr, p_info: RawPtr, timeout: UInt64) -> Int32 as "vkWaitSemaphores"
  def get_semaphore_counter_value(dev: RawPtr, sem: UInt64, p_val: RawPtr) -> Int32 as "vkGetSemaphoreCounterValue"
  def create_event(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_ev: RawPtr) -> Int32 as "vkCreateEvent"
  def destroy_event(dev: RawPtr, ev: UInt64, p_alloc: RawPtr) as "vkDestroyEvent"
  def set_event(dev: RawPtr, ev: UInt64) -> Int32 as "vkSetEvent"
  def reset_event(dev: RawPtr, ev: UInt64) -> Int32 as "vkResetEvent"
  def get_event_status(dev: RawPtr, ev: UInt64) -> Int32 as "vkGetEventStatus"
  def create_query_pool(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_qp: RawPtr) -> Int32 as "vkCreateQueryPool"
  def destroy_query_pool(dev: RawPtr, qp: UInt64, p_alloc: RawPtr) as "vkDestroyQueryPool"
  def reset_query_pool(dev: RawPtr, qp: UInt64, first: UInt32, cnt: UInt32) as "vkResetQueryPool"
  def get_query_pool_results(dev: RawPtr, qp: UInt64, first: UInt32, cnt: UInt32, data_sz: UInt64, p_data: RawPtr, stride: UInt64, flags: UInt32) -> Int32 as "vkGetQueryPoolResults"
end

# ============================================================================
# 1. Fences & Semaphores
# ============================================================================

pub def create_fence!(dev_ptr: RawPtr, signaled: Bool) -> Result[UInt64, Int32]
  mut ci = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_FENCE_CREATE_INFO)
  if signaled then abi.put_u32!(mut ci, abi.VK_OFF_FLAGS, 1_u32) end
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkFence via vkCreateFence") do vksync.create_fence(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_fence!(dev_ptr: RawPtr, fence: UInt64)
  return if fence == 0_u64
  trusted(reason: "destroying live VkFence handle") do vksync.destroy_fence(dev_ptr, fence, Ffi.null) end
end

pub def wait_for_fence!(dev_ptr: RawPtr, fence: UInt64, timeout_ns: UInt64) -> Int32
  mut fbuf = Array[UInt8].filled(8_u64, 0_u8)
  abi.put_u64!(mut fbuf, 0, fence)
  trusted(reason: "waiting on VkFence via vkWaitForFences") do vksync.wait_for_fences(dev_ptr, 1_u32, fbuf.as_ptr, 1_u32, timeout_ns) end
end

pub def wait_for_fences!(dev_ptr: RawPtr, fences: Array[UInt64], wait_all: Bool, timeout_ns: UInt64) -> Int32
  cnt = fences.size.to_u32
  return abi.VK_SUCCESS if cnt == 0_u32
  mut fbuf = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
  for i in 0_u32...cnt
    abi.put_u64!(mut fbuf, i.to_int * 8, fences[i.to_u64])
  end
  wa = if wait_all then 1_u32 else 0_u32 end
  trusted(reason: "waiting on multi-fence array via vkWaitForFences") do vksync.wait_for_fences(dev_ptr, cnt, fbuf.as_ptr, wa, timeout_ns) end
end

pub def reset_fence!(dev_ptr: RawPtr, fence: UInt64) -> Int32
  mut fbuf = Array[UInt8].filled(8_u64, 0_u8)
  abi.put_u64!(mut fbuf, 0, fence)
  trusted(reason: "resetting VkFence via vkResetFences") do vksync.reset_fences(dev_ptr, 1_u32, fbuf.as_ptr) end
end

pub def get_fence_status(dev_ptr: RawPtr, fence: UInt64) -> Int32
  trusted(reason: "querying VkFence status via vkGetFenceStatus") do vksync.get_fence_status(dev_ptr, fence) end
end

pub def create_semaphore_typed!(dev_ptr: RawPtr, is_timeline: Bool, initial_val: UInt64) -> Result[UInt64, Int32]
  mut tci = Array[UInt8].filled(32_u64, 0_u8)
  mut ci = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_SEMAPHORE_CREATE_INFO)
  if is_timeline
    abi.put_u32!(mut tci, abi.VK_OFF_STYPE, abi.VK_STYPE_SEMAPHORE_TYPE_CREATE_INFO)
    abi.put_u32!(mut tci, 16, abi.VK_SEMAPHORE_TYPE_TIMELINE)
    abi.put_u64!(mut tci, 24, initial_val)
    abi.put_u64!(mut ci, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(tci.as_ptr))
  end
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating binary/timeline VkSemaphore via vkCreateSemaphore") do vksync.create_semaphore(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_semaphore!(dev_ptr: RawPtr, sem: UInt64)
  return if sem == 0_u64
  trusted(reason: "destroying live VkSemaphore handle") do vksync.destroy_semaphore(dev_ptr, sem, Ffi.null) end
end

pub def signal_semaphore!(dev_ptr: RawPtr, sem: UInt64, val: UInt64) -> Int32
  mut si = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut si, abi.VK_OFF_STYPE, abi.VK_STYPE_SEMAPHORE_SIGNAL_INFO)
  abi.put_u64!(mut si, 16, sem)
  abi.put_u64!(mut si, 24, val)
  trusted(reason: "signaling timeline VkSemaphore via vkSignalSemaphore") do vksync.signal_semaphore(dev_ptr, si.as_ptr) end
end

pub def wait_semaphores_once!(dev_ptr: RawPtr, sems: Array[UInt64], vals: Array[UInt64], flags: UInt32, timeout_ns: UInt64) -> Int32
  cnt = sems.size.to_u32
  return abi.VK_SUCCESS if cnt == 0_u32
  return abi.VK_ERROR_UNKNOWN if vals.size != sems.size
  mut sbuf = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
  mut vbuf = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
  for i in 0_u32...cnt
    abi.put_u64!(mut sbuf, i.to_int * 8, sems[i.to_u64])
    abi.put_u64!(mut vbuf, i.to_int * 8, vals[i.to_u64])
  end
  mut wi = Array[UInt8].filled(40_u64, 0_u8)
  abi.put_u32!(mut wi, abi.VK_OFF_STYPE, abi.VK_STYPE_SEMAPHORE_WAIT_INFO)
  abi.put_u32!(mut wi, 16, flags)
  abi.put_u32!(mut wi, 20, cnt)
  abi.put_u64!(mut wi, 24, ffi.ptr_to_u64(sbuf.as_ptr))
  abi.put_u64!(mut wi, 32, ffi.ptr_to_u64(vbuf.as_ptr))
  trusted(reason: "waiting on timeline VkSemaphores via vkWaitSemaphores") do vksync.wait_semaphores(dev_ptr, wi.as_ptr, timeout_ns) end
end

pub def get_semaphore_counter_value(dev_ptr: RawPtr, sem: UInt64) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "reading timeline VkSemaphore counter via vkGetSemaphoreCounterValue") do vksync.get_semaphore_counter_value(dev_ptr, sem, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

# ============================================================================
# 2. Events & QueryPools (OCCLUSION + TIMESTAMP, Bounded WAIT_BIT Safe)
# ============================================================================

pub def create_event!(dev_ptr: RawPtr) -> Result[UInt64, Int32]
  mut ci = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_EVENT_CREATE_INFO)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkEvent via vkCreateEvent") do vksync.create_event(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_event!(dev_ptr: RawPtr, ev: UInt64)
  return if ev == 0_u64
  trusted(reason: "destroying live VkEvent handle") do vksync.destroy_event(dev_ptr, ev, Ffi.null) end
end

pub def set_event!(dev_ptr: RawPtr, ev: UInt64) -> Int32
  trusted(reason: "setting VkEvent via vkSetEvent") do vksync.set_event(dev_ptr, ev) end
end

pub def reset_event!(dev_ptr: RawPtr, ev: UInt64) -> Int32
  trusted(reason: "resetting VkEvent via vkResetEvent") do vksync.reset_event(dev_ptr, ev) end
end

pub def get_event_status(dev_ptr: RawPtr, ev: UInt64) -> Int32
  trusted(reason: "querying VkEvent status via vkGetEventStatus") do vksync.get_event_status(dev_ptr, ev) end
end

pub def create_query_pool_typed!(dev_ptr: RawPtr, query_type: UInt32, query_count: UInt32) -> Result[UInt64, Int32]
  return Err(abi.VK_ERROR_UNKNOWN) if query_count == 0_u32 || query_count > 4096_u32
  mut ci = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_QUERY_POOL_CREATE_INFO)
  abi.put_u32!(mut ci, 20, query_type)
  abi.put_u32!(mut ci, 24, query_count)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkQueryPool via vkCreateQueryPool") do vksync.create_query_pool(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_query_pool!(dev_ptr: RawPtr, qp: UInt64)
  return if qp == 0_u64
  trusted(reason: "destroying live VkQueryPool handle") do vksync.destroy_query_pool(dev_ptr, qp, Ffi.null) end
end

pub def reset_query_pool!(dev_ptr: RawPtr, qp: UInt64, first: UInt32, cnt: UInt32)
  return if qp == 0_u64 || cnt == 0_u32
  trusted(reason: "resetting host VkQueryPool via vkResetQueryPool") do vksync.reset_query_pool(dev_ptr, qp, first, cnt) end
end

# Bounded query readback: NEVER passes unbounded VK_QUERY_RESULT_WAIT_BIT into NVIDIA driver
# (which blocks forever if a query was never ended), polling up to 25ms when WAIT_BIT is set.
pub def get_query_pool_results_bounded!(dev_ptr: RawPtr, qp: UInt64, first: UInt32, cnt: UInt32, data_sz: UInt64, stride: UInt64, flags: UInt32) -> (Int32, Array[UInt8])
  return (abi.VK_ERROR_UNKNOWN, Array[UInt8].new) if data_sz == 0_u64 || data_sz > 1_048_576_u64
  mut out = Array[UInt8].filled(data_sz, 0_u8)
  wants_wait = (flags & abi.VK_QUERY_RESULT_WAIT_BIT) != 0_u32
  poll_flags = flags & (0xFFFF_FFFF_u32 ^ abi.VK_QUERY_RESULT_WAIT_BIT)
  mut rc = trusted(reason: "polling VkQueryPool results without unbounded WAIT_BIT") do
    vksync.get_query_pool_results(dev_ptr, qp, first, cnt, data_sz, out.as_mut_ptr, stride, poll_flags)
  end
  if wants_wait && rc == abi.VK_NOT_READY
    deadline = time.monotonic_ns + abi.VK_HOST_WAIT_SLICE_NS.to_int
    while rc == abi.VK_NOT_READY && time.monotonic_ns < deadline
      time.sleep_ms(1)
      rc = trusted(reason: "bounded retry polling VkQueryPool results") do
        vksync.get_query_pool_results(dev_ptr, qp, first, cnt, data_sz, out.as_mut_ptr, stride, poll_flags)
      end
    end
  end
  (rc, take out)
end

# ============================================================================
# 3. Queue Submission & Idle Waits
# ============================================================================

def pack_sem_submit_infos(entries: Array[abi.VkSemSubmitEntry]) -> Array[UInt8]
  n = entries.size.to_u64
  mut buf = Array[UInt8].filled(if n == 0_u64 then 48_u64 else n * 48_u64 end, 0_u8)
  for i in 0_u64...n
    off = i.to_int * 48
    abi.put_u32!(mut buf, off, abi.VK_STYPE_SEMAPHORE_SUBMIT_INFO)
    abi.put_u64!(mut buf, off + 16, entries[i].semaphore)
    abi.put_u64!(mut buf, off + 24, entries[i].value)
    sm = entries[i].stage_mask
    abi.put_u64!(mut buf, off + 32, if sm == 0_u64 then abi.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.to_u64 else sm end)
  end
  buf
end

pub def submit_cbs_with_semaphores_on_queue_raw!(
  api_version: UInt32,
  q_ptr: RawPtr,
  cbs: Array[UInt64],
  waits: Array[abi.VkSemSubmitEntry],
  signals: Array[abi.VkSemSubmitEntry],
  fence: UInt64
) -> Int32
  cnt = cbs.size.to_u32
  w_cnt = waits.size.to_u32
  s_cnt = signals.size.to_u32
  if cnt == 0_u32 && w_cnt == 0_u32 && s_cnt == 0_u32
    return abi.VK_SUCCESS if fence == 0_u64
    if api_version >= gpu.VK_API_VERSION_1_3
      mut si2_empty = Array[UInt8].filled(64_u64, 0_u8)
      abi.put_u32!(mut si2_empty, abi.VK_OFF_STYPE, abi.VK_STYPE_SUBMIT_INFO_2)
      return trusted(reason: "queue-order empty VkSubmitInfo2 fence sentinel") do vksync.queue_submit2(q_ptr, 1_u32, si2_empty.as_ptr, fence) end
    else
      mut si_empty = Array[UInt8].filled(72_u64, 0_u8)
      abi.put_u32!(mut si_empty, abi.VK_OFF_STYPE, abi.VK_STYPE_SUBMIT_INFO)
      return trusted(reason: "queue-order empty VkSubmitInfo fence sentinel") do vksync.queue_submit(q_ptr, 1_u32, si_empty.as_ptr, fence) end
    end
  end
  if api_version >= gpu.VK_API_VERSION_1_3
    mut cbsis = Array[UInt8].filled(if cnt == 0_u32 then 32_u64 else cnt.to_u64 * 32_u64 end, 0_u8)
    for i in 0_u32...cnt
      off = i.to_int * 32
      abi.put_u32!(mut cbsis, off, abi.VK_STYPE_COMMAND_BUFFER_SUBMIT_INFO)
      abi.put_u64!(mut cbsis, off + 16, cbs[i.to_u64])
    end
    w_buf = pack_sem_submit_infos(waits)
    s_buf = pack_sem_submit_infos(signals)
    mut si2 = Array[UInt8].filled(64_u64, 0_u8)
    abi.put_u32!(mut si2, abi.VK_OFF_STYPE, abi.VK_STYPE_SUBMIT_INFO_2)
    if w_cnt > 0_u32
      abi.put_u32!(mut si2, 20, w_cnt)
      abi.put_u64!(mut si2, 24, ffi.ptr_to_u64(w_buf.as_ptr))
    end
    if cnt > 0_u32
      abi.put_u32!(mut si2, 32, cnt)
      abi.put_u64!(mut si2, 40, ffi.ptr_to_u64(cbsis.as_ptr))
    end
    if s_cnt > 0_u32
      abi.put_u32!(mut si2, 48, s_cnt)
      abi.put_u64!(mut si2, 56, ffi.ptr_to_u64(s_buf.as_ptr))
    end
    trusted(reason: "submitting batched VkCommandBuffers + wait/signal semaphores via vkQueueSubmit2") do vksync.queue_submit2(q_ptr, 1_u32, si2.as_ptr, fence) end
  else
    mut cbuf = Array[UInt8].filled(if cnt == 0_u32 then 8_u64 else cnt.to_u64 * 8_u64 end, 0_u8)
    for i in 0_u32...cnt
      abi.put_u64!(mut cbuf, i.to_int * 8, cbs[i.to_u64])
    end
    mut si = Array[UInt8].filled(72_u64, 0_u8)
    abi.put_u32!(mut si, abi.VK_OFF_STYPE, abi.VK_STYPE_SUBMIT_INFO)
    abi.put_u32!(mut si, 40, cnt)
    if cnt > 0_u32 then abi.put_u64!(mut si, 48, ffi.ptr_to_u64(cbuf.as_ptr)) end
    trusted(reason: "submitting batched VkCommandBuffers via vkQueueSubmit") do vksync.queue_submit(q_ptr, 1_u32, si.as_ptr, fence) end
  end
end

pub def queue_wait_idle!(q_ptr: RawPtr) -> Int32
  trusted(reason: "waiting for VkQueue idle via vkQueueWaitIdle") do vksync.queue_wait_idle(q_ptr) end
end

pub def device_wait_idle!(dev_ptr: RawPtr) -> Int32
  trusted(reason: "waiting for VkDevice idle via vkDeviceWaitIdle") do vksync.device_wait_idle(dev_ptr) end
end
