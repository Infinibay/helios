# Helios Protocol — Zero-Overhead Debug Tracing & Human-Readable Error Decoders
# Owns:    HELIOS_DEBUG startup bitmask, opcode/VkResult/CUresult/ShmFault decoders, structured error formatting
# Flow:    helios-{host,vk-icd,cuda-icd,guest-agent,ctl} -> helios_proto.debug_trace -> stderr (eputs)
# Failure: pure/total decoders never fail or panic; unknown codes return stable fallback StrView labels
# Debug:   HELIOS_DEBUG=rpc,shm,gpu,wsi | all | 1..15 (parsed once at startup; 0 allocs / ~0 ns when 0)

module HeliosProtoDebugTrace

import std.os as os
import opcodes as op

# ============================================================================
# Startup-Cached Trace Category Bitmask (0 ns hot-path cost when 0)
# ============================================================================

pub const TRACE_NONE: UInt32 = 0_u32
pub const TRACE_RPC: UInt32 = 1_u32
pub const TRACE_SHM: UInt32 = 2_u32
pub const TRACE_GPU: UInt32 = 4_u32
pub const TRACE_WSI: UInt32 = 8_u32
pub const TRACE_ALL: UInt32 = 15_u32

# Canonical integer codes for `shm_fault_name` (usable from any layer without enum coupling).
pub const SHM_FAULT_OK: Int32 = 0_i32
pub const SHM_FAULT_CORRUPT_RING_CURSOR: Int32 = 1_i32
pub const SHM_FAULT_CORRUPT_ARENA_CURSOR: Int32 = 2_i32
pub const SHM_FAULT_MALFORMED_PACKET: Int32 = 3_i32
pub const SHM_FAULT_CRC_MISMATCH: Int32 = 4_i32
pub const SHM_FAULT_INVALID_ARENA_REF: Int32 = 5_i32
pub const SHM_FAULT_PROTOCOL_VIOLATION: Int32 = 6_i32
pub const SHM_FAULT_TIMEOUT: Int32 = 7_i32
pub const SHM_FAULT_PACKET_TOO_LARGE: Int32 = 8_i32
pub const SHM_FAULT_DISCONNECTED: Int32 = 9_i32

# ============================================================================
# Verified Pure Bitmask Helpers
# ============================================================================

pub verified total def clamp_trace_mask(raw: UInt32) -> res: UInt32
  ensures res <= 15_u32
  ensures res == (raw & 15_u32)

  raw & 15_u32
end

pub verified total def trace_enabled?(mask: UInt32, flag: UInt32) -> res: Bool
  ensures res == ((mask & flag) != 0_u32)

  (mask & flag) != 0_u32
end

# ============================================================================
# Startup Environment Parsing (`HELIOS_DEBUG`)
# ============================================================================

def ascii_lower_byte(b: UInt8) -> UInt8
  if b >= 65_u8 && b <= 90_u8 then b + 32_u8 else b end
end

def token_eq_ci?(spec: StrView, start: Int64, stop: Int64, expected: StrView) -> Bool
  n = stop - start
  return false if n != expected.size
  for i in 0...n
    return false if ascii_lower_byte(spec.byte_at(start + i)) != expected.byte_at(i)
  end
  true
end

def parse_decimal_token(spec: StrView, start: Int64, stop: Int64) -> Option[UInt32]
  return None if stop <= start
  mut acc: UInt32 = 0_u32
  for i in start...stop
    b = spec.byte_at(i)
    return None if b < 48_u8 || b > 57_u8
    digit = (b - 48_u8).to_u32
    acc = if acc > 429496728_u32 then 4294967295_u32 else acc * 10_u32 + digit end
  end
  Some(acc)
end

# Parses `HELIOS_DEBUG` value:
#   "" / "0" / "false" / "off"   -> 0 (TRACE_NONE)
#   "1" / "true" / "all" / "*"   -> 15 (TRACE_ALL)
#   "rpc,shm,gpu,wsi"            -> bitwise OR of named flags
#   "2".."15"                    -> numeric bitmask clamped to TRACE_ALL
pub def parse_debug_mask(spec: StrView) -> UInt32
  return TRACE_NONE if spec.empty?
  mut mask: UInt32 = 0_u32
  mut i: Int64 = 0
  n = spec.size
  while i < n
    while i < n && (spec.byte_at(i) == 44_u8 || spec.byte_at(i) == 32_u8 || spec.byte_at(i) == 9_u8)
      i += 1
    end
    start = i
    while i < n && spec.byte_at(i) != 44_u8 && spec.byte_at(i) != 32_u8 && spec.byte_at(i) != 9_u8
      i += 1
    end
    stop = i
    if stop > start
      if token_eq_ci?(spec, start, stop, "all") || token_eq_ci?(spec, start, stop, "true") || token_eq_ci?(spec, start, stop, "*")
        mask = TRACE_ALL
      elsif token_eq_ci?(spec, start, stop, "off") || token_eq_ci?(spec, start, stop, "false") || token_eq_ci?(spec, start, stop, "none")
        # explicit off token contributes 0
      elsif token_eq_ci?(spec, start, stop, "rpc")
        mask = mask | TRACE_RPC
      elsif token_eq_ci?(spec, start, stop, "shm")
        mask = mask | TRACE_SHM
      elsif token_eq_ci?(spec, start, stop, "gpu") || token_eq_ci?(spec, start, stop, "vk") || token_eq_ci?(spec, start, stop, "cuda")
        mask = mask | TRACE_GPU
      elsif token_eq_ci?(spec, start, stop, "wsi") || token_eq_ci?(spec, start, stop, "present")
        mask = mask | TRACE_WSI
      else
        if num = parse_decimal_token(spec, start, stop)
          if num == 1_u32
            mask = TRACE_ALL
          else
            mask = mask | clamp_trace_mask(num)
          end
        end
      end
    end
  end
  clamp_trace_mask(mask)
end

# Reads `HELIOS_DEBUG` once from the process environment (call once at startup and cache!).
pub def debug_mask_from_env -> UInt32
  match os.env("HELIOS_DEBUG")
    when Some(v) then parse_debug_mask(v)
    when None    then TRACE_NONE
  end
end

# ============================================================================
# Human-Readable Protocol & GPU Status Decoders (Zero Heap Allocations)
# ============================================================================

def opcode_name_vk(opcode: UInt16) -> StrView
  if opcode == op.OP_VK_CREATE_INSTANCE then "OP_VK_CREATE_INSTANCE"
  elsif opcode == op.OP_VK_DESTROY_INSTANCE then "OP_VK_DESTROY_INSTANCE"
  elsif opcode == op.OP_VK_GET_FORMAT_PROPS then "OP_VK_GET_FORMAT_PROPS"
  elsif opcode == op.OP_VK_GET_IMAGE_FORMAT_PROPS then "OP_VK_GET_IMAGE_FORMAT_PROPS"
  elsif opcode == op.OP_VK_GET_DESC_SET_LAYOUT_SUPPORT then "OP_VK_GET_DESC_SET_LAYOUT_SUPPORT"
  elsif opcode == op.OP_VK_CREATE_DEVICE then "OP_VK_CREATE_DEVICE"
  elsif opcode == op.OP_VK_DESTROY_DEVICE then "OP_VK_DESTROY_DEVICE"
  elsif opcode == op.OP_VK_ALLOCATE_MEMORY then "OP_VK_ALLOCATE_MEMORY"
  elsif opcode == op.OP_VK_REGISTER_SHM_MEMORY then "OP_VK_REGISTER_SHM_MEMORY"
  elsif opcode == op.OP_VK_FREE_MEMORY then "OP_VK_FREE_MEMORY"
  elsif opcode == op.OP_VK_WRITE_MEMORY_RANGE then "OP_VK_WRITE_MEMORY_RANGE"
  elsif opcode == op.OP_VK_READ_MEMORY_RANGE then "OP_VK_READ_MEMORY_RANGE"
  elsif opcode == op.OP_VK_GET_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS then "OP_VK_GET_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS"
  elsif opcode == op.OP_VK_CREATE_BUFFER then "OP_VK_CREATE_BUFFER"
  elsif opcode == op.OP_VK_DESTROY_BUFFER then "OP_VK_DESTROY_BUFFER"
  elsif opcode == op.OP_VK_GET_BUFFER_MEM_REQS then "OP_VK_GET_BUFFER_MEM_REQS"
  elsif opcode == op.OP_VK_BIND_BUFFER_MEMORY2 then "OP_VK_BIND_BUFFER_MEMORY2"
  elsif opcode == op.OP_VK_GET_BUFFER_DEVICE_ADDRESS then "OP_VK_GET_BUFFER_DEVICE_ADDRESS"
  elsif opcode == op.OP_VK_CREATE_BUFFER_VIEW then "OP_VK_CREATE_BUFFER_VIEW"
  elsif opcode == op.OP_VK_DESTROY_BUFFER_VIEW then "OP_VK_DESTROY_BUFFER_VIEW"
  elsif opcode == op.OP_VK_GET_BUFFER_OPAQUE_CAPTURE_ADDRESS then "OP_VK_GET_BUFFER_OPAQUE_CAPTURE_ADDRESS"
  elsif opcode == op.OP_VK_CREATE_IMAGE then "OP_VK_CREATE_IMAGE"
  elsif opcode == op.OP_VK_DESTROY_IMAGE then "OP_VK_DESTROY_IMAGE"
  elsif opcode == op.OP_VK_GET_IMAGE_MEM_REQS then "OP_VK_GET_IMAGE_MEM_REQS"
  elsif opcode == op.OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT then "OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT"
  elsif opcode == op.OP_VK_BIND_IMAGE_MEMORY2 then "OP_VK_BIND_IMAGE_MEMORY2"
  elsif opcode == op.OP_VK_CREATE_IMAGE_VIEW then "OP_VK_CREATE_IMAGE_VIEW"
  elsif opcode == op.OP_VK_DESTROY_IMAGE_VIEW then "OP_VK_DESTROY_IMAGE_VIEW"
  elsif opcode == op.OP_VK_CREATE_SAMPLER then "OP_VK_CREATE_SAMPLER"
  elsif opcode == op.OP_VK_DESTROY_SAMPLER then "OP_VK_DESTROY_SAMPLER"
  elsif opcode == op.OP_VK_EXPORT_SHARED_SURFACE then "OP_VK_EXPORT_SHARED_SURFACE"
  elsif opcode == op.OP_VK_IMPORT_SHARED_SURFACE then "OP_VK_IMPORT_SHARED_SURFACE"
  elsif opcode == op.OP_VK_SYNC_SHARED_SURFACE then "OP_VK_SYNC_SHARED_SURFACE"
  elsif opcode == op.OP_VK_EXPORT_SHARED_SYNC then "OP_VK_EXPORT_SHARED_SYNC"
  elsif opcode == op.OP_VK_IMPORT_SHARED_SYNC then "OP_VK_IMPORT_SHARED_SYNC"
  elsif opcode == op.OP_VK_CREATE_SHADER_MODULE then "OP_VK_CREATE_SHADER_MODULE"
  elsif opcode == op.OP_VK_CREATE_SHADER_MODULE_BY_HASH then "OP_VK_CREATE_SHADER_MODULE_BY_HASH"
  elsif opcode == op.OP_VK_DESTROY_SHADER_MODULE then "OP_VK_DESTROY_SHADER_MODULE"
  elsif opcode == op.OP_VK_CREATE_DESC_SET_LAYOUT then "OP_VK_CREATE_DESC_SET_LAYOUT"
  elsif opcode == op.OP_VK_DESTROY_DESC_SET_LAYOUT then "OP_VK_DESTROY_DESC_SET_LAYOUT"
  elsif opcode == op.OP_VK_CREATE_DESC_POOL then "OP_VK_CREATE_DESC_POOL"
  elsif opcode == op.OP_VK_DESTROY_DESC_POOL then "OP_VK_DESTROY_DESC_POOL"
  elsif opcode == op.OP_VK_RESET_DESC_POOL then "OP_VK_RESET_DESC_POOL"
  elsif opcode == op.OP_VK_ALLOCATE_DESC_SETS then "OP_VK_ALLOCATE_DESC_SETS"
  elsif opcode == op.OP_VK_FREE_DESC_SETS then "OP_VK_FREE_DESC_SETS"
  elsif opcode == op.OP_VK_UPDATE_DESC_SETS then "OP_VK_UPDATE_DESC_SETS"
  elsif opcode == op.OP_VK_CREATE_PIPELINE_LAYOUT then "OP_VK_CREATE_PIPELINE_LAYOUT"
  elsif opcode == op.OP_VK_DESTROY_PIPELINE_LAYOUT then "OP_VK_DESTROY_PIPELINE_LAYOUT"
  elsif opcode == op.OP_VK_CREATE_PIPELINE_CACHE then "OP_VK_CREATE_PIPELINE_CACHE"
  elsif opcode == op.OP_VK_DESTROY_PIPELINE_CACHE then "OP_VK_DESTROY_PIPELINE_CACHE"
  elsif opcode == op.OP_VK_MERGE_PIPELINE_CACHES then "OP_VK_MERGE_PIPELINE_CACHES"
  elsif opcode == op.OP_VK_GET_PIPELINE_CACHE_DATA then "OP_VK_GET_PIPELINE_CACHE_DATA"
  elsif opcode == op.OP_VK_CREATE_GRAPHICS_PIPELINES then "OP_VK_CREATE_GRAPHICS_PIPELINES"
  elsif opcode == op.OP_VK_CREATE_COMPUTE_PIPELINES then "OP_VK_CREATE_COMPUTE_PIPELINES"
  elsif opcode == op.OP_VK_DESTROY_PIPELINE then "OP_VK_DESTROY_PIPELINE"
  elsif opcode == op.OP_VK_CREATE_RENDER_PASS2 then "OP_VK_CREATE_RENDER_PASS2"
  elsif opcode == op.OP_VK_DESTROY_RENDER_PASS then "OP_VK_DESTROY_RENDER_PASS"
  elsif opcode == op.OP_VK_CREATE_FRAMEBUFFER then "OP_VK_CREATE_FRAMEBUFFER"
  elsif opcode == op.OP_VK_DESTROY_FRAMEBUFFER then "OP_VK_DESTROY_FRAMEBUFFER"
  elsif opcode == op.OP_VK_CREATE_FENCE then "OP_VK_CREATE_FENCE"
  elsif opcode == op.OP_VK_DESTROY_FENCE then "OP_VK_DESTROY_FENCE"
  elsif opcode == op.OP_VK_RESET_FENCES then "OP_VK_RESET_FENCES"
  elsif opcode == op.OP_VK_WAIT_FOR_FENCES then "OP_VK_WAIT_FOR_FENCES"
  elsif opcode == op.OP_VK_GET_FENCE_STATUS then "OP_VK_GET_FENCE_STATUS"
  elsif opcode == op.OP_VK_CREATE_SEMAPHORE then "OP_VK_CREATE_SEMAPHORE"
  elsif opcode == op.OP_VK_DESTROY_SEMAPHORE then "OP_VK_DESTROY_SEMAPHORE"
  elsif opcode == op.OP_VK_SIGNAL_SEMAPHORE then "OP_VK_SIGNAL_SEMAPHORE"
  elsif opcode == op.OP_VK_WAIT_SEMAPHORES then "OP_VK_WAIT_SEMAPHORES"
  elsif opcode == op.OP_VK_GET_SEMAPHORE_COUNTER then "OP_VK_GET_SEMAPHORE_COUNTER"
  elsif opcode == op.OP_VK_CREATE_EVENT then "OP_VK_CREATE_EVENT"
  elsif opcode == op.OP_VK_DESTROY_EVENT then "OP_VK_DESTROY_EVENT"
  elsif opcode == op.OP_VK_SET_EVENT then "OP_VK_SET_EVENT"
  elsif opcode == op.OP_VK_RESET_EVENT then "OP_VK_RESET_EVENT"
  elsif opcode == op.OP_VK_GET_EVENT_STATUS then "OP_VK_GET_EVENT_STATUS"
  elsif opcode == op.OP_VK_CREATE_QUERY_POOL then "OP_VK_CREATE_QUERY_POOL"
  elsif opcode == op.OP_VK_DESTROY_QUERY_POOL then "OP_VK_DESTROY_QUERY_POOL"
  elsif opcode == op.OP_VK_RESET_QUERY_POOL then "OP_VK_RESET_QUERY_POOL"
  elsif opcode == op.OP_VK_GET_QUERY_POOL_RESULTS then "OP_VK_GET_QUERY_POOL_RESULTS"
  elsif opcode == op.OP_VK_QUEUE_SUBMIT2 then "OP_VK_QUEUE_SUBMIT2"
  elsif opcode == op.OP_VK_QUEUE_WAIT_IDLE then "OP_VK_QUEUE_WAIT_IDLE"
  elsif opcode == op.OP_VK_DEVICE_WAIT_IDLE then "OP_VK_DEVICE_WAIT_IDLE"
  elsif opcode >= 0x0220_u16 && opcode <= 0x023F_u16 then "OP_VK_RT_OP"
  else "OP_VK_OTHER"
  end
end

def opcode_name_cuda(opcode: UInt16) -> StrView
  if opcode == op.OP_CUDA_INIT then "OP_CUDA_INIT"
  elsif opcode == op.OP_CUDA_DEVICE_GET_COUNT then "OP_CUDA_DEVICE_GET_COUNT"
  elsif opcode == op.OP_CUDA_DEVICE_GET_NAME then "OP_CUDA_DEVICE_GET_NAME"
  elsif opcode == op.OP_CUDA_DEVICE_TOTAL_MEM then "OP_CUDA_DEVICE_TOTAL_MEM"
  elsif opcode == op.OP_CUDA_DEVICE_GET_ATTRIBUTE then "OP_CUDA_DEVICE_GET_ATTRIBUTE"
  elsif opcode == op.OP_CUDA_CTX_CREATE then "OP_CUDA_CTX_CREATE"
  elsif opcode == op.OP_CUDA_CTX_DESTROY then "OP_CUDA_CTX_DESTROY"
  elsif opcode == op.OP_CUDA_CTX_SYNCHRONIZE then "OP_CUDA_CTX_SYNCHRONIZE"
  elsif opcode == op.OP_CUDA_MEM_ALLOC then "OP_CUDA_MEM_ALLOC"
  elsif opcode == op.OP_CUDA_MEM_FREE then "OP_CUDA_MEM_FREE"
  elsif opcode == op.OP_CUDA_MEMCPY_HTOD then "OP_CUDA_MEMCPY_HTOD"
  elsif opcode == op.OP_CUDA_MEMCPY_DTOH then "OP_CUDA_MEMCPY_DTOH"
  elsif opcode == op.OP_CUDA_MEMCPY_DTOD then "OP_CUDA_MEMCPY_DTOD"
  elsif opcode == op.OP_CUDA_MEMSET_D8 then "OP_CUDA_MEMSET_D8"
  elsif opcode == op.OP_CUDA_MEMSET_D32 then "OP_CUDA_MEMSET_D32"
  elsif opcode == op.OP_CUDA_MODULE_LOAD_DATA then "OP_CUDA_MODULE_LOAD_DATA"
  elsif opcode == op.OP_CUDA_MODULE_UNLOAD then "OP_CUDA_MODULE_UNLOAD"
  elsif opcode == op.OP_CUDA_MODULE_GET_FUNCTION then "OP_CUDA_MODULE_GET_FUNCTION"
  elsif opcode == op.OP_CUDA_LAUNCH_KERNEL then "OP_CUDA_LAUNCH_KERNEL"
  elsif opcode == op.OP_CUDA_STREAM_CREATE then "OP_CUDA_STREAM_CREATE"
  elsif opcode == op.OP_CUDA_STREAM_DESTROY then "OP_CUDA_STREAM_DESTROY"
  elsif opcode == op.OP_CUDA_STREAM_SYNCHRONIZE then "OP_CUDA_STREAM_SYNCHRONIZE"
  elsif opcode == op.OP_CUDA_EVENT_CREATE then "OP_CUDA_EVENT_CREATE"
  elsif opcode == op.OP_CUDA_EVENT_DESTROY then "OP_CUDA_EVENT_DESTROY"
  elsif opcode == op.OP_CUDA_EVENT_RECORD then "OP_CUDA_EVENT_RECORD"
  elsif opcode == op.OP_CUDA_EVENT_SYNCHRONIZE then "OP_CUDA_EVENT_SYNCHRONIZE"
  elsif opcode == op.OP_CUDA_MEM_GET_INFO then "OP_CUDA_MEM_GET_INFO"
  elsif opcode == op.OP_CUDA_DEVICE_GET_UUID then "OP_CUDA_DEVICE_GET_UUID"
  elsif opcode == op.OP_CUDA_DEVICE_GET_PCI_BUS_ID then "OP_CUDA_DEVICE_GET_PCI_BUS_ID"
  elsif opcode == op.OP_CUDA_STREAM_WAIT_EVENT then "OP_CUDA_STREAM_WAIT_EVENT"
  elsif opcode == op.OP_CUDA_STREAM_QUERY then "OP_CUDA_STREAM_QUERY"
  elsif opcode == op.OP_CUDA_EVENT_QUERY then "OP_CUDA_EVENT_QUERY"
  elsif opcode == op.OP_CUDA_EVENT_ELAPSED_TIME then "OP_CUDA_EVENT_ELAPSED_TIME"
  elsif opcode == op.OP_CUDA_CTX_GET_LIMIT then "OP_CUDA_CTX_GET_LIMIT"
  elsif opcode == op.OP_CUDA_CTX_SET_LIMIT then "OP_CUDA_CTX_SET_LIMIT"
  elsif opcode == op.OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE then "OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE"
  elsif opcode == op.OP_CUDA_MEMCPY_HTOD_ASYNC then "OP_CUDA_MEMCPY_HTOD_ASYNC"
  elsif opcode == op.OP_CUDA_MEMCPY_DTOH_ASYNC then "OP_CUDA_MEMCPY_DTOH_ASYNC"
  elsif opcode == op.OP_CUDA_MEMCPY_DTOD_ASYNC then "OP_CUDA_MEMCPY_DTOD_ASYNC"
  elsif opcode == op.OP_CUDA_FUNC_GET_PARAM_INFO then "OP_CUDA_FUNC_GET_PARAM_INFO"
  else "OP_CUDA_UNKNOWN"
  end
end

pub def opcode_name(opcode: UInt16) -> StrView
  if opcode == op.OP_NOP_PAD then "OP_NOP_PAD"
  elsif opcode == op.OP_CTRL_AUTH_HELLO then "OP_CTRL_AUTH_HELLO"
  elsif opcode == op.OP_CTRL_AUTH_ACK then "OP_CTRL_AUTH_ACK"
  elsif opcode == op.OP_CTRL_PING then "OP_CTRL_PING"
  elsif opcode == op.OP_CTRL_CREATE_CONTEXT then "OP_CTRL_CREATE_CONTEXT"
  elsif opcode == op.OP_CTRL_DESTROY_CONTEXT then "OP_CTRL_DESTROY_CONTEXT"
  elsif opcode == op.OP_CTRL_WAIT_QUEUE_SEQ then "OP_CTRL_WAIT_QUEUE_SEQ"
  elsif opcode == op.OP_CTRL_SHUTDOWN then "OP_CTRL_SHUTDOWN"
  elsif opcode >= 0x0100_u16 && opcode <= 0x023F_u16 then opcode_name_vk(opcode)
  elsif opcode == op.OP_WSI_CREATE_SWAPCHAIN then "OP_WSI_CREATE_SWAPCHAIN"
  elsif opcode == op.OP_WSI_DESTROY_SWAPCHAIN then "OP_WSI_DESTROY_SWAPCHAIN"
  elsif opcode == op.OP_WSI_ACQUIRE_SYNC then "OP_WSI_ACQUIRE_SYNC"
  elsif opcode == op.OP_WSI_PRESENT then "OP_WSI_PRESENT"
  elsif opcode == op.OP_WSI_WAIT_FOR_PRESENT then "OP_WSI_WAIT_FOR_PRESENT"
  elsif opcode == op.OP_WSI_SET_CURSOR then "OP_WSI_SET_CURSOR"
  elsif opcode == op.OP_EVT_VRAM_PRESSURE then "OP_EVT_VRAM_PRESSURE"
  elsif opcode == op.OP_EVT_VRAM_PRESSURE_ACK then "OP_EVT_VRAM_PRESSURE_ACK"
  elsif opcode == op.OP_EVT_PRESENT_COMPLETE then "OP_EVT_PRESENT_COMPLETE"
  elsif opcode == op.OP_EVT_ASYNC_ERROR then "OP_EVT_ASYNC_ERROR"
  elsif opcode == op.OP_EVT_DEVICE_LOST then "OP_EVT_DEVICE_LOST"
  elsif opcode >= op.OP_CUDA_RANGE_START && opcode <= op.OP_CUDA_RANGE_END then opcode_name_cuda(opcode)
  elsif opcode == op.OP_WDDM_CREATE_STANDARD_SURFACE then "OP_WDDM_CREATE_STANDARD_SURFACE"
  elsif opcode == op.OP_WDDM_PIN_SHARED_SURFACE then "OP_WDDM_PIN_SHARED_SURFACE"
  elsif opcode == op.OP_WDDM_RELEASE_SHARED_SURFACE then "OP_WDDM_RELEASE_SHARED_SURFACE"
  elsif opcode == op.OP_WDDM_SET_SCANOUT_MODE then "OP_WDDM_SET_SCANOUT_MODE"
  elsif opcode == op.OP_WDDM_PRESENT_PRIMARY then "OP_WDDM_PRESENT_PRIMARY"
  elsif opcode == op.OP_WDDM_SUBMIT_DMA_BATCH then "OP_WDDM_SUBMIT_DMA_BATCH"
  elsif opcode == op.OP_WDDM_SIGNAL_FENCE then "OP_WDDM_SIGNAL_FENCE"
  elsif opcode == op.OP_WDDM_PREEMPT_ENGINE then "OP_WDDM_PREEMPT_ENGINE"
  elsif opcode == op.OP_WDDM_RESET_ENGINE then "OP_WDDM_RESET_ENGINE"
  else "OP_UNKNOWN"
  end
end

pub def vk_result_name(rc: Int32) -> StrView
  if rc == 0_i32 then "VK_SUCCESS"
  elsif rc == 1_i32 then "VK_NOT_READY"
  elsif rc == 2_i32 then "VK_TIMEOUT"
  elsif rc == 3_i32 then "VK_EVENT_SET"
  elsif rc == 4_i32 then "VK_EVENT_RESET"
  elsif rc == 5_i32 then "VK_INCOMPLETE"
  elsif rc == 1000001003_i32 then "VK_SUBOPTIMAL_KHR"
  elsif rc == -1_i32 then "VK_ERROR_OUT_OF_HOST_MEMORY"
  elsif rc == -2_i32 then "VK_ERROR_OUT_OF_DEVICE_MEMORY"
  elsif rc == -3_i32 then "VK_ERROR_INITIALIZATION_FAILED"
  elsif rc == -4_i32 then "VK_ERROR_DEVICE_LOST"
  elsif rc == -5_i32 then "VK_ERROR_MEMORY_MAP_FAILED"
  elsif rc == -6_i32 then "VK_ERROR_LAYER_NOT_PRESENT"
  elsif rc == -7_i32 then "VK_ERROR_EXTENSION_NOT_PRESENT"
  elsif rc == -8_i32 then "VK_ERROR_FEATURE_NOT_PRESENT"
  elsif rc == -9_i32 then "VK_ERROR_INCOMPATIBLE_DRIVER"
  elsif rc == -10_i32 then "VK_ERROR_TOO_MANY_OBJECTS"
  elsif rc == -11_i32 then "VK_ERROR_FORMAT_NOT_SUPPORTED"
  elsif rc == -12_i32 then "VK_ERROR_FRAGMENTED_POOL"
  elsif rc == -13_i32 then "VK_ERROR_UNKNOWN"
  elsif rc == -1000069000_i32 then "VK_ERROR_OUT_OF_POOL_MEMORY"
  elsif rc == -1000072003_i32 then "VK_ERROR_INVALID_EXTERNAL_HANDLE"
  elsif rc == -1000000000_i32 then "VK_ERROR_SURFACE_LOST_KHR"
  elsif rc == -1000001004_i32 then "VK_ERROR_OUT_OF_DATE_KHR"
  else "VK_RESULT_UNKNOWN"
  end
end

pub def cu_result_name(rc: UInt32) -> StrView
  if rc == 0_u32 then "CUDA_SUCCESS"
  elsif rc == 1_u32 then "CUDA_ERROR_INVALID_VALUE"
  elsif rc == 2_u32 then "CUDA_ERROR_OUT_OF_MEMORY"
  elsif rc == 3_u32 then "CUDA_ERROR_NOT_INITIALIZED"
  elsif rc == 4_u32 then "CUDA_ERROR_DEINITIALIZED"
  elsif rc == 100_u32 then "CUDA_ERROR_NO_DEVICE"
  elsif rc == 101_u32 then "CUDA_ERROR_INVALID_DEVICE"
  elsif rc == 200_u32 then "CUDA_ERROR_INVALID_IMAGE"
  elsif rc == 201_u32 then "CUDA_ERROR_INVALID_CONTEXT"
  elsif rc == 205_u32 then "CUDA_ERROR_MAP_FAILED"
  elsif rc == 206_u32 then "CUDA_ERROR_UNMAP_FAILED"
  elsif rc == 209_u32 then "CUDA_ERROR_NO_BINARY_FOR_GPU"
  elsif rc == 301_u32 then "CUDA_ERROR_FILE_NOT_FOUND"
  elsif rc == 400_u32 then "CUDA_ERROR_INVALID_HANDLE"
  elsif rc == 500_u32 then "CUDA_ERROR_NOT_FOUND"
  elsif rc == 600_u32 then "CUDA_ERROR_NOT_READY"
  elsif rc == 700_u32 then "CUDA_ERROR_ILLEGAL_ADDRESS"
  elsif rc == 701_u32 then "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES"
  elsif rc == 702_u32 then "CUDA_ERROR_LAUNCH_TIMEOUT"
  elsif rc == 719_u32 then "CUDA_ERROR_LAUNCH_FAILED"
  elsif rc == 801_u32 then "CUDA_ERROR_NOT_SUPPORTED"
  elsif rc == 999_u32 then "CUDA_ERROR_UNKNOWN"
  else "CUDA_RESULT_UNKNOWN"
  end
end

pub def shm_fault_name(code: Int32) -> StrView
  if code == SHM_FAULT_OK then "SHM_OK"
  elsif code == SHM_FAULT_CORRUPT_RING_CURSOR then "CORRUPT_RING_CURSOR"
  elsif code == SHM_FAULT_CORRUPT_ARENA_CURSOR then "CORRUPT_ARENA_CURSOR"
  elsif code == SHM_FAULT_MALFORMED_PACKET then "MALFORMED_PACKET"
  elsif code == SHM_FAULT_CRC_MISMATCH then "CRC_MISMATCH"
  elsif code == SHM_FAULT_INVALID_ARENA_REF then "INVALID_ARENA_REF"
  elsif code == SHM_FAULT_PROTOCOL_VIOLATION then "PROTOCOL_VIOLATION"
  elsif code == SHM_FAULT_TIMEOUT then "SHM_TIMEOUT"
  elsif code == SHM_FAULT_PACKET_TOO_LARGE then "PACKET_TOO_LARGE"
  elsif code == SHM_FAULT_DISCONNECTED then "SHM_DISCONNECTED"
  else "UNKNOWN_SHM_FAULT"
  end
end

# ============================================================================
# Actionable Structured Error & Trace Log Formatters
# ============================================================================

pub def format_rpc_error(
  component: StrView,
  ctx_id: UInt64,
  opcode: UInt16,
  seq: UInt64,
  detail: StrView
) -> String
  op_nm = opcode_name(opcode)
  "[ERROR] #{component} [ctx=#{ctx_id} op=#{op_nm}(#{opcode}) seq=#{seq}]: #{detail}"
end

pub def format_vk_error(
  component: StrView,
  ctx_id: UInt64,
  op_label: StrView,
  rc: Int32,
  detail: StrView
) -> String
  rc_nm = vk_result_name(rc)
  "[ERROR] #{component} [ctx=#{ctx_id} vk=#{op_label}]: rc=#{rc} (#{rc_nm}) #{detail}"
end

pub def format_cuda_error(
  component: StrView,
  ctx_id: UInt64,
  op_label: StrView,
  rc: UInt32,
  detail: StrView
) -> String
  rc_nm = cu_result_name(rc)
  "[ERROR] #{component} [ctx=#{ctx_id} cu=#{op_label}]: rc=#{rc} (#{rc_nm}) #{detail}"
end

pub def format_shm_error(
  component: StrView,
  queue_id: UInt32,
  fault_code: Int32,
  detail: StrView
) -> String
  fnm = shm_fault_name(fault_code)
  "[ERROR] #{component} [q=#{queue_id} shm=#{fnm}(#{fault_code})]: #{detail}"
end

pub def log_error_line(line: StrView)
  eputs(line)
end

pub def trace_rpc_line(
  mask: UInt32,
  component: StrView,
  ctx_id: UInt64,
  opcode: UInt16,
  seq: UInt64,
  detail: StrView
)
  return if !trace_enabled?(mask, TRACE_RPC)
  op_nm = opcode_name(opcode)
  eputs("[TRACE] #{component} [ctx=#{ctx_id} op=#{op_nm}(#{opcode}) seq=#{seq}]: #{detail}")
end

pub def trace_category_line(
  mask: UInt32,
  flag: UInt32,
  component: StrView,
  stage: StrView,
  detail: StrView
)
  return if !trace_enabled?(mask, flag)
  eputs("[TRACE] #{component} [#{stage}]: #{detail}")
end
