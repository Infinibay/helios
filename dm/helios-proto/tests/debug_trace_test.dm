# Unit Tests for `helios_proto.debug_trace` (100% pub def coverage)

module HeliosProtoDebugTraceTest

import std.test as test
import std.os as os
import src.opcodes as op
import src.debug_trace as dt

def test_trace_mask_parsing_and_env!
  test.eq!(dt.clamp_trace_mask(0_u32), 0_u32)
  test.eq!(dt.clamp_trace_mask(0xFF_u32), dt.TRACE_ALL)
  test.eq!(dt.trace_enabled?(dt.TRACE_NONE, dt.TRACE_RPC), false)
  test.eq!(dt.trace_enabled?(dt.TRACE_RPC | dt.TRACE_GPU, dt.TRACE_GPU), true)
  test.eq!(dt.trace_enabled?(dt.TRACE_RPC | dt.TRACE_GPU, dt.TRACE_WSI), false)

  test.eq!(dt.parse_debug_mask(""), dt.TRACE_NONE)
  test.eq!(dt.parse_debug_mask("0"), dt.TRACE_NONE)
  test.eq!(dt.parse_debug_mask("off"), dt.TRACE_NONE)
  test.eq!(dt.parse_debug_mask("false"), dt.TRACE_NONE)
  test.eq!(dt.parse_debug_mask("1"), dt.TRACE_ALL)
  test.eq!(dt.parse_debug_mask("all"), dt.TRACE_ALL)
  test.eq!(dt.parse_debug_mask("*"), dt.TRACE_ALL)
  test.eq!(dt.parse_debug_mask("RPC, shm"), dt.TRACE_RPC | dt.TRACE_SHM)
  test.eq!(dt.parse_debug_mask("vk,present"), dt.TRACE_GPU | dt.TRACE_WSI)
  test.eq!(dt.parse_debug_mask("6"), dt.TRACE_SHM | dt.TRACE_GPU)

  os.set_env!("HELIOS_DEBUG", "rpc,gpu")
  test.eq!(dt.debug_mask_from_env, dt.TRACE_RPC | dt.TRACE_GPU)
  os.set_env!("HELIOS_DEBUG", "")
  test.eq!(dt.debug_mask_from_env, dt.TRACE_NONE)
end

def test_human_readable_decoders_and_formatters!
  assert(dt.opcode_name(op.OP_NOP_PAD) == "OP_NOP_PAD")
  assert(dt.opcode_name(op.OP_CTRL_PING) == "OP_CTRL_PING")
  assert(dt.opcode_name(op.OP_VK_QUEUE_SUBMIT2) == "OP_VK_QUEUE_SUBMIT2")
  assert(dt.opcode_name(op.OP_VK_REGISTER_SHM_MEMORY) == "OP_VK_REGISTER_SHM_MEMORY")
  assert(dt.opcode_name(op.OP_WSI_PRESENT) == "OP_WSI_PRESENT")
  assert(dt.opcode_name(op.OP_EVT_DEVICE_LOST) == "OP_EVT_DEVICE_LOST")
  assert(dt.opcode_name(op.OP_CUDA_LAUNCH_KERNEL) == "OP_CUDA_LAUNCH_KERNEL")
  assert(dt.opcode_name(op.OP_CUDA_MEMCPY_HTOD_ASYNC) == "OP_CUDA_MEMCPY_HTOD_ASYNC")
  assert(dt.opcode_name(op.OP_VK_EXPORT_SHARED_SURFACE) == "OP_VK_EXPORT_SHARED_SURFACE")
  assert(dt.opcode_name(op.OP_VK_IMPORT_SHARED_SURFACE) == "OP_VK_IMPORT_SHARED_SURFACE")
  assert(dt.opcode_name(op.OP_VK_SYNC_SHARED_SURFACE) == "OP_VK_SYNC_SHARED_SURFACE")
  assert(dt.opcode_name(op.OP_VK_EXPORT_SHARED_SYNC) == "OP_VK_EXPORT_SHARED_SYNC")
  assert(dt.opcode_name(op.OP_VK_IMPORT_SHARED_SYNC) == "OP_VK_IMPORT_SHARED_SYNC")
  assert(dt.opcode_name(op.OP_WDDM_CREATE_STANDARD_SURFACE) == "OP_WDDM_CREATE_STANDARD_SURFACE")
  assert(dt.opcode_name(op.OP_WDDM_PRESENT_PRIMARY) == "OP_WDDM_PRESENT_PRIMARY")
  assert(dt.opcode_name(op.OP_WDDM_RESET_ENGINE) == "OP_WDDM_RESET_ENGINE")
  assert(dt.opcode_name(0xFFFF_u16) == "OP_UNKNOWN")

  assert(dt.vk_result_name(0_i32) == "VK_SUCCESS")
  assert(dt.vk_result_name(-4_i32) == "VK_ERROR_DEVICE_LOST")
  assert(dt.vk_result_name(-1000072003_i32) == "VK_ERROR_INVALID_EXTERNAL_HANDLE")
  assert(dt.vk_result_name(-99999_i32) == "VK_RESULT_UNKNOWN")

  assert(dt.cu_result_name(0_u32) == "CUDA_SUCCESS")
  assert(dt.cu_result_name(2_u32) == "CUDA_ERROR_OUT_OF_MEMORY")
  assert(dt.cu_result_name(700_u32) == "CUDA_ERROR_ILLEGAL_ADDRESS")
  assert(dt.cu_result_name(12345_u32) == "CUDA_RESULT_UNKNOWN")

  assert(dt.shm_fault_name(dt.SHM_FAULT_OK) == "SHM_OK")
  assert(dt.shm_fault_name(dt.SHM_FAULT_CRC_MISMATCH) == "CRC_MISMATCH")
  assert(dt.shm_fault_name(dt.SHM_FAULT_TIMEOUT) == "SHM_TIMEOUT")
  assert(dt.shm_fault_name(999_i32) == "UNKNOWN_SHM_FAULT")

  e1 = dt.format_rpc_error("helios-vk-icd", 7_u64, op.OP_VK_QUEUE_SUBMIT2, 42_u64, "ring timeout")
  assert(e1.size > 20)
  e2 = dt.format_vk_error("helios-host", 2_u64, "vkQueueSubmit2", -4_i32, "in_flight=3")
  assert(e2.size > 20)
  e3 = dt.format_cuda_error("helios-cuda-icd", 3_u64, "cuLaunchKernel", 700_u32, "grid=1x1x1")
  assert(e3.size > 20)
  e4 = dt.format_shm_error("helios-shm", 0_u32, dt.SHM_FAULT_TIMEOUT, "15s deadline")
  assert(e4.size > 20)

  # Disabled trace paths perform 0 writes / 0 allocs; log_error_line exercised directly
  dt.trace_rpc_line(dt.TRACE_NONE, "test", 1_u64, op.OP_CTRL_PING, 1_u64, "suppressed")
  dt.trace_category_line(dt.TRACE_NONE, dt.TRACE_SHM, "test", "shm", "suppressed")
  dt.log_error_line(e1)
end

def main -> Int32
  test_trace_mask_parsing_and_env!
  test_human_readable_decoders_and_formatters!
  0_i32
end
