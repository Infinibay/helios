//! Live GPU integration tests (probing, COHERENT_SHM compute, graphics, bulk, control API, Wave 1).

mod compute_shm;
mod control_wave1;
mod graphics;
mod hprs_present;
mod session_bulk;

use super::*;
use ash::vk;
use helios_proto::cmd_stream::{
    cmd_op, CmdBeginRenderPassHeader, CmdBindDescriptorSetsHeader, CmdBindPipelineArgs,
    CmdClearValuePod, CmdDispatchArgs, CmdDrawArgs, CmdRect2DPod, CmdStreamWriter, CmdViewportPod,
};
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::cuda::{CudaRpcReq, CudaRpcResp, CUDA_ERROR_NO_DEVICE, CUDA_SUCCESS};
use helios_proto::handle::{HandleType, HeliosHandle};
use helios_proto::opcodes::{self as op, decode_bulk_ref, encode_bulk_ref};
use helios_proto::present::{
    PresentMode, WsiCreateSwapchainReq, WsiCreateSwapchainResp, WsiPresentReq, WsiPresentResp,
};
use helios_proto::vulkan::{
    AllocateDescriptorSetsReq, AllocateMemoryReq, AttachmentDescriptionDesc,
    AttachmentReferenceDesc, BindMemoryBatchReq, BindMemoryEntry, ComputePipelineDesc,
    CreateBufferReq, CreateComputePipelinesReq, CreateDescriptorPoolReq,
    CreateDescriptorSetLayoutReq, CreateDeviceReq, CreateDeviceResp, CreateFenceReq,
    CreateFramebufferReq, CreateGraphicsPipelinesReq, CreateImageViewReq, CreatePipelineLayoutReq,
    CreateRenderPassReq, CreateShaderModuleByHashReq, CreateShaderModuleReq,
    DescriptorBufferInfoDesc, DescriptorPoolSizeDesc, DescriptorSetLayoutBindingDesc,
    GraphicsPipelineDesc, PipelineColorBlendAttachmentDesc, PipelineShaderStageDesc,
    QueueSubmit2Req, ReadMemoryRangeReq, ReadMemoryRangeResp, RegisterShmMemoryReq, ResetFencesReq,
    SubpassDescriptionDesc, UpdateDescriptorSetsReq, WaitForFencesReq, WriteDescriptorSetDesc,
    WriteMemoryRangeReq,
};
use helios_shm::{
    ShmGuestSession, ShmHostSession, ShmLayoutConfig, ShmRegion, FLAG_BULK_REF, FLAG_SYNC_REPLY,
};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// RAII guard ensuring background host threads always stop even if a test assertion panics.
struct StopGuard(Arc<AtomicBool>);
impl Drop for StopGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Minimal valid SPIR-V 1.3 compute shader (`layout(local_size_x = 1) in;`) that reads
/// `buf.data[gl_GlobalInvocationID.x]` from `set=0, binding=0` storage buffer and writes
/// `val * 2u + 7u` back in place! Hand-assembled & verified SPIR-V 1.0 words.
fn compute_double_plus_7_spirv() -> Vec<u8> {
    // IDs:
    // %1 = void
    // %2 = func() -> void
    // %3 = uint (u32)
    // %4 = RuntimeArray<uint>
    // %5 = Struct { RuntimeArray<uint> }  (BufferBlock)
    // %6 = Pointer Uniform %5
    // %7 = Variable %6 Uniform (DescriptorSet 0, Binding 0)
    // %8 = v3uint
    // %9 = Pointer Input %8
    // %10 = Variable %9 Input (BuiltIn GlobalInvocationId)
    // %11 = Constant uint 0
    // %12 = Constant uint 2
    // %13 = Constant uint 7
    // %14 = Pointer Input %3
    // %15 = Pointer Uniform %3
    // %16 = Function main (%2)
    // %17 = Label
    // %18 = AccessChain %14 %10 %11  (&gid.x)
    // %19 = Load %3 %18              (idx)
    // %20 = AccessChain %15 %7 %11 %19 (&buf.data[idx])
    // %21 = Load %3 %20              (val)
    // %22 = IMul %3 %21 %12          (val * 2)
    // %23 = IAdd %3 %22 %13          (val * 2 + 7)
    #[inline]
    fn inst(opcode: u16, words: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + words.len());
        out.push((((1 + words.len()) as u32) << 16) | (opcode as u32));
        out.extend_from_slice(words);
        out
    }

    let mut w: Vec<u32> = vec![
        0x0723_0203, // SPIR-V magic
        0x0001_0000, // SPIR-V 1.0
        0,           // Generator
        24,          // Bound
        0,           // Schema
    ];
    // OpCapability Shader (17, [1])
    w.extend(inst(17, &[1]));
    // OpMemoryModel Logical GLSL450 (14, [0, 1])
    w.extend(inst(14, &[0, 1]));
    // OpEntryPoint GLCompute %16 "main" %10 (15, [5, 16, "main", 10])
    w.extend(inst(15, &[5, 16, u32::from_le_bytes(*b"main"), 0, 10]));
    // OpExecutionMode %16 LocalSize 1 1 1 (16, [16, 17, 1, 1, 1])
    w.extend(inst(16, &[16, 17, 1, 1, 1]));
    // OpDecorate %4 ArrayStride 4 (71, [4, 6, 4])
    w.extend(inst(71, &[4, 6, 4]));
    // OpMemberDecorate %5 0 Offset 0 (72, [5, 0, 35, 0])
    w.extend(inst(72, &[5, 0, 35, 0]));
    // OpDecorate %5 BufferBlock (71, [5, 3])
    w.extend(inst(71, &[5, 3]));
    // OpDecorate %7 DescriptorSet 0 (71, [7, 34, 0])
    w.extend(inst(71, &[7, 34, 0]));
    // OpDecorate %7 Binding 0 (71, [7, 33, 0])
    w.extend(inst(71, &[7, 33, 0]));
    // OpDecorate %10 BuiltIn GlobalInvocationId (71, [10, 11, 28])
    w.extend(inst(71, &[10, 11, 28]));
    // Types
    w.extend(inst(19, &[1])); // OpTypeVoid %1
    w.extend(inst(33, &[2, 1])); // OpTypeFunction %2 %1
    w.extend(inst(21, &[3, 32, 0])); // OpTypeInt %3 32 0
    w.extend(inst(29, &[4, 3])); // OpTypeRuntimeArray %4 %3
    w.extend(inst(30, &[5, 4])); // OpTypeStruct %5 %4
    w.extend(inst(32, &[6, 2, 5])); // OpTypePointer %6 Uniform(2) %5
    w.extend(inst(59, &[6, 7, 2])); // OpVariable %6 %7 Uniform
    w.extend(inst(23, &[8, 3, 3])); // OpTypeVector %8 %3 3
    w.extend(inst(32, &[9, 1, 8])); // OpTypePointer %9 Input(1) %8
    w.extend(inst(59, &[9, 10, 1])); // OpVariable %9 %10 Input
    w.extend(inst(43, &[3, 11, 0])); // OpConstant %3 %11 0
    w.extend(inst(43, &[3, 12, 2])); // OpConstant %3 %12 2
    w.extend(inst(43, &[3, 13, 7])); // OpConstant %3 %13 7
    w.extend(inst(32, &[14, 1, 3])); // OpTypePointer %14 Input(1) %3
    w.extend(inst(32, &[15, 2, 3])); // OpTypePointer %15 Uniform(2) %3
                                     // Function main
    w.extend(inst(54, &[1, 16, 0, 2])); // OpFunction %1 %16 None %2
    w.extend(inst(248, &[17])); // OpLabel %17
    w.extend(inst(65, &[14, 18, 10, 11])); // OpAccessChain %14 %18 %10 %11
    w.extend(inst(61, &[3, 19, 18])); // OpLoad %3 %19 %18
    w.extend(inst(65, &[15, 20, 7, 11, 19])); // OpAccessChain %15 %20 %7 %11 %19
    w.extend(inst(61, &[3, 21, 20])); // OpLoad %3 %21 %20
    w.extend(inst(132, &[3, 22, 21, 12])); // OpIMul %3 %22 %21 %12
    w.extend(inst(128, &[3, 23, 22, 13])); // OpIAdd %3 %23 %22 %13
    w.extend(inst(62, &[20, 23])); // OpStore %20 %23
    w.extend(inst(253, &[])); // OpReturn
    w.extend(inst(56, &[])); // OpFunctionEnd

    let mut bytes = Vec::with_capacity(w.len() * 4);
    for word in w {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

#[test]
fn live_gpu_probe_capabilities_and_bda_policy() {
    let inst = HostVulkanInstance::new().expect("Vulkan loader available on host");
    let gpu = inst.select_gpu(0);
    assert!(!gpu.device_name.is_empty());
    assert!(gpu.api_version >= vk::API_VERSION_1_2);
    assert!(gpu.min_imported_host_pointer_alignment >= 4096);

    // Multi-tenant InProcess MUST disallow BDA; ProcessPerVm allows when host supports it.
    assert!(!gpu.bda_allowed(SandboxMode::InProcess, true));
    assert_eq!(
        gpu.bda_allowed(SandboxMode::ProcessPerVm, true),
        gpu.supports_bda
    );
}
