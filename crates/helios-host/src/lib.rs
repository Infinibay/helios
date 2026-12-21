//! Out-of-process multi-VM Vulkan 1.3 execution daemon & runtime (`helios-host`).
//!
//! Strictly implements Helios Specs 03, 04, and 05:
//! - Multi-vendor `HostGpuCapabilities` (NVIDIA, AMD, Intel, CPU)
//! - Bounded chunked `GenSlab<T>` with canonical caps & `SlotState::Poisoned`
//! - Dynamic `16..=64 MiB` `COHERENT_SHM` super-slab importer (`VK_EXT_external_memory_host`)
//! - Zero-allocation `HCMD` command stream replay (`ReplayScratch`) & 22-stage teardown
//! - Unified `HeliosVramLedger` + work-conserving `DrrScheduler` + BLAKE3 `SpirvCas`/`PipelineCas`
//! - WSI / Zero-Copy Present (`HPRS` + `ReadbackShm` + `ReadbackStream`)
//! - Multi-threaded SHM, `AF_VSOCK`, and TCP/TLS 1.3 server with `SandboxMode` isolation

pub mod cache;
pub mod capabilities;
pub mod coherent_shm;
pub mod control_api;
pub mod cuda;
pub mod device;
mod device_objects;
mod device_replay;
pub mod present;
pub mod scheduler;
pub mod server;
pub mod slab;
pub mod vram_ledger;

pub use cache::{blake3_hash, DriverCachePartition, PipelineCas, SpirvCas};
pub use capabilities::{GpuVendor, HostGpuCapabilities, HostVulkanInstance, SandboxMode};
pub use coherent_shm::{compute_super_slab_geometry, CoherentShmImporter};
pub use control_api::{spawn_control_api_server, VmRegistry};
pub use cuda::CudaSessionDispatcher;
pub use device::{partition_for_caps, DispatchOutcome, VmVkDevice};
pub use present::PresentIpcClient;
pub use scheduler::{AdmitDecision, DrrScheduler, DEFAULT_QUANTUM_NS};
pub use server::{
    create_shm_host_session, run_shm_session, run_stream_connection, HostConfig, HostServices,
    VmSession,
};
pub use slab::{GenSlab, SlabError};
pub use vram_ledger::{HeliosVramLedger, VmVramSnapshot, VramError};

#[cfg(test)]
mod live_gpu_tests {
    use super::*;
    use ash::vk;
    use helios_proto::cmd_stream::{
        cmd_op, CmdBeginRenderPassHeader, CmdBindDescriptorSetsHeader, CmdBindPipelineArgs,
        CmdClearValuePod, CmdDispatchArgs, CmdDrawArgs, CmdRect2DPod, CmdStreamWriter,
        CmdViewportPod,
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
        CreateFramebufferReq, CreateGraphicsPipelinesReq, CreateImageViewReq,
        CreatePipelineLayoutReq, CreateRenderPassReq, CreateShaderModuleByHashReq,
        CreateShaderModuleReq, DescriptorBufferInfoDesc, DescriptorPoolSizeDesc,
        DescriptorSetLayoutBindingDesc, GraphicsPipelineDesc, PipelineColorBlendAttachmentDesc,
        PipelineShaderStageDesc, QueueSubmit2Req, ReadMemoryRangeReq, ReadMemoryRangeResp,
        RegisterShmMemoryReq, ResetFencesReq, SubpassDescriptionDesc, UpdateDescriptorSetsReq,
        WaitForFencesReq, WriteDescriptorSetDesc, WriteMemoryRangeReq,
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

    #[test]
    fn live_gpu_coherent_shm_zero_copy_compute_and_fence_epoch_and_readback_shm() {
        let vk_inst = Arc::new(HostVulkanInstance::new().expect("Vulkan host"));
        let gpu = vk_inst.select_gpu(0);
        let shm_size = 64 * 1024 * 1024u64; // Canonical 64 MiB min SHM (~36 MiB coherent heap -> 1x32 MiB super-slab!)

        #[cfg(target_os = "linux")]
        let region = ShmRegion::create_memfd("helios-host-live-test", shm_size).unwrap();
        #[cfg(not(target_os = "linux"))]
        let region = ShmRegion::create_anonymous(shm_size).unwrap();

        let cfg = ShmLayoutConfig {
            total_shm_size: shm_size,
            queue_count: 1,
            ..ShmLayoutConfig::default()
        };
        let shm_host = ShmHostSession::init(region.clone(), cfg).unwrap();
        let (heap_ptr, heap_off, heap_len) = shm_host.coherent_heap_raw().expect("non-empty heap");
        assert!(heap_len >= 32 * 1024 * 1024);

        let vram_ledger = Arc::new(HeliosVramLedger::new(gpu.device_local_vram_bytes));
        vram_ledger.register_vm("live-test", 2 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
        let scheduler = Arc::new(DrrScheduler::new(DEFAULT_QUANTUM_NS));
        scheduler.register_vm("live-test", 1);
        let spirv_cas = Arc::new(SpirvCas::new(16 * 1024 * 1024));
        let pipeline_cas = Arc::new(PipelineCas::new(&partition_for_caps(gpu), None, 16 * 1024 * 1024));

        let mut dev = VmVkDevice::new(
            "live-test",
            1,
            Arc::clone(&vk_inst),
            0,
            SandboxMode::ProcessPerVm,
            false,
            true,
            Arc::clone(&vram_ledger),
            Arc::clone(&scheduler),
            Arc::clone(&spirv_cas),
            Arc::clone(&pipeline_cas),
            PresentIpcClient::connect_optional(None),
            Some((region.clone(), heap_off, heap_len as u64)),
        )
        .expect("VmVkDevice creation failed");

        let resp = dev.create_device_response();
        assert_eq!(resp.vk_result, 0);
        assert!(
            resp.coherent_shm_active,
            "COHERENT_SHM expected active on RTX A5000 / llvmpipe host"
        );
        assert_eq!(resp.super_slab_size, 32 * 1024 * 1024);
        assert_eq!(resp.super_slab_count, 1);

        // 1. Register a 4 KiB COHERENT_SHM memory slice + lazy VkBuffer (0 RTT fire-and-forget!).
        let mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        let buf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 0);
        let mut w = BinWriter::new();
        RegisterShmMemoryReq {
            memory_handle: mem_h,
            super_slab_id: 0,
            slab_offset: 0,
            size: 4096,
        }
        .encode(&mut w);
        dev.dispatch_packet(
            op::OP_VK_REGISTER_SHM_MEMORY,
            0,
            1,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );

        let mut w = BinWriter::new();
        CreateBufferReq {
            buffer_handle: buf_h,
            flags: 0,
            size: 4096,
            usage: (vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
                .as_raw(),
            sharing_mode: 0,
            queue_family_indices: Vec::new(),
        }
        .encode(&mut w);
        dev.dispatch_packet(
            op::OP_VK_CREATE_BUFFER,
            0,
            2,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );

        let mut w = BinWriter::new();
        BindMemoryBatchReq {
            binds: vec![BindMemoryEntry {
                resource_handle: buf_h,
                memory_handle: mem_h,
                memory_offset: 0,
            }],
        }
        .encode(&mut w)
        .unwrap();
        dev.dispatch_packet(
            op::OP_VK_BIND_BUFFER_MEMORY2,
            0,
            3,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );

        // 2. Write input u32s DIRECTLY into guest-mapped COHERENT_SHM (ZERO FlushMemory RPCs!).
        // SAFETY: `heap_ptr` points to the 32 MiB SHM heap owned by `region`, 4096-byte aligned.
        let shm_u32 = unsafe { std::slice::from_raw_parts_mut(heap_ptr.cast::<u32>(), 64) };
        for (i, slot) in shm_u32.iter_mut().enumerate() {
            *slot = i as u32;
        }
        std::sync::atomic::fence(Ordering::SeqCst);

        // 3. Upload compute SPIR-V shader (BLAKE3 validated + cached) & create pipeline via REAL Vulkan 1.3 RPCs!
        let spirv = compute_double_plus_7_spirv();
        let digest = blake3_hash(&spirv);
        let sh_h = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 0);
        let mut w = BinWriter::new();
        CreateShaderModuleReq {
            shader_handle: sh_h,
            blake3_hash: digest,
            spirv_bytes: spirv,
        }
        .encode(&mut w)
        .unwrap();
        let sh_out = dev.dispatch_packet(
            op::OP_VK_CREATE_SHADER_MODULE,
            FLAG_SYNC_REPLY,
            4,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        assert_eq!(sh_out.reply.unwrap().0, 0);

        // Verify OP_VK_CREATE_SHADER_MODULE_BY_HASH hits SpirvCas cleanly!
        let sh_h2 = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 1);
        let mut w = BinWriter::new();
        CreateShaderModuleByHashReq {
            shader_handle: sh_h2,
            blake3_hash: digest,
        }
        .encode(&mut w);
        let sh2_out = dev.dispatch_packet(
            op::OP_VK_CREATE_SHADER_MODULE_BY_HASH,
            FLAG_SYNC_REPLY,
            40,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        assert_eq!(sh2_out.reply.unwrap().0, 0);

        let dsl_h = HeliosHandle::pack(HandleType::DescriptorSetLayout, 1, 1, 0);
        let pl_h = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 0);
        let pipe_h = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 0);
        let dp_h = HeliosHandle::pack(HandleType::DescriptorPool, 1, 1, 0);
        let ds_h = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 0);

        let mut w = BinWriter::new();
        CreateDescriptorSetLayoutReq {
            layout_handle: dsl_h,
            flags: 0,
            bindings: vec![DescriptorSetLayoutBindingDesc {
                binding: 0,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER.as_raw(),
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE.as_raw(),
                binding_flags: 0,
                immutable_samplers: vec![],
            }],
            mutable_descriptor_type_lists: vec![],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_DESC_SET_LAYOUT,
                FLAG_SYNC_REPLY,
                41,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );

        let mut w = BinWriter::new();
        CreatePipelineLayoutReq {
            layout_handle: pl_h,
            flags: 0,
            set_layouts: vec![dsl_h],
            push_constant_ranges: vec![],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_PIPELINE_LAYOUT,
                FLAG_SYNC_REPLY,
                42,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );

        let mut w = BinWriter::new();
        CreateComputePipelinesReq {
            pipeline_cache: HeliosHandle::NULL,
            pipelines: vec![ComputePipelineDesc {
                pipeline_handle: pipe_h,
                flags: 0,
                stage: PipelineShaderStageDesc {
                    flags: 0,
                    stage: vk::ShaderStageFlags::COMPUTE.as_raw(),
                    module: sh_h2,
                    entry_name: "main".to_owned(),
                    spec_map_entries: vec![],
                    spec_data: vec![],
                },
                layout: pl_h,
            }],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_COMPUTE_PIPELINES,
                FLAG_SYNC_REPLY,
                43,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );

        let mut w = BinWriter::new();
        CreateDescriptorPoolReq {
            pool_handle: dp_h,
            flags: 0,
            max_sets: 4,
            pool_sizes: vec![DescriptorPoolSizeDesc {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER.as_raw(),
                descriptor_count: 4,
            }],
            mutable_descriptor_type_lists: vec![],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_DESC_POOL,
                FLAG_SYNC_REPLY,
                44,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );

        let mut w = BinWriter::new();
        AllocateDescriptorSetsReq {
            pool_handle: dp_h,
            set_handles: vec![ds_h],
            set_layouts: vec![dsl_h],
            variable_descriptor_counts: vec![],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_ALLOCATE_DESC_SETS,
                FLAG_SYNC_REPLY,
                45,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );

        let mut w = BinWriter::new();
        UpdateDescriptorSetsReq {
            writes: vec![WriteDescriptorSetDesc {
                dst_set: ds_h,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER.as_raw(),
                image_infos: vec![],
                buffer_infos: vec![DescriptorBufferInfoDesc {
                    buffer: buf_h,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                }],
                texel_buffer_views: vec![],
                inline_uniform_block: vec![],
            }],
            copies: vec![],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_UPDATE_DESC_SETS,
                FLAG_SYNC_REPLY,
                46,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );

        // 4. Create fence bound to HostStatusBlock.sync_slots[5] and test monotonic fence_epoch = 2!
        let fence_h = HeliosHandle::pack(HandleType::Fence, 1, 1, 0);
        let mut w = BinWriter::new();
        CreateFenceReq {
            fence_handle: fence_h,
            signaled: true,
            sync_slot_idx: 5,
        }
        .encode(&mut w);
        dev.dispatch_packet(
            op::OP_VK_CREATE_FENCE,
            0,
            5,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        assert_eq!(region.status_block().read_sync_slot(5), Some(1));

        // Reset fence (guest advances expected_epoch 1 -> 2; slot still reads 1 so NO ABA!).
        let mut w = BinWriter::new();
        ResetFencesReq {
            fences: vec![fence_h],
        }
        .encode(&mut w)
        .unwrap();
        dev.dispatch_packet(
            op::OP_VK_RESET_FENCES,
            0,
            6,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        assert_eq!(region.status_block().read_sync_slot(5), Some(1));

        // 5. Record HCMD compute dispatch (64 invocations) and submit fire-and-forget with fence_epoch = 2!
        let mut cw = CmdStreamWriter::new(0);
        cw.push_pod(
            cmd_op::BIND_PIPELINE,
            0,
            &CmdBindPipelineArgs {
                pipeline: pipe_h,
                bind_point: vk::PipelineBindPoint::COMPUTE.as_raw() as u32,
                _pad: 0,
            },
        );
        cw.push_record_with(cmd_op::BIND_DESCRIPTOR_SETS, 0, |rec| {
            rec.write_pod(&CmdBindDescriptorSetsHeader {
                layout: pl_h,
                bind_point: vk::PipelineBindPoint::COMPUTE.as_raw() as u32,
                first_set: 0,
            });
            rec.write_pod_slice(&[ds_h]);
            rec.write_pod_slice::<u32>(&[]);
        });
        cw.push_pod(
            cmd_op::DISPATCH,
            0,
            &CmdDispatchArgs {
                group_count_x: 64,
                group_count_y: 1,
                group_count_z: 1,
                _pad: 0,
            },
        );
        let hcmd = cw.finish().to_vec();

        let mut w = BinWriter::new();
        QueueSubmit2Req {
            queue_family_index: dev.primary_queue_family(),
            queue_index: 0,
            fence_handle: fence_h,
            fence_signal_epoch: 2,
            wait_semaphores: vec![],
            signal_semaphores: vec![],
            cmd_streams: vec![hcmd],
        }
        .encode(&mut w)
        .unwrap();
        dev.dispatch_packet(
            op::OP_VK_QUEUE_SUBMIT2,
            0,
            7,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );

        // Wait on fence (or already signaled in sync_slots[5] == 2!).
        let mut w = BinWriter::new();
        WaitForFencesReq {
            fences: vec![fence_h],
            wait_all: true,
            timeout_ns: 5_000_000_000,
        }
        .encode(&mut w)
        .unwrap();
        let wait_out = dev.dispatch_packet(
            op::OP_VK_WAIT_FOR_FENCES,
            FLAG_SYNC_REPLY,
            8,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        assert_eq!(wait_out.reply.unwrap().0, 0);
        assert_eq!(region.status_block().read_sync_slot(5), Some(2));

        // 6. Read results DIRECTLY back from COHERENT_SHM with ZERO InvalidateMemory RPCs!
        std::sync::atomic::fence(Ordering::SeqCst);
        for (i, &val) in shm_u32.iter().enumerate() {
            assert_eq!(
                val,
                (i as u32) * 2 + 7,
                "zero-copy COHERENT_SHM GPU compute mismatch at index {i}"
            );
        }

        // 7. Verify ReadbackShm WSI swapchain create + present into COHERENT_SHM VkBuffer!
        let sc_h = HeliosHandle::pack(HandleType::Swapchain, 1, 1, 0);
        let sc_img0 = HeliosHandle::pack(HandleType::Image, 1, 1, 10);
        let mut w = BinWriter::new();
        WsiCreateSwapchainReq {
            swapchain_handle: sc_h,
            old_swapchain: HeliosHandle::NULL,
            image_handles: vec![sc_img0],
            width: 32,
            height: 32,
            vk_format: vk::Format::R8G8B8A8_UNORM.as_raw(),
            image_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw(),
            present_mode_vk: vk::PresentModeKHR::FIFO.as_raw(),
            helios_present_mode: PresentMode::ReadbackShm,
        }
        .encode(&mut w)
        .unwrap();
        let sc_out = dev.dispatch_packet(
            op::OP_WSI_CREATE_SWAPCHAIN,
            FLAG_SYNC_REPLY,
            9,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        let sc_resp = WsiCreateSwapchainResp::decode(&mut BinReader::new(&sc_out.reply.unwrap().1)).unwrap();
        assert_eq!(sc_resp.vk_result, 0);
        assert_eq!(sc_resp.image_count, 1);

        let mut w = BinWriter::new();
        WsiPresentReq {
            swapchain_handle: sc_h,
            queue_family_index: dev.primary_queue_family(),
            queue_index: 0,
            image_index: 0,
            mode: PresentMode::ReadbackShm,
            flags: 0,
            present_id: 42,
            guest_submit_ns: 1000,
            readback_buffer_handle: buf_h,
            wait_semaphores: vec![],
        }
        .encode(&mut w)
        .unwrap();
        let pres_out = dev.dispatch_packet(
            op::OP_WSI_PRESENT,
            FLAG_SYNC_REPLY,
            10,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        let pres_resp = WsiPresentResp::decode(&mut BinReader::new(&pres_out.reply.unwrap().1)).unwrap();
        assert_eq!(pres_resp.vk_result, 0);
        assert_eq!((pres_resp.width, pres_resp.height, pres_resp.stride), (32, 32, 128));
        assert!(pres_resp.stream_pixels.is_empty());
        assert_eq!(
            region
                .status_block()
                .read_sync_slot(sc_resp.present_id_sync_slot),
            Some(42)
        );

        // 8. 22-stage reverse-order teardown frees COHERENT_SHM VkDeviceMemory BEFORE munmap!
        dev.destroy(Some(region.status_block()));
        drop(dev);
        assert_eq!(vram_ledger.unregister_vm("live-test"), 0);
    }

    #[test]
    fn live_shm_session_end_to_end_ping_and_create_context() {
        let shm_size = 64 * 1024 * 1024u64;
        #[cfg(target_os = "linux")]
        let region = ShmRegion::create_memfd("helios-host-sess-e2e", shm_size).unwrap();
        #[cfg(not(target_os = "linux"))]
        let region = ShmRegion::create_anonymous(shm_size).unwrap();

        let cfg = ShmLayoutConfig {
            total_shm_size: shm_size,
            queue_count: 1,
            ..ShmLayoutConfig::default()
        };
        let shm_host = ShmHostSession::init(region.clone(), cfg).unwrap();
        let services = HostServices::new(HostConfig {
            cache_root: None,
            present_sock_path: None,
            ..HostConfig::default()
        })
        .expect("HostServices init");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let host_thread = std::thread::spawn(move || {
            run_shm_session(shm_host, "e2e-vm".to_owned(), services, stop_bg).unwrap();
        });

        let mut guest = ShmGuestSession::attach(
            region,
            helios_shm::FEAT_COHERENT_SHM | helios_shm::FEAT_BULK_ARENA | helios_shm::FEAT_TIMELINE_SLOTS,
            1,
            Duration::from_secs(5),
        )
        .unwrap();
        let mut ch = guest.take_queue_channel(0, None).unwrap();

        // Ping over SHM SPSC ring.
        let seq = ch.cmd_tx.alloc_seq();
        let t0 = Instant::now();
        ch.cmd_tx
            .push_blocking(op::OP_CTRL_PING, FLAG_SYNC_REPLY, seq, 0, b"helios!", Some(Duration::from_secs(2)))
            .unwrap();
        let mut reply = Vec::new();
        let hdr = ch
            .comp_rx
            .pop_blocking(&mut reply, Some(Duration::from_secs(2)))
            .unwrap()
            .expect("ping reply");
        assert_eq!(hdr.seq_id, seq);
        let p_off = helios_shm::HeliosPacketHeader::SIZE;
        assert_eq!(&reply[p_off..p_off + hdr.payload_len as usize], b"helios!");
        assert!(t0.elapsed() < Duration::from_millis(50));

        // CreateContext -> verify real host GPU snapshot returned!
        let seq2 = ch.cmd_tx.alloc_seq();
        let mut w = BinWriter::new();
        helios_proto::vulkan::CreateContextReq {
            app_name: "e2e-test".to_owned(),
            api_version: vk::API_VERSION_1_3,
        }
        .encode(&mut w)
        .unwrap();
        ch.cmd_tx
            .push_blocking(
                op::OP_CTRL_CREATE_CONTEXT,
                FLAG_SYNC_REPLY,
                seq2,
                0,
                &w.into_vec(),
                Some(Duration::from_secs(2)),
            )
            .unwrap();
        let hdr2 = ch
            .comp_rx
            .pop_blocking(&mut reply, Some(Duration::from_secs(2)))
            .unwrap()
            .expect("context reply");
        assert_eq!(hdr2.seq_id, seq2);
        let ctx_payload = &reply[p_off..p_off + hdr2.payload_len as usize];
        let ctx = helios_proto::vulkan::CreateContextResp::decode(&mut BinReader::new(ctx_payload)).unwrap();
        assert!(!ctx.snapshot.device_name.is_empty());

        // Shutdown cleanly.
        let seq3 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(op::OP_CTRL_SHUTDOWN, FLAG_SYNC_REPLY, seq3, 0, &[], Some(Duration::from_secs(2)))
            .unwrap();
        let _ = ch.comp_rx.pop_blocking(&mut reply, Some(Duration::from_secs(2)));
        stop.store(true, Ordering::Release);
        host_thread.join().unwrap();
    }

    /// Minimal valid SPIR-V 1.0 vertex shader emitting a centered triangle `(-0.5,-0.5),(0.5,-0.5),(0.0,0.5)`.
    fn vert_centered_triangle_spirv() -> Vec<u8> {
        #[inline]
        fn inst(opcode: u16, words: &[u32]) -> Vec<u32> {
            let mut out = Vec::with_capacity(1 + words.len());
            out.push((((1 + words.len()) as u32) << 16) | (opcode as u32));
            out.extend_from_slice(words);
            out
        }
        let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 38, 0];
        w.extend(inst(17, &[1])); // OpCapability Shader
        w.extend(inst(14, &[0, 1])); // OpMemoryModel Logical GLSL450
        // OpEntryPoint Vertex(0) %27 "main" %7 %10
        w.extend(inst(15, &[0, 27, 0x6E69_616D, 0, 7, 10]));
        // OpDecorate %5 Block(2)
        w.extend(inst(71, &[5, 2]));
        // OpMemberDecorate %5 0 BuiltIn(11) Position(0)
        w.extend(inst(72, &[5, 0, 11, 0]));
        // OpDecorate %10 BuiltIn(11) VertexIndex(42)
        w.extend(inst(71, &[10, 11, 42]));

        w.extend(inst(19, &[1])); // %1 = void
        w.extend(inst(33, &[2, 1])); // %2 = func() -> void
        w.extend(inst(22, &[3, 32])); // %3 = f32
        w.extend(inst(23, &[4, 3, 4])); // %4 = v4f32
        w.extend(inst(30, &[5, 4])); // %5 = struct { v4f32 } (gl_PerVertex)
        w.extend(inst(32, &[6, 3, 5])); // %6 = Output ptr %5
        w.extend(inst(59, &[6, 7, 3])); // %7 = gl_PerVertex
        w.extend(inst(21, &[8, 32, 1])); // %8 = i32
        w.extend(inst(32, &[9, 1, 8])); // %9 = Input ptr %8
        w.extend(inst(59, &[9, 10, 1])); // %10 = gl_VertexIndex
        w.extend(inst(21, &[11, 32, 0])); // %11 = u32
        w.extend(inst(43, &[11, 12, 3])); // %12 = 3u
        w.extend(inst(23, &[13, 3, 2])); // %13 = v2f32
        w.extend(inst(28, &[14, 13, 12])); // %14 = v2f32[3]
        w.extend(inst(32, &[15, 7, 14])); // %15 = Function ptr v2f32[3]
        w.extend(inst(32, &[16, 7, 13])); // %16 = Function ptr v2f32
        w.extend(inst(32, &[17, 3, 4])); // %17 = Output ptr v4f32
        w.extend(inst(43, &[8, 18, 0])); // %18 = 0i
        w.extend(inst(43, &[3, 19, (-0.5f32).to_bits()])); // %19 = -0.5f
        w.extend(inst(43, &[3, 20, 0.5f32.to_bits()])); // %20 = 0.5f
        w.extend(inst(43, &[3, 21, 0.0f32.to_bits()])); // %21 = 0.0f
        w.extend(inst(43, &[3, 22, 1.0f32.to_bits()])); // %22 = 1.0f
        w.extend(inst(44, &[13, 23, 19, 19])); // %23 = (-0.5, -0.5)
        w.extend(inst(44, &[13, 24, 20, 19])); // %24 = (0.5, -0.5)
        w.extend(inst(44, &[13, 25, 21, 20])); // %25 = (0.0, 0.5)
        w.extend(inst(44, &[14, 26, 23, 24, 25])); // %26 = [v0, v1, v2]

        w.extend(inst(54, &[1, 27, 0, 2])); // %27 = OpFunction
        w.extend(inst(248, &[28])); // %28 = OpLabel
        w.extend(inst(59, &[15, 29, 7])); // %29 = OpVariable Function v2f32[3]
        w.extend(inst(62, &[29, 26])); // OpStore %29 %26
        w.extend(inst(61, &[8, 30, 10])); // %30 = OpLoad i32 %10
        w.extend(inst(65, &[16, 31, 29, 30])); // %31 = &arr[idx]
        w.extend(inst(61, &[13, 32, 31])); // %32 = arr[idx]
        w.extend(inst(81, &[3, 33, 32, 0])); // %33 = pos.x
        w.extend(inst(81, &[3, 34, 32, 1])); // %34 = pos.y
        w.extend(inst(80, &[4, 35, 33, 34, 21, 22])); // %35 = vec4(x, y, 0.0, 1.0)
        w.extend(inst(65, &[17, 36, 7, 18])); // %36 = &gl_PerVertex.gl_Position
        w.extend(inst(62, &[36, 35])); // OpStore gl_Position %35
        w.extend(inst(253, &[])); // OpReturn
        w.extend(inst(56, &[])); // OpFunctionEnd

        let mut bytes = Vec::with_capacity(w.len() * 4);
        for word in w {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// Minimal valid SPIR-V 1.0 fragment shader writing solid green `(0.0, 1.0, 0.0, 1.0)` to `location=0`.
    fn frag_solid_green_spirv() -> Vec<u8> {
        #[inline]
        fn inst(opcode: u16, words: &[u32]) -> Vec<u32> {
            let mut out = Vec::with_capacity(1 + words.len());
            out.push((((1 + words.len()) as u32) << 16) | (opcode as u32));
            out.extend_from_slice(words);
            out
        }
        let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 13, 0];
        w.extend(inst(17, &[1])); // OpCapability Shader
        w.extend(inst(14, &[0, 1])); // OpMemoryModel Logical GLSL450
        w.extend(inst(15, &[4, 10, 0x6E69_616D, 0, 6])); // OpEntryPoint Fragment(4) %10 "main" %6
        w.extend(inst(16, &[10, 7])); // OpExecutionMode %10 OriginUpperLeft(7)
        w.extend(inst(71, &[6, 30, 0])); // OpDecorate %6 Location(30) 0

        w.extend(inst(19, &[1])); // %1 = void
        w.extend(inst(33, &[2, 1])); // %2 = func() -> void
        w.extend(inst(22, &[3, 32])); // %3 = f32
        w.extend(inst(23, &[4, 3, 4])); // %4 = v4f32
        w.extend(inst(32, &[5, 3, 4])); // %5 = Output ptr v4f32
        w.extend(inst(59, &[5, 6, 3])); // %6 = out_color
        w.extend(inst(43, &[3, 7, 0.0f32.to_bits()])); // %7 = 0.0
        w.extend(inst(43, &[3, 8, 1.0f32.to_bits()])); // %8 = 1.0
        w.extend(inst(44, &[4, 9, 7, 8, 7, 8])); // %9 = vec4(0, 1, 0, 1)

        w.extend(inst(54, &[1, 10, 0, 2])); // %10 = OpFunction
        w.extend(inst(248, &[11])); // %11 = OpLabel
        w.extend(inst(62, &[6, 9])); // OpStore %6 %9
        w.extend(inst(253, &[])); // OpReturn
        w.extend(inst(56, &[])); // OpFunctionEnd

        let mut bytes = Vec::with_capacity(w.len() * 4);
        for word in w {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn live_gpu_graphics_render_pass_triangle_golden_pixels_readback_shm() {
        let vk_inst = Arc::new(HostVulkanInstance::new().expect("Vulkan host"));
        let gpu = vk_inst.select_gpu(0);
        let shm_size = 64 * 1024 * 1024u64;
        #[cfg(target_os = "linux")]
        let region = ShmRegion::create_memfd("helios-gfx-triangle", shm_size).unwrap();
        #[cfg(not(target_os = "linux"))]
        let region = ShmRegion::create_anonymous(shm_size).unwrap();

        let cfg = ShmLayoutConfig {
            total_shm_size: shm_size,
            queue_count: 1,
            ..ShmLayoutConfig::default()
        };
        let shm_host = ShmHostSession::init(region.clone(), cfg).unwrap();
        let (heap_ptr, heap_off, heap_len) = shm_host.coherent_heap_raw().expect("non-empty heap");

        let vram_ledger = Arc::new(HeliosVramLedger::new(gpu.device_local_vram_bytes));
        vram_ledger.register_vm("gfx-tri", 2 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
        let scheduler = Arc::new(DrrScheduler::new(DEFAULT_QUANTUM_NS));
        scheduler.register_vm("gfx-tri", 1);
        let spirv_cas = Arc::new(SpirvCas::new(16 * 1024 * 1024));
        let pipeline_cas = Arc::new(PipelineCas::new(&partition_for_caps(gpu), None, 16 * 1024 * 1024));

        let mut dev = VmVkDevice::new(
            "gfx-tri",
            1,
            Arc::clone(&vk_inst),
            0,
            SandboxMode::ProcessPerVm,
            false,
            false,
            Arc::clone(&vram_ledger),
            Arc::clone(&scheduler),
            Arc::clone(&spirv_cas),
            Arc::clone(&pipeline_cas),
            PresentIpcClient::connect_optional(None),
            Some((region.clone(), heap_off, heap_len as u64)),
        )
        .expect("VmVkDevice creation");
        assert!(dev.coherent_shm_active());

        let (width, height) = (64u32, 64u32);
        let frame_bytes = (width * height * 4) as u64; // 16 KiB

        // 1. Bind COHERENT_SHM readback buffer for ReadbackShm golden pixel verification.
        let mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        let rb_buf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 0);
        let mut w = BinWriter::new();
        RegisterShmMemoryReq {
            memory_handle: mem_h,
            super_slab_id: 0,
            slab_offset: 0,
            size: frame_bytes,
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(op::OP_VK_REGISTER_SHM_MEMORY, FLAG_SYNC_REPLY, 1, 0, &w.into_vec(), None, Some(region.status_block())).reply.unwrap().0,
            0
        );
        let mut w = BinWriter::new();
        CreateBufferReq {
            buffer_handle: rb_buf_h,
            flags: 0,
            size: frame_bytes,
            usage: vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
            sharing_mode: 0,
            queue_family_indices: Vec::new(),
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(op::OP_VK_CREATE_BUFFER, FLAG_SYNC_REPLY, 2, 0, &w.into_vec(), None, Some(region.status_block())).reply.unwrap().0,
            0
        );
        let mut w = BinWriter::new();
        BindMemoryBatchReq {
            binds: vec![BindMemoryEntry {
                resource_handle: rb_buf_h,
                memory_handle: mem_h,
                memory_offset: 0,
            }],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(op::OP_VK_BIND_BUFFER_MEMORY2, FLAG_SYNC_REPLY, 3, 0, &w.into_vec(), None, Some(region.status_block())).reply.unwrap().0,
            0
        );

        // 2. Create 64x64 swapchain + ImageView + RenderPass2 + Framebuffer.
        let sc_h = HeliosHandle::pack(HandleType::Swapchain, 1, 1, 0);
        let img_h = HeliosHandle::pack(HandleType::Image, 1, 1, 0);
        let mut w = BinWriter::new();
        WsiCreateSwapchainReq {
            swapchain_handle: sc_h,
            old_swapchain: HeliosHandle::NULL,
            image_handles: vec![img_h],
            width,
            height,
            vk_format: vk::Format::R8G8B8A8_UNORM.as_raw(),
            image_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw(),
            present_mode_vk: vk::PresentModeKHR::FIFO.as_raw(),
            helios_present_mode: PresentMode::ReadbackShm,
        }
        .encode(&mut w)
        .unwrap();
        let sc_out = dev.dispatch_packet(op::OP_WSI_CREATE_SWAPCHAIN, FLAG_SYNC_REPLY, 4, 0, &w.into_vec(), None, Some(region.status_block()));
        assert_eq!(sc_out.reply.unwrap().0, 0);

        let view_h = HeliosHandle::pack(HandleType::ImageView, 1, 1, 0);
        let mut w = BinWriter::new();
        CreateImageViewReq {
            view_handle: view_h,
            flags: 0,
            image_handle: img_h,
            view_type: vk::ImageViewType::TYPE_2D.as_raw(),
            format: vk::Format::R8G8B8A8_UNORM.as_raw(),
            components: [0, 0, 0, 0],
            aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
            ..Default::default()
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(op::OP_VK_CREATE_IMAGE_VIEW, FLAG_SYNC_REPLY, 5, 0, &w.into_vec(), None, Some(region.status_block())).reply.unwrap().0,
            0
        );

        let rp_h = HeliosHandle::pack(HandleType::RenderPass, 1, 1, 0);
        let mut w = BinWriter::new();
        CreateRenderPassReq {
            render_pass_handle: rp_h,
            flags: 0,
            attachments: vec![AttachmentDescriptionDesc {
                flags: 0,
                format: vk::Format::R8G8B8A8_UNORM.as_raw(),
                samples: vk::SampleCountFlags::TYPE_1.as_raw(),
                load_op: vk::AttachmentLoadOp::CLEAR.as_raw(),
                store_op: vk::AttachmentStoreOp::STORE.as_raw(),
                stencil_load_op: vk::AttachmentLoadOp::DONT_CARE.as_raw(),
                stencil_store_op: vk::AttachmentStoreOp::DONT_CARE.as_raw(),
                initial_layout: vk::ImageLayout::UNDEFINED.as_raw(),
                final_layout: vk::ImageLayout::PRESENT_SRC_KHR.as_raw(),
            }],
            subpasses: vec![SubpassDescriptionDesc {
                flags: 0,
                pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS.as_raw(),
                view_mask: 0,
                input_attachments: vec![],
                color_attachments: vec![AttachmentReferenceDesc {
                    attachment: 0,
                    layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw(),
                    aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
                }],
                resolve_attachments: vec![],
                depth_stencil_attachment: None,
                preserve_attachments: vec![],
            }],
            dependencies: vec![],
            correlated_view_masks: vec![],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(op::OP_VK_CREATE_RENDER_PASS2, FLAG_SYNC_REPLY, 6, 0, &w.into_vec(), None, Some(region.status_block())).reply.unwrap().0,
            0
        );

        let fb_h = HeliosHandle::pack(HandleType::Framebuffer, 1, 1, 0);
        let mut w = BinWriter::new();
        CreateFramebufferReq {
            framebuffer_handle: fb_h,
            flags: 0,
            render_pass: rp_h,
            attachments: vec![view_h],
            width,
            height,
            layers: 1,
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(op::OP_VK_CREATE_FRAMEBUFFER, FLAG_SYNC_REPLY, 7, 0, &w.into_vec(), None, Some(region.status_block())).reply.unwrap().0,
            0
        );

        // 3. Upload vertex + fragment shaders and build Graphics Pipeline via real RPCs.
        let vs_bytes = vert_centered_triangle_spirv();
        let fs_bytes = frag_solid_green_spirv();
        let vs_h = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 0);
        let fs_h = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 1);
        for (seq, h, bytes) in [(8u64, vs_h, vs_bytes), (9u64, fs_h, fs_bytes)] {
            let mut w = BinWriter::new();
            CreateShaderModuleReq {
                shader_handle: h,
                blake3_hash: blake3_hash(&bytes),
                spirv_bytes: bytes,
            }
            .encode(&mut w)
            .unwrap();
            assert_eq!(
                dev.dispatch_packet(op::OP_VK_CREATE_SHADER_MODULE, FLAG_SYNC_REPLY, seq, 0, &w.into_vec(), None, Some(region.status_block())).reply.unwrap().0,
                0
            );
        }

        let pl_h = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 0);
        let mut w = BinWriter::new();
        CreatePipelineLayoutReq {
            layout_handle: pl_h,
            flags: 0,
            set_layouts: vec![],
            push_constant_ranges: vec![],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(op::OP_VK_CREATE_PIPELINE_LAYOUT, FLAG_SYNC_REPLY, 10, 0, &w.into_vec(), None, Some(region.status_block())).reply.unwrap().0,
            0
        );

        let pipe_h = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 0);
        let mut w = BinWriter::new();
        CreateGraphicsPipelinesReq {
            pipeline_cache: HeliosHandle::NULL,
            pipelines: vec![GraphicsPipelineDesc {
                pipeline_handle: pipe_h,
                flags: 0,
                stages: vec![
                    PipelineShaderStageDesc {
                        flags: 0,
                        stage: vk::ShaderStageFlags::VERTEX.as_raw(),
                        module: vs_h,
                        entry_name: "main".to_owned(),
                        spec_map_entries: vec![],
                        spec_data: vec![],
                    },
                    PipelineShaderStageDesc {
                        flags: 0,
                        stage: vk::ShaderStageFlags::FRAGMENT.as_raw(),
                        module: fs_h,
                        entry_name: "main".to_owned(),
                        spec_map_entries: vec![],
                        spec_data: vec![],
                    },
                ],
                vertex_bindings: vec![],
                vertex_attributes: vec![],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(),
                primitive_restart_enable: false,
                patch_control_points: 0,
                viewports: vec![],
                scissors: vec![],
                viewport_count: 1,
                scissor_count: 1,
                depth_clamp_enable: false,
                rasterizer_discard_enable: false,
                polygon_mode: vk::PolygonMode::FILL.as_raw(),
                cull_mode: vk::CullModeFlags::NONE.as_raw(),
                front_face: vk::FrontFace::COUNTER_CLOCKWISE.as_raw(),
                depth_bias_enable: false,
                depth_bias_constant_factor: 0.0,
                depth_bias_clamp: 0.0,
                depth_bias_slope_factor: 0.0,
                line_width: 1.0,
                rasterization_samples: vk::SampleCountFlags::TYPE_1.as_raw(),
                sample_shading_enable: false,
                min_sample_shading: 0.0,
                sample_mask: vec![],
                alpha_to_coverage_enable: false,
                alpha_to_one_enable: false,
                depth_test_enable: false,
                depth_write_enable: false,
                depth_compare_op: vk::CompareOp::ALWAYS.as_raw(),
                depth_bounds_test_enable: false,
                stencil_test_enable: false,
                front_stencil: Default::default(),
                back_stencil: Default::default(),
                min_depth_bounds: 0.0,
                max_depth_bounds: 1.0,
                logic_op_enable: false,
                logic_op: 0,
                color_blend_attachments: vec![PipelineColorBlendAttachmentDesc {
                    blend_enable: false,
                    src_color_blend_factor: vk::BlendFactor::ONE.as_raw(),
                    dst_color_blend_factor: vk::BlendFactor::ZERO.as_raw(),
                    color_blend_op: vk::BlendOp::ADD.as_raw(),
                    src_alpha_blend_factor: vk::BlendFactor::ONE.as_raw(),
                    dst_alpha_blend_factor: vk::BlendFactor::ZERO.as_raw(),
                    alpha_blend_op: vk::BlendOp::ADD.as_raw(),
                    color_write_mask: vk::ColorComponentFlags::RGBA.as_raw(),
                }],
                blend_constants: [0.0; 4],
                dynamic_states: vec![
                    vk::DynamicState::VIEWPORT.as_raw(),
                    vk::DynamicState::SCISSOR.as_raw(),
                ],
                layout: pl_h,
                render_pass: rp_h,
                subpass: 0,
                rendering_view_mask: 0,
                rendering_color_formats: vec![],
                rendering_depth_format: 0,
                rendering_stencil_format: 0,
                ..Default::default()
            }],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(op::OP_VK_CREATE_GRAPHICS_PIPELINES, FLAG_SYNC_REPLY, 11, 0, &w.into_vec(), None, Some(region.status_block())).reply.unwrap().0,
            0
        );

        // 4. Record HCMD render pass: clear RED (1,0,0,1), draw GREEN triangle, submit, present via ReadbackShm!
        let mut cw = CmdStreamWriter::new(0);
        cw.push_record_with(cmd_op::BEGIN_RENDER_PASS2, 0, |rec| {
            rec.write_pod(&CmdBeginRenderPassHeader {
                render_pass: rp_h,
                framebuffer: fb_h,
                render_area: CmdRect2DPod {
                    x: 0,
                    y: 0,
                    width,
                    height,
                },
                contents: vk::SubpassContents::INLINE.as_raw(),
                _pad: 0,
            });
            rec.write_pod_slice(&[CmdClearValuePod::color_f32(1.0, 0.0, 0.0, 1.0)]);
        });
        cw.push_pod(
            cmd_op::BIND_PIPELINE,
            0,
            &CmdBindPipelineArgs {
                pipeline: pipe_h,
                bind_point: vk::PipelineBindPoint::GRAPHICS.as_raw() as u32,
                _pad: 0,
            },
        );
        cw.push_record_with(cmd_op::SET_VIEWPORT_WITH_COUNT, 0, |rec| {
            rec.write_pod_slice(&[CmdViewportPod {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }]);
        });
        cw.push_record_with(cmd_op::SET_SCISSOR_WITH_COUNT, 0, |rec| {
            rec.write_pod_slice(&[CmdRect2DPod {
                x: 0,
                y: 0,
                width,
                height,
            }]);
        });
        cw.push_pod(
            cmd_op::DRAW,
            0,
            &CmdDrawArgs {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        );
        cw.push_raw_record(cmd_op::END_RENDER_PASS2, 0, &[]);
        let hcmd = cw.finish().to_vec();

        let mut w = BinWriter::new();
        QueueSubmit2Req {
            queue_family_index: dev.primary_queue_family(),
            queue_index: 0,
            fence_handle: HeliosHandle::NULL,
            fence_signal_epoch: 0,
            wait_semaphores: vec![],
            signal_semaphores: vec![],
            cmd_streams: vec![hcmd],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(op::OP_VK_QUEUE_SUBMIT2, FLAG_SYNC_REPLY, 12, 0, &w.into_vec(), None, Some(region.status_block())).reply.unwrap().0,
            0
        );

        let mut w = BinWriter::new();
        WsiPresentReq {
            swapchain_handle: sc_h,
            queue_family_index: dev.primary_queue_family(),
            queue_index: 0,
            image_index: 0,
            mode: PresentMode::ReadbackShm,
            flags: 0,
            present_id: 1,
            guest_submit_ns: 0,
            readback_buffer_handle: rb_buf_h,
            wait_semaphores: vec![],
        }
        .encode(&mut w)
        .unwrap();
        let pres_out = dev.dispatch_packet(op::OP_WSI_PRESENT, FLAG_SYNC_REPLY, 13, 0, &w.into_vec(), None, Some(region.status_block()));
        let pres_resp = WsiPresentResp::decode(&mut BinReader::new(&pres_out.reply.unwrap().1)).unwrap();
        assert_eq!(pres_resp.vk_result, 0);

        // 5. Golden pixel verification directly out of COHERENT_SHM (ZERO host memcpy)!
        std::sync::atomic::fence(Ordering::SeqCst);
        // SAFETY: `heap_ptr` holds the 64x64 RGBA8 frame written by `vkCmdCopyImageToBuffer`.
        let pixels = unsafe { std::slice::from_raw_parts(heap_ptr, frame_bytes as usize) };
        let px = |x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * width + x) * 4) as usize;
            [pixels[idx], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3]]
        };
        assert_eq!(px(0, 0), [255, 0, 0, 255], "corner pixel must be RED clear");
        assert_eq!(px(32, 24), [0, 255, 0, 255], "center pixel must be GREEN triangle");

        dev.destroy(Some(region.status_block()));
        drop(dev);
        assert_eq!(vram_ledger.unregister_vm("gfx-tri"), 0);
    }

    #[test]
    fn live_shm_g2h_and_h2g_bulk_arena_spillover_over_128kib() {
        let shm_size = 64 * 1024 * 1024u64;
        #[cfg(target_os = "linux")]
        let region = ShmRegion::create_memfd("helios-bulk-c2-test", shm_size).unwrap();
        #[cfg(not(target_os = "linux"))]
        let region = ShmRegion::create_anonymous(shm_size).unwrap();

        let cfg = ShmLayoutConfig {
            total_shm_size: shm_size,
            queue_count: 1,
            ..ShmLayoutConfig::default()
        };
        let shm_host = ShmHostSession::init(region.clone(), cfg).unwrap();
        let services = HostServices::new(HostConfig {
            cache_root: None,
            present_sock_path: None,
            ..HostConfig::default()
        })
        .expect("HostServices init");

        let stop = Arc::new(AtomicBool::new(false));
        let _guard = StopGuard(Arc::clone(&stop));
        let stop_bg = Arc::clone(&stop);
        let host_thread = std::thread::spawn(move || {
            run_shm_session(shm_host, "bulk-vm".to_owned(), services, stop_bg).unwrap();
        });

        let mut guest = ShmGuestSession::attach(
            region,
            helios_shm::FEAT_COHERENT_SHM | helios_shm::FEAT_BULK_ARENA | helios_shm::FEAT_TIMELINE_SLOTS,
            1,
            Duration::from_secs(5),
        )
        .unwrap();
        let mut ch = guest.take_queue_channel(0, None).unwrap();
        let mut reply_buf = Vec::new();
        let mut bulk_out = Vec::new();
        let p_off = helios_shm::HeliosPacketHeader::SIZE;

        // 1. Create logical device on slot 1.
        let dev_h = HeliosHandle::pack(HandleType::Device, 1, 1, 0);
        let mut w = BinWriter::new();
        CreateDeviceReq {
            device_handle: dev_h,
            physical_device_index: 0,
            enabled_extensions: vec![],
            queue_families: vec![(0, 1)],
            request_bda: false,
        }
        .encode(&mut w)
        .unwrap();
        let seq1 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(op::OP_VK_CREATE_DEVICE, FLAG_SYNC_REPLY, seq1, 1, &w.into_vec(), Some(Duration::from_secs(2)))
            .unwrap();
        let h1 = ch.comp_rx.pop_blocking(&mut reply_buf, Some(Duration::from_secs(2))).unwrap().unwrap();
        let cd = CreateDeviceResp::decode(&mut BinReader::new(&reply_buf[p_off..p_off + h1.payload_len as usize])).unwrap();
        assert_eq!(cd.vk_result, 0);

        // 2. Allocate 256 KiB fallback HOST_VISIBLE memory (type 1).
        let mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        let size = 256 * 1024usize;
        let mut w = BinWriter::new();
        AllocateMemoryReq {
            memory_handle: mem_h,
            allocation_size: size as u64,
            memory_type_index: 1,
            allocate_flags: 0,
            dedicated_image: HeliosHandle::NULL,
            dedicated_buffer: HeliosHandle::NULL,
        }
        .encode(&mut w);
        let seq2 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(op::OP_VK_ALLOCATE_MEMORY, FLAG_SYNC_REPLY, seq2, 1, &w.into_vec(), Some(Duration::from_secs(2)))
            .unwrap();
        let h2 = ch.comp_rx.pop_blocking(&mut reply_buf, Some(Duration::from_secs(2))).unwrap().unwrap();
        assert_eq!(h2.flags & helios_shm::FLAG_ERROR, 0);

        // 3. Write 256 KiB via canonical C2 G2H Bulk Arena spillover (16-byte BulkArenaRef + FLAG_BULK_REF)!
        let pattern: Vec<u8> = (0..size).map(|i| ((i * 31 + 17) & 0xFF) as u8).collect();
        let mut w = BinWriter::with_capacity(size + 32);
        WriteMemoryRangeReq {
            memory_handle: mem_h,
            offset: 0,
            data: pattern.clone(),
        }
        .encode(&mut w)
        .unwrap();
        let full_req = w.into_vec();
        let g2h_ref = ch.bulk_tx.as_mut().unwrap().write_blocking(&full_req, Some(Duration::from_secs(2))).unwrap();
        let ref_bytes = encode_bulk_ref(&g2h_ref);
        let seq3 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_WRITE_MEMORY_RANGE,
                FLAG_SYNC_REPLY | FLAG_BULK_REF,
                seq3,
                1,
                &ref_bytes,
                Some(Duration::from_secs(2)),
            )
            .unwrap();
        let h3 = ch.comp_rx.pop_blocking(&mut reply_buf, Some(Duration::from_secs(2))).unwrap().unwrap();
        assert_eq!(h3.flags & helios_shm::FLAG_ERROR, 0);

        // 4. Read 256 KiB back -> MUST trigger canonical C2 H2G Bulk Arena spillover (`FLAG_BULK_REF`)!
        let mut w = BinWriter::new();
        ReadMemoryRangeReq {
            memory_handle: mem_h,
            offset: 0,
            size: size as u64,
        }
        .encode(&mut w);
        let seq4 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(op::OP_VK_READ_MEMORY_RANGE, FLAG_SYNC_REPLY, seq4, 1, &w.into_vec(), Some(Duration::from_secs(2)))
            .unwrap();
        let h4 = ch.comp_rx.pop_blocking(&mut reply_buf, Some(Duration::from_secs(2))).unwrap().unwrap();
        assert_ne!(h4.flags & FLAG_BULK_REF, 0, "256 KiB reply MUST spill to H2G Bulk Arena");
        let h2g_ref = decode_bulk_ref(&reply_buf[p_off..p_off + h4.payload_len as usize]).unwrap();
        ch.bulk_rx.as_mut().unwrap().read_copy_out(&h2g_ref, &mut bulk_out).unwrap();
        let read_resp = ReadMemoryRangeResp::decode(&mut BinReader::new(&bulk_out)).unwrap();
        assert_eq!(read_resp.vk_result, 0);
        assert_eq!(read_resp.data, pattern);

        // Clean shutdown.
        let seq5 = ch.cmd_tx.alloc_seq();
        let _ = ch.cmd_tx.push_blocking(op::OP_CTRL_SHUTDOWN, FLAG_SYNC_REPLY, seq5, 1, &[], Some(Duration::from_secs(2)));
        let _ = ch.comp_rx.pop_blocking(&mut reply_buf, Some(Duration::from_secs(2)));
        stop.store(true, Ordering::Release);
        host_thread.join().unwrap();
    }

    #[test]
    fn live_http_control_api_health_gpus_register_and_delete() {
        let services = HostServices::new(HostConfig {
            cache_root: None,
            present_sock_path: None,
            auth_secret: Some(b"control-api-secret".to_vec()),
            ..HostConfig::default()
        })
        .expect("HostServices init");
        let registry = Arc::new(VmRegistry::new());
        let stop = Arc::new(AtomicBool::new(false));
        let _guard = StopGuard(Arc::clone(&stop));

        let (addr, server_thread) =
            spawn_control_api_server("127.0.0.1:0", Arc::clone(&services), Arc::clone(&registry), Arc::clone(&stop))
                .expect("spawn control API");

        let http_call = |method: &str, path: &str, secret: Option<&str>, body: Option<&str>| -> (u16, String) {
            let mut s = TcpStream::connect(addr).expect("connect control API");
            let body_bytes = body.unwrap_or("").as_bytes();
            let secret_line = secret
                .map(|v| format!("X-Helios-Secret: {v}\r\n"))
                .unwrap_or_default();
            let req = format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{secret_line}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body_bytes.len()
            );
            s.write_all(req.as_bytes()).unwrap();
            if !body_bytes.is_empty() {
                s.write_all(body_bytes).unwrap();
            }
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            let status: u16 = resp
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|c| c.parse().ok())
                .unwrap_or(0);
            let json = resp
                .split_once("\r\n\r\n")
                .map(|(_, b)| b.to_owned())
                .unwrap_or_default();
            (status, json)
        };

        // GET /v1/health stays unauthenticated for Docker HEALTHCHECK.
        let (st, health) = http_call("GET", "/v1/health", None, None);
        assert_eq!(st, 200);
        assert!(health.contains("\"status\":\"ok\""));

        let (st, gpus) = http_call("GET", "/v1/gpus", None, None);
        assert_eq!(st, 200);
        assert!(gpus.contains("device_name"));

        let shm_path = std::env::temp_dir().join(format!("helios-ctrl-test-{}.shm", std::process::id()));
        let _ = std::fs::remove_file(&shm_path);
        let reg_body = serde_json::json!({
            "shm_path": shm_path.display().to_string(),
            "shm_size_mib": 64,
            "vsock_cid": 42,
            "vram_soft_mb": 1024,
            "vram_hard_mb": 2048,
            "queues": 1
        })
        .to_string();

        // Mutating endpoints MUST reject missing or invalid X-Helios-Secret with 401!
        let (st, _) = http_call("POST", "/v1/vms/ctrl-vm-1/register", None, Some(&reg_body));
        assert_eq!(st, 401);
        let (st, _) = http_call("POST", "/v1/vms/ctrl-vm-1/register", Some("wrong"), Some(&reg_body));
        assert_eq!(st, 401);

        let (st, reg_resp) = http_call(
            "POST",
            "/v1/vms/ctrl-vm-1/register",
            Some("control-api-secret"),
            Some(&reg_body),
        );
        assert_eq!(st, 200, "register failed: {reg_resp}");
        assert!(shm_path.exists());

        let (st, vms) = http_call("GET", "/v1/vms", None, None);
        assert_eq!(st, 200);
        assert!(vms.contains("ctrl-vm-1"));

        let (st, pol) = http_call(
            "POST",
            "/v1/vms/ctrl-vm-1/vram-policy",
            Some("control-api-secret"),
            Some(r#"{"vram_soft_mb":512,"vram_hard_mb":1536}"#),
        );
        assert_eq!(st, 200, "vram-policy failed: {pol}");
        assert!(pol.contains("\"status\":\"updated\""));

        let (st, del) = http_call("DELETE", "/v1/vms/ctrl-vm-1", Some("control-api-secret"), None);
        assert_eq!(st, 200, "delete failed: {del}");
        assert!(del.contains("\"status\":\"deleted\""));

        stop.store(true, Ordering::Release);
        server_thread.join().unwrap();
        let _ = std::fs::remove_file(&shm_path);
    }

    #[test]
    fn live_cuda_dispatcher_vram_ledger_accounting() {
        let ledger = Arc::new(HeliosVramLedger::new(8 * 1024 * 1024 * 1024));
        ledger.register_vm("cuda-vm", 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024);
        let cuda = CudaSessionDispatcher::new("cuda-vm".to_owned(), Arc::clone(&ledger));

        let call = |cuda: &CudaSessionDispatcher, req: CudaRpcReq| -> CudaRpcResp {
            let op = req.opcode();
            let mut w = BinWriter::new();
            req.encode(&mut w).unwrap();
            let out = cuda.dispatch(op, 0, &w.into_vec(), None);
            CudaRpcResp::decode(&mut BinReader::new(&out.reply_payload)).unwrap()
        };

        let init_resp = call(&cuda, CudaRpcReq::Init { flags: 0 });
        if !CudaSessionDispatcher::is_driver_available() {
            assert_eq!(
                init_resp,
                CudaRpcResp::Status {
                    cu_result: CUDA_ERROR_NO_DEVICE
                }
            );
            return;
        }
        assert_eq!(init_resp, CudaRpcResp::Status { cu_result: CUDA_SUCCESS });

        let CudaRpcResp::I32 {
            cu_result,
            value: count,
        } = call(&cuda, CudaRpcReq::DeviceGetCount)
        else {
            panic!("expected I32 response");
        };
        assert_eq!(cu_result, CUDA_SUCCESS);
        if count <= 0 {
            return;
        }

        let CudaRpcResp::U64 {
            cu_result,
            value: ctx_id,
        } = call(
            &cuda,
            CudaRpcReq::CtxCreate {
                ordinal: 0,
                flags: 0,
            },
        )
        else {
            panic!("expected U64 ctx_id");
        };
        assert_eq!(cu_result, CUDA_SUCCESS);

        // Allocate 1 MiB -> verify unified HeliosVramLedger immediately accounts 1 MiB!
        let alloc_bytes = 1024 * 1024u64;
        let CudaRpcResp::U64 {
            cu_result,
            value: dptr,
        } = call(
            &cuda,
            CudaRpcReq::MemAlloc {
                ctx_id,
                byte_size: alloc_bytes,
            },
        )
        else {
            panic!("expected U64 dptr");
        };
        assert_eq!(cu_result, CUDA_SUCCESS);
        assert_eq!(ledger.snapshot("cuda-vm").unwrap().used_bytes, alloc_bytes);

        // Round-trip HtoD -> DtoH and verify data integrity!
        let payload = vec![0xA5u8; 4096];
        assert_eq!(
            call(
                &cuda,
                CudaRpcReq::MemcpyHtoD {
                    ctx_id,
                    dst_dptr: dptr,
                    data: payload.clone(),
                }
            ),
            CudaRpcResp::Status {
                cu_result: CUDA_SUCCESS
            }
        );
        let CudaRpcResp::Data { cu_result, data } = call(
            &cuda,
            CudaRpcReq::MemcpyDtoH {
                ctx_id,
                src_dptr: dptr,
                byte_size: 4096,
            },
        ) else {
            panic!("expected Data response");
        };
        assert_eq!(cu_result, CUDA_SUCCESS);
        assert_eq!(data, payload);

        // Free -> verify HeliosVramLedger drops back to 0!
        assert_eq!(
            call(&cuda, CudaRpcReq::MemFree { ctx_id, dptr }),
            CudaRpcResp::Status {
                cu_result: CUDA_SUCCESS
            }
        );
        assert_eq!(ledger.snapshot("cuda-vm").unwrap().used_bytes, 0);
        assert_eq!(
            call(&cuda, CudaRpcReq::CtxDestroy { ctx_id }),
            CudaRpcResp::Status {
                cu_result: CUDA_SUCCESS
            }
        );
    }
}
