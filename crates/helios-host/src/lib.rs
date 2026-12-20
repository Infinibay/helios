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
pub mod device;
pub mod present;
pub mod scheduler;
pub mod server;
pub mod slab;
pub mod vram_ledger;

pub use cache::{blake3_hash, DriverCachePartition, PipelineCas, SpirvCas};
pub use capabilities::{GpuVendor, HostGpuCapabilities, HostVulkanInstance, SandboxMode};
pub use coherent_shm::{compute_super_slab_geometry, CoherentShmImporter};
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
        cmd_op, CmdBindDescriptorSetsHeader, CmdBindPipelineArgs, CmdDispatchArgs, CmdStreamWriter,
    };
    use helios_proto::codec::{BinReader, BinWriter};
    use helios_proto::handle::{HandleType, HeliosHandle};
    use helios_proto::opcodes as op;
    use helios_proto::present::{
        PresentMode, WsiCreateSwapchainReq, WsiCreateSwapchainResp, WsiPresentReq, WsiPresentResp,
    };
    use helios_proto::vulkan::{
        BindMemoryBatchReq, BindMemoryEntry, CreateBufferReq, CreateFenceReq,
        CreateShaderModuleReq, QueueSubmit2Req, RegisterShmMemoryReq, ResetFencesReq,
        WaitForFencesReq,
    };
    use helios_shm::{ShmGuestSession, ShmHostSession, ShmLayoutConfig, ShmRegion, FLAG_SYNC_REPLY};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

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

        // 3. Upload compute SPIR-V shader (BLAKE3 validated + cached) & install pipeline.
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

        let dsl_h = HeliosHandle::pack(HandleType::DescriptorSetLayout, 1, 1, 0);
        let pl_h = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 0);
        let pipe_h = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 0);
        let dp_h = HeliosHandle::pack(HandleType::DescriptorPool, 1, 1, 0);
        let ds_h = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 0);
        dev.install_test_compute_pipeline(sh_h, dsl_h, pl_h, pipe_h, dp_h, ds_h, buf_h)
            .expect("compute pipeline install");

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
}
