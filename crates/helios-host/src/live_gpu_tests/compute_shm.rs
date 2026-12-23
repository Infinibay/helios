use super::*;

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
    let pipeline_cas = Arc::new(PipelineCas::new(
        &partition_for_caps(gpu),
        None,
        16 * 1024 * 1024,
    ));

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
        usage: (vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST).as_raw(),
        usage2: 0,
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
            flags2: 0,
            stage: PipelineShaderStageDesc {
                flags: 0,
                stage: vk::ShaderStageFlags::COMPUTE.as_raw(),
                module: sh_h2,
                entry_name: "main".to_owned(),
                spec_map_entries: vec![],
                spec_data: vec![],
                required_subgroup_size: 0,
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
            acceleration_structures: vec![],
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
        view_formats: Vec::new(),
        allow_direct_export: false,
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
    let sc_resp =
        WsiCreateSwapchainResp::decode(&mut BinReader::new(&sc_out.reply.unwrap().1)).unwrap();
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
    let pres_resp =
        WsiPresentResp::decode(&mut BinReader::new(&pres_out.reply.unwrap().1)).unwrap();
    assert_eq!(pres_resp.vk_result, 0);
    assert_eq!(
        (pres_resp.width, pres_resp.height, pres_resp.stride),
        (32, 32, 128)
    );
    assert!(pres_resp.stream_pixels.is_empty());
    assert_eq!(
        region
            .status_block()
            .read_sync_slot(sc_resp.present_id_sync_slot),
        Some(42)
    );

    // 7b. Verify 2-slot pipelined async ReadbackShm (`WSI_PRESENT_FLAG_ASYNC_READBACK`, no reply)
    //     retires asynchronously via `RetirePoller` into `timeline_sync_slot` & `present_id_sync_slot`!
    let mut w = BinWriter::new();
    WsiPresentReq {
        swapchain_handle: sc_h,
        queue_family_index: dev.primary_queue_family(),
        queue_index: 0,
        image_index: 0,
        mode: PresentMode::ReadbackShm,
        flags: helios_proto::present::WSI_PRESENT_FLAG_ASYNC_READBACK,
        present_id: 43,
        guest_submit_ns: 2000,
        readback_buffer_handle: buf_h,
        wait_semaphores: vec![],
    }
    .encode(&mut w)
    .unwrap();
    let dev_mutex = parking_lot::Mutex::new(dev);
    let async_out = VmVkDevice::dispatch_with_mutex(
        &dev_mutex,
        op::OP_WSI_PRESENT,
        0, // fire-and-forget async!
        11,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
        None,
    );
    assert!(async_out.reply.is_none());
    let wait_start = std::time::Instant::now();
    while region
        .status_block()
        .read_sync_slot(sc_resp.timeline_sync_slot)
        .unwrap_or(0)
        < 4
    {
        assert!(
            wait_start.elapsed() < Duration::from_secs(3),
            "async ReadbackShm did not retire via RetirePoller"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        region
            .status_block()
            .read_sync_slot(sc_resp.present_id_sync_slot),
        Some(43)
    );

    // 8. 22-stage reverse-order teardown frees COHERENT_SHM VkDeviceMemory BEFORE munmap!
    let mut dev = dev_mutex.into_inner();
    dev.destroy(Some(region.status_block()));
    drop(dev);
    assert_eq!(vram_ledger.unregister_vm("live-test"), 0);
}
