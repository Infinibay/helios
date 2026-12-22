//! Live Vulkan 1.3 `COHERENT_SHM` vs staged compute benchmark.

use super::graphics;
use super::shaders::compute_double_plus_7_spirv;
use super::*;

/// Helper to create a real Vulkan 1.3 compute pipeline + descriptor set purely through wire RPCs
/// (zero shortcut helpers!).
#[allow(clippy::too_many_arguments)]
fn setup_compute_pipeline_via_rpc(
    dev: &mut VmVkDevice,
    status: StatusBlockRef<'_>,
    seq: &mut u64,
    sh_h: HeliosHandle,
    dsl_h: HeliosHandle,
    pl_h: HeliosHandle,
    pipe_h: HeliosHandle,
    dp_h: HeliosHandle,
    ds_h: HeliosHandle,
    buf_h: HeliosHandle,
) -> Result<(), String> {
    let mut w = BinWriter::new();
    CreateDescriptorSetLayoutReq {
        layout_handle: dsl_h,
        flags: 0,
        bindings: vec![DescriptorSetLayoutBindingDesc {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            binding_flags: 0,
            immutable_samplers: vec![],
        }],
        mutable_descriptor_type_lists: vec![],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreateDescriptorSetLayoutReq: {e}"))?;
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_DESC_SET_LAYOUT,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("OP_VK_CREATE_DESC_SET_LAYOUT failed".into());
    }

    let mut w = BinWriter::new();
    CreatePipelineLayoutReq {
        layout_handle: pl_h,
        flags: 0,
        set_layouts: vec![dsl_h],
        push_constant_ranges: vec![],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreatePipelineLayoutReq: {e}"))?;
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_PIPELINE_LAYOUT,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("OP_VK_CREATE_PIPELINE_LAYOUT failed".into());
    }

    let mut w = BinWriter::new();
    CreateComputePipelinesReq {
        pipeline_cache: HeliosHandle::NULL,
        pipelines: vec![ComputePipelineDesc {
            pipeline_handle: pipe_h,
            flags: 0,
            flags2: 0,
            stage: PipelineShaderStageDesc {
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: sh_h,
                entry_name: "main".to_owned(),
                spec_map_entries: vec![],
                spec_data: vec![],
                required_subgroup_size: 0,
            },
            layout: pl_h,
        }],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreateComputePipelinesReq: {e}"))?;
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_COMPUTE_PIPELINES,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("OP_VK_CREATE_COMPUTE_PIPELINES failed".into());
    }

    let mut w = BinWriter::new();
    CreateDescriptorPoolReq {
        pool_handle: dp_h,
        flags: 0,
        max_sets: 4,
        pool_sizes: vec![DescriptorPoolSizeDesc {
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 4,
        }],
        mutable_descriptor_type_lists: vec![],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreateDescriptorPoolReq: {e}"))?;
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_DESC_POOL,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("OP_VK_CREATE_DESC_POOL failed".into());
    }

    let mut w = BinWriter::new();
    AllocateDescriptorSetsReq {
        pool_handle: dp_h,
        set_handles: vec![ds_h],
        set_layouts: vec![dsl_h],
        variable_descriptor_counts: vec![],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode AllocateDescriptorSetsReq: {e}"))?;
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_ALLOCATE_DESC_SETS,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("OP_VK_ALLOCATE_DESC_SETS failed".into());
    }

    let mut w = BinWriter::new();
    UpdateDescriptorSetsReq {
        writes: vec![WriteDescriptorSetDesc {
            dst_set: ds_h,
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            image_infos: vec![],
            buffer_infos: vec![DescriptorBufferInfoDesc {
                buffer: buf_h,
                offset: 0,
                range: VK_WHOLE_SIZE,
            }],
            texel_buffer_views: vec![],
            inline_uniform_block: vec![],
            acceleration_structures: vec![],
        }],
        copies: vec![],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode UpdateDescriptorSetsReq: {e}"))?;
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_UPDATE_DESC_SETS,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("OP_VK_UPDATE_DESC_SETS failed".into());
    }

    Ok(())
}

/// Bench 4b, 4c, 4d: Real Vulkan 1.3 Compute (`COHERENT_SHM` vs Staged) + Real Graphics Render-Pass
/// Triangle Draw + `ReadbackShm` Golden-Pixel Benchmark + `HostStatusBlock.sync_slots` Poll!
pub(super) struct LiveComputeAndGfxOut {
    pub(super) compute_bytes: usize,
    pub(super) coherent_compute: LatencyStats,
    pub(super) staged_compute: LatencyStats,
    pub(super) sync_slot_poll: LatencyStats,
    pub(super) gfx_resolution: String,
    pub(super) gfx_frame_latency: LatencyStats,
    pub(super) gfx_fps: f64,
    pub(super) golden_verified: bool,
}

pub(super) fn bench_live_compute_and_graphics(
    compute_iters: usize,
    gfx_frames: usize,
    sync_poll_iters: usize,
) -> Result<LiveComputeAndGfxOut, String> {
    let elem_count: usize = 16_384; // 64 KiB compute buffer
    let buf_bytes: u64 = (elem_count * 4) as u64;
    let (gfx_w, gfx_h) = (64u32, 64u32);
    let frame_bytes: u64 = (gfx_w * gfx_h * 4) as u64; // 16 KiB
    let gfx_slab_offset: u64 = 128 * 1024; // Disjoint 4 KiB-aligned offset inside COHERENT_SHM

    let vk_inst =
        Arc::new(HostVulkanInstance::new().map_err(|e| format!("HostVulkanInstance: {e}"))?);
    let gpu = vk_inst.select_gpu(0);

    let shm_size = 64 * 1024 * 1024u64;
    let region = create_bench_shm("helios-bench-vk13-e2e", shm_size)?;
    let cfg = ShmLayoutConfig {
        total_shm_size: shm_size,
        queue_count: 1,
        ..ShmLayoutConfig::default()
    };
    let shm_host = ShmHostSession::init(region.clone(), cfg)
        .map_err(|e| format!("ShmHostSession::init: {e}"))?;
    let (heap_ptr, heap_off, heap_len) = shm_host
        .coherent_heap_raw()
        .ok_or_else(|| "COHERENT_SHM heap unavailable".to_string())?;
    if heap_len < (gfx_slab_offset + frame_bytes) as usize {
        return Err("COHERENT_SHM heap smaller than compute + graphics buffers".into());
    }

    let vram_ledger = Arc::new(HeliosVramLedger::new(gpu.device_local_vram_bytes));
    vram_ledger.register_vm("bench-vk13", 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
    let scheduler = Arc::new(DrrScheduler::new(DEFAULT_QUANTUM_NS));
    scheduler.register_vm("bench-vk13", 1);
    let spirv_cas = Arc::new(SpirvCas::new(16 * 1024 * 1024));
    let pipeline_cas = Arc::new(PipelineCas::new(
        &partition_for_caps(gpu),
        None,
        16 * 1024 * 1024,
    ));

    let mut dev = VmVkDevice::new(
        "bench-vk13",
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
    .map_err(|e| format!("VmVkDevice::new: {e}"))?;

    if !dev.coherent_shm_active() {
        dev.destroy(Some(region.status_block()));
        let _ = vram_ledger.unregister_vm("bench-vk13");
        return Err("COHERENT_SHM (VK_EXT_external_memory_host) not active on this GPU".into());
    }

    let status = region.status_block();
    let mut seq = 1u64;

    // --- 1. Upload Compute SPIR-V Shader ---
    let spirv = compute_double_plus_7_spirv();
    let cs_h = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateShaderModuleReq {
        shader_handle: cs_h,
        blake3_hash: blake3_hash(&spirv),
        spirv_bytes: spirv,
    }
    .encode(&mut w)
    .map_err(|e| format!("encode compute shader: {e}"))?;
    seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_SHADER_MODULE,
            FLAG_SYNC_REPLY,
            seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("CreateShaderModule (compute) failed".into());
    }

    // --- 2. Setup COHERENT_SHM Compute Buffer + Pipeline purely via Vulkan 1.3 RPCs ---
    let shm_mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let shm_buf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 0);
    let mut w = BinWriter::new();
    RegisterShmMemoryReq {
        memory_handle: shm_mem_h,
        super_slab_id: 0,
        slab_offset: 0,
        size: buf_bytes,
    }
    .encode(&mut w);
    seq += 1;
    dev.dispatch_packet(
        op::OP_VK_REGISTER_SHM_MEMORY,
        0,
        seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let mut w = BinWriter::new();
    CreateBufferReq {
        buffer_handle: shm_buf_h,
        flags: 0,
        size: buf_bytes,
        usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        usage2: 0,
        sharing_mode: 0,
        queue_family_indices: Vec::new(),
    }
    .encode(&mut w);
    seq += 1;
    dev.dispatch_packet(
        op::OP_VK_CREATE_BUFFER,
        0,
        seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let mut w = BinWriter::new();
    BindMemoryBatchReq {
        binds: vec![BindMemoryEntry {
            resource_handle: shm_buf_h,
            memory_handle: shm_mem_h,
            memory_offset: 0,
        }],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode bind shm: {e}"))?;
    seq += 1;
    dev.dispatch_packet(
        op::OP_VK_BIND_BUFFER_MEMORY2,
        0,
        seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let shm_dsl = HeliosHandle::pack(HandleType::DescriptorSetLayout, 1, 1, 0);
    let shm_pl = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 0);
    let shm_pipe = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 0);
    let shm_dp = HeliosHandle::pack(HandleType::DescriptorPool, 1, 1, 0);
    let shm_ds = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 0);
    setup_compute_pipeline_via_rpc(
        &mut dev, status, &mut seq, cs_h, shm_dsl, shm_pl, shm_pipe, shm_dp, shm_ds, shm_buf_h,
    )?;

    // --- 3. Setup Staged Compute Buffer + Pipeline purely via Vulkan 1.3 RPCs ---
    let stg_mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 1);
    let stg_buf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 1);
    let mut w = BinWriter::new();
    AllocateMemoryReq {
        memory_handle: stg_mem_h,
        allocation_size: buf_bytes,
        memory_type_index: 1,
        allocate_flags: 0,
        dedicated_image: HeliosHandle::NULL,
        dedicated_buffer: HeliosHandle::NULL,
    }
    .encode(&mut w);
    seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_ALLOCATE_MEMORY,
            FLAG_SYNC_REPLY,
            seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("AllocateMemory (staged) failed".into());
    }

    let mut w = BinWriter::new();
    CreateBufferReq {
        buffer_handle: stg_buf_h,
        flags: 0,
        size: buf_bytes,
        usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        usage2: 0,
        sharing_mode: 0,
        queue_family_indices: Vec::new(),
    }
    .encode(&mut w);
    seq += 1;
    dev.dispatch_packet(
        op::OP_VK_CREATE_BUFFER,
        0,
        seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let mut w = BinWriter::new();
    BindMemoryBatchReq {
        binds: vec![BindMemoryEntry {
            resource_handle: stg_buf_h,
            memory_handle: stg_mem_h,
            memory_offset: 0,
        }],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode bind staged: {e}"))?;
    seq += 1;
    dev.dispatch_packet(
        op::OP_VK_BIND_BUFFER_MEMORY2,
        0,
        seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let stg_dsl = HeliosHandle::pack(HandleType::DescriptorSetLayout, 1, 1, 1);
    let stg_pl = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 1);
    let stg_pipe = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 1);
    let stg_dp = HeliosHandle::pack(HandleType::DescriptorPool, 1, 1, 1);
    let stg_ds = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 1);
    setup_compute_pipeline_via_rpc(
        &mut dev, status, &mut seq, cs_h, stg_dsl, stg_pl, stg_pipe, stg_dp, stg_ds, stg_buf_h,
    )?;

    // Fence bound to sync_slots[7] for monotonic fence_epoch tracking.
    let fence_h = HeliosHandle::pack(HandleType::Fence, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateFenceReq {
        fence_handle: fence_h,
        signaled: false,
        sync_slot_idx: 7,
    }
    .encode(&mut w);
    seq += 1;
    dev.dispatch_packet(
        op::OP_VK_CREATE_FENCE,
        0,
        seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let build_dispatch_hcmd = |pipe: HeliosHandle, pl: HeliosHandle, ds: HeliosHandle| -> Vec<u8> {
        let mut cw = CmdStreamWriter::new(0);
        cw.push_pod(
            cmd_op::BIND_PIPELINE,
            0,
            &CmdBindPipelineArgs {
                pipeline: pipe,
                bind_point: VK_PIPELINE_BIND_POINT_COMPUTE,
                _pad: 0,
            },
        );
        cw.push_record_with(cmd_op::BIND_DESCRIPTOR_SETS, 0, |rec| {
            rec.write_pod(&CmdBindDescriptorSetsHeader {
                layout: pl,
                bind_point: VK_PIPELINE_BIND_POINT_COMPUTE,
                first_set: 0,
            });
            rec.write_pod_slice(&[ds]);
            rec.write_pod_slice::<u32>(&[]);
        });
        cw.push_pod(
            cmd_op::DISPATCH,
            0,
            &CmdDispatchArgs {
                group_count_x: elem_count as u32,
                group_count_y: 1,
                group_count_z: 1,
                _pad: 0,
            },
        );
        cw.finish().to_vec()
    };

    let shm_hcmd = build_dispatch_hcmd(shm_pipe, shm_pl, shm_ds);
    let stg_hcmd = build_dispatch_hcmd(stg_pipe, stg_pl, stg_ds);
    let qf = dev.primary_queue_family();

    let mut reset_w = BinWriter::new();
    ResetFencesReq {
        fences: vec![fence_h],
    }
    .encode(&mut reset_w)
    .map_err(|e| format!("encode reset: {e}"))?;
    let reset_payload = reset_w.into_vec();

    let mut wait_w = BinWriter::new();
    WaitForFencesReq {
        fences: vec![fence_h],
        wait_all: true,
        timeout_ns: 5_000_000_000,
    }
    .encode(&mut wait_w)
    .map_err(|e| format!("encode wait: {e}"))?;
    let wait_payload = wait_w.into_vec();

    let warmup = 8usize;
    let mut epoch = 1u64;
    let mut shm_samples = Vec::with_capacity(compute_iters);

    // --- 4. Measure COHERENT_SHM Zero-Copy Compute ---
    for i in 0..(warmup + compute_iters) {
        let base = (i as u32).wrapping_mul(3);
        epoch += 1;
        let t0 = Instant::now();

        // SAFETY: `heap_ptr` is 4 KiB-aligned within `region`, GPU idle on `[0..buf_bytes)`.
        unsafe { write_coherent_u32s(heap_ptr, elem_count, base) };
        std::sync::atomic::fence(Ordering::Release);

        seq += 1;
        dev.dispatch_packet(
            op::OP_VK_RESET_FENCES,
            0,
            seq,
            0,
            &reset_payload,
            None,
            Some(status),
        );

        let mut sw = BinWriter::new();
        QueueSubmit2Req {
            queue_family_index: qf,
            queue_index: 0,
            fence_handle: fence_h,
            fence_signal_epoch: epoch,
            wait_semaphores: vec![],
            signal_semaphores: vec![],
            cmd_streams: vec![shm_hcmd.clone()],
        }
        .encode(&mut sw)
        .map_err(|e| format!("encode submit: {e}"))?;
        seq += 1;
        dev.dispatch_packet(
            op::OP_VK_QUEUE_SUBMIT2,
            0,
            seq,
            0,
            &sw.into_vec(),
            None,
            Some(status),
        );

        seq += 1;
        if dev
            .dispatch_packet(
                op::OP_VK_WAIT_FOR_FENCES,
                FLAG_SYNC_REPLY,
                seq,
                0,
                &wait_payload,
                None,
                Some(status),
            )
            .reply
            .as_ref()
            .map(|r| r.0)
            != Some(0)
        {
            return Err("COHERENT_SHM WaitForFences failed".into());
        }

        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: GPU fence completed above; indices 0 and `elem_count - 1` within `buf_bytes`.
        let first = unsafe { read_coherent_u32(heap_ptr, 0) };
        let last = unsafe { read_coherent_u32(heap_ptr, elem_count - 1) };
        let dt_ns = t0.elapsed().as_nanos() as u64;

        let exp_first = base.wrapping_mul(2).wrapping_add(7);
        let exp_last = base
            .wrapping_add((elem_count - 1) as u32)
            .wrapping_mul(2)
            .wrapping_add(7);
        if first != exp_first || last != exp_last {
            return Err(format!(
                "COHERENT_SHM compute verify failed: got ({first}, {last}), expected ({exp_first}, {exp_last})"
            ));
        }
        if i >= warmup {
            shm_samples.push(dt_ns);
        }
    }

    if status.read_sync_slot(7) != Some(epoch) {
        return Err(format!(
            "expected sync_slots[7] == {epoch}, got {:?}",
            status.read_sync_slot(7)
        ));
    }
    let sync_slot_poll = bench_sync_slot_poll(status, 7, sync_poll_iters);

    // --- 5. Measure Staged WriteMemoryRange + Compute + ReadMemoryRange ---
    let mut stg_samples = Vec::with_capacity(compute_iters);
    let mut host_input = vec![0u32; elem_count];
    let mut read_req_w = BinWriter::new();
    ReadMemoryRangeReq {
        memory_handle: stg_mem_h,
        offset: 0,
        size: buf_bytes,
    }
    .encode(&mut read_req_w);
    let read_req_payload = read_req_w.into_vec();

    for i in 0..(warmup + compute_iters) {
        let base = (i as u32).wrapping_mul(5);
        epoch += 1;
        let t0 = Instant::now();

        for (idx, slot) in host_input.iter_mut().enumerate() {
            *slot = base.wrapping_add(idx as u32);
        }
        let mut wr_w = BinWriter::new();
        WriteMemoryRangeReq {
            memory_handle: stg_mem_h,
            offset: 0,
            data: bytemuck::cast_slice(&host_input).to_vec(),
        }
        .encode(&mut wr_w)
        .map_err(|e| format!("encode WriteMemoryRange: {e}"))?;
        seq += 1;
        dev.dispatch_packet(
            op::OP_VK_WRITE_MEMORY_RANGE,
            0,
            seq,
            0,
            &wr_w.into_vec(),
            None,
            Some(status),
        );

        seq += 1;
        dev.dispatch_packet(
            op::OP_VK_RESET_FENCES,
            0,
            seq,
            0,
            &reset_payload,
            None,
            Some(status),
        );

        let mut sw = BinWriter::new();
        QueueSubmit2Req {
            queue_family_index: qf,
            queue_index: 0,
            fence_handle: fence_h,
            fence_signal_epoch: epoch,
            wait_semaphores: vec![],
            signal_semaphores: vec![],
            cmd_streams: vec![stg_hcmd.clone()],
        }
        .encode(&mut sw)
        .map_err(|e| format!("encode staged submit: {e}"))?;
        seq += 1;
        dev.dispatch_packet(
            op::OP_VK_QUEUE_SUBMIT2,
            0,
            seq,
            0,
            &sw.into_vec(),
            None,
            Some(status),
        );

        seq += 1;
        if dev
            .dispatch_packet(
                op::OP_VK_WAIT_FOR_FENCES,
                FLAG_SYNC_REPLY,
                seq,
                0,
                &wait_payload,
                None,
                Some(status),
            )
            .reply
            .as_ref()
            .map(|r| r.0)
            != Some(0)
        {
            return Err("Staged WaitForFences failed".into());
        }

        seq += 1;
        let rout = dev.dispatch_packet(
            op::OP_VK_READ_MEMORY_RANGE,
            FLAG_SYNC_REPLY,
            seq,
            0,
            &read_req_payload,
            None,
            Some(status),
        );
        let (_, rbytes) = rout
            .reply
            .ok_or_else(|| "missing ReadMemoryRange reply".to_string())?;
        let rresp = ReadMemoryRangeResp::decode(&mut BinReader::new(&rbytes))
            .map_err(|e| format!("decode ReadMemoryRangeResp: {e}"))?;
        if rresp.vk_result != 0 || rresp.data.len() != buf_bytes as usize {
            return Err("ReadMemoryRange failed or truncated".into());
        }
        let first =
            u32::from_le_bytes([rresp.data[0], rresp.data[1], rresp.data[2], rresp.data[3]]);
        let end = rresp.data.len();
        let last = u32::from_le_bytes([
            rresp.data[end - 4],
            rresp.data[end - 3],
            rresp.data[end - 2],
            rresp.data[end - 1],
        ]);
        let dt_ns = t0.elapsed().as_nanos() as u64;

        let exp_first = base.wrapping_mul(2).wrapping_add(7);
        let exp_last = base
            .wrapping_add((elem_count - 1) as u32)
            .wrapping_mul(2)
            .wrapping_add(7);
        if first != exp_first || last != exp_last {
            return Err(format!(
                "Staged compute verify failed: got ({first}, {last}), expected ({exp_first}, {exp_last})"
            ));
        }
        if i >= warmup {
            stg_samples.push(dt_ns);
        }
    }

    let (gfx_samples, gfx_fps) = graphics::run_graphics_readback_bench(
        &mut dev,
        status,
        &mut seq,
        heap_ptr,
        gfx_slab_offset,
        gfx_w,
        gfx_h,
        frame_bytes,
        gfx_frames,
    )?;

    // 22-stage reverse-order teardown frees COHERENT_SHM VkDeviceMemory BEFORE `region` unmaps!
    dev.destroy(Some(status));
    drop(dev);
    let _ = vram_ledger.unregister_vm("bench-vk13");

    Ok(LiveComputeAndGfxOut {
        compute_bytes: buf_bytes as usize,
        coherent_compute: LatencyStats::from_samples_ns(shm_samples),
        staged_compute: LatencyStats::from_samples_ns(stg_samples),
        sync_slot_poll,
        gfx_resolution: format!("{gfx_w}x{gfx_h}"),
        gfx_frame_latency: LatencyStats::from_samples_ns(gfx_samples),
        gfx_fps,
        golden_verified: true,
    })
}
