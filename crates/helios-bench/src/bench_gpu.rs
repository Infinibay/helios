//! Bench 4: Live RTX A5000 / Host GPU End-to-End Benchmarks via `helios-host`.
//!
//! Measures on the live host Vulkan GPU:
//! (a) Live `helios-host` SHM session: async fire-and-forget `OP_VK_CREATE_BUFFER` + `DESTROY`
//!     ops/sec vs sync round-trip `OP_VK_CREATE_BUFFER` (`FLAG_SYNC_REPLY`) ops/sec;
//! (b) `COHERENT_SHM` (`VK_EXT_external_memory_host`) zero-copy upload + GPU compute + readback
//!     latency vs staged `OP_VK_WRITE_MEMORY_RANGE` + compute + `OP_VK_READ_MEMORY_RANGE`;
//! (c) `HostStatusBlock.sync_slots` monotonic `fence_epoch` poll latency (~ns).

use crate::stats::LatencyStats;
use helios_host::{
    blake3_hash, partition_for_caps, run_shm_session, DrrScheduler, HeliosVramLedger, HostConfig,
    HostServices, HostVulkanInstance, PipelineCas, PresentIpcClient, SandboxMode, SpirvCas,
    VmVkDevice, DEFAULT_QUANTUM_NS,
};
use helios_proto::cmd_stream::{
    cmd_op, CmdBindDescriptorSetsHeader, CmdBindPipelineArgs, CmdDispatchArgs, CmdStreamWriter,
};
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::handle::{HandleType, HeliosHandle};
use helios_proto::opcodes as op;
use helios_proto::vulkan::{
    AllocateMemoryReq, BindMemoryBatchReq, BindMemoryEntry, CreateBufferReq, CreateContextReq,
    CreateContextResp, CreateDeviceReq, CreateDeviceResp, CreateFenceReq, CreateShaderModuleReq,
    DestroyHandleReq, QueueSubmit2Req, ReadMemoryRangeReq, ReadMemoryRangeResp,
    RegisterShmMemoryReq, ResetFencesReq, WaitForFencesReq, WriteMemoryRangeReq,
};
use helios_shm::{
    HeliosPacketHeader, ShmGuestSession, ShmHostSession, ShmLayoutConfig, ShmRegion,
    FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_TIMELINE_SLOTS, FLAG_SYNC_REPLY,
};
use serde::Serialize;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

// Vulkan raw constants (avoiding direct `ash` dependency in `helios-bench`).
const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;

#[derive(Debug, Clone, Serialize)]
pub struct GpuBenchReport {
    pub gpu_available: bool,
    pub gpu_name: String,
    pub coherent_shm_active: bool,
    pub robustness2_enabled: bool,
    pub super_slab_size_mib: u64,
    pub note: Option<String>,
    pub sync_slot_poll_latency: LatencyStats,
    pub async_create_buffer_ops_per_sec: Option<f64>,
    pub sync_create_buffer_ops_per_sec: Option<f64>,
    pub async_vs_sync_speedup_x: Option<f64>,
    pub compute_payload_bytes: usize,
    pub coherent_shm_compute: Option<LatencyStats>,
    pub staged_compute: Option<LatencyStats>,
    pub coherent_vs_staged_speedup_p50_x: Option<f64>,
}

/// Minimal valid SPIR-V 1.0 compute shader (`layout(local_size_x = 1) in;`) that reads
/// `buf.data[gl_GlobalInvocationID.x]` from `set=0, binding=0` storage buffer and writes
/// `val * 2u + 7u` back in place.
fn compute_double_plus_7_spirv() -> Vec<u8> {
    #[inline]
    fn inst(opcode: u16, words: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + words.len());
        out.push((((1 + words.len()) as u32) << 16) | (opcode as u32));
        out.extend_from_slice(words);
        out
    }

    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 24, 0];
    w.extend(inst(17, &[1])); // OpCapability Shader
    w.extend(inst(14, &[0, 1])); // OpMemoryModel Logical GLSL450
    w.extend(inst(15, &[5, 16, u32::from_le_bytes(*b"main"), 0, 10])); // OpEntryPoint GLCompute
    w.extend(inst(16, &[16, 17, 1, 1, 1])); // OpExecutionMode LocalSize 1 1 1
    w.extend(inst(71, &[4, 6, 4])); // ArrayStride 4
    w.extend(inst(72, &[5, 0, 35, 0])); // Offset 0
    w.extend(inst(71, &[5, 3])); // BufferBlock
    w.extend(inst(71, &[7, 34, 0])); // DescriptorSet 0
    w.extend(inst(71, &[7, 33, 0])); // Binding 0
    w.extend(inst(71, &[10, 11, 28])); // BuiltIn GlobalInvocationId
    w.extend(inst(19, &[1]));
    w.extend(inst(33, &[2, 1]));
    w.extend(inst(21, &[3, 32, 0]));
    w.extend(inst(29, &[4, 3]));
    w.extend(inst(30, &[5, 4]));
    w.extend(inst(32, &[6, 2, 5]));
    w.extend(inst(59, &[6, 7, 2]));
    w.extend(inst(23, &[8, 3, 3]));
    w.extend(inst(32, &[9, 1, 8]));
    w.extend(inst(59, &[9, 10, 1]));
    w.extend(inst(43, &[3, 11, 0]));
    w.extend(inst(43, &[3, 12, 2]));
    w.extend(inst(43, &[3, 13, 7]));
    w.extend(inst(32, &[14, 1, 3]));
    w.extend(inst(32, &[15, 2, 3]));
    w.extend(inst(54, &[1, 16, 0, 2]));
    w.extend(inst(248, &[17]));
    w.extend(inst(65, &[14, 18, 10, 11]));
    w.extend(inst(61, &[3, 19, 18]));
    w.extend(inst(65, &[15, 20, 7, 11, 19]));
    w.extend(inst(61, &[3, 21, 20]));
    w.extend(inst(132, &[3, 22, 21, 12]));
    w.extend(inst(128, &[3, 23, 22, 13]));
    w.extend(inst(62, &[20, 23]));
    w.extend(inst(253, &[]));
    w.extend(inst(56, &[]));

    let mut bytes = Vec::with_capacity(w.len() * 4);
    for word in w {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Benchmarks `HostStatusBlock::read_sync_slot` monotonic `fence_epoch` polling (~ns).
pub fn bench_sync_slot_poll(
    status: &helios_shm::HostStatusBlock,
    slot: u16,
    iters: usize,
) -> LatencyStats {
    let mut samples = Vec::with_capacity(iters);
    let mut acc = 0u64;
    for _ in 0..iters {
        let t0 = Instant::now();
        let v = status.read_sync_slot(slot).unwrap_or(0);
        let dt = t0.elapsed().as_nanos() as u64;
        acc = acc.wrapping_add(black_box(v));
        samples.push(dt);
    }
    black_box(acc);
    LatencyStats::from_samples_ns(samples)
}

/// Bench 4a: Live `helios-host` SHM session comparing fire-and-forget async resource creation
/// (`OP_VK_CREATE_BUFFER` + `DESTROY`, `FLAG_SYNC_REPLY = 0`) vs synchronous round-trip.
fn bench_live_shm_async_vs_sync(
    async_ops: usize,
    sync_ops: usize,
) -> Result<(String, bool, bool, u64, f64, f64), String> {
    let shm_size = 64 * 1024 * 1024u64;
    let region = ShmRegion::create_memfd("helios-bench-gpu-shm", shm_size)
        .map_err(|e| format!("create_memfd: {e}"))?;
    let cfg = ShmLayoutConfig {
        total_shm_size: shm_size,
        queue_count: 1,
        ..ShmLayoutConfig::default()
    };
    let shm_host = ShmHostSession::init(region.clone(), cfg)
        .map_err(|e| format!("ShmHostSession::init: {e}"))?;

    let services = HostServices::new(HostConfig {
        cache_root: None,
        present_sock_path: None,
        sandbox_mode: SandboxMode::ProcessPerVm,
        ..HostConfig::default()
    })
    .map_err(|e| format!("HostServices::new: {e}"))?;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let host_thread = thread::spawn(move || {
        run_shm_session(shm_host, "bench-shm-vm".to_owned(), services, stop_bg)
    });

    let mut guest = ShmGuestSession::attach(
        region,
        FEAT_COHERENT_SHM | FEAT_BULK_ARENA | FEAT_TIMELINE_SLOTS,
        1,
        Duration::from_secs(5),
    )
    .map_err(|e| format!("ShmGuestSession::attach: {e}"))?;
    let mut ch = guest
        .take_queue_channel(0, None)
        .map_err(|e| format!("take_queue_channel: {e}"))?;

    let mut reply_buf = Vec::with_capacity(8192);
    let p_off = HeliosPacketHeader::SIZE;

    // 1. CreateContext -> query live GPU snapshot.
    let mut w = BinWriter::new();
    CreateContextReq {
        app_name: "helios-bench".to_owned(),
        api_version: VK_API_VERSION_1_3,
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreateContextReq: {e}"))?;
    let seq = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_CTRL_CREATE_CONTEXT,
            FLAG_SYNC_REPLY,
            seq,
            0,
            &w.into_vec(),
            Some(Duration::from_secs(5)),
        )
        .map_err(|e| format!("push CreateContext: {e}"))?;
    let hdr = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
        .map_err(|e| format!("pop CreateContext: {e}"))?
        .ok_or_else(|| "timeout waiting CreateContext".to_string())?;
    let ctx_resp =
        CreateContextResp::decode(&mut BinReader::new(&reply_buf[p_off..p_off + hdr.payload_len as usize]))
            .map_err(|e| format!("decode CreateContextResp: {e}"))?;
    let gpu_name = ctx_resp.snapshot.device_name.clone();
    let robustness2 = ctx_resp.snapshot.robustness2_enabled;
    let ctx_id = ctx_resp.context_id;

    // 2. CreateDevice -> activate real host Vulkan 1.3 device + COHERENT_SHM super-slabs.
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
    .map_err(|e| format!("encode CreateDeviceReq: {e}"))?;
    let seq = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_VK_CREATE_DEVICE,
            FLAG_SYNC_REPLY,
            seq,
            ctx_id,
            &w.into_vec(),
            Some(Duration::from_secs(5)),
        )
        .map_err(|e| format!("push CreateDevice: {e}"))?;
    let hdr = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
        .map_err(|e| format!("pop CreateDevice: {e}"))?
        .ok_or_else(|| "timeout waiting CreateDevice".to_string())?;
    let dev_resp =
        CreateDeviceResp::decode(&mut BinReader::new(&reply_buf[p_off..p_off + hdr.payload_len as usize]))
            .map_err(|e| format!("decode CreateDeviceResp: {e}"))?;
    if dev_resp.vk_result != 0 {
        return Err(format!("CreateDevice failed: vk_result={}", dev_resp.vk_result));
    }

    // 3. Fire-and-forget async CreateBuffer + DestroyBuffer over SHM SPSC ring.
    let t_async = Instant::now();
    for i in 0..async_ops {
        let slot = (i % 1024) as u32;
        let gen = ((i / 1024) as u16).wrapping_add(1).max(1);
        let bh = HeliosHandle::pack(HandleType::Buffer, 1, gen, slot);

        let mut cw = BinWriter::new();
        CreateBufferReq {
            buffer_handle: bh,
            flags: 0,
            size: 4096,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: 0,
        }
        .encode(&mut cw);
        let s1 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_CREATE_BUFFER,
                0, // Fire-and-forget!
                s1,
                ctx_id,
                &cw.into_vec(),
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("async CreateBuffer: {e}"))?;

        let mut dw = BinWriter::new();
        DestroyHandleReq { handle: bh }.encode(&mut dw);
        let s2 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_DESTROY_BUFFER,
                0, // Fire-and-forget!
                s2,
                ctx_id,
                &dw.into_vec(),
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("async DestroyBuffer: {e}"))?;
    }
    // Drain all async operations with a single trailing sync ping.
    let drain_seq = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_CTRL_PING,
            FLAG_SYNC_REPLY,
            drain_seq,
            ctx_id,
            b"sync",
            Some(Duration::from_secs(5)),
        )
        .map_err(|e| format!("drain ping: {e}"))?;
    let _ = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
        .map_err(|e| format!("drain pop: {e}"))?
        .ok_or_else(|| "drain timeout".to_string())?;
    let async_elapsed_s = t_async.elapsed().as_secs_f64().max(1e-9);
    let async_ops_per_sec = (async_ops as f64 * 2.0) / async_elapsed_s;

    // 4. Synchronous round-trip CreateBuffer + DestroyBuffer (`FLAG_SYNC_REPLY`) over same SHM.
    let t_sync = Instant::now();
    for i in 0..sync_ops {
        let slot = (i % 1024) as u32;
        let gen = ((i / 1024) as u16).wrapping_add(100).max(1);
        let bh = HeliosHandle::pack(HandleType::Buffer, 1, gen, slot);

        let mut cw = BinWriter::new();
        CreateBufferReq {
            buffer_handle: bh,
            flags: 0,
            size: 4096,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: 0,
        }
        .encode(&mut cw);
        let s1 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_CREATE_BUFFER,
                FLAG_SYNC_REPLY,
                s1,
                ctx_id,
                &cw.into_vec(),
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("sync CreateBuffer: {e}"))?;
        let _ = ch
            .comp_rx
            .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
            .map_err(|e| format!("sync CreateBuffer pop: {e}"))?
            .ok_or_else(|| "sync CreateBuffer timeout".to_string())?;

        let mut dw = BinWriter::new();
        DestroyHandleReq { handle: bh }.encode(&mut dw);
        let s2 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_DESTROY_BUFFER,
                FLAG_SYNC_REPLY,
                s2,
                ctx_id,
                &dw.into_vec(),
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("sync DestroyBuffer: {e}"))?;
        let _ = ch
            .comp_rx
            .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
            .map_err(|e| format!("sync DestroyBuffer pop: {e}"))?
            .ok_or_else(|| "sync DestroyBuffer timeout".to_string())?;
    }
    let sync_elapsed_s = t_sync.elapsed().as_secs_f64().max(1e-9);
    let sync_ops_per_sec = (sync_ops as f64 * 2.0) / sync_elapsed_s;

    // Clean shutdown.
    let shut_seq = ch.cmd_tx.alloc_seq();
    let _ = ch.cmd_tx.push_blocking(
        op::OP_CTRL_SHUTDOWN,
        FLAG_SYNC_REPLY,
        shut_seq,
        ctx_id,
        &[],
        Some(Duration::from_secs(2)),
    );
    let _ = ch.comp_rx.pop_blocking(&mut reply_buf, Some(Duration::from_secs(2)));
    stop.store(true, Ordering::Release);
    host_thread
        .join()
        .map_err(|_| "host SHM thread panicked".to_string())?
        .map_err(|e| format!("host SHM session error: {e}"))?;

    Ok((
        gpu_name,
        dev_resp.coherent_shm_active,
        robustness2,
        dev_resp.super_slab_size / (1024 * 1024),
        async_ops_per_sec,
        sync_ops_per_sec,
    ))
}

/// Helper encapsulating the single audited `unsafe` slice view over `COHERENT_SHM` heap bytes.
///
/// # Safety
/// `heap_ptr` must be 4-byte aligned and valid for reads/writes of `count` `u32` elements inside
/// the caller's live `ShmRegion` mapping, with exclusive access while no GPU dispatch is in flight.
unsafe fn coherent_shm_u32_slice_mut<'a>(heap_ptr: *mut u8, count: usize) -> &'a mut [u32] {
    debug_assert!((heap_ptr as usize).is_multiple_of(4));
    // SAFETY: Caller guarantees alignment, bounds, lifetime, and synchronization against GPU work.
    unsafe { std::slice::from_raw_parts_mut(heap_ptr.cast::<u32>(), count) }
}

/// Bench 4b & 4c: Live RTX A5000 `COHERENT_SHM` (`VK_EXT_external_memory_host`) zero-copy
/// upload + GPU compute + readback vs staged `WriteMemoryRange` + compute + `ReadMemoryRange`,
/// plus live `HostStatusBlock.sync_slots` monotonic `fence_epoch` poll latency.
fn bench_live_compute_coherent_vs_staged(
    iters: usize,
    sync_poll_iters: usize,
) -> Result<(usize, LatencyStats, LatencyStats, LatencyStats), String> {
    let elem_count: usize = 16_384; // 64 KiB compute buffer (16,384 u32 elements)
    let buf_bytes: u64 = (elem_count * 4) as u64;

    let vk_inst =
        Arc::new(HostVulkanInstance::new().map_err(|e| format!("HostVulkanInstance: {e}"))?);
    let gpu = vk_inst.select_gpu(0);

    let shm_size = 64 * 1024 * 1024u64;
    let region = ShmRegion::create_memfd("helios-bench-compute", shm_size)
        .map_err(|e| format!("create_memfd: {e}"))?;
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
    if heap_len < buf_bytes as usize {
        return Err("COHERENT_SHM heap smaller than compute buffer".into());
    }

    let vram_ledger = Arc::new(HeliosVramLedger::new(gpu.device_local_vram_bytes));
    vram_ledger.register_vm("bench-compute", 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
    let scheduler = Arc::new(DrrScheduler::new(DEFAULT_QUANTUM_NS));
    scheduler.register_vm("bench-compute", 1);
    let spirv_cas = Arc::new(SpirvCas::new(16 * 1024 * 1024));
    let pipeline_cas = Arc::new(PipelineCas::new(
        &partition_for_caps(gpu),
        None,
        16 * 1024 * 1024,
    ));

    let mut dev = VmVkDevice::new(
        "bench-compute",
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

    let dev_resp = dev.create_device_response();
    if !dev_resp.coherent_shm_active {
        dev.destroy(Some(region.status_block()));
        let _ = vram_ledger.unregister_vm("bench-compute");
        return Err("COHERENT_SHM (VK_EXT_external_memory_host) not active on this GPU".into());
    }

    // Shared compute shader module.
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
    .map_err(|e| format!("encode shader: {e}"))?;
    let sh_out = dev.dispatch_packet(
        op::OP_VK_CREATE_SHADER_MODULE,
        FLAG_SYNC_REPLY,
        1,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
    );
    if sh_out.reply.as_ref().map(|r| r.0) != Some(0) {
        return Err("CreateShaderModule failed".into());
    }

    // --- Path A setup: COHERENT_SHM zero-copy buffer + pipeline ---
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
    dev.dispatch_packet(
        op::OP_VK_REGISTER_SHM_MEMORY,
        0,
        2,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
    );

    let mut w = BinWriter::new();
    CreateBufferReq {
        buffer_handle: shm_buf_h,
        flags: 0,
        size: buf_bytes,
        usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sharing_mode: 0,
    }
    .encode(&mut w);
    dev.dispatch_packet(
        op::OP_VK_CREATE_BUFFER,
        0,
        3,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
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
    dev.dispatch_packet(
        op::OP_VK_BIND_BUFFER_MEMORY2,
        0,
        4,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
    );

    let shm_dsl = HeliosHandle::pack(HandleType::DescriptorSetLayout, 1, 1, 0);
    let shm_pl = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 0);
    let shm_pipe = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 0);
    let shm_dp = HeliosHandle::pack(HandleType::DescriptorPool, 1, 1, 0);
    let shm_ds = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 0);
    dev.install_test_compute_pipeline(
        sh_h, shm_dsl, shm_pl, shm_pipe, shm_dp, shm_ds, shm_buf_h,
    )
    .map_err(|e| format!("install shm pipeline: {e}"))?;

    // --- Path B setup: Staged host-visible memory (`WriteMemoryRange`/`ReadMemoryRange`) ---
    let stg_mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 1);
    let stg_buf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 1);
    let mut w = BinWriter::new();
    AllocateMemoryReq {
        memory_handle: stg_mem_h,
        allocation_size: buf_bytes,
        memory_type_index: 1, // HOST_VISIBLE | HOST_COHERENT
        allocate_flags: 0,
        dedicated_image: HeliosHandle::NULL,
        dedicated_buffer: HeliosHandle::NULL,
    }
    .encode(&mut w);
    let alloc_out = dev.dispatch_packet(
        op::OP_VK_ALLOCATE_MEMORY,
        FLAG_SYNC_REPLY,
        5,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
    );
    if alloc_out.reply.as_ref().map(|r| r.0) != Some(0) {
        return Err("AllocateMemory for staged compute failed".into());
    }

    let mut w = BinWriter::new();
    CreateBufferReq {
        buffer_handle: stg_buf_h,
        flags: 0,
        size: buf_bytes,
        usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sharing_mode: 0,
    }
    .encode(&mut w);
    dev.dispatch_packet(
        op::OP_VK_CREATE_BUFFER,
        0,
        6,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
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
    dev.dispatch_packet(
        op::OP_VK_BIND_BUFFER_MEMORY2,
        0,
        7,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
    );

    let stg_dsl = HeliosHandle::pack(HandleType::DescriptorSetLayout, 1, 1, 1);
    let stg_pl = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 1);
    let stg_pipe = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 1);
    let stg_dp = HeliosHandle::pack(HandleType::DescriptorPool, 1, 1, 1);
    let stg_ds = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 1);
    dev.install_test_compute_pipeline(
        sh_h, stg_dsl, stg_pl, stg_pipe, stg_dp, stg_ds, stg_buf_h,
    )
    .map_err(|e| format!("install staged pipeline: {e}"))?;

    // Fence bound to sync_slots[7] for monotonic fence_epoch tracking.
    let fence_h = HeliosHandle::pack(HandleType::Fence, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateFenceReq {
        fence_handle: fence_h,
        signaled: false,
        sync_slot_idx: 7,
    }
    .encode(&mut w);
    dev.dispatch_packet(
        op::OP_VK_CREATE_FENCE,
        0,
        8,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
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

    let mut reset_bytes = BinWriter::new();
    ResetFencesReq {
        fences: vec![fence_h],
    }
    .encode(&mut reset_bytes)
    .map_err(|e| format!("encode reset: {e}"))?;
    let reset_payload = reset_bytes.into_vec();

    let mut wait_bytes = BinWriter::new();
    WaitForFencesReq {
        fences: vec![fence_h],
        wait_all: true,
        timeout_ns: 5_000_000_000,
    }
    .encode(&mut wait_bytes)
    .map_err(|e| format!("encode wait: {e}"))?;
    let wait_payload = wait_bytes.into_vec();

    let warmup = 10usize;
    let mut seq = 100u64;
    let mut epoch = 1u64;
    let mut shm_samples = Vec::with_capacity(iters);

    // --- Measure Path A: Zero-Copy COHERENT_SHM Upload + Compute + Readback ---
    for i in 0..(warmup + iters) {
        let base = (i as u32).wrapping_mul(3);
        epoch += 1;
        let t0 = Instant::now();

        // Direct guest-to-GPU memory write into COHERENT_SHM (0 RPC copies!).
        // SAFETY: `heap_ptr` is 4096-byte aligned within `region` (`heap_len >= elem_count * 4`),
        // and the previous fence wait completed so the GPU is idle on this buffer.
        {
            let slice = unsafe { coherent_shm_u32_slice_mut(heap_ptr, elem_count) };
            for (idx, slot) in slice.iter_mut().enumerate() {
                *slot = base.wrapping_add(idx as u32);
            }
        }
        std::sync::atomic::fence(Ordering::Release);

        seq += 1;
        dev.dispatch_packet(
            op::OP_VK_RESET_FENCES,
            0,
            seq,
            0,
            &reset_payload,
            None,
            Some(region.status_block()),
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
            Some(region.status_block()),
        );

        seq += 1;
        let wout = dev.dispatch_packet(
            op::OP_VK_WAIT_FOR_FENCES,
            FLAG_SYNC_REPLY,
            seq,
            0,
            &wait_payload,
            None,
            Some(region.status_block()),
        );
        if wout.reply.as_ref().map(|r| r.0) != Some(0) {
            return Err("COHERENT_SHM WaitForFences failed".into());
        }

        // Direct GPU-to-guest memory read from COHERENT_SHM (0 RPC copies!).
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: GPU fence completed above; slice bounds verified at init.
        let (first, last) = unsafe {
            let slice = coherent_shm_u32_slice_mut(heap_ptr, elem_count);
            (slice[0], slice[elem_count - 1])
        };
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

    // Verify HostStatusBlock.sync_slots[7] carries exact latest `epoch`, then bench poll latency!
    if region.status_block().read_sync_slot(7) != Some(epoch) {
        return Err(format!(
            "expected sync_slots[7] == {epoch}, got {:?}",
            region.status_block().read_sync_slot(7)
        ));
    }
    let sync_slot_poll = bench_sync_slot_poll(region.status_block(), 7, sync_poll_iters);

    // --- Measure Path B: Staged WriteMemoryRange + Compute + ReadMemoryRange ---
    let mut stg_samples = Vec::with_capacity(iters);
    let mut host_input = vec![0u32; elem_count];
    let mut read_req_w = BinWriter::new();
    ReadMemoryRangeReq {
        memory_handle: stg_mem_h,
        offset: 0,
        size: buf_bytes,
    }
    .encode(&mut read_req_w);
    let read_req_payload = read_req_w.into_vec();

    for i in 0..(warmup + iters) {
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
            Some(region.status_block()),
        );

        seq += 1;
        dev.dispatch_packet(
            op::OP_VK_RESET_FENCES,
            0,
            seq,
            0,
            &reset_payload,
            None,
            Some(region.status_block()),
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
            Some(region.status_block()),
        );

        seq += 1;
        let wout = dev.dispatch_packet(
            op::OP_VK_WAIT_FOR_FENCES,
            FLAG_SYNC_REPLY,
            seq,
            0,
            &wait_payload,
            None,
            Some(region.status_block()),
        );
        if wout.reply.as_ref().map(|r| r.0) != Some(0) {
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
            Some(region.status_block()),
        );
        let (_, rbytes) = rout
            .reply
            .ok_or_else(|| "missing ReadMemoryRange reply".to_string())?;
        let rresp = ReadMemoryRangeResp::decode(&mut BinReader::new(&rbytes))
            .map_err(|e| format!("decode ReadMemoryRangeResp: {e}"))?;
        if rresp.vk_result != 0 || rresp.data.len() != buf_bytes as usize {
            return Err("ReadMemoryRange failed or truncated".into());
        }
        let first = u32::from_le_bytes(rresp.data[0..4].try_into().unwrap());
        let last = u32::from_le_bytes(
            rresp.data[rresp.data.len() - 4..rresp.data.len()]
                .try_into()
                .unwrap(),
        );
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

    // 22-stage reverse-order teardown frees COHERENT_SHM VkDeviceMemory BEFORE `region` unmaps!
    dev.destroy(Some(region.status_block()));
    drop(dev);
    let _ = vram_ledger.unregister_vm("bench-compute");

    Ok((
        buf_bytes as usize,
        LatencyStats::from_samples_ns(shm_samples),
        LatencyStats::from_samples_ns(stg_samples),
        sync_slot_poll,
    ))
}

pub fn run(quick: bool) -> Result<GpuBenchReport, String> {
    let (async_ops, sync_ops, compute_iters, sync_poll_iters) = if quick {
        (500, 100, 20, 2_000)
    } else {
        (10_000, 1_000, 200, 20_000)
    };

    // Probe host Vulkan availability gracefully so headless CI without a GPU still works.
    if HostVulkanInstance::new().is_err() {
        let layout = ShmLayoutConfig::compact_for_testing(1);
        let region = ShmRegion::create_memfd("helios-bench-syncslot-fallback", layout.total_shm_size)
            .map_err(|e| format!("create_memfd: {e}"))?;
        let host = ShmHostSession::init(region, layout)
            .map_err(|e| format!("ShmHostSession::init: {e}"))?;
        host.status_block().write_sync_slot(0, 42);
        let poll = bench_sync_slot_poll(host.status_block(), 0, sync_poll_iters);
        return Ok(GpuBenchReport {
            gpu_available: false,
            gpu_name: "no Vulkan GPU detected".to_string(),
            coherent_shm_active: false,
            robustness2_enabled: false,
            super_slab_size_mib: 0,
            note: Some("No Vulkan host GPU detected; ran HostStatusBlock.sync_slots poll only.".into()),
            sync_slot_poll_latency: poll,
            async_create_buffer_ops_per_sec: None,
            sync_create_buffer_ops_per_sec: None,
            async_vs_sync_speedup_x: None,
            compute_payload_bytes: 0,
            coherent_shm_compute: None,
            staged_compute: None,
            coherent_vs_staged_speedup_p50_x: None,
        });
    }

    let (gpu_name, coherent_active, robustness2, super_slab_mib, async_ops_s, sync_ops_s) =
        bench_live_shm_async_vs_sync(async_ops, sync_ops)?;

    let async_vs_sync = if sync_ops_s > 0.0 {
        Some(async_ops_s / sync_ops_s)
    } else {
        None
    };

    let (compute_bytes, coherent_compute, staged_compute, sync_slot_poll) =
        bench_live_compute_coherent_vs_staged(compute_iters, sync_poll_iters)?;

    let coherent_vs_staged = if coherent_compute.p50_ns > 0 {
        Some(staged_compute.p50_ns as f64 / coherent_compute.p50_ns as f64)
    } else {
        None
    };

    Ok(GpuBenchReport {
        gpu_available: true,
        gpu_name,
        coherent_shm_active: coherent_active,
        robustness2_enabled: robustness2,
        super_slab_size_mib: super_slab_mib,
        note: None,
        sync_slot_poll_latency: sync_slot_poll,
        async_create_buffer_ops_per_sec: Some(async_ops_s),
        sync_create_buffer_ops_per_sec: Some(sync_ops_s),
        async_vs_sync_speedup_x: async_vs_sync,
        compute_payload_bytes: compute_bytes,
        coherent_shm_compute: Some(coherent_compute),
        staged_compute: Some(staged_compute),
        coherent_vs_staged_speedup_p50_x: coherent_vs_staged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_gpu_bench_quick_passes() {
        let rep = run(true).expect("live GPU bench quick should succeed");
        assert_eq!(rep.sync_slot_poll_latency.samples, 2_000);
        if rep.gpu_available {
            assert!(!rep.gpu_name.is_empty());
            assert!(rep.async_create_buffer_ops_per_sec.unwrap_or(0.0) > 0.0);
            assert!(rep.sync_create_buffer_ops_per_sec.unwrap_or(0.0) > 0.0);
            assert!(rep.coherent_shm_compute.is_some());
            assert!(rep.staged_compute.is_some());
        }
    }
}
