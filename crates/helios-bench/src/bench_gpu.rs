//! Bench 4: Live RTX A5000 / Host GPU End-to-End Benchmarks via `helios-host`.
//!
//! Measures on the live host Vulkan 1.3 GPU with ZERO shortcut helpers:
//! (a) Live `helios-host` SHM session: async fire-and-forget `OP_VK_CREATE_BUFFER` + `DESTROY`
//!     ops/sec vs sync round-trip + live C2 G2H/H2G Bulk Arena (`384 KiB` > 256 KiB) spillover;
//! (b) Real Vulkan 1.3 compute pipeline (`CreateShaderModule` + `CreateDescriptorSetLayout` +
//!     `CreatePipelineLayout` + `CreateComputePipelines` + `AllocateDescriptorSets` +
//!     `UpdateDescriptorSets` + `HCMD` dispatch) comparing `COHERENT_SHM` zero-copy vs staged copy;
//! (c) Real Vulkan 1.3 graphics render-pass + triangle draw + `ReadbackShm` golden-pixel frame
//!     benchmark (`[255,0,0,255]` RED corner, `[0,255,0,255]` GREEN triangle center);
//! (d) `HostStatusBlock.sync_slots` monotonic `fence_epoch` poll latency (~ns).

use crate::stats::{create_bench_shm, LatencyStats};
use helios_host::{
    blake3_hash, partition_for_caps, run_shm_session, DrrScheduler, HeliosVramLedger, HostConfig,
    HostServices, HostVulkanInstance, PipelineCas, PresentIpcClient, SandboxMode, SpirvCas,
    VmVkDevice, DEFAULT_QUANTUM_NS,
};
use helios_proto::cmd_stream::{
    cmd_op, CmdBeginRenderPassHeader, CmdBindDescriptorSetsHeader, CmdBindPipelineArgs,
    CmdClearValuePod, CmdDispatchArgs, CmdDrawArgs, CmdRect2DPod, CmdStreamWriter, CmdViewportPod,
};
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::handle::{HandleType, HeliosHandle};
use helios_proto::opcodes as op;
use helios_proto::present::{
    PresentMode, WsiCreateSwapchainReq, WsiCreateSwapchainResp, WsiPresentReq, WsiPresentResp,
};
use helios_proto::vulkan::{
    AllocateDescriptorSetsReq, AllocateMemoryReq, AttachmentDescriptionDesc,
    AttachmentReferenceDesc, BindMemoryBatchReq, BindMemoryEntry, ComputePipelineDesc,
    CreateBufferReq, CreateComputePipelinesReq, CreateContextReq, CreateContextResp,
    CreateDescriptorPoolReq, CreateDescriptorSetLayoutReq, CreateDeviceReq, CreateDeviceResp,
    CreateFenceReq, CreateFramebufferReq, CreateGraphicsPipelinesReq, CreateImageViewReq,
    CreatePipelineLayoutReq, CreateRenderPassReq, CreateShaderModuleReq, DescriptorBufferInfoDesc,
    DescriptorPoolSizeDesc, DescriptorSetLayoutBindingDesc, DestroyHandleReq, GraphicsPipelineDesc,
    PipelineColorBlendAttachmentDesc, PipelineShaderStageDesc, QueueSubmit2Req, ReadMemoryRangeReq,
    ReadMemoryRangeResp, RegisterShmMemoryReq, ResetFencesReq, SubpassDescriptionDesc,
    UpdateDescriptorSetsReq, WaitForFencesReq, WriteDescriptorSetDesc, WriteMemoryRangeReq,
};
use helios_proto::{decode_bulk_ref, encode_bulk_ref};
use helios_shm::{
    HeliosPacketHeader, ShmGuestSession, ShmHostSession, ShmLayoutConfig, StatusBlockRef,
    FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_TIMELINE_SLOTS, FLAG_BULK_REF, FLAG_ERROR,
    FLAG_SYNC_REPLY,
};
use serde::Serialize;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

// Vulkan raw constants (avoiding direct `ash` dependency in `helios-bench`).
const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);
const VK_FORMAT_R8G8B8A8_UNORM: i32 = 37;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: u32 = 0x0000_0010;
const VK_IMAGE_VIEW_TYPE_2D: i32 = 1;
const VK_IMAGE_ASPECT_COLOR_BIT: u32 = 0x0000_0001;
const VK_IMAGE_LAYOUT_UNDEFINED: i32 = 0;
const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: i32 = 2;
const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: i32 = 1_000_001_002;
const VK_ATTACHMENT_LOAD_OP_CLEAR: i32 = 1;
const VK_ATTACHMENT_LOAD_OP_DONT_CARE: i32 = 2;
const VK_ATTACHMENT_STORE_OP_STORE: i32 = 0;
const VK_ATTACHMENT_STORE_OP_DONT_CARE: i32 = 1;
const VK_SAMPLE_COUNT_1_BIT: u32 = 1;
const VK_PIPELINE_BIND_POINT_GRAPHICS: u32 = 0;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_SHADER_STAGE_VERTEX_BIT: u32 = 0x0000_0001;
const VK_SHADER_STAGE_FRAGMENT_BIT: u32 = 0x0000_0010;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: i32 = 7;
const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: i32 = 3;
const VK_POLYGON_MODE_FILL: i32 = 0;
const VK_CULL_MODE_NONE: u32 = 0;
const VK_FRONT_FACE_COUNTER_CLOCKWISE: i32 = 0;
const VK_COMPARE_OP_ALWAYS: i32 = 7;
const VK_BLEND_FACTOR_ZERO: i32 = 0;
const VK_BLEND_FACTOR_ONE: i32 = 1;
const VK_BLEND_OP_ADD: i32 = 0;
const VK_COLOR_COMPONENT_RGBA_BITS: u32 = 0xF;
const VK_DYNAMIC_STATE_VIEWPORT: i32 = 0;
const VK_DYNAMIC_STATE_SCISSOR: i32 = 1;
const VK_SUBPASS_CONTENTS_INLINE: i32 = 0;
const VK_PRESENT_MODE_FIFO_KHR: i32 = 2;
const VK_WHOLE_SIZE: u64 = u64::MAX;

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
    pub live_bulk_spillover_bytes: usize,
    pub live_bulk_spillover_rtt: Option<LatencyStats>,
    pub live_bulk_spillover_gb_per_sec: Option<f64>,
    pub compute_payload_bytes: usize,
    pub coherent_shm_compute: Option<LatencyStats>,
    pub staged_compute: Option<LatencyStats>,
    pub coherent_vs_staged_speedup_p50_x: Option<f64>,
    pub graphics_frame_resolution: String,
    pub graphics_triangle_readback_shm: Option<LatencyStats>,
    pub graphics_triangle_fps: Option<f64>,
    pub graphics_golden_pixels_verified: bool,
}

fn push_spv_inst(w: &mut Vec<u32>, opcode: u16, words: &[u32]) {
    w.push((((1 + words.len()) as u32) << 16) | (opcode as u32));
    w.extend_from_slice(words);
}

fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Minimal valid SPIR-V 1.0 compute shader (`layout(local_size_x = 1) in;`) that reads
/// `buf.data[gl_GlobalInvocationID.x]` from `set=0, binding=0` storage buffer and writes
/// `val * 2u + 7u` back in place.
fn compute_double_plus_7_spirv() -> Vec<u8> {
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 24, 0];
    push_spv_inst(&mut w, 17, &[1]);
    push_spv_inst(&mut w, 14, &[0, 1]);
    push_spv_inst(&mut w, 15, &[5, 16, u32::from_le_bytes(*b"main"), 0, 10]);
    push_spv_inst(&mut w, 16, &[16, 17, 1, 1, 1]);
    push_spv_inst(&mut w, 71, &[4, 6, 4]);
    push_spv_inst(&mut w, 72, &[5, 0, 35, 0]);
    push_spv_inst(&mut w, 71, &[5, 3]);
    push_spv_inst(&mut w, 71, &[7, 34, 0]);
    push_spv_inst(&mut w, 71, &[7, 33, 0]);
    push_spv_inst(&mut w, 71, &[10, 11, 28]);
    push_spv_inst(&mut w, 19, &[1]);
    push_spv_inst(&mut w, 33, &[2, 1]);
    push_spv_inst(&mut w, 21, &[3, 32, 0]);
    push_spv_inst(&mut w, 29, &[4, 3]);
    push_spv_inst(&mut w, 30, &[5, 4]);
    push_spv_inst(&mut w, 32, &[6, 2, 5]);
    push_spv_inst(&mut w, 59, &[6, 7, 2]);
    push_spv_inst(&mut w, 23, &[8, 3, 3]);
    push_spv_inst(&mut w, 32, &[9, 1, 8]);
    push_spv_inst(&mut w, 59, &[9, 10, 1]);
    push_spv_inst(&mut w, 43, &[3, 11, 0]);
    push_spv_inst(&mut w, 43, &[3, 12, 2]);
    push_spv_inst(&mut w, 43, &[3, 13, 7]);
    push_spv_inst(&mut w, 32, &[14, 1, 3]);
    push_spv_inst(&mut w, 32, &[15, 2, 3]);
    push_spv_inst(&mut w, 54, &[1, 16, 0, 2]);
    push_spv_inst(&mut w, 248, &[17]);
    push_spv_inst(&mut w, 65, &[14, 18, 10, 11]);
    push_spv_inst(&mut w, 61, &[3, 19, 18]);
    push_spv_inst(&mut w, 65, &[15, 20, 7, 11, 19]);
    push_spv_inst(&mut w, 61, &[3, 21, 20]);
    push_spv_inst(&mut w, 132, &[3, 22, 21, 12]);
    push_spv_inst(&mut w, 128, &[3, 23, 22, 13]);
    push_spv_inst(&mut w, 62, &[20, 23]);
    push_spv_inst(&mut w, 253, &[]);
    push_spv_inst(&mut w, 56, &[]);
    words_to_le_bytes(&w)
}

/// Minimal valid SPIR-V 1.0 vertex shader emitting centered triangle `(-0.5,-0.5),(0.5,-0.5),(0.0,0.5)`.
fn vert_centered_triangle_spirv() -> Vec<u8> {
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 38, 0];
    push_spv_inst(&mut w, 17, &[1]);
    push_spv_inst(&mut w, 14, &[0, 1]);
    push_spv_inst(&mut w, 15, &[0, 27, 0x6E69_616D, 0, 7, 10]);
    push_spv_inst(&mut w, 71, &[5, 2]);
    push_spv_inst(&mut w, 72, &[5, 0, 11, 0]);
    push_spv_inst(&mut w, 71, &[10, 11, 42]);
    push_spv_inst(&mut w, 19, &[1]);
    push_spv_inst(&mut w, 33, &[2, 1]);
    push_spv_inst(&mut w, 22, &[3, 32]);
    push_spv_inst(&mut w, 23, &[4, 3, 4]);
    push_spv_inst(&mut w, 30, &[5, 4]);
    push_spv_inst(&mut w, 32, &[6, 3, 5]);
    push_spv_inst(&mut w, 59, &[6, 7, 3]);
    push_spv_inst(&mut w, 21, &[8, 32, 1]);
    push_spv_inst(&mut w, 32, &[9, 1, 8]);
    push_spv_inst(&mut w, 59, &[9, 10, 1]);
    push_spv_inst(&mut w, 21, &[11, 32, 0]);
    push_spv_inst(&mut w, 43, &[11, 12, 3]);
    push_spv_inst(&mut w, 23, &[13, 3, 2]);
    push_spv_inst(&mut w, 28, &[14, 13, 12]);
    push_spv_inst(&mut w, 32, &[15, 7, 14]);
    push_spv_inst(&mut w, 32, &[16, 7, 13]);
    push_spv_inst(&mut w, 32, &[17, 3, 4]);
    push_spv_inst(&mut w, 43, &[8, 18, 0]);
    push_spv_inst(&mut w, 43, &[3, 19, (-0.5f32).to_bits()]);
    push_spv_inst(&mut w, 43, &[3, 20, 0.5f32.to_bits()]);
    push_spv_inst(&mut w, 43, &[3, 21, 0.0f32.to_bits()]);
    push_spv_inst(&mut w, 43, &[3, 22, 1.0f32.to_bits()]);
    push_spv_inst(&mut w, 44, &[13, 23, 19, 19]);
    push_spv_inst(&mut w, 44, &[13, 24, 20, 19]);
    push_spv_inst(&mut w, 44, &[13, 25, 21, 20]);
    push_spv_inst(&mut w, 44, &[14, 26, 23, 24, 25]);
    push_spv_inst(&mut w, 54, &[1, 27, 0, 2]);
    push_spv_inst(&mut w, 248, &[28]);
    push_spv_inst(&mut w, 59, &[15, 29, 7]);
    push_spv_inst(&mut w, 62, &[29, 26]);
    push_spv_inst(&mut w, 61, &[8, 30, 10]);
    push_spv_inst(&mut w, 65, &[16, 31, 29, 30]);
    push_spv_inst(&mut w, 61, &[13, 32, 31]);
    push_spv_inst(&mut w, 81, &[3, 33, 32, 0]);
    push_spv_inst(&mut w, 81, &[3, 34, 32, 1]);
    push_spv_inst(&mut w, 80, &[4, 35, 33, 34, 21, 22]);
    push_spv_inst(&mut w, 65, &[17, 36, 7, 18]);
    push_spv_inst(&mut w, 62, &[36, 35]);
    push_spv_inst(&mut w, 253, &[]);
    push_spv_inst(&mut w, 56, &[]);
    words_to_le_bytes(&w)
}

/// Minimal valid SPIR-V 1.0 fragment shader outputting solid green `(0.0, 1.0, 0.0, 1.0)` to `location=0`.
fn frag_solid_green_spirv() -> Vec<u8> {
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 13, 0];
    push_spv_inst(&mut w, 17, &[1]);
    push_spv_inst(&mut w, 14, &[0, 1]);
    push_spv_inst(&mut w, 15, &[4, 10, 0x6E69_616D, 0, 6]);
    push_spv_inst(&mut w, 16, &[10, 7]);
    push_spv_inst(&mut w, 71, &[6, 30, 0]);
    push_spv_inst(&mut w, 19, &[1]);
    push_spv_inst(&mut w, 33, &[2, 1]);
    push_spv_inst(&mut w, 22, &[3, 32]);
    push_spv_inst(&mut w, 23, &[4, 3, 4]);
    push_spv_inst(&mut w, 32, &[5, 3, 4]);
    push_spv_inst(&mut w, 59, &[5, 6, 3]);
    push_spv_inst(&mut w, 43, &[3, 7, 0.0f32.to_bits()]);
    push_spv_inst(&mut w, 43, &[3, 8, 1.0f32.to_bits()]);
    push_spv_inst(&mut w, 44, &[4, 9, 7, 8, 7, 8]);
    push_spv_inst(&mut w, 54, &[1, 10, 0, 2]);
    push_spv_inst(&mut w, 248, &[11]);
    push_spv_inst(&mut w, 62, &[6, 9]);
    push_spv_inst(&mut w, 253, &[]);
    push_spv_inst(&mut w, 56, &[]);
    words_to_le_bytes(&w)
}

/// Benchmarks `StatusBlockRef::read_sync_slot` monotonic `fence_epoch` polling (~ns) using C5-safe ref.
pub fn bench_sync_slot_poll(status: StatusBlockRef<'_>, slot: u16, iters: usize) -> LatencyStats {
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

/// Writes `count` u32 values directly into `COHERENT_SHM` via volatile pointer stores
/// (avoiding Rust `&mut [u32]` aliasing UB over `MAP_SHARED` memory, C5-clean).
///
/// # Safety
/// `heap_ptr` must be 4-byte aligned and valid for writes of `count * 4` bytes inside the live
/// `ShmRegion` mapping while no GPU command is concurrently accessing `[0..count * 4)`.
unsafe fn write_coherent_u32s(heap_ptr: *mut u8, count: usize, base: u32) {
    debug_assert!((heap_ptr as usize).is_multiple_of(4));
    let ptr = heap_ptr.cast::<u32>();
    for idx in 0..count {
        // SAFETY: Caller guarantees bounds `[0..count)` and exclusive access while GPU is idle.
        unsafe {
            ptr.add(idx).write_volatile(base.wrapping_add(idx as u32));
        }
    }
}

/// Reads a single `u32` at index `idx` from `COHERENT_SHM` via volatile load (C5-clean).
///
/// # Safety
/// `heap_ptr` must be 4-byte aligned and valid for a `u32` read at `idx` inside `ShmRegion`.
unsafe fn read_coherent_u32(heap_ptr: *const u8, idx: usize) -> u32 {
    debug_assert!((heap_ptr as usize).is_multiple_of(4));
    // SAFETY: Caller guarantees bounds and GPU fence completion before read.
    unsafe { heap_ptr.cast::<u32>().add(idx).read_volatile() }
}

/// Reads an RGBA8 pixel `(x, y)` from a tightly-packed `width * height * 4` `COHERENT_SHM` buffer.
///
/// # Safety
/// `heap_ptr` must be valid for reads up to `((y * width + x) + 1) * 4` bytes inside `ShmRegion`.
unsafe fn read_coherent_rgba(heap_ptr: *const u8, width: u32, x: u32, y: u32) -> [u8; 4] {
    let off = ((y * width + x) * 4) as usize;
    // SAFETY: Caller guarantees `(x, y)` is inside the `width x height` frame in `ShmRegion`.
    unsafe {
        [
            heap_ptr.add(off).read_volatile(),
            heap_ptr.add(off + 1).read_volatile(),
            heap_ptr.add(off + 2).read_volatile(),
            heap_ptr.add(off + 3).read_volatile(),
        ]
    }
}

struct LiveShmBenchOut {
    gpu_name: String,
    coherent_shm_active: bool,
    robustness2_enabled: bool,
    super_slab_mib: u64,
    async_ops_per_sec: f64,
    sync_ops_per_sec: f64,
    bulk_bytes: usize,
    bulk_rtt: LatencyStats,
    bulk_gb_per_sec: f64,
}

/// Bench 4a: Live `helios-host` SHM session (`run_shm_session`) measuring:
/// 1. Fire-and-forget async `OP_VK_CREATE_BUFFER` + `DESTROY` vs sync round-trip;
/// 2. Canonical C2 G2H + H2G Bulk Arena spillover (`384 KiB` > `256 KiB` `FLAG_BULK_REF`)
///    via real `WriteMemoryRange` + `ReadMemoryRange` on host Vulkan memory.
fn bench_live_shm_session(
    async_ops: usize,
    sync_ops: usize,
    bulk_iters: usize,
) -> Result<LiveShmBenchOut, String> {
    let shm_size = 64 * 1024 * 1024u64;
    let region = create_bench_shm("helios-bench-gpu-shm", shm_size)?;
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
    let ctx_resp = CreateContextResp::decode(&mut BinReader::new(
        &reply_buf[p_off..p_off + hdr.payload_len as usize],
    ))
    .map_err(|e| format!("decode CreateContextResp: {e}"))?;
    let gpu_name = ctx_resp.snapshot.device_name.clone();
    let robustness2 = ctx_resp.snapshot.robustness2_enabled;
    let ctx_id = ctx_resp.context_id;

    // 2. CreateDevice on slot 1 (C1: device_slot >= 1).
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
    let dev_resp = CreateDeviceResp::decode(&mut BinReader::new(
        &reply_buf[p_off..p_off + hdr.payload_len as usize],
    ))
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
            queue_family_indices: Vec::new(),
        }
        .encode(&mut cw);
        let s1 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_CREATE_BUFFER,
                0,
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
                0,
                s2,
                ctx_id,
                &dw.into_vec(),
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("async DestroyBuffer: {e}"))?;
    }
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

    // 4. Synchronous round-trip CreateBuffer + DestroyBuffer (`FLAG_SYNC_REPLY`).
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
            queue_family_indices: Vec::new(),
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

    // 5. Live C2 G2H + H2G Bulk Arena spillover (> 256 KiB: 384 KiB Write + Read round-trip).
    let bulk_bytes = 384 * 1024usize;
    let bulk_mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let mut aw = BinWriter::new();
    AllocateMemoryReq {
        memory_handle: bulk_mem_h,
        allocation_size: bulk_bytes as u64,
        memory_type_index: 1, // HOST_VISIBLE | HOST_COHERENT
        allocate_flags: 0,
        dedicated_image: HeliosHandle::NULL,
        dedicated_buffer: HeliosHandle::NULL,
    }
    .encode(&mut aw);
    let aseq = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_VK_ALLOCATE_MEMORY,
            FLAG_SYNC_REPLY,
            aseq,
            ctx_id,
            &aw.into_vec(),
            Some(Duration::from_secs(5)),
        )
        .map_err(|e| format!("bulk AllocateMemory: {e}"))?;
    let ahdr = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
        .map_err(|e| format!("bulk AllocateMemory pop: {e}"))?
        .ok_or_else(|| "bulk AllocateMemory timeout".to_string())?;
    if (ahdr.flags & FLAG_ERROR) != 0 {
        return Err("bulk AllocateMemory returned host error".into());
    }

    let mut pattern: Vec<u8> = (0..bulk_bytes)
        .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8)
        .collect();
    let mut read_req_w = BinWriter::new();
    ReadMemoryRangeReq {
        memory_handle: bulk_mem_h,
        offset: 0,
        size: bulk_bytes as u64,
    }
    .encode(&mut read_req_w);
    let read_req_bytes = read_req_w.into_vec();

    let bulk_tx = ch
        .bulk_tx
        .as_mut()
        .ok_or_else(|| "guest bulk_tx missing".to_string())?;
    let bulk_rx = ch
        .bulk_rx
        .as_mut()
        .ok_or_else(|| "guest bulk_rx missing".to_string())?;
    let mut h2g_buf = Vec::with_capacity(bulk_bytes + 64);
    let mut bulk_samples = Vec::with_capacity(bulk_iters);

    let t_bulk_total = Instant::now();
    for iter in 0..bulk_iters {
        pattern[0] = (iter & 0xFF) as u8;
        pattern[bulk_bytes - 1] = ((iter.wrapping_mul(7)) & 0xFF) as u8;
        let t0 = Instant::now();

        let mut wr_w = BinWriter::with_capacity(bulk_bytes + 32);
        WriteMemoryRangeReq {
            memory_handle: bulk_mem_h,
            offset: 0,
            data: pattern.clone(),
        }
        .encode(&mut wr_w)
        .map_err(|e| format!("encode bulk WriteMemoryRange: {e}"))?;
        let full_wr = wr_w.into_vec();
        let g2h_ref = bulk_tx
            .write_blocking(&full_wr, Some(Duration::from_secs(5)))
            .map_err(|e| format!("live bulk G2H write: {e}"))?;
        let ref_bytes = encode_bulk_ref(&g2h_ref);
        let wseq = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_WRITE_MEMORY_RANGE,
                FLAG_SYNC_REPLY | FLAG_BULK_REF,
                wseq,
                ctx_id,
                &ref_bytes,
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("live bulk push Write: {e}"))?;
        let whdr = ch
            .comp_rx
            .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
            .map_err(|e| format!("live bulk pop Write: {e}"))?
            .ok_or_else(|| "live bulk Write timeout".to_string())?;
        if (whdr.flags & FLAG_ERROR) != 0 {
            return Err("live bulk WriteMemoryRange failed".into());
        }

        let rseq = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_READ_MEMORY_RANGE,
                FLAG_SYNC_REPLY,
                rseq,
                ctx_id,
                &read_req_bytes,
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("live bulk push Read: {e}"))?;
        let rhdr = ch
            .comp_rx
            .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
            .map_err(|e| format!("live bulk pop Read: {e}"))?
            .ok_or_else(|| "live bulk Read timeout".to_string())?;
        if (rhdr.flags & FLAG_BULK_REF) == 0 {
            return Err("expected H2G FLAG_BULK_REF on 384 KiB ReadMemoryRange reply".into());
        }
        let h2g_ref = decode_bulk_ref(&reply_buf[p_off..p_off + rhdr.payload_len as usize])
            .map_err(|e| format!("decode H2G bulk ref: {e}"))?;
        bulk_rx
            .read_copy_out(&h2g_ref, &mut h2g_buf)
            .map_err(|e| format!("live H2G read_copy_out: {e}"))?;
        let rresp = ReadMemoryRangeResp::decode(&mut BinReader::new(&h2g_buf))
            .map_err(|e| format!("decode ReadMemoryRangeResp: {e}"))?;
        let dt_ns = t0.elapsed().as_nanos() as u64;

        if rresp.vk_result != 0
            || rresp.data.len() != bulk_bytes
            || rresp.data[0] != pattern[0]
            || rresp.data[bulk_bytes - 1] != pattern[bulk_bytes - 1]
        {
            return Err("live C2 G2H+H2G bulk round-trip data mismatch".into());
        }
        bulk_samples.push(dt_ns);
    }
    let bulk_elapsed_s = t_bulk_total.elapsed().as_secs_f64().max(1e-9);
    let bulk_gb_per_sec =
        (2.0 * bulk_bytes as f64 * bulk_iters as f64) / (1024.0 * 1024.0 * 1024.0) / bulk_elapsed_s;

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
    let _ = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(2)));
    stop.store(true, Ordering::Release);
    host_thread
        .join()
        .map_err(|_| "host SHM thread panicked".to_string())?
        .map_err(|e| format!("host SHM session error: {e}"))?;

    Ok(LiveShmBenchOut {
        gpu_name,
        coherent_shm_active: dev_resp.coherent_shm_active,
        robustness2_enabled: robustness2,
        super_slab_mib: dev_resp.super_slab_size / (1024 * 1024),
        async_ops_per_sec,
        sync_ops_per_sec,
        bulk_bytes,
        bulk_rtt: LatencyStats::from_samples_ns(bulk_samples),
        bulk_gb_per_sec,
    })
}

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
            stage: PipelineShaderStageDesc {
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: sh_h,
                entry_name: "main".to_owned(),
                spec_map_entries: vec![],
                spec_data: vec![],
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
struct LiveComputeAndGfxOut {
    compute_bytes: usize,
    coherent_compute: LatencyStats,
    staged_compute: LatencyStats,
    sync_slot_poll: LatencyStats,
    gfx_resolution: String,
    gfx_frame_latency: LatencyStats,
    gfx_fps: f64,
    golden_verified: bool,
}

fn bench_live_compute_and_graphics(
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
        let first = u32::from_le_bytes([rresp.data[0], rresp.data[1], rresp.data[2], rresp.data[3]]);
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

    // --- 6. Real Vulkan 1.3 Graphics Render-Pass + Triangle Draw + ReadbackShm Golden-Pixel Bench ---
    let rb_mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 2);
    let rb_buf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 2);
    let mut w = BinWriter::new();
    RegisterShmMemoryReq {
        memory_handle: rb_mem_h,
        super_slab_id: 0,
        slab_offset: gfx_slab_offset,
        size: frame_bytes,
    }
    .encode(&mut w);
    seq += 1;
    dev.dispatch_packet(
        op::OP_VK_REGISTER_SHM_MEMORY,
        FLAG_SYNC_REPLY,
        seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let mut w = BinWriter::new();
    CreateBufferReq {
        buffer_handle: rb_buf_h,
        flags: 0,
        size: frame_bytes,
        usage: VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sharing_mode: 0,
        queue_family_indices: Vec::new(),
    }
    .encode(&mut w);
    seq += 1;
    dev.dispatch_packet(
        op::OP_VK_CREATE_BUFFER,
        FLAG_SYNC_REPLY,
        seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let mut w = BinWriter::new();
    BindMemoryBatchReq {
        binds: vec![BindMemoryEntry {
            resource_handle: rb_buf_h,
            memory_handle: rb_mem_h,
            memory_offset: 0,
        }],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode bind readback buf: {e}"))?;
    seq += 1;
    dev.dispatch_packet(
        op::OP_VK_BIND_BUFFER_MEMORY2,
        FLAG_SYNC_REPLY,
        seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let sc_h = HeliosHandle::pack(HandleType::Swapchain, 1, 1, 0);
    let sc_img_h = HeliosHandle::pack(HandleType::Image, 1, 1, 0);
    let mut w = BinWriter::new();
    WsiCreateSwapchainReq {
        swapchain_handle: sc_h,
        old_swapchain: HeliosHandle::NULL,
        image_handles: vec![sc_img_h],
        width: gfx_w,
        height: gfx_h,
        vk_format: VK_FORMAT_R8G8B8A8_UNORM,
        image_usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        present_mode_vk: VK_PRESENT_MODE_FIFO_KHR,
        helios_present_mode: PresentMode::ReadbackShm,
    }
    .encode(&mut w)
    .map_err(|e| format!("encode WsiCreateSwapchainReq: {e}"))?;
    seq += 1;
    let sc_out = dev.dispatch_packet(
        op::OP_WSI_CREATE_SWAPCHAIN,
        FLAG_SYNC_REPLY,
        seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );
    let sc_resp = WsiCreateSwapchainResp::decode(&mut BinReader::new(
        &sc_out
            .reply
            .ok_or_else(|| "missing swapchain reply".to_string())?
            .1,
    ))
    .map_err(|e| format!("decode WsiCreateSwapchainResp: {e}"))?;
    if sc_resp.vk_result != 0 {
        return Err(format!("WsiCreateSwapchain failed: {}", sc_resp.vk_result));
    }

    let view_h = HeliosHandle::pack(HandleType::ImageView, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateImageViewReq {
        view_handle: view_h,
        flags: 0,
        image_handle: sc_img_h,
        view_type: VK_IMAGE_VIEW_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        components: [0, 0, 0, 0],
        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
        ..Default::default()
    }
    .encode(&mut w);
    seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_IMAGE_VIEW,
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
        return Err("CreateImageView failed".into());
    }

    let rp_h = HeliosHandle::pack(HandleType::RenderPass, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateRenderPassReq {
        render_pass_handle: rp_h,
        flags: 0,
        attachments: vec![AttachmentDescriptionDesc {
            flags: 0,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            samples: VK_SAMPLE_COUNT_1_BIT,
            load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            final_layout: VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        }],
        subpasses: vec![SubpassDescriptionDesc {
            flags: 0,
            pipeline_bind_point: VK_PIPELINE_BIND_POINT_GRAPHICS as i32,
            view_mask: 0,
            input_attachments: vec![],
            color_attachments: vec![AttachmentReferenceDesc {
                attachment: 0,
                layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            }],
            resolve_attachments: vec![],
            depth_stencil_attachment: None,
            preserve_attachments: vec![],
        }],
        dependencies: vec![],
        correlated_view_masks: vec![],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreateRenderPassReq: {e}"))?;
    seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_RENDER_PASS2,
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
        return Err("CreateRenderPass2 failed".into());
    }

    let fb_h = HeliosHandle::pack(HandleType::Framebuffer, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateFramebufferReq {
        framebuffer_handle: fb_h,
        flags: 0,
        render_pass: rp_h,
        attachments: vec![view_h],
        width: gfx_w,
        height: gfx_h,
        layers: 1,
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreateFramebufferReq: {e}"))?;
    seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_FRAMEBUFFER,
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
        return Err("CreateFramebuffer failed".into());
    }

    let vs_h = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 1);
    let fs_h = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 2);
    for (sh_h, bytes) in [
        (vs_h, vert_centered_triangle_spirv()),
        (fs_h, frag_solid_green_spirv()),
    ] {
        let mut w = BinWriter::new();
        CreateShaderModuleReq {
            shader_handle: sh_h,
            blake3_hash: blake3_hash(&bytes),
            spirv_bytes: bytes,
        }
        .encode(&mut w)
        .map_err(|e| format!("encode gfx shader: {e}"))?;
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
            return Err("CreateShaderModule (graphics) failed".into());
        }
    }

    let gfx_pl_h = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 2);
    let mut w = BinWriter::new();
    CreatePipelineLayoutReq {
        layout_handle: gfx_pl_h,
        flags: 0,
        set_layouts: vec![],
        push_constant_ranges: vec![],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode gfx pipeline layout: {e}"))?;
    seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_PIPELINE_LAYOUT,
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
        return Err("CreatePipelineLayout (graphics) failed".into());
    }

    let gfx_pipe_h = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 2);
    let mut w = BinWriter::new();
    CreateGraphicsPipelinesReq {
        pipeline_cache: HeliosHandle::NULL,
        pipelines: vec![GraphicsPipelineDesc {
            pipeline_handle: gfx_pipe_h,
            flags: 0,
            stages: vec![
                PipelineShaderStageDesc {
                    flags: 0,
                    stage: VK_SHADER_STAGE_VERTEX_BIT,
                    module: vs_h,
                    entry_name: "main".to_owned(),
                    spec_map_entries: vec![],
                    spec_data: vec![],
                },
                PipelineShaderStageDesc {
                    flags: 0,
                    stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                    module: fs_h,
                    entry_name: "main".to_owned(),
                    spec_map_entries: vec![],
                    spec_data: vec![],
                },
            ],
            vertex_bindings: vec![],
            vertex_attributes: vec![],
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart_enable: false,
            patch_control_points: 0,
            viewports: vec![],
            viewport_count: 1,
            scissors: vec![],
            scissor_count: 1,
            depth_clamp_enable: false,
            rasterizer_discard_enable: false,
            polygon_mode: VK_POLYGON_MODE_FILL,
            cull_mode: VK_CULL_MODE_NONE,
            front_face: VK_FRONT_FACE_COUNTER_CLOCKWISE,
            depth_bias_enable: false,
            depth_bias_constant_factor: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope_factor: 0.0,
            line_width: 1.0,
            rasterization_samples: VK_SAMPLE_COUNT_1_BIT,
            sample_shading_enable: false,
            min_sample_shading: 0.0,
            sample_mask: vec![],
            alpha_to_coverage_enable: false,
            alpha_to_one_enable: false,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: VK_COMPARE_OP_ALWAYS,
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
                src_color_blend_factor: VK_BLEND_FACTOR_ONE,
                dst_color_blend_factor: VK_BLEND_FACTOR_ZERO,
                color_blend_op: VK_BLEND_OP_ADD,
                src_alpha_blend_factor: VK_BLEND_FACTOR_ONE,
                dst_alpha_blend_factor: VK_BLEND_FACTOR_ZERO,
                alpha_blend_op: VK_BLEND_OP_ADD,
                color_write_mask: VK_COLOR_COMPONENT_RGBA_BITS,
            }],
            blend_constants: [0.0; 4],
            dynamic_states: vec![VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR],
            layout: gfx_pl_h,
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
    .map_err(|e| format!("encode CreateGraphicsPipelinesReq: {e}"))?;
    seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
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
        return Err("CreateGraphicsPipelines failed".into());
    }

    let mut cw = CmdStreamWriter::new(0);
    cw.push_record_with(cmd_op::BEGIN_RENDER_PASS2, 0, |rec| {
        rec.write_pod(&CmdBeginRenderPassHeader {
            render_pass: rp_h,
            framebuffer: fb_h,
            render_area: CmdRect2DPod {
                x: 0,
                y: 0,
                width: gfx_w,
                height: gfx_h,
            },
            contents: VK_SUBPASS_CONTENTS_INLINE,
            _pad: 0,
        });
        rec.write_pod_slice(&[CmdClearValuePod::color_f32(1.0, 0.0, 0.0, 1.0)]);
    });
    cw.push_pod(
        cmd_op::BIND_PIPELINE,
        0,
        &CmdBindPipelineArgs {
            pipeline: gfx_pipe_h,
            bind_point: VK_PIPELINE_BIND_POINT_GRAPHICS,
            _pad: 0,
        },
    );
    cw.push_record_with(cmd_op::SET_VIEWPORT_WITH_COUNT, 0, |rec| {
        rec.write_pod_slice(&[CmdViewportPod {
            x: 0.0,
            y: 0.0,
            width: gfx_w as f32,
            height: gfx_h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }]);
    });
    cw.push_record_with(cmd_op::SET_SCISSOR_WITH_COUNT, 0, |rec| {
        rec.write_pod_slice(&[CmdRect2DPod {
            x: 0,
            y: 0,
            width: gfx_w,
            height: gfx_h,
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
    let gfx_hcmd = cw.finish().to_vec();

    // SAFETY: `gfx_slab_offset + frame_bytes <= heap_len` verified above.
    let gfx_frame_ptr = unsafe { heap_ptr.add(gfx_slab_offset as usize) };
    let mut gfx_samples = Vec::with_capacity(gfx_frames);
    let gfx_warmup = 4usize;

    let t_gfx_total = Instant::now();
    for frame in 0..(gfx_warmup + gfx_frames) {
        let t0 = Instant::now();

        let mut sw = BinWriter::new();
        QueueSubmit2Req {
            queue_family_index: qf,
            queue_index: 0,
            fence_handle: HeliosHandle::NULL,
            fence_signal_epoch: 0,
            wait_semaphores: vec![],
            signal_semaphores: vec![],
            cmd_streams: vec![gfx_hcmd.clone()],
        }
        .encode(&mut sw)
        .map_err(|e| format!("encode gfx submit: {e}"))?;
        seq += 1;
        if dev
            .dispatch_packet(
                op::OP_VK_QUEUE_SUBMIT2,
                0,
                seq,
                0,
                &sw.into_vec(),
                None,
                Some(status),
            )
            .async_event
            .is_some()
        {
            return Err("graphics QueueSubmit2 emitted async error".into());
        }

        let mut pw = BinWriter::new();
        WsiPresentReq {
            swapchain_handle: sc_h,
            queue_family_index: qf,
            queue_index: 0,
            image_index: 0,
            mode: PresentMode::ReadbackShm,
            flags: 0,
            present_id: (frame + 1) as u64,
            guest_submit_ns: 0,
            readback_buffer_handle: rb_buf_h,
            wait_semaphores: vec![],
        }
        .encode(&mut pw)
        .map_err(|e| format!("encode WsiPresentReq: {e}"))?;
        seq += 1;
        let pres_out = dev.dispatch_packet(
            op::OP_WSI_PRESENT,
            FLAG_SYNC_REPLY,
            seq,
            0,
            &pw.into_vec(),
            None,
            Some(status),
        );
        let pres_resp = WsiPresentResp::decode(&mut BinReader::new(
            &pres_out
                .reply
                .ok_or_else(|| "missing WsiPresent reply".to_string())?
                .1,
        ))
        .map_err(|e| format!("decode WsiPresentResp: {e}"))?;
        if pres_resp.vk_result != 0 {
            return Err(format!("WsiPresent failed: {}", pres_resp.vk_result));
        }

        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `ReadbackShm` present completed; pixels `(0,0)` & `(32,24)` are inside 64x64 frame.
        let corner = unsafe { read_coherent_rgba(gfx_frame_ptr, gfx_w, 0, 0) };
        let center = unsafe { read_coherent_rgba(gfx_frame_ptr, gfx_w, 32, 24) };
        let dt_ns = t0.elapsed().as_nanos() as u64;

        if corner != [255, 0, 0, 255] || center != [0, 255, 0, 255] {
            return Err(format!(
                "Graphics golden-pixel mismatch on frame {frame}: corner={corner:?} (exp RED), center={center:?} (exp GREEN)"
            ));
        }
        if frame >= gfx_warmup {
            gfx_samples.push(dt_ns);
        }
    }
    let gfx_elapsed_s = t_gfx_total.elapsed().as_secs_f64().max(1e-9);
    let gfx_fps = ((gfx_warmup + gfx_frames) as f64) / gfx_elapsed_s;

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

pub fn run(quick: bool) -> Result<GpuBenchReport, String> {
    let (async_ops, sync_ops, bulk_iters, compute_iters, gfx_frames, sync_poll_iters) = if quick {
        (500, 100, 8, 16, 12, 2_000)
    } else {
        (10_000, 1_000, 64, 150, 120, 20_000)
    };

    if HostVulkanInstance::new().is_err() {
        let layout = ShmLayoutConfig::compact_for_testing(1);
        let region = create_bench_shm("helios-bench-syncslot-fallback", layout.total_shm_size)?;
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
            note: Some(
                "No Vulkan host GPU detected; ran HostStatusBlock.sync_slots poll only.".into(),
            ),
            sync_slot_poll_latency: poll,
            async_create_buffer_ops_per_sec: None,
            sync_create_buffer_ops_per_sec: None,
            async_vs_sync_speedup_x: None,
            live_bulk_spillover_bytes: 0,
            live_bulk_spillover_rtt: None,
            live_bulk_spillover_gb_per_sec: None,
            compute_payload_bytes: 0,
            coherent_shm_compute: None,
            staged_compute: None,
            coherent_vs_staged_speedup_p50_x: None,
            graphics_frame_resolution: String::new(),
            graphics_triangle_readback_shm: None,
            graphics_triangle_fps: None,
            graphics_golden_pixels_verified: false,
        });
    }

    let shm = bench_live_shm_session(async_ops, sync_ops, bulk_iters)?;
    let async_vs_sync = if shm.sync_ops_per_sec > 0.0 {
        Some(shm.async_ops_per_sec / shm.sync_ops_per_sec)
    } else {
        None
    };

    let cg = bench_live_compute_and_graphics(compute_iters, gfx_frames, sync_poll_iters)?;
    let coherent_vs_staged = if cg.coherent_compute.p50_ns > 0 {
        Some(cg.staged_compute.p50_ns as f64 / cg.coherent_compute.p50_ns as f64)
    } else {
        None
    };

    Ok(GpuBenchReport {
        gpu_available: true,
        gpu_name: shm.gpu_name,
        coherent_shm_active: shm.coherent_shm_active,
        robustness2_enabled: shm.robustness2_enabled,
        super_slab_size_mib: shm.super_slab_mib,
        note: None,
        sync_slot_poll_latency: cg.sync_slot_poll,
        async_create_buffer_ops_per_sec: Some(shm.async_ops_per_sec),
        sync_create_buffer_ops_per_sec: Some(shm.sync_ops_per_sec),
        async_vs_sync_speedup_x: async_vs_sync,
        live_bulk_spillover_bytes: shm.bulk_bytes,
        live_bulk_spillover_rtt: Some(shm.bulk_rtt),
        live_bulk_spillover_gb_per_sec: Some(shm.bulk_gb_per_sec),
        compute_payload_bytes: cg.compute_bytes,
        coherent_shm_compute: Some(cg.coherent_compute),
        staged_compute: Some(cg.staged_compute),
        coherent_vs_staged_speedup_p50_x: coherent_vs_staged,
        graphics_frame_resolution: cg.gfx_resolution,
        graphics_triangle_readback_shm: Some(cg.gfx_frame_latency),
        graphics_triangle_fps: Some(cg.gfx_fps),
        graphics_golden_pixels_verified: cg.golden_verified,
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
            assert_eq!(rep.live_bulk_spillover_bytes, 384 * 1024);
            assert!(rep.live_bulk_spillover_gb_per_sec.unwrap_or(0.0) > 0.0);
            assert!(rep.coherent_shm_compute.is_some());
            assert!(rep.staged_compute.is_some());
            assert!(rep.graphics_golden_pixels_verified);
            assert!(rep.graphics_triangle_fps.unwrap_or(0.0) > 0.0);
        }
    }
}
