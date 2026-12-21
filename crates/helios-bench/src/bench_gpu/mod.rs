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

mod compute;
mod graphics;
mod shaders;
mod shm_session;

use compute::bench_live_compute_and_graphics;
use shm_session::bench_live_shm_session;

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
