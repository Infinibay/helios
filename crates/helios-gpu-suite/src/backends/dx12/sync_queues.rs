//! DX12 Synchronization, Barriers, Multi-Queue Cross-Queue Ordering & Multi-Threaded Recording (38 tests).

use super::ffi::*;
use super::fixture::*;
use super::{fill_deterministic_pattern, format_hresult};
use crate::backends::{run_case, CaseOutcome};
use crate::crc::crc32;
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const API: &str = "dx12";

pub const TEST_NAMES: &[&str] = &[
    // Fences & allocator ring (9)
    "dx12_sync_fence_single_signal_wait",
    "dx12_sync_fence_monotonic_50x",
    "dx12_sync_fence_event_immediate_already_signaled",
    "dx12_sync_fence_event_delayed_wake",
    "dx12_sync_cpu_fence_signal_unblocks_gpu_wait",
    "dx12_sync_multi_fence_wait_ordering",
    "dx12_sync_fence_completed_value_progression",
    "dx12_sync_fence_nonzero_initial_value",
    "dx12_sync_allocator_ring_3x60_frames",
    // Multi-command-list execution ordering (5)
    "dx12_order_exec_2_cmdlists_raw_waw",
    "dx12_order_exec_8_cmdlists_waw_chain",
    "dx12_order_exec_16_cmdlists_compute_accum",
    "dx12_order_exec_mixed_copy_compute_cmdlists",
    "dx12_order_single_cmdlist_16_waw_overwrites",
    // Resource / UAV / Aliasing / Subresource barriers (10)
    "dx12_order_barrier_copy_12_hop_chain",
    "dx12_order_barrier_rtv_to_ps_srv",
    "dx12_order_barrier_rtv_srv_pingpong_6",
    "dx12_order_barrier_uav_to_nonpixel_srv",
    "dx12_order_barrier_uav_16_dispatches",
    "dx12_order_barrier_uav_noncommutative_chain",
    "dx12_order_barrier_aliasing_placed_buffers",
    "dx12_order_barrier_aliasing_placed_textures",
    "dx12_order_barrier_subresource_mips",
    "dx12_order_barrier_uav_to_copy_source_readback",
    // Multi-Queue Cross-Queue Synchronization (8)
    "dx12_sync_queue_copy_to_direct",
    "dx12_sync_queue_direct_to_compute",
    "dx12_sync_queue_compute_to_direct",
    "dx12_sync_queue_direct_to_copy_readback",
    "dx12_sync_queue_copy_to_compute",
    "dx12_sync_queue_compute_to_copy",
    "dx12_sync_queue_3queue_pingpong_8x",
    "dx12_sync_queue_parallel_direct_and_compute",
    // Multi-Threaded Command List Recording (6)
    "dx12_order_mt_4threads_copy_slices",
    "dx12_order_mt_4threads_compute_slices",
    "dx12_order_mt_4threads_graphics_rts",
    "dx12_order_mt_4threads_shared_rt_quadrants",
    "dx12_order_mt_4threads_dependent_chain",
    "dx12_order_mt_4threads_copy_queue",
];

pub fn run_all(fx: &Dx12Fixture, cfg: &SuiteConfig, wd: &WatchdogHandle, out: &mut Vec<TestResult>) {
    macro_rules! case {
        ($name:expr, $f:expr) => {
            if let Some(res) = run_case(API, $name, cfg, wd, |_, w| match $f(fx, w) {
                Ok(notes) => fx.pass(notes),
                Err(err) => fx.fail(err),
            }) {
                out.push(res);
            }
        };
    }

    case!("dx12_sync_fence_single_signal_wait", test_fence_single_signal_wait);
    case!("dx12_sync_fence_monotonic_50x", test_fence_monotonic_50x);
    case!("dx12_sync_fence_event_immediate_already_signaled", test_fence_event_immediate);
    case!("dx12_sync_fence_event_delayed_wake", test_fence_event_delayed_wake);
    case!("dx12_sync_cpu_fence_signal_unblocks_gpu_wait", test_cpu_fence_signal_unblocks_gpu_wait);
    case!("dx12_sync_multi_fence_wait_ordering", test_multi_fence_wait_ordering);
    case!("dx12_sync_fence_completed_value_progression", test_fence_completed_value_progression);
    case!("dx12_sync_fence_nonzero_initial_value", test_fence_nonzero_initial_value);
    case!("dx12_sync_allocator_ring_3x60_frames", test_allocator_ring_3x60);

    case!("dx12_order_exec_2_cmdlists_raw_waw", test_exec_2_cmdlists_raw_waw);
    case!("dx12_order_exec_8_cmdlists_waw_chain", test_exec_8_cmdlists_waw_chain);
    case!("dx12_order_exec_16_cmdlists_compute_accum", test_exec_16_cmdlists_compute_accum);
    case!("dx12_order_exec_mixed_copy_compute_cmdlists", test_exec_mixed_copy_compute);
    case!("dx12_order_single_cmdlist_16_waw_overwrites", test_single_cmdlist_16_waw);

    case!("dx12_order_barrier_copy_12_hop_chain", test_barrier_copy_12_hop);
    case!("dx12_order_barrier_rtv_to_ps_srv", test_barrier_rtv_to_ps_srv);
    case!("dx12_order_barrier_rtv_srv_pingpong_6", test_barrier_rtv_srv_pingpong_6);
    case!("dx12_order_barrier_uav_to_nonpixel_srv", test_barrier_uav_to_nonpixel_srv);
    case!("dx12_order_barrier_uav_16_dispatches", test_barrier_uav_16_dispatches);
    case!("dx12_order_barrier_uav_noncommutative_chain", test_barrier_uav_noncommutative);
    case!("dx12_order_barrier_aliasing_placed_buffers", test_barrier_aliasing_placed_buffers);
    case!("dx12_order_barrier_aliasing_placed_textures", test_barrier_aliasing_placed_textures);
    case!("dx12_order_barrier_subresource_mips", test_barrier_subresource_mips);
    case!("dx12_order_barrier_uav_to_copy_source_readback", test_barrier_uav_to_copy_source);

    case!("dx12_sync_queue_copy_to_direct", test_queue_copy_to_direct);
    case!("dx12_sync_queue_direct_to_compute", test_queue_direct_to_compute);
    case!("dx12_sync_queue_compute_to_direct", test_queue_compute_to_direct);
    case!("dx12_sync_queue_direct_to_copy_readback", test_queue_direct_to_copy_readback);
    case!("dx12_sync_queue_copy_to_compute", test_queue_copy_to_compute);
    case!("dx12_sync_queue_compute_to_copy", test_queue_compute_to_copy);
    case!("dx12_sync_queue_3queue_pingpong_8x", test_queue_3queue_pingpong_8x);
    case!("dx12_sync_queue_parallel_direct_and_compute", test_queue_parallel_direct_compute);

    case!("dx12_order_mt_4threads_copy_slices", test_mt_4threads_copy_slices);
    case!("dx12_order_mt_4threads_compute_slices", test_mt_4threads_compute_slices);
    case!("dx12_order_mt_4threads_graphics_rts", test_mt_4threads_graphics_rts);
    case!("dx12_order_mt_4threads_shared_rt_quadrants", test_mt_4threads_shared_rt_quadrants);
    case!("dx12_order_mt_4threads_dependent_chain", test_mt_4threads_dependent_chain);
    case!("dx12_order_mt_4threads_copy_queue", test_mt_4threads_copy_queue);

    // Silence unused import warning for CaseOutcome (used via macro indirectly).
    let _: Option<CaseOutcome> = None;
}

// ---- Helper builders for sync/compute/graphics pipelines ----

fn build_affine_cs(fx: &Dx12Fixture) -> Result<(ComPtr<TagD3d12RootSignature>, ComPtr<TagD3d12PipelineState>), String> {
    let params = [
        root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_uav_affine", HLSL_CS_UAV_AFFINE, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;
    Ok((rs, pso))
}

fn build_inc_cs(fx: &Dx12Fixture) -> Result<(ComPtr<TagD3d12RootSignature>, ComPtr<TagD3d12PipelineState>), String> {
    let params = [root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_uav_inc", HLSL_CS_UAV_INC, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;
    Ok((rs, pso))
}

fn build_srv_to_uav_cs(fx: &Dx12Fixture) -> Result<(ComPtr<TagD3d12RootSignature>, ComPtr<TagD3d12PipelineState>), String> {
    let params = [
        root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_srv_to_uav", HLSL_CS_SRV_TO_UAV, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;
    Ok((rs, pso))
}

fn build_sample_add_gfx(
    fx: &Dx12Fixture,
    format: u32,
) -> Result<(ComPtr<TagD3d12RootSignature>, ComPtr<TagD3d12PipelineState>), String> {
    let range = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let params = [
        root_param_table(&range, D3D12_SHADER_VISIBILITY_PIXEL),
        root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL),
    ];
    let static_samp = [D3d12StaticSamplerDesc {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_NEVER,
        border_color: D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK,
        min_lod: 0.0,
        max_lod: f32::MAX,
        shader_register: 0,
        register_space: 0,
        shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }];
    let rs = fx.create_root_signature(&params, &static_samp, D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_sample_tex_add", HLSL_PS_SAMPLE_TEX_ADD, "main", "ps_5_0")?;
    let desc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, format);
    let pso = fx.create_graphics_pso(&desc)?;
    Ok((rs, pso))
}

fn new_cmd_pair(
    device: &ComPtr<TagD3d12Device>,
    list_type: u32,
) -> Result<(ComPtr<TagD3d12CommandAllocator>, ComPtr<TagD3d12GraphicsCommandList>), String> {
    let alloc = device
        .create_command_allocator(list_type)
        .map_err(|hr| format!("CreateCommandAllocator({list_type}) failed: {}", format_hresult(hr)))?;
    let list = device
        .create_command_list(0, list_type, &alloc)
        .map_err(|hr| format!("CreateCommandList({list_type}) failed: {}", format_hresult(hr)))?;
    Ok((alloc, list))
}

// ============================================================================
// 1. Fences & Allocator Ring (9 tests)
// ============================================================================

fn test_fence_single_signal_wait(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let fence = fx
        .device
        .create_fence(0, D3D12_FENCE_FLAG_NONE)
        .map_err(|hr| format!("CreateFence failed: {}", format_hresult(hr)))?;
    let ev = Win32Event::new()?;
    if fence.get_completed_value() != 0 {
        return Err(format!("initial completed value != 0: {}", fence.get_completed_value()));
    }
    // Submit a real GPU copy then signal fence=1.
    let up = fx.create_upload_buffer_with_bytes(&[0x5Au8; 256])?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&rb, 0, &up, 0, 256);
    if fx.direct_list.close() < 0 {
        return Err("CommandList::Close failed".to_string());
    }
    fx.direct_queue.execute_command_list(&fx.direct_list);
    let hr = fx.direct_queue.signal(&fence, 1);
    if hr < 0 {
        return Err(format!("Queue::Signal(1) failed: {}", format_hresult(hr)));
    }
    fx.wait_fence_on(&fence, &ev, 1, fence_timeout_ms(wd), "wait_single", 0, wd)?;
    let v = fence.get_completed_value();
    if v != 1 {
        return Err(format!("expected completed=1, got {v}"));
    }
    let out = fx.read_readback_buffer(&rb, 256)?;
    if out.iter().any(|&b| b != 0x5A) {
        return Err("readback bytes mismatch after fence wait".to_string());
    }
    Ok("single signal/wait verified with 256B GPU copy".to_string())
}

fn test_fence_monotonic_50x(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let fence = fx
        .device
        .create_fence(0, D3D12_FENCE_FLAG_NONE)
        .map_err(|hr| format!("CreateFence failed: {}", format_hresult(hr)))?;
    let ev = Win32Event::new()?;
    let timeout = fence_timeout_ms(wd);
    let mut prev = 0u64;
    for step in 1u64..=50 {
        wd.beat("fence_monotonic", step);
        let hr = fx.direct_queue.signal(&fence, step);
        if hr < 0 {
            return Err(format!("Queue::Signal({step}) failed: {}", format_hresult(hr)));
        }
        fx.wait_fence_on(&fence, &ev, step, timeout, "fence_monotonic_wait", step, wd)?;
        let cur = fence.get_completed_value();
        if cur < step || cur < prev {
            return Err(format!("non-monotonic fence: prev={prev} cur={cur} target={step}"));
        }
        prev = cur;
    }
    Ok(format!("50x monotonic fence progression verified (final={prev})"))
}

fn test_fence_event_immediate(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let fence = fx
        .device
        .create_fence(0, D3D12_FENCE_FLAG_NONE)
        .map_err(|hr| format!("CreateFence failed: {}", format_hresult(hr)))?;
    let ev = Win32Event::new()?;
    let hr = fx.direct_queue.signal(&fence, 5);
    if hr < 0 {
        return Err(format!("Queue::Signal(5) failed: {}", format_hresult(hr)));
    }
    fx.wait_fence_on(&fence, &ev, 5, fence_timeout_ms(wd), "pre_wait", 0, wd)?;

    // Now fence is already >= 5; SetEventOnCompletion(3) MUST signal event immediately!
    let ev2 = Win32Event::new()?;
    let hr = fence.set_event_on_completion(3, &ev2);
    if hr < 0 {
        return Err(format!("SetEventOnCompletion(3) failed: {}", format_hresult(hr)));
    }
    // SAFETY: Valid Win32 event handle with 0ms non-blocking poll.
    let rc = unsafe { WaitForSingleObject(ev2.handle(), 0) };
    if rc != WAIT_OBJECT_0 {
        return Err(format!("expected immediate WAIT_OBJECT_0 for already-signaled value 3<=5, got 0x{rc:08X}"));
    }
    Ok("already-signaled SetEventOnCompletion woke immediately (WaitForSingleObject(0) == WAIT_OBJECT_0)".to_string())
}

fn test_fence_event_delayed_wake(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let fence = fx
        .device
        .create_fence(0, D3D12_FENCE_FLAG_NONE)
        .map_err(|hr| format!("CreateFence failed: {}", format_hresult(hr)))?;
    let ev = Win32Event::new()?;

    // Register event BEFORE GPU signals value 1.
    let hr = fence.set_event_on_completion(1, &ev);
    if hr < 0 {
        return Err(format!("SetEventOnCompletion(1) failed: {}", format_hresult(hr)));
    }
    // SAFETY: Valid event handle; should not be signaled yet.
    let rc0 = unsafe { WaitForSingleObject(ev.handle(), 0) };
    if rc0 != WAIT_TIMEOUT {
        return Err(format!("event fired prematurely before signal: 0x{rc0:08X}"));
    }

    // Submit real work and signal 1.
    let (rs, pso) = build_inc_cs(fx)?;
    let buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        4096,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    fx.reset_direct()?;
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_uav(0, buf.get_gpu_virtual_address());
    fx.direct_list.dispatch(16, 1, 1);
    if fx.direct_list.close() < 0 {
        return Err("Close failed".to_string());
    }
    fx.direct_queue.execute_command_list(&fx.direct_list);
    let hr = fx.direct_queue.signal(&fence, 1);
    if hr < 0 {
        return Err(format!("Signal(1) failed: {}", format_hresult(hr)));
    }

    wd.beat("wait_delayed_event", 0);
    // SAFETY: Valid Win32 event handle with bounded timeout.
    let rc1 = unsafe { WaitForSingleObject(ev.handle(), fence_timeout_ms(wd)) };
    if rc1 != WAIT_OBJECT_0 {
        return Err(format!("delayed event failed to wake: 0x{rc1:08X}"));
    }
    if fence.get_completed_value() < 1 {
        return Err("fence completed value < 1 after event wake".to_string());
    }
    Ok("delayed SetEventOnCompletion blocked before signal and woke cleanly after GPU work".to_string())
}

fn test_cpu_fence_signal_unblocks_gpu_wait(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let gate_fence = fx
        .device
        .create_fence(0, D3D12_FENCE_FLAG_NONE)
        .map_err(|hr| format!("CreateFence(gate) failed: {}", format_hresult(hr)))?;
    let done_fence = fx
        .device
        .create_fence(0, D3D12_FENCE_FLAG_NONE)
        .map_err(|hr| format!("CreateFence(done) failed: {}", format_hresult(hr)))?;
    let ev = Win32Event::new()?;

    let mut payload = vec![0u8; 4096];
    fill_deterministic_pattern(&mut payload, 0xC001_F00D);
    let expected_crc = crc32(&payload);
    let up = fx.create_upload_buffer_with_bytes(&payload)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 4096, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&rb, 0, &up, 0, 4096);
    if fx.direct_list.close() < 0 {
        return Err("Close failed".to_string());
    }

    // Queue waits on CPU-controlled gate_fence==1 BEFORE executing copy & signaling done_fence==1.
    let hr = fx.direct_queue.wait(&gate_fence, 1);
    if hr < 0 {
        return Err(format!("Queue::Wait(gate_fence, 1) failed: {}", format_hresult(hr)));
    }
    fx.direct_queue.execute_command_list(&fx.direct_list);
    let hr = fx.direct_queue.signal(&done_fence, 1);
    if hr < 0 {
        return Err(format!("Queue::Signal(done_fence, 1) failed: {}", format_hresult(hr)));
    }

    // Sleep briefly and confirm GPU is genuinely blocked waiting on gate_fence!
    thread::sleep(Duration::from_millis(15));
    let blocked_val = done_fence.get_completed_value();
    if blocked_val != 0 {
        return Err(format!(
            "GPU queue did NOT block on unsatisfied Queue::Wait(gate_fence=1): done_fence already {blocked_val}"
        ));
    }

    // Now unblock from CPU using ID3D12Fence::Signal(1)!
    wd.beat("cpu_signal_unblock", 0);
    let hr = gate_fence.signal(1);
    if hr < 0 {
        return Err(format!("ID3D12Fence::Signal(1) failed: {}", format_hresult(hr)));
    }

    fx.wait_fence_on(&done_fence, &ev, 1, fence_timeout_ms(wd), "wait_unblocked", 0, wd)?;
    let out = fx.read_readback_buffer(&rb, 4096)?;
    let actual_crc = crc32(&out);
    if actual_crc != expected_crc {
        return Err(format!("CRC mismatch after CPU unblock: expected=0x{expected_crc:08X} actual=0x{actual_crc:08X}"));
    }
    Ok(format!("CPU Fence::Signal(1) cleanly unblocked GPU Queue::Wait (crc=0x{actual_crc:08X})"))
}

fn test_multi_fence_wait_ordering(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let f_a = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let f_b = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let f_c = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let ev = Win32Event::new()?;

    let up_a = fx.create_upload_buffer_with_bytes(&[0x11u8; 512])?;
    let up_b = fx.create_upload_buffer_with_bytes(&[0x22u8; 512])?;
    let mid_a = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 512, 0, D3D12_RESOURCE_STATE_COMMON)?;
    let mid_b = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 512, 0, D3D12_RESOURCE_STATE_COMMON)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 1024, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    // Copy A on COPY queue -> signal f_a = 1 (mid_a decays back to COMMON)
    fx.reset_copy()?;
    fx.copy_list.copy_buffer_region(&mid_a, 0, &up_a, 0, 512);
    if fx.copy_list.close() < 0 {
        return Err("copy_list close failed".to_string());
    }
    fx.copy_queue.execute_command_list(&fx.copy_list);
    if fx.copy_queue.signal(&f_a, 1) < 0 {
        return Err("signal f_a failed".to_string());
    }

    // Copy B on COMPUTE queue -> signal f_b = 1 (mid_b transitioned back to COMMON)
    fx.reset_compute()?;
    fx.compute_list.copy_buffer_region(&mid_b, 0, &up_b, 0, 512);
    fx.compute_list.resource_barrier_transition(&mid_b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
    if fx.compute_list.close() < 0 {
        return Err("compute_list close failed".to_string());
    }
    fx.compute_queue.execute_command_list(&fx.compute_list);
    if fx.compute_queue.signal(&f_b, 1) < 0 {
        return Err("signal f_b failed".to_string());
    }

    // DIRECT waits on BOTH f_a and f_b, copies both buffers to readback, signals f_c = 1.
    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&rb, 0, &mid_a, 0, 512);
    fx.direct_list.copy_buffer_region(&rb, 512, &mid_b, 0, 512);
    if fx.direct_list.close() < 0 {
        return Err("direct_list close failed".to_string());
    }
    if fx.direct_queue.wait(&f_a, 1) < 0 || fx.direct_queue.wait(&f_b, 1) < 0 {
        return Err("Queue::Wait(f_a/f_b) failed".to_string());
    }
    fx.direct_queue.execute_command_list(&fx.direct_list);
    if fx.direct_queue.signal(&f_c, 1) < 0 {
        return Err("signal f_c failed".to_string());
    }
    fx.wait_fence_on(&f_c, &ev, 1, fence_timeout_ms(wd), "wait_fc", 0, wd)?;

    let out = fx.read_readback_buffer(&rb, 1024)?;
    if !out[..512].iter().all(|&b| b == 0x11) || !out[512..].iter().all(|&b| b == 0x22) {
        return Err("multi-fence join produced wrong buffer contents".to_string());
    }
    Ok("multi-fence join (COPY f_a + COMPUTE f_b -> DIRECT f_c) verified".to_string())
}

fn test_fence_completed_value_progression(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let fence = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let ev = Win32Event::new()?;
    let milestones = [10u64, 20, 30, 40];
    for &m in &milestones {
        if fx.direct_queue.signal(&fence, m) < 0 {
            return Err(format!("Signal({m}) failed"));
        }
    }
    fx.wait_fence_on(&fence, &ev, 40, fence_timeout_ms(wd), "wait_40", 0, wd)?;
    let final_v = fence.get_completed_value();
    if final_v != 40 {
        return Err(format!("expected completed==40, got {final_v}"));
    }
    Ok("fence progression 10->20->30->40 reached exact final value 40".to_string())
}

fn test_fence_nonzero_initial_value(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let fence = fx.device.create_fence(1000, 0).map_err(format_hresult)?;
    let ev = Win32Event::new()?;
    let init = fence.get_completed_value();
    if init != 1000 {
        return Err(format!("expected initial completed value 1000, got {init}"));
    }
    if fx.direct_queue.signal(&fence, 1005) < 0 {
        return Err("Signal(1005) failed".to_string());
    }
    fx.wait_fence_on(&fence, &ev, 1005, fence_timeout_ms(wd), "wait_1005", 0, wd)?;
    let end = fence.get_completed_value();
    if end != 1005 {
        return Err(format!("expected final value 1005, got {end}"));
    }
    Ok("non-zero initial fence 1000 -> 1005 verified".to_string())
}

fn test_allocator_ring_3x60(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const RING: usize = 3;
    const FRAMES: u64 = 60;
    let mut allocs = Vec::with_capacity(RING);
    for _ in 0..RING {
        allocs.push(
            fx.device
                .create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(|hr| format!("CreateCommandAllocator failed: {}", format_hresult(hr)))?,
        );
    }
    let list = fx
        .device
        .create_command_list(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocs[0])
        .map_err(|hr| format!("CreateCommandList failed: {}", format_hresult(hr)))?;
    if list.close() < 0 {
        return Err("initial close failed".to_string());
    }
    let fence = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let ev = Win32Event::new()?;
    let timeout = fence_timeout_ms(wd);

    let mut uploads = Vec::with_capacity(RING);
    let mut readbacks = Vec::with_capacity(RING);
    for _ in 0..RING {
        uploads.push(fx.create_buffer(D3D12_HEAP_TYPE_UPLOAD, 1024, 0, D3D12_RESOURCE_STATE_GENERIC_READ)?);
        readbacks.push(fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 1024, 0, D3D12_RESOURCE_STATE_COPY_DEST)?);
    }

    let mut slot_fences = [0u64; RING];
    let mut slot_expected_crc = [0u32; RING];
    let mut counter = 0u64;
    let mut data = vec![0u8; 1024];

    for frame in 0..FRAMES {
        wd.beat("alloc_ring", frame);
        let slot = (frame as usize) % RING;
        if slot_fences[slot] > 0 {
            fx.wait_fence_on(&fence, &ev, slot_fences[slot], timeout, "ring_wait_slot", frame, wd)?;
            let got = fx.read_readback_buffer(&readbacks[slot], 1024)?;
            let got_crc = crc32(&got);
            if got_crc != slot_expected_crc[slot] {
                return Err(format!(
                    "ring frame {frame} slot {slot} CRC mismatch: expected=0x{:08X} got=0x{got_crc:08X}",
                    slot_expected_crc[slot]
                ));
            }
        }
        fill_deterministic_pattern(&mut data, 0xA110_0000 + frame as u32);
        slot_expected_crc[slot] = crc32(&data);
        fx.write_upload_buffer(&uploads[slot], &data)?;

        if allocs[slot].reset() < 0 || list.reset(&allocs[slot], None) < 0 {
            return Err(format!("Reset failed at frame {frame}"));
        }
        list.copy_buffer_region(&readbacks[slot], 0, &uploads[slot], 0, 1024);
        if list.close() < 0 {
            return Err(format!("Close failed at frame {frame}"));
        }
        fx.direct_queue.execute_command_list(&list);
        counter += 1;
        if fx.direct_queue.signal(&fence, counter) < 0 {
            return Err(format!("Signal failed at frame {frame}"));
        }
        slot_fences[slot] = counter;
    }

    // Drain & verify final 3 slots.
    fx.wait_fence_on(&fence, &ev, counter, timeout, "ring_drain", FRAMES, wd)?;
    for slot in 0..RING {
        let got = fx.read_readback_buffer(&readbacks[slot], 1024)?;
        if crc32(&got) != slot_expected_crc[slot] {
            return Err(format!("final ring slot {slot} CRC mismatch"));
        }
    }
    Ok("3-allocator ring recycled across 60 frames with per-frame CRC32 verification".to_string())
}

// ============================================================================
// 2. Multi-Command-List Execution Ordering (5 tests)
// ============================================================================

fn test_exec_2_cmdlists_raw_waw(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let mut pat1 = vec![0u8; 4096];
    let mut pat2 = vec![0u8; 4096];
    fill_deterministic_pattern(&mut pat1, 0x1111_2222);
    fill_deterministic_pattern(&mut pat2, 0x3333_4444);
    let expected_crc = crc32(&pat2);

    let up1 = fx.create_upload_buffer_with_bytes(&pat1)?;
    let up2 = fx.create_upload_buffer_with_bytes(&pat2)?;
    let shared = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 4096, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 4096, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let (_a0, l0) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l0.copy_buffer_region(&shared, 0, &up1, 0, 4096);
    if l0.close() < 0 {
        return Err("l0 close failed".to_string());
    }

    let (_a1, l1) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l1.copy_buffer_region(&shared, 0, &up2, 0, 4096);
    l1.resource_barrier_transition(&shared, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l1.copy_buffer_region(&rb, 0, &shared, 0, 4096);
    if l1.close() < 0 {
        return Err("l1 close failed".to_string());
    }

    fx.direct_queue.execute_command_lists_raw(&[l0.as_ptr(), l1.as_ptr()]);
    fx.signal_and_wait_queue(&fx.direct_queue, "exec_2_cmdlists", 0, wd)?;

    let out = fx.read_readback_buffer(&rb, 4096)?;
    let got = crc32(&out);
    if got != expected_crc {
        return Err(format!("2-cmdlist WAW/RAW mismatch: expected=0x{expected_crc:08X} got=0x{got:08X}"));
    }
    Ok(format!("ExecuteCommandLists(2) strict WAW+RAW ordering verified (crc=0x{got:08X})"))
}

fn test_exec_8_cmdlists_waw_chain(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const N: usize = 8;
    let shared = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 1024, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 1024, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let mut uploads = Vec::with_capacity(N);
    let mut allocs = Vec::with_capacity(N + 1);
    let mut lists = Vec::with_capacity(N + 1);
    let mut last_crc = 0u32;

    for i in 0..N {
        let mut buf = vec![0u8; 1024];
        fill_deterministic_pattern(&mut buf, 0x8000_0000 + i as u32);
        last_crc = crc32(&buf);
        let up = fx.create_upload_buffer_with_bytes(&buf)?;
        let (a, l) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        l.copy_buffer_region(&shared, 0, &up, 0, 1024);
        if l.close() < 0 {
            return Err(format!("l{i} close failed"));
        }
        uploads.push(up);
        allocs.push(a);
        lists.push(l);
    }

    let (ar, lr) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    lr.resource_barrier_transition(&shared, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    lr.copy_buffer_region(&rb, 0, &shared, 0, 1024);
    if lr.close() < 0 {
        return Err("lr close failed".to_string());
    }
    allocs.push(ar);
    lists.push(lr);

    let raw: Vec<_> = lists.iter().map(|l| l.as_ptr()).collect();
    fx.direct_queue.execute_command_lists_raw(&raw);
    fx.signal_and_wait_queue(&fx.direct_queue, "exec_8_cmdlists", 0, wd)?;

    let out = fx.read_readback_buffer(&rb, 1024)?;
    let got = crc32(&out);
    if got != last_crc {
        return Err(format!("8-cmdlist WAW mismatch: expected=0x{last_crc:08X} got=0x{got:08X}"));
    }
    Ok(format!("ExecuteCommandLists(9) 8-step WAW chain verified (crc=0x{got:08X})"))
}

fn test_exec_16_cmdlists_compute_accum(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const N: u32 = 16;
    const ELEMS: u32 = 64;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_affine_cs(fx)?;

    let init: Vec<u32> = (0..ELEMS).map(|i| i + 1).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let uav = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        bytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let mut allocs = Vec::with_capacity((N + 2) as usize);
    let mut lists = Vec::with_capacity((N + 2) as usize);

    // Init cmd list
    let (a_init, l_init) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l_init.copy_buffer_region(&uav, 0, &up, 0, bytes);
    l_init.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if l_init.close() < 0 {
        return Err("init close failed".to_string());
    }
    allocs.push(a_init);
    lists.push(l_init);

    let mut expected = init;
    for step in 1..=N {
        let mul = 3u32;
        let add = step;
        for v in &mut expected {
            *v = v.wrapping_mul(mul).wrapping_add(add);
        }
        let (a, l) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        l.set_compute_root_signature(&rs);
        l.set_pipeline_state(&pso);
        l.set_compute_root_32bit_constants(0, &[mul, add, 0, ELEMS], 0);
        l.set_compute_root_uav(1, uav.get_gpu_virtual_address());
        l.dispatch(1, 1, 1);
        l.resource_barrier_uav(Some(&uav));
        if l.close() < 0 {
            return Err(format!("step {step} close failed"));
        }
        allocs.push(a);
        lists.push(l);
    }

    let (a_rb, l_rb) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l_rb.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l_rb.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    if l_rb.close() < 0 {
        return Err("rb close failed".to_string());
    }
    allocs.push(a_rb);
    lists.push(l_rb);

    let raw: Vec<_> = lists.iter().map(|l| l.as_ptr()).collect();
    fx.direct_queue.execute_command_lists_raw(&raw);
    fx.signal_and_wait_queue(&fx.direct_queue, "exec_16_cmdlists", 0, wd)?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    if out != expected.as_slice() {
        return Err(format!(
            "16-cmdlist non-commutative affine mismatch at [0]: expected={} got={}",
            expected[0], out[0]
        ));
    }
    Ok(format!("ExecuteCommandLists(18) 16 non-commutative CS steps exact match (out[0]={})", out[0]))
}

fn test_exec_mixed_copy_compute(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const ELEMS: u32 = 128;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_affine_cs(fx)?;
    let init: Vec<u32> = (0..ELEMS).map(|i| i * 7 + 3).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let buf_a = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let buf_b = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let (_a0, l0) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l0.copy_buffer_region(&buf_a, 0, &up, 0, bytes);
    l0.resource_barrier_transition(&buf_a, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    l0.close();

    let (_a1, l1) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l1.set_compute_root_signature(&rs);
    l1.set_pipeline_state(&pso);
    l1.set_compute_root_32bit_constants(0, &[5, 11, 0, ELEMS], 0);
    l1.set_compute_root_uav(1, buf_a.get_gpu_virtual_address());
    l1.dispatch(2, 1, 1);
    l1.resource_barrier_transition(&buf_a, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l1.close();

    let (_a2, l2) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l2.copy_buffer_region(&buf_b, 0, &buf_a, 0, bytes);
    l2.resource_barrier_transition(&buf_b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    l2.close();

    let (_a3, l3) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l3.set_compute_root_signature(&rs);
    l3.set_pipeline_state(&pso);
    l3.set_compute_root_32bit_constants(0, &[2, 19, 0, ELEMS], 0);
    l3.set_compute_root_uav(1, buf_b.get_gpu_virtual_address());
    l3.dispatch(2, 1, 1);
    l3.resource_barrier_transition(&buf_b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l3.copy_buffer_region(&rb, 0, &buf_b, 0, bytes);
    l3.close();

    fx.direct_queue.execute_command_lists_raw(&[l0.as_ptr(), l1.as_ptr(), l2.as_ptr(), l3.as_ptr()]);
    fx.signal_and_wait_queue(&fx.direct_queue, "mixed_copy_compute", 0, wd)?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    for (i, &v) in out.iter().enumerate() {
        let exp = (init[i].wrapping_mul(5).wrapping_add(11)).wrapping_mul(2).wrapping_add(19);
        if v != exp {
            return Err(format!("mixed copy/compute mismatch at [{i}]: expected={exp} got={v}"));
        }
    }
    Ok("4-cmdlist mixed copy->CS->copy->CS batch exact match".to_string())
}

fn test_single_cmdlist_16_waw(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const STEPS: usize = 16;
    const SLICE: u64 = 512;
    let mut big = vec![0u8; (SLICE as usize) * STEPS];
    for i in 0..STEPS {
        fill_deterministic_pattern(&mut big[i * 512..(i + 1) * 512], 0x5500 + i as u32);
    }
    let expected_crc = crc32(&big[(STEPS - 1) * 512..]);
    let up = fx.create_upload_buffer_with_bytes(&big)?;
    let dst = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, SLICE, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, SLICE, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    for i in 0..STEPS {
        fx.direct_list.copy_buffer_region(&dst, 0, &up, (i as u64) * SLICE, SLICE);
    }
    fx.direct_list.resource_barrier_transition(&dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &dst, 0, SLICE);
    fx.close_and_exec_direct(wd, "single_16_waw")?;

    let out = fx.read_readback_buffer(&rb, SLICE as usize)?;
    let got = crc32(&out);
    if got != expected_crc {
        return Err(format!("16 WAW overwrites mismatch: expected=0x{expected_crc:08X} got=0x{got:08X}"));
    }
    Ok(format!("16 sequential WAW overwrites in 1 cmdlist matched last write (crc=0x{got:08X})"))
}

// ============================================================================
// 3. Resource / UAV / Aliasing / Subresource Barriers (10 tests)
// ============================================================================

fn test_barrier_copy_12_hop(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HOPS: usize = 12;
    const SIZE: usize = 16 * 1024;
    let mut pat = vec![0u8; SIZE];
    fill_deterministic_pattern(&mut pat, 0x1212_3434);
    let expected_crc = crc32(&pat);

    let up = fx.create_upload_buffer_with_bytes(&pat)?;
    let mut hops = Vec::with_capacity(HOPS);
    for _ in 0..HOPS {
        hops.push(fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, SIZE as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?);
    }
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, SIZE as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&hops[0], 0, &up, 0, SIZE as u64);
    for i in 0..HOPS {
        fx.direct_list.resource_barrier_transition(
            &hops[i],
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        if i + 1 < HOPS {
            fx.direct_list.copy_buffer_region(&hops[i + 1], 0, &hops[i], 0, SIZE as u64);
        } else {
            fx.direct_list.copy_buffer_region(&rb, 0, &hops[i], 0, SIZE as u64);
        }
    }
    fx.close_and_exec_direct(wd, "copy_12_hop")?;

    let out = fx.read_readback_buffer(&rb, SIZE)?;
    let got = crc32(&out);
    if got != expected_crc {
        return Err(format!("12-hop copy chain CRC mismatch: expected=0x{expected_crc:08X} got=0x{got:08X}"));
    }
    Ok(format!("12-hop COPY_DEST->COPY_SOURCE chain verified (crc=0x{got:08X})"))
}

fn test_barrier_rtv_to_ps_srv(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let (rs, pso) = build_sample_add_gfx(fx, DXGI_FORMAT_R8G8B8A8_UNORM)?;
    let desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt1 = fx.create_tex2d(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let rt2 = fx.create_tex2d(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;

    fx.device.create_render_target_view(&rt1, None, fx.rtv_cpu(0));
    fx.device.create_render_target_view(&rt2, None, fx.rtv_cpu(1));
    fx.device.create_shader_resource_view(&rt1, None, fx.csu_gpu_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.25, 0.5, 0.75, 1.0], None);
    fx.direct_list.resource_barrier_transition(
        &rt1,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );

    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    let add: [u32; 4] = [0.25f32.to_bits(), 0.25f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits()];
    fx.direct_list.set_graphics_root_32bit_constants(1, &add, 0);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(1)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "rtv_to_srv")?;

    let (pixels, layout) = fx.readback_texture_subresource(&rt2, &desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px = &pixels[16 * layout.footprint.row_pitch as usize + 16 * 4..][..4];
    // Expected ~(0.50, 0.75, 0.75, 1.0) -> (128, 191, 191, 255)
    if (px[0] as i32 - 128).abs() > 3 || (px[1] as i32 - 191).abs() > 3 || (px[2] as i32 - 191).abs() > 3 {
        return Err(format!("RTV->PS_SRV readback mismatch: got RGBA={px:?}, expected ~(128,191,191,255)"));
    }
    Ok(format!("RENDER_TARGET->PIXEL_SHADER_RESOURCE barrier verified (RGBA={px:?})"))
}

fn test_barrier_rtv_srv_pingpong_6(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let (rs, pso) = build_sample_add_gfx(fx, DXGI_FORMAT_R8G8B8A8_UNORM)?;
    let desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let tex = [
        fx.create_tex2d(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?,
        fx.create_tex2d(&desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, None)?,
    ];
    fx.device.create_render_target_view(&tex[0], None, fx.rtv_cpu(0));
    fx.device.create_render_target_view(&tex[1], None, fx.rtv_cpu(1));
    fx.device.create_shader_resource_view(&tex[0], None, fx.csu_gpu_cpu(0));
    fx.device.create_shader_resource_view(&tex[1], None, fx.csu_gpu_cpu(1));

    fx.reset_direct()?;
    // Seed tex[0] = (0.1, 0.0, 0.0, 1.0)
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.1, 0.0, 0.0, 1.0], None);

    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    let add: [u32; 4] = [0.1f32.to_bits(), 0.05f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits()];
    fx.direct_list.set_graphics_root_32bit_constants(1, &add, 0);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    let mut src_idx = 0usize;
    for pass in 0..6 {
        wd.beat("pingpong_record", pass);
        let dst_idx = 1 - src_idx;
        fx.direct_list.resource_barrier_transition(
            &tex[src_idx],
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
        fx.direct_list.resource_barrier_transition(
            &tex[dst_idx],
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(dst_idx)], None);
        fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(src_idx));
        fx.direct_list.draw_instanced(3, 1, 0, 0);
        src_idx = dst_idx;
    }
    fx.close_and_exec_direct(wd, "rtv_srv_pingpong_6")?;

    // After 6 passes: R = 0.1 + 6*0.1 = 0.7 (~178), G = 6*0.05 = 0.3 (~76)
    let (pixels, layout) = fx.readback_texture_subresource(&tex[src_idx], &desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px = &pixels[16 * layout.footprint.row_pitch as usize + 16 * 4..][..4];
    if (px[0] as i32 - 178).abs() > 8 || (px[1] as i32 - 76).abs() > 8 {
        return Err(format!("6-pass ping-pong mismatch: got RGBA={px:?}, expected ~(178,76,0,255)"));
    }
    Ok(format!("6-pass RTV<->SRV ping-pong exact accumulation (RGBA={px:?})"))
}

fn test_barrier_uav_to_nonpixel_srv(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const ELEMS: u32 = 256;
    let bytes = (ELEMS * 4) as u64;
    let (rs1, pso1) = build_affine_cs(fx)?;
    let (rs2, pso2) = build_srv_to_uav_cs(fx)?;

    let init: Vec<u32> = (0..ELEMS).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let buf_a = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let buf_b = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&buf_a, 0, &up, 0, bytes);
    fx.direct_list.resource_barrier_transition(&buf_a, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // CS1 writes buf_a[i] = i * 3 + 7
    fx.direct_list.set_compute_root_signature(&rs1);
    fx.direct_list.set_pipeline_state(&pso1);
    fx.direct_list.set_compute_root_32bit_constants(0, &[3, 7, 0, ELEMS], 0);
    fx.direct_list.set_compute_root_uav(1, buf_a.get_gpu_virtual_address());
    fx.direct_list.dispatch(ELEMS / 64, 1, 1);

    // Transition UAV -> NON_PIXEL_SHADER_RESOURCE
    fx.direct_list.resource_barrier_transition(
        &buf_a,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );

    // CS2 reads buf_a as SRV and writes (a ^ 0xA5A5) + 13 to buf_b
    fx.direct_list.set_compute_root_signature(&rs2);
    fx.direct_list.set_pipeline_state(&pso2);
    fx.direct_list.set_compute_root_32bit_constants(0, &[0xA5A5, 13, ELEMS, 0], 0);
    fx.direct_list.set_compute_root_srv(1, buf_a.get_gpu_virtual_address());
    fx.direct_list.set_compute_root_uav(2, buf_b.get_gpu_virtual_address());
    fx.direct_list.dispatch(ELEMS / 64, 1, 1);

    fx.direct_list.resource_barrier_transition(&buf_b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &buf_b, 0, bytes);
    fx.close_and_exec_direct(wd, "uav_to_nonpixel_srv")?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    for (i, &v) in out.iter().enumerate() {
        let a = (i as u32) * 3 + 7;
        let exp = (a ^ 0xA5A5).wrapping_add(13);
        if v != exp {
            return Err(format!("UAV->NON_PIXEL_SRV mismatch at [{i}]: expected={exp} got={v}"));
        }
    }
    Ok("UNORDERED_ACCESS->NON_PIXEL_SHADER_RESOURCE barrier verified across 256 u32s".to_string())
}

fn test_barrier_uav_16_dispatches(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const ELEMS: u32 = 256;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_inc_cs(fx)?;
    let zeros = vec![0u8; bytes as usize];
    let up = fx.create_upload_buffer_with_bytes(&zeros)?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&uav, 0, &up, 0, bytes);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_uav(0, uav.get_gpu_virtual_address());

    for _ in 0..16 {
        fx.direct_list.dispatch(ELEMS / 64, 1, 1);
        fx.direct_list.resource_barrier_uav(Some(&uav));
    }
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    fx.close_and_exec_direct(wd, "uav_16_dispatches")?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    if let Some((idx, &val)) = out.iter().enumerate().find(|&(_, &v)| v != 16) {
        return Err(format!("UAV barrier 16x increment failed at [{idx}]: expected=16 got={val}"));
    }
    Ok("16 sequential CS dispatches with UAV barriers produced exact count == 16 across 256 lanes".to_string())
}

fn test_barrier_uav_noncommutative(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const ELEMS: u32 = 128;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_affine_cs(fx)?;
    let init: Vec<u32> = (0..ELEMS).map(|i| i + 5).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&uav, 0, &up, 0, bytes);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_uav(1, uav.get_gpu_virtual_address());

    let mut expected = init;
    for step in 1u32..=10 {
        for v in &mut expected {
            *v = v.wrapping_mul(2).wrapping_add(step);
        }
        fx.direct_list.set_compute_root_32bit_constants(0, &[2, step, 0, ELEMS], 0);
        fx.direct_list.dispatch(ELEMS / 64, 1, 1);
        fx.direct_list.resource_barrier_uav(Some(&uav));
    }
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    fx.close_and_exec_direct(wd, "uav_noncomm_10")?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    if out != expected.as_slice() {
        return Err(format!("UAV non-commutative mismatch: expected[0]={} got[0]={}", expected[0], out[0]));
    }
    Ok(format!("10-step non-commutative UAV barrier chain exact match (out[0]={})", out[0]))
}

fn test_barrier_aliasing_placed_buffers(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const SZ: u64 = 65536;
    let heap = fx
        .device
        .create_heap(&D3d12HeapDesc {
            size_in_bytes: SZ,
            properties: heap_props(D3D12_HEAP_TYPE_DEFAULT),
            alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
            flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        })
        .map_err(|hr| format!("CreateHeap failed: {}", format_hresult(hr)))?;

    let bdesc = buffer_desc(4096, D3D12_RESOURCE_FLAG_NONE);
    let res_a = fx
        .device
        .create_placed_resource(&heap, 0, &bdesc, D3D12_RESOURCE_STATE_COPY_DEST, None)
        .map_err(|hr| format!("CreatePlacedResource(A) failed: {}", format_hresult(hr)))?;
    let res_b = fx
        .device
        .create_placed_resource(&heap, 0, &bdesc, D3D12_RESOURCE_STATE_COPY_DEST, None)
        .map_err(|hr| format!("CreatePlacedResource(B) failed: {}", format_hresult(hr)))?;

    let mut pat_a = vec![0u8; 4096];
    let mut pat_b = vec![0u8; 4096];
    fill_deterministic_pattern(&mut pat_a, 0xAAAA_0001);
    fill_deterministic_pattern(&mut pat_b, 0xBBBB_0002);
    let crc_a = crc32(&pat_a);
    let crc_b = crc32(&pat_b);

    let up_a = fx.create_upload_buffer_with_bytes(&pat_a)?;
    let up_b = fx.create_upload_buffer_with_bytes(&pat_b)?;
    let rb_a = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 4096, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb_b = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 4096, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&res_a, 0, &up_a, 0, 4096);
    fx.direct_list.resource_barrier_transition(&res_a, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb_a, 0, &res_a, 0, 4096);

    // Aliasing barrier switching ownership from res_a to res_b on the same heap memory.
    fx.direct_list.resource_barrier_aliasing(Some(&res_a), Some(&res_b));
    fx.direct_list.copy_buffer_region(&res_b, 0, &up_b, 0, 4096);
    fx.direct_list.resource_barrier_transition(&res_b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb_b, 0, &res_b, 0, 4096);
    fx.close_and_exec_direct(wd, "aliasing_placed_bufs")?;

    let got_a = crc32(&fx.read_readback_buffer(&rb_a, 4096)?);
    let got_b = crc32(&fx.read_readback_buffer(&rb_b, 4096)?);
    if got_a != crc_a || got_b != crc_b {
        return Err(format!("aliasing buffers mismatch: A(0x{got_a:08X} vs 0x{crc_a:08X}) B(0x{got_b:08X} vs 0x{crc_b:08X})"));
    }
    Ok(format!("ALIASING barrier on placed buffers verified (A=0x{got_a:08X} B=0x{got_b:08X})"))
}

fn test_barrier_aliasing_placed_textures(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let tdesc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let info = fx.device.get_resource_allocation_info(0, &[tdesc]);
    let heap_size = info.size_in_bytes.max(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    let heap = fx
        .device
        .create_heap(&D3d12HeapDesc {
            size_in_bytes: heap_size,
            properties: heap_props(D3D12_HEAP_TYPE_DEFAULT),
            alignment: info.alignment.max(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT),
            flags: D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
        })
        .map_err(|hr| format!("CreateHeap(RT) failed: {}", format_hresult(hr)))?;

    let tex_a = fx
        .device
        .create_placed_resource(&heap, 0, &tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)
        .map_err(|hr| format!("CreatePlacedResource(TexA) failed: {}", format_hresult(hr)))?;
    let tex_b = fx
        .device
        .create_placed_resource(&heap, 0, &tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)
        .map_err(|hr| format!("CreatePlacedResource(TexB) failed: {}", format_hresult(hr)))?;

    fx.device.create_render_target_view(&tex_a, None, fx.rtv_cpu(0));
    fx.device.create_render_target_view(&tex_b, None, fx.rtv_cpu(1));

    let (layout, _, _, total) = fx.device.get_copyable_footprints(&tdesc);
    let rb_a = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, total.max(256), 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb_b = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, total.max(256), 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[1.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.resource_barrier_transition(&tex_a, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
    let dst_a = D3d12TextureCopyLocation {
        resource: rb_a.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: layout },
    };
    let src_a = D3d12TextureCopyLocation {
        resource: tex_a.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    fx.direct_list.copy_texture_region(&dst_a, 0, 0, 0, &src_a, None);

    fx.direct_list.resource_barrier_aliasing(Some(&tex_a), Some(&tex_b));
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(1), &[0.0, 0.0, 1.0, 1.0], None);
    fx.direct_list.resource_barrier_transition(&tex_b, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
    let dst_b = D3d12TextureCopyLocation {
        resource: rb_b.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: layout },
    };
    let src_b = D3d12TextureCopyLocation {
        resource: tex_b.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    fx.direct_list.copy_texture_region(&dst_b, 0, 0, 0, &src_b, None);
    fx.close_and_exec_direct(wd, "aliasing_placed_texs")?;

    let ba = fx.read_readback_buffer(&rb_a, total as usize)?;
    let bb = fx.read_readback_buffer(&rb_b, total as usize)?;
    let pa = &ba[0..4];
    let pb = &bb[0..4];
    if pa != [255, 0, 0, 255] || pb != [0, 0, 255, 255] {
        return Err(format!("aliasing placed textures mismatch: A={pa:?} B={pb:?}"));
    }
    Ok(format!("ALIASING barrier on placed RT textures verified (A={pa:?}, B={pb:?})"))
}

fn test_barrier_subresource_mips(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 2, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let tex = fx.create_tex2d(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;

    let rtv0 = D3d12RenderTargetViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_RTV_DIMENSION_TEXTURE2D,
        u: D3d12RtvUnion {
            texture2d: D3d12Tex2dRtv { mip_slice: 0, plane_slice: 0 },
        },
    };
    let rtv1 = D3d12RenderTargetViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_RTV_DIMENSION_TEXTURE2D,
        u: D3d12RtvUnion {
            texture2d: D3d12Tex2dRtv { mip_slice: 1, plane_slice: 0 },
        },
    };
    fx.device.create_render_target_view(&tex, Some(&rtv0), fx.rtv_cpu(0));
    fx.device.create_render_target_view(&tex, Some(&rtv1), fx.rtv_cpu(1));

    let (lay0, _, _, tot0) = fx.device.get_copyable_footprints_subresource(&desc, 0);
    let (lay1, _, _, tot1) = fx.device.get_copyable_footprints_subresource(&desc, 1);
    let rb0 = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, tot0.max(256), 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb1 = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, tot1.max(256), 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    // Clear mip 0 to red, transition ONLY subresource 0 to COPY_SOURCE while mip 1 stays RENDER_TARGET!
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[1.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.resource_barrier_transition_subresource(
        &tex,
        0,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    // Clear mip 1 to green while mip 0 is COPY_SOURCE.
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(1), &[0.0, 1.0, 0.0, 1.0], None);

    // Copy mip 0 now, then transition mip 1 to COPY_SOURCE and copy mip 1.
    let dst0 = D3d12TextureCopyLocation {
        resource: rb0.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: lay0 },
    };
    let src0 = D3d12TextureCopyLocation {
        resource: tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    fx.direct_list.copy_texture_region(&dst0, 0, 0, 0, &src0, None);

    fx.direct_list.resource_barrier_transition_subresource(
        &tex,
        1,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let dst1 = D3d12TextureCopyLocation {
        resource: rb1.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: lay1 },
    };
    let src1 = D3d12TextureCopyLocation {
        resource: tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 1 },
    };
    fx.direct_list.copy_texture_region(&dst1, 0, 0, 0, &src1, None);
    fx.close_and_exec_direct(wd, "subresource_mips")?;

    let p0 = &fx.read_readback_buffer(&rb0, tot0 as usize)?[0..4];
    let p1 = &fx.read_readback_buffer(&rb1, tot1 as usize)?[0..4];
    if p0 != [255, 0, 0, 255] || p1 != [0, 255, 0, 255] {
        return Err(format!("subresource mip barrier mismatch: mip0={p0:?} mip1={p1:?}"));
    }
    Ok("per-subresource barriers on mip 0 vs mip 1 verified independently".to_string())
}

fn test_barrier_uav_to_copy_source(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const ELEMS: u32 = 4096;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_affine_cs(fx)?;
    let init: Vec<u32> = (0..ELEMS).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&uav, 0, &up, 0, bytes);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_32bit_constants(0, &[17, 42, 0, ELEMS], 0);
    fx.direct_list.set_compute_root_uav(1, uav.get_gpu_virtual_address());
    fx.direct_list.dispatch(ELEMS / 64, 1, 1);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    fx.close_and_exec_direct(wd, "uav_to_copy_src")?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    for (i, &v) in out.iter().enumerate() {
        let exp = (i as u32) * 17 + 42;
        if v != exp {
            return Err(format!("UAV->COPY_SOURCE mismatch at [{i}]: expected={exp} got={v}"));
        }
    }
    Ok("UAV->COPY_SOURCE barrier verified across 4096 u32 elements".to_string())
}

// ============================================================================
// 4. Multi-Queue Cross-Queue Synchronization (8 tests)
// ============================================================================

fn test_queue_copy_to_direct(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // COPY queue uploads a color CB -> fence signal -> DIRECT queue Wait + renders using CB -> readback verify!
    let cb_data: [f32; 4] = [0.2, 0.8, 0.4, 1.0];
    let mut cb_bytes = [0u8; 256];
    cb_bytes[..16].copy_from_slice(bytemuck::cast_slice(&cb_data));
    let up = fx.create_upload_buffer_with_bytes(&cb_bytes)?;
    let cb_gpu = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, 0, D3D12_RESOURCE_STATE_COMMON)?;

    let fence = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    fx.reset_copy()?;
    fx.copy_list.copy_buffer_region(&cb_gpu, 0, &up, 0, 256);
    if fx.copy_list.close() < 0 {
        return Err("copy_list close failed".to_string());
    }
    fx.copy_queue.execute_command_list(&fx.copy_list);
    if fx.copy_queue.signal(&fence, 1) < 0 {
        return Err("copy_queue signal failed".to_string());
    }

    // DIRECT waits on COPY fence and renders fullscreen quad sampling inline root CBV.
    let params = [root_param_inline(D3D12_ROOT_PARAMETER_TYPE_CBV, 0, D3D12_SHADER_VISIBILITY_PIXEL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let pso = fx.create_graphics_pso(&pdesc)?;

    let tdesc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.resource_barrier_transition(&cb_gpu, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_cbv(0, cb_gpu.get_gpu_virtual_address());
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    if fx.direct_list.close() < 0 {
        return Err("direct_list close failed".to_string());
    }

    if fx.direct_queue.wait(&fence, 1) < 0 {
        return Err("direct_queue.wait(COPY fence) failed".to_string());
    }
    fx.direct_queue.execute_command_list(&fx.direct_list);
    fx.signal_and_wait_queue(&fx.direct_queue, "copy_to_direct", 0, wd)?;

    let (pixels, layout) = fx.readback_texture_subresource(&rt, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px = &pixels[16 * layout.footprint.row_pitch as usize + 16 * 4..][..4];
    if (px[0] as i32 - 51).abs() > 3 || (px[1] as i32 - 204).abs() > 3 || (px[2] as i32 - 102).abs() > 3 {
        return Err(format!("COPY->DIRECT rendered color mismatch: got={px:?} expected~(51,204,102,255)"));
    }
    Ok(format!("COPY->DIRECT cross-queue sync verified (rendered RGBA={px:?})"))
}

fn test_queue_direct_to_compute(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // DIRECT clears RT to (0.5, 0.25, 0.75, 1.0) and transitions to COMMON -> fence -> COMPUTE reads RT via SRV and writes RGBA u32s to UAV -> readback verify!
    let tdesc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));
    fx.device.create_shader_resource_view(&rt, None, fx.csu_gpu_cpu(10));

    let fence = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.5, 0.25, 0.75, 1.0], None);
    fx.direct_list.resource_barrier_transition(&rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON);
    if fx.direct_list.close() < 0 {
        return Err("direct close failed".to_string());
    }
    fx.direct_queue.execute_command_list(&fx.direct_list);
    if fx.direct_queue.signal(&fence, 1) < 0 {
        return Err("direct signal failed".to_string());
    }

    const HLSL_CS_READ_TEX: &str = r#"
    Texture2D<float4> gTex : register(t0);
    RWStructuredBuffer<uint> gOut : register(u0);
    [numthreads(16, 16, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        float4 c = gTex.Load(int3(tid.xy, 0));
        uint r = (uint)round(c.r * 255.0);
        uint g = (uint)round(c.g * 255.0);
        uint b = (uint)round(c.b * 255.0);
        uint a = (uint)round(c.a * 255.0);
        gOut[tid.y * 16 + tid.x] = r | (g << 8) | (b << 16) | (a << 24);
    }
    "#;
    let range = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let params = [
        root_param_table(&range, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_read_tex_rgba", HLSL_CS_READ_TEX, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let out_bytes = 16 * 16 * 4u64;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, out_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, out_bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_compute()?;
    fx.compute_list.resource_barrier_transition(&rt, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    fx.compute_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.compute_list.set_compute_root_signature(&rs);
    fx.compute_list.set_pipeline_state(&pso);
    fx.compute_list.set_compute_root_descriptor_table(0, fx.csu_gpu_gpu(10));
    fx.compute_list.set_compute_root_uav(1, uav.get_gpu_virtual_address());
    fx.compute_list.dispatch(1, 1, 1);
    fx.compute_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.compute_list.copy_buffer_region(&rb, 0, &uav, 0, out_bytes);
    if fx.compute_list.close() < 0 {
        return Err("compute close failed".to_string());
    }

    if fx.compute_queue.wait(&fence, 1) < 0 {
        return Err("compute_queue.wait failed".to_string());
    }
    fx.compute_queue.execute_command_list(&fx.compute_list);
    fx.signal_and_wait_queue(&fx.compute_queue, "direct_to_compute", 0, wd)?;

    let data = fx.read_readback_buffer(&rb, out_bytes as usize)?;
    let px = &data[0..4];
    if (px[0] as i32 - 128).abs() > 2 || (px[1] as i32 - 64).abs() > 2 || (px[2] as i32 - 191).abs() > 2 {
        return Err(format!("DIRECT->COMPUTE pixel mismatch: got={px:?} expected~(128,64,191,255)"));
    }
    Ok(format!("DIRECT->COMPUTE cross-queue sync verified (CS sampled RGBA={px:?})"))
}

fn test_queue_compute_to_direct(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const ELEMS: u32 = 512;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_affine_cs(fx)?;
    let init: Vec<u32> = (0..ELEMS).map(|i| i + 10).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let fence = fx.device.create_fence(0, 0).map_err(format_hresult)?;

    fx.reset_compute()?;
    fx.compute_list.copy_buffer_region(&uav, 0, &up, 0, bytes);
    fx.compute_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.compute_list.set_compute_root_signature(&rs);
    fx.compute_list.set_pipeline_state(&pso);
    fx.compute_list.set_compute_root_32bit_constants(0, &[9, 77, 0, ELEMS], 0);
    fx.compute_list.set_compute_root_uav(1, uav.get_gpu_virtual_address());
    fx.compute_list.dispatch(ELEMS / 64, 1, 1);
    fx.compute_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    if fx.compute_list.close() < 0 {
        return Err("compute close failed".to_string());
    }
    fx.compute_queue.execute_command_list(&fx.compute_list);
    if fx.compute_queue.signal(&fence, 1) < 0 {
        return Err("compute signal failed".to_string());
    }

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    if fx.direct_list.close() < 0 {
        return Err("direct close failed".to_string());
    }
    if fx.direct_queue.wait(&fence, 1) < 0 {
        return Err("direct wait failed".to_string());
    }
    fx.direct_queue.execute_command_list(&fx.direct_list);
    fx.signal_and_wait_queue(&fx.direct_queue, "compute_to_direct", 0, wd)?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    for (i, &v) in out.iter().enumerate() {
        let exp = (i as u32 + 10) * 9 + 77;
        if v != exp {
            return Err(format!("COMPUTE->DIRECT mismatch at [{i}]: expected={exp} got={v}"));
        }
    }
    Ok("COMPUTE->DIRECT cross-queue sync verified across 512 u32s".to_string())
}

fn test_queue_direct_to_copy_readback(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let tdesc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));
    let (layout, _, _, total) = fx.device.get_copyable_footprints(&tdesc);
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, total.max(256), 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let fence = fx.device.create_fence(0, 0).map_err(format_hresult)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.25, 0.75, 0.5, 1.0], None);
    fx.direct_list.resource_barrier_transition(&rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON);
    if fx.direct_list.close() < 0 {
        return Err("direct close failed".to_string());
    }
    fx.direct_queue.execute_command_list(&fx.direct_list);
    if fx.direct_queue.signal(&fence, 1) < 0 {
        return Err("direct signal failed".to_string());
    }

    // COPY queue waits on DIRECT fence and copies texture from COMMON -> readback buffer.
    fx.reset_copy()?;
    let dst = D3d12TextureCopyLocation {
        resource: rb.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: layout },
    };
    let src = D3d12TextureCopyLocation {
        resource: rt.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    fx.copy_list.copy_texture_region(&dst, 0, 0, 0, &src, None);
    if fx.copy_list.close() < 0 {
        return Err("copy close failed".to_string());
    }
    if fx.copy_queue.wait(&fence, 1) < 0 {
        return Err("copy wait failed".to_string());
    }
    fx.copy_queue.execute_command_list(&fx.copy_list);
    fx.signal_and_wait_queue(&fx.copy_queue, "direct_to_copy", 0, wd)?;

    let bytes = fx.read_readback_buffer(&rb, total as usize)?;
    let px = &bytes[16 * layout.footprint.row_pitch as usize + 16 * 4..][..4];
    if (px[0] as i32 - 64).abs() > 2 || (px[1] as i32 - 191).abs() > 2 || (px[2] as i32 - 128).abs() > 2 {
        return Err(format!("DIRECT->COPY texture readback mismatch: got={px:?}"));
    }
    Ok(format!("DIRECT->COPY cross-queue texture readback verified (RGBA={px:?})"))
}

fn test_queue_copy_to_compute(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const ELEMS: u32 = 256;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_affine_cs(fx)?;
    let init: Vec<u32> = (0..ELEMS).map(|i| i * 3 + 1).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let buf = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let fence = fx.device.create_fence(0, 0).map_err(format_hresult)?;

    fx.reset_copy()?;
    fx.copy_list.copy_buffer_region(&buf, 0, &up, 0, bytes);
    if fx.copy_list.close() < 0 {
        return Err("copy close failed".to_string());
    }
    fx.copy_queue.execute_command_list(&fx.copy_list);
    if fx.copy_queue.signal(&fence, 1) < 0 {
        return Err("copy signal failed".to_string());
    }

    fx.reset_compute()?;
    fx.compute_list.resource_barrier_transition(&buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.compute_list.set_compute_root_signature(&rs);
    fx.compute_list.set_pipeline_state(&pso);
    fx.compute_list.set_compute_root_32bit_constants(0, &[4, 99, 0, ELEMS], 0);
    fx.compute_list.set_compute_root_uav(1, buf.get_gpu_virtual_address());
    fx.compute_list.dispatch(ELEMS / 64, 1, 1);
    fx.compute_list.resource_barrier_transition(&buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.compute_list.copy_buffer_region(&rb, 0, &buf, 0, bytes);
    if fx.compute_list.close() < 0 {
        return Err("compute close failed".to_string());
    }
    if fx.compute_queue.wait(&fence, 1) < 0 {
        return Err("compute wait failed".to_string());
    }
    fx.compute_queue.execute_command_list(&fx.compute_list);
    fx.signal_and_wait_queue(&fx.compute_queue, "copy_to_compute", 0, wd)?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    for (i, &v) in out.iter().enumerate() {
        let exp = init[i] * 4 + 99;
        if v != exp {
            return Err(format!("COPY->COMPUTE mismatch at [{i}]: expected={exp} got={v}"));
        }
    }
    Ok("COPY->COMPUTE cross-queue upload+dispatch verified".to_string())
}

fn test_queue_compute_to_copy(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const ELEMS: u32 = 256;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_affine_cs(fx)?;
    let init: Vec<u32> = (0..ELEMS).map(|i| i + 50).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let buf = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let fence = fx.device.create_fence(0, 0).map_err(format_hresult)?;

    fx.reset_compute()?;
    fx.compute_list.copy_buffer_region(&buf, 0, &up, 0, bytes);
    fx.compute_list.resource_barrier_transition(&buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.compute_list.set_compute_root_signature(&rs);
    fx.compute_list.set_pipeline_state(&pso);
    fx.compute_list.set_compute_root_32bit_constants(0, &[6, 7, 0, ELEMS], 0);
    fx.compute_list.set_compute_root_uav(1, buf.get_gpu_virtual_address());
    fx.compute_list.dispatch(ELEMS / 64, 1, 1);
    fx.compute_list.resource_barrier_transition(&buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    if fx.compute_list.close() < 0 {
        return Err("compute close failed".to_string());
    }
    fx.compute_queue.execute_command_list(&fx.compute_list);
    if fx.compute_queue.signal(&fence, 1) < 0 {
        return Err("compute signal failed".to_string());
    }

    fx.reset_copy()?;
    fx.copy_list.copy_buffer_region(&rb, 0, &buf, 0, bytes);
    if fx.copy_list.close() < 0 {
        return Err("copy close failed".to_string());
    }
    if fx.copy_queue.wait(&fence, 1) < 0 {
        return Err("copy wait failed".to_string());
    }
    fx.copy_queue.execute_command_list(&fx.copy_list);
    fx.signal_and_wait_queue(&fx.copy_queue, "compute_to_copy", 0, wd)?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    for (i, &v) in out.iter().enumerate() {
        let exp = init[i] * 6 + 7;
        if v != exp {
            return Err(format!("COMPUTE->COPY mismatch at [{i}]: expected={exp} got={v}"));
        }
    }
    Ok("COMPUTE->COPY cross-queue readback verified".to_string())
}

fn test_queue_3queue_pingpong_8x(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 3-queue ping-pong: COPY (upload) -> COMPUTE (affine 1) -> DIRECT (affine 2) -> COPY (readback) x 8 iterations!
    const ELEMS: u32 = 256;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_affine_cs(fx)?;
    let up = fx.create_buffer(D3D12_HEAP_TYPE_UPLOAD, bytes, 0, D3D12_RESOURCE_STATE_GENERIC_READ)?;
    let gpu = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let f_copy = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let f_comp = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let f_dir = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let ev = Win32Event::new()?;
    let timeout = fence_timeout_ms(wd);
    let mut copy_val = 0u64;
    let mut comp_val = 0u64;
    let mut dir_val = 0u64;

    let mut last_crc = 0u32;
    for iter in 1u64..=8 {
        wd.beat("3queue_pingpong", iter);
        let mut src_u32 = vec![0u32; ELEMS as usize];
        fill_deterministic_pattern(bytemuck::cast_slice_mut(&mut src_u32), 0x3030_0000 + iter as u32);
        fx.write_upload_buffer(&up, bytemuck::cast_slice(&src_u32))?;

        let m1 = 3u32;
        let a1 = (iter as u32) * 17;
        let m2 = 5u32;
        let a2 = (iter as u32) * 31 + 1;
        let expected: Vec<u32> = src_u32
            .iter()
            .map(|&x| x.wrapping_mul(m1).wrapping_add(a1).wrapping_mul(m2).wrapping_add(a2))
            .collect();
        let exp_crc = crc32(bytemuck::cast_slice(&expected));

        // 1. COPY queue upload (COMMON)
        fx.reset_copy()?;
        fx.copy_list.copy_buffer_region(&gpu, 0, &up, 0, bytes);
        if fx.copy_list.close() < 0 {
            return Err("copy upload close failed".to_string());
        }
        fx.copy_queue.execute_command_list(&fx.copy_list);
        copy_val += 1;
        if fx.copy_queue.signal(&f_copy, copy_val) < 0 {
            return Err("copy signal failed".to_string());
        }

        // 2. COMPUTE waits on f_copy, transforms gpu, returns to COMMON
        fx.reset_compute()?;
        fx.compute_list.resource_barrier_transition(&gpu, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        fx.compute_list.set_compute_root_signature(&rs);
        fx.compute_list.set_pipeline_state(&pso);
        fx.compute_list.set_compute_root_32bit_constants(0, &[m1, a1, 0, ELEMS], 0);
        fx.compute_list.set_compute_root_uav(1, gpu.get_gpu_virtual_address());
        fx.compute_list.dispatch(ELEMS / 64, 1, 1);
        fx.compute_list.resource_barrier_transition(&gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        if fx.compute_list.close() < 0 {
            return Err("compute close failed".to_string());
        }
        if fx.compute_queue.wait(&f_copy, copy_val) < 0 {
            return Err("compute wait failed".to_string());
        }
        fx.compute_queue.execute_command_list(&fx.compute_list);
        comp_val += 1;
        if fx.compute_queue.signal(&f_comp, comp_val) < 0 {
            return Err("compute signal failed".to_string());
        }

        // 3. DIRECT waits on f_comp, applies affine 2, returns to COMMON
        fx.reset_direct()?;
        fx.direct_list.resource_barrier_transition(&gpu, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        fx.direct_list.set_compute_root_signature(&rs);
        fx.direct_list.set_pipeline_state(&pso);
        fx.direct_list.set_compute_root_32bit_constants(0, &[m2, a2, 0, ELEMS], 0);
        fx.direct_list.set_compute_root_uav(1, gpu.get_gpu_virtual_address());
        fx.direct_list.dispatch(ELEMS / 64, 1, 1);
        fx.direct_list.resource_barrier_transition(&gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        if fx.direct_list.close() < 0 {
            return Err("direct close failed".to_string());
        }
        if fx.direct_queue.wait(&f_comp, comp_val) < 0 {
            return Err("direct wait failed".to_string());
        }
        fx.direct_queue.execute_command_list(&fx.direct_list);
        dir_val += 1;
        if fx.direct_queue.signal(&f_dir, dir_val) < 0 {
            return Err("direct signal failed".to_string());
        }

        // 4. COPY waits on f_dir (using separate allocator so upload allocator isn't reset before completion!)
        let (_rb_alloc, rb_list) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_COPY)?;
        rb_list.copy_buffer_region(&rb, 0, &gpu, 0, bytes);
        if rb_list.close() < 0 {
            return Err("copy rb close failed".to_string());
        }
        if fx.copy_queue.wait(&f_dir, dir_val) < 0 {
            return Err("copy wait f_dir failed".to_string());
        }
        fx.copy_queue.execute_command_list(&rb_list);
        copy_val += 1;
        if fx.copy_queue.signal(&f_copy, copy_val) < 0 {
            return Err("copy rb signal failed".to_string());
        }
        fx.wait_fence_on(&f_copy, &ev, copy_val, timeout, "3queue_iter_wait", iter, wd)?;

        let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
        let got_crc = crc32(&out_bytes);
        if got_crc != exp_crc {
            return Err(format!(
                "3-queue ping-pong iter {iter}/8 CRC mismatch: expected=0x{exp_crc:08X} got=0x{got_crc:08X}"
            ));
        }
        last_crc = got_crc;
    }

    Ok(format!("3-queue ping-pong (COPY->COMPUTE->DIRECT->COPY) 8/8 iterations exact CRC (last=0x{last_crc:08X})"))
}

fn test_queue_parallel_direct_compute(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const ELEMS: u32 = 256;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_affine_cs(fx)?;
    let init_d: Vec<u32> = (0..ELEMS).map(|i| i + 1).collect();
    let init_c: Vec<u32> = (0..ELEMS).map(|i| i + 1000).collect();

    let up_d = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init_d))?;
    let up_c = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init_c))?;
    let buf_d = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
    let buf_c = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes * 2, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let f_d = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let f_c = fx.device.create_fence(0, 0).map_err(format_hresult)?;

    // Record DIRECT and COMPUTE independently
    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&buf_d, 0, &up_d, 0, bytes);
    fx.direct_list.resource_barrier_transition(&buf_d, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_32bit_constants(0, &[3, 5, 0, ELEMS], 0);
    fx.direct_list.set_compute_root_uav(1, buf_d.get_gpu_virtual_address());
    fx.direct_list.dispatch(ELEMS / 64, 1, 1);
    fx.direct_list.resource_barrier_transition(&buf_d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    fx.direct_list.close();

    fx.reset_compute()?;
    fx.compute_list.copy_buffer_region(&buf_c, 0, &up_c, 0, bytes);
    fx.compute_list.resource_barrier_transition(&buf_c, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.compute_list.set_compute_root_signature(&rs);
    fx.compute_list.set_pipeline_state(&pso);
    fx.compute_list.set_compute_root_32bit_constants(0, &[7, 11, 0, ELEMS], 0);
    fx.compute_list.set_compute_root_uav(1, buf_c.get_gpu_virtual_address());
    fx.compute_list.dispatch(ELEMS / 64, 1, 1);
    fx.compute_list.resource_barrier_transition(&buf_c, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    fx.compute_list.close();

    // Submit in parallel!
    fx.direct_queue.execute_command_list(&fx.direct_list);
    fx.compute_queue.execute_command_list(&fx.compute_list);
    let _ = fx.direct_queue.signal(&f_d, 1);
    let _ = fx.compute_queue.signal(&f_c, 1);

    // Join both on COPY queue
    fx.reset_copy()?;
    fx.copy_list.copy_buffer_region(&rb, 0, &buf_d, 0, bytes);
    fx.copy_list.copy_buffer_region(&rb, bytes, &buf_c, 0, bytes);
    fx.copy_list.close();
    let _ = fx.copy_queue.wait(&f_d, 1);
    let _ = fx.copy_queue.wait(&f_c, 1);
    fx.copy_queue.execute_command_list(&fx.copy_list);
    fx.signal_and_wait_queue(&fx.copy_queue, "parallel_direct_compute_join", 0, wd)?;

    let out_bytes = fx.read_readback_buffer(&rb, (bytes * 2) as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    for i in 0..(ELEMS as usize) {
        if out[i] != init_d[i] * 3 + 5 {
            return Err(format!("parallel DIRECT half mismatch at [{i}]"));
        }
        if out[ELEMS as usize + i] != init_c[i] * 7 + 11 {
            return Err(format!("parallel COMPUTE half mismatch at [{i}]"));
        }
    }
    Ok("parallel DIRECT + COMPUTE execution joined cleanly on COPY queue".to_string())
}

// ============================================================================
// 5. Multi-Threaded Command List Recording (6 tests)
// ============================================================================

fn test_mt_4threads_copy_slices(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const THREADS: usize = 4;
    const SLICE: usize = 4096;
    const TOTAL: usize = THREADS * SLICE;
    let mut pat = vec![0u8; TOTAL];
    fill_deterministic_pattern(&mut pat, 0x4747_1234);
    let expected_crc = crc32(&pat);

    let up = Arc::new(SendComPtr(fx.create_upload_buffer_with_bytes(&pat)?));
    let dst = Arc::new(SendComPtr(fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        TOTAL as u64,
        0,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?));
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, TOTAL as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let dev = Arc::new(SendComPtr(fx.device.clone_ref()));

    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let dev = Arc::clone(&dev);
        let up = Arc::clone(&up);
        let dst = Arc::clone(&dst);
        handles.push(thread::spawn(move || -> Result<(SendComPtr<TagD3d12CommandAllocator>, SendComPtr<TagD3d12GraphicsCommandList>), String> {
            let (alloc, list) = new_cmd_pair(&dev.0, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let off = (tid * SLICE) as u64;
            list.copy_buffer_region(&dst.0, off, &up.0, off, SLICE as u64);
            if list.close() < 0 {
                return Err(format!("thread {tid} Close failed"));
            }
            Ok((SendComPtr(alloc), SendComPtr(list)))
        }));
    }

    let mut recorded = Vec::with_capacity(THREADS);
    for h in handles {
        recorded.push(h.join().map_err(|_| "worker thread panicked".to_string())??);
    }

    let (_a_rb, l_rb) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l_rb.resource_barrier_transition(&dst.0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l_rb.copy_buffer_region(&rb, 0, &dst.0, 0, TOTAL as u64);
    l_rb.close();

    let mut raw: Vec<_> = recorded.iter().map(|(_, l)| l.0.as_ptr()).collect();
    raw.push(l_rb.as_ptr());
    fx.direct_queue.execute_command_lists_raw(&raw);
    fx.signal_and_wait_queue(&fx.direct_queue, "mt_4threads_copy", 0, wd)?;

    let out = fx.read_readback_buffer(&rb, TOTAL)?;
    let got = crc32(&out);
    if got != expected_crc {
        return Err(format!("4-thread copy slices CRC mismatch: expected=0x{expected_crc:08X} got=0x{got:08X}"));
    }
    Ok(format!("4-thread parallel copy command list recording verified (crc=0x{got:08X})"))
}

fn test_mt_4threads_compute_slices(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const THREADS: usize = 4;
    const PER_THREAD: u32 = 128;
    const TOTAL_ELEMS: u32 = (THREADS as u32) * PER_THREAD;
    let bytes = (TOTAL_ELEMS * 4) as u64;

    let (rs, pso) = build_affine_cs(fx)?;
    let init: Vec<u32> = (0..TOTAL_ELEMS).map(|i| i + 1).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let uav = Arc::new(SendComPtr(fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        bytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?));
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    // Upload initial values and transition to UAV.
    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&uav.0, 0, &up, 0, bytes);
    fx.direct_list.resource_barrier_transition(&uav.0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.close_and_exec_direct(wd, "mt_cs_init")?;

    let dev = Arc::new(SendComPtr(fx.device.clone_ref()));
    let rs = Arc::new(SendComPtr(rs));
    let pso = Arc::new(SendComPtr(pso));

    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let dev = Arc::clone(&dev);
        let rs = Arc::clone(&rs);
        let pso = Arc::clone(&pso);
        let uav = Arc::clone(&uav);
        handles.push(thread::spawn(move || -> Result<(SendComPtr<TagD3d12CommandAllocator>, SendComPtr<TagD3d12GraphicsCommandList>), String> {
            let (alloc, list) = new_cmd_pair(&dev.0, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let mul = (tid as u32) + 2;
            let add = (tid as u32) * 100 + 7;
            let offset = (tid as u32) * PER_THREAD;
            list.set_compute_root_signature(&rs.0);
            list.set_pipeline_state(&pso.0);
            list.set_compute_root_32bit_constants(0, &[mul, add, offset, PER_THREAD], 0);
            list.set_compute_root_uav(1, uav.0.get_gpu_virtual_address());
            list.dispatch(PER_THREAD / 64, 1, 1);
            if list.close() < 0 {
                return Err(format!("thread {tid} close failed"));
            }
            Ok((SendComPtr(alloc), SendComPtr(list)))
        }));
    }

    let mut recorded = Vec::with_capacity(THREADS);
    for h in handles {
        recorded.push(h.join().map_err(|_| "worker thread panicked".to_string())??);
    }

    let (_a_rb, l_rb) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l_rb.resource_barrier_transition(&uav.0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l_rb.copy_buffer_region(&rb, 0, &uav.0, 0, bytes);
    l_rb.close();

    let mut raw: Vec<_> = recorded.iter().map(|(_, l)| l.0.as_ptr()).collect();
    raw.push(l_rb.as_ptr());
    fx.direct_queue.execute_command_lists_raw(&raw);
    fx.signal_and_wait_queue(&fx.direct_queue, "mt_4threads_cs", 0, wd)?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    for tid in 0..THREADS {
        let mul = (tid as u32) + 2;
        let add = (tid as u32) * 100 + 7;
        for j in 0..(PER_THREAD as usize) {
            let idx = tid * (PER_THREAD as usize) + j;
            let exp = init[idx].wrapping_mul(mul).wrapping_add(add);
            if out[idx] != exp {
                return Err(format!("4-thread CS slice {tid} elem {j} mismatch: expected={exp} got={}", out[idx]));
            }
        }
    }
    Ok("4-thread parallel compute command list recording verified across 512 u32s".to_string())
}

fn test_mt_4threads_graphics_rts(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const THREADS: usize = 4;
    let params = [root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL)];
    let rs = Arc::new(SendComPtr(fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?));
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs.0, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let pso = Arc::new(SendComPtr(fx.create_graphics_pso(&pdesc)?));

    let tdesc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let colors: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];
    let expected_rgba: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];

    let mut rts = Vec::with_capacity(THREADS);
    let mut rtv_handles = Vec::with_capacity(THREADS);
    for i in 0..THREADS {
        let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
        let h = fx.rtv_cpu(i);
        fx.device.create_render_target_view(&rt, None, h);
        rts.push(rt);
        rtv_handles.push(h);
    }

    let dev = Arc::new(SendComPtr(fx.device.clone_ref()));
    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let dev = Arc::clone(&dev);
        let rs = Arc::clone(&rs);
        let pso = Arc::clone(&pso);
        let rtv = rtv_handles[tid];
        let col = colors[tid];
        handles.push(thread::spawn(move || -> Result<(SendComPtr<TagD3d12CommandAllocator>, SendComPtr<TagD3d12GraphicsCommandList>), String> {
            let (alloc, list) = new_cmd_pair(&dev.0, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            list.set_graphics_root_signature(&rs.0);
            list.set_pipeline_state(&pso.0);
            let cbits = [col[0].to_bits(), col[1].to_bits(), col[2].to_bits(), col[3].to_bits()];
            list.set_graphics_root_32bit_constants(0, &cbits, 0);
            list.rs_set_viewports(&[viewport(32, 32)]);
            list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
            list.om_set_render_targets(&[rtv], None);
            list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.draw_instanced(3, 1, 0, 0);
            if list.close() < 0 {
                return Err(format!("thread {tid} close failed"));
            }
            Ok((SendComPtr(alloc), SendComPtr(list)))
        }));
    }

    let mut recorded = Vec::with_capacity(THREADS);
    for h in handles {
        recorded.push(h.join().map_err(|_| "worker panicked".to_string())??);
    }
    let raw: Vec<_> = recorded.iter().map(|(_, l)| l.0.as_ptr()).collect();
    fx.direct_queue.execute_command_lists_raw(&raw);
    fx.signal_and_wait_queue(&fx.direct_queue, "mt_4threads_gfx", 0, wd)?;

    for i in 0..THREADS {
        let (pix, lay) = fx.readback_texture_subresource(&rts[i], &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
        let px = &pix[16 * lay.footprint.row_pitch as usize + 16 * 4..][..4];
        if px != expected_rgba[i] {
            return Err(format!("4-thread gfx RT[{i}] mismatch: expected={:?} got={px:?}", expected_rgba[i]));
        }
    }
    Ok("4-thread parallel graphics draw recording across 4 RTs exact match".to_string())
}

fn test_mt_4threads_shared_rt_quadrants(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let tdesc = tex2d_desc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let rtv = fx.rtv_cpu(0);
    fx.device.create_render_target_view(&rt, None, rtv);

    let quads = [
        (D3d12Rect { left: 0, top: 0, right: 32, bottom: 32 }, [1.0f32, 0.0, 0.0, 1.0], [255u8, 0, 0, 255], (16, 16)),
        (D3d12Rect { left: 32, top: 0, right: 64, bottom: 32 }, [0.0f32, 1.0, 0.0, 1.0], [0u8, 255, 0, 255], (48, 16)),
        (D3d12Rect { left: 0, top: 32, right: 32, bottom: 64 }, [0.0f32, 0.0, 1.0, 1.0], [0u8, 0, 255, 255], (16, 48)),
        (D3d12Rect { left: 32, top: 32, right: 64, bottom: 64 }, [1.0f32, 0.0, 1.0, 1.0], [255u8, 0, 255, 255], (48, 48)),
    ];

    let dev = Arc::new(SendComPtr(fx.device.clone_ref()));
    let mut handles = Vec::with_capacity(4);
    for (tid, &(rect, col, _, _)) in quads.iter().enumerate() {
        let dev = Arc::clone(&dev);
        handles.push(thread::spawn(move || -> Result<(SendComPtr<TagD3d12CommandAllocator>, SendComPtr<TagD3d12GraphicsCommandList>), String> {
            let (alloc, list) = new_cmd_pair(&dev.0, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            list.clear_render_target_view(rtv, &col, Some(&rect));
            if list.close() < 0 {
                return Err(format!("quad {tid} close failed"));
            }
            Ok((SendComPtr(alloc), SendComPtr(list)))
        }));
    }

    let mut recorded = Vec::with_capacity(4);
    for h in handles {
        recorded.push(h.join().map_err(|_| "worker panicked".to_string())??);
    }
    let raw: Vec<_> = recorded.iter().map(|(_, l)| l.0.as_ptr()).collect();
    fx.direct_queue.execute_command_lists_raw(&raw);
    fx.signal_and_wait_queue(&fx.direct_queue, "mt_shared_rt_quads", 0, wd)?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    for (q, (_, _, exp, (x, y))) in quads.iter().enumerate() {
        let px = &pix[y * pitch + x * 4..][..4];
        if px != exp {
            return Err(format!("4-thread shared RT quadrant {q} at ({x},{y}) mismatch: expected={exp:?} got={px:?}"));
        }
    }
    Ok("4-thread parallel recording into 4 quadrants of shared RT verified".to_string())
}

fn test_mt_4threads_dependent_chain(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 4 threads record stages 0..3 of a non-commutative UAV chain in parallel, then main thread submits [l0, l1, l2, l3] in order!
    const ELEMS: u32 = 128;
    let bytes = (ELEMS * 4) as u64;
    let (rs, pso) = build_affine_cs(fx)?;
    let init: Vec<u32> = (0..ELEMS).map(|i| i + 2).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let uav = Arc::new(SendComPtr(fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        bytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?));
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&uav.0, 0, &up, 0, bytes);
    fx.direct_list.resource_barrier_transition(&uav.0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.close_and_exec_direct(wd, "mt_dep_init")?;

    let dev = Arc::new(SendComPtr(fx.device.clone_ref()));
    let rs = Arc::new(SendComPtr(rs));
    let pso = Arc::new(SendComPtr(pso));
    let stages: [(u32, u32); 4] = [(3, 5), (2, 11), (5, 7), (7, 13)];

    let mut handles = Vec::with_capacity(4);
    for (tid, &(mul, add)) in stages.iter().enumerate() {
        let dev = Arc::clone(&dev);
        let rs = Arc::clone(&rs);
        let pso = Arc::clone(&pso);
        let uav = Arc::clone(&uav);
        handles.push(thread::spawn(move || -> Result<(SendComPtr<TagD3d12CommandAllocator>, SendComPtr<TagD3d12GraphicsCommandList>), String> {
            let (alloc, list) = new_cmd_pair(&dev.0, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            list.set_compute_root_signature(&rs.0);
            list.set_pipeline_state(&pso.0);
            list.set_compute_root_32bit_constants(0, &[mul, add, 0, ELEMS], 0);
            list.set_compute_root_uav(1, uav.0.get_gpu_virtual_address());
            list.dispatch(ELEMS / 64, 1, 1);
            list.resource_barrier_uav(Some(&uav.0));
            if list.close() < 0 {
                return Err(format!("stage {tid} close failed"));
            }
            Ok((SendComPtr(alloc), SendComPtr(list)))
        }));
    }

    let mut recorded = Vec::with_capacity(4);
    for h in handles {
        recorded.push(h.join().map_err(|_| "worker panicked".to_string())??);
    }

    let (_a_rb, l_rb) = new_cmd_pair(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    l_rb.resource_barrier_transition(&uav.0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l_rb.copy_buffer_region(&rb, 0, &uav.0, 0, bytes);
    l_rb.close();

    let mut raw: Vec<_> = recorded.iter().map(|(_, l)| l.0.as_ptr()).collect();
    raw.push(l_rb.as_ptr());
    fx.direct_queue.execute_command_lists_raw(&raw);
    fx.signal_and_wait_queue(&fx.direct_queue, "mt_dep_chain", 0, wd)?;

    let out_bytes = fx.read_readback_buffer(&rb, bytes as usize)?;
    let out: &[u32] = bytemuck::cast_slice(&out_bytes);
    let mut expected = init;
    for &(mul, add) in &stages {
        for v in &mut expected {
            *v = v.wrapping_mul(mul).wrapping_add(add);
        }
    }
    if out != expected.as_slice() {
        return Err(format!("4-thread dependent chain mismatch: expected[0]={} got[0]={}", expected[0], out[0]));
    }
    Ok(format!("4-thread parallel recording of sequential UAV chain verified (out[0]={})", out[0]))
}

fn test_mt_4threads_copy_queue(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const THREADS: usize = 4;
    const SLICE: usize = 2048;
    const TOTAL: usize = THREADS * SLICE;
    let mut pat = vec![0u8; TOTAL];
    fill_deterministic_pattern(&mut pat, 0xC091_4444);
    let expected_crc = crc32(&pat);

    let up = Arc::new(SendComPtr(fx.create_upload_buffer_with_bytes(&pat)?));
    let rb = Arc::new(SendComPtr(fx.create_buffer(
        D3D12_HEAP_TYPE_READBACK,
        TOTAL as u64,
        0,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?));
    let dev = Arc::new(SendComPtr(fx.device.clone_ref()));

    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let dev = Arc::clone(&dev);
        let up = Arc::clone(&up);
        let rb = Arc::clone(&rb);
        handles.push(thread::spawn(move || -> Result<(SendComPtr<TagD3d12CommandAllocator>, SendComPtr<TagD3d12GraphicsCommandList>), String> {
            let (alloc, list) = new_cmd_pair(&dev.0, D3D12_COMMAND_LIST_TYPE_COPY)?;
            let off = (tid * SLICE) as u64;
            list.copy_buffer_region(&rb.0, off, &up.0, off, SLICE as u64);
            if list.close() < 0 {
                return Err(format!("copy thread {tid} close failed"));
            }
            Ok((SendComPtr(alloc), SendComPtr(list)))
        }));
    }

    let mut recorded = Vec::with_capacity(THREADS);
    for h in handles {
        recorded.push(h.join().map_err(|_| "worker panicked".to_string())??);
    }
    let raw: Vec<_> = recorded.iter().map(|(_, l)| l.0.as_ptr()).collect();
    fx.copy_queue.execute_command_lists_raw(&raw);
    fx.signal_and_wait_queue(&fx.copy_queue, "mt_4threads_copy_queue", 0, wd)?;

    let out = fx.read_readback_buffer(&rb.0, TOTAL)?;
    let got = crc32(&out);
    if got != expected_crc {
        return Err(format!("4-thread COPY queue CRC mismatch: expected=0x{expected_crc:08X} got=0x{got:08X}"));
    }
    Ok(format!("4-thread parallel COPY command list recording verified (crc=0x{got:08X})"))
}
