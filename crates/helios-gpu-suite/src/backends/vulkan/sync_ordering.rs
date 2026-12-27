//! Vulkan Synchronization & Execution Ordering deep tests (40 tests: `vk_sync_*`, `vk_order_*`).

use crate::backends::vulkan::fixture::{
    build_compute_pipeline, build_graphics_pipeline, cmd_img_barrier, cmd_mem_barrier,
    cmd_set_full_vp_scissor, fill_prng_u32, GfxPipeCfg, ImageSpec, VkFixture, FENCE_TIMEOUT_NS,
};
use crate::backends::vulkan::spirv;
use crate::backends::CaseOutcome;
use crate::crc::crc32_u32;
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use ash::vk;
use parking_lot::Mutex;
use std::slice;
use std::time::{Duration, Instant};

pub type FixtureCaseFn = fn(&VkFixture, &WatchdogHandle) -> CaseOutcome;

pub const CASES: &[(&str, FixtureCaseFn)] = &[
    // Fences (6)
    ("vk_sync_fence_single_submit_wait", test_fence_single_submit_wait),
    ("vk_sync_fence_wait_all_4", test_fence_wait_all_4),
    ("vk_sync_fence_wait_any_4", test_fence_wait_any_4),
    ("vk_sync_fence_reset_reuse_50x", test_fence_reset_reuse_50x),
    ("vk_sync_fence_timeout_zero_unsignaled", test_fence_timeout_zero_unsignaled),
    ("vk_sync_fence_get_status_polling", test_fence_get_status_polling),
    // Binary semaphores (4)
    ("vk_sync_binsem_2stage_chain", test_binsem_2stage_chain),
    ("vk_sync_binsem_8stage_chain", test_binsem_8stage_chain),
    ("vk_sync_binsem_fanin_4to1", test_binsem_fanin_4to1),
    ("vk_sync_binsem_reuse_30x", test_binsem_reuse_30x),
    // Timeline semaphores (8)
    ("vk_sync_timeline_monotonic_1_to_10", test_timeline_monotonic_1_to_10),
    ("vk_sync_timeline_out_of_order_submit", test_timeline_out_of_order_submit),
    ("vk_sync_timeline_host_signal_unblocks_gpu", test_timeline_host_signal_unblocks_gpu),
    ("vk_sync_timeline_host_wait_all", test_timeline_host_wait_all),
    ("vk_sync_timeline_host_wait_any", test_timeline_host_wait_any),
    ("vk_sync_timeline_counter_progression", test_timeline_counter_progression),
    ("vk_sync_timeline_16step_chain", test_timeline_16step_chain),
    ("vk_sync_timeline_wait_timeout_zero", test_timeline_wait_timeout_zero),
    // VkEvent (3)
    ("vk_sync_event_gpu_set_wait", test_event_gpu_set_wait),
    ("vk_sync_event_reset_reuse", test_event_reset_reuse),
    ("vk_sync_event_host_set_unblocks_gpu", test_event_host_set_unblocks_gpu),
    // Ordering & Hazards (15)
    ("vk_order_raw_transfer_to_compute", test_order_raw_transfer_to_compute),
    ("vk_order_war_compute_to_transfer", test_order_war_compute_to_transfer),
    ("vk_order_waw_16_sequential_writes", test_order_waw_16_sequential_writes),
    ("vk_order_compute_to_graphics_vbo", test_order_compute_to_graphics_vbo),
    ("vk_order_graphics_rt_to_compute_read", test_order_graphics_rt_to_compute_read),
    ("vk_order_compute_gfx_compute_pingpong_8x", test_order_compute_gfx_compute_pingpong_8x),
    ("vk_order_multi_submit_fifo_20x", test_order_multi_submit_fifo_20x),
    ("vk_order_single_submit_16_cmdbufs", test_order_single_submit_16_cmdbufs),
    ("vk_order_secondary_cmdbufs_8x", test_order_secondary_cmdbufs_8x),
    ("vk_order_image_layout_transition_chain", test_order_image_layout_transition_chain),
    ("vk_order_coherent_shm_host_gpu_32x", test_order_coherent_shm_host_gpu_32x),
    ("vk_order_coherent_shm_read_write_pingpong_16x", test_order_coherent_shm_pingpong_16x),
    ("vk_order_transfer_to_compute_to_transfer", test_order_transfer_compute_transfer_chain),
    ("vk_order_depth_write_to_shader_read", test_order_depth_write_to_shader_read),
    ("vk_order_ubo_update_between_draws", test_order_ubo_update_between_draws),
    // Concurrency & Idle sync (4)
    ("vk_sync_parallel_4thread_cmd_record", test_sync_parallel_4thread_cmd_record),
    ("vk_sync_parallel_4thread_serialized_submit", test_sync_parallel_4thread_serialized_submit),
    ("vk_sync_queue_wait_idle_20x", test_sync_queue_wait_idle_20x),
    ("vk_sync_device_wait_idle_10x", test_sync_device_wait_idle_10x),
];

fn finish(fix: &VkFixture, res: Result<TestMetrics, String>) -> CaseOutcome {
    match res {
        Ok(m) => CaseOutcome::Pass(m),
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: fix.metrics(""),
        },
    }
}

fn require_timeline(fix: &VkFixture) -> Result<(), CaseOutcome> {
    if !fix.ctx.info.timeline_semaphore {
        return Err(CaseOutcome::Skip(
            "timelineSemaphore feature unavailable".to_string(),
        ));
    }
    Ok(())
}

/// Record an `inplace_pipe` dispatch (`buf[offset..offset+count] = buf * mul + add`).
#[allow(clippy::too_many_arguments)]
fn cmd_inplace_affine(
    fix: &VkFixture,
    cb: vk::CommandBuffer,
    set: vk::DescriptorSet,
    count: u32,
    mul: u32,
    add_val: u32,
    offset: u32,
    trace_idx: u32,
    trace_val: u32,
) {
    let dev = &fix.ctx.device;
    let pc: [u32; 6] = [count, mul, add_val, offset, trace_idx, trace_val];
    // SAFETY: Inside active command buffer recording.
    unsafe {
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.inplace_pipe.pipeline);
        dev.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::COMPUTE,
            fix.inplace_pipe.pipe_layout,
            0,
            &[set],
            &[],
        );
        dev.cmd_push_constants(
            cb,
            fix.inplace_pipe.pipe_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::cast_slice(&pc),
        );
        dev.cmd_dispatch(cb, count.div_ceil(256), 1, 1);
    }
}

// ---------------------------------------------------------------------------
// 1..6: Fences
// ---------------------------------------------------------------------------

fn test_fence_single_submit_wait(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("fence_single", 0);
    finish(fix, (|| {
        let buf = fix.ctx.create_buffer(
            4096,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                // SAFETY: Valid buffer and command buffer.
                unsafe { dev.cmd_fill_buffer(cb, buf.buffer, 0, 4096, 0xCAFE_BABE) };
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&buf, 1024)?;
            if got.iter().any(|&v| v != 0xCAFE_BABE) {
                return Err("fence single submit fill mismatch".into());
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "1024 u32 == 0xCAFEBABE"))
        })();
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_fence_wait_all_4(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("fence_wait_all_4", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let buf = fix.ctx.create_buffer(
            4 * 1024,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let cbs = fix.ctx.alloc_cmd_buffers(4)?;
        let mut fences = Vec::with_capacity(4);
        for _ in 0..4 {
            fences.push(fix.ctx.create_fence(false)?);
        }
        let patterns = [0x1111_0001u32, 0x2222_0002, 0x3333_0003, 0x4444_0004];
        let res = (|| {
            for i in 0..4 {
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                // SAFETY: Valid cb, buffer, and fence.
                unsafe {
                    dev.begin_command_buffer(cbs[i], &begin)
                        .map_err(|e| format!("begin cb {i}: {e}"))?;
                    dev.cmd_fill_buffer(cbs[i], buf.buffer, (i * 1024) as u64, 1024, patterns[i]);
                    cmd_mem_barrier(
                        dev,
                        cbs[i],
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::HOST_READ,
                    );
                    dev.end_command_buffer(cbs[i])
                        .map_err(|e| format!("end cb {i}: {e}"))?;
                    let cb_arr = [cbs[i]];
                    let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                    dev.queue_submit(fix.ctx.queue, &sub, fences[i])
                        .map_err(|e| format!("submit {i}: {e}"))?;
                }
            }
            // SAFETY: Valid fences array.
            unsafe { dev.wait_for_fences(&fences, true, FENCE_TIMEOUT_NS) }
                .map_err(|e| format!("wait_for_fences(all=true): {e}"))?;
            let got = fix.ctx.read_buffer_u32(&buf, 1024)?;
            for (i, &pat) in patterns.iter().enumerate() {
                let sl = &got[i * 256..(i + 1) * 256];
                if sl.iter().any(|&v| v != pat) {
                    return Err(format!("slice {i} mismatch: expected 0x{pat:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "4 fences wait_all verified"))
        })();
        unsafe {
            let _ = dev.device_wait_idle();
            for f in fences {
                dev.destroy_fence(f, None);
            }
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_fence_wait_any_4(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("fence_wait_any_4", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let buf = fix.ctx.create_buffer(
            4 * 1024,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let cbs = fix.ctx.alloc_cmd_buffers(4)?;
        let mut fences = Vec::with_capacity(4);
        for _ in 0..4 {
            fences.push(fix.ctx.create_fence(false)?);
        }
        let patterns = [0xAA01_0001u32, 0xAA02_0002, 0xAA03_0003, 0xAA04_0004];
        let res = (|| {
            for i in 0..4 {
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                unsafe {
                    dev.begin_command_buffer(cbs[i], &begin)
                        .map_err(|e| format!("begin cb {i}: {e}"))?;
                    dev.cmd_fill_buffer(cbs[i], buf.buffer, (i * 1024) as u64, 1024, patterns[i]);
                    cmd_mem_barrier(
                        dev,
                        cbs[i],
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::HOST_READ,
                    );
                    dev.end_command_buffer(cbs[i])
                        .map_err(|e| format!("end cb {i}: {e}"))?;
                    let cb_arr = [cbs[i]];
                    let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                    dev.queue_submit(fix.ctx.queue, &sub, fences[i])
                        .map_err(|e| format!("submit {i}: {e}"))?;
                }
            }
            let mut pending = fences.clone();
            let mut rounds = 0u32;
            while !pending.is_empty() {
                rounds += 1;
                wd.beat("wait_any_loop", u64::from(rounds));
                unsafe { dev.wait_for_fences(&pending, false, FENCE_TIMEOUT_NS) }
                    .map_err(|e| format!("wait_for_fences(all=false): {e}"))?;
                let mut still = Vec::new();
                for f in pending {
                    let done = unsafe { dev.get_fence_status(f) }
                        .map_err(|e| format!("get_fence_status: {e}"))?;
                    if !done {
                        still.push(f);
                    }
                }
                pending = still;
            }
            let got = fix.ctx.read_buffer_u32(&buf, 1024)?;
            for (i, &pat) in patterns.iter().enumerate() {
                if got[i * 256..(i + 1) * 256].iter().any(|&v| v != pat) {
                    return Err(format!("wait_any slice {i} mismatch"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), format!("4 fences wait_any done in {rounds} rounds")))
        })();
        unsafe {
            let _ = dev.device_wait_idle();
            for f in fences {
                dev.destroy_fence(f, None);
            }
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_fence_reset_reuse_50x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let buf = fix.ctx.create_buffer(
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let fence = fix.ctx.create_fence(false)?;
        let res = (|| {
            for iter in 0u32..50 {
                wd.beat("fence_reuse", u64::from(iter));
                let pat = 0x5000_0000u32 | iter;
                unsafe {
                    dev.reset_command_buffer(cbs[0], vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("reset cb: {e}"))?;
                    let begin = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    dev.begin_command_buffer(cbs[0], &begin)
                        .map_err(|e| format!("begin cb: {e}"))?;
                    dev.cmd_fill_buffer(cbs[0], buf.buffer, 0, 256, pat);
                    cmd_mem_barrier(
                        dev,
                        cbs[0],
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::HOST_READ,
                    );
                    dev.end_command_buffer(cbs[0])
                        .map_err(|e| format!("end cb: {e}"))?;
                    let cb_arr = [cbs[0]];
                    let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                    dev.queue_submit(fix.ctx.queue, &sub, fence)
                        .map_err(|e| format!("submit {iter}: {e}"))?;
                    dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                        .map_err(|e| format!("wait {iter}: {e}"))?;
                    dev.reset_fences(&[fence])
                        .map_err(|e| format!("reset_fences {iter}: {e}"))?;
                }
                let got = fix.ctx.read_buffer_u32(&buf, 64)?;
                if got[0] != pat || got[63] != pat {
                    return Err(format!(
                        "iter {iter}: expected 0x{pat:08X}, got 0x{:08X}/0x{:08X}",
                        got[0], got[63]
                    ));
                }
            }
            Ok(fix.metrics("50x fence reset & reuse verified"))
        })();
        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_fence_timeout_zero_unsignaled(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("fence_timeout_zero", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let fence = fix.ctx.create_fence(false)?;
        let buf = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let res = (|| {
            // Unsignaled fence with timeout=0 MUST return TIMEOUT!
            let r0 = unsafe { dev.wait_for_fences(&[fence], true, 0) };
            if r0 != Err(vk::Result::TIMEOUT) {
                return Err(format!(
                    "expected TIMEOUT on unsignaled fence with timeout=0, got {r0:?}"
                ));
            }
            unsafe {
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                dev.begin_command_buffer(cbs[0], &begin)
                    .map_err(|e| format!("begin: {e}"))?;
                dev.cmd_fill_buffer(cbs[0], buf.buffer, 0, 64, 0x1357_2468);
                cmd_mem_barrier(
                    dev,
                    cbs[0],
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
                dev.end_command_buffer(cbs[0])
                    .map_err(|e| format!("end: {e}"))?;
                let cb_arr = [cbs[0]];
                let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                dev.queue_submit(fix.ctx.queue, &sub, fence)
                    .map_err(|e| format!("submit: {e}"))?;
                dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait after submit: {e}"))?;
                // Now signaled: timeout=0 must return Ok(())!
                dev.wait_for_fences(&[fence], true, 0)
                    .map_err(|e| format!("expected SUCCESS on signaled fence with timeout=0, got {e}"))?;
            }
            let got = fix.ctx.read_buffer_u32(&buf, 16)?;
            if got[0] != 0x1357_2468 {
                return Err("buffer mismatch after fence signal".into());
            }
            Ok(fix.metrics("unsignaled->TIMEOUT, signaled->SUCCESS"))
        })();
        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_fence_get_status_polling(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("fence_poll", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let fence = fix.ctx.create_fence(false)?;
        let buf = fix.ctx.create_buffer(
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let res = (|| {
            let init_status = unsafe { dev.get_fence_status(fence) }
                .map_err(|e| format!("initial get_fence_status: {e}"))?;
            if init_status {
                return Err("newly created unsignaled fence reported signaled=true".into());
            }
            unsafe {
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                dev.begin_command_buffer(cbs[0], &begin)
                    .map_err(|e| format!("begin: {e}"))?;
                dev.cmd_fill_buffer(cbs[0], buf.buffer, 0, 256, 0xFACE_B00C);
                cmd_mem_barrier(
                    dev,
                    cbs[0],
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
                dev.end_command_buffer(cbs[0])
                    .map_err(|e| format!("end: {e}"))?;
                let cb_arr = [cbs[0]];
                let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                dev.queue_submit(fix.ctx.queue, &sub, fence)
                    .map_err(|e| format!("submit: {e}"))?;
            }
            let start = Instant::now();
            let mut polls = 0u64;
            loop {
                polls += 1;
                if (polls & 63) == 0 {
                    wd.beat("fence_poll", polls);
                }
                let done = unsafe { dev.get_fence_status(fence) }
                    .map_err(|e| format!("poll get_fence_status: {e}"))?;
                if done {
                    break;
                }
                if start.elapsed() > Duration::from_secs(3) {
                    return Err("get_fence_status polling timed out after 3s".into());
                }
                std::thread::yield_now();
            }
            let got = fix.ctx.read_buffer_u32(&buf, 64)?;
            if got[0] != 0xFACE_B00C {
                return Err("buffer mismatch after fence poll".into());
            }
            Ok(fix.metrics(format!("get_fence_status signaled after {polls} polls")))
        })();
        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

// ---------------------------------------------------------------------------
// 7..10: Binary Semaphores
// ---------------------------------------------------------------------------

fn test_binsem_2stage_chain(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("binsem_2stage", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 4096usize;
        let bytes = (count * 4) as u64;
        let buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let sem = fix.ctx.create_binary_semaphore()?;
        let cbs = fix.ctx.alloc_cmd_buffers(2)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            let mut input = vec![0u32; count];
            fill_prng_u32(&mut input, 0xB105_0002);
            fix.ctx.write_buffer_u32(&buf, &input)?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes), (1, trace.buffer, 64)]);

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe {
                dev.begin_command_buffer(cbs[0], &begin)
                    .map_err(|e| format!("begin cb0: {e}"))?;
                cmd_inplace_affine(fix, cbs[0], set, count as u32, 3, 1, 0, u32::MAX, 0);
                dev.end_command_buffer(cbs[0])
                    .map_err(|e| format!("end cb0: {e}"))?;

                dev.begin_command_buffer(cbs[1], &begin)
                    .map_err(|e| format!("begin cb1: {e}"))?;
                cmd_inplace_affine(fix, cbs[1], set, count as u32, 3, 2, 0, u32::MAX, 0);
                cmd_mem_barrier(
                    dev,
                    cbs[1],
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
                dev.end_command_buffer(cbs[1])
                    .map_err(|e| format!("end cb1: {e}"))?;

                let cb0 = [cbs[0]];
                let sig = [sem];
                let sub0 = [vk::SubmitInfo::default()
                    .command_buffers(&cb0)
                    .signal_semaphores(&sig)];
                dev.queue_submit(fix.ctx.queue, &sub0, vk::Fence::null())
                    .map_err(|e| format!("submit0: {e}"))?;

                let cb1 = [cbs[1]];
                let wait_stages = [vk::PipelineStageFlags::COMPUTE_SHADER];
                let sub1 = [vk::SubmitInfo::default()
                    .wait_semaphores(&sig)
                    .wait_dst_stage_mask(&wait_stages)
                    .command_buffers(&cb1)];
                dev.queue_submit(fix.ctx.queue, &sub1, fence)
                    .map_err(|e| format!("submit1: {e}"))?;

                dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait: {e}"))?;
            }

            let got = fix.ctx.read_buffer_u32(&buf, count)?;
            let expected: Vec<u32> = input
                .iter()
                .map(|&x| x.wrapping_mul(3).wrapping_add(1).wrapping_mul(3).wrapping_add(2))
                .collect();
            if got != expected {
                return Err("2-stage binary semaphore chain output mismatch".into());
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "2-stage binsem chain exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            dev.destroy_semaphore(sem, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_binsem_8stage_chain(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("binsem_8stage", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let mut sems = Vec::with_capacity(7);
        for _ in 0..7 {
            sems.push(fix.ctx.create_binary_semaphore()?);
        }
        let cbs = fix.ctx.alloc_cmd_buffers(8)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            let init: Vec<u32> = (0..count as u32).map(|i| i + 10).collect();
            fix.ctx.write_buffer_u32(&buf, &init)?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes), (1, trace.buffer, 64)]);

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            for s in 0..8usize {
                unsafe {
                    dev.begin_command_buffer(cbs[s], &begin)
                        .map_err(|e| format!("begin cb {s}: {e}"))?;
                    // Non-commutative: buf = buf * 3 + (s + 1)
                    cmd_inplace_affine(
                        fix,
                        cbs[s],
                        set,
                        count as u32,
                        3,
                        (s + 1) as u32,
                        0,
                        u32::MAX,
                        0,
                    );
                    if s == 7 {
                        cmd_mem_barrier(
                            dev,
                            cbs[s],
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::HOST_READ,
                        );
                    }
                    dev.end_command_buffer(cbs[s])
                        .map_err(|e| format!("end cb {s}: {e}"))?;

                    let cb_arr = [cbs[s]];
                    let wait_stages = [vk::PipelineStageFlags::COMPUTE_SHADER];
                    let mut sub = vk::SubmitInfo::default().command_buffers(&cb_arr);
                    if s > 0 {
                        sub = sub
                            .wait_semaphores(slice::from_ref(&sems[s - 1]))
                            .wait_dst_stage_mask(&wait_stages);
                    }
                    if s < 7 {
                        sub = sub.signal_semaphores(slice::from_ref(&sems[s]));
                    }
                    let f = if s == 7 { fence } else { vk::Fence::null() };
                    dev.queue_submit(fix.ctx.queue, &[sub], f)
                        .map_err(|e| format!("submit stage {s}: {e}"))?;
                }
            }
            unsafe { dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) }
                .map_err(|e| format!("wait 8-stage: {e}"))?;

            let got = fix.ctx.read_buffer_u32(&buf, count)?;
            let mut expected = init;
            for s in 0..8u32 {
                for v in &mut expected {
                    *v = v.wrapping_mul(3).wrapping_add(s + 1);
                }
            }
            if got != expected {
                return Err(format!(
                    "8-stage chain mismatch at [0]: got 0x{:08X}, expected 0x{:08X}",
                    got[0], expected[0]
                ));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "8-stage non-commutative binsem chain exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            for s in sems {
                dev.destroy_semaphore(s, None);
            }
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_binsem_fanin_4to1(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("binsem_fanin_4to1", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 256usize;
        let bytes = (count * 4) as u64;
        let mut inputs = Vec::with_capacity(4);
        for _ in 0..4 {
            inputs.push(fix.ctx.create_buffer(
                bytes,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
                fix.host_coherent_flags(),
            )?);
        }
        let out_buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_SUM4_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
                (2, vk::DescriptorType::STORAGE_BUFFER),
                (3, vk::DescriptorType::STORAGE_BUFFER),
                (4, vk::DescriptorType::STORAGE_BUFFER),
            ],
            4,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;
        let mut sems = Vec::with_capacity(4);
        for _ in 0..4 {
            sems.push(fix.ctx.create_binary_semaphore()?);
        }
        let cbs = fix.ctx.alloc_cmd_buffers(5)?;
        let fence = fix.ctx.create_fence(false)?;

        let vals = [0x0010_0001u32, 0x0020_0002, 0x0030_0003, 0x0040_0004];
        let res = (|| {
            fix.update_desc_ssbos(
                set,
                &[
                    (0, inputs[0].buffer, bytes),
                    (1, inputs[1].buffer, bytes),
                    (2, inputs[2].buffer, bytes),
                    (3, inputs[3].buffer, bytes),
                    (4, out_buf.buffer, bytes),
                ],
            );
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            for i in 0..4 {
                unsafe {
                    dev.begin_command_buffer(cbs[i], &begin)
                        .map_err(|e| format!("begin prod {i}: {e}"))?;
                    dev.cmd_fill_buffer(cbs[i], inputs[i].buffer, 0, bytes, vals[i]);
                    dev.end_command_buffer(cbs[i])
                        .map_err(|e| format!("end prod {i}: {e}"))?;
                    let cb_arr = [cbs[i]];
                    let sig = [sems[i]];
                    let sub = [vk::SubmitInfo::default()
                        .command_buffers(&cb_arr)
                        .signal_semaphores(&sig)];
                    dev.queue_submit(fix.ctx.queue, &sub, vk::Fence::null())
                        .map_err(|e| format!("submit prod {i}: {e}"))?;
                }
            }
            unsafe {
                dev.begin_command_buffer(cbs[4], &begin)
                    .map_err(|e| format!("begin consumer: {e}"))?;
                dev.cmd_bind_pipeline(cbs[4], vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                dev.cmd_bind_descriptor_sets(
                    cbs[4],
                    vk::PipelineBindPoint::COMPUTE,
                    pipe.pipe_layout,
                    0,
                    &[set],
                    &[],
                );
                let pc = [count as u32];
                dev.cmd_push_constants(
                    cbs[4],
                    pipe.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&pc),
                );
                dev.cmd_dispatch(cbs[4], 1, 1, 1);
                cmd_mem_barrier(
                    dev,
                    cbs[4],
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
                dev.end_command_buffer(cbs[4])
                    .map_err(|e| format!("end consumer: {e}"))?;

                let wait_stages = [vk::PipelineStageFlags::COMPUTE_SHADER; 4];
                let cb_arr = [cbs[4]];
                let sub = [vk::SubmitInfo::default()
                    .wait_semaphores(&sems)
                    .wait_dst_stage_mask(&wait_stages)
                    .command_buffers(&cb_arr)];
                dev.queue_submit(fix.ctx.queue, &sub, fence)
                    .map_err(|e| format!("submit fan-in: {e}"))?;
                dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait fan-in: {e}"))?;
            }
            let expected_val: u32 = vals.iter().copied().sum();
            let got = fix.ctx.read_buffer_u32(&out_buf, count)?;
            if got.iter().any(|&v| v != expected_val) {
                return Err(format!(
                    "fan-in mismatch: got 0x{:08X}, expected 0x{expected_val:08X}",
                    got[0]
                ));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "4-to-1 binary semaphore fan-in exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            for s in sems {
                dev.destroy_semaphore(s, None);
            }
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set);
        pipe.destroy(dev);
        fix.ctx.destroy_buffer(out_buf);
        for b in inputs {
            fix.ctx.destroy_buffer(b);
        }
        res
    })())
}

fn test_binsem_reuse_30x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 256usize;
        let bytes = (count * 4) as u64;
        let buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let sem = fix.ctx.create_binary_semaphore()?;
        let cbs = fix.ctx.alloc_cmd_buffers(2)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            fix.ctx.write_buffer_u32(&buf, &vec![0u32; count])?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes), (1, trace.buffer, 64)]);
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            for iter in 0u32..30 {
                wd.beat("binsem_reuse", u64::from(iter));
                unsafe {
                    dev.reset_command_buffer(cbs[0], vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("reset cb0: {e}"))?;
                    dev.reset_command_buffer(cbs[1], vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("reset cb1: {e}"))?;
                    dev.begin_command_buffer(cbs[0], &begin)
                        .map_err(|e| format!("begin cb0: {e}"))?;
                    cmd_inplace_affine(fix, cbs[0], set, count as u32, 1, 2, 0, u32::MAX, 0);
                    dev.end_command_buffer(cbs[0])
                        .map_err(|e| format!("end cb0: {e}"))?;

                    dev.begin_command_buffer(cbs[1], &begin)
                        .map_err(|e| format!("begin cb1: {e}"))?;
                    cmd_inplace_affine(fix, cbs[1], set, count as u32, 1, 3, 0, u32::MAX, 0);
                    dev.end_command_buffer(cbs[1])
                        .map_err(|e| format!("end cb1: {e}"))?;

                    let cb0 = [cbs[0]];
                    let sig = [sem];
                    let sub0 = [vk::SubmitInfo::default()
                        .command_buffers(&cb0)
                        .signal_semaphores(&sig)];
                    dev.queue_submit(fix.ctx.queue, &sub0, vk::Fence::null())
                        .map_err(|e| format!("submit0 iter {iter}: {e}"))?;

                    let cb1 = [cbs[1]];
                    let ws = [vk::PipelineStageFlags::COMPUTE_SHADER];
                    let sub1 = [vk::SubmitInfo::default()
                        .wait_semaphores(&sig)
                        .wait_dst_stage_mask(&ws)
                        .command_buffers(&cb1)];
                    dev.queue_submit(fix.ctx.queue, &sub1, fence)
                        .map_err(|e| format!("submit1 iter {iter}: {e}"))?;
                    dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                        .map_err(|e| format!("wait iter {iter}: {e}"))?;
                    dev.reset_fences(&[fence])
                        .map_err(|e| format!("reset fence iter {iter}: {e}"))?;
                }
            }
            let got = fix.ctx.read_buffer_u32(&buf, count)?;
            if got.iter().any(|&v| v != 150) {
                return Err(format!("expected 150 after 30x (+2,+3), got {}", got[0]));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "30x binary semaphore reuse == 150"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            dev.destroy_semaphore(sem, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

// ---------------------------------------------------------------------------
// 11..18: Timeline Semaphores (VK 1.2)
// ---------------------------------------------------------------------------

fn test_timeline_monotonic_1_to_10(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if let Err(skip) = require_timeline(fix) {
        return skip;
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let sem = fix.ctx.create_timeline_semaphore(0)?;
        let buf = fix.ctx.create_buffer(
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let cbs = fix.ctx.alloc_cmd_buffers(10)?;

        let res = (|| {
            fix.ctx.write_buffer_u32(&buf, &[0u32; 64])?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, 256), (1, trace.buffer, 64)]);
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            for step in 1u64..=10 {
                wd.beat("timeline_1_10", step);
                let cb = cbs[(step - 1) as usize];
                unsafe {
                    dev.begin_command_buffer(cb, &begin)
                        .map_err(|e| format!("begin {step}: {e}"))?;
                    cmd_inplace_affine(fix, cb, set, 64, 1, step as u32, 0, u32::MAX, 0);
                    dev.end_command_buffer(cb)
                        .map_err(|e| format!("end {step}: {e}"))?;
                    let wait_vals = [step - 1];
                    let sig_vals = [step];
                    let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
                        .wait_semaphore_values(&wait_vals)
                        .signal_semaphore_values(&sig_vals);
                    let sems = [sem];
                    let ws = [vk::PipelineStageFlags::COMPUTE_SHADER];
                    let cb_arr = [cb];
                    let sub = vk::SubmitInfo::default()
                        .wait_semaphores(&sems)
                        .wait_dst_stage_mask(&ws)
                        .command_buffers(&cb_arr)
                        .signal_semaphores(&sems)
                        .push_next(&mut tl_info);
                    dev.queue_submit(fix.ctx.queue, &[sub], vk::Fence::null())
                        .map_err(|e| format!("submit {step}: {e}"))?;
                    let wait_info = vk::SemaphoreWaitInfo::default()
                        .semaphores(&sems)
                        .values(&sig_vals);
                    dev.wait_semaphores(&wait_info, FENCE_TIMEOUT_NS)
                        .map_err(|e| format!("wait {step}: {e}"))?;
                    let cur = dev
                        .get_semaphore_counter_value(sem)
                        .map_err(|e| format!("counter {step}: {e}"))?;
                    if cur != step {
                        return Err(format!("step {step}: counter={cur}"));
                    }
                }
            }
            let got = fix.ctx.read_buffer_u32(&buf, 64)?;
            if got.iter().any(|&v| v != 55) {
                return Err(format!("expected sum 1..10 = 55, got {}", got[0]));
            }
            Ok(fix.metrics("timeline 1..10 monotonic + sum==55"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            dev.destroy_semaphore(sem, None);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_timeline_out_of_order_submit(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if let Err(skip) = require_timeline(fix) {
        return skip;
    }
    wd.beat("timeline_ooo", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 512usize;
        let bytes = (count * 4) as u64;
        let sem = fix.ctx.create_timeline_semaphore(0)?;
        let buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let cbs = fix.ctx.alloc_cmd_buffers(2)?;

        let res = (|| {
            let init: Vec<u32> = (0..count as u32).map(|i| 10 + i).collect();
            fix.ctx.write_buffer_u32(&buf, &init)?;
            fix.ctx.write_buffer_u32(&trace, &[0u32; 16])?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes), (1, trace.buffer, 64)]);

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe {
                // cb[0] = Job B (wait=2 -> signal=3): buf = buf * 5, trace[1] = 0xBBBB
                dev.begin_command_buffer(cbs[0], &begin)
                    .map_err(|e| format!("begin B: {e}"))?;
                cmd_inplace_affine(fix, cbs[0], set, count as u32, 5, 0, 0, 1, 0xBBBB_0002);
                cmd_mem_barrier(
                    dev,
                    cbs[0],
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
                dev.end_command_buffer(cbs[0])
                    .map_err(|e| format!("end B: {e}"))?;

                // cb[1] = Job A (wait=1 -> signal=2): buf = buf + 7, trace[0] = 0xAAAA
                dev.begin_command_buffer(cbs[1], &begin)
                    .map_err(|e| format!("begin A: {e}"))?;
                cmd_inplace_affine(fix, cbs[1], set, count as u32, 1, 7, 0, 0, 0xAAAA_0001);
                dev.end_command_buffer(cbs[1])
                    .map_err(|e| format!("end A: {e}"))?;

                let sems = [sem];
                let ws = [vk::PipelineStageFlags::COMPUTE_SHADER];

                // Submit B (wait=2 -> signal=3) on a SECOND queue BEFORE A (wait=1 -> signal=2) on queue 0!
                // Per Vulkan 1.2 Queue Forward Progress, submitting wait=2 ahead of signal=2 on the SAME
                // queue deadlocks that queue; two distinct queues are required for out-of-order GPU->GPU
                // timeline semaphore submission.
                let Some(queue2) = fix.ctx.queue2 else {
                    return Ok(fix.metrics("single-queue device: skipped 2-queue OOO submit"));
                };
                let w_b = [2u64];
                let s_b = [3u64];
                let mut tl_b = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&w_b)
                    .signal_semaphore_values(&s_b);
                let cb_b = [cbs[0]];
                let sub_b = vk::SubmitInfo::default()
                    .wait_semaphores(&sems)
                    .wait_dst_stage_mask(&ws)
                    .command_buffers(&cb_b)
                    .signal_semaphores(&sems)
                    .push_next(&mut tl_b);
                dev.queue_submit(queue2, &[sub_b], vk::Fence::null())
                    .map_err(|e| format!("submit B on queue2 (wait=2->sig=3) failed: {e}"))?;

                // Now submit A (wait=1 -> signal=2) on queue 0
                let w_a = [1u64];
                let s_a = [2u64];
                let mut tl_a = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&w_a)
                    .signal_semaphore_values(&s_a);
                let cb_a = [cbs[1]];
                let sub_a = vk::SubmitInfo::default()
                    .wait_semaphores(&sems)
                    .wait_dst_stage_mask(&ws)
                    .command_buffers(&cb_a)
                    .signal_semaphores(&sems)
                    .push_next(&mut tl_a);
                dev.queue_submit(fix.ctx.queue, &[sub_a], vk::Fence::null())
                    .map_err(|e| format!("submit A on queue0 (wait=1->sig=2) failed: {e}"))?;

                // Host signals 1 to release the chain A (queue0) -> B (queue2)!
                let sig_host = vk::SemaphoreSignalInfo::default()
                    .semaphore(sem)
                    .value(1);
                dev.signal_semaphore(&sig_host)
                    .map_err(|e| format!("host signal 1 failed: {e}"))?;

                // Wait for 3
                let wait_vals = [3u64];
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&sems)
                    .values(&wait_vals);
                dev.wait_semaphores(&wait_info, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait_semaphores(3) failed: {e}"))?;
            }

            let got = fix.ctx.read_buffer_u32(&buf, count)?;
            let tr = fix.ctx.read_buffer_u32(&trace, 2)?;
            for (i, &v) in got.iter().enumerate() {
                let expected = (10u32 + i as u32 + 7) * 5;
                if v != expected {
                    let wrong_order = (10u32 + i as u32) * 5 + 7;
                    return Err(format!(
                        "out-of-order execution bug at [{i}]: got {v}, expected {expected} (B-before-A would be {wrong_order})"
                    ));
                }
            }
            if tr[0] != 0xAAAA_0001 || tr[1] != 0xBBBB_0002 {
                return Err(format!("trace mismatch: {:08X} {:08X}", tr[0], tr[1]));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "2-queue OOO: B(q1,2->3) before A(q0,1->2) strict A->B exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            dev.destroy_semaphore(sem, None);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_timeline_host_signal_unblocks_gpu(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if let Err(skip) = require_timeline(fix) {
        return skip;
    }
    wd.beat("timeline_host_sig", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let sem = fix.ctx.create_timeline_semaphore(0)?;
        let buf = fix.ctx.create_buffer(
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let res = (|| {
            fix.ctx.write_buffer_u32(&buf, &[0u32; 64])?;
            unsafe {
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                dev.begin_command_buffer(cbs[0], &begin)
                    .map_err(|e| format!("begin: {e}"))?;
                dev.cmd_fill_buffer(cbs[0], buf.buffer, 0, 256, 0x00C0_FFEE);
                cmd_mem_barrier(
                    dev,
                    cbs[0],
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
                dev.end_command_buffer(cbs[0])
                    .map_err(|e| format!("end: {e}"))?;

                let w = [10u64];
                let s = [11u64];
                let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&w)
                    .signal_semaphore_values(&s);
                let sems = [sem];
                let ws = [vk::PipelineStageFlags::TRANSFER];
                let cb_arr = [cbs[0]];
                let sub = vk::SubmitInfo::default()
                    .wait_semaphores(&sems)
                    .wait_dst_stage_mask(&ws)
                    .command_buffers(&cb_arr)
                    .signal_semaphores(&sems)
                    .push_next(&mut tl);
                dev.queue_submit(fix.ctx.queue, &[sub], vk::Fence::null())
                    .map_err(|e| format!("submit: {e}"))?;

                let cur0 = dev
                    .get_semaphore_counter_value(sem)
                    .map_err(|e| format!("counter before host signal: {e}"))?;
                if cur0 != 0 {
                    return Err(format!("GPU ran prematurely before host signal (counter={cur0})"));
                }

                let sig = vk::SemaphoreSignalInfo::default()
                    .semaphore(sem)
                    .value(10);
                dev.signal_semaphore(&sig)
                    .map_err(|e| format!("host signal(10): {e}"))?;

                let wait_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&sems)
                    .values(&s);
                dev.wait_semaphores(&wait_info, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait(11): {e}"))?;
            }
            let got = fix.ctx.read_buffer_u32(&buf, 64)?;
            if got[0] != 0x00C0_FFEE {
                return Err(format!("expected 0x00C0FFEE, got 0x{:08X}", got[0]));
            }
            Ok(fix.metrics("host signal(10) unblocked GPU -> 11"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            dev.destroy_semaphore(sem, None);
        }
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_timeline_host_wait_all(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if let Err(skip) = require_timeline(fix) {
        return skip;
    }
    wd.beat("timeline_wait_all", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let sems = [
            fix.ctx.create_timeline_semaphore(0)?,
            fix.ctx.create_timeline_semaphore(0)?,
            fix.ctx.create_timeline_semaphore(0)?,
        ];
        let buf = fix.ctx.create_buffer(
            3 * 256,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let cbs = fix.ctx.alloc_cmd_buffers(3)?;
        let targets = [5u64, 7, 9];
        let pats = [0x1111_AAAAu32, 0x2222_BBBB, 0x3333_CCCC];

        let res = (|| {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            for i in 0..3 {
                unsafe {
                    dev.begin_command_buffer(cbs[i], &begin)
                        .map_err(|e| format!("begin {i}: {e}"))?;
                    dev.cmd_fill_buffer(cbs[i], buf.buffer, (i * 256) as u64, 256, pats[i]);
                    cmd_mem_barrier(
                        dev,
                        cbs[i],
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::HOST_READ,
                    );
                    dev.end_command_buffer(cbs[i])
                        .map_err(|e| format!("end {i}: {e}"))?;
                    let sig_vals = [targets[i]];
                    let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                        .signal_semaphore_values(&sig_vals);
                    let cb_arr = [cbs[i]];
                    let sub = vk::SubmitInfo::default()
                        .command_buffers(&cb_arr)
                        .signal_semaphores(slice::from_ref(&sems[i]))
                        .push_next(&mut tl);
                    dev.queue_submit(fix.ctx.queue, &[sub], vk::Fence::null())
                        .map_err(|e| format!("submit {i}: {e}"))?;
                }
            }
            let wait_info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&targets);
            unsafe { dev.wait_semaphores(&wait_info, FENCE_TIMEOUT_NS) }
                .map_err(|e| format!("wait_semaphores(ALL): {e}"))?;
            for i in 0..3 {
                let c = unsafe { dev.get_semaphore_counter_value(sems[i]) }
                    .map_err(|e| format!("counter {i}: {e}"))?;
                if c != targets[i] {
                    return Err(format!("sem {i} counter={c}, expected {}", targets[i]));
                }
            }
            let got = fix.ctx.read_buffer_u32(&buf, 3 * 64)?;
            for i in 0..3 {
                if got[i * 64] != pats[i] {
                    return Err(format!("slice {i} mismatch"));
                }
            }
            Ok(fix.metrics("host wait_semaphores(ALL) on 3 timelines verified"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            for s in sems {
                dev.destroy_semaphore(s, None);
            }
        }
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_timeline_host_wait_any(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if let Err(skip) = require_timeline(fix) {
        return skip;
    }
    wd.beat("timeline_wait_any", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let sem_a = fix.ctx.create_timeline_semaphore(0)?;
        let sem_b = fix.ctx.create_timeline_semaphore(0)?;
        let buf = fix.ctx.create_buffer(
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let res = (|| {
            unsafe {
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                dev.begin_command_buffer(cbs[0], &begin)
                    .map_err(|e| format!("begin: {e}"))?;
                dev.cmd_fill_buffer(cbs[0], buf.buffer, 0, 256, 0xA417_A417);
                cmd_mem_barrier(
                    dev,
                    cbs[0],
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
                dev.end_command_buffer(cbs[0])
                    .map_err(|e| format!("end: {e}"))?;
                let sig_vals = [3u64];
                let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                    .signal_semaphore_values(&sig_vals);
                let cb_arr = [cbs[0]];
                let sems_sig = [sem_a];
                let sub = vk::SubmitInfo::default()
                    .command_buffers(&cb_arr)
                    .signal_semaphores(&sems_sig)
                    .push_next(&mut tl);
                dev.queue_submit(fix.ctx.queue, &[sub], vk::Fence::null())
                    .map_err(|e| format!("submit: {e}"))?;

                let sems = [sem_a, sem_b];
                let vals = [3u64, 99];
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .flags(vk::SemaphoreWaitFlags::ANY)
                    .semaphores(&sems)
                    .values(&vals);
                dev.wait_semaphores(&wait_info, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait_semaphores(ANY): {e}"))?;
                let ca = dev
                    .get_semaphore_counter_value(sem_a)
                    .map_err(|e| format!("counter A: {e}"))?;
                let cb_v = dev
                    .get_semaphore_counter_value(sem_b)
                    .map_err(|e| format!("counter B: {e}"))?;
                if ca != 3 || cb_v != 0 {
                    return Err(format!("expected (3, 0), got ({ca}, {cb_v})"));
                }
            }
            let got = fix.ctx.read_buffer_u32(&buf, 64)?;
            if got[0] != 0xA417_A417 {
                return Err("buffer mismatch after ANY wait".into());
            }
            Ok(fix.metrics("host wait_semaphores(ANY) woke on semA==3 with semB==0"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            dev.destroy_semaphore(sem_a, None);
            dev.destroy_semaphore(sem_b, None);
        }
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_timeline_counter_progression(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if let Err(skip) = require_timeline(fix) {
        return skip;
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        const ITERS: u64 = 64;
        let sem = fix.ctx.create_timeline_semaphore(0)?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let res = (|| {
            unsafe {
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
                dev.begin_command_buffer(cbs[0], &begin)
                    .map_err(|e| format!("begin: {e}"))?;
                dev.end_command_buffer(cbs[0])
                    .map_err(|e| format!("end: {e}"))?;
            }
            let cb_arr = [cbs[0]];
            let sems = [sem];
            let ws = [vk::PipelineStageFlags::ALL_COMMANDS];
            for iter in 0..ITERS {
                wd.beat("timeline_prog", iter);
                let base = iter * 3;
                let (v1, v2, v3) = (base + 1, base + 2, base + 3);
                unsafe {
                    let s1 = [v1];
                    let mut tl1 = vk::TimelineSemaphoreSubmitInfo::default()
                        .signal_semaphore_values(&s1);
                    let sub1 = vk::SubmitInfo::default()
                        .command_buffers(&cb_arr)
                        .signal_semaphores(&sems)
                        .push_next(&mut tl1);
                    dev.queue_submit(fix.ctx.queue, &[sub1], vk::Fence::null())
                        .map_err(|e| format!("iter {iter} sub1: {e}"))?;

                    let w2 = [v1];
                    let s2 = [v2];
                    let mut tl2 = vk::TimelineSemaphoreSubmitInfo::default()
                        .wait_semaphore_values(&w2)
                        .signal_semaphore_values(&s2);
                    let sub2 = vk::SubmitInfo::default()
                        .wait_semaphores(&sems)
                        .wait_dst_stage_mask(&ws)
                        .command_buffers(&cb_arr)
                        .signal_semaphores(&sems)
                        .push_next(&mut tl2);
                    dev.queue_submit(fix.ctx.queue, &[sub2], vk::Fence::null())
                        .map_err(|e| format!("iter {iter} sub2: {e}"))?;

                    let wi2 = vk::SemaphoreWaitInfo::default()
                        .semaphores(&sems)
                        .values(&s2);
                    dev.wait_semaphores(&wi2, FENCE_TIMEOUT_NS)
                        .map_err(|e| format!("iter {iter} wait v2: {e}"))?;

                    let w3 = [v2];
                    let s3 = [v3];
                    let mut tl3 = vk::TimelineSemaphoreSubmitInfo::default()
                        .wait_semaphore_values(&w3)
                        .signal_semaphore_values(&s3);
                    let sub3 = vk::SubmitInfo::default()
                        .wait_semaphores(&sems)
                        .wait_dst_stage_mask(&ws)
                        .command_buffers(&cb_arr)
                        .signal_semaphores(&sems)
                        .push_next(&mut tl3);
                    dev.queue_submit(fix.ctx.queue, &[sub3], vk::Fence::null())
                        .map_err(|e| format!("iter {iter} sub3: {e}"))?;

                    let wi3 = vk::SemaphoreWaitInfo::default()
                        .semaphores(&sems)
                        .values(&s3);
                    dev.wait_semaphores(&wi3, FENCE_TIMEOUT_NS)
                        .map_err(|e| format!("iter {iter} wait v3: {e}"))?;

                    let counter = dev
                        .get_semaphore_counter_value(sem)
                        .map_err(|e| format!("iter {iter} counter: {e}"))?;
                    if counter != v3 {
                        return Err(format!("iter {iter}: counter={counter}, expected {v3}"));
                    }
                }
            }
            Ok(fix.metrics(format!("{ITERS}x 3-step timeline chains (counter={})", ITERS * 3)))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            dev.destroy_semaphore(sem, None);
        }
        res
    })())
}

fn test_timeline_16step_chain(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if let Err(skip) = require_timeline(fix) {
        return skip;
    }
    wd.beat("timeline_16step", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let sem = fix.ctx.create_timeline_semaphore(0)?;
        let buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let cbs = fix.ctx.alloc_cmd_buffers(16)?;

        let res = (|| {
            let mut expected = vec![0u32; count];
            fill_prng_u32(&mut expected, 0x71E1_0016);
            fix.ctx.write_buffer_u32(&buf, &expected)?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes), (1, trace.buffer, 64)]);

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            let sems = [sem];
            let ws = [vk::PipelineStageFlags::COMPUTE_SHADER];
            for step in 1u64..=16 {
                let cb = cbs[(step - 1) as usize];
                unsafe {
                    dev.begin_command_buffer(cb, &begin)
                        .map_err(|e| format!("begin {step}: {e}"))?;
                    cmd_inplace_affine(fix, cb, set, count as u32, 3, step as u32, 0, u32::MAX, 0);
                    if step == 16 {
                        cmd_mem_barrier(
                            dev,
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::HOST_READ,
                        );
                    }
                    dev.end_command_buffer(cb)
                        .map_err(|e| format!("end {step}: {e}"))?;
                    let w = [step - 1];
                    let s = [step];
                    let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                        .wait_semaphore_values(&w)
                        .signal_semaphore_values(&s);
                    let cb_arr = [cb];
                    let sub = vk::SubmitInfo::default()
                        .wait_semaphores(&sems)
                        .wait_dst_stage_mask(&ws)
                        .command_buffers(&cb_arr)
                        .signal_semaphores(&sems)
                        .push_next(&mut tl);
                    dev.queue_submit(fix.ctx.queue, &[sub], vk::Fence::null())
                        .map_err(|e| format!("submit {step}: {e}"))?;
                }
                for v in &mut expected {
                    *v = v.wrapping_mul(3).wrapping_add(step as u32);
                }
            }
            let target = [16u64];
            let wi = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&target);
            unsafe { dev.wait_semaphores(&wi, FENCE_TIMEOUT_NS) }
                .map_err(|e| format!("wait(16): {e}"))?;
            let got = fix.ctx.read_buffer_u32(&buf, count)?;
            if got != expected {
                return Err("16-step timeline chain mismatch".into());
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "16-step timeline chain CRC exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            dev.destroy_semaphore(sem, None);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_timeline_wait_timeout_zero(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if let Err(skip) = require_timeline(fix) {
        return skip;
    }
    wd.beat("timeline_timeout_zero", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let sem = fix.ctx.create_timeline_semaphore(0)?;
        let res = (|| {
            let sems = [sem];
            let vals = [5u64];
            let wi = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            let r0 = unsafe { dev.wait_semaphores(&wi, 0) };
            if r0 != Err(vk::Result::TIMEOUT) {
                return Err(format!("expected TIMEOUT on timeline wait(5, 0), got {r0:?}"));
            }
            let sig = vk::SemaphoreSignalInfo::default()
                .semaphore(sem)
                .value(5);
            unsafe { dev.signal_semaphore(&sig) }.map_err(|e| format!("signal(5): {e}"))?;
            unsafe { dev.wait_semaphores(&wi, 0) }
                .map_err(|e| format!("expected SUCCESS after signal(5): {e}"))?;
            Ok(fix.metrics("timeline timeout=0 -> TIMEOUT, after signal -> SUCCESS"))
        })();
        unsafe { dev.destroy_semaphore(sem, None) };
        res
    })())
}

// ---------------------------------------------------------------------------
// 19..21: VkEvent
// ---------------------------------------------------------------------------

fn test_event_gpu_set_wait(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("event_gpu_set_wait", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 512usize;
        let bytes = (count * 4) as u64;
        let buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let ev = unsafe { dev.create_event(&vk::EventCreateInfo::default(), None) }
            .map_err(|e| format!("vkCreateEvent: {e}"))?;
        let res = (|| {
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes), (1, trace.buffer, 64)]);
            fix.run_oneshot(|dev, cb| {
                unsafe {
                    dev.cmd_fill_buffer(cb, buf.buffer, 0, bytes, 0x0000_0100);
                    dev.cmd_set_event(cb, ev, vk::PipelineStageFlags::TRANSFER);
                    let mb = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                    dev.cmd_wait_events(
                        cb,
                        &[ev],
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        &mb,
                        &[],
                        &[],
                    );
                }
                cmd_inplace_affine(fix, cb, set, count as u32, 3, 7, 0, u32::MAX, 0);
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&buf, count)?;
            let expected = 0x100u32 * 3 + 7;
            if got.iter().any(|&v| v != expected) {
                return Err(format!("VkEvent GPU set/wait mismatch: got {}, expected {expected}", got[0]));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "VkEvent GPU set->wait verified"))
        })();
        unsafe { dev.destroy_event(ev, None) };
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_event_reset_reuse(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("event_reset_reuse", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 256usize;
        let bytes = (count * 4) as u64;
        let buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let ev = unsafe { dev.create_event(&vk::EventCreateInfo::default(), None) }
            .map_err(|e| format!("vkCreateEvent: {e}"))?;
        let res = (|| {
            fix.ctx.write_buffer_u32(&buf, &vec![1u32; count])?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes), (1, trace.buffer, 64)]);
            fix.run_oneshot(|dev, cb| {
                let mb = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                for step in 1u32..=10 {
                    cmd_inplace_affine(fix, cb, set, count as u32, 1, step, 0, u32::MAX, 0);
                    unsafe {
                        dev.cmd_set_event(cb, ev, vk::PipelineStageFlags::COMPUTE_SHADER);
                        dev.cmd_wait_events(
                            cb,
                            &[ev],
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            &mb,
                            &[],
                            &[],
                        );
                        dev.cmd_reset_event(cb, ev, vk::PipelineStageFlags::COMPUTE_SHADER);
                    }
                }
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&buf, count)?;
            // 1 + (1+2+...+10) = 56
            if got.iter().any(|&v| v != 56) {
                return Err(format!("VkEvent 10x reuse mismatch: got {}, expected 56", got[0]));
            }
            Ok(fix.metrics("VkEvent 10x set/wait/reset == 56"))
        })();
        unsafe { dev.destroy_event(ev, None) };
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_event_host_set_unblocks_gpu(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("event_host_set", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let buf = fix.ctx.create_buffer(
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let ev = unsafe { dev.create_event(&vk::EventCreateInfo::default(), None) }
            .map_err(|e| format!("vkCreateEvent: {e}"))?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let fence = fix.ctx.create_fence(false)?;
        let res = (|| {
            fix.ctx.write_buffer_u32(&buf, &[0u32; 64])?;
            unsafe {
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                dev.begin_command_buffer(cbs[0], &begin)
                    .map_err(|e| format!("begin: {e}"))?;
                let mb = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::HOST_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
                dev.cmd_wait_events(
                    cbs[0],
                    &[ev],
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    &mb,
                    &[],
                    &[],
                );
                dev.cmd_fill_buffer(cbs[0], buf.buffer, 0, 256, 0xE7E7_1234);
                cmd_mem_barrier(
                    dev,
                    cbs[0],
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
                dev.end_command_buffer(cbs[0])
                    .map_err(|e| format!("end: {e}"))?;

                let cb_arr = [cbs[0]];
                let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                dev.queue_submit(fix.ctx.queue, &sub, fence)
                    .map_err(|e| format!("submit: {e}"))?;

                // Signal from host to unblock GPU wait_events!
                dev.set_event(ev)
                    .map_err(|e| format!("vkSetEvent(host): {e}"))?;

                dev.wait_for_fences(&[fence], true, 2_500_000_000)
                    .map_err(|e| format!("wait after host vkSetEvent failed: {e}"))?;
            }
            let got = fix.ctx.read_buffer_u32(&buf, 64)?;
            if got[0] != 0xE7E7_1234 {
                return Err(format!("expected 0xE7E71234, got 0x{:08X}", got[0]));
            }
            Ok(fix.metrics("host vkSetEvent unblocked GPU vkCmdWaitEvents"))
        })();
        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            dev.destroy_event(ev, None);
        }
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

// ---------------------------------------------------------------------------
// 22..36: Memory & Execution Ordering Hazards
// ---------------------------------------------------------------------------

fn test_order_raw_transfer_to_compute(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_raw", 0);
    finish(fix, (|| {
        let count = 2048usize;
        let bytes = (count * 4) as u64;
        let src = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let dst = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;
        let res = (|| {
            fix.ctx.write_buffer_u32(&src, &vec![0u32; count])?;
            fix.update_desc_ssbos(set, &[(0, src.buffer, bytes), (1, dst.buffer, bytes)]);
            fix.run_oneshot(|dev, cb| {
                unsafe { dev.cmd_fill_buffer(cb, src.buffer, 0, bytes, 0x1234_5678) };
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                );
                let pc: [u32; 4] = [count as u32, 3, 7, 0];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        fix.affine_pipe.pipe_layout,
                        0,
                        &[set],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cb,
                        fix.affine_pipe.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                }
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&dst, count)?;
            let expected = 0x1234_5678u32.wrapping_mul(3).wrapping_add(7);
            if got.iter().any(|&v| v != expected) {
                return Err(format!("RAW hazard: got 0x{:08X}, expected 0x{expected:08X}", got[0]));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "RAW transfer->compute exact"))
        })();
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(dst);
        fix.ctx.destroy_buffer(src);
        res
    })())
}

fn test_order_war_compute_to_transfer(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_war", 0);
    finish(fix, (|| {
        let count = 2048usize;
        let bytes = (count * 4) as u64;
        let a = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let b = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;
        let res = (|| {
            let mut init = vec![0u32; count];
            fill_prng_u32(&mut init, 0x0A0A_5555);
            fix.ctx.write_buffer_u32(&a, &init)?;
            fix.update_desc_ssbos(set, &[(0, a.buffer, bytes), (1, b.buffer, bytes)]);
            fix.run_oneshot(|dev, cb| {
                let pc: [u32; 4] = [count as u32, 3, 11, 0];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        fix.affine_pipe.pipe_layout,
                        0,
                        &[set],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cb,
                        fix.affine_pipe.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                }
                // WAR barrier: wait for compute read before transfer overwrites A!
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                unsafe { dev.cmd_fill_buffer(cb, a.buffer, 0, bytes, 0xDEAD_BEEF) };
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;
            let got_a = fix.ctx.read_buffer_u32(&a, count)?;
            let got_b = fix.ctx.read_buffer_u32(&b, count)?;
            if got_a.iter().any(|&v| v != 0xDEAD_BEEF) {
                return Err("WAR: A was not overwritten to 0xDEADBEEF".into());
            }
            let expected_b: Vec<u32> = init.iter().map(|&x| x.wrapping_mul(3).wrapping_add(11)).collect();
            if got_b != expected_b {
                return Err("WAR hazard: B saw overwritten A instead of original A!".into());
            }
            Ok(fix.metrics_crc(crc32_u32(&got_b), "WAR compute->transfer overwrite exact"))
        })();
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(b);
        fix.ctx.destroy_buffer(a);
        res
    })())
}

fn test_order_waw_16_sequential_writes(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_waw_16", 0);
    finish(fix, (|| {
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.xor_fill_pipe.desc_layout)?;
        let res = (|| {
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes)]);
            fix.run_oneshot(|dev, cb| {
                for step in 0u32..16 {
                    if (step & 1) == 0 {
                        unsafe {
                            dev.cmd_fill_buffer(cb, buf.buffer, 0, bytes, 0xF000_0000 | step);
                        }
                        cmd_mem_barrier(
                            dev,
                            cb,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                        );
                    } else {
                        let pc = [count as u32, 0xC0DE_0000 | step];
                        unsafe {
                            dev.cmd_bind_pipeline(
                                cb,
                                vk::PipelineBindPoint::COMPUTE,
                                fix.xor_fill_pipe.pipeline,
                            );
                            dev.cmd_bind_descriptor_sets(
                                cb,
                                vk::PipelineBindPoint::COMPUTE,
                                fix.xor_fill_pipe.pipe_layout,
                                0,
                                &[set],
                                &[],
                            );
                            dev.cmd_push_constants(
                                cb,
                                fix.xor_fill_pipe.pipe_layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                bytemuck::cast_slice(&pc),
                            );
                            dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                        }
                        cmd_mem_barrier(
                            dev,
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::HOST_READ,
                        );
                    }
                }
            })?;
            let got = fix.ctx.read_buffer_u32(&buf, count)?;
            // Last writer is step=15 (odd) -> xor_fill with pattern 0xC0DE_000F
            let expected: Vec<u32> = (0..count as u32).map(|i| i ^ 0xC0DE_000F).collect();
            if got != expected {
                return Err(format!(
                    "WAW hazard: expected writer #15 (0x{:08X}), got 0x{:08X}",
                    expected[0], got[0]
                ));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "16 sequential WAW writes == writer #15"))
        })();
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_order_compute_to_graphics_vbo(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_comp_to_vbo", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (64u32, 64u32);
        // 3 vertices * (vec4 pos + vec4 color) = 96 bytes
        let vbo = fix.ctx.create_buffer(
            96,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let comp_pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_GEN_VBO_SPV,
            &[(0, vk::DescriptorType::STORAGE_BUFFER)],
            16,
            None,
            vk::PipelineCache::null(),
        )?;
        let desc_set = fix.alloc_desc_set(comp_pipe.desc_layout)?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM,
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let vtx_bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(32)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let vtx_attrs = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(16),
        ];
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.push_const_size = 0;
        gcfg.vertex_bindings = &vtx_bindings;
        gcfg.vertex_attrs = &vtx_attrs;
        let (gfx_layout, gfx_pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.update_desc_ssbos(desc_set, &[(0, vbo.buffer, 96)]);
            fix.run_oneshot(|dev, cb| {
                // Step 1: Compute generates a green triangle shifted into the right half (x in [0.05..0.95])
                let pc: [f32; 4] = [0.05, 0.0, 1.0, 0.0];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, comp_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        comp_pipe.pipe_layout,
                        0,
                        &[desc_set],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cb,
                        comp_pipe.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, 1, 1, 1);
                }
                // Step 2: Barrier Compute -> Vertex Input
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::VERTEX_INPUT,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::VERTEX_ATTRIBUTE_READ,
                );
                // Step 3: Draw from generated VBO
                let clear = [vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.25, 1.0],
                    },
                }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: w,
                            height: h,
                        },
                    })
                    .clear_values(&clear);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gfx_pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt,
                vk::ImageAspectFlags::COLOR,
                4,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let left_idx = (32 * w as usize + 12) * 4;
            let right_idx = (32 * w as usize + 48) * 4;
            let left = &px[left_idx..left_idx + 4];
            let right = &px[right_idx..right_idx + 4];
            if left[1] > 5 || left[2] < 55 {
                return Err(format!("left pixel expected clear blue, got {left:?}"));
            }
            if right[1] < 245 || right[0] > 5 {
                return Err(format!("right pixel expected compute-generated green triangle, got {right:?}"));
            }
            Ok(fix.metrics_crc(crate::crc::crc32(&px), "compute->VBO->graphics triangle verified"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(gfx_pipe, None);
            dev.destroy_pipeline_layout(gfx_layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.free_desc_set(desc_set);
        comp_pipe.destroy(dev);
        fix.destroy_image(rt);
        fix.ctx.destroy_buffer(vbo);
        res
    })())
}

fn test_order_graphics_rt_to_compute_read(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_rt_to_comp", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        ))?;
        let out_buf = fix.ctx.create_buffer(
            u64::from(w * h * 4),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let sampler = unsafe { dev.create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(|e| format!("vkCreateSampler: {e}"))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM,
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        let (gfx_layout, gfx_pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;
        let comp_pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_READ_SAMPLED_IMG_SPV,
            &[
                (0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            16,
            None,
            vk::PipelineCache::null(),
        )?;
        let desc_set = fix.alloc_desc_set(comp_pipe.desc_layout)?;

        let res = (|| {
            let img_info = [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(rt.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(out_buf.buffer)
                .offset(0)
                .range(u64::from(w * h * 4))];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buf_info),
            ];
            unsafe { dev.update_descriptor_sets(&writes, &[]) };

            fix.run_oneshot(|dev, cb| {
                let clear = [vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: w,
                            height: h,
                        },
                    })
                    .clear_values(&clear);
                // Push constant: offset 32..48 = RGBA(200/255, 100/255, 50/255, 1.0)
                let pc_gfx: [f32; 12] = [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    200.0 / 255.0, 100.0 / 255.0, 50.0 / 255.0, 1.0,
                ];
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gfx_pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_push_constants(
                        cb,
                        gfx_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::cast_slice(&pc_gfx),
                    );
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                );
                let pc_comp: [u32; 4] = [w, h, 0, 0];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, comp_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        comp_pipe.pipe_layout,
                        0,
                        &[desc_set],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cb,
                        comp_pipe.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&pc_comp),
                    );
                    dev.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
                }
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;

            let got = fix.ctx.read_buffer_u32(&out_buf, (w * h) as usize)?;
            let px = got[0].to_le_bytes();
            if (px[0] as i32 - 200).abs() > 1
                || (px[1] as i32 - 100).abs() > 1
                || (px[2] as i32 - 50).abs() > 1
                || px[3] != 255
            {
                return Err(format!("RT->compute pixel mismatch: got {px:?}, expected ~[200,100,50,255]"));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "graphics RT -> compute sample exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(gfx_pipe, None);
            dev.destroy_pipeline_layout(gfx_layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(desc_set);
        comp_pipe.destroy(dev);
        fix.ctx.destroy_buffer(out_buf);
        fix.destroy_image(rt);
        res
    })())
}

fn test_order_compute_gfx_compute_pingpong_8x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        ))?;
        let acc_buf = fix.ctx.create_buffer(
            u64::from(w * h * 4),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let sampler = unsafe { dev.create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(|e| format!("vkCreateSampler: {e}"))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM,
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        let (gfx_layout, gfx_pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;
        let comp_pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_READ_SAMPLED_IMG_SPV,
            &[
                (0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            16,
            None,
            vk::PipelineCache::null(),
        )?;
        let desc_set = fix.alloc_desc_set(comp_pipe.desc_layout)?;

        let res = (|| {
            fix.ctx.write_buffer_u32(&acc_buf, &vec![0u32; (w * h) as usize])?;
            let img_info = [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(rt.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(acc_buf.buffer)
                .offset(0)
                .range(u64::from(w * h * 4))];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buf_info),
            ];
            unsafe { dev.update_descriptor_sets(&writes, &[]) };

            let mut expected_acc = 0u32;
            fix.run_oneshot(|dev, cb| {
                for step in 1u32..=8 {
                    wd.beat("pingpong_8x", u64::from(step));
                    let r_u8 = step * 20;
                    let g_u8 = step * 10;
                    expected_acc += r_u8 + g_u8 * 256 + step;
                    let clear = [vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [0.0, 0.0, 0.0, 1.0],
                        },
                    }];
                    let rpb = vk::RenderPassBeginInfo::default()
                        .render_pass(rp)
                        .framebuffer(fb)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: w,
                                height: h,
                            },
                        })
                        .clear_values(&clear);
                    let pc_gfx: [f32; 12] = [
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        r_u8 as f32 / 255.0, g_u8 as f32 / 255.0, 0.0, 1.0,
                    ];
                    unsafe {
                        dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gfx_pipe);
                        cmd_set_full_vp_scissor(dev, cb, w, h);
                        dev.cmd_push_constants(
                            cb,
                            gfx_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::cast_slice(&pc_gfx),
                        );
                        dev.cmd_draw(cb, 3, 1, 0, 0);
                        dev.cmd_end_render_pass(cb);
                    }
                    cmd_mem_barrier(
                        dev,
                        cb,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    );
                    let pc_comp: [u32; 4] = [w, h, 2, step];
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, comp_pipe.pipeline);
                        dev.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            comp_pipe.pipe_layout,
                            0,
                            &[desc_set],
                            &[],
                        );
                        dev.cmd_push_constants(
                            cb,
                            comp_pipe.pipe_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::cast_slice(&pc_comp),
                        );
                        dev.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
                    }
                    cmd_mem_barrier(
                        dev,
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | vk::PipelineStageFlags::COMPUTE_SHADER
                            | vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::HOST_READ,
                    );
                }
            })?;
            let got = fix.ctx.read_buffer_u32(&acc_buf, (w * h) as usize)?;
            if got.iter().any(|&v| v != expected_acc) {
                return Err(format!("8x gfx<->compute ping-pong: got {}, expected {expected_acc}", got[0]));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), format!("8x gfx<->compute acc=={expected_acc}")))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(gfx_pipe, None);
            dev.destroy_pipeline_layout(gfx_layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(desc_set);
        comp_pipe.destroy(dev);
        fix.ctx.destroy_buffer(acc_buf);
        fix.destroy_image(rt);
        res
    })())
}

fn test_order_multi_submit_fifo_20x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_fifo_20x", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 512usize;
        let bytes = (count * 4) as u64;
        let buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let cbs = fix.ctx.alloc_cmd_buffers(20)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            let mut expected = vec![0u32; count];
            fill_prng_u32(&mut expected, 0xF1F0_0020);
            fix.ctx.write_buffer_u32(&buf, &expected)?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes), (1, trace.buffer, 64)]);

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            for (step, &cb) in cbs.iter().enumerate().take(20) {
                unsafe {
                    dev.begin_command_buffer(cb, &begin)
                        .map_err(|e| format!("begin {step}: {e}"))?;
                    if step > 0 {
                        cmd_mem_barrier(
                            dev,
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        );
                    }
                    cmd_inplace_affine(
                        fix,
                        cb,
                        set,
                        count as u32,
                        3,
                        (step + 1) as u32,
                        0,
                        u32::MAX,
                        0,
                    );
                    if step == 19 {
                        cmd_mem_barrier(
                            dev,
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::HOST_READ,
                        );
                    }
                    dev.end_command_buffer(cb)
                        .map_err(|e| format!("end {step}: {e}"))?;

                    let cb_arr = [cb];
                    let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                    let f = if step == 19 { fence } else { vk::Fence::null() };
                    dev.queue_submit(fix.ctx.queue, &sub, f)
                        .map_err(|e| format!("submit {step}: {e}"))?;
                }
                for v in &mut expected {
                    *v = v.wrapping_mul(3).wrapping_add((step + 1) as u32);
                }
            }
            unsafe { dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) }
                .map_err(|e| format!("wait fifo 20x: {e}"))?;
            let got = fix.ctx.read_buffer_u32(&buf, count)?;
            if got != expected {
                return Err("20-submit FIFO ordering violated (non-commutative CRC mismatch)".into());
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "20 back-to-back vkQueueSubmit FIFO order exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_order_single_submit_16_cmdbufs(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_batch_16cb", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let slices_buf = fix.ctx.create_buffer(
            16 * 256,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let acc_buf = fix.ctx.create_buffer(
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let cbs = fix.ctx.alloc_cmd_buffers(16)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            fix.ctx.write_buffer_u32(&acc_buf, &[1u32; 64])?;
            fix.update_desc_ssbos(set, &[(0, acc_buf.buffer, 256), (1, trace.buffer, 64)]);
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            let mut expected_acc = 1u32;
            for (k, &cb) in cbs.iter().enumerate().take(16) {
                unsafe {
                    dev.begin_command_buffer(cb, &begin)
                        .map_err(|e| format!("begin {k}: {e}"))?;
                    dev.cmd_fill_buffer(
                        cb,
                        slices_buf.buffer,
                        (k * 256) as u64,
                        256,
                        0xBA16_0000 | k as u32,
                    );
                    if k > 0 {
                        cmd_mem_barrier(
                            dev,
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        );
                    }
                    cmd_inplace_affine(fix, cb, set, 64, 3, (k + 1) as u32, 0, u32::MAX, 0);
                    if k == 15 {
                        cmd_mem_barrier(
                            dev,
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::HOST_READ,
                        );
                    }
                    dev.end_command_buffer(cb)
                        .map_err(|e| format!("end {k}: {e}"))?;
                }
                expected_acc = expected_acc.wrapping_mul(3).wrapping_add((k + 1) as u32);
            }
            let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
            unsafe {
                dev.queue_submit(fix.ctx.queue, &sub, fence)
                    .map_err(|e| format!("batch submit 16: {e}"))?;
                dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait batch 16: {e}"))?;
            }
            let slices = fix.ctx.read_buffer_u32(&slices_buf, 16 * 64)?;
            for k in 0..16usize {
                if slices[k * 64] != (0xBA16_0000 | k as u32) {
                    return Err(format!("batch slice {k} mismatch"));
                }
            }
            let acc = fix.ctx.read_buffer_u32(&acc_buf, 64)?;
            if acc[0] != expected_acc {
                return Err(format!(
                    "batch accumulator mismatch: got 0x{:08X}, expected 0x{expected_acc:08X}",
                    acc[0]
                ));
            }
            Ok(fix.metrics_crc(crc32_u32(&slices), "single submit 16 cmdbufs + non-comm acc exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(acc_buf);
        fix.ctx.destroy_buffer(slices_buf);
        res
    })())
}

fn test_order_secondary_cmdbufs_8x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_secondary_8x", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let buf = fix.ctx.create_buffer(
            8 * 256,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let acc = fix.ctx.create_buffer(
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(fix.ctx.cmd_pool)
            .level(vk::CommandBufferLevel::SECONDARY)
            .command_buffer_count(8);
        let sec_cbs = unsafe { dev.allocate_command_buffers(&ai) }
            .map_err(|e| format!("alloc secondary cbs: {e}"))?;

        let res = (|| {
            fix.ctx.write_buffer_u32(&acc, &[2u32; 64])?;
            fix.update_desc_ssbos(set, &[(0, acc.buffer, 256), (1, trace.buffer, 64)]);
            let inh = vk::CommandBufferInheritanceInfo::default();
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
                .inheritance_info(&inh);
            let mut expected_acc = 2u32;
            for (k, &scb) in sec_cbs.iter().enumerate().take(8) {
                unsafe {
                    dev.begin_command_buffer(scb, &begin)
                        .map_err(|e| format!("begin sec {k}: {e}"))?;
                    dev.cmd_fill_buffer(
                        scb,
                        buf.buffer,
                        (k * 256) as u64,
                        256,
                        0x5EC0_0000 | k as u32,
                    );
                    if k > 0 {
                        cmd_mem_barrier(
                            dev,
                            scb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        );
                    }
                    cmd_inplace_affine(fix, scb, set, 64, 3, (k + 1) as u32, 0, u32::MAX, 0);
                    dev.end_command_buffer(scb)
                        .map_err(|e| format!("end sec {k}: {e}"))?;
                }
                expected_acc = expected_acc.wrapping_mul(3).wrapping_add((k + 1) as u32);
            }
            fix.run_oneshot(|dev, cb| {
                unsafe { dev.cmd_execute_commands(cb, &sec_cbs) };
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&buf, 8 * 64)?;
            for k in 0..8usize {
                if got[k * 64] != (0x5EC0_0000 | k as u32) {
                    return Err(format!("secondary slice {k} mismatch"));
                }
            }
            let got_acc = fix.ctx.read_buffer_u32(&acc, 64)?;
            if got_acc[0] != expected_acc {
                return Err(format!(
                    "secondary order acc mismatch: got 0x{:08X}, expected 0x{expected_acc:08X}",
                    got_acc[0]
                ));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "8 secondary cmdbufs executed in exact order"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.free_command_buffers(fix.ctx.cmd_pool, &sec_cbs);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(acc);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_order_image_layout_transition_chain(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_layout_chain", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let img = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let sampled_out = fix.ctx.create_buffer(
            u64::from(w * h * 4),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let sampler = unsafe { dev.create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(|e| format!("sampler: {e}"))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM,
            vk::AttachmentLoadOp::LOAD,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[img.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        let (gfx_layout, gfx_pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;
        let read_pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_READ_SAMPLED_IMG_SPV,
            &[
                (0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            16,
            None,
            vk::PipelineCache::null(),
        )?;
        let mod_pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_STORAGE_IMG_PATTERN_SPV,
            &[(0, vk::DescriptorType::STORAGE_IMAGE)],
            16,
            None,
            vk::PipelineCache::null(),
        )?;
        let read_set = fix.alloc_desc_set(read_pipe.desc_layout)?;
        let mod_set = fix.alloc_desc_set(mod_pipe.desc_layout)?;

        let res = (|| {
            let si = [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(img.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let bi = [vk::DescriptorBufferInfo::default()
                .buffer(sampled_out.buffer)
                .offset(0)
                .range(u64::from(w * h * 4))];
            let mi = [vk::DescriptorImageInfo::default()
                .image_view(img.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(read_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&si),
                vk::WriteDescriptorSet::default()
                    .dst_set(read_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&bi),
                vk::WriteDescriptorSet::default()
                    .dst_set(mod_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&mi),
            ];
            unsafe { dev.update_descriptor_sets(&writes, &[]) };

            fix.run_oneshot(|dev, cb| {
                // 1. UNDEFINED -> TRANSFER_DST: clear to (0.0, 0.5, 0.0, 1.0)
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 1, 0, 1,
                );
                let clear_col = vk::ClearColorValue { float32: [0.0, 0.5, 0.0, 1.0] };
                let range = [vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
                }];
                unsafe {
                    dev.cmd_clear_color_image(
                        cb, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clear_col, &range,
                    );
                }

                // 2. TRANSFER_DST -> COLOR_ATTACHMENT: draw red on right half (x in [0..1])
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    0, 1, 0, 1,
                );
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    });
                let pc_gfx: [f32; 12] = [
                    0.0, -1.0, 1.0, 1.0, // right half
                    0.0, 0.0, 0.0, 0.0,
                    0.5, 0.0, 0.0, 1.0, // R=0.5, G=0, B=0
                ];
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gfx_pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_push_constants(
                        cb, gfx_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_gfx),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }

                // 3. COLOR_ATTACHMENT -> SHADER_READ_ONLY: sample into SSBO
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE, vk::AccessFlags::SHADER_READ,
                    0, 1, 0, 1,
                );
                let pc_read: [u32; 4] = [w, h, 0, 0];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, read_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, read_pipe.pipe_layout, 0, &[read_set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, read_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc_read),
                    );
                    dev.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
                }

                // 4. SHADER_READ_ONLY -> GENERAL: storage image adds (0.25, 0.0, 0.5, 0.0)
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    0, 1, 0, 1,
                );
                let pc_mod: [u32; 4] = [w, h, 1, 0];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, mod_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, mod_pipe.pipe_layout, 0, &[mod_set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, mod_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc_mod),
                    );
                    dev.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
                }

                // 5. GENERAL -> TRANSFER_SRC
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    0, 1, 0, 1,
                );
            })?;

            // Verify mid-chain SHADER_READ_ONLY capture
            let mid = fix.ctx.read_buffer_u32(&sampled_out, (w * h) as usize)?;
            let mid_left = mid[8 * w as usize + 2].to_le_bytes();
            let mid_right = mid[8 * w as usize + 12].to_le_bytes();
            if mid_left[1] < 120 || mid_right[0] < 120 {
                return Err(format!("mid-chain sample mismatch: left={mid_left:?} right={mid_right:?}"));
            }
            // Verify final image after GENERAL (+0.25 R, +0.5 B)
            let final_px = fix.readback_image_2d(
                &img, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let fl = &final_px[(8 * w as usize + 2) * 4..(8 * w as usize + 2) * 4 + 4];
            let fr = &final_px[(8 * w as usize + 12) * 4..(8 * w as usize + 12) * 4 + 4];
            // Left: (0+0.25, 0.5, 0+0.5) ~= (64, 128, 128); Right: (0.5+0.25, 0, 0.5) ~= (191, 0, 128)
            if (fl[0] as i32 - 64).abs() > 3 || (fl[1] as i32 - 128).abs() > 3 || (fl[2] as i32 - 128).abs() > 3 {
                return Err(format!("final left pixel mismatch: got {fl:?}, expected ~[64,128,128,255]"));
            }
            if (fr[0] as i32 - 191).abs() > 3 || fr[1] > 3 || (fr[2] as i32 - 128).abs() > 3 {
                return Err(format!("final right pixel mismatch: got {fr:?}, expected ~[191,0,128,255]"));
            }
            Ok(fix.metrics_crc(crate::crc::crc32(&final_px), "6-layout transition chain verified"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(gfx_pipe, None);
            dev.destroy_pipeline_layout(gfx_layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(mod_set);
        fix.free_desc_set(read_set);
        mod_pipe.destroy(dev);
        read_pipe.destroy(dev);
        fix.ctx.destroy_buffer(sampled_out);
        fix.destroy_image(img);
        res
    })())
}

fn test_order_coherent_shm_host_gpu_32x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;

        let mapped = unsafe {
            dev.map_memory(buf.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("persistent map failed: {e}"))?;

        let res = (|| {
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes), (1, trace.buffer, 64)]);
            let ptr = mapped.cast::<u32>();
            let mut final_crc = 0u32;
            for cycle in 0u32..32 {
                wd.beat("shm_coherency_32x", u64::from(cycle));
                // Host writes fresh pattern to persistently mapped HOST_COHERENT memory
                for i in 0..count {
                    let v = (cycle.wrapping_mul(0x0001_0203) ^ (i as u32).wrapping_mul(7))
                        ^ 0xA5A5_5A5A;
                    // SAFETY: Mapped range covers `count` u32s; GPU is idle between cycles.
                    unsafe { std::ptr::write_volatile(ptr.add(i), v) };
                }
                // GPU reads, increments every word by +1, writes back
                fix.run_oneshot(|dev, cb| {
                    cmd_mem_barrier(
                        dev,
                        cb,
                        vk::PipelineStageFlags::HOST,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::HOST_WRITE,
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    );
                    cmd_inplace_affine(fix, cb, set, count as u32, 1, 1, 0, u32::MAX, 0);
                    cmd_mem_barrier(
                        dev,
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::HOST_READ,
                    );
                })?;
                // Host immediately reads back from the SAME persistent mapping without unmap!
                let mut snapshot = vec![0u32; count];
                for (i, slot) in snapshot.iter_mut().enumerate() {
                    let got = unsafe { std::ptr::read_volatile(ptr.add(i)) };
                    let expected = ((cycle.wrapping_mul(0x0001_0203)
                        ^ (i as u32).wrapping_mul(7))
                        ^ 0xA5A5_5A5A)
                        .wrapping_add(1);
                    if got != expected {
                        return Err(format!(
                            "COHERENT_SHM stale read at cycle={cycle} idx={i}: got 0x{got:08X}, expected 0x{expected:08X}"
                        ));
                    }
                    *slot = got;
                }
                final_crc = crc32_u32(&snapshot);
            }
            Ok(fix.metrics_crc(final_crc, "32 cycles persistent HOST_COHERENT zero stale reads"))
        })();

        unsafe { dev.unmap_memory(buf.memory) };
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_order_coherent_shm_pingpong_16x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 512usize;
        let bytes = (count * 4) as u64;
        let a = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let b = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set_ab = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;
        let set_ba = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;
        let ptr_a = unsafe { dev.map_memory(a.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
            .map_err(|e| format!("map A: {e}"))?;
        let ptr_b = unsafe { dev.map_memory(b.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
            .map_err(|e| format!("map B: {e}"))?;

        let res = (|| {
            fix.update_desc_ssbos(set_ab, &[(0, a.buffer, bytes), (1, b.buffer, bytes)]);
            fix.update_desc_ssbos(set_ba, &[(0, b.buffer, bytes), (1, a.buffer, bytes)]);
            let pa = ptr_a.cast::<u32>();
            let pb = ptr_b.cast::<u32>();
            for iter in 0u32..16 {
                wd.beat("shm_pingpong_16x", u64::from(iter));
                for i in 0..count {
                    unsafe { std::ptr::write_volatile(pa.add(i), iter * 1000 + i as u32) };
                }
                // A -> B: b = a * 3 + 5
                fix.run_oneshot(|dev, cb| {
                    let pc: [u32; 4] = [count as u32, 3, 5, 0];
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                        dev.cmd_bind_descriptor_sets(
                            cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout,
                            0, &[set_ab], &[],
                        );
                        dev.cmd_push_constants(
                            cb, fix.affine_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                            0, bytemuck::cast_slice(&pc),
                        );
                        dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                    }
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                    );
                })?;
                // Host checks B, adds +10 to B in place
                for i in 0..count {
                    let exp_b = (iter * 1000 + i as u32).wrapping_mul(3).wrapping_add(5);
                    let got_b = unsafe { std::ptr::read_volatile(pb.add(i)) };
                    if got_b != exp_b {
                        return Err(format!("pingpong iter {iter} A->B[{i}]: got {got_b}, exp {exp_b}"));
                    }
                    unsafe { std::ptr::write_volatile(pb.add(i), got_b.wrapping_add(10)) };
                }
                // B -> A: a = b * 2 + 1
                fix.run_oneshot(|dev, cb| {
                    let pc: [u32; 4] = [count as u32, 2, 1, 0];
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                        dev.cmd_bind_descriptor_sets(
                            cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout,
                            0, &[set_ba], &[],
                        );
                        dev.cmd_push_constants(
                            cb, fix.affine_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                            0, bytemuck::cast_slice(&pc),
                        );
                        dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                    }
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                    );
                })?;
                for i in 0..count {
                    let exp_a = ((iter * 1000 + i as u32).wrapping_mul(3).wrapping_add(15))
                        .wrapping_mul(2)
                        .wrapping_add(1);
                    let got_a = unsafe { std::ptr::read_volatile(pa.add(i)) };
                    if got_a != exp_a {
                        return Err(format!("pingpong iter {iter} B->A[{i}]: got {got_a}, exp {exp_a}"));
                    }
                }
            }
            Ok(fix.metrics("16x dual persistent-mapped SHM ping-pong verified"))
        })();

        unsafe {
            dev.unmap_memory(b.memory);
            dev.unmap_memory(a.memory);
        }
        fix.free_desc_set(set_ba);
        fix.free_desc_set(set_ab);
        fix.ctx.destroy_buffer(b);
        fix.ctx.destroy_buffer(a);
        res
    })())
}

fn test_order_transfer_compute_transfer_chain(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_tct_chain", 0);
    finish(fix, (|| {
        let count = 2048usize;
        let bytes = (count * 4) as u64;
        let host_in = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let dev_buf = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let host_out = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;

        let res = (|| {
            let mut expected = vec![0u32; count];
            fill_prng_u32(&mut expected, 0x7C7C_0008);
            fix.ctx.write_buffer_u32(&host_in, &expected)?;
            fix.update_desc_ssbos(set, &[(0, dev_buf.buffer, bytes), (1, trace.buffer, 64)]);

            fix.run_oneshot(|dev, cb| {
                let reg = [vk::BufferCopy::default().size(bytes)];
                unsafe { dev.cmd_copy_buffer(cb, host_in.buffer, dev_buf.buffer, &reg) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
                for step in 1u32..=8 {
                    cmd_inplace_affine(fix, cb, set, count as u32, 3, step, 0, u32::MAX, 0);
                    if step < 8 {
                        cmd_mem_barrier(
                            dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        );
                    }
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::TRANSFER_READ,
                );
                unsafe { dev.cmd_copy_buffer(cb, dev_buf.buffer, host_out.buffer, &reg) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            for step in 1u32..=8 {
                for v in &mut expected {
                    *v = v.wrapping_mul(3).wrapping_add(step);
                }
            }
            let got = fix.ctx.read_buffer_u32(&host_out, count)?;
            if got != expected {
                return Err("transfer -> 8x compute -> transfer chain mismatch".into());
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "transfer->8x compute->transfer exact"))
        })();

        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(host_out);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(dev_buf);
        fix.ctx.destroy_buffer(host_in);
        res
    })())
}

fn test_order_depth_write_to_shader_read(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_depth_to_read", 0);
    if !fix.format_supports(
        vk::Format::D32_SFLOAT,
        vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE,
    ) {
        return CaseOutcome::Skip("D32_SFLOAT sampled+depth attachment unsupported".into());
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col_img = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ))?;
        let depth_img = fix.create_image(&ImageSpec::depth_2d(
            vk::Format::D32_SFLOAT,
            w,
            h,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        ))?;
        let out_buf = fix.ctx.create_buffer(
            u64::from(w * h * 4),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let sampler = unsafe { dev.create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(|e| format!("sampler: {e}"))?;
        let rp = fix.create_render_pass_color_depth(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::D32_SFLOAT,
            vk::AttachmentLoadOp::DONT_CARE,
        )?;
        let fb = fix.create_framebuffer(rp, &[col_img.view, depth_img.view], w, h)?;
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        gcfg.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        let (gfx_layout, gfx_pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;
        let comp_pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_READ_SAMPLED_IMG_SPV,
            &[
                (0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            16,
            None,
            vk::PipelineCache::null(),
        )?;
        let desc_set = fix.alloc_desc_set(comp_pipe.desc_layout)?;

        let res = (|| {
            let si = [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(depth_img.view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
            let bi = [vk::DescriptorBufferInfo::default()
                .buffer(out_buf.buffer)
                .offset(0)
                .range(u64::from(w * h * 4))];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&si),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&bi),
            ];
            unsafe { dev.update_descriptor_sets(&writes, &[]) };

            fix.run_oneshot(|dev, cb| {
                let clears = [
                    vk::ClearValue {
                        color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
                    },
                    vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
                    },
                ];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clears);
                // Draw quad in center [-0.5..0.5] at z = 0.25
                let pc_gfx: [f32; 12] = [
                    -0.5, -0.5, 0.5, 0.5,
                    0.25, 0.0, 0.0, 0.0,
                    1.0, 1.0, 1.0, 1.0,
                ];
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gfx_pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_push_constants(
                        cb, gfx_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_gfx),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
                cmd_img_barrier(
                    dev, cb, depth_img.image, vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    0, 1, 0, 1,
                );
                let pc_comp: [u32; 4] = [w, h, 1, 0]; // mode=1 -> floatBitsToUint(c.r)
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, comp_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, comp_pipe.pipe_layout,
                        0, &[desc_set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, comp_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc_comp),
                    );
                    dev.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;

            let got = fix.ctx.read_buffer_u32(&out_buf, (w * h) as usize)?;
            let corner = f32::from_bits(got[w as usize + 1]);
            let center = f32::from_bits(got[16 * w as usize + 16]);
            if (corner - 1.0).abs() > 0.01 || (center - 0.25).abs() > 0.01 {
                return Err(format!("depth readback mismatch: corner={corner} (exp 1.0), center={center} (exp 0.25)"));
            }
            Ok(fix.metrics(format!("depth corner={corner:.3}, center={center:.3}")))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(gfx_pipe, None);
            dev.destroy_pipeline_layout(gfx_layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(desc_set);
        comp_pipe.destroy(dev);
        fix.ctx.destroy_buffer(out_buf);
        fix.destroy_image(depth_img);
        fix.destroy_image(col_img);
        res
    })())
}

fn test_order_ubo_update_between_draws(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("order_ubo_update", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 16u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let ubo = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_b),
                None,
            )
        }
        .map_err(|e| format!("dsl: {e}"))?;
        let desc_set = fix.alloc_desc_set(dsl)?;
        let rp_clear = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM,
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        )?;
        let rp_load = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM,
            vk::AttachmentLoadOp::LOAD,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb1 = fix.create_framebuffer(rp_clear, &[rt.view], w, h)?;
        let fb2 = fix.create_framebuffer(rp_load, &[rt.view], w, h)?;
        let set_layouts = [dsl];
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_UBO_COLOR_SPV, rp_clear);
        gcfg.set_layouts = &set_layouts;
        gcfg.push_const_size = 32;
        let (gfx_layout, gfx_pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            let bi = [vk::DescriptorBufferInfo::default()
                .buffer(ubo.buffer)
                .offset(0)
                .range(32)];
            let wr = [vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&bi)];
            unsafe { dev.update_descriptor_sets(&wr, &[]) };

            let ubo_red: [f32; 8] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
            let ubo_blue: [f32; 8] = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

            fix.run_oneshot(|dev, cb| {
                // Update UBO -> RED, draw left half
                unsafe { dev.cmd_update_buffer(cb, ubo.buffer, 0, bytemuck::cast_slice(&ubo_red)) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::UNIFORM_READ,
                );
                let clear = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb1 = vk::RenderPassBeginInfo::default()
                    .render_pass(rp_clear)
                    .framebuffer(fb1)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clear);
                let pc_left: [f32; 8] = [-1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb1, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gfx_pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::GRAPHICS, gfx_layout, 0, &[desc_set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, gfx_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_left),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
                // WAR barrier before updating UBO -> BLUE!
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::FRAGMENT_SHADER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::UNIFORM_READ, vk::AccessFlags::TRANSFER_WRITE,
                );
                unsafe { dev.cmd_update_buffer(cb, ubo.buffer, 0, bytemuck::cast_slice(&ubo_blue)) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::UNIFORM_READ,
                );
                let rpb2 = vk::RenderPassBeginInfo::default()
                    .render_pass(rp_load)
                    .framebuffer(fb2)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    });
                let pc_right: [f32; 8] = [0.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb2, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gfx_pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::GRAPHICS, gfx_layout, 0, &[desc_set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, gfx_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_right),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let left = &px[(8 * w as usize + 6) * 4..(8 * w as usize + 6) * 4 + 4];
            let right = &px[(8 * w as usize + 24) * 4..(8 * w as usize + 24) * 4 + 4];
            if left[0] < 250 || left[2] > 5 || right[2] < 250 || right[0] > 5 {
                return Err(format!("UBO update ordering failed: left={left:?} (exp red), right={right:?} (exp blue)"));
            }
            Ok(fix.metrics_crc(crate::crc::crc32(&px), "cmd_update_buffer UBO between draws exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(gfx_pipe, None);
            dev.destroy_pipeline_layout(gfx_layout, None);
            dev.destroy_framebuffer(fb2, None);
            dev.destroy_framebuffer(fb1, None);
            dev.destroy_render_pass(rp_load, None);
            dev.destroy_render_pass(rp_clear, None);
        }
        fix.free_desc_set(desc_set);
        unsafe { dev.destroy_descriptor_set_layout(dsl, None) };
        fix.ctx.destroy_buffer(ubo);
        fix.destroy_image(rt);
        res
    })())
}

// ---------------------------------------------------------------------------
// 37..40: Concurrency & Idle Sync
// ---------------------------------------------------------------------------

fn test_sync_parallel_4thread_cmd_record(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("parallel_4t_record", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let slice_u32s = 512usize;
        let slice_bytes = (slice_u32s * 4) as u64;
        let total_bytes = slice_bytes * 4;
        let buf = fix.ctx.create_buffer(
            total_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            let init: Vec<u32> = (0..(slice_u32s * 4) as u32).map(|i| i + 1).collect();
            fix.ctx.write_buffer_u32(&buf, &init)?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, total_bytes), (1, trace.buffer, 64)]);

            let recorded: Result<Vec<(vk::CommandPool, vk::CommandBuffer)>, String> =
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(4);
                    for tid in 0u32..4 {
                        handles.push(s.spawn(move || -> Result<(vk::CommandPool, vk::CommandBuffer), String> {
                            let pci = vk::CommandPoolCreateInfo::default()
                                .queue_family_index(fix.ctx.info.queue_family_index);
                            let pool = unsafe { dev.create_command_pool(&pci, None) }
                                .map_err(|e| format!("t{tid} pool: {e}"))?;
                            let ai = vk::CommandBufferAllocateInfo::default()
                                .command_pool(pool)
                                .level(vk::CommandBufferLevel::PRIMARY)
                                .command_buffer_count(1);
                            let cb = match unsafe { dev.allocate_command_buffers(&ai) } {
                                Ok(v) => v[0],
                                Err(e) => {
                                    unsafe { dev.destroy_command_pool(pool, None) };
                                    return Err(format!("t{tid} alloc cb: {e}"));
                                }
                            };
                            let begin = vk::CommandBufferBeginInfo::default()
                                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                            unsafe {
                                dev.begin_command_buffer(cb, &begin)
                                    .map_err(|e| format!("t{tid} begin: {e}"))?;
                            }
                            cmd_inplace_affine(
                                fix,
                                cb,
                                set,
                                slice_u32s as u32,
                                tid + 2,
                                (tid + 1) * 100,
                                tid * slice_u32s as u32,
                                u32::MAX,
                                0,
                            );
                            cmd_mem_barrier(
                                dev,
                                cb,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::HOST,
                                vk::AccessFlags::SHADER_WRITE,
                                vk::AccessFlags::HOST_READ,
                            );
                            unsafe {
                                dev.end_command_buffer(cb)
                                    .map_err(|e| format!("t{tid} end: {e}"))?;
                            }
                            Ok((pool, cb))
                        }));
                    }
                    let mut out = Vec::with_capacity(4);
                    for h in handles {
                        out.push(h.join().map_err(|_| "worker thread panicked".to_string())??);
                    }
                    Ok(out)
                });
            let pairs = recorded?;
            let cbs: Vec<vk::CommandBuffer> = pairs.iter().map(|&(_, cb)| cb).collect();
            let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let submit_res = unsafe {
                dev.queue_submit(fix.ctx.queue, &sub, fence)
                    .map_err(|e| format!("submit 4-thread cbs: {e}"))
                    .and_then(|()| {
                        dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                            .map_err(|e| format!("wait 4-thread cbs: {e}"))
                    })
            };
            for (pool, _) in pairs {
                unsafe { dev.destroy_command_pool(pool, None) };
            }
            submit_res?;

            let got = fix.ctx.read_buffer_u32(&buf, slice_u32s * 4)?;
            for tid in 0..4usize {
                for j in 0..slice_u32s {
                    let idx = tid * slice_u32s + j;
                    let exp = (idx as u32 + 1)
                        .wrapping_mul(tid as u32 + 2)
                        .wrapping_add((tid as u32 + 1) * 100);
                    if got[idx] != exp {
                        return Err(format!("4-thread slice {tid}[{j}]: got {}, exp {exp}", got[idx]));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "4-thread parallel cmd recording -> 1 submit exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_sync_parallel_4thread_serialized_submit(
    fix: &VkFixture,
    wd: &WatchdogHandle,
) -> CaseOutcome {
    wd.beat("parallel_4t_submit", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let queue_lock = Mutex::new(());
        let res: Result<(), String> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(4);
            for tid in 0u32..4 {
                let q_lock = &queue_lock;
                handles.push(s.spawn(move || -> Result<(), String> {
                    let pci = vk::CommandPoolCreateInfo::default()
                        .queue_family_index(fix.ctx.info.queue_family_index)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
                    let pool = unsafe { dev.create_command_pool(&pci, None) }
                        .map_err(|e| format!("t{tid} pool: {e}"))?;
                    let buf = fix.ctx.create_buffer(
                        256,
                        vk::BufferUsageFlags::TRANSFER_DST,
                        fix.host_coherent_flags(),
                    )?;
                    let ai = vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1);
                    let cb = unsafe { dev.allocate_command_buffers(&ai) }
                        .map_err(|e| format!("t{tid} cb: {e}"))?[0];
                    let fence = fix.ctx.create_fence(false)?;

                    let run = (|| -> Result<(), String> {
                        let begin = vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                        for iter in 0u32..8 {
                            let pat = (tid << 24) | (iter << 8) | 0x5A;
                            unsafe {
                                dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                                    .map_err(|e| format!("t{tid} reset cb: {e}"))?;
                                dev.begin_command_buffer(cb, &begin)
                                    .map_err(|e| format!("t{tid} begin: {e}"))?;
                                dev.cmd_fill_buffer(cb, buf.buffer, 0, 256, pat);
                                cmd_mem_barrier(
                                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                                );
                                dev.end_command_buffer(cb)
                                    .map_err(|e| format!("t{tid} end: {e}"))?;
                                {
                                    let _g = q_lock.lock();
                                    let cb_arr = [cb];
                                    let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                                    dev.queue_submit(fix.ctx.queue, &sub, fence)
                                        .map_err(|e| format!("t{tid} submit {iter}: {e}"))?;
                                }
                                dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                                    .map_err(|e| format!("t{tid} wait {iter}: {e}"))?;
                                dev.reset_fences(&[fence])
                                    .map_err(|e| format!("t{tid} reset fence: {e}"))?;
                            }
                            let got = fix.ctx.read_buffer_u32(&buf, 64)?;
                            if got[0] != pat || got[63] != pat {
                                return Err(format!("t{tid} iter {iter}: mismatch"));
                            }
                        }
                        Ok(())
                    })();

                    unsafe {
                        dev.destroy_fence(fence, None);
                        dev.destroy_command_pool(pool, None);
                    }
                    fix.ctx.destroy_buffer(buf);
                    run
                }));
            }
            for h in handles {
                h.join().map_err(|_| "thread panicked".to_string())??;
            }
            Ok(())
        });
        res?;
        Ok(fix.metrics("4 threads x 8 serialized submits = 32 verified"))
    })())
}

fn test_sync_queue_wait_idle_20x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let buf = fix.ctx.create_buffer(
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let res = (|| {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            for iter in 0u32..20 {
                wd.beat("queue_wait_idle", u64::from(iter));
                let pat = 0x7700_0000 | iter;
                unsafe {
                    dev.reset_command_buffer(cbs[0], vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("reset cb: {e}"))?;
                    dev.begin_command_buffer(cbs[0], &begin)
                        .map_err(|e| format!("begin: {e}"))?;
                    dev.cmd_fill_buffer(cbs[0], buf.buffer, 0, 256, pat);
                    cmd_mem_barrier(
                        dev, cbs[0], vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                    );
                    dev.end_command_buffer(cbs[0])
                        .map_err(|e| format!("end: {e}"))?;
                    let cb_arr = [cbs[0]];
                    let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                    dev.queue_submit(fix.ctx.queue, &sub, vk::Fence::null())
                        .map_err(|e| format!("submit {iter}: {e}"))?;
                    dev.queue_wait_idle(fix.ctx.queue)
                        .map_err(|e| format!("vkQueueWaitIdle {iter}: {e}"))?;
                }
                let got = fix.ctx.read_buffer_u32(&buf, 64)?;
                if got[0] != pat {
                    return Err(format!("queue_wait_idle iter {iter}: mismatch"));
                }
            }
            Ok(fix.metrics("20x vkQueueWaitIdle verified"))
        })();
        unsafe { dev.free_command_buffers(fix.ctx.cmd_pool, &cbs) };
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_sync_device_wait_idle_10x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let buf = fix.ctx.create_buffer(
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let res = (|| {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            for iter in 0u32..10 {
                wd.beat("device_wait_idle", u64::from(iter));
                let pat = 0x8800_0000 | iter;
                unsafe {
                    dev.reset_command_buffer(cbs[0], vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("reset cb: {e}"))?;
                    dev.begin_command_buffer(cbs[0], &begin)
                        .map_err(|e| format!("begin: {e}"))?;
                    dev.cmd_fill_buffer(cbs[0], buf.buffer, 0, 256, pat);
                    cmd_mem_barrier(
                        dev, cbs[0], vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                    );
                    dev.end_command_buffer(cbs[0])
                        .map_err(|e| format!("end: {e}"))?;
                    let cb_arr = [cbs[0]];
                    let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                    dev.queue_submit(fix.ctx.queue, &sub, vk::Fence::null())
                        .map_err(|e| format!("submit {iter}: {e}"))?;
                    dev.device_wait_idle()
                        .map_err(|e| format!("vkDeviceWaitIdle {iter}: {e}"))?;
                }
                let got = fix.ctx.read_buffer_u32(&buf, 64)?;
                if got[0] != pat {
                    return Err(format!("device_wait_idle iter {iter}: mismatch"));
                }
            }
            Ok(fix.metrics("10x vkDeviceWaitIdle verified"))
        })();
        unsafe { dev.free_command_buffers(fix.ctx.cmd_pool, &cbs) };
        fix.ctx.destroy_buffer(buf);
        res
    })())
}
