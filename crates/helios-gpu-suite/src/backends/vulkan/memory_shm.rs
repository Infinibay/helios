//! Vulkan Memory, COHERENT_SHM, HostShadow, Buffer Ops & BDA deep tests (34 tests: `vk_mem_*`).

use crate::backends::vulkan::fixture::{
    align_up, build_compute_pipeline, cmd_img_barrier, cmd_mem_barrier, fill_prng_bytes,
    fill_prng_u32, VkFixture, ONE_MIB,
};
use crate::backends::vulkan::spirv;
use crate::backends::vulkan::sync_ordering::FixtureCaseFn;
use crate::backends::CaseOutcome;
use crate::crc::{crc32, crc32_u32, crc32_update};
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use ash::vk;
use std::slice;
use std::time::Instant;

pub const CASES: &[(&str, FixtureCaseFn)] = &[
    // Size matrix (10)
    ("vk_mem_size_4b", test_mem_size_4b),
    ("vk_mem_size_16b", test_mem_size_16b),
    ("vk_mem_size_256b", test_mem_size_256b),
    ("vk_mem_size_4kb", test_mem_size_4kb),
    ("vk_mem_size_64kb", test_mem_size_64kb),
    ("vk_mem_size_1mb", test_mem_size_1mb),
    ("vk_mem_size_4mb", test_mem_size_4mb),
    ("vk_mem_size_16mb", test_mem_size_16mb),
    ("vk_mem_size_64mb", test_mem_size_64mb),
    ("vk_mem_size_140mb", test_mem_size_140mb),
    // Suballocation & aliasing (3)
    ("vk_mem_suballoc_8_buffers", test_mem_suballoc_8_buffers),
    ("vk_mem_aliased_2_buffers", test_mem_aliased_2_buffers),
    ("vk_mem_suballoc_buffer_and_image", test_mem_suballoc_buffer_and_image),
    // HostShadow & coherency (4)
    ("vk_mem_hostshadow_sparse_dirty_pages", test_mem_hostshadow_sparse_dirty_pages),
    ("vk_mem_hostshadow_partial_map_offsets", test_mem_hostshadow_partial_map_offsets),
    ("vk_mem_non_coherent_flush_invalidate", test_mem_non_coherent_flush_invalidate),
    ("vk_mem_persistent_map_partial_updates", test_mem_persistent_map_partial_updates),
    // Device-local & staging (3)
    ("vk_mem_device_local_roundtrip_16mb", test_mem_device_local_roundtrip_16mb),
    ("vk_mem_large_burst_upload_8mb_x8", test_mem_large_burst_upload_8mb_x8),
    ("vk_mem_device_local_compute_roundtrip", test_mem_device_local_compute_roundtrip),
    // Transfer commands (9)
    ("vk_mem_cmd_fill_buffer_4_patterns", test_mem_cmd_fill_buffer_4_patterns),
    ("vk_mem_cmd_fill_buffer_subrange", test_mem_cmd_fill_buffer_subrange),
    ("vk_mem_cmd_update_buffer_4b", test_mem_cmd_update_buffer_4b),
    ("vk_mem_cmd_update_buffer_64b", test_mem_cmd_update_buffer_64b),
    ("vk_mem_cmd_update_buffer_4kb", test_mem_cmd_update_buffer_4kb),
    ("vk_mem_cmd_update_buffer_64kb", test_mem_cmd_update_buffer_64kb),
    ("vk_mem_cmd_copy_buffer_16_regions", test_mem_cmd_copy_buffer_16_regions),
    ("vk_mem_cmd_copy_buffer_unaligned_offsets", test_mem_cmd_copy_buffer_unaligned_offsets),
    ("vk_mem_cmd_copy_buffer_overlap_safe_chain", test_mem_cmd_copy_buffer_overlap_safe_chain),
    // BDA & Churn & Page boundaries (5)
    ("vk_mem_bda_pointer_arithmetic", test_mem_bda_pointer_arithmetic),
    ("vk_mem_bda_double_indirection", test_mem_bda_double_indirection),
    ("vk_mem_alloc_free_churn_300x", test_mem_alloc_free_churn_300x),
    ("vk_mem_buffer_create_destroy_300x", test_mem_buffer_create_destroy_300x),
    ("vk_mem_zero_copy_readback_boundary_4k", test_mem_zero_copy_readback_boundary_4k),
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

// ---------------------------------------------------------------------------
// 1..10: Size Matrix (4B .. 140MB)
// ---------------------------------------------------------------------------

/// Fill a mapped `HOST_VISIBLE` upload buffer in cached 2 MiB CPU RAM chunks (pure write-only
/// streaming into WC/coherent memory — NEVER reading back `src`!) while computing its exact CRC32.
fn fill_and_crc_upload_buffer(
    dev: &ash::Device,
    mem: vk::DeviceMemory,
    size: usize,
    seed: u64,
    label: &str,
    wd: &WatchdogHandle,
) -> Result<u32, String> {
    const CHUNK: usize = 2 * ONE_MIB;
    let ptr = unsafe { dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
        .map_err(|e| format!("map src ({label}): {e}"))?;
    let mut scratch = vec![0u8; size.min(CHUNK)];
    let mut running_crc = 0u32;
    let mut offset = 0usize;
    let mut chunk_idx = 0u64;
    while offset < size {
        let len = (size - offset).min(CHUNK);
        let slice_mut = &mut scratch[..len];
        fill_prng_bytes(slice_mut, seed.wrapping_add(chunk_idx.wrapping_mul(0x9E37_79B9)));
        running_crc = crc32_update(running_crc, slice_mut);
        // SAFETY: `ptr + offset..+len` lies inside mapped memory (`size`).
        unsafe {
            std::ptr::copy_nonoverlapping(slice_mut.as_ptr(), ptr.cast::<u8>().add(offset), len);
        }
        offset += len;
        chunk_idx += 1;
        if chunk_idx.is_multiple_of(4) {
            wd.beat("mem_fill_chunk", chunk_idx);
        }
    }
    unsafe { dev.unmap_memory(mem) };
    Ok(running_crc)
}

/// Compute CRC32 of a mapped readback buffer in 2 MiB chunks with watchdog heartbeats.
/// Uses direct slicing when `is_cached == true`, or vectorized memcpy-to-cached-scratch when
/// `is_cached == false` (avoiding catastrophic byte-by-byte uncached WC reads).
fn crc_readback_buffer(
    dev: &ash::Device,
    mem: vk::DeviceMemory,
    size: usize,
    is_cached: bool,
    label: &str,
    wd: &WatchdogHandle,
) -> Result<u32, String> {
    const CHUNK: usize = 2 * ONE_MIB;
    let ptr = unsafe { dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
        .map_err(|e| format!("map dst ({label}): {e}"))?;
    let mut running_crc = 0u32;
    let mut offset = 0usize;
    let mut chunk_idx = 0u64;
    let mut scratch = if is_cached {
        Vec::new()
    } else {
        vec![0u8; size.min(CHUNK)]
    };
    while offset < size {
        let len = (size - offset).min(CHUNK);
        if is_cached {
            let chunk = unsafe { slice::from_raw_parts(ptr.cast::<u8>().add(offset), len) };
            running_crc = crc32_update(running_crc, chunk);
        } else {
            // Vectorized 64-byte/AVX memcpy out of WC memory into L2 cache before CRC32!
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ptr.cast::<u8>().add(offset),
                    scratch.as_mut_ptr(),
                    len,
                );
            }
            running_crc = crc32_update(running_crc, &scratch[..len]);
        }
        offset += len;
        chunk_idx += 1;
        if chunk_idx.is_multiple_of(4) {
            wd.beat("mem_verify_chunk", chunk_idx);
        }
    }
    unsafe { dev.unmap_memory(mem) };
    Ok(running_crc)
}

fn run_size_copy_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    size: usize,
    seed: u64,
    label: &str,
) -> CaseOutcome {
    wd.beat("mem_size_alloc", size as u64);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let src = fix.ctx.create_buffer(
            size as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let (dst, dst_cached) = match fix
            .ctx
            .create_readback_buffer(size as u64, vk::BufferUsageFlags::TRANSFER_DST)
        {
            Ok(b) => b,
            Err(e) => {
                fix.ctx.destroy_buffer(src);
                return Err(e);
            }
        };

        let res = (|| {
            wd.beat("mem_size_fill", size as u64);
            let t0 = Instant::now();
            let expected_crc = fill_and_crc_upload_buffer(dev, src.memory, size, seed, label, wd)?;

            wd.beat("mem_size_gpu_copy", size as u64);
            fix.run_oneshot(|dev, cb| {
                let reg = [vk::BufferCopy::default().size(size as u64)];
                unsafe { dev.cmd_copy_buffer(cb, src.buffer, dst.buffer, &reg) };
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;

            wd.beat("mem_size_verify", size as u64);
            let actual_crc = crc_readback_buffer(dev, dst.memory, size, dst_cached, label, wd)?;

            if actual_crc != expected_crc {
                return Err(format!(
                    "{label} CRC mismatch: got 0x{actual_crc:08X}, expected 0x{expected_crc:08X}"
                ));
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            Ok(fix.metrics_crc(
                actual_crc,
                format!("{label} copy verified ({elapsed_ms:.1} ms, cached_rb={dst_cached})"),
            ))
        })();

        // Immediately free buffers (crucial for 64 MiB and 140 MiB!)
        fix.ctx.destroy_buffer(dst);
        fix.ctx.destroy_buffer(src);
        res
    })())
}

fn test_mem_size_4b(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_size_copy_test(fix, wd, 4, 0x0004_1001, "4B")
}
fn test_mem_size_16b(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_size_copy_test(fix, wd, 16, 0x0010_1002, "16B")
}
fn test_mem_size_256b(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_size_copy_test(fix, wd, 256, 0x0100_1003, "256B")
}
fn test_mem_size_4kb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_size_copy_test(fix, wd, 4 * 1024, 0x1000_1004, "4KB")
}
fn test_mem_size_64kb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_size_copy_test(fix, wd, 64 * 1024, 0x0001_0000_1005, "64KB")
}
fn test_mem_size_1mb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_size_copy_test(fix, wd, ONE_MIB, 0x0010_0000_1006, "1MB")
}
fn test_mem_size_4mb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_size_copy_test(fix, wd, 4 * ONE_MIB, 0x0040_0000_1007, "4MB")
}
fn test_mem_size_16mb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_size_copy_test(fix, wd, 16 * ONE_MIB, 0x0100_0000_1008, "16MB")
}
fn test_mem_size_64mb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_size_copy_test(fix, wd, 64 * ONE_MIB, 0x0400_0000_1009, "64MB")
}
fn test_mem_size_140mb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    // >128 MiB super-slab boundary; src+dst = 280 MiB peak, freed immediately!
    run_size_copy_test(fix, wd, 140 * ONE_MIB, 0x08C0_0000_100A, "140MB")
}

// ---------------------------------------------------------------------------
// 11..13: Suballocation & Aliasing
// ---------------------------------------------------------------------------

fn test_mem_suballoc_8_buffers(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("mem_suballoc_8", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let bci = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut bufs = Vec::with_capacity(8);
        for _ in 0..8 {
            let b = unsafe { dev.create_buffer(&bci, None) }
                .map_err(|e| format!("create_buffer: {e}"))?;
            bufs.push(b);
        }
        let req = unsafe { dev.get_buffer_memory_requirements(bufs[0]) };
        let stride = align_up(req.size.max(4096), req.alignment.max(256));
        let total = stride * 8;
        let mem_type = fix.ctx.find_memory_type(req.memory_type_bits, fix.host_coherent_flags())?;
        let mai = vk::MemoryAllocateInfo::default()
            .allocation_size(total)
            .memory_type_index(mem_type);
        let mem = unsafe { dev.allocate_memory(&mai, None) }
            .map_err(|e| format!("allocate_memory: {e}"))?;

        let res = (|| {
            for (i, &b) in bufs.iter().enumerate() {
                unsafe { dev.bind_buffer_memory(b, mem, stride * i as u64) }
                    .map_err(|e| format!("bind {i}: {e}"))?;
            }
            fix.run_oneshot(|dev, cb| {
                for (i, &b) in bufs.iter().enumerate() {
                    let pat = 0x50B0_0000 | ((i as u32 + 1) * 0x1111);
                    unsafe { dev.cmd_fill_buffer(cb, b, 0, 4096, pat) };
                }
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;

            let ptr = unsafe { dev.map_memory(mem, 0, total, vk::MemoryMapFlags::empty()) }
                .map_err(|e| format!("map: {e}"))?;
            let raw = unsafe { slice::from_raw_parts(ptr.cast::<u8>(), total as usize) };
            for i in 0..8usize {
                let pat = 0x50B0_0000 | ((i as u32 + 1) * 0x1111);
                let off = (stride * i as u64) as usize;
                let sl = &raw[off..off + 4096];
                for chunk in sl.as_chunks::<4>().0 {
                    if u32::from_le_bytes(*chunk) != pat {
                        unsafe { dev.unmap_memory(mem) };
                        return Err(format!("suballoc buffer {i} cross-talk detected!"));
                    }
                }
            }
            let c = crc32(raw);
            unsafe { dev.unmap_memory(mem) };
            Ok(fix.metrics_crc(c, format!("8 suballocated buffers (stride={stride}B) zero cross-talk")))
        })();

        for b in bufs {
            unsafe { dev.destroy_buffer(b, None) };
        }
        unsafe { dev.free_memory(mem, None) };
        res
    })())
}

fn test_mem_aliased_2_buffers(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("mem_aliased_2", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let bytes = 8192u64;
        let bci = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(
                vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf_a = unsafe { dev.create_buffer(&bci, None) }
            .map_err(|e| format!("buf_a: {e}"))?;
        let buf_b = unsafe { dev.create_buffer(&bci, None) }
            .map_err(|e| format!("buf_b: {e}"))?;
        let req = unsafe { dev.get_buffer_memory_requirements(buf_a) };
        let mem_type = fix.ctx.find_memory_type(req.memory_type_bits, fix.host_coherent_flags())?;
        let mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
        }
        .map_err(|e| format!("alloc: {e}"))?;
        let readback = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            // Bind BOTH buf_a and buf_b at offset 0 of the SAME VkDeviceMemory!
            unsafe {
                dev.bind_buffer_memory(buf_a, mem, 0)
                    .map_err(|e| format!("bind A: {e}"))?;
                dev.bind_buffer_memory(buf_b, mem, 0)
                    .map_err(|e| format!("bind B: {e}"))?;
            }
            // Write via A, barrier, copy from B -> readback!
            fix.run_oneshot(|dev, cb| {
                unsafe { dev.cmd_fill_buffer(cb, buf_a, 0, bytes, 0xA11A_5ED1) };
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                );
                let reg = [vk::BufferCopy::default().size(bytes)];
                unsafe { dev.cmd_copy_buffer(cb, buf_b, readback.buffer, &reg) };
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;
            let got1 = fix.ctx.read_buffer_u32(&readback, (bytes / 4) as usize)?;
            if got1.iter().any(|&v| v != 0xA11A_5ED1) {
                return Err("aliased A->B read failed".into());
            }
            // Now overwrite via B, read via A!
            fix.run_oneshot(|dev, cb| {
                unsafe { dev.cmd_fill_buffer(cb, buf_b, 0, bytes, 0xB22B_5ED2) };
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                );
                let reg = [vk::BufferCopy::default().size(bytes)];
                unsafe { dev.cmd_copy_buffer(cb, buf_a, readback.buffer, &reg) };
                cmd_mem_barrier(
                    dev,
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::HOST_READ,
                );
            })?;
            let got2 = fix.ctx.read_buffer_u32(&readback, (bytes / 4) as usize)?;
            if got2.iter().any(|&v| v != 0xB22B_5ED2) {
                return Err("aliased B->A read failed".into());
            }
            Ok(fix.metrics_crc(crc32_u32(&got2), "2 aliased buffers A<->B verified"))
        })();

        fix.ctx.destroy_buffer(readback);
        unsafe {
            dev.destroy_buffer(buf_b, None);
            dev.destroy_buffer(buf_a, None);
            dev.free_memory(mem, None);
        }
        res
    })())
}

fn test_mem_suballoc_buffer_and_image(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("mem_suballoc_buf_img", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let bci = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = unsafe { dev.create_buffer(&bci, None) }
            .map_err(|e| format!("create_buffer: {e}"))?;
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: 16, height: 16, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let img = unsafe { dev.create_image(&ici, None) }
            .map_err(|e| format!("create_image: {e}"))?;
        let req_b = unsafe { dev.get_buffer_memory_requirements(buf) };
        let req_i = unsafe { dev.get_image_memory_requirements(img) };
        let gran = fix.ctx.info.limits.buffer_image_granularity.max(1);
        let img_offset = align_up(req_b.size, req_i.alignment.max(gran));
        let total = img_offset + req_i.size;
        let shared_bits = req_b.memory_type_bits & req_i.memory_type_bits;
        let mem_type = fix
            .ctx
            .find_memory_type(shared_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(total)
                    .memory_type_index(mem_type),
                None,
            )
        }
        .map_err(|e| format!("alloc: {e}"))?;
        let rb_buf = fix.ctx.create_buffer(
            4096,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let rb_img = fix.ctx.create_buffer(
            16 * 16 * 4,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            unsafe {
                dev.bind_buffer_memory(buf, mem, 0)
                    .map_err(|e| format!("bind buf: {e}"))?;
                dev.bind_image_memory(img, mem, img_offset)
                    .map_err(|e| format!("bind img: {e}"))?;
            }
            fix.run_oneshot(|dev, cb| {
                unsafe { dev.cmd_fill_buffer(cb, buf, 0, 4096, 0x1234_ABCD) };
                cmd_img_barrier(
                    dev, cb, img, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 1, 0, 1,
                );
                let clr = vk::ClearColorValue { float32: [0.0, 1.0, 0.5, 1.0] };
                let rng = [vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
                }];
                unsafe {
                    dev.cmd_clear_color_image(cb, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clr, &rng);
                }
                cmd_img_barrier(
                    dev, cb, img, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    0, 1, 0, 1,
                );
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                );
                let bcopy = [vk::BufferCopy::default().size(4096)];
                let icopy = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0, base_array_layer: 0, layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: 16, height: 16, depth: 1 })];
                unsafe {
                    dev.cmd_copy_buffer(cb, buf, rb_buf.buffer, &bcopy);
                    dev.cmd_copy_image_to_buffer(
                        cb, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb_img.buffer, &icopy,
                    );
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let gb = fix.ctx.read_buffer_u32(&rb_buf, 1024)?;
            let gi = fix.ctx.read_buffer(&rb_img, 16 * 16 * 4)?;
            if gb.iter().any(|&v| v != 0x1234_ABCD) {
                return Err("buffer corrupted by shared image memory".into());
            }
            if gi[0] != 0 || gi[1] != 255 || (gi[2] as i32 - 128).abs() > 2 || gi[3] != 255 {
                return Err(format!("image corrupted by shared buffer memory: {:?}", &gi[0..4]));
            }
            Ok(fix.metrics(format!("buffer + 2D image suballocated (img_off={img_offset}) clean")))
        })();

        fix.ctx.destroy_buffer(rb_img);
        fix.ctx.destroy_buffer(rb_buf);
        unsafe {
            dev.destroy_image(img, None);
            dev.destroy_buffer(buf, None);
            dev.free_memory(mem, None);
        }
        res
    })())
}

// ---------------------------------------------------------------------------
// 14..17: HostShadow & Coherency
// ---------------------------------------------------------------------------

fn test_mem_hostshadow_sparse_dirty_pages(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("hostshadow_sparse_1024p", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        const NUM_PAGES: usize = 1024; // 4 MiB = 1024 x 4 KiB pages
        let buf_bytes = (NUM_PAGES * 4096) as u64;
        let out_bytes = (NUM_PAGES * 4) as u64;

        let src = fix.ctx.create_buffer(
            buf_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let out_buf = fix.ctx.create_buffer(
            out_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_SPARSE_PAGE_CHECK_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            4,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;

        let res = (|| {
            // First zero the entire 4 MiB buffer cleanly, unmap, then remap and touch ONLY 1 u32 per 4KB page!
            {
                let ptr = unsafe {
                    dev.map_memory(src.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                }
                .map_err(|e| format!("map zero: {e}"))?;
                unsafe {
                    std::ptr::write_bytes(ptr.cast::<u8>(), 0, buf_bytes as usize);
                    dev.unmap_memory(src.memory);
                }
            }
            // Remap and write distinct magic word sparsely into every single 4KB page
            let mut expected = vec![0u32; NUM_PAGES];
            {
                let ptr = unsafe {
                    dev.map_memory(src.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                }
                .map_err(|e| format!("map sparse: {e}"))?;
                let words = unsafe { slice::from_raw_parts_mut(ptr.cast::<u32>(), NUM_PAGES * 1024) };
                for (p, exp) in expected.iter_mut().enumerate() {
                    let magic = 0x5A00_0001u32.wrapping_add((p as u32).wrapping_mul(0x0001_0003));
                    let word_idx = p * 1024 + (p & 63);
                    words[word_idx] = magic;
                    *exp = magic ^ (p as u32).wrapping_mul(0x9E37_79B9);
                }
                unsafe { dev.unmap_memory(src.memory) };
            }

            fix.update_desc_ssbos(set, &[(0, src.buffer, buf_bytes), (1, out_buf.buffer, out_bytes)]);
            fix.run_oneshot(|dev, cb| {
                let pc = [NUM_PAGES as u32];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, (NUM_PAGES as u32).div_ceil(256), 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;

            let got = fix.ctx.read_buffer_u32(&out_buf, NUM_PAGES)?;
            let mut missed = Vec::new();
            for p in 0..NUM_PAGES {
                if got[p] != expected[p] {
                    missed.push(p);
                    if missed.len() >= 5 {
                        break;
                    }
                }
            }
            if !missed.is_empty() {
                return Err(format!(
                    "HostShadow missed dirty 4KB pages (first indices: {missed:?}, got[{}]=0x{:08X} exp=0x{:08X})",
                    missed[0], got[missed[0]], expected[missed[0]]
                ));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "1,024 sparse 4KB dirty pages all flushed to GPU"))
        })();

        fix.free_desc_set(set);
        pipe.destroy(dev);
        fix.ctx.destroy_buffer(out_buf);
        fix.ctx.destroy_buffer(src);
        res
    })())
}

fn test_mem_hostshadow_partial_map_offsets(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("hostshadow_partial_map", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let total = 256 * 1024usize;
        let src = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let dst = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let res = (|| {
            let mut expected = vec![0u8; total];
            // Map 64 separate 4KB subranges with non-zero offsets!
            for k in 0..64usize {
                let off = k * 4096;
                fill_prng_bytes(&mut expected[off..off + 4096], 0x9A00 + k as u64);
                let ptr = unsafe {
                    dev.map_memory(src.memory, off as u64, 4096, vk::MemoryMapFlags::empty())
                }
                .map_err(|e| format!("partial map {k} off={off}: {e}"))?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        expected[off..off + 4096].as_ptr(),
                        ptr.cast::<u8>(),
                        4096,
                    );
                    dev.unmap_memory(src.memory);
                }
            }
            fix.run_oneshot(|dev, cb| {
                let reg = [vk::BufferCopy::default().size(total as u64)];
                unsafe { dev.cmd_copy_buffer(cb, src.buffer, dst.buffer, &reg) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&dst, total)?;
            let c_exp = crc32(&expected);
            let c_got = crc32(&got);
            if c_got != c_exp {
                return Err(format!("partial map CRC mismatch: got 0x{c_got:08X}, exp 0x{c_exp:08X}"));
            }
            Ok(fix.metrics_crc(c_got, "64 non-zero partial map_memory offsets exact"))
        })();
        fix.ctx.destroy_buffer(dst);
        fix.ctx.destroy_buffer(src);
        res
    })())
}

fn test_mem_non_coherent_flush_invalidate(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("mem_non_coherent", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let atom = fix.ctx.info.limits.non_coherent_atom_size.max(64);
        let count = 1024usize;
        let bytes = align_up((count * 4) as u64, atom);

        let bci = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let src_buf = unsafe { dev.create_buffer(&bci, None) }
            .map_err(|e| format!("src_buf: {e}"))?;
        let dst_buf = unsafe { dev.create_buffer(&bci, None) }
            .map_err(|e| format!("dst_buf: {e}"))?;
        let req = unsafe { dev.get_buffer_memory_requirements(src_buf) };
        let (mem_type, was_non_coherent) = match fix.ctx.find_memory_type_exact_excluding(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
            vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            Some(idx) => (idx, true),
            None => (
                fix.ctx
                    .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE)?,
                false,
            ),
        };
        let alloc_sz = align_up(req.size, atom);
        let src_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(alloc_sz)
                    .memory_type_index(mem_type),
                None,
            )
        }
        .map_err(|e| format!("alloc src: {e}"))?;
        let dst_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(alloc_sz)
                    .memory_type_index(mem_type),
                None,
            )
        }
        .map_err(|e| format!("alloc dst: {e}"))?;
        let set = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;

        let res = (|| {
            unsafe {
                dev.bind_buffer_memory(src_buf, src_mem, 0)
                    .map_err(|e| format!("bind src: {e}"))?;
                dev.bind_buffer_memory(dst_buf, dst_mem, 0)
                    .map_err(|e| format!("bind dst: {e}"))?;
            }
            let mut input = vec![0u32; count];
            fill_prng_u32(&mut input, 0x0C0C_F105);
            // Map, write, explicit flush_mapped_memory_ranges!
            let sptr = unsafe { dev.map_memory(src_mem, 0, alloc_sz, vk::MemoryMapFlags::empty()) }
                .map_err(|e| format!("map src: {e}"))?;
            unsafe {
                std::ptr::copy_nonoverlapping(input.as_ptr(), sptr.cast::<u32>(), count);
                let range = [vk::MappedMemoryRange::default()
                    .memory(src_mem)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                dev.flush_mapped_memory_ranges(&range)
                    .map_err(|e| format!("vkFlushMappedMemoryRanges: {e}"))?;
                dev.unmap_memory(src_mem);
            }

            fix.update_desc_ssbos(set, &[(0, src_buf, bytes), (1, dst_buf, bytes)]);
            fix.run_oneshot(|dev, cb| {
                let pc: [u32; 4] = [count as u32, 3, 99, 0];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout,
                        0, &[set], &[],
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

            // Map dst, explicit invalidate_mapped_memory_ranges, read!
            let dptr = unsafe { dev.map_memory(dst_mem, 0, alloc_sz, vk::MemoryMapFlags::empty()) }
                .map_err(|e| format!("map dst: {e}"))?;
            let got = unsafe {
                let range = [vk::MappedMemoryRange::default()
                    .memory(dst_mem)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                dev.invalidate_mapped_memory_ranges(&range)
                    .map_err(|e| format!("vkInvalidateMappedMemoryRanges: {e}"))?;
                let v = slice::from_raw_parts(dptr.cast::<u32>(), count).to_vec();
                dev.unmap_memory(dst_mem);
                v
            };
            let expected: Vec<u32> = input.iter().map(|&x| x.wrapping_mul(3).wrapping_add(99)).collect();
            if got != expected {
                return Err("flush/invalidate readback mismatch".into());
            }
            Ok(fix.metrics_crc(
                crc32_u32(&got),
                format!("flush+invalidate exact (non_coherent_type={was_non_coherent}, atom={atom})"),
            ))
        })();

        fix.free_desc_set(set);
        unsafe {
            dev.destroy_buffer(dst_buf, None);
            dev.destroy_buffer(src_buf, None);
            dev.free_memory(dst_mem, None);
            dev.free_memory(src_mem, None);
        }
        res
    })())
}

fn test_mem_persistent_map_partial_updates(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("mem_persist_partial", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let total = ONE_MIB;
        let src = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let dst = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let ptr = unsafe {
            dev.map_memory(src.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("map src: {e}"))?;
        let res = (|| {
            let mut expected = vec![0u8; total];
            fill_prng_bytes(&mut expected, 0x1122_3344);
            unsafe { std::ptr::copy_nonoverlapping(expected.as_ptr(), ptr.cast::<u8>(), total) };
            let mut last_crc = 0u32;
            for pass in 0..4usize {
                wd.beat("persist_partial_pass", pass as u64);
                // Update 16 scattered 4KB blocks each pass
                for blk in 0..16usize {
                    let page = (pass * 53 + blk * 15) % 256;
                    let off = page * 4096;
                    fill_prng_bytes(&mut expected[off..off + 4096], (pass as u64) << 16 | blk as u64);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            expected[off..off + 4096].as_ptr(),
                            ptr.cast::<u8>().add(off),
                            4096,
                        );
                    }
                }
                fix.run_oneshot(|dev, cb| {
                    let reg = [vk::BufferCopy::default().size(total as u64)];
                    unsafe { dev.cmd_copy_buffer(cb, src.buffer, dst.buffer, &reg) };
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                    );
                })?;
                let got = fix.ctx.read_buffer(&dst, total)?;
                let ce = crc32(&expected);
                let cg = crc32(&got);
                if cg != ce {
                    return Err(format!("pass {pass}: CRC got 0x{cg:08X} != exp 0x{ce:08X}"));
                }
                last_crc = cg;
            }
            Ok(fix.metrics_crc(last_crc, "4 passes x 16 scattered 4KB updates on persistent 1MB map"))
        })();
        unsafe { dev.unmap_memory(src.memory) };
        fix.ctx.destroy_buffer(dst);
        fix.ctx.destroy_buffer(src);
        res
    })())
}

// ---------------------------------------------------------------------------
// 18..20: Device-Local & Staging
// ---------------------------------------------------------------------------

fn test_mem_device_local_roundtrip_16mb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("devlocal_16mb", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let bytes = 16 * ONE_MIB;
        let stage_in = fix.ctx.create_buffer(
            bytes as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let dev_buf = fix.ctx.create_buffer(
            bytes as u64,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let (stage_out, rb_cached) = fix
            .ctx
            .create_readback_buffer(bytes as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
        let res = (|| {
            let exp_crc = fill_and_crc_upload_buffer(
                dev, stage_in.memory, bytes, 0xDE71_0016, "devlocal_16mb", wd,
            )?;
            fix.run_oneshot(|dev, cb| {
                let reg = [vk::BufferCopy::default().size(bytes as u64)];
                unsafe { dev.cmd_copy_buffer(cb, stage_in.buffer, dev_buf.buffer, &reg) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                );
                unsafe { dev.cmd_copy_buffer(cb, dev_buf.buffer, stage_out.buffer, &reg) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got_crc = crc_readback_buffer(
                dev, stage_out.memory, bytes, rb_cached, "devlocal_16mb", wd,
            )?;
            if got_crc != exp_crc {
                return Err(format!("16MB device-local CRC mismatch: got 0x{got_crc:08X} exp 0x{exp_crc:08X}"));
            }
            Ok(fix.metrics_crc(got_crc, format!("16 MiB Host -> DEVICE_LOCAL -> Host exact (cached_rb={rb_cached})")))
        })();
        fix.ctx.destroy_buffer(stage_out);
        fix.ctx.destroy_buffer(dev_buf);
        fix.ctx.destroy_buffer(stage_in);
        res
    })())
}

fn test_mem_large_burst_upload_8mb_x8(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let bytes = 8 * ONE_MIB;
        let stage_in = fix.ctx.create_buffer(
            bytes as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let dev_buf = fix.ctx.create_buffer(
            bytes as u64,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let (stage_out, rb_cached) = fix
            .ctx
            .create_readback_buffer(bytes as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
        let res = (|| {
            let t0 = Instant::now();
            let mut last_crc = 0u32;
            for b in 0u64..8 {
                wd.beat("burst_8mb", b);
                let exp_crc = fill_and_crc_upload_buffer(
                    dev, stage_in.memory, bytes, 0xB057_0000 + b, "burst_8mb", wd,
                )?;
                fix.run_oneshot(|dev, cb| {
                    let reg = [vk::BufferCopy::default().size(bytes as u64)];
                    unsafe { dev.cmd_copy_buffer(cb, stage_in.buffer, dev_buf.buffer, &reg) };
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    );
                    unsafe { dev.cmd_copy_buffer(cb, dev_buf.buffer, stage_out.buffer, &reg) };
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                    );
                })?;
                let got_crc = crc_readback_buffer(
                    dev, stage_out.memory, bytes, rb_cached, "burst_8mb", wd,
                )?;
                if got_crc != exp_crc {
                    return Err(format!("burst {b} CRC mismatch"));
                }
                last_crc = got_crc;
            }
            let mbps = (8.0 * 8.0) / t0.elapsed().as_secs_f64().max(1e-6);
            Ok(fix.metrics_crc(last_crc, format!("8x 8 MiB bursts ({mbps:.0} MiB/s, cached_rb={rb_cached})")))
        })();
        fix.ctx.destroy_buffer(stage_out);
        fix.ctx.destroy_buffer(dev_buf);
        fix.ctx.destroy_buffer(stage_in);
        res
    })())
}

fn test_mem_device_local_compute_roundtrip(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("devlocal_compute_4mb", 0);
    finish(fix, (|| {
        let count = ONE_MIB; // 4 MiB u32s
        let bytes = (count * 4) as u64;
        let host_in = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let dev_in = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let dev_out = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let host_out = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;

        let res = (|| {
            let mut input = vec![0u32; count];
            fill_prng_u32(&mut input, 0xC040_0004);
            fix.ctx.write_buffer_u32(&host_in, &input)?;
            fix.update_desc_ssbos(set, &[(0, dev_in.buffer, bytes), (1, dev_out.buffer, bytes)]);
            fix.run_oneshot(|dev, cb| {
                let reg = [vk::BufferCopy::default().size(bytes)];
                unsafe { dev.cmd_copy_buffer(cb, host_in.buffer, dev_in.buffer, &reg) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ,
                );
                let pc: [u32; 4] = [count as u32, 3, 42, 0];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout,
                        0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, fix.affine_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::TRANSFER_READ,
                );
                unsafe { dev.cmd_copy_buffer(cb, dev_out.buffer, host_out.buffer, &reg) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&host_out, count)?;
            for v in &mut input {
                *v = v.wrapping_mul(3).wrapping_add(42);
            }
            let ce = crc32_u32(&input);
            let cg = crc32_u32(&got);
            if cg != ce {
                return Err(format!("4MB device-local compute CRC mismatch: got 0x{cg:08X} exp 0x{ce:08X}"));
            }
            Ok(fix.metrics_crc(cg, "4 MiB DEVICE_LOCAL compute roundtrip exact"))
        })();

        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(host_out);
        fix.ctx.destroy_buffer(dev_out);
        fix.ctx.destroy_buffer(dev_in);
        fix.ctx.destroy_buffer(host_in);
        res
    })())
}

// ---------------------------------------------------------------------------
// 21..29: Transfer Commands
// ---------------------------------------------------------------------------

fn test_mem_cmd_fill_buffer_4_patterns(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("cmd_fill_4", 0);
    finish(fix, (|| {
        let cases: &[(usize, u32)] = &[
            (4, 0x1122_3344),
            (256, 0xAABB_CCDD),
            (4096, 0x55AA_55AA),
            (65536, 0xCAFE_BABE),
        ];
        let mut last_crc = 0u32;
        for &(sz, pat) in cases {
            let buf = fix.ctx.create_buffer(
                sz as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                fix.host_coherent_flags(),
            )?;
            let r = (|| {
                fix.run_oneshot(|dev, cb| {
                    unsafe { dev.cmd_fill_buffer(cb, buf.buffer, 0, sz as u64, pat) };
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                    );
                })?;
                let got = fix.ctx.read_buffer_u32(&buf, sz / 4)?;
                if got.iter().any(|&v| v != pat) {
                    return Err(format!("cmd_fill_buffer({sz}B, 0x{pat:08X}) mismatch"));
                }
                last_crc = crc32_u32(&got);
                Ok(())
            })();
            fix.ctx.destroy_buffer(buf);
            r?;
        }
        Ok(fix.metrics_crc(last_crc, "vkCmdFillBuffer 4B/256B/4KB/64KB exact"))
    })())
}

fn test_mem_cmd_fill_buffer_subrange(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("cmd_fill_subrange", 0);
    finish(fix, (|| {
        let buf = fix.ctx.create_buffer(
            4096,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                unsafe { dev.cmd_fill_buffer(cb, buf.buffer, 0, 4096, 0xAAAA_AAAA) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_WRITE,
                );
                unsafe { dev.cmd_fill_buffer(cb, buf.buffer, 1024, 2048, 0x5555_5555) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&buf, 1024)?;
            for (i, &v) in got.iter().enumerate() {
                let exp = if (256..768).contains(&i) {
                    0x5555_5555
                } else {
                    0xAAAA_AAAA
                };
                if v != exp {
                    return Err(format!("fill subrange mismatch at word {i}: got 0x{v:08X} exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "cmd_fill_buffer middle subrange [1KB..3KB] exact"))
        })();
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn run_cmd_update_buffer_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    size: usize,
    seed: u64,
    label: &str,
) -> CaseOutcome {
    wd.beat("cmd_update_buf", size as u64);
    finish(fix, (|| {
        let buf = fix.ctx.create_buffer(
            size as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let res = (|| {
            let mut expected = vec![0u8; size];
            fill_prng_bytes(&mut expected, seed);
            fix.run_oneshot(|dev, cb| {
                unsafe { dev.cmd_update_buffer(cb, buf.buffer, 0, &expected) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&buf, size)?;
            if got != expected {
                return Err(format!("vkCmdUpdateBuffer({label}) byte mismatch"));
            }
            Ok(fix.metrics_crc(crc32(&got), format!("vkCmdUpdateBuffer({label}) exact")))
        })();
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_mem_cmd_update_buffer_4b(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_cmd_update_buffer_test(fix, wd, 4, 0x0901, "4B")
}
fn test_mem_cmd_update_buffer_64b(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_cmd_update_buffer_test(fix, wd, 64, 0x0902, "64B")
}
fn test_mem_cmd_update_buffer_4kb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_cmd_update_buffer_test(fix, wd, 4096, 0x0903, "4KB")
}
fn test_mem_cmd_update_buffer_64kb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_cmd_update_buffer_test(fix, wd, 65536, 0x0904, "64KB")
}

fn test_mem_cmd_copy_buffer_16_regions(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("copy_16_regions", 0);
    finish(fix, (|| {
        let total = 16 * 512usize;
        let src = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let dst = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let res = (|| {
            let mut src_data = vec![0u8; total];
            fill_prng_bytes(&mut src_data, 0xC016_C016);
            fix.ctx.write_buffer(&src, &src_data)?;
            // Permute 16 regions in reverse order in one vkCmdCopyBuffer call
            let mut regions = Vec::with_capacity(16);
            let mut expected = vec![0u8; total];
            for r in 0..16usize {
                let dst_slot = 15 - r;
                let s_off = r * 512;
                let d_off = dst_slot * 512;
                regions.push(
                    vk::BufferCopy::default()
                        .src_offset(s_off as u64)
                        .dst_offset(d_off as u64)
                        .size(512),
                );
                expected[d_off..d_off + 512].copy_from_slice(&src_data[s_off..s_off + 512]);
            }
            fix.run_oneshot(|dev, cb| {
                unsafe { dev.cmd_copy_buffer(cb, src.buffer, dst.buffer, &regions) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&dst, total)?;
            if got != expected {
                return Err("16-region vkCmdCopyBuffer mismatch".into());
            }
            Ok(fix.metrics_crc(crc32(&got), "16 permuted regions in one vkCmdCopyBuffer exact"))
        })();
        fix.ctx.destroy_buffer(dst);
        fix.ctx.destroy_buffer(src);
        res
    })())
}

fn test_mem_cmd_copy_buffer_unaligned_offsets(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("copy_unaligned", 0);
    finish(fix, (|| {
        let total = 256usize;
        let src = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let dst = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let res = (|| {
            let mut src_data = vec![0u8; total];
            fill_prng_bytes(&mut src_data, 0x0A11_94ED);
            fix.ctx.write_buffer(&src, &src_data)?;
            let mut expected = vec![0xEEu8; total];
            fix.ctx.write_buffer(&dst, &expected)?;

            // Non-16B-aligned offsets: 4, 12, 20, 28 (plus odd byte offsets 3, 7, 13, 29 which vkCmdCopyBuffer allows!)
            let copies: &[(usize, usize, usize)] = &[
                (4, 4, 8),
                (12, 20, 8),
                (20, 12, 8),
                (28, 36, 20),
                (61, 77, 19),
                (103, 125, 37),
            ];
            let regions: Vec<vk::BufferCopy> = copies
                .iter()
                .map(|&(so, do_, sz)| {
                    expected[do_..do_ + sz].copy_from_slice(&src_data[so..so + sz]);
                    vk::BufferCopy::default()
                        .src_offset(so as u64)
                        .dst_offset(do_ as u64)
                        .size(sz as u64)
                })
                .collect();
            fix.run_oneshot(|dev, cb| {
                unsafe { dev.cmd_copy_buffer(cb, src.buffer, dst.buffer, &regions) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&dst, total)?;
            if got != expected {
                return Err("unaligned offset vkCmdCopyBuffer mismatch".into());
            }
            Ok(fix.metrics_crc(crc32(&got), "offsets 4/12/20/28/61/103 exact"))
        })();
        fix.ctx.destroy_buffer(dst);
        fix.ctx.destroy_buffer(src);
        res
    })())
}

fn test_mem_cmd_copy_buffer_overlap_safe_chain(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("copy_chain_8x", 0);
    finish(fix, (|| {
        let total = 8 * 1024usize;
        let buf = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let res = (|| {
            let mut init = vec![0u8; total];
            fill_prng_bytes(&mut init[0..1024], 0x8888_4444);
            fix.ctx.write_buffer(&buf, &init)?;
            fix.run_oneshot(|dev, cb| {
                for step in 0..7u64 {
                    let reg = [vk::BufferCopy::default()
                        .src_offset(step * 1024)
                        .dst_offset((step + 1) * 1024)
                        .size(1024)];
                    unsafe { dev.cmd_copy_buffer(cb, buf.buffer, buf.buffer, &reg) };
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    );
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&buf, total)?;
            for s in 1..8usize {
                if got[s * 1024..(s + 1) * 1024] != init[0..1024] {
                    return Err(format!("chained self-copy failed at slice {s}"));
                }
            }
            Ok(fix.metrics_crc(crc32(&got[7 * 1024..8 * 1024]), "7-hop self-copy chain exact"))
        })();
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

// ---------------------------------------------------------------------------
// 30..34: BDA, Churn & Page-Boundary Edge Cases
// ---------------------------------------------------------------------------

fn test_mem_bda_pointer_arithmetic(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.buffer_device_address {
        return CaseOutcome::Skip("bufferDeviceAddress feature unavailable".into());
    }
    wd.beat("mem_bda_arith", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 2048usize;
        let bytes = (count * 4) as u64;
        let src = fix.ctx.create_buffer_ext(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            fix.host_coherent_flags(),
            true,
        )?;
        let dst = fix.ctx.create_buffer_ext(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            fix.host_coherent_flags(),
            true,
        )?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_BDA_SPV,
            &[],
            24,
            None,
            vk::PipelineCache::null(),
        )?;

        let res = (|| {
            let mut input = vec![0u32; count];
            fill_prng_u32(&mut input, 0xBDA0_0001);
            fix.ctx.write_buffer_u32(&src, &input)?;
            let src_addr = unsafe {
                dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(src.buffer))
            };
            let dst_addr = unsafe {
                dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(dst.buffer))
            };
            if src_addr == 0 || dst_addr == 0 {
                return Err("vkGetBufferDeviceAddress returned 0".into());
            }
            // Test pointer arithmetic by passing `src_addr + 64` (16 u32s offset) and `dst_addr + 64`!
            let sub_count = (count - 16) as u32;
            #[repr(C)]
            #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
            struct BdaPc {
                dst_or_table: u64,
                src_addr: u64,
                count: u32,
                mode: u32,
            }
            let pc = BdaPc {
                dst_or_table: dst_addr + 64,
                src_addr: src_addr + 64,
                count: sub_count,
                mode: 0,
            };
            fix.run_oneshot(|dev, cb| {
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_push_constants(
                        cb, pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::bytes_of(&pc),
                    );
                    dev.cmd_dispatch(cb, sub_count.div_ceil(256), 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&dst, count)?;
            for i in 16..count {
                let exp = input[i].wrapping_mul(7).wrapping_add(13);
                if got[i] != exp {
                    return Err(format!("BDA ptr+64 mismatch at [{i}]: got 0x{:08X} exp 0x{exp:08X}", got[i]));
                }
            }
            Ok(fix.metrics_crc(
                crc32_u32(&got[16..]),
                format!("BDA addr=0x{dst_addr:X} +64B arithmetic exact"),
            ))
        })();

        pipe.destroy(dev);
        fix.ctx.destroy_buffer(dst);
        fix.ctx.destroy_buffer(src);
        res
    })())
}

fn test_mem_bda_double_indirection(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.buffer_device_address {
        return CaseOutcome::Skip("bufferDeviceAddress feature unavailable".into());
    }
    wd.beat("mem_bda_double", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let a = fix.ctx.create_buffer_ext(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            fix.host_coherent_flags(),
            true,
        )?;
        let b = fix.ctx.create_buffer_ext(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            fix.host_coherent_flags(),
            true,
        )?;
        let out = fix.ctx.create_buffer_ext(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            fix.host_coherent_flags(),
            true,
        )?;
        let tbl = fix.ctx.create_buffer_ext(
            24,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            fix.host_coherent_flags(),
            true,
        )?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_BDA_SPV,
            &[],
            24,
            None,
            vk::PipelineCache::null(),
        )?;

        let res = (|| {
            let mut va = vec![0u32; count];
            let mut vb = vec![0u32; count];
            fill_prng_u32(&mut va, 0xBDA1);
            fill_prng_u32(&mut vb, 0xBDA2);
            fix.ctx.write_buffer_u32(&a, &va)?;
            fix.ctx.write_buffer_u32(&b, &vb)?;
            let addrs: [u64; 3] = unsafe {
                [
                    dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(a.buffer)),
                    dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.buffer)),
                    dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(out.buffer)),
                ]
            };
            let tbl_addr = unsafe {
                dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(tbl.buffer))
            };
            fix.ctx.write_buffer(&tbl, bytemuck::cast_slice(&addrs))?;

            #[repr(C)]
            #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
            struct BdaPc {
                dst_or_table: u64,
                src_addr: u64,
                count: u32,
                mode: u32,
            }
            let pc = BdaPc {
                dst_or_table: tbl_addr,
                src_addr: 0,
                count: count as u32,
                mode: 1,
            };
            fix.run_oneshot(|dev, cb| {
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_push_constants(
                        cb, pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::bytes_of(&pc),
                    );
                    dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&out, count)?;
            for i in 0..count {
                let exp = va[i].wrapping_add(vb[i]);
                if got[i] != exp {
                    return Err(format!("BDA double indirection mismatch at [{i}]"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "BDA pointer-table double indirection exact"))
        })();

        pipe.destroy(dev);
        fix.ctx.destroy_buffer(tbl);
        fix.ctx.destroy_buffer(out);
        fix.ctx.destroy_buffer(b);
        fix.ctx.destroy_buffer(a);
        res
    })())
}

fn test_mem_alloc_free_churn_300x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let mut verified = 0u32;
        for i in 0u32..300 {
            if (i % 25) == 0 {
                wd.beat("alloc_churn_300", u64::from(i));
            }
            let sz = 4096u64 * (1 + u64::from(i % 16));
            let b = fix.ctx.create_buffer(
                sz,
                vk::BufferUsageFlags::TRANSFER_DST,
                fix.host_coherent_flags(),
            )?;
            if i % 60 == 59 {
                let pat = 0xC000_0000 | i;
                let r = (|| {
                    fix.run_oneshot(|dev, cb| {
                        unsafe { dev.cmd_fill_buffer(cb, b.buffer, 0, sz, pat) };
                        cmd_mem_barrier(
                            dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                        );
                    })?;
                    let got = fix.ctx.read_buffer_u32(&b, 16)?;
                    if got[0] != pat {
                        return Err(format!("churn iter {i} verify failed"));
                    }
                    verified += 1;
                    Ok(())
                })();
                fix.ctx.destroy_buffer(b);
                r?;
            } else {
                fix.ctx.destroy_buffer(b);
            }
        }
        Ok(fix.metrics(format!("300x alloc/free churn clean ({verified} GPU spot-checks)")))
    })())
}

fn test_mem_buffer_create_destroy_300x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let probe = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(4096)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| format!("probe: {e}"))?;
        let req = unsafe { dev.get_buffer_memory_requirements(probe) };
        unsafe { dev.destroy_buffer(probe, None) };
        let mem_type = fix.ctx.find_memory_type(req.memory_type_bits, fix.host_coherent_flags())?;
        let mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size.max(4096))
                    .memory_type_index(mem_type),
                None,
            )
        }
        .map_err(|e| format!("alloc shared mem: {e}"))?;

        let res = (|| {
            for i in 0u32..300 {
                if (i % 50) == 0 {
                    wd.beat("buf_churn_300", u64::from(i));
                }
                let b = unsafe {
                    dev.create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(4096)
                            .usage(vk::BufferUsageFlags::TRANSFER_DST)
                            .sharing_mode(vk::SharingMode::EXCLUSIVE),
                        None,
                    )
                }
                .map_err(|e| format!("create_buffer {i}: {e}"))?;
                unsafe { dev.bind_buffer_memory(b, mem, 0) }
                    .map_err(|e| format!("bind {i}: {e}"))?;
                if i == 299 {
                    fix.run_oneshot(|dev, cb| {
                        unsafe { dev.cmd_fill_buffer(cb, b, 0, 4096, 0x0299_0299) };
                        cmd_mem_barrier(
                            dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                        );
                    })?;
                    let ptr = unsafe { dev.map_memory(mem, 0, 4096, vk::MemoryMapFlags::empty()) }
                        .map_err(|e| format!("map final: {e}"))?;
                    let val = unsafe { *ptr.cast::<u32>() };
                    unsafe { dev.unmap_memory(mem) };
                    if val != 0x0299_0299 {
                        unsafe { dev.destroy_buffer(b, None) };
                        return Err(format!("final churn buffer read 0x{val:08X}"));
                    }
                }
                unsafe { dev.destroy_buffer(b, None) };
            }
            Ok(fix.metrics("300x VkBuffer create/bind/destroy on shared memory clean"))
        })();

        unsafe { dev.free_memory(mem, None) };
        res
    })())
}

fn test_mem_zero_copy_readback_boundary_4k(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("mem_page_boundaries", 0);
    finish(fix, (|| {
        let sizes = [4092usize, 4096, 4100, 8192, 65532, 65536, 65540];
        let mut last_crc = 0u32;
        for &sz in &sizes {
            let src = fix.ctx.create_buffer(
                sz as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                fix.host_coherent_flags(),
            )?;
            let dst = fix.ctx.create_buffer(
                sz as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                fix.host_coherent_flags(),
            )?;
            let r = (|| {
                let mut data = vec![0u8; sz];
                fill_prng_bytes(&mut data, 0x4000 + sz as u64);
                fix.ctx.write_buffer(&src, &data)?;
                fix.run_oneshot(|dev, cb| {
                    let reg = [vk::BufferCopy::default().size(sz as u64)];
                    unsafe { dev.cmd_copy_buffer(cb, src.buffer, dst.buffer, &reg) };
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                    );
                })?;
                let got = fix.ctx.read_buffer(&dst, sz)?;
                if got != data {
                    return Err(format!("4KB page boundary copy failed at size={sz}"));
                }
                last_crc = crc32(&got);
                Ok(())
            })();
            fix.ctx.destroy_buffer(dst);
            fix.ctx.destroy_buffer(src);
            r?;
        }
        Ok(fix.metrics_crc(last_crc, "7 page-boundary sizes (4092..65540B) exact"))
    })())
}
