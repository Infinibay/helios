//! Host memory type mapping, dual-size `BufferMemoryReqTable` probe, and cache partitioning.

use super::*;

// ---------------------------------------------------------------------------
// Host Memory Type Selection & Dual-Size (1 & 4097) BufferMemoryReqTable Probe
// ---------------------------------------------------------------------------

pub(super) fn stage2_bits_to_stage1(s2: vk::PipelineStageFlags2) -> vk::PipelineStageFlags {
    let raw = s2.as_raw();
    let mut out = vk::PipelineStageFlags::from_raw((raw & 0x0001_FFFF) as u32);
    if s2.contains(vk::PipelineStageFlags2::COPY)
        || s2.contains(vk::PipelineStageFlags2::RESOLVE)
        || s2.contains(vk::PipelineStageFlags2::BLIT)
        || s2.contains(vk::PipelineStageFlags2::CLEAR)
    {
        out |= vk::PipelineStageFlags::TRANSFER;
    }
    if s2.contains(vk::PipelineStageFlags2::INDEX_INPUT)
        || s2.contains(vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT)
    {
        out |= vk::PipelineStageFlags::VERTEX_INPUT;
    }
    if s2.contains(vk::PipelineStageFlags2::ALL_TRANSFER) {
        out |= vk::PipelineStageFlags::TRANSFER;
    }
    out
}

pub(super) fn select_host_memory_types(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
) -> (u32, u32) {
    // Prefer pure `DEVICE_LOCAL` (NOT `HOST_VISIBLE`) from the LARGEST heap so AMD RADV does not
    // accidentally pick the 256 MiB BAR heap over full discrete VRAM. Fall back to any
    // `DEVICE_LOCAL` with largest heap (for unified/iGPU/llvmpipe).
    let mut best_pure_dl: Option<(u32, u64)> = None;
    let mut best_any_dl: Option<(u32, u64)> = None;
    // Prefer non-`DEVICE_LOCAL` `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (system RAM staging)
    // to avoid wasting BAR / VRAM on CPU readback staging buffers.
    let mut best_sys_cached: Option<u32> = None;
    let mut best_any_cached: Option<u32> = None;
    let mut best_sys_coherent: Option<u32> = None;
    let mut best_any_coherent: Option<u32> = None;

    for i in 0..mem_props.memory_type_count {
        let mt = mem_props.memory_types[i as usize];
        let flags = mt.property_flags;
        let heap_idx = mt.heap_index as usize;
        let heap_size = if heap_idx < mem_props.memory_heap_count as usize {
            mem_props.memory_heaps[heap_idx].size
        } else {
            0
        };

        if flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            if !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                && best_pure_dl.is_none_or(|(_, sz)| heap_size > sz)
            {
                best_pure_dl = Some((i, heap_size));
            }
            if best_any_dl.is_none_or(|(_, sz)| heap_size > sz) {
                best_any_dl = Some((i, heap_size));
            }
        }

        let is_cached = flags.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        );
        let is_coherent = flags.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        let is_dl = flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);

        if is_cached {
            if !is_dl && best_sys_cached.is_none() {
                best_sys_cached = Some(i);
            }
            if best_any_cached.is_none() {
                best_any_cached = Some(i);
            }
        } else if is_coherent {
            if !is_dl && best_sys_coherent.is_none() {
                best_sys_coherent = Some(i);
            }
            if best_any_coherent.is_none() {
                best_any_coherent = Some(i);
            }
        }
    }

    let dl = best_pure_dl.or(best_any_dl).map_or(0, |(idx, _)| idx);
    let hc = best_sys_cached
        .or(best_any_cached)
        .or(best_sys_coherent)
        .or(best_any_coherent)
        .unwrap_or(0);
    (dl, hc)
}

/// Maps a host `VkMemoryRequirements::memoryTypeBits` mask onto Helios's canonical 4-type
/// synthetic guest memory type bitmask (`0 = DEVICE_LOCAL` on Heap 0, `1 = COHERENT_SHM` or
/// `HOST_COHERENT` on Heap 1, `2 = HOST_CACHED` on Heap 1, `3 = fallback HOST_COHERENT` on
/// 4 GiB Heap 2).
pub(crate) fn map_host_bits_to_guest_bits(
    host_bits: u32,
    host_device_local_mem_type: u32,
    host_visible_cached_mem_type: u32,
    coherent_shm_mem_type: Option<u32>,
    coherent_shm_cached: bool,
    allow_coherent_shm: bool,
) -> u32 {
    let mut guest_bits = 0u32;
    let dl_ok = (host_bits & (1u32 << host_device_local_mem_type)) != 0;
    let hc_ok = (host_bits & (1u32 << host_visible_cached_mem_type)) != 0;
    if dl_ok {
        guest_bits |= 1 << 0;
    }
    if let Some(shm_mt) = coherent_shm_mem_type {
        let shm_ok = allow_coherent_shm && (host_bits & (1u32 << shm_mt)) != 0;
        if shm_ok {
            guest_bits |= 1 << 1;
            if coherent_shm_cached {
                guest_bits |= 1 << 2;
            }
        }
        if hc_ok {
            // Always map non-SHM host-visible fallback to Type 3 (Heap 2) even when SHM is
            // uncached, so `VkImage` / non-SHM bindings never route into Heap 1 (`COHERENT_SHM`).
            guest_bits |= 1 << 3;
        }
    } else if hc_ok {
        guest_bits |= (1 << 1) | (1 << 2) | (1 << 3);
    }
    if guest_bits == 0 {
        // Never advertise 0 (violates Vulkan spec); fall back to DEVICE_LOCAL (Type 0) +
        // non-SHM Heap 2 staging (Type 3) so VkImage allocations are never steered onto Heap 1.
        guest_bits = (1 << 0) | (1 << 3);
    }
    guest_bits
}

/// Combines native and external (`VK_EXT_external_memory_host`) host memory type bits into guest
/// memory type bits without clearing `shm_mt` from `native_bits` before checking `hc_ok`.
///
/// On AMD RADV / Intel ANV (and some NVIDIA configs), `coherent_shm_mem_type` often aliases
/// `host_visible_cached_mem_type`; clearing `shm_mt` from `native_bits` when BDA is disallowed on
/// SHM would otherwise strip the sole host-visible memory type from BDA buffers.
pub(crate) fn map_buffer_probe_bits_to_guest(
    native_bits: u32,
    ext_bits: u32,
    host_device_local_mem_type: u32,
    host_visible_cached_mem_type: u32,
    coherent_shm_mem_type: Option<u32>,
    coherent_shm_cached: bool,
    allow_shm_for_usage: bool,
) -> u32 {
    let allow_shm = coherent_shm_mem_type
        .is_some_and(|shm_mt| allow_shm_for_usage && (ext_bits & (1u32 << shm_mt)) != 0);
    let host_bits = match coherent_shm_mem_type {
        Some(shm_mt) if allow_shm => native_bits | (1u32 << shm_mt),
        _ => native_bits,
    };
    map_host_bits_to_guest_bits(
        host_bits,
        host_device_local_mem_type,
        host_visible_cached_mem_type,
        coherent_shm_mem_type,
        coherent_shm_cached,
        allow_shm,
    )
}

/// Probes canonical buffer usage classes at BOTH `size = 1` AND `size = 4097` (Spec 03 §2.1.3 & F12),
/// incorporating `robustUniformBufferAccessSizeAlignment` and `robustStorageBufferAccessSizeAlignment`,
/// and marking any non-linearly-padded usage class as `sync_fallback = true`.
#[allow(clippy::too_many_arguments)]
pub(super) fn probe_buffer_memory_req_table(
    device: &ash::Device,
    caps: &HostGpuCapabilities,
    supports_1_3: bool,
    as_active: bool,
    rt_pipe_active: bool,
    host_device_local_mem_type: u32,
    host_visible_cached_mem_type: u32,
    coherent_shm_mem_type: Option<u32>,
    coherent_shm_cached: bool,
    coherent_shm_bda: bool,
) -> BufferMemoryReqTable {
    let coherent_shm_active = coherent_shm_mem_type.is_some();
    let mut classes: Vec<vk::BufferUsageFlags> = vec![
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER,
        vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::BufferUsageFlags::INDEX_BUFFER,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        vk::BufferUsageFlags::INDIRECT_BUFFER,
        vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
    ];
    if as_active {
        classes.push(vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR);
        classes.push(vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR);
    }
    if rt_pipe_active {
        classes.push(vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR);
    }

    let mut entries = Vec::with_capacity(classes.len());
    let mut max_coherent_align = 256u64;

    for &usage in &classes {
        let is_bda = usage == vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            || usage == vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            || usage == vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            || usage == vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR;
        let query_one = |sz: u64, external: bool| -> vk::MemoryRequirements {
            let mut ext_ci = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let mut bci = vk::BufferCreateInfo::default()
                .size(sz)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            if external {
                bci = bci.push_next(&mut ext_ci);
            }
            if supports_1_3 {
                let info = vk::DeviceBufferMemoryRequirements::default().create_info(&bci);
                let mut reqs2 = vk::MemoryRequirements2::default();
                // SAFETY: `info` borrows valid stack structs and Vulkan 1.3 is active.
                unsafe {
                    device.get_device_buffer_memory_requirements(&info, &mut reqs2);
                }
                reqs2.memory_requirements
            } else {
                // Vulkan 1.1/1.2 fallback: create & destroy a temporary VkBuffer to query requirements.
                // SAFETY: `bci` borrows valid stack structs.
                match unsafe { device.create_buffer(&bci, None) } {
                    Ok(tmp) => {
                        // SAFETY: `tmp` belongs to `device`.
                        let mr = unsafe { device.get_buffer_memory_requirements(tmp) };
                        unsafe {
                            device.destroy_buffer(tmp, None);
                        }
                        mr
                    }
                    Err(_) => vk::MemoryRequirements {
                        size: sz,
                        alignment: 256,
                        memory_type_bits: u32::MAX,
                    },
                }
            }
        };

        let n1 = query_one(1, false);
        let n4097 = query_one(4097, false);
        let (align, gran_1, gran_4097, ext_bits) =
            if coherent_shm_active && (!is_bda || coherent_shm_bda) {
                let e1 = query_one(1, true);
                let e4097 = query_one(4097, true);
                max_coherent_align = max_coherent_align.max(e1.alignment).max(e4097.alignment);
                (
                    n1.alignment
                        .max(e1.alignment)
                        .max(n4097.alignment)
                        .max(e4097.alignment),
                    n1.size.max(e1.size),
                    n4097.size.max(e4097.size),
                    e1.memory_type_bits & e4097.memory_type_bits,
                )
            } else {
                (n1.alignment.max(n4097.alignment), n1.size, n4097.size, 0)
            };

        let mut size_gran = align.max(1);
        if usage == vk::BufferUsageFlags::UNIFORM_BUFFER {
            size_gran = size_gran.max(caps.robust_ubo_access_size_alignment);
        } else if usage == vk::BufferUsageFlags::STORAGE_BUFFER {
            size_gran = size_gran.max(caps.robust_ssbo_access_size_alignment);
        }
        size_gran = size_gran.next_power_of_two();
        let align_pow2 = align.max(1).next_power_of_two();
        let expected_4097 = (4097 + size_gran - 1) & !(size_gran - 1);
        let linear_ok = gran_1 <= size_gran && gran_4097 <= expected_4097;

        let native_bits = n1.memory_type_bits & n4097.memory_type_bits;
        let mem_bits = map_buffer_probe_bits_to_guest(
            native_bits,
            ext_bits,
            host_device_local_mem_type,
            host_visible_cached_mem_type,
            coherent_shm_mem_type,
            coherent_shm_cached,
            !is_bda || coherent_shm_bda,
        );

        entries.push(BufferMemoryReqEntry {
            usage_mask: usage.as_raw(),
            alignment: align_pow2,
            size_granularity: size_gran,
            memory_type_bits: mem_bits,
            sync_fallback: !linear_ok,
        });
    }

    BufferMemoryReqTable {
        entries,
        max_coherent_buffer_alignment: max_coherent_align.next_power_of_two(),
        min_memory_map_alignment: caps.min_memory_map_alignment.max(64),
    }
}

/// Builds a canonical `DriverCachePartition` for a probed GPU.
pub fn partition_for_caps(caps: &HostGpuCapabilities) -> DriverCachePartition {
    let mut rob_mask = 0u64;
    if caps.robust_buffer_access2 {
        rob_mask |= 1 << 0;
    }
    if caps.robust_image_access2 {
        rob_mask |= 1 << 1;
    }
    if caps.null_descriptor {
        rob_mask |= 1 << 2;
    }
    DriverCachePartition {
        vendor_id: caps.vendor_id,
        device_id: caps.device_id,
        driver_version: caps.driver_version,
        pipeline_cache_uuid: caps.pipeline_cache_uuid,
        robustness_mask: rob_mask,
        abi_version: 1,
    }
}
