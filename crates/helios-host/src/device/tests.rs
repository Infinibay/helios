//! Unit tests for `helios-host::device`.

use super::*;

#[test]
fn wsi_sync_slot_pool_exhausts_at_48_without_collision_and_recycles() {
    let mut pool = WsiSyncSlotPool::default();
    let mut pairs = Vec::new();
    for _ in 0..48 {
        let pair = pool
            .alloc_pair()
            .expect("should allocate 48 disjoint pairs");
        assert!(pair.0 >= 384 && pair.0 < 480);
        assert_eq!(pair.1, pair.0 + 1);
        assert!(!pairs.contains(&pair), "slot pair collision detected");
        pairs.push(pair);
    }
    assert_eq!(
        pool.alloc_pair(),
        None,
        "49th swapchain must return None instead of colliding"
    );

    // Recycling frees the pair for reuse without collisions.
    let freed = pairs.pop().unwrap();
    pool.free_pair(freed);
    assert_eq!(pool.alloc_pair(), Some(freed));
    assert_eq!(pool.alloc_pair(), None);
}

#[test]
fn image_memory_bits_never_advertise_coherent_shm_when_disallowed() {
    // NVIDIA RTX A5000 style layout: dl=0, hc=2, coherent_shm=4 (cached=true).
    let host_bits = (1 << 0) | (1 << 2) | (1 << 4);
    let img_bits = map_host_bits_to_guest_bits(host_bits, 0, 2, Some(4), true, false);
    assert_eq!(
        img_bits,
        (1 << 0) | (1 << 3),
        "VkImage with allow_coherent_shm=false must advertise DEVICE_LOCAL (0) + fallback staging (3), never COHERENT_SHM (1/2)"
    );

    let buf_bits = map_host_bits_to_guest_bits(host_bits, 0, 2, Some(4), true, true);
    assert_eq!(buf_bits, (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3));

    // When `coherent_shm_mem_type` is None, 4-type guest layout MUST still include Type 3 (Heap 2)!
    let no_shm_bits = map_host_bits_to_guest_bits(host_bits, 0, 2, None, false, false);
    assert_eq!(no_shm_bits, (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3));

    // Even when `coherent_shm_cached == false` (uncached SHM on AMD/Intel), VkImage `hc_ok` MUST
    // map to Type 3 (Heap 2), NEVER Type 2 (which lives on Heap 1 / COHERENT_SHM)!
    let img_uncached_shm = map_host_bits_to_guest_bits(host_bits, 0, 2, Some(4), false, false);
    assert_eq!(img_uncached_shm, (1 << 0) | (1 << 3));

    // Fallback when `host_bits` matches neither dl nor hc must NEVER steer onto Heap 1 (Type 1/2)!
    let fallback_cached = map_host_bits_to_guest_bits(0, 0, 2, Some(4), true, false);
    assert_eq!(fallback_cached, (1 << 0) | (1 << 3));

    let fallback_uncached = map_host_bits_to_guest_bits(0, 0, 2, Some(4), false, false);
    assert_eq!(fallback_uncached, (1 << 0) | (1 << 3));
}

#[test]
fn radv_anv_bda_buffer_preserves_host_visible_when_shm_aliases_hc() {
    // AMD RADV / Intel ANV: `coherent_shm_mem_type == host_visible_cached_mem_type` (both = 2),
    // and `coherent_shm_bda == false` (`allow_shm_for_usage = false` for BDA buffers).
    let native_bits = (1 << 0) | (1 << 2);
    let ext_bits = 0u32; // BDA external host-memory not probed / unsupported
    let bda_guest_bits = probe::map_buffer_probe_bits_to_guest(
        native_bits,
        ext_bits,
        0,       // dl
        2,       // hc
        Some(2), // shm_mt aliases hc!
        true,    // cached
        false,   // BDA disallowed on COHERENT_SHM
    );
    assert_eq!(
        bda_guest_bits,
        (1 << 0) | (1 << 3),
        "BDA buffer MUST keep Heap 2 host-visible Type 3 when shm_mt aliases hc"
    );

    // Non-BDA buffer with uncached SHM (RADV/ANV) maps SHM to Type 1 and hc fallback to Type 3
    // without touching Type 2 (Heap 1 cached).
    let non_bda_uncached = probe::map_buffer_probe_bits_to_guest(
        native_bits,
        1 << 2,
        0,
        2,
        Some(2),
        false,
        true,
    );
    assert_eq!(non_bda_uncached, (1 << 0) | (1 << 1) | (1 << 3));
}

#[test]
fn direct_present_export_gated_to_nvidia_and_fallback_staging_signals_timeline() {
    use crate::capabilities::GpuVendor;
    use helios_proto::present::{
        PresentMode, PRESENT_ACK_STATUS_FALLBACK_STAGING, PRESENT_ACK_STATUS_OK,
        PRESENT_ACK_STATUS_SURFACE_NOT_FOUND,
    };

    // Only NVIDIA may attempt zero-copy HPRS export until a non-CUDA HPRS sink exists.
    assert!(present::should_want_direct_export(
        PresentMode::DirectZeroCopy,
        true,
        GpuVendor::Nvidia,
        true,
        true,
    ));
    assert!(!present::should_want_direct_export(
        PresentMode::DirectZeroCopy,
        true,
        GpuVendor::Amd,
        true,
        true,
    ));
    assert!(!present::should_want_direct_export(
        PresentMode::DirectZeroCopy,
        true,
        GpuVendor::Intel,
        true,
        true,
    ));
    assert!(!present::should_want_direct_export(
        PresentMode::DirectZeroCopy,
        true,
        GpuVendor::Cpu,
        true,
        true,
    ));

    // Whenever HPRS returns FALLBACK_STAGING (or error / disconnect), host MUST signal timeline_sem
    // to encode_done_val so subsequent frames never deadlock waiting on timeline semaphores.
    assert!(!present_submit::should_host_signal_timeline_after_ack(Some(
        PRESENT_ACK_STATUS_OK
    )));
    assert!(present_submit::should_host_signal_timeline_after_ack(Some(
        PRESENT_ACK_STATUS_FALLBACK_STAGING
    )));
    assert!(present_submit::should_host_signal_timeline_after_ack(Some(
        PRESENT_ACK_STATUS_SURFACE_NOT_FOUND
    )));
    assert!(present_submit::should_host_signal_timeline_after_ack(None));
}

#[test]
fn descriptor_pool_owned_sets_evict_from_slab() {
    let mut sets: GenSlab<u64> = GenSlab::new(HandleType::DescriptorSet, 1, 16);
    let h1 = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 0);
    let h2 = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 1);
    let h3 = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 2);
    sets.insert(h1, 100).unwrap();
    sets.insert(h2, 200).unwrap();
    sets.insert(h3, 300).unwrap();

    let mut pool_entry = HostDescriptorPoolEntry {
        flags: vk::DescriptorPoolCreateFlags::empty(),
        max_sets: 4,
        pool_sizes: Vec::new(),
        mutable_type_lists: Vec::new(),
        pools: Vec::new(),
        owned_sets: [h1, h2].into_iter().collect(),
    };
    for sh in pool_entry.owned_sets.drain() {
        let _ = sets.remove(sh);
    }
    assert!(sets.get(h1).is_err());
    assert!(sets.get(h2).is_err());
    assert_eq!(sets.get(h3).copied().unwrap(), 300);
}
