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

    let no_shm_bits = map_host_bits_to_guest_bits(host_bits, 0, 2, None, false, false);
    assert_eq!(no_shm_bits, (1 << 0) | (1 << 1) | (1 << 2));

    // Fallback when `host_bits` matches neither dl nor hc must NEVER steer onto cached SHM type 2!
    let fallback_cached = map_host_bits_to_guest_bits(0, 0, 2, Some(4), true, false);
    assert_eq!(fallback_cached, (1 << 0) | (1 << 3));

    let fallback_uncached = map_host_bits_to_guest_bits(0, 0, 2, Some(4), false, false);
    assert_eq!(fallback_uncached, (1 << 0) | (1 << 2));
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
