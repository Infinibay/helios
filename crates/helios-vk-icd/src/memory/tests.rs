//! Unit tests for `helios-vk-icd::memory`.

use super::*;
use helios_proto::handle::HandleType;

#[test]
fn super_slab_geometry_handles_64m_and_256m_shm() {
    // 36 MiB heap inside a 64 MiB SHM -> 1 x 32 MiB slab (fixes Spec 03 F5!)
    assert_eq!(
        compute_super_slab_geometry(36 * 1024 * 1024),
        (32 * 1024 * 1024, 1)
    );
    // 24 MiB heap -> 1 x 16 MiB slab
    assert_eq!(
        compute_super_slab_geometry(24 * 1024 * 1024),
        (16 * 1024 * 1024, 1)
    );
    // 228 MiB heap inside a 256 MiB SHM -> 7 x 32 MiB slabs
    assert_eq!(
        compute_super_slab_geometry(228 * 1024 * 1024),
        (32 * 1024 * 1024, 7)
    );
    // < 16 MiB disables COHERENT_SHM cleanly
    assert_eq!(compute_super_slab_geometry(8 * 1024 * 1024), (0, 0));
}

#[test]
fn tier2_alignment_clamping_respects_driver_limits() {
    assert_eq!(compute_tier2_min_slot(64, 64), Some(256));
    assert_eq!(compute_tier2_min_slot(512, 64), Some(512));
    assert_eq!(compute_tier2_min_slot(4096, 64), None);
}

#[test]
fn buddy_and_subpage_alloc_quarantine_and_coalesce() {
    let mut backing = vec![0u8; 32 * 1024 * 1024];
    let mut mgr = GuestMemoryManager::new(
        Some((backing.as_mut_ptr(), backing.len())),
        true,
        0,
        16 * 1024 * 1024,
        2,
        256,
        64,
    );
    assert!(mgr.is_coherent_shm_active());
    assert_eq!(mgr.tier2_min_slot(), Some(256));

    let h1 = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 0);
    let h2 = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 1);
    let h3 = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 2);

    // Sub-page allocations (Tier 2)
    let (s1, o1) = mgr.try_alloc_shm(h1, 128, |_| 0).unwrap();
    let (s2, o2) = mgr.try_alloc_shm(h2, 200, |_| 0).unwrap();
    assert_eq!(s1, s2);
    assert_eq!(o1, 0);
    assert_eq!(o2, 256);

    // Map & write directly into COHERENT_SHM
    let (ptr, is_shm) = mgr.map_memory(h1, 0, 128).unwrap();
    assert!(is_shm);
    // SAFETY: `ptr` points to 128 valid bytes inside `backing`.
    unsafe { core::ptr::write_bytes(ptr, 0xAB, 128) };
    assert_eq!(backing[0], 0xAB);

    // Buddy allocation (Tier 1: 8 MiB)
    let (s3, o3) = mgr.try_alloc_shm(h3, 8 * 1024 * 1024, |_| 0).unwrap();
    assert_eq!(s3, 0);
    assert_eq!(o3, 8 * 1024 * 1024);

    // Free all at destroy_seq = 50 -> quarantined until consumed >= 50
    assert!(mgr.free_memory(h1, 0, 50));
    assert!(mgr.free_memory(h2, 0, 50));
    assert!(mgr.free_memory(h3, 0, 50));
    assert!(!mgr.is_fully_coalesced());

    // Drain quarantine with consumed_seq = 50 -> full coalescing back to 2 x 16 MiB
    mgr.drain_quarantine(|_| 50);
    assert!(mgr.is_fully_coalesced());
}

#[test]
fn volatile_shm_read_and_persistent_shadow_flush() {
    let mut backing = vec![0u8; 16 * 1024 * 1024];
    let mut mgr = GuestMemoryManager::new(
        Some((backing.as_mut_ptr(), backing.len())),
        true,
        1,
        16 * 1024 * 1024,
        1,
        256,
        64,
    );
    let h_shm = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let (_, _) = mgr.try_alloc_shm(h_shm, 64, |_| 0).unwrap();
    let (ptr, is_shm) = mgr.map_memory(h_shm, 0, 64).unwrap();
    assert!(is_shm);
    // SAFETY: `ptr` points into `backing[0..64]`.
    unsafe {
        for i in 0..64usize {
            core::ptr::write_volatile(ptr.add(i), (i as u8).wrapping_mul(3));
        }
    }
    let mut copy = vec![0u8; 64];
    // SAFETY: Test-local buffer writes completed above.
    assert!(unsafe { mgr.copy_from_coherent_shm(h_shm, 0, &mut copy) });
    for (i, &b) in copy.iter().enumerate() {
        assert_eq!(b, (i as u8).wrapping_mul(3));
    }

    // Persistent HostShadow mapping flushes without calling vkUnmapMemory
    let h_shadow = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 1);
    mgr.register_host_alloc(h_shadow, 128, 2, true);
    let (sptr, is_shm2) = mgr.map_memory(h_shadow, 16, 32).unwrap();
    assert!(!is_shm2);
    // SAFETY: `sptr` points to 32 valid bytes in the shadow buffer.
    unsafe { core::ptr::write_bytes(sptr, 0x5A, 32) };
    let flushes = mgr.flush_all_mapped_shadows();
    assert_eq!(flushes.len(), 1);
    assert_eq!(flushes[0].0, h_shadow);
    assert_eq!(flushes[0].1, 16);
    assert_eq!(flushes[0].2, vec![0x5Au8; 32]);
}

#[test]
fn brokered_nonzero_slab_base_preserves_global_slab_id_and_heap_offset() {
    const SLAB_SZ: usize = 16 * 1024 * 1024;
    let mut backing = vec![0u8; 3 * SLAB_SZ];
    let mut mgr = GuestMemoryManager::new_with_slab_base(
        Some((backing.as_mut_ptr(), backing.len())),
        true,
        1,
        SLAB_SZ as u64,
        1, // leased super-slab #1 out of 0..3
        1,
        256,
        64,
    );
    assert!(mgr.is_coherent_shm_active());
    let h1 = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let (slab_id, offset) = mgr.try_alloc_shm(h1, 256, |_| 0).unwrap();
    assert_eq!(slab_id, 1);
    assert_eq!(offset, 0);

    let (ptr, is_shm) = mgr.map_memory(h1, 0, 256).unwrap();
    assert!(is_shm);
    // SAFETY: `ptr` points into super-slab 1 (`backing[SLAB_SZ..SLAB_SZ + 256]`).
    unsafe { core::ptr::write_bytes(ptr, 0xCC, 256) };
    assert_eq!(backing[0], 0);
    assert_eq!(backing[SLAB_SZ], 0xCC);
    assert_eq!(backing[SLAB_SZ + 255], 0xCC);

    assert!(mgr.free_memory(h1, 0, 10));
    mgr.drain_quarantine(|_| 10);
    assert!(mgr.is_fully_coalesced());
}

#[test]
fn shadow_flush_does_not_clobber_pending_gpu_readback_buffer() {
    let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
    let h_ubo = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let h_gpu_out = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 1);
    mgr.register_host_alloc(h_ubo, 64, 0, true);
    mgr.register_host_alloc(h_gpu_out, 64, 0, true);
    let _ = mgr.map_memory(h_ubo, 0, 64).unwrap();
    let _ = mgr.map_memory(h_gpu_out, 0, 64).unwrap();

    // Mark `h_gpu_out` as having pending GPU-written results waiting for readback.
    mgr.mark_pending_gpu_readback(h_gpu_out);

    // `flush_all_mapped_shadows` must flush `h_ubo` but skip `h_gpu_out` so stale CPU
    // bytes never overwrite GPU-produced output on the host!
    let flushes = mgr.flush_all_mapped_shadows();
    assert_eq!(flushes.len(), 1);
    assert_eq!(flushes[0].0, h_ubo);

    // Pending GPU readback list still returns `h_gpu_out`.
    let readbacks = mgr.take_pending_gpu_readback_shadows();
    assert_eq!(readbacks.len(), 1);
    assert_eq!(readbacks[0].0, h_gpu_out);
}

#[test]
fn page_dirty_shadow_flush_uploads_only_modified_pages_and_allows_sibling_suballoc() {
    let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
    let h_chunk = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    // Large 128 KiB sub-allocated DXVK chunk (32 pages of 4 KiB).
    mgr.register_host_alloc(h_chunk, 128 * 1024, 0, true);
    let (ptr, is_shm) = mgr.map_memory(h_chunk, 0, 128 * 1024).unwrap();
    assert!(!is_shm);

    // First submit with 0 CPU writes -> 0 bytes uploaded!
    assert!(mgr.flush_all_mapped_shadows().is_empty());

    // Mark pending GPU readback on chunk (e.g. sub-buffer A at page 0), while CPU writes
    // a new texture into sibling sub-buffer B at pages 10..12!
    mgr.mark_pending_gpu_readback(h_chunk);
    unsafe {
        core::ptr::write_bytes(ptr.add(10 * 4096), 0xEE, 2 * 4096);
    }
    let flushes = mgr.flush_all_mapped_shadows();
    assert_eq!(flushes.len(), 1);
    assert_eq!(flushes[0].1, 10 * 4096);
    assert_eq!(flushes[0].2.len(), 2 * 4096);

    // Next submit with no new CPU writes -> 0 bytes uploaded!
    assert!(mgr.flush_all_mapped_shadows().is_empty());
}

#[test]
fn shared_shm_pool_prevents_offset_collisions_across_devices() {
    let mut backing = vec![0u8; 32 * 1024 * 1024];
    let pool = Arc::new(Mutex::new(SharedShmPool::new(
        32 * 1024 * 1024,
        0,
        1,
        256,
        64,
    )));
    let mut dev1 = GuestMemoryManager::new_with_shared_pool(
        Some((backing.as_mut_ptr(), backing.len())),
        1,
        Some(pool.clone()),
    );
    let mut dev2 = GuestMemoryManager::new_with_shared_pool(
        Some((backing.as_mut_ptr(), backing.len())),
        1,
        Some(pool.clone()),
    );
    let h1 = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let h2 = HeliosHandle::pack(HandleType::DeviceMemory, 2, 1, 0);
    let (s1, o1) = dev1.try_alloc_shm(h1, 8 * 1024 * 1024, |_| 0).unwrap();
    let (s2, o2) = dev2.try_alloc_shm(h2, 8 * 1024 * 1024, |_| 0).unwrap();
    assert_eq!(s1, 0);
    assert_eq!(s2, 0);
    assert_ne!(
        o1, o2,
        "sibling VkDevices in same process must get disjoint SHM offsets"
    );
    drop(dev1);
    drop(dev2);
    assert!(pool.lock().is_fully_coalesced());
}

#[test]
fn shared_shm_pool_dynamic_chunk_growth_and_reclaim() {
    let next_off = Arc::new(Mutex::new(0u64));
    let released = Arc::new(Mutex::new(Vec::<(u16, u64, u64)>::new()));
    let next_off_c = next_off.clone();
    let released_c = released.clone();
    let acq: ShmChunkAcquirer = Arc::new(move |min_bytes: u64| {
        let chunk_sz = (min_bytes.div_ceil(8 * 1024 * 1024).next_power_of_two()) * 8 * 1024 * 1024;
        let mut off = next_off_c.lock();
        if *off + chunk_sz > 32 * 1024 * 1024 {
            return None;
        }
        let base = *off;
        *off += chunk_sz;
        Some((0u16, base, chunk_sz))
    });
    let rel: ShmChunkReleaser = Arc::new(move |slab_id, base, size| {
        released_c.lock().push((slab_id, base, size));
    });

    let mut backing = vec![0u8; 32 * 1024 * 1024];
    let pool = Arc::new(Mutex::new(SharedShmPool::new_with_dynamic_chunks(
        32 * 1024 * 1024,
        0,
        0, // Start with 0 upfront chunks!
        256,
        64,
        Some(acq),
        Some(rel),
    )));
    let mut dev = GuestMemoryManager::new_with_shared_pool(
        Some((backing.as_mut_ptr(), backing.len())),
        1,
        Some(pool.clone()),
    );
    // Idle device acquired 0 chunks so far!
    assert_eq!(*next_off.lock(), 0);

    // Two 8 MiB allocations grow dynamically to two 8 MiB chunks!
    let h1 = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let h2 = HeliosHandle::pack(HandleType::DeviceMemory, 2, 1, 0);
    let (s1, o1) = dev.try_alloc_shm(h1, 8 * 1024 * 1024, |_| 0).unwrap();
    let (s2, o2) = dev.try_alloc_shm(h2, 8 * 1024 * 1024, |_| 0).unwrap();
    assert_eq!((s1, o1), (0, 0));
    assert_eq!((s2, o2), (0, 8 * 1024 * 1024));

    // Free both and drain quarantine -> excess 2nd chunk released back to broker, 1 warm kept!
    dev.free_memory(h1, 0, 1);
    dev.free_memory(h2, 0, 1);
    dev.drain_quarantine(|_| 1);
    assert_eq!(released.lock().len(), 1);
    assert!(pool.lock().is_fully_coalesced());
}

#[test]
fn range_accurate_gpu_readback_only_pulls_written_sub_buffer_without_clobbering_siblings() {
    let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
    let h_chunk = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    // Simulate a 128 KiB DXVK persistently mapped HostShadow memory chunk containing:
    // - Buffer A at [4096..4160): 64 B query pool readback destination
    // - Buffer B at [65536..69632): 4 KiB sibling CPU->GPU upload buffer
    mgr.register_host_alloc(h_chunk, 128 * 1024, 0, true);
    let (ptr, is_shm) = mgr.map_memory(h_chunk, 0, 128 * 1024).unwrap();
    assert!(!is_shm);

    mgr.mark_pending_gpu_readback_range(h_chunk, 4096, 64);
    // SAFETY: `ptr` covers 128 KiB of valid shadow memory.
    unsafe {
        core::ptr::write_bytes(ptr.add(65536), 0xAB, 4096);
    }

    // Fence completion must ONLY pull [4096..4160) (64 bytes), NOT the whole 128 KiB chunk!
    let readbacks = mgr.take_pending_gpu_readback_shadows();
    assert_eq!(readbacks, vec![(h_chunk, 4096, 64)]);

    // Applying host readback bytes to Buffer A must leave Buffer B untouched and dirty for next submit!
    mgr.write_shadow_range(h_chunk, 4096, &[0x42u8; 64]);
    let flushes = mgr.flush_all_mapped_shadows();
    assert_eq!(flushes.len(), 1);
    assert_eq!(flushes[0].0, h_chunk);
    assert_eq!(flushes[0].1, 65536);
    assert_eq!(flushes[0].2, vec![0xABu8; 4096]);
}

#[test]
fn gpu_readback_preserves_concurrent_cpu_dirty_blocks_in_same_buffer() {
    let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
    let h_chunk = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    mgr.register_host_alloc(h_chunk, 16 * 1024, 0, true);
    let (ptr, is_shm) = mgr.map_memory(h_chunk, 0, 16 * 1024).unwrap();
    assert!(!is_shm);

    // CPU writes a fresh UBO into [512..768) while an overlapping GPU readback arrives for [0..1024).
    unsafe {
        core::ptr::write_bytes(ptr.add(512), 0x77, 256);
    }
    let stale_host = vec![0xCDu8; 1024];
    mgr.write_shadow_range_preserving_cpu_dirty(h_chunk, 0, &stale_host);

    // Untouched blocks [0..512) and [768..1024) must receive the GPU readback bytes,
    // while CPU-dirty block [512..768) MUST retain 0x77 and still flush on the next submit!
    let snap = unsafe { core::slice::from_raw_parts(ptr, 1024) };
    assert!(snap[0..512].iter().all(|&b| b == 0xCD));
    assert!(snap[512..768].iter().all(|&b| b == 0x77));
    assert!(snap[768..1024].iter().all(|&b| b == 0xCD));

    let flushes = mgr.flush_all_mapped_shadows();
    assert_eq!(flushes.len(), 1);
    assert_eq!(flushes[0].0, h_chunk);
    assert_eq!(flushes[0].1, 512);
    assert_eq!(flushes[0].2, vec![0x77u8; 256]);
}
