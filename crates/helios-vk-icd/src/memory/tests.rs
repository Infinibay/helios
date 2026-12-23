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
    // 946 MiB heap inside a 1024 MiB SHM -> 7 x 128 MiB slabs
    assert_eq!(
        compute_super_slab_geometry(946 * 1024 * 1024),
        (128 * 1024 * 1024, 7)
    );
    // 1970 MiB heap inside a 2048 MiB SHM -> 15 x 128 MiB slabs
    assert_eq!(
        compute_super_slab_geometry(1970 * 1024 * 1024),
        (128 * 1024 * 1024, 15)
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

    // Three 8 MiB allocations grow dynamically to three 8 MiB chunks!
    let h1 = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let h2 = HeliosHandle::pack(HandleType::DeviceMemory, 2, 1, 0);
    let h3 = HeliosHandle::pack(HandleType::DeviceMemory, 3, 1, 0);
    let (s1, o1) = dev.try_alloc_shm(h1, 8 * 1024 * 1024, |_| 0).unwrap();
    let (s2, o2) = dev.try_alloc_shm(h2, 8 * 1024 * 1024, |_| 0).unwrap();
    let (s3, o3) = dev.try_alloc_shm(h3, 8 * 1024 * 1024, |_| 0).unwrap();
    assert_eq!((s1, o1), (0, 0));
    assert_eq!((s2, o2), (0, 8 * 1024 * 1024));
    assert_eq!((s3, o3), (0, 16 * 1024 * 1024));

    // Free 2 of 3 chunks and drain -> 1 excess coalesced chunk released, leaving 2 buddies (1 busy + 1 warm).
    dev.free_memory(h1, 0, 1);
    dev.free_memory(h2, 0, 1);
    dev.drain_quarantine(|_| 1);
    assert_eq!(released.lock().len(), 1);

    // Free the 3rd chunk -> 2 warm chunks are retained (0 additional broker releases, zero thrash!).
    dev.free_memory(h3, 0, 2);
    dev.drain_quarantine(|_| 2);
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

#[test]
fn write_watch_dirty_bitset_scans_only_dirty_os_pages_and_coalesces_across_pages() {
    let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
    let h_big = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    // 512 KiB allocation (128 OS 4 KiB pages -> spans 2 u64 words in `dirty_os_page_bits`).
    let alloc_len = 512 * 1024usize;
    mgr.register_host_alloc(h_big, alloc_len as u64, 0, true);
    let (ptr, is_shm) = mgr.map_memory(h_big, 0, alloc_len as u64).unwrap();
    assert!(!is_shm);
    mgr.enable_simulated_write_watch(h_big);

    // 1. Zero dirty OS pages -> zero flushes.
    assert!(mgr.flush_all_mapped_shadows().is_empty());

    // 2. Write across the OS page boundary [4096 - 256 .. 4096 + 256) (pages 0 & 1)
    //    AND write a single 256 B block in word #1 (page 70 = 286,720).
    let p70_off = 70 * 4096 + 512;
    unsafe {
        core::ptr::write_bytes(ptr.add(4096 - 256), 0x33, 512);
        core::ptr::write_bytes(ptr.add(p70_off), 0x99, 256);
    }
    mgr.mark_simulated_dirty_range(h_big, 4096 - 256, 4096 + 256);
    mgr.mark_simulated_dirty_range(h_big, p70_off, p70_off + 256);

    let flushes = mgr.flush_all_mapped_shadows();
    // Consecutive 256 B blocks across OS pages 0 and 1 must coalesce into one 512 B upload!
    assert_eq!(flushes.len(), 2);
    assert_eq!(flushes[0].1, (4096 - 256) as u64);
    assert_eq!(flushes[0].2, vec![0x33u8; 512]);
    assert_eq!(flushes[1].1, p70_off as u64);
    assert_eq!(flushes[1].2, vec![0x99u8; 256]);

    // 3. After flush, all dirty bits are cleared -> next flush emits nothing.
    assert!(mgr.flush_all_mapped_shadows().is_empty());
}

#[test]
fn write_watch_preserves_256b_cpu_dirty_blocks_during_gpu_readback_and_subpage_flushes() {
    let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
    let h_chunk = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    mgr.register_host_alloc(h_chunk, 32 * 1024, 0, true);
    let (ptr, is_shm) = mgr.map_memory(h_chunk, 0, 32 * 1024).unwrap();
    assert!(!is_shm);
    mgr.enable_simulated_write_watch(h_chunk);

    // CPU writes 256 B block [512..768) inside OS page 0; OS page 1 [4096..8192) is untouched.
    unsafe {
        core::ptr::write_bytes(ptr.add(512), 0x77, 256);
    }
    mgr.mark_simulated_dirty_range(h_chunk, 512, 768);

    // GPU readback arrives spanning BOTH dirty OS page 0 and clean OS page 1 ([0..8192)).
    let gpu_data = vec![0xCDu8; 8192];
    mgr.write_shadow_range_preserving_cpu_dirty(h_chunk, 0, &gpu_data);

    // Simulate OS marking pages 0 & 1 dirty from our own `copy_from_slice` writeback.
    mgr.mark_simulated_dirty_range(h_chunk, 0, 8192);

    // Untouched blocks on both OS page 0 and clean OS page 1 received GPU bytes,
    // while CPU-dirty 256 B block [512..768) was NOT clobbered!
    let snap = unsafe { core::slice::from_raw_parts(ptr, 8192) };
    assert!(snap[0..512].iter().all(|&b| b == 0xCD));
    assert!(snap[512..768].iter().all(|&b| b == 0x77));
    assert!(snap[768..8192].iter().all(|&b| b == 0xCD));

    // Next flush uploads ONLY the 256 B CPU-dirty block [512..768) — ZERO re-upload of GPU bytes!
    let flushes = mgr.flush_all_mapped_shadows();
    assert_eq!(flushes.len(), 1);
    assert_eq!(flushes[0].1, 512);
    assert_eq!(flushes[0].2, vec![0x77u8; 256]);

    // Sub-page `vkFlushMappedMemoryRanges` on [0..2048) must NOT clear OS page 0's dirty bit
    // while a sibling write sits at [2048..2304) on the same 4 KiB OS page!
    unsafe {
        core::ptr::write_bytes(ptr.add(0), 0x11, 256);
        core::ptr::write_bytes(ptr.add(2048), 0x22, 256);
    }
    mgr.mark_simulated_dirty_range(h_chunk, 0, 2304);
    let explicit = mgr.read_shadow_range(h_chunk, 0, 2048).unwrap();
    assert_eq!(explicit.0, 0);
    assert_eq!(explicit.1.len(), 2048);

    // Subsequent submit must STILL flush the sibling [2048..2304) block!
    let rem_flushes = mgr.flush_all_mapped_shadows();
    assert_eq!(rem_flushes.len(), 1);
    assert_eq!(rem_flushes[0].1, 2048);
    assert_eq!(rem_flushes[0].2, vec![0x22u8; 256]);
}

#[test]
fn active_shadow_tracking_stays_exact_across_map_unmap_readback_and_free() {
    let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
    assert!(!mgr.has_mapped_shadows());
    assert!(!mgr.has_pending_gpu_readbacks());

    let h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 77);
    mgr.register_host_alloc(h, 4096, 1, true);
    assert!(!mgr.has_mapped_shadows());
    assert!(!mgr.has_pending_gpu_readbacks());

    let (_ptr, is_shm) = mgr.map_memory(h, 0, 4096).unwrap();
    assert!(!is_shm);
    assert!(mgr.has_mapped_shadows());

    mgr.mark_storage_writable_range(h, 0, 1024);
    mgr.mark_storage_shadows_pending_readback();
    assert!(mgr.has_pending_gpu_readbacks());

    let pending = mgr.take_pending_gpu_readback_shadows();
    assert_eq!(pending, vec![(h, 0, 1024)]);
    assert!(!mgr.has_pending_gpu_readbacks());

    // Unmapping removes from mapped_shadow_handles.
    let _ = mgr.unmap_memory(h);
    assert!(!mgr.has_mapped_shadows());

    // Re-mark pending while unmapped, then free: all tracking lists clear cleanly.
    mgr.mark_pending_gpu_readback_range(h, 512, 256);
    assert!(mgr.has_pending_gpu_readbacks());
    assert!(mgr.free_memory(h, 0, 1));
    assert!(!mgr.has_mapped_shadows());
    assert!(!mgr.has_pending_gpu_readbacks());
    assert!(mgr.flush_all_mapped_shadows().is_empty());
    assert!(mgr.take_pending_gpu_readback_shadows().is_empty());
}

#[test]
fn flush_shadow_range_uploads_only_dirty_blocks_and_bounds_check_is_o1() {
    let mut mgr = GuestMemoryManager::new(None, false, 1, 0, 0, 256, 64);
    let h = HeliosHandle(0x1357);
    let size = 128 * 1024u64; // > 64 KiB so initial_flush_pending == false
    mgr.register_host_alloc(h, size, 1, true);
    let (ptr, is_shm) = mgr.map_memory(h, 0, ash::vk::WHOLE_SIZE).unwrap();
    assert!(!is_shm);
    assert_eq!(
        mgr.shadow_range_bounds(h, 0, ash::vk::WHOLE_SIZE),
        Some((0, size))
    );
    assert_eq!(mgr.shadow_range_bounds(h, 4096, 8192), Some((4096, 8192)));
    assert_eq!(mgr.shadow_range_bounds(h, size, 1), None);

    // Touch only 16 bytes inside a 128 KiB buffer and flush WHOLE_SIZE: must upload only 256 B!
    unsafe {
        core::ptr::write_bytes(ptr.add(40_960), 0x7A, 16);
    }
    let dirty = mgr.flush_shadow_range(h, 0, ash::vk::WHOLE_SIZE);
    assert_eq!(dirty.len(), 1);
    assert_eq!(dirty[0].0, 40_960);
    assert_eq!(dirty[0].1.len(), 256);
    assert!(mgr.flush_shadow_range(h, 0, ash::vk::WHOLE_SIZE).is_empty());
}

#[test]
fn coalesced_shadow_flush_bridges_small_gaps_only_without_pending_readback() {
    let mut mgr = GuestMemoryManager::new(None, false, 1, 0, 0, 256, 64);
    let h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 9);
    mgr.register_host_alloc(h, 128 * 1024, 1, true);
    let (ptr, is_shm) = mgr.map_memory(h, 0, 128 * 1024).unwrap();
    assert!(!is_shm);
    mgr.enable_simulated_write_watch(h);

    // 1. Without pending GPU readbacks: two dirty 256 B blocks separated by a 2 KiB gap
    //    collapse into ONE contiguous [0..2560) range when `max_merge_gap == 4096`.
    unsafe {
        core::ptr::write_bytes(ptr.add(0), 0x11, 256);
        core::ptr::write_bytes(ptr.add(2304), 0x22, 256);
    }
    mgr.mark_simulated_dirty_range(h, 0, 256);
    mgr.mark_simulated_dirty_range(h, 2304, 2560);
    let merged = mgr.flush_all_mapped_shadows_coalesced(4096);
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].1, 0);
    assert_eq!(merged[0].2.len(), 2560);
    assert!(merged[0].2[256..2304].iter().all(|&b| b == 0));

    // 2. With a pending GPU readback in the gap [512..768): MUST enforce `gap = 0` so the
    //    untouched GPU-written gap is NEVER overwritten by CPU shadow bytes!
    mgr.mark_pending_gpu_readback_range(h, 512, 256);
    unsafe {
        core::ptr::write_bytes(ptr.add(0), 0x33, 256);
        core::ptr::write_bytes(ptr.add(2304), 0x44, 256);
    }
    mgr.mark_simulated_dirty_range(h, 0, 256);
    mgr.mark_simulated_dirty_range(h, 2304, 2560);
    let exact = mgr.flush_all_mapped_shadows_coalesced(4096);
    assert_eq!(exact.len(), 2);
    assert_eq!(exact[0].1, 0);
    assert_eq!(exact[0].2, vec![0x33u8; 256]);
    assert_eq!(exact[1].1, 2304);
    assert_eq!(exact[1].2, vec![0x44u8; 256]);
}

#[test]
fn any_host_shadow_active_tracks_register_free_and_drop() {
    let mut backing = vec![0u8; 16 * 1024 * 1024];
    let h_shm = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 100);
    let h_vram = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 101);
    let h_shadow1 = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 102);
    let h_shadow2 = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 103);

    {
        let mut mgr = GuestMemoryManager::new(
            Some((backing.as_mut_ptr(), backing.len())),
            true,
            1,
            16 * 1024 * 1024,
            1,
            256,
            64,
        );
        // Pure COHERENT_SHM + device-local VRAM allocations keep the lock-free bypass active.
        assert!(!GuestMemoryManager::any_host_shadow_active());
        assert!(mgr.try_alloc_shm(h_shm, 4096, |_| 0).is_some());
        mgr.register_host_alloc(h_vram, 64 * 1024, 0, false);
        assert!(!GuestMemoryManager::any_host_shadow_active());

        // First host-visible HostShadow activates tracking.
        mgr.register_host_alloc(h_shadow1, 4096, 1, true);
        assert!(GuestMemoryManager::any_host_shadow_active());

        // Re-registering the same handle must not leak a count.
        mgr.register_host_alloc(h_shadow1, 8192, 1, true);
        assert!(GuestMemoryManager::any_host_shadow_active());

        // Freeing h_shadow1 returns count to 0.
        assert!(mgr.free_memory(h_shadow1, 0, 1));
        assert!(!GuestMemoryManager::any_host_shadow_active());

        // Leaving h_shadow2 live until Drop must also decrement back to 0.
        mgr.register_host_alloc(h_shadow2, 4096, 1, true);
        assert!(GuestMemoryManager::any_host_shadow_active());
    }
    assert!(!GuestMemoryManager::any_host_shadow_active());
}
