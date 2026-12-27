//! Canonical 22-stage deterministic reverse-order `VmVkDevice` teardown (Spec 03 §5.1).

use super::*;

impl VmVkDevice {
    /// Executes the exact 22-stage reverse-order Vulkan teardown. Idempotent.
    ///
    /// - Stage 0 stops and joins the async `RetirePoller` thread BEFORE any semaphores/pools are freed!
    /// - Stage 1 skips `device_wait_idle()` when `self.device_lost == true` (Spec 03 §5.1 / Spec 05 §2.4).
    /// - Stage 19 frees all pre-imported `COHERENT_SHM` super-slab `VkDeviceMemory` handles
    ///   **BEFORE** Stage 22 drops `shm_keepalive` (`VUID-vkFreeMemory-memory-00677`)!
    pub fn destroy(&mut self, status_block: Option<StatusBlockRef<'_>>) {
        if self.destroyed {
            return;
        }
        // Stage 0: Mark destroyed and stop/join background RetirePoller before touching Vulkan handles.
        self.destroyed = true;
        if let Some(ref mut poller) = self.retire_poller {
            poller.stop_and_join();
        }
        self.retire_poller = None;

        // Stage 0.5: Signal every swapchain's external timeline semaphore up to its highest
        // issued value BEFORE `device_wait_idle()` so that if `infinigpu-host` restarted or
        // disconnected while a GPU submit was waiting on `(sc.timeline_sem, render_done - 1)`,
        // `device_wait_idle()` cannot deadlock the SHM queue forever.
        if !self.device_lost {
            let sems: Vec<(vk::Semaphore, u64)> = self
                .swapchains
                .values()
                .map(|sc| (sc.timeline_sem, sc.timeline_counter.saturating_mul(2)))
                .collect();
            for (sem, target) in sems {
                self.signal_timeline_semaphore_to_at_least(sem, target);
            }
        }

        // Stage 1: Wait for host GPU idle ONLY if device is not already lost.
        if !self.device_lost {
            // SAFETY: `self.device` is healthy and valid.
            let _ = unsafe { self.device.device_wait_idle() };
        }

        // Stage 2: Free per-queue command buffers, internal timeline semaphores & timestamp pools.
        for qs in self.queues.values_mut() {
            let cbs: Vec<vk::CommandBuffer> = qs.cmd_ring.drain(..).map(|(cb, _)| cb).collect();
            if !cbs.is_empty() {
                // SAFETY: `cbs` came from `qs.cmd_pool`.
                unsafe {
                    self.device.free_command_buffers(qs.cmd_pool, &cbs);
                }
            }
            // SAFETY: `qs.recycle_sem` belongs to `self.device`.
            unsafe {
                self.device.destroy_semaphore(qs.recycle_sem, None);
            }
            if qs.ts_query_pool != vk::QueryPool::null() {
                // SAFETY: `qs.ts_query_pool` belongs to `self.device`.
                unsafe {
                    self.device.destroy_query_pool(qs.ts_query_pool, None);
                }
                qs.ts_query_pool = vk::QueryPool::null();
            }
        }

        // Stage 3: Framebuffers.
        for fb in self.framebuffers.drain_live() {
            // SAFETY: `fb` belongs to `self.device`.
            unsafe {
                self.device.destroy_framebuffer(fb, None);
            }
        }

        // Stage 4: Render passes.
        for rp in self.render_passes.drain_live() {
            // SAFETY: `rp` belongs to `self.device`.
            unsafe {
                self.device.destroy_render_pass(rp, None);
            }
        }

        // Stage 5: Pipelines (including GPL libraries).
        for p in self.pipelines.drain_live() {
            // SAFETY: `p` belongs to `self.device`.
            unsafe {
                self.device.destroy_pipeline(p, None);
            }
        }

        // Stage 6: Pipeline layouts.
        for pl in self.pipeline_layouts.drain_live() {
            // SAFETY: `pl` belongs to `self.device`.
            unsafe {
                self.device.destroy_pipeline_layout(pl, None);
            }
        }

        // Stage 7: Merge & persist live pipeline caches only when new pipelines were compiled,
        // skipping redundant multi-MB serialization + fsync on read-only / lifecycle devices.
        let live_caches = self.pipeline_caches.drain_live();
        if self.shared_pipeline_cache != vk::PipelineCache::null()
            && !self.device_lost
            && self.pipeline_cache_dirty
        {
            if !live_caches.is_empty() {
                // SAFETY: `self.shared_pipeline_cache` and `live_caches` belong to `self.device`.
                let _ = unsafe {
                    self.device
                        .merge_pipeline_caches(self.shared_pipeline_cache, &live_caches)
                };
            }
            // Query size first so an oversized driver cache never allocates > max_blob_bytes.
            let mut blob_size: usize = 0;
            // SAFETY: `self.shared_pipeline_cache` belongs to `self.device`.
            let size_res = unsafe {
                (self.device.fp_v1_0().get_pipeline_cache_data)(
                    self.device.handle(),
                    self.shared_pipeline_cache,
                    &mut blob_size,
                    std::ptr::null_mut(),
                )
            };
            if size_res == vk::Result::SUCCESS
                && blob_size > 0
                && blob_size <= self.pipeline_cas.max_blob_bytes()
            {
                let mut blob = vec![0u8; blob_size];
                let mut read_size = blob_size;
                // SAFETY: `blob` is writable for `read_size` bytes.
                let data_res = unsafe {
                    (self.device.fp_v1_0().get_pipeline_cache_data)(
                        self.device.handle(),
                        self.shared_pipeline_cache,
                        &mut read_size,
                        blob.as_mut_ptr().cast(),
                    )
                };
                if data_res == vk::Result::SUCCESS {
                    blob.truncate(read_size);
                    let _ = self.pipeline_cas.store_host_generated_blob(&blob);
                }
            }
        }
        for pc in live_caches {
            // SAFETY: `pc` belongs to `self.device`.
            unsafe {
                self.device.destroy_pipeline_cache(pc, None);
            }
        }
        if self.shared_pipeline_cache != vk::PipelineCache::null() {
            // SAFETY: `self.shared_pipeline_cache` belongs to `self.device`.
            unsafe {
                self.device
                    .destroy_pipeline_cache(self.shared_pipeline_cache, None);
            }
            self.shared_pipeline_cache = vk::PipelineCache::null();
        }

        // Stage 8: Descriptor sets & descriptor pools (incl. chained overflow pools).
        let _ = self.descriptor_sets.drain_live();
        for dp_entry in self.descriptor_pools.drain_live() {
            for pool in dp_entry.pools {
                // SAFETY: `pool` belongs to `self.device`.
                unsafe {
                    self.device.destroy_descriptor_pool(pool, None);
                }
            }
        }

        // Stage 9: Descriptor set layouts.
        for dsl in self.descriptor_set_layouts.drain_live() {
            // SAFETY: `dsl` belongs to `self.device`.
            unsafe {
                self.device.destroy_descriptor_set_layout(dsl, None);
            }
        }

        // Stage 10: Shader modules.
        for sh in self.shader_modules.drain_live() {
            // SAFETY: `sh.vk_module` belongs to `self.device`.
            unsafe {
                self.device.destroy_shader_module(sh.vk_module, None);
            }
        }

        // Stage 11: Samplers.
        for s in self.samplers.drain_live() {
            // SAFETY: `s` belongs to `self.device`.
            unsafe {
                self.device.destroy_sampler(s, None);
            }
        }

        // Stage 12: Sampler YCbCr conversions.
        for y in self.ycbcr_conversions.drain_live() {
            // SAFETY: `y` belongs to `self.device`.
            unsafe {
                self.device.destroy_sampler_ycbcr_conversion(y, None);
            }
        }

        // Stage 13: Image views (strictly BEFORE swapchains & images!).
        for iv in self.image_views.drain_live() {
            // SAFETY: `iv` belongs to `self.device`.
            unsafe {
                self.device.destroy_image_view(iv, None);
            }
        }

        // Stage 14: Buffer views (strictly BEFORE buffers!).
        for bv in self.buffer_views.drain_live() {
            // SAFETY: `bv` belongs to `self.device`.
            unsafe {
                self.device.destroy_buffer_view(bv, None);
            }
        }

        // Stage 14b: Acceleration structures (strictly BEFORE backing buffers & memory!).
        let live_ases = self.acceleration_structures.drain_live();
        if let Some(ref as_ext) = self.acceleration_structure_ext {
            for vk_as in live_ases {
                // SAFETY: `vk_as` belongs to `self.device` and backing `VkBuffer`s are still live.
                unsafe {
                    as_ext.destroy_acceleration_structure(vk_as, None);
                }
            }
        }

        // Stage 15: Swapchains (unregister HPRS, close exported FDs, destroy images & memory).
        let scs = self.swapchains.drain_live();
        for sc in scs {
            self.destroy_swapchain_entry(sc, status_block);
        }

        // Stage 16: Standalone images.
        for img in self.images.drain_live() {
            if !img.owned_by_swapchain {
                // SAFETY: `img.vk_image` belongs to `self.device`.
                unsafe {
                    self.device.destroy_image(img.vk_image, None);
                }
            }
        }

        // Stage 17: Buffers (materialized host VkBuffers; deferred descriptors simply drop).
        for buf in self.buffers.drain_live() {
            if let Some(vb) = buf.vk_buffer {
                // SAFETY: `vb` belongs to `self.device`.
                unsafe {
                    self.device.destroy_buffer(vb, None);
                }
            }
        }

        // Stage 18: Query pools, events, semaphores, fences.
        for qp in self.query_pools.drain_live() {
            // SAFETY: `qp.vk_pool` belongs to `self.device`.
            unsafe {
                self.device.destroy_query_pool(qp.vk_pool, None);
            }
        }
        for ev in self.events.drain_live() {
            // SAFETY: `ev` belongs to `self.device`.
            unsafe {
                self.device.destroy_event(ev, None);
            }
        }
        for sem in self.semaphores.drain_live() {
            // SAFETY: `sem.vk_semaphore` belongs to `self.device`.
            unsafe {
                self.device.destroy_semaphore(sem.vk_semaphore, None);
            }
        }
        for f in self.fences.drain_live() {
            // SAFETY: `f.vk_fence` belongs to `self.device`.
            unsafe {
                self.device.destroy_fence(f.vk_fence, None);
            }
        }

        // Stage 19: Device memory (regular + ALL pre-imported COHERENT_SHM super-slabs BEFORE munmap!).
        for backing in self.memories.drain_live() {
            if let MemoryBacking::HostAllocated {
                vk_memory,
                size,
                is_device_local,
                mapped_ptr,
                ..
            } = backing
            {
                // SAFETY: `vk_memory` belongs to `self.device`; unmap persistent mapping before free.
                unsafe {
                    if !mapped_ptr.is_null() {
                        self.device.unmap_memory(vk_memory);
                    }
                    self.device.free_memory(vk_memory, None);
                }
                if is_device_local {
                    self.vram_ledger.release(&self.vm_id, size, status_block);
                }
            }
        }
        self.host_device_memory_count = 0;
        if let Some(ref mut importer) = self.coherent_shm {
            // CRITICAL (`VUID-vkFreeMemory-memory-00677`): free imported host-pointer memory
            // BEFORE dropping `self.coherent_shm` / `self.shm_keepalive` at Stage 22!
            importer.destroy_all(&self.device);
        }

        // Stage 20: Per-queue command pools.
        for (_, qs) in self.queues.drain() {
            // SAFETY: `qs.cmd_pool` belongs to `self.device`.
            unsafe {
                self.device.destroy_command_pool(qs.cmd_pool, None);
            }
        }

        // Stage 21: Logical VkDevice.
        // SAFETY: Every child object created from `self.device` has been destroyed in Stages 2..20.
        unsafe {
            self.device.destroy_device(None);
        }

        // Stage 22: Drop COHERENT_SHM keepalive (now safe to munmap!) & keep ledger clean.
        self.coherent_shm = None;
        self.shm_keepalive = None;
    }
}
