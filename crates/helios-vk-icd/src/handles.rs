//! Client-side generational 64-bit Vulkan handle allocator (`HeliosHandle`),
//! quarantined slot recycling, `HostStatusBlock::sync_slots` allocation, and
//! cross-queue `(origin_queue, origin_seq)` causal dependency tracking (Specs 02, 03, 04).

use helios_proto::handle::{handle_caps, HandleType, HeliosHandle};
use helios_shm::layout::SYNC_SLOT_COUNT;
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// Per-type generational slab allocator on the guest ICD side.
///
/// Freed slots enter per-queue FIFO quarantines tagged with `destroy_seq` and are returned to
/// `free_list` as soon as `consumed_cmd_seq(origin_queue) >= destroy_seq`, so one slow queue
/// NEVER head-of-line blocks reclamation for faster queues.
#[derive(Debug)]
struct TypeAllocator {
    ty: HandleType,
    device_slot: u8,
    max_slots: usize,
    next_fresh: u32,
    generations: Vec<u16>,
    free_list: Vec<u32>,
    quarantine_by_queue: HashMap<u16, VecDeque<(u32, u64)>>, // queue -> (slot_index, destroy_seq)
}

impl TypeAllocator {
    fn new(ty: HandleType, device_slot: u8, max_slots: usize) -> Self {
        Self {
            ty,
            device_slot,
            max_slots,
            next_fresh: 0,
            generations: Vec::new(),
            free_list: Vec::new(),
            quarantine_by_queue: HashMap::new(),
        }
    }

    fn drain_quarantine(&mut self, mut consumed_fn: impl FnMut(u16) -> u64) {
        self.quarantine_by_queue.retain(|&q, deque| {
            let consumed = consumed_fn(q);
            while let Some(&(slot, destroy_seq)) = deque.front() {
                if consumed >= destroy_seq {
                    deque.pop_front();
                    self.free_list.push(slot);
                } else {
                    break;
                }
            }
            !deque.is_empty()
        });
    }

    fn alloc(&mut self, consumed_fn: impl FnMut(u16) -> u64) -> Option<HeliosHandle> {
        self.drain_quarantine(consumed_fn);
        if let Some(slot) = self.free_list.pop() {
            let gen = self.generations[slot as usize];
            return Some(HeliosHandle::pack(self.ty, self.device_slot, gen, slot));
        }
        let idx = self.next_fresh as usize;
        if idx >= self.max_slots {
            return None;
        }
        self.next_fresh += 1;
        self.generations.push(1);
        Some(HeliosHandle::pack(self.ty, self.device_slot, 1, idx as u32))
    }

    fn free_quarantined(&mut self, handle: HeliosHandle, origin_queue: u16, destroy_seq: u64) {
        if let Ok((slot, gen)) = handle.validate(self.ty, self.device_slot) {
            if let Some(cur) = self.generations.get_mut(slot as usize) {
                if *cur == gen {
                    *cur = HeliosHandle::next_generation(*cur);
                    self.quarantine_by_queue
                        .entry(origin_queue)
                        .or_default()
                        .push_back((slot, destroy_seq));
                }
            }
        }
    }

    #[cfg(test)]
    fn quarantined_len(&self) -> usize {
        self.quarantine_by_queue.values().map(VecDeque::len).sum()
    }
}

/// Causal dependency stamp recorded on a handle when mutated/created on `origin_queue` at `origin_seq`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OriginStamp {
    pub origin_queue: u16,
    pub origin_seq: u64,
}

/// Guest-side fence tracking state (monotonic `fence_epoch` prevents async `vkResetFences`
/// and `sync_slot` reuse ABA).
#[derive(Clone, Copy, Debug)]
pub struct FenceState {
    pub sync_slot: u16,
    pub expected_epoch: u64,
    pub signaled_at_create: bool,
    pub origin: OriginStamp,
}

impl FenceState {
    /// Initializes a fence state whose `expected_epoch` is strictly greater than the current
    /// value stored in `HostStatusBlock::sync_slots[sync_slot]`, eliminating ABA races when
    /// a freed `sync_slot` is recycled for a new fence (H3 fix).
    #[inline]
    pub fn new(
        sync_slot: u16,
        current_slot_val: u64,
        signaled_at_create: bool,
        origin: OriginStamp,
    ) -> Self {
        Self {
            sync_slot,
            expected_epoch: current_slot_val.saturating_add(1),
            signaled_at_create,
            origin,
        }
    }
}

/// Refcounted host semaphore payload shared across exported/imported `VK_KHR_external_semaphore_win32`
/// aliases so destroying an alias never prematurely destroys a still-referenced host semaphore.
#[derive(Clone, Copy, Debug)]
pub struct HostSemaphoreRef {
    pub ref_count: usize,
    pub is_timeline: bool,
    pub sync_slot: u16,
    pub origin: OriginStamp,
}

/// Optional `VK_KHR_external_semaphore_win32` export state attached to an exportable `VkSemaphore`.
#[derive(Debug)]
pub struct Win32ExportInfo {
    pub handle_types: u32,
    pub master_handle: isize,
    pub dw_access: u32,
    pub inherit_handle: bool,
    pub name_utf16: Option<Vec<u16>>,
}

impl Drop for Win32ExportInfo {
    fn drop(&mut self) {
        if self.master_handle != 0 {
            crate::vk13::close_win32_handle_raw(self.master_handle);
            self.master_handle = 0;
        }
    }
}

/// Guest-side semaphore tracking state (supporting permanent & temporary external payload aliasing).
#[derive(Debug)]
pub struct SemaphoreState {
    pub permanent_host_handle: HeliosHandle,
    pub temporary_host_handle: Option<HeliosHandle>,
    pub is_timeline: bool,
    pub sync_slot: u16,
    pub origin: OriginStamp,
    pub win32_export: Option<Box<Win32ExportInfo>>,
}

impl SemaphoreState {
    #[inline]
    pub fn active_host_handle(&self) -> HeliosHandle {
        self.temporary_host_handle
            .unwrap_or(self.permanent_host_handle)
    }
}

/// Guest-side buffer metadata cached locally for Class A `vkGetBufferMemoryRequirements`
/// and `vkBindBufferMemory`.
#[derive(Clone, Copy, Debug)]
pub struct BufferMeta {
    pub size: u64,
    pub usage: u32,
    pub flags: u32,
    pub bound_memory: HeliosHandle,
    pub bound_offset: u64,
    pub cached_device_address: Option<u64>,
    pub origin: OriginStamp,
}

/// Guest-side acceleration structure metadata cached locally for zero-RPC
/// `vkGetAccelerationStructureDeviceAddressKHR` and exact `HostShadow` GPU-write tracking.
#[derive(Clone, Copy, Debug)]
pub struct AccelerationStructureMeta {
    pub buffer: HeliosHandle,
    pub offset: u64,
    pub size: u64,
    pub device_address: u64,
}

/// Guest-side image metadata cached locally.
#[derive(Clone, Copy, Debug)]
pub struct ImageMeta {
    pub format: i32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub usage: u32,
    pub tiling: i32,
    pub cached_reqs: Option<(u64, u64, u32)>,
    pub origin: OriginStamp,
}

/// Process-shared pool of `HostStatusBlock::sync_slots[start..end]` so multiple `VkDevice`s
/// sharing one `TransportClient` within the same guest process never collide on fence/semaphore slots.
#[derive(Debug)]
pub struct SharedSyncSlotPool {
    sync_slot_start: u16,
    sync_slot_end: u16,
    free_sync_slots: Vec<u16>,
    quarantined_sync_slots: HashMap<u16, VecDeque<(u16, u64)>>,
}

impl SharedSyncSlotPool {
    pub fn new(sync_start: u16, sync_end: u16) -> Self {
        let max_limit = (GUEST_SYNC_SLOT_LIMIT as usize).min(SYNC_SLOT_COUNT) as u16;
        let clamped_start = sync_start.min(max_limit);
        let clamped_end = sync_end.min(max_limit).max(clamped_start);
        let free_sync_slots: Vec<u16> = (clamped_start..clamped_end).rev().collect();
        Self {
            sync_slot_start: clamped_start,
            sync_slot_end: clamped_end,
            free_sync_slots,
            quarantined_sync_slots: HashMap::new(),
        }
    }

    pub fn drain_quarantine(&mut self, mut consumed_fn: impl FnMut(u16) -> u64) {
        let start = self.sync_slot_start;
        let end = self.sync_slot_end;
        let free = &mut self.free_sync_slots;
        self.quarantined_sync_slots.retain(|&q, deque| {
            let consumed = consumed_fn(q);
            while let Some(&(slot, destroy_seq)) = deque.front() {
                if consumed >= destroy_seq {
                    deque.pop_front();
                    if slot >= start && slot < end && !free.contains(&slot) {
                        free.push(slot);
                    }
                } else {
                    break;
                }
            }
            !deque.is_empty()
        });
    }

    pub fn alloc_with_consumed(&mut self, consumed_fn: impl FnMut(u16) -> u64) -> u16 {
        self.drain_quarantine(consumed_fn);
        self.free_sync_slots.pop().unwrap_or(u16::MAX)
    }

    pub fn alloc(&mut self) -> u16 {
        self.free_sync_slots.pop().unwrap_or(u16::MAX)
    }

    pub fn free_quarantined(&mut self, slot: u16, destroy_queue: u16, destroy_seq: u64) {
        if slot >= self.sync_slot_start && slot < self.sync_slot_end {
            self.quarantined_sync_slots
                .entry(destroy_queue)
                .or_default()
                .push_back((slot, destroy_seq));
        }
    }

    pub fn free_immediate(&mut self, slot: u16) {
        if slot >= self.sync_slot_start
            && slot < self.sync_slot_end
            && !self.free_sync_slots.contains(&slot)
        {
            self.free_sync_slots.push(slot);
        }
    }
}

/// Device-scoped handle, sync-slot, and causal-origin registry.
pub struct DeviceHandleTable {
    device_slot: u8,
    allocators: HashMap<u8, TypeAllocator>,
    /// Shared pool of indices in `HostStatusBlock::sync_slots[sync_slot_start..sync_slot_end]`.
    sync_slots: Arc<Mutex<SharedSyncSlotPool>>,
    pub fences: HashMap<u64, FenceState>,
    pub semaphores: HashMap<u64, SemaphoreState>,
    pub host_semaphore_refs: HashMap<u64, HostSemaphoreRef>,
    pub buffers: HashMap<u64, BufferMeta>,
    /// Tracks `(buffer_handle, offset, range)` for live `VkBufferView`s so `STORAGE_TEXEL_BUFFER`
    /// descriptor updates register exact sub-ranges instead of whole 16 MiB buffer pools.
    pub buffer_views: HashMap<u64, (HeliosHandle, u64, u64)>,
    pub images: HashMap<u64, ImageMeta>,
    pub acceleration_structures: HashMap<u64, AccelerationStructureMeta>,
    pub handle_origins: HashMap<u64, OriginStamp>,
    /// Tracks raw `*mut IcdCommandBuffer` addresses owned by each `VkCommandPool` so
    /// `vkResetCommandPool` and `vkDestroyCommandPool` reset/free them without leaking (M2 fix).
    pub pool_command_buffers: HashMap<u64, Vec<usize>>,
    /// Tracks `VkDescriptorSet` handles allocated from each `VkDescriptorPool` so
    /// `vkResetDescriptorPool` and `vkDestroyDescriptorPool` quarantine-free them without leaking.
    pub pool_descriptor_sets: HashMap<u64, Vec<HeliosHandle>>,
}

/// Upper bound of guest-allocated sync slots (host swapchains allocate from `384..480`).
pub const GUEST_SYNC_SLOT_LIMIT: u16 = 384;

impl DeviceHandleTable {
    pub fn new(device_slot: u8) -> Self {
        let limit = (GUEST_SYNC_SLOT_LIMIT as usize).min(SYNC_SLOT_COUNT) as u16;
        Self::new_with_sync_slot_range(device_slot, 0, limit)
    }

    pub fn new_with_sync_slot_range(device_slot: u8, sync_start: u16, sync_end: u16) -> Self {
        let pool = Arc::new(Mutex::new(SharedSyncSlotPool::new(sync_start, sync_end)));
        Self::new_with_shared_sync_slots(device_slot, pool)
    }

    pub fn new_with_shared_sync_slots(
        device_slot: u8,
        sync_slots: Arc<Mutex<SharedSyncSlotPool>>,
    ) -> Self {
        let mut allocators = HashMap::new();
        let specs: &[(HandleType, usize)] = &[
            (HandleType::DeviceMemory, handle_caps::MAX_DEVICE_MEMORY),
            (HandleType::Buffer, handle_caps::MAX_BUFFERS),
            (HandleType::BufferView, handle_caps::MAX_BUFFER_VIEWS),
            (HandleType::Image, handle_caps::MAX_IMAGES),
            (HandleType::ImageView, handle_caps::MAX_IMAGE_VIEWS),
            (HandleType::Sampler, handle_caps::MAX_SAMPLERS),
            (
                HandleType::SamplerYcbcrConversion,
                handle_caps::MAX_SAMPLERS,
            ),
            (HandleType::ShaderModule, handle_caps::MAX_SHADER_MODULES),
            (
                HandleType::DescriptorSetLayout,
                handle_caps::MAX_DESCRIPTOR_SET_LAYOUTS,
            ),
            (
                HandleType::DescriptorPool,
                handle_caps::MAX_DESCRIPTOR_POOLS,
            ),
            (HandleType::DescriptorSet, handle_caps::MAX_DESCRIPTOR_SETS),
            (
                HandleType::PipelineLayout,
                handle_caps::MAX_PIPELINE_LAYOUTS,
            ),
            (HandleType::Pipeline, handle_caps::MAX_PIPELINES),
            (HandleType::PipelineCache, handle_caps::MAX_PIPELINE_CACHES),
            (HandleType::RenderPass, handle_caps::MAX_RENDER_PASSES),
            (HandleType::Framebuffer, handle_caps::MAX_FRAMEBUFFERS),
            (HandleType::Fence, handle_caps::MAX_FENCES),
            (HandleType::Semaphore, handle_caps::MAX_SEMAPHORES),
            (HandleType::Event, handle_caps::MAX_EVENTS),
            (HandleType::QueryPool, handle_caps::MAX_QUERY_POOLS),
            (HandleType::Swapchain, handle_caps::MAX_SWAPCHAINS),
            (HandleType::CommandPool, handle_caps::MAX_COMMAND_POOLS),
            (HandleType::CommandBuffer, handle_caps::MAX_COMMAND_BUFFERS),
            (HandleType::DescriptorUpdateTmpl, 4_096),
            (HandleType::PrivateDataSlot, 4_096),
            (
                HandleType::AccelerationStructure,
                handle_caps::MAX_ACCELERATION_STRUCTURES,
            ),
            (
                HandleType::DeferredOperation,
                handle_caps::MAX_DEFERRED_OPERATIONS,
            ),
        ];
        for &(ty, cap) in specs {
            allocators.insert(ty as u8, TypeAllocator::new(ty, device_slot, cap));
        }
        Self {
            device_slot,
            allocators,
            sync_slots,
            fences: HashMap::new(),
            semaphores: HashMap::new(),
            host_semaphore_refs: HashMap::new(),
            buffers: HashMap::new(),
            buffer_views: HashMap::new(),
            images: HashMap::new(),
            acceleration_structures: HashMap::new(),
            handle_origins: HashMap::new(),
            pool_command_buffers: HashMap::new(),
            pool_descriptor_sets: HashMap::new(),
        }
    }

    #[inline]
    pub fn device_slot(&self) -> u8 {
        self.device_slot
    }

    pub fn alloc(
        &mut self,
        ty: HandleType,
        consumed_fn: impl FnMut(u16) -> u64,
    ) -> Option<HeliosHandle> {
        self.allocators.get_mut(&(ty as u8))?.alloc(consumed_fn)
    }

    pub fn free_quarantined(
        &mut self,
        ty: HandleType,
        handle: HeliosHandle,
        origin_queue: u16,
        destroy_seq: u64,
    ) {
        self.handle_origins.remove(&handle.raw());
        if let Some(a) = self.allocators.get_mut(&(ty as u8)) {
            a.free_quarantined(handle, origin_queue, destroy_seq);
        }
    }

    pub fn drain_sync_slot_quarantine(&mut self, consumed_fn: impl FnMut(u16) -> u64) {
        self.sync_slots.lock().drain_quarantine(consumed_fn);
    }

    pub fn alloc_sync_slot_with_consumed(&mut self, consumed_fn: impl FnMut(u16) -> u64) -> u16 {
        self.sync_slots.lock().alloc_with_consumed(consumed_fn)
    }

    pub fn alloc_sync_slot(&mut self) -> u16 {
        self.sync_slots.lock().alloc()
    }

    pub fn free_sync_slot_quarantined(&mut self, slot: u16, destroy_queue: u16, destroy_seq: u64) {
        self.sync_slots
            .lock()
            .free_quarantined(slot, destroy_queue, destroy_seq);
    }

    pub fn free_sync_slot(&mut self, slot: u16) {
        self.sync_slots.lock().free_immediate(slot);
    }

    /// Quarantine-frees all descriptor sets currently owned by `pool_handle`.
    pub fn release_pool_descriptor_sets(
        &mut self,
        pool_handle: HeliosHandle,
        origin_queue: u16,
        destroy_seq: u64,
    ) -> usize {
        let Some(sets) = self.pool_descriptor_sets.remove(&pool_handle.raw()) else {
            return 0;
        };
        let count = sets.len();
        for ds in sets {
            self.free_quarantined(HandleType::DescriptorSet, ds, origin_queue, destroy_seq);
        }
        count
    }

    pub fn stamp_origin(&mut self, handle: HeliosHandle, queue_id: u16, seq_id: u64) {
        if !handle.is_null() {
            let stamp = OriginStamp {
                origin_queue: queue_id,
                origin_seq: seq_id,
            };
            self.handle_origins.insert(handle.raw(), stamp);
            if let Some(f) = self.fences.get_mut(&handle.raw()) {
                f.origin = stamp;
            }
            if let Some(hr) = self.host_semaphore_refs.get_mut(&handle.raw()) {
                hr.origin = stamp;
            }
            if let Some(s) = self.semaphores.get_mut(&handle.raw()) {
                s.origin = stamp;
            }
        }
    }

    /// Registers a freshly created guest semaphore backed by its own host semaphore (`ref_count = 1`).
    pub fn register_semaphore(
        &mut self,
        sem_h: HeliosHandle,
        is_timeline: bool,
        sync_slot: u16,
        origin: OriginStamp,
        win32_export: Option<Box<Win32ExportInfo>>,
    ) {
        self.host_semaphore_refs.insert(
            sem_h.raw(),
            HostSemaphoreRef {
                ref_count: 1,
                is_timeline,
                sync_slot,
                origin,
            },
        );
        self.semaphores.insert(
            sem_h.raw(),
            SemaphoreState {
                permanent_host_handle: sem_h,
                temporary_host_handle: None,
                is_timeline,
                sync_slot,
                origin,
                win32_export,
            },
        );
    }

    /// Resolves a guest `VkSemaphore` handle to its active host `HeliosHandle` (following any
    /// permanent or temporary `VK_KHR_external_semaphore_win32` payload alias).
    #[inline]
    pub fn resolve_semaphore_host_handle(&self, guest_sem: HeliosHandle) -> HeliosHandle {
        self.semaphores
            .get(&guest_sem.raw())
            .map_or(guest_sem, SemaphoreState::active_host_handle)
    }

    /// Returns `(active_host_handle, is_timeline, sync_slot, origin)` for a guest semaphore.
    pub fn semaphore_payload_info(
        &self,
        guest_sem: HeliosHandle,
    ) -> Option<(HeliosHandle, bool, u16, OriginStamp)> {
        let st = self.semaphores.get(&guest_sem.raw())?;
        let host_h = st.active_host_handle();
        if let Some(hr) = self.host_semaphore_refs.get(&host_h.raw()) {
            Some((host_h, hr.is_timeline, hr.sync_slot, hr.origin))
        } else {
            Some((host_h, st.is_timeline, st.sync_slot, st.origin))
        }
    }

    fn dec_host_semaphore_ref(&mut self, host_h: HeliosHandle) -> Option<(HeliosHandle, u16)> {
        let mut drop_entry = false;
        let mut released_slot = u16::MAX;
        if let Some(hr) = self.host_semaphore_refs.get_mut(&host_h.raw()) {
            hr.ref_count = hr.ref_count.saturating_sub(1);
            if hr.ref_count == 0 {
                drop_entry = true;
                released_slot = hr.sync_slot;
            }
        }
        if drop_entry {
            self.host_semaphore_refs.remove(&host_h.raw());
            Some((host_h, released_slot))
        } else {
            None
        }
    }

    /// Aliases `target_guest` to `src_host_handle` (permanent or `TEMPORARY`), returning any
    /// previous host `(handle, sync_slot)` whose refcount dropped to 0 and must be destroyed on host.
    pub fn alias_semaphore_payload(
        &mut self,
        target_guest: HeliosHandle,
        src_host_handle: HeliosHandle,
        temporary: bool,
    ) -> Option<Vec<(HeliosHandle, u16)>> {
        let src_ref = *self.host_semaphore_refs.get(&src_host_handle.raw())?;
        let mut released = Vec::new();
        let (old_perm, old_temp) = {
            let st = self.semaphores.get_mut(&target_guest.raw())?;
            if temporary {
                let prev_temp = st.temporary_host_handle.replace(src_host_handle);
                st.is_timeline = src_ref.is_timeline;
                st.sync_slot = src_ref.sync_slot;
                st.origin = src_ref.origin;
                (None, prev_temp)
            } else {
                let prev_perm = st.permanent_host_handle;
                let prev_temp = st.temporary_host_handle.take();
                st.permanent_host_handle = src_host_handle;
                st.is_timeline = src_ref.is_timeline;
                st.sync_slot = src_ref.sync_slot;
                st.origin = src_ref.origin;
                (Some(prev_perm), prev_temp)
            }
        };
        if let Some(hr) = self.host_semaphore_refs.get_mut(&src_host_handle.raw()) {
            hr.ref_count += 1;
        }
        if let Some(prev) = old_temp {
            if let Some(r) = self.dec_host_semaphore_ref(prev) {
                released.push(r);
            }
        }
        if let Some(prev) = old_perm {
            if let Some(r) = self.dec_host_semaphore_ref(prev) {
                released.push(r);
            }
        }
        Some(released)
    }

    /// Releases a guest semaphore on `vkDestroySemaphore`, returning:
    /// - `released_host`: host `(HeliosHandle, sync_slot)` entries whose refcount dropped to 0
    /// - `free_guest_slot`: `true` if `guest_sem` is not in `released_host` and no longer in
    ///   `host_semaphore_refs`, so its guest slab slot can be returned immediately without sending
    ///   a duplicate `OP_VK_DESTROY_SEMAPHORE`.
    pub fn release_semaphore(
        &mut self,
        guest_sem: HeliosHandle,
    ) -> (Vec<(HeliosHandle, u16)>, bool) {
        let Some(st) = self.semaphores.remove(&guest_sem.raw()) else {
            return (
                Vec::new(),
                !self.host_semaphore_refs.contains_key(&guest_sem.raw()),
            );
        };
        let mut released = Vec::new();
        if let Some(temp_h) = st.temporary_host_handle {
            if let Some(r) = self.dec_host_semaphore_ref(temp_h) {
                released.push(r);
            }
        }
        if let Some(r) = self.dec_host_semaphore_ref(st.permanent_host_handle) {
            released.push(r);
        }
        let guest_in_released = released.iter().any(|(h, _)| *h == guest_sem);
        let guest_still_host_live = self.host_semaphore_refs.contains_key(&guest_sem.raw());
        (released, !guest_in_released && !guest_still_host_live)
    }

    pub fn origin_of(&self, handle: HeliosHandle) -> Option<OriginStamp> {
        self.handle_origins.get(&handle.raw()).copied()
    }
}

impl Drop for DeviceHandleTable {
    fn drop(&mut self) {
        // Return any sync slots still held by live fences/semaphores to the process-shared pool
        // when this VkDevice is destroyed so sibling VkDevices in the same process never leak slots.
        let mut pool = self.sync_slots.lock();
        for f in self.fences.values() {
            pool.free_immediate(f.sync_slot);
        }
        for hr in self.host_semaphore_refs.values() {
            pool.free_immediate(hr.sync_slot);
        }
    }
}

impl DeviceHandleTable {
    #[cfg(test)]
    pub fn quarantined_count(&self, ty: HandleType) -> usize {
        self.allocators
            .get(&(ty as u8))
            .map(|a| a.quarantined_len())
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generational_handle_quarantine_and_recycling() {
        let mut tbl = DeviceHandleTable::new(3);
        let h1 = tbl.alloc(HandleType::Buffer, |_| 0).unwrap();
        assert_eq!(h1.slot_index(), 0);
        assert_eq!(h1.generation(), 1);
        assert_eq!(h1.device_slot(), 3);
        assert_eq!(h1.handle_type().unwrap(), HandleType::Buffer);

        // Free at seq=10 on queue 0; host has only consumed up to seq=5.
        tbl.free_quarantined(HandleType::Buffer, h1, 0, 10);
        assert_eq!(tbl.quarantined_count(HandleType::Buffer), 1);

        // Next alloc while consumed=5 MUST allocate fresh slot 1 (never reuse slot 0 early!).
        let h2 = tbl.alloc(HandleType::Buffer, |_| 5).unwrap();
        assert_eq!(h2.slot_index(), 1);
        assert_eq!(h2.generation(), 1);

        // Once host consumes seq=10, slot 0 is recycled with generation 2!
        let h3 = tbl.alloc(HandleType::Buffer, |_| 10).unwrap();
        assert_eq!(h3.slot_index(), 0);
        assert_eq!(h3.generation(), 2);
        assert_eq!(tbl.quarantined_count(HandleType::Buffer), 0);
    }

    #[test]
    fn sync_slot_alloc_and_recycle() {
        let mut tbl = DeviceHandleTable::new(1);
        let s0 = tbl.alloc_sync_slot();
        let s1 = tbl.alloc_sync_slot();
        assert_eq!(s0, 0);
        assert_eq!(s1, 1);
        tbl.free_sync_slot(s0);
        assert_eq!(tbl.alloc_sync_slot(), 0);
    }

    #[test]
    fn fence_reused_sync_slot_advances_epoch_past_stale_value() {
        // Simulates a destroyed fence that left `sync_slot = 7` at value 5 in SHM.
        let st = FenceState::new(7, 5, false, OriginStamp::default());
        assert_eq!(st.sync_slot, 7);
        assert_eq!(st.expected_epoch, 6);
        assert!(!st.signaled_at_create);
    }

    #[test]
    fn device_memory_handle_cap_matches_canonical_limit() {
        let mut tbl = DeviceHandleTable::new(1);
        let h = tbl.alloc(HandleType::DeviceMemory, |_| 0).unwrap();
        assert_eq!(h.device_slot(), 1);
        assert_eq!(
            tbl.allocators
                .get(&(HandleType::DeviceMemory as u8))
                .unwrap()
                .max_slots,
            handle_caps::MAX_DEVICE_MEMORY
        );
    }

    #[test]
    fn partitioned_sync_slot_ranges_are_disjoint() {
        let mut t0 = DeviceHandleTable::new_with_sync_slot_range(1, 0, 48);
        let mut t1 = DeviceHandleTable::new_with_sync_slot_range(1, 48, 96);
        assert_eq!(t0.alloc_sync_slot(), 0);
        assert_eq!(t1.alloc_sync_slot(), 48);
        t0.free_sync_slot(48); // out-of-range free must be ignored
        assert_eq!(t0.alloc_sync_slot(), 1);
    }

    #[test]
    fn sync_slot_quarantine_and_descriptor_pool_set_eviction() {
        let mut tbl = DeviceHandleTable::new_with_sync_slot_range(1, 0, 2);
        let s0 = tbl.alloc_sync_slot_with_consumed(|_| 0);
        let s1 = tbl.alloc_sync_slot_with_consumed(|_| 0);
        assert_eq!((s0, s1), (0, 1));

        // Quarantine s0 at destroy_seq=10 on queue 0: cannot be recycled while consumed < 10.
        tbl.free_sync_slot_quarantined(s0, 0, 10);
        assert_eq!(tbl.alloc_sync_slot_with_consumed(|_| 9), u16::MAX);
        // Once host consumes seq=10, s0 becomes available again.
        assert_eq!(tbl.alloc_sync_slot_with_consumed(|_| 10), 0);

        // Descriptor pool set tracking & quarantine eviction on reset/destroy.
        let pool_h = tbl.alloc(HandleType::DescriptorPool, |_| 0).unwrap();
        let ds1 = tbl.alloc(HandleType::DescriptorSet, |_| 0).unwrap();
        let ds2 = tbl.alloc(HandleType::DescriptorSet, |_| 0).unwrap();
        tbl.pool_descriptor_sets
            .entry(pool_h.raw())
            .or_default()
            .extend([ds1, ds2]);
        tbl.release_pool_descriptor_sets(pool_h, 0, 20);
        assert!(!tbl.pool_descriptor_sets.contains_key(&pool_h.raw()));
        assert_eq!(tbl.quarantined_count(HandleType::DescriptorSet), 2);
    }
}
