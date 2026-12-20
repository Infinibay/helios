# Helios Specification 03: Async Vulkan 1.3 Engine & Zero-Copy Coherent Memory

- **Status:** Draft for Phase 1 Architecture Sign-Off
- **Owner:** Vulkan Engine & Zero-Copy Memory Architect (`arch-vulkan`)
- **Repository:** `/home/andres/Proyects/Infinibay/helios/` (standalone, AGPL-3.0-or-later)
- **Crates Covered:** `helios-proto` (Vulkan binary codec & handle types), `helios-vk-icd` (guest ICD, handle allocator, `COHERENT_SHM` allocator, local command recorder), `helios-host` (host Vulkan 1.3 replay engine, `VK_EXT_external_memory_host` importer, shared BLAKE3 shader/pipeline cache)
- **Cross-References:**
  - [Spec 01 — Architecture & Mesa Venus Comparison](./01-architecture-and-venus-comparison.md)
  - [Spec 02 — SHM Ring & Wire Protocol](./02-shm-ring-and-wire-protocol.md)
  - [Spec 04 — WSI, Windows DirectX & Zero-Copy Present](./04-wsi-windows-dx-and-zero-copy-present.md)
  - [Spec 05 — Host Scheduler, Security & Implementation Roadmap](./05-host-scheduler-security-and-roadmap.md)

---

## 0. Executive Summary & Eliminated Infinibay v1 Bottlenecks

Direct inspection of Infinibay v1 (`infinigpu-proto/src/vk_rpc.rs`, `infinigpu-host/src/vk_dispatcher.rs`, `infinigpu-vk-icd/src/memory.rs`) reveals six structural bottlenecks that cap frame rate and inflate CPU frame time by 10–100x. Helios eliminates every one of them by construction:

| Bottleneck in Infinibay v1 (`infinigpu`) | Observed Root Cause in v1 Code | Helios Spec 03 Root-Cause Elimination |
| :--- | :--- | :--- |
| **1. Synchronous RTT on every object create/bind/destroy** | `vk_dispatcher.rs:995` allocates handles on the host (`alloc_id()`); guest blocks for a full TCP/vsock RTT on every `vkCreateBuffer`, `vkAllocateMemory`, `vkUpdateDescriptorSets`, `vkQueueSubmit`, and `vkDestroy*`. | **Client-side generational 64-bit handles (`HeliosHandle`)** + **fire-and-forget async pipeline** over lock-free SPSC rings (`0` round-trips for 95%+ of Vulkan calls). |
| **2. Copy-and-hash shadow memory** | `memory.rs:339–715` runs byte-wise FNV-1a hashing across every 4 KiB page on every `vkQueueSubmit`/`vkUnmapMemory`, copies dirty chunks into `Vec<u8>`, and sends synchronous `FlushMemory`/`InvalidateMemory` RPCs (`IvshmemPool` is never imported by the host GPU). | **`COHERENT_SHM` zero-copy memory** via `VK_EXT_external_memory_host` importing pre-pinned `ivshmem` super-slabs directly into the host GPU (`0` copies, `0` hashing, `0` wire traffic on `vkMapMemory`/`vkFlush*`), plus OS write-watch (`userfaultfd` WP / Win32 `MEM_WRITE_WATCH`) + SIMD delta fallback. |
| **3. Heap allocation storm & SipHash per `vkCmd*`** | `vk_rpc.rs:336` (`BinReader::read_vec`) heap-allocates a `Vec<T>` per command array; `vk_dispatcher.rs:803–819` uses 17 `HashMap<u64, T>` tables hashed on every draw call. | **8-byte-aligned binary command stream (`HCMD`)** parsed zero-copy via `CmdStreamReader<'a>` + reusable `ReplayScratch` buffers + **O(1) direct-indexed generational slabs (`GenSlab<T>`)** (`0` heap allocs per draw call, `0` hashing). |
| **4. Single-threaded synchronous queue & shader stalls** | `VkContextState` executes `vkCreateGraphicsPipelines`, `vkQueueSubmit`, and `vkWaitForFences` sequentially on one thread; every submit allocates/destroys a temporary `VkFence` + `VkCommandBuffer`. | **Per-queue `QueueWorker`s** with timeline-semaphore-recycled command buffer rings + **async `PipelineCompilePool`** (barrier only at first `vkCmdBindPipeline`) + non-blocking `SyncWaiter`. |
| **5. Missing gaming/DXVK/VKD3D extensions** | `vk_dispatcher.rs:30–64` omits `VK_KHR_buffer_device_address`, `VK_EXT_extended_dynamic_state{1,2,3}`, `VK_KHR_push_descriptor`, `VK_EXT_transform_feedback`, `VK_EXT_robustness2`, `VK_EXT_custom_border_color`, `VK_EXT_graphics_pipeline_library`. | Full **Vulkan 1.3 core + 14 critical DXVK / VKD3D-Proton / Zink extensions**, negotiated cleanly against NVIDIA, AMD, and Intel host GPUs with mandatory host `VK_EXT_robustness2` isolation. |
| **6. No cross-VM shader / pipeline caching** | Every VM re-uploads full SPIR-V bytecode and compiles pipelines against `vk::PipelineCache::null()`. | **Two-layer BLAKE3 content-addressed store:** SPIR-V deduplication + hardware-partitioned, read-only-lookup, host-validated shared `VkPipelineCache` across VMs. |

---

## 1. Client-Side Generational Handle Allocation & Fire-and-Forget Async Pipeline

### 1.1 Exact 64-Bit Handle Encoding (`HeliosHandle`)

Guest ICD code assigns all Vulkan object handles locally without waiting for the host. Raw host pointers are **never** exposed to or accepted from guests. `0` (`0x0000_0000_0000_0000`) is strictly reserved for `VK_NULL_HANDLE`.

```text
 63       56 55       48 47               32 31                               0
+-----------+-----------+-------------------+----------------------------------+
| type_tag  | dev_slot  |    generation     |            slot_index            |
|  (8 bits) | (8 bits)  |     (16 bits)     |            (32 bits)             |
+-----------+-----------+-------------------+----------------------------------+
```

```rust
// crates/helios-proto/src/handle.rs (#![forbid(unsafe_code)])

/// Canonical 64-bit guest-assigned Vulkan object handle.
/// Never a raw pointer; `0` is strictly reserved for `VK_NULL_HANDLE`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct HeliosHandle(pub u64);

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandleType {
    Null                   = 0x00,
    // Dispatchable objects (wire ID stored inside guest struct prefixed by ICD_LOADER_MAGIC)
    Instance               = 0x01,
    PhysicalDevice         = 0x02,
    Device                 = 0x03,
    Queue                  = 0x04,
    CommandBuffer          = 0x05,
    // Non-dispatchable objects (HeliosHandle u64 returned directly as Vulkan handle)
    DeviceMemory           = 0x06,
    Buffer                 = 0x07,
    BufferView             = 0x08,
    Image                  = 0x09,
    ImageView              = 0x0A,
    Sampler                = 0x0B,
    SamplerYcbcrConversion = 0x0C,
    ShaderModule           = 0x0D,
    DescriptorSetLayout    = 0x0E,
    DescriptorPool         = 0x0F,
    DescriptorSet          = 0x10,
    PipelineLayout         = 0x11,
    Pipeline               = 0x12,
    PipelineCache          = 0x13,
    RenderPass             = 0x14,
    Framebuffer            = 0x15,
    Fence                  = 0x16,
    Semaphore              = 0x17,
    Event                  = 0x18,
    QueryPool              = 0x19,
    Swapchain              = 0x1A,
    Surface                = 0x1B, // Guest-local only; never sent as host VkSurfaceKHR
    CommandPool            = 0x1C, // Guest-local only
    DescriptorUpdateTmpl   = 0x1D, // Guest-local expansion only
    PrivateDataSlot        = 0x1E, // Guest-local only
    // 0x1F..=0xFF reserved for future extensions (e.g. CUDA 0x40..0x4F)
}

impl HeliosHandle {
    pub const NULL: Self = Self(0);

    #[inline]
    pub const fn pack(
        ty: HandleType,
        device_slot: u8,
        generation: u16,
        slot_index: u32,
    ) -> Self {
        debug_assert!(ty as u8 != 0);
        debug_assert!(generation != 0);
        let raw = ((ty as u64) << 56)
            | ((device_slot as u64) << 48)
            | ((generation as u64) << 32)
            | (slot_index as u64);
        Self(raw)
    }

    #[inline]
    pub const fn is_null(self) -> bool { self.0 == 0 }

    #[inline]
    pub const fn type_tag_raw(self) -> u8 { (self.0 >> 56) as u8 }

    #[inline]
    pub const fn device_slot(self) -> u8 { ((self.0 >> 48) & 0xFF) as u8 }

    #[inline]
    pub const fn generation(self) -> u16 { ((self.0 >> 32) & 0xFFFF) as u16 }

    #[inline]
    pub const fn slot_index(self) -> u32 { (self.0 & 0xFFFF_FFFF) as u32 }
}
```

#### ABI & Lifetime Invariants

1. **Dispatchable vs. Non-Dispatchable Vulkan Handles (Linux + Windows, 64-bit & 32-bit):**
   - **Dispatchable handles** (`VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`, `VkCommandBuffer`) are pointers to guest-heap structs whose offset `0` MUST be `loader_magic: usize = 0x01CDC0DE` (`ICD_LOADER_MAGIC` per Khronos Loader-ICD Interface v5/v7). The struct carries `helios_handle: HeliosHandle` for wire serialization.
   - **Non-dispatchable handles** (`VkBuffer`, `VkImage`, `VkDeviceMemory`, `VkPipeline`, etc.) are unconditionally `uint64_t` in the Khronos Vulkan ABI on both 64-bit and 32-bit Linux/Windows. `helios-vk-icd` returns `HeliosHandle::0` directly with **zero heap allocation and zero pointer indirection**.
2. **Dense `slot_index` & Anti-OOM Host Bounds (`GenSlab<T>`):**
   - Each `HandleType` on a `VkDevice` has a strict hard cap `MAX_SLOTS` enforced by `helios-host` (unified across Specs 03 & 05):
     - `HostDeviceMemory` (real host `vkAllocateMemory` calls, `DEVICE_LOCAL` + fallback): `min(4_096, physical_device.limits.maxMemoryAllocationCount)`
     - `ShmSuballocHandles` (guest `VkDeviceMemory` handles backed by pre-imported `COHERENT_SHM` super-slabs, consuming 0 extra host `vkAllocateMemory` slots): `16_384`
     - `Buffer = 131_072`, `Image = 65_536`, `ImageView = 131_072`, `BufferView = 65_536`, `DescriptorSet = 131_072`, `Pipeline = 65_536`, `ShaderModule = 65_536`, `Fence = 16_384`, `Semaphore = 32_768`, `Swapchain = 64` (and bounded caps for pools/layouts/samplers/render passes/framebuffers).
   - `helios-host` stores handles in a chunked `GenSlab<T>` (chunks of `1024` `GenSlot<T>` allocated on demand, max `MAX_SLOTS / 1024` chunks). Lookup is:
     ```rust
     // O(1), zero hashing, immune to forged slot_index = 0xFFFF_FFFF
     fn get(&self, h: HeliosHandle, expected_ty: HandleType, expected_dev: u8) -> Result<&T, HandleErr>
     ```
     which validates `h.type_tag_raw() == expected_ty as u8`, `h.device_slot() == expected_dev`, `h.generation() != 0`, `idx < self.max_slots`, chunk present, and `slot.generation == h.generation()`.
   - Because `generation` starts at `1`, increments on every slot reuse (wrapping `65535 -> 1`, never `0`), and `slot_index` is dense, handle lookup takes **~2 ns** (vs ~25–60 ns for `HashMap<u64, T>` SipHash) and rejects forged, cross-type, cross-device, or use-after-free handles deterministically.
3. **Quarantined Slot Recycling on the Guest:**
   - When the guest calls `vkDestroy*(h)` on queue `q`, it enqueues the async `Destroy*` packet with ring sequence `destroy_seq` and pushes `(queue_id = q, slot_index, next_gen, destroy_seq)` onto a per-type FIFO quarantine ring.
   - A recycled `slot_index` is only returned to the guest's free-list once `QueuePairControl[q].consumed_cmd_seq.load(Ordering::Acquire) >= destroy_seq` (Spec 02 §3.3). Thus the host is **guaranteed** to process `Destroy*(slot, gen)` before any `Create*(slot, gen + 1)` arrives, even under heavy pipelining.

---

### 1.2 Complete Vulkan 1.3 (+ KHR/EXT) Command Classification

Every Vulkan 1.3 core command and every enabled KHR/EXT command belongs to **exactly one** execution class. No command whose Vulkan specification requires a host-computed output value or synchronization guarantee is ever misclassified as fire-and-forget.

#### Class A: Pure Local (0 Wire Traffic, 0 Round-Trips)

| Command Group | Exact Vulkan Commands | Implementation Mechanism in `helios-vk-icd` |
| :--- | :--- | :--- |
| **ICD Loader & ProcAddr** | `vk_icdNegotiateLoaderICDInterfaceVersion`, `vk_icdGetInstanceProcAddr`, `vk_icdGetPhysicalDeviceProcAddr`, `vkGetInstanceProcAddr`, `vkGetDeviceProcAddr`, `vkEnumerateInstanceVersion`, `vkEnumerateInstanceExtensionProperties`, `vkEnumerateInstanceLayerProperties` | Static dispatch table; zero IPC. |
| **Cached Physical Device Snapshot** | `vkEnumeratePhysicalDevices`, `vkEnumeratePhysicalDeviceGroups`, `vkGetPhysicalDeviceProperties[2]`, `vkGetPhysicalDeviceFeatures[2]`, `vkGetPhysicalDeviceMemoryProperties[2]` *(see `VK_EXT_memory_budget` note)*, `vkGetPhysicalDeviceQueueFamilyProperties[2]`, `vkEnumerateDeviceExtensionProperties`, `vkEnumerateDeviceLayerProperties`, `vkGetPhysicalDeviceToolProperties`, `vkGetPhysicalDeviceSparseImageFormatProperties[2]` (returns 0), `vkGetPhysicalDeviceFormatProperties[2]` (core Vulkan 1.0–1.3 formats `1..=184` + compressed/YCbCr table pre-populated at `vkCreateInstance`) | Base static fields served from immutable `Arc<PhysicalDeviceSnapshot>`. When `vkGetPhysicalDeviceMemoryProperties2` chains `VkPhysicalDeviceMemoryBudgetPropertiesEXT`, `helios-vk-icd` reads **live** `HostStatusBlock` CL1 (`heapUsage[0] = vram_used_bytes`, `heapBudget[0] = min(vram_soft_limit_bytes, vram_hard_limit_bytes)`) lock-free (~15 ns) rather than startup snapshot values. |
| **WSI Surface & Swapchain Getters** | `vkCreateWaylandSurfaceKHR`, `vkCreateXcbSurfaceKHR`, `vkCreateWin32SurfaceKHR`, `vkCreateHeadlessSurfaceEXT`, `vkDestroySurfaceKHR`, `vkGetPhysicalDeviceSurfaceSupportKHR`, `vkGetPhysicalDeviceSurfaceCapabilitiesKHR[2]`, `vkGetPhysicalDeviceSurfaceFormatsKHR[2]`, `vkGetPhysicalDeviceSurfacePresentModesKHR`, `vkGetSwapchainImagesKHR` | Surfaces are guest-local; `vkGetSwapchainImagesKHR` returns the image handles returned by `vkCreateSwapchainKHR`. |
| **Queues & Command Recording** | `vkGetDeviceQueue`, `vkGetDeviceQueue2`, `vkCreateCommandPool`, `vkDestroyCommandPool`, `vkResetCommandPool`, `vkTrimCommandPool`, `vkAllocateCommandBuffers`, `vkFreeCommandBuffers`, `vkBeginCommandBuffer`, `vkEndCommandBuffer`, `vkResetCommandBuffer`, **ALL `vkCmd*` recording commands** (including `vkCmdExecuteCommands`, dynamic rendering, sync2, EDS1/2/3, push descriptors, transform feedback, queries) | Recorded directly into guest thread-local 8-byte-aligned `HCMD` binary buffer (`CmdStreamWriter`). `vkCmdExecuteCommands` splices the secondary command buffer's `HCMD` byte slice inline into the primary stream at record time! |
| **Local Templates & Private Data** | `vkCreatePrivateDataSlot`, `vkDestroyPrivateDataSlot`, `vkSetPrivateData`, `vkGetPrivateData`, `vkCreateDescriptorUpdateTemplate`, `vkDestroyDescriptorUpdateTemplate`, `vkUpdateDescriptorSetWithTemplate` | 100% guest-local; `UpdateDescriptorSetWithTemplate` expands locally into standard async `UpdateDescriptorSets` packets. |
| **Cached Buffer Memory Requirements** | `vkGetBufferMemoryRequirements[2]`, `vkGetDeviceBufferMemoryRequirements` (when flags/usage match the `BufferMemoryReqTable` returned at `vkCreateDevice`) | Deterministic O(1) lookup from host-probed `BufferMemoryReqTable` (see §2.1.3). Non-standard flags/`pNext` fall through to Class C Sync. |
| **`COHERENT_SHM` Memory Mapping** | `vkMapMemory`, `vkUnmapMemory`, `vkFlushMappedMemoryRanges`, `vkInvalidateMappedMemoryRanges` **when targeting a `COHERENT_SHM`-backed `VkDeviceMemory`** | Returns direct guest virtual pointer into `ivshmem` BAR2 mapping; flush/invalidate execute a local CPU memory fence (`atomic::fence(SeqCst)`) with **zero wire traffic**. |
| **Cached Read-Only Queries & Signaled Fast-Paths** | `vkGetImageMemoryRequirements[2]` (LRU cache hit), `vkGetImageSubresourceLayout[2]` (per-image cache hit), `vkGetBufferDeviceAddress` (per-buffer cache hit), `vkGetFenceStatus` / `vkWaitForFences(timeout=0)` (when `HostStatusBlock.sync_slots[slot].load(Acquire) >= fence.expected_epoch`), `vkGetSemaphoreCounterValue` / `vkWaitSemaphores` (when `HostStatusBlock.sync_slots[slot].load(Acquire) >= target`), `vkAcquireNextImageKHR` (when `HostStatusBlock` CL2 present-feedback already shows an available image index) | Lock-free `Acquire` load from `HostStatusBlock` (`0x1000..0x2000`, Spec 02 §3.2; ~15 ns). Monotonic `fence_epoch: u64` completely eliminates the async `vkResetFences` ABA stale-signal race! Cache miss, unslotted sync object (`>480` active), or unsatisfied epoch falls through to Class C Sync. |

#### Class B: Async Fire-and-Forget (1-Way SPSC Ring Enqueue, 0 Round-Trips)

All Class B calls push a framed `HeliosPacketHeader` packet (`FLAG_SYNC_REPLY = 0`) into the calling thread's striped SPSC command ring (`CmdRing[tid % N]`, Spec 02) and return `VK_SUCCESS` immediately (unless `HostStatusBlock.sticky_device_lost` is already `1`).

| Category | Exact Vulkan Commands | Notes & Invariants |
| :--- | :--- | :--- |
| **Memory Allocation (Fast Path)** | `vkAllocateMemory` (**when `COHERENT_SHM`**, OR when `DEVICE_LOCAL` with `size <= 64 MiB` AND `vram_used_bytes + guest_inflight_vram + size < vram_hard_limit_bytes * 0.90` AND `vram_pressure_level == 0` (`Normal`)), `vkFreeMemory` | For `COHERENT_SHM`, guest carves slab from local buddy allocator and sends async `RegisterShmMemory(handle, super_slab_id, offset, size)`. Near-OOM / large `DEVICE_LOCAL` allocations upgrade to Class C Sync (§1.3). |
| **Resource Creation & Binding** | `vkCreateBuffer`, `vkCreateBufferView`, `vkCreateImage`, `vkCreateImageView`, `vkCreateSampler`, `vkCreateSamplerYcbcrConversion`, `vkBindBufferMemory`, `vkBindBufferMemory2`, `vkBindImageMemory`, `vkBindImageMemory2` | Guest allocates `HeliosHandle` locally. Host lazily materializes `VkBuffer` on `BindBufferMemory` (§2.1.3). |
| **Shaders & Descriptors** | `vkCreateShaderModule` (full SPIR-V or 32-byte BLAKE3 hash ref), `vkCreateDescriptorSetLayout`, `vkCreateDescriptorPool`, `vkResetDescriptorPool`, `vkAllocateDescriptorSets`, `vkFreeDescriptorSets`, `vkUpdateDescriptorSets` | SPIR-V bytes `> max_inline_packet_bytes` (`256 KiB` cap) travel via per-queue Bulk Data Arena (`FLAG_BULK_REF`, Spec 02). Guest tracks descriptor pool counts locally for 0-RTT `VK_ERROR_OUT_OF_POOL_MEMORY`; **on host fragmentation** (`VK_ERROR_FRAGMENTED_POOL` / `OUT_OF_POOL_MEMORY` when guest counts are within quota), `HostDescriptorPoolEntry` transparently chains an internal overflow `VkDescriptorPool` (`pools: SmallVec<[vk::DescriptorPool; 2]>`, capped by per-VM quota and freed together on `ResetDescriptorPool`/`DestroyDescriptorPool`) to prevent spurious async poisoning in DXVK/VKD3D! |
| **Pipelines & Render Passes** | `vkCreatePipelineLayout`, `vkCreatePipelineCache` (thin wrapper; guest `pInitialData` ignored on host for security), `vkMergePipelineCaches`, `vkCreateRenderPass`, `vkCreateRenderPass2`, `vkCreateFramebuffer`, `vkCreateGraphicsPipelines` & `vkCreateComputePipelines` (**when `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT` is NOT set**) | Host compiles pipelines asynchronously on `PipelineCompilePool` using shared BLAKE3 `VkPipelineCache`. |
| **Sync & Query Objects** | `vkCreateFence`, `vkResetFences`, `vkCreateSemaphore` (binary & timeline), `vkSignalSemaphore`, `vkCreateEvent`, `vkSetEvent`, `vkResetEvent`, `vkCreateQueryPool`, `vkResetQueryPool` | Guest assigns an optional `sync_slot_idx: u16` (`0..480`, or `0xFFFF` if pool full) into `HostStatusBlock.sync_slots`. For `VkFence`, guest maintains a local monotonic `expected_epoch: AtomicU64` (`1` if `CREATE_SIGNALED_BIT`, else `0` at create; incremented `+= 1` on every `vkResetFences`) and stamps `fence_signal_epoch = expected_epoch` into `QueueSubmit[2]` and `OP_WSI_ACQUIRE_SYNC`; host writes `sync_slots[slot].store(fence_signal_epoch, Release)` only when that exact submission/acquire signals — eliminating the async `vkResetFences` ABA race! |
| **Fallback Memory Flush** | `vkFlushMappedMemoryRanges` (non-`COHERENT_SHM` fallback memory) | Streams dirty ranges asynchronously via Bulk Data Arena (`FLAG_BULK_REF`) ahead of `vkQueueSubmit`; only stalls if Bulk Arena backpressures. |
| **Queue Submission & Zero-Copy Present** | `vkQueueSubmit`, `vkQueueSubmit2`, `vkQueuePresentKHR` (**DirectStream / Zero-Copy Present mode**, `FLAG_END_OF_FRAME`, Spec 04) | Emits `HCMD` stream(s) (`FLAG_INLINE_CMD_BATCH` or `FLAG_BULK_REF`) + wait/signal semaphores + `(fence_handle, fence_signal_epoch)`; zero round-trips. Cross-ring causal ordering enforced via `OP_CTRL_WAIT_QUEUE_SEQ` (Spec 02). |
| **Resource Destruction** | `vkDestroyBuffer`, `vkDestroyBufferView`, `vkDestroyImage`, `vkDestroyImageView`, `vkDestroySampler`, `vkDestroySamplerYcbcrConversion`, `vkDestroyShaderModule`, `vkDestroyDescriptorSetLayout`, `vkDestroyDescriptorPool`, `vkDestroyPipelineLayout`, `vkDestroyPipeline`, `vkDestroyPipelineCache`, `vkDestroyRenderPass`, `vkDestroyFramebuffer`, `vkDestroyFence`, `vkDestroySemaphore`, `vkDestroyEvent`, `vkDestroyQueryPool`, `vkDestroySwapchainKHR` | Strictly ordered after prior submissions on the ring; guest quarantines `slot_index` (and `COHERENT_SHM` slab on `vkFreeMemory`) until `QueuePairControl[q].consumed_cmd_seq >= destroy_seq`. |

#### Class C: Explicit Sync Points (Waits on Completion Ring `CompRing` / Doorbell)

These are the **ONLY** Vulkan commands that ever wait for a host reply:

| # | Vulkan Command(s) | Why Sync Is Mandatory (Vulkan Spec) | Caching / Fast-Path Optimization |
| :--- | :--- | :--- | :--- |
| 1 | `vkCreateInstance` | Establishes authenticated session & retrieves physical GPU properties, features, limits, memory types, queue families, core format table, and extension allowlist. | One-time handshake; populates entire `PhysicalDeviceSnapshot`. |
| 2 | `vkCreateDevice` | Creates isolated host `VkDevice`, probes `VK_EXT_external_memory_host`, returns `BufferMemoryReqTable`, `COHERENT_SHM` super-slab table, and VRAM quota snapshot. | One-time per `VkDevice`. |
| 3 | `vkDestroyDevice` | Must flush all in-flight async commands and confirm deterministic reverse-order teardown before guest process exits. | One-time at teardown. |
| 4 | `vkWaitForFences` | Must block calling thread until host GPU signals fence(s) or `timeout` elapses. | Checks `HostStatusBlock.sync_slots[slot].load(Acquire) >= expected_epoch` first; if satisfied (`0 RTT`), returns immediately without touching rings (immune to `vkResetFences` ABA!). |
| 5 | `vkGetFenceStatus` (miss) | Must return exact `VK_SUCCESS` vs `VK_NOT_READY` when `sync_slots[slot] < expected_epoch` and an unconsumed submit for that fence is in flight (or fence is unslotted). | Pure Local (`0 RTT`) whenever `sync_slots[slot] >= expected_epoch` or no submit for `expected_epoch` is pending. |
| 6 | `vkWaitSemaphores` | Timeline semaphore host wait until `counter >= wait_value` or `timeout`. | Checks SHM atomic `u64` timeline counter table first (`0 RTT` if already satisfied). |
| 7 | `vkGetSemaphoreCounterValue` (miss) | Must return accurate counter when a pending `SignalSemaphore` or `QueueSubmit` is unconsumed. | Pure Local via SHM atomic counter table when caught up. |
| 8 | `vkGetEventStatus` | Must reflect GPU-side `vkCmdSetEvent`/`vkCmdResetEvent` execution state. | Sync query on event handle. |
| 9 | `vkQueueWaitIdle`, `vkDeviceWaitIdle` | Hard host GPU execution barrier required by Vulkan spec. | Drains target queue / all queues and collects any deferred async errors. |
| 10 | `vkGetImageMemoryRequirements[2]`, `vkGetDeviceImageMemoryRequirements` | Optimal-tiling `VkImage` layout, alignment, DCC/CCS/GOB metadata size, and `memoryTypeBits` are vendor-opaque and cannot be guessed safely. | Guest LRU cache (4096 entries) keyed by `(flags, imageType, format, extent, mips, layers, samples, tiling, usage, sharingMode)` eliminates >95% of repeated sync calls! |
| 11 | `vkGetImageSubresourceLayout[2]` | Linear image row pitch / array pitch / depth pitch are driver-computed. | Cached per `(image_handle, aspect, mip, layer)` for lifetime of image. |
| 12 | `vkGetBufferMemoryRequirements[2]` (fallback) | Required only for exotic flags or `pNext` chains not covered by `BufferMemoryReqTable`. | 99.9% hit rate in `BufferMemoryReqTable` (Class A). |
| 13 | `vkGetBufferDeviceAddress` | Returns real 64-bit GPU virtual address from the VM's isolated host `VkDevice` VA space. | Cached per `VkBuffer` handle (immutable after `vkBindBufferMemory`); 1 RTT per BDA buffer lifetime. |
| 14 | `vkGetPhysicalDeviceImageFormatProperties[2]`, extended `vkGetPhysicalDeviceFormatProperties[2]`, `vkGetDescriptorSetLayoutSupport` | Too large a cross-product to pre-enumerate eagerly at init. | Guest LRU cache (2048 entries); 1 RTT per unique tuple. |
| 15 | `vkAllocateMemory` (**near-OOM / >64 MiB / pressure guard**) | VMA, DXVK, and VKD3D-Proton deliberately probe large VRAM chunks and depend on synchronous `VK_ERROR_OUT_OF_DEVICE_MEMORY` to step down allocation size cleanly. | Triggers only when `size > 64 MiB`, `vram_used_bytes + guest_inflight_vram + size >= 90% vram_hard_limit_bytes`, or `vram_pressure_level != 0` (`1=Elevated`, `2=Critical`). |
| 16 | `vkCreateGraphicsPipelines` / `vkCreateComputePipelines` (**with `FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT`**) | Spec mandates synchronous `VK_PIPELINE_COMPILE_REQUIRED` return if pipeline is not cached. | Normal pipeline creation (without that flag) is Class B Fire-and-Forget. |
| 17 | `vkGetPipelineCacheData` | Returns serialized cache bytes to guest app (optional stub or host cache snapshot). | Rare (usually once at app exit). |
| 18 | `vkMapMemory` / `vkInvalidateMappedMemoryRanges` (**non-`COHERENT_SHM` fallback ONLY**) | Must fetch GPU-written bytes into guest shadow buffer when `COHERENT_SHM` is unavailable. | Never triggered on `COHERENT_SHM` fast path! |
| 19 | `vkGetQueryPoolResults` | Must return GPU-written timestamp, occlusion, or pipeline-statistics values (`WAIT_BIT` or `VK_NOT_READY`). | Sync readback into completion payload / Bulk Arena. |
| 20 | `vkCreateSwapchainKHR` | Host allocates exportable `VkImage`s + DMA-BUF/opaque FD handles for `infinigpu-host` and returns `(swapchain_handle, image_handles[], format, extent)`. | Rare (init & window resize only). |
| 21 | `vkAcquireNextImageKHR[2]` | Blocks only when all swapchain images are in-flight / frame-paced by host encoder (`PresentComplete` backpressure, Spec 04). | 0-RTT fast path when SHM present-feedback bitmask already shows a free image index. |
| 22 | `vkQueuePresentKHR` (**Local Windowed Readback mode ONLY**) | Needed only when guest app composites into a local Wayland/X11/Win32 window via CPU pixel readback (Spec 04 Hybrid fallback). | DirectStream Zero-Copy Present is Class B Fire-and-Forget. |

---

### 1.3 Deferred Error Propagation Model (Spec-Compliant Async Errors)

Because Class B commands return `VK_SUCCESS` before the host executes them, `helios-host` surfaces asynchronous failures via **two complementary mechanisms defined in Spec 02**:
1. **Lock-Free Fast Latch (`HostStatusBlock` CL0, `0x1000..0x1040`, Spec 02 §3.2):**
   - `sticky_device_lost: AtomicU32` (`0` = healthy, `1` = `VK_ERROR_DEVICE_LOST` latched)
   - `first_async_error_vk_result: AtomicI32` (first non-zero `VkResult` from any fire-and-forget call)
   - `first_async_error_seq: AtomicU64` (`seq_id` of the first failing async command)
   - `first_async_error_queue_op: AtomicU32` (`((queue_id as u32) << 16) | (opcode as u32)`)
   - `async_error_count: AtomicU32` (monotonic counter of async errors in this session)
   - *(Host treats `HostStatusBlock` as strictly write-only mirror of host-private authoritative state — a malicious guest writing to `HostStatusBlock` can never alter host behavior.)*
2. **Detailed Unsolicited Event Delivery (`OP_EVT_ASYNC_ERROR` / `OP_EVT_DEVICE_LOST` on `CompRing[0]`, `FLAG_ASYNC_EVENT = 0x0010`, opcode range `0x0900..=0x09FF`):**
   ```rust
   // crates/helios-proto/src/events.rs (#![forbid(unsafe_code)])
   #[repr(C)]
   #[derive(Debug, Clone, Copy)]
   pub struct AsyncErrorEventPayload {
       pub cmd_seq: u64,        // Offending command packet seq_id
       pub failed_handle: u64,  // HeliosHandle that failed creation/use (or 0)
       pub vk_result: i32,      // Exact VkResult (e.g. -2 OOM, -4 DEVICE_LOST)
       pub queue_id: u16,       // Ring queue index that carried the command
       pub opcode: u16,         // Offending Helios opcode
       pub severity: u8,        // 1 = HandlePoisoned (recoverable), 2 = DeviceLost (fatal)
       pub _pad: [u8; 3],
   }
   ```
   *(Over `AF_VSOCK` / `TCP+TLS` fallback transports where `HostStatusBlock` is not mapped, `OP_EVT_ASYNC_ERROR` and `OP_EVT_DEVICE_LOST` deliver identical notifications over the stream!)*

#### Exact Error Semantics

1. **Fatal / Device-Losing Failures (`severity = 2`):**
   - Triggered by: host `VK_ERROR_DEVICE_LOST` (GPU hang/TDR), malformed wire packet after copy-out, forged handle attack exceeding threshold, or unrecoverable internal host error.
   - Host action: atomically writes `first_async_error_*` (if unset), sets `HostStatusBlock.sticky_device_lost.store(1, Ordering::Release)`, emits `OP_EVT_DEVICE_LOST` (`FLAG_ASYNC_EVENT`) on `CompRing[0]`, wakes all blocked `CompRing` waiters with `FLAG_ERROR` + `VK_ERROR_DEVICE_LOST`, and refuses all further commands on that `VkDevice` until `vkDestroyDevice` tears it down.
   - Guest action: checks `HostStatusBlock.sticky_device_lost.load(Ordering::Acquire)` (~1 ns L1 hit, or local `AtomicBool` mirror on stream fallback) at entry to `vkQueueSubmit[2]`, `vkWaitForFences`, `vkWaitSemaphores`, `vkQueueWaitIdle`, `vkDeviceWaitIdle`, `vkAcquireNextImageKHR`, and `vkQueuePresentKHR`. Per Vulkan 1.3 Section 4.2.4, returning `VK_ERROR_DEVICE_LOST` from any of these calls is 100% spec-compliant.
2. **Handle-Scoped Recoverable Failures (`severity = 1`):**
   - Triggered by: an async `CreateImage` / `CreateBuffer` / `CreateGraphicsPipelines` / `CreateShaderModule` failing (e.g. unexpected OOM or invalid SPIR-V) while the host GPU itself remains healthy.
   - Host action: records `SlotState::Poisoned(vk_result)` in that handle's `GenSlab` slot, updates `first_async_error_*` / increments `async_error_count`, and emits `OP_EVT_ASYNC_ERROR` on `CompRing[0]`. Any later async command referencing a `Poisoned` handle (e.g. `vkBindImageMemory`, `vkCreateImageView`, `vkCmdBindPipeline`) **propagates the poison** to derived handles and safely no-ops the host Vulkan call (zero host UB, zero Vulkan validation errors!).
   - Surface to guest: when a `vkQueueSubmit[2]` references a poisoned handle (or at the next Class C Sync barrier), the host completes the sync point with `FLAG_ERROR` + the root `vk_result` (or `VK_ERROR_DEVICE_LOST` if unrecoverable), and the guest drains `OP_EVT_ASYNC_ERROR` events to invoke any registered `VK_EXT_debug_utils` messenger callback.
3. **Why VMA / DXVK / VKD3D-Proton Never Crash on VRAM Limits:**
   - Because `vkAllocateMemory` reads `HostStatusBlock` CL1 (`vram_used_bytes`, `vram_hard_limit_bytes`, `vram_pressure_level`) lock-free (~15 ns) and automatically upgrades to Class C Sync (`FLAG_SYNC_REPLY`) whenever `requested_size > 64 MiB`, `vram_pressure_level != 0`, or `vram_used_bytes + guest_inflight_vram + requested_size >= 90% * vram_hard_limit_bytes`, memory allocators receive **synchronous** `VK_ERROR_OUT_OF_DEVICE_MEMORY` right when approaching quota and cleanly shrink their block size instead of hitting async failure!

---

## 2. Zero-Copy Coherent Host-Visible Memory (`COHERENT_SHM`)

### 2.1 Hardware-Grounded `VK_EXT_external_memory_host` Architecture (NVIDIA, AMD, Intel)

Infinibay v1 proved that `ivshmem-plain` maps cleanly into guest user space on Linux (UIO / PCI `resource2`) and Windows (Microsoft-signed `ivshmem` driver from `virtio-win.iso`, Spec 04). However, v1 only used `ivshmem` as a guest-local backing buffer and still copied bytes over TCP on `FlushMemory`.

Helios turns `ivshmem`'s `COHERENT_SHM` region into **true zero-copy `HOST_VISIBLE | HOST_COHERENT` GPU memory** using `VK_EXT_external_memory_host` (`VkImportMemoryHostPointerInfoEXT`):

```text
Guest App CPU write (*mapped_ptr = vertex_data)
       │  (direct CPU store into PCI BAR2 / KVM GPA -> host /dev/shm/helios/<vm-id> physical pages)
       ▼
Physical Host RAM Pages (4 KiB / 2 MiB aligned, pinned once at session init)
       ▲  (direct PCIe DMA read/write by Host GPU — ZERO memcpy, ZERO socket I/O, ZERO CPU hashing!)
       │
Host GPU VkDeviceMemory (imported via VkImportMemoryHostPointerInfoEXT, HOST_ALLOCATION_BIT_EXT)
```

#### Live Hardware Verification & Cross-Vendor Reality Check

Verified directly on the target development host (**2× NVIDIA RTX A5000, driver `620.85.02`, Vulkan 1.4.357**):
- `VK_EXT_external_memory_host`: **supported (revision 1)**
- `VkPhysicalDeviceExternalMemoryHostPropertiesEXT::minImportedHostPointerAlignment`: **`0x00001000` (4 KiB)**
- Host memory types:
  - `type 0`: Heap 1 (System RAM 46.98 GiB), flags `0x0`
  - `type 1, 2`: Heap 0 (VRAM 22.49 GiB), flags `DEVICE_LOCAL`
  - `type 3`: Heap 1 (System RAM), flags `HOST_VISIBLE | HOST_COHERENT`
  - `type 4`: Heap 1 (System RAM), flags `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
  - `type 5`: Heap 0 (VRAM BAR1), flags `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`

**Real-world multi-vendor constraints that Helios explicitly handles (zero hand-waving):**

| Host GPU Vendor | `VK_EXT_external_memory_host` Behavior | Critical Real-World Caveat | Helios Handling |
| :--- | :--- | :--- | :--- |
| **NVIDIA** (RTX A5000 / Ada / Blackwell / Turing+) | Supported (`minImportedHostPointerAlignment = 4096`). | `vkGetMemoryHostPointerPropertiesEXT` only sets bits for System-RAM `HOST_VISIBLE | HOST_COHERENT` types (types `3`/`4`), **never** `DEVICE_LOCAL` (`1`/`2`/`5`). `VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT` works for `VkBuffer`s, but is often unsupported for `VkImage`s. | Pre-import super-slabs using `host_ptr_props.memoryTypeBits`; exclude `COHERENT_SHM` from `VkImage` types if `ExternalImageFormatProperties` reports unsupported. |
| **AMD RADV** (Linux `amdgpu`) | Supported (`AMDGPU_GEM_USERPTR`, typically `4096` alignment, GTT `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`). | Older kernels (<6.2) or certain `tmpfs` mount options can reject file-backed `MAP_SHARED` userptr VMAs (`EINVAL`), and `AMDGPU_GEM_USERPTR` forbids `DEVICE_LOCAL`. | Mandatory startup **1-slab import probe** catches rejection cleanly and drops to §2.3 automatic fallback without crashing! |
| **Intel ANV** (Linux `i915` / `xe`) | Supported (`4096` alignment, system/GTT coherent). | Legacy `i915` userptr rejects `MAP_SHARED` file-backed VMAs (`-EINVAL` on `DRM_IOCTL_I915_GEM_USERPTR`), whereas modern `xe` and `memfd`/hugetlbfs configurations vary by kernel. | Mandatory startup **1-slab import probe** detects kernel capability dynamically; never assumes userptr succeeds without testing! |

#### 2.1.1 Mandatory Host Startup Probe & Pre-Imported Super-Slab Design

Instead of calling `vkAllocateMemory(VkImportMemoryHostPointerInfoEXT)` on every guest allocation — which would exhaust NVIDIA's `maxMemoryAllocationCount = 4096` and trigger expensive `get_user_pages()` kernel pinning on every buffer — `helios-host` **pre-imports the `COHERENT_SHM` region ONCE at `vkCreateDevice` time**:

1. **Query alignment & dynamic super-slab sizing:** Read `VkPhysicalDeviceExternalMemoryHostPropertiesEXT::minImportedHostPointerAlignment` (`A_host`). Set `slab_granularity = max(4096, A_host)`. Given the VM's `coherent_heap_size` (derived from Spec 02 SHM sizing: default `256 MiB`, min `64 MiB` yielding `~36 MiB` heap, max `4 GiB`; Infinibay policy `64..=1024 MiB` power-of-two):
   - Compute `super_slab_size = min(64 MiB, largest_pow2_le(coherent_heap_size))` clamped down to **`16 MiB`** (and aligned up to `max(2 MiB, A_host)`).
   - If `coherent_heap_size < 16 MiB` (cannot fit even one `16 MiB` super-slab), disable `COHERENT_SHM` cleanly and activate §2.3 fallback!
   - *(On a `64 MiB` minimum SHM region with `~36 MiB` heap, this produces `1 × 32 MiB` or `2 × 16 MiB` super-slabs instead of `0`!)*
2. **Verify SHM region alignment & host IO-coherency:** Confirm `shm_coherent_base_ptr as usize % max(2 MiB, A_host) == 0` and `shm_coherent_len >= super_slab_size`. **ARM64 KVM note:** On non-x86 hosts (ARM64), `COHERENT_SHM` additionally requires hardware PCIe/DMA IO-coherency between KVM guest stage-2 normal-cacheable RAM and the host GPU; if the host platform probe cannot confirm hardware IO-coherency, `helios-host` declines `COHERENT_SHM` and activates §2.3 explicit flush/invalidate fallback.
3. **Probe host pointer properties:** Call `vkGetMemoryHostPointerPropertiesEXT(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, shm_coherent_base_ptr, &mut host_ptr_props)`. If `host_ptr_props.memory_type_bits == 0` or call fails -> disable `COHERENT_SHM` and activate §2.3 transparent fallback.
4. **Select host memory type `T_shm`:** Pick a bit in `host_ptr_props.memory_type_bits` whose `propertyFlags` contains `HOST_VISIBLE | HOST_COHERENT` (preferring `HOST_CACHED` so guest-written + GPU-readback transfers both run at full cached DRAM speed). Also record whether `HOST_CACHED` is set on `T_shm`.
5. **Probe external buffer support:** Call `vkGetPhysicalDeviceExternalBufferProperties` with `handleType = HOST_ALLOCATION_BIT_EXT` across representative usages (`TRANSFER_SRC | TRANSFER_DST | UNIFORM_BUFFER | STORAGE_BUFFER | VERTEX_BUFFER | INDEX_BUFFER | INDIRECT_BUFFER | SHADER_DEVICE_ADDRESS`). Verify `VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT` is present and check `DEDICATED_ONLY_BIT`. (If `DEDICATED_ONLY_BIT` is unexpectedly set on an exotic driver, fall back to §2.3 rather than risking invalid sub-allocation!)
6. **Pre-import super-slabs (smoke test + activation):** Partition the VM's `COHERENT_SHM` region into `N_slabs = coherent_heap_size / super_slab_size` contiguous super-slabs (e.g. `3 × 64 MiB` or `12 × 16 MiB` in a `256 MiB` default SHM; `2 × 16 MiB` in a `64 MiB` min SHM) and call `vkAllocateMemory` **once per super-slab** with:
   ```rust
   let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
       .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
       .host_pointer(super_slab_ptr);
   let alloc_info = vk::MemoryAllocateInfo::default()
       .allocation_size(super_slab_size)
       .memory_type_index(t_shm)
       .push_next(&mut import_info);
   ```
   - If the first super-slab import returns `VK_ERROR_INVALID_EXTERNAL_HANDLE` or `VK_ERROR_OUT_OF_HOST_MEMORY`, `helios-host` logs a single info-level message (`"VK_EXT_external_memory_host probe declined by driver/kernel; enabling transparent delta fallback"`), frees any partial imports, and sets `COHERENT_SHM_ENABLED = false` in the `CreateDevice` reply.
   - Note: `helios-host` MUST keep the `ivshmem` `mmap` alive until AFTER `vkFreeMemory` on all pre-imported super-slabs during device teardown (§5.1, Stage 19) to satisfy Vulkan spec VUID-vkFreeMemory-memory-00677!

#### 2.1.2 Synthetic Guest Memory Type Table

`helios-host` exposes a clean, honest, vendor-neutral memory hierarchy to the guest in `vkGetPhysicalDeviceMemoryProperties`:

| Guest Memory Type Index | `VkMemoryPropertyFlags` | Backing Heap | Exposed Size | Intended Workloads |
| :--- | :--- | :--- | :--- | :--- |
| **`0`** | `DEVICE_LOCAL` | Heap 0 (`DEVICE_LOCAL`) | `vm_vram_hard_limit` (from `helios-vram-ledger`) | Optimal textures, render targets, static vertex/index/SSBO VRAM buffers. |
| **`1`** | `HOST_VISIBLE | HOST_COHERENT` | Heap 1 (`COHERENT_SHM` or Fallback) | `coherent_shm_size` (e.g. 256–1024 MiB) | Staging upload buffers, dynamic uniform/ring buffers, zero-copy CPU->GPU streaming. |
| **`2`** *(when `T_shm` has `HOST_CACHED`, or fallback)* | `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` | Heap 1 | Same Heap 1 | GPU->CPU readback buffers, query staging, DXVK dynamic staging. |
| **`3`** *(only if `COHERENT_SHM` active AND driver rejects `HOST_ALLOCATION_BIT_EXT` for images/BDA)* | `HOST_VISIBLE | HOST_COHERENT` | Heap 2 (Host Fallback Staging, e.g. 512 MiB) | Host staging fallback | Linear host-visible `VkImage`s or `COHERENT_SHM` overflow allocations (routed via §2.3). |

> **Why ReBAR (`DEVICE_LOCAL | HOST_VISIBLE`) is NOT faked:** `VK_EXT_external_memory_host` only imports system RAM, never PCIe BAR1 VRAM. Advertising an honest discrete-GPU hierarchy (`DEVICE_LOCAL` + fast `COHERENT_SHM` `HOST_VISIBLE | HOST_COHERENT`) ensures DXVK, VKD3D-Proton, and VMA place hot render targets in true host VRAM (`Type 0`) and upload through zero-copy `COHERENT_SHM` staging (`Type 1/2`) at PCIe Gen4 DMA bandwidth (>15–25 GB/s).

#### 2.1.3 Zero-VUID Lazy `VkBuffer` Materialization & `BufferMemoryReqTable`

Vulkan spec **VUID-vkBindBufferMemory-memory-02985** strictly mandates that a `VkBuffer` bound to imported host-pointer memory MUST have been created with `VkExternalMemoryBufferCreateInfo { handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT }`. Conversely, attaching `VkExternalMemoryBufferCreateInfo` to a `DEVICE_LOCAL` VRAM buffer can narrow `memoryTypeBits` on some drivers.

Helios solves this with **zero VUID violations and zero extra round-trips**:
1. **At `vkCreateDevice`:** `helios-host` uses Vulkan 1.3 core `vkGetDeviceBufferMemoryRequirements` to probe BOTH a **normal buffer** and an **external (`HOST_ALLOCATION_BIT_EXT`) buffer** at **two probe sizes (`size = 1` AND `size = 4097`)** across canonical buffer usage classes (transfer, UBO, SSBO, vertex/index, texel, indirect, BDA), incorporating `VkPhysicalDeviceRobustness2PropertiesEXT::robustUniformBufferAccessSizeAlignment` and `robustStorageBufferAccessSizeAlignment` (since `VK_EXT_robustness2` is unconditionally enabled on host!). It builds `BufferMemoryReqTable`:
   - `alignment = max(normal_reqs.alignment, ext_reqs.alignment)` (power of two; also records `max_coherent_buffer_alignment` across all `COHERENT_SHM`-compatible classes for §2.2 Tier 2 sizing).
   - `size_granularity = max(alignment, robust_access_size_alignment_for_usage)` (when `size_1 == align_up(1, size_granularity)` AND `size_4097 == align_up(4097, size_granularity)`).
   - **Non-Linearity Guard:** If any usage class exhibits non-linear padding (`size_4097 != align_up(4097, size_granularity)` or `size_1 != size_granularity`), that entry is marked `SyncFallback`, forcing `vkGetBufferMemoryRequirements` for that usage class through Class C Sync rather than risking under-allocation!
   - `memory_type_bits = normal_guest_bits | (if ext_compatible { COHERENT_SHM_BITS } else { FALLBACK_HOST_BITS })`.
   - Note: If `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT` is requested and the host driver does NOT support `VkMemoryAllocateFlagsInfo::DEVICE_ADDRESS_BIT` on imported host memory, `helios-host` omits `COHERENT_SHM_BITS` from BDA buffers (routing BDA buffers to `DEVICE_LOCAL` or `Type 3` fallback) — verified live during the `vkCreateDevice` probe!
2. **At async `vkCreateBuffer(handle, desc)`:** `helios-host` stores `BufferState::Deferred(desc)` in `GenSlab<BufferEntry>` without calling host `vkCreateBuffer` yet.
3. **At async `vkBindBufferMemory(buf_handle, mem_handle, bind_offset)`:**
   - If `mem_handle` is `COHERENT_SHM`: host creates the real `vk::Buffer` WITH `VkExternalMemoryBufferCreateInfo { handleTypes: HOST_ALLOCATION_BIT_EXT }` and binds it to `(super_slab.vk_memory, mem.slab_offset + bind_offset)`.
   - If `mem_handle` is `DEVICE_LOCAL` or `Type 3`: host creates the real `vk::Buffer` WITHOUT `VkExternalMemoryBufferCreateInfo` and binds it to `(mem.vk_memory, bind_offset)`.
   - *(If an exotic buffer triggers the Class C Sync fallback for `vkGetBufferMemoryRequirements` before bind, host creates a temporary query or uses `vkGetDeviceBufferMemoryRequirements` without binding!)*

---

### 2.2 O(1) Segregated Buddy + Sub-Page Slab Allocator (`COHERENT_SHM` Guest Heap)

Guest `helios-vk-icd` manages the `COHERENT_SHM` region (mapped from `ivshmem` BAR2) using a **two-tier deterministic allocator** whose metadata lives exclusively in **guest-private RAM** (never inside SHM, so a stray GPU write can never corrupt allocator pointers):

#### Tier 1: Per-Super-Slab Binary Buddy Allocator (`slab_granularity` .. `super_slab_size`)

- Each super-slab (`16 MiB`, `32 MiB`, or `64 MiB`, imported as 1 host `VkDeviceMemory`) is managed by a buddy allocator with dynamic `max_order = log2(super_slab_size / slab_granularity)` (for `slab_granularity = 4096`: `max_order = 12` for 16 MiB, `13` for 32 MiB, `14` for 64 MiB — i.e., `13..=15` orders):
  - `block_size(k) = slab_granularity << k` (order `0` = 4 KiB, order `9` = 2 MiB, order `max_order` = `super_slab_size`).
  - Total leaf nodes per 64 MiB super-slab = `16,384` (compact metadata: ~32 KiB per 64 MiB super-slab).
- **O(1) Allocation:**
  1. Compute `order = ceil_log2(max(size, align).max(slab_granularity) / slab_granularity)`.
  2. Find lowest available order via `let avail = (free_mask >> order).trailing_zeros() + order` (**single CPU `tzcnt` instruction — O(1)!**).
  3. Pop head block from `free_lists[avail]`; split down to `order`, pushing right-hand buddies onto `free_lists[avail-1..order]` (at most `max_order` pointer updates — strict O(1) worst case!).
  4. **Zero external fragmentation drift** and guaranteed power-of-two alignment (every order-`k` block is naturally aligned to `slab_granularity << k`, satisfying arbitrary `VkBuffer` alignment requirements including 256 B UBO, 4 KiB page, and 64 KiB / 2 MiB huge-page alignments!).
- **O(1) Free & Immediate Coalescing:**
  - `buddy_offset = offset ^ (slab_granularity << order)`.
  - Check 1-bit `is_free_at_order[order][buddy_idx]`; while buddy is free and `order < max_order`, unlink buddy from `free_lists[order]` (O(1) intrusive doubly-linked list), merge `offset = offset.min(buddy_offset)`, increment `order`, repeat.

#### Tier 2: Sub-Page Slab Cache (Alignment-Clamped `min_slot .. slab_granularity / 2`)

- Many Vulkan apps allocate small `HOST_VISIBLE` buffers (`<= 2 KiB`) for uniform constants or staging descriptors.
- To prevent **`VUID-vkBindBufferMemory-memoryOffset-01036`**, Tier 2 clamps its minimum size class dynamically at `vkCreateDevice` time to:
  `min_slot = next_pow2(max(256, max_coherent_buffer_alignment, minMemoryMapAlignment))`
  (using `max_coherent_buffer_alignment` from `BufferMemoryReqTable`, §2.1.3).
  - When `min_slot < slab_granularity` (e.g. `min_slot = 256` on RTX A5000 where `slab_granularity = 4096`): Tier 2 carves order-0 buddy blocks into power-of-two size classes (`min_slot`, `2*min_slot`, ..., `slab_granularity / 2`, e.g. `256 B`, `512 B`, `1024 B`, `2048 B`) tracked by a `u16` free bitmap per page (`trailing_zeros()` = O(1) alloc/free).
  - When `min_slot >= slab_granularity` (e.g. a host driver requiring `4096 B` alignment on external buffers): **Tier 2 is automatically disabled** and all allocations are served directly from Tier 1 Buddy (`>= slab_granularity`).
- **Vulkan Spec Compliance:** `minMemoryMapAlignment` is reported as `min_slot.min(slab_granularity)` (at least `max(64, host.minMemoryMapAlignment)`), and every sub-page allocation's offset inside its super-slab is guaranteed to be a multiple of its size class (`>= max_coherent_buffer_alignment`), satisfying all `vkBindBufferMemory` offset alignment VUIDs!

#### Safe Deferred-Reclaim Quarantine Queue (Zero Use-After-Free, Zero RTT)

```rust
struct QuarantinedSlab {
    super_slab_id: u16,
    queue_id: u16,      // SPSC queue index that carried the async FreeMemory packet
    offset: u32,        // Byte offset within super-slab
    class: AllocClass,  // Buddy(order) | SubPage(size_class, slot_idx)
    free_cmd_seq: u64,  // Ring seq_id of the async FreeMemory packet on queue_id
}
```

1. Guest calls `vkFreeMemory(mem_handle)` on queue `q`:
   - Guest emits async `FreeMemory { handle }` at ring sequence `S = free_cmd_seq` on `CmdRing[q]`.
   - Guest does **NOT** immediately return the SHM range to the buddy/slab allocator! Instead, it pushes `QuarantinedSlab { ..., queue_id: q, free_cmd_seq: S }` onto queue `q`'s FIFO `VecDeque`.
2. Reclaim pass (run lock-free at the start of every `alloc` and opportunistically on `vkQueueSubmit`):
   - Reads `consumed = QueuePairControl[q].consumed_cmd_seq.load(Ordering::Acquire)` (Spec 02 §3.3).
   - Pops every front entry where `entry.free_cmd_seq <= consumed` and returns it to Tier 1/Tier 2 (coalescing immediately).
   - **Invariant:** Per Vulkan spec, a well-behaved guest MUST NOT call `vkFreeMemory` while any host GPU submission is still executing against that memory (it waits on a fence/timeline first). Furthermore, when `helios-host` processes `FreeMemory` on a `COHERENT_SHM` handle, if any `QueueWorker` still holds an active in-flight reference to that slab (e.g. from a buggy guest), `helios-host` defers advancing `QueuePairControl[q].consumed_cmd_seq` past `S` (or waits for that `QueueWorker`'s timeline retire value before acknowledging), guaranteeing **zero host-GPU/guest-CPU data races even under buggy guest apps**!
3. **Graceful Overflow:** If all `COHERENT_SHM` super-slabs are temporarily exhausted (even after draining the quarantine queue), `helios-vk-icd` seamlessly allocates that single `VkDeviceMemory` on **Type 3 (Host Fallback Staging)** so the guest app never gets spurious OOM while VRAM/host RAM is available.

---

### 2.3 Automatic Transparent Fallback (No `VK_EXT_external_memory_host`, No `ivshmem`, or `AF_VSOCK` / TCP+TLS)

When `COHERENT_SHM` is unavailable (e.g. `AF_VSOCK` / TCP+TLS transport, older `i915` kernel rejecting `MAP_SHARED` userptr, or `COHERENT_SHM` pool overflow), `helios-vk-icd` activates a three-tier **zero-config fallback** that completely replaces Infinibay v1's slow scalar FNV-1a hashing:

1. **Tier A — Explicit Non-Coherent (`vkFlushMappedMemoryRanges` / `vkInvalidateMappedMemoryRanges`):**
   - Zero page scanning: guest copies only the exact `[offset, offset + size)` range specified by the application into the SHM **Bulk Data Arena** (or chunked stream packet over `AF_VSOCK`/TCP+TLS) and pushes an async `WriteMemoryRange` packet (`0` RTT).
   - `vkInvalidateMappedMemoryRanges` issues a Class C Sync `ReadMemoryRange` request fetching only the requested slice.
2. **Tier B — OS Hardware Write-Tracking for `HOST_COHERENT` Fallback:**
   - **Windows 10/11 guests:** Allocate mapped shadow buffers with `VirtualAlloc(NULL, aligned_size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)`. Before `vkQueueSubmit[2]` or `vkUnmapMemory`, call Win32 `GetWriteWatch(WRITE_WATCH_FLAG_RESET, base, len, dirty_addrs, &count, &granularity)` — kernel-tracked dirty page list in **O(dirty pages)** with **zero CPU hashing, zero signal handlers, and zero Wine/DXVK/anti-cheat conflicts**!
   - **Linux guests:** Probe unprivileged `userfaultfd(UFFD_USER_MODE_ONLY)` with `UFFDIO_REGISTER_MODE_WP` (Linux 5.7+). Clean mapped pages are write-protected via `UFFDIO_WRITEPROTECT`; a dedicated tiny watcher thread catches write faults, marks the page bit in an `AtomicU64` dirty bitmap, and unprotects the page in ~1.5 µs — **zero `SIGSEGV` handler installation** (so game/JVM/Wine `SIGSEGV` handlers are never disrupted!).
3. **Tier C — SIMD Cache-Line Delta Fallback (Universal / Seccomp-Restricted Linux):**
   - If `userfaultfd` WP is blocked by container/guest seccomp, fall back to comparing against a clean shadow snapshot using **AVX2 (`_mm256_cmpeq_epi64`) / NEON (`vceqq_u64`)** 256-bit/128-bit vector compare (>25 GB/s — >25x faster than v1's byte-wise FNV-1a!).
   - **Sub-Page Cache-Line Delta Optimization:** For dirty 4 KiB pages where `< 25%` of 64-byte cache lines changed (typical for DXVK/VKD3D constant buffer ring updates), Helios transmits a compact `u64` dirty-line bitmask + only the modified 64-byte cache lines instead of the whole 4 KiB page (up to **64x bandwidth reduction** on `AF_VSOCK`/TCP+TLS!).
   - Contiguous dirty pages are coalesced into runs up to `4 MiB` and streamed fire-and-forget into the Bulk Data Arena ahead of `vkQueueSubmit`.

---

## 3. Vulkan 1.3 Core + Critical Extensions for Gaming, CAD, DXVK, VKD3D-Proton & Zink

Helios targets **Vulkan 1.3** as its baseline advertised API version (`VK_API_VERSION_1_3`, capped to host GPU version if `< 1.3`) and strictly intersects every extension against the physical host GPU (`NVIDIA`, `AMD`, `Intel`) so Helios **never lies** about unsupported hardware features.

### 3.1 Mandatory Extension Matrix & Workload Mapping

| Extension / Core Promotion | Core In | Why Mandatory (DXVK / VKD3D-Proton / Zink / CAD) | Helios Wire & Host Mapping Strategy | Multi-Vendor Status (NV / AMD / Intel) |
| :--- | :--- | :--- | :--- | :--- |
| **`VK_KHR_dynamic_rendering`** | **1.3** | Eliminates `VkRenderPass`/`VkFramebuffer` combinatorial explosion; **required by VKD3D-Proton (D3D12) and DXVK 2.x**. | First-class binary opcodes `CmdBeginRendering` (`0x0024`) & `CmdEndRendering` (`0x0025`); `VkPipelineRenderingCreateInfo` serialized in `CreateGraphicsPipelines`. | Universal (NV / RADV / ANV) |
| **`VK_KHR_synchronization2`** | **1.3** | 64-bit stage/access masks & `vkQueueSubmit2` / `vkCmdPipelineBarrier2`; **required by VKD3D-Proton & modern DXVK**. | Native 64-bit `VkPipelineStageFlags2`/`VkAccessFlags2` in `CmdPipelineBarrier2` (`0x0020`), `CmdWriteTimestamp2` (`0x0046`), and `QueueSubmit2`. | Universal (NV / RADV / ANV) |
| **`VK_KHR_timeline_semaphore`** | **1.2** | Maps D3D12 `ID3D12Fence` 1:1; drives Helios's own zero-copy present & command-buffer recycling. | `CreateSemaphore` with `SEMAPHORE_TYPE_TIMELINE` allocates an atomic `u64` slot in SHM telemetry for 0-RTT reads/waits; host signals/waits natively. | Universal (NV / RADV / ANV) |
| **`VK_EXT_descriptor_indexing`** | **1.2** | Bindless texture/buffer arrays, `UPDATE_AFTER_BIND`, `PARTIALLY_BOUND`, `VARIABLE_DESCRIPTOR_COUNT`; **mandatory for VKD3D-Proton (D3D12 root signature descriptor tables) & modern engines**. | `VkDescriptorSetLayoutBindingFlagsCreateInfo` & `VkDescriptorSetVariableDescriptorCountAllocateInfo` encoded directly in `CreateDescriptorSetLayout` / `AllocateDescriptorSets`; `UpdateDescriptorSets` supports updating pending sets cleanly. | Universal (NV / RADV / ANV) |
| **`VK_KHR_buffer_device_address`** | **1.2** | Maps D3D12 `ID3D12Resource::GetGPUVirtualAddress()` & root CBV/SRV/UAV pointers; **VKD3D-Proton refuses to initialize without BDA**. | Advertise `bufferDeviceAddress = VK_TRUE` (do **not** expose `CaptureReplay` or `MultiDevice`). `vkGetBufferDeviceAddress` is Class C Sync (cached per `VkBuffer` handle). **MANDATORY SECURITY REQUIREMENT:** `VK_EXT_robustness2` (`robustBufferAccess2`) does **NOT** bounds-check `PhysicalStorageBuffer` raw GPU pointers, and multiple `VkDevice`s inside a single OS process do **NOT** guarantee hardware PPGTT isolation across all host drivers (e.g. `libdrm_amdgpu` DRM-fd deduplication or NVIDIA process-scoped driver allocations). Therefore, **`--sandbox-mode=process-per-vm` (Spec 05) is MANDATORY** whenever BDA is exposed to untrusted multi-VM tenants (giving each VM its own OS process, DRM FD, and hardware GPU PPGTT/MMU address space!). Running `--sandbox-mode=in-process` with BDA enabled is **strictly restricted to trusted single-tenant deployments**; multi-tenant `in-process` deployments MUST force `bufferDeviceAddress = VK_FALSE`. | Universal (NV / RADV / ANV) |
| **`VK_EXT_extended_dynamic_state`** | **1.3** | Dynamic cull mode, front face, primitive topology, viewport/scissor with count, vertex input binding stride, depth test/write/compare/bounds, stencil test/op; **critical for DXVK 2.x / VKD3D / Zink pipeline count reduction**. | Compact 8-byte-aligned `HCMD` opcodes `0x0034..0x003F`; zero wire round-trips. | Universal (NV / RADV / ANV) |
| **`VK_EXT_extended_dynamic_state2`** | **1.3** *(partial)* | Dynamic rasterizer discard, depth bias enable, primitive restart enable, plus EXT-only `patchControlPoints` and `logicOp`; **required by DXVK / Zink (OpenGL 4.6)**. | Compact `HCMD` opcodes `0x0040..0x0045`; EXT sub-features (`extendedDynamicState2LogicOp`, `extendedDynamicState2PatchControlPoints`) intersected with host GPU. | Universal (NV / RADV / ANV) |
| **`VK_EXT_extended_dynamic_state3`** | EXT | Dynamic polygon mode, alpha-to-coverage, color blend enable/equation/write-mask, depth clamp, tessellation origin, logic op enable; **dramatically reduces shader stutter in DXVK 2.x, VKD3D-Proton, and Zink (OpenGL state machine)**. | Advertised per-feature bit from host `VkPhysicalDeviceExtendedDynamicState3FeaturesEXT`; compact `HCMD` opcodes `0x0050..0x005F`. | Supported on NV (620.x), RADV, ANV |
| **`VK_KHR_push_descriptor`** | EXT *(1.4)* | Pushes descriptors directly in command buffers (`vkCmdPushDescriptorSetKHR`) without allocating/pooling `VkDescriptorSet`s; **heavily used by DXVK (D3D9/10/11) and Zink**. | `CmdPushDescriptorSet` (`0x0013`) embeds inline descriptor writes directly in `HCMD` stream (`0` RTT, zero descriptor pool traffic!). `vkCmdPushDescriptorSetWithTemplateKHR` expanded guest-side into `CmdPushDescriptorSet`. | Universal (NV / RADV / ANV) |
| **`VK_EXT_transform_feedback`** | EXT | Maps **D3D10/D3D11 Stream Output (SO)** in DXVK and **OpenGL Transform Feedback** in Zink (CAD/Blender/legacy games). | `CmdBindTransformFeedbackBuffers` (`0x004A`), `CmdBeginTransformFeedback` (`0x004B`), `CmdEndTransformFeedback` (`0x004C`), `CmdBeginQueryIndexed` (`0x004D`), `CmdEndQueryIndexed` (`0x004E`), `CmdDrawIndirectByteCount` (`0x004F`), plus `VkPipelineRasterizationStateStreamCreateInfoEXT` in graphics pipelines. | Universal (NV / RADV / ANV) |
| **`VK_EXT_robustness2`** | EXT | Required by **DXVK & VKD3D-Proton** for D3D11/D3D12 out-of-bounds zero-read semantics & `nullDescriptor` (binding `VK_NULL_HANDLE` buffers/images); **ALSO mandatory host security boundary** preventing cross-VM OOB VRAM reads! | Host `VkDevice` **unconditionally enables** `robustBufferAccess2` and `robustImageAccess2` whenever supported by host GPU (even if guest did not request them!), plus exposes `nullDescriptor` to guest. | Supported on NV (620.x), RADV, ANV |
| **`VK_EXT_custom_border_color`** | EXT | Arbitrary RGBA border colors on `VkSampler`; **required by D3D9/10/11/12 (DXVK/VKD3D) and OpenGL 4.6 (Zink)** for shadow maps and CAD textures. | `VkSamplerCustomBorderColorCreateInfoEXT` serialized in `CreateSampler` (`customBorderColorWithoutFormat` intersected with host GPU). | Universal (NV / RADV / ANV) |
| **`VK_KHR_shader_draw_parameters`** | **1.1** | `gl_BaseVertex` / `gl_BaseInstance` / `gl_DrawID` in SPIR-V; **required by DXVK, VKD3D-Proton, and Zink multi-draw**. | Enabled in `PhysicalDeviceVulkan11Features::shaderDrawParameters`; zero extra wire opcodes (pure SPIR-V capability). | Universal (NV / RADV / ANV) |
| **`VK_EXT_graphics_pipeline_library`** | EXT | Splits graphics pipeline compilation into 4 independent linkable stages (`VERTEX_INPUT_INTERFACE`, `PRE_RASTERIZATION_SHADERS`, `FRAGMENT_SHADER`, `FRAGMENT_OUTPUT_INTERFACE`); **core mechanism behind DXVK 2.0+ stutter-free async shader compilation**. | `VkGraphicsPipelineLibraryCreateInfoEXT` & `VkPipelineLibraryCreateInfoKHR` (library `HeliosHandle` array) serialized in `CreateGraphicsPipelines`; host compiles independent libraries concurrently on `PipelineCompilePool` and links fast (`LINK_TIME_OPTIMIZATION_BIT_EXT` optional). | Supported on NV (620.x), RADV, ANV |

### 3.2 Supporting Vulkan 1.2/1.3 & Zink OpenGL 4.6 Extensions

In addition to the 14 headline extensions above, `helios-host`'s allowlist enables these zero-or-low-overhead extensions whenever exposed by the host GPU (directly building on Infinibay v1's proven list while filling Zink/DXVK gaps):
- **Core 1.2/1.3 features & aliases:** `VK_KHR_maintenance1..4`, `VK_KHR_scalar_block_layout`, `VK_KHR_uniform_buffer_standard_layout`, `VK_KHR_shader_float16_int8`, `VK_KHR_8bit_storage`, `VK_KHR_16bit_storage`, `VK_KHR_storage_buffer_storage_class`, `VK_KHR_separate_depth_stencil_layouts`, `VK_KHR_depth_stencil_resolve`, `VK_KHR_create_renderpass2`, `VK_KHR_copy_commands2`, `VK_KHR_spirv_1_4`, `VK_KHR_shader_float_controls`, `VK_KHR_get_memory_requirements2`, `VK_KHR_bind_memory2`, `VK_KHR_dedicated_allocation`, `VK_KHR_image_format_list`, `VK_KHR_sampler_mirror_clamp_to_edge`, `VK_KHR_variable_pointers`, `VK_KHR_multiview`, `VK_KHR_relaxed_block_layout`, `VK_KHR_driver_properties`, `VK_KHR_draw_indirect_count`, `VK_EXT_host_query_reset`, `VK_EXT_subgroup_size_control`, `VK_EXT_inline_uniform_block`, `VK_EXT_pipeline_creation_cache_control`, `VK_EXT_shader_demote_to_helper_invocation`.
- **DXVK / VKD3D / Zink state fidelity:** `VK_EXT_vertex_attribute_divisor`, `VK_EXT_line_rasterization`, `VK_EXT_provoking_vertex`, `VK_EXT_depth_clip_enable`, `VK_EXT_color_write_enable`, `VK_EXT_conditional_rendering`, `VK_EXT_conservative_rasterization`, `VK_KHR_fragment_shader_barycentric`, `VK_KHR_swapchain` (offscreen/zero-copy backed per Spec 04).
- **Explicitly Excluded (Security / Correctness):** `sparse_binding` / `sparse_residency*`, `protected_memory`, `buffer_device_address_capture_replay`, `VK_KHR_external_memory_fd` (guest-facing — external memory FDs are strictly host-internal between `helios-host` and `infinigpu-host`!).

---

## 4. Cross-VM Content-Addressed Shader & Pipeline Cache

Shader compilation stutter is the #1 perceived performance defect in virtualized gaming and CAD desktops. When 10 VDI users open Blender, AutoCAD, or a DXVK/VKD3D game on the same host GPU, recompiling identical SPIR-V shaders 10 times wastes tens of CPU-seconds per VM. Helios solves this with a **two-layer, BLAKE3 content-addressed, host-validated shared cache**.

### 4.1 Layer 1: SPIR-V Content-Addressed Store (`SpirvCas`)

1. **Key:** `spirv_hash = blake3::hash(&spirv_bytes)` (`[u8; 32]`). BLAKE3 hashes at ~3–6 GB/s on modern x86_64/ARM64 (~10x faster than SHA-256) with 256-bit cryptographic collision resistance.
2. **Wire Deduplication:**
   - Guest `helios-vk-icd` hashes SPIR-V locally in `vkCreateShaderModule` and checks a session-local `HashSet<[u8; 32]>`.
   - If the hash was already sent during this session, guest sends `CreateShaderModuleByHash { handle, spirv_hash }` (**40 bytes** instead of 50–500 KiB SPIR-V).
   - On first upload, guest sends `CreateShaderModule { handle, spirv_hash, bulk_ref_or_inline_bytes }`.
3. **Host Validation & Deduplication Security Rule:**
   - On full upload, `helios-host` copies SPIR-V bytes out of SHM (**TOCTOU guard**), verifies `len > 0 && len % 4 == 0 && len <= MAX_SPIRV_BYTES (16 MiB)` and `u32::from_le_bytes(bytes[0..4]) == 0x0723_0203`, and **recomputes `blake3::hash(&bytes)` on the host** (rejecting any packet where computed hash != claimed `spirv_hash` to prevent hash-poisoning!).
   - `helios-host` looks up `spirv_hash` in the global read-mostly `SpirvCas` (`RwLock<LruCache<[u8; 32], Arc<ValidatedSpirv>>>`, default 512 MiB cap):
     - **Hit:** Skips expensive SPIR-V structural validation (`spirv-val` / Naga validator, Spec 05) because an identical byte-for-byte SPIR-V module already passed validation!
     - **Miss:** Runs SPIR-V validator (enforcing permitted capabilities, no forbidden extensions, bounded control flow/array bounds per Spec 05); only validated modules are inserted into `SpirvCas`.

### 4.2 Layer 2: Shared Cross-VM `VkPipelineCache` Store (`PipelineCas`)

#### 4.2.1 Hardware & Driver Partition Key

Host GPU pipeline cache binaries (`vkGetPipelineCacheData`) are opaque, driver-internal machine code blobs that can crash if loaded on a different GPU architecture, driver patch version, or robustness configuration. Helios strictly partitions the cache by:

```rust
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DriverCachePartition {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16], // From VkPhysicalDeviceProperties
    pub robustness_mask: u64,          // Hash of host-enforced robustness2/robustBufferAccess flags
    pub helios_cache_abi: u32,         // Monotonic Helios schema version (= 1)
}
```

Directory on host: `/var/cache/helios/pipelines/<blake3(DriverCachePartition)_hex>/`.

#### 4.2.2 Canonical Cross-VM Pipeline Content Key

Because `VkShaderModule`, `VkPipelineLayout`, and `VkRenderPass` handles differ across VMs, Helios computes a **handle-independent canonical pipeline key**:
```text
pipeline_key = blake3(
    pipeline_kind (graphics | compute | gpl_part)
    || sorted shader stages: (stage_flags, spirv_hash, entry_point_utf8, specialization_bytes)
    || canonical_pipeline_layout_hash (descriptor_set_layout_bindings + push_constant_ranges)
    || canonical_render_pass_or_dynamic_rendering_formats_hash
    || canonical_fixed_function_state_bytes (vertex input, blend, raster, depth/stencil, dynamic states)
    || linked_gpl_library_keys[] (if VK_EXT_graphics_pipeline_library)
)
```
Identical pipelines built by **different VMs** produce the **exact same `pipeline_key`**!

#### 4.2.3 Security & Isolation Guarantees (Read-Only Lookup, Validated Host Write)

1. **Zero Untrusted Guest Cache Blobs:** When a guest calls `vkCreatePipelineCache(pInitialData)`, `helios-host` **NEVER passes guest-supplied `pInitialData` to the host Vulkan driver**! Vendor driver binary cache parsers are not hardened against adversarial fuzzing. Every cached binary blob on the host is generated **exclusively by the trusted host GPU driver** from **host-validated SPIR-V**.
2. **Read-Only Lookup / Actor-Serialized Write:**
   - Each `DriverCachePartition` maintains an in-memory shared read-only `vk::PipelineCache` snapshot (reloaded cleanly on merge) plus an on-disk store of verified blobs (each prefixed with an **80-byte** `HeliosCacheBlobHeader { magic: [u8; 4] /* *b"HLPC" */, abi: u32, partition_hash: [u8; 32], payload_blake3: [u8; 32], payload_len: u64 }` — `4 + 4 + 32 + 32 + 8 = 80` bytes).
   - VM workers open/read the shared `VkPipelineCache` **read-only** when calling `vkCreateGraphicsPipelines` / `vkCreateComputePipelines` (with a per-VM private ephemeral `VkPipelineCache` capturing newly compiled misses).
   - When a VM compiles a new pipeline (`pipeline_key` not yet in `PipelineCas`), its private delta cache is handed to a single trusted host `CacheWriter` background actor, which:
     1. Calls `vkMergePipelineCaches` into the host staging cache (or persists individual `pipeline_key` blobs if below per-VM write rate limit, preventing cache-flood DoS).
     2. Extracts `vkGetPipelineCacheData`, computes `payload_blake3`, writes to `<file>.tmp`, calls `fsync()`, and atomically `rename()`s into place.
     3. Enforces a strict disk quota (default **2 GiB** per `DriverCachePartition`, LRU eviction by access timestamp).
3. **Configurable Tenant Isolation Mode (Timing Side-Channel Mitigation):**
   - `cache_isolation = Shared` *(default for VDI pools running shared golden images)*: All VMs on the same `DriverCachePartition` share `SpirvCas` and `PipelineCas`.
   - `cache_isolation = PerTenant`: Partition key includes `tenant_id` (`u128`), preventing cross-tenant shader-presence timing inference in multi-tenant clouds.
   - `cache_isolation = PerVm`: Partition key includes `vm_id`, persisting cache across reboots of the same VM only.

---

## 5. Host Vulkan 1.3 Replay Engine (`helios-host`)

### 5.1 Direct-Indexed Resource Tables & Strict 22-Stage Reverse-Order Teardown

Extending Infinibay v1's proven 19-stage cleanup (`vk_dispatcher.rs:1077–1199`), every `VmVkDevice` in `helios-host` owns direct-indexed `GenSlab<T>` tables and executes **deterministic, idempotent reverse-order teardown** on `vkDestroyDevice`, VM disconnect, or unrecoverable `VK_ERROR_DEVICE_LOST`:

| Stage | Action / Table Drained | Dependency Invariant |
| :--- | :--- | :--- |
| **0** | Cancel & join `PipelineCompilePool` futures; stop `DecoderWorker` & `SyncWaiter`; mark `destroyed = true` | No thread may mutate `GenSlab` tables or submit new work after Stage 0. |
| **1** | Drain all `QueueWorker` threads + bounded `device_wait_idle()` (**SKIPPED when `device_lost == true`**, matching Spec 05 §2.4, since calling `vkDeviceWaitIdle` on an already-lost device can hang indefinitely on some drivers; bounded by `5s` TDR watchdog when healthy, exiting sandbox worker cleanly if wedged) | Guarantees host GPU is no longer reading any command buffer, descriptor, image, buffer, or `COHERENT_SHM` slab! |
| **2** | Reset & free all recycled command buffers + destroy internal `queue_recycle_sem` timeline semaphores | Frees all per-queue submission tracking objects. |
| **3** | Drain `framebuffers` (`vkDestroyFramebuffer`) | References `render_passes` and `image_views`. |
| **4** | Drain `render_passes` (`vkDestroyRenderPass`) | Referenced by `framebuffers` and `pipelines`. |
| **5** | Drain `pipelines` (`vkDestroyPipeline`, including GPL libraries) | References `pipeline_layouts`, `render_passes`, `shader_modules`, and `pipeline_caches`. |
| **6** | Drain `pipeline_layouts` (`vkDestroyPipelineLayout`) | References `descriptor_set_layouts`. |
| **7** | Drain `pipeline_caches` (`vkDestroyPipelineCache`, VM-private caches only; never destroys shared read-only cache) | Must follow `pipelines`. |
| **8** | Clear `descriptor_sets` table; drain `descriptor_pools` (`vkDestroyDescriptorPool`) | Destroying pools implicitly frees all sets (even without `FREE_DESCRIPTOR_SET_BIT`). |
| **9** | Drain `descriptor_set_layouts` (`vkDestroyDescriptorSetLayout`) | Referenced by `pipeline_layouts` and `descriptor_sets`. |
| **10** | Drain `shader_modules` (`vkDestroyShaderModule`) | Referenced by `pipelines`. |
| **11** | Drain `samplers` (`vkDestroySampler`) | May reference `sampler_ycbcr_conversions`. |
| **12** | Drain `sampler_ycbcr_conversions` (`vkDestroySamplerYcbcrConversion`) | Must follow `samplers` and `image_views`. |
| **13** | Drain `image_views` (`vkDestroyImageView`) | Must precede `swapchains` and `images`. |
| **14** | Drain `buffer_views` (`vkDestroyBufferView`) | Must precede `buffers`. |
| **15** | Drain `swapchains` (signal encoder release via Spec 04 IPC, destroy exportable swapchain `VkImage`s + `VkDeviceMemory` + staging buffers + external FDs, credit `helios-vram-ledger`) | Must precede standalone `images` and `memories`. |
| **16** | Drain `images` (`vkDestroyImage`, skipping swapchain-owned images already freed in Stage 15) | Must precede `memories`. |
| **17** | Drain `buffers` (`vkDestroyBuffer` for materialized buffers; drop `Deferred` descriptors) | Must precede `memories`. |
| **18** | Drain `query_pools`, `events`, `semaphores` (closing any exported semaphore FDs), `fences` | Must precede `device_destroy`. |
| **19** | Drain `memories` (`vkFreeMemory` for `DEVICE_LOCAL` and fallback allocations, crediting `helios-vram-ledger`) **AND** call `vkFreeMemory` on all pre-imported `COHERENT_SHM` super-slab `VkDeviceMemory` handles! | **CRITICAL:** Pre-imported `COHERENT_SHM` `vkFreeMemory` MUST complete **BEFORE** unmapping the VM's `ivshmem` `mmap` (VUID-vkFreeMemory-memory-00677)! |
| **20** | Destroy per-queue `VkCommandPool`s (`vkDestroyCommandPool`) | Must precede `vkDestroyDevice`. |
| **21** | Destroy logical `ash::Device` (`vkDestroyDevice`) | Releases host GPU VM-isolated MMU/VA context cleanly. |
| **22** | Release `helios-vram-ledger` session reservation & drop `ivshmem` mapping handle | Zero leaked VRAM, zero leaked FDs, zero dangling host pointers. |

---

### 5.2 Thread-Safe Per-Queue Submission Workers & Async Pipeline Compilation

Vulkan forbids concurrent `vkQueueSubmit` / `vkQueueWaitIdle` / `vkQueuePresentKHR` calls on the same `VkQueue`, and forbids concurrent command recording on the same `VkCommandPool`. Helios eliminates both global locking and pipeline compilation stalls:

```text
  [Guest Striped CmdRings 0..N-1]
                │  (copy-out-before-validate into host-private Vec/Arena)
                ▼
     ┌─────────────────────┐
     │   DecoderWorker(s)  │──── Heavy Create*Pipelines ───► [PipelineCompilePool (M threads)]
     │  (per-VM session)   │                                    │ populates Arc<OnceLock<vk::Pipeline>>
     └──────────┬──────────┘                                    ▼ in GenSlab[handle]
                │
                ├─── Sync Fence/Timeline Waits ────────────► [SyncWaiter Thread]
                │                                               │ updates SHM atomic fence/timeline slots
                │                                               │ + writes CompRing + rings guest doorbell
                │
                ├─── QueueSubmit2 (family F, idx 0) ───────► [QueueWorker (F, 0)]
                │                                               • Owns dedicated VkCommandPool
                │                                               • 64-slot CommandBuffer ring recycled via
                │                                                 internal timeline semaphore (0 per-submit allocs!)
                │                                               • Reusable ReplayScratch (0 mallocs/frame!)
                │                                               • DRR timestamp brackets (Spec 05)
                │
                └─── QueueSubmit2 (family F', idx 0) ──────► [QueueWorker (F', 0)] (Async Compute / Transfer)
```

#### Key Engine Invariants

1. **Zero-Allocation Timeline-Semaphore Command Buffer Ring:**
   - Each `QueueWorker` pre-allocates a ring of `64` primary `vk::CommandBuffer`s from its private `VkCommandPool` (`RESET_COMMAND_BUFFER_BIT | TRANSIENT_BIT`) and creates **one** internal `vk::Semaphore` (`SEMAPHORE_TYPE_TIMELINE`, initial value `0`).
   - On every guest `QueueSubmit[2]`, the `QueueWorker`:
     1. Polls `completed = device.get_semaphore_counter_value(recycle_sem)` once.
     2. Reclaims the next ring slot whose `retire_value <= completed` and calls `vkResetCommandBuffer(cmd_buf, 0)` (if all 64 slots are busy, waits on `recycle_sem` for the oldest slot's `retire_value` — natural GPU backpressure!).
     3. Replays the guest's `HCMD` stream into `cmd_buf` using `ReplayScratch`.
     4. Appends an extra signal entry `(recycle_sem, next_retire_value)` to `vkQueueSubmit2` (plus optional `vkCmdWriteTimestamp2` start/end brackets for Spec 05's DRR GPU fair scheduler!).
     5. **Zero** `vkCreateFence` / `vkDestroyFence` / `vkAllocateCommandBuffers` / `vkFreeCommandBuffers` calls on the hot path!
2. **Wait-Free Dependency Handoff for Async Pipeline Compilation:**
   - When `DecoderWorker` decodes `CreateGraphicsPipelines` / `CreateComputePipelines`, it inserts `PipelineSlot::Pending(Arc<PendingPipeline>)` into `GenSlab<PipelineEntry>` immediately and dispatches compilation to `PipelineCompilePool` (bounded thread pool, e.g. `min(4, host_cpus / 2)` per host).
   - `DecoderWorker` continues decoding subsequent `CreateBuffer`, `UpdateDescriptorSets`, and `QueueSubmit` packets immediately!
   - Only when a `QueueWorker` actually encounters `CmdBindPipeline(h)` in a command stream does it check `GenSlab[h]`: if `Ready(vk_pipe)`, it calls `vkCmdBindPipeline` immediately (~2 ns); if `Pending(p)`, it waits on `p.condvar` until compilation finishes (typically <50 µs on cache hit, 1–15 ms on cold miss).
   - **Destruction safety:** If `vkDestroyPipeline(h)` arrives while `Pending(p)` is still compiling, `DecoderWorker` sets `p.cancelled = true` and removes `h` from `GenSlab`; when the compile thread finishes, it sees `cancelled == true` and immediately calls `vkDestroyPipeline` without leaking!
3. **Cross-Ring Ordering Consistency:**
   - When guest threads stripe commands across `N` SPSC command rings (Spec 02 §7), cross-queue causal dependencies (e.g., `CreateBuffer` emitted on Thread A / Queue `0` before `QueueSubmit` referencing that handle on Thread B / Queue `1`) are serialized using Spec 02's **`OP_CTRL_WAIT_QUEUE_SEQ`** barrier packet (`{ target_queue_id, required_seq_id }`) plus per-queue `QueuePairControl[target_q].consumed_cmd_seq`, guaranteeing strict happens-before without a global lock!

---

### 5.3 Exact Binary Command Stream Encoding (`HCMD`) & Zero-Copy Slice Parsing

Guest `vkCmd*` calls are recorded locally into a contiguous 8-byte-aligned byte buffer (`CmdStreamWriter`) using **fixed-size `#[repr(C)]` little-endian POD layouts** so `helios-host` replays them with **zero per-command heap allocations**.

#### 5.3.1 Stream & Record Binary Layout

```rust
// crates/helios-proto/src/cmd_stream.rs (#![forbid(unsafe_code)])

/// 16-byte header at offset 0 of every recorded VkCommandBuffer stream.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CmdStreamHeader {
    pub magic: [u8; 4],   // *b"HCMD" (0x44_4D_43_48 LE)
    pub version: u16,     // 1
    pub flags: u16,       // bit 0 = SECONDARY_CMD_BUF, bit 1 = CONTAINS_DYNAMIC_RENDERING
    pub cmd_count: u32,   // Number of CmdRecordHeader entries in stream
    pub total_bytes: u32, // Total byte length including this 16-byte header (8-byte aligned)
}

/// 8-byte header preceding every encoded vkCmd* record (always starts at an 8-byte boundary).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CmdRecordHeader {
    pub opcode: u16,      // CmdOpcode (0x0001..=0x006F)
    pub flags: u16,       // Opcode-specific inline flags (e.g. pipeline_bind_point, index_type, bools)
    pub payload_len: u32, // Exact byte length of payload immediately following this header
}
// Every record is padded with 0..7 zero bytes so `next_record_offset = align_up(offset + 8 + payload_len, 8)`.
```

#### 5.3.2 TOCTOU-Safe Zero-Copy Slice Parser (`CmdStreamReader<'a>`)

1. **Single Copy-Out Invariant (Spec 02 & Spec 05):** Before parsing ANY `HCMD` stream, `helios-host` copies the entire stream once from untrusted SHM / Bulk Data Arena into a reusable host-private `AlignedBuf` (`Vec<u64>` backing, guaranteeing 8-byte alignment for `bytemuck::try_cast_slice`!). This eliminates all TOCTOU / double-fetch attacks in one contiguous `memcpy` (~1 µs for a 64 KiB frame command buffer!).
2. **Zero-Allocation Slice Decoding:**
   ```rust
   pub struct CmdStreamReader<'a> {
       buf: &'a [u8], // Host-private, 8-byte aligned copy!
       pos: usize,
   }

   impl<'a> CmdStreamReader<'a> {
       /// Borrows a fixed-size POD struct directly from the aligned host-private buffer (0 copies, 0 allocs).
       #[inline]
       pub fn read_pod<T: bytemuck::Pod>(&mut self) -> Result<&'a T, CmdDecodeError> {
           let size = core::mem::size_of::<T>();
           let end = self.pos.checked_add(size).ok_or(CmdDecodeError::UnexpectedEof)?;
           let slice = self.buf.get(self.pos..end).ok_or(CmdDecodeError::UnexpectedEof)?;
           let val = bytemuck::try_from_bytes::<T>(slice).map_err(|_| CmdDecodeError::Unaligned)?;
           self.pos = end;
           Ok(val)
       }

       /// Borrows a length-prefixed POD slice (`u32 count` + `u32 pad` + `T[count]`) with 0 heap allocations!
       #[inline]
       pub fn read_pod_slice<T: bytemuck::Pod>(&mut self, max_count: usize) -> Result<&'a [T], CmdDecodeError> {
           let count = self.read_u32()? as usize;
           let _pad = self.read_u32()?; // Keeps T[0] 8-byte aligned!
           if count > max_count { return Err(CmdDecodeError::CountExceeded(count)); }
           let byte_len = count.checked_mul(core::mem::size_of::<T>()).ok_or(CmdDecodeError::UnexpectedEof)?;
           let end = self.pos.checked_add(byte_len).ok_or(CmdDecodeError::UnexpectedEof)?;
           let slice = self.buf.get(self.pos..end).ok_or(CmdDecodeError::UnexpectedEof)?;
           let typed = bytemuck::try_cast_slice::<u8, T>(slice).map_err(|_| CmdDecodeError::Unaligned)?;
           self.pos = align_up_8(end);
           Ok(typed)
       }
   }
   ```
3. **Reusable `ReplayScratch` per `QueueWorker`:**
   - When translating guest `HeliosHandle` arrays into host `ash::vk` handle arrays (e.g. `vkCmdBindVertexBuffers` needs `&[vk::Buffer]`, `vkCmdBindDescriptorSets` needs `&[vk::DescriptorSet]`, `vkCmdPipelineBarrier2` needs `&[vk::ImageMemoryBarrier2]`), the `QueueWorker` clears and refills pre-allocated `Vec`s inside its owned `ReplayScratch` struct:
     ```rust
     struct ReplayScratch {
         vk_buffers: Vec<vk::Buffer>,
         vk_desc_sets: Vec<vk::DescriptorSet>,
         mem_barriers: Vec<vk::MemoryBarrier2<'static>>,
         buf_barriers: Vec<vk::BufferMemoryBarrier2<'static>>,
         img_barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
         color_atts: Vec<vk::RenderingAttachmentInfo<'static>>,
         viewports: Vec<vk::Viewport>,
         scissors: Vec<vk::Rect2D>,
         clear_vals: Vec<vk::ClearValue>,
     }
     ```
   - Result: **0 heap allocations per `vkCmd*`**, **0 `HashMap` lookups per `vkCmd*`**, and **>20 million commands/sec** single-core host replay throughput!

#### 5.3.3 Complete `HCMD` Opcode Table (`0x0001..=0x006F`)

| Opcode Range | Opcodes | Vulkan 1.3 + EXT Commands Covered |
| :--- | :--- | :--- |
| **`0x0001..=0x000F`** | Draw & Dispatch | `Draw` (`0x01`), `DrawIndexed` (`0x02`), `DrawIndirect` (`0x03`), `DrawIndexedIndirect` (`0x04`), `DrawIndirectCount` (`0x05`), `DrawIndexedIndirectCount` (`0x06`), `Dispatch` (`0x07`), `DispatchIndirect` (`0x08`), `DispatchBase` (`0x09`) |
| **`0x0010..=0x001F`** | Pipeline, Bindings & Descriptors | `BindPipeline` (`0x10`), `BindDescriptorSets` (`0x11`), `PushConstants` (`0x12`), `PushDescriptorSet` (`0x13`), `BindVertexBuffers` (`0x14`), `BindVertexBuffers2` (`0x15`), `BindIndexBuffer` (`0x16`), `BindIndexBuffer2` (`0x17`) |
| **`0x0020..=0x002F`** | Synchronization & Render Passes | `PipelineBarrier2` (`0x20`, unified for both 1.0 `PipelineBarrier` and 1.3 `PipelineBarrier2`!), `SetEvent2` (`0x21`), `ResetEvent2` (`0x22`), `WaitEvents2` (`0x23`), `BeginRendering` (`0x24`), `EndRendering` (`0x25`), `BeginRenderPass2` (`0x26`), `NextSubpass2` (`0x27`), `EndRenderPass2` (`0x28`), `ClearAttachments` (`0x29`) |
| **`0x0030..=0x003F`** | Transfer, Clears & Core Dynamic State + EDS1 | `CopyBuffer2` (`0x30`), `CopyImage2` (`0x31`), `CopyBufferToImage2` (`0x32`), `CopyImageToBuffer2` (`0x33`), `BlitImage2` (`0x34`), `ResolveImage2` (`0x35`), `FillBuffer` (`0x36`), `UpdateBuffer` (`0x37`), `ClearColorImage` (`0x38`), `ClearDepthStencilImage` (`0x39`), `SetViewportWithCount` (`0x3A`), `SetScissorWithCount` (`0x3B`), `SetBlendConstants` (`0x3C`), `SetLineWidth` (`0x3D`), `SetDepthBias` (`0x3E`), `SetDepthBounds` (`0x3F`) |
| **`0x0040..=0x004F`** | EDS1/2, Stencil, Queries & Transform Feedback | `SetStencilMaskRef` (`0x40`, compare/write/ref packed), `SetCullFrontTopology` (`0x41`, EDS1 packed state), `SetDepthStencilEnableOps` (`0x42`, EDS1 depth/stencil test/write/compare/bounds/op), `SetEds2State` (`0x43`, rasterDiscard/depthBiasEnable/primRestart/patchControlPoints/logicOp), `ResetQueryPool` (`0x44`), `BeginEndQuery` (`0x45`), `WriteTimestamp2` (`0x46`), `CopyQueryPoolResults` (`0x47`), `BindTransformFeedbackBuffers` (`0x4A`), `BeginTransformFeedback` (`0x4B`), `EndTransformFeedback` (`0x4C`), `BeginQueryIndexed` (`0x4D`), `EndQueryIndexed` (`0x4E`), `DrawIndirectByteCount` (`0x4F`) |
| **`0x0050..=0x005F`** | Extended Dynamic State 3 (EDS3) & Conditional | `SetPolygonMode` (`0x50`), `SetRasterizationSamples` (`0x51`), `SetSampleMask` (`0x52`), `SetAlphaToCoverageEnable` (`0x53`), `SetAlphaToOneEnable` (`0x54`), `SetLogicOpEnable` (`0x55`), `SetColorBlendEnable` (`0x56`), `SetColorBlendEquation` (`0x57`), `SetColorWriteMask` (`0x58`), `SetColorWriteEnable` (`0x59`), `SetDepthClampEnable` (`0x5A`), `SetDepthClipEnable` (`0x5B`), `SetProvokingVertexMode` (`0x5C`), `SetLineRasterizationMode` (`0x5D`), `BeginConditionalRendering` (`0x5E`), `EndConditionalRendering` (`0x5F`) |
| **`0x0060..=0x006F`** | Debug & Diagnostics | `BeginDebugUtilsLabel` (`0x60`), `EndDebugUtilsLabel` (`0x61`), `InsertDebugUtilsLabel` (`0x62`) — no-op on host when validation/debug disabled |

> **Hot-Path Micro-Optimization:** Note how `CmdPipelineBarrier`, `CmdCopyBuffer`, `CmdBeginRenderPass`, and `CmdWriteTimestamp` (Vulkan 1.0/1.1 variants) are normalized on the guest directly into their Vulkan 1.3 `*2` binary opcodes (`0x20`, `0x26`, `0x30`, `0x46`) — halving host decoder branches while preserving 100% fidelity! And `vkCmdExecuteCommands` splices secondary command buffer streams inline at guest record time, eliminating cross-command-buffer host state tracking completely.

---

### 5.4 Canonical Top-Level Vulkan Packet Opcode Table (`0x0100..=0x07FF`)

All `HeliosPacketHeader.opcode` values for Vulkan 1.3+ Core & Extensions live in the canonical Spec 02 range `0x0100..=0x07FF` (distinct from inner `HCMD` record opcodes `0x0001..=0x006F` in §5.3.3):

| Sub-Range | Domain | Exact Packet Opcodes (`HeliosPacketHeader.opcode`) |
| :--- | :--- | :--- |
| **`0x0100..=0x011F`** | Instance, Physical Device & Logical Device | `0x0100` `OP_VK_CREATE_INSTANCE` (Sync), `0x0101` `OP_VK_DESTROY_INSTANCE`, `0x0102` `OP_VK_GET_FORMAT_PROPS` (Sync miss), `0x0103` `OP_VK_GET_IMAGE_FORMAT_PROPS` (Sync miss), `0x0104` `OP_VK_GET_DESC_SET_LAYOUT_SUPPORT` (Sync miss), `0x0105` `OP_VK_CREATE_DEVICE` (Sync), `0x0106` `OP_VK_DESTROY_DEVICE` (Sync) |
| **`0x0120..=0x014F`** | Memory, `COHERENT_SHM` & Buffers | `0x0120` `OP_VK_ALLOCATE_MEMORY` (Async fast / Sync guard), `0x0121` `OP_VK_REGISTER_SHM_MEMORY` (Async), `0x0122` `OP_VK_FREE_MEMORY` (Async), `0x0123` `OP_VK_WRITE_MEMORY_RANGE` (Async fallback flush), `0x0124` `OP_VK_READ_MEMORY_RANGE` (Sync fallback invalidate), `0x0128` `OP_VK_CREATE_BUFFER` (Async), `0x0129` `OP_VK_DESTROY_BUFFER` (Async), `0x012A` `OP_VK_GET_BUFFER_MEM_REQS` (Sync fallback), `0x012B` `OP_VK_BIND_BUFFER_MEMORY2` (Async), `0x012C` `OP_VK_GET_BUFFER_DEVICE_ADDRESS` (Sync, cached), `0x012D` `OP_VK_CREATE_BUFFER_VIEW` (Async), `0x012E` `OP_VK_DESTROY_BUFFER_VIEW` (Async) |
| **`0x0150..=0x017F`** | Images, Views & Samplers | `0x0150` `OP_VK_CREATE_IMAGE` (Async), `0x0151` `OP_VK_DESTROY_IMAGE` (Async), `0x0152` `OP_VK_GET_IMAGE_MEM_REQS` (Sync, LRU cached), `0x0153` `OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT` (Sync, cached), `0x0154` `OP_VK_BIND_IMAGE_MEMORY2` (Async), `0x0155` `OP_VK_CREATE_IMAGE_VIEW` (Async), `0x0156` `OP_VK_DESTROY_IMAGE_VIEW` (Async), `0x0157` `OP_VK_CREATE_SAMPLER` (Async), `0x0158` `OP_VK_DESTROY_SAMPLER` (Async), `0x0159` `OP_VK_CREATE_SAMPLER_YCBCR` (Async), `0x015A` `OP_VK_DESTROY_SAMPLER_YCBCR` (Async) |
| **`0x0180..=0x01BF`** | Shaders, Descriptors & Pipelines | `0x0180` `OP_VK_CREATE_SHADER_MODULE` (Async), `0x0181` `OP_VK_CREATE_SHADER_MODULE_BY_HASH` (Async), `0x0182` `OP_VK_DESTROY_SHADER_MODULE` (Async), `0x0184` `OP_VK_CREATE_DESC_SET_LAYOUT` (Async), `0x0185` `OP_VK_DESTROY_DESC_SET_LAYOUT` (Async), `0x0186` `OP_VK_CREATE_DESC_POOL` (Async), `0x0187` `OP_VK_DESTROY_DESC_POOL` (Async), `0x0188` `OP_VK_RESET_DESC_POOL` (Async), `0x0189` `OP_VK_ALLOCATE_DESC_SETS` (Async), `0x018A` `OP_VK_FREE_DESC_SETS` (Async), `0x018B` `OP_VK_UPDATE_DESC_SETS` (Async), `0x0190` `OP_VK_CREATE_PIPELINE_LAYOUT` (Async), `0x0191` `OP_VK_DESTROY_PIPELINE_LAYOUT` (Async), `0x0192` `OP_VK_CREATE_PIPELINE_CACHE` (Async), `0x0193` `OP_VK_DESTROY_PIPELINE_CACHE` (Async), `0x0194` `OP_VK_MERGE_PIPELINE_CACHES` (Async), `0x0195` `OP_VK_GET_PIPELINE_CACHE_DATA` (Sync), `0x0196` `OP_VK_CREATE_GRAPHICS_PIPELINES` (Async / Sync if `FAIL_ON_COMPILE`), `0x0197` `OP_VK_CREATE_COMPUTE_PIPELINES` (Async / Sync if `FAIL_ON_COMPILE`), `0x0198` `OP_VK_DESTROY_PIPELINE` (Async) |
| **`0x01C0..=0x01DF`** | Render Passes & Framebuffers | `0x01C0` `OP_VK_CREATE_RENDER_PASS2` (Async), `0x01C1` `OP_VK_DESTROY_RENDER_PASS` (Async), `0x01C2` `OP_VK_CREATE_FRAMEBUFFER` (Async), `0x01C3` `OP_VK_DESTROY_FRAMEBUFFER` (Async) |
| **`0x01E0..=0x021F`** | Sync, Queries & Queue Execution | `0x01E0` `OP_VK_CREATE_FENCE` (Async), `0x01E1` `OP_VK_DESTROY_FENCE` (Async), `0x01E2` `OP_VK_RESET_FENCES` (Async), `0x01E3` `OP_VK_WAIT_FOR_FENCES` (Sync miss), `0x01E4` `OP_VK_GET_FENCE_STATUS` (Sync miss), `0x01E8` `OP_VK_CREATE_SEMAPHORE` (Async), `0x01E9` `OP_VK_DESTROY_SEMAPHORE` (Async), `0x01EA` `OP_VK_SIGNAL_SEMAPHORE` (Async), `0x01EB` `OP_VK_WAIT_SEMAPHORES` (Sync miss), `0x01EC` `OP_VK_GET_SEMAPHORE_COUNTER` (Sync miss), `0x01F0` `OP_VK_CREATE_EVENT` (Async), `0x01F1` `OP_VK_DESTROY_EVENT` (Async), `0x01F2` `OP_VK_SET_EVENT` (Async), `0x01F3` `OP_VK_RESET_EVENT` (Async), `0x01F4` `OP_VK_GET_EVENT_STATUS` (Sync), `0x01F8` `OP_VK_CREATE_QUERY_POOL` (Async), `0x01F9` `OP_VK_DESTROY_QUERY_POOL` (Async), `0x01FA` `OP_VK_RESET_QUERY_POOL` (Async), `0x01FB` `OP_VK_GET_QUERY_POOL_RESULTS` (Sync), `0x0200` `OP_VK_QUEUE_SUBMIT2` (Async), `0x0201` `OP_VK_QUEUE_WAIT_IDLE` (Sync), `0x0202` `OP_VK_DEVICE_WAIT_IDLE` (Sync) |
| **`0x0220..=0x07FF`** | Reserved Future Vulkan 1.4 / EXT | Reserved for future Vulkan extensions (ray tracing, mesh shaders, descriptor buffers, etc.) without breaking ABI. |

---

## 6. Cross-Spec Contracts & Verification Criteria

### 6.1 Interfaces Shared with Other Helios Specifications

- **With Spec 02 (`helios-shm` / `helios-proto`):**
  - Uses `ShmSuperblock` (`0x0000..0x1000`, `b"HLOS"`), `HostStatusBlock` (`0x1000..0x2000`: `sticky_device_lost`, `first_async_error_*`, VRAM CL1 `vram_used_bytes`/`vram_soft_limit_bytes`/`vram_hard_limit_bytes`/`vram_pressure_level` (`0=Normal, 1=Elevated, 2=Critical`), present pacing CL2, and `sync_slots: [AtomicU64; 480]` storing monotonic `fence_epoch` / timeline counter values), `QueuePairControl[N]` (`0x2000..`: `consumed_cmd_seq`), `HeliosPacketHeader` (32-byte LE framing), `BulkArenaRef` (16-byte prefix when `FLAG_BULK_REF` is set), `COHERENT_SHM` region alignment (`max(2 MiB, minImportedHostPointerAlignment)`), and `OP_CTRL_WAIT_QUEUE_SEQ` (`0x0006`, 16-byte payload).
  - Canonical packet & SHM sizing contracts: SHM default `256 MiB` (min `64 MiB`, max `4 GiB`; Infinibay `64..=1024 MiB` power-of-two); SHM `MAX_INLINE_PACKET_CAP = 256 KiB`; Bulk Arena slice `<= sub_arena_cap / 2`; stream (`AF_VSOCK`/TCP+TLS) `MAX_STREAM_PACKET_LEN = 16 MiB`.
  - Canonical opcode namespaces in `helios-proto` (matching Spec 02 §3.4):
    - `0x0000`: `OP_NOP_PAD`
    - `0x0001..=0x0007` (within `0x0001..=0x00FF`): `OP_CTRL_AUTH_HELLO` (`0x0001`), `AUTH_ACK` (`0x0002`), `PING` (`0x0003`), `CREATE_CONTEXT` (`0x0004`), `DESTROY_CONTEXT` (`0x0005`), `WAIT_QUEUE_SEQ` (`0x0006`), `SHUTDOWN` (`0x0007`)
    - **`0x0100..=0x07FF`**: Vulkan 1.3+ Core & Extensions (**Spec 03 §5.4**)
    - **`0x0801..=0x0805`** (within `0x0800..=0x08FF`): `OP_WSI_CREATE_SWAPCHAIN` (`0x0801`), `DESTROY_SWAPCHAIN` (`0x0802`), `ACQUIRE_SYNC` (`0x0803`), `PRESENT` (`0x0804`), `WAIT_FOR_PRESENT` (`0x0805`) (**Spec 04**)
    - **`0x0901..=0x0905`** (within `0x0900..=0x09FF`): `OP_EVT_VRAM_PRESSURE` (`0x0901`), `VRAM_PRESSURE_ACK` (`0x0902`), `PRESENT_COMPLETE` (`0x0903`), `ASYNC_ERROR` (`0x0904`), `DEVICE_LOST` (`0x0905`)
    - `0x0A00..=0x0AFF`: CUDA Proxy (Phase 5+ roadmap)
- **With Spec 04 (WSI, Windows DirectX & Zero-Copy Present):**
  - `vkCreateSwapchainKHR` (`0x0800..=0x08FF`) creates host exportable `VkImage`s + timeline semaphore and returns `HeliosHandle` image IDs (`HandleType::Image`) to the guest; `vkQueuePresentKHR` (`FLAG_END_OF_FRAME`) hands `(image_handle, timeline_sem_handle, signal_value)` to Spec 04's `/run/helios/present.sock` (`HPRS`) IPC with zero CPU pixel copies.
  - All 14 DXVK / VKD3D-Proton / Zink extensions in §3.1 directly power Spec 04's Windows DirectX 9/10/11/12 & Linux/Windows OpenGL 4.6 stacks.
- **With Spec 05 (Host Scheduler, Security & Roadmap):**
  - Every `DEVICE_LOCAL` allocation and swapchain image charges/credits `helios-vram-ledger` and mirrors totals into `HostStatusBlock` CL1 for the guest's 90%-budget sync upgrade guard.
  - Every `QueueWorker` wraps guest submissions with `vkCmdWriteTimestamp2` start/end brackets for Spec 05's DRR GPU fair scheduler.
  - Every host `VkDevice` unconditionally enforces `VK_EXT_robustness2` (`robustBufferAccess2` / `robustImageAccess2`) and validates SPIR-V via `SpirvCas` + `spirv-val`/Naga before `vkCreateShaderModule`.

### 6.2 Phase 2–3 Acceptance & Verification Tests (`helios-bench` + Live RTX A5000)

1. **`GenSlab` & `HeliosHandle` Property/Fuzz Tests:** Verify `0` panics on arbitrary random `u64` handles (`slot_index = u32::MAX`, wrong `HandleType`, wrong `device_slot`, stale `generation`, double-destroy, post-poisoned use).
2. **`COHERENT_SHM` Buddy/Slab Stress & Quarantine Tests:** 100k randomized alloc/free cycles (`256 B` .. `16 MiB`), verifying 0 overlapping intervals, 100% coalescing back to full 64 MiB super-slab after drain, and strict quarantine enforcement (`free_cmd_seq > consumed_cmd_seq` never reused).
3. **Live Host GPU `VK_EXT_external_memory_host` Integration Test (RTX A5000 + `llvmpipe`):**
   - Pre-import `64 MiB` `/dev/shm` super-slab, bind `VkBuffer` via lazy materialization, write pattern from guest view, run host compute shader reading & modifying buffer, read back from guest view with **0 `FlushMemory`/`InvalidateMemory` calls** and verify bit-exact result + **>15 GB/s** upload bandwidth.
   - Verify automatic transparent fallback when `COHERENT_SHM` is forced disabled (`userfaultfd` WP / SIMD delta).
4. **Zero-Allocation `HCMD` Replay Benchmark:** Replay 100,000 `DrawIndexed` + `BindDescriptorSets` + `PushConstants` commands with a custom global allocator counter verifying **0 heap allocations** inside `CmdStreamReader` / `QueueWorker` replay loop.
5. **Cross-VM BLAKE3 Cache Test:** Spin up two isolated `VmVkDevice` sessions; compile a graphics pipeline in Session A, verify Session B hits `SpirvCas` + `PipelineCas` with >5x faster `vkCreateGraphicsPipelines` and refuses forged guest `pInitialData`.
6. **End-to-End API Conformance:** `vulkaninfo`, `vkcube` (live rendered pixel verification), Vulkan compute matrix-multiply, and DXVK / VKD3D-Proton / Zink smoke suites on both Linux and Windows guests.
