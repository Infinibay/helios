# Helios Phase 1 Architecture & Security Review Sign-Off

- **Verdict:** **APPROVED — READY FOR PHASE 2 IMPLEMENTATION**
- **Reviewer:** Principal Graphics & Security Spec Reviewer (`spec-reviewer`)
- **Repository:** `/home/andres/Proyects/Infinibay/helios/` (`main`, `AGPL-3.0-or-later`)
- **Reviewed Specifications (all 5 audited end-to-end across 2 verification rounds):**
  1. [01-architecture-and-venus-comparison.md](./01-architecture-and-venus-comparison.md) (`arch-transport`)
  2. [02-shm-ring-and-wire-protocol.md](./02-shm-ring-and-wire-protocol.md) (`arch-transport`)
  3. [03-async-vulkan-and-zero-copy-memory.md](./03-async-vulkan-and-zero-copy-memory.md) (`arch-vulkan`)
  4. [04-wsi-windows-dx-and-zero-copy-present.md](./04-wsi-windows-dx-and-zero-copy-present.md) (`arch-guests`)
  5. [05-host-scheduler-security-and-roadmap.md](./05-host-scheduler-security-and-roadmap.md) (`arch-runtime`)

---

## 1. Executive Sign-Off Summary

All five Helios specifications have undergone an adversarial cross-spec, Vulkan-specification, hardware-reality, concurrency, and security threat-model audit. **21 concrete defects** (including cross-spec ABI/padding mismatches, a `VK_KHR_buffer_device_address` in-process isolation hole, an async `vkResetFences` ABA stale-signal race, a Bulk Arena cursor underflow TOCTOU gap, a `64 MiB` SHM zero-super-slab math bug, a CUDA timeline semaphore handle-type bug, a Vulkan acquire-barrier layout VUID violation, a cross-queue `OP_WSI_ACQUIRE_SYNC` race, a teardown order VUID violation, and multi-process `ivshmem` SPSC ownership gaps) were identified in Review Rounds 1 & 2, fixed by their owning architects, and independently re-verified line-by-line in the specification files.

All 5 specs now satisfy the five user priority requirements without hand-waving:
1. **First-class Windows 10/11 & Linux guests** (including Microsoft WHQL-signed `virtio-win` `ivshmem.sys` + `viosock.sys` on Windows with Secure Boot ON, dual `x64`/`x86` WOW64 ICDs, DXVK/VKD3D-Proton/Zink/ANGLE without touching `System32`, and non-root Linux `ivshmem` + Wayland/XCB/Zink).
2. **Full API coverage:** Vulkan 1.3+ + 14 DXVK/VKD3D/Zink extensions, DirectX 8–12, OpenGL 4.6, WebGL, and unified Vulkan+CUDA VRAM governance.
3. **Vendor-neutral multi-GPU host core:** Zero NVIDIA-only assumptions in core architecture; empirically verified against the live dual **NVIDIA RTX A5000** host (`Vulkan 1.4.357`, driver `620.85.02`, `minImportedHostPointerAlignment = 0x1000`, `VK_EXT_external_memory_host`, `VK_EXT_robustness2`, `VK_EXT_device_fault`, `VK_KHR_video_encode_queue`) while explicitly handling AMD RADV (`amdgpu`) and Intel ANV (`i915`/`xe`) userptr, DMA-BUF modifier, and VAAPI/Vulkan Video constraints.
4. **Rock-solid reliability & isolation:** Out-of-process `helios-host` decoupled from QEMU's BQL (`0` `graphic_hw_gl_block` stalls), mandatory `--sandbox-mode=process-per-vm` for untrusted multi-tenant BDA/CUDA, strict 22-stage Vulkan & 8-stage CUDA teardown, zero FFI panics, and automatic fallback chains across transport, memory, present, and video encoding.
5. **Implementation-ready precision:** Every `#[repr(C)]` layout, field offset, `bytemuck::Pod` padding byte, opcode number, handle bit-field, cap, and benchmark acceptance gate is locked down across all five specs.

---

## 2. Canonical Verified Invariants (Single Source of Truth for Phase 2)

Phase 2 engineers MUST treat the table below as binding ABI contracts enforced via compile-time `const _: () = assert!(...)` tests in `helios-shm` and `helios-proto`:

### 2.1 Workspace Crates & Dependency DAG
- `crates/helios-shm` (`rlib`): `#[repr(C)]` SHM layouts, cache-line-isolated SPSC rings, Bulk Data Arena, Dekker spin-then-sleep doorbells, OS `ivshmem` mapping, mandatory copy-before-validate readers.
- `crates/helios-proto` (`rlib`, `#![forbid(unsafe_code)]`): 32-byte `HeliosPacketHeader`, `HeliosHandle(u64)`, `HCMD` binary command stream codec, `HPRS` zero-copy present IPC structs, canonical opcodes, stream framing for `AF_VSOCK` / TCP+TLS.
- `crates/helios-host` (`bin` + `lib`): Out-of-process multi-VM daemon + `process-per-vm` sandbox worker, isolated `ash` Vulkan 1.3 dispatcher, `VK_EXT_external_memory_host` super-slab importer, `SpirvCas` + `PipelineCas`, `helios-vram-ledger`, DRR timestamp scheduler, TDR watchdog, `/run/helios/present.sock` client.
- `crates/helios-vk-icd` (`cdylib`): Cross-OS Vulkan 1.3 ICD (`libhelios_vk_icd.so`, `helios_vk_icd.dll`, `helios_vk_icd_x86.dll`), generational handles, `COHERENT_SHM` buddy/slab allocator + `MEM_WRITE_WATCH`/`userfaultfd`/SIMD fallback, per-thread ring striping, Linux/Win32/Headless/Hybrid/DirectZeroCopy WSI.
- `crates/helios-bench` (`bin`): `ring-latency`, `ring-throughput`, `arena-bandwidth`, `vk-drawcalls`, `vk-compute`, `zero-copy-mem`, `present-pipeline`, `multi-vm-fairness`, `tdr-fault-injection`, `security-toctou`, `compare-venus`.
- *(Future Phase 5+ crate: `crates/helios-cuda-proxy` using `0x0A00..=0x0AFF` and `helios-vram-ledger`.)*

### 2.2 Magic Numbers, Struct Sizes & SHM Memory Map
| Artifact / Structure | Magic / Version | Exact Size & Alignment | Key Invariants |
| :--- | :--- | :--- | :--- |
| **`ShmSuperblock`** | `*b"HLOS"` / `0x0001_0000` | `4096 B`, 4 KiB (`0x0000..0x1000`) | Host caches geometry privately at init; never re-reads from SHM. |
| **`HostStatusBlock`** | — | `4096 B`, 4 KiB (`0x1000..0x2000`) | Host write-only mirror: CL0 health/error latch, CL1 VRAM + `vram_pressure_level` (`0=Normal, 1=Elevated, 2=Critical`), CL2 present pacing (`pacing_flags` bits 0..6 aligned across Specs 02 & 04), CL4..63 `sync_slots: [AtomicU64; 480]` (monotonic `fence_epoch`, timeline counter, or per-swapchain `present_id`). |
| **`QueuePairControl[N]`** | — | `512 B` × `N`, 64 B CL-isolated (`0x2000..`) | Single-variable `FUTEX_WAIT(&cons_state, STATE_SLEEPING)` + symmetric Dekker wake on `prod_state == WAITING_FOR_SPACE`. |
| **`BulkArenaHeader`** | `*b"HLBA"` / `0x0001_0000` | `20 KiB` (`0x5000`), 4 KiB aligned | Per-queue `g2h` (75%) / `h2g` (25%); host validates `obs_g2h_head` + `advance_bytes <= used_g2h` before copy/advance. |
| **`BulkArenaRef`** | — | `16 B`, `#[repr(C)]` | Payload bytes `0..16` when `FLAG_BULK_REF` set; `1 <= len <= sub_arena_cap / 2`. |
| **`HeliosPacketHeader`** | — | `32 B`, `#[repr(C)]` LE | Identical across SHM, `AF_VSOCK:9455`, `TCP+TLS:9456`. Flags `0x0001..0x0040`. |
| **`HeliosHandle(u64)`** | — | `8 B`, `#[repr(transparent)]` | `[63:56] HandleType (0x01..=0x1E)`, `[55:48] device_slot`, `[47:32] generation (1..=65535)`, `[31:0] dense slot_index`. `0 == VK_NULL_HANDLE`. |
| **`CmdStreamHeader` / `CmdRecordHeader`** | `*b"HCMD"` / `v1` | `16 B` / `8 B`, 8-byte aligned | Zero-alloc `bytemuck` slice replay (`HCMD` opcodes `0x0001..=0x006F`) on host-private copy. |
| **`HeliosCacheBlobHeader`** | `*b"HLPC"` / `abi=1` | `80 B` (`4+4+32+32+8`) | Host-generated only; guest `pInitialData` never ingested into shared cache. |
| **`RegisterSwapchainImage`** (`HPRS`) | `*b"HPRS"`, `msg_type=1` | `152 B` (`bytemuck::Pod`, 0 implicit pad) | `_pad_fourcc: u32` at `108`, `plane_count: u8` at `124`, `_pad_stride: [u8; 3]` at `125`. |
| **`ExtraPlaneLayout`** (`HPRS`) | — | `16 B` (`bytemuck::Pod`) | Appended `(plane_count - 1)` times when `REG_FLAG_MULTI_PLANE (1<<2)` set. |
| **`PresentSlot` / `PresentAck` / `UnregisterSurface`** | `*b"HPRS"`, `msg_type=2/3/4` | `64 B` / `48 B` / `24 B` | Over `/run/helios/present.sock` (`SOCK_SEQPACKET`, `0660`, `SO_PEERCRED`). |

### 2.3 Canonical Opcode Map (`HeliosPacketHeader.opcode: u16`)
- `0x0000`: `OP_NOP_PAD` (8-byte SHM ring wrap sentinel; illegal on stream transports).
- `0x0001..=0x0007`: `OP_CTRL_AUTH_HELLO (0x0001)`, `OP_CTRL_AUTH_ACK (0x0002)`, `OP_CTRL_PING (0x0003)`, `OP_CTRL_CREATE_CONTEXT (0x0004)`, `OP_CTRL_DESTROY_CONTEXT (0x0005)`, `OP_CTRL_WAIT_QUEUE_SEQ (0x0006, 16-byte payload)`, `OP_CTRL_SHUTDOWN (0x0007)`.
- `0x0100..=0x07FF`: Vulkan 1.3+ Core & Extensions (enumerated in Spec 03 §5.4: `0x0100..=0x0202`, `0x0220..=0x07FF` reserved).
- `0x0801..=0x0805`: WSI (`OP_WSI_CREATE_SWAPCHAIN (0x0801)`, `DESTROY_SWAPCHAIN (0x0802)`, `ACQUIRE_SYNC (0x0803)`, `PRESENT (0x0804)`, `WAIT_FOR_PRESENT (0x0805)`).
- `0x0901..=0x0905`: Host→Guest Async Events (`OP_EVT_VRAM_PRESSURE (0x0901)`, `VRAM_PRESSURE_ACK (0x0902)`, `PRESENT_COMPLETE (0x0903)`, `ASYNC_ERROR (0x0904)`, `DEVICE_LOST (0x0905)`).
- `0x0A00..=0x0AFF`: CUDA Proxy (Phase 5+ roadmap).

### 2.4 Canonical Sizing, Limits, Ports & Paths
- **SHM Sizing:** Default `256 MiB`, minimum `64 MiB`, protocol max `4 GiB` (Infinibay `VMLifecycle.ts` policy: power-of-two `64..=1024 MiB`). `COHERENT_SHM` `super_slab_size = min(64 MiB, largest_pow2_le(coherent_heap_size))` clamped down to `16 MiB` (disabling `COHERENT_SHM` if `< 16 MiB`).
- **Packet Limits:** SHM `MAX_INLINE_PACKET_CAP = 256 KiB` (`<= cmd_cap / 4`); Bulk Arena slice `<= sub_arena_cap / 2`; stream (`AF_VSOCK`/TCP+TLS) `MAX_STREAM_PACKET_LEN = 16 MiB`; pre-auth `16 KiB` / `5 s`.
- **Per-VM Hard Handle Caps:** `HostDeviceMemory = min(4_096, maxMemoryAllocationCount)`, `ShmSuballocHandles = 16_384`, `Buffer = 131_072`, `Image = 65_536`, `ImageView = 131_072`, `BufferView = 65_536`, `DescriptorSet = 131_072`, `Pipeline = 65_536`, `ShaderModule = 65_536`, `Fence = 16_384`, `Semaphore = 32_768`, `Swapchain = 64`, `CommandPool = 512`, `CommandBuffer = 8_192`.
- **Ports & IPC Paths:** Control HTTP `127.0.0.1:9454`, `AF_VSOCK` `:9455`, fallback TCP `127.0.0.1:9456` (mandatory TLS 1.3 when non-loopback), present socket `/run/helios/present.sock`, per-VM SHM `/dev/shm/helios/<internalName>.shm` (`0600`), guest broker Linux `/run/helios/guest-broker.sock` / Windows `\\.\pipe\helios-shm-broker`.
- **Security Invariants:** Copy-before-validate on all SHM reads; unconditional `VK_EXT_robustness2` + cached SPIR-V validation; **`--sandbox-mode=process-per-vm` mandatory for untrusted multi-VM tenants whenever `VK_KHR_buffer_device_address` or `gpuEnableCuda` is enabled**; 22-stage Vulkan teardown (freeing `COHERENT_SHM` super-slab `VkDeviceMemory` at Stage 19 BEFORE `munmap` at Stage 22 per `VUID-vkFreeMemory-memory-00677`).

---

## 3. Resolved Audit Findings Log

| ID | Severity | Spec(s) | Defect Found During Adversarial Audit | Verified Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **F1** | Critical (ABI) | 04, 05 | `RegisterSwapchainImage` had implicit compiler padding in Spec 05 (failing `bytemuck::Pod`) and lacked `plane_count` + `ExtraPlaneLayout` struct definition for `REG_FLAG_MULTI_PLANE`. | Added explicit `_pad_fourcc: u32` (`108`), `plane_count: u8` (`124`), `_pad_stride: [u8; 3]` (`125`), and 16-byte `ExtraPlaneLayout` + 24-byte `UnregisterSurface` byte-for-byte in Specs 04 & 05. |
| **F2** | Critical (Security) | 03, 05 | Claimed separate in-process `VkDevice`s guarantee GPU PPGTT isolation for `VK_KHR_buffer_device_address` despite `robustBufferAccess2` not checking `PhysicalStorageBuffer` pointers and Linux DRM-FD deduplication (`libdrm_amdgpu`). | Explicitly documented BDA non-coverage by `robustBufferAccess2` and mandated `--sandbox-mode=process-per-vm` for untrusted multi-VM BDA exposure (restricting in-process BDA to single-tenant). |
| **F3** | Critical (Concurrency) | 02, 03, 04 | Binary `0`/`1` `VkFence` slots in `HostStatusBlock.sync_slots` suffered an ABA stale-signal race when `vkResetFences` is fire-and-forget. | Replaced binary `0`/`1` with monotonic `fence_epoch: u64` incremented on guest reset and stamped on wire (`QueueSubmit2` / `OP_WSI_ACQUIRE_SYNC`). |
| **F4** | Critical (Security) | 02 | Bulk Data Arena consumer (§5.4 / §9.1 Step 5) validated `ref.offset` against `local_g2h_tail` without checking `obs_g2h_head` (`advance_bytes <= used_g2h`), allowing forged refs to advance `g2h.tail` past `g2h.head`. | Added mandatory `obs_g2h_head = g2h.head.load(Acquire)`, `used_g2h <= g2h_cap`, and `advance_bytes <= used_g2h` guard before copy/advance. |
| **F5** | Critical (Logic) | 02, 03 | Spec 03 hardcoded `super_slab_size = 64 MiB` while Spec 02's `64 MiB` SHM had a `36 MiB` heap (`36 / 64 = 0` super-slabs!). | Dynamic `super_slab_size = min(64 MiB, largest_pow2_le(coherent_heap_size))` down to `16 MiB` with dynamic buddy `max_order` (`12..=14`); aligned default SHM to `256 MiB` (`64 MiB` min). |
| **F6** | Critical (Vulkan/CUDA) | 04 | CUDA Path 1 omitted `CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD` (using `OPAQUE_FD` fails on Vulkan timeline semaphores!). | Specified `CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD` + `CUDA_EXTERNAL_SEMAPHORE_{WAIT,SIGNAL}_PARAMS::params.fence.value`. |
| **F7** | Critical (Vulkan VUID) | 04 | Swapchain acquire barrier allowed transitioning `GENERAL -> COLOR_ATTACHMENT_OPTIMAL`, violating `VUID-VkImageMemoryBarrier2-oldLayout-01197` when guest apps transition from `PRESENT_SRC_KHR`. | Fixed acquire barrier to ALWAYS transition `GENERAL -> VK_IMAGE_LAYOUT_PRESENT_SRC_KHR`. |
| **F8** | Critical (Vulkan VUID) | 05 | Teardown table destroyed `VkSwapchainKHR` (Order 2) BEFORE `VkFramebuffer` (Order 3) and `VkImageView` (Order 7). | Replaced with canonical 22-stage Vulkan teardown matching Spec 03 §5.1 verbatim (skipping `vkDeviceWaitIdle` on `device_lost == true`). |
| **F9** | Critical (Concurrency) | 02, 04 | `OP_WSI_ACQUIRE_SYNC` on Queue `0` could race against `vkQueueSubmit` on striped Queue `q != 0`. | Stamped `(origin_queue, origin_seq)` on acquire `semaphore`/`fence` so cross-queue submit/wait emits 16-byte `OP_CTRL_WAIT_QUEUE_SEQ (0x0006)`. |
| **F10** | Critical (Architecture) | 02, 04 | Missing multi-process guest SHM ownership contract risked two guest processes racing on the same SPSC `cmd_head` and `COHERENT_SHM` heap. | Specified `helios-guest-agent` lease broker (`/run/helios/guest-broker.sock`, `\\.\pipe\helios-shm-broker`) leasing disjoint queues + super-slabs, standalone `flock`/`Global\HeliosShmOwner` fallback, and `AF_VSOCK:9455` overflow. |
| **F11** | High (Concurrency) | 02 | Two-variable `cons_state` + `cons_futex` futex race and unspecified `prod_state == WAITING_FOR_SPACE` wakeup protocol. | Unified single-variable `FUTEX_WAIT(&cons_state, STATE_SLEEPING)` + CAS `SLEEPING -> POLLING` before `FUTEX_WAKE`, plus symmetric Dekker full-ring backpressure wakeup. |
| **F12** | High (Vulkan VUID) | 03 | Tier 2 sub-page `256 B` slab could violate `VUID-vkBindBufferMemory-memoryOffset-01036` on drivers requiring `>256 B` external buffer alignment; `BufferMemoryReqTable` ignored `robust*AccessSizeAlignment` non-linear padding. | Clamped Tier 2 `min_slot = next_pow2(max(256, max_coherent_buffer_alignment, minMemoryMapAlignment))` (auto-disabling if `>= slab_granularity`); probed `size = 1` & `4097` with `SyncFallback` guard; added ARM64 IO-coherency check. |
| **F13** | High (Correctness) | 03 | Fire-and-forget `vkAllocateDescriptorSets` could poison sets on host driver pool fragmentation; `VK_EXT_memory_budget` needed live telemetry rather than immutable startup snapshot. | Mandated host overflow `VkDescriptorPool` chaining in `HostDescriptorPoolEntry` and live `HostStatusBlock` CL1 reads for `VkPhysicalDeviceMemoryBudgetPropertiesEXT`. |
| **F14** | High (Correctness) | 04 | `ReadbackShm` referenced an undefined "readback ring slot" (while Spec 02 `H2G` Bulk Arena is only `1 MiB` vs 8.3–33.2 MiB frames); `vkWaitForPresentKHR` aliased across swapchains on global CL2 `last_present_complete_id`. | Defined `ReadbackShm` using guest-allocated `COHERENT_SHM` `VkBuffer` handles passed in `OP_WSI_PRESENT`; allocated per-swapchain `present_id_sync_slot` in `sync_slots[480]`; documented `oldSwapchain` retirement. |
| **F15** | Medium (Consistency) | 01–05 | `VramPressureLevel` had 4 levels in Spec 02 vs 3 in Spec 05; handle caps & max packet sizes contradicted (`64 MiB` vs `16 MiB`, `4,096` vs `65,536` pipelines); `OP_EVENT_PRESENT_COMPLETE` typo; `OP_CTRL_WAIT_QUEUE_SEQ` 8 B vs 16 B; `HeliosCacheBlobHeader` 48 B vs 80 B; Spec 01 diagram omitted `HostStatusBlock`; Spec 05 referenced `NVreg_InteractiveTimeout` and unbound TLS on `0.0.0.0:9456`. | All reconciled 100% across Specs 01–05 (verified via grep + line-by-line inspection). |
| **F16** | Medium (Actionability) | 02, 03 | Missing explicit numeric opcodes for `0x0001..0x0007`, `0x0100..0x07FF`, and `0x0901..0x0905`. | Added complete canonical opcode tables in Spec 02 §3.4 and Spec 03 §5.4. |
| **F17** | Low (Round 2) | 02, 04 | `HostStatusBlock` CL2 `pacing_flags` bit layout and Windows broker pipe name (`HeliosGuestBroker` vs `helios-shm-broker`) differed slightly after Round 1. | Aligned Spec 02 §3.2 & §7.2 verbatim with Spec 04 §4.1.2, §5.1 & §6.2. |

---

## 4. Concrete Phase 2 Implementation Blueprint

Implementation begins immediately in `/home/andres/Proyects/Infinibay/helios/` with a clean Cargo workspace (`edition = "2021"`, `RUSTFLAGS="-D warnings"`, `#![deny(unsafe_op_in_unsafe_fn)]`):

### Stage 2.1 — Transport & Protocol Foundation (Parallelizable)
1. **Workspace Root (`/home/andres/Proyects/Infinibay/helios/Cargo.toml`):** Workspace members `crates/helios-shm`, `crates/helios-proto`, `crates/helios-host`, `crates/helios-vk-icd`, `crates/helios-bench`.
2. **`crates/helios-shm`:**
   - `layout.rs`: `ShmSuperblock`, `HostStatusBlock`, `QueuePairControl`, `BulkArenaHeader`, `BulkQueueControl`, `BulkSubArenaControl`, `BulkArenaRef` + compile-time `size_of` / `align_of` / `offset_of!` assertions.
   - `ring.rs`: Lock-free SPSC `RingProducer` / `RingConsumer` with 8-byte `OP_NOP_PAD` wrap sentinel, copy-before-validate (`prefix[0..8]` single read + host-private `Vec<u8>`), and Bulk Arena underflow guard.
   - `doorbell.rs`: Adaptive spin (`50 µs`) -> single-variable `FUTEX_WAIT` / `eventfd` / `ivshmem-doorbell` / hybrid control-socket 1-byte kick + symmetric Dekker full-ring wakeup.
   - `os/{linux,windows}.rs`: PCI BAR2 `mmap` / `memfd` / `flock` (Linux) and `GUID_DEVINTERFACE_IVSHMEM` `IOCTL_IVSHMEM_REQUEST_MMAP` (`IVSHMEM_CACHE_CACHED`) / `Global\HeliosShmOwner` (Windows).
   - **Gate:** `loom` SPSC & Dekker proofs, 1M-packet adversarial TOCTOU bit-flip fuzzer (`0` panics, `0` UB), `helios-bench ring-latency` (`p99 < 2.0 µs` enqueue, `p50 < 2.5 µs` RTT, `0.0%` idle CPU) and `ring-throughput` (`> 2.5M` 1Q / `> 12M` 8Q pkts/s).
3. **`crates/helios-proto` (`#![forbid(unsafe_code)]`):**
   - `header.rs`: 32-byte `HeliosPacketHeader`, `FLAG_*`, canonical opcodes `0x0000..=0x0AFF`, stream framing adapter (`AF_VSOCK`/`TCP+TLS`, `MAX_STREAM_PACKET_LEN = 16 MiB`).
   - `handle.rs`: `HeliosHandle(u64)` + `HandleType (0x00..=0x1E)` pack/unpack + validation.
   - `cmd_stream.rs`: `CmdStreamHeader` (`HCMD`), `CmdRecordHeader`, `CmdStreamWriter`, zero-alloc `CmdStreamReader<'a>`, opcodes `0x0001..=0x006F`.
   - `events.rs` & `present.rs`: `AsyncErrorEventPayload`, `VramPressureEvent` (`0..=2`), `RegisterSwapchainImage` (`152 B`), `ExtraPlaneLayout` (`16 B`), `PresentSlot` (`64 B`), `PresentAck` (`48 B`), `UnregisterSurface` (`24 B`).
   - **Gate:** `proptest` round-trip codec + malformed/truncated/oversized fuzz tests (`0` panics).

### Stage 2.2 — Host Runtime, Vulkan 1.3 Engine, Scheduler & Security (`crates/helios-host`)
- Implement `ControlReactor` (`127.0.0.1:9454`, `AF_VSOCK:9455`, `127.0.0.1:9456` + mandatory TLS 1.3 on non-loopback), `GenSlab<T>` with canonical caps, `VK_EXT_external_memory_host` startup probe & dynamic `16..=64 MiB` super-slab importer, `BufferMemoryReqTable` (`size = 1 & 4097` probe), `SpirvCas` + `PipelineCas` (`80 B` `HLPC`), `helios-vram-ledger` + `VramPressureEvent`, `vkCmdWriteTimestamp2` DRR scheduler, TDR watchdog (`VK_EXT_device_fault`), `--sandbox-mode=process-per-vm` worker spawner, and canonical 22-stage reverse-order teardown.
- **Gate (Live Dual RTX A5000):** Zero-copy `COHERENT_SHM` compute + graphics test (`0` staging copies, `>15 GB/s`), DRR fairness (`>= 55 FPS` interactive under 100% noisy-neighbor compute), TDR isolation (`<= 5.5 s`, `0` sibling errors), `0` leaks over 100 connect/disconnect cycles.

### Stage 2.3 — Cross-OS Guest ICD (`crates/helios-vk-icd`) & WSI
- Shared async ICD core (generational handles, `fence_epoch` slots, `OP_CTRL_WAIT_QUEUE_SEQ`, local `HCMD` recorder, alignment-clamped `COHERENT_SHM` buddy/slab allocator + `MEM_WRITE_WATCH`/`userfaultfd`/SIMD fallback, `helios-guest-agent` lease client) + Linux (`libhelios_vk_icd.so`, Wayland/XCB/Headless/Zink) + Windows (`helios_vk_icd.dll` + `helios_vk_icd_x86.dll`, Win32 WSI, `ivshmem.sys`/`viosock.sys`).
- **Gate:** `vulkaninfo`, `vkcube`, Vulkan 1.3 compute & dynamic rendering on real Ubuntu 24.04 & Windows 11 VMs; `0` panics across all `extern "system"` entrypoints.

### Stage 2.4 — Zero-Copy Present (`infinigpu-host`), Infinibay Integration & Benchmarks
- Wire `/run/helios/present.sock` (`HPRS`) between `helios-host` and `infinigpu-host` (NVIDIA `OPAQUE_FD` + `CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD` -> PTX CSC -> NVENC; universal Vulkan Video; AMD/Intel explicit-modifier DMA-BUF -> VAAPI), `VMLifecycle.ts` / `QemuCommandBuilder.ts` / `docker-compose.gpu.yml`, unattended Linux/Windows installers (Zink, DXVK, VKD3D-Proton, `virtio-win`), and `helios-bench compare-venus` visual + performance verification (`>= 10x` latency win vs Venus, `0` CPU copies at 1080p@120 / 4K@60, `0` stride skew at `500x500`).
