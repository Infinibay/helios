# Helios Specification 05: Out-of-Process Host Runtime, Multi-VM Scheduler, Security Threat Model, Infinibay Integration & Implementation Roadmap

**Status:** Draft for Spec Review  
**Scope:** `helios-host` runtime architecture, multi-VM fair GPU scheduling, unified elastic VRAM governance (`helios-vram-ledger`), untrusted-guest security threat model, QEMU/Docker/Infinibay integration (`VMLifecycle.ts` + `infinigpu-host`), and phased implementation roadmap + `helios-bench` verification suite.  
**Related Specifications:**
- [01-architecture-and-venus-comparison.md](./01-architecture-and-venus-comparison.md) — System overview, crate topology (`helios-shm`, `helios-proto`, `helios-host`, `helios-vk-icd`, `helios-bench`, optional `helios-cuda-proxy`), and Venus comparison.
- [02-shm-ring-and-wire-protocol.md](./02-shm-ring-and-wire-protocol.md) — `#[repr(C)]` SHM ring/arena layouts (`b"HLOS"` magic), `Acquire`/`Release` ordering, spin-then-sleep doorbell, and `AF_VSOCK`/TCP+TLS fallback framing.
- [03-async-vulkan-and-zero-copy-memory.md](./03-async-vulkan-and-zero-copy-memory.md) — Client-side generational handles, sync vs. fire-and-forget command classification, `COHERENT_SHM` via `VK_EXT_external_memory_host`, and shared pipeline cache.
- [04-wsi-windows-dx-and-zero-copy-present.md](./04-wsi-windows-dx-and-zero-copy-present.md) — Zero-copy present (DMA-BUF/opaque FD + timeline semaphore), Linux/Windows guest stacks (DXVK/VKD3D/Zink), `virtio-win` `ivshmem`, and frame pacing.

---

## 0. Grounded Hardware Baseline & Non-Negotiable Engineering Invariants

This specification is grounded against Infinibay's live reference host while remaining strictly vendor-neutral across NVIDIA, AMD, and Intel GPUs:

| Property | Reference Host Measured Value | Design Constraint |
|---|---|---|
| Host GPUs | `2× NVIDIA RTX A5000` (`23,028 MiB` VRAM each, PCI `0000:21:00.0`, `0000:41:00.0`, `/dev/dri/renderD128` & `renderD129`) | Multi-GPU, multi-vendor (`0x10DE` NVIDIA, `0x1002` AMD, `0x8086` Intel) |
| Host Vulkan API | `1.4.357` (driver `620.85.02`) | Require Vulkan `1.3` core minimum; probe `1.4` and vendor extensions dynamically |
| `minImportedHostPointerAlignment` | `0x1000` (`4,096` bytes) | Query at device init; enforce `max(4096, minImportedHostPointerAlignment)` page alignment |
| `timestampPeriod` / `timestampValidBits` | `1.0 ns/tick`; `64`-bit (graphics/compute/transfer), `32`-bit (video queues) | Mask timestamps to `timestampValidBits` and scale by `timestampPeriod` |
| Verified Host Extensions | `VK_EXT_external_memory_host` (rev 1), `VK_EXT_memory_budget` (rev 1), `VK_EXT_robustness2` (rev 1: `robustBufferAccess2=true`, `robustImageAccess2=true`), `VK_EXT_device_fault` (rev 2), `VK_KHR_global_priority` (rev 1), `VK_KHR_external_memory_fd` (rev 1), `VK_EXT_external_memory_dma_buf` (rev 1), `VK_EXT_image_drm_format_modifier` (rev 2), `VK_KHR_external_semaphore_fd` (rev 1), `VK_KHR_video_encode_queue` (rev 12, H.264/HEVC) | Every non-core extension must have a deterministic fallback or explicit feature gate |

### Non-Negotiable Runtime Invariants
1. **Zero QEMU Main-Loop Coupling:** No GPU API call, shader compile, VRAM allocation, or encoder call ever executes inside a QEMU thread.
2. **Strict Per-VM Fault Isolation:** A malicious or wedged guest (or a host driver crash in strict sandbox mode) can never crash QEMU, `helios-host`, or sibling VMs.
3. **Zero Unchecked `unsafe` / Zero FFI Panics:** Every `unsafe` block is isolated to audited FFI/SHM modules with explicit `// SAFETY:` proofs. Every guest-facing boundary and worker loop catches panics (`catch_unwind`) and translates faults into deterministic session teardown rather than process aborts.
4. **Fail-Closed Security:** Missing auth secrets, unmapped CIDs, invalid handles, or malformed SHM packets are unconditionally rejected unless `--dev-no-auth` is explicitly set in local development.
5. **Graceful Degradation Everywhere:** Transport degrades `ivshmem-plain` → `AF_VSOCK` → internal TCP/TLS; memory degrades `VK_EXT_external_memory_host` (`COHERENT_SHM`) → dirty-page staging; present degrades zero-copy DMA-BUF/opaque-FD → tight-stride staging; encode degrades NVENC/VAAPI/Vulkan-Video → software fallback.

---

## 1. Out-of-Process Multi-Threaded `helios-host` Architecture

### 1.1 Why Out-of-Process Decoupling Eliminates QEMU Stalls

In QEMU's `virtio-vga-gl` / `virglrenderer` / Mesa Venus architecture, GPU control and display synchronization execute synchronously across QEMU's Big QEMU Lock (BQL, `qemu_mutex_lock_iothread`) and `graphic_hw_gl_block`:

- Every guest display scanout or `UpdateDMABUF` over QEMU `-display dbus,gl=on` blocks QEMU's main event loop while holding `graphic_hw_gl_block`. In Infinibay's existing `VMLifecycle.ts` (lines 2758–2768), even `dbus-daemon` inheriting `SCHED_IDLE` from Node.js caused multi-second VM freezes, requiring `CAP_SYS_NICE` + `chrt -o -p 0` workarounds.
- Windows 11 `viogpudo.sys` display resets during OOBE/specialize with `virtio-vga-gl,venus=on,blob=on,hostmem=4096M` hang or crash QEMU's main loop (`VMLifecycle.ts:2605–2612`).
- Single-threaded `virgl_render_server` serialization stalls all queues behind pipeline compilation, sync queries, or a single guest's blocked fence.

**Helios eliminates this entire failure class by design:**
- QEMU exposes **only passive transport primitives** to the guest: a per-VM `ivshmem-plain` PCI BAR2 (`memory-backend-file,share=on`) and an optional `vhost-vsock-pci` device. QEMU executes **zero** OpenGL, EGL, Vulkan, CUDA, or shader-compiler code.
- QEMU's guest boot/console display can remain a lightweight, rock-solid 2D adapter (`virtio-vga` without `gl=on`, or `bochs-display`/`qxl`) while **all** 3D/Vulkan/DirectX/OpenGL/Compute rendering and Zero-Copy Present run completely out-of-process in `helios-host`.
- QEMU retains `-sandbox on` (seccomp enabled) unconditionally; `helios-host` runs as an independent daemon/container with its own isolated crash domain.

### 1.2 Process & Threading Topology

`helios-host` supports two isolation modes sharing the exact same internal execution engine:
- **Standard Mode (`--sandbox-mode=in-process`, default for trusted/single-tenant workstations):** One `helios-host` process hosting one isolated `VkDevice` (and optional `CudaSessionState`) per VM. Lowest memory overhead (~25 MiB host RAM per VM) and sub-microsecond cross-VM pipeline cache sharing.
- **Strict Sandbox Mode (`--sandbox-mode=process-per-vm`, mandatory when `gpuEnableCuda=true` or in untrusted multi-tenant deployments):** `helios-host` runs as a tiny, non-Vulkan supervisor that forks/spawns an unprivileged `helios-worker` child process per VM. Even a segmentation fault, heap corruption, infinite driver deadlock, or `abort()` inside NVIDIA/Mesa/Intel user-space Vulkan/CUDA libraries is strictly contained to that VM's worker process.

```text
+======================================================================================+
|                           helios-host (Supervisor / Daemon)                          |
|                                                                                      |
|  +--------------------------------------------------------------------------------+  |
|  | 1. Control / Auth / Telemetry Reactor (1 thread, epoll/mio, NEVER calls Vk)    |  |
|  |    - HTTP Control API (127.0.0.1:9454): register/unregister VM, VRAM policy    |  |
|  |    - AF_VSOCK (VMADDR_CID_ANY:9455) & TCP+TLS fallback (127.0.0.1:9456 or    |  |
|  |      0.0.0.0:9456 with mandatory TLS 1.3 per Spec 02 §8)                     |  |
|  |    - HMAC-SHA256 single-use jti verification & CID->vm_id pinning              |  |
|  |    - Unified helios-vram-ledger + Global DRR GPU Scheduler + TDR Watchdog      |  |
|  +--------------------------------------------------------------------------------+  |
|                 |                                            |                       |
|        (in-process mode)                           (process-per-vm mode)             |
|                 v                                            v                       |
|  +-------------------------------+         +--------------------------------------+  |
|  | VM Session A (Isolated Domain)|         | Child Process: helios-worker (VM B)  |  |
|  | - Ring Workers (1..K stripes) |         | - PR_SET_NO_NEW_PRIVS + seccomp-bpf  |  |
|  |   (SPSC spin->sleep consumer) |         | - Mapped /dev/shm/helios/vm-b.shm FD |  |
|  | - Per-VM Handle Table         |         | - Dedicated VkDevice + CudaSession   |  |
|  | - Per-VM ash::Device          |         | - Shared read-only pipeline cache    |  |
|  | - Per-Queue Mutexed Workers   |         | - IPC socket to supervisor ledger    |  |
|  |   (Graphics / Compute / Xfer) |         | - SIGKILLable on TDR / driver hang   |  |
|  +-------------------------------+         +--------------------------------------+  |
|                 |                                            |                       |
|                 +---------------------+----------------------+                       |
|                                       v                                              |
|  +--------------------------------------------------------------------------------+  |
|  | Shared Host Services                                                           |  |
|  | - Bounded SPIR-V Validation & Pipeline Compile Thread Pool (N = cores/2, <=8)  |  |
|  | - Content-Addressed Read-Mostly Pipeline Cache (mmap/LMDB or file-backed CAS)  |  |
|  | - Zero-Copy Present IPC Client -> /run/helios/present.sock (infinigpu-host)    |  |
|  +--------------------------------------------------------------------------------+  |
+======================================================================================+
```

#### Thread Roles and Pinning Rules
1. **Control / Auth / Telemetry Reactor (1 thread):**
   - Runs a lightweight non-blocking event loop (`mio` or single-threaded `tokio::runtime::Builder::new_current_thread()`).
   - Handles HTTP control requests from `VMLifecycle.ts` (`register`, `unregister`, `vram-policy`, `health`, `telemetry`), incoming `AF_VSOCK` / internal TCP handshakes, `VramPressureEvent` broadcasts, and watchdog ticks (`250 ms`).
   - **Hard rule:** Never acquires a per-VM Vulkan queue mutex or executes Vulkan/CUDA driver calls. A hung GPU driver can never block health checks, VM registration, or teardown commands.
2. **Per-VM Ring-Polling & Decode Workers (`1..N` threads per VM, default `N = 2..4`, max `N = 8`):**
   - Matches the multi-stripe SPSC ring count `N` negotiated in Spec 02 (e.g., stripe 0 = Graphics/Present, stripe 1 = Compute/Transfer/Resource creation, stripes `2..N-1` = per-thread DXVK/VKD3D command encoders).
   - Runs the adaptive spin-then-sleep loop (Spec 02): busy-spins with `core::hint::spin_loop()` for `SPIN_WINDOW_US = 50 µs` after the last observed packet (`< 1 µs` wakeup latency), then parks on `eventfd`/`futex`/vsock doorbell (`0%` idle CPU).
   - Performs **Copy-Before-Validate** decoding (Section 3.2), handle-table resolution, and direct command recording into per-stripe `VkCommandPool`s (eliminating cross-thread `VkCommandPool` locks).
3. **Host GPU Queue Submission & DRR Pacing:**
   - Each VM owns an isolated `ash::Device` (`VkDevice`) with distinct queue handles for Graphics, Async Compute, and Transfer (where exposed by the physical device).
   - Submissions pass through the **DRR GPU Scheduler** (Section 2.3) before calling `vkQueueSubmit2`. Because `vkQueueSubmit2` is non-blocking on the host CPU (it pushes to the kernel DRM/NVIDIA command ring and returns in ~5–20 µs), each VM's submission worker checks its DRR deficit token, brackets the batch with `vkCmdWriteTimestamp2`, attaches the per-queue timeline semaphore signal, and submits immediately when tokens are available.
   - In `process-per-vm` mode, `helios-worker` acquires a lightweight shared-memory scheduling lease (lock-free atomic deficit slot in a supervisor-owned `memfd` shared only between supervisor and that worker) so DRR pacing adds `< 200 ns` overhead without a socket round-trip per submit!
4. **Bounded Shader Validation & Pipeline Compile Pool (`min(num_cpus / 2, 8)` threads):**
   - Cache-miss `vkCreateShaderModule` (SPIR-V validation via `spirv-val`/`naga`) and `vkCreateGraphicsPipelines`/`vkCreateComputePipelines` execute off the ring-consumer thread when async compilation is allowed, preventing a 50 ms pipeline compile from delaying ring draining or present completions.
   - Per-VM pending compile queue is bounded (max `64` in-flight compiles per VM) to prevent compile-storm DoS against sibling VMs.

#### Process-Per-VM Sandbox Isolation Details (`--sandbox-mode=process-per-vm`)
When spawning `helios-worker --vm-id <id> --gpu-index <idx>`:
- **FD Passing:** Supervisor opens `/dev/shm/helios/<vm-id>.shm` (`O_RDWR | O_NOFOLLOW | O_CLOEXEC`), the specific `/dev/dri/renderD<N>` node (or NVIDIA device nodes), and the VM's supervisor control `socketpair(AF_UNIX, SOCK_SEQPACKET)`, passing only those exact FDs (clearing `CLOEXEC` only on inherited FDs). The worker never has filesystem access to other VMs' `/dev/shm/helios/` files.
- **Privilege Drop & Hardening:** `prctl(PR_SET_NO_NEW_PRIVS, 1)`, unprivileged UID/GID (`helios-worker`), `RLIMIT_NOFILE = 4096`, `RLIMIT_AS` / cgroup `memory.max` cap (VM SHM size + 2 GiB host-side driver headroom), and a strict seccomp-bpf filter denying `execve`, `ptrace`, `mount`, `bpf`, `userfaultfd`, `open_by_handle_at`, and non-local `socket` families (`AF_INET`/`AF_INET6` blocked inside worker — all networking stays in the supervisor).
- **Crash & Hang Recovery:** Supervisor monitors worker `pidfd` (`pidfd_open`) in its epoll loop. If a worker exits unexpectedly (`SIGSEGV`/`SIGABRT`) or is `SIGKILL`ed by the TDR watchdog, the supervisor immediately zeroes the VM's VRAM ledger allocation, notifies `infinigpu-host` to release cached swapchain FDs, and signals `SessionLost` to the guest control channel.

### 1.3 Multi-Vendor Host GPU Support (`GpuBackend` Abstraction)

Core `helios-host` logic contains **zero** NVIDIA-only assumptions. At startup, `helios-host` enumerates all Vulkan 1.3+ physical devices (`VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU` prioritized over `INTEGRATED_GPU`; software rasterizers like `llvmpipe` are excluded unless `--allow-software-gpu` is passed for CI/unit testing) and correlates each `VkPhysicalDevice` to its Linux DRM render node via `VK_EXT_physical_device_drm` (`renderMajor`/`renderMinor` → `/sys/class/drm/renderD*/device/vendor`).

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostGpuVendor {
    Nvidia, // PCI 0x10DE
    Amd,    // PCI 0x1002
    Intel,  // PCI 0x8086
    Other(u32),
}

#[derive(Debug, Clone)]
pub struct HostGpuCapabilities {
    pub gpu_index: u32,
    pub vendor: HostGpuVendor,
    pub device_name: String,
    pub pci_bus_id: String,
    pub render_node: Option<String>,
    pub api_version: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub total_device_local_bytes: u64,
    pub timestamp_period_ns: f32,
    pub graphics_timestamp_valid_bits: u32,
    pub compute_timestamp_valid_bits: u32,

    // Capability flags probed dynamically (never hard-coded by vendor)
    pub has_robustness2: bool,              // VK_EXT_robustness2 (buffer2 + image2)
    pub has_external_memory_host: bool,     // VK_EXT_external_memory_host
    pub min_imported_host_alignment: u64,   // e.g. 4096 on RTX A5000 / RADV / ANV
    pub has_memory_budget: bool,            // VK_EXT_memory_budget
    pub has_external_memory_fd: bool,       // VK_KHR_external_memory_fd
    pub has_external_memory_dmabuf: bool,   // VK_EXT_external_memory_dma_buf
    pub has_drm_format_modifier: bool,      // VK_EXT_image_drm_format_modifier
    pub has_external_semaphore_fd: bool,    // VK_KHR_external_semaphore_fd
    pub has_device_fault: bool,             // VK_EXT_device_fault
    pub has_global_priority: bool,          // VK_KHR_global_priority
    pub has_video_encode_h264: bool,        // VK_KHR_video_encode_h264
    pub has_video_encode_h265: bool,        // VK_KHR_video_encode_h265
    pub has_video_encode_av1: bool,         // VK_KHR_video_encode_av1
    pub has_cuda_driver: bool,              // Dynamic dlopen("libcuda.so.1") only if Nvidia
}
```

#### Vendor Feature & Fallback Matrix

| Capability | NVIDIA (Proprietary ≥ 550 / 620.85) | AMD (Mesa RADV ≥ 24.0) | Intel (Mesa ANV ≥ 24.0) | Fallback if Absent |
|---|---|---|---|---|
| **Core Graphics/Compute** | Vulkan 1.3/1.4 (`ash`) | Vulkan 1.3/1.4 (`ash`) | Vulkan 1.3/1.4 (`ash`) | Device ineligible if `< 1.3` |
| **OOB Protection** | `VK_EXT_robustness2` (verified) | `VK_EXT_robustness2` | `VK_EXT_robustness2` | Core `robustBufferAccess` + strict SPIR-V clamp (single-tenant only unless opted in) |
| **Zero-Copy `COHERENT_SHM`** | `VK_EXT_external_memory_host` (`4096` B align, verified) | `VK_EXT_external_memory_host` (`4096` B align) | `VK_EXT_external_memory_host` (`4096` B align) | Staging bulk arena + dirty-page flush (Spec 03) |
| **Live VRAM Accounting** | `VK_EXT_memory_budget` (verified) | `VK_EXT_memory_budget` | `VK_EXT_memory_budget` | Ledger-only + `host_reserve_bytes` margin |
| **Zero-Copy Present Export** | Opaque FD (`VK_KHR_external_memory_fd`) → CUDA/NVENC, or DMA-BUF + explicit DRM modifier | DMA-BUF (`VK_EXT_external_memory_dma_buf` + `VK_EXT_image_drm_format_modifier`) → VAAPI / Vulkan Video | DMA-BUF + DRM modifier → VAAPI / Vulkan Video | Tight-stride `vkCmdCopyImageToBuffer` staging readback (Spec 04) |
| **Hardware Video Encode** | NVENC (via `infinigpu-host`) → Vulkan Video H.264/HEVC | VAAPI → Vulkan Video (H.264/HEVC/AV1) | VAAPI → Vulkan Video (H.264/HEVC/AV1) | Software H.264 / RawBGRA |
| **GPU Fault Diagnostics** | `VK_EXT_device_fault` (rev 2, verified) | `VK_EXT_device_fault` | `VK_EXT_device_fault` (where exposed) | Watchdog timeout + last submitted batch hash |
| **Optional Native Compute** | Dynamic `dlopen("libcuda.so.1")` (zero compile-time dep, reusing `cuda_dispatcher.rs` pattern) | Vulkan Compute (ROCm/HIP proxy optional future plugin) | Vulkan Compute (Level Zero optional future plugin) | `CUDA_ERROR_NO_DEVICE` cleanly reported |

---

## 2. Multi-VM Fair Scheduling & Elastic VRAM Governance

### 2.1 Unified `helios-vram-ledger` (Vulkan + CUDA + Present Surfaces)

In Infinibay's legacy `infinigpu-host`, Vulkan allocations (`VulkanEngine::GpuContext::allocated_bytes`) and CUDA allocations (`CudaSessionState::allocated_bytes`) were tracked independently, allowing a guest using both APIs simultaneously to consume `2×` its intended VRAM quota. **Helios replaces this with a single authoritative `helios-vram-ledger` per physical GPU.**

#### What Counts Against Which Budget
- **Device VRAM Ledger (`vram_used_bytes`):**
  - Vulkan `vkAllocateMemory` on any memory type whose heap has `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT` (including host swapchain render targets and internal staging buffers in VRAM).
  - CUDA `cuMemAlloc_v2` / `cuMemAllocPitch_v2` / `cuArrayCreate`.
  - Present export buffers/images allocated in device-local memory.
- **Host System RAM / SHM Ledger (`host_ram_used_bytes`, tracked separately):**
  - Vulkan `vkAllocateMemory` importing guest `ivshmem` pages via `VK_EXT_external_memory_host` (these reside in the VM's pre-allocated `/dev/shm/helios/<vm-id>.shm` file, NOT physical GPU VRAM — never double-bill them against VRAM!).
  - Vulkan `vkAllocateMemory` on non-`DEVICE_LOCAL` host-memory heaps (`HOST_VISIBLE | HOST_CACHED` system RAM staging / demoted cold allocations), capped at `vm.host_staging_max_bytes` (default `min(2 GiB, vm_ram / 4)`).

#### Core Ledger Structures & Admission Rules

```rust
pub struct GpuVramPool {
    pub gpu_index: u32,
    pub physical_vram_bytes: u64,
    /// Protected headroom for host compositor, NVENC/VAAPI encode surfaces, and driver metadata.
    /// Default: max(1024 MiB, 8% of physical_vram_bytes) -> ~1,842 MiB on 23,028 MiB RTX A5000.
    pub host_reserve_bytes: u64,
    /// Last sampled VK_EXT_memory_budget heapUsage - sum(tracked vm vram_used_bytes).
    /// Captures external host GPU consumers (e.g. host desktop, NVENC sessions).
    pub external_host_usage_bytes: AtomicU64,
    pub vms: RwLock<HashMap<VmId, Arc<VmVramQuota>>>,
}

pub struct VmVramQuota {
    pub vm_id: VmId,
    /// Guaranteed elastic floor (admitted at VM registration; never breached by sibling burst).
    /// Minimum allowed policy value: 512 MiB (matches infinigpu-host/src/server.rs:494).
    pub min_bytes: AtomicU64,
    /// Elastic burst ceiling (usable when physical GPU has unallocated headroom).
    pub max_bytes: AtomicU64,
    /// Dynamic fair-share soft target recomputed whenever VMs join/leave or pressure shifts.
    pub soft_target_bytes: AtomicU64,

    // Live atomic usage counters (exact bytes)
    pub vulkan_vram_bytes: AtomicU64,
    pub cuda_vram_bytes: AtomicU64,
    pub present_vram_bytes: AtomicU64,
    pub host_ram_bytes: AtomicU64,

    pub last_activity_us: AtomicU64,
    pub pressure_state: AtomicU8, // 0 = Normal, 1 = Elevated, 2 = Critical
}
```

**Admission Control Invariant (Checked at VM Registration & Live Policy Update):**
```text
usable_vram = physical_vram_bytes.saturating_sub(host_reserve_bytes)
sum(all_registered_vms.min_bytes) <= usable_vram
```
If a new VM registration or `POST /v1/vms/:vm_id/vram-policy` violates this invariant, `helios-host` rejects it synchronously with HTTP `409 Conflict` (`InsufficientGuaranteedVram`) rather than overcommitting guaranteed floors.

**Allocation Fast-Path (`try_reserve_vram(vm_id, bytes, kind)`):**
1. Compute `vm_total = vulkan_vram_bytes + cuda_vram_bytes + present_vram_bytes`.
2. If `vm_total + bytes > vm.max_bytes`: reject immediately (`VK_ERROR_OUT_OF_DEVICE_MEMORY` / `CUDA_ERROR_OUT_OF_MEMORY`).
3. Compute `gpu_free = usable_vram.saturating_sub(gpu_tracked_total + external_host_usage_bytes)`.
4. **Case A (Within `min_bytes` guarantee):** If `vm_total + bytes <= vm.min_bytes` and `bytes <= gpu_free`, reserve atomically and return `Ok`. If `bytes > gpu_free` (because another VM is bursting above its `min_bytes`), immediately trigger **Burst Donor Reclaim** (Section 2.2) targeting donor VMs with `donor.used > donor.min_bytes`.
5. **Case B (Elastic burst `min_bytes < new_total <= max_bytes`):** Succeeds only if `gpu_free.saturating_sub(bytes) >= reserved_unclaimed_floors` (where `reserved_unclaimed_floors = sum(max(0, other.min_bytes - other.used)) * burst_protection_ratio`, or soft-reclaimable headroom). When `gpu_utilization > 75%`, emit `VramPressureEvent(Elevated)` to burst consumers so they stay responsive to sibling demand.

> **Virtualized `VK_EXT_memory_budget` Reporting:** When a guest calls `vkGetPhysicalDeviceMemoryProperties2` with `VkPhysicalDeviceMemoryBudgetPropertiesEXT` (or CUDA `cuMemGetInfo` / `cuDeviceTotalMem`), `helios-host` reports:
> - `heapBudget` = `min(vm.soft_target_bytes, vm.max_bytes)` (clamped to live physical available + `vm_total`)
> - `heapUsage` = `vm.vulkan_vram_bytes + vm.cuda_vram_bytes + vm.present_vram_bytes`
>
> This makes DXVK, VKD3D-Proton, Blender, and PyTorch **automatically** respect the VM's elastic budget using standard upstream memory-budget heuristics!

### 2.2 Memory Pressure & Graceful Reclaim Protocol (`VramPressureEvent`)

Before ever returning a hard `VK_ERROR_OUT_OF_DEVICE_MEMORY` to a VM within its guaranteed `min_bytes` (or forcing a burst VM to crash), `helios-host` executes a three-tier cooperative reclaim protocol:

```rust
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramPressureLevel {
    Normal   = 0, // < 75% usable VRAM; elastic burst unrestricted up to max_bytes
    Elevated = 1, // 75%..90% usable VRAM or sibling requesting guaranteed floor
    Critical = 2, // > 90% usable VRAM or reclaim deadline expired
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VramPressureEvent {
    pub level: u8,                 // VramPressureLevel
    pub reason: u8,                // 1=SiblingMinGuarantee, 2=GpuWatermark, 3=PolicyShrink
    pub reserved: u16,
    pub deadline_ms: u32,          // Default: 200 ms (matches RECLAIM_ACK_TIMEOUT in vulkan_engine.rs:26)
    pub target_reclaim_bytes: u64, // Bytes donor should release to return toward min_bytes
    pub new_soft_budget_bytes: u64,// Updated virtualized heapBudget for VK_EXT_memory_budget
    pub current_used_bytes: u64,
    pub sequence: u64,
}
```

#### Escalation Flow
1. **Donor Selection:** Sort sibling VMs on the same GPU with `used > min_bytes` by descending `(used - min_bytes)`, breaking ties by oldest `last_activity_us` (idle burst VMs donate first).
2. **Stage 1 — Cooperative Trim (`deadline_ms = 200 ms`):**
   - `helios-host` updates `HostStatusBlock` CL1 (`vram_pressure_level = 1`, `vram_soft_limit_bytes = new_soft_budget_bytes`, `vram_pressure_seq += 1`, Spec 02 §3.2) and delivers `OP_EVT_VRAM_PRESSURE (0x0901)` (`VramPressureEvent { level: Elevated, target_reclaim_bytes, new_soft_budget_bytes, deadline_ms: 200 }`, `FLAG_ASYNC_EVENT`) via `CompRing[0]` (and control channel fallback).
   - `helios-vk-icd` updates its cached `VK_EXT_memory_budget` immediately, flushes idle suballocator slabs / transient staging buffers, and sends `OP_EVT_VRAM_PRESSURE_ACK (0x0902)` (`VramPressureAck { sequence, reclaimed_bytes }`).
3. **Stage 2 — Host-Side Cold-Allocation Demotion (when Stage 1 falls short at `Critical`):**
   - For Vulkan allocations tagged by `helios-host` as cold (not referenced by any in-flight `VkQueueSubmit2` timeline fence for `> 2,000 ms`, no external FD export, not currently mapped via `COHERENT_SHM`), `helios-host` can transparently copy their contents via a host transfer command buffer to a host-RAM `VkDeviceMemory` backing (`HOST_VISIBLE | HOST_CACHED`) and free the `DEVICE_LOCAL` allocation, faulting it back into VRAM on next command-buffer bind (if `--enable-vram-demotion` is active).
   - Note: Allocations backed by `VK_KHR_buffer_device_address` (BDA) or CUDA device pointers **cannot** be relocated safely because the guest holds raw GPU virtual addresses; they are explicitly pinned `non_demotable = true` in the ledger and rely on Stage 1 cooperative trim or Stage 3 hard cap.
4. **Stage 3 — Hard Quota Enforcement:**
   - Any burst donor that still exceeds `min_bytes` has new `DEVICE_LOCAL` allocations blocked with `VK_ERROR_OUT_OF_DEVICE_MEMORY` (or `CUDA_ERROR_OUT_OF_MEMORY`) until its usage drops below `soft_target_bytes`. Guaranteed `min_bytes` of sibling VMs are never compromised, and host Linux OOM is never triggered.

### 2.3 GPU Time-Slicing & Queue Submission Fairness (Timestamp-Guided DRR)

Submitting commands in raw FIFO order allows a single noisy-neighbor VM (e.g., running a heavy raytracing shader, Blender render, or PyTorch CUDA training loop with 50 ms kernels) to starve an interactive desktop/VDI VM whose compositor only needs 0.5 ms per frame to maintain smooth 60/120 FPS.

Helios enforces **Work-Conserving Deficit Round-Robin (DRR) GPU Time-Slicing** backed by actual hardware GPU execution timestamps:

#### Hardware Timestamp Accounting (`vkCmdWriteTimestamp2`)
- Each VM owns a small ring of host-side `VkQueryPool`s (`VK_QUERY_TYPE_TIMESTAMP`, `256` entries per queue, invisible to the guest).
- For every host `vkQueueSubmit2` batch on a queue whose `timestampValidBits > 0`:
  - `helios-host` prepends a tiny host-owned prologue `VkCommandBuffer` (`vkCmdResetQueryPool` + `vkCmdWriteTimestamp2(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, slot * 2)`) and appends a tiny epilogue `VkCommandBuffer` (`vkCmdWriteTimestamp2(VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, slot * 2 + 1)`), bundled in the **same** `vkQueueSubmit2` call (zero extra kernel submissions!).
  - When the batch's timeline semaphore signals completion, `helios-host` reads the pair with `vkGetQueryPoolResults(..., VK_QUERY_RESULT_64_BIT)` (non-blocking, since the fence/timeline has already signaled!), computes:
    ```rust
    let mask = if valid_bits >= 64 { u64::MAX } else { (1u64 << valid_bits) - 1 };
    let delta_ticks = (end_ts.wrapping_sub(start_ts)) & mask;
    let actual_gpu_ns = (delta_ticks as f64 * timestamp_period_ns as f64) as u64;
    ```
  - For CUDA launches (`cuLaunchKernel`), `helios-host` wraps batches with `cuEventRecord` start/end pairs and computes elapsed GPU time via `cuEventElapsedTime` (already loaded in `infinigpu-host/src/cuda_dispatcher.rs:85`!).

#### Service Classes, Quantums & Provisional Debiting

| Service Class | Typical Workload | DRR Weight | Base Quantum | Max In-Flight Submits | Max In-Flight Est. GPU Time | Vulkan Queue Global Priority (if supported) |
|---|---|---:|---:|---:|---:|---|
| `Interactive` | Desktop compositor, WSI Present, UI/CAD viewport | `4` | `2.0 ms` | `8` | `24 ms` | `VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR` (or `HIGH` with `CAP_SYS_NICE`) |
| `Standard` | 3D games (DXVK/VKD3D), OpenGL/Zink apps | `2` | `4.0 ms` | `8` | `32 ms` | `VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR` |
| `BatchCompute` | Headless Vulkan Compute, CUDA ML/AI, offline render | `1` | `8.0 ms` | `4` | `50 ms` | `VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR` |

**Algorithm (Executed per Physical GPU):**
1. **Work-Conserving Fast Path:** If `active_vms_with_queued_work <= 1`, bypass DRR waiting completely (`0 ns` added latency — single VM gets 100% of native GPU throughput).
2. **Provisional Debit (Prevents Queue-Flood Attacks):** A malicious VM could submit 500 unmeasured batches before the first timestamp retires. Therefore, on submission, `helios-host` provisionally debits `vm.deficit_ns -= vm.ewma_batch_ns.max(250_000)` (minimum `0.25 ms` floor) and enforces `vm.inflight_submits < class.max_inflight_submits`. When the actual `actual_gpu_ns` arrives on completion, `helios-host` reconciles the difference: `vm.deficit_ns += (provisional_ns as i64 - actual_gpu_ns as i64)` and updates `ewma_batch_ns = 0.75 * ewma + 0.25 * actual`.
3. **Round-Robin Refill:** Whenever all runnable VMs have `deficit_ns <= 0`, advance one DRR round: every runnable VM receives `deficit_ns = (deficit_ns + class.quantum_ns).min(2 * class.quantum_ns)`. (The `2×` cap prevents an idle VM from hoarding unbounded credit and starving others on wake-up.)
4. **Interactive Preemption Guarantee:** When an `Interactive` VM becomes runnable with `deficit_ns > 0`, the scheduler dispatches its batch ahead of queued `BatchCompute` batches, keeping interactive desktop present latency `< 4 ms` even while sibling VMs saturate 100% compute SM utilization.

### 2.4 Hardware TDR, Watchdog Recovery & Deterministic Reverse-Order Teardown

A buggy or malicious shader can hang a GPU execution engine (Timeout Detection and Recovery / TDR), returning `VK_ERROR_DEVICE_LOST`.

#### Watchdog State Machine
Every submitted GPU batch registers a `SubmissionTicket`:
```rust
pub struct SubmissionTicket {
    pub vm_id: VmId,
    pub queue_id: u32,
    pub timeline_value: u64,
    pub submitted_at: Instant,
    pub warn_timeout: Duration, // default: 2_000 ms
    pub hard_timeout: Duration, // default: 5_000 ms (configurable up to 30_000 ms for BatchCompute)
    pub batch_shader_hash: [u8; 32], // BLAKE3 of last bound pipeline/shader for forensic logs
}
```
The Control Reactor runs a non-blocking watchdog scan every `250 ms`:
1. Calls `vkGetSemaphoreCounterValue` on each VM's per-queue timeline semaphore.
2. If `completed_value < oldest_ticket.timeline_value`:
   - **Elapsed ≥ `warn_timeout` (`2,000 ms`):** Transition VM scheduler state to `ThrottledSuspectHang`. Pause new submissions from this VM (guest sees backpressure, not immediate disconnect) and log `WARN` with `vm_id`, `queue_id`, `elapsed_ms`, and `batch_shader_hash`.
   - **Elapsed ≥ `hard_timeout` (`5,000 ms`)** OR any Vulkan call returns `VK_ERROR_DEVICE_LOST`:
     1. Transition VM session to `Faulted(DeviceLost)`.
     2. If `VK_EXT_device_fault` is supported (confirmed rev 2 on RTX A5000), invoke `vkGetDeviceFaultInfoEXT` and persist structured fault telemetry (`description`, `addressInfos`, `vendorInfos`) to host logs (never exposing host physical addresses to the guest!).
     3. Atomically populate `HostStatusBlock` CL0 (`first_async_error_*` if unset) and latch `HostStatusBlock.sticky_device_lost.store(1, Ordering::Release)` (Spec 02 §3.2 & Spec 03 §1.3), emit `OP_EVT_DEVICE_LOST (0x0905)` (`FLAG_ASYNC_EVENT`, carrying `AsyncErrorEventPayload { vk_result: VK_ERROR_DEVICE_LOST, fault_epoch, ... }`) onto `CompRing[0]`, and wake blocked sync waiters with `FLAG_ERROR` + `VK_ERROR_DEVICE_LOST` so the guest ICD cleanly reports `VK_ERROR_DEVICE_LOST` per Vulkan 1.3 §4.2.4. (Non-fatal asynchronous faults use `OP_EVT_ASYNC_ERROR (0x0904)` with `AsyncErrorEventPayload`.)
     4. Notify `infinigpu-host` (`/run/helios/present.sock` `UnregisterSurface`) that the VM's swapchain surfaces are invalidated.
     5. Increment the VM's rolling fault counter: **`3` TDRs within `5 minutes`** places the VM into **GPU Quarantine** (rejects new GPU contexts for a cooldown window and raises an operator alert via Infinibay telemetry) so a persistently malicious guest cannot repeatedly trigger physical GPU resets.
     6. **Isolation & Cleanup:**
        - **In `process-per-vm` mode:** Send `SIGKILL` to the wedged `helios-worker` PID. The Linux kernel DRM/NVIDIA driver immediately closes the worker's device FDs and aborts its GPU channels cleanly without hanging the supervisor. Supervisor reclaims the VM's VRAM ledger entries upon `waitpid` / `pidfd` exit.
        - **In `in-process` mode:** Spawn a bounded teardown task (skipping `vkDeviceWaitIdle` when `device_lost == true` to prevent an infinite driver block) that executes deterministic reverse-order destruction and frees all ledger entries.

#### Deterministic Reverse-Order Teardown Tables

To guarantee zero Vulkan validation-layer errors, zero GPU memory leaks, and zero use-after-free on disconnect or fault, every VM teardown executes the canonical **22-stage Vulkan 1.3 reverse-order teardown** (matching Spec 03 §5.1 verbatim) and **8-stage CUDA proxy teardown** (matching `cuda_dispatcher.rs:273–302`):

| Stage | Vulkan 1.3 Resource Teardown (`VmVkDevice::destroy_all`, aligned with Spec 03 §5.1) | Dependency Invariant |
|---:|---|---|
| **0** | Cancel & join `PipelineCompilePool` futures; stop `DecoderWorker` & `SyncWaiter`; mark `destroyed = true` | No thread mutates `GenSlab` tables or submits new work after Stage 0. |
| **1** | Drain all `QueueWorker` threads + bounded `vkDeviceWaitIdle` *(skipped if `device_lost == true`; in `process-per-vm` mode, worker exits cleanly if wedged)* | Guarantees host GPU is no longer reading command buffers, descriptors, images, buffers, or `COHERENT_SHM`. |
| **2** | Reset & free all recycled host command buffers + destroy internal `queue_recycle_sem` timeline semaphores | Frees per-queue submission tracking objects. |
| **3** | Drain `framebuffers` (`vkDestroyFramebuffer`) | References `render_passes` and `image_views`. |
| **4** | Drain `render_passes` (`vkDestroyRenderPass`) | Referenced by `framebuffers` and `pipelines`. |
| **5** | Drain `pipelines` (`vkDestroyPipeline`, incl. GPL libraries) | References `pipeline_layouts`, `render_passes`, `shader_modules`, and `pipeline_caches`. |
| **6** | Drain `pipeline_layouts` (`vkDestroyPipelineLayout`) | References `descriptor_set_layouts`. |
| **7** | Drain VM-private `pipeline_caches` (`vkDestroyPipelineCache`; never destroys shared read-only CAS cache) | Must follow `pipelines`. |
| **8** | Clear `descriptor_sets` table; drain `descriptor_pools` (`vkDestroyDescriptorPool`) | Destroying pools implicitly frees all sets. |
| **9** | Drain `descriptor_set_layouts` (`vkDestroyDescriptorSetLayout`) | Referenced by `pipeline_layouts` and `descriptor_sets`. |
| **10** | Drain `shader_modules` (`vkDestroyShaderModule`) | Referenced by `pipelines`. |
| **11** | Drain `samplers` (`vkDestroySampler`) | May reference `sampler_ycbcr_conversions`. |
| **12** | Drain `sampler_ycbcr_conversions` (`vkDestroySamplerYcbcrConversion`) | Must follow `samplers` and `image_views`. |
| **13** | Drain `image_views` (`vkDestroyImageView`) | **Must precede `swapchains` and `images`** (Vulkan lifetime rule). |
| **14** | Drain `buffer_views` (`vkDestroyBufferView`) | Must precede `buffers`. |
| **15** | Drain `swapchains` (send `UnregisterSurface` over `/run/helios/present.sock` with bounded 250 ms wait, destroy swapchain-owned `VkImage`s + dedicated `VkDeviceMemory` + staging buffers + external FDs, credit `helios-vram-ledger`) | Must follow `framebuffers` (Stage 3) and `image_views` (Stage 13); precedes standalone `images` and `memories`. |
| **16** | Drain standalone `images` (`vkDestroyImage`, skipping swapchain-owned images already freed in Stage 15) | Must precede `memories`. |
| **17** | Drain `buffers` (`vkDestroyBuffer` for materialized buffers; drop deferred descriptors) | Must precede `memories`. |
| **18** | Drain `query_pools` (incl. DRR timestamp pools), `events`, `semaphores` (closing exported FDs), and `fences` | Must precede `vkDestroyDevice`. |
| **19** | Drain `memories` (`vkFreeMemory` for `DEVICE_LOCAL` & fallback allocs, crediting `helios-vram-ledger`) **AND** `vkFreeMemory` on all pre-imported `COHERENT_SHM` super-slabs | **CRITICAL:** Pre-imported `COHERENT_SHM` `vkFreeMemory` MUST complete **BEFORE** unmapping `/dev/shm/helios/<vm-id>.shm` (`VUID-vkFreeMemory-memory-00677`). |
| **20** | Destroy per-queue `VkCommandPool`s (`vkDestroyCommandPool`) | Must precede `vkDestroyDevice`. |
| **21** | Destroy logical `ash::Device` (`vkDestroyDevice`) | Releases host GPU VM-isolated MMU/VA context cleanly. |
| **22** | Release `helios-vram-ledger` session reservation & `munmap` `/dev/shm/helios/<vm-id>.shm` | Zero leaked VRAM, zero leaked FDs, zero dangling host pointers. |

| Stage | CUDA Proxy Resource Teardown (`CudaSessionState::destroy_all`, matching `cuda_dispatcher.rs:273–302`) |
|---:|---|
| **1** | `cuCtxPushCurrent_v2` + `cuCtxSynchronize` *(skipped if `faulted == true`)* |
| **2** | Destroy all `CUevent` (`cuEventDestroy_v2`, incl. DRR timing events) |
| **3** | Destroy all `CUstream` (`cuStreamDestroy_v2`) |
| **4** | Clear `CUfunction` lookup table |
| **5** | Unload all `CUmodule` (`cuModuleUnload`) |
| **6** | Free all `CUdeviceptr` allocations (`cuMemFree_v2`) & credit `helios-vram-ledger` |
| **7** | Pop context (`cuCtxPopCurrent_v2`) & destroy `CUcontext` (`cuCtxDestroy_v2`) |
| **8** | Zero any residual CUDA accounting in `helios-vram-ledger` |

---

## 3. Security Threat Model (Untrusted Guest → Host GPU)

### 3.1 Trust Boundary Definition

```text
  UNTRUSTED DOMAIN (Guest VM)                       TRUSTED DOMAIN (Host)
  ===========================                       =====================
  - Guest OS kernel & apps                          - helios-host supervisor
  - helios-vk-icd / helios-cuda-proxy               - helios-vram-ledger & DRR scheduler
  - All bytes inside /dev/shm/helios/<vm>.shm  ===> - Copy-Before-Validate decoder
  - All bytes over AF_VSOCK / internal TCP          - SPIR-V validator + robustness2 VkDevice
  - SPIR-V bytecode, PTX/CUBIN, handles,            - infinigpu-host encoder & backend control plane
    offsets, lengths, array counts
```

**Core Security Axiom:** A compromised guest VM (including root inside the guest) controls 100% of guest memory, `ivshmem` BAR2 bytes, and `AF_VSOCK` traffic. It can mutate SHM concurrently from another vCPU on every nanosecond while `helios-host` reads it.

### 3.2 Complete Threat Matrix & Mandatory Mitigations

| # | Threat Vector | Attack Scenario | Mandatory Helios Mitigation | Residual Risk / Operational Control |
|---|---|---|---|---|
| **T1** | **SHM TOCTOU / Double-Fetch** | Guest vCPU #2 modifies a packet's `payload_len`, struct count, or arena offset in `ivshmem` *between* host bounds-checking and host deserialization, causing host OOB reads, buffer overflows, or invalid Vulkan structs. | **Strict Copy-Before-Validate Invariant:** `helios-shm` copies the fixed packet header using atomic/volatile copy into host-private stack memory, validates `len <= MAX_PACKET_BYTES` and ring wrap bounds, performs a **single** `memcpy` of the entire packet payload into a host-private `Vec<u8>` / scratch buffer, and **all** parsing, validation, and Vulkan struct construction operate exclusively on the host-private copy. Host code never holds `&[u8]` references into `ivshmem` across validation boundaries. | Eliminated for command/metadata rings. For `COHERENT_SHM` bulk GPU buffers, GPU DMA reads live guest buffer bytes directly (same as PCIe DMA on bare metal); out-of-bounds GPU access is blocked by T2. |
| **T2** | **Malicious SPIR-V OOB VRAM Read/Write & BDA Raw-Pointer Leak (Cross-VM Data Leak)** | Guest submits a shader with out-of-bounds SSBO/UBO/image indexing, unbound descriptor slots, or arbitrary `VK_KHR_buffer_device_address` (`PhysicalStorageBuffer`) pointer arithmetic hoping to read/corrupt another VM's VRAM textures or framebuffers. | 1. **Mandatory `VK_EXT_robustness2`:** Every host `VkDevice` enables `robustBufferAccess = VK_TRUE`, `robustBufferAccess2 = VK_TRUE`, `robustImageAccess2 = VK_TRUE`, and `nullDescriptor = VK_TRUE` (verified supported on RTX A5000, RADV, ANV). Out-of-bounds descriptor buffer/image loads deterministically return `0` (or `(0,0,0,1)`), and OOB stores are discarded.<br>2. **CRITICAL — `VK_KHR_buffer_device_address` (BDA) Isolation Rule:** `robustBufferAccess2` does **NOT** bounds-check `PhysicalStorageBuffer` raw GPU virtual pointers, and multiple in-process `VkDevice`s do **NOT** universally guarantee hardware PPGTT isolation across all host drivers (e.g., `libdrm_amdgpu` DRM-FD deduplication or process-scoped driver pools). Therefore, **Helios MANDATES `--sandbox-mode=process-per-vm` whenever `VK_KHR_buffer_device_address` is exposed to untrusted multi-VM tenants** (ensuring separate OS processes, separate DRM FDs, and hardware-enforced per-process GPU page tables, matching T9 for CUDA). Running `in-process` mode with BDA enabled is strictly restricted to single-tenant or mutually trusted VMs; otherwise BDA must be withheld from untrusted multi-tenant sessions in `in-process` mode.<br>3. **Mandatory SPIR-V Validation:** Every untrusted SPIR-V module is validated before `vkCreateShaderModule` using `spirv-val` (`spirv-tools`) or `naga` (result cached by BLAKE3 hash). Enforce magic `0x07230203`, `len % 4 == 0`, `len <= 16 MiB`, and capability allowlist (reject `Kernel`, `Addresses`, `Int64Atomics` unless advertised; gate `PhysicalStorageBufferAddresses` on the BDA isolation rule above). | On GPUs lacking `robustBufferAccess2`, refuse multi-tenant sharing unless explicitly configured with `--allow-weak-robustness`. |
| **T3** | **Malicious Shader Infinite Loop / GPU Hang (TDR DoS)** | Guest submits `while (true) {}` or an astronomically large `vkCmdDispatch(65535, 65535, 65535)` to wedge the host GPU and freeze sibling VMs. **Note:** `robustBufferAccess2` and SPIR-V validation do *not* solve the halting problem! | 1. **Kernel GPU Preemption & Hangcheck:** Rely on real Linux vendor GPU preemption and kernel watchdog controls — NVIDIA Ampere+ hardware graphics/compute preemption + NVIDIA kernel driver / GSP watchdog timeout, AMD `amdgpu.lockup_timeout`, and Intel `i915.preempt_timeout_ms` / `xe` DRM job timeout.<br>2. **Host Watchdog & `process-per-vm` `SIGKILL`:** Section 2.4 detects stalls at `5,000 ms`, kills only the offending VM's worker process (forcing the kernel driver to immediately abort that process's GPU channels), and recovers.<br>3. **Dispatch Bounds & Quarantine:** Cap `vkCmdDispatch` / `vkCmdDraw` total invocations per single command or split oversized dispatches; quarantine a VM after `3` TDRs in `5 minutes`.<br>4. **Optional Loop-Guard Instrumentation:** `--strict-shader-loop-limit` rewrites SPIR-V back-edges with a max iteration counter for hostile multi-tenant clouds. | A severe physical GPU reset on older hardware without hardware preemption can momentarily glitch sibling VMs; `process-per-vm` + quarantine prevents persistent DoS. |
| **T4** | **Host Vulkan Driver Bug / Compiler Exploit** | Maliciously crafted SPIR-V or descriptor edge case triggers a memory-corruption bug or crash inside proprietary NVIDIA/Mesa/Intel host driver code. | 1. Pre-driver SPIR-V structural validation (`spirv-val` / `naga`) rejects malformed IR before the vendor compiler sees it.<br>2. **`--sandbox-mode=process-per-vm`:** Contains any driver crash/compromise inside a `PR_SET_NO_NEW_PRIVS` + seccomp-bpf + unprivileged worker process with access to *only* that VM's SHM FD and GPU render node. | Always enable `process-per-vm` for untrusted multi-tenant deployments. |
| **T5** | **Cross-VM Pipeline Cache Poisoning** | Malicious VM tries to poison the shared cross-VM `VkPipelineCache` with crafted `pInitialData` to crash or corrupt sibling VMs. | **Strict Separation:** Guest-supplied `pInitialData` in `vkCreatePipelineCache` is **never** ingested into the shared host cache (either ignored or confined strictly to a per-VM unshared memory cache). The shared content-addressed cache stores *only* binaries compiled by the trusted host driver from validated SPIR-V + sanitized pipeline state, keyed by `(vendor_id, device_id, driver_version, pipeline_cache_uuid, blake3(validated_spirv_and_state))`. | Eliminated. |
| **T6** | **Handle Forgery & Cross-VM Object Hijacking** | Guest sends a guessed/forged `u64` handle or raw host pointer in a Vulkan/CUDA command to access or free another VM's buffer, image, or context. | 1. **Per-VM Generational Handle Tables:** Every `HeliosHandle` (`u64` encoding type tag + generation + per-VM ID per Spec 03) is looked up exclusively in *that VM's* `HandleTable`. Unknown handle, wrong type tag, or mismatched generation fails immediately (`VK_ERROR_INVALID_EXTERNAL_HANDLE` / protocol error) without ever dereferencing a host pointer.<br>2. **Zero Raw Host Pointers on Wire:** Host Vulkan handles (`VkBuffer`, `VkDeviceMemory`, etc.) are never sent to the guest. For CUDA, `CUdeviceptr` is validated via `is_range_owned` checked-overflow bounds checks on every `Memcpy`/`Memset` (reusing `cuda_dispatcher.rs:218–234`). | Eliminated for Vulkan & CUDA host RPCs. See T9 for native CUDA kernel pointers. |
| **T7** | **Resource Exhaustion / Zip-Bomb Allocations** | Guest spams millions of tiny objects, 100 GiB `vkAllocateMemory`, 1 GiB SPIR-V blobs, or nested `pNext` chains to OOM `helios-host`. | Hard per-VM caps enforced *before* driver calls (Table 3.3 below), unified `helios-vram-ledger` quota enforcement, bounded per-VM compile queue (`64`), `MAX_CONCURRENT_CONNECTIONS = 128`, pre-auth read timeout `5 s`, and `PRE_AUTH_MAX_PAYLOAD_LEN = 16 KiB`. | Eliminated. |
| **T8** | **Transport Spoofing, Cross-VM SHM Sniffing & Viewer Pivot** | VM A opens VM B's `ivshmem` file, or VM A connects over `AF_VSOCK` claiming `vm_id = B`, or a remote Viewer client tries to inject GPU commands on a guest socket. | 1. **Per-VM SHM Files (`0600`):** `/dev/shm/helios/<vm-id>.shm` created per VM with `0600` permissions (NEVER a shared global `/dev/shm/ivshmem`), opened with `O_NOFOLLOW` + `fstat` regular-file & exact-size verification.<br>2. **`AF_VSOCK` CID-to-VM Pinning:** `VMLifecycle.ts` registers `(vm_id, guest_cid)` with `helios-host`. On `accept4()`, `helios-host` verifies `peer.svm_cid == registered_cid(hello.vm_id)` before accepting auth.<br>3. **HMAC-SHA256 Single-Use `jti` Tickets:** Constant-time secret verification + replay cache (`consumed_jtis`, matching `infinigpu-host/src/server.rs:377–403`), fail-closed if `HELIOS_SECRET` unset.<br>4. **Guest-Only Socket Enforcement:** `ivshmem`, `AF_VSOCK`, and internal guest TCP listeners unconditionally reject `ClientKind::Viewer` (matching `server.rs:2435–2442`). | Eliminated. |
| **T9** | **CUDA Proxy Raw-Pointer Risk** | Unlike Vulkan + `robustBufferAccess2`, compiled CUDA PTX/CUBIN kernels execute arbitrary device pointer arithmetic inside their `CUcontext` virtual address space. | 1. **Opt-In Gate:** CUDA proxy is **disabled by default** (`gpuEnableCuda: false`) and must be explicitly enabled per VM by an operator.<br>2. **Hardware Context VA Isolation:** Each VM gets its own `cuCtxCreate_v2` context (isolated GPU page tables).<br>3. **Mandatory `process-per-vm` Sandbox:** When `gpuEnableCuda == true`, `helios-host` enforces `process-per-vm` worker isolation.<br>4. **Unified Ledger + Bounds Checks:** All CUDA `cuMemAlloc_v2` calls draw from `helios-vram-ledger`, and all host-driven `Memcpy`/`Memset` calls check `is_range_owned`. | Hardware PPGTT protects sibling VMs' VRAM; `process-per-vm` isolates host memory. Recommended only for trusted/authorized compute tenants. |
| **T10** | **`VK_EXT_external_memory_host` Pinning Exhaustion** | Importing SHM slabs pins host RAM pages into the GPU IOMMU/DMA tables; a guest creating thousands of overlapping imports could exhaust pinned host RAM or kernel `vm.max_map_count`. | 1. Protocol SHM range is `64 MiB..=4 GiB` (default `256 MiB`); Infinibay `VMLifecycle.ts` enforces `heliosShmSizeMB` power-of-two in `64..=1024 MiB` (default `256 MiB`).<br>2. `helios-host` imports the VM's `COHERENT_SHM` heap region **once** at `vkCreateDevice` in fixed coarse super-slabs (`super_slab_size = min(64 MiB, largest_pow2 <= coherent_heap_size)`, down to `16 MiB`, max `16` imports per VM) and suballocates guest `VkDeviceMemory` handles inside those slabs (Spec 03) — never calling `vkAllocateMemory` with `VkImportMemoryHostPointerInfoEXT` per small guest allocation!<br>3. Verify `minImportedHostPointerAlignment` alignment and `[offset, offset + size) <= shm_len` with `checked_add`. | Eliminated. |

### 3.3 Mandatory Per-VM Hard Resource Caps

All limits below are canonical across Specs 02, 03, 04, and 05:

| Resource | Hard Limit (Per VM) | Failure Response |
|---|---:|---|
| Max SHM inline packet payload (`MAX_INLINE_PACKET_CAP`) | `256 KiB` (`min(cmd_cap / 4, 262,144)` B) | Drop connection / `ProtocolError` |
| Max SHM Bulk Arena single slice | `<= sub_arena_cap / 2` | Reject packet (`ProtocolError`) |
| Max stream (`AF_VSOCK` / TCP+TLS) packet payload (`MAX_STREAM_PACKET_LEN`) | `16 MiB` (`16,777,216` B) | Drop connection / `ProtocolError` |
| Pre-auth `AuthHello` payload / timeout | `16 KiB` / `5 s` | Immediate disconnect |
| Max single SPIR-V shader binary | `16 MiB` | `VK_ERROR_INVALID_SHADER_NV` / `VK_ERROR_OUT_OF_HOST_MEMORY` |
| Max `vkCmd*` commands per submitted batch | `65,536` | Reject batch (`ProtocolError`) |
| Max `pNext` chain depth in any Vulkan struct | `16` | Reject packet (`ProtocolError`) |
| Max live `VkBuffer` / `VkImage` handles | `131,072` / `65,536` | `VK_ERROR_TOO_MANY_OBJECTS` |
| Max live `VkImageView` / `VkBufferView` handles | `131,072` / `65,536` | `VK_ERROR_TOO_MANY_OBJECTS` |
| Max live host `VkDeviceMemory` allocations (`HostDeviceMemory`) | `min(4,096, maxMemoryAllocationCount)` | `VK_ERROR_TOO_MANY_OBJECTS` |
| Max live guest `COHERENT_SHM` suballocation handles (`ShmSuballocHandles`) | `16,384` (suballocated inside `<= 16` pre-imported super-slabs) | `VK_ERROR_TOO_MANY_OBJECTS` |
| Max live `VkShaderModule` / `VkPipeline` | `65,536` / `65,536` | `VK_ERROR_TOO_MANY_OBJECTS` |
| Max live `VkDescriptorSet` / bindings per layout | `131,072` / `16,384` | `VK_ERROR_TOO_MANY_OBJECTS` |
| Max live `VkFence` / `VkSemaphore` / `VkSwapchainKHR` | `16,384` / `32,768` / `64` | `VK_ERROR_TOO_MANY_OBJECTS` |
| Max live `VkCommandPool` / `VkCommandBuffer` | `512` / `8,192` | `VK_ERROR_TOO_MANY_OBJECTS` |
| Max host-RAM staging / non-device-local memory | `min(2 GiB, vm_ram / 4)` | `VK_ERROR_OUT_OF_HOST_MEMORY` |
| Max concurrent external `helios-host` connections | `128` global | Drop excess connections |

---

## 4. Infinibay & QEMU Integration Specification

### 4.1 Exact QEMU CLI Flags (Linux & Windows Guests)

For every VM with `gpuBackend === 'helios'` (applies identically to **both Linux and Windows** guests):

```bash
# 1. Per-VM Shared Memory Ring + Bulk Arena + COHERENT_SHM PCI BAR2
#    Backing file pre-created by VMLifecycle.ts at /dev/shm/helios/<internalName>.shm (mode 0600, size=256M)
-object memory-backend-file,id=helios-shm0,share=on,mem-path=/dev/shm/helios/<internalName>.shm,size=256M \
-device ivshmem-plain,id=helios0,memdev=helios-shm0

# 2. Per-VM Guest-Only Control, Doorbell & Fallback Transport (when /dev/vhost-vsock is present)
#    CID is uniquely allocated in [3..65535] and pinned to vmId in helios-host
-device vhost-vsock-pci,id=helios-vsock0,guest-cid=<unique_cid>
```

**Why `ivshmem-plain` (and NOT `ivshmem-doorbell` by default)?**
1. `ivshmem-plain` works out-of-the-box with **zero extra QEMU helper daemon** (`ivshmem-server` is not required per VM), eliminating another process lifecycle hazard.
2. On **Windows 10/11 guests**, Red Hat's **already Microsoft WHQL-signed `ivshmem` driver from `virtio-win.iso`** binds directly to `ivshmem-plain` (PCI `1AF4:1110`) and exposes BAR2 to userspace `helios_vk_icd.dll` via `IOCTL_IVSHMEM_REQUEST_MMAP` — giving Windows guests true zero-copy shared memory immediately without custom kernel driver signing (Spec 04).
3. On **Linux guests**, `libhelios_vk_icd.so` maps `/sys/bus/pci/devices/<bdf>/resource2` (via udev rule granting `video`/`render` group access) or `uio_ivshmem` `/dev/uio0`.
4. Wakeup doorbells when a ring transitions from idle (`sleeping = 1`) to active use the lightweight `AF_VSOCK` control socket (a 1-byte doorbell write takes ~8 µs *only on the first packet after 50 µs of idleness*; hot frames stay in the `< 1 µs` spin window with zero syscalls!). Optional `ivshmem-doorbell` support remains cleanly extensible in Spec 02.

**Display Device Simplification:**
- When `gpuBackend === 'helios'`, QEMU does **NOT** need `virtio-vga-gl,venus=on,blob=on,hostmem=4096M` or a per-VM `dbus-daemon` for 3D acceleration!
- Boot/console fallback uses standard `virtio-vga` (2D, `gl=off`, zero BQL/GL stalls on Windows or Linux) bridged for BIOS/login screens, while Helios's Zero-Copy Present hands rendered desktop/app frames straight to `infinigpu-host`.

### 4.2 Docker Compose & Volume Topology (`docker-compose.gpu.yml`)

Following Infinibay's conventions (`AGENTS.md`: containerized services, clean IPC, `pid: "service:backend"` — **no `pid: host`**, **no host `sudo`**, plain `docker compose up -d` / `./dev.sh`):

```yaml
# Additions to docker-compose.gpu.yml (excerpts)

x-helios-volumes: &helios-volumes
  - helios_shm:/dev/shm/helios
  - helios_run:/run/helios
  - helios_cache:/var/cache/helios

services:
  backend:
    devices:
      # Existing /dev/dri, /dev/nvidia*, /dev/vhost-net ...
      - /dev/vhost-vsock:/dev/vhost-vsock   # Enables vhost-vsock-pci for QEMU guests
    volumes:
      # Existing *nvidia-volumes plus:
      - helios_shm:/dev/shm/helios
      - helios_run:/run/helios
    environment:
      HELIOS_ENABLED: "true"
      HELIOS_SHM_DIR: /dev/shm/helios
      HELIOS_SHM_DEFAULT_MB: "256"
      HELIOS_HOST_HTTP_URL: http://127.0.0.1:9454
      HELIOS_VSOCK_PORT: "9455"

  helios-host:
    build:
      context: ./helios
      dockerfile: Dockerfile.host
    image: infinibay-helios-host:latest
    container_name: infinibay-helios-host
    # Share backend's isolated PID & network namespaces (NOT host PID/net!) so:
    # - VMs on backend bridges can reach TCP fallback (:9456) and backend reaches HTTP control (:9454).
    # - SCM_RIGHTS FD passing to infinigpu-host works across /run/helios/present.sock.
    pid: "service:backend"
    network_mode: "service:backend"
    depends_on:
      backend:
        condition: service_started
    devices:
      - /dev/dri:/dev/dri
      - /dev/vhost-vsock:/dev/vhost-vsock
      # Optional NVIDIA devices (mounted via GPU override; AMD/Intel hosts only need /dev/dri)
      - /dev/nvidia0:/dev/nvidia0
      - /dev/nvidia1:/dev/nvidia1
      - /dev/nvidiactl:/dev/nvidiactl
      - /dev/nvidia-modeset:/dev/nvidia-modeset
      - /dev/nvidia-uvm:/dev/nvidia-uvm
      - /dev/nvidia-uvm-tools:/dev/nvidia-uvm-tools
    volumes:
      - ./infinigpu/runtime/nvidia-egl:/usr/local/lib/nvidia-egl:ro
      - /usr/share/vulkan/icd.d/nvidia_icd.json:/usr/share/vulkan/icd.d/nvidia_icd.json:ro
      - helios_shm:/dev/shm/helios
      - helios_run:/run/helios
      - helios_cache:/var/cache/helios
    environment:
      HELIOS_SECRET: ${TOKENKEY}
      HELIOS_HTTP_BIND: "127.0.0.1:9454"
      HELIOS_VSOCK_PORT: "9455"
      # Default TCP fallback binds loopback-only (127.0.0.1:9456). When binding non-loopback
      # (e.g. 0.0.0.0:9456 for bridged guest VMs), TLS 1.3 is MANDATORY (fail-closed per Spec 02 §8).
      HELIOS_TCP_BIND: ${HELIOS_TCP_BIND:-127.0.0.1:9456}
      HELIOS_REQUIRE_TLS: ${HELIOS_REQUIRE_TLS:-true}
      HELIOS_TLS_CERT: ${HELIOS_TLS_CERT:-/run/helios/certs/server.crt}
      HELIOS_TLS_KEY: ${HELIOS_TLS_KEY:-/run/helios/certs/server.key}
      HELIOS_SHM_DIR: /dev/shm/helios
      HELIOS_PRESENT_SOCK: /run/helios/present.sock
      HELIOS_PIPELINE_CACHE_DIR: /var/cache/helios
      HELIOS_SANDBOX_MODE: ${HELIOS_SANDBOX_MODE:-in-process} # or process-per-vm
      LD_LIBRARY_PATH: /usr/local/lib/nvidia-egl
      VK_ICD_FILENAMES: /usr/share/vulkan/icd.d/nvidia_icd.json
      RUST_LOG: ${HELIOS_RUST_LOG:-info}
    restart: unless-stopped

  infinigpu-host:
    # Existing config plus shared /run/helios socket volume for zero-copy present handoff:
    volumes:
      - helios_run:/run/helios
    environment:
      HELIOS_PRESENT_SOCK: /run/helios/present.sock

volumes:
  infinigpu_dbus:
  helios_shm:
    driver: local
    driver_opts:
      type: tmpfs
      device: tmpfs
      o: "size=${HELIOS_SHM_TMPFS_SIZE:-4g},mode=0750"
  helios_run:
  helios_cache:
```

> **Multi-Vendor Docker Compose Note:** On AMD or Intel hosts, a thin `docker-compose.gpu-amd.yml` / `docker-compose.gpu-intel.yml` override omits `/dev/nvidia*` and `nvidia-egl`, passing only `/dev/dri:/dev/dri` + Mesa RADV/ANV ICDs. Zero changes to `helios-host` code are needed.

### 4.3 Zero-Copy Frame Handoff IPC (`helios-host` → `infinigpu-host`)

To deliver frames from `helios-host` directly into `infinigpu-host`'s `ExternalFrameSlot` / NVENC / VAAPI / Vulkan Video pipeline with **zero CPU pixel copies** and **zero per-frame FD-passing syscall overhead**, `infinigpu-host` listens on a Unix domain `SOCK_SEQPACKET` socket at `/run/helios/present.sock` (mode `0660`, verified via `SO_PEERCRED`):

#### Protocol Messages (`#[repr(C)]`, Little-Endian, Zero Implicit Padding, `bytemuck::Pod`-Safe)

All structs below match Spec 04 §2.5 byte-for-byte with explicit padding fields and compile-time size assertions (`RegisterSwapchainImage = 152 B`, `ExtraPlaneLayout = 16 B`, `PresentSlot = 64 B`, `PresentAck = 48 B`, `UnregisterSurface = 24 B`):

```rust
pub const HELIOS_PRESENT_MAGIC: [u8; 4] = *b"HPRS";

// RegisterSwapchainImage::flags bitmask
pub const REG_FLAG_OPAQUE_FD: u16        = 1 << 0; // 0 = DMA_BUF_FD, 1 = OPAQUE_FD
pub const REG_FLAG_HAS_TIMELINE_SEM: u16 = 1 << 1; // SCM_RIGHTS carries [image_fd, timeline_sem_fd]
pub const REG_FLAG_MULTI_PLANE: u16      = 1 << 2; // (plane_count - 1) trailing ExtraPlaneLayout records

// PresentSlot::flags bitmask
pub const PRESENT_FLAG_FORCE_IDR: u16      = 1 << 0;
pub const PRESENT_FLAG_RESIZE_PENDING: u16 = 1 << 1;
pub const PRESENT_FLAG_HAS_SYNC_FD: u16    = 1 << 2; // Optional 1 sync_fd via SCM_RIGHTS (VAAPI)
pub const PRESENT_FLAG_HDR10: u16          = 1 << 3;
```

1. **`RegisterSwapchainImage` (152 bytes, sent once per swapchain image on creation/resize with `SCM_RIGHTS` FDs `[image_fd]` or `[image_fd, timeline_sem_fd]`):**
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy, Debug)]
   pub struct RegisterSwapchainImage {
       pub magic: [u8; 4],           // offset 0:   b"HPRS"
       pub msg_type: u16,            // offset 4:   1 = RegisterSwapchainImage
       pub flags: u16,               // offset 6:   REG_FLAG_* bitmask
       pub vm_id_hash: u64,          // offset 8:   64-bit hash of vm_id
       pub vm_id: [u8; 64],          // offset 16:  NUL-padded UTF-8 VM identifier
       pub surface_id: u64,          // offset 80:  swapchain HeliosHandle (HandleType::Swapchain)
       pub image_index: u32,         // offset 88:  0..7 swapchain slot index
       pub width: u32,               // offset 92:  1..=16384
       pub height: u32,              // offset 96:  1..=16384
       pub vk_format: i32,           // offset 100: e.g. VK_FORMAT_B8G8R8A8_UNORM (44) / _SRGB (50)
       pub drm_fourcc: u32,          // offset 104: e.g. DRM_FORMAT_XRGB8888 (0x34325258)
       pub _pad_fourcc: u32,         // offset 108: explicit 8-byte alignment padding (zeroed)
       pub drm_modifier: u64,        // offset 112: explicit modifier (NEVER DRM_FORMAT_MOD_INVALID for DMA-BUF)
       pub stride: u32,              // offset 120: exact VkSubresourceLayout::rowPitch (plane 0; eliminates NVIDIA 620.85 pitch bug)
       pub plane_count: u8,          // offset 124: 1..=4 (default 1); if > 1, REG_FLAG_MULTI_PLANE set
       pub _pad_stride: [u8; 3],     // offset 125: explicit 8-byte alignment padding (zeroed)
       pub offset: u64,              // offset 128: exact VkSubresourceLayout::offset (plane 0)
       pub allocation_size: u64,     // offset 136: total VkDeviceMemory allocation size
       pub memory_type_index: u32,   // offset 144
       pub gpu_index: u32,           // offset 148: host GPU index
   } // Total: 152 bytes (zero implicit padding; bytemuck::Pod-safe)

   /// Trailing record appended `(plane_count - 1)` times when `REG_FLAG_MULTI_PLANE` is set
   /// (e.g. Intel CCS / AMD DCC auxiliary metadata planes).
   #[repr(C)]
   #[derive(Clone, Copy, Debug)]
   pub struct ExtraPlaneLayout {
       pub offset: u64,              // offset 0:  VkSubresourceLayout::offset for plane p
       pub stride: u32,              // offset 8:  VkSubresourceLayout::rowPitch for plane p
       pub _pad: u32,                // offset 12: explicit padding (zeroed)
   } // Total: 16 bytes (bytemuck::Pod-safe)
   ```
   `infinigpu-host` imports `image_fd` once (via CUDA external memory for NVENC, Vulkan external memory for Vulkan Video, or `vaCreateSurfaces` DMA-BUF import for VAAPI) and imports `timeline_sem_fd` once (`VK_KHR_external_semaphore_fd` / `cuImportExternalSemaphore`).

2. **`PresentSlot` (hot-path per frame, exact 64 bytes = 1 cache line, ZERO FDs on OpaqueFd/VulkanVideo):**
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy, Debug)]
   pub struct PresentSlot {
       pub magic: [u8; 4],            // offset 0:  b"HPRS"
       pub msg_type: u16,             // offset 4:  2 = PresentSlot
       pub flags: u16,                // offset 6:  PRESENT_FLAG_* bitmask
       pub vm_id_hash: u64,           // offset 8
       pub surface_id: u64,           // offset 16
       pub image_index: u32,          // offset 24: 0..image_count
       pub reserved: u32,             // offset 28: zeroed
       pub wait_timeline_value: u64,  // offset 32: render_done_val(k) = 2*k - 1
       pub signal_timeline_value: u64,// offset 40: encode_done_val(k) = 2*k
       pub present_id: u64,           // offset 48: from VkPresentIdKHR (0 if unused)
       pub guest_submit_ns: u64,      // offset 56: monotonic submit timestamp
   } // Total: 64 bytes (zero implicit padding; bytemuck::Pod-safe)
   ```

3. **`PresentAck` (`infinigpu-host` → `helios-host`, exact 48 bytes; translated by `helios-host` into `HostStatusBlock` CL2 + guest `OP_EVT_PRESENT_COMPLETE (0x0903)` pacing event per Spec 01, Spec 02 & Spec 04):**
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy, Debug)]
   pub struct PresentAck {
       pub magic: [u8; 4],            // offset 0:  b"HPRS"
       pub msg_type: u16,             // offset 4:  3 = PresentAck
       pub status: u16,               // offset 6:  0 = Ok, 1 = FallbackToStagingRequired, 2 = SurfaceNotFound
       pub surface_id: u64,           // offset 8
       pub image_index: u32,          // offset 16
       pub encoder_queue_depth: u32,  // offset 20
       pub present_id: u64,           // offset 24
       pub encode_complete_ns: u64,   // offset 32
       pub target_refresh_mhz: u32,   // offset 40: viewer refresh rate (e.g. 60_000, 120_000, 144_000)
       pub reserved: u32,             // offset 44: bit 0 = client_vrr_enabled; bits 1..31 zeroed
   } // Total: 48 bytes (zero implicit padding; bytemuck::Pod-safe)
   ```

4. **`UnregisterSurface` (exact 24 bytes, sent on swapchain destroy, resize, or VM teardown so `infinigpu-host` drains in-flight encodes and closes imported FDs):**
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy, Debug)]
   pub struct UnregisterSurface {
       pub magic: [u8; 4],            // offset 0:  b"HPRS"
       pub msg_type: u16,             // offset 4:  4 = UnregisterSurface
       pub flags: u16,                // offset 6:  zeroed
       pub vm_id_hash: u64,           // offset 8
       pub surface_id: u64,           // offset 16
   } // Total: 24 bytes (zero implicit padding; bytemuck::Pod-safe)
   ```

**Automatic Fallback:** If `infinigpu-host` replies with `status = 1 (FallbackToStagingRequired)` on `RegisterSwapchainImage` (e.g., unsupported modifier/format on an older driver), `helios-host` transparently switches that surface to tight-stride staging readback and pushes BGRA frames into `ExternalFrameSlot` (Spec 04) without dropping the VM session.

### 4.4 `core/src/core/VMLifecycle.ts` & `QemuCommandBuilder.ts` Integration Plan

#### New Configuration Fields (`core/src/types/lifecycle.types.ts`)
```typescript
export type GpuBackend = 'helios' | 'venus' | 'none'

// Additions to VMCreateConfig & persisted MachineConfiguration:
gpuBackend?: GpuBackend            // default: 'helios' when HELIOS_ENABLED=true && gpuMode==='shared'
heliosShmSizeMB?: number           // default: 256 (validated power-of-two in [64, 1024])
heliosVsockCid?: number            // unique CID in [3, 65535]
heliosVramMinMB?: number           // default: 2048 (min 512)
heliosVramMaxMB?: number           // default: 8192 (>= min)
gpuEnableCuda?: boolean            // default: false (opt-in per VM)
```

#### New `QemuCommandBuilder` Methods (`core/src/core/QemuCommandBuilder.ts`)
All inputs pass through existing `assertSafePath` / `assertSafeOptionValue` guards:
- `addHeliosIvshmem(shmPath: string, sizeMB: number): this`
  - Confines `shmPath` to `HELIOS_SHM_DIR` (`/dev/shm/helios/`), verifies `sizeMB` is an integer power-of-two in `64..=1024`, and appends:
    `['-object', \`memory-backend-file,id=helios-shm0,share=on,mem-path=${shmPath},size=${sizeMB}M\`, '-device', 'ivshmem-plain,id=helios0,memdev=helios-shm0']`.
- `addHeliosVsock(guestCid: number): this`
  - Validates integer `guestCid` in `3..=65535` and `fs.existsSync('/dev/vhost-vsock')`, and appends:
    `['-device', \`vhost-vsock-pci,id=helios-vsock0,guest-cid=${guestCid}\`]`.

#### Exact Lifecycle Hooks in `core/src/core/VMLifecycle.ts`

1. **`CleanupResources` Extension:** Add `heliosShmPath?: string` and `heliosRegisteredVmId?: string` so any partial failure in `create()` or `start()` deterministically unregisters from `helios-host` and unlinks the `/dev/shm/helios/` file (preventing tmpfs leaks).
2. **Pre-Spawn Provisioning (in `create()` and `start()` before `qemuProcess.start()`):**
   - Resolve `useHelios = (config.displayType === 'infinigpu' || config.gpuMode === 'shared') && (config.gpuBackend ?? (process.env.HELIOS_ENABLED === 'true' ? 'helios' : 'venus')) === 'helios'`.
   - When `useHelios` is `true` (works for **both Linux and Windows** — remove the `!isWindowsGuest` restriction that was necessary for Venus at `VMLifecycle.ts:2610`!):
     1. Allocate a unique `guestCid` (persisted on machine config or leased via a process-wide `KeyedMutex` allocator checking active DB rows).
     2. Create `/dev/shm/helios/${config.internalName}.shm` with `fs.openSync(shmPath, O_RDWR | O_CREAT | O_NOFOLLOW, 0o600)` and `fs.ftruncateSync(fd, sizeMB * 1024 * 1024)`. (If `runAsUser` is set for QEMU `-runas`, `chown` to the shared `helios` group with `0o660`.)
     3. Call `POST ${HELIOS_HOST_HTTP_URL}/v1/vms/${vmId}/register` with header `X-Helios-Secret` and JSON body:
        ```json
        {
          "vm_id": "<vmId>",
          "internal_name": "<internalName>",
          "shm_path": "/dev/shm/helios/<internalName>.shm",
          "shm_size_bytes": 268435456,
          "vsock_cid": 42,
          "gpu_index": 0,
          "vram_min_mb": 2048,
          "vram_max_mb": 8192,
          "service_class": "interactive",
          "enable_cuda": false
        }
        ```
     4. Call `builder.addHeliosIvshmem(shmPath, sizeMB)` and (if `/dev/vhost-vsock` exists) `builder.addHeliosVsock(guestCid)`.
     5. Keep `useVenusSharedMem = false` when `useHelios = true`, avoiding `virtio-vga-gl` / `virglrenderer` BQL stalls completely.
3. **Teardown (`stop()`, `delete()`, `cleanup()`, and `EventHandler` unexpected-exit reaper):**
   - Call `DELETE ${HELIOS_HOST_HTTP_URL}/v1/vms/${vmId}` (best-effort with 2 s timeout; `helios-host` immediately destroys GPU contexts and frees VRAM ledger entries).
   - Unlink `/dev/shm/helios/${internalName}.shm` after QEMU process exit (so QEMU doesn't hold an open unlinked tmpfs inode silently consuming RAM).
4. **Live Elastic VRAM Policy Updates:**
   - Forward operator VRAM changes from backend API to `POST ${HELIOS_HOST_HTTP_URL}/v1/vms/${vmId}/vram-policy` (`{ vram_min_mb, vram_max_mb }`), mirroring `infinigpu-host`'s existing `/vm/:vm_id/vram-policy` contract (`server.rs:254–267`).

#### `helios-host` Control-Plane HTTP API Summary (`127.0.0.1:9454`)

| Endpoint | Method | Purpose | Auth |
|---|---|---|---|
| `/v1/health` | `GET` | Liveness, GPU count, VRAM totals (`usable`, `reserved_min`, `allocated_current`, `burst_free`) | Loopback / `X-Helios-Secret` |
| `/v1/telemetry` | `GET` | Per-GPU stats, per-VM VRAM (Vulkan/CUDA/Host), DRR GPU ms/s, TDR counts, pipeline cache hit rate | Loopback / `X-Helios-Secret` |
| `/v1/vms/:vm_id/register` | `POST` | Register VM SHM path, vsock CID, VRAM policy, service class, CUDA opt-in; admit against VRAM floors | Loopback / `X-Helios-Secret` |
| `/v1/vms/:vm_id` | `DELETE` | Immediately tear down VM session, release VRAM ledger, close SHM mapping | Loopback / `X-Helios-Secret` |
| `/v1/vms/:vm_id/vram-policy` | `POST` | Live-update `vram_min_mb` / `vram_max_mb` and trigger cooperative reclaim if shrunk | Loopback / `X-Helios-Secret` |

---

## 5. Phased Implementation Roadmap & `helios-bench` Verification Suite

All phases target zero compiler warnings (`RUSTFLAGS="-D warnings"`), zero FFI panics, strict `// SAFETY:` documentation on every `unsafe` block, and automated verification in CI + on the live dual-RTX A5000 host.

### Phase 1: Transport & Binary Protocol Foundation (`helios-shm`, `helios-proto`, `helios-bench`)
**Goal:** Build and cryptographically/concurrently harden the lock-free SHM ring, bulk arena, binary codec, and fallback stream transport before touching Vulkan.

- **Deliverables:**
  1. `helios-shm`: `#[repr(C)]` cache-line-separated SPSC command & completion rings (`b"HLOS"`), `Acquire`/`Release` memory ordering, wrap-around sentinel, multi-stripe ring topology, bulk data arena allocator, adaptive spin-then-sleep doorbell, and strict Copy-Before-Validate reader.
  2. `helios-proto`: Zero-copy little-endian binary codec for control/auth (`AuthHello`/`AuthAck`, `VramPressureEvent`, `AsyncError`), Vulkan 1.3 command opcodes, CUDA proxy opcodes, and wire-compatible `AF_VSOCK` / TCP+TLS framing.
  3. `helios-bench` (Part 1): `ring-latency`, `ring-throughput`, `arena-bandwidth`, `codec-throughput`, and `security-toctou` adversarial mutation test harness.
  4. Tests: `loom` concurrency proofs for SPSC wrap-around/empty/full races, `proptest` round-trip codec property tests, and 1M-iteration fuzz corpus against packet decoder.
- **Hard Acceptance Criteria:**
  - Async SPSC enqueue latency: **p50 `< 1.0 µs`**, **p99 `< 2.0 µs`**; sync ping-pong round-trip latency (host↔guest loopback over `/dev/shm`): **p50 `< 2.5 µs`**, **p99 `< 6.0 µs`** (matching Spec 01 targets).
  - Sustained small-packet throughput: **`> 2.5M pkts/sec`** (1 queue stripe), **`> 12M pkts/sec`** (8 queue stripes).
  - Bulk arena zero-copy bandwidth: **`> 15 GB/s`** (RAM-bandwidth limited).
  - Idle CPU usage after `50 ms` quiet window: **`< 0.1%`** (`0.0%` steady-state idle).
  - Security: `0` panics / `0` OOB reads across `1,000,000` fuzzed packets and concurrent TOCTOU flipper stress test.

### Phase 2: Out-of-Process Host Runtime, Scheduler & VRAM Governance (`helios-host`)
**Goal:** Complete the multi-threaded `helios-host` daemon and prove multi-VM isolation, VRAM elasticity, DRR fairness, and zero-copy host memory import on the live RTX A5000 GPUs.

- **Deliverables:**
  1. `helios-host` core: Control/Auth HTTP+VSOCK+TCP reactor, per-VM ring workers, isolated `ash::Device` per VM, and `--sandbox-mode=process-per-vm` worker spawner with `PR_SET_NO_NEW_PRIVS` + seccomp-bpf + `pidfd` monitoring.
  2. Vulkan 1.3 async replay dispatcher (Spec 03): Generational handle table, `VK_EXT_robustness2` enforcement, SPIR-V validation (`spirv-val`/`naga`), `VK_EXT_external_memory_host` SHM slab importer (`4096`-byte aligned), and content-addressed cross-VM pipeline cache.
  3. `helios-vram-ledger` + `VramPressureEvent` cooperative reclaim loop + unified CUDA proxy (`cuda_dispatcher` migrated into unified ledger).
  4. Timestamp-guided DRR GPU scheduler (`vkCmdWriteTimestamp2`) + TDR watchdog (`VK_EXT_device_fault` diagnostics + deterministic reverse-order teardown).
  5. `helios-bench` (Part 2): `vk-drawcalls`, `vk-compute`, `zero-copy-mem`, `multi-vm-fairness`, `tdr-fault-injection`.
- **Hard Acceptance Criteria (Verified on Live RTX A5000):**
  - `VK_EXT_external_memory_host` imports `/dev/shm/helios/*.shm` slabs cleanly on RTX A5000 (`4096` B alignment) and executes GPU compute + graphics read/write with `0` staging copies.
  - `helios-vram-ledger`: Unified Vulkan + CUDA quota enforced accurately to the byte; burst donor reclaims within **`< 200 ms`** when sibling requests guaranteed `min_bytes`.
  - DRR Fairness: While VM-B saturates 100% of RTX A5000 compute with heavy `BatchCompute` dispatches, VM-A (`Interactive`) maintains **`≥ 55 FPS`** (on a 60 FPS target) with **p99 present latency `< 8 ms`**.
  - Fault Isolation: Injecting an infinite-loop SPIR-V shader (or `SIGKILL`ing worker) in VM-B triggers TDR detection (`≤ 5.5 s`), captures `VK_EXT_device_fault` telemetry, isolates failure to VM-B, and causes **`0` dropped frames and `0` errors** in sibling VM-A.
  - Leak Test: **`0` leaked VRAM bytes and `0` leaked Vulkan/CUDA handles** across 100 rapid connect/allocate/disconnect cycles.

### Phase 3: Cross-OS Guest Vulkan 1.3 ICD (`helios-vk-icd` Linux & Windows)
**Goal:** Ship production-grade guest Vulkan 1.3 ICDs for both Linux and Windows with client-side handles, fire-and-forget batching, `COHERENT_SHM`, and live VM tests.

- **Deliverables:**
  1. `helios-vk-icd` shared core: Client-side generational handle allocator, pure-local command recording + async fire-and-forget submission, deferred error propagation, `COHERENT_SHM` buddy/slab allocator + automatic dirty-page fallback (Spec 03).
  2. Linux ICD (`libhelios_vk_icd.so` + `helios_icd.x86_64.json`): `ivshmem` PCI BAR2 / UIO + `AF_VSOCK` + TCP fallback; Wayland, XCB, and Headless WSI (Spec 04).
  3. Windows ICD (`helios_vk_icd.dll` + registry manifest): `virtio-win` signed `ivshmem` driver `IOCTL_IVSHMEM_REQUEST_MMAP` + TCP/vsock fallback; Win32 `VK_KHR_win32_surface` WSI (Spec 04).
  4. `helios-cuda-proxy` (`libcuda.so.1` / `nvcuda.dll` shim, `helios-proto` opcode range `0x0A00..0x0AFF`) wired to `helios-host` unified ledger over the same transport (Phase 3/5+ opt-in compute track).
- **Hard Acceptance Criteria (Verified in Real Ubuntu 24.04 & Windows 11 VMs on RTX A5000):**
  - `vulkaninfo`, `vkcube`, Vulkan compute matrix-multiply, and Vulkan 1.3 dynamic-rendering + timeline-semaphore test suite pass inside **both** Ubuntu 24.04 and Windows 11 guests.
  - `0` panics across every `extern "C"` / `extern "system"` FFI entry point (verified via ABI audit + panic-injection tests).
  - Guest-to-host async draw-call submission latency: **`< 2.0 µs`** (vs `50–200 µs` on Mesa Venus).
  - `COHERENT_SHM` `vkMapMemory` write-to-GPU overhead: **`< 5%`** vs native host `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | HOST_COHERENT_BIT`.

### Phase 4: Zero-Copy Present, DirectX/OpenGL Stack, Infinibay Integration & Head-to-Head Benchmarks
**Goal:** Complete end-to-end zero-copy streaming into `infinigpu-host`, full DirectX 9–12 & OpenGL 4.6 guest support, seamless Infinibay `VMLifecycle.ts` integration, and publish reproducible comparative benchmarks vs Mesa Venus and native RTX A5000.

- **Deliverables:**
  1. Zero-Copy Present IPC (`/run/helios/present.sock` `RegisterSwapchainImage` / `PresentSlot` / `PresentAck`) integrated between `helios-host` and `infinigpu-host` (NVENC via CUDA external memory/semaphore interop on NVIDIA; VAAPI/Vulkan Video DMA-BUF on AMD/Intel; automatic tight-stride fallback).
  2. `VMLifecycle.ts`, `QemuCommandBuilder.ts`, and `docker-compose.gpu.yml` integration (Section 4) with clean `./dev.sh` workflow.
  3. 1-Click Guest Provisioning (`install-helios-guest.sh` with Mesa Zink OpenGL 4.6 on Linux; `install-helios-guest.ps1` with `virtio-win` `ivshmem` + DXVK + VKD3D-Proton + Zink/ANGLE on Windows, per Spec 04).
  4. `helios-bench` (Part 3): `present-pipeline` and `compare-venus` automated benchmark suite generating structured JSON + Markdown comparison tables.
- **Hard Acceptance Criteria (End-to-End Visual & Performance Verification):**
  - **Zero-Copy Streaming:** Verified live rendered video output at **1080p@120fps** and **4K@60fps** on RTX A5000 with **`0` CPU pixel copies** and **`< 12 ms`** present-to-encoded-packet latency (visual verification of correct orientation, color, and stride — immune to NVIDIA `620.85` pitch bug).
  - **Full API Coverage:** Verified working workloads inside VMs for **Vulkan 1.3** (Linux + Windows), **DirectX 11** via DXVK (Windows), **DirectX 12** via VKD3D-Proton (Windows), **OpenGL 4.6** via Zink (Linux + Windows), and **CUDA** compute (opt-in Linux VM).
  - **Head-to-Head vs Mesa Venus & Native RTX A5000:**
    - Command submission latency: **`≥ 10×` faster** than Mesa Venus (`< 2 µs` vs `50–200 µs`).
    - High-draw-call CPU-bound frame rate (10,000 draws/frame): **`≥ 5×` higher FPS** than Mesa Venus.
    - GPU-bound compute/rendering throughput: **`≥ 85–95%` of native host RTX A5000**.
  - **Multi-VM Soak Reliability:** 4 concurrent VMs (2 Windows 11 + 2 Ubuntu 24.04) running mixed 3D/DX/GL/compute workloads for 24 hours with **`0` QEMU main-loop hangs**, **`0` host crashes**, and **`0` VRAM leaks**.

---

### 5.1 `helios-bench` Verification Suite CLI & Metrics Contract

`helios-bench` is a single standalone Rust binary built for both Linux and Windows guests (plus host-only mode for CI) that emits deterministic JSON reports (`--json <path>`) for automated regression gating:

| Subcommand | Layer Tested | Key Measured Metrics | Target Gate |
|---|---|---|---|
| `helios-bench ring-latency` | `helios-shm` | Async enqueue & sync ping-pong p50 / p95 / p99 / p99.9 (µs), idle CPU % | Enqueue p99 `< 2.0 µs`, RTT p50 `< 2.5 µs` / p99 `< 6.0 µs`, idle `0.0%` |
| `helios-bench ring-throughput` | `helios-shm` + `helios-proto` | 1-stripe & 8-stripe pkts/sec | `> 2.5M` (1Q) / `> 12M` (8Q) pkts/sec |
| `helios-bench arena-bandwidth` | `helios-shm` bulk arena | Sustained read/write GB/s (4 KiB → 16 MiB blocks) | `> 15 GB/s` (≥ 1 MiB) |
| `helios-bench vk-drawcalls` | Full ICD → `helios-host` | 1k / 10k / 50k draw calls/frame FPS & submit CPU µs | `< 2 µs`/cmd, `≥ 5×` Venus |
| `helios-bench vk-compute` | Full ICD → `helios-host` | Matrix multiply / bandwidth GFLOP/s & GB/s vs native | `≥ 90%` native RTX A5000 |
| `helios-bench zero-copy-mem` | `VK_EXT_external_memory_host` | `vkMapMemory` write → GPU shader read latency & throughput | `< 5%` overhead vs native |
| `helios-bench present-pipeline` | `helios-host` → `infinigpu-host` | 1080p@120 / 4K@60 FPS, p99 encode latency, CPU copy count | `0` CPU copies, `< 12 ms` |
| `helios-bench multi-vm-fairness` | DRR scheduler + VRAM ledger | Interactive VM FPS under noisy neighbor; reclaim time (ms) | `≥ 55 FPS`, reclaim `< 200 ms` |
| `helios-bench tdr-fault-injection` | Watchdog + sandbox | Fault detection time, sibling impact, leak delta | `≤ 5.5 s`, `0` sibling errors, `0` leaks |
| `helios-bench security-toctou` | Decoder + validator | Concurrent SHM bit-flip & malformed SPIR-V fuzz survival | `0` panics, `0` host OOB |
| `helios-bench compare-venus` | End-to-end comparative | Side-by-side matrix: Native vs Helios vs Mesa Venus | `≥ 10×` latency win vs Venus |
