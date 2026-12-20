# Helios Specification 01: System Architecture & Mesa Venus / `virglrenderer` Comparison

- **Status:** Draft for Phase 1 Architecture Sign-Off
- **Owner:** Lead Systems & Transport Architect (`arch-transport`)
- **Repository:** `/home/andres/Proyects/Infinibay/helios/` (standalone, AGPL-3.0-or-later)
- **Cross-References:**
  - [Spec 02 — SHM Ring & Wire Protocol](./02-shm-ring-and-wire-protocol.md)
  - [Spec 03 — Async Vulkan 1.3 & Zero-Copy Memory](./03-async-vulkan-and-zero-copy-memory.md)
  - [Spec 04 — WSI, Windows DirectX & Zero-Copy Present](./04-wsi-windows-dx-and-zero-copy-present.md)
  - [Spec 05 — Host Scheduler, Security & Implementation Roadmap](./05-host-scheduler-security-and-roadmap.md)

---

## 1. Executive Summary & Design Thesis

**Helios** is a clean-slate, out-of-process paravirtualized GPU stack written in Rust for KVM/QEMU hypervisors (first integrated with **Infinibay**, designed to remain cleanly reusable by any virtualization platform). Its primary objective is to deliver **10–100x lower submission latency**, **multi-threaded throughput scaling**, **zero-copy guest memory and display encoding**, **strict multi-VM fault and VRAM isolation**, and **first-class Windows + Linux guest support** across **NVIDIA, AMD, and Intel** host GPUs.

Helios replaces two legacy approaches that proved structurally inadequate in Infinibay production testing:

1. **QEMU in-process `virtio-vga-gl` + `virglrenderer` + Mesa Venus:** Tightly coupled to QEMU's main event loop, Linux-guest-only, vulnerable to vendor driver aborts (`SIGABRT` on NVIDIA 620.x), devoid of multi-VM VRAM/compute governance, and bottlenecked by single-queue kernel virtqueue serialization and VM-exit kicks.
2. **Infinibay v1 `infinigpu-vk-icd` synchronous RPC:** Validated the out-of-process Vulkan-over-wire model and cross-OS ICD feasibility (Linux Wayland/XCB + Windows Win32 + `AF_VSOCK`/TCP+TLS), but serialized every Vulkan call through a single global `Mutex` and synchronous request-response round-trip, paid `FNV-1a` dirty-page hashing + `FlushMemory`/`InvalidateMemory` copies for mapped memory, and performed CPU pixel readback on present.

Helios combines the **out-of-process isolation and OS portability** proven by Infinibay's v1 ICD with **sub-2 µs lock-free shared-memory ring transport**, **client-side generational handle allocation**, **`VK_EXT_external_memory_host` zero-copy coherent memory**, **per-thread ring striping**, and **zero-copy `VkImage` + timeline semaphore present directly into hardware video encoders**.

---

## 2. End-to-End System Architecture

### 2.1 High-Level Data & Control Plane Diagram (Mermaid)

```mermaid
flowchart TB
    subgraph Guest["Guest VM (Linux or Windows 10/11 — Untrusted Boundary)"]
        direction TB
        Apps["Applications & Games<br/>Vulkan 1.3+ | OpenGL 4.6 | DirectX 9/10/11/12 | Compute"]
        Translators["API Translation Layers<br/>DXVK (D3D8/9/10/11) | VKD3D-Proton (D3D12)<br/>Zink / ANGLE (OpenGL / WebGL)"]
        ICD["helios-vk-icd<br/>(libhelios_vk_icd.so / helios_vk_icd.dll)<br/>• Client-Side Generational u64 Handles<br/>• Local Zero-RTT Command Buffer Recorder<br/>• Per-Thread Lock-Free Ring Striping (N Queues)<br/>• COHERENT_SHM Buddy/Slab Allocator<br/>• WSI (Wayland / XCB / Win32 / DirectStream)"]
        CudaProxy["helios-cuda-proxy (Roadmap)<br/>(libcuda.so / nvcuda.dll)"]

        Apps --> Translators --> ICD
        Apps --> ICD
        Apps -.-> CudaProxy
    end

    subgraph Transport["Zero-Copy & Fallback Transport Layer (helios-shm + helios-proto)"]
        direction LR
        SHM["Primary: Lock-Free Shared Memory<br/>ivshmem-plain (Linux UIO/PCI BAR2, Windows signed virtio-win ivshmem)<br/>or vhost-user-shm<br/>• N × SPSC Command Rings (Guest → Host)<br/>• N × SPSC Completion Rings (Host → Guest)<br/>• Bulk Data Arena (SPIR-V, Staging, Cmd Batches)<br/>• COHERENT_SHM Heap (Page-Aligned Slabs)<br/>• Adaptive Spin-Then-Sleep Doorbell (eventfd / MSI-X / futex / poll)"]
        Fallback["Automatic Wire-Compatible Fallback<br/>1. AF_VSOCK (Zero-Network Host-Guest Stream)<br/>2. TCP + TLS 1.3 (WAN / Container / Fallback)<br/>Identical 32-byte HeliosPacketHeader Framing"]
    end

    subgraph Host["Out-of-Process helios-host Daemon (Decoupled from QEMU Main Loop)"]
        direction TB
        Auth["Control & Auth Reactor<br/>• Per-VM Socket/SHM Permissions & VSOCK CID Binding<br/>• HMAC Single-Use jti Ticket Validation<br/>• Strict Rejection of Viewer Clients"]
        Workers["Per-VM Isolated Dispatchers (or Process-per-VM Sandbox)<br/>• Dedicated Ring-Poll / Decode Workers<br/>• Copy-Before-Validate TOCTOU Guard<br/>• Per-VM Handle Table + Reverse-Order Teardown<br/>• SPIR-V Validation + VK_EXT_robustness2"]
        Engine["Host Vulkan 1.3+ Execution Core (Vendor-Neutral)<br/>• VK_EXT_external_memory_host Coherent SHM Importer<br/>• Cross-VM Content-Addressed SPIR-V & VkPipelineCache<br/>• helios-vram-ledger (Unified Vulkan + CUDA Elastic Quotas)<br/>• DRR GPU Timestamp Fair Scheduler (vkCmdWriteTimestamp2)"]
        GPU["Physical Host GPU(s)<br/>NVIDIA | AMD | Intel<br/>(Standard Vulkan 1.3 + Vendor Fast-Path Traits)"]

        Auth --> Workers --> Engine --> GPU
    end

    subgraph Stream["Zero-Copy Present & Display Streaming (infinigpu-host)"]
        direction TB
        PresentIPC["Zero-Copy Present Handoff IPC<br/>• Host Swapchain VkImage (VK_KHR_external_memory_fd)<br/>• Explicit VkSubresourceLayout + DRM_FORMAT_MOD_*<br/>• Timeline Semaphore (VK_KHR_external_semaphore_fd)<br/>• PresentComplete Pacing Feedback → Guest"]
        Encoders["Hardware Video Encoders (Zero CPU Copies)<br/>• NVIDIA: CUDA External Memory/Semaphore → NVENC<br/>• Cross-Vendor: Vulkan Video (H.264 / HEVC / AV1)<br/>• AMD / Intel: VAAPI DMA-BUF Import<br/>• Fallback: HOST_CACHED Staging → SW Encode"]
        Client["infinigpu-client Viewer<br/>(60 / 120 / 144 / 240 Hz VRR/VSync)"]

        PresentIPC --> Encoders --> Client
    end

    ICD ==>|"Hot Path (<2 µs)"| SHM
    ICD -.->|"Auto Fallback"| Fallback
    CudaProxy -.-> SHM
    SHM ==>|"Copy-Out-Before-Validate"| Workers
    Fallback -.-> Auth
    Engine ==>|"Opaque FD / DMA-BUF + Sync"| PresentIPC
    PresentIPC -.->|"VSync / Queue Depth"| Workers
```

### 2.2 Detailed Memory & Control Topology (ASCII)

```text
+======================================================================================+
|                           GUEST VM (Linux or Windows 10/11)                          |
|                                                                                      |
|  [App Thread 0]    [App Thread 1]    ...    [App Thread K]     [CUDA App (Future)]   |
|        |                 |                         |                    |            |
|        +-----------------+------------+------------+                    |            |
|                                       v                                 v            |
|  +----------------------------------------------------+   +-----------------------+  |
|  |  helios-vk-icd (DXVK / VKD3D-Proton / Zink / Vk)   |   |  helios-cuda-proxy    |  |
|  |  - Local Command Recorder (0 RTT for vkCmd*)       |   |  (shares SHM + VRAM   |  |
|  |  - Generational Handle Allocator (u64)             |   |   ledger via proto)   |  |
|  |  - Thread-Local -> Ring Q_i = hash(tid) % N        |   +-----------+-----------+  |
|  |  - Buddy/Slab Allocator over COHERENT_SHM Heap     |               |              |
|  +----------+-----------------------------+-----------+               |              |
+=============|=============================|===========================|==============+
              | (1) Lock-Free SPSC Rings    | (2) Direct Load/Store     |
              |     + Bulk Arena            |     (vkMapMemory ptr)     |
              v                             v                           v
+======================================================================================+
|             SHARED MEMORY REGION (ivshmem-plain BAR2 / vhost-user / tmpfs)           |
|  [0x0000] ShmSuperblock (4 KiB: "HLOS", version, features, N queues, offsets)        |
|  [0x1000] HostStatusBlock (4 KiB: health, VRAM telemetry, pacing, 480 sync_slots)    |
|  [0x2000] QueuePairControl[0..N] (512 B each: 64 B cache-line isolated head/tail)    |
|  [rings ] N × CmdRing (2 MiB ea, G->H) + N × CompRing (256 KiB ea, H->G)             |
|  [arena ] Bulk Data Arena (20 KiB hdr + 16 MiB+ G2H/H2G circular arenas)             |
|  [heap  ] COHERENT_SHM Heap (228 MiB in 256 MiB default SHM; 4 KiB/2 MiB slabs)      |
|                                                                                      |
|  Fallback path (when SHM unavailable): AF_VSOCK -> TCP+TLS (identical 32 B headers)  |
+=======================================|==============================================+
                                        |  QEMU is COMPLETELY OFF THE DATA PATH!
                                        |  (QEMU only exposes PCI BAR2 memory-backend-file;
                                        |   zero virtio-vga-gl / virglrenderer / BQL locks)
                                        v
+======================================================================================+
|                        HOST: helios-host (Out-of-Process Daemon)                     |
|                                                                                      |
|  [Control/Auth Reactor]  <-- Per-VM SHM fd / VSOCK CID / HMAC jti ticket             |
|                                                                                      |
|  +-----------------------+   +-----------------------+                               |
|  | VM Session A          |   | VM Session B          |   (Optional: Process-per-VM   |
|  | • Ring Poll Workers   |   | • Ring Poll Workers   |    sandbox via fork/exec for  |
|  | • Copy-Before-Validate|   | • Copy-Before-Validate|    hard VK_ERROR_DEVICE_LOST  |
|  | • Isolated VkDevice   |   | • Isolated VkDevice   |    & driver-crash isolation)  |
|  | • Handle Table        |   | • Handle Table        |                               |
|  +-----------+-----------+   +-----------+-----------+                               |
|              |                           |                                           |
|              +-------------+-------------+                                           |
|                            v                                                         |
|  +--------------------------------------------------------------------------------+  |
|  | Shared Host Services (Multi-Vendor: NVIDIA / AMD / Intel)                      |  |
|  | • helios-vram-ledger (Per-VM Soft/Hard Budgets + VramPressureEvent Reclaim)    |  |
|  | • DRR GPU Scheduler (vkCmdWriteTimestamp2 execution accounting & pacing)       |  |
|  | • Content-Addressed SPIR-V & VkPipelineCache Store (BLAKE3-keyed, validated)   |  |
|  | • VK_EXT_external_memory_host Importer (Zero-copy host GPU access to SHM heap) |  |
|  +---------------------------------------+----------------------------------------+  |
+==========================================|===========================================+
                                           | Zero-Copy Present IPC (Unix SCM_RIGHTS):
                                           | Opaque/DMA-BUF FD + VkSubresourceLayout +
                                           | DRM_FORMAT_MOD_* + Timeline Semaphore FD
                                           v
+======================================================================================+
|                        HOST: infinigpu-host (Video Encoder & Streamer)               |
|  [NVIDIA: CUDA ExtMem -> NVENC] | [Vulkan Video] | [AMD/Intel: VAAPI] | [SW Fallback]|
+======================================================================================+
```

---

## 3. Brutally Honest Audit of Mesa Venus / `virglrenderer` (and Infinibay v1) Limitations

Every design choice in Helios exists to eliminate a concrete, measured failure mode observed either in upstream Mesa Venus / `virglrenderer` or in Infinibay's own v1 production deployment.

### 3.1 Real-World Infinibay Findings

1. **NVIDIA Venus `SIGABRT` Crash in QEMU:**
   - **Observed failure:** On QEMU 10 + `libvirglrenderer` 1.1 + NVIDIA driver 620.x, enabling `-device virtio-vga-gl,venus=on,blob=on` aborts the entire QEMU hypervisor process with `SIGABRT` the moment a guest initializes Vulkan (`INFINIGPU_VENUS_ENABLED` had to be forced `"false"` on NVIDIA hosts).
   - **Root cause:** `virglrenderer` executes vendor ICD/EGL/Vulkan driver code **in-process inside QEMU** and relies on implicit GBM/EGL/DMA-BUF assumptions tailored primarily to Mesa host drivers (AMD RADV / Intel ANV), not proprietary NVIDIA Vulkan/EGL stacks.
   - **Helios mechanism:** `helios-host` runs completely **out-of-process** (with optional process-per-VM sandboxing). Even a catastrophic host GPU driver crash or `VK_ERROR_DEVICE_LOST` is isolated to the affected VM's worker process and can **never** crash QEMU or sibling VMs.

2. **NVIDIA `620.85` Linear DMA-BUF Pitch/Stride Skew Bug:**
   - **Observed failure:** Importing `virtio-vga-gl` linear DMA-BUF scanouts on NVIDIA 620.85 via `EGL_DMA_BUF_PLANE0_PITCH_EXT` produced diagonal shearing/stride corruption at arbitrary non-power-of-two window sizes (notably `500x500`), because implicit pitch assumptions diverged from the GPU's actual row alignment.
   - **Helios mechanism:** Helios never relies on implicit EGL linear pitch heuristics. Host swapchain images are created natively via Vulkan with explicit `VK_EXT_image_drm_format_modifier` (`DRM_FORMAT_MOD_*` negotiation) or `VK_KHR_external_memory_fd` opaque FDs + exact `vkGetImageSubresourceLayout` row pitch metadata handed explicitly to `infinigpu-host` (see Spec 04).

3. **QEMU Main-Loop `graphic_hw_gl_block` Hangs on Windows `virtio-vga-gl`:**
   - **Observed failure:** On Windows guests attached to `virtio-vga-gl` (`-display dbus,gl=on`), synchronous GL/DMA-BUF display callbacks block inside QEMU's main event loop (`graphic_hw_gl_block`), wedging input delivery, QMP/D-Bus responsiveness, and frame updates whenever the host GPU stalls or the guest changes display modes.
   - **Helios mechanism:** QEMU is removed entirely from the 3D/compute command and present hot path. QEMU merely attaches a passive `ivshmem-plain` PCI BAR2 backed by a host `memory-backend-file` (and optionally `vhost-vsock-pci`). All GPU command decoding, Vulkan execution, and encoder frame handoffs occur asynchronously in `helios-host` worker threads with zero QEMU BQL involvement.

4. **Single-Threaded Synchronous Serialization & VM-Exit Tax:**
   - **Venus / `virglrenderer` bottleneck:** Even with Venus's ring buffer (`vkr_ring`), guest commands traverse Linux DRM `ioctl(DRM_IOCTL_VIRTGPU_EXECBUFFER)` -> kernel `virtio_gpu` lock -> single `ctrlq` virtqueue -> KVM `VMEXIT` MMIO kick -> QEMU main-loop poll -> `virglrenderer` single-context decode. Synchronous Vulkan calls routinely incur 50–200 µs round-trip latency, and multi-threaded Vulkan engines (DXVK's `dxvk-submit` / `dxvk-cs` / shader-compiler threads, VKD3D-Proton command list builders) serialize onto one contended ring.
   - **Infinibay v1 (`infinigpu-vk-icd`) bottleneck:** `infinigpu-vk-icd/src/rpc.rs` used a single global `Mutex` wrapping synchronous request-response binary RPC over TCP/`AF_VSOCK`. Every object creation (`vkCreateBuffer`, `vkCreateImage`, `vkCreateShaderModule`, `vkAllocateMemory`) blocked the calling thread for a full kernel socket RTT, and `IcdCommandBuffer` cloned `Vec<VkCmd>` under a mutex on submit.
   - **Helios mechanism:** Lock-free SPSC rings (`helios-shm`) with **per-thread ring striping** (`N` independent queue pairs), **adaptive spin-then-sleep doorbells** (0 syscalls and 0 VM-exits while hot), **client-side generational `u64` handle allocation**, and **fire-and-forget async command batching** so 95%+ of Vulkan calls complete in **<2 µs** with **0 round-trips**.

5. **The Windows & DirectX 9/10/11/12 Guest Gap:**
   - **Venus limitation:** Mesa Venus is strictly a Linux Mesa driver (`libvulkan_virtio.so`) bound to Linux `virtio-gpu` DRM ioctls (`VIRTGPU_PARAM_CONTEXT_INIT`, `blob=on`). Windows 10/11 guests — the primary target for desktop CAD, creative suites, and PC gaming — have zero production Venus support.
   - **Helios mechanism:** First-class Windows user-mode Vulkan 1.3 ICD (`helios_vk_icd.dll`) communicating over the **already Microsoft-signed `ivshmem` PCI driver** from `virtio-win.iso` (zero custom kernel signing barrier in Phase A; full WDDM IddCx roadmap in Phase B), paired with **DXVK** (D3D8/9/10/11), **VKD3D-Proton** (D3D12), and **Zink/ANGLE** (OpenGL 4.6/WebGL).

6. **CPU Readback & Shadow Memory Copy Tax:**
   - **Legacy bottleneck:** Infinibay v1's `memory.rs` hashed every 4 KiB mapped page with FNV-1a on submit/unmap and copied dirty chunks over TCP/`AF_VSOCK` (`FlushMemory` / `InvalidateMemory`). On present, `vkCmdCopyImageToBuffer` -> `vkMapMemory` -> CPU row copy -> re-upload to NVENC incurred 6–15 ms per frame (and tens of ms if staging memory lacked `HOST_CACHED` and hit uncached WC PCIe reads).
   - **Helios mechanism:** (a) Guest `HOST_VISIBLE | HOST_COHERENT` buffers live directly inside page-aligned `ivshmem` slabs imported into the host GPU via `VK_EXT_external_memory_host` — **zero guest-to-host copies**; (b) Host swapchain images are handed directly to `infinigpu-host` via external memory FD + timeline semaphore for direct NVENC / Vulkan Video / VAAPI encoding — **zero CPU pixel copies**.

7. **Zero Multi-VM Governance, Scheduling Fairness, or Shared Pipeline Cache:**
   - **Venus limitation:** Each QEMU instance embeds an isolated `virglrenderer` with no cross-VM VRAM ledger, no GPU time accounting, and no shared shader cache. One VM can OOM the host GPU, starve interactive sibling VMs, or burn CPU cores recompiling identical game/CAD shaders across every desktop instance.
   - **Helios mechanism:** Centralized `helios-host` enforces unified Vulkan+CUDA elastic VRAM budgets (`helios-vram-ledger`) with graceful `VramPressureEvent` reclaim, Deficit Round-Robin (DRR) GPU scheduling via `vkCmdWriteTimestamp2`, and a BLAKE3 content-addressed cross-VM SPIR-V & `VkPipelineCache` store.

---

## 4. Quantitative Comparison & Target Metrics

All Helios targets below are verifiable via `helios-bench` (Phase 1–4 milestones in Spec 05) on a reference host (NVIDIA RTX A5000, AMD Radeon Pro/RX, or Intel Arc/Xe on Linux 6.x + KVM/QEMU).

| Metric / Dimension | Mesa Venus / `virglrenderer` | Infinibay v1 (`infinigpu-vk-icd`) | **Helios Target (SHM Fast Path)** | **Helios Fallback (`AF_VSOCK` / TCP+TLS)** |
| :--- | :--- | :--- | :--- | :--- |
| **Async Command Submission Latency (p50 / p99)** | ~50–200 µs (DRM ioctl + VMEXIT + BQL) | ~80–250 µs (sync TCP/vsock RTT) | **< 1.0 µs p50 / < 2.0 µs p99** (zero-syscall lock-free SPSC enqueue) | ~25–60 µs (pipelined async, no per-call RTT) |
| **Sync Round-Trip Latency (e.g. `vkWaitForFences` signaled)** | ~80–250 µs | ~120–300 µs | **< 2.5 µs p50 / < 6.0 µs p99** (adaptive spin-then-sleep) | ~40–90 µs (`AF_VSOCK`) / ~120–250 µs (TCP loopback) |
| **Small-Packet Ring Throughput (1 queue / 8 queues)** | ~15k–40k cmds/s (single `ctrlq` serialized) | ~8k–15k RPC/s (global `Mutex`) | **> 2.5M pkts/s (1Q) / > 12M pkts/s (8Q)** | > 150k pkts/s (batched stream) |
| **Object Creation RTT (`vkCreateBuffer`, `vkCreateImage`, etc.)** | 0–1 RTT (Venus async where non-sync) | 1 full synchronous RTT per call | **0 RTT** (client-side generational `u64` handles) | **0 RTT** (identical async protocol) |
| **Host-Visible Buffer Upload Bandwidth (64 MiB)** | High on `blob=on` (Linux-only; broken on NV) | ~0.8–2.5 GB/s (FNV-1a hash + socket copy) | **> 15–30 GB/s** (zero-copy `COHERENT_SHM` direct RAM + `VK_EXT_external_memory_host`) | ~2–5 GB/s (`AF_VSOCK` batched delta) |
| **Present-to-Encoder Handoff / Full Encode Latency (4K@60 / 1080p@240)** | 6–15 ms readback + encode (or broken on NV) | 6–14 ms readback + encode (staging + CPU swizzle + NVENC upload) | **< 1.5 ms** zero-copy GPU handoff (CSC + timeline sync → NVENC/VAAPI/VkVideo); **< 12 ms** full end-to-end encode latency (Spec 05) | 3–6 ms handoff (`HOST_CACHED` staging fallback) |
| **Idle Host CPU Overhead (10 idle VMs)** | Low (event-driven), but QEMU coupled | Low (blocking socket `read`) | **0.0% idle CPU** (adaptive spin drops to `eventfd`/`futex`/`poll` sleep after spin window) | **0.0% idle CPU** (kernel `epoll`/blocking I/O) |
| **Host GPU Vendor Support** | AMD / Intel good; NVIDIA `SIGABRT` & pitch skew | NVIDIA / AMD / Intel (Vulkan 1.3) | **NVIDIA, AMD, Intel** (universal Vulkan 1.3 + vendor fast-path traits) | **NVIDIA, AMD, Intel** |
| **Guest OS & API Matrix** | Linux only (Vulkan 1.3 + Zink) | Linux + Windows (Vulkan 1.3, sync WSI) | **Linux & Windows 10/11** (Vulkan 1.3+, OpenGL 4.6 via Zink/ANGLE, DX9/10/11 via DXVK, DX12 via VKD3D-Proton, Compute/CUDA roadmap) | **Linux & Windows 10/11** (full feature parity) |
| **Fault Isolation (`VK_ERROR_DEVICE_LOST` / GPU TDR / Crash)** | Kills entire QEMU process + guest VM | Isolated to `infinigpu-host` process | **Per-VM isolated context + optional process-per-VM sandbox** (never crashes QEMU or sibling VMs) | Same |
| **Multi-VM VRAM & Compute Governance** | None | Basic per-context tracking | **Elastic soft/hard VRAM quotas (`helios-vram-ledger`) + DRR GPU timestamp scheduling** | Same |

> **Honest Engineering Caveat on "10–100x":** The 10–100x improvement specifically applies to **CPU-side API submission latency** (<2 µs vs 50–200 µs), **multi-threaded draw-call / resource-creation submission rate** (10–100x via lock-free striped rings + zero-RTT client handles), and **zero-copy present CPU overhead** (eliminating 100% of CPU pixel readback copies). Raw GPU shader execution speed (FLOPS / memory bandwidth of the physical GPU) is bounded by the physical hardware — Helios's goal is to stay within **>92–97% of native bare-metal GPU FPS** on real DXVK/VKD3D/Vulkan workloads while sharing one physical GPU safely across multiple VMs.

---

## 5. Helios Rust Workspace Crate Topology

Helios lives in its own standalone repository (`/home/andres/Proyects/Infinibay/helios/`) structured as a clean Cargo workspace (created in Phase 2 after spec sign-off). Dependencies strictly form an acyclic graph with minimal external crates on the hot path.

```mermaid
flowchart BT
    SHM["helios-shm<br/>Lock-free SPSC rings, Bulk Arena,<br/>Doorbells, TOCTOU Copy-Out Guards"]
    PROTO["helios-proto<br/>32-byte Packet Framing, Opcodes,<br/>Auth, Vulkan 1.3 Binary Codec"]
    HOST["helios-host<br/>Multi-VM Vulkan 1.3 Dispatcher,<br/>VRAM Ledger, DRR Scheduler,<br/>Pipeline Cache, Zero-Copy Present"]
    ICD["helios-vk-icd<br/>Linux (.so) & Windows (.dll) ICD,<br/>Generational Handles, COHERENT_SHM,<br/>WSI (Wayland/XCB/Win32/DirectStream)"]
    BENCH["helios-bench<br/>Ring RTT, Contention, Arena,<br/>Vulkan & Comparative Benchmarks"]

    PROTO --> SHM
    HOST --> PROTO
    HOST --> SHM
    ICD --> PROTO
    ICD --> SHM
    BENCH --> HOST
    BENCH --> ICD
    BENCH --> PROTO
    BENCH --> SHM
```

### 5.1 Crate Responsibilities & Boundaries

| Crate | Binary / Library Output | Responsibilities | `unsafe` Policy |
| :--- | :--- | :--- | :--- |
| **`helios-shm`** | `rlib` | `#[repr(C)]` SHM superblock, cache-line-aligned SPSC command/completion rings, lock-free bulk data arena, adaptive spin-then-sleep doorbells (`eventfd` / `ivshmem-doorbell` / `futex` / `poll`), OS SHM mapping (`mmap` on Linux, `DeviceIoControl` / `CreateFileMapping` on Windows), and mandatory copy-before-validate readers. Zero async runtime dependency. | Strictly confined to atomic SHM slice access, volatile copy-out, and OS mmap/ioctl FFI; every block requires a `// SAFETY:` proof and Miri/Loom verification where applicable. |
| **`helios-proto`** | `rlib` | Canonical 32-byte `HeliosPacketHeader`, opcode registry, feature negotiation flags, auth handshake (`AuthHello`/`AuthAck` with HMAC `jti` tickets), stream framing adapter for `AF_VSOCK` & TCP+TLS, `VramPressureEvent`, `PresentComplete`, and zero-allocation binary Vulkan 1.3 command stream encoder/decoder. | `#![forbid(unsafe_code)]` (pure safe Rust; explicit LE byte encoding/decoding using `bytemuck` or checked slice readers). |
| **`helios-host`** | `helios-host` binary (+ `lib` for integration tests & `helios-bench`) | Out-of-process multi-VM daemon: control/auth reactor, per-VM ring poll/decode workers (or process-per-VM sandbox workers), isolated `ash` Vulkan 1.3 dispatcher, `VK_EXT_external_memory_host` SHM importer, SPIR-V validator + `VK_EXT_robustness2` enforcement, BLAKE3 shared shader/pipeline cache, `helios-vram-ledger`, DRR GPU timestamp scheduler, and Unix `SCM_RIGHTS` Zero-Copy Present IPC to `infinigpu-host`. | Confined to `ash::vk` FFI calls and Unix FD/external-memory interop; zero `unsafe` in scheduler, ledger, auth, or decoder logic. |
| **`helios-vk-icd`** | `cdylib` (`libhelios_vk_icd.so` / `helios_vk_icd.dll`) | Khronos Vulkan 1.3+ ICD: loader negotiation (v5/v7), client-side generational 64-bit handle tables, local zero-RTT `VkCommandBuffer` binary recorder, per-thread ring striping, `COHERENT_SHM` buddy/slab allocator + automatic dirty-page fallback, transport auto-selection (`ivshmem` -> `AF_VSOCK` -> TCP+TLS), WSI (`Wayland`/`XCB`/`Win32`/`Headless`/`DirectStream`), and zero-panic `catch_unwind` FFI boundary. | Confined to Vulkan C ABI entrypoints (`extern "system"`), dynamic WSI library loading, and `SHM` pointer vending; every C entrypoint wrapped in panic-free `ffi_guard`. |
| **`helios-bench`** | `helios-bench` CLI binary | Deterministic benchmark & verification harness: SHM SPSC ping-pong RTT (p50/p99/p99.9), multi-queue contention scaling (1..16 threads), bulk arena GB/s throughput, TOCTOU adversarial fuzz harness, Vulkan draw-call/compute/upload microbenchmarks, and JSON/CSV comparative output vs Mesa Venus and native host GPU. | `#![forbid(unsafe_code)]` (except optional adversarial SHM mutator fuzz thread clearly isolated in `fuzz_toctou.rs`). |

*(Planned Phase 5+ extension crate: `crates/helios-cuda-proxy`, reusing `helios-shm`, `helios-proto` opcode range `0x0A00..0x0AFF`, and `helios-host`'s unified `helios-vram-ledger`.)*

---

## 6. Non-Negotiable Architectural Invariants

All five Helios specifications enforce these five system-wide invariants:

1. **Both Windows and Linux Guests as First-Class Citizens:** Every transport, memory model, WSI path, and packaging flow must work cleanly on both Linux (Ubuntu/Debian/Arch/Fedora) and Windows 10/11 without requiring unsigned custom kernel drivers for Phase A deployment.
2. **Vendor-Neutral Host Core (NVIDIA, AMD, Intel):** Core Vulkan 1.3 execution, `COHERENT_SHM`, VRAM ledger, DRR scheduling, and shared pipeline cache must run on NVIDIA, AMD, and Intel GPUs with zero hardcoded vendor assumptions. Vendor-specific accelerations (CUDA/NVENC interop, VAAPI, Vulkan Video) sit behind explicit runtime-probed traits with universal fallbacks.
3. **Automatic Graceful Degradation (Never-Fail Reliability):**
   - Transport fallback chain: `ivshmem-plain` / `vhost-user` SHM -> `AF_VSOCK` -> `TCP+TLS`.
   - Memory fallback chain: `VK_EXT_external_memory_host` `COHERENT_SHM` -> explicit flush/invalidate delta over Bulk Arena -> chunked stream upload.
   - Present fallback chain: Zero-Copy `VkImage` + timeline semaphore -> `HOST_CACHED` staging readback -> SW encode / local guest WSI.
   - Zero panics across any FFI boundary; deterministic reverse-order resource teardown on disconnect or `VK_ERROR_DEVICE_LOST`.
4. **Zero-Trust Guest Boundary:** Guest memory (including all SHM rings, bulk arena slices, and SPIR-V payloads) is treated as **actively adversarial**. Host code MUST copy headers and payloads out of SHM into host-private memory before validating lengths, offsets, or opcodes (eliminating TOCTOU / double-fetch vulnerabilities), and host `VkDevice` creation MUST enforce `VK_EXT_robustness2` where supported alongside strict per-VM handle isolation and resource quotas.
5. **Exemplary Code Quality & Testability:** Zero compiler/Clippy warnings, strict `#![deny(unsafe_op_in_unsafe_fn)]`, mandatory `// SAFETY:` comments on every `unsafe` block, unit + property + concurrency/TOCTOU + live GPU integration tests gating every implementation phase.
