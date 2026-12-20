# Helios

**Helios** is a high-performance, multi-VM, cross-OS paravirtualized GPU stack written in Rust, engineered from first principles to outperform Mesa Venus / `virglrenderer` by **10–100x** across submission latency, batch throughput, memory bandwidth, multi-VM fault isolation, and first-class **Windows + Linux** guest support.

Built as a standalone, vendor-neutral (NVIDIA, AMD, Intel) architecture for [Infinibay](https://github.com/infinibay) and general KVM/QEMU virtualization platforms.

## Design Goals

- **Sub-2 µs Hot-Path Submission:** Lock-free SPSC shared-memory rings (`ivshmem-plain` / `vhost-user`) with cache-line-isolated atomics, adaptive spin-then-sleep doorbells, and per-thread ring striping — with wire-compatible `AF_VSOCK` and TCP+TLS fallbacks.
- **Zero-Round-Trip Async Vulkan 1.3+:** Client-side generational 64-bit handles and fire-and-forget command batching eliminate synchronous RPC stalls across resource creation, pipeline compilation, and `vkQueueSubmit`.
- **Zero-Copy Coherent Guest Memory:** Direct `VK_EXT_external_memory_host` import of page-aligned `ivshmem` slabs into host GPU `HOST_VISIBLE | HOST_COHERENT` memory, with automatic dirty-page delta fallback.
- **Zero-Copy Present to Hardware Video Encoders:** Direct host `VkImage` + timeline semaphore handoff into NVENC (CUDA interop), Vulkan Video, or VAAPI with explicit `VkSubresourceLayout` / DRM modifier negotiation — zero CPU pixel readback and immune to vendor linear DMA-BUF pitch bugs.
- **Windows & Linux First-Class Guests:** Native `libhelios_vk_icd.so` (Linux) and `helios_vk_icd.dll` (Windows) unlocking Vulkan 1.3+, OpenGL 4.6 (Zink/ANGLE), DirectX 9/10/11 (DXVK), DirectX 12 (VKD3D-Proton), and compute (Vulkan Compute + CUDA proxy roadmap).
- **Out-of-Process Multi-VM Isolation & Fair Scheduling:** Decoupled `helios-host` daemon completely off QEMU's main loop (zero `graphic_hw_gl_block` hangs), unified Vulkan+CUDA VRAM governance (`helios-vram-ledger`), Deficit Round-Robin (DRR) GPU timestamp scheduling, and optional process-per-VM sandboxing.

## Architecture Specifications

| Spec | Title | Scope |
| :--- | :--- | :--- |
| [01](docs/specs/01-architecture-and-venus-comparison.md) | **Architecture & Venus Comparison** | System topology, honest Venus/`virglrenderer` bottleneck audit, target metrics, Rust crate topology |
| [02](docs/specs/02-shm-ring-and-wire-protocol.md) | **SHM Ring & Wire Protocol** | `#[repr(C)]` SHM layouts, SPSC lock-free proofs, bulk arena, doorbells, `AF_VSOCK`/TCP+TLS fallback, TOCTOU guards |
| [03](docs/specs/03-async-vulkan-and-zero-copy-memory.md) | **Async Vulkan & Zero-Copy Memory** | Generational handles, command sync matrix, `COHERENT_SHM`, DXVK/VKD3D extensions, shared pipeline cache |
| [04](docs/specs/04-wsi-windows-dx-and-zero-copy-present.md) | **WSI, Windows DX & Zero-Copy Present** | Zero-copy present to NVENC/VAAPI/Vulkan Video, Linux/Windows ICD & DXVK/VKD3D/Zink, frame pacing |
| [05](docs/specs/05-host-scheduler-security-and-roadmap.md) | **Host Scheduler, Security & Roadmap** | Out-of-process `helios-host`, VRAM ledger & DRR scheduler, threat model, QEMU/Infinibay integration, Phase 1–4 plan |

## Workspace Topology (Planned)

- `crates/helios-shm` — Lock-free SPSC SHM rings, bulk data arena, adaptive doorbells, TOCTOU-safe copy-out readers
- `crates/helios-proto` — Canonical binary packet framing, opcodes, auth, Vulkan 1.3 command stream codec
- `crates/helios-host` — Multi-VM out-of-process Vulkan 1.3 dispatcher, VRAM ledger, DRR scheduler, zero-copy present exporter
- `crates/helios-vk-icd` — Cross-platform Linux/Windows Vulkan 1.3 ICD with per-thread ring striping and WSI
- `crates/helios-bench` — Latency, throughput, contention, and comparative Venus/native benchmark suite

## License

Licensed under the **GNU Affero General Public License v3.0 or later** (`AGPL-3.0-or-later`). See [LICENSE](LICENSE).
