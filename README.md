<p align="center">
  <a href="https://www.infinibay.net">
    <img src="./docs/assets/banner.png" alt="Helios — Multi-Vendor Shared Virtual GPU Stack" width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/Infinibay/helios/releases"><img src="https://img.shields.io/badge/Release-v0.1.3-f59e0b?style=flat-square" alt="Release v0.1.3" /></a>
  <img src="https://img.shields.io/badge/Language-Rust-ea580c?style=flat-square" alt="Rust" />
  <img src="https://img.shields.io/badge/GPUs-NVIDIA%20%C2%B7%20AMD%20%C2%B7%20Intel-10b981?style=flat-square" alt="NVIDIA AMD Intel" />
  <img src="https://img.shields.io/badge/APIs-Vulkan%201.3%20%C2%B7%20CUDA%20%C2%B7%20DX11%2F12-6366f1?style=flat-square" alt="Vulkan 1.3 and CUDA" />
  <img src="https://img.shields.io/badge/Tests-232%2F232%20PASS-10b981?style=flat-square" alt="232 Tests Passing" />
  <a href="https://github.com/Infinibay/Infinibay"><img src="https://img.shields.io/badge/Part%20of-Infinibay%20v0.1.8-0284c7?style=flat-square" alt="Part of Infinibay" /></a>
  <img src="https://img.shields.io/badge/License-AGPL--3.0--or--later-334155?style=flat-square" alt="License AGPL-3.0" />
</p>

# Helios

**Helios** is a high-performance, multi-VM, cross-OS paravirtualized GPU stack written in Rust, engineered from first principles to outperform Mesa Venus / `virglrenderer` by **10–100x** across submission latency, batch throughput, memory bandwidth, multi-VM fault isolation, and first-class **Windows + Linux** guest support.

Built as a standalone, vendor-neutral (**NVIDIA, AMD RADV, Intel ANV**) architecture for [Infinibay](https://github.com/Infinibay/Infinibay) and general Hyperion / QEMU KVM virtualization platforms.

```mermaid
flowchart LR
  G["Windows & Linux Guests<br/>Vulkan 1.3 · DXVK · VKD3D · Zink · CUDA"] --> ICD["Helios Guest ICD + Broker<br/>libhelios_vk_icd.so / helios_vk_icd.dll"]
  ICD --> SHM["Lock-Free SPSC SHM Ring<br/>ivshmem / vhost-user · Sub-2 µs"]
  SHM --> HOST["helios-host Daemon<br/>DRR Scheduler · VRAM Ledger · Pipeline CAS"]
  HOST --> GPU["Physical Host GPUs<br/>NVIDIA · AMD RADV · Intel ANV"]
  HOST --> STREAM["Zero-Copy Present IPC<br/>→ InfiniGPU 60 FPS Encoder"]
```

<p align="center">
  <img src="./docs/assets/infrastructure-gpu.jpg" alt="Helios Multi-GPU Shared Pool in Infinibay Harbor Studio" width="92%" />
  <br />
  <sub><em>Helios shared multi-GPU pools managed live inside Infinibay Harbor Studio — concurrent Vulkan &amp; CUDA workloads with per-VM VRAM quotas.</em></sub>
</p>

## Design Goals

- **Sub-2 µs Hot-Path Submission:** Lock-free SPSC shared-memory rings (`ivshmem-plain` / `vhost-user`) with cache-line-isolated atomics, adaptive spin-then-sleep doorbells, and per-thread ring striping — with wire-compatible `AF_VSOCK` and TCP+TLS fallbacks.
- **Zero-Round-Trip Async Vulkan 1.3+:** Client-side generational 64-bit handles and fire-and-forget command batching eliminate synchronous RPC stalls across resource creation, pipeline compilation, and `vkQueueSubmit`.
- **Zero-Copy Coherent Guest Memory:** Direct `VK_EXT_external_memory_host` import of page-aligned `ivshmem` slabs into host GPU `HOST_VISIBLE | HOST_COHERENT` memory, with automatic dirty-page delta fallback.
- **Zero-Copy Present to Hardware Video Encoders:** Direct host `VkImage` + timeline semaphore handoff into NVENC (CUDA interop), Vulkan Video, or VA-API with explicit `VkSubresourceLayout` / DRM modifier negotiation — zero CPU pixel readback on NVIDIA and seamless `ReadbackShm` fallback on AMD/Intel.
- **Windows & Linux First-Class Guests:** Native `libhelios_vk_icd.so` (Linux) and `helios_vk_icd.dll` / `helios_vk_icd_x86.dll` (Windows) unlocking Vulkan 1.3+, OpenGL 4.6 (Zink/ANGLE), DirectX 9/10/11 (DXVK), DirectX 12 (VKD3D-Proton), and CUDA compute (`helios-cuda-icd`).
- **Out-of-Process Multi-VM Isolation & Fair Scheduling:** Decoupled `helios-host` daemon completely off the VMM main loop, per-VM multi-GPU PCI bus routing, unified Vulkan+CUDA VRAM governance (`helios-vram-ledger`), Deficit Round-Robin (DRR) GPU timestamp scheduling, and optional process-per-VM sandboxing.

## Workspace Crates

| Crate | Role |
| :--- | :--- |
| `crates/helios-shm` | Lock-free SPSC SHM rings, bulk data arena, adaptive doorbells, write-combining fences, TOCTOU-safe readers |
| `crates/helios-proto` | Canonical binary packet framing, opcodes, auth, Vulkan 1.3 + Ray Tracing + CUDA command codecs |
| `crates/helios-host` | Multi-VM out-of-process Vulkan 1.3 & CUDA dispatcher, VRAM ledger, DRR scheduler, zero-copy present exporter |
| `crates/helios-vk-icd` | Cross-platform Linux & Windows Vulkan 1.3 ICD with per-thread ring striping, HostShadow, and WSI |
| `crates/helios-cuda-icd` | Guest CUDA Driver API forwarding shim over Helios SHM |
| `crates/helios-guest-agent` | In-guest multi-process SHM chunk & queue lease broker (`helios-guest-agent`) |
| `crates/helios-ctl` | Guest binding & launcher CLI for Vulkan / DXVK / VKD3D / Zink profiles |
| `crates/helios-bench` | Latency, throughput, contention, and comparative Venus/native benchmark suite |
| `crates/helios-gpu-suite` | End-to-end real-GPU verification & rendering test suite |

## Architecture Specifications

| Spec | Title | Scope |
| :--- | :--- | :--- |
| [01](docs/specs/01-architecture-and-venus-comparison.md) | **Architecture & Venus Comparison** | System topology, honest Venus/`virglrenderer` bottleneck audit, target metrics, Rust crate topology |
| [02](docs/specs/02-shm-ring-and-wire-protocol.md) | **SHM Ring & Wire Protocol** | `#[repr(C)]` SHM layouts, SPSC lock-free proofs, bulk arena, doorbells, `AF_VSOCK`/TCP+TLS fallback, TOCTOU guards |
| [03](docs/specs/03-async-vulkan-and-zero-copy-memory.md) | **Async Vulkan & Zero-Copy Memory** | Generational handles, command sync matrix, `COHERENT_SHM`, DXVK/VKD3D extensions, shared pipeline cache |
| [04](docs/specs/04-wsi-windows-dx-and-zero-copy-present.md) | **WSI, Windows DX & Zero-Copy Present** | Zero-copy present to NVENC/VA-API/Vulkan Video, Linux/Windows ICD & DXVK/VKD3D/Zink, frame pacing |
| [05](docs/specs/05-host-scheduler-security-and-roadmap.md) | **Host Scheduler, Security & Roadmap** | Out-of-process `helios-host`, VRAM ledger & DRR scheduler, threat model, Hyperion/QEMU integration |

## License

Licensed under the **GNU Affero General Public License v3.0 or later** (`AGPL-3.0-or-later`). See [LICENSE](LICENSE).
