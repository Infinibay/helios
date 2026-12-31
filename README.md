<p align="center">
  <a href="https://www.infinibay.net">
    <img src="./docs/assets/banner.png" alt="Helios — Multi-Vendor Shared Virtual GPU Stack" width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/Infinibay/helios/releases/tag/v0.2.1"><img src="https://img.shields.io/badge/Release-v0.2.1-f59e0b?style=flat-square" alt="Release v0.2.1" /></a>
  <img src="https://img.shields.io/badge/Language-100%25%20Demantoid-06b6d4?style=flat-square" alt="100% Demantoid" />
  <img src="https://img.shields.io/badge/GPUs-NVIDIA%20%C2%B7%20AMD%20%C2%B7%20Intel-10b981?style=flat-square" alt="NVIDIA AMD Intel" />
  <img src="https://img.shields.io/badge/APIs-WDDM%202.0%20%C2%B7%20D3D11%2F12%20%C2%B7%20GL%204.6%20%C2%B7%20Vulkan%201.3%20%C2%B7%20CUDA-6366f1?style=flat-square" alt="WDDM 2.0 D3D11 D3D12 OpenGL 4.6 Vulkan 1.3 CUDA" />
  <img src="https://img.shields.io/badge/dm%20verify-3000%2B%20Theorems-10b981?style=flat-square" alt="Formally Verified" />
  <a href="https://github.com/Infinibay/Infinibay"><img src="https://img.shields.io/badge/Part%20of-Infinibay%20v0.2.1-0284c7?style=flat-square" alt="Part of Infinibay" /></a>
  <img src="https://img.shields.io/badge/License-AGPL--3.0--or--later-334155?style=flat-square" alt="License AGPL-3.0" />
</p>

# Helios

**Helios** is a high-performance, multi-VM, cross-OS paravirtualized GPU stack written **100% in Demantoid** (with formally verified contracts via `dm verify`), engineered from first principles to outperform Mesa Venus / `virglrenderer` by **10–100x** across submission latency, batch throughput, memory bandwidth, multi-VM fault isolation, and first-class **Windows 11 (native Full WDDM 2.0 Render + Display driver)** and **Linux (Vulkan 1.3 + Mesa Zink OpenGL 4.6)** guest support out of the box.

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

## Pure-Demantoid Workspace (`dm/`)

| Package | Role |
| :--- | :--- |
| `dm/helios-shm` | Lock-free SPSC SHM rings (48 default / 64 max queues), bulk data arena, adaptive doorbells, write-combining fences, TOCTOU-safe readers |
| `dm/helios-proto` | Canonical binary packet framing, opcodes, auth, Vulkan 1.3 + WDDM 2.0 + CUDA command codecs (`RFC-0002`) |
| `dm/helios-host` | Multi-VM out-of-process Vulkan 1.3 & CUDA dispatcher, `SharedResourceTable`, VRAM ledger, DRR scheduler, BLAKE3 shader CAS, zero-copy HPRS present exporter |
| `dm/helios-kmd` | Pure-Demantoid `no_alloc` / `freestanding` Windows 11 WDDM 2.0 Render + Display KMD (`helios_kmd.sys` + DCH `helios_kmd.inf`) |
| `dm/helios-client-core` | Shared freestanding Windows WDDM transport, `VkGpuClient` DXVK-wire RPC engine, thread-safe TTAS `rpc_lock`, and `COHERENT_SHM` ring manager |
| `dm/helios-shader-compiler` | Pure-Demantoid DXBC (SM 4/5) + GLSL 1.10–4.60/ESSL + DXIL (SM 6.0–6.6 + CFG structurizer) → Logical SPIR-V 1.5/1.6 compiler (`0` TCB, `0` BDA) |
| `dm/helios-umd11` | Pure-Demantoid Windows D3D11.1 + DXGI 1.5 UMD (`helios_umd11.dll` / `helios_umd11_32.dll`) executing natively on physical host GPUs |
| `dm/helios-ogl` | Pure-Demantoid Windows OpenGL 4.6 Core + Compat FFP WGL ICD (`helios_ogl.dll` / `helios_ogl_32.dll`) |
| `dm/helios-umd12` | Pure-Demantoid Windows D3D12 FL 12_0 / WebGPU Dawn UMD (`helios_umd12.dll` / `helios_umd12_32.dll`) |
| `dm/helios-vk-icd` | Cross-platform Linux & Windows Vulkan 1.3 ICD (`libhelios_vk_icd.so` / `helios_vk_icd.dll`) powering Mesa Zink OpenGL 4.6 & native Vulkan |
| `dm/helios-guest-agent` | In-guest multi-process SHM chunk & queue lease broker (`helios-guest-agent`) |
| `dm/helios-ctl` | Guest binding & launcher CLI for Vulkan / Zink / WDDM profiles |

See [`docs/RFC-0002-HELIOS-PROTOCOL.md`](./docs/RFC-0002-HELIOS-PROTOCOL.md) and [`docs/RFC-0003-WDDM2-PURE-DEMANTOID-DRIVER.md`](./docs/RFC-0003-WDDM2-PURE-DEMANTOID-DRIVER.md) for the formal protocol & driver specifications.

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
