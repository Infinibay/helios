# Helios Spec 04: Cross-OS Guest WSI, DirectX 9–12, OpenGL 4.6 & Zero-Copy Present

**Status:** Draft for Review  
**Owner:** Cross-OS Guest, WSI, DirectX & Zero-Copy Present Architect (`@arch-guests`)  
**Workspace Crates Touched:** `helios-vk-icd`, `helios-proto`, `helios-host`, `infinigpu-host` (encoder handoff bridge)  
**Target Guest OSes:** Linux (`x86_64`, `aarch64` ready) and Windows 10/11 (`x64` + `x86` WOW64)  
**Target Host GPUs:** NVIDIA (NVENC + CUDA interop / Vulkan Video), AMD (VAAPI + Vulkan Video), Intel (VAAPI + Vulkan Video)

---

## 1. Executive Summary & Architectural Goals

Mesa Venus / `virglrenderer` fails on four production requirements for a cloud VDI / workstation platform like Infinibay:
1. **No production Windows guest driver:** Venus depends on the Linux DRM `virtio-gpu` kernel driver and Mesa user-space; Windows guests get zero paravirtualized Vulkan, DirectX 9–12, or OpenGL 4.6 acceleration.
2. **CPU Readback Present Bottleneck:** Even in `infinigpu-host`'s existing `PresentMode::DirectStream` (`infinigpu/crates/infinigpu-host/src/vk_dispatcher.rs`), every frame incurs a synchronous GPU->CPU staging copy (`vkCmdCopyImageToBuffer` + fence wait + `vkMapMemory` + `memcpy` + CPU `rgbx_to_nv12` + PCIe re-upload to NVENC/VAAPI), adding **6–15 ms latency** and consuming **~7.5 GB/s** of memory/PCIe bandwidth per 4K@60 VM.
3. **NVIDIA Linear DMA-BUF Pitch Bug (Driver `620.85`):** Implicit linear DMA-BUF exports (`DRM_FORMAT_MOD_INVALID` via `EGL_DMA_BUF_PLANE0_PITCH_EXT`) misalign row strides at non-64-pixel-aligned widths (e.g., `500x500` where tight stride is `2000 B` vs. NVIDIA's `256 B`-aligned pitch of `2048 B`), producing diagonal tearing/shearing.
4. **No Host-Driven Frame Pacing:** Guest swapchains either spin uncapped (flooding GPU/encoder queues and adding 3–5 frames of input-to-photon lag) or stall awkwardly behind synchronous RPCs.

Helios solves all four structurally:
- **Zero-Copy Present (`DirectZeroCopy`):** Host swapchain `VkImage`s stay 100% resident in GPU VRAM. `helios-host` exports `VkDeviceMemory` + `VkSemaphore` (timeline) FDs **once** at `vkCreateSwapchainKHR` (`RegisterSwapchainImage`) and passes a 64-byte `PresentSlot` packet per frame over `/run/helios/present.sock` to `infinigpu-host` (CUDA/NVENC opaque-FD interop on NVIDIA, native Vulkan Video on all vendors, or explicit-modifier `VADRMPRIMESurfaceDescriptor` VAAPI DMA-BUF import on AMD/Intel). **0 CPU pixel copies, <0.5 ms present-to-encoder handoff, 4K@120/240Hz ready.**
- **Hybrid Present:** Windowed desktop apps composite seamlessly into Wayland/X11/Win32 via tight-stride `ivshmem` readback (`ReadbackShm`), and automatically promote to `DirectZeroCopy` on fullscreen or explicit policy.
- **First-Class Linux + Windows Guests (Zero Custom Kernel Signing Barrier):**
  - **Linux:** `libhelios_vk_icd.so` (ICD loader v5/v7, Wayland `wl_shm`/`zwp_linux_dmabuf_v1`, XCB `MIT-SHM`/`xcb_put_image` + Xlib bridge, Headless) + **Mesa Zink** for OpenGL 4.6 without `virglrenderer`.
  - **Windows (Phase A — Ships Immediately with Secure Boot ON):** `helios_vk_icd.dll` (x64) + `helios_vk_icd_x86.dll` (x86 WOW64) + **Microsoft WHQL-signed Red Hat `virtio-win` `ivshmem.sys` and `viosock.sys`** for zero-copy SHM rings + bundled **DXVK** (D3D8/9/10/11), **VKD3D-Proton** (D3D12), and **Zink/ANGLE** (OpenGL 4.6 / WebGL) deployed cleanly without touching `System32` or DWM.
  - **Windows (Phase B — Kernel/WDDM Roadmap):** UMDF 2.0 IddCx virtual display driver (`helios-idd.dll`) + WDDM 2.7+ render/display roadmap with honest EV/WHQL signing requirements.
- **Explicit Host-Driven Frame Pacing & VRR:** Lock-free `HostStatusBlock` CL2 present telemetry + `sync_slots` (Spec 02 §3.2) in SHM paces `vkAcquireNextImageKHR` to the connected viewer's real refresh rate (`60/120/144/240 Hz` or VRR) and exposes `VK_KHR_present_id`, `VK_KHR_present_wait`, and `VK_GOOGLE_display_timing`.

---

## 2. Zero-Copy Present Pipeline (Direct-to-Encoder)

### 2.1 Quantifying the Current CPU Readback Tax

In `infinigpu/crates/infinigpu-host/src/vk_dispatcher.rs` (`handle_present_swapchain`) and `nvenc_encoder.rs` (`NativeNvencWorker` / `VulkanVideoEncoderWorker` / `VaapiEncoder`), every presented frame currently traverses six serial CPU/PCIe hops:

| Hop | Operation (Current `infinigpu-host`) | 1080p (`1920x1080`) | 4K (`3840x2160`) |
|-----|--------------------------------------|---------------------|------------------|
| 1 | `vkCmdCopyImageToBuffer` (VRAM -> PCIe DtoH -> Staging) | `8.29 MB` (~0.7 ms) | `33.18 MB` (~2.8 ms) |
| 2 | Synchronous `vkWaitForFences` on graphics queue | 0.5–1.5 ms | 1.0–3.0 ms |
| 3 | `vkMapMemory` + `memcpy` into heap `Vec<u8>` | `8.29 MB` (~0.4 ms) | `33.18 MB` (~1.8 ms) |
| 4 | CPU `rgbx_to_nv12` (`ColorConvertPool` read RGBx + write NV12) | `11.4 MB` (~0.8 ms) | `45.6 MB` (~2.5–4.5 ms) |
| 5 | PCIe HtoD upload (`rusty_nvenc::PinnedBuffer` / `ffmpeg` stdin pipe) | `3.11 MB` (~0.3 ms) | `12.44 MB` (~1.1 ms) |
| 6 | Allocation/condvar/pipe scheduling jitter | 0.5–1.5 ms | 1.0–2.5 ms |
| **Total Added Latency (excluding render & encode)** | **3.2–5.7 ms** | **10.2–15.7 ms** |
| **Total Memory + PCIe Traffic per Frame** | **~31.1 MB/frame** | **~124.4 MB/frame** |
| **Bandwidth @ 60 FPS (1 VM / 4 VMs)** | **1.87 GB/s / 7.5 GB/s** | **7.46 GB/s / 29.9 GB/s** |
| **Bandwidth @ 120 FPS (1 VM / 4 VMs)** | **3.73 GB/s / 14.9 GB/s** | **14.9 GB/s / 59.7 GB/s** |

At 4K@60fps, CPU readback alone consumes more than half of the 16.6 ms frame budget and saturates host RAM bandwidth once 3–4 VMs run concurrently. At 4K@120fps (8.33 ms budget), CPU readback is physically impossible.

### 2.2 Helios Zero-Copy Present Architecture

Helios keeps swapchain images exclusively in device-local VRAM and hands off lightweight synchronization metadata to `infinigpu-host`:

```mermaid
flowchart LR
    subgraph Guest["Guest VM (Linux / Windows)"]
        App["App / DXVK / VKD3D / Zink"] --> ICD["helios-vk-icd"]
        ICD -->|"Async PresentSwapchain<br/>(FLAG_END_OF_FRAME, 0 RTT)"| SHM["helios-shm Ring"]
        FB["HostStatusBlock CL2 +<br/>sync_slots (Spec 02)"] -.->|"VSync/VRR Pacing"| ICD
    end

    subgraph Host["Host (Out-of-Process Daemons)"]
        SHM --> HHost["helios-host<br/>(Per-VM VkDevice)"]
        HHost -->|"1. Layout barrier + Signal<br/>Timeline Sem (RenderDone)"| GPU["Host GPU VRAM<br/>Swapchain VkImage[0..N-1]"]
        HHost -->|"2. 64B PresentSlot (HPRS)<br/>(/run/helios/present.sock)"| Enc["infinigpu-host<br/>Zero-Copy Encoder"]
        GPU -->|"Opaque FD -> CUDA Array<br/>OR Same-VkDevice Compute<br/>OR Explicit-Modifier DMA-BUF"| Enc
        Enc -->|"3. GPU RGBx->NV12 (0.15ms)<br/>4. Signal Timeline Sem (EncodeDone)<br/>5. HW Encode (NVENC/VkVideo/VAAPI)"| Net["Compressed Bitstream<br/>H.264 / HEVC / AV1"]
        Enc -.->|"48B PresentAck -> HostStatusBlock"| FB
    end
```

#### One-Time Swapchain Export vs. Per-Frame Handoff (Zero Per-Frame FD Churn)

Exporting and importing `VkDeviceMemory` / `VkSemaphore` file descriptors is expensive (~200–800 µs per syscall + kernel object import). Helios **never** exports or imports FDs per frame:
1. **At `vkCreateSwapchainKHR` (once per swapchain lifetime / resize):**
   - `helios-host` allocates `N` swapchain images (`N = clamp(minImageCount, 2, 8)`, default `3` for triple buffering).
   - Each image `i` gets its own dedicated `VkDeviceMemory` allocation (`VkMemoryDedicatedAllocateInfo` — **mandatory** for NVIDIA opaque FD / CUDA interop and AMD/Intel DMA-BUF modifier stability).
   - `helios-host` creates **one exportable Vulkan timeline semaphore** (`present_timeline_sem`, initial value `0`, with `VkExportSemaphoreCreateInfo { handleTypes: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT }`) shared across the swapchain (plus an optional binary `SYNC_FD` semaphore per slot when VAAPI `dma_buf` sync-file export is active) and binds two dedicated slots in `HostStatusBlock::sync_slots[0..480]` (Spec 02 §3.2): `timeline_sync_slot` (for `present_timeline_sem` counter) and `present_id_sync_slot` (for per-swapchain `VK_KHR_present_id` / `vkWaitForPresentKHR`).
   - **Seamless Resize (`oldSwapchain`):** If `VkSwapchainCreateInfoKHR::oldSwapchain != VK_NULL_HANDLE`, `OP_WSI_CREATE_SWAPCHAIN` carries `old_swapchain_handle`. `helios-host` marks `oldSwapchain` as retired (future `vkAcquireNextImageKHR` on `oldSwapchain` returns `VK_ERROR_OUT_OF_DATE_KHR`), allocates and registers the new swapchain images under the new `surface_id`, and keeps `oldSwapchain`'s already-presented in-flight images alive until drained. On the first `PresentSlot` of the new swapchain, `helios-host` sets `PRESENT_FLAG_FORCE_IDR` so `infinigpu-host` switches encoder resolution cleanly on a keyframe with zero black flash; `UnregisterSurface` for `oldSwapchain` runs once `vkDestroySwapchainKHR(oldSwapchain)` drains.
   - For each swapchain image `i in 0..N`, `helios-host` sends a `RegisterSwapchainImage` message (`magic = b"HPRS"`, `msg_type = 1`, Spec 05 §4.3) with `SCM_RIGHTS` FDs `[image_fd, timeline_sem_fd]` (where `timeline_sem_fd` is attached on `image_index == 0` with `REG_FLAG_HAS_TIMELINE_SEM` set) over the shared host-local `SOCK_SEQPACKET` Unix domain socket `/run/helios/present.sock` (`mode 0660`, verified via `SO_PEERCRED`).
   - `infinigpu-host` imports all `N` images and the timeline semaphore **once**, caches them under `(vm_id_hash, surface_id)`, and replies with `PresentAck { status: 0 = Ok | 1 = FallbackToStagingRequired }`.
2. **At `vkQueuePresentKHR` (every frame, hot path):**
   - `helios-host` sends only a fixed **64-byte `PresentSlot`** (`msg_type = 2`; zero FDs on OpaqueFd/VulkanVideo, zero pixel copies, ~2 µs IPC).
3. **At `vkDestroySwapchainKHR` (once):**
   - `helios-host` sends `UnregisterSurface` (`msg_type = 4`) and waits (bounded by a 250 ms watchdog) for `infinigpu-host` to finish any in-flight encode before freeing the `VkImage`s, `VkDeviceMemory`, and `VkSemaphore`.

### 2.3 Exact Multi-Vendor Export, Modifier & Stride Contract (Immune to NVIDIA `620.85` Bug)

Why the NVIDIA `620.85` bug happened in `virglrenderer` / QEMU D-Bus:
- QEMU's `virtio-vga-gl` / EGL exported linear surfaces using `EGL_DMA_BUF_PLANE0_PITCH_EXT` without explicit DRM format modifier negotiation (`DRM_FORMAT_MOD_INVALID`). At widths not divisible by 64 pixels (e.g., `500 px * 4 B = 2000 B`), NVIDIA's linear pitch alignment (`256 B` -> `2048 B`) diverged from the consumer's assumed tight stride (`2000 B`), causing diagonal row skew.

Helios eliminates this class of bug permanently across all three GPU vendors via a clean `ZeroCopyEncoderBackend` trait with **vendor-optimal primary paths** and **strict explicit-layout invariants**:

#### Path 1: NVIDIA Primary — `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` -> CUDA -> NVENC (Zero EGL, Zero Linear Pitch)
- **Swapchain `VkImage` creation on `helios-host`:**
  - `tiling`: `VK_IMAGE_TILING_OPTIMAL` (native GPU block-linear tiling — maximum render & texture bandwidth, no linear stride overhead!).
  - `usage`: `COLOR_ATTACHMENT | TRANSFER_SRC | TRANSFER_DST | SAMPLED | STORAGE` (filtered by format properties).
  - `pNext`: `VkExternalMemoryImageCreateInfo { handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT }`.
  - Allocation: `VkExportMemoryAllocateInfo { handleTypes: OPAQUE_FD_BIT }` + `VkMemoryDedicatedAllocateInfo { image }` + `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`.
  - Export FD once via `vkGetMemoryFdKHR(OPAQUE_FD_BIT)`.
  - Device UUID match check: `helios-host` and `infinigpu-host` share the same host GPU enumeration (`gpu_index`), and `infinigpu-host` verifies `VkPhysicalDeviceIDProperties::deviceUUID` matches `cuDeviceGetUuid` for `gpu_index` before importing any `OPAQUE_FD` (required by Vulkan/CUDA external memory spec; falls back cleanly to `FallbackToStagingRequired` on mismatch!).
- **Import on `infinigpu-host` (dynamically loaded `libcuda.so.1` + `libnvidia-encode.so.1`):**
  1. `cuImportExternalMemory(&ext_mem[i], &CUDA_EXTERNAL_MEMORY_HANDLE_DESC { type: CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD, handle.fd: image_fd, size: allocation_size, flags: 0 })`.
  2. **Timeline Semaphore Import (CRITICAL — CUDA >= 11.2):** Import `timeline_sem_fd` (exported from Vulkan via `vkGetSemaphoreFdKHR(VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT)`) using **`CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD`** (**NOT** `CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD`, which is binary-only!):
     `cuImportExternalSemaphore(&cuda_sem, &CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC { type: CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD, handle.fd: timeline_sem_fd, flags: 0 })`.
  3. `cuExternalMemoryGetMappedMipmappedArray(&mip_arr[i], ext_mem[i], &CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC { offset: 0, arrayDesc: { Width, Height, Depth: 0, Format: CU_AD_FORMAT_UNSIGNED_INT8, NumChannels: 4, Flags: 0 }, numLevels: 1 })`.
  4. `cuMipmappedArrayGetLevel(&cuda_arr[i], mip_arr[i], 0)` + bind a `CUtexObject` (`CU_RESOURCE_TYPE_ARRAY`, `CU_TR_FILTER_MODE_POINT`, `CU_TRSF_READ_AS_INTEGER`).
  5. Allocate a small pool of 2 device-local NV12 buffers (`CUdeviceptr`, 256-byte pitched via `cuMemAllocPitch`) and register them once with NVENC (`nvEncRegisterResource(NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR, NV_ENC_BUFFER_FORMAT_NV12)`).
  6. **Per frame on `encode_stream` (non-blocking GPU queue):**
     - `cuWaitExternalSemaphoresAsync(&cuda_sem, &CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS { params.fence.value = wait_timeline_value, flags: 0 }, 1, encode_stream)`.
     - Launch PTX CUDA kernel `helios_rgbx_to_nv12_bt709` (~0.12 ms at 4K on RTX A5000) reading `CUtexObject(cuda_arr[i])` (handles both `BGRA` and `RGBA`, sRGB/linear, BT.709/BT.601, odd dimensions padded cleanly to even NV12 bounds) and writing `nv12_devptr[slot]`.
     - `cuSignalExternalSemaphoresAsync(&cuda_sem, &CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS { params.fence.value = signal_timeline_value, flags: 0 }, 1, encode_stream)` — **swapchain image `i` is immediately released back to the guest VM after 0.12 ms**, overlapping NVENC hardware encoding of `nv12_devptr[slot]` with the guest's next rendered frame!
     - `nvEncMapInputResource` -> `nvEncEncodePicture` (CUDA stream synchronized via `nvEncSetIOCudaStreams`) -> `nvEncLockBitstream` (copies only the tiny ~30–150 KB compressed H.264/HEVC/AV1 bitstream to CPU!).
- **Why immune to NVIDIA `620.85` pitch bug:** No linear layout, no EGL, and no `EGL_DMA_BUF_PLANE0_PITCH_EXT` ever exist in this path. CUDA reads the exact hardware-tiled `CUarray` using the driver's internal pitch/swizzle metadata.

#### Path 2: Universal Multi-Vendor — Native Vulkan Video (`VK_KHR_video_encode_queue` on NVIDIA, AMD, Intel)
- **When selected:** Default on AMD/Intel GPUs supporting `VK_KHR_video_encode_h264` / `h265` / `av1` (RADV Mesa >= 24.1, ANV Mesa >= 24.2), and primary zero-copy fallback on NVIDIA when CUDA is absent or disabled.
- **Zero-Copy Flow:**
  - `infinigpu-host` imports the swapchain image via `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` (or shares the `VkImage` directly if co-hosted on the same `VkDevice`) and imports `present_timeline_sem` via `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`.
  - A 40-line SPIR-V compute shader (`rgbx_to_nv12.comp`) converts the imported `VK_IMAGE_TILING_OPTIMAL` RGBx image directly into a `VK_FORMAT_G8_B8R8_2PLANE_420_UNORM` NV12 `VkImage` (`VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR | STORAGE_BIT`) on the compute queue, waiting on `render_done_value` and signaling `encode_done_value` (releasing the swapchain image immediately) + internal `nv12_ready_value`.
  - The Vulkan Video encode queue (`VK_QUEUE_VIDEO_ENCODE_BIT_KHR`) waits on `nv12_ready_value`, runs `vkCmdEncodeVideoKHR`, and writes compressed NALUs/OBUs into a small host-visible bitstream `VkBuffer`.
  - **100% vendor-neutral, zero CPU pixel copies, zero FFmpeg subprocess, zero EGL.**

#### Path 3: AMD VCN & Intel QuickSync — Explicit-Modifier DMA-BUF -> `libva` Direct Encode
- **When selected:** On AMD/Intel hosts where `VK_KHR_video_encode_queue` is unavailable for the requested codec (e.g., AV1 on older Mesa) or VAAPI outperforms Vulkan Video.
- **Explicit Modifier & Pitch Negotiation (Strict Invariant — Zero Stride Skew):**
  1. At `CreateSwapchain`, `helios-host` queries `vkGetPhysicalDeviceFormatProperties2` chained with `VkDrmFormatModifierPropertiesListEXT`.
  2. Filters to modifiers supporting `VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT` intersected with VAAPI-supported modifiers (preferring GPU-tiled modifiers like AMD DCC/displayable or Intel CCS/Y-tiled; falling back to `DRM_FORMAT_MOD_LINEAR` only if tiled is rejected). **`DRM_FORMAT_MOD_INVALID` (`0x00ffffffffffffff`) is strictly forbidden.**
  3. Creates the swapchain `VkImage` with `tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT`, `VkImageDrmFormatModifierListCreateInfoEXT`, and `VkExternalMemoryImageCreateInfo { handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT }`.
  4. Queries the exact chosen modifier via `vkGetImageDrmFormatModifierPropertiesEXT` and queries plane 0 (and any auxiliary metadata planes `1..plane_count`) via `vkGetImageSubresourceLayout` (`aspectMask = VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT << p`), recording exact `stride = rowPitch`, `plane_count`, and `offset` into `RegisterSwapchainImage` (with `(plane_count - 1)` trailing `ExtraPlaneLayout` records when `flags & REG_FLAG_MULTI_PLANE != 0` for multi-planar/compressed CCS/DCC modifiers).
  5. Exports DMA-BUF FD once via `vkGetMemoryFdKHR(DMA_BUF_BIT_EXT)`.
  6. `infinigpu-host` imports directly into `libva` using `VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2` (`VADRMPRIMESurfaceDescriptor`), populating `objects[p].fd`, `objects[p].drm_format_modifier = modifier`, `layers[0].pitch[p] = row_pitch[p]`, and `layers[0].offset[p] = offset[p]` verbatim.
  7. Uses VAAPI VPP (`VAProcPipelineParameterBuffer`) on GPU for RGBx->NV12 CSC, followed by `vaBeginPicture`/`vaRenderPicture`/`vaEndPicture` -> `vaMapBuffer` on the compressed bitstream buffer only. Eliminates `vaapi_encoder.rs`'s legacy `ffmpeg` raw-BGRA stdin pipe completely!

#### Automatic Graceful Fallback Chain (Never Fail)
For any host GPU, `infinigpu-host` selects the highest-tier working zero-copy backend at swapchain registration:
- **NVIDIA:** `CudaOpaqueFdNvenc` -> `VulkanVideoOpaqueFd` -> `VulkanVideoDmaBuf` -> `StagingReadbackNvenc` -> `RawBgra`
- **AMD / Intel:** `VulkanVideoOpaqueFd` -> `VaapiDmaBufPrime2` -> `StagingReadbackVaapi` -> `RawBgra`

### 2.4 Synchronization State Machine (Zero Tearing, Zero GPU-Encoder Races)

Every swapchain maintains a monotonic `frame_seq: u64` (starts at `0`) and one shared exportable Vulkan **timeline semaphore** (`present_timeline_sem`, initial value `0`). For frame `k = 1, 2, ...`, two exact milestones are defined:
- `render_done_val(k) = 2 * k - 1` (odd values: `1, 3, 5, ...`) — GPU has finished rendering into `img[image_index]` and released it for external access.
- `encode_done_val(k) = 2 * k` (even values: `2, 4, 6, ...`) — Encoder has finished reading `img[image_index]` (after the ~0.15 ms GPU RGBx->NV12 copy, not waiting for bitstream entropy coding!) and `img[image_index]` is safe to reuse.

**Exact per-frame sequence:**
1. **Guest `vkQueuePresentKHR`:** Guest submits `PresentSwapchain { swapchain_id, image_index, wait_semaphores[], present_id }` into the `helios-shm` command ring (fire-and-forget in `DirectZeroCopy`).
2. **`helios-host` handoff submission (`vkQueueSubmit2`):**
   - Records a tiny pre-allocated handoff command buffer performing a `VkImageMemoryBarrier2`:
     - `srcStageMask = ALL_COMMANDS`, `srcAccessMask = MEMORY_WRITE`
     - `dstStageMask = BOTTOM_OF_PIPE` (for external queue family release), `dstAccessMask = NONE`
     - `oldLayout = PRESENT_SRC_KHR` -> `newLayout = GENERAL` (required for CUDA external array / cross-API interop; or `SHADER_READ_ONLY_OPTIMAL` for same-device Vulkan Video)
     - `srcQueueFamilyIndex = primary_qf`, `dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL` (mandatory per Vulkan spec Section 7.7.4 for cross-API / cross-process external memory visibility!)
   - Submits via `vkQueueSubmit2`:
     - **Wait semaphores:** all guest `wait_semaphores` (binary or timeline) at `VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT`.
     - **Signal semaphores:** `present_timeline_sem` with value `render_done_val(k)` (plus `sync_fd_bin_sem[image_index]` if VAAPI `SYNC_FD` path is active).
   - Stores `slot_busy_until[image_index] = encode_done_val(k)`.
   - Sends 64-byte `PresentSlot` (`msg_type = 2`) over `/run/helios/present.sock` to `infinigpu-host`.
3. **`infinigpu-host` encoder execution:**
   - **CUDA/NVENC:** `cuWaitExternalSemaphoresAsync` (`CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD`, `CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS::params.fence.value = wait_timeline_value`) -> `helios_rgbx_to_nv12_bt709` -> `cuSignalExternalSemaphoresAsync` (`CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS::params.fence.value = signal_timeline_value`) -> NVENC encode from private `nv12_devptr`.
   - **Vulkan Video:** Compute `vkQueueSubmit2` waits on `wait_timeline_value`, runs `rgbx_to_nv12.comp`, signals `signal_timeline_value` + internal NV12 semaphore -> Video encode queue encodes NV12.
   - **VAAPI DMA-BUF:** Exports `sync_fd` from `sync_fd_bin_sem[image_index]` via `vkGetSemaphoreFdKHR(SYNC_FD_BIT)`, passes `sync_fd` with `PresentSlot` (`flags & PRESENT_FLAG_HAS_SYNC_FD != 0`) or polls `sync_fd` with `POLLIN`, runs VAAPI VPP RGBx->NV12 + encode, then calls `vkSignalSemaphore(present_timeline_sem, signal_timeline_value)` from host CPU immediately after VPP/VAAPI finishes reading the imported surface.
   - Sends 48-byte `PresentAck` (`msg_type = 3`) back to `helios-host` carrying `encoder_queue_depth`, `encode_complete_ns`, and `target_refresh_mhz`; `helios-host` mirrors these into `HostStatusBlock` CL2 (`0x0080..0x00C0`) and updates both `HostStatusBlock::sync_slots[sc.timeline_sync_slot]` and `HostStatusBlock::sync_slots[sc.present_id_sync_slot]` with `Ordering::Release`.
   - **Watchdog / Dropped-Frame Safety:** If a viewer disconnects or `MAILBOX` supersedes an unencoded frame `k`, `infinigpu-host` (or `helios-host`'s 100 ms encoder watchdog) explicitly signals `present_timeline_sem` to `signal_timeline_value` via `vkSignalSemaphore` and updates `sync_slots[sc.timeline_sync_slot]` (and `present_id_sync_slot` if non-zero) so the guest VM **never deadlocks** waiting on a stale slot.
4. **Image reuse & acquire barrier (CRITICAL Vulkan Layout Invariant):**
   - Before `helios-host` executes `OP_WSI_ACQUIRE_SYNC` for `image_index` on a subsequent frame, it ensures `present_timeline_sem >= slot_busy_until[image_index]` (via a GPU timeline wait on the queue or non-blocking `vkGetSemaphoreCounterValue` check) and records the matching `VK_QUEUE_FAMILY_EXTERNAL -> primary_qf` acquire barrier transitioning **`oldLayout = VK_IMAGE_LAYOUT_GENERAL` -> `newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR`** (NEVER `COLOR_ATTACHMENT_OPTIMAL`, because guest Vulkan apps/DXVK/VKD3D legally transition acquired swapchain images from `PRESENT_SRC_KHR` or `UNDEFINED`; leaving it in `COLOR_ATTACHMENT_OPTIMAL` would violate `VUID-VkImageMemoryBarrier2-oldLayout-01197`!).

### 2.5 Exact Binary IPC Structs (`helios-host` <-> `infinigpu-host`, `/run/helios/present.sock`)

Shared verbatim with Spec 05 §4.3 (`SOCK_SEQPACKET`, mode `0660`, verified via `SO_PEERCRED`), all IPC structs are `#[repr(C)]`, little-endian, fixed-width (zero `usize` or pointer fields), and validated before use:

```rust
pub const HELIOS_PRESENT_MAGIC: [u8; 4] = *b"HPRS";

// RegisterSwapchainImage::flags bits
pub const REG_FLAG_OPAQUE_FD: u16        = 1 << 0; // 0 = DMA_BUF_FD, 1 = OPAQUE_FD
pub const REG_FLAG_HAS_TIMELINE_SEM: u16 = 1 << 1; // SCM_RIGHTS carries [image_fd, timeline_sem_fd]
pub const REG_FLAG_MULTI_PLANE: u16      = 1 << 2; // Trailing ExtraPlaneLayout[1..3] appended

// PresentSlot::flags bits
pub const PRESENT_FLAG_FORCE_IDR: u16      = 1 << 0;
pub const PRESENT_FLAG_RESIZE_PENDING: u16 = 1 << 1;
pub const PRESENT_FLAG_HAS_SYNC_FD: u16    = 1 << 2; // Optional 1 sync_fd via SCM_RIGHTS (VAAPI)
pub const PRESENT_FLAG_HDR10: u16          = 1 << 3;

/// msg_type = 1: Sent ONCE per swapchain image on creation/resize over `/run/helios/present.sock`
/// with `SCM_RIGHTS` FDs `[image_fd]` (or `[image_fd, timeline_sem_fd]` when `REG_FLAG_HAS_TIMELINE_SEM`).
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
    pub stride: u32,              // offset 120: exact VkSubresourceLayout::rowPitch (plane 0)
    pub plane_count: u8,          // offset 124: 1..=4 (default 1; if > 1, REG_FLAG_MULTI_PLANE set)
    pub _pad_stride: [u8; 3],     // offset 125: explicit 8-byte alignment padding (zeroed)
    pub offset: u64,              // offset 128: exact VkSubresourceLayout::offset (plane 0)
    pub allocation_size: u64,     // offset 136: total VkDeviceMemory allocation size
    pub memory_type_index: u32,   // offset 144
    pub gpu_index: u32,           // offset 148: host GPU index (UUID verified against CUDA/Vulkan)
} // 152 bytes (`bytemuck::Pod`-legal, zero implicit padding, exact match with Spec 05 §4.3)

/// Trailing descriptor appended `(plane_count - 1)` times immediately after `RegisterSwapchainImage`
/// when `REG_FLAG_MULTI_PLANE` is set (for multi-planar or CCS/DCC compressed DMA-BUF modifiers).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExtraPlaneLayout {
    pub offset: u64,              // offset 0:  VkSubresourceLayout::offset for plane p (1..plane_count)
    pub stride: u32,              // offset 8:  VkSubresourceLayout::rowPitch for plane p
    pub _pad: u32,                // offset 12: explicit zeroed padding
} // Total: 16 bytes (`bytemuck::Pod`-legal)

/// msg_type = 2: Hot-path per-frame handoff (exact 64 bytes = 1 cache line, ZERO FDs on OpaqueFd/VkVideo).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PresentSlot {
    pub magic: [u8; 4],            // offset 0:  b"HPRS"
    pub msg_type: u16,             // offset 4:  2 = PresentSlot
    pub flags: u16,                // offset 6:  PRESENT_FLAG_*
    pub vm_id_hash: u64,           // offset 8
    pub surface_id: u64,           // offset 16
    pub image_index: u32,          // offset 24: 0..image_count
    pub reserved: u32,             // offset 28
    pub wait_timeline_value: u64,  // offset 32: render_done_val(k) = 2*k - 1
    pub signal_timeline_value: u64,// offset 40: encode_done_val(k) = 2*k
    pub present_id: u64,           // offset 48: from VkPresentIdKHR (0 if unused)
    pub guest_submit_ns: u64,      // offset 56: monotonic submit timestamp for latency HUD
} // Total: 64 bytes

/// msg_type = 3: Encoder -> `helios-host` acknowledgement & pacing feedback (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PresentAck {
    pub magic: [u8; 4],            // offset 0:  b"HPRS"
    pub msg_type: u16,             // offset 4:  3 = PresentAck
    pub status: u16,               // offset 6:  0=Ok, 1=FallbackToStagingRequired, 2=SurfaceNotFound
    pub surface_id: u64,           // offset 8
    pub image_index: u32,          // offset 16
    pub encoder_queue_depth: u32,  // offset 20
    pub present_id: u64,           // offset 24
    pub encode_complete_ns: u64,   // offset 32
    pub target_refresh_mhz: u32,   // offset 40: viewer refresh rate (e.g. 60_000, 120_000, 144_000)
    pub reserved: u32,             // offset 44: bit 0 = client_vrr_enabled
} // Total: 48 bytes

/// msg_type = 4: Sent on swapchain destroy, resize, or VM teardown (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UnregisterSurface {
    pub magic: [u8; 4],            // offset 0:  b"HPRS"
    pub msg_type: u16,             // offset 4:  4 = UnregisterSurface
    pub flags: u16,                // offset 6
    pub vm_id_hash: u64,           // offset 8
    pub surface_id: u64,           // offset 16
} // Total: 24 bytes
```

### 2.6 Explicit Fallback & Hybrid Present Modes

Helios supports four explicit present modes (`HeliosPresentMode`), selected per swapchain via `HELIOS_PRESENT_MODE` (`hybrid` [default], `direct`, `readback`, `tcp`):

| Mode | When Used | Pixel Path | Copies / Latency | Compositing |
|------|-----------|------------|------------------|-------------|
| **`DirectZeroCopy`** | Headless surfaces, fullscreen/borderless apps, Wayland compositor-on-Helios, or `HELIOS_PRESENT_MODE=direct` | Host `VkImage` -> GPU Encoder directly | **0 CPU copies**, <0.5 ms handoff | Streams full surface directly to `infinigpu-client` |
| **`ReadbackShm`** | Windowed desktop apps (Wayland/X11/Win32) when `ivshmem` + `COHERENT_SHM` are active | Host `vkCmdCopyImageToBuffer(bufferRowLength=0)` directly into a **guest-allocated `COHERENT_SHM` `VkBuffer` handle** (`readback_buffer_handle` passed in `OP_WSI_PRESENT`, Spec 03) — fits full 1080p (`8.29 MiB`) and 4K (`33.18 MiB`) frames in guest-mapped BAR2 with **0 host `memcpy`** (avoiding Spec 02's `1 MiB` `H2G` Bulk Arena cap!). Falls back to chunked horizontal strips over `H2G` Bulk Arena (`<= sub_arena_cap / 2`) or stream (`<= 16 MiB` `MAX_STREAM_PACKET_LEN`) if `COHERENT_SHM` is disabled. | 1 GPU DtoH directly into guest-visible `COHERENT_SHM` (**0 extra host `memcpy`**), ~1.5–3 ms at 1080p | Full local desktop window compositing (move, resize, overlap) |
| **`HybridPresent`** *(Default)* | Desktop VMs (Linux & Windows) | Starts windowed apps in `ReadbackShm`; **auto-promotes** to `DirectZeroCopy` on fullscreen entry and **auto-demotes** back to `ReadbackShm` on Alt-Tab / un-fullscreen | Best of both worlds: windowed UX + zero-copy 4K@120/240Hz fullscreen gaming/CAD | Seamless transition (<1 frame) |
| **`ReadbackTcpFallback`** | Guests without `ivshmem` (pure `AF_VSOCK:9455` or `TCP+TLS:9456`) | Tight-stride (`width * 4`) readback chunked into `<= 16 MiB` (`MAX_STREAM_PACKET_LEN`) horizontal strips over `AF_VSOCK` / TCP+TLS (matching proven `infinigpu-vk-icd` tight-stride contract) | Legacy fallback; never fails | Full local window compositing |

#### Hybrid Present Fullscreen Promotion Rules
The guest ICD inspects window geometry on `vkQueuePresentKHR` (debounced over 3 consecutive frames to avoid flicker during window drag/resize):
- **Windows (`Win32`):** Promotes to `DirectZeroCopy` when `GetWindowRect(hwnd)` covers `MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)`'s `MONITORINFO::rcMonitor` AND `GetForegroundWindow() == GetAncestor(hwnd, GA_ROOT)` (covers both exclusive and borderless-windowed DXVK/VKD3D games!).
- **Linux X11 (`XCB`):** Promotes when `_NET_WM_STATE` contains `_NET_WM_STATE_FULLSCREEN` AND window is mapped + focused (`_NET_ACTIVE_WINDOW`), or when window geometry equals root screen dimensions.
- **Linux Wayland:** Promotes when `swapchain.extent == primary_output_extent` and `HELIOS_PRESENT_MODE=hybrid`, OR **always `DirectZeroCopy`** when the guest Wayland compositor itself runs on Helios/Zink (entire desktop is one zero-copy swapchain!).
- **Seamless Mode Switch:** Because `helios-host` always allocates swapchain images with exportable memory + timeline semaphore when a zero-copy encoder is available, switching between `ReadbackShm` and `DirectZeroCopy` requires **zero swapchain recreation** (`VK_ERROR_OUT_OF_DATE_KHR` is not even needed!) — the per-frame `OP_WSI_PRESENT` packet simply carries a `mode: u8` flag. On promotion, `infinigpu-host` switches the active video stream source to the promoted `(vm_id_hash, surface_id)`; on demotion (Alt-Tab), `infinigpu-host` atomically switches back to the desktop display source (`dbus_bridge` / `IddCx`) and forces an IDR keyframe so there is zero visual glitch.

---

## 3. Linux Guest Stack (`libhelios_vk_icd.so`)

### 3.1 ICD Loader Negotiation & C ABI Contract

`libhelios_vk_icd.so` implements the Khronos Vulkan Loader-ICD interface cleanly with **zero hard link dependencies** on X11, Wayland, or libdrm (all WSI libraries are dynamically loaded via `dlopen` on demand so headless servers/containers work without GUI packages installed):

- **Exported Symbols:**
  - `vk_icdNegotiateLoaderICDInterfaceVersion(pSupportedVersion: *mut u32) -> VkResult`: Negotiates up to **v7** (gracefully supporting **v5, v6, v7** for Ubuntu 20.04–24.04+, Debian 12+, Fedora 39+, Arch).
  - `vk_icdGetInstanceProcAddr(instance, pName) -> PFN_vkVoidFunction`
  - `vk_icdGetPhysicalDeviceProcAddr(instance, pName) -> PFN_vkVoidFunction` (required by loader interface v4+/v7).
- **Dispatchable Handle Layout:** Every dispatchable object (`IcdInstance`, `IcdPhysicalDevice`, `IcdDevice`, `IcdQueue`, `IcdCommandBuffer`) is `#[repr(C)]` with `loader_magic: usize = 0x01CDC0DE` (`ICD_LOADER_MAGIC`) at byte offset `0`.
- **FFI Safety:** Every `extern "system"` symbol wraps its body in `ffi_guard` (`std::panic::catch_unwind`), guaranteeing a Rust panic can never unwind across the C ABI into an application or compositor.
- **Advertised Linux WSI Extensions:**
  - Instance: `VK_KHR_surface` (v25), `VK_KHR_wayland_surface` (v6), `VK_KHR_xcb_surface` (v6), `VK_KHR_xlib_surface` (v6), `VK_EXT_headless_surface` (v1), `VK_KHR_get_surface_capabilities2` (v1).
  - Device: `VK_KHR_swapchain` (v70), `VK_KHR_present_id` (v1), `VK_KHR_present_wait` (v1), `VK_GOOGLE_display_timing` (v1), `VK_KHR_incremental_present` (v2).
- **Multi-Process Guest SHM Ownership (Aligned with Spec 02):** Because each `QueuePairControl[q]` ring is strictly SPSC, concurrent Linux desktop processes (e.g., Wayland compositor + Blender + Chromium) MUST never share a single `cmd_head`. `libhelios_vk_icd.so` connects to `helios-guest-agent` over `/run/helios/guest-broker.sock` (`0660`, `video`/`render` group), which passes the validated `ivshmem` BAR2 FD via `SCM_RIGHTS` together with an exclusive lease of **disjoint `QueuePairControl[q]` indices** AND **disjoint `COHERENT_SHM` super-slab ranges**. If `helios-guest-agent` is not running (e.g., minimal container/headless), `libhelios_vk_icd.so` uses an exclusive `flock` on `/dev/helios-shm0` for standalone direct access; if all SHM queues are leased, secondary processes fall back transparently to `AF_VSOCK:9455`.
- **ICD Manifest (`/usr/share/vulkan/icd.d/helios_icd.x86_64.json`):**
  ```json
  {
    "file_format_version": "1.0.1",
    "ICD": {
      "library_path": "/usr/lib/x86_64-linux-gnu/libhelios_vk_icd.so",
      "api_version": "1.3.296",
      "is_portability_driver": false
    }
  }
  ```

### 3.2 Wayland WSI (`VK_KHR_wayland_surface`)

Building on the proven dynamic-`dlopen("libwayland-client.so.0")` pattern in `infinigpu-vk-icd/src/wsi.rs`, Helios upgrades Wayland presentation for production desktop performance:

1. **Isolated `wl_event_queue`:** Creates a private `wl_event_queue` + `wl_proxy_create_wrapper(display)` so ICD roundtrips and buffer-release events never interfere with the application's own Wayland event loop.
2. **Primary Windowed Path — Ring-Buffered `wl_shm` with Proper `wl_buffer.release` Tracking:**
   - Allocates a triple-buffered `memfd_create("helios-wl-shm", MFD_CLOEXEC)` pool (`3 * width * height * 4` bytes) mapped `PROT_READ | PROT_WRITE, MAP_SHARED`.
   - Registers a `wl_buffer_listener` on each `wl_buffer` to track `busy: AtomicBool` (`release` callback sets `busy = false`), eliminating tearing when compositors (`mutter`, `kwin`, `niri`, `sway`) hold the previous buffer during scanout.
   - Uses `wl_surface_damage_buffer` (Wayland `wl_surface` v4+, falling back to `wl_surface_damage` on v1–v3) so HiDPI fractional scaling (`scale != 1`) damages the exact pixel rect.
   - Supports `WL_SHM_FORMAT_XRGB8888` (opaque) and `WL_SHM_FORMAT_ARGB8888` (when `compositeAlpha` is `PRE_MULTIPLIED` / `POST_MULTIPLIED`).
   - Attaches a `wl_surface_frame` callback in `ReadbackShm` mode so `FIFO` windowed apps pace smoothly to the guest Wayland compositor's vsync.
3. **Zero-Compositor-Upload Optional Path — `zwp_linux_dmabuf_v1` (v3/v4):**
   - During registry binding, probes for `zwp_linux_dmabuf_v1` AND `/dev/udmabuf` (standard in Linux >= 5.15 kernels).
   - When both are available and compositor advertises `DRM_FORMAT_XRGB8888` + `DRM_FORMAT_MOD_LINEAR`, Helios wraps the `memfd` (`MFD_ALLOW_SEALING` + `F_SEAL_SHRINK`) via `UDMABUF_CREATE` ioctl into a real Linux `dma_buf` FD and creates `wl_buffer`s via `zwp_linux_dmabuf_v1::create_params` (`modifier = DRM_FORMAT_MOD_LINEAR`, `stride = width * 4`).
   - Benefit: Compositors like `niri`/`sway`/`kwin` import the DMA-BUF without an extra `glTexSubImage2D` CPU copy inside the compositor.
   - Falls back silently to `wl_shm` if `/dev/udmabuf` or `zwp_linux_dmabuf_v1` is absent or permission-denied.

### 3.3 XCB & Xlib WSI (`VK_KHR_xcb_surface` + `VK_KHR_xlib_surface`)

1. **Xlib Bridge (`VK_KHR_xlib_surface`):** Dynamically `dlopen("libX11-xcb.so.1")` and calls `XGetXCBConnection(dpy)` to convert `(Display*, Window)` into `(xcb_connection_t*, xcb_window_t)`, sharing 100% of the XCB presenter code. Required by legacy Xlib apps, GLX-via-Zink, Steam, and older SDL2/GLFW builds.
2. **Primary Windowed Path — `MIT-SHM` (`xcb_shm_put_image`):**
   - Dynamically loads `libxcb-shm.so.0` and queries `xcb_shm_query_version`.
   - Allocates a triple-buffered ring of `shmget(IPC_PRIVATE, size, IPC_CREAT | 0600)` + `shmat` segments attached via `xcb_shm_attach` (and cleans up immediately with `shmctl(IPC_RMID)` after Xorg attaches so segments never leak on crash!).
   - Copies tight-stride BGRA pixels into the next free SHM segment and submits a single 40-byte `xcb_shm_put_image` request (with `send_event = 1`), tracking `XCB_SHM_COMPLETION` events before reusing the segment.
   - **Performance gain:** ~10x faster than `xcb_put_image` at 1080p/4K (avoids copying 8–33 MB over the Unix X11 socket through the kernel!).
3. **Guaranteed Fallback — Strip-Chunked `xcb_put_image`:**
   - If `MIT-SHM` is unavailable (remote SSH/X11 forwarding or restricted IPC namespace), transparently falls back to the proven 1 MiB horizontal strip-chunked `xcb_put_image` path from `infinigpu-vk-icd/src/wsi.rs`.

### 3.4 Headless & GBM/Compositor WSI

- **`VK_EXT_headless_surface`:** Always runs in `DirectZeroCopy` mode (ideal for headless cloud rendering, CI visual regression tests, Blender CLI/Eevee rendering, and `helios-bench`).
- **Compositor-on-Helios (Zero-Copy Full Linux Desktop):** Because `libhelios_vk_icd.so` supports headless/DRM-less Mesa Zink (`kopper`) and Vulkan WSI, a guest Wayland compositor running on Helios/Zink can render the entire Linux desktop directly into a single `DirectZeroCopy` Helios swapchain — streaming the whole GNOME/KDE/Niri desktop at 4K@120Hz with **zero QEMU `virtio-vga-gl` / `virglrenderer` involvement**.

### 3.5 OpenGL 4.6 on Linux via Mesa Zink (Zero `virglrenderer`)

Linux CAD, creative, and desktop apps (Blender, FreeCAD, KiCad, Maya, GTK4, GNOME Shell, Qt6, Chromium/WebGL) require OpenGL 3.3–4.6 Core and Compatibility profiles. Instead of `virglrenderer` (which locks QEMU's main thread and only implements OpenGL over a synchronous virgl protocol), Helios runs **Mesa Zink** (OpenGL 4.6 -> Vulkan 1.3) directly on top of `libhelios_vk_icd.so`:

- **Environment activation (set globally in `/etc/environment.d/50-helios.conf`):**
  ```ini
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/helios_icd.x86_64.json
  MESA_LOADER_DRIVER_OVERRIDE=zink
  GALLIUM_DRIVER=zink
  MESA_GL_VERSION_OVERRIDE=4.6
  ZINK_DESCRIPTORS=lazy
  ```
- **Zink `kopper` WSI Integration:** Mesa >= 22.1's `kopper` loader inside Zink creates native Vulkan `VkSurfaceKHR` (`Wayland`/`XCB`) and `VkSwapchainKHR` objects directly on `libhelios_vk_icd.so`. OpenGL `eglSwapBuffers` / `glXSwapBuffers` therefore automatically inherits Helios's **Hybrid Present** and **Zero-Copy Present** pipeline with zero DRI2/DRI3 kernel GPU driver requirement!
- **Required Vulkan 1.3 Extensions for Full OpenGL 4.6 + Compatibility Profile in Zink** *(contract shared with Spec 03 `@arch-vulkan`)*:
  - Core Vulkan 1.3 (`dynamic_rendering`, `synchronization2`, `timeline_semaphore`, `maintenance4`, `inline_uniform_block`)
  - `VK_EXT_transform_feedback` (mandatory for OpenGL 3.0+ transform feedback)
  - `VK_EXT_conditional_rendering` (GL `ARB_conditional_render_inverted`)
  - `VK_EXT_vertex_attribute_divisor` (GL instanced arrays)
  - `VK_EXT_custom_border_color` (GL `GL_CLAMP_TO_BORDER` arbitrary colors)
  - `VK_EXT_extended_dynamic_state`, `VK_EXT_extended_dynamic_state2`, `VK_EXT_extended_dynamic_state3` (eliminates pipeline permutation stutter in Zink!)
  - `VK_EXT_provoking_vertex`, `VK_EXT_line_rasterization`, `VK_EXT_primitive_topology_list_restart`, `VK_EXT_color_write_enable`
  - `VK_EXT_robustness2` (`nullDescriptor` + out-of-bounds safety), `VK_KHR_push_descriptor`, `VK_EXT_shader_stencil_export`

---

## 4. Windows Guest Stack (`helios_vk_icd.dll` + DirectX 9/10/11/12 + OpenGL)

Windows guest GPU acceleration is where Mesa Venus has **zero** production story. Helios splits Windows support into **Phase A (Immediate, Production-Ready, Secure Boot ON, Zero Custom Kernel Signing)** and **Phase B (Kernel / WDDM Long-Term Roadmap)**.

### 4.1 Phase A: Immediate Production Stack (Zero Custom Kernel Signing)

Phase A delivers **full Vulkan 1.3, DirectX 8/9/10/11 (DXVK), DirectX 12 (VKD3D-Proton), OpenGL 4.6 (Zink/Mesa-on-Vulkan), and WebGL (ANGLE-Vulkan)** on stock Windows 10 & Windows 11 VMs with **Secure Boot & HVCI enabled** and **zero custom kernel driver signing**.

```
┌────────────────────────────────────────────────────────────────────────────┐
│                        Windows 10 / 11 Guest VM                            │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌───────────────────┐  │
│  │ Native Vulkan│ │ DX8/9/10/11  │ │  DirectX 12  │ │ OpenGL 4.6 / WebGL│  │
│  │  Apps/Games  │ │  Apps/Games  │ │  Apps/Games  │ │ Blender/CAD/Chrome│  │
│  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ └─────────┬─────────┘  │
│         │                ▼                ▼                   ▼            │
│         │         ┌────────────┐   ┌─────────────┐     ┌──────────────┐    │
│         │         │    DXVK    │   │VKD3D-Proton │     │ Zink / ANGLE │    │
│         │         │d3d9/11/dxgi│   │ d3d12 + dxgi│     │opengl32/EGL  │    │
│         │         └──────┬─────┘   └──────┬──────┘     └──────┬───────┘    │
│         └────────────────┴────────────────┴───────────────────┘            │
│                                    ▼                                       │
│                    Khronos vulkan-1.dll Loader                             │
│          (HKLM\SOFTWARE[\WOW6432Node]\Khronos\Vulkan\Drivers)              │
│                                    ▼                                       │
│          helios_vk_icd.dll (x64) / helios_vk_icd_x86.dll (x86)             │
│           [Win32 WSI + Hybrid/DirectZeroCopy + Frame Pacing]               │
│                                    ▼                                       │
│    ┌────────────────────────────────────────────────────────────────┐      │
│    │   Transport Auto-Selection (Zero Custom Kernel Signing!):      │      │
│    │   1. WHQL-signed virtio-win `ivshmem.sys` (Zero-Copy SHM Ring) │      │
│    │      via HeliosGuestAgent broker / direct BAR2 mmap            │      │
│    │   2. WHQL-signed virtio-win `viosock.sys` (AF_VSOCK fallback)  │      │
│    │   3. TCP_NODELAY + TLS 1.3 (Universal fallback)                │      │
│    └────────────────────────────────────────────────────────────────┘      │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼ (ivshmem BAR2 / vhost-vsock / TCP)
                           helios-host -> infinigpu-host
```

#### 4.1.1 Dual-Architecture User-Mode Vulkan ICD (`x64` + `x86` WOW64)
Many Windows DX9/DX10/DX11 games, CAD plugins, and Steam titles remain 32-bit (`x86`). Helios ships both:
- `C:\Program Files\Infinibay\Helios\bin\helios_vk_icd.dll` (`x86_64-pc-windows-gnu` / `msvc`)
- `C:\Program Files\Infinibay\Helios\bin\helios_vk_icd_x86.dll` (`i686-pc-windows-gnu` / `msvc`)

Because Helios's wire protocol (`helios-proto`) and SHM ring (`helios-shm`) use strictly fixed-width `u32`/`u64`/`i32` fields (zero `usize` or raw host pointers on the wire), 32-bit and 64-bit guest processes communicate identically with the 64-bit Linux `helios-host`!

**Windows Registry Registration:**
- 64-bit: `HKLM\SOFTWARE\Khronos\Vulkan\Drivers` -> `REG_DWORD` `"C:\Program Files\Infinibay\Helios\bin\helios_vk_icd.json" = 0`
- 32-bit (WOW64): `HKLM\SOFTWARE\WOW6432Node\Khronos\Vulkan\Drivers` -> `REG_DWORD` `"C:\Program Files\Infinibay\Helios\bin\helios_vk_icd_x86.json" = 0`
- Exports: `vk_icdNegotiateLoaderICDInterfaceVersion` (v5/v7), `vk_icdGetInstanceProcAddr`, `vk_icdGetPhysicalDeviceProcAddr`, `vk_icdEnumerateAdapterLUID` (returns a deterministic synthetic LUID derived from the host GPU's `deviceUUID[0..8]` when no WDDM adapter is bound so Vulkan loader v6/v7 and DXVK's DXGI adapter enumeration succeed cleanly).

#### 4.1.2 Zero-Copy `ivshmem` Shared Memory on Windows via Microsoft-Signed `virtio-win` Driver
**Key Architectural Breakthrough:** Writing and WHQL-signing a custom Windows PCI kernel driver costs months and requires an EV certificate + Microsoft Partner Center HLK submission. Instead, Red Hat's open-source **`virtio-win.iso`** (which Infinibay already uses for VirtIO-Net/Storage/Balloon/QXL!) ships **Microsoft WHQL / Attestation-Signed** KMDF drivers for BOTH:
1. **`ivshmem.sys` (`ivshmem.inf`)** — PCI Vendor `0x1AF4`, Device `0x1110`, Revision `0x01` (QEMU `-device ivshmem-plain` and `-device ivshmem-doorbell`).
2. **`viosock.sys` (`viosock.inf`)** — VirtIO Socket (`AF_VSOCK`) Winsock provider for Windows guests (used both as auxiliary low-latency wakeup doorbell for `ivshmem-plain` and as Tier-2 transport fallback!).

**Exact `ivshmem.sys` User-Mode Mapping Sequence & Real-World Caveats:**
1. **Device Discovery:** Enumerate `GUID_DEVINTERFACE_IVSHMEM` (`{df576976-569d-4672-95a0-f87e4cea9d20}`) via `SetupDiGetClassDevsW(DIGCF_PRESENT | DIGCF_DEVICEINTERFACE)` -> `SetupDiEnumDeviceInterfaces` -> `SetupDiGetDeviceInterfaceDetailW`.
2. **Open Device:** `CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL)`.
3. **Query BAR2 Size:** `DeviceIoControl(h, IOCTL_IVSHMEM_REQUEST_SIZE, ...)` where:
   - `IOCTL_IVSHMEM_REQUEST_PEERID = CTL_CODE(FILE_DEVICE_UNKNOWN, 0x800, METHOD_BUFFERED, FILE_ANY_ACCESS)` (`0x00222000`)
   - `IOCTL_IVSHMEM_REQUEST_SIZE   = CTL_CODE(FILE_DEVICE_UNKNOWN, 0x801, METHOD_BUFFERED, FILE_ANY_ACCESS)` (`0x00222004`) -> returns `u64` (e.g., `256 MiB` or `512 MiB` BAR2 size).
   - `IOCTL_IVSHMEM_REQUEST_MMAP   = CTL_CODE(FILE_DEVICE_UNKNOWN, 0x802, METHOD_BUFFERED, FILE_ANY_ACCESS)` (`0x00222008`)
   - `IOCTL_IVSHMEM_RELEASE_MMAP   = CTL_CODE(FILE_DEVICE_UNKNOWN, 0x803, METHOD_BUFFERED, FILE_ANY_ACCESS)` (`0x0022200C`)
   - `IOCTL_IVSHMEM_RING_DOORBELL  = CTL_CODE(FILE_DEVICE_UNKNOWN, 0x804, METHOD_BUFFERED, FILE_ANY_ACCESS)` (`0x00222010`) *(only when `vectors > 0`, i.e., `ivshmem-doorbell`)*
   - `IOCTL_IVSHMEM_REGISTER_EVENT = CTL_CODE(FILE_DEVICE_UNKNOWN, 0x805, METHOD_BUFFERED, FILE_ANY_ACCESS)` (`0x00222014`) *(only when `vectors > 0`)*
4. **Mapping Cache Mode (Critical Correctness Requirement):**
   - Pass `IVSHMEM_MMAP_CONFIG { cacheMode: IVSHMEM_CACHE_CACHED (1) }` to `IOCTL_IVSHMEM_REQUEST_MMAP` (returning `IVSHMEM_MMAP { peerID: u16, size: u64, ptr: *mut c_void, vectors: u16 }`).
   - **Why `IVSHMEM_CACHE_CACHED` (Write-Back) is mandatory on x86_64 KVM:** QEMU's `ivshmem-plain` BAR2 is backed by host RAM (`memory-backend-file` in `/dev/shm/helios/<vm-id>`). On x86_64 KVM, EPT maps guest BAR2 to host DRAM with full hardware cache coherency between guest vCPUs and host CPUs. Lock-free atomic operations (`Acquire`/`Release` on ring `head`/`tail`) and bulk readback require Write-Back (`IVSHMEM_CACHE_CACHED`); `IVSHMEM_CACHE_NONCACHED` (UC) would serialize every 8-byte access across uncacheable memory transactions (~100x slower!). If `IVSHMEM_CACHE_CACHED` ever fails on an exotic hypervisor, Helios logs a warning and falls back to `viosock` rather than limping on UC memory.
5. **Handling `ivshmem-plain` (`vectors == 0`) Doorbell & Multi-Process Sharing Caveats:**
   - **Doorbell Reality (`ivshmem-plain` vs. `ivshmem-doorbell`):** QEMU's `-device ivshmem-plain` requires zero external `ivshmem-server` daemon (ideal for Infinibay's simple Docker/QEMU stack), so `IVSHMEM_MMAP.vectors == 0` (MSI-X doorbell IOCTLs are unavailable). Helios solves this cleanly using its **Adaptive Spin-Then-Sleep** protocol:
     - Hot path (active gaming/rendering): spins up to `50 µs` (`pause` / `_mm_pause()`) on the cache-line-isolated SHM `head`/`tail` atomics -> **<2 µs round-trip, 0 syscalls!**
     - Idle path (no frames for >50 µs): writes `host_sleeping = 1` / `guest_sleeping = 1` in SHM and blocks on a tiny 1-byte wakeup token over the companion `viosock` (`AF_VSOCK`) or loopback TCP control socket -> **0.0% idle CPU!**
   - **Single-Handle / Multi-Process Constraint of Red Hat `ivshmem.sys`:**
     - Real-world caveat: Red Hat's `ivshmem.sys` (`virtio-win`) restricts `IOCTL_IVSHMEM_REQUEST_MMAP` to **one active mapping per process handle**, and historically enforced exclusive open or failed concurrent multi-process `mmap` calls on older `virtio-win` builds (and 32-bit WOW64 processes cannot map a 512 MiB BAR2 safely in their 2–4 GiB virtual address space!).
     - **Helios Solution (`HeliosGuestAgent` Lease Broker — Aligned with Spec 02):**
       1. **Standalone Direct Fast Path (when `HeliosGuestAgent` is absent):** A 64-bit `helios_vk_icd.dll` process acquires the named OS mutex `Global\HeliosShmOwner` and opens `ivshmem.sys` (`CreateFileW` + `IOCTL_IVSHMEM_REQUEST_MMAP` with `IVSHMEM_CACHE_CACHED`) exclusively so two processes can never race on the same SPSC `cmd_head`.
       2. **Production Multi-App Desktop Mode (`HeliosGuestAgent` Windows Service, 64-bit):** `HeliosGuestAgent` coordinates SHM ownership via `\\.\pipe\helios-shm-broker`:
          - Grants **one** primary/foreground 64-bit Vulkan/DXVK/VKD3D process direct exclusive `ivshmem.sys` BAR2 access (yielding `<2 µs` zero-copy SHM rings + `COHERENT_SHM` super-slabs; or brokers disjoint `QueuePairControl[q]` + disjoint `COHERENT_SHM` slab leases when `virtio-win >= 0.1.240` supports multi-open mapping).
          - Concurrent secondary Windows processes and **all 32-bit WOW64 (`helios_vk_icd_x86.dll`) processes** (whose 2–4 GiB virtual address space cannot safely map a 256–1024 MiB PCI BAR2) route cleanly over WHQL-signed **`viosock.sys` (`AF_VSOCK:9455`)** using identical `HeliosPacketHeader` framing — zero `IOCTL_IVSHMEM_REQUEST_MMAP` contention and zero 32-bit address-space exhaustion!
       3. If neither `ivshmem.sys` nor `viosock.sys` is installed/attached, `helios_vk_icd.dll` transparently falls back to **`TCP_NODELAY` + TLS 1.3 (`:9456`)**.

#### 4.1.3 Win32 WSI (`VK_KHR_win32_surface`)
- **`DirectZeroCopy` (Fullscreen / Borderless / Headless):** Zero CPU copies. Host `VkImage` -> NVENC/VAAPI/Vulkan-Video directly. Guest calls `ValidateRect(hwnd, NULL)` so Windows DWM stops posting `WM_PAINT` storms.
- **`ReadbackShm` (Windowed Desktop Apps):**
  - Upgrades `infinigpu-vk-icd`'s `StretchDIBits` path to a **persistent top-down 32bpp `CreateDIBSection` + cached memory `HDC` (`CreateCompatibleDC`) + `BitBlt`**.
  - Why: `CreateDIBSection` allocates a single persistent DIB bitmap whose `pvBits` pointer stays valid across frames until window resize; copying tight-stride BGRA from the `ivshmem` readback slot into `pvBits` and calling `BitBlt(hdc, 0, 0, w, h, mem_dc, 0, 0, SRCCOPY)` avoids per-frame GDI bitmap creation/destruction and renders 1080p windowed frames in **<0.8 ms**.
  - Retains `StretchDIBits` automatically if `swapchain_extent != GetClientRect(hwnd)` (e.g., during live resize or DPI mismatch).
- **Window Resize & Minimized Handling:**
  - `vkGetPhysicalDeviceSurfaceCapabilitiesKHR` queries live `GetClientRect(hwnd)` (returning `currentExtent = (0, 0)` when minimized, matching Vulkan Win32 spec so DXVK/VKD3D pause rendering instead of crashing!).
  - `vkQueuePresentKHR` checks `GetClientRect(hwnd)` against swapchain extent and returns `VK_SUBOPTIMAL_KHR` / `VK_ERROR_OUT_OF_DATE_KHR` cleanly on resize.

#### 4.1.4 DirectX 9/10/11/12 & OpenGL 4.6 on Windows (DXVK, VKD3D-Proton, Zink/ANGLE)

Helios bundles pre-verified, reproducible builds of three open-source Vulkan translation layers:

| Guest API | Translation Layer | Bundled DLLs (x64 & x86) | Target Layer |
|-----------|-------------------|--------------------------|--------------|
| **Direct3D 8 / 9 / 10 / 11** | **DXVK** (v2.4+) | `d3d8.dll`, `d3d9.dll`, `d3d10core.dll`, `d3d11.dll`, `dxgi.dll` | `vulkan-1.dll` -> `helios_vk_icd.dll` |
| **Direct3D 12** | **VKD3D-Proton** (v2.13+) | `d3d12.dll`, `d3d12core.dll` (+ DXVK `dxgi.dll`) | `vulkan-1.dll` -> `helios_vk_icd.dll` |
| **OpenGL 4.6 (Desktop)** | **Mesa3D Zink** (`zink` WGL) | `opengl32.dll`, `libgallium_wgl.dll` | `vulkan-1.dll` -> `helios_vk_icd.dll` |
| **OpenGL ES / WebGL** | **ANGLE Vulkan** (built into Chrome/Edge/Electron) | Native `--use-angle=vulkan` flag (no DLL drop needed!) | `vulkan-1.dll` -> `helios_vk_icd.dll` |

**CRITICAL Engineering Rule — NEVER Overwrite `C:\Windows\System32\`!**
Windows DWM (`dwm.exe`), `explorer.exe`, and UWP shells depend on Windows' built-in WDDM `dxgi.dll` / `d3d11.dll` bound to the Microsoft Basic / QXL / VirtIO-GPU display adapter. Replacing `System32\dxgi.dll` or `System32\d3d11.dll` breaks DWM, fails `sfc /scannow`, and gets reverted by Windows Update.

Helios provides **three safe, non-destructive deployment paths** on Windows:
1. **`helios-launch.exe` & Explorer Context Menu (`"Run with Helios GPU"`):**
   - Launches any `.exe` with a clean DLL search override (creates a temporary or per-app `.local` redirection / `SetDllDirectoryW` / hardlink staging in the app's launch directory or via a minimal shim loader) pointing at `C:\Program Files\Infinibay\Helios\{dxvk,vkd3d,zink}\{x64,x32}` based on the PE binary's machine header (`IMAGE_FILE_MACHINE_AMD64` vs. `IMAGE_FILE_MACHINE_I386`).
2. **Per-App Permanent Binding (`helios-ctl bind <path\to\app.exe> --api dx11|dx12|gl`):**
   - Places read-only hardlinks/symlinks to the selected DXVK/VKD3D/Zink DLLs directly alongside the target `.exe` (Windows' standard DLL loader always loads application-directory DLLs ahead of `System32` for non-KnownDLLs; note: `d3d9.dll`, `d3d11.dll`, `d3d12.dll`, `dxgi.dll`, `opengl32.dll` are **NOT** in Windows `KnownDLLs`!).
3. **Browser / Electron Global Vulkan Policy:**
   - `install-helios-guest.ps1` optionally sets Chrome/Edge/Electron flags (`--use-angle=vulkan --enable-features=Vulkan`) via shortcut/policy so WebGL2, Figma, Google Earth, and Electron apps accelerate immediately on `helios_vk_icd.dll`.

**Required DXVK / VKD3D-Proton Configuration (`C:\Program Files\Infinibay\Helios\dxvk\dxvk.conf`):**
```ini
# Honor Helios host-driven frame pacing (VSync/VRR) instead of burning guest CPU
dxgi.maxFrameLatency = 2
dxgi.enableDummyCompositionSwapchain = True
# Use Vulkan Graphics Pipeline Library (Spec 03) + host cross-VM pipeline cache to eliminate shader stutter
dxvk.enableGraphicsPipelineLibrary = Auto
dxvk.numCompilerThreads = 0
# Present cleanly via Win32 surface without exclusive fullscreen mode-set failures
d3d9.deferSurfaceCreation = True
```
And environment defaults for VKD3D-Proton:
```ini
VKD3D_FEATURE_LEVEL=12_1
VKD3D_SHADER_CACHE_PATH=%LOCALAPPDATA%\Helios\vkd3d-cache
```

### 4.2 Phase B: Kernel / WDDM Roadmap (Honest Engineering Design)

Phase A already unlocks native Vulkan, DX9/10/11/12, OpenGL 4.6, and WebGL without custom kernel drivers. Phase B addresses the remaining OS-level gaps: accelerating **DWM itself**, **UWP/MSIX sandboxed apps** (which cannot load app-local DLLs), **Windows Task Manager GPU telemetry**, and replacing QEMU's QXL/VirtIO-GPU display adapter entirely.

#### Stage B1: UMDF 2.0 Indirect Display Driver (`helios-idd.dll` via IddCx 1.8+)
- **Architecture:** Pure **User-Mode Driver Framework (UMDF 2.0)** using Microsoft's **Indirect Display Driver Class Extension (`IddCx 1.8+`)** (supported on Windows 10 2004+ and Windows 11).
- **How it works:**
  1. Exposes up to 4 virtual monitors (dynamic resolutions up to `3840x2160@240Hz`, HDR10 / 10-bit, custom EDID synced from `infinigpu-client`'s real monitor geometry via `HeliosGuestAgent`).
  2. DWM composites the Windows desktop into the IddCx swapchain (`IddCxSwapChainReleaseAndAcquireBuffer2` with dirty-rect metadata `IddCxSwapChainGetDirtyRects`).
  3. `helios-idd.dll` copies only dirty rects (or full frame) into the `ivshmem` desktop frame ring (backed by `ivshmem.sys`), notifying `infinigpu-host` directly -> **completely eliminates QEMU's `virtio-vga-gl` / QXL display device and permanently prevents QEMU main-loop `graphic_hw_gl_block` hangs on Windows!**
- **Signing Requirement:** UMDF drivers do **not** run in Ring 0 (zero BSOD risk), but production Windows 10/11 with Secure Boot still requires **Microsoft Partner Center Attestation Signing** (using an EV Code Signing Certificate) for the `.inf`/`.cat` driver package. Dev/test VMs can install with `bcdedit /set testsigning on` + self-signed cert.

#### Stage B2: WDDM 2.7+ Paravirtualized Render-Only Driver (`helios-kmd.sys` + `helios-umd.dll`)
- **Architecture:**
  - **`helios-kmd.sys` (KMDF / WDDM Render-Only `DxgkDdi*`):** Binds to a dedicated Helios VirtIO/PCI device (or `ivshmem-doorbell`), exposes a WDDM 2.7+ render adapter (`D3DKMDT_HVIDPN` headless render node paired with `helios-idd.dll` for display), manages WDDM VidMm memory segments mapped over `ivshmem` / guest RAM, and submits DMA command buffers directly to `helios-host`.
  - **`helios-umd.dll` (User-Mode D3D11/D3D12/Vulkan UMD):** Implements D3D11/D3D12 DDI (reusing Mesa `d3d12`/`gallium` or Microsoft's `D3D12TranslationLayer` -> Helios Vulkan ring) and registers `helios_vk_icd.dll` via WDDM `OpenAdapterFromLuid`.
- **Honest WHQL / Cost Assessment:**
  - Full WDDM requires passing Microsoft's **Windows Hardware Lab Kit (HLK)** graphics suite + **WHQL signature** (multi-month engineering & certification investment) to ship with Secure Boot / HVCI / kernel-mode anti-cheat enabled.
  - **Strategic takeaway:** Shipping **Phase A immediately** (using Red Hat's already WHQL-signed `ivshmem.sys` + `viosock.sys` + `helios_vk_icd.dll` + DXVK/VKD3D/Zink) delivers 95%+ of user value on day one with **zero signing blockers**, while Stage B1 (`helios-idd.dll`) cleanly replaces QEMU display capture next, and Stage B2 remains an optional enterprise milestone.

---

## 5. Explicit Frame Pacing, VSync & VRR Synchronization

### 5.1 Lock-Free Host-to-Guest Present Feedback (`HostStatusBlock` CL2 & `sync_slots`, Spec 02 §3.2)

Instead of allocating a separate SHM region, Helios maps present pacing directly onto **`HostStatusBlock`** (`0x1000..0x2000`, 4 KiB host-written write-only mirror defined in Spec 02 §3.2; mirrored via `OP_EVT_PRESENT_COMPLETE` [`0x0903`] on `AF_VSOCK:9455` / `TCP+TLS:9456` fallback):

1. **Global Present Pacing Telemetry — `HostStatusBlock` Cache Line 2 (`0x0080..0x00C0`, 64 bytes):**
   ```rust
   /// Exact layout of `HostStatusBlock` CL2 (SHM offset 0x1080..0x10C0, Spec 02 §3.2).
   /// Writer: `helios-host` (populated from `PresentAck` with Release stores).
   /// Reader: `helios-vk-icd` (Acquire loads, ~15 ns L1 hit, 0 round-trips).
   #[repr(C, align(64))]
   pub struct HostPresentTelemetryCl2 {
       pub last_present_complete_id: AtomicU64,  // +0x00 (0x0080): highest completed global present/frame ID
       pub last_present_timestamp_ns: AtomicU64, // +0x08 (0x0088): host monotonic encode-complete ns
       pub encoder_queue_depth: AtomicU32,       // +0x10 (0x0090): frames currently queued in encoder (0..8)
       pub target_refresh_mhz: AtomicU32,        // +0x14 (0x0094): viewer refresh in mHz (e.g. 60_000, 120_000, 144_000, 240_000)
       pub last_encode_us: AtomicU32,            // +0x18 (0x0098): rolling EWMA HW encode time (us)
       pub pacing_flags: AtomicU32,              // +0x1C (0x009C): bit0=vrr_enabled, bits1..2=active_mode, bits3..4=sc_status
       pub pacing_phase_offset_ns: AtomicI64,    // +0x20 (0x00A0): signed phase correction for JIT present
       pub _pad_present: [u8; 24],               // +0x28..0x40 (0x00A8..0x00C0, zeroed)
   }
   ```
   - `target_interval_ns` is computed locally as `1_000_000_000_000u64 / target_refresh_mhz.max(1_000) as u64` (e.g., `8_333_333 ns` at `120_000 mHz`).
2. **Per-Swapchain Timeline & `present_id` Completion — `HostStatusBlock::sync_slots` (`0x0100..0x1000`, `[AtomicU64; 480]`):**
   - At `vkCreateSwapchainKHR`, `helios-host` allocates **two** dedicated slots in `HostStatusBlock::sync_slots[0..480]` and returns both in the `OP_WSI_CREATE_SWAPCHAIN` sync reply:
     1. **`timeline_sync_slot: u16`** — mirrors `present_timeline_sem` counter (`0, 2, 4, ...`). Guest tracks `slot_busy_until[i] = 2 * submitted_frame_seq` per swapchain image `i in 0..image_count`; checking whether image `i` is free is a single **~15 ns** `Acquire` load: `sync_slots[sc.timeline_sync_slot].load(Acquire) >= slot_busy_until[i]`.
     2. **`present_id_sync_slot: u16`** — mirrors the highest completed `VK_KHR_present_id` **scoped strictly to this swapchain** (initialized to `0` on swapchain creation). `vkWaitForPresentKHR` waits on `sync_slots[sc.present_id_sync_slot].load(Acquire) >= present_id`, completely preventing recreated or concurrent swapchains from aliasing on global CL2 `last_present_complete_id`!
   - On every `vkAcquireNextImageKHR` and `vkQueuePresentKHR`, the guest also checks `HostStatusBlock::sticky_device_lost` (`0x0008`, Spec 02 & 03) so deferred async errors propagate immediately as `VK_ERROR_DEVICE_LOST`.

### 5.2 Exact Pacing Algorithm in `vkAcquireNextImageKHR`

1. **Backpressure & Slot Availability:**
   - Guest tracks `slot_busy_until[i]` (`= 2 * frame_seq`, initially `0`) locally for each swapchain image `i in 0..image_count`.
   - A slot `i` is **free** when `sync_slots[sc.timeline_sync_slot].load(Acquire) >= slot_busy_until[i]`.
   - Furthermore, to cap input-to-photon latency, guest enforces `in_flight = (next_frame_seq - 1) - (sync_slots[sc.timeline_sync_slot].load(Acquire) / 2) < max_in_flight` where `max_in_flight = 2` (configurable via `HELIOS_MAX_FRAMES_IN_FLIGHT=1..3`; `1` = ultra-low-latency esports mode, `2` = smooth 60–240 Hz default).
2. **Present Mode Semantics:**
   - **`VK_PRESENT_MODE_FIFO_KHR` (VSync):**
     - Computes `next_deadline = last_local_acquire_ns + target_interval_ns + clamp(pacing_phase_offset_ns, -2ms, +2ms)`.
     - If `encoder_queue_depth >= 2`, dynamically stretches `next_deadline` by `+0.5 * last_encode_us` to drain queue buildup without dropping frames.
     - Waits (hybrid spin for last 200 µs, OS sleep/futex/WaitableTimer before that) until BOTH a slot `i` is free AND `now >= next_deadline`, strictly honoring the caller's `timeout` ns (returning `VK_NOT_READY` if `timeout == 0` and unavailable, or `VK_TIMEOUT` if `timeout` expires!).
   - **`VK_PRESENT_MODE_FIFO_RELAXED_KHR`:**
     - Identical to `FIFO`, except if `now > next_deadline` (guest rendered slowly / missed vblank), acquires immediately with zero extra wait.
   - **`VK_PRESENT_MODE_MAILBOX_KHR` (Latest-Frame-Wins, Uncapped Render):**
     - Requires `image_count >= 3`. Never waits on `next_deadline`; waits only for any free slot `i`. On `helios-host`, if a new `PresentSlot` arrives while an earlier unencoded slot is still queued, `helios-host` supersedes the older slot and immediately signals its `signal_timeline_value` (updating `sync_slots[sc.timeline_sync_slot]`), guaranteeing the guest always has a free slot without building encoder latency!
   - **`VK_PRESENT_MODE_IMMEDIATE_KHR`:**
     - Unpaced; acquires next free slot immediately. In `VRR` mode (`pacing_flags & 1 != 0`), `infinigpu-host` transmits frames at the guest's exact cadence up to `target_refresh_mhz` (e.g., 87 FPS renders as 87 Hz with zero 3:2 pulldown judder!).
3. **Semaphore, Fence & Cross-Queue Ordering Correctness (CRITICAL):**
   - Per Vulkan spec, `vkAcquireNextImageKHR(dev, sc, timeout, semaphore, fence, &idx)` MUST signal `semaphore` and/or `fence` when `idx` becomes usable by the GPU.
   - Once `vkAcquireNextImageKHR` selects a free `image_index` (verified via `sync_slots[sc.timeline_sync_slot]` in SHM), the guest ICD immediately enqueues an **async fire-and-forget** `OP_WSI_ACQUIRE_SYNC` (`0x0803`) packet `{ swapchain_handle, image_index, semaphore_handle, fence_handle, fence_epoch }` on its thread-local queue `q_acq` (0 round-trips!), where `fence_epoch: u64` is the monotonic epoch of `fence_handle` (Spec 02 & 03 — eliminating any `vkResetFences` ABA race in `HostStatusBlock::sync_slots`).
   - **Cross-Queue Race Prevention (Spec 02 Multi-Queue Striping):** Because the subsequent `vkQueueSubmit` waiting on `semaphore_handle` (or `vkWaitForFences` waiting on `fence_handle`) may execute on a **different** striped ring `q_sub != q_acq`, `vkAcquireNextImageKHR` stamps `(origin_queue = q_acq, origin_seq = acquire_seq_id)` onto the guest-side state of `semaphore_handle` and `fence_handle`. Whenever `vkQueueSubmit` / `vkWaitForFences` / `vkGetFenceStatus` references a sync object whose `origin_queue != q_sub` and `QueuePairControl[origin_queue].consumed_cmd_seq.load(Acquire) < origin_seq`, the ICD automatically prepends a 16-byte **`OP_CTRL_WAIT_QUEUE_SEQ` (`0x0006`)** `{ target_queue: origin_queue, _pad: [0; 6], target_seq: origin_seq }` packet onto `q_sub` before the submit/wait! This mathematically guarantees `helios-host` executes `OP_WSI_ACQUIRE_SYNC` (including the `VK_QUEUE_FAMILY_EXTERNAL -> primary_qf` `GENERAL -> PRESENT_SRC_KHR` acquire barrier and signaling `semaphore_handle`/`fence_handle`) strictly before `vkQueueSubmit` consumes `semaphore_handle`.
   - When SHM is unavailable (`AF_VSOCK:9455` / `TCP+TLS:9456` fallback), `vkAcquireNextImageKHR` executes a single synchronous round-trip (`FLAG_SYNC_REPLY`) to `helios-host`.

### 5.3 WSI Command Classification & Opcode Table (Zero Sync/Async Misclassifications)

Aligned with Spec 02 (`0x0800..=0x08FF` WSI opcode range, `FLAG_END_OF_FRAME = 0x0040`) and Spec 03 (`HeliosHandle`, `HandleType::Swapchain = 0x1A`), every WSI command has an exact, spec-compliant wire classification:

| Vulkan WSI Command | Opcode (`helios-proto`) | Classification | Wire Traffic / Rationale |
|--------------------|-------------------------|----------------|--------------------------|
| `vkCreate*SurfaceKHR`, `vkDestroySurfaceKHR` | *none* | **Pure Local** | 0 wire bytes. Local `VkIcdSurface*` struct only. |
| `vkGetPhysicalDeviceSurfaceSupportKHR`, `vkGetPhysicalDevice*PresentationSupportKHR` | *none* | **Pure Local** | 0 wire bytes. Uses cached queue family count from init. |
| `vkGetPhysicalDeviceSurfaceCapabilitiesKHR`, `...2KHR` | *none* | **Pure Local** | 0 wire bytes. Queries local `GetClientRect` / `xcb_get_geometry`. |
| `vkGetPhysicalDeviceSurfaceFormatsKHR`, `...2KHR` | *none* | **Pure Local** | 0 wire bytes. Static negotiated format list (`B8G8R8A8_SRGB`, `B8G8R8A8_UNORM`, `R8G8B8A8_SRGB`, `R8G8B8A8_UNORM`, plus `A2B10G10R10_UNORM_PACK32` when HDR enabled). |
| `vkGetPhysicalDeviceSurfacePresentModesKHR` | *none* | **Pure Local** | 0 wire bytes. Returns `[FIFO, MAILBOX, IMMEDIATE, FIFO_RELAXED]`. |
| `vkCreateSwapchainKHR` | `0x0801` (`OP_WSI_CREATE_SWAPCHAIN`) | **Explicit Sync** (`FLAG_SYNC_REPLY`) | **Must round-trip:** host allocates `N` exportable `VkImage`s (`HandleType::Image`) + dedicated VRAM + timeline semaphore, retires `oldSwapchain` if non-null, registers via `RegisterSwapchainImage` on `/run/helios/present.sock`, and returns `VkResult` + `image_handles[]` + `timeline_sync_slot` + `present_id_sync_slot`. |
| `vkGetSwapchainImagesKHR` | *none* | **Pure Local** | 0 wire bytes. Returns the `HandleType::Image` `HeliosHandle`s already bound at `vkCreateSwapchainKHR`. |
| `vkAcquireNextImageKHR`, `vkAcquireNextImage2KHR` | `0x0803` (`OP_WSI_ACQUIRE_SYNC`) | **Local Paced + Async Sync Packet** *(SHM)* / **Explicit Sync** *(no SHM)* | Waits locally on `HostStatusBlock` (`sync_slots[timeline_sync_slot]` + CL2 VSync deadline, respecting `timeout`), emits fire-and-forget `OP_WSI_ACQUIRE_SYNC` (with `fence_epoch`), and stamps `(origin_queue, origin_seq)` on `semaphore`/`fence` so cross-queue `vkQueueSubmit` emits `OP_CTRL_WAIT_QUEUE_SEQ` (`0x0006`). |
| `vkQueuePresentKHR` (`DirectZeroCopy`) | `0x0804` (`OP_WSI_PRESENT`) | **Async Fire-and-Forget** (`FLAG_END_OF_FRAME`) | **0 round-trips!** Enqueues `OP_WSI_PRESENT` with `FLAG_END_OF_FRAME (0x0040)` for immediate host flush & DRR accounting; host executes barrier + timeline signal + 64B `PresentSlot`. Returns `swapchain_status` / `sticky_device_lost` observed in `HostStatusBlock`. |
| `vkQueuePresentKHR` (`ReadbackShm` / `TcpFallback`) | `0x0804` (`OP_WSI_PRESENT`) | **Explicit Sync** (`FLAG_SYNC_REPLY \| FLAG_END_OF_FRAME`) | Copies directly into guest-allocated `COHERENT_SHM` `readback_buffer_handle` (or chunked `<= 16 MiB` strips when `COHERENT_SHM` disabled); waits for completion before guest blits to Wayland/XCB/Win32 window. |
| `vkDestroySwapchainKHR` | `0x0802` (`OP_WSI_DESTROY_SWAPCHAIN`) | **Async Fire-and-Forget** | Ordered after all prior presents in FIFO ring; host drains in-flight encode, sends `UnregisterSurface`, frees `timeline_sync_slot` & `present_id_sync_slot`, and destroys images/semaphore. Guest quarantines `Swapchain` handle slot until `consumed_cmd_seq >= destroy_seq`. |
| `vkWaitForPresentKHR` (`VK_KHR_present_wait`) | *none* *(SHM)* / `0x0805` (`OP_WSI_WAIT_FOR_PRESENT`) *(no SHM)* | **Local SHM Wait** *(SHM)* / **Explicit Sync** *(no SHM)* | Waits locally until per-swapchain `HostStatusBlock.sync_slots[sc.present_id_sync_slot] >= present_id` (zero multi-swapchain aliasing!) or `timeout` expires. Zero RPC traffic over SHM! |
| `vkGetRefreshCycleDurationGOOGLE`, `vkGetPastPresentationTimingGOOGLE` | *none* | **Pure Local** | Reads `HostStatusBlock.target_refresh_mhz` and local ring of past `(present_id, last_present_timestamp_ns)` directly from SHM. |

---

## 6. Guest Packaging & 1-Click Unattended Provisioning

### 6.1 Linux Guest Layout & `install-helios-guest.sh`

**Installed File Layout:**
```text
/usr/lib/x86_64-linux-gnu/libhelios_vk_icd.so        # Vulkan 1.3 ICD (or /usr/lib/aarch64-linux-gnu/)
/usr/share/vulkan/icd.d/helios_icd.x86_64.json       # Khronos loader manifest
/usr/lib/x86_64-linux-gnu/libhelios_cuda.so          # Optional CUDA proxy library
/usr/bin/helios-guest-agent                          # Telemetry, resize events, SHM permissions/health
/usr/bin/helios-bench                                # Smoke & latency verification binary
/etc/udev/rules.d/90-helios-ivshmem.rules            # Non-root video/render group access to ivshmem BAR2
/etc/environment.d/50-helios.conf                    # Systemd session env (VK_DRIVER_FILES, Zink, Hybrid)
/etc/profile.d/helios.sh                             # Login shell env mirror
/etc/systemd/system/helios-guest-agent.service       # Auto-started system daemon
```

**Non-Root `ivshmem` BAR2 Access (`/etc/udev/rules.d/90-helios-ivshmem.rules`):**
Desktop users must be able to `mmap` QEMU's `ivshmem-plain` PCI BAR2 (`/sys/bus/pci/devices/0000:xx:yy.z/resource2`) without `sudo` or root privileges:
```udev
# Grant video/render group read+write access to QEMU ivshmem PCI BAR2 (1af4:1110)
ACTION=="add|change", SUBSYSTEM=="pci", ATTR{vendor}=="0x1af4", ATTR{device}=="0x1110", \
  RUN+="/bin/chgrp video /sys$devpath/resource2", \
  RUN+="/bin/chmod 0660 /sys$devpath/resource2"
```
*(In addition, `helios-guest-agent` creates a stable symlink `/dev/helios-shm0` pointing to the validated `ivshmem` PCI `resource2` sysfs node, verifies the `"HLOS"` SHM magic header, and serves multi-process disjoint `QueuePairControl[q]` + `COHERENT_SHM` super-slab leases over `/run/helios/guest-broker.sock` (`mode 0660`, `video` group) per Spec 02.)*

**Unattended Provisioning (`install-helios-guest.sh`):**
1. Detects distro (`apt-get` / `dnf` / `pacman`) and installs only lightweight runtime deps (`libvulkan1`, `mesa-vulkan-drivers`, `libgl1-mesa-dri` [for Zink], `vulkan-tools`, `libxcb-shm0`, `libwayland-client0`).
2. Installs binaries, JSON manifest, udev rule (`udevadm control --reload-rules && udevadm trigger`), `/etc/environment.d/50-helios.conf`, and enables `helios-guest-agent.service`.
3. Adds target desktop user(s) to the `video` and `render` groups.
4. Runs automated verification (non-fatal warnings if offline during golden-image build):
   - Verifies `/usr/share/vulkan/icd.d/helios_icd.x86_64.json` parses cleanly and `ldd /usr/lib/x86_64-linux-gnu/libhelios_vk_icd.so` has zero missing symbols and zero hard GUI deps.
   - On live boot with `helios-host`: `vulkaninfo --summary` reports `Helios` device, `glxinfo -B | grep -i zink` reports OpenGL 4.6 via Zink, and `helios-bench --smoke` verifies `<5 µs` SHM ping-pong and clean swapchain present.

### 6.2 Windows Guest Layout & `install-helios-guest.ps1`

**Installed File Layout (`C:\Program Files\Infinibay\Helios\`):**
```text
C:\Program Files\Infinibay\Helios\
├── bin\
│   ├── helios_vk_icd.dll              # 64-bit Vulkan 1.3 ICD
│   ├── helios_vk_icd.json             # 64-bit Khronos manifest
│   ├── helios_vk_icd_x86.dll          # 32-bit WOW64 Vulkan 1.3 ICD
│   ├── helios_vk_icd_x86.json         # 32-bit Khronos manifest
│   ├── helios-guest-agent.exe         # Windows Service (ivshmem BAR2 broker + transport health)
│   ├── helios-launch.exe              # Per-app DXVK/VKD3D/Zink launcher & Explorer context menu
│   └── helios-bench.exe               # Automated smoke & benchmark tool
├── dxvk\
│   ├── dxvk.conf                      # Tuned Helios defaults (maxFrameLatency=2, GPL=Auto)
│   ├── x64\ (d3d8.dll, d3d9.dll, d3d10core.dll, d3d11.dll, dxgi.dll)
│   └── x32\ (d3d8.dll, d3d9.dll, d3d10core.dll, d3d11.dll, dxgi.dll)
├── vkd3d\
│   ├── x64\ (d3d12.dll, d3d12core.dll)
│   └── x32\ (d3d12.dll, d3d12core.dll)
├── zink\
│   ├── x64\ (opengl32.dll, libgallium_wgl.dll)
│   └── x32\ (opengl32.dll, libgallium_wgl.dll)
└── drivers\
    ├── ivshmem\ (WHQL-signed ivshmem.inf, ivshmem.sys, ivshmem.cat from virtio-win)
    └── viosock\ (WHQL-signed viosock.inf, viosock.sys, viosock.cat from virtio-win)
```

**Unattended Provisioning (`install-helios-guest.ps1`):**
Designed for Infinibay's unattended Windows golden-image pipeline (`Autounattend.xml` `FirstLogonCommands` / `cloudbase-init`, mounted via `helios-guest-tools.iso` alongside `virtio-win.iso`):
1. **Install WHQL-Signed `virtio-win` Drivers (Secure Boot Compatible):**
   ```powershell
   pnputil.exe /add-driver "$InstallDir\drivers\ivshmem\ivshmem.inf" /install
   pnputil.exe /add-driver "$InstallDir\drivers\viosock\viosock.inf" /install
   ```
   *(Zero unsigned driver dialogs; works with Secure Boot & HVCI enabled.)*
2. **Ensure Khronos `vulkan-1.dll` Runtime Present:**
   - Installs the official Khronos Vulkan Runtime (`VulkanRT`) silently (`/S`) if `C:\Windows\System32\vulkan-1.dll` is not already present (bundled on `helios-guest-tools.iso` so offline air-gapped golden image builds succeed).
3. **Register 64-bit & 32-bit Vulkan ICDs:**
   ```powershell
   New-Item -Path "HKLM:\SOFTWARE\Khronos\Vulkan\Drivers" -Force | Out-Null
   New-ItemProperty -Path "HKLM:\SOFTWARE\Khronos\Vulkan\Drivers" `
     -Name "$InstallDir\bin\helios_vk_icd.json" -Value 0 -PropertyType DWord -Force | Out-Null

   New-Item -Path "HKLM:\SOFTWARE\WOW6432Node\Khronos\Vulkan\Drivers" -Force | Out-Null
   New-ItemProperty -Path "HKLM:\SOFTWARE\WOW6432Node\Khronos\Vulkan\Drivers" `
     -Name "$InstallDir\bin\helios_vk_icd_x86.json" -Value 0 -PropertyType DWord -Force | Out-Null
   ```
4. **Configure Machine Environment & Service:**
   - Sets machine-scope env vars: `HELIOS_TRANSPORT=auto`, `HELIOS_PRESENT_MODE=hybrid`, `DXVK_CONFIG_FILE=C:\Program Files\Infinibay\Helios\dxvk\dxvk.conf`, `VKD3D_FEATURE_LEVEL=12_1`.
   - Registers `HeliosGuestAgent` Windows Service (`Automatic`, failure action: restart after 2s) with restricted ACL allowing authenticated local users to connect to `\\.\pipe\helios-shm-broker`.
   - Registers Explorer right-click shell command `"Run with Helios GPU"` (`HKCR\exefile\shell\RunWithHeliosGPU`) invoking `helios-launch.exe "%1"`.
5. **Automated Post-Install Verification:**
   - Verifies `ivshmem` device status (`Get-PnpDevice -FriendlyName "*IVSHMEM*"`) is `OK`.
   - Runs `helios-bench.exe --smoke`: validates `vulkan-1.dll` loads `helios_vk_icd.dll`, verifies `ivshmem` BAR2 mapping (or `viosock` fallback), creates a headless + hidden Win32 swapchain, executes a Vulkan compute + graphics present test, and verifies a D3D11 DXVK smoke draw call succeeds with zero errors.

---

## 7. Reliability, Edge Cases & Verification Plan

| Scenario / Failure Mode | Mandatory Helios Behavior (Never Fail) |
|-------------------------|----------------------------------------|
| Host GPU lacks `CUDA` (AMD/Intel or NVIDIA without CUDA libs) | Automatically selects `VulkanVideoOpaqueFd` or `VaapiDmaBufPrime2`; zero panics, zero NVIDIA symbols hard-linked. |
| Host GPU lacks `VK_KHR_video_encode_queue` & `libva` | Falls back cleanly to `StagingReadback` -> `RawBgra`; stream never dies. |
| `infinigpu-host` disconnects / restarts mid-stream | `helios-host` detects closed Unix socket, immediately signals `present_timeline_sem` to latest `encode_done_val` so guest never hangs, updates `swapchain_status = OK`, and re-registers swapchains automatically upon reconnect! |
| Window resized to arbitrary odd dimensions (e.g., `501x501`, `500x500`) | Zero-copy paths use GPU-native `CUarray` / explicit `VkSubresourceLayout` pitch + GPU compute pad-to-even NV12; readback uses `bufferRowLength = 0` tight stride (`width * 4`). Zero diagonal skew! |
| Guest window minimized (`0x0` client rect on Windows) | `vkGetPhysicalDeviceSurfaceCapabilitiesKHR` reports `currentExtent = (0, 0)`; `vkCreateSwapchainKHR` rejects `0x0` cleanly without touching host; DXVK/VKD3D pause rendering gracefully. |
| Multiple Windows apps open concurrently with `ivshmem.sys` | `HeliosGuestAgent` brokers per-process ring slots over BAR2 (or falls back per-process to `viosock`), preventing `IOCTL_IVSHMEM_REQUEST_MMAP` contention. |
| Guest panic / invalid pointer passed to any `vk*` WSI function | Every FFI entrypoint wrapped in `ffi_guard` + null-pointer validation; returns `VK_ERROR_INITIALIZATION_FAILED` or `VK_ERROR_SURFACE_LOST_KHR` without crashing host or app. |

### Automated Verification Matrix (Phase 3 & 4 Acceptance Criteria)
1. **Unit & Property Tests (`cargo test -p helios-vk-icd`):**
   - `RegisterSwapchainImage` (152 B, `bytemuck::Pod`, zero implicit padding), `ExtraPlaneLayout` (16 B), `PresentSlot` (64 B), `PresentAck` (48 B), `UnregisterSurface` (24 B), and `HostPresentTelemetryCl2` (64 B, 64 B aligned) layout/offset assertions matching Specs 02 & 05.
   - Arbitrary-stride & odd-dimension (`500x500`, `501x333`, `3840x2160`) row copy & NV12 bounds tests.
   - `FIFO` / `FIFO_RELAXED` / `MAILBOX` / `IMMEDIATE` pacer state machine unit tests (including `timeout = 0` -> `VK_NOT_READY` and `timeout > 0` -> `VK_TIMEOUT`).
   - Hybrid Present promotion/demotion debounce tests + `infinigpu-host` disconnect watchdog tests.
2. **Live GPU End-to-End Tests (Host RTX A5000 + AMD/Intel CI):**
   - **Zero-Copy Verification:** Confirm `0` calls to `vkCmdCopyImageToBuffer` and `0` host `memcpy`s during `DirectZeroCopy` 4K@60/120fps streaming via GPU profiler + `helios-bench` counters.
   - **Visual Correctness:** Capture rendered frames at `500x500`, `1920x1080`, and `3840x2160` (both `BGRA` and `RGBA`), verifying pixel color accuracy and zero stride shearing.
   - **Linux Guest:** `vulkaninfo`, `vkcube` (Wayland + XCB MIT-SHM + Hybrid fullscreen), `glxgears` & Blender Eevee on Mesa Zink (OpenGL 4.6).
   - **Windows 11 Guest (Secure Boot ON):** `ivshmem.sys` + `viosock.sys` installation via `pnputil`, `vulkaninfo.exe` (x64 & x86), DXVK D3D11 sample + Unigine/3DMark workload, VKD3D-Proton D3D12 triangle/render workload, and Chromium `--use-angle=vulkan` WebGL2.
