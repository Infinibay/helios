# Integrating Helios into Infinibay

This guide provides the concrete operator and developer steps to wire **Helios** (`helios-host`, `helios-vk-icd`, and `helios-bench`) into **Infinibay** (`docker-compose.gpu.yml`, `core/src/core/VMLifecycle.ts`, `core/src/core/QemuCommandBuilder.ts`, `infinigpu-host`, and Linux/Windows unattended guest builds).

All contracts in this document match the signed-off Phase 1 architecture specifications in [`docs/specs/00-SPEC-REVIEW-SIGN-OFF.md`](./specs/00-SPEC-REVIEW-SIGN-OFF.md).

---

## 1. End-to-End Integration Topology

Helios follows Infinibay's containerization principles (`pid: "service:backend"`, `network_mode: "service:backend"`, zero `pid: host`, zero host-level `sudo`, and clean `./dev.sh` / `docker compose up -d` ergonomics):

```text
+---------------------------------------------------------------------------------+
|  Infinibay Backend Container (QEMU hypervisor + VMLifecycle.ts)                 |
|    - Pre-creates /dev/shm/helios/<internalName>.shm (0600, 256 MiB default)     |
|    - Registers VM + vsock CID + VRAM policy -> POST http://127.0.0.1:9454       |
|    - Spawns QEMU with:                                                          |
|        -object memory-backend-file,id=helios-shm0,share=on,mem-path=...,size=.. |
|        -device ivshmem-plain,id=helios0,memdev=helios-shm0                      |
|        -device vhost-vsock-pci,id=helios-vsock0,guest-cid=<cid>                 |
|      (NO virtio-vga-gl / virglrenderer / Venus BQL locks!)                      |
+-----------------------+-----------------------------------+---------------------+
                        | shared tmpfs: /dev/shm/helios     | HTTP :9454
                        v                                   v
+---------------------------------------------------------------------------------+
|  helios-host Container (pid: service:backend, network_mode: service:backend)    |
|    - Control API:   127.0.0.1:9454 (HTTP)                                       |
|    - Guest Control: AF_VSOCK :9455, TCP+TLS :9456 (guest-only; Viewer rejected) |
|    - Out-of-process Vulkan 1.3+ dispatcher (NVIDIA / AMD / Intel)               |
|    - helios-vram-ledger + DRR timestamp scheduler + VK_EXT_robustness2          |
|    - Optional --sandbox-mode=process-per-vm (mandatory for untrusted BDA/CUDA)  |
+---------------------------------------+-----------------------------------------+
                                        | /run/helios/present.sock (SOCK_SEQPACKET)
                                        | HPRS: RegisterSwapchainImage (SCM_RIGHTS)
                                        |       + 64B PresentSlot / 48B PresentAck
                                        v
+---------------------------------------------------------------------------------+
|  infinigpu-host Container (Video Encoder & Streamer)                            |
|    - Imports OPAQUE_FD (NVIDIA CUDA->NVENC) / DMA-BUF (AMD/Intel VAAPI) /       |
|      Vulkan Video once per swapchain image; 0 CPU pixel copies on hot path      |
|    - Streams H.264/HEVC/AV1 to infinigpu-client (:9443)                         |
+---------------------------------------------------------------------------------+
```

---

## 2. Docker Compose Setup (`docker-compose.gpu.yml`)

Add the `helios-host` service and shared `helios_shm` / `helios_run` / `helios_cache` volumes to `docker-compose.gpu.yml` (so operators keep using plain `./dev.sh start` or `docker compose up -d`):

```yaml
# Excerpt for docker-compose.gpu.yml
services:
  backend:
    devices:
      # Existing /dev/dri, /dev/nvidia*, /dev/vhost-net, /dev/udmabuf ...
      - /dev/vhost-vsock:/dev/vhost-vsock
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
    pid: "service:backend"
    network_mode: "service:backend"
    depends_on:
      backend:
        condition: service_started
    devices:
      - /dev/dri:/dev/dri
      - /dev/vhost-vsock:/dev/vhost-vsock
      # NVIDIA device nodes (omit in AMD/Intel overrides):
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
      # Default TCP fallback is loopback-only. If set to 0.0.0.0:9456 for bridged guests,
      # TLS 1.3 is MANDATORY (fail-closed unless --dev-no-tls in local dev).
      HELIOS_TCP_BIND: ${HELIOS_TCP_BIND:-127.0.0.1:9456}
      HELIOS_REQUIRE_TLS: ${HELIOS_REQUIRE_TLS:-true}
      HELIOS_TLS_CERT: ${HELIOS_TLS_CERT:-/run/helios/certs/server.crt}
      HELIOS_TLS_KEY: ${HELIOS_TLS_KEY:-/run/helios/certs/server.key}
      HELIOS_SHM_DIR: /dev/shm/helios
      HELIOS_PRESENT_SOCK: /run/helios/present.sock
      HELIOS_PIPELINE_CACHE_DIR: /var/cache/helios
      HELIOS_SANDBOX_MODE: ${HELIOS_SANDBOX_MODE:-in-process}
      LD_LIBRARY_PATH: /usr/local/lib/nvidia-egl
      VK_ICD_FILENAMES: /usr/share/vulkan/icd.d/nvidia_icd.json
      RUST_LOG: ${HELIOS_RUST_LOG:-info}
    restart: unless-stopped

  infinigpu-host:
    volumes:
      # Existing *nvidia-volumes plus:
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

### Multi-Vendor Host GPU Notes (NVIDIA, AMD, Intel)
- **NVIDIA hosts:** Run `./infinigpu/scripts/stage-nvidia-egl.sh` once after host driver updates; keep `/dev/nvidia*` and `nvidia_icd.json` mounted.
- **AMD / Intel hosts:** Omit `/dev/nvidia*`, `nvidia-egl`, and `VK_ICD_FILENAMES` (mount only `/dev/dri:/dev/dri` and host Mesa RADV / Intel ANV Vulkan ICD JSONs). `helios-host` dynamically probes Vulkan 1.3, `VK_EXT_external_memory_host`, `VK_EXT_robustness2`, `VK_EXT_image_drm_format_modifier`, and VAAPI/Vulkan Video capabilities with zero code changes.

---

## 3. QEMU & `VMLifecycle.ts` Integration

### 3.1 `core/src/core/QemuCommandBuilder.ts` Additions

Add two validated builder methods (guarded with existing `assertSafePath` / `assertSafeOptionValue` helpers):

```typescript
/**
 * Attach a per-VM Helios ivshmem-plain shared memory PCI BAR2 device.
 * Works on both Linux (PCI resource2 / UIO) and Windows (signed virtio-win ivshmem.sys).
 */
addHeliosIvshmem (shmPath: string, sizeMB: number): this {
  assertSafePath(shmPath, 'heliosShmPath')
  const allowedDir = (process.env.HELIOS_SHM_DIR ?? '/dev/shm/helios').replace(/\/+$/, '') + '/'
  const resolved = path.resolve(shmPath)
  if (!resolved.startsWith(allowedDir)) {
    throw new QemuArgValidationError(`heliosShmPath must reside under ${allowedDir}`)
  }
  const isPow2 = Number.isInteger(sizeMB) && sizeMB >= 64 && sizeMB <= 1024 && (sizeMB & (sizeMB - 1)) === 0
  if (!isPow2) {
    throw new QemuArgValidationError(`heliosShmSizeMB must be a power of two in [64, 1024], got ${sizeMB}`)
  }
  this.args.push(
    '-object', `memory-backend-file,id=helios-shm0,share=on,mem-path=${resolved},size=${sizeMB}M`,
    '-device', 'ivshmem-plain,id=helios0,memdev=helios-shm0'
  )
  return this
}

/**
 * Attach a per-VM vhost-vsock-pci device for guest-only control, doorbells, and SHM fallback.
 */
addHeliosVsock (guestCid: number): this {
  if (!Number.isInteger(guestCid) || guestCid < 3 || guestCid > 65535) {
    throw new QemuArgValidationError(`heliosVsockCid must be an integer in [3, 65535], got ${guestCid}`)
  }
  this.args.push('-device', `vhost-vsock-pci,id=helios-vsock0,guest-cid=${guestCid}`)
  return this
}
```

### 3.2 `core/src/core/VMLifecycle.ts` Lifecycle Hooks

1. **Extend `CleanupResources`:**
   Add `heliosShmPath?: string` and `heliosRegisteredVmId?: string` so partial `create()` / `start()` failures always deregister from `helios-host` and unlink the tmpfs file.

2. **Resolve Helios Mode (Both Linux and Windows!):**
   Unlike legacy Venus (`!isWindowsGuest` at `VMLifecycle.ts:2610`), Helios applies equally to **Linux and Windows** guests:
   ```typescript
   const wantsSharedGpu = config.displayType === 'infinigpu' || config.gpuMode === 'shared'
   const gpuBackend = config.gpuBackend ?? (process.env.HELIOS_ENABLED === 'true' ? 'helios' : 'venus')
   const useHelios = wantsSharedGpu && gpuBackend === 'helios'
   const useVenusSharedMem = !useHelios && !isWindowsGuest && wantsSharedGpu &&
     (config.gpuEnableVenus === true || process.env.INFINIGPU_VENUS_ENABLED === 'true')
   ```

3. **Pre-Spawn SHM Creation & `helios-host` Registration (`create()` and `start()`):**
   ```typescript
   const shmDir = process.env.HELIOS_SHM_DIR ?? '/dev/shm/helios'
   const shmSizeMB = config.heliosShmSizeMB ?? Number(process.env.HELIOS_SHM_DEFAULT_MB ?? 256)
   const shmPath = path.join(shmDir, `${config.internalName}.shm`)

   fs.mkdirSync(shmDir, { recursive: true, mode: 0o750 })
   const fd = fs.openSync(shmPath, fs.constants.O_RDWR | fs.constants.O_CREAT | fs.constants.O_NOFOLLOW, 0o600)
   try {
     fs.ftruncateSync(fd, shmSizeMB * 1024 * 1024)
   } finally {
     fs.closeSync(fd)
   }
   resources.heliosShmPath = shmPath

   // Register session + CID pinning + elastic VRAM policy before QEMU starts
   const heliosUrl = process.env.HELIOS_HOST_HTTP_URL ?? 'http://127.0.0.1:9454'
   await fetch(`${heliosUrl}/v1/vms/${encodeURIComponent(vmId)}/register`, {
     method: 'POST',
     headers: {
       'Content-Type': 'application/json',
       'X-Helios-Secret': process.env.TOKENKEY ?? ''
     },
     body: JSON.stringify({
       vm_id: vmId,
       internal_name: config.internalName,
       shm_path: shmPath,
       shm_size_bytes: shmSizeMB * 1024 * 1024,
       vsock_cid: allocatedCid,
       gpu_index: config.gpuIndex ?? 0,
       vram_min_mb: config.heliosVramMinMB ?? 2048,
       vram_max_mb: config.heliosVramMaxMB ?? 8192,
       service_class: config.heliosServiceClass ?? 'interactive',
       enable_cuda: config.gpuEnableCuda ?? false
     })
   })
   resources.heliosRegisteredVmId = vmId

   builder.addHeliosIvshmem(shmPath, shmSizeMB)
   if (fs.existsSync('/dev/vhost-vsock')) {
     builder.addHeliosVsock(allocatedCid)
   }
   ```
   > **Important Display Simplification:** When `useHelios` is `true`, do **not** pass `virtio-vga-gl,venus=on,blob=on,hostmem=4096M`. Keep a lightweight 2D boot/console display (`virtio-vga` with `gl=off`) so QEMU's main loop never holds `graphic_hw_gl_block` and Windows 11 `viogpudo.sys` never deadlocks QEMU. Keep QEMU `-sandbox on` unconditionally enabled.

4. **Deterministic Teardown (`stop()`, `delete()`, `cleanup()`, and `EventHandler` exit reaper):**
   - Call `DELETE ${HELIOS_HOST_HTTP_URL}/v1/vms/${vmId}` (2 s timeout) so `helios-host` immediately runs 22-stage Vulkan teardown, unregisters swapchains from `infinigpu-host`, and frees `helios-vram-ledger` entries.
   - After QEMU exits, unlink `/dev/shm/helios/${internalName}.shm` so tmpfs pages are returned immediately.

5. **Live Elastic VRAM Policy Updates:**
   - Forward admin VRAM slider updates to `POST ${HELIOS_HOST_HTTP_URL}/v1/vms/${vmId}/vram-policy` with `{ "vram_min_mb": ..., "vram_max_mb": ... }` (identical semantics to `infinigpu-host`'s `/vm/:vm_id/vram-policy`).

---

## 4. `infinigpu-host` Zero-Copy Present IPC (`/run/helios/present.sock`)

`infinigpu-host` binds a host-local Unix `SOCK_SEQPACKET` listener at `HELIOS_PRESENT_SOCK` (`/run/helios/present.sock`, mode `0660`, verified via `SO_PEERCRED`). All messages use little-endian `#[repr(C)]` `bytemuck::Pod` structs defined in `helios-shm` / `helios-proto` (`magic = *b"HPRS"`):

| Message | `msg_type` | Size | Direction | Frequency & Behavior |
|---|---:|---:|---|---|
| **`RegisterSwapchainImage`** | `1` | `152 B` (+ `16 B` × `(plane_count-1)` if `REG_FLAG_MULTI_PLANE`) | `helios-host` → `infinigpu-host` | **Once per swapchain image** with `SCM_RIGHTS` FDs `[image_fd]` or `[image_fd, timeline_sem_fd]`. Carries exact `vk_format`, `drm_fourcc`, `drm_modifier`, `stride`, `offset`, `allocation_size` — eliminating the NVIDIA `620.85` linear pitch bug. |
| **`PresentSlot`** | `2` | `64 B` | `helios-host` → `infinigpu-host` | **Per frame** (zero FDs on OpaqueFd / Vulkan Video; optional `sync_fd` for VAAPI when `PRESENT_FLAG_HAS_SYNC_FD` set). Encoder waits on `wait_timeline_value = 2*k - 1` (`RenderDone`), encodes directly from VRAM, and signals `signal_timeline_value = 2*k` (`EncodeDone`). |
| **`PresentAck`** | `3` | `48 B` | `infinigpu-host` → `helios-host` | **Per frame / on registration**. Reports `status` (`0=Ok`, `1=FallbackToStagingRequired`, `2=SurfaceNotFound`), `encoder_queue_depth`, `encode_complete_ns`, `target_refresh_mhz`, and `reserved & 1 = client_vrr_enabled`. `helios-host` mirrors this into `HostStatusBlock` CL2 + `sync_slots` for zero-jitter guest frame pacing. |
| **`UnregisterSurface`** | `4` | `24 B` | `helios-host` → `infinigpu-host` | On swapchain destroy/resize/VM teardown. `infinigpu-host` drains in-flight encode (bounded 250 ms), releases imported image/semaphore handles, and closes cached FDs. |

### Encoder Import Paths (Vendor-Neutral)
1. **NVIDIA (`REG_FLAG_OPAQUE_FD`):** Import `image_fd` via `cuImportExternalMemory(CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD)` + `cuImportExternalSemaphore(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD)` (wait/signal via `params.fence.value`) → PTX RGBx→NV12 kernel (~0.12 ms) → NVENC.
2. **Cross-Vendor Vulkan Video (`VK_KHR_video_encode_queue`):** Import `image_fd` + timeline semaphore directly into `infinigpu-host`'s Vulkan Video encode queue.
3. **AMD / Intel VAAPI (DMA-BUF):** Import `image_fd` with explicit `drm_modifier`, `stride`, and `offset` via `VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2` (never `DRM_FORMAT_MOD_INVALID`) → VAAPI VPP + H.264/HEVC/AV1 encode.
4. **Automatic Fallback:** If `infinigpu-host` returns `PresentAck { status: 1 }`, `helios-host` transparently switches that swapchain to tight-stride staging (`ReadbackShm` / `ExternalFrameSlot`) without dropping the session.

---

## 5. Guest VM Unattended Provisioning

All guest packaging artifacts live in [`helios/packaging/guest/`](../packaging/guest/).

### 5.1 Linux Guests (Ubuntu 24.04 / Debian / Fedora / Arch)

During unattended ISO/cloud-init build (or live VM provisioning):

```bash
sudo ./install-helios-guest.sh
```

What it configures:
1. Installs `/usr/lib/x86_64-linux-gnu/libhelios_vk_icd.so` and registers `/usr/share/vulkan/icd.d/helios_icd.json`.
2. Installs `/etc/udev/rules.d/99-helios-ivshmem.rules` granting `video`/`render` group `0660` read/write access to PCI `1af4:1110` `resource2` (so non-root desktop sessions map `ivshmem-plain` directly without `sudo`).
3. Configures `/etc/profile.d/helios-gpu.sh`:
   - `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/helios_icd.json`
   - `MESA_LOADER_DRIVER_OVERRIDE=zink` and `GALLIUM_DRIVER=zink` (unlocking hardware-accelerated **OpenGL 4.6** for Blender, CAD, GTK4, and browsers over Helios Vulkan without `virglrenderer`).
4. Installs and enables `helios-guest-agent.service` (`/run/helios/guest-broker.sock`) to lease disjoint `QueuePairControl[q]` stripes and `COHERENT_SHM` super-slabs to concurrent guest Vulkan processes (with automatic `AF_VSOCK:9455` fallback for overflow processes).

### 5.2 Windows 10/11 Guests (Secure Boot ON — Zero Custom Kernel Signing)

During Infinibay Windows unattended `specialize` / `FirstLogonCommands` (using the attached `virtio-win.iso`):

```powershell
powershell -ExecutionPolicy Bypass -File .\install-helios-guest.ps1 -VirtioIsoDrive D:
```

What it configures:
1. **WHQL-Signed Shared Memory & Vsock Drivers:** Installs Red Hat's Microsoft WHQL-signed `ivshmem.sys` (PCI `1AF4:1110`, `IVSHMEM_CACHE_CACHED` BAR2 mapping) and `viosock.sys` (`AF_VSOCK:9455` control/doorbell/fallback) via `pnputil /add-driver /install`. Works with **Secure Boot enabled** and zero test-signing hacks.
2. **Dual x64 + WOW64 x86 Vulkan 1.3 ICDs:** Installs `C:\Program Files\Helios\helios_vk_icd.dll` and `helios_vk_icd_x86.dll` and registers them under:
   - `HKLM\SOFTWARE\Khronos\Vulkan\Drivers`
   - `HKLM\SOFTWARE\WOW6432Node\Khronos\Vulkan\Drivers`
3. **Multi-Process Lease Broker:** Registers `HeliosGuestAgent` Windows service exposing `\\.\pipe\helios-shm-broker` (assigning disjoint SHM queues/slabs to primary apps; secondary & WOW64 processes automatically share or fall back to `viosock.sys`).
4. **DirectX 8–12 & OpenGL 4.6 Translation Stack (Safe Per-App Deployment — Never Modifies `System32` / DWM):**
   - Stages **DXVK** (`d3d8.dll`, `d3d9.dll`, `d3d10core.dll`, `d3d11.dll`, `dxgi.dll`), **VKD3D-Proton** (`d3d12.dll`, `d3d12core.dll`), and **Mesa Zink / ANGLE** (`opengl32.dll`, `libEGL.dll`, `libGLESv2.dll`) under `C:\Program Files\Helios\runtime\{dxvk,vkd3d,zink}\{x64,x86}\`.
   - Provides `helios-launch.exe` (and per-app DLL deployment helper) so games, CAD tools, and creative apps use full GPU acceleration while keeping Windows Explorer/DWM untouched and rock-solid.

---

## 6. Production Security & Verification Checklist

Before enabling Helios in multi-tenant production:

- [ ] **Auth Secret Set:** `HELIOS_SECRET` (`${TOKENKEY}`) is non-empty; `--dev-no-auth` is **never** passed in production.
- [ ] **TLS 1.3 on Non-Loopback TCP:** If `HELIOS_TCP_BIND` is set to a non-loopback address (`0.0.0.0:9456`), `HELIOS_REQUIRE_TLS=true`, `HELIOS_TLS_CERT`, and `HELIOS_TLS_KEY` are configured.
- [ ] **Process-per-VM Sandbox for Untrusted Multi-Tenant BDA/CUDA:** Set `HELIOS_SANDBOX_MODE=process-per-vm` whenever untrusted multi-VM tenants have `VK_KHR_buffer_device_address` or `gpuEnableCuda=true` enabled (since `VK_EXT_robustness2` does not bounds-check `PhysicalStorageBuffer` raw GPU pointers).
- [ ] **Per-VM SHM Permissions:** Verify `/dev/shm/helios/*.shm` files are mode `0600` (or `0660` scoped to a dedicated `helios` group), never world-readable.
- [ ] **Smoke & Benchmark Verification:**
  ```bash
  # 1. Verify workspace tests & clippy
  cargo test --manifest-path helios/Cargo.toml --workspace
  cargo clippy --manifest-path helios/Cargo.toml --workspace --all-targets -- -D warnings

  # 2. Run release microbenchmarks + live host GPU benchmarks
  cargo run --release --manifest-path helios/Cargo.toml -p helios-bench -- all --json /tmp/helios-bench.json

  # 3. Verify live Vulkan enumeration through libhelios_vk_icd.so
  VK_ICD_FILENAMES=helios/packaging/guest/helios_icd.json vulkaninfo --summary
  ```
