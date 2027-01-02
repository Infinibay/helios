```text
Network Working Group                                        Infinibay Project
Request for Comments: RFC-0002                                        Helios WG
Category: Standards Track                                    Protocol Version: 1.0
Status: Normative Specification                              Wire Version: 0x00010000
```

# RFC-0002: The Helios GPU Virtualization & Remoting Protocol (v1.0)

## Abstract

This document specifies the **Helios GPU Virtualization & Remoting Protocol**, version 1.0 (`0x00010000`). Helios enables guest virtual machines (Linux and Windows) to execute hardware-accelerated **Vulkan 1.3** graphics/compute workloads and **CUDA Driver API** compute workloads on host GPUs (NVIDIA, AMD, and Intel) with sub-millisecond shared-memory command submission, zero-copy host-imported coherent memory (`COHERENT_SHM`), and zero-copy GPU-surface presentation to a host display streamer (`HPRS`).

This specification is **language-agnostic** and **normative**. Any conforming guest client, guest broker, host GPU executor, or display-streamer receiver implemented in any language MUST interoperate solely by adhering to the binary layouts, memory-ordering protocols, state machines, and security invariants defined herein.

---

## Status of This Memo

This document defines the canonical wire, shared-memory, inter-process communication (IPC), and HTTP control-plane specifications for Helios Protocol v1.0. All multi-byte integer fields are encoded in **little-endian** byte order unless explicitly stated otherwise.

## Conventions and Terminology

The key words **"MUST"**, **"MUST NOT"**, **"REQUIRED"**, **"SHALL"**, **"SHALL NOT"**, **"SHOULD"**, **"SHOULD NOT"**, **"RECOMMENDED"**, **"MAY"**, and **"OPTIONAL"** in this document are to be interpreted as described in **RFC 2119**.

### Binary Notation Conventions

- `u8`, `u16`, `u32`, `u64`: Unsigned 8-, 16-, 32-, and 64-bit little-endian integers.
- `i32`, `i64`: Two's-complement signed 32- and 64-bit little-endian integers.
- `f32`: IEEE 754 single-precision floating-point value transmitted as `u32` little-endian bit pattern.
- `bytes[N]`: Fixed-length raw byte array of `N` octets.
- `str` / `blob`: Length-prefixed byte sequence encoded as `u32 byte_length` followed immediately by `byte_length` UTF-8 octets (for `str`) or raw octets (for `blob`), with no trailing NUL terminator unless explicitly noted.
- `align_up(x, A)`: Smallest multiple of power-of-two `A` greater than or equal to `x`, i.e. `((x + A - 1) & ~(A - 1))`.
- Cache line (`CL`): 64-byte (`0x40`) hardware coherence granule.
- Page: 4096-byte (`0x1000`) OS virtual memory page; huge page: 2 MiB (`0x200000`).

### Magic Identifiers

All 4-byte protocol magic signatures are ASCII strings stored in sequential byte order (equivalently, little-endian `u32`):

| ASCII Magic | Little-Endian `u32` | Protocol Domain |
| :--- | :--- | :--- |
| `"HLOS"` | `0x534F4C48` | IVSHMEM BAR2 Superblock (Section 1) |
| `"HLBA"` | `0x41424C48` | Shared-Memory Bulk Arena Header (Section 1.6) |
| `"HLHS"` | `0x53484C48` | Windows Kernel Shared-Memory Driver Info (Section 2.2) |
| `"HLBR"` | `0x52424C48` | Guest Broker Initial Lease Reply (Section 2.3) |
| `"HLBC"` | `0x43424C48` | Guest Broker Sub-Slab Chunk RPC (Section 2.4) |
| `"HCMD"` | `0x444D4348` | Binary Vulkan Command Buffer Stream (Section 4.9) |
| `"GPIP"` (`"PIPG"` LE) | `0x47504950` | Extended Graphics Pipeline State Marker (Section 4.6) |
| `"HLPC"` | `0x43504C48` | Pipeline Cache Persistence Header (Section 3.9) |
| `"HPRS"` | `0x53525048` | Host Zero-Copy Present IPC (Section 6.2) |
| `"HIRQ"` | `0x51524948` | Hyperion <-> Helios WDDM Eventfd/IRQ Handshake (Section 6.3) |

---

## Architecture Overview

A Helios deployment spans four cooperating protocol peers connected by four distinct transport boundaries:

```text
+-------------------------------------------------------------------------+
| GUEST VIRTUAL MACHINE (Linux / Windows)                                 |
|                                                                         |
|  +---------------------------+     +---------------------------------+  |
|  | Vulkan Application        |     | CUDA Application                |  |
|  |  -> Helios Vulkan ICD     |     |  -> Helios CUDA Driver ICD      |  |
|  +-------------+-------------+     +----------------+----------------+  |
|                |  (A) Broker IPC (Section 2)        |                   |
|                |  Unix SCM_RIGHTS / Win Named Pipe  |                   |
|                v                                    v                   |
|  +-------------------------------------------------------------------+  |
|  | Guest Broker Daemon (Queue & COHERENT_SHM Sub-Slab Lease Manager) |  |
|  +-------------------------------------------------------------------+  |
|                |  (B) IVSHMEM BAR2 Shared Memory (Section 1)            |
|                |      OR Stream Fallback: TCP/VSOCK (Section 3)         |
+================|========================================================+
                 |  Hypervisor PCIe IVSHMEM BAR2 / Stream Socket
+================v========================================================+
| HOST SYSTEM                                                             |
|  +-------------------------------------------------------------------+  |
|  | Helios Host Daemon (Multi-Queue Poller, Session State, VRAM Quota)|  |
|  |   +---------------------------+  +-----------------------------+  |  |
|  |   | Vulkan 1.3 Execution      |  | CUDA Driver Execution       |  |  |
|  |   | (NVIDIA / AMD / Intel)    |  | (Dynamic libcuda, NVIDIA)   |  |  |
|  |   +-------------+-------------+  +-----------------------------+  |  |
|  |                 |                                                 |  |
|  |   (D) HTTP/1.1 Control Plane (:9454, Section 7.2)                 |  |
|  +-----------------|-------------------------------------------------+  |
|                    |  (C) HPRS IPC (/run/helios/present.sock, Sec 6)    |
|                    |      AF_UNIX SOCK_SEQPACKET + SCM_RIGHTS FD        |
|                    v                                                    |
|  +-------------------------------------------------------------------+  |
|  | Host Display Streamer (Zero-Copy GPU Surface Import & Encode)     |  |
|  +-------------------------------------------------------------------+  |
+-------------------------------------------------------------------------+
```

**Design Separation**:
1. **Data Plane (Shared Memory or Stream)**: Carries `OP_CTRL_*`, `OP_VK_*`, `OP_WSI_*`, `OP_EVT_*`, and `OP_CUDA_*` RPC packets framed with a uniform 32-byte header.
2. **Guest Multiplexing Plane (Broker)**: Grants exclusive per-process queue pairs and on-demand 8 MiB `COHERENT_SHM` sub-slabs inside a single shared IVSHMEM BAR2 region, and cleans up leaked sessions on client crash or host restart.
3. **Host Presentation Plane (`HPRS`)**: Transfers exported GPU surface file descriptors (`OPAQUE_FD` / `DMA_BUF`) from the Helios host to the display streamer for zero-copy hardware encoding.
4. **Operator Control Plane (HTTP/1.1)**: Registers/unregisters VMs, inspects live shared-memory telemetry, queries physical GPU capabilities, and updates VRAM quotas.

---

## 1. IVSHMEM BAR2 Shared Memory Transport & Geometry

### 1.1 Global BAR2 Memory Map

When operating over PCIe IVSHMEM BAR2 (or host-backed `memfd`/shared file), the shared-memory region MUST have a total size `total_shm_size` that is a multiple of 4096 bytes (`PAGE_SIZE`) and MUST fall within:

- **Minimum**: `64 MiB` (`67,108,864` bytes) for full-featured production regions (transport-level framing parsers MUST tolerate test regions down to `16 KiB` if page-aligned and self-consistent).
- **Default**: `256 MiB` (`268,435,456` bytes).
- **Maximum**: `4 GiB` (`4,294,967,296` bytes).

The region is partitioned into six strictly non-overlapping, monotonically ordered sub-regions:

```text
Offset (Hex)            Size                              Region
+-----------------------+---------------------------------+---------------------------+
| 0x0000_0000           | 4 KiB (0x1000)                  | 1. ShmSuperblock          |
+-----------------------+---------------------------------+---------------------------+
| 0x0000_1000           | 4 KiB (0x1000)                  | 2. HostStatusBlock        |
+-----------------------+---------------------------------+---------------------------+
| 0x0000_2000           | align_up(queue_count * 512, 4K) | 3. QueueTable             |
+-----------------------+---------------------------------+---------------------------+
| rings_offset          | sum_q(cmd_cap + comp_cap)       | 4. Command & Comp Rings   |
+-----------------------+---------------------------------+---------------------------+
| bulk_arena_offset     | 20 KiB hdr + sum_q(g2h + h2g)   | 5. BulkArena (optional)   |
+-----------------------+---------------------------------+---------------------------+
| coherent_heap_offset  | remaining aligned bytes         | 6. COHERENT_SHM Heap      |
+-----------------------+---------------------------------+---------------------------+
```

#### Sizing and Alignment Constraints

- `queue_count`: MUST be in `[1, 64]` (default `48` for multi-process / WDDM hosts; `4` for compact regions).
- `queue_ctrl_stride`: MUST equal `512` bytes (`0x200`, 8 cache lines).
- Ring capacities (`cmd_ring_capacity`, `comp_ring_capacity`): MUST be powers of two in `[64 KiB, 4 GiB]`. Default capacities are `CmdRing = 2 MiB`, `CompRing = 256 KiB`, `BulkPerQueue = 4 MiB` (split equally into `2 MiB` G2H and `2 MiB` H2G per queue).
- **Automatic Tiering for Small SHM Regions**: When configuring a VM's BAR2 region, a host SHOULD step down per-queue ring and bulk capacities across tiers (`2 MiB / 256 KiB / 4 MiB` -> `2 MiB / 256 KiB / 2 MiB` -> `256 KiB / 64 KiB / 512 KiB` -> `64 KiB / 64 KiB / 256 KiB`) so that non-zero `COHERENT_SHM` heap headroom remains available.
- `max_inline_packet_bytes`: MUST equal `min(cmd_ring_capacity / 4, 262144)` (`256 KiB`). For each individual ring of capacity `C`, the ring's maximum inline packet size is `min(C / 4, 262144)`.
- `bulk_arena_offset`: MUST be aligned to `2 MiB` (`0x200000`) whenever `bulk_arena_size >= 4 MiB` and `total_shm_size >= 16 MiB`; otherwise aligned to `4 KiB`.
- `coherent_heap_offset`: MUST be aligned to `coherent_heap_align` (default `2 MiB`, or `4 KiB` on constrained regions, and MUST be a power-of-two multiple of the physical GPU's `minImportedHostPointerAlignment`).

### 1.2 ShmSuperblock (`0x0000..0x1000`, 4096 Bytes)

The Superblock is divided into four cache-line-isolated ownership domains (`CL0..CL3`) to eliminate false sharing between host and guest cores:

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ CL0 (0x0000)
|                    magic = "HLOS" (0x534F4C48)                | +0x00 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                   version = 0x00010000 (1.0)                  | +0x04 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        total_shm_size                         | +0x08 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        host_features                          | +0x10 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|          queue_count          |       queue_ctrl_stride       | +0x18 (u32,u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                     status_block_offset                       | +0x20 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      status_block_size                        | +0x28 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      queue_table_offset                       | +0x30 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       queue_table_size                        | +0x38 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ CL1 (0x0040)
|                         rings_offset                          | +0x40 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                          rings_size                           | +0x48 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      bulk_arena_offset                        | +0x50 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       bulk_arena_size                         | +0x58 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                     coherent_heap_offset                      | +0x60 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      coherent_heap_size                       | +0x68 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|      coherent_heap_align      |    max_inline_packet_bytes    | +0x70 (u32,u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                         session_epoch                         | +0x78 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ CL2 (0x0080)
|          host_state           |       host_doorbell_mode      | +0x80 (u32,u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        active_features                        | +0x88 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       host_spin_budget_ns                     | +0x90 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    reserved_cl2 (40 bytes)                    | +0x98..+0xBF
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+ CL3 (0x00C0)
|          guest_state          |    guest_requested_queues     | +0xC0 (u32,u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        guest_features                         | +0xC8 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        guest_pid_hash                         | +0xD0 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|         guest_os_kind         |    reserved_cl3 (36 bytes)    | +0xD8..+0xFF
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    reserved_superblock (3840 bytes)           | +0x100..+0xFFF
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

#### Ownership and Immutability Rules

- **CL0–CL1 (`0x0000..0x007F`)**: Written by the host during initialization and **strictly immutable** once `host_state` transitions from `HOST_STATE_INIT (0)` to `HOST_STATE_READY (1)` with Release memory ordering. Guests MUST read CL0–CL1 only after observing `host_state >= HOST_STATE_READY` with Acquire ordering.
- **CL2 (`0x0080..0x00BF`)**: Written exclusively by the host via atomic operations; read by guests.
- **CL3 (`0x00C0..0x00FF`)**: Written exclusively by the guest broker via atomic operations; read by the host.

#### Enumeration Values

- **`host_state` (`u32` at `+0x80`)**: `0 = INIT`, `1 = READY`, `2 = ACTIVE`, `3 = RESETTING`, `4 = SHUTDOWN`, `5 = FAULTED`.
- **`host_doorbell_mode` (`u32` at `+0x84`)**: `0 = SPIN_POLL`, `1 = EVENTFD`, `2 = IVSHMEM_MSIX`, `3 = FUTEX`.
- **`guest_state` (`u32` at `+0xC0`)**: `0 = DETACHED`, `1 = NEGOTIATING`, `2 = ACTIVE`, `3 = DETACHING`.
- **`guest_os_kind` (`u32` at `+0xD8`)**: `0 = UNKNOWN`, `1 = LINUX`, `2 = WINDOWS`.

#### Feature Negotiation Bitmask (`u64`)

| Bit | Mask | Name | Normative Meaning |
| :--- | :--- | :--- | :--- |
| 0 | `0x0001` | `FEAT_COHERENT_SHM` | Zero-copy guest-mapped BAR2 memory imported via `VK_EXT_external_memory_host`. |
| 1 | `0x0002` | `FEAT_MULTI_QUEUE` | Concurrent per-process queue pairs (`queue_count > 1`). |
| 2 | `0x0004` | `FEAT_DOORBELL_EVENTFD` | Eventfd / IVSHMEM MSI-X doorbell wakeups supported. |
| 3 | `0x0008` | `FEAT_ZERO_COPY_PRESENT` | Host zero-copy `HPRS` export to display streamer supported. |
| 4 | `0x0010` | `FEAT_VRAM_PRESSURE` | Proactive `OP_EVT_VRAM_PRESSURE` telemetry and status-block fields active. |
| 5 | `0x0020` | `FEAT_TIMELINE_SLOTS` | Lock-free timeline semaphore and WSI sync slots in `HostStatusBlock`. |
| 6 | `0x0040` | `FEAT_CUDA_PROXY` | Unified CUDA Driver API remoting (`OP_CUDA_*`) available on this host GPU. |
| 7 | `0x0080` | `FEAT_BULK_ARENA` | Per-queue lock-free G2H/H2G FIFO bulk transfer arena present. |

#### Handshake and L2 Session Epoch Fencing

1. Host initializes all regions, sets `session_epoch` to a **strictly non-zero** monotonically unique 64-bit value (e.g., nanosecond boot timestamp or non-zero epoch counter), and publishes `host_state = HOST_STATE_READY (1)` with Release ordering.
2. Guest broker attaches, reads `host_features` and `session_epoch`, writes `guest_features`, `guest_requested_queues`, `guest_pid_hash`, `guest_os_kind`, and sets `guest_state = GUEST_STATE_NEGOTIATING (1)` with Release ordering.
3. Host computes `active_features = host_features & guest_features`, writes `active_features`, and publishes `host_state = HOST_STATE_ACTIVE (2)` with Release ordering.
4. Guest broker observes `HOST_STATE_ACTIVE` with Acquire ordering and sets `guest_state = GUEST_STATE_ACTIVE (2)`.
5. **Guest Soft-Reboot Reset (Edge-Triggered)**: When the host is already in `HOST_STATE_ACTIVE (2)` and observes a rising-edge transition of `guest_state` into `GUEST_STATE_NEGOTIATING (1)` (i.e., `prev_guest_state != GUEST_STATE_NEGOTIATING`), the host MUST execute a full boot-session reset (`reset_guest_boot_session!`: tearing down all prior VM contexts, shared surfaces/syncs, and WDDM scanout state, resetting `active_contexts = 0`, and re-initializing queue rings/bulk arenas), re-compute `active_features = host_features & guest_features`, and remain in `HOST_STATE_ACTIVE (2)`. Because the reset is strictly edge-triggered, the host MUST NOT re-reset repeatedly while the guest completes its `NEGOTIATING -> ACTIVE` transition.

> **Rationale / Failure Modes Prevented (L2 Session Epoch Fencing):**
> If the host daemon restarts while a VM continues running, the VM's BAR2 mapping remains valid in guest physical memory. Without a non-zero `session_epoch` (and `host_state == HOST_STATE_READY` transition), guest ICDs would continue pushing packets referencing stale handles and ring cursors from the dead host session into freshly zeroed rings, causing silent corruption or permanent hangs. Detecting a changed `session_epoch` or `HOST_STATE_READY` triggers an immediate broker generation bump, cleanly severing stale leases and re-initializing the handshake.

### 1.3 HostStatusBlock (`0x1000..0x2000`, 4096 Bytes)

Written exclusively by the host using atomic Release stores; read lock-free by guests using Acquire loads.

```text
Offset   Width  Field                         Description
+0x000   u64    host_heartbeat_ns             Host monotonic heartbeat timestamp (ns)
+0x008   u32    sticky_device_lost            0 = healthy; non-zero = VkDevice lost
+0x00C   i32    first_async_error_vk_result   First VkResult recorded on async error
+0x010   u64    first_async_error_seq         Packet seq_id of first async error
+0x018   u32    first_async_error_queue_op    (queue_id << 16) | opcode
+0x01C   u32    async_error_count             Total async errors observed in session
+0x020   32 B   reserved_cl0                  Zero-filled
--- CL1 (+0x040) ---
+0x040   u64    vram_used_bytes               Current VM VRAM usage charged to ledger
+0x048   u64    vram_soft_limit_bytes         Soft watermark (elevated pressure trigger)
+0x050   u64    vram_hard_limit_bytes         Hard quota (rejects new allocations)
+0x058   u32    vram_pressure_level           0=NORMAL, 1=ELEVATED, 2=CRITICAL
+0x05C   u32    reserved_cl1_pad              Zero-filled
+0x060   u64    vram_pressure_seq             Monotonic counter incremented per change
+0x068   24 B   reserved_cl1                  Zero-filled
--- CL2 (+0x080) ---
+0x080   u64    last_present_complete_id      Latest completed WSI present_id
+0x088   u64    last_present_timestamp_ns     Host monotonic completion timestamp (ns)
+0x090   u32    encoder_queue_depth           Display streamer pending frames
+0x094   u32    target_refresh_mhz            Target refresh rate in millihertz
+0x098   u32    last_encode_us                Most recent frame encode duration (us)
+0x09C   u32    pacing_flags                  Display/encoder status bitmask (below)
+0x0A0   i64    pacing_phase_offset_ns        VSync/encode phase adjustment (ns)
+0x0A8   24 B   reserved_cl2                  Zero-filled
--- CL3 (+0x0C0) — WDDM 2.x KMD Live Telemetry & Fence Watermarks (RFC-0003) ---
+0x0C0   u64    kmd_fence_completed           Highest completed WDDM Engine 0 (3D/Render) fence ID
+0x0C8   u64    kmd_fence_node1_completed     Highest completed WDDM Engine 1 (Copy/Paging) fence ID
+0x0D0   u64    kmd_vsync_seq                 Monotonic host VSync/present sequence counter
+0x0D8   u32    kmd_irq_armed                 Non-zero while KMD requests HIRQ fence/VSync pulses
+0x0DC   u32    kmd_active_primary_surface_id Active WDDM primary scanout surface global ID
+0x0E0   u64    kmd_active_present_id         Latest completed WDDM present ID on primary scanout
+0x0E8   24 B   reserved_cl3                  Zero-filled
--- CL4..CL63 (+0x100..+0xFFF) ---
+0x100   3840 B sync_slots[480]               480 x atomic u64 timeline/KMD/WSI slots
```

#### `pacing_flags` (`u32` at `+0x09C`)

- Bit 0 (`0x0001`): `CLIENT_VRR` (variable refresh rate active on viewer).
- Bits 1–2 (`0x0006`): `ACTIVE_MODE` (`0 = DirectZeroCopy`, `1 = ReadbackShm`, `2 = ReadbackStream`).
- Bits 3–4 (`0x0018`): `SWAPCHAIN_STATUS` (`0 = OPTIMAL`, `1 = SUBOPTIMAL`, `2 = OUT_OF_DATE`).
- Bit 5 (`0x0020`): `ENCODER_OVERLOADED`.
- Bit 6 (`0x0040`): `DISPLAY_DISCONNECTED`.

#### `sync_slots[480]` Partitioning & WSI `2*k` Parity Invariant (`0x1100`)

- `SYNC_SLOT_NONE = 0xFFFF` (`u16` sentinel indicating no assigned slot).
- **3-Way Disjoint Ownership Partitioning**:
  - **Slots `0..319` (320 slots)**: User-mode driver (UMD) dynamically allocated Vulkan / DX11 / DX12 / OpenGL fence and timeline semaphore progress counters (host writes monotonic `u64` counter with Release ordering; guest polls locally with zero RPC round-trips for `vkGetSemaphoreCounterValue`, `vkWaitSemaphores`, and `vkWaitForFences`).
  - **Slots `320..383` (64 slots)**: Reserved exclusively for WDDM 2.x KMD per-node DMA and paging fence synchronization (RFC-0003), isolated from UMD slot allocation.
  - **Slots `384..479` (96 slots = 48 even/odd pairs)**: Reserved for WSI swapchain acquire/present synchronization pairs `(acquire_slot = 384 + 2*j, present_slot = 384 + 2*j + 1)` for `j in 0..47`, returned by `OP_WSI_CREATE_SWAPCHAIN` as `(timeline_sync_slot, present_id_sync_slot)`.
- **MANDATORY WSI Timeline Slot Odd/Even (`2*k`) Parity Protocol**:
  - On `OP_WSI_CREATE_SWAPCHAIN`, the host MUST initialize both `sync_slots[acquire_slot]` and `sync_slots[present_slot]` to `0` (Release) and initialize the swapchain's internal `encode_done_val = 0`.
  - Each swapchain present `k` (`k = 1, 2, 3, ...`) uses a **2-phase odd/even timeline counter** satisfying strict monotonicity `2*(k - 1) < 2*k - 1 < 2*k`:
    - **Odd value `render_done_val = 2*k - 1`** (`1, 3, 5, ...`): GPU render completion / encode in-flight watermark (supplied to HPRS as `PresentSlot.wait_timeline_value`). While `sync_slots[acquire_slot]` holds an odd value, frame `k` is still in-flight in the host encoder.
    - **Even value `encode_done_val = 2*k`** (`2, 4, 6, ...`): Encode / readback completion watermark (`PresentSlot.signal_timeline_value`). Upon completing present `k`, the host **MUST** advance `encode_done_val` by **`+2` (`encode_done_val += 2`)** — NEVER `+1` — and publish the even value `2*k` to `sync_slots[acquire_slot]` with **Release** ordering across **all** present modes (`DirectZeroCopy`, `ReadbackShm`, and `ReadbackStream`), while publishing the monotonic `present_id` (`1, 2, 3, ...`) to `sync_slots[present_slot]` with Release ordering.
  > **Rationale / Failure Modes Prevented (DXVK 2.6+ Frame-Pacer Stall):**
  > Guest ICDs and DXVK 2.6+ FramePacers wait on `sync_slots[acquire_slot] >= 2*k` (even values) before recycling swapchain images. Incrementing `encode_done_val` by `+1` leaves the slot permanently odd or lagging by a factor of 2, causing an unrecoverable WSI deadlock (observed in live DXVK 2.6+ titles such as Quasimorph hanging at frame 19) and triggering diagnostic odd-slot stall alerts (`L3-SYNC-01`).

### 1.4 QueueTable & `QueuePairControl` (`0x2000`, Stride 512 Bytes)

Each queue `q` (`0 <= q < queue_count`) owns an 8-cache-line (512-byte) control block at `queue_table_offset + q * 512`. Every mutable atomic field is isolated on its owner's cache line:

| Cache Line | Offset | Owner | Fields |
| :--- | :--- | :--- | :--- |
| CL0 | `+0x000` | Immutable | `+0x00 queue_id(u32)`, `+0x04 queue_role(u32: 0=GENERAL, 1=TRANSFER, 2=CONTROL)`, `+0x08 cmd_ring_offset(u64)`, `+0x10 cmd_ring_capacity(u64)`, `+0x18 comp_ring_offset(u64)`, `+0x20 comp_ring_capacity(u64)`, `+0x28 host_doorbell_vector(u32)`, `+0x2C guest_doorbell_vector(u32)` |
| CL1 | `+0x040` | Guest (Cmd Producer) | `+0x40 cmd_head(u64)`, `+0x48 produced_cmd_seq(u64)`, `+0x50 cmd_prod_state(u32: 0=ACTIVE, 1=WAITING_FOR_SPACE)` |
| CL2 | `+0x080` | Host (Cmd Consumer) | `+0x80 cmd_tail(u64)`, `+0x88 consumed_cmd_seq(u64)`, `+0x90 cmd_cons_state(u32: 0=POLLING, 1=SLEEPING)` |
| CL3 | `+0x0C0` | Telemetry | `+0xC0 cmd_doorbell_kicks(u64)` |
| CL4 | `+0x100` | Host (Comp Producer) | `+0x100 comp_head(u64)`, `+0x108 produced_comp_seq(u64)`, `+0x110 comp_prod_state(u32: 0=ACTIVE, 1=WAITING_FOR_SPACE)` |
| CL5 | `+0x140` | Guest (Comp Consumer) | `+0x140 comp_tail(u64)`, `+0x148 consumed_comp_seq(u64)`, `+0x150 comp_cons_state(u32: 0=POLLING, 1=SLEEPING)` |
| CL6 | `+0x180` | Telemetry | `+0x180 comp_doorbell_kicks(u64)` |
| CL7 | `+0x1C0` | Reserved | 64 bytes zero-filled |

Queue `0` is tagged `queue_role = CONTROL (2)` while queues `1..queue_count-1` are tagged `queue_role = GENERAL (0)` (or `TRANSFER (1)`). All queues `0..queue_count-1` are leasable to guest client processes by the guest broker; the host scopes per-queue context ownership as `owner_group_id = queue_id + 1`.

### 1.5 SPSC Ring Buffer Protocol

Each queue pair owns two lock-free Single-Producer Single-Consumer (SPSC) byte ring buffers:
- **CmdRing**: Guest produces (`cmd_head`), Host consumes (`cmd_tail`).
- **CompRing**: Host produces (`comp_head`), Guest consumes (`comp_tail`).

#### Monotonic Cursors & 8-Byte Alignment

- `head` and `tail` are monotonically non-decreasing unsigned 64-bit byte offsets that are **always multiples of 8**.
- Ring byte index is computed as `off = cursor & (cap - 1)`.
- Used bytes: `used = head - tail` (wrapping unsigned subtraction). A consumer MUST treat `used > cap` as a fatal ring corruption fault.
- Free bytes: `free = cap - used`.
- Every packet occupies `aligned_size = align_up(32 + payload_len, 8)` bytes, with trailing alignment bytes zero-filled.

#### Wrap-Around Pad Sentinel (`OP_NOP_PAD`)

A ring packet MUST NEVER be split across the physical end of the ring buffer. Before writing a packet of size `aligned_size`:

1. Let `off = head & (cap - 1)` and `rem = cap - off`.
2. If `off + aligned_size > cap`:
   - `rem` is guaranteed to be a multiple of 8 and `>= 8`.
   - The producer MUST verify `free >= rem + aligned_size`.
   - The producer writes an 8-byte `OP_NOP_PAD` sentinel at `ring_base + off`:
     - `+0x00`: `total_len = rem` (`u32`)
     - `+0x04`: `opcode = 0x0000` (`OP_NOP_PAD`, `u16`)
     - `+0x06`: `flags = 0x0000` (`u16`)
   - The producer writes the real packet starting at `ring_base + 0`.
   - The producer advances `head` by `rem + aligned_size`.
3. Otherwise (`off + aligned_size <= cap`):
   - The producer verifies `free >= aligned_size`, writes the packet at `ring_base + off`, and advances `head` by `aligned_size`.

#### Producer Memory-Ordering Protocol (Write-Combining Safe)

1. Write packet header, payload, and zero-padding into the ring buffer.
2. Execute a store-fence (`sfence` on x86-64 / `dmb st` on AArch64) to flush Write-Combining (WC) PCIe BAR2 store buffers before publishing `head`.
3. Store `produced_seq` (Relaxed/Release) and publish `head` with **Release** ordering.
4. Execute a **SeqCst** fence, load peer's `cons_state` with **Acquire** ordering, and if `cons_state == SLEEPING (1)`, increment `doorbell_kicks` and trigger the configured doorbell wakeup.

#### Consumer TOCTOU-Safe Copy-Before-Validate Protocol

1. Load `head` with **Acquire** ordering. If `head == local_tail`, ring is empty.
2. Validate `head - local_tail <= cap`; otherwise fault.
3. Let `off = local_tail & (cap - 1)` and `rem = cap - off`.
4. Read the first 8 bytes at `ring_base + off` into **private local storage** (never re-reading from SHM after validation).
5. If `opcode == OP_NOP_PAD (0x0000)`:
   - Validate `total_len == rem` and `rem <= head - local_tail`.
   - Advance `local_tail += rem`, store `tail` with **Release** ordering, and loop.
6. Otherwise, copy the full 32-byte header into private local memory and validate:
   - `total_len >= 32`, `(total_len % 8) == 0`, `total_len <= max_inline_packet_bytes`, `total_len <= rem`, `total_len <= head - local_tail`.
   - `total_len == align_up(32 + payload_len, 8)`.
   - `(flags & FLAG_COMPRESSED) == 0` (`FLAG_COMPRESSED` is **MUST NOT** be used on SHM rings).
   - If `(flags & FLAG_BULK_REF) != 0`, `payload_len` MUST equal `16`.
7. Copy `payload_len` bytes into a private destination buffer (or parse directly from private copy), then advance `local_tail += total_len`, store `consumed_seq`, and publish `tail` with **Release** ordering.
8. Execute a **SeqCst** fence, load peer's `prod_state` with **Acquire** ordering, and if `prod_state == WAITING_FOR_SPACE (1)`, wake the producer.

> **Rationale / Failure Modes Prevented (TOCTOU & WC Visibility):**
> A malicious or buggy guest controls SHM bytes concurrently with host parsing. Copying the header and payload into private host memory *before* checking lengths, opcodes, or offsets eliminates Time-of-Check-to-Time-of-Use (TOCTOU) double-fetch vulnerabilities. The explicit `sfence` before `head.store(Release)` prevents PCIe Write-Combining buffers from reordering payload writes behind the `head` update, which otherwise causes the host to read stale/zeroed command bytes.

### 1.6 BulkArena FIFO Slab Protocol

Payloads larger than a ring's `max_inline_packet_bytes - 32` spill into the queue's lock-free `BulkArena` and are referenced inline by a 16-byte `BulkArenaRef` with `FLAG_BULK_REF (0x0002)` set in the ring packet header. For Host -> Guest (`H2G`) replies, the host **MUST** compare `payload_len` against `comp_tx.max_inline_packet_bytes - 32` (derived from `comp_ring_capacity`, **NEVER** `cmd_rx.max_inline_packet_bytes`) before deciding whether to inline or spill into the H2G `BulkArena`.

#### BulkArenaHeader (`20 KiB = 0x5000` Bytes at `bulk_arena_offset`)

```text
Offset      Size     Field
+0x0000     4 B      magic = "HLBA" (0x41424C48)
+0x0004     4 B      version = 0x00010000
+0x0008     4 B      queue_count (u32)
+0x000C     4 B      max_slice_divisor (u32, MUST be 2)
+0x010      8 B      total_arena_size (u64)
+0x018      8 B      data_offset_rel (u64, MUST be 0x5000)
+0x020     32 B      reserved_cl0
+0x040  16384 B      queues[64] (stride 256 B per queue: G2H at +0x00, H2G at +0x80)
+0x4040  4032 B      reserved_header_tail (padded to 0x5000)
```

Each `BulkSubArenaControl` (`128 B` = 2 cache lines):
- **CL0 (`+0x00`) — Producer**: `+0x00 offset(u64, relative to BAR2 base)`, `+0x08 capacity(u64, multiple of 4096 in [8192, 4 GiB])`, `+0x10 head(atomic u64)`, `+0x18..+0x3F reserved`.
- **CL1 (`+0x40`) — Consumer**: `+0x40 tail(atomic u64)`, `+0x48..+0x7F reserved`.

#### `BulkArenaRef` (16 Bytes, Little-Endian)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      offset (u64 low)                         | +0x00
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      offset (u64 high)                        | +0x04
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                          len (u32)                            | +0x08
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|       arena_epoch (u16)       |          flags (u16=0)        | +0x0C
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

#### Allocation, Wrap-Linearization, and FIFO Consumption Rules

1. **Maximum Single Slice**: `max_slice_len = capacity / max_slice_divisor` (`capacity / 2`). A slice MUST satisfy `1 <= len <= max_slice_len`.
2. **64-Byte Granularity**: `alloc_len = align_up(len, 64)`.
3. **Wrap-Linearization**: Let `off = head % capacity`. If `off + alloc_len > capacity`, the producer MUST NOT split the payload; instead it skips the tail gap `skip = capacity - off`, writes the payload contiguously at offset `0`, sets `ref.offset = 0`, and advances `head` by `skip + alloc_len`. Otherwise `ref.offset = off` and `head` advances by `alloc_len`.
4. **Epoch Tagging**: `ref.arena_epoch = ((new_head / capacity) & 0xFFFF)` (u16). `ref.flags` MUST be `0`.
5. **Consumer Validation & Strict FIFO Advance**:
   - Validate `ref.flags == 0`, `ref.len > 0`, `ref.offset % 64 == 0`, `ref.offset <= capacity`, `align_up(ref.len, 64) <= capacity - ref.offset`.
   - Validate `used = head - tail <= capacity`.
   - Compute FIFO advancement `advance_bytes` from `tail_off = tail % capacity` to `ref.offset + alloc_len` (including wrap skip `capacity - tail_off` if and only if `ref.offset == 0` and `tail_off + alloc_len > capacity`).
   - Validate `advance_bytes <= used` (prevents underflow/spoofed tail rewind) and verify `(tail + advance_bytes) / capacity` matches `ref.arena_epoch` modulo `65536`.
   - Copy or consume slice bytes, then publish `tail = tail + advance_bytes` with Release ordering.

### 1.7 `COHERENT_SHM` Super-Slab Geometry & Security Invariant

The `COHERENT_SHM` heap begins at `coherent_heap_offset` with size `coherent_heap_size` and is partitioned into uniform power-of-two **super-slabs**:

- `adaptive_max_super_slab_size`: `128 MiB` if `coherent_heap_size >= 512 MiB`, otherwise `32 MiB`.
- `slab_size`: clamped to `[16 MiB, adaptive_max_super_slab_size]` and guaranteed `>= max(2 MiB, next_pow2(minImportedHostPointerAlignment))`.
- `slab_count = coherent_heap_size / slab_size`.
- Absolute BAR2 byte offset of a sub-slab allocation `(slab_id, base_offset)`:
  ```text
  bar2_offset = coherent_heap_offset + (slab_id * slab_size) + base_offset
  ```

> **MANDATORY SECURITY INVARIANT (`OP_VK_REGISTER_SHM_MEMORY` Lower-Bound Check):**
> When a guest submits `OP_VK_REGISTER_SHM_MEMORY (0x0121)` with `(offset, size)`, the host **MUST** reject the request with `FLAG_ERROR` — returning `MalformedPayload (2)` (or `InvalidArenaRef (8)`) with `vk_result = VK_ERROR_UNKNOWN (-13)` for bounds/alignment violations, and `InternalError (12)` with `vk_result = VK_ERROR_INVALID_EXTERNAL_HANDLE (-1000072003)` for incompatible `memoryTypeBits` — if **ANY** of the following hold:
> 1. `size == 0`
> 2. `offset < coherent_heap_offset`
> 3. `offset >= total_shm_size`
> 4. `size > total_shm_size - offset`
> 5. `(host_bar2_vaddr + offset) % minImportedHostPointerAlignment != 0`
>
> **Rationale / Failure Modes Prevented:**
> Without the strict lower-bound check `offset >= coherent_heap_offset`, a compromised guest could import the `ShmSuperblock`, `HostStatusBlock`, `QueueTable`, or `BulkArena` as a Vulkan `VkDeviceMemory` object and overwrite ring cursors or host status fields directly from a GPU compute shader, bypassing every CPU-side validation invariant.

### 1.8 Adaptive 3-Phase Spin / Yield / Dekker Sleep Protocol

To achieve sub-microsecond active latency while idling near 0% CPU, both host and guest waiters MUST implement the 3-phase adaptive backoff state machine:

```text
  +----------------------+   spin_budget elapsed   +----------------------+
  | Phase 1: Active Spin | ----------------------> | Phase 2: Thread Yield|
  | (PAUSE/YIELD hint,   |                         | (16 Unix / 32 Win    |
  |  clock poll / 16 it) | <------ work found ---- |  yield iterations)   |
  +----------------------+                         +----------+-----------+
             ^                                                | yields exhausted
             |                                                v
             |          work found                 +----------------------+
             +------------------------------------ | Phase 3: Dekker Sleep|
                                                   | 1. state = SLEEPING  |
                                                   |    (SeqCst)          |
                                                   | 2. re-check ring     |
                                                   |    (Acquire/SeqCst)  |
                                                   | 3. futex / doorbell  |
                                                   |    or exp. sleep     |
                                                   +----------------------+
```

- **Phase 1 Spin Budgets**:
  - Guest Linux default: `50 us` (ICD RPC waiter MAY spin up to `150 us`).
  - Guest Windows SpinPoll floor: `2000 us` (`2 ms`, mitigating Windows timer-tick granularity when `host_doorbell_mode == SPIN_POLL`).
  - Host poller active budget: expands to `>= 200 us` while packets are flowing, decaying back to idle after `50 ms` of inactivity.
  - Monotonic clock is polled once every 16 spin iterations to avoid syscall/vDSO overhead.
- **Phase 2 Yield**: `16` thread yields on Unix; `32` yields on Windows.
- **Phase 3 Dekker Sleep**:
  - Store `CONS_STATE_SLEEPING (1)` (or `PROD_STATE_WAITING_FOR_SPACE (1)`) with **SeqCst** ordering.
  - Re-check `head != local_tail` (or available ring space) with **Acquire/SeqCst** ordering; if work appeared, immediately clear state back to `POLLING/ACTIVE (0)` and resume Phase 1 (eliminates lost wakeups).
  - Sleep using `FUTEX_WAIT` (shared, non-private futex when host and guest share host-local SHM), external eventfd/MSI-X doorbell wait, or exponential backoff starting at `50 us` (Unix) / `250 us` (Windows) doubling up to `max_poll_sleep_us` (`100 us` active host cap, `1000 us` idle cap).

---

## 2. Guest Broker Protocol (Linux & Windows)

Multiple guest processes (e.g., desktop compositor, multiple games, CUDA inference workers) share a single PCIe IVSHMEM BAR2 device. A privileged **Guest Broker** owns the BAR2 device, completes the Superblock handshake (Section 1.2), and multiplexes queue pairs and `COHERENT_SHM` sub-slabs to unprivileged guest ICDs.

### 2.1 Linux Broker Transport & BAR2 Discovery

- **Socket Path**: `/run/helios/guest-broker.sock` (AF_UNIX, `SOCK_STREAM`, filesystem mode `0666`). Single-owner exclusion is enforced via advisory file lock `helios-shm-owner.lock` in the socket's parent directory.
- **BAR2 Discovery Order**:
  1. Explicit configured path (if provided).
  2. `HELIOS_SHM_PATH` environment variable.
  3. `/dev/helios-shm0` (custom Write-Back kernel driver, preferred; ensures OVMF 64-bit UC MTRRs—including `KB`, `MB`, and `GB` size entries in `/proc/mtrr`—do not degrade BAR2 to uncacheable speeds).
  4. PCI sysfs device matching vendor `0x1af4`, device `0x1110` (IVSHMEM): `resource2_wc` (Write-Combining) preferred over `resource2`.
- **Handshake Delivery**: Immediately upon `accept()`, the broker assigns a queue lease and sends the 32-byte `BrokerLeaseReply` via `sendmsg()` accompanied by **1 ancillary file descriptor** (`SOL_SOCKET = 1`, `SCM_RIGHTS = 1`) for the BAR2 device (when `status == GRANTED`). Clients MUST keep the broker socket connection open for the entire lifetime of their lease; closing the socket releases the lease. Clients MUST close any extra or unused ancillary FDs received in `SCM_RIGHTS` control messages on all code paths.

### 2.2 Windows Broker Transport & Kernel Driver IOCTLs

- **Named Pipe**: `\\.\pipe\helios-shm-broker` with security descriptor `D:(A;;GRGW;;;AU)(A;;GA;;;SY)(A;;GA;;;BA)` (Authenticated Users Read/Write; System & Administrators Full Control).
- **Single-Instance Mutex**: `Global\HeliosShmOwner`.
- **Kernel Driver Interface (`\\.\HeliosShm`)**:
  - Replaces suboptimal uncacheable third-party IVSHMEM drivers with multi-process Write-Back (`MmCached = 1`) or Write-Combined (`MmWriteCombined = 2`) mapping. Minimum BAR2 size: `64 MiB`.
  - **`IOCTL_HELIOS_SHM_GET_INFO` (`0x80002000`)** -> Returns 24-byte `HeliosShmInfo`:
    - `+0x00 magic(u32 = 0x53484C48 "HLHS")`, `+0x04 version(u32 = 1)`, `+0x08 cache_mode(u32: 1=WB, 2=WC)`, `+0x0C reserved(u32)`, `+0x10 bar2_size(u64)`.
  - **`IOCTL_HELIOS_SHM_MAP` (`0x80002004`)** -> Maps BAR2 into the calling process and returns 24-byte `HeliosShmMapResp`:
    - `+0x00 ptr(u64)`, `+0x08 size(u64)`, `+0x10 cache_mode(u32)`, `+0x14 reserved(u32)`.
  - **`IOCTL_HELIOS_SHM_UNMAP` (`0x80002008`)** -> Unmaps BAR2 from the calling process.
- On Windows, the broker delivers the 32-byte `BrokerLeaseReply` over the Named Pipe; upon receiving `GRANTED`, the guest ICD maps BAR2 directly via `\\.\HeliosShm` (`IOCTL_HELIOS_SHM_MAP`).
- **Process Overflow Policy**: The Windows broker SHOULD load process overflow rules (`HELIOS_BROKER_OVERFLOW_PROCS` environment variable and/or `shm-broker-overflow.txt`) and reply `status = OVERFLOW_VSOCK (1)` to configured low-priority desktop UI/shell executables so high-throughput 3D/compute apps retain SHM queues.

### 2.3 Initial Lease Reply (`BrokerLeaseReply`, 32 Bytes)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    magic = "HLBR" (0x52424C48)                | +0x00 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|         status (0=GRANTED, 1=OVERFLOW_VSOCK)                    | +0x04 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        queue_start (u32)                      | +0x08 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        queue_count (u32)                      | +0x0C (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|          slab_start (u32; 0xFFFFFFFF = on-demand mode)        | +0x10 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        slab_count (u32)                       | +0x14 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                         shm_len (u64)                         | +0x18 (u64)
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- When `status == OVERFLOW_VSOCK (1)`, all SHM queues are currently occupied; the guest ICD MUST NOT attempt SHM mapping and SHOULD fall back to stream transport (VSOCK/TCP, Section 3).
- When `slab_start == 0xFFFFFFFF`, the broker is operating in **on-demand 8 MiB sub-slab leasing mode** (Section 2.4) rather than static whole-slab assignment.

### 2.4 Persistent Sub-Slab Chunk RPC (`BrokerChunkReq` / `BrokerChunkResp`, 16 Bytes)

After the initial `BrokerLeaseReply`, the persistent broker connection accepts synchronous 16-byte chunk lease RPCs in units of `SUB_SLAB_CHUNK_SIZE = 8 MiB` (`8,388,608` bytes):

#### `BrokerChunkReq` (16 Bytes, Client -> Broker)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    magic = "HLBC" (0x43424C48)                | +0x00 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|   opcode (u8) |   pad (u8=0)  |          req_id (u16)         | +0x04 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                             arg0                              | +0x08 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                             arg1                              | +0x0C (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- **`opcode = 1` (`ACQUIRE`)**: `arg0 = min_bytes` (clamped to `0xFFFFFFFF`), `arg1 = 0`. Requests contiguous 8 MiB chunks covering at least `min_bytes`.
- **`opcode = 2` (`RELEASE`)**: `arg0 = (chunk_count << 16) | slab_id`, `arg1 = base_offset` (offset within `slab_id`).

#### `BrokerChunkResp` (16 Bytes, Broker -> Client)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    magic = "HLBC" (0x43424C48)                | +0x00 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|   status (u8) | echo_op (u8)  |          req_id (u16)         | +0x04 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|         slab_id (u16)         |       chunk_count (u16)       | +0x08 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        base_offset (u32)                      | +0x0C (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- **`status`**: `0 = GRANTED`, `1 = EXHAUSTED` (also returned for unrecognized `opcode` values).
- **Buddy Alignment & Rounding**: `ACQUIRE` rounds requested chunk counts up to power-of-two buddy orders `{1, 2, 4, 8, 16, 32}` (8 MiB..256 MiB) and allocates at naturally aligned chunk indices within a single super-slab.
- Granted byte length is `chunk_count * 8 MiB`; absolute BAR2 offset is `coherent_heap_offset + slab_id * slab_size + base_offset`.

### 2.5 Disconnect Reclamation & Host-Restart State Machine

1. **Client Disconnect (Same Host Epoch)**: When a client's broker socket/pipe closes (gracefully or via crash), the broker MUST:
   - Reclaim all leased 8 MiB sub-slab chunks owned by that client.
   - Send a synchronous `OP_CTRL_DESTROY_CONTEXT (0x0005)` packet directly on each leased queue (required because the host scopes `owner_group_id = queue_id + 1` per queue) with sentinel `context_id = 0xFFFFFFFFFFFFFFFF` instructing the host to destroy all GPU objects belonging to that orphaned queue and drain in-flight work.
   - Only return the queue pair to the free lease pool after host confirmation. If reclamation fails or times out, the broker MUST **quarantine** that queue pair until the next host epoch reset so a subsequent client cannot observe half-consumed ring packets.
2. **Host Restart Detection**: The broker periodically monitors `Superblock.host_state` and `Superblock.session_epoch`. If `host_state == HOST_STATE_READY` or `session_epoch != active_epoch`, the broker increments its internal generation counter, forcefully closes all active client broker connections, resets all queue and sub-slab lease tables, and executes a fresh Superblock handshake (Section 1.2).

---

## 3. Wire Packet Framing, Authentication & Multiplexing

### 3.1 `HeliosPacketHeader` (32 Bytes, Little-Endian)

Every packet transmitted over SHM rings, TCP, or VSOCK begins with an identical 32-byte header:

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        total_len (u32)                        | +0x00
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|          opcode (u16)         |          flags (u16)          | +0x04
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                         seq_id (u64)                          | +0x08
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       context_id (u64)                        | +0x10
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       payload_len (u32)                       | +0x18
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                         crc32c (u32)                          | +0x1C
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- **`total_len`**:
  - On **SHM rings**: `align_up(32 + payload_len, 8)` (0–7 trailing zero pad bytes).
  - On **Stream transports (TCP/VSOCK)**: `32 + payload_len` (no trailing alignment padding).
- **`opcode`**: Canonical operation code (Section 3.7 and Sections 4–6).
- **`flags`**: 16-bit flag mask:
  - `0x0001` `FLAG_SYNC_REPLY`: Sender requires a matching response packet bearing the same `seq_id` (and `opcode`, except `OP_CTRL_AUTH_HELLO` which MAY receive `OP_CTRL_AUTH_ACK` or `OP_CTRL_AUTH_HELLO`).
  - `0x0002` `FLAG_BULK_REF`: SHM-only. Inline payload MUST be an exact 16-byte `BulkArenaRef` (Section 1.6); the actual RPC payload resides in the corresponding G2H or H2G `BulkArena`.
  - `0x0004` `FLAG_INLINE_CMD_BATCH`: Payload contains batched command records.
  - `0x0008` `FLAG_ERROR`: Reply payload is an `ErrorReplyPayload` (Section 3.8).
  - `0x0010` `FLAG_ASYNC_EVENT`: Unsolicited Host -> Guest asynchronous notification (`seq_id` independent of guest RPCs).
  - `0x0020` `FLAG_COMPRESSED`: Stream-only (MUST NOT be set on SHM). Payload is compressed as `u32 uncompressed_len` followed by a raw **LZ4 block** (standard token/literal/match-offset format). Stream receivers supporting compression MUST reject any frame whose `uncompressed_len` exceeds the active post-auth stream limit (`64 MiB`). Guest stream clients decode `FLAG_COMPRESSED` host replies; hosts are not required to decode incoming guest `FLAG_COMPRESSED` requests unless explicitly negotiated.
  - `0x0040` `FLAG_END_OF_FRAME`: Frame-boundary hint for host pacing and telemetry.
  - `0x0080` `FLAG_MORE_FRAGMENTS`: Multi-fragment transfer continuation hint.
- **`seq_id`**: Monotonic per-queue sequence identifier assigned by the sender.
- **`context_id`**: Logical Vulkan/CUDA session context handle (`0` for transport/auth/CUDA device-level operations; `0xFFFFFFFFFFFFFFFF` for queue-wide reclaim on `OP_CTRL_DESTROY_CONTEXT`).
- **`crc32c`**: Castagnoli CRC-32C (`0x1EDC6F41`, reflected `0x82F63B78`) computed strictly over the payload bytes `[32..32+payload_len]` (`0` when `payload_len == 0` or when CRC verification is disabled).

### 3.2 Inline vs. `BulkArena` Spill & Bidirectional Chunking Limit

- **G2H (Guest -> Host) Spill Rule**: On SHM, if `payload_len <= cmd_max_inline - 32`, the guest pushes inline into `CmdRing`. Otherwise, the guest writes the payload into its queue's G2H `BulkArena` and pushes a 16-byte `BulkArenaRef` with `FLAG_BULK_REF`.
- **H2G (Host -> Guest) Spill Rule (CRITICAL)**:
  > **MUST**: When deciding whether a reply fits inline in `CompRing`, the host **MUST** check `payload_len <= comp_tx.max_inline_packet_bytes - 32` (computed from `comp_ring_capacity`), **NEVER** `cmd_rx.max_inline_packet_bytes`. If `payload_len > comp_tx.max_inline_packet_bytes - 32`, the host MUST spill the reply into the queue's H2G `BulkArena` (with a bounded 2-second space wait) and transmit a 16-byte `BulkArenaRef` with `FLAG_BULK_REF`.
  >
  > **Rationale / Failure Modes Prevented:** Default queue geometry allocates `CmdRing = 2 MiB` (`max_inline = 256 KiB`) and `CompRing = 256 KiB` (`max_inline = 64 KiB`). Checking `cmd_rx.max_inline` for H2G replies causes every 65–256 KiB readback or `PhysicalDeviceSnapshot` reply to fail with `PacketTooLarge` and hang the guest.
- **Bidirectional Transfer Chunking Limit**:
  Guest Vulkan (`HostShadow` flush/readback) and CUDA (`HtoD`/`DtoH`) clients splitting large transfers MUST bound each single chunk to:
  ```text
  max_chunk = clamp((min(g2h_cap, h2g_cap) / 2) - 256, 4096, 4_194_304)
  ```
  (On SHM without `BulkArena`, fallback to `max(cmd_max_inline - 128, 4096)` for Vulkan or `240 KiB` for CUDA; on TCP/VSOCK stream transport, default chunk cap is `1 MiB` [`1,048,576` bytes] for Vulkan and `4 MiB` [`4,194,304` bytes] for CUDA.)
  > **Rationale / Failure Modes Prevented:** Because `BulkArena` enforces `max_slice_len = capacity / 2` and every RPC prepends a 16–32 byte transfer header, capping chunks at `min(g2h_cap, h2g_cap) / 2 - 256` guarantees that every single transfer chunk and its corresponding reply fit in both G2H and H2G arenas without ever triggering `PacketTooLarge`.

### 3.3 Stream Transport (TCP / VSOCK) Framing & Limits

On byte-stream transports (TCP default port `9456`, or AF_VSOCK):
- `OP_NOP_PAD (0x0000)` and `FLAG_BULK_REF (0x0002)` are **FORBIDDEN**; receiving either MUST immediately terminate the connection.
- `total_len` MUST equal `32 + payload_len` exactly.
- **Pre-Authentication Packet Cap**: `16 KiB` (`16,384` bytes). Any frame exceeding `16 KiB` before `OP_CTRL_AUTH_ACK` succeeds MUST be rejected and the connection closed.
- **Post-Authentication Packet Cap**: Default and hard upper cap `64 MiB` (`67,108,864` bytes). Individual SPIR-V shader uploads are further bounded to `16 MiB` (`16,777,216` bytes).
- **Concurrent Connection Cap**: Hosts SHOULD enforce a maximum of `64` concurrent stream connections.

### 3.4 Stream Authentication Handshake (`0x0001` / `0x0002`)

Before issuing any non-auth opcode on a stream transport, the client MUST send `OP_CTRL_AUTH_HELLO (0x0001)` with `FLAG_SYNC_REPLY`:

#### `AuthHelloReq` Payload

| Field | Type | Description |
| :--- | :--- | :--- |
| `client_kind` | `u8` | `1 = GpuGuest`, `2 = Viewer` (Host MUST reject `Viewer` with `ViewerClientRejected = 7`) |
| `protocol_version` | `u32` | MUST equal `0x00010000` (exact v1.0 wire version match) |
| `vm_id` | `str` | Registered VM identifier |
| `jti` | `str` | Unique single-use token nonce for replay prevention |
| `expires_unix_s` | `u64` | Token expiry timestamp (Unix epoch seconds) |
| `ticket_hmac_hex` | `str` | Lowercase 64-character hex HMAC-SHA256 digest |
| `requested_features` | `u64` | Requested `FEAT_*` bitmask |

#### HMAC-SHA256 Transcript & Replay Defense

The shared secret signs the exact byte transcript:
```text
transcript = utf8(vm_id) || 0x7C ("|") || utf8(jti) || 0x7C ("|") || le_u64(expires_unix_s)
ticket_hmac_hex = lowercase_hex(HMAC-SHA256(key = auth_secret, msg = transcript))
```
The host MUST:
1. Verify `client_kind == GpuGuest (1)` (rejecting `Viewer (2)` with `ViewerClientRejected (7)`).
2. Verify `expires_unix_s > now_unix_s` (strictly greater, rejecting `now_unix_s >= expires_unix_s`).
3. Verify `jti` has not been previously redeemed within its expiry window (replay rejection).
4. Compare `ticket_hmac_hex` in **constant time** against the computed digest.

#### `AuthAckResp` Payload (`0x0002` or echoed `0x0001`)

| Field | Type | Description |
| :--- | :--- | :--- |
| `accepted` | `u8` | `1 = accepted`, `0 = rejected` |
| `active_features` | `u64` | Negotiated `host_features & requested_features` |
| `error_code` | `u32` | `HeliosErrorCode` (`0 = Ok` when accepted) |
| `message` | `str` | Human-readable status or rejection reason (max `1024` bytes) |

String field caps on `AuthHelloReq`: `vm_id <= 256` bytes, `jti <= 128` bytes, `ticket_hmac_hex == 64` ASCII hex bytes. Clients MUST accept both `OP_CTRL_AUTH_ACK (0x0002)` and echoed `OP_CTRL_AUTH_HELLO (0x0001)` as the reply opcode for interoperability.

#### Control Operations (`0x0003..0x0007`)

- `OP_CTRL_PING (0x0003)`: Echoes request payload (`u64 client_timestamp_ns` or empty) to verify liveness and measure RTT.
- `OP_CTRL_CREATE_CONTEXT (0x0004)`: Allocates a new logical session context using the same `CreateContextReq` request (`app_name(str)`, `api_version(u32)`) and `context_id(u64) | PhysicalDeviceSnapshot` reply as `OP_VK_CREATE_INSTANCE (0x0100)`. Contexts created via `OP_CTRL_CREATE_CONTEXT` set `created_via_ctrl_context = true` (which enables `dxvk_proto_mode` on child logical devices created via `OP_VK_CREATE_DEVICE`), whereas Vulkan ICDs bootstrapping via `OP_VK_CREATE_INSTANCE (0x0100)` use canonical ICD wire mode (`icd_wire_mode = true`, `dxvk_proto_mode = false`, documented in Section 4).
- `OP_CTRL_DESTROY_CONTEXT (0x0005)`: Destroys `header.context_id` and all GPU objects owned by it (enforcing `owner_group_id` isolation so a queue cannot destroy another queue's context). When `header.context_id == 0xFFFFFFFFFFFFFFFF` (`RECLAIM_QUEUE_CONTEXT_ID`):
  - **Self-Queue Reclamation (any queue `q`, empty payload or non-Q0)**: Destroys all contexts belonging to the receiving queue's `owner_group_id = q + 1` (broker disconnect reclamation).
  - **Q0 Delegated Queue Reclamation & Boot-Session Reset (`is_shm_queue && owner_group_id == 1` [Q0 / `SHM_KMD_OWNER_GROUP_ID`] with 8-byte LE `u64 target_q` payload)**:
    - If `target_q in 1..64`: Reclaims all contexts and GPU resources belonging to `owner_group_id = target_q + 1` on behalf of the KMD / guest supervisor (allowing Q0 to reclaim a wedged or terminated UMD queue without opening that queue's ring).
    - If `target_q == 0xFFFFFFFFFFFFFFFF` (`RECLAIM_ALL_VM_QUEUES_ID`): Executes `reset_guest_boot_session!`, tearing down all contexts across all queues, clearing VM-wide shared surfaces/syncs and WDDM scanout state, and resetting `active_contexts = 0`.
    - Non-Q0 queues supplying an 8-byte `target_q` payload MUST NOT be permitted to reclaim other queues and fall back strictly to reclaiming their own `owner_group_id`.
- `OP_CTRL_WAIT_QUEUE_SEQ (0x0006)`: Cross-queue barrier. Payload is 16-byte `WaitQueueSeqPayload`:
  - `+0x00 target_queue(u16)`, `+0x02 pad(bytes[6])`, `+0x08 target_seq(u64)`.
  - Host MUST ignore (no-op without waiting, advancing `consumed_cmd_seq`) if `target_queue == self_queue` or `target_queue >= queue_count` (prevents self-deadlock), and MUST bound valid waits to at most `500 ms` (`500,000,000 ns`).
- `OP_CTRL_SHUTDOWN (0x0007)`: **FORBIDDEN on shared SHM queues** (host MUST reject with `AuthRejected` / `UnsupportedFeature` so an unprivileged guest process cannot terminate the host daemon for other VMs or processes).

### 3.5 Async Fire-and-Forget vs. Synchronous Barrier Semantics

- Packets sent **without** `FLAG_SYNC_REPLY` execute asynchronously in strict FIFO order on their queue without generating a `CompRing` reply. Examples: resource binds, descriptor updates, `vkQueueSubmit2`, `OP_VK_WRITE_MEMORY_RANGE`, CUDA `cuLaunchKernel`, `cuMemcpyHtoDAsync`, `cuMemcpyDtoDAsync`, `cuEventRecord`, `cuStreamWaitEvent`.
- Packets sent **with** `FLAG_SYNC_REPLY` act as a **queue-ordered synchronization barrier**: all prior asynchronous commands on that queue have been dispatched before the reply is published.
- Asynchronous execution failures are recorded in `HostStatusBlock` (`first_async_error_*`, `async_error_count`) and reported via `OP_EVT_ASYNC_ERROR (0x0904)` or `OP_EVT_DEVICE_LOST (0x0905)`.

### 3.6 Generational 64-Bit `HeliosHandle` & Per-VM Object Caps

All remoted Vulkan object handles use a uniform 64-bit generational encoding (`0` is reserved for `VK_NULL_HANDLE`):

```text
 63          56 55          48 47                      32 31                            0
+--------------+--------------+--------------------------+-------------------------------+
| type_tag (8) | dev_slot (8) | generation (16, 1..65535)|        slot_index (32)        |
+--------------+--------------+--------------------------+-------------------------------+
```

- `generation` starts at `1` and wraps `65535 -> 1` (**NEVER `0`**), ensuring no valid handle ever equals `0` and preventing use-after-free aliasing across handle reuse.
- **Canonical Type Tags (`0x00..0x20`)**:
  `0x00 Null`, `0x01 Instance`, `0x02 PhysicalDevice`, `0x03 Device`, `0x04 Queue`, `0x05 CommandBuffer`, `0x06 DeviceMemory`, `0x07 Buffer`, `0x08 BufferView`, `0x09 Image`, `0x0A ImageView`, `0x0B Sampler`, `0x0C SamplerYcbcrConversion`, `0x0D ShaderModule`, `0x0E DescriptorSetLayout`, `0x0F DescriptorPool`, `0x10 DescriptorSet`, `0x11 PipelineLayout`, `0x12 Pipeline`, `0x13 PipelineCache`, `0x14 RenderPass`, `0x15 Framebuffer`, `0x16 Fence`, `0x17 Semaphore`, `0x18 Event`, `0x19 QueryPool`, `0x1A Swapchain`, `0x1B Surface`, `0x1C CommandPool`, `0x1D DescriptorUpdateTemplate`, `0x1E PrivateDataSlot`, `0x1F AccelerationStructure`, `0x20 DeferredOperation`. (CUDA handles in Section 5 use opaque host-assigned 64-bit IDs independent of Vulkan `HeliosHandle` tags.)
- **Per-VM Active Context Cap (`MAX_VM_CONTEXTS = 512`)**: Each VM session MUST enforce a hard cap of `512` concurrently live contexts (`OP_CTRL_CREATE_CONTEXT`, `OP_VK_CREATE_INSTANCE`, and `OP_VK_CREATE_DEVICE` child contexts combined). Exceeding `512` MUST increment `context_cap_rejections` and fail with `FLAG_ERROR` (`vk_result = VK_ERROR_OUT_OF_HOST_MEMORY`, `helios_err = HandleCapExceeded (4)`). Each context is tagged with `owner_group_id = queue_id + 1` (`1..=64`, with `owner_group_id = 1` reserved for Q0 / KMD).
- **Mandatory Per-VM Hard Handle Caps** (host returns `HandleCapExceeded (4)` if exceeded):
  `MAX_DEVICE_MEMORY = 16,384` (`MAX_HOST_DEVICE_MEMORY = 4,096`, `MAX_SHM_SUBALLOC_HANDLES = 16,384`), `MAX_BUFFERS = 131,072`, `MAX_BUFFER_VIEWS = 65,536`, `MAX_IMAGES = 65,536`, `MAX_IMAGE_VIEWS = 131,072`, `MAX_DESCRIPTOR_SETS = 131,072`, `MAX_DESCRIPTOR_SET_LAYOUTS = 16,384`, `MAX_DESCRIPTOR_POOLS = 4,096`, `MAX_PIPELINES = 65,536`, `MAX_PIPELINE_LAYOUTS = 16,384`, `MAX_PIPELINE_CACHES = 256`, `MAX_SHADER_MODULES = 65,536`, `MAX_SAMPLERS = 4,096`, `MAX_RENDER_PASSES = 16,384`, `MAX_FRAMEBUFFERS = 32,768`, `MAX_FENCES = 16,384`, `MAX_SEMAPHORES = 32,768`, `MAX_EVENTS = 4,096`, `MAX_QUERY_POOLS = 4,096`, `MAX_SWAPCHAINS = 64`, `MAX_COMMAND_POOLS = 512`, `MAX_COMMAND_BUFFERS = 8,192`, `MAX_ACCELERATION_STRUCTURES = 65,536`, `MAX_DEFERRED_OPERATIONS = 4,096`.

### 3.7 Opcode Domain Partitioning

| Opcode Range | Domain | Description |
| :--- | :--- | :--- |
| `0x0000` | `NOP_PAD` | SHM ring wrap-around sentinel (forbidden on streams) |
| `0x0001..0x0007` | `CTRL` | Auth, ping, context lifecycle, cross-queue sync |
| `0x0100..0x021F` | `VULKAN` | Vulkan 1.3 Core & Extension remoting, incl. cross-process shared resources `0x0160..0x0164` (Section 4) |
| `0x0220..0x023F` | `VULKAN_RT` | Vulkan Ray Tracing extensions (Section 4) |
| `0x0801..0x0806` | `WSI` | Swapchain lifecycle, present, cursor (Section 6.1) |
| `0x0901..0x0905` | `EVENT` | Host -> Guest async notifications (Section 3.9) |
| `0x0A01..0x0A28` | `CUDA` | Unified CUDA Driver API remoting (Section 5) |
| `0x0B00..0x0B08` | `WDDM` | WDDM 2.x KMD scanout, shared surfaces & DMA engine control (Section 6.3, RFC-0003) |

### 3.8 Error Reporting (`FLAG_ERROR` & `HeliosErrorCode`)

When a synchronous RPC fails at the protocol or host-validation layer, the host sets `FLAG_ERROR (0x0008)` and sends `ErrorReplyPayload`:
- `vk_result (i32)` | `helios_err (u32)` | `message (str, max 4096 bytes)`.

| Code | Name | Meaning |
| :--- | :--- | :--- |
| `0` | `Ok` | No error |
| `1` | `UnknownOpcode` | Unrecognized or unsupported opcode |
| `2` | `MalformedPayload` | Truncated, misaligned, or structurally invalid payload |
| `3` | `InvalidHandle` | Null, expired-generation, or wrong-type `HeliosHandle` |
| `4` | `HandleCapExceeded` | Per-VM object limit reached |
| `5` | `VramQuotaExceeded` | VM hard VRAM limit exceeded (`VK_ERROR_OUT_OF_DEVICE_MEMORY`) |
| `6` | `AuthRejected` | Bad HMAC, expired ticket, replayed JTI, or forbidden op |
| `7` | `ViewerClientRejected` | Client kind `Viewer (2)` attempted connection to GPU host |
| `8` | `InvalidArenaRef` | Invalid `BulkArenaRef` or out-of-bounds `COHERENT_SHM` offset |
| `9` | `DeviceLost` | Host physical `VkDevice` entered sticky `VK_ERROR_DEVICE_LOST` |
| `10` | `SpirvValidationFailed` | Shader SPIR-V failed structural/security validation |
| `11` | `UnsupportedFeature` | Feature disabled on host GPU or prohibited by policy |
| `12` | `InternalError` | Unexpected host execution error |

### 3.9 Host -> Guest Async Events (`0x0901..0x0905`) & Cache Blob Header (`"HLPC"`)

All async events carry `FLAG_ASYNC_EVENT (0x0010)`:

- **`OP_EVT_VRAM_PRESSURE (0x0901)` — `VramPressureEvent` (48 Bytes)**:
  `+0x00 pressure_seq(u64)`, `+0x08 vram_used_bytes(u64)`, `+0x10 vram_soft_limit_bytes(u64)`, `+0x18 vram_hard_limit_bytes(u64)`, `+0x20 target_reclaim_bytes(u64)`, `+0x28 level(u32: 0=NORMAL, 1=ELEVATED, 2=CRITICAL)`, `+0x2C deadline_ms(u32)`.
- **`OP_EVT_VRAM_PRESSURE_ACK (0x0902)` — `VramPressureAck` (16 Bytes, Guest -> Host)**:
  `+0x00 pressure_seq(u64)`, `+0x08 reclaimed_bytes(u64)`.
- **`OP_EVT_PRESENT_COMPLETE (0x0903)` — `PresentCompleteEvent` (56 Bytes)**:
  `+0x00 surface_id(u64)`, `+0x08 present_id(u64)`, `+0x10 encode_complete_ns(u64)`, `+0x18 pacing_phase_offset_ns(i64)`, `+0x20 image_index(u32)`, `+0x24 encoder_queue_depth(u32)`, `+0x28 target_refresh_mhz(u32)`, `+0x2C last_encode_us(u32)`, `+0x30 pacing_flags(u32)`, `+0x34 _pad(u32)`.
- **`OP_EVT_ASYNC_ERROR (0x0904)` / `OP_EVT_DEVICE_LOST (0x0905)` — `AsyncErrorEventPayload` (32 Bytes)**:
  `+0x00 cmd_seq(u64)`, `+0x08 failed_handle(u64)`, `+0x10 vk_result(i32)`, `+0x14 queue_id(u16)`, `+0x16 opcode(u16)`, `+0x18 severity(u8: 1=HANDLE_POISONED, 2=DEVICE_LOST)`, `+0x19 _pad(bytes[7])`.
- **`HeliosCacheBlobHeader` (`80 Bytes`, returned by `OP_VK_GET_PIPELINE_CACHE_DATA`)**:
  `+0x00 magic("HLPC", 4B)`, `+0x04 abi_version(u32=1)`, `+0x08 gpu_fingerprint_blake3(bytes[32])`, `+0x28 blob_digest_blake3(bytes[32])`, `+0x48 payload_len(u64)`.

---
## 4. Vulkan Remoting Protocol (`OP_VK_*` & `HCMD`)

### 4.1 Instance, Physical Device Snapshot & Logical Device (`0x0100..0x0106`)

All wire layouts in Section 4 specify canonical **ICD wire mode** (`icd_wire_mode = true`), activated when a guest bootstraps via `OP_VK_CREATE_INSTANCE (0x0100)` or `OP_VK_CREATE_DEVICE (0x0105)`. (Contexts bootstrapped via `OP_CTRL_CREATE_CONTEXT (0x0004)` and their child `OP_VK_CREATE_DEVICE` contexts operate in `dxvk_proto_mode`, a compatibility framing profile used by DXVK/WDDM UMD clients that carries guest-assigned handles on create opcodes and uses legacy DXVK `HCMD` layouts such as `(face, val, kind)` for `CMD_OP_STENCIL_MASK_REF`.)

| Opcode | Name | Sync | Request Payload | Reply Payload |
| :--- | :--- | :--- | :--- | :--- |
| `0x0100` | `OP_VK_CREATE_INSTANCE` | Sync | `app_name(str, max 256 B)` \| `api_version(u32)` *(identical to `OP_CTRL_CREATE_CONTEXT`)* | `context_id(u64)` \| `PhysicalDeviceSnapshot` |
| `0x0101` | `OP_VK_DESTROY_INSTANCE` | Async/Sync | `empty (0 B)` *(routed via `header.context_id`; optional `instance_handle(u64)` ignored)* | `vk_result(i32)` (if sync) |
| `0x0102` | `OP_VK_GET_FORMAT_PROPS` | Sync | `format(u32)` | `28 B`: `vk_result(i32)` \| `linear_tiling(u64)` \| `optimal_tiling(u64)` \| `buffer_features(u64)` *(`VkFormatFeatureFlags2`)* |
| `0x0103` | `OP_VK_GET_IMAGE_FORMAT_PROPS` | Sync | `format(u32)` \| `type(u32)` \| `tiling(u32)` \| `usage(u32)` \| `flags(u32)` | `vk_result(i32)` \| `max_extent(3xu32)` \| `max_mip_levels(u32)` \| `max_array_layers(u32)` \| `sample_counts(u32)` \| `max_resource_size(u64)` |
| `0x0104` | `OP_VK_GET_DESC_SET_LAYOUT_SUPPORT` | Sync | `binding_count(u32)` \| `bindings[...]` | `supported(u8)` |
| `0x0105` | `OP_VK_CREATE_DEVICE` | Sync | `device_handle(u64)` \| `phys_dev_idx(u32)` \| `ext_count(u32)` \| `exts[str]` \| `qf_count(u32)` \| `qfs[qf_idx(u32), q_cnt(u32)]` \| `request_bda(u8)` | `vk_result(i32)` \| `coherent_shm_active(u8)` \| `super_slab_size(u64)` \| `super_slab_count(u32)` \| `bda_active(u8)` \| `BufferMemoryReqTable` (`20 B+`: `max_coherent_align(u64=256)` \| `min_map_align(u64=64)` \| `entry_count(u32=0)` \| `entries[...]`) |
| `0x0106` | `OP_VK_DESTROY_DEVICE` | Sync | `empty (0 B)` *(routed via `header.context_id`; optional `device_handle(u64)` ignored)* | `vk_result(i32)` |

- **Logical Device Context Routing (MUST)**: `OP_VK_CREATE_DEVICE` MUST reject `device_slot == 0` (the `dev_slot` byte `[55:48]` of `device_handle` MUST be in `1..=255`). All subsequent device-scoped Vulkan and WSI RPCs MUST address the logical device by setting `header.context_id = (inst_ctx_id << 8) | device_slot`.

#### `PhysicalDeviceSnapshot` Wire Layout

Returned directly inside `OP_VK_CREATE_INSTANCE` / `OP_CTRL_CREATE_CONTEXT` following `context_id(u64)`, allowing guest ICDs (including DXVK 2.x and VKD3D-Proton) to answer `vkGetPhysicalDeviceProperties*`, `vkGetPhysicalDeviceFeatures*`, `vkGetPhysicalDeviceFormatProperties*`, `vkGetPhysicalDeviceMemoryProperties`, `vkGetPhysicalDeviceQueueFamilyProperties`, and `vkEnumerateDeviceExtensionProperties` locally with zero subsequent round-trips:

- **Core Identity & Limits**: `api_version(u32)` *(clamped to `<= 0x00403122` [Vulkan 1.3.290] and `conformance_version <= 1.3.x` so Vulkan 1.4-aware clients do not probe unsupported 1.4 structs on 1.3 guest ICDs)* | `driver_version(u32)` | `vendor_id(u32)` | `device_id(u32)` | `device_type(i32)` | `device_name(str)` | `pipeline_cache_uuid(bytes[16])` | `device_uuid(bytes[16])` | `driver_id(i32)` | `driver_name(str)` | `driver_info(str)` | `conformance_version(bytes[4])` | `subgroup_size(u32)` | `timestamp_period(f32)` | `max_memory_allocation_count(u32)` | `6 x u64` alignment limits (`min_memory_map`, `min_ubo`, `min_ssbo`, `min_imported_host_ptr`, `robust_ubo`, `robust_ssbo`) | `coherent_shm_enabled(u8)` | `coherent_shm_memory_type_index(u32)` | `bda_supported(u8)` | `robustness2_enabled(u8)`.
- **Queues & Memory**: `queue_families[queue_flags(u32), queue_count(u32), timestamp_valid_bits(u32), min_image_transfer_granularity(3xu32)]` | `memory_types[property_flags(u32), heap_index(u32)]` | `memory_heaps[size(u64), flags(u32)]`.
- **Formats, Extensions & Raw Limits (REQUIRED for DXVK 2.x)**:
  - `format_properties[format(i32), linear_tiling_features(u64), optimal_tiling_features(u64), buffer_features(u64)]` (probed across core Vulkan formats `1..=184` plus optional `VK_EXT_4444_formats`, skipping `(0, 0, 0)` entries).
  - `supported_extensions[name(str), spec_version(u32)]` (host physical extensions intersected with the guest allowlist; MUST include `"VK_KHR_swapchain"` for guest WSI even though the headless host device never enables it).
  - `raw_limits_bytes(blob)` (`504`-byte verbatim LP64 `VkPhysicalDeviceLimits` slice from `VkPhysicalDeviceProperties + 296..800`).
- **Optional Trailing Capability Sections** (clients with prefix decoders MAY stop after `memory_heaps`; full DXVK/VKD3D clients decode sequentially while remaining bytes exist):
  - `descriptor_indexing_limits(16 x u32 = 64 B)` | `ext_features(flags1: u64, eds3_mask: u32, flags2: u64 = 20 B)` | `driver_uuid(bytes[16])`
    - **`ext_features.flags1` (`u64`) bit assignments**: `0..2` = `VK_EXT_extended_dynamic_state2` (`extendedDynamicState2`, `LogicOp`, `PatchControlPoints`); `3` = `maintenance5`; `4` = `maintenance6`; `5..6` = `vertexAttributeInstanceRateDivisor`, `ZeroDivisor`; `7..12` = `lineRasterization` (`rectangular`, `bresenham`, `smooth`, `stippledRectangular`, `stippledBresenham`, `stippledSmooth`); `13` = `depthClipEnable`; `14` = `depthClipControl`; `15..16` = `provokingVertexLast`, `transformFeedbackPreservesProvokingVertex`; `17` = reserved (`0`); `18` = `colorWriteEnable`; `19..20` = `transformFeedback`, `geometryStreams`; `21..22` = `customBorderColors`, `customBorderColorWithoutFormat`; `23..24` = `borderColorSwizzle`, `borderColorSwizzleFromImage`; `25..26` = `image2DViewOf3D`, `sampler2DViewOf3D`; `27` = `imageViewMinLod`; `28` = `attachmentFeedbackLoopLayout`; `29` = `dynamicRenderingLocalRead`; `30` = `primitiveTopologyListRestart`; `31..32` = `formatA4R4G4B4`, `formatA4B4G4R4`; `33` = `mutableDescriptorType`; `34..38` = mirrored core Vulkan 1.1/1.3 bits (`34` = `computeFullSubgroups` from `f13` bit 8, `35` = `multiviewGeometryShader` from `f11` bit 5, `36` = `multiviewTessellationShader` from `f11` bit 6, `37` = `uniformAndStorageBuffer16BitAccess` from `f11` bit 1, `38` = `storagePushConstant16` from `f11` bit 2).
    - **`ext_features.eds3_mask` (`u32`)**: 31-bit packed `VkBool32` mask corresponding sequentially to the 31 feature fields of `VkPhysicalDeviceExtendedDynamicState3FeaturesEXT` (bits `0..30`).
    - **`ext_features.flags2` (`u64`)**: Reserved for future extension feature bits (`0` in v1.0).
  - `has_core_feature_bits(u8)` | `features10_bits(u64, 55 bits)` | `features11_bits(u32, 12 bits)` | `features12_bits(u64, 47 bits)` | `features13_bits(u32, 15 bits)`
  - `sparse_properties(u8, 5 bits)` | `subgroup_properties(29 B)` | `float_controls_properties(12 B)` | `conservative_rasterization_properties(16 B)` | `fragment_shading_rate_properties(44 B + rates_count(u32) + rates[]; 48 B when rates_count == 0)` | `mesh_shader_properties(32 x u32 + u8 = 129 B)` | `ray_tracing(84 B)` | `sparse_image_format_properties[]` | `calibrateable_time_domains[i32]` | `dynamic_primitive_topology_unrestricted(u8)`.

### 4.2 Memory Allocation, `COHERENT_SHM` & `HostShadow` (`0x0120..0x0125`)

| Opcode | Name | Sync | Request Payload | Reply Payload |
| :--- | :--- | :--- | :--- | :--- |
| `0x0120` | `OP_VK_ALLOCATE_MEMORY` | Sync | `40 B`: `mem_handle(u64)` \| `allocation_size(u64)` \| `memory_type_index(u32)` \| `alloc_flags(u32)` \| `dedicated_image(u64)` \| `dedicated_buffer(u64)` | `vk_result(i32)` |
| `0x0121` | `OP_VK_REGISTER_SHM_MEMORY` | Sync | `20 B`: `allocation_size(u64)` \| `shm_offset_or_ptr(u64)` \| `type_bits(u32)` | `9 B`: `mem_handle(u64)` \| `zero_initialized(u8)` |
| `0x0122` | `OP_VK_FREE_MEMORY` | Async/Sync | `mem_handle(u64)` | `vk_result(i32)` (if sync) |
| `0x0123` | `OP_VK_WRITE_MEMORY_RANGE` | Async/Sync | `mem_handle(u64)` \| `offset(u64)` \| `data_len(u32)` \| `data[data_len]` | `vk_result(i32)` (if sync) |
| `0x0124` | `OP_VK_READ_MEMORY_RANGE` | Sync | `mem_handle(u64)` \| `offset(u64)` \| `size(u64)` | `vk_result(i32)` \| `data_len(u32)` \| `data[data_len]` |
| `0x0125` | `OP_VK_GET_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS` | Sync | `mem_handle(u64)` | `vk_result(i32)` \| `address(u64)` |

#### Critical Memory Coherency & Security Invariants

1. **Zero-Initialization Invariant (`memory_requires_zero_init`)**:
   - The host MUST zero-initialize newly allocated `HOST_VISIBLE` device memory if and only if it is **NOT** imported from `COHERENT_SHM`:
     ```text
     memory_requires_zero_init = is_host_visible && !is_coherent_shm
     ```
   - **Rationale / Failure Modes Prevented:** Regular `HostShadow` allocations start zeroed on the guest; if the host allocation contained uninitialized VRAM garbage, sparse dirty-block flushes would leave stale non-zero bytes in untouched regions, breaking DXVK/shader zero assumptions. Conversely, zeroing a `COHERENT_SHM` import on registration would **wipe data the guest already wrote** into the shared BAR2 sub-slab before calling `OP_VK_REGISTER_SHM_MEMORY`.
2. **Mandatory `COHERENT_SHM` Bounds Check**: Every `OP_VK_REGISTER_SHM_MEMORY` MUST enforce the lower-bound and alignment invariant defined in Section 1.7 (`offset >= coherent_heap_offset`, non-zero size within `total_shm_size`, host pointer aligned to `minImportedHostPointerAlignment`).
3. **Quarantined Guest SHM Reclamation**: When a guest frees a sub-allocated `COHERENT_SHM` block that was referenced by asynchronous queue commands, the guest MUST quarantine that block tagged with `(origin_queue, origin_cmd_seq)` and MUST NOT return it to the local buddy allocator until `QueuePairControl.consumed_cmd_seq >= origin_cmd_seq`. Guests SHOULD retain up to `2` empty 8 MiB chunks warm (`SHM_WARM_EMPTY_CHUNKS_MAX = 2`) before returning excess empty chunks to the broker via `RELEASE`.
4. **`HostShadow` 256-Byte Dirty-Block Coherency & GPU Hang (`Xid 109`) Prevention**:
   When a `HOST_VISIBLE` allocation falls back to `HostShadow` (local guest RAM synced via `OP_VK_WRITE_MEMORY_RANGE` / `OP_VK_READ_MEMORY_RANGE` instead of `COHERENT_SHM`), the guest ICD MUST maintain 64-bit content hashes over **256-byte blocks** (`SHADOW_PAGE_SIZE = 256`) and enforce three invariants:
   - **Preserve CPU-Dirty Blocks on GPU Readback**: When writing host GPU readback bytes into local shadow RAM during `vkInvalidateMappedMemoryRanges` or post-fence synchronization, any 256-byte block whose current shadow RAM hash differs from its last-synced hash contains **unflushed CPU writes** (e.g., Frame N+1 UBOs/descriptors written concurrently on another CPU thread) and **MUST NOT** be overwritten by Frame N readback data. Clean blocks ARE updated and their hashes refreshed.
   - **Zero Merge-Gap Under Pending Readbacks**: When coalescing dirty 256-byte blocks for flush, if the allocation has any pending GPU-written readback range, the coalescing merge gap MUST be forced to `0` so clean GPU-written gaps between dirty CPU blocks are never clobbered with stale shadow zeros.
   - **Safe OS Write-Watch Page Clearing**: When accelerating scans with 4 KiB OS write-watch dirty bits, an OS page's dirty bit MAY be cleared **only if** the flush range completely covers the entire 4 KiB OS page (`range_start <= page_start && range_end >= page_end`), preserving untouched sibling 256-byte blocks in partial boundary pages.
   > **Rationale / Failure Modes Prevented:** Overwriting Frame N+1 UBOs/descriptor buffers in a shared ring buffer during Frame N readback corrupts shader pointers and descriptor indices, causing hard GPU faults (`NVRM: Xid 109` / CTX SWITCH TIMEOUT) under DXVK/VKD3D workloads.

### 4.3 Buffers, Usage Sanitization & Real Memory Requirements (`0x0128..0x012F`)

| Opcode | Name | Sync | Request Payload | Reply Payload |
| :--- | :--- | :--- | :--- | :--- |
| `0x0128` | `OP_VK_CREATE_BUFFER` | Async/Sync | `buf_handle(u64)` \| `flags(u32)` \| `size(u64)` \| `usage(u32)` \| `sharing_mode(u32)` \| `qfi_count(u32)` \| `qfis[u32]` \| `[optional usage2(u64)]` | `vk_result(i32)` (if sync; *mem reqs queried via `0x012A`*) |
| `0x0129` | `OP_VK_DESTROY_BUFFER` | Async/Sync | `buffer_handle(u64)` | `vk_result(i32)` (if sync) |
| `0x012A` | `OP_VK_GET_BUFFER_MEM_REQS` | Sync | `buffer_handle(u64)` | `size(u64)` \| `alignment(u64)` \| `memory_type_bits(u32)` |
| `0x012B` | `OP_VK_BIND_BUFFER_MEMORY2` | Async/Sync | `bind_count(u32)` \| `binds[buffer(u64), memory(u64), offset(u64)]` | `vk_result(i32)` (if sync) |
| `0x012C` | `OP_VK_GET_BUFFER_DEVICE_ADDRESS` | Sync | `buffer_handle(u64)` | `device_address(u64)` (`8 B`; `0` if BDA disabled/unavailable) |
| `0x012D` | `OP_VK_CREATE_BUFFER_VIEW` | Sync | `buffer(u64)` \| `format(u32)` \| `offset(u64)` \| `range(u64)` | `vk_result(i32)` \| `view_handle(u64)` |
| `0x012E` | `OP_VK_DESTROY_BUFFER_VIEW` | Async/Sync | `view_handle(u64)` | `vk_result(i32)` (if sync) |
| `0x012F` | `OP_VK_GET_BUFFER_OPAQUE_CAPTURE_ADDRESS` | Sync | `buffer_handle(u64)` | `vk_result(i32)` \| `address(u64)` |

- **Real Hardware Memory Requirements (MUST)**: The host MUST query the real physical driver (`vkGetBufferMemoryRequirements` / `vkGetImageMemoryRequirements`) and return the authentic `size`, `alignment`, and `memory_type_bits`. The host **MUST NOT** synthesize or hardcode `4096`-byte alignment or `0xFFFFFFFF` type masks.
  > **Rationale / Failure Modes Prevented:** Tiled/compressed images and depth/MSAA surfaces frequently require `64 KiB` alignment and specific `DEVICE_LOCAL` memory type bits; synthetic `4 KiB` alignments trigger Vulkan validation failures and corrupted GPU page-table bindings.
- **Buffer Usage Sanitization**: Before invoking physical `vkCreateBuffer`, the host MUST strip:
  - Bit 9 (`VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT = 0x200`) unless conditional rendering is enabled on the physical device.
  - Bit 17 (`VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT = 0x20000`) when Buffer Device Address (BDA) is disallowed by host policy (`!bda_allowed`).

### 4.4 Images, Image Views & Samplers (`0x0150..0x015C`)

| Opcode | Name | Sync | Request Payload | Reply Payload |
| :--- | :--- | :--- | :--- | :--- |
| `0x0150` | `OP_VK_CREATE_IMAGE` | Sync | `16 B` compact (`width` \| `height` \| `format` \| `usage`) or `40 B` extended (`10 x u32`: `+ depth` \| `image_type` \| `mip_levels` \| `array_layers` \| `samples` \| `flags`) | `image_handle(u64)` *(mem reqs queried via `0x0152`)* |
| `0x0151` | `OP_VK_DESTROY_IMAGE` | Async/Sync | `image_handle(u64)` | `empty (0 B)` on success |
| `0x0152` | `OP_VK_GET_IMAGE_MEM_REQS` | Sync | `image_handle(u64)` | `size(u64)` \| `alignment(u64)` \| `memory_type_bits(u32)` |
| `0x0153` | `OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT` | Sync | `image_handle(u64)` \| `aspect_mask(u32)` \| `mip_level(u32)` \| `array_layer(u32)` | `offset(u64)` \| `size(u64)` \| `row_pitch(u64)` \| `array_pitch(u64)` \| `depth_pitch(u64)` |
| `0x0154` | `OP_VK_BIND_IMAGE_MEMORY2` | Async/Sync | `24 B`: `image(u64)` \| `memory(u64)` \| `offset(u64)` | `empty (0 B)` on success |
| `0x0155` | `OP_VK_CREATE_IMAGE_VIEW` | Sync | `52 B`: `image(u64)` \| `format(u32)` \| `aspect_mask(u32)` \| `view_type(u32)` \| `base_mip(u32)` \| `level_count(u32)` \| `base_layer(u32)` \| `layer_count(u32)` \| `swizzle[4 x u32]` | `view_handle(u64)` |
| `0x0156` | `OP_VK_DESTROY_IMAGE_VIEW` | Async/Sync | `view_handle(u64)` | `empty (0 B)` on success |
| `0x0157` | `OP_VK_CREATE_SAMPLER` | Sync | `12 B` compact: `mag_filter(u32)` \| `min_filter(u32)` \| `addr_u(u32)` + optional `12 B`: `mipmap_mode(u32)` \| `min_lod(f32)` \| `max_lod(f32)` | `sampler_handle(u64)` |
| `0x0158` | `OP_VK_DESTROY_SAMPLER` | Async/Sync | `sampler_handle(u64)` | `empty (0 B)` on success |
| `0x0159`–`0x015A` | `OP_VK_CREATE/DESTROY_SAMPLER_YCBCR` | Sync/Async | YCbCr conversion descriptor / handle | `vk_result(i32)` \| `handle(u64)` |
| `0x015B`–`0x015C` | `OP_VK_GET_DEVICE_IMAGE_MEM_REQS / SUBRESOURCE_LAYOUT` | Sync | Maintenance4 image create info | Memory reqs / subresource layout |
| `0x0160` | `OP_VK_EXPORT_SHARED_SURFACE` | Sync | `global_id(u64)` \| `img_handle(u64)` \| `width(u32)` \| `height(u32)` \| `vk_format(u32)` \| `usage(u32)` | `vk_result(i32)` \| `global_id(u64)` |
| `0x0161` | `OP_VK_IMPORT_SHARED_SURFACE` | Sync | `global_id(u64)` \| `guest_img_handle(u64)` | `vk_result(i32)` \| `width(u32)` \| `height(u32)` \| `vk_format(u32)` \| `usage(u32)` |
| `0x0162` | `OP_VK_SYNC_SHARED_SURFACE` | Sync | `global_id(u64)` \| `direction(u32)` | `vk_result(i32)` |
| `0x0163` | `OP_VK_EXPORT_SHARED_SYNC` | Sync | `global_id(u64)` \| `sem_handle(u64)` \| `initial_value(u64)` \| `sync_slot(u16)` | `vk_result(i32)` \| `global_id(u64)` |
| `0x0164` | `OP_VK_IMPORT_SHARED_SYNC` | Sync | `global_id(u64)` \| `guest_sem_handle(u64)` | `vk_result(i32)` \| `current_value(u64)` \| `sync_slot(u16)` |

- **Shared Surface & Shared Sync Ownership Invariant (`0x0160..0x0164`)**: Cross-process shared surfaces and timeline semaphores are owned by the VM-wide `SharedResourceTable` / `SharedSyncTable` (supporting WDDM 2.x DWM/DXGI/OpenGL/Vulkan interop, RFC-0003). Once a context exports an existing `VkSemaphore` via `OP_VK_EXPORT_SHARED_SYNC`, ownership transfers to `SharedSyncTable`; destroying the handle in either the exporter or an importer context (`OP_VK_DESTROY_SEMAPHORE`) MUST only detach the context-local alias and MUST NOT invoke `vkDestroySemaphore` until the VM-wide shared sync entry is released.

- **Sampler `maxLod` Default**: If the 12-byte compact sampler creation message omits explicit LOD bounds, the host MUST default `maxLod` to `1000.0f` (`0x447A0000`, `VK_LOD_CLAMP_NONE`-compatible) rather than `0.0f`, preventing mipmapped textures from collapsing to mip level 0.

### 4.5 Shaders & Descriptors (`0x0180..0x018B`)

| Opcode | Name | Sync | Request Payload | Reply Payload |
| :--- | :--- | :--- | :--- | :--- |
| `0x0180` | `OP_VK_CREATE_SHADER_MODULE` | Sync | `spirv(blob)` (`u32 byte_len` + SPIR-V bytes) | `16 B`: `shader_handle(u64)` \| `word_count(u64)` |
| `0x0181` | `OP_VK_CREATE_SHADER_MODULE_BY_HASH` | Sync | `blake3(bytes[32])` *(reserved CAS lookup opcode)* | `vk_result(i32)` \| `shader_handle(u64)` (`VK_ERROR_INITIALIZATION_FAILED` on CAS miss) |
| `0x0182` | `OP_VK_DESTROY_SHADER_MODULE` | Async/Sync | `shader_handle(u64)` | `empty (0 B)` on success |
| `0x0184` | `OP_VK_CREATE_DESC_SET_LAYOUT` | Sync | `binding_count(u32)` \| `bindings[binding(u32), desc_type(u32), desc_count(u32), stage_flags(u32)]` | `layout_handle(u64)` |
| `0x0185` | `OP_VK_DESTROY_DESC_SET_LAYOUT` | Async/Sync | `layout_handle(u64)` | `empty (0 B)` on success |
| `0x0186` | `OP_VK_CREATE_DESC_POOL` | Sync | `12 B`: `max_sets(u32)` \| `desc_type(u32)` \| `desc_count(u32)` | `pool_handle(u64)` |
| `0x0187` | `OP_VK_DESTROY_DESC_POOL` | Async/Sync | `pool_handle(u64)` | `empty (0 B)` on success |
| `0x0188` | `OP_VK_RESET_DESC_POOL` | Async/Sync | `pool_handle(u64)` \| `flags(u32)` | `vk_result(i32)` (if sync) |
| `0x0189` | `OP_VK_ALLOCATE_DESC_SETS` | Sync | `16 B`: `pool_handle(u64)` \| `dsl_handle(u64)` | `set_handle(u64)` |
| `0x018A` | `OP_VK_FREE_DESC_SETS` | Async/Sync | `pool_handle(u64)` \| `set_count(u32)` \| `set_handles[u64]` | `vk_result(i32)` (if sync) |
| `0x018B` | `OP_VK_UPDATE_DESC_SETS` | Async/Sync | `40 B`: `dst_set(u64)` \| `binding(u32)` \| `desc_type(u32)` \| `obj_handle(u64)` \| `offset_or_sampler(u64)` \| `range_or_layout(u64)` | `empty (0 B)` on success |

- **SPIR-V Validation Gate (MUST)**: Before passing untrusted guest SPIR-V bytecode to physical `vkCreateShaderModule`, the host MUST validate: (a) byte length is a multiple of 4 and `>= 20`, (b) magic word equals `0x07230203`, (c) all instruction word counts are `>= 1` and strictly in-bounds, and (d) disallowed capabilities (e.g., `PhysicalStorageBufferAddresses` when `!bda_allowed`) are rejected with `SpirvValidationFailed (10)`. Validated modules MAY be deduplicated in a host Content-Addressable Store (CAS) keyed by **BLAKE3** (`32`-byte digest) for `OP_VK_CREATE_SHADER_MODULE_BY_HASH`.
- **Dynamic Descriptor Types**: Descriptor updates MUST preserve `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC (8)` and `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC (9)` cleanly alongside static buffer/image/texel-buffer descriptors; dynamic offsets are supplied per-draw in `CMD_OP_BIND_DESCRIPTOR_SETS (0x0011)`.

### 4.6 Pipelines, Extended `"GPIP"` State & Render Passes (`0x0190..0x01C3`)

| Opcode | Name | Sync | Request Payload | Reply Payload |
| :--- | :--- | :--- | :--- | :--- |
| `0x0190` | `OP_VK_CREATE_PIPELINE_LAYOUT` | Sync | `dsl_count(u32)` \| `dsls[u64]` \| `push_stages(u32)` \| `push_size(u32)` | `pl_handle(u64)` |
| `0x0191` | `OP_VK_DESTROY_PIPELINE_LAYOUT` | Async/Sync | `layout_handle(u64)` | `empty (0 B)` on success |
| `0x0192`–`0x0195` | `OP_VK_CREATE/DESTROY/MERGE/GET_DATA_PIPELINE_CACHE` | Sync/Async | Initial blob / cache handles | `vk_result(i32)` \| handle or `"HLPC"` blob |
| `0x0196` | `OP_VK_CREATE_GRAPHICS_PIPELINES` | Sync | `vs(u64)` \| `fs(u64)` \| `layout(u64)` \| `render_pass(u64)` \| `entry(str)` \| optional `[0x47504950 \| fixed_state[38 x u32] \| vertex_bindings \| vertex_attribs \| dynamic_states \| spec_entries + spec_data]` | `pipeline_handle(u64)` |
| `0x0197` | `OP_VK_CREATE_COMPUTE_PIPELINES` | Sync | `shader(u64)` \| `layout(u64)` \| `entry(str)` \| optional `[spec_entries + spec_data]` | `pipeline_handle(u64)` |
| `0x0198` | `OP_VK_DESTROY_PIPELINE` | Async/Sync | `pipeline_handle(u64)` | `empty (0 B)` on success |
| `0x01C0` | `OP_VK_CREATE_RENDER_PASS2` | Sync | `8 B` compact (`color_fmt(u32)` \| `final_layout(u32)`) or `48 B` extended fixed attachment/depth/load/store/layout fields | `rp_handle(u64)` |
| `0x01C1` | `OP_VK_DESTROY_RENDER_PASS` | Async/Sync | `rp_handle(u64)` | `empty (0 B)` on success |
| `0x01C2` | `OP_VK_CREATE_FRAMEBUFFER` | Sync | `rp(u64)` \| `iv0(u64)` \| `width(u32)` \| `height(u32)` \| optional `[extra_iv_count(u32), extra_ivs[u64], layers(u32)]` | `fb_handle(u64)` |
| `0x01C3` | `OP_VK_DESTROY_FRAMEBUFFER` | Async/Sync | `fb_handle(u64)` | `empty (0 B)` on success |

- **Extended Graphics Pipeline State (`0x47504950`, LE bytes `"PIPG"`)**: Each graphics pipeline creation request MAY append the `u32` marker `0x47504950` followed by exactly `38 x u32` fixed-function state words: `[0] topology`, `[1..6] polygon_mode, cull_mode, front_face, depth_bias_enable, depth_bias_const(f32), depth_bias_slope(f32)`, `[7..10] depth_test_enable, depth_write_enable, depth_compare_op, stencil_test_enable`, `[11..17] front_stencil(7 words: fail_op, pass_op, depth_fail_op, compare_op, compare_mask, write_mask, reference)`, `[18..24] back_stencil(7 words)`, `[25..32] blend_enable, src_color, dst_color, color_op, src_alpha, dst_alpha, alpha_op, color_write_mask`, `[33..36] blend_const_rgba[4 x f32]`, `[37] samples` (`1+6+4+7+7+8+4+1 = 38`). Following the 38 words are vertex input bindings/attributes arrays, dynamic state list, and a single shared specialization block (`spec_entries[]` + raw `spec_data`).
- **Depth-Only Render Passes**: `OP_VK_CREATE_RENDER_PASS2` MUST support depth-only render passes (`color_attachment_count == 0` with an active depth/stencil attachment, required for shadow maps and Z-prepasses).

### 4.7 Synchronization, Events, Queries & Bounded Non-Blocking Host Waits (`0x01E0..0x01FB`)

| Opcode | Name | Sync | Request Payload | Reply Payload |
| :--- | :--- | :--- | :--- | :--- |
| `0x01E0`–`0x01E4` | `OP_VK_CREATE/DESTROY/RESET/WAIT_FOR/GET_STATUS_FENCE` | Sync/Async | `CREATE`: `11 B` `fence_handle(u64)` \| `signaled(u8)` \| `sync_slot_idx(u16)`; `WAIT`: fence handle(s), `wait_all(u8)`, `timeout_ns(u64)` | `vk_result(i32)` |
| `0x01E8` | `OP_VK_CREATE_SEMAPHORE` | Sync | `12 B`: `sem_type(u32: 0=BINARY, 1=TIMELINE)` \| `initial_value(u64)` | `sem_handle(u64)` (`8 B`, no `vk_result`) |
| `0x01E9` | `OP_VK_DESTROY_SEMAPHORE` | Async/Sync | `sem_handle(u64)` | `empty (0 B)` on success |
| `0x01EA` | `OP_VK_SIGNAL_SEMAPHORE` | Sync | `16 B`: `sem_handle(u64)` \| `value(u64)` | `vk_result(i32)` |
| `0x01EB` | `OP_VK_WAIT_SEMAPHORES` | Sync | `count(u32 <= 64)` \| `pairs[count x (sem_handle(u64), wait_value(u64))]` \| `flags(u32)` \| `timeout_ns(u64)` | `vk_result(i32)` |
| `0x01EC` | `OP_VK_GET_SEMAPHORE_COUNTER` | Sync | `sem_handle(u64)` | `12 B`: `vk_result(i32)` \| `counter(u64)` |
| `0x01F0` | `OP_VK_CREATE_EVENT` | Sync | *(empty, 0 B)* | `event_handle(u64)` (`8 B`, no `vk_result`) |
| `0x01F1` | `OP_VK_DESTROY_EVENT` | Async/Sync | `event_handle(u64)` | `empty (0 B)` on success |
| `0x01F2`–`0x01F4` | `OP_VK_SET/RESET/GET_STATUS_EVENT` | Sync | `event_handle(u64)` | `vk_result(i32)` |
| `0x01F8` | `OP_VK_CREATE_QUERY_POOL` | Sync | `8 B`: `query_count(u32)` \| `query_type(u32)` | `pool_handle(u64)` (`8 B`, no `vk_result`) |
| `0x01F9` | `OP_VK_DESTROY_QUERY_POOL` | Async/Sync | `pool_handle(u64)` | `empty (0 B)` on success |
| `0x01FA` | `OP_VK_RESET_QUERY_POOL` | Sync | `16 B`: `pool_handle(u64)` \| `first(u32)` \| `count(u32)` | `vk_result(i32)` |
| `0x01FB` | `OP_VK_GET_QUERY_POOL_RESULTS` | Sync | `36 B`: `pool_handle(u64)` \| `first(u32)` \| `count(u32)` \| `data_size(u64)` \| `stride(u64)` \| `flags(u32)` | `vk_result(i32)` \| `result_bytes[blob]` |

#### MANDATORY Non-Blocking Host Synchronization Invariants

Because a single host poller thread may multiplex multiple queues and VMs concurrently, **unbounded blocking inside physical Vulkan wait calls is strictly forbidden**:

1. **Bounded `<= 25 ms` Host Wait Slices (MUST)**:
   - For `OP_VK_WAIT_FOR_FENCES`, `OP_VK_WAIT_SEMAPHORES`, and `OP_VK_GET_QUERY_POOL_RESULTS`, the host MUST clamp each physical driver wait slice to **at most `25 ms` (`25,000,000 ns`)**.
   - If the requested guest timeout has not elapsed and the object is not yet signaled, the host returns `VK_TIMEOUT` (or yields back to the multi-queue poller to service other queues and deferred submits) so that the guest can retry or another queue can signal the dependency.
2. **Unconditional Timeline-Semaphore Submit Deferral (MUST)**:
   - When `OP_VK_QUEUE_SUBMIT2` includes one or more **timeline semaphore waits** whose required counter value is strictly greater than the semaphore's current counter value, the host **MUST unconditionally defer** the submission into a per-session pending queue and return immediately — **regardless of how many physical hardware queues the GPU exposes**.
   - Whenever any subsequent `OP_VK_SIGNAL_SEMAPHORE` or `OP_VK_QUEUE_SUBMIT2` advances a timeline semaphore counter (or on each poller tick), the host re-evaluates deferred submits in FIFO order and dispatches every submission whose wait conditions are now satisfied.
   > **Rationale / Failure Modes Prevented:** Vulkan allows submit-before-signal on timeline semaphores (including signals arriving later on *another* SHM queue or from a host CPU `vkSignalSemaphore` call). Submitting an unsatisfied wait directly to a physical driver thread blocks that thread (or exhausts driver internal wait queues) and deadlocks single-threaded/multiplexed host pollers even on GPUs with multiple hardware queues.
3. **Never Pass Unbounded `VK_QUERY_RESULT_WAIT_BIT` (MUST)**:
   - When servicing `OP_VK_GET_QUERY_POOL_RESULTS`, the host **MUST strip `VK_QUERY_RESULT_WAIT_BIT (0x0002)`** from the flags passed to physical `vkGetQueryPoolResults` and instead poll with a bounded deadline of `<= 25 ms`. If the query result is still `VK_NOT_READY` after `25 ms`, the host returns `VK_NOT_READY` so the guest retries without wedging the host poller.
4. **GPU L2 Visibility on `vkCmdWaitEvents` (MUST)**:
   - Whenever replaying `CMD_OP_WAIT_EVENTS2 (0x0023)` into a physical command buffer, the host MUST attach a global `VkMemoryBarrier` (`srcAccessMask = MEMORY_WRITE_BIT`, `dstAccessMask = MEMORY_READ_BIT | MEMORY_WRITE_BIT`) if the caller supplied zero memory barriers, ensuring GPU L2 cache visibility across split-barrier stages on discrete GPUs.

### 4.8 Queue Submission, Sparse Binding & Ray Tracing (`0x0200..0x023F`)

| Opcode | Name | Sync | Request Payload | Reply Payload |
| :--- | :--- | :--- | :--- | :--- |
| `0x0200` | `OP_VK_QUEUE_SUBMIT2` | Async/Sync | `qf_idx(u32)` \| `q_idx(u32)` \| `fence_handle(u64)` \| `fence_signal_epoch(u64)` \| `wait_sems[sem(u64), val(u64), stage(u64)]` \| `sig_sems[sem(u64), val(u64), stage(u64)]` \| `cmd_streams[blob]` | `vk_result(i32)` (if sync) |
| `0x0201` | `OP_VK_QUEUE_WAIT_IDLE` | Sync | `empty (0 B)` *(routed via `header.context_id`; optional `queue_handle(u64)` ignored)* | `vk_result(i32)` |
| `0x0202` | `OP_VK_DEVICE_WAIT_IDLE` | Sync | `empty (0 B)` *(routed via `header.context_id`; optional `device_handle(u64)` ignored)* | `vk_result(i32)` |
| `0x0203`–`0x0206` | `OP_VK_GET_SPARSE_* / QUEUE_BIND_SPARSE` | Sync | Sparse image format / memory reqs / bind info | `vk_result(i32)` \| sparse reqs |
| `0x0207`–`0x0208` | `OP_VK_GET_CALIBRATEABLE_TIME_DOMAINS / TIMESTAMPS` | Sync | Time domain queries | `vk_result(i32)` \| timestamps |
| `0x0220`–`0x022B` | `OP_VK_*_AS* / RT_PIPELINES / SHADER_GROUP_*` | Sync/Async | KHR Acceleration Structure & Ray Tracing Pipeline descriptors | `vk_result(i32)` \| handles / sizes |

#### Host Command-Buffer Ring & Empty-Submit Fence Sentinel

- **16-Slot Command-Buffer / Fence Ring**: To pipeline asynchronous GPU work without stalling on `vkQueueWaitIdle` per submit, the host maintains a ring of `16` physical `(VkCommandBuffer, VkFence)` execution slots per device queue and tracks the owning submission fence per slot. Before reusing slot `s`, the host waits for slot `s`'s prior fence (bounded) and resets its command buffer.
- **Empty-Submit Fence Sentinel**: When a guest submits `OP_VK_QUEUE_SUBMIT2` with `submit_count == 0` (or zero command buffers) and a non-null `fence_handle`, the host MUST still submit an explicit 1-entry empty `VkSubmitInfo2` carrying `fence_handle` so the fence transitions to signaled in strict GPU queue order.

### 4.9 `HCMD` Binary Command Buffer Stream Specification

Rather than sending an RPC per `vkCmd*` call, the guest ICD records Vulkan commands locally into a compact, 8-byte-aligned binary stream (`"HCMD"`) and transmits the entire buffer inside `OP_VK_QUEUE_SUBMIT2`.

#### `CmdStreamHeader` (16 Bytes, Little-Endian)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    magic = "HCMD" (0x444D4348)                | +0x00 (bytes[4])
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|          version = 1          |          flags (u16)          | +0x04 (u16,u16)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        cmd_count (u32)                        | +0x08 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       total_bytes (u32)                       | +0x0C (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- `flags`: Bit 0 (`0x0001`) = `HCMD_FLAG_SECONDARY`, Bit 1 (`0x0002`) = `HCMD_FLAG_DYNAMIC_RENDERING`.
- `total_bytes`: MUST equal the exact byte length of the stream, MUST be `>= 16`, and MUST be a multiple of `8`.

#### `CmdRecordHeader` (8 Bytes, Little-Endian) & Alignment

Immediately following the 16-byte stream header are `cmd_count` sequential records:

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|          opcode (u16)         |          flags (u16)          | +0x00 (u16,u16)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       payload_len (u32)                       | +0x04 (u32)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                  payload bytes (payload_len)                  | +0x08..
|               + 0..7 zero pad bytes to 8B align               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- Every record starts at an 8-byte-aligned offset; `next_pos = pos + 8 + align_up(payload_len, 8)`.
- **Secondary Command Buffer Inline Splicing**: When a guest executes `vkCmdExecuteCommands`, the guest ICD splices each secondary `HCMD` buffer's records directly into the primary stream by stripping each secondary buffer's 16-byte `CmdStreamHeader` and summing `cmd_count`. Secondary buffers MUST NEVER nest recursively on the wire.

#### Canonical `HCMD` Record Opcode Registry (`0x0001..0x007B`)

| Opcode | Name | Core Payload Wire Layout |
| :--- | :--- | :--- |
| `0x0001` | `CMD_OP_DRAW` | `vertex_count(u32)` \| `instance_count(u32)` \| `first_vertex(u32)` \| `first_instance(u32)` |
| `0x0002` | `CMD_OP_DRAW_INDEXED` | `index_count(u32)` \| `instance_count(u32)` \| `first_index(u32)` \| `vertex_offset(i32)` \| `first_instance(u32)` |
| `0x0003`–`0x0006` | `CMD_OP_DRAW[_INDEXED]_INDIRECT[_COUNT]` | `buffer(u64)` \| `offset(u64)` \| [`count_buf(u64)` \| `count_off(u64)`] \| `draw_count(u32)` \| `stride(u32)` |
| `0x0007` | `CMD_OP_DISPATCH` | `group_x(u32)` \| `group_y(u32)` \| `group_z(u32)` |
| `0x0008`–`0x0009` | `CMD_OP_DISPATCH_INDIRECT / BASE` | `buffer(u64)` \| `offset(u64)` / `base(3xu32)` \| `group(3xu32)` |
| `0x0010` | `CMD_OP_BIND_PIPELINE` | `16 B`: `pipeline(u64)` \| `bind_point(u32: 0=GFX, 1=COMPUTE, 1000165000=RT)` \| `pad(u32=0)` |
| `0x0011` | `CMD_OP_BIND_DESCRIPTOR_SETS` | `bind_point(u32)` \| `first_set(u32)` \| `layout(u64)` \| `set_count(u32)` \| `dyn_off_count(u32)` \| `sets[u64]` \| `dyn_offsets[u32]` |
| `0x0012` | `CMD_OP_PUSH_CONSTANTS` | `layout(u64)` \| `stage_flags(u32)` \| `offset(u32)` \| `size(u32)` \| `pad(u32=0)` \| `data[size]` *(`data` starts at `+24`)* |
| `0x0013` | `CMD_OP_PUSH_DESCRIPTOR_SET` | `bind_point(u32)` \| `set(u32)` \| `layout(u64)` \| `writes[...]` |
| `0x0014`–`0x0015` | `CMD_OP_BIND_VERTEX_BUFFERS[2]` | `first_binding(u32)` \| `count(u32)` \| interleaved `[buffer(u64), offset(u64)]` pairs \| [optional `sizes[u64]`, `strides[u64]`] |
| `0x0016`–`0x0017` | `CMD_OP_BIND_INDEX_BUFFER[2]` | `buffer(u64)` \| `offset(u64)` \| `index_type(u32)` \| [optional `size(u64)`] |
| `0x0020` | `CMD_OP_PIPELINE_BARRIER2` | `16 B` global: `src_stage(u32)` \| `dst_stage(u32)` \| `src_access(u32)` \| `dst_access(u32)`; or `32 B`/`52 B` image barrier: `+ img(u64)` \| `old_layout(u32)` \| `new_layout(u32)` \| `[aspect(u32), base_mip(u32), levels(u32), base_layer(u32), layers(u32)]` |
| `0x0021`–`0x0023` | `CMD_OP_SET/RESET/WAIT_EVENTS2` | `SET`/`RESET`: `12 B` `event(u64)` \| `stage(u32)`; `WAIT`: `16 B` `event(u64)` \| `src_stage(u32)` \| `dst_stage(u32)` |
| `0x0024`–`0x0025` | `CMD_OP_BEGIN/END_RENDERING` | Dynamic rendering area, layer_count, color/depth/stencil attachment infos / empty |
| `0x0026`–`0x0028` | `CMD_OP_BEGIN/NEXT/END_RENDER_PASS2` | `40 B`/`52 B`: `rp(u64)` \| `fb(u64)` \| `width(u32)` \| `height(u32)` \| `clear_rgba[4 x f32]` \| `[has_depth(u32), depth_bits(f32), stencil(u32)]` / `contents(u32)` / empty |
| `0x0029` | `CMD_OP_CLEAR_ATTACHMENTS` | `att_cnt(u32)` \| `rect_cnt(u32)` \| `atts[...]` \| `rects[...]` |
| `0x0030` | `CMD_OP_COPY_BUFFER2` | `src(u64)` \| `dst(u64)` \| `region_cnt(u32)` \| `pad(u32=0)` \| `regions[src_off(u64), dst_off(u64), size(u64)]` |
| `0x0031` | `CMD_OP_COPY_IMAGE2` | Single region (no `region_cnt`): `32 B` compact `src(u64)` \| `dst(u64)` \| `src_layout(u32)` \| `dst_layout(u32)` \| `w(u32)` \| `h(u32)` + optional `+32 aspect(u32)` \| `+36 depth(u32)` (`40 B`); or `88 B` extended appending `src_mip(u32)` \| `src_base_layer(u32)` \| `src_layer_cnt(u32)` \| `sx(i32)` \| `sy(i32)` \| `sz(i32)` \| `dst_mip(u32)` \| `dst_base_layer(u32)` \| `dst_layer_cnt(u32)` \| `dx(i32)` \| `dy(i32)` \| `dz(i32)` |
| `0x0032`–`0x0033` | `CMD_OP_COPY_BUFFER_TO_IMAGE2 / IMAGE_TO_BUFFER2` | `32 B` compact: `src(u64)` \| `dst(u64)` \| `layout(u32)` \| `width(u32)` \| `height(u32)` \| `aspect(u32)` (`src` is buffer for `0x0032`, image for `0x0033`); or `76 B` extended appending `+32 buf_off(u64)` \| `+40 row_len(u32)` \| `+44 img_height(u32)` \| `+48 mip(u32)` \| `+52 base_layer(u32)` \| `+56 layer_cnt(u32)` \| `+60 off_x(i32)` \| `+64 off_y(i32)` \| `+68 off_z(i32)` \| `+72 depth(u32)` |
| `0x0034` | `CMD_OP_BLIT_IMAGE2` | Single region (no `region_cnt`): `40 B` compact `src(u64)` \| `dst(u64)` \| `src_layout(u32)` \| `dst_layout(u32)` \| `sw(u32)` \| `sh(u32)` \| `dw(u32)` \| `dh(u32)` + optional `+40 aspect(u32)` \| `+44 filter(u32)` (`48 B`); or `96..116 B` extended appending `src_offsets[6 x i32]` \| `dst_offsets[6 x i32]` \| `[src_mip(u32), dst_mip(u32), src_layer(u32), dst_layer(u32), layer_cnt(u32)]` |
| `0x0035` | `CMD_OP_RESOLVE_IMAGE2` | `src(u64)` \| `dst(u64)` \| `src_layout(u32)` \| `dst_layout(u32)` \| resolve region descriptor |
| `0x0036`–`0x0037` | `CMD_OP_FILL_BUFFER / UPDATE_BUFFER` | `FILL`: `dst(u64)` \| `offset(u64)` \| `size(u64)` \| `data(u32)`; `UPDATE`: `dst(u64)` \| `offset(u64)` \| `size(u32)` \| `pad(u32=0)` \| `data[size]` |
| `0x0038`–`0x0039` | `CMD_OP_CLEAR_COLOR / DEPTH_STENCIL_IMAGE` | `CLEAR_COLOR`: `32 B`/`48 B` `img(u64)` \| `layout(u32)` \| `clear_rgba[4 x f32]` \| `aspect(u32)` \| `[base_mip, levels, base_layer, layers]`; `CLEAR_DS`: depth/stencil clear + ranges |
| `0x003A`–`0x0043` | Dynamic State & EDS1/EDS2 (`VIEWPORT`, `SCISSOR`, `BLEND_CONSTANTS`, `LINE_WIDTH`, `DEPTH_BIAS`, `DEPTH_BOUNDS`, `STENCIL_MASK_REF`, `CULL_FRONT_TOPOLOGY`, `DEPTH_STENCIL_OPS`, `EDS2`) | Typed little-endian dynamic state values: `0x003A VIEWPORT_WITH_COUNT` is `count(u32)` \| `pad(u32=0)` \| `viewports[count x 24 B]`; `0x003B SCISSOR_WITH_COUNT` is `count(u32)` \| `pad(u32=0)` \| `scissors[count x 16 B]`; `0x0040 STENCIL_MASK_REF` is `12 B`: `kind(u32: 0..2)` \| `face(u32)` \| `value(u32)` |
| `0x0044`–`0x0047` | Queries (`RESET`, `BEGIN_END`, `WRITE_TIMESTAMP2`, `COPY_RESULTS`) | `0x0045 BEGIN_END_QUERY`: `16 B` `pool(u64)` \| `query(u32)` \| `flags_or_end(u32; bit 31 = end)`; `0x0046 WRITE_TIMESTAMP2`: `16 B` `query_pool(u64)` \| `stage(u32)` \| `query(u32)`; `RESET`/`COPY`: `pool(u64)`, `first(u32)`, `count(u32)`, `[dst_buf, stride]` |
| `0x004A`–`0x004F` | Transform Feedback & Indexed Queries | XFB buffer bindings, begin/end, indexed queries, draw indirect byte count |
| `0x0050`–`0x005F` | EDS3 (`0x0050..0x005D`) & Conditional Rendering (`0x005E..0x005F`) | Extended Dynamic State 3 toggles/equations/masks & conditional rendering bounds |
| `0x0060`–`0x006F` | Debug Utils Labels, Additional Dynamic States, Mesh Shaders (`0x006B..0x006D`), Dynamic Rendering Attachment Locations (`0x006E..0x006F`) | UTF-8 label + color, line stipple / FSR / mesh task counts / attachment maps |
| `0x0070`–`0x007B` | Ray Tracing (`BUILD_AS*`, `COPY_AS*`, `WRITE_AS_PROPERTIES`, `TRACE_RAYS*`, `SET_RT_PIPELINE_STACK_SIZE`) | Acceleration structure build/copy/trace descriptors |

---

## 5. CUDA Driver API Remoting Protocol (`OP_CUDA_*`)

Helios provides a unified CUDA Driver API proxy (`0x0A01..0x0A28`) transported over the exact same SHM rings, `BulkArena`, and TCP/VSOCK stream framing as Vulkan.

### 5.1 Complete `OP_CUDA_*` Request Wire Table (`0x0A01..0x0A28`)

Every request payload is little-endian binary; `ctx_id`, `dptr`, `module_id`, `func_id`, `stream_id`, and `event_id` are opaque 64-bit host-assigned handles (`0` denotes the default/null stream where permitted by CUDA semantics).

| Opcode | Name | Sync Policy | Request Payload Layout | Resp Tag |
| :--- | :--- | :--- | :--- | :--- |
| `0x0A01` | `OP_CUDA_INIT` | Sync | `flags(u32)` | `0 (STATUS)` |
| `0x0A02` | `OP_CUDA_DEVICE_GET_COUNT` | Sync | *(empty, 0 B)* | `1 (I32)` |
| `0x0A03` | `OP_CUDA_DEVICE_GET_NAME` | Sync | `ordinal(i32)` | `4 (NAME)` |
| `0x0A04` | `OP_CUDA_DEVICE_TOTAL_MEM` | Sync | `ordinal(i32)` | `2 (U64)` |
| `0x0A05` | `OP_CUDA_DEVICE_GET_ATTRIBUTE` | Sync | `ordinal(i32)` \| `attribute(i32)` | `1 (I32)` |
| `0x0A06` | `OP_CUDA_CTX_CREATE` | Sync | `ordinal(i32)` \| `flags(u32)` | `2 (U64)` |
| `0x0A07` | `OP_CUDA_CTX_DESTROY` | Sync | `ctx_id(u64)` | `0 (STATUS)` |
| `0x0A08` | `OP_CUDA_CTX_SYNCHRONIZE` | Sync | `ctx_id(u64)` | `0 (STATUS)` |
| `0x0A09` | `OP_CUDA_MEM_ALLOC` | Sync | `ctx_id(u64)` \| `byte_size(u64)` | `2 (U64)` |
| `0x0A0A` | `OP_CUDA_MEM_FREE` | Async/Sync | `ctx_id(u64)` \| `dptr(u64)` | `0 (STATUS)` |
| `0x0A0B` | `OP_CUDA_MEMCPY_HTOD` | Sync | `ctx_id(u64)` \| `dst_dptr(u64)` \| `len(u32)` \| `data[len]` *(20 B hdr)* | `0 (STATUS)` |
| `0x0A0C` | `OP_CUDA_MEMCPY_DTOH` | Sync | `ctx_id(u64)` \| `src_dptr(u64)` \| `byte_size(u64)` *(24 B)* | `5 (DATA)` |
| `0x0A0D` | `OP_CUDA_MEMCPY_DTOD` | Sync | `ctx_id(u64)` \| `dst_dptr(u64)` \| `src_dptr(u64)` \| `byte_size(u64)` *(32 B)* | `0 (STATUS)` |
| `0x0A0E` | `OP_CUDA_MEMSET_D8` | Async/Sync | `ctx_id(u64)` \| `dst_dptr(u64)` \| `value(u8)` \| `count(u64)` *(25 B)* | `0 (STATUS)` |
| `0x0A0F` | `OP_CUDA_MEMSET_D32` | Async/Sync | `ctx_id(u64)` \| `dst_dptr(u64)` \| `value(u32)` \| `count(u64)` *(28 B)* | `0 (STATUS)` |
| `0x0A10` | `OP_CUDA_MODULE_LOAD_DATA` | Sync | `ctx_id(u64)` \| `image_len(u32)` \| `image[image_len]` (PTX/CUBIN/fatbin) | `2 (U64)` |
| `0x0A11` | `OP_CUDA_MODULE_UNLOAD` | Sync | `ctx_id(u64)` \| `module_id(u64)` | `0 (STATUS)` |
| `0x0A12` | `OP_CUDA_MODULE_GET_FUNCTION` | Sync | `ctx_id(u64)` \| `module_id(u64)` \| `name(str)` | `2 (U64)` |
| `0x0A13` | `OP_CUDA_LAUNCH_KERNEL` | **Async** | `ctx_id(u64)` \| `func_id(u64)` \| `grid(3xu32)` \| `block(3xu32)` \| `shared_mem(u32)` \| `stream_id(u64)` \| `param_cnt(u32)` \| `params[len(u32), bytes[len]]` \| `extra_len(u32)` \| `extra[extra_len]` | `0 (STATUS)` (if sync) |
| `0x0A14` | `OP_CUDA_STREAM_CREATE` | Sync | `ctx_id(u64)` \| `flags(u32)` | `2 (U64)` |
| `0x0A15` | `OP_CUDA_STREAM_DESTROY` | Sync | `ctx_id(u64)` \| `stream_id(u64)` | `0 (STATUS)` |
| `0x0A16` | `OP_CUDA_STREAM_SYNCHRONIZE` | Sync | `ctx_id(u64)` \| `stream_id(u64)` | `0 (STATUS)` |
| `0x0A17` | `OP_CUDA_EVENT_CREATE` | Sync | `ctx_id(u64)` \| `flags(u32)` | `2 (U64)` |
| `0x0A18` | `OP_CUDA_EVENT_DESTROY` | Sync | `ctx_id(u64)` \| `event_id(u64)` | `0 (STATUS)` |
| `0x0A19` | `OP_CUDA_EVENT_RECORD` | **Async** | `ctx_id(u64)` \| `event_id(u64)` \| `stream_id(u64)` | `0 (STATUS)` (if sync) |
| `0x0A1A` | `OP_CUDA_EVENT_SYNCHRONIZE` | Sync | `ctx_id(u64)` \| `event_id(u64)` | `0 (STATUS)` |
| `0x0A1B` | `OP_CUDA_MEM_GET_INFO` | Sync | `ctx_id(u64)` | `3 (MEM_INFO)` |
| `0x0A1C` | `OP_CUDA_DEVICE_GET_UUID` | Sync | `ordinal(i32)` | `5 (DATA, 16 B)` |
| `0x0A1D` | `OP_CUDA_DEVICE_GET_PCI_BUS_ID` | Sync | `ordinal(i32)` | `4 (NAME)` |
| `0x0A1E` | `OP_CUDA_STREAM_WAIT_EVENT` | **Async** | `ctx_id(u64)` \| `stream_id(u64)` \| `event_id(u64)` \| `flags(u32)` | `0 (STATUS)` (if sync) |
| `0x0A1F` | `OP_CUDA_STREAM_QUERY` | Sync | `ctx_id(u64)` \| `stream_id(u64)` | `0 (STATUS)` |
| `0x0A20` | `OP_CUDA_EVENT_QUERY` | Sync | `ctx_id(u64)` \| `event_id(u64)` | `0 (STATUS)` |
| `0x0A21` | `OP_CUDA_EVENT_ELAPSED_TIME` | Sync | `ctx_id(u64)` \| `start_event_id(u64)` \| `end_event_id(u64)` | `6 (F32)` |
| `0x0A22` | `OP_CUDA_CTX_GET_LIMIT` | Sync | `ctx_id(u64)` \| `limit(u32)` | `2 (U64)` |
| `0x0A23` | `OP_CUDA_CTX_SET_LIMIT` | Sync | `ctx_id(u64)` \| `limit(u32)` \| `value(u64)` | `0 (STATUS)` |
| `0x0A24` | `OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE` | Sync | `ctx_id(u64)` | `7 (I32_PAIR)` |
| `0x0A25` | `OP_CUDA_MEMCPY_HTOD_ASYNC` | **Async** | `ctx_id(u64)` \| `dst_dptr(u64)` \| `stream_id(u64)` \| `len(u32)` \| `data[len]` *(28 B hdr)* | `0 (STATUS)` (if sync) |
| `0x0A26` | `OP_CUDA_MEMCPY_DTOH_ASYNC` | Sync | `ctx_id(u64)` \| `src_dptr(u64)` \| `stream_id(u64)` \| `byte_size(u64)` *(32 B)* | `5 (DATA)` |
| `0x0A27` | `OP_CUDA_MEMCPY_DTOD_ASYNC` | **Async** | `ctx_id(u64)` \| `dst_dptr(u64)` \| `src_dptr(u64)` \| `stream_id(u64)` \| `byte_size(u64)` *(40 B)* | `0 (STATUS)` (if sync) |
| `0x0A28` | `OP_CUDA_FUNC_GET_PARAM_INFO` | Sync | `ctx_id(u64)` \| `func_id(u64)` | `8 (PARAM_INFO)` |

### 5.2 Canonical 1-Byte CUDA Response Variant Tags (`0..8`)

Every CUDA reply payload begins with a 1-byte variant tag followed immediately by the 4-byte `CUresult` (`u32`, `0 = CUDA_SUCCESS`):

| Tag | Name | Total Size | Wire Layout |
| :--- | :--- | :--- | :--- |
| `0` | `RESP_TAG_STATUS` | `5 B` | `tag(u8=0)` \| `cu_result(u32)` |
| `1` | `RESP_TAG_I32` | `9 B` | `tag(u8=1)` \| `cu_result(u32)` \| `value(i32)` |
| `2` | `RESP_TAG_U64` | `13 B` | `tag(u8=2)` \| `cu_result(u32)` \| `value(u64)` |
| `3` | `RESP_TAG_MEM_INFO` | `21 B` | `tag(u8=3)` \| `cu_result(u32)` \| `free_bytes(u64)` \| `total_bytes(u64)` |
| `4` | `RESP_TAG_NAME` | `9 + N B` | `tag(u8=4)` \| `cu_result(u32)` \| `len(u32)` \| `utf8_bytes[len]` |
| `5` | `RESP_TAG_DATA` | `9 + N B` | `tag(u8=5)` \| `cu_result(u32)` \| `len(u32)` \| `raw_bytes[len]` |
| `6` | `RESP_TAG_F32` | `9 B` | `tag(u8=6)` \| `cu_result(u32)` \| `value_bits(f32)` |
| `7` | `RESP_TAG_I32_PAIR` | `13 B` | `tag(u8=7)` \| `cu_result(u32)` \| `first(i32)` \| `second(i32)` |
| `8` | `RESP_TAG_PARAM_INFO` | `13 + 4*(N+M) B` (`13 + 8*K B` when `N=M=K`) | `tag(u8=8)` \| `cu_result(u32)` \| `offset_count(u32 <= 256)` \| `offsets[offset_count x u32]` \| `size_count(u32 <= 256)` \| `sizes[size_count x u32]` |

### 5.3 CUDA Protocol Semantics & Fast Paths

1. **`ParamInfo` Caching & Launch Safety**:
   - Because `cuLaunchKernel(..., void** kernelParams, ...)` supplies untyped pointers without byte sizes, the guest ICD MUST obtain each kernel's parameter offsets and sizes (either by parsing PTX/CUBIN metadata locally or via `OP_CUDA_FUNC_GET_PARAM_INFO 0x0A28`) and cache them per `func_id`.
   - On `OP_CUDA_MODULE_UNLOAD (0x0A11)`, the guest MUST evict all cached `ParamInfo` entries belonging to `module_id`.
   - If an application invokes `cuLaunchKernel` using `kernelParams` (with `extra_len == 0`) for a `func_id` lacking cached parameter sizes, the guest ICD MUST reject the launch with `CUDA_ERROR_NOT_SUPPORTED` rather than guessing argument widths or reading past stack frames.
2. **Fire-and-Forget Async Pipelining**:
   - Guests SHOULD transmit `OP_CUDA_LAUNCH_KERNEL`, `OP_CUDA_MEMCPY_HTOD_ASYNC`, `OP_CUDA_MEMCPY_DTOD_ASYNC`, `OP_CUDA_EVENT_RECORD`, and `OP_CUDA_STREAM_WAIT_EVENT` **without `FLAG_SYNC_REPLY`**, achieving zero-round-trip pipelining. Subsequent synchronous barriers (`OP_CUDA_CTX_SYNCHRONIZE`, `OP_CUDA_STREAM_SYNCHRONIZE`, `OP_CUDA_EVENT_SYNCHRONIZE`, `OP_CUDA_MEMCPY_DTOH*`) flush the queue in strict FIFO order.
3. **Single-Copy `BulkArena` HtoD / DtoH Fast Paths**:
   - **HtoD**: For transfers exceeding `cmd_max_inline - 32`, the guest writes the 20-byte (`HTOD`) or 28-byte (`HTOD_ASYNC`) header + raw caller bytes directly into the G2H `BulkArena` in one pass, and the host reads directly from the G2H `BulkArena` into `cuMemcpyHtoD*` with zero intermediate host buffer copy.
   - **DtoH**: The host writes the 9-byte `RESP_TAG_DATA` header (`tag=5, cu_result=0, len=step`) directly into the H2G `BulkArena` and passes `arena_slice_ptr + 9` as the destination to `cuMemcpyDtoH*` (or pinned staging copy), and the guest copies directly from the H2G `BulkArena` into the caller's host pointer.
4. **VRAM Quota & Non-NVIDIA Gating**:
   - `OP_CUDA_MEM_ALLOC`, `OP_CUDA_MEM_FREE`, `OP_CUDA_MEM_GET_INFO`, `OP_CUDA_CTX_DESTROY`, and `OP_CTRL_DESTROY_CONTEXT` MUST account allocations against the VM's unified VRAM ledger (`vram_hard_limit_bytes`). `OP_CUDA_MEM_GET_INFO` MUST report `total_bytes = min(physical_total, vram_hard_limit_bytes)` and `free_bytes = min(physical_free, hard_limit - used)`.
   - On non-NVIDIA hosts (or when `libcuda.so.1` is unavailable), `FEAT_CUDA_PROXY` MUST be cleared and any `OP_CUDA_*` RPC MUST return `CUDA_ERROR_NO_DEVICE (100)` rather than crashing.

---

## 6. WSI (`OP_WSI_*`) & HPRS Zero-Copy Present IPC

### 6.1 Guest-to-Host WSI Operations (`0x0801..0x0806`)

| Opcode | Name | Sync | Request Payload | Reply Payload |
| :--- | :--- | :--- | :--- | :--- |
| `0x0801` | `OP_WSI_CREATE_SWAPCHAIN` | Sync | `swapchain_handle(u64)` \| `old_swapchain(u64)` \| `image_handles[u64]` \| `width(u32)` \| `height(u32)` \| `vk_format(i32)` \| `image_usage(u32)` \| `present_mode_vk(i32)` \| `helios_present_mode(u8)` \| optional `[view_formats[i32], allow_direct_export(u8)]` | `21 B` (ICD wire mode) / `13 B` (DXVK mode): `vk_result(i32)` \| `timeline_sync_slot(u16)` \| `present_id_sync_slot(u16)` \| `image_count(u32)` \| `direct_present_capable(u8)` \| `[swapchain_handle(u64)]` *(encoders MUST always emit `direct_present_capable(u8)` so trailing `swapchain_handle` stays aligned; standalone decoders MAY accept legacy `12 B` replies defaulting `direct_present_capable = 0`)* |
| `0x0802` | `OP_WSI_DESTROY_SWAPCHAIN` | Sync | `swapchain_handle(u64)` | `empty (0 B)` on success |
| `0x0803` | `OP_WSI_ACQUIRE_SYNC` | Sync | `36 B`: `swapchain_handle(u64)` \| `image_index(u32)` \| `semaphore_handle(u64)` \| `fence_handle(u64)` \| `fence_epoch(u64)` | `vk_result(i32)` |
| `0x0804` | `OP_WSI_PRESENT` | Async/Sync | `swapchain_handle(u64)` \| `qf_idx(u32)` \| `q_idx(u32)` \| `image_index(u32)` \| `mode(u8)` \| `flags(u16)` \| `present_id(u64)` \| `guest_submit_ns(u64)` \| `readback_buffer_handle(u64)` \| `wait_semaphores[u64]` | `vk_result(i32)` \| `width(u32)` \| `height(u32)` \| `stride(u32)` \| `stream_pixels(blob)` \| optional `[pixel_encoding(u8), [dirty_y_start(u32), dirty_y_end(u32), shm_payload_len(u32)]]` |
| `0x0805` | `OP_WSI_WAIT_FOR_PRESENT` | Sync | `swapchain_handle(u64)` \| `present_id(u64)` \| `timeout_ns(u64)` | `vk_result(i32)` |
| `0x0806` | `OP_WSI_SET_CURSOR` | Async/Sync | **Context form (`context_id > 0`)**: `20 B` hdr `swapchain_handle(u64)` \| `visible(u8)` \| `pad0(u8)` \| `width(u16 <= 128)` \| `height(u16 <= 128)` \| `hotspot_x(u16)` \| `hotspot_y(u16)` \| `pad1(u16)` + `rgba(blob)` (`width*height*4` B). **WDDM KMD Q0 form (`context_id == 0`, `20 B`)**: `surface_id(u64)` \| `x(u32)` \| `y(u32)` \| `flags(u32; bit 0 = visible)` | `vk_result(i32)` (if sync) |

- **`OP_WSI_PRESENT` `flags` (`u16`) Constants**: `WSI_PRESENT_FLAG_ASYNC_READBACK = 0x1000`, `WSI_PRESENT_FLAG_ALLOW_SHM_DELTA = 0x2000`, `WSI_PRESENT_FLAG_FULL_FRAME = 0x4000`, `WSI_PRESENT_FLAG_ALLOW_RLE4 = 0x8000`.
- **`pixel_encoding` (`u8`) Constants**: `PIXEL_ENCODING_RAW = 0`, `PIXEL_ENCODING_RLE4 = 1`.

#### Presentation Mode State Machine (`PresentMode`)

| Code | Mode | Transport Behavior |
| :--- | :--- | :--- |
| `0` | `DirectZeroCopy` | Host exports swapchain surfaces over `HPRS` (`/run/helios/present.sock`) with `SCM_RIGHTS` GPU memory FDs; zero CPU pixel copies. |
| `1` | `ReadbackShm` | Host copies rendered image to host-cached staging buffer (`0x0E -> 0x0A -> 0x06`) and delivers pixels to guest/streamer via SHM. |
| `2` | `ReadbackStream` | Host reads back image and returns encoded pixel rows inline in `OP_WSI_PRESENT` reply (used on TCP/VSOCK streams or when `HPRS` is unavailable). |

**Per-Frame `PresentMode` Gating, Sync-Slot Signaling & Fallback Transitions**:
- **Swapchain Creation & Slot Reset (MUST)**: On `OP_WSI_CREATE_SWAPCHAIN`, the host allocates a WSI sync pair `(acquire_slot, present_slot)` from `sync_slots[384..479]`, resets both slots to `0` (`encode_done_val = 0`), and attempts `HPRS` export (`RegisterSwapchainImage`) only when the requested/effective mode is `DirectZeroCopy (0)` and `HPRS` is connected (`direct_present_capable = 1` iff export succeeds).
- **Per-Frame `PresentMode::DirectZeroCopy` HPRS Gate (MUST)**: On every `OP_WSI_PRESENT`, even when the swapchain was exported at creation (`direct_present_capable == 1`), the host **MUST** execute the `HPRS` `PresentSlot` path **if and only if** `req.mode == PresentMode::DirectZeroCopy (0)` (and `direct_exported && present_ipc.connected?`). When the guest explicitly requests `ReadbackShm (1)` or `ReadbackStream (2)` in `WsiPresentReq.mode`, the host **MUST NOT** divert the frame to `HPRS`; it MUST execute the requested readback path (`copy_image_to_buffer_with_waits!` into `readback_buffer_handle` for `ReadbackShm`, or inline `stream_pixels` for `ReadbackStream`) after honoring `wait_semaphores`.
- **Automatic Fallback**: If `req.mode == DirectZeroCopy (0)` but `HPRS` is disconnected, export failed, or `PresentAck.status` is `FALLBACK_STAGING (1)` or `SURFACE_NOT_FOUND (2)`, the host transparently falls back to `ReadbackShm` (when `readback_buffer_handle != 0`) or `ReadbackStream` for that frame and reports the updated `effective_mode` in `HostStatusBlock.pacing_flags`.
- **Mandatory `encode_done_val` `+2` Parity Update (MUST)**: After completing presentation (via `DirectZeroCopy`, `ReadbackShm`, or `ReadbackStream`), the host **MUST** advance `encode_done_val += 2` (`2, 4, 6, ...`, strictly even `2*k`, see Section 1.3), write `encode_done_val` to `HostStatusBlock.sync_slots[acquire_slot]` with Release ordering, and write `present_id` (`> 0`) to `HostStatusBlock.sync_slots[present_slot]` with Release ordering.
- **Readback Optimizations (Dirty-Row Diffing & `PIXEL_ENCODING_RLE4`)**:
  - For `ReadbackStream` / `ReadbackShm`, the host tracks previous-frame row hashes and transmits only changed horizontal spans. If `3` consecutive frames have `> 80%` dirty rows (e.g., full-screen 3D motion/video), the host bypasses per-row diffing for the next `60` frames to avoid wasted hashing overhead.
  - Pixel spans MAY be encoded with `PIXEL_ENCODING_RLE4` over 4-byte BGRA/RGBA pixels:
    - Control byte `0x00..0x7F`: Literal run of `(ctrl + 1)` pixels (`1..128` pixels) followed by `4 * (ctrl + 1)` raw bytes.
    - Control byte `0x80..0xFE`: Short repeated run of `(ctrl - 0x80 + 2)` copies (`2..128` pixels) of the next 4-byte pixel.
    - Control byte `0xFF`: Long repeated run followed by `u16 count_minus_2` (`2..65537` pixels) and the 4-byte pixel.

### 6.2 HPRS Zero-Copy Present IPC (`/run/helios/present.sock`)

To hand rendered GPU swapchain images directly to a host display streamer (NVENC / VA-API / Vulkan Video) with zero CPU pixel copies and zero per-frame FD passing, the host communicates over a host-local Unix domain socket:

- **Socket**: `/run/helios/present.sock`, `AF_UNIX`, `SOCK_SEQPACKET`, filesystem mode `0660`.
- **Peer Authentication (MUST)**: The display streamer server MUST verify the connecting peer's credentials via `SO_PEERCRED` (UID authorization) before accepting any `HPRS` message.
- **Timeouts & Signals**: Clients MUST configure `SO_SNDTIMEO = 2 s`, `SO_RCVTIMEO = 2 s`, and transmit with `MSG_NOSIGNAL` so a stalled or restarting display streamer can never hang or kill the GPU host with `SIGPIPE`.
- **GPU Memory Export Requirements (MUST)**: Exportable linear swapchain buffers MUST be allocated with `VkExternalMemoryBufferCreateInfo` (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` plus `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT` when supported), `VkExportMemoryAllocateInfo`, and `VkMemoryDedicatedAllocateInfo` (`buffer = buf_h`), and exported once at swapchain creation via `vkGetMemoryFdKHR`.

All `HPRS` messages begin with an 8-byte common header: `magic = "HPRS" (0x53525048)` (`+0x00`, `bytes[4]`), `msg_type` (`+0x04`, `u16`: `1..5`), and `flags` (or `status` on `PresentAck`) (`+0x06`, `u16`):

#### Message 1: `RegisterSwapchainImage` (`msg_type = 1`, 168 Bytes v1.1 / 152 Bytes Legacy)

Sent once per swapchain slot `0..image_count-1` with `1` (or `2` when `REG_FLAG_HAS_TIMELINE_SEM` is set on `image_index == 0`) ancillary FD(s) via `SCM_RIGHTS` (`[image_mem_fd]` or `[image_mem_fd, timeline_sem_fd]`):

```text
Offset  Size  Field                   Description
+0x00   4 B   magic                   "HPRS" (0x53525048)
+0x04   2 B   msg_type                1 (RegisterSwapchainImage)
+0x06   2 B   flags                   Bitmask (see below)
+0x08   8 B   vm_id_hash              64-bit hash of vm_id for fast lookup
+0x10   64 B  vm_id                   UTF-8 VM identifier, NUL-padded
+0x50   8 B   surface_id              Unique surface/swapchain ID
+0x58   4 B   image_index             Swapchain slot index (0..image_count-1)
+0x5C   4 B   width                   Surface width in pixels
+0x60   4 B   height                  Surface height in pixels
+0x64   4 B   vk_format               VkFormat enum (i32, e.g., 44=B8G8R8A8_UNORM)
+0x68   4 B   drm_fourcc              DRM FourCC (u32, e.g., XR24 / AR24)
+0x6C   4 B   _pad_fourcc             Zero padding (u32)
+0x70   8 B   drm_modifier            DRM format modifier (u64, 0 = linear)
+0x78   4 B   stride                  Plane 0 row stride in bytes (u32)
+0x7C   1 B   plane_count             Number of planes (u8, 1..4; 0 treated as 1)
+0x7D   3 B   _pad_stride             Zero padding (bytes[3])
+0x80   8 B   offset                  Plane 0 byte offset in exported FD (u64)
+0x88   8 B   allocation_size         Total VkDeviceMemory allocation size (u64)
+0x90   4 B   memory_type_index       Host physical Vulkan memoryTypeIndex (u32)
+0x94   4 B   gpu_index               Host physical GPU index (u32)
--- End of Legacy 152-Byte Layout (+0x98) ---
+0x98   16 B  device_uuid             VkPhysicalDeviceIDProperties.deviceUUID
                                      (Present iff REG_FLAG_HAS_DEVICE_UUID set)
```

- **`flags` (`+0x06`, `u16`)**:
  - Bit 0 (`1`): `REG_FLAG_OPAQUE_FD` (FD is Vulkan `OPAQUE_FD`; unset = `DMA_BUF`).
  - Bit 1 (`2`): `REG_FLAG_HAS_TIMELINE_SEM` (2nd `SCM_RIGHTS` FD is exported timeline semaphore).
  - Bit 2 (`4`): `REG_FLAG_MULTI_PLANE` (`plane_count - 1` trailing 16-byte `ExtraPlaneLayout` records follow `+0x98` or `+0xA8`, each `{ +0x00 offset: u64, +0x08 stride: u32, +0x0C _pad: u32 }`).
  - Bit 3 (`8`): `REG_FLAG_HAS_DEVICE_UUID` (message length is `168 B` with 16-byte `device_uuid` at `+0x98`; allows multi-GPU streamers to import onto the exact matching physical GPU).

#### Message 2: `PresentSlot` (`msg_type = 2`, 64 Bytes)

Sent on every presented frame (zero FDs attached unless `PRESENT_FLAG_HAS_SYNC_FD` is set):

```text
Offset  Size  Field                   Description
+0x00   4 B   magic                   "HPRS" (0x53525048)
+0x04   2 B   msg_type                2 (PresentSlot)
+0x06   2 B   flags                   Bitmask (see below)
+0x08   8 B   vm_id_hash              64-bit hash of vm_id
+0x10   8 B   surface_id              Registered surface ID
+0x18   4 B   image_index             Registered swapchain slot index to encode
+0x1C   4 B   reserved                Zero (u32)
+0x20   8 B   wait_timeline_value     Odd timeline value 2*k - 1 signaled by GPU on render done
+0x28   8 B   signal_timeline_value   Even timeline value 2*k signaled by streamer when encode done
+0x30   8 B   present_id              Monotonic frame presentation ID
+0x38   8 B   guest_submit_ns         Monotonic timestamp at present submit (ns)
```

- **GPU-Side Timeline Monotonicity (MUST)**: When using an exported Vulkan timeline semaphore with `DirectZeroCopy`, present `k` (`k >= 1`) uses `wait_timeline_value = 2*k - 1` (odd) and `signal_timeline_value = 2*k` (even). For `k > 1`, the GPU submission that signals `2*k - 1` MUST also wait on the previous frame's `2*(k - 1)` so pipelined Vulkan `2*k - 1` signals can never overtake streamer/CUDA `2*(k - 1)` signals (`VUID-vkQueueSubmit-pSignalSemaphores-03264`).

- **`flags` (`+0x06`, `u16`)**:
  - Bit 0 (`1`): `PRESENT_FLAG_FORCE_IDR` (force encoder keyframe).
  - Bit 1 (`2`): `PRESENT_FLAG_RESIZE_PENDING`.
  - Bit 2 (`4`): `PRESENT_FLAG_HAS_SYNC_FD` (1 `sync_file` fence FD attached via `SCM_RIGHTS`).
  - Bit 3 (`8`): `PRESENT_FLAG_HDR10` (PQ/BT.2020 color pipeline).
  - Bit 4 (`16`): `PRESENT_FLAG_DEMOTE_DESKTOP` (release fullscreen overlay back to desktop compositor).
  - Bit 5 (`32` / `0x0020`): `PRESENT_FLAG_PERSISTENT_DESKTOP` (marks the WDDM 2.x persistent desktop primary scanout surface, canonically registered under `WDDM_DESKTOP_SURFACE_ID = 0xFFFF_0001`).
- **Surface Registration Generation (`reg_generation`) & Restart Recovery (MUST)**:
  - The HPRS display streamer MUST maintain a strictly monotonic `reg_generation` counter per `(vm_id, surface_id)` (or globally) that increments on every `RegisterSwapchainImage` replacement. Encoder/importer threads MUST compare `reg_generation` before sampling a cached GPU import and re-import whenever `reg_generation` advances (preventing stale FD/buffer aliasing across resolution changes or guest reboots).
  - When `helios-host` receives `PresentAck.status == PRESENT_ACK_STATUS_SURFACE_NOT_FOUND (2)` (e.g., after a display streamer restart), it MUST invalidate its cached `direct_exported` state for that swapchain/scanout surface (and for WDDM primary scanout, immediately teardown, re-export via `RegisterSwapchainImage`, and retry `PresentSlot` once).

#### Message 3: `PresentAck` (`msg_type = 3`, 48 Bytes, Streamer -> Host)

```text
Offset  Size  Field                   Description
+0x00   4 B   magic                   "HPRS" (0x53525048)
+0x04   2 B   msg_type                3 (PresentAck)
+0x06   2 B   status                  0=OK, 1=FALLBACK_STAGING, 2=SURFACE_NOT_FOUND
+0x08   8 B   surface_id              Surface ID
+0x10   4 B   image_index             Swapchain slot index
+0x14   4 B   encoder_queue_depth     Pending frames in encoder pipeline
+0x18   8 B   present_id              Echoed present_id
+0x20   8 B   encode_complete_ns      Monotonic encode completion timestamp (ns)
+0x28   4 B   target_refresh_mhz      Target viewer refresh rate (millihertz)
+0x2C   4 B   reserved                Bit 0 (0x01) = CLIENT_VRR active
```

#### Message 4: `UnregisterSurface` (`msg_type = 4`, 24 Bytes)

`+0x00 magic("HPRS", 4B)`, `+0x04 msg_type(u16=4)`, `+0x06 flags(u16=0)`, `+0x08 vm_id_hash(u64)`, `+0x10 surface_id(u64)`.

#### Message 5: `SetCursorHeader` (`msg_type = 5`, 32 Bytes + RGBA Payload)

`+0x00 magic("HPRS", 4B)`, `+0x04 msg_type(u16=5)`, `+0x06 flags(u16; bit 0 = CURSOR_FLAG_VISIBLE)`, `+0x08 vm_id_hash(u64)`, `+0x10 surface_id(u64)`, `+0x18 width(u16, <= 128)`, `+0x1A height(u16, <= 128)`, `+0x1C hotspot_x(u16)`, `+0x1E hotspot_y(u16)`, followed immediately by `width * height * 4` RGBA pixel bytes (maximum `65,536` bytes; `width = height = 0` with `0` RGBA bytes is valid for cursor position/visibility-only updates).

### 6.3 WDDM 2.x Host Scanout/DMA Opcodes (`0x0B00..0x0B08`) & `HIRQ` Eventfd Handshake

Windows guests running the native Helios WDDM 2.x KMD (`helios_kmd.sys`, specified normatively in **RFC-0003**) issue `DOMAIN_WDDM` commands over SHM Queue `0` (`context_id = 0`) and receive hardware-accelerated MSI-X fence/VSync interrupts from the Hyperion VMM (**RFC-0004**) bridged via `HIRQ`:

| Opcode | Name | Sync | Purpose |
| :--- | :--- | :--- | :--- |
| `0x0B00` | `OP_WDDM_CREATE_STANDARD_SURFACE` | Sync | Create VM-wide WDDM primary/staging/shadow surface in `SharedResourceTable` |
| `0x0B01` | `OP_WDDM_PIN_SHARED_SURFACE` | Sync | Pin/verify a shared surface for scanout or paging access |
| `0x0B02` | `OP_WDDM_RELEASE_SHARED_SURFACE` | Async/Sync | Release a WDDM shared surface and reclaim VRAM ledger quota |
| `0x0B03` | `OP_WDDM_SET_SCANOUT_MODE` | Sync | Configure active desktop scanout geometry `(width, height, vk_format)` & HPRS export |
| `0x0B04` | `OP_WDDM_PRESENT_PRIMARY` | Sync | Blit primary surface to `WDDM_DESKTOP_SURFACE_ID (0xFFFF_0001)` (`PRESENT_FLAG_PERSISTENT_DESKTOP`) & update `HostStatusBlock` CL3 |
| `0x0B05` | `OP_WDDM_SUBMIT_DMA_BATCH` | Sync | Execute/complete KMD DMA or paging batch and advance CL3 / `sync_slots[320..383]` fence |
| `0x0B06` | `OP_WDDM_SIGNAL_FENCE` | Sync | Advance KMD engine fence watermark in CL3 / `sync_slots[320..383]` and pulse `helios_fence_efd` |
| `0x0B07` | `OP_WDDM_PREEMPT_ENGINE` | Sync | Preempt pending KMD DMA engine submission |
| `0x0B08` | `OP_WDDM_RESET_ENGINE` | Sync | Reset KMD DMA engine state and reconnect `HIRQ` if VM rebooted |

#### `HIRQ` v1 Interrupt & Doorbell Handshake (`/run/hyperion/<vm_id>.helios-irq.sock`)

- **Transport**: `AF_UNIX`, `SOCK_STREAM` (registered via HTTP `POST /v1/vms/{vm_id}/register` field `irq_sock_path`).
- **Handshake Message (`16 Bytes` + `3` `SCM_RIGHTS` Eventfds)**: Upon `connect()`, the VMM transmits a 16-byte header (`+0x00 magic = "HIRQ" [0x51524948]`, `+0x04 version(u32 = 1)`, `+0x08 fd_count(u32 = 3)`, `+0x0C pad(u32 = 0)`) accompanied by exactly 3 `eventfd` descriptors in order: `[kmd_doorbell_efd, present_doorbell_efd, helios_fence_efd]`.
- **Reboot Inode Reconnect (MUST)**: `helios-host` MUST cache the socket path's `st_ino` at connect time and periodically verify it (and immediately on `OP_WDDM_RESET_ENGINE` / `OP_WDDM_SET_SCANOUT_MODE`). If the inode changes or disappears (VM reboot/restart), the host MUST close the orphaned eventfds and reconnect so MSI-X fence delivery never stalls post-reboot.

---

## 7. Multi-Vendor GPU Portability & HTTP Control Plane

### 7.1 Multi-Vendor Physical GPU Portability Rules (NVIDIA / AMD / Intel)

Helios MUST NOT bake NVIDIA-only assumptions into host execution or guest snapshots. Conforming hosts MUST enforce the following hardware portability invariants across NVIDIA proprietary, AMD RADV/ROCm, and Intel ANV (`i915`/`xe`):

1. **Vendor-Accurate `VkDriverId` Mapping**: Map PCI `vendor_id` accurately (`0x10DE -> 4 [NVIDIA_PROPRIETARY]`, `0x1002 -> 3 [MESA_RADV]`, `0x8086 -> 6 [INTEL_OPEN_SOURCE_MESA]`) rather than hardcoding NVIDIA.
2. **Headless Device Extension Hygiene (MUST)**: The Helios host creates a headless logical `VkDevice` and **MUST NOT** enable `VK_KHR_swapchain`, `VK_KHR_surface`, or any window-system surface extension on the host physical device.
3. **`COHERENT_SHM` `HOST_VISIBLE` Probe (MUST)**: When selecting `coherent_shm_mem_type_index`, the host MUST probe an aligned scratch buffer with `vkGetMemoryHostPointerPropertiesEXT(VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT)` and intersect the returned `memoryTypeBits` with `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT` using the strict preference cascade:
   1. `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (`0x0E`)
   2. `HOST_VISIBLE | HOST_COHERENT` (`0x06`)
   3. `HOST_VISIBLE` (`0x02`)
   > **Rationale / Failure Modes Prevented:** On AMD RADV and Intel ANV, `vkGetMemoryHostPointerPropertiesEXT` can report non-`HOST_VISIBLE` or `DEVICE_LOCAL`-only bits alongside `HOST_VISIBLE` bits; picking a non-`HOST_VISIBLE` type breaks host-side mapped read/write paths.
4. **Imported Host-Pointer Alignment Clamping**: Query `VkPhysicalDeviceExternalMemoryHostPropertiesEXT.minImportedHostPointerAlignment` via `vkGetPhysicalDeviceProperties2`, clamp to `[4096, 65536]`, and ensure `coherent_heap_align` is a power-of-two multiple of it.
5. **Staging Readback Memory Tier Cascade**: For WSI fallback staging buffers, select memory types in strict order:
   1. **Tier 1 (`0x0E`)**: `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
   2. **Tier 2 (`0x0A`)**: `HOST_VISIBLE | HOST_CACHED` (critical on non-LLC Intel iGPUs for 10–30x faster CPU readback; host MUST invoke `vkInvalidateMappedMemoryRanges` before reading)
   3. **Tier 3 (`0x06`)**: `HOST_VISIBLE | HOST_COHERENT`
6. **Unified-Memory iGPU VRAM Quota Accounting (MUST)**: On integrated GPUs (`deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`), system RAM is exposed as `DEVICE_LOCAL | HOST_VISIBLE`. To prevent double-charging system memory against VRAM quotas, an allocation MUST be charged to the VRAM ledger if and only if:
   ```text
   charge_vram = is_device_local && !(is_integrated_gpu && is_host_visible)
   ```
7. **Authentic `subgroupSize` & `deviceUUID`**: Query real `subgroupSize` (32 on NVIDIA, 32/64 on AMD RDNA/GCN, 8/16/32 on Intel) and 16-byte `deviceUUID` from `vkGetPhysicalDeviceProperties2` (`VkPhysicalDeviceSubgroupProperties` + `VkPhysicalDeviceIDProperties`).
8. **Dynamic CUDA Discovery**: Never statically link `libcuda`. Load `libcuda.so.1` dynamically only when `vendor_id == 0x10DE`; set `cuda_available = true` and advertise `FEAT_CUDA_PROXY` only when dynamic initialization succeeds.

### 7.2 HTTP/1.1 Operator Control Plane (`:9454`)

The Helios host exposes a lightweight HTTP/1.1 JSON control plane (default TCP port `9454`) for VM orchestration, telemetry, and dynamic VRAM policy updates.

#### Transport & Security Constraints

- **Maximum Request Size**: `64 KiB` (`65,536` bytes) total headers + body. Requests exceeding `64 KiB` MUST be rejected immediately with **HTTP `413 Payload Too Large`**.
- **Mutating-Method Authentication & Secret Env Precedence**: The host loads its HTTP control secret from `HELIOS_SECRET`, falling back to `HELIOS_AUTH_SECRET` when `HELIOS_SECRET` is unset (allowing unified secret provisioning with the stream HMAC secret in Section 3.4). When a control secret is configured (non-empty), **all** mutating HTTP methods (`POST`, `DELETE`, `PUT` — including `/v1/vms/{vm_id}/register`, `/v1/vms/{vm_id}/vram-policy`, `/v1/vms/{vm_id}/debug-trace`, `DELETE /v1/vms/{vm_id}`, and `POST /v1/diag/active-probe`) MUST include header `X-Helios-Secret: <secret>`, verified in **constant time**; missing or invalid secrets MUST receive **HTTP `401 Unauthorized`**. Read-only `GET` endpoints (`/v1/health`, `/v1/gpus`, `/v1/vms`, `/v1/vms/{vm_id}/shm-diag`, `/v1/vms/{vm_id}/debug-trace`, `/v1/diag/gpu-caps`) remain accessible without the secret for zero-PII monitoring.
- **Registry Limits**: Maximum `256` concurrently registered VMs (`MAX_REGISTERED_VMS = 256`); `vm_id` MUST consist strictly of safe identifier characters (rejecting path traversal or control bytes with **HTTP `400 Bad Request`**).

#### Canonical Endpoints & JSON Schemas

| Method & Path | Status | Auth | Request Body (JSON) | Response Body (JSON) |
| :--- | :--- | :--- | :--- | :--- |
| `GET /v1/health` | `200` | Read-only | *(none)* | `{"status":"ok","gpu_count":N,"active_vms":M,"sandbox_mode":"...","cuda_available":bool}` |
| `GET /v1/gpus` | `200` | Read-only | *(none)* | Array of `{"gpu_index":u32,"pci_bus":null\|str,"device_name":str,"vendor":str,"vendor_id":u32,"device_id":u32,"api_version":u32,"vram_bytes":u64,"supports_external_memory_host":bool,"supports_robustness2":bool,"supports_device_fault":bool,"bda_allowed":bool}` |
| `GET /v1/vms` | `200` | Read-only | *(none)* | Array of VM records (see `POST /v1/vms/{vm_id}/register` response) |
| `POST /v1/vms/{vm_id}/register` | `200` / `400` | `X-Helios-Secret` | `{"shm_path":str,"shm_size_mib":u64,"queues"\|"queue_count":1..64 (default 48),"gpu_index":0..64,"vsock_cid":u32,"vram_hard_mb"\|"vram_hard_mib":u64,"vram_soft_mb"\|"vram_soft_mib":u64,"drr_weight":1..16,"wddm_mode":bool,"irq_sock_path":str\|null}` | `{"vm_id":str,"shm_path":str,"shm_size_mib":u64,"vsock_cid":u32\|null,"gpu_index":u32,"mode":str,"wddm_mode":bool,"irq_sock_path":str\|null,"pid":i64,"vram_used_bytes":u64,"vram_soft_limit_bytes":u64,"vram_hard_limit_bytes":u64,"pressure_level":0..2,"shaders_created":u64,"pipelines_created":u64,"draws_executed":u64,"dispatches_executed":u64,"copies_executed":u64,"gpu_readbacks_executed":u64,"queue_submits":u64,"wddm_presents_executed":u64,"active_contexts":u64,"max_contexts":u64,"context_cap_rejections":u64,"faulted_queues_mask":u64}` |
| `GET /v1/vms/{vm_id}/shm-diag` | `200` / `404` | Read-only | *(none)* | `{"vm_id":str,"now_monotonic_ms":i64,"host_state":u32,"guest_state":u32,"queue_count":u32,"session_epoch":u64,"active_features":u64,"faulted_queues_mask":u64,"active_contexts":u64,"max_contexts":u64,"context_cap_rejections":u64,"status_block":{...12 fields...},"queues":[{"queue_id":u32,"cmd_head":u64,"cmd_tail":u64,"cmd_pending_bytes":u64,"produced_cmd_seq":u64,"consumed_cmd_seq":u64,"comp_head":u64,"comp_tail":u64,"comp_pending_bytes":u64,"produced_comp_seq":u64,"consumed_comp_seq":u64}]}` |
| `POST /v1/vms/{vm_id}/vram-policy` | `200` / `400` / `404` | `X-Helios-Secret` | `{"vram_hard_mb"\|"hard_limit_mib":u64(>0),"vram_soft_mb"\|"soft_limit_mib":u64}` | `{"vm_id":str,"used_bytes":u64,"soft_limit_bytes":u64,"hard_limit_bytes":u64,"pressure_level":0..2}` |
| `POST /v1/vms/{vm_id}/debug-trace` | `200` / `400` | `X-Helios-Secret` | `{"enabled":bool (default true),"ttl_sec":u32}` *(clamped to `[60, 7200]`; `0`/omitted -> `1800`)* | `{"vm_id_registered":bool,"enabled":bool,"ttl_sec":u32,"remaining_sec":u64,"entries_count":u32}` |
| `GET /v1/vms/{vm_id}/debug-trace` | `200` / `400` | Read-only | *(none)* | `{"enabled":bool,"remaining_sec":u64,"entries":[{"ts_ms":u64,"opcode":u16,"code":i32,"counter":u64}]}` *(max `256` entries, chronological order)* |
| `DELETE /v1/vms/{vm_id}` | `200` / `404` | `X-Helios-Secret` | *(none)* | `{"deleted":"<vm_id>"}` *(also destroys any debug-trace state for `vm_id`)* |
| `GET /v1/diag/gpu-caps` | `200` | Read-only | *(none)* | `{"status":"ok","proto_ver":u32,"version":str,"gpu_count":u64,"gpus":[{"gpu_pseudo":"gpu-00","vendor":"nvidia"\|"amd"\|"intel"\|"cpu"\|"other","api_version_str":"1.3.x","vram_total_mb":u64,"vram_free_mb":u64,"ext_mem_host":bool,"robustness2":bool,"bda_allowed":bool}],"seccomp_mode":0..2,"af_vsock_ok":bool,"active_vms":u64}` |
| `POST /v1/diag/active-probe` | `200` | `X-Helios-Secret` | *(empty or `{}`)* | `{"ok":bool,"vk_ok":bool,"vram_delta_bytes":u64,"cas_ok":bool,"gpu_count":u64,"duration_ms":u64}` |

### 7.3 Zero-PII Diagnostics, Atomic Daemon-Meta Heartbeat & Bounded Debug-Trace Contract

To support non-disruptive fleet diagnostics without host `/proc` sharing, `docker.sock` access, or PII exposure:

1. **Atomic Shared-Volume Heartbeat (`/run/helios/daemon-meta.json`)**:
   - The host daemon MUST write `/run/helios/daemon-meta.json` at startup and refresh it every `10` seconds via write-to-temp (`daemon-meta.json.tmp`) followed by atomic `rename(2)` so peer containers never observe partial JSON.
   - Schema (strictly Zero-PII — NO hostnames, VM names, GPU UUIDs, or PCI BDFs):
     `{"daemon":"helios-host","proto_ver":1,"version":"...","netns_inode":u64,"pidns_inode":u64,"fd_count":u64,"gpus":u64,"vms":u64,"ts_unix":u64}`.
   - Peer orchestrators compare `netns_inode` and `pidns_inode` (parsed from `/proc/self/ns/{net,pid}`) and check heartbeat freshness (`ts_unix <= now_unix && now_unix - ts_unix <= 30`) to detect `service:backend` namespace orphans without sibling `/proc` mounts.
2. **Bounded Per-VM Debug-Trace Ring (`POST/GET /v1/vms/{vm_id}/debug-trace`)**:
   - Each armed `vm_id` allocates at most a fixed `256`-entry circular buffer of Zero-PII numeric structs (`{ts_ms, opcode, code, counter}`); disabling or unregistering `vm_id` clears the buffer immediately (`0` entries when off).
   - TTL MUST be clamped monotonically to `[60, 7200]` seconds (`0` -> default `1800` seconds) against `CLOCK_MONOTONIC`; once expired, the host self-disables and zeroes the ring independently of the control plane. Debug-trace mode MUST NEVER enable `VK_LAYER_KHRONOS_validation` on live sessions.
3. **Isolated Non-Destructive Active Probe (`POST /v1/diag/active-probe`)**:
   - MUST execute exclusively against an isolated ephemeral SPIR-V CAS instance and the synthetic VM identifier `"__diag_ephemeral__"` (`soft_limit = 8 MiB`, `hard_limit = 16 MiB`, `overcommit_allowed = false`), NEVER mutating or evicting live VMs.
   - MUST verify Vulkan GPU enumeration (`vk_ok`), isolated SPIR-V BLAKE3 CAS validation (`cas_ok`), and VRAM ledger reserve+release+unregister hygiene asserting `vram_delta_bytes == 0` (`ok == (vk_ok && cas_ok && reserve_ok && vram_delta_bytes == 0)`).

---

## 8. Protocol Conformance & Interoperability Test Matrix

An independent guest, broker, host, or display-streamer implementation MUST pass every conformance check below to claim RFC-0002 v1.0 compliance:

| ID | Subsystem | Mandatory Verification Criteria |
| :--- | :--- | :--- |
| **C1** | SHM Geometry & Handshake | Superblock (`"HLOS"`, `0x00010000`), `HostStatusBlock` (`0x1000`), `QueueTable` (`0x2000`, stride `512 B`), non-zero `session_epoch`, `INIT -> READY -> ACTIVE` Release/Acquire handshake, and host-restart epoch bump detection. |
| **C2** | SPSC Ring Wrap & TOCTOU | Packets spanning ring wrap emit 8-byte `OP_NOP_PAD (0x0000)` sentinel and resume at offset `0`; consumer copies header before validation, rejects `FLAG_COMPRESSED` on SHM, and rejects `used > cap`. |
| **C3** | `BulkArena` & H2G Spill | Payloads exceeding `comp_tx.max_inline_packet_bytes - 32` spill to H2G `BulkArena` (not checked against `cmd_rx`); wrap-linearized slices verify 64B alignment, `arena_epoch`, `flags == 0`, and non-underflowing FIFO tail advance. |
| **C4** | `COHERENT_SHM` Security | `OP_VK_REGISTER_SHM_MEMORY` rejects `offset < coherent_heap_offset`, `size == 0`, `offset + size > total_shm_size`, and misaligned host pointers; does NOT zero-fill imported `COHERENT_SHM` bytes while zero-filling `HostShadow` `HOST_VISIBLE` allocations. |
| **C5** | Guest Broker Leases | Linux `SCM_RIGHTS` + Windows Named Pipe deliver 32B `"HLBR"` reply; 16B `"HLBC"` `ACQUIRE`/`RELEASE` manages 8 MiB sub-slabs; client crash triggers `OP_CTRL_DESTROY_CONTEXT` on each leased queue with `context_id = 0xFFFFFFFFFFFFFFFF` or queue quarantine. |
| **C6** | Stream Auth & Framing | Rejects frames `> 16 KiB` pre-auth, `OP_NOP_PAD`, `FLAG_BULK_REF`, `Viewer (2)`, expired tickets (`now_unix_s >= expires_unix_s`), non-`0x00010000` versions, bad HMACs, and replayed JTIs; guest stream clients decode `FLAG_COMPRESSED` LZ4 replies up to `64 MiB`. |
| **C7** | Vulkan Sync & Non-Blocking | Unmet timeline-semaphore waits in `OP_VK_QUEUE_SUBMIT2` defer unconditionally regardless of hardware queue count and resume when signaled; fence/semaphore/query waits are bounded to `<= 25 ms`; `vkGetQueryPoolResults` strips `WAIT_BIT`; `vkCmdWaitEvents` attaches a global L2 barrier. |
| **C8** | `HostShadow` Coherency | 256-byte dirty-block readback preserves concurrent unflushed CPU writes (`preserve_cpu_dirty`), forces merge gap `0` when GPU readbacks are pending, and clears OS write-watch bits only on fully covered 4 KiB pages. |
| **C9** | `HCMD` Stream & Compute/Gfx | `"HCMD"` v1 16B header + 8B-aligned records splice secondary CBs cleanly, execute real compute/graphics shaders with `"GPIP"` state, dynamic UBO offsets, depth-only render passes, and authentic hardware memory requirements. |
| **C10** | CUDA Proxy & Tags | All 40 `OP_CUDA_*` opcodes (`0x0A01..0x0A28`) emit exact 1-byte tags `0..8`, enforce `ParamInfo` caching & `cuModuleUnload` eviction, pipeline async launches/copies, execute single-copy BulkArena HtoD/DtoH, and return `CUDA_ERROR_NO_DEVICE (100)` on non-NVIDIA hosts. |
| **C11** | WSI, `HPRS` & WDDM/`HIRQ` | `/run/helios/present.sock` (`SOCK_SEQPACKET`, `0660`, `SO_PEERCRED`) completes 168B `RegisterSwapchainImage` (`SCM_RIGHTS` FD + `device_uuid`, monotonic `reg_generation`) -> 64B `PresentSlot` (`wait = 2*k - 1`, `signal = 2*k`, `PRESENT_FLAG_PERSISTENT_DESKTOP = 32` for `WDDM_DESKTOP_SURFACE_ID = 0xFFFF_0001`) -> 48B `PresentAck` (re-exporting on `SURFACE_NOT_FOUND`); `OP_WSI_CREATE_SWAPCHAIN` always emits `direct_present_capable(u8)`; `OP_WSI_PRESENT` gates HPRS strictly on `req.mode == DirectZeroCopy (0)` and advances `sync_slots[acquire_slot]` by `+2` across all modes; `OP_WDDM_*` (`0x0B00..0x0B08`) updates CL3 / `sync_slots[320..383]` and bridges `HIRQ` v1 (`AF_UNIX SOCK_STREAM`, 3 eventfds) with inode-based reboot reconnect. |
| **C12** | Multi-Vendor, Context Caps, HTTP `:9454` & Diag | Enforces `MAX_VM_CONTEXTS = 512`, `owner_group_id = queue_id + 1`, Q0 delegated queue reclamation & edge-triggered boot-session reset; headless host never enables swapchain extensions, selects `HOST_VISIBLE` `COHERENT_SHM` via `vkGetMemoryHostPointerPropertiesEXT`, applies iGPU unified-memory quota rule, enforces `64 KiB` HTTP cap (`413`) and constant-time `X-Helios-Secret` (`HELIOS_SECRET` -> `HELIOS_AUTH_SECRET` fallback, `401`), exposes `queues` up to `64` / `faulted_queues_mask` / `active_contexts` / `max_contexts` / `context_cap_rejections`, publishes atomic `/run/helios/daemon-meta.json`, clamps `/v1/vms/{vm_id}/debug-trace` TTL to `[60, 7200]` (`256`-entry ring), and passes `/v1/diag/gpu-caps` & `/v1/diag/active-probe` (`__diag_ephemeral__`, `vram_delta_bytes == 0`). |
