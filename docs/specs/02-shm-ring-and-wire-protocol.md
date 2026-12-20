# Helios Specification 02: Shared-Memory Ring, Bulk Arena & Wire Protocol

- **Status:** Draft for Phase 1 Architecture Sign-Off
- **Owner:** Lead Systems & Transport Architect (`arch-transport`)
- **Crates Covered:** `helios-shm`, `helios-proto`
- **Cross-References:**
  - [Spec 01 — System Architecture & Venus Comparison](./01-architecture-and-venus-comparison.md)
  - [Spec 03 — Async Vulkan 1.3 & Zero-Copy Memory](./03-async-vulkan-and-zero-copy-memory.md)
  - [Spec 04 — WSI, Windows DirectX & Zero-Copy Present](./04-wsi-windows-dx-and-zero-copy-present.md)
  - [Spec 05 — Host Scheduler, Security & Implementation Roadmap](./05-host-scheduler-security-and-roadmap.md)

---

## 1. Design Principles & Wire-Level Invariants

The Helios transport layer is engineered around six strict invariants:

1. **Zero-Syscall, Zero-VMEXIT Hot Path:** On active workloads over shared memory (`ivshmem-plain` or `vhost-user`), guest-to-host command submission and host-to-guest completion delivery execute purely in user space via cache-line-isolated `Acquire`/`Release` atomics — achieving **< 2 µs** submission latency while dropping to **0.0% idle CPU** via adaptive spin-then-sleep doorbells.
2. **Cache-Line Isolation (Zero False Sharing):** Every producer-owned atomic cursor (`head`, `produced_seq`, `prod_state`) and consumer-owned atomic cursor (`tail`, `consumed_seq`, `cons_state`) occupies its own dedicated **64-byte cache line** (`#[repr(C, align(64))]`), eliminating MESI cache-line ping-pong between guest vCPUs and host worker threads.
3. **Strict Copy-Before-Validate (TOCTOU / Double-Fetch Immunity):** Shared memory is an **untrusted adversarial boundary**. The host NEVER parses, validates, or dereferences packet fields directly in SHM. Every header, inline body, and Bulk Arena slice is copied once via volatile/unaliased byte copy into host-private memory before ANY length, offset, opcode, handle, or SPIR-V validation occurs.
4. **Per-Thread Ring Striping (No Global Mutex):** A VM SHM region provisions `N` independent SPSC queue pairs (`1 <= N <= 64`, default `min(vcpus, 8)`). Multi-threaded guest applications (DXVK, VKD3D-Proton, parallel command builders) stripe across queues with zero cross-thread lock contention.
5. **Identical Wire Framing Across All Transports:** The exact same 32-byte `HeliosPacketHeader` and binary payload encoding operate unmodified over `ivshmem-plain` / `vhost-user` SHM, `AF_VSOCK`, and `TCP + TLS 1.3` — guaranteeing seamless automatic fallback (`SHM -> AF_VSOCK -> TCP+TLS`) with zero protocol divergence.
6. **Little-Endian Canonical Layout:** All `#[repr(C)]` SHM structures and wire integers are strictly **little-endian** (`x86_64` and `aarch64` LE). No implicit compiler padding is permitted; every reserved/padding byte is explicitly declared and zero-initialized.

---

## 2. Shared-Memory Region Layout

### 2.1 Global Constants & Feature Flags

```rust
pub const HELIOS_SHM_MAGIC: [u8; 4] = *b"HLOS"; // 0x534F_4C48 LE
pub const HELIOS_PROTO_MAJOR: u16 = 1;
pub const HELIOS_PROTO_MINOR: u16 = 0;
pub const HELIOS_PROTO_VERSION: u32 = ((HELIOS_PROTO_MAJOR as u32) << 16) | (HELIOS_PROTO_MINOR as u32); // 0x0001_0000

pub const CACHE_LINE_SIZE: usize = 64;
pub const PAGE_SIZE: usize = 4096;
pub const HUGE_PAGE_SIZE: usize = 2 * 1024 * 1024; // 2 MiB
pub const MAX_QUEUES: u32 = 64;
pub const MIN_RING_CAPACITY: u64 = 64 * 1024;      // 64 KiB (power of two)
pub const DEFAULT_CMD_RING_CAP: u64 = 2 * 1024 * 1024;  // 2 MiB
pub const DEFAULT_COMP_RING_CAP: u64 = 256 * 1024;      // 256 KiB
pub const MAX_INLINE_PACKET_CAP: u32 = 256 * 1024;      // 256 KiB (also <= cmd_ring_cap / 4)
pub const MAX_STREAM_PACKET_LEN: u32 = 16 * 1024 * 1024; // 16 MiB over AF_VSOCK / TCP+TLS
pub const SYNC_SLOT_COUNT: usize = 480;

// Feature negotiation bitmask (u64)
pub const FEAT_COHERENT_SHM: u64      = 1 << 0; // VK_EXT_external_memory_host coherent heap enabled
pub const FEAT_MULTI_QUEUE: u64       = 1 << 1; // N > 1 SPSC striped queue pairs
pub const FEAT_DOORBELL_EVENTFD: u64  = 1 << 2; // eventfd / ivshmem-doorbell MSI-X wakeups
pub const FEAT_ZERO_COPY_PRESENT: u64 = 1 << 3; // Direct VkImage + timeline sem -> encoder
pub const FEAT_VRAM_PRESSURE: u64     = 1 << 4; // Async VramPressureEvent + HostStatusBlock mirror
pub const FEAT_TIMELINE_SLOTS: u64    = 1 << 5; // Lock-free HostStatusBlock sync_slots[480]
pub const FEAT_CUDA_PROXY: u64        = 1 << 6; // Shared SHM/ledger CUDA proxy opcodes
pub const FEAT_BULK_ARENA: u64        = 1 << 7; // Per-queue G2H/H2G circular bulk data arenas
```

### 2.2 Top-Level SHM Memory Map

The SHM region (minimum **64 MiB**, default **256 MiB**, maximum **4 GiB**; Infinibay operator policy `64..=1024 MiB` power-of-two via `ivshmem-plain` PCI BAR2 / `memory-backend-file`) is partitioned into six non-overlapping, page-aligned regions:

| Region | Offset | Size (256 MiB Default, `N = 4`) | Alignment | Owner / Access |
| :--- | :--- | :--- | :--- | :--- |
| **1. `ShmSuperblock`** | `0x0000_0000` | `4 KiB` (`0x1000`) | 4 KiB | Host geometry + split Host/Guest handshake CLs |
| **2. `HostStatusBlock`** | `0x0000_1000` | `4 KiB` (`0x1000`) | 4 KiB | **Host-written mirror**, Guest read-only telemetry & 480 fast sync slots |
| **3. `QueuePairControl[N]`** | `0x0000_2000` | `align_up_4K(N × 512 B)` (`4 KiB` for `N <= 8`) | 4 KiB (64 B per CL) | Split Producer/Consumer 64 B cache lines per queue |
| **4. Ring Byte Buffers** | `rings_offset` (`0x0000_3000`) | `N × (2 MiB + 256 KiB)` = `9 MiB` | 4 KiB | `N` Cmd Rings (G→H) + `N` Comp Rings (H→G) |
| **5. Bulk Data Arena** | `bulk_arena_offset` (`0x00A0_0000`, 2 MiB aligned) | `20 KiB` header (`0x5000`) + `N × 4 MiB` = `16 MiB + 20 KiB` (`0x0100_5000`) | 2 MiB (min 4 KiB) | Per-queue SPSC `G2H` (3 MiB) + `H2G` (1 MiB) circular arenas |
| **6. `COHERENT_SHM` Heap** | `coherent_heap_offset` (`0x01C0_0000`, 2 MiB aligned) | Remainder of SHM (`228 MiB` in 256 MiB default; `36 MiB` at 64 MiB min; up to `3.97 GiB` at 4 GiB max) | `max(2 MiB, host_min_import_align)` (min 4 KiB) | Guest `vkMapMemory` slabs directly imported via `VK_EXT_external_memory_host` (Spec 03) |

> **Host Authority Invariant:** The host caches its own private copy of all geometry offsets and sizes (`rings_offset`, `cmd_ring_capacity`, `bulk_arena_offset`, `coherent_heap_offset`, etc.) in host-private memory at SHM initialization time and **never re-reads geometry fields from SHM** after initialization. A malicious guest overwriting `ShmSuperblock` geometry fields cannot cause out-of-bounds host memory accesses.

---

## 3. Exact `#[repr(C)]` Byte Layouts

### 3.1 `ShmSuperblock` (`0x0000..0x1000`, 4096 bytes)

| Offset | Size | Type | Field | Access | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CL 0** | | | **Identity & Table Offsets (Immutable after `READY`)** | | |
| `0x0000` | 4 | `[u8; 4]` | `magic` | H→G | Must equal `*b"HLOS"` |
| `0x0004` | 4 | `u32` | `version` | H→G | `(major << 16) \| minor` (`0x0001_0000`) |
| `0x0008` | 8 | `u64` | `total_shm_size` | H→G | Total SHM region size in bytes (multiple of 4096) |
| `0x0010` | 8 | `u64` | `host_features` | H→G | `FEAT_*` bitmask offered by `helios-host` |
| `0x0018` | 4 | `u32` | `queue_count` | H→G | Number of provisioned SPSC queue pairs (`1..=64`) |
| `0x001C` | 4 | `u32` | `queue_ctrl_stride` | H→G | Bytes per `QueuePairControl` (`512`) |
| `0x0020` | 8 | `u64` | `status_block_offset` | H→G | Offset of `HostStatusBlock` (`0x1000`) |
| `0x0028` | 8 | `u64` | `status_block_size` | H→G | Size of `HostStatusBlock` (`0x1000`) |
| `0x0030` | 8 | `u64` | `queue_table_offset` | H→G | Offset of `QueuePairControl[0]` (`0x2000`) |
| `0x0038` | 8 | `u64` | `queue_table_size` | H→G | `align_up_4096(queue_count * 512)` |
| **CL 1** | | | **Data Region Geometry (Immutable after `READY`)** | | |
| `0x0040` | 8 | `u64` | `rings_offset` | H→G | Start offset of ring byte buffers (4 KiB aligned) |
| `0x0048` | 8 | `u64` | `rings_size` | H→G | Combined byte size of all ring buffers |
| `0x0050` | 8 | `u64` | `bulk_arena_offset` | H→G | Offset of `BulkArenaHeader` (0 if disabled) |
| `0x0058` | 8 | `u64` | `bulk_arena_size` | H→G | Total Bulk Arena region size including 20 KiB (`0x5000`) `BulkArenaHeader` |
| `0x0060` | 8 | `u64` | `coherent_heap_offset` | H→G | Offset of `COHERENT_SHM` heap (aligned to `coherent_heap_align`) |
| `0x0068` | 8 | `u64` | `coherent_heap_size` | H→G | Size of `COHERENT_SHM` heap (0 if `VK_EXT_external_memory_host` unavailable) |
| `0x0070` | 4 | `u32` | `coherent_heap_align` | H→G | Required slab alignment (`max(4096, minImportedHostPointerAlignment)`) |
| `0x0074` | 4 | `u32` | `max_inline_packet_bytes` | H→G | Max single inline packet bytes in CmdRing (`<= min(cmd_cap/4, 256 KiB)`) |
| `0x0078` | 8 | `u64` | `session_epoch` | H→G | Monotonic host session epoch; changes on host restart/reset |
| **CL 2** | | | **Host Handshake Atomics (Host-Written)** | | |
| `0x0080` | 4 | `AtomicU32` | `host_state` | H→G | `0=INIT`, `1=READY`, `2=ACTIVE`, `3=RESETTING`, `4=SHUTDOWN`, `5=FAULTED` |
| `0x0084` | 4 | `AtomicU32` | `host_doorbell_mode` | H→G | `0=SPIN_POLL`, `1=EVENTFD`, `2=IVSHMEM_MSIX`, `3=FUTEX` |
| `0x0088` | 8 | `AtomicU64` | `active_features` | H→G | Negotiated `host_features & guest_features` (set before `ACTIVE`) |
| `0x0090` | 8 | `AtomicU64` | `host_spin_budget_ns` | H→G | Recommended adaptive spin window (default `50_000` ns) |
| `0x0098` | 40 | `[u8; 40]` | `_pad_host_handshake` | — | Zeroed |
| **CL 3** | | | **Guest Handshake Atomics (Guest-Written)** | | |
| `0x00C0` | 4 | `AtomicU32` | `guest_state` | G→H | `0=DETACHED`, `1=NEGOTIATING`, `2=ACTIVE`, `3=DETACHING` |
| `0x00C4` | 4 | `AtomicU32` | `guest_requested_queues` | G→H | Queues desired by guest (`1..=queue_count`) |
| `0x00C8` | 8 | `AtomicU64` | `guest_features` | G→H | `FEAT_*` bitmask requested by guest |
| `0x00D0` | 8 | `AtomicU64` | `guest_pid_hash` | G→H | Diagnostic guest process identifier |
| `0x00D8` | 4 | `AtomicU32` | `guest_os_kind` | G→H | `0=UNKNOWN`, `1=LINUX`, `2=WINDOWS` |
| `0x00DC` | 36 | `[u8; 36]` | `_pad_guest_handshake` | — | Zeroed |
| **Tail** | | | | | |
| `0x0100` | 3840 | `[u8; 3840]` | `_reserved_superblock` | — | Zeroed (reserved for v1.x) |

**Handshake State Machine (Strict Memory Ordering):**
1. Host initializes `ShmSuperblock`, `HostStatusBlock`, `QueuePairControl[0..N]`, and `BulkArenaHeader`, zeros all ring cursors, and executes `host_state.store(STATE_READY, Ordering::Release)`.
2. Guest maps SHM, loads `host_state.load(Ordering::Acquire)` until `STATE_READY`, verifies `magic == *b"HLOS"` and `version >> 16 == 1`, writes `guest_features`, `guest_requested_queues`, `guest_os_kind`, and executes `guest_state.store(GUEST_NEGOTIATING, Ordering::Release)` (plus rings control doorbell if configured).
3. Host observes `guest_state.load(Ordering::Acquire) == GUEST_NEGOTIATING`, copies `guest_features` and `guest_requested_queues` into private locals, computes `active = host_features & local_guest_features`, stores `active_features.store(active, Ordering::Relaxed)`, and publishes `host_state.store(STATE_ACTIVE, Ordering::Release)`.
4. Guest observes `host_state.load(Ordering::Acquire) == STATE_ACTIVE`, reads `active_features`, stores `guest_state.store(GUEST_ACTIVE, Ordering::Release)`, and sends `OP_CTRL_AUTH_HELLO` on Queue `0` with `FLAG_SYNC_REPLY` (or establishes session over control socket/ticket per Spec 05).

---

### 3.2 `HostStatusBlock` (`0x1000..0x2000`, 4096 bytes — Host-Written Mirror)

`HostStatusBlock` provides **zero-RTT, lock-free Host→Guest visibility** for session health, deferred async errors, VRAM pressure, present pacing, and fast fence/timeline semaphore completion checks.

> **Security Invariant:** `helios-host` treats `HostStatusBlock` as **write-only** from the host's perspective. All authoritative values (VRAM ledger, error latches, fence/timeline states) live in host-private memory and are strictly mirrored outward into `HostStatusBlock` with `Ordering::Release`. A malicious guest writing to `HostStatusBlock` can only corrupt its own view, never host state.

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| **CL 0** | | | **Session Health & Deferred Async Error Latch** | |
| `0x0000` | 8 | `AtomicU64` | `host_heartbeat_ns` | Monotonic host timestamp (ns), refreshed every ≤ 250 ms |
| `0x0008` | 4 | `AtomicU32` | `sticky_device_lost` | `0` = healthy; `1` = `VK_ERROR_DEVICE_LOST` latched (Spec 03 & 05) |
| `0x000C` | 4 | `AtomicI32` | `first_async_error_vk_result` | First non-zero `VkResult` returned by a fire-and-forget command |
| `0x0010` | 8 | `AtomicU64` | `first_async_error_seq` | `seq_id` of the first failing async command |
| `0x0018` | 4 | `AtomicU32` | `first_async_error_queue_op` | `((queue_id as u32) << 16) \| (opcode as u32)` |
| `0x001C` | 4 | `AtomicU32` | `async_error_count` | Monotonic count of async errors in this session |
| `0x0020` | 32 | `[u8; 32]` | `_pad_health` | Zeroed |
| **CL 1** | | | **VRAM Telemetry & Pressure (`helios-vram-ledger`)** | |
| `0x0040` | 8 | `AtomicU64` | `vram_used_bytes` | Live unified Vulkan + CUDA VRAM bytes charged to this VM |
| `0x0048` | 8 | `AtomicU64` | `vram_soft_limit_bytes` | Elastic soft budget (bytes) |
| `0x0050` | 8 | `AtomicU64` | `vram_hard_limit_bytes` | Hard allocation ceiling (bytes) |
| `0x0058` | 4 | `AtomicU32` | `vram_pressure_level` | Canonical 3-level `VramPressureLevel`: `0=Normal`, `1=Elevated`, `2=Critical` |
| `0x005C` | 4 | `AtomicU32` | `_pad_vram_align` | Zeroed |
| `0x0060` | 8 | `AtomicU64` | `vram_pressure_seq` | Incremented on every pressure transition / `VramPressureEvent` |
| `0x0068` | 24 | `[u8; 24]` | `_pad_vram` | Zeroed |
| **CL 2** | | | **Present Pacing & VRR Feedback (Spec 04)** | |
| `0x0080` | 8 | `AtomicU64` | `last_present_complete_id` | Most recent frame ID completed by encoder/display |
| `0x0088` | 8 | `AtomicU64` | `last_present_timestamp_ns` | Host monotonic completion timestamp (ns) |
| `0x0090` | 4 | `AtomicU32` | `encoder_queue_depth` | Frames currently queued in hardware/software encoder |
| `0x0094` | 4 | `AtomicU32` | `target_refresh_mhz` | Client target refresh in millihertz (e.g. `60_000`, `144_000`) |
| `0x0098` | 4 | `AtomicU32` | `last_encode_us` | Most recent hardware/software frame encode duration (µs) |
| `0x009C` | 4 | `AtomicU32` | `pacing_flags` | Bit 0: `client_vrr_enabled`; Bits 1..2: `active_mode`; Bits 3..4: `swapchain_status`; Bit 5: `encoder_overloaded`; Bit 6: `display_disconnected` (matching Spec 04 §5.1) |
| `0x00A0` | 8 | `AtomicI64` | `pacing_phase_offset_ns` | Signed phase offset relative to client VSync/VRR cadence (ns) |
| `0x00A8` | 24 | `[u8; 24]` | `_pad_present` | Zeroed |
| **CL 3** | | | **Reserved** | |
| `0x00C0` | 64 | `[u8; 64]` | `_reserved_telemetry` | Zeroed |
| **CL 4..63** | | | **Fast Fence / Timeline Semaphore / Swapchain Present Completion Slots** | |
| `0x0100` | 3840 | `[AtomicU64; 480]` | `sync_slots` | Slot `0..480`: monotonic `fence_epoch: u64` for `VkFence` (guest increments expected `target_epoch` on each submit & passes it on wire; host stores `target_epoch` on signal — eliminates async `vkResetFences` ABA stale-signal race!), 64-bit timeline `VkSemaphore` value, or per-swapchain `present_id` for `vkWaitForPresentKHR`. Enables ~15 ns zero-RTT polls (Spec 03 & 04). |

---

### 3.3 `QueuePairControl` (`0x2000 + q * 512`, 512 bytes = 8 cache lines per queue)

```rust
#[repr(C, align(64))]
pub struct QueuePairControl {
    // CL 0 (0x000..0x040): Immutable Geometry (Host-written before STATE_READY)
    pub queue_id: u32,                // 0x000
    pub queue_role: u32,              // 0x004: 0=GENERAL, 1=TRANSFER, 2=CONTROL
    pub cmd_ring_offset: u64,         // 0x008: 4 KiB aligned offset from SHM base
    pub cmd_ring_capacity: u64,       // 0x010: power of two >= 65536
    pub comp_ring_offset: u64,        // 0x018: 4 KiB aligned offset from SHM base
    pub comp_ring_capacity: u64,      // 0x020: power of two >= 65536
    pub host_doorbell_vector: u32,    // 0x028: G->H kick vector / eventfd slot
    pub guest_doorbell_vector: u32,   // 0x02C: H->G wake vector / eventfd slot
    pub _pad_geom: [u8; 16],          // 0x030..0x040

    // CL 1 (0x040..0x080): Command Ring Producer (Guest-Written, Host-Read)
    pub cmd_head: AtomicU64,          // 0x040: monotonic byte write cursor
    pub produced_cmd_seq: AtomicU64,  // 0x048: highest seq_id written to CmdRing
    pub cmd_prod_state: AtomicU32,    // 0x050: 0=ACTIVE, 1=WAITING_FOR_SPACE (also direct futex word!)
    pub _pad_cmd_prod: [u8; 44],      // 0x054..0x080

    // CL 2 (0x080..0x0C0): Command Ring Consumer (Host-Written, Guest-Read)
    pub cmd_tail: AtomicU64,          // 0x080: monotonic byte read cursor
    pub consumed_cmd_seq: AtomicU64,  // 0x088: highest seq_id decoded & dispatched by host
    pub cmd_cons_state: AtomicU32,    // 0x090: 0=POLLING, 1=SLEEPING (also direct futex word!)
    pub _reserved_cmd_cons: u32,      // 0x094: reserved (zeroed)
    pub _pad_cmd_cons: [u8; 40],      // 0x098..0x0C0

    // CL 3 (0x0C0..0x100): Command Ring Diagnostics
    pub cmd_doorbell_kicks: AtomicU64,// 0x0C0
    pub _pad_cmd_diag: [u8; 56],      // 0x0C8..0x100

    // CL 4 (0x100..0x140): Completion Ring Producer (Host-Written, Guest-Read)
    pub comp_head: AtomicU64,         // 0x100: monotonic byte write cursor
    pub produced_comp_seq: AtomicU64, // 0x108: highest seq_id written to CompRing
    pub comp_prod_state: AtomicU32,   // 0x110: 0=ACTIVE, 1=WAITING_FOR_SPACE (also direct futex word!)
    pub _pad_comp_prod: [u8; 44],     // 0x114..0x140

    // CL 5 (0x140..0x180): Completion Ring Consumer (Guest-Written, Host-Read)
    pub comp_tail: AtomicU64,         // 0x140: monotonic byte read cursor
    pub consumed_comp_seq: AtomicU64, // 0x148: highest seq_id consumed by guest
    pub comp_cons_state: AtomicU32,   // 0x150: 0=POLLING, 1=SLEEPING (also direct futex word!)
    pub _reserved_comp_cons: u32,     // 0x154: reserved (zeroed)
    pub _pad_comp_cons: [u8; 40],     // 0x158..0x180

    // CL 6 (0x180..0x1C0): Completion Ring Diagnostics
    pub comp_doorbell_kicks: AtomicU64,// 0x180
    pub _pad_comp_diag: [u8; 56],     // 0x188..0x1C0

    // CL 7 (0x1C0..0x200): Reserved
    pub _reserved_queue: [u8; 64],    // 0x1C0..0x200
}
const _: () = assert!(core::mem::size_of::<QueuePairControl>() == 512);
const _: () = assert!(core::mem::align_of::<QueuePairControl>() == 64);
```

---

### 3.4 Unified Wire Packet Header (`HeliosPacketHeader`, 32 bytes)

**Every** command, completion, batch, and async event — across SHM rings, `AF_VSOCK`, and `TCP + TLS` — uses this exact 32-byte little-endian header:

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeliosPacketHeader {
    pub total_len: u32,    // 0x00..0x04: total packet bytes incl. this 32 B header (SHM: 8-byte aligned)
    pub opcode: u16,       // 0x04..0x06: 0x0000=OP_NOP_PAD, 0x0001..=0xFFFF command/event opcode
    pub flags: u16,        // 0x06..0x08: FLAG_* bitmask
    pub seq_id: u64,       // 0x08..0x10: monotonic per-queue request ID (0 for OP_NOP_PAD / async events)
    pub context_id: u64,   // 0x10..0x18: logical device/session context ID (0 for pre-device control)
    pub payload_len: u32,  // 0x18..0x1C: exact unpadded payload length in bytes
    pub crc32c: u32,       // 0x1C..0x20: optional CRC32C of payload (0 when disabled)
}
const _: () = assert!(core::mem::size_of::<HeliosPacketHeader>() == 32);
```

#### Flag Bitmask (`flags: u16`)

| Constant | Bit | Value | Semantics |
| :--- | :---: | :---: | :--- |
| `FLAG_SYNC_REPLY` | 0 | `0x0001` | Guest awaits a matching completion packet (`seq_id`) on the same queue's completion ring. |
| `FLAG_BULK_REF` | 1 | `0x0002` | First 16 bytes of packet payload are a `BulkArenaRef` descriptor referencing the Bulk Data Arena; bytes `16..payload_len` carry fixed command metadata. |
| `FLAG_INLINE_CMD_BATCH` | 2 | `0x0004` | Payload contains a packed binary batch of Vulkan commands (`vkCmd*` or batched fire-and-forget calls). |
| `FLAG_ERROR` | 3 | `0x0008` | Completion packet indicates failure; payload starts with `vk_result: i32` + `helios_err: u32` + optional UTF-8 message. |
| `FLAG_ASYNC_EVENT` | 4 | `0x0010` | Unsolicited Host→Guest event (`seq_id == 0`), e.g. `VramPressureEvent`, `PresentComplete`, `AsyncDeviceLost`. |
| `FLAG_COMPRESSED` | 5 | `0x0020` | Payload is LZ4-compressed (allowed ONLY on TCP+TLS stream transport; MUST be `0` on SHM and `AF_VSOCK`). |
| `FLAG_END_OF_FRAME` | 6 | `0x0040` | Scheduler hint marking a frame/present boundary (`vkQueuePresentKHR`) for immediate host flush & DRR accounting. |

#### Canonical Opcode Namespace (`opcode: u16`)

| Range | Domain | Canonical Opcodes |
| :--- | :--- | :--- |
| `0x0000` | Ring Wrap-Pad Sentinel | `OP_NOP_PAD = 0x0000` (SHM ring physical wrap-around filler; illegal on stream transports) |
| `0x0001..=0x00FF` | Transport, Auth & Session Control | `OP_CTRL_AUTH_HELLO = 0x0001`, `OP_CTRL_AUTH_ACK = 0x0002`, `OP_CTRL_PING = 0x0003`, `OP_CTRL_CREATE_CONTEXT = 0x0004`, `OP_CTRL_DESTROY_CONTEXT = 0x0005`, `OP_CTRL_WAIT_QUEUE_SEQ = 0x0006`, `OP_CTRL_SHUTDOWN = 0x0007` |
| `0x0100..=0x07FF` | Vulkan 1.3+ Core & Extensions (Spec 03) | Physical device queries, memory/buffer/image/shader/pipeline/descriptor/sync/submit/query commands |
| `0x0800..=0x08FF` | WSI & Zero-Copy Present (Spec 04) | `OP_WSI_CREATE_SWAPCHAIN = 0x0801`, `OP_WSI_DESTROY_SWAPCHAIN = 0x0802`, `OP_WSI_ACQUIRE_SYNC = 0x0803`, `OP_WSI_PRESENT = 0x0804`, `OP_WSI_WAIT_FOR_PRESENT = 0x0805` |
| `0x0900..=0x09FF` | Host→Guest Async Events (Spec 04 & 05) | `OP_EVT_VRAM_PRESSURE = 0x0901`, `OP_EVT_VRAM_PRESSURE_ACK = 0x0902`, `OP_EVT_PRESENT_COMPLETE = 0x0903`, `OP_EVT_ASYNC_ERROR = 0x0904`, `OP_EVT_DEVICE_LOST = 0x0905` |
| `0x0A00..=0x0AFF` | CUDA Proxy (Phase 5+ Roadmap) | Shared `helios-shm` + `helios-vram-ledger` CUDA RPCs |

---

## 4. Lock-Free SPSC Ring Algorithm & Memory-Ordering Proofs

Both the Guest→Host Command Ring and Host→Guest Completion Ring use the exact same variable-length, 8-byte-aligned, lock-free Single-Producer Single-Consumer (SPSC) byte-ring algorithm.

### 4.1 Free-Running Monotonic Cursors & Capacity Invariant

- Ring capacity `C` is strictly a power of two (`C >= 65536`), with bitmask `M = C - 1`.
- Both `head` and `tail` are **free-running monotonic `u64` byte counters** (never modulo-wrapped before subtraction; wrapping at `2^64` bytes takes >50 years at 10 GB/s, and unsigned `wrapping_sub` handles `u64` wrap transparently).
- Invariant: `0 <= head.wrapping_sub(tail) <= C`.
- Physical byte offset into the ring buffer is `off = (cursor & M) as usize`.
- Because every valid slot has size `S` with `S % 8 == 0`, both `head` and `tail` are **always multiples of 8**. Consequently, at any cursor position `off`, the remaining contiguous bytes to the physical end of the buffer `rem = C - off` is **always a multiple of 8 and strictly `>= 8`**.

### 4.2 Contiguous Packet Placement & 8-Byte Wrap-Around Sentinel

To guarantee that every packet is stored contiguously (zero split-buffer serialization or double copies on write), packets never straddle the physical end of the ring buffer:

- Aligned packet size: `S = align_up_8(32 + payload_len)`, with `32 <= S <= max_inline_packet_bytes <= C / 4`.
- **Case 1 (No Wrap: `off + S <= C`):**
  1. Required free space: `needed = S`.
  2. Producer checks `free = C - (local_head.wrapping_sub(cached_tail))`. If `free < needed`, refresh `cached_tail = tail.load(Ordering::Acquire)` (spin/sleep if still insufficient).
  3. Producer writes `HeliosPacketHeader` (`total_len = S as u32`, `opcode != 0`) + payload + zeroed alignment pad (`0..7` bytes) into `ring[off .. off + S]`.
  4. Producer publishes `head.store(local_head.wrapping_add(S as u64), Ordering::Release)`.

- **Case 2 (Wrap-Around: `off + S > C`):**
  1. Remaining tail bytes `rem = C - off`. Because `off + S > C`, we have **`8 <= rem < S <= C / 4`**.
  2. Required free space for BOTH the wrap-pad sentinel AND the real packet at offset `0`: `needed = rem + S`.
  3. **Deadlock-Freedom Proof:** Since `rem < S` and `S <= C / 4`, we strictly have:
     $$needed = rem + S < 2S \le \frac{C}{2} < C$$
     Therefore, as soon as the consumer drains at most `C / 2` bytes, `free >= needed` is **mathematically guaranteed** to hold. Producer deadlock on wrap-around is impossible.
  4. **Disjoint-Write Proof:** Once `free >= rem + S`, we have `(local_head + rem + S) - cached_tail <= C`. Therefore, neither `[off .. C)` nor `[0 .. S)` can overlap any unread consumer bytes in `[cached_tail .. local_head)`.
  5. Producer writes an **8-byte `OP_NOP_PAD` sentinel** at `ring[off .. off + 8]`:
     - `bytes[0..4]`: `total_len = rem as u32` (LE)
     - `bytes[4..6]`: `opcode = 0x0000` (`OP_NOP_PAD`)
     - `bytes[6..8]`: `flags = 0x0000`
  6. Producer writes the real `S`-byte packet contiguously at `ring[0 .. S]`.
  7. Producer executes a **single atomic publish**: `head.store(local_head.wrapping_add((rem + S) as u64), Ordering::Release)`.

### 4.3 Formal `Acquire` / `Release` Happens-Before Proof

1. **Data Visibility (Producer → Consumer):**
   - Producer writes all packet bytes into `ring[..]` *sequenced-before* `head.store(new_head, Ordering::Release)` (P1).
   - Consumer executes `obs_head = head.load(Ordering::Acquire)` (C1) observing `new_head`.
   - Under the C++20 / Rust atomic memory model, P1 *synchronizes-with* C1. Therefore every non-atomic/volatile byte written by the producer *happens-before* the consumer's copy-out reads of `ring[..]`.
   - On x86_64 (TSO), `Release` stores and `Acquire` loads compile to plain `mov` instructions (zero `mfence` overhead); on aarch64, they compile to `stlr` / `ldar` (exact minimal hardware barrier).

2. **Space Reclamation (Consumer → Producer):**
   - Consumer completes copying all bytes out of `ring[off .. off + S]` into consumer-private memory *sequenced-before* `tail.store(new_tail, Ordering::Release)` (C2).
   - Producer executes `obs_tail = tail.load(Ordering::Acquire)` (P2) observing `new_tail`.
   - C2 *synchronizes-with* P2. Therefore every consumer read of the reclaimed ring bytes *happens-before* any subsequent producer write reusing those physical bytes.

3. **Zero Data Races & Zero Re-Fetch:**
   - Producer NEVER reads `ring[..]` after publishing `head`.
   - Consumer NEVER writes to `ring[..]`, and copies each byte out of `ring[..]` at most once into private memory before advancing `tail`.
   - Consumer maintains a **host-private `local_tail`** (never trusting `tail` reloaded from SHM, and never advancing beyond `obs_head`). Even if an adversarial guest corrupts `cmd_head` backward or by `> C`, the host validates `used = obs_head.wrapping_sub(local_tail); if used > C { fault_session(); }`!

---

## 5. Lock-Free Bulk Data Arena Allocator

Large payloads exceeding `max_inline_packet_bytes` (default `256 KiB`) — such as large SPIR-V shaders, pipeline cache blobs, non-coherent fallback staging flushes/readbacks, or huge recorded command streams — are passed via the **Bulk Data Arena** without bloating ring buffers or fragmenting memory.

### 5.1 Per-Queue Partitioned Dual-SPSC Circular Arena

To maintain **zero cross-queue lock contention**, **O(1) allocation**, and **zero fragmentation**, the Bulk Data Arena is partitioned statically among the `N` queues at initialization time:

- `[bulk_arena_offset .. bulk_arena_offset + 0x5000)`: `BulkArenaHeader` (`20 KiB`, `#[repr(C, align(4096))]`), containing the 64-byte arena header followed by `BulkQueueControl[0..64]` (`64 × 256 B = 16 KiB`) and 4032 bytes of zeroed tail padding so sub-arena data begins at exact 4 KiB offset `bulk_arena_offset + 0x5000`.
- Specifically, for each queue `q in 0..N`:
  - **`G2H` Upload Sub-Arena** (75% of Queue `q`'s arena share, 4 KiB aligned, e.g. `3 MiB` per queue for 16 MiB data / 4 queues): Guest is sole producer (`g2h.head`), Host is sole consumer (`g2h.tail`).
  - **`H2G` Readback Sub-Arena** (25% of Queue `q`'s arena share, 4 KiB aligned, e.g. `1 MiB` per queue): Host is sole producer (`h2g.head`), Guest is sole consumer (`h2g.tail`).

### 5.2 `BulkArenaHeader` & `BulkQueueControl` (`#[repr(C)]`)

```rust
pub const HELIOS_BULK_ARENA_MAGIC: [u8; 4] = *b"HLBA";
pub const BULK_ARENA_HEADER_SIZE: usize = 0x5000; // 20 KiB (4 KiB aligned)

#[repr(C, align(64))]
pub struct BulkSubArenaControl {
    // CL 0 (0x00..0x40): Immutable Geometry + Producer cursor
    pub offset: u64,              // 0x00: byte offset from SHM base (4 KiB aligned)
    pub capacity: u64,            // 0x08: multiple of 4096 (e.g. 3 MiB)
    pub head: AtomicU64,          // 0x10: monotonic free-running producer byte cursor (64 B aligned)
    pub _pad_prod: [u8; 40],      // 0x18..0x40

    // CL 1 (0x40..0x80): Consumer cursor (separate cache line!)
    pub tail: AtomicU64,          // 0x40: monotonic free-running consumer byte cursor (64 B aligned)
    pub _pad_cons: [u8; 56],      // 0x48..0x80
}
const _: () = assert!(core::mem::size_of::<BulkSubArenaControl>() == 128);

#[repr(C, align(64))]
pub struct BulkQueueControl {
    pub g2h: BulkSubArenaControl, // 0x00..0x80 (128 B)
    pub h2g: BulkSubArenaControl, // 0x80..0x100 (128 B)
}
const _: () = assert!(core::mem::size_of::<BulkQueueControl>() == 256);

#[repr(C, align(4096))]
pub struct BulkArenaHeader {
    // CL 0 (0x0000..0x0040): Arena Metadata (Immutable after STATE_READY)
    pub magic: [u8; 4],           // 0x0000: *b"HLBA"
    pub version: u32,             // 0x0004: HELIOS_PROTO_VERSION (0x0001_0000)
    pub queue_count: u32,         // 0x0008: matches ShmSuperblock.queue_count (1..=64)
    pub max_slice_divisor: u32,   // 0x000C: 2 (max single slice <= sub_arena_cap / 2)
    pub total_arena_size: u64,    // 0x0010: matches ShmSuperblock.bulk_arena_size
    pub data_offset_rel: u64,     // 0x0018: 0x5000 (20 KiB)
    pub _pad_meta: [u8; 32],      // 0x0020..0x0040

    // 0x0040..0x4040 (16384 B): Per-queue dual-SPSC control blocks
    pub queues: [BulkQueueControl; 64],

    // 0x4040..0x5000 (4032 B): Tail pad to 20 KiB (4 KiB boundary)
    pub _pad_tail: [u8; 4032],
}
const _: () = assert!(core::mem::size_of::<BulkArenaHeader>() == BULK_ARENA_HEADER_SIZE);
```

### 5.3 `BulkArenaRef` Descriptor (`#[repr(C)]`, 16 bytes)

When `HeliosPacketHeader.flags & FLAG_BULK_REF != 0`, bytes `0..16` of the packet payload MUST be a `BulkArenaRef`:

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BulkArenaRef {
    pub offset: u64,      // 0x00..0x08: 64-byte aligned offset relative to queue's G2H (or H2G) sub-arena
    pub len: u32,         // 0x08..0x0C: exact unpadded byte length (1 <= len <= capacity / 2)
    pub arena_epoch: u16, // 0x0C..0x0E: diagnostic wrap counter
    pub flags: u16,       // 0x0E..0x10: reserved (must be 0 in v1.0)
}
const _: () = assert!(core::mem::size_of::<BulkArenaRef>() == 16);
```

### 5.4 FIFO Allocation, Wrap-Around & Copy-Out Reclamation

1. **Producer (`G2H`):** Aligns `alloc_len = align_up_64(len)` (must satisfy `1 <= len <= g2h_cap / 2`). Computes `off = local_g2h_head % g2h_cap`.
   - If `off + alloc_len <= g2h_cap`: needs `alloc_len` free bytes; writes payload at `off`; advances `local_g2h_head += alloc_len`.
   - If `off + alloc_len > g2h_cap`: wraps to offset `0`! Needs `rem + alloc_len` free bytes (where `rem = g2h_cap - off < alloc_len`, so `rem + alloc_len < 2 * alloc_len <= g2h_cap`, deadlock-free!); writes payload at `0`; advances `local_g2h_head += rem + alloc_len`.
   - Stores `g2h.head.store(local_g2h_head, Ordering::Release)` and enqueues the packet with `FLAG_BULK_REF` + `BulkArenaRef { offset, len, .. }` into `cmd_ring` (whose `cmd_head.store(..., Release)` orders all arena bytes before the host reads the packet!).
2. **Consumer (Host):** Immediately upon copying the packet out of `cmd_ring`, inspects the private `BulkArenaRef` copy:
   - Loads `obs_g2h_head = g2h.head.load(Ordering::Acquire)` ONCE into a host-private local and verifies `used_g2h = obs_g2h_head.wrapping_sub(local_g2h_tail) <= g2h_cap` (otherwise `ShmFault::CorruptArenaCursor`).
   - Validates `ref.flags == 0`, `ref.offset % 64 == 0`, `1 <= ref.len <= g2h_cap / 2`, and `ref.offset + align_up_64(ref.len as u64) <= g2h_cap`.
   - Computes exact `advance_bytes` while validating strict FIFO alignment against host-private `local_g2h_tail` (`tail_off = local_g2h_tail % g2h_cap`, `alloc_len = align_up_64(ref.len as u64)`):
     - Contiguous (`ref.offset == tail_off`): `advance_bytes = alloc_len`.
     - Valid wrap (`ref.offset == 0 && tail_off + alloc_len > g2h_cap`): `advance_bytes = (g2h_cap - tail_off) + alloc_len`.
     - Any mismatch triggers `HELIOS_ERR_INVALID_ARENA_REF` and faults the VM session!
   - **Mandatory Underflow Guard:** Verifies `advance_bytes <= used_g2h` BEFORE copying or advancing `local_g2h_tail` (prevents a forged `BulkArenaRef` from advancing `g2h.tail` past `g2h.head`!).
   - Copies `ref.len` bytes once from `g2h_arena[ref.offset .. ref.offset + ref.len]` into a host-private `Vec<u8>`.
   - Advances host-private `local_g2h_tail = local_g2h_tail.wrapping_add(advance_bytes)` and publishes `g2h.tail.store(local_g2h_tail, Ordering::Release)`.
3. **Oversized Transfers:** Payloads exceeding `g2h_cap / 2` (e.g., > 1.5 MiB fallback staging flush when `COHERENT_SHM` is disabled) are transparently chunked by `helios-vk-icd` into `<= g2h_cap / 2` packets.

---

## 6. Adaptive Spin-Then-Sleep Doorbell Protocol (<2 µs Hot, 0% Idle CPU)

Pure busy-polling burns 100% CPU across idle VMs; pure interrupt/syscall sleeping adds 15–40 µs wakeup latency per submission. Helios uses a **Dekker-safe adaptive spin-then-sleep state machine** on every queue pair.

### 6.1 Consumer Wait Loop (Identical for Host Cmd Consumer & Guest Comp Consumer)

```text
Phase 1 — Hot Spin (0..spin_budget_ns, default 50 µs):
  loop while elapsed < spin_budget_ns:
    if head.load(Acquire) != local_tail:
      return READY   // < 0.3–1.5 µs latency, ZERO syscalls, ZERO VMEXIT!
    core::hint::spin_loop() // x86 PAUSE / aarch64 YIELD

Phase 2 — Yield-Spin (optional 50..150 µs on non-dedicated cores):
  short burst of thread::yield_now() checking head.load(Acquire) != local_tail

Phase 3 — Dekker-Safe Sleep Transition (0.0% idle CPU):
  1. cons_state.store(STATE_SLEEPING, Ordering::SeqCst)
  2. // CRITICAL DEKKER RE-CHECK: closes the lost-wakeup race window!
     if head.load(Ordering::SeqCst) != local_tail:
       cons_state.store(STATE_POLLING, Ordering::Release)
       return READY
  3. Block on configured doorbell primitive:
     - Mode 1 (EVENTFD / vhost-user): epoll_wait / read(eventfd)
     - Mode 2 (IVSHMEM_MSIX / ivshmem-doorbell): wait on UIO/MSI-X IRQ fd (Linux) or
       WaitForSingleObject on overlapped IOCTL_IVSHMEM_REGISTER_EVENT (Windows)
     - Mode 3 (FUTEX — same-host / container SHM):
       futex(FUTEX_WAIT, &cons_state, STATE_SLEEPING, timeout)
       // Single-variable futex on `cons_state` directly: kernel atomically verifies
       // `*(&cons_state) == STATE_SLEEPING` before sleeping, closing the two-variable
       // futex lost-wakeup race!
     - Mode 0 (SPIN_POLL fallback — pure ivshmem-plain without doorbell):
       block on companion control-socket 1-byte kick (epoll/poll) with 0.0% idle CPU,
       or exponential backoff sleep (100 µs -> 500 µs -> 2 ms max) if no socket attached
  4. On wakeup:
     cons_state.store(STATE_POLLING, Ordering::Release)
     return READY
```

### 6.2 Producer Wakeup Path & Full-Ring Backpressure (Symmetric Dekker)

#### Consumer Wakeup (Zero-Cost When Consumer Is Hot)

```text
1. Write packet bytes + head.store(new_head, Ordering::Release)
2. atomic::fence(Ordering::SeqCst) // Pairs with consumer's SeqCst store+load!
3. if cons_state.load(Ordering::Acquire) == STATE_SLEEPING:
     // In FUTEX mode, transition cons_state -> STATE_POLLING BEFORE FUTEX_WAKE so
     // a concurrent consumer entering FUTEX_WAIT(&cons_state, STATE_SLEEPING) sees EAGAIN!
     if mode == FUTEX:
       let _ = cons_state.compare_exchange(
         STATE_SLEEPING, STATE_POLLING, Ordering::Release, Ordering::Relaxed
       );
       futex(FUTEX_WAKE, &cons_state, 1);
     else:
       ring_doorbell(queue_id)  // ONLY executed on idle->active transition!
```

#### Producer Full-Ring Backpressure (`prod_state == WAITING_FOR_SPACE`)

When the ring is temporarily full (`free = C - local_head.wrapping_sub(cached_tail) < needed`):
1. **Short spin:** Producer spins up to `spin_budget_ns` refreshing `cached_tail = tail.load(Ordering::Acquire)`.
2. **Dekker-safe sleep:** If still `free < needed`:
   - `prod_state.store(WAITING_FOR_SPACE, Ordering::SeqCst)`
   - Re-check `cached_tail = tail.load(Ordering::SeqCst)`; if `C - local_head.wrapping_sub(cached_tail) >= needed`, store `prod_state.store(STATE_ACTIVE, Ordering::Release)` and proceed immediately.
   - Otherwise block: in `FUTEX` mode call `futex(FUTEX_WAIT, &prod_state, WAITING_FOR_SPACE, 1ms)`; in `EVENTFD`/`IVSHMEM_MSIX` mode wait on the reverse queue doorbell; in `ivshmem-plain` mode perform bounded backoff sleep (`100 µs -> 1 ms`, also checking `HostStatusBlock.sticky_device_lost` / `host_heartbeat_ns` to avoid hanging if the host faults).
   - On wakeup, restore `prod_state.store(STATE_ACTIVE, Ordering::Release)`.
3. **Consumer space-reclaimed wake:** Whenever the consumer publishes `tail.store(new_tail, Ordering::Release)` after draining a packet (or batch), it executes `atomic::fence(Ordering::SeqCst)` and checks `if prod_state.load(Ordering::Acquire) == WAITING_FOR_SPACE`:
   - In `FUTEX` mode: CAS `WAITING_FOR_SPACE -> STATE_ACTIVE` and call `futex(FUTEX_WAKE, &prod_state, 1)`.
   - In `EVENTFD`/`IVSHMEM_MSIX` mode: ring the reverse doorbell (`guest_doorbell_vector` for `CmdRing`, `host_doorbell_vector` for `CompRing`).

### 6.3 Lost-Wakeup Freedom Proof & Practical `ivshmem-plain` Doorbell Reality

- **Proof:** Producer executes `W(head)` -> `SeqCst fence` -> `R(cons_state)`. Consumer executes `W(cons_state = SLEEPING)` (`SeqCst`) -> `R(head)` (`SeqCst`). By total order of `SeqCst` operations, it is **impossible** for both `R(cons_state) == POLLING` and `R(head) == old_head` to hold simultaneously. Therefore a wakeup can never be lost.
- **Zero Hot-Path Cost:** During active rendering/gaming (60–240+ FPS, thousands of packets/sec), inter-packet intervals are `< 50 µs`, so the consumer remains in Phase 1 (`STATE_POLLING`), and the producer **never triggers a doorbell syscall or VM-exit**.
- **Crucial Practical Note for `ivshmem-plain` (Linux & Windows `virtio-win`):**
  - QEMU's `ivshmem-plain` exposes PCI BAR2 shared memory **without** an `ivshmem-server` MSI-X doorbell (unlike `ivshmem-doorbell`).
  - To guarantee **instant wakeup (< 20 µs from deep idle) AND 0.0% idle CPU** even on plain `ivshmem-plain` (including Windows guests using Microsoft-signed `virtio-win` `ivshmem`!), Helios supports a **Hybrid Doorbell Channel**: the control/auth `AF_VSOCK` (or loopback/host TCP) socket carries a 1-byte queue-index kick (`u8 queue_id`) ONLY when transitioning a sleeping queue from `STATE_SLEEPING` -> `STATE_POLLING`!
  - Thus:
    - **Hot path:** 100% pure SHM (`< 2 µs`, 0 syscalls, 0 socket traffic).
    - **Idle:** Host thread blocks cleanly on `epoll(doorbell_fd)` at **0.0% CPU**.
    - **Wake from idle:** Guest writes 1 byte to the already-open control socket when `cmd_cons_state == STATE_SLEEPING`, waking the host in ~15 µs — working identically on Linux and Windows `ivshmem-plain` without requiring `ivshmem-server`!
    - When `vhost-user` `eventfd` or `ivshmem-doorbell` MSI-X is present, `host_doorbell_mode` upgrades automatically to native `eventfd` / MSI-X with zero protocol change.

---

## 7. Multi-Queue / Per-Thread Ring Striping

Vulkan 1.3 applications — especially **DXVK** (separate CS thread, submit thread, pipeline compiler threads) and **VKD3D-Proton** (parallel D3D12 command list recording and descriptor updates) — hammer the ICD concurrently from 4–16 threads.

### 7.1 Striping Strategy & Ordering Guarantees

1. **Queue Assignment:**
   - **Queue `0` (`ROLE_CONTROL_PRIORITY`):** Reserved for session auth, instance/device lifecycle (`vkCreateDevice`, `vkDestroyDevice`), WSI swapchain creation/present, and synchronous barriers that span queues.
   - **Queues `1 .. N-1` (`ROLE_GENERAL_GRAPHICS_COMPUTE`):** Assigned to guest threads via thread-local lease (`tid % (N - 1) + 1`) or lock-free pool checkout. Because each SPSC ring has a single producer at a time, if `guest_threads > N - 1`, threads mapped to the same queue index `q` contend only on a lightweight per-queue `parking_lot::Mutex` (reducing contention by `N - 1`x; for `<= N - 1` active threads, contention is strictly **zero**!).
2. **Cross-Queue Causal Ordering (The `dependency_seq` Rule):**
   - Vulkan permits Thread A to create a `VkBuffer` or `VkPipeline` and then hand the handle to Thread B, which records/submits a command buffer referencing that handle on a different thread!
   - If Thread A enqueued `CreateBuffer` on Queue `q_a` (`seq_a`) and Thread B enqueues `QueueSubmit` on Queue `q_b`, the host MUST NOT execute `QueueSubmit` before `CreateBuffer` has been inserted into the VM's handle table!
   - **Helios Solution (Zero-Cost Causal Dependency):**
     - Each `helios-vk-icd` client-side handle object stores the `(origin_queue: u16, origin_seq: u64)` where its creation command was enqueued (zero extra memory: cached in the guest handle side-table, or piggybacked on `QueueSubmit`).
     - Better yet, for resource creation & mutation vs submission:
       - **Rule A (Fast Path — Per-Queue Barrier Check):** `helios-host` updates `consumed_cmd_seq` per queue (`AtomicU64`). Whenever Thread B submits a batch (`vkQueueSubmit`, `vkUpdateDescriptorSets`, `vkCreateGraphicsPipelines`, `vkBindBufferMemory`) referencing handles created on another queue `q_a`, the guest checks `shm.queue[q_a].consumed_cmd_seq.load(Acquire) >= origin_seq`. If already consumed (99% of cases, < 10 ns check!), **zero extra metadata is emitted**.
       - **Rule B (Explicit Dependency Barrier):** If `consumed_cmd_seq < origin_seq`, the guest prepends a **16-byte** `OP_CTRL_WAIT_QUEUE_SEQ` (`0x0006`) packet with payload `#[repr(C)] struct WaitQueueSeqPayload { target_queue: u16, _pad: [u8; 6], target_seq: u64 }` (or stamps the max `(q, seq)` dependency vector in the `QueueSubmit` header). Host worker `q_b` yields/waits until worker `q_a` has dispatched `target_seq` before executing the dependent command!
       - **Rule C (Same-Queue FIFO):** Commands submitted on the same queue `q` always execute in strict FIFO order with zero barriers.
   - This guarantees **100% Vulkan specification compliance** across arbitrarily multi-threaded apps while keeping parallel resource creation and command recording completely lock-free!

### 7.2 Multi-Process Guest SHM Ownership (Zero SPSC Aliasing Across Processes)

A single guest VM often runs multiple concurrent Vulkan processes (e.g., Wayland compositor + DXVK game + helper utility on Linux, or 64-bit host app + 32-bit WOW64 launcher on Windows) against one `ivshmem-plain` PCI BAR2 region. Because each `QueuePairControl[q]` is strictly SPSC, **two OS processes MUST NEVER write concurrently to the same `cmd_head`**:

1. **Primary Mode — `helios-guest-agent` Lease Broker (Linux & Windows):**
   - A lightweight guest-local broker (`helios-guest-agent`, listening on Unix socket `/run/helios/guest-broker.sock` on Linux or named pipe `\\.\pipe\helios-shm-broker` on Windows) holds exclusive ownership of the SHM partition table and leases **disjoint `QueuePairControl[q]` indices** (with their matching `BulkQueueControl[q]` sub-arenas), **disjoint `HostStatusBlock.sync_slots` ranges**, and **disjoint `COHERENT_SHM` super-slab byte ranges** to each connecting guest process (see Spec 04 §3/§4.1.2).
   - Queue `0` control/auth traffic is either mediated by the broker or assigned to the primary process; secondary processes send `OP_CTRL_CREATE_CONTEXT` on their leased queue.
   - If all `N` SHM queues are currently leased, additional guest processes transparently overflow to **`AF_VSOCK:9455`** (or `TCP+TLS:9456`).
   - When a leased guest process terminates or crashes (detected via socket/pipe EOF), `helios-guest-agent` submits `OP_CTRL_DESTROY_CONTEXT` + waits for `consumed_cmd_seq` to drain before returning the queue and `COHERENT_SHM` super-slabs to the free pool.
2. **Direct Single-Process Fallback (No Broker Installed):**
   - If `helios-guest-agent` is not running, the first `helios-vk-icd` process acquires an exclusive OS-wide lock (`flock(LOCK_EX | LOCK_NB)` on `/run/helios/shm-owner.lock` on Linux; `CreateMutexW("Global\\HeliosShmOwner")` on Windows) and claims direct ownership of all `N` queues and the `COHERENT_SHM` heap.
   - Any concurrent second process whose non-blocking lock attempt fails automatically falls back to **`AF_VSOCK:9455`** (or `TCP+TLS:9456`), making cross-process SPSC corruption structurally impossible.

---

## 8. Wire-Compatible Fallback Transports (`AF_VSOCK` & `TCP + TLS 1.3`)

When `ivshmem` / `vhost-user` SHM is unavailable (e.g., remote GPU offloading, unconfigured VM, container tests, or nested virtualization), `helios-vk-icd` automatically falls back along the priority chain:

1. **Priority 1:** `ivshmem-plain` / `vhost-user` SHM (`HELIOS_SHM_PATH` or auto-discovered PCI device `1af4:1110` on Linux `/sys/bus/pci/devices/.../resource2` or Windows `GUID_DEVINTERFACE_IVSHMEM`).
2. **Priority 2:** `AF_VSOCK` (`VMADDR_CID_HOST = 2`, default port `9455` per Spec 05 — zero-network guest-to-host kernel stream on Linux; Hyper-V/VirtIO-vsock on Windows when available).
3. **Priority 3:** `TCP_NODELAY` (default internal port `9456`, control/auth reactor `127.0.0.1:9454` per Spec 05; mandatory **TLS 1.3** for any non-loopback address; plaintext permitted only on loopback `127.0.0.1`/`::1` or explicit dev override).

### 8.1 Stream Framing Rules

Over byte-stream transports (`AF_VSOCK` and `TCP + TLS 1.3`), packets use the **exact same 32-byte `HeliosPacketHeader`** followed immediately by `payload_len` bytes:

- `total_len == 32 + payload_len` (no 8-byte ring trailing pad required; `OP_NOP_PAD` is forbidden and rejected).
- `FLAG_BULK_REF` is **never set** on stream transports — large payloads are carried inline up to `MAX_STREAM_PACKET_LEN` (`16 MiB`), with automatic chunking above `16 MiB`.
- **Pipelined Full-Duplex Async I/O:** Unlike Infinibay v1's single-mutex synchronous request-response `RpcClient`, Helios's stream transport splits the socket into an asynchronous **Writer Thread** (draining an in-process MPSC channel with writev/coalescing) and a dedicated **Reader Thread** (routing `FLAG_SYNC_REPLY` completions by `seq_id` to waiting oneshot channels and dispatching `FLAG_ASYNC_EVENT` packets). Fire-and-forget commands STILL require **0 round-trips** even over `AF_VSOCK` and `TCP + TLS`!
- **Authentication:** First packet on any fallback stream (and on SHM Queue `0` if ticket mode is enforced) MUST be `OP_CTRL_AUTH_HELLO` carrying `vm_id`, protocol version, and a single-use HMAC-SHA256 `jti` ticket (defined in Spec 05). Viewer clients are strictly rejected (`ClientKind::GpuGuest` only).

---

## 9. Strict Security Rules: Copy-Before-Validate & TOCTOU Immunity

Shared memory is mapped concurrently into an **untrusted guest VM**. A malicious guest kernel or process can race another vCPU to mutate bytes inside `cmd_ring` or `g2h_arena` **between** the host validating a header/length/SPIR-V module and the host using it (classic Double-Fetch / Time-of-Check-to-Time-of-Use vulnerability).

### 9.1 Mandatory `helios-shm` Copy-Out Invariant

`helios-shm` enforces TOCTOU safety structurally by **never exposing `&[u8]` references to SHM ring or arena memory** to `helios-proto` or `helios-host`!

1. **Step 1 — Snapshot `head` once:**
   ```rust
   let obs_head = queue.cmd_head.load(Ordering::Acquire);
   let used = obs_head.wrapping_sub(self.local_tail);
   if used == 0 { return Ok(None); }
   if used > self.cmd_cap { return Err(ShmFault::CorruptCursor); }
   ```
2. **Step 2 — Copy 8-byte prefix into stack-private array (single volatile read):**
   - Because `off = (self.local_tail & self.cmd_mask) as usize` is 8-byte aligned and `self.cmd_cap - off >= 8`, copy exactly 8 bytes into `let mut prefix = [0u8; 8]; volatile_copy_out(ring_base.add(off), &mut prefix);`.
   - Parse `total_len: u32`, `opcode: u16`, `flags: u16` **exclusively from `prefix`**.
   - If `opcode == OP_NOP_PAD (0x0000)`:
     - Validate `flags == 0` and `(total_len as u64) == (self.cmd_cap - off as u64)` and `(total_len as u64) <= used`. If invalid -> `Err(ShmFault::InvalidPadSentinel)` (terminate VM session).
     - Advance `self.local_tail = self.local_tail.wrapping_add(total_len as u64)`, publish `cmd_tail.store(self.local_tail, Ordering::Release)`, and continue to Step 1.
3. **Step 3 — Validate private `total_len` before copying the full packet:**
   - Validate:
     - `total_len >= 32`
     - `total_len <= self.max_inline_packet_bytes`
     - `total_len % 8 == 0`
     - `(total_len as u64) <= used`
     - `(off as u64) + (total_len as u64) <= self.cmd_cap`
   - Any failure -> `Err(ShmFault::MalformedPacket)` (never panics, faults session cleanly).
4. **Step 4 — Copy full packet (`32..total_len`) ONCE into reusable host-private `Vec<u8>`:**
   - Copy bytes `0..total_len` (or copy `8..total_len` after `prefix[0..8]`, reusing the already-validated `prefix` bytes so `total_len`/`opcode`/`flags` CANNOT change on a second read! **CRITICAL:** Reuse `prefix` for bytes `0..8` and copy only `8..total_len` from SHM!).
   - Advance `self.local_tail = self.local_tail.wrapping_add(total_len as u64)`.
   - Parse `HeliosPacketHeader` from private buffer; verify using checked `u64` arithmetic that `align_up_8(32u64 + header.payload_len as u64) == header.total_len as u64`, `header.flags & FLAG_COMPRESSED == 0`, and optional `crc32c`.
5. **Step 5 — If `FLAG_BULK_REF` is set, copy Bulk Arena payload ONCE into host-private `Vec<u8>`:**
   - Validate `header.payload_len >= 16` before parsing `BulkArenaRef` from private buffer bytes `32..48`.
   - Snapshot `obs_g2h_head = g2h.head.load(Ordering::Acquire)` ONCE and verify `used_g2h = obs_g2h_head.wrapping_sub(self.local_g2h_tail) <= g2h_cap` (otherwise `Err(ShmFault::CorruptArenaCursor)`).
   - Validate alignment (`ref.offset % 64 == 0`), flags (`ref.flags == 0`), bounds (`1 <= ref.len <= g2h_cap / 2`, `ref.offset + align_up_64(ref.len as u64) <= g2h_cap`), and strict FIFO position against host-private `self.local_g2h_tail`, computing `advance_bytes` (including wrap `rem` if wrapping to `0`).
   - **Mandatory Underflow Guard:** Verify `advance_bytes <= used_g2h` BEFORE copying or advancing `self.local_g2h_tail` (otherwise `Err(ShmFault::InvalidArenaRef)` — prevents a forged `BulkArenaRef` from pushing `g2h.tail` past `g2h.head`).
   - Copy `ref.len` bytes once from `g2h_arena` into host-private `Vec<u8>` via `volatile_copy_out`.
   - Advance `self.local_g2h_tail = self.local_g2h_tail.wrapping_add(advance_bytes)` and publish `g2h.tail.store(self.local_g2h_tail, Ordering::Release)`.
6. **Step 6 — Publish ring reclamation & hand owned private buffer to `helios-proto` / `helios-host`:**
   - Publish `cmd_tail.store(self.local_tail, Ordering::Release)`.
   - All downstream decoding, SPIR-V validation, handle lookup, and Vulkan submission operate **100% on host-private memory** that the guest cannot touch.

### 9.2 Verification Requirements (`helios-bench` & CI)

- **Compile-time ABI assertions:** `const _: () = assert!(...)` for `size_of`, `align_of`, and `offset_of!` of every field in `ShmSuperblock`, `HostStatusBlock`, `QueuePairControl`, `BulkSubArenaControl`, `BulkArenaRef`, and `HeliosPacketHeader`.
- **Adversarial TOCTOU Fuzzer:** A dedicated attacker thread continuously mutates `cmd_ring`, `g2h_arena`, `cmd_head`, and `ShmSuperblock` bytes with random bitflips while `helios-shm` + `helios-proto` decode millions of packets — asserting **zero panics, zero UB under Miri/ASan, zero OOB reads, and deterministic `ShmFault` rejection**.
- **Loom / Stress Concurrency Tests:** Exhaustive interleaving verification of the SPSC ring wrap-around and Dekker spin-then-sleep doorbell transitions.
