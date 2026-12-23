//! Host-private cached SHM region geometry computation and validation.

use super::constants::*;

// ---------------------------------------------------------------------------
// 7. Geometry Computation (Host-Private Cached Layout)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ShmLayoutConfig {
    pub total_shm_size: u64,
    pub queue_count: u32,
    pub cmd_ring_capacity: u64,
    pub comp_ring_capacity: u64,
    pub bulk_per_queue_bytes: u64,
    pub coherent_heap_align: u32,
    pub host_features: u64,
    pub doorbell_mode: u32,
    pub spin_budget_ns: u64,
    pub session_epoch: u64,
}

impl Default for ShmLayoutConfig {
    fn default() -> Self {
        Self {
            total_shm_size: SHM_DEFAULT_SIZE,
            queue_count: DEFAULT_QUEUE_COUNT,
            cmd_ring_capacity: DEFAULT_CMD_RING_CAP,
            comp_ring_capacity: DEFAULT_COMP_RING_CAP,
            bulk_per_queue_bytes: DEFAULT_BULK_PER_QUEUE,
            coherent_heap_align: HUGE_PAGE_SIZE as u32,
            host_features: FEAT_COHERENT_SHM
                | FEAT_MULTI_QUEUE
                | FEAT_ZERO_COPY_PRESENT
                | FEAT_VRAM_PRESSURE
                | FEAT_TIMELINE_SLOTS
                | FEAT_BULK_ARENA,
            // C4 fix: Cross-VM ivshmem cannot share Linux kernel futex wait queues across
            // distinct guest/host kernels; default to adaptive SPIN_POLL (+ optional DoorbellKicker).
            // Same-kernel local tests may opt into DOORBELL_MODE_FUTEX explicitly.
            doorbell_mode: DOORBELL_MODE_SPIN_POLL,
            spin_budget_ns: DEFAULT_SPIN_BUDGET_NS,
            session_epoch: 1,
        }
    }
}

impl ShmLayoutConfig {
    /// Compact geometry suitable for fast unit tests & microbenchmarks without allocating 64+ MiB.
    pub fn compact_for_testing(queue_count: u32) -> Self {
        Self {
            total_shm_size: 4 * 1024 * 1024,
            queue_count,
            cmd_ring_capacity: MIN_RING_CAPACITY,
            comp_ring_capacity: MIN_RING_CAPACITY,
            bulk_per_queue_bytes: 256 * 1024,
            coherent_heap_align: PAGE_SIZE as u32,
            host_features: FEAT_COHERENT_SHM
                | FEAT_MULTI_QUEUE
                | FEAT_VRAM_PRESSURE
                | FEAT_TIMELINE_SLOTS
                | FEAT_BULK_ARENA,
            doorbell_mode: DOORBELL_MODE_SPIN_POLL,
            spin_budget_ns: 10_000,
            session_epoch: 1,
        }
    }

    /// Opt-in helper for same-kernel local tests/benchmarks that wish to exercise `FUTEX_WAIT`/`FUTEX_WAKE`.
    pub fn with_same_kernel_futex(mut self) -> Self {
        self.doorbell_mode = DOORBELL_MODE_FUTEX;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueRingGeometry {
    pub queue_id: u32,
    pub queue_role: u32,
    pub cmd_ring_offset: u64,
    pub cmd_ring_capacity: u64,
    pub comp_ring_offset: u64,
    pub comp_ring_capacity: u64,
    pub g2h_arena_offset: u64,
    pub g2h_arena_capacity: u64,
    pub h2g_arena_offset: u64,
    pub h2g_arena_capacity: u64,
}

/// Host-private cached SHM geometry (host NEVER re-reads geometry from SHM after init).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputedShmGeometry {
    pub total_shm_size: u64,
    pub queue_count: u32,
    pub status_block_offset: u64,
    pub status_block_size: u64,
    pub queue_table_offset: u64,
    pub queue_table_size: u64,
    pub rings_offset: u64,
    pub rings_size: u64,
    pub bulk_arena_offset: u64,
    pub bulk_arena_size: u64,
    pub coherent_heap_offset: u64,
    pub coherent_heap_size: u64,
    pub coherent_heap_align: u32,
    pub max_inline_packet_bytes: u32,
    pub queues: Vec<QueueRingGeometry>,
}

impl ComputedShmGeometry {
    pub fn compute(cfg: &ShmLayoutConfig) -> Result<Self, crate::ShmError> {
        if cfg.queue_count == 0 || cfg.queue_count > MAX_QUEUES {
            return Err(crate::ShmError::InvalidConfig(format!(
                "queue_count {} out of 1..={MAX_QUEUES}",
                cfg.queue_count
            )));
        }
        if !cfg.total_shm_size.is_multiple_of(PAGE_SIZE as u64) || cfg.total_shm_size > SHM_MAX_SIZE
        {
            return Err(crate::ShmError::InvalidConfig(format!(
                "total_shm_size {} must be page-aligned and <= {SHM_MAX_SIZE}",
                cfg.total_shm_size
            )));
        }
        if !cfg.cmd_ring_capacity.is_power_of_two() || cfg.cmd_ring_capacity < MIN_RING_CAPACITY {
            return Err(crate::ShmError::InvalidConfig(format!(
                "cmd_ring_capacity {} must be power of two >= {MIN_RING_CAPACITY}",
                cfg.cmd_ring_capacity
            )));
        }
        if !cfg.comp_ring_capacity.is_power_of_two() || cfg.comp_ring_capacity < MIN_RING_CAPACITY {
            return Err(crate::ShmError::InvalidConfig(format!(
                "comp_ring_capacity {} must be power of two >= {MIN_RING_CAPACITY}",
                cfg.comp_ring_capacity
            )));
        }
        let coh_align = (cfg.coherent_heap_align as u64).max(PAGE_SIZE as u64);
        if !coh_align.is_power_of_two() {
            return Err(crate::ShmError::InvalidConfig(format!(
                "coherent_heap_align {coh_align} must be a power of two"
            )));
        }

        let status_block_offset = 0x1000u64;
        let status_block_size = 0x1000u64;
        let queue_table_offset = 0x2000u64;
        let queue_table_size =
            crate::align_up_4096_u64(cfg.queue_count as u64 * QUEUE_PAIR_CONTROL_STRIDE as u64);

        let rings_offset = queue_table_offset + queue_table_size;
        let per_queue_rings = cfg
            .cmd_ring_capacity
            .checked_add(cfg.comp_ring_capacity)
            .ok_or_else(|| crate::ShmError::InvalidConfig("ring size overflow".into()))?;
        let rings_size = per_queue_rings
            .checked_mul(cfg.queue_count as u64)
            .ok_or_else(|| crate::ShmError::InvalidConfig("rings_size overflow".into()))?;
        let rings_end = rings_offset
            .checked_add(rings_size)
            .ok_or_else(|| crate::ShmError::InvalidConfig("rings_end overflow".into()))?;

        let bulk_enabled =
            (cfg.host_features & FEAT_BULK_ARENA) != 0 && cfg.bulk_per_queue_bytes > 0;
        let (bulk_arena_offset, bulk_arena_size, g2h_cap, h2g_cap, after_bulk) = if bulk_enabled {
            let g2h = crate::align_down_4096_u64(cfg.bulk_per_queue_bytes / 2);
            let h2g = crate::align_down_4096_u64(cfg.bulk_per_queue_bytes - g2h);
            if g2h < 8192 || h2g < 8192 {
                return Err(crate::ShmError::InvalidConfig(
                    "bulk_per_queue_bytes too small (each direction needs >= 8 KiB)".into(),
                ));
            }
            let total_data = (g2h + h2g)
                .checked_mul(cfg.queue_count as u64)
                .ok_or_else(|| crate::ShmError::InvalidConfig("bulk arena overflow".into()))?;
            let arena_size = BULK_ARENA_HEADER_SIZE as u64 + total_data;
            let align = if arena_size >= 4 * 1024 * 1024 && cfg.total_shm_size >= 16 * 1024 * 1024 {
                HUGE_PAGE_SIZE as u64
            } else {
                PAGE_SIZE as u64
            };
            let arena_off = crate::align_up_u64(rings_end, align);
            let end = arena_off
                .checked_add(arena_size)
                .ok_or_else(|| crate::ShmError::InvalidConfig("bulk arena end overflow".into()))?;
            (arena_off, arena_size, g2h, h2g, end)
        } else {
            (0, 0, 0, 0, rings_end)
        };

        if after_bulk > cfg.total_shm_size {
            return Err(crate::ShmError::InvalidConfig(format!(
                "SHM too small: need at least {after_bulk} bytes, got {}",
                cfg.total_shm_size
            )));
        }

        let (coherent_heap_offset, coherent_heap_size) =
            if (cfg.host_features & FEAT_COHERENT_SHM) != 0 {
                let off = crate::align_up_u64(after_bulk, coh_align);
                if off < cfg.total_shm_size {
                    let rem = cfg.total_shm_size - off;
                    let size = rem & !(coh_align - 1);
                    if size >= coh_align {
                        (off, size)
                    } else {
                        (0, 0)
                    }
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };

        let max_inline_packet_bytes =
            (cfg.cmd_ring_capacity / 4).min(MAX_INLINE_PACKET_CAP as u64) as u32;

        let mut queues = Vec::with_capacity(cfg.queue_count as usize);
        let mut ring_cursor = rings_offset;
        let mut arena_cursor = if bulk_enabled {
            bulk_arena_offset + BULK_ARENA_HEADER_SIZE as u64
        } else {
            0
        };
        for q in 0..cfg.queue_count {
            let cmd_off = ring_cursor;
            ring_cursor += cfg.cmd_ring_capacity;
            let comp_off = ring_cursor;
            ring_cursor += cfg.comp_ring_capacity;

            let (g2h_off, h2g_off) = if bulk_enabled {
                let g = arena_cursor;
                arena_cursor += g2h_cap;
                let h = arena_cursor;
                arena_cursor += h2g_cap;
                (g, h)
            } else {
                (0, 0)
            };

            queues.push(QueueRingGeometry {
                queue_id: q,
                queue_role: if q == 0 {
                    QUEUE_ROLE_CONTROL
                } else {
                    QUEUE_ROLE_GENERAL
                },
                cmd_ring_offset: cmd_off,
                cmd_ring_capacity: cfg.cmd_ring_capacity,
                comp_ring_offset: comp_off,
                comp_ring_capacity: cfg.comp_ring_capacity,
                g2h_arena_offset: g2h_off,
                g2h_arena_capacity: g2h_cap,
                h2g_arena_offset: h2g_off,
                h2g_arena_capacity: h2g_cap,
            });
        }

        Ok(Self {
            total_shm_size: cfg.total_shm_size,
            queue_count: cfg.queue_count,
            status_block_offset,
            status_block_size,
            queue_table_offset,
            queue_table_size,
            rings_offset,
            rings_size,
            bulk_arena_offset,
            bulk_arena_size,
            coherent_heap_offset,
            coherent_heap_size,
            coherent_heap_align: coh_align as u32,
            max_inline_packet_bytes,
            queues,
        })
    }
}

// ---------------------------------------------------------------------------
// 8. Canonical COHERENT_SHM Super-Slab Geometry (Shared Host/Broker/ICD)
// ---------------------------------------------------------------------------

pub const COHERENT_MIN_SUPER_SLAB_SIZE: u64 = 16 * 1024 * 1024;
pub const COHERENT_MAX_SUPER_SLAB_SIZE: u64 = 128 * 1024 * 1024;

/// Adaptive `COHERENT_SHM` super-slab ceiling scaled by total `coherent_heap_size`:
/// - `< 512 MiB`  -> `32 MiB` (keeps 256 MiB BAR2 at `5 × 32 MiB = 160 MiB`, zero regression)
/// - `>= 512 MiB` -> `128 MiB` (`1024 MiB` BAR2 -> `7 × 128 MiB = 896 MiB`, `2048 MiB` BAR2 ->
///   `15 × 128 MiB = 1920 MiB`; absorbs `vkd3d-proton`'s `64–85+ MiB` DX12 upload heaps with 0 spill
///   while small processes still lease `8 MiB` sub-chunks!)
#[inline]
pub const fn adaptive_max_super_slab_size(coherent_heap_size: u64) -> u64 {
    const FIVE_TWELVE_MIB: u64 = 512 * 1024 * 1024;
    if coherent_heap_size >= FIVE_TWELVE_MIB {
        128 * 1024 * 1024
    } else {
        32 * 1024 * 1024
    }
}

/// Canonical `COHERENT_SHM` `(super_slab_size, super_slab_count)` calculation shared by
/// `helios-host`, `helios-guest-agent`, and `helios-vk-icd` (respecting `min_host_align`).
/// Returns `(0, 0)` when `coherent_heap_size < 16 MiB` or `min_host_align` exceeds the adaptive cap.
pub fn compute_super_slab_geometry_aligned(
    coherent_heap_size: u64,
    min_host_align: u64,
) -> (u64, u32) {
    let max_slab = adaptive_max_super_slab_size(coherent_heap_size);
    let align = (HUGE_PAGE_SIZE as u64).max(min_host_align.max(1).next_power_of_two());
    if coherent_heap_size < COHERENT_MIN_SUPER_SLAB_SIZE || align > max_slab {
        return (0, 0);
    }
    let largest_pow2 = 1u64 << (63 - coherent_heap_size.leading_zeros());
    let mut slab_size = largest_pow2.clamp(COHERENT_MIN_SUPER_SLAB_SIZE, max_slab);
    if slab_size < align {
        slab_size = align;
    }
    if slab_size > coherent_heap_size {
        return (0, 0);
    }
    let count = (coherent_heap_size / slab_size) as u32;
    if count == 0 {
        (0, 0)
    } else {
        (slab_size, count)
    }
}

/// Canonical `COHERENT_SHM` `(super_slab_size, super_slab_count)` calculation assuming standard
/// host pointer alignment (`<= 2 MiB`).
pub fn compute_super_slab_geometry(coherent_heap_size: u64) -> (u64, u32) {
    compute_super_slab_geometry_aligned(coherent_heap_size, PAGE_SIZE as u64)
}
