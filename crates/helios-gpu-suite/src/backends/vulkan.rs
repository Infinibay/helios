//! Vulkan 1.2+ test suite backend for Helios (`vulkan-1.dll` / `libvulkan.so.1` via `ash`).
//!
//! Tests:
//! 1. `vk_device_info` — Adapter enumeration, VRAM, queue families, timeline semaphore + BDA features.
//! 2. `vk_coherent_shm_memory` — 160 MiB (>128 MiB super-slab boundary) + 16 MiB `HOST_VISIBLE | HOST_COHERENT`
//!    deterministic PRNG write, GPU `vkCmdCopyBuffer` readback, exact CRC32 verification.
//! 3. `vk_large_burst_upload` — Rapid 8 MiB bursts (HOST -> DEVICE_LOCAL -> readback) with CRC32 verification.
//! 4. `vk_compute_ssbo` — Precompiled inline SPIR-V compute shader (`out[i] = in[i] * 3u + push_const`)
//!    over 1,048,576 elements with exact output CRC32 verification.
//! 5. `vk_timeline_semaphores` — 200 iterations of a multi-step GPU/host timeline semaphore chain
//!    (`GPU sig 1 -> GPU wait 1 & sig 2 -> host wait 2 -> GPU wait 2 & sig 3`) checking monotonic progress.
//! 6. `vk_wsi_swapchain_present` — Win32 `VK_KHR_win32_surface` (or `VK_EXT_headless_surface` on Linux)
//!    with `VK_KHR_swapchain` animated fullscreen-triangle render loop, per-stage watchdog heartbeats,
//!    frame 1 & frame 10 GPU image readback CRC32 non-blank & change verification, and mid-test
//!    `1920x1080 -> 1280x720 -> 1920x1080` swapchain resize in `--stream-stress` mode.

use crate::backends::{run_case, CaseOutcome};
use crate::crc::{crc32, crc32_u32, inspect_packed_frame, verify_frame_change, verify_non_blank};
use crate::report::{compute_frame_stats, SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;
use ash::vk;
use std::ffi::{c_char, CStr, CString};
use std::slice;
use std::time::Instant;

const API_NAME: &str = "vk";
const FENCE_TIMEOUT_NS: u64 = 10_000_000_000; // 10 s (watchdog fires sooner if hung)
const ONE_MIB: usize = 1024 * 1024;

// ---------------------------------------------------------------------------
// Precompiled SPIR-V shaders (Vulkan 1.2, validated with spirv-val)
// ---------------------------------------------------------------------------

/// Compute shader (`#version 450`, `local_size_x = 256`):
/// `out_buf.data[idx] = in_buf.data[idx] * 3u + pc.add_val` for `idx < pc.count`.
const COMPUTE_SPV: &[u32] = &[
    0x07230203, 0x00010500, 0x0008000b, 0x00000034, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000013, 0x00000020,
    0x00000026, 0x00060010, 0x00000004, 0x00000011, 0x00000100, 0x00000001, 0x00000001, 0x00040047,
    0x0000000b, 0x0000000b, 0x0000001c, 0x00030047, 0x00000011, 0x00000002, 0x00050048, 0x00000011,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000011, 0x00000001, 0x00000023, 0x00000004,
    0x00040047, 0x0000001d, 0x00000006, 0x00000004, 0x00030047, 0x0000001e, 0x00000002, 0x00040048,
    0x0000001e, 0x00000000, 0x00000019, 0x00050048, 0x0000001e, 0x00000000, 0x00000023, 0x00000000,
    0x00030047, 0x00000020, 0x00000019, 0x00040047, 0x00000020, 0x00000021, 0x00000001, 0x00040047,
    0x00000020, 0x00000022, 0x00000000, 0x00040047, 0x00000023, 0x00000006, 0x00000004, 0x00030047,
    0x00000024, 0x00000002, 0x00040048, 0x00000024, 0x00000000, 0x00000018, 0x00050048, 0x00000024,
    0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000026, 0x00000018, 0x00040047, 0x00000026,
    0x00000021, 0x00000000, 0x00040047, 0x00000026, 0x00000022, 0x00000000, 0x00040047, 0x00000033,
    0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015,
    0x00000006, 0x00000020, 0x00000000, 0x00040017, 0x00000009, 0x00000006, 0x00000003, 0x00040020,
    0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x0004002b,
    0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d, 0x00000001, 0x00000006, 0x0004001e,
    0x00000011, 0x00000006, 0x00000006, 0x00040020, 0x00000012, 0x00000009, 0x00000011, 0x0004003b,
    0x00000012, 0x00000013, 0x00000009, 0x00040015, 0x00000014, 0x00000020, 0x00000001, 0x0004002b,
    0x00000014, 0x00000015, 0x00000001, 0x00040020, 0x00000016, 0x00000009, 0x00000006, 0x00020014,
    0x00000019, 0x0003001d, 0x0000001d, 0x00000006, 0x0003001e, 0x0000001e, 0x0000001d, 0x00040020,
    0x0000001f, 0x0000000c, 0x0000001e, 0x0004003b, 0x0000001f, 0x00000020, 0x0000000c, 0x0004002b,
    0x00000014, 0x00000021, 0x00000000, 0x0003001d, 0x00000023, 0x00000006, 0x0003001e, 0x00000024,
    0x00000023, 0x00040020, 0x00000025, 0x0000000c, 0x00000024, 0x0004003b, 0x00000025, 0x00000026,
    0x0000000c, 0x00040020, 0x00000028, 0x0000000c, 0x00000006, 0x0004002b, 0x00000006, 0x0000002b,
    0x00000003, 0x0004002b, 0x00000006, 0x00000031, 0x00000100, 0x0004002b, 0x00000006, 0x00000032,
    0x00000001, 0x0006002c, 0x00000009, 0x00000033, 0x00000031, 0x00000032, 0x00000032, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000d,
    0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006, 0x0000000f, 0x0000000e, 0x00050041,
    0x00000016, 0x00000017, 0x00000013, 0x00000015, 0x0004003d, 0x00000006, 0x00000018, 0x00000017,
    0x000500b0, 0x00000019, 0x0000001a, 0x0000000f, 0x00000018, 0x000300f7, 0x0000001c, 0x00000000,
    0x000400fa, 0x0000001a, 0x0000001b, 0x0000001c, 0x000200f8, 0x0000001b, 0x00060041, 0x00000028,
    0x00000029, 0x00000026, 0x00000021, 0x0000000f, 0x0004003d, 0x00000006, 0x0000002a, 0x00000029,
    0x00050084, 0x00000006, 0x0000002c, 0x0000002a, 0x0000002b, 0x00050041, 0x00000016, 0x0000002d,
    0x00000013, 0x00000021, 0x0004003d, 0x00000006, 0x0000002e, 0x0000002d, 0x00050080, 0x00000006,
    0x0000002f, 0x0000002c, 0x0000002e, 0x00060041, 0x00000028, 0x00000030, 0x00000020, 0x00000021,
    0x0000000f, 0x0003003e, 0x00000030, 0x0000002f, 0x000200f9, 0x0000001c, 0x000200f8, 0x0000001c,
    0x000100fd, 0x00010038,
];

/// Fullscreen triangle vertex shader (`#version 450`, outputs `location = 0` UV in `[0, 2]`).
const FULLSCREEN_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010500, 0x0008000b, 0x00000031, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000001a, 0x00000026,
    0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00040047, 0x0000001a, 0x0000001e, 0x00000000,
    0x00030047, 0x00000024, 0x00000002, 0x00050048, 0x00000024, 0x00000000, 0x0000000b, 0x00000000,
    0x00050048, 0x00000024, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000024, 0x00000002,
    0x0000000b, 0x00000003, 0x00050048, 0x00000024, 0x00000003, 0x0000000b, 0x00000004, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017,
    0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x00040020,
    0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b,
    0x0000000a, 0x0000000e, 0x00000002, 0x00020014, 0x0000000f, 0x0004002b, 0x00000006, 0x00000011,
    0x40400000, 0x0004002b, 0x00000006, 0x00000012, 0xbf800000, 0x0004002b, 0x0000000a, 0x00000015,
    0x00000001, 0x00040020, 0x00000019, 0x00000003, 0x00000007, 0x0004003b, 0x00000019, 0x0000001a,
    0x00000003, 0x0004002b, 0x00000006, 0x0000001c, 0x3f000000, 0x00040017, 0x00000020, 0x00000006,
    0x00000004, 0x00040015, 0x00000021, 0x00000020, 0x00000000, 0x0004002b, 0x00000021, 0x00000022,
    0x00000001, 0x0004001c, 0x00000023, 0x00000006, 0x00000022, 0x0006001e, 0x00000024, 0x00000020,
    0x00000006, 0x00000023, 0x00000023, 0x00040020, 0x00000025, 0x00000003, 0x00000024, 0x0004003b,
    0x00000025, 0x00000026, 0x00000003, 0x0004002b, 0x0000000a, 0x00000027, 0x00000000, 0x0004002b,
    0x00000006, 0x00000029, 0x00000000, 0x0004002b, 0x00000006, 0x0000002a, 0x3f800000, 0x00040020,
    0x0000002e, 0x00000003, 0x00000020, 0x0005002c, 0x00000007, 0x00000030, 0x0000001c, 0x0000001c,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d,
    0x0000000a, 0x0000000d, 0x0000000c, 0x000500aa, 0x0000000f, 0x00000010, 0x0000000d, 0x0000000e,
    0x000600a9, 0x00000006, 0x00000013, 0x00000010, 0x00000011, 0x00000012, 0x000500aa, 0x0000000f,
    0x00000016, 0x0000000d, 0x00000015, 0x000600a9, 0x00000006, 0x00000017, 0x00000016, 0x00000011,
    0x00000012, 0x00050050, 0x00000007, 0x00000018, 0x00000013, 0x00000017, 0x0005008e, 0x00000007,
    0x0000001d, 0x00000018, 0x0000001c, 0x00050081, 0x00000007, 0x0000001f, 0x0000001d, 0x00000030,
    0x0003003e, 0x0000001a, 0x0000001f, 0x00070050, 0x00000020, 0x0000002d, 0x00000013, 0x00000017,
    0x00000029, 0x0000002a, 0x00050041, 0x0000002e, 0x0000002f, 0x00000026, 0x00000027, 0x0003003e,
    0x0000002f, 0x0000002d, 0x000100fd, 0x00010038,
];

/// Animated gradient + moving bar fragment shader (`#version 450`, push constant `uint frame_idx`).
const ANIMATED_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010500, 0x0008000b, 0x0000005c, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x00000021, 0x00000053,
    0x00030010, 0x00000004, 0x00000007, 0x00030047, 0x0000000a, 0x00000002, 0x00050048, 0x0000000a,
    0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000021, 0x0000001e, 0x00000000, 0x00040047,
    0x00000053, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040015, 0x00000009, 0x00000020, 0x00000000, 0x0003001e,
    0x0000000a, 0x00000009, 0x00040020, 0x0000000b, 0x00000009, 0x0000000a, 0x0004003b, 0x0000000b,
    0x0000000c, 0x00000009, 0x00040015, 0x0000000d, 0x00000020, 0x00000001, 0x0004002b, 0x0000000d,
    0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000009, 0x00000009, 0x0004002b, 0x00000009,
    0x00000012, 0x00000168, 0x0004002b, 0x00000006, 0x0000001d, 0x3d23d70a, 0x0004002b, 0x00000006,
    0x0000001e, 0x3c23d70a, 0x00040017, 0x0000001f, 0x00000006, 0x00000002, 0x00040020, 0x00000020,
    0x00000001, 0x0000001f, 0x0004003b, 0x00000020, 0x00000021, 0x00000001, 0x0004002b, 0x00000009,
    0x00000022, 0x00000000, 0x00040020, 0x00000023, 0x00000001, 0x00000006, 0x0004002b, 0x00000009,
    0x00000031, 0x00000001, 0x0004002b, 0x00000006, 0x00000035, 0x3f000000, 0x0004002b, 0x00000006,
    0x0000003a, 0x3e800000, 0x0004002b, 0x00000006, 0x0000003b, 0x3f800000, 0x00040017, 0x00000044,
    0x00000006, 0x00000003, 0x0004002b, 0x00000006, 0x0000004b, 0x3f733333, 0x0004002b, 0x00000006,
    0x0000004c, 0x3e4ccccd, 0x0006002c, 0x00000044, 0x0000004d, 0x0000003b, 0x0000004b, 0x0000004c,
    0x00040017, 0x00000051, 0x00000006, 0x00000004, 0x00040020, 0x00000052, 0x00000003, 0x00000051,
    0x0004003b, 0x00000052, 0x00000053, 0x00000003, 0x0004002b, 0x00000006, 0x00000059, 0x3b360b61,
    0x0004002b, 0x00000006, 0x0000005a, 0x3bb60b61, 0x0004002b, 0x00000006, 0x0000005b, 0x3ab60b61,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041,
    0x0000000f, 0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000009, 0x00000011, 0x00000010,
    0x00050089, 0x00000009, 0x00000013, 0x00000011, 0x00000012, 0x00040070, 0x00000006, 0x00000014,
    0x00000013, 0x00050085, 0x00000006, 0x00000016, 0x00000014, 0x00000059, 0x00050085, 0x00000006,
    0x0000001a, 0x00000014, 0x0000005a, 0x0006000c, 0x00000006, 0x0000001b, 0x00000001, 0x0000000a,
    0x0000001a, 0x00050041, 0x00000023, 0x00000024, 0x00000021, 0x00000022, 0x0004003d, 0x00000006,
    0x00000025, 0x00000024, 0x00050083, 0x00000006, 0x00000027, 0x00000025, 0x0000001b, 0x0006000c,
    0x00000006, 0x00000028, 0x00000001, 0x00000004, 0x00000027, 0x0008000c, 0x00000006, 0x00000029,
    0x00000001, 0x00000031, 0x0000001d, 0x0000001e, 0x00000028, 0x00050081, 0x00000006, 0x0000002e,
    0x00000025, 0x00000016, 0x0006000c, 0x00000006, 0x0000002f, 0x00000001, 0x0000000a, 0x0000002e,
    0x00050041, 0x00000023, 0x00000032, 0x00000021, 0x00000031, 0x0004003d, 0x00000006, 0x00000033,
    0x00000032, 0x00050085, 0x00000006, 0x00000036, 0x00000014, 0x0000005b, 0x00050081, 0x00000006,
    0x00000037, 0x00000033, 0x00000036, 0x0006000c, 0x00000006, 0x00000038, 0x00000001, 0x0000000a,
    0x00000037, 0x00050083, 0x00000006, 0x0000003e, 0x0000003b, 0x00000025, 0x00050085, 0x00000006,
    0x0000003f, 0x00000035, 0x0000003e, 0x00050085, 0x00000006, 0x00000042, 0x0000003f, 0x00000033,
    0x00050081, 0x00000006, 0x00000043, 0x0000003a, 0x00000042, 0x00060050, 0x00000044, 0x0000004a,
    0x0000002f, 0x00000038, 0x00000043, 0x00060050, 0x00000044, 0x0000004f, 0x00000029, 0x00000029,
    0x00000029, 0x0008000c, 0x00000044, 0x00000050, 0x00000001, 0x0000002e, 0x0000004a, 0x0000004d,
    0x0000004f, 0x00050051, 0x00000006, 0x00000055, 0x00000050, 0x00000000, 0x00050051, 0x00000006,
    0x00000056, 0x00000050, 0x00000001, 0x00050051, 0x00000006, 0x00000057, 0x00000050, 0x00000002,
    0x00070050, 0x00000051, 0x00000058, 0x00000055, 0x00000056, 0x00000057, 0x0000003b, 0x0003003e,
    0x00000053, 0x00000058, 0x000100fd, 0x00010038,
];

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

type CaseFn = fn(&SuiteConfig, &WatchdogHandle) -> CaseOutcome;

/// Run all Vulkan tests matching `cfg.test_filter`.
pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut results = Vec::new();
    let cases: &[(&str, CaseFn)] = &[
        ("vk_device_info", test_vk_device_info),
        ("vk_coherent_shm_memory", test_vk_coherent_shm_memory),
        ("vk_large_burst_upload", test_vk_large_burst_upload),
        ("vk_compute_ssbo", test_vk_compute_ssbo),
        ("vk_timeline_semaphores", test_vk_timeline_semaphores),
        ("vk_wsi_swapchain_present", test_vk_wsi_swapchain_present),
    ];

    for &(name, func) in cases {
        if let Some(res) = run_case(API_NAME, name, cfg, wd, func) {
            results.push(res);
        }
    }
    results
}

// ---------------------------------------------------------------------------
// Deterministic PRNG helper (xorshift64*)
// ---------------------------------------------------------------------------

#[inline]
fn fill_prng_u32(out: &mut [u32], seed: u64) {
    let mut s = if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    };
    for slot in out.iter_mut() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        *slot = (v >> 32) as u32;
    }
}

#[inline]
fn fill_prng_bytes(out: &mut [u8], seed: u64) {
    let mut s = if seed == 0 {
        0xD1B5_4A32_D192_ED03
    } else {
        seed
    };
    let (chunks, rem) = out.as_chunks_mut::<8>();
    for c in chunks {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        *c = v.to_le_bytes();
    }
    if !rem.is_empty() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        rem.copy_from_slice(&v[..rem.len()]);
    }
}

// ---------------------------------------------------------------------------
// Shared Vulkan context & RAII helpers
// ---------------------------------------------------------------------------

struct PhysicalDeviceInfo {
    phys: vk::PhysicalDevice,
    name: String,
    device_type: vk::PhysicalDeviceType,
    api_version: u32,
    vram_mb: f64,
    queue_family_index: u32,
    queue_family_count: usize,
    memory_heap_count: usize,
    timeline_semaphore: bool,
    buffer_device_address: bool,
}

fn cstr_from_fixed(raw: &[c_char]) -> String {
    let bytes: Vec<u8> = raw
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn has_extension(exts: &[vk::ExtensionProperties], target: &CStr) -> bool {
    exts.iter().any(|e| {
        // SAFETY: Vulkan guarantees `extension_name` is a null-terminated C string.
        let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
        name == target
    })
}

fn shared_vulkan_entry() -> Result<&'static ash::Entry, String> {
    static ENTRY: std::sync::OnceLock<Result<ash::Entry, String>> = std::sync::OnceLock::new();
    match ENTRY.get_or_init(|| {
        // SAFETY: Dynamically loads system `vulkan-1.dll` / `libvulkan.so.1` once for the
        // process lifetime so `FreeLibrary(vulkan-1.dll)` never unloads the loader before
        // DXVK/VKD3D/Zink initialize in `--api all` mode.
        unsafe { ash::Entry::load() }
            .map_err(|e| format!("failed to load Vulkan loader (ash::Entry::load): {e}"))
    }) {
        Ok(entry) => Ok(entry),
        Err(e) => Err(e.clone()),
    }
}

fn load_entry_and_instance(
    extra_instance_exts: &[&CStr],
    wd: &WatchdogHandle,
) -> Result<(&'static ash::Entry, ash::Instance, Vec<String>), String> {
    wd.beat("load_vulkan_loader", 0);
    let entry = shared_vulkan_entry()?;

    wd.beat("enumerate_instance_exts", 0);
    // SAFETY: Valid `ash::Entry` loaded above.
    let avail_exts = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(|e| format!("vkEnumerateInstanceExtensionProperties failed: {e}"))?;

    let mut enabled_ptrs: Vec<*const c_char> = Vec::with_capacity(extra_instance_exts.len());
    let mut enabled_names: Vec<String> = Vec::with_capacity(extra_instance_exts.len());
    for ext in extra_instance_exts {
        if has_extension(&avail_exts, ext) {
            enabled_ptrs.push(ext.as_ptr());
            enabled_names.push(ext.to_string_lossy().into_owned());
        }
    }

    let app_name = CString::new("helios-gpu-suite").map_err(|e| e.to_string())?;
    let engine_name = CString::new("InfinibayHelios").map_err(|e| e.to_string())?;
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(vk::make_api_version(0, 1, 0, 0))
        .engine_name(&engine_name)
        .engine_version(vk::make_api_version(0, 1, 0, 0))
        .api_version(vk::API_VERSION_1_2);

    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&enabled_ptrs);

    wd.beat("create_instance", 0);
    // SAFETY: `create_info` and all referenced pointers stay valid for this call.
    let instance = unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| format!("vkCreateInstance failed: {e}"))?;

    Ok((entry, instance, enabled_names))
}

fn pick_physical_device(
    instance: &ash::Instance,
    wd: &WatchdogHandle,
) -> Result<PhysicalDeviceInfo, String> {
    wd.beat("enumerate_physical_devices", 0);
    // SAFETY: Valid `instance`.
    let phys_devs = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e}"))?;
    if phys_devs.is_empty() {
        return Err("no Vulkan physical devices found".to_string());
    }

    let mut best: Option<(i32, PhysicalDeviceInfo)> = None;
    for phys in phys_devs {
        // SAFETY: `phys` was returned by `enumerate_physical_devices`.
        let props = unsafe { instance.get_physical_device_properties(phys) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(phys) };

        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
        // SAFETY: `f2` and chained `f12` are properly initialized structs.
        unsafe { instance.get_physical_device_features2(phys, &mut f2) };

        let Some(qfi) = qf_props.iter().position(|qf| {
            qf.queue_count > 0
                && qf.queue_flags.contains(
                    vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
                )
        }) else {
            continue;
        };

        let name = cstr_from_fixed(&props.device_name);
        let vram_bytes: u64 = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .sum();
        let vram_mb = (vram_bytes as f64) / (ONE_MIB as f64);

        let name_lower = name.to_ascii_lowercase();
        let mut score = 0i32;
        if name_lower.contains("helios") || name_lower.contains("infinibay") {
            score += 1000;
        }
        if name_lower.contains("rtx") || name_lower.contains("nvidia") {
            score += 500;
        }
        if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
            score += 200;
        } else if props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU {
            score += 50;
        } else if props.device_type == vk::PhysicalDeviceType::CPU {
            score -= 500;
        }

        let info = PhysicalDeviceInfo {
            phys,
            name,
            device_type: props.device_type,
            api_version: props.api_version,
            vram_mb,
            queue_family_index: qfi as u32,
            queue_family_count: qf_props.len(),
            memory_heap_count: mem_props.memory_heap_count as usize,
            timeline_semaphore: f12.timeline_semaphore == vk::TRUE,
            buffer_device_address: f12.buffer_device_address == vk::TRUE,
        };

        if best.as_ref().is_none_or(|(s, _)| score > *s) {
            best = Some((score, info));
        }
    }

    best.map(|(_, info)| info)
        .ok_or_else(|| "no physical device exposes a GRAPHICS|COMPUTE|TRANSFER queue".to_string())
}

struct VkContext {
    _entry: &'static ash::Entry,
    instance: ash::Instance,
    info: PhysicalDeviceInfo,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    enabled_device_exts: Vec<String>,
    present_wait_enabled: bool,
}

impl VkContext {
    fn new(
        instance_exts: &[&CStr],
        required_device_exts: &[&CStr],
        optional_device_exts: &[&CStr],
        enable_present_wait: bool,
        wd: &WatchdogHandle,
    ) -> Result<(Self, Vec<String>), String> {
        let (entry, instance, enabled_inst_exts) = load_entry_and_instance(instance_exts, wd)?;
        let info = match pick_physical_device(&instance, wd) {
            Ok(i) => i,
            Err(e) => {
                // SAFETY: No child handles exist yet.
                unsafe { instance.destroy_instance(None) };
                return Err(e);
            }
        };

        wd.beat("enumerate_device_exts", 0);
        // SAFETY: Valid instance & physical device.
        let avail_dev_exts = match unsafe { instance.enumerate_device_extension_properties(info.phys) }
        {
            Ok(v) => v,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(format!("vkEnumerateDeviceExtensionProperties failed: {e}"));
            }
        };

        let mut ext_ptrs: Vec<*const c_char> = Vec::new();
        let mut enabled_device_exts: Vec<String> = Vec::new();
        for ext in required_device_exts {
            if !has_extension(&avail_dev_exts, ext) {
                let ext_s = ext.to_string_lossy().into_owned();
                unsafe { instance.destroy_instance(None) };
                return Err(format!("required device extension '{ext_s}' not supported"));
            }
            ext_ptrs.push(ext.as_ptr());
            enabled_device_exts.push(ext.to_string_lossy().into_owned());
        }
        for ext in optional_device_exts {
            if has_extension(&avail_dev_exts, ext) {
                ext_ptrs.push(ext.as_ptr());
                enabled_device_exts.push(ext.to_string_lossy().into_owned());
            }
        }

        let has_present_id = enabled_device_exts
            .iter()
            .any(|s| s == "VK_KHR_present_id");
        let has_present_wait = enabled_device_exts
            .iter()
            .any(|s| s == "VK_KHR_present_wait");
        let mut present_wait_enabled = false;

        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(info.timeline_semaphore)
            .buffer_device_address(info.buffer_device_address);

        let mut pid_feat = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        let mut pwait_feat = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
        if enable_present_wait && has_present_id && has_present_wait {
            let mut q_pid = vk::PhysicalDevicePresentIdFeaturesKHR::default();
            let mut q_pwait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
            let mut q_f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut q_pid)
                .push_next(&mut q_pwait);
            // SAFETY: Properly initialized feature query chain.
            unsafe { instance.get_physical_device_features2(info.phys, &mut q_f2) };
            if q_pid.present_id == vk::TRUE && q_pwait.present_wait == vk::TRUE {
                pid_feat = pid_feat.present_id(true);
                pwait_feat = pwait_feat.present_wait(true);
                present_wait_enabled = true;
            }
        }

        let queue_priorities = [1.0f32];
        let queue_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(info.queue_family_index)
            .queue_priorities(&queue_priorities)];

        let mut dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_ci)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut f12);
        if present_wait_enabled {
            dev_ci = dev_ci.push_next(&mut pid_feat).push_next(&mut pwait_feat);
        }

        wd.beat("create_device", 0);
        // SAFETY: `dev_ci` and chained feature structs remain alive through `create_device`.
        let device = match unsafe { instance.create_device(info.phys, &dev_ci, None) } {
            Ok(d) => d,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(format!("vkCreateDevice failed: {e}"));
            }
        };

        // SAFETY: Queue index 0 was requested for `info.queue_family_index`.
        let queue = unsafe { device.get_device_queue(info.queue_family_index, 0) };
        // SAFETY: Valid physical device.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(info.phys) };

        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(info.queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: Valid device & create info.
        let cmd_pool = match unsafe { device.create_command_pool(&pool_ci, None) } {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(format!("vkCreateCommandPool failed: {e}"));
            }
        };

        Ok((
            Self {
                _entry: entry,
                instance,
                info,
                device,
                queue,
                cmd_pool,
                mem_props,
                enabled_device_exts,
                present_wait_enabled,
            },
            enabled_inst_exts,
        ))
    }

    fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
    ) -> Result<u32, String> {
        for i in 0..self.mem_props.memory_type_count {
            let bit = 1u32 << i;
            if (type_bits & bit) != 0
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(required)
            {
                return Ok(i);
            }
        }
        Err(format!(
            "no memory type matching bits=0x{type_bits:X} flags=0x{:X}",
            required.as_raw()
        ))
    }

    fn alloc_cmd_buffers(&self, count: u32) -> Result<Vec<vk::CommandBuffer>, String> {
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count);
        // SAFETY: Valid device and command pool.
        unsafe { self.device.allocate_command_buffers(&ai) }
            .map_err(|e| format!("vkAllocateCommandBuffers failed: {e}"))
    }

    fn create_fence(&self, signaled: bool) -> Result<vk::Fence, String> {
        let mut ci = vk::FenceCreateInfo::default();
        if signaled {
            ci = ci.flags(vk::FenceCreateFlags::SIGNALED);
        }
        // SAFETY: Valid device.
        unsafe { self.device.create_fence(&ci, None) }
            .map_err(|e| format!("vkCreateFence failed: {e}"))
    }

    fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        mem_flags: vk::MemoryPropertyFlags,
    ) -> Result<OwnedBuffer, String> {
        let bci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Valid device and create info.
        let buffer = unsafe { self.device.create_buffer(&bci, None) }
            .map_err(|e| format!("vkCreateBuffer({size} B) failed: {e}"))?;
        // SAFETY: Valid buffer handle.
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let mem_type = match self.find_memory_type(req.memory_type_bits, mem_flags) {
            Ok(idx) => idx,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        let mai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        // SAFETY: Valid device and allocation info.
        let memory = match unsafe { self.device.allocate_memory(&mai, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(format!("vkAllocateMemory({} B) failed: {e}", req.size));
            }
        };
        // SAFETY: Memory matches buffer requirements and offset 0 is aligned.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindBufferMemory failed: {e}"));
        }
        Ok(OwnedBuffer {
            buffer,
            memory,
            size,
        })
    }

    fn destroy_buffer(&self, b: OwnedBuffer) {
        // SAFETY: Caller guarantees GPU work referencing `b` has completed.
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    fn create_shader_module(&self, spv: &[u32]) -> Result<vk::ShaderModule, String> {
        let ci = vk::ShaderModuleCreateInfo::default().code(spv);
        // SAFETY: `spv` is valid Vulkan 1.2 SPIR-V aligned to 4 bytes.
        unsafe { self.device.create_shader_module(&ci, None) }
            .map_err(|e| format!("vkCreateShaderModule failed: {e}"))
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        // SAFETY: All child resources created by tests are destroyed before `VkContext` drops.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

struct OwnedBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

// ---------------------------------------------------------------------------
// Test 1: vk_device_info
// ---------------------------------------------------------------------------

fn test_vk_device_info(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let (_entry, instance, _exts) = match load_entry_and_instance(&[], wd) {
        Ok(v) => v,
        Err(e) => {
            return CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            };
        }
    };

    let res = pick_physical_device(&instance, wd);
    // SAFETY: No child handles created in `vk_device_info`.
    unsafe { instance.destroy_instance(None) };

    let info = match res {
        Ok(i) => i,
        Err(e) => {
            return CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            };
        }
    };

    let api_maj = vk::api_version_major(info.api_version);
    let api_min = vk::api_version_minor(info.api_version);
    let api_pat = vk::api_version_patch(info.api_version);
    let notes = format!(
        "{} | vk {}.{}.{} | VRAM {:.0} MiB | qf={} heaps={} | timeline={} bda={}",
        info.name,
        api_maj,
        api_min,
        api_pat,
        info.vram_mb,
        info.queue_family_count,
        info.memory_heap_count,
        info.timeline_semaphore,
        info.buffer_device_address,
    );
    let metrics = TestMetrics {
        vram_mb: Some(info.vram_mb),
        notes,
        ..Default::default()
    };

    if info.device_type == vk::PhysicalDeviceType::CPU {
        return CaseOutcome::Fail {
            error: format!(
                "software/CPU Vulkan device selected ('{}'); expected Helios / hardware GPU",
                info.name
            ),
            metrics,
        };
    }
    if info.vram_mb <= 0.0 {
        return CaseOutcome::Fail {
            error: format!("device '{}' reported 0 MiB DEVICE_LOCAL VRAM", info.name),
            metrics,
        };
    }
    if !info.timeline_semaphore {
        return CaseOutcome::Fail {
            error: format!("device '{}' missing Vulkan 1.2 timelineSemaphore", info.name),
            metrics,
        };
    }
    if !info.buffer_device_address {
        return CaseOutcome::Fail {
            error: format!(
                "device '{}' missing Vulkan 1.2 bufferDeviceAddress",
                info.name
            ),
            metrics,
        };
    }

    wd.beat("done", 0);
    CaseOutcome::Pass(metrics)
}

// ---------------------------------------------------------------------------
// Test 2: vk_coherent_shm_memory (>128 MiB super-slab boundary + COHERENT_SHM)
// ---------------------------------------------------------------------------

fn test_vk_coherent_shm_memory(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let (ctx, _) = match VkContext::new(&[], &[], &[], false, wd) {
        Ok(c) => c,
        Err(e) => {
            return CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            };
        }
    };

    match run_coherent_shm_memory_inner(&ctx, wd) {
        Ok(metrics) => CaseOutcome::Pass(metrics),
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics {
                vram_mb: Some(ctx.info.vram_mb),
                ..Default::default()
            },
        },
    }
}

fn run_coherent_shm_memory_inner(
    ctx: &VkContext,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    let host_coherent =
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

    // Part A: 16 MiB pure COHERENT_SHM full-buffer GPU copy round-trip
    let small_bytes = 16 * ONE_MIB;
    wd.beat("alloc_16m_shm", 0);
    let small_src =
        ctx.create_buffer(small_bytes as u64, vk::BufferUsageFlags::TRANSFER_SRC, host_coherent)?;
    let small_dst = match ctx.create_buffer(
        small_bytes as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        host_coherent,
    ) {
        Ok(b) => b,
        Err(e) => {
            ctx.destroy_buffer(small_src);
            return Err(e);
        }
    };

    let small_res = (|| -> Result<u32, String> {
        wd.beat("fill_16m_shm", 0);
        // SAFETY: `small_src` is HOST_VISIBLE with size `small_bytes`.
        let ptr = unsafe {
            ctx.device
                .map_memory(small_src.memory, 0, small_src.size, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("vkMapMemory(16MiB src) failed: {e}"))?;
        let expected_crc = {
            // SAFETY: Mapped memory is valid for `small_bytes` bytes.
            let slice_mut = unsafe { slice::from_raw_parts_mut(ptr.cast::<u8>(), small_bytes) };
            fill_prng_bytes(slice_mut, 0x51A0_0016_CAFE_BABE);
            crc32(slice_mut)
        };
        // SAFETY: Paired with `map_memory` above.
        unsafe { ctx.device.unmap_memory(small_src.memory) };

        wd.beat("copy_16m_shm", 0);
        submit_copy_regions(
            ctx,
            small_src.buffer,
            small_dst.buffer,
            &[vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: small_bytes as u64,
            }],
            wd,
            "wait_16m_fence",
            0,
        )?;

        wd.beat("verify_16m_crc", 0);
        // SAFETY: GPU copy finished via fence; `small_dst` is HOST_COHERENT.
        let rptr = unsafe {
            ctx.device
                .map_memory(small_dst.memory, 0, small_dst.size, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("vkMapMemory(16MiB dst) failed: {e}"))?;
        let actual_crc = {
            // SAFETY: Valid mapped range.
            let rslice = unsafe { slice::from_raw_parts(rptr.cast::<u8>(), small_bytes) };
            crc32(rslice)
        };
        // SAFETY: Paired with `map_memory`.
        unsafe { ctx.device.unmap_memory(small_dst.memory) };

        if actual_crc != expected_crc {
            return Err(format!(
                "16 MiB COHERENT_SHM CRC mismatch: expected=0x{expected_crc:08X} actual=0x{actual_crc:08X}"
            ));
        }
        Ok(actual_crc)
    })();
    ctx.destroy_buffer(small_src);
    ctx.destroy_buffer(small_dst);
    let small_crc = small_res?;

    // Part B: 160 MiB (>128 MiB super-slab boundary!) allocation with multi-page PRNG writes
    // spanning 0..160 MiB including straddling the exact 128 MiB boundary.
    let big_bytes = 160 * ONE_MIB;
    let region_bytes = 64 * 1024; // 64 KiB (16 pages) per probe region
    let probe_offsets: [usize; 16] = [
        0,
        16 * ONE_MIB,
        32 * ONE_MIB,
        48 * ONE_MIB,
        64 * ONE_MIB,
        80 * ONE_MIB,
        96 * ONE_MIB,
        112 * ONE_MIB,
        127 * ONE_MIB,
        128 * ONE_MIB - 4096, // straddles 128 MiB super-slab boundary
        128 * ONE_MIB + 64 * 1024,
        136 * ONE_MIB,
        144 * ONE_MIB,
        152 * ONE_MIB,
        156 * ONE_MIB,
        big_bytes - region_bytes,
    ];
    let total_readback = probe_offsets.len() * region_bytes;

    wd.beat("alloc_160m_src", 1);
    let big_src =
        ctx.create_buffer(big_bytes as u64, vk::BufferUsageFlags::TRANSFER_SRC, host_coherent)?;
    let big_dst = match ctx.create_buffer(
        total_readback as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        host_coherent,
    ) {
        Ok(b) => b,
        Err(e) => {
            ctx.destroy_buffer(big_src);
            return Err(e);
        }
    };

    let big_res = (|| -> Result<u32, String> {
        wd.beat("fill_160m_pages", 1);
        // SAFETY: `big_src` is HOST_VISIBLE with size `big_bytes`.
        let ptr = unsafe {
            ctx.device
                .map_memory(big_src.memory, 0, big_src.size, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("vkMapMemory(160MiB src) failed: {e}"))?;

        let mut expected_concat = Vec::with_capacity(total_readback);
        let mut regions = Vec::with_capacity(probe_offsets.len());
        {
            // SAFETY: Mapped memory spans `big_bytes` bytes.
            let big_slice = unsafe { slice::from_raw_parts_mut(ptr.cast::<u8>(), big_bytes) };
            for (idx, &off) in probe_offsets.iter().enumerate() {
                let dst_slice = &mut big_slice[off..off + region_bytes];
                fill_prng_bytes(
                    dst_slice,
                    0x1600_0000_0000_0001u64.wrapping_add((idx as u64) * 0x9E37_79B9),
                );
                expected_concat.extend_from_slice(dst_slice);
                regions.push(vk::BufferCopy {
                    src_offset: off as u64,
                    dst_offset: (idx * region_bytes) as u64,
                    size: region_bytes as u64,
                });
            }
        }
        let expected_crc = crc32(&expected_concat);
        // Explicit flush call (even for HOST_COHERENT, valid per spec) + unmap.
        let flush_range = [vk::MappedMemoryRange::default()
            .memory(big_src.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        // SAFETY: `big_src.memory` is currently mapped.
        let _ = unsafe { ctx.device.flush_mapped_memory_ranges(&flush_range) };
        // SAFETY: Paired with `map_memory`.
        unsafe { ctx.device.unmap_memory(big_src.memory) };

        wd.beat("copy_160m_regions", 1);
        submit_copy_regions(
            ctx,
            big_src.buffer,
            big_dst.buffer,
            &regions,
            wd,
            "wait_160m_fence",
            1,
        )?;

        wd.beat("verify_160m_crc", 1);
        // SAFETY: GPU copy finished via fence.
        let rptr = unsafe {
            ctx.device
                .map_memory(big_dst.memory, 0, big_dst.size, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("vkMapMemory(160MiB readback) failed: {e}"))?;
        let actual_crc = {
            // SAFETY: Valid mapped range of `total_readback` bytes.
            let rslice = unsafe { slice::from_raw_parts(rptr.cast::<u8>(), total_readback) };
            let crc = crc32(rslice);
            if crc != expected_crc {
                let mismatch = rslice
                    .iter()
                    .zip(expected_concat.iter())
                    .position(|(a, b)| a != b);
                unsafe { ctx.device.unmap_memory(big_dst.memory) };
                return Err(format!(
                    "160 MiB boundary CRC mismatch: expected=0x{expected_crc:08X} actual=0x{crc:08X} first_diff_byte={mismatch:?}"
                ));
            }
            crc
        };
        // SAFETY: Paired with `map_memory`.
        unsafe { ctx.device.unmap_memory(big_dst.memory) };
        Ok(actual_crc)
    })();

    ctx.destroy_buffer(big_src);
    ctx.destroy_buffer(big_dst);
    let big_crc = big_res?;

    Ok(TestMetrics {
        frames: 2,
        crc32: Some(big_crc),
        vram_mb: Some(ctx.info.vram_mb),
        notes: format!(
            "16MiB SHM ok (0x{small_crc:08X}); 160MiB >128MiB boundary 16x64KiB ok (0x{big_crc:08X})"
        ),
        ..Default::default()
    })
}

fn submit_copy_regions(
    ctx: &VkContext,
    src: vk::Buffer,
    dst: vk::Buffer,
    regions: &[vk::BufferCopy],
    wd: &WatchdogHandle,
    wait_stage: &str,
    frame_idx: u64,
) -> Result<(), String> {
    let cbs = ctx.alloc_cmd_buffers(1)?;
    let cb = cbs[0];
    let fence = ctx.create_fence(false)?;

    let res = (|| -> Result<(), String> {
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: Valid primary command buffer.
        unsafe { ctx.device.begin_command_buffer(cb, &begin) }
            .map_err(|e| format!("vkBeginCommandBuffer failed: {e}"))?;
        // SAFETY: Recording valid copy + host-read barrier.
        unsafe {
            ctx.device.cmd_copy_buffer(cb, src, dst, regions);
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            ctx.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
            ctx.device
                .end_command_buffer(cb)
                .map_err(|e| format!("vkEndCommandBuffer failed: {e}"))?;
        }

        let cmd_slice = [cb];
        let submits = [vk::SubmitInfo::default().command_buffers(&cmd_slice)];
        // SAFETY: Command buffer ended and fence is unsignaled.
        unsafe { ctx.device.queue_submit(ctx.queue, &submits, fence) }
            .map_err(|e| format!("vkQueueSubmit(copy) failed: {e}"))?;

        wd.beat(wait_stage, frame_idx);
        // SAFETY: Valid fence submitted above.
        unsafe { ctx.device.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) }
            .map_err(|e| format!("vkWaitForFences({wait_stage}) failed: {e}"))?;
        Ok(())
    })();

    // SAFETY: Fence signaled or submission failed; clean up handles.
    unsafe {
        let _ = ctx.device.device_wait_idle();
        ctx.device.destroy_fence(fence, None);
        ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
    }
    res
}

// ---------------------------------------------------------------------------
// Test 3: vk_large_burst_upload (rapid 8 MiB bursts)
// ---------------------------------------------------------------------------

fn test_vk_large_burst_upload(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let (ctx, _) = match VkContext::new(&[], &[], &[], false, wd) {
        Ok(c) => c,
        Err(e) => {
            return CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            };
        }
    };

    match run_large_burst_upload_inner(&ctx, cfg, wd) {
        Ok(metrics) => CaseOutcome::Pass(metrics),
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics {
                vram_mb: Some(ctx.info.vram_mb),
                ..Default::default()
            },
        },
    }
}

fn run_large_burst_upload_inner(
    ctx: &VkContext,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    let burst_bytes = 8 * ONE_MIB;
    let burst_count: u64 = if cfg.stream_stress { 16 } else { 8 };
    let host_coherent =
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

    wd.beat("alloc_burst_buffers", 0);
    let src =
        ctx.create_buffer(burst_bytes as u64, vk::BufferUsageFlags::TRANSFER_SRC, host_coherent)?;
    let dev_buf = match ctx.create_buffer(
        burst_bytes as u64,
        vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    ) {
        Ok(b) => b,
        Err(e) => {
            ctx.destroy_buffer(src);
            return Err(e);
        }
    };
    let dst = match ctx.create_buffer(
        burst_bytes as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        host_coherent,
    ) {
        Ok(b) => b,
        Err(e) => {
            ctx.destroy_buffer(src);
            ctx.destroy_buffer(dev_buf);
            return Err(e);
        }
    };

    let cbs = match ctx.alloc_cmd_buffers(1) {
        Ok(v) => v,
        Err(e) => {
            ctx.destroy_buffer(src);
            ctx.destroy_buffer(dev_buf);
            ctx.destroy_buffer(dst);
            return Err(e);
        }
    };
    let cb = cbs[0];
    let fence = match ctx.create_fence(false) {
        Ok(f) => f,
        Err(e) => {
            unsafe { ctx.device.free_command_buffers(ctx.cmd_pool, &cbs) };
            ctx.destroy_buffer(src);
            ctx.destroy_buffer(dev_buf);
            ctx.destroy_buffer(dst);
            return Err(e);
        }
    };

    let res = (|| -> Result<TestMetrics, String> {
        // SAFETY: Persistently map `src` and `dst` across bursts to stress rapid coherent updates.
        let src_ptr = unsafe {
            ctx.device
                .map_memory(src.memory, 0, src.size, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("vkMapMemory(burst src) failed: {e}"))?;
        let dst_ptr = match unsafe {
            ctx.device
                .map_memory(dst.memory, 0, dst.size, vk::MemoryMapFlags::empty())
        } {
            Ok(p) => p,
            Err(e) => {
                unsafe { ctx.device.unmap_memory(src.memory) };
                return Err(format!("vkMapMemory(burst dst) failed: {e}"));
            }
        };

        let loop_res = (|| -> Result<TestMetrics, String> {
            let mut times_ms = Vec::with_capacity(burst_count as usize);
            let mut last_crc = 0u32;
            let total_start = Instant::now();

            for i in 0..burst_count {
                let iter_start = Instant::now();
                wd.beat("fill_8m_burst", i);
                let expected_crc = {
                    // SAFETY: Mapped `src` is valid for `burst_bytes` and GPU is idle for this buffer.
                    let s = unsafe { slice::from_raw_parts_mut(src_ptr.cast::<u8>(), burst_bytes) };
                    fill_prng_bytes(s, 0xB057_0000_0000_0001u64.wrapping_add(i * 0x1000_003B));
                    crc32(s)
                };

                wd.beat("record_and_submit_burst", i);
                // SAFETY: Previous iteration's fence completed; reset & record copy chain.
                unsafe {
                    ctx.device
                        .reset_fences(&[fence])
                        .map_err(|e| format!("vkResetFences failed: {e}"))?;
                    ctx.device
                        .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("vkResetCommandBuffer failed: {e}"))?;
                    let begin = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    ctx.device
                        .begin_command_buffer(cb, &begin)
                        .map_err(|e| format!("vkBeginCommandBuffer failed: {e}"))?;

                    let region = [vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: burst_bytes as u64,
                    }];
                    ctx.device
                        .cmd_copy_buffer(cb, src.buffer, dev_buf.buffer, &region);
                    let b1 = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                    ctx.device.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &b1,
                        &[],
                        &[],
                    );
                    ctx.device
                        .cmd_copy_buffer(cb, dev_buf.buffer, dst.buffer, &region);
                    let b2 = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)];
                    ctx.device.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &b2,
                        &[],
                        &[],
                    );
                    ctx.device
                        .end_command_buffer(cb)
                        .map_err(|e| format!("vkEndCommandBuffer failed: {e}"))?;

                    let cmd_slice = [cb];
                    let submits = [vk::SubmitInfo::default().command_buffers(&cmd_slice)];
                    ctx.device
                        .queue_submit(ctx.queue, &submits, fence)
                        .map_err(|e| format!("vkQueueSubmit(burst {i}) failed: {e}"))?;
                }

                wd.beat("wait_burst_fence", i);
                // SAFETY: Valid fence submitted above.
                unsafe { ctx.device.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) }
                    .map_err(|e| format!("vkWaitForFences(burst {i}) failed: {e}"))?;

                wd.beat("verify_burst_crc", i);
                let actual_crc = {
                    // SAFETY: Fence completed; `dst` is HOST_COHERENT.
                    let d = unsafe { slice::from_raw_parts(dst_ptr.cast::<u8>(), burst_bytes) };
                    crc32(d)
                };
                if actual_crc != expected_crc {
                    return Err(format!(
                        "8 MiB burst #{i} CRC mismatch: expected=0x{expected_crc:08X} actual=0x{actual_crc:08X}"
                    ));
                }
                last_crc = actual_crc;
                times_ms.push(iter_start.elapsed().as_secs_f64() * 1000.0);
            }

            let elapsed_s = total_start.elapsed().as_secs_f64().max(1e-6);
            let total_mib = (burst_count as f64) * 8.0;
            let mib_s = total_mib / elapsed_s;
            let (fps, p50_ms, p99_ms) = compute_frame_stats(&times_ms);
            Ok(TestMetrics {
                frames: burst_count,
                fps,
                p50_ms,
                p99_ms,
                crc32: Some(last_crc),
                vram_mb: Some(ctx.info.vram_mb),
                notes: format!(
                    "{burst_count}x8 MiB round-trip ok ({mib_s:.1} MiB/s upload+readback)"
                ),
                ..Default::default()
            })
        })();

        // SAFETY: Unmap before destroying buffers.
        unsafe {
            ctx.device.unmap_memory(src.memory);
            ctx.device.unmap_memory(dst.memory);
        }
        loop_res
    })();

    // SAFETY: Ensure GPU idle before destroying synchronization and buffers.
    unsafe {
        let _ = ctx.device.device_wait_idle();
        ctx.device.destroy_fence(fence, None);
        ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
    }
    ctx.destroy_buffer(src);
    ctx.destroy_buffer(dev_buf);
    ctx.destroy_buffer(dst);
    res
}

// ---------------------------------------------------------------------------
// Test 4: vk_compute_ssbo (inline SPIR-V over 1M elements)
// ---------------------------------------------------------------------------

fn test_vk_compute_ssbo(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let (ctx, _) = match VkContext::new(&[], &[], &[], false, wd) {
        Ok(c) => c,
        Err(e) => {
            return CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            };
        }
    };

    match run_compute_ssbo_inner(&ctx, wd) {
        Ok(metrics) => CaseOutcome::Pass(metrics),
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics {
                vram_mb: Some(ctx.info.vram_mb),
                ..Default::default()
            },
        },
    }
}

fn run_compute_ssbo_inner(ctx: &VkContext, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    const ELEM_COUNT: u32 = 1_048_576; // 1 Mi elements (4 MiB per SSBO)
    const ADD_VAL: u32 = 0x1357_9BDF;
    let buf_bytes = (ELEM_COUNT as u64) * 4;
    let host_coherent =
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

    wd.beat("alloc_ssbo", 0);
    let in_buf =
        ctx.create_buffer(buf_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, host_coherent)?;
    let out_buf = match ctx.create_buffer(
        buf_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        host_coherent,
    ) {
        Ok(b) => b,
        Err(e) => {
            ctx.destroy_buffer(in_buf);
            return Err(e);
        }
    };

    let res = (|| -> Result<TestMetrics, String> {
        wd.beat("fill_ssbo_input", 0);
        let mut expected = vec![0u32; ELEM_COUNT as usize];
        // SAFETY: `in_buf` is HOST_VISIBLE for `buf_bytes`.
        let in_ptr = unsafe {
            ctx.device
                .map_memory(in_buf.memory, 0, in_buf.size, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("vkMapMemory(in_buf) failed: {e}"))?;
        {
            // SAFETY: Aligned `u32` view over `ELEM_COUNT` elements (Vulkan guarantees >= 4B map align).
            let in_slice =
                unsafe { slice::from_raw_parts_mut(in_ptr.cast::<u32>(), ELEM_COUNT as usize) };
            fill_prng_u32(in_slice, 0xC000_0001_DEAD_BEEF);
            for (dst, &src_v) in expected.iter_mut().zip(in_slice.iter()) {
                *dst = src_v.wrapping_mul(3).wrapping_add(ADD_VAL);
            }
        }
        // SAFETY: Paired with `map_memory`.
        unsafe { ctx.device.unmap_memory(in_buf.memory) };
        let expected_crc = crc32_u32(&expected);

        wd.beat("create_compute_pipeline", 0);
        let shader = ctx.create_shader_module(COMPUTE_SPV)?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: Valid device and descriptor set layout bindings.
        let dsl = unsafe { ctx.device.create_descriptor_set_layout(&dsl_ci, None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout failed: {e}"))?;

        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(8)];
        let dsls = [dsl];
        let pl_ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&dsls)
            .push_constant_ranges(&push_ranges);
        // SAFETY: Valid device, descriptor set layout, and push constant range.
        let pipe_layout = unsafe { ctx.device.create_pipeline_layout(&pl_ci, None) }
            .map_err(|e| format!("vkCreatePipelineLayout failed: {e}"))?;

        let entry_name = CString::new("main").map_err(|e| e.to_string())?;
        let stage_ci = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(&entry_name);
        let cp_ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage_ci)
            .layout(pipe_layout)];
        // SAFETY: Valid compute shader module and pipeline layout.
        let pipelines =
            unsafe { ctx.device.create_compute_pipelines(vk::PipelineCache::null(), &cp_ci, None) }
                .map_err(|(_, e)| format!("vkCreateComputePipelines failed: {e}"))?;
        let pipeline = pipelines[0];

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(2)];
        let dp_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: Valid device and pool info.
        let dpool = unsafe { ctx.device.create_descriptor_pool(&dp_ci, None) }
            .map_err(|e| format!("vkCreateDescriptorPool failed: {e}"))?;
        let ds_ai = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(dpool)
            .set_layouts(&dsls);
        // SAFETY: Valid descriptor pool and layout.
        let dsets = unsafe { ctx.device.allocate_descriptor_sets(&ds_ai) }
            .map_err(|e| format!("vkAllocateDescriptorSets failed: {e}"))?;
        let dset = dsets[0];

        let in_info = [vk::DescriptorBufferInfo::default()
            .buffer(in_buf.buffer)
            .offset(0)
            .range(buf_bytes)];
        let out_info = [vk::DescriptorBufferInfo::default()
            .buffer(out_buf.buffer)
            .offset(0)
            .range(buf_bytes)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(dset)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&in_info),
            vk::WriteDescriptorSet::default()
                .dst_set(dset)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&out_info),
        ];
        // SAFETY: Descriptor set and buffers are live.
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };

        let cbs = ctx.alloc_cmd_buffers(1)?;
        let cb = cbs[0];
        let fence = ctx.create_fence(false)?;

        let run_res = (|| -> Result<TestMetrics, String> {
            wd.beat("dispatch_compute", 0);
            let dispatch_start = Instant::now();
            let push_data: [u32; 2] = [ADD_VAL, ELEM_COUNT];
            let push_bytes: &[u8] = bytemuck::cast_slice(&push_data);

            // SAFETY: Valid command buffer, compute pipeline, descriptor set, and push constants.
            unsafe {
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                ctx.device
                    .begin_command_buffer(cb, &begin)
                    .map_err(|e| format!("vkBeginCommandBuffer failed: {e}"))?;
                ctx.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                ctx.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe_layout,
                    0,
                    &[dset],
                    &[],
                );
                ctx.device.cmd_push_constants(
                    cb,
                    pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_bytes,
                );
                ctx.device.cmd_dispatch(cb, ELEM_COUNT.div_ceil(256), 1, 1);

                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                ctx.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
                ctx.device
                    .end_command_buffer(cb)
                    .map_err(|e| format!("vkEndCommandBuffer failed: {e}"))?;

                let cmd_slice = [cb];
                let submits = [vk::SubmitInfo::default().command_buffers(&cmd_slice)];
                ctx.device
                    .queue_submit(ctx.queue, &submits, fence)
                    .map_err(|e| format!("vkQueueSubmit(compute) failed: {e}"))?;
            }

            wd.beat("wait_compute_fence", 0);
            // SAFETY: Valid fence submitted above.
            unsafe { ctx.device.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) }
                .map_err(|e| format!("vkWaitForFences(compute) failed: {e}"))?;
            let gpu_ms = dispatch_start.elapsed().as_secs_f64() * 1000.0;

            wd.beat("verify_compute_crc", 0);
            // SAFETY: GPU compute completed; `out_buf` is HOST_COHERENT.
            let out_ptr = unsafe {
                ctx.device
                    .map_memory(out_buf.memory, 0, out_buf.size, vk::MemoryMapFlags::empty())
            }
            .map_err(|e| format!("vkMapMemory(out_buf) failed: {e}"))?;
            let actual_crc = {
                // SAFETY: Valid mapped `u32` buffer of `ELEM_COUNT` items.
                let out_slice =
                    unsafe { slice::from_raw_parts(out_ptr.cast::<u32>(), ELEM_COUNT as usize) };
                let crc = crc32_u32(out_slice);
                if crc != expected_crc {
                    let diff = out_slice
                        .iter()
                        .zip(expected.iter())
                        .enumerate()
                        .find(|(_, (a, b))| a != b)
                        .map(|(i, (a, b))| format!("idx={i} got=0x{a:08X} exp=0x{b:08X}"));
                    unsafe { ctx.device.unmap_memory(out_buf.memory) };
                    return Err(format!(
                        "compute SSBO CRC mismatch: expected=0x{expected_crc:08X} actual=0x{crc:08X} ({})",
                        diff.unwrap_or_default()
                    ));
                }
                crc
            };
            // SAFETY: Paired with `map_memory`.
            unsafe { ctx.device.unmap_memory(out_buf.memory) };

            Ok(TestMetrics {
                frames: 1,
                p50_ms: gpu_ms,
                p99_ms: gpu_ms,
                crc32: Some(actual_crc),
                vram_mb: Some(ctx.info.vram_mb),
                notes: format!(
                    "{ELEM_COUNT} u32 elements (out=in*3+0x{ADD_VAL:X}) ok in {gpu_ms:.2} ms"
                ),
                ..Default::default()
            })
        })();

        // SAFETY: Wait idle then destroy all pipeline/descriptor/sync handles in reverse order.
        unsafe {
            let _ = ctx.device.device_wait_idle();
            ctx.device.destroy_fence(fence, None);
            ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
            ctx.device.destroy_descriptor_pool(dpool, None);
            ctx.device.destroy_pipeline(pipeline, None);
            ctx.device.destroy_pipeline_layout(pipe_layout, None);
            ctx.device.destroy_descriptor_set_layout(dsl, None);
            ctx.device.destroy_shader_module(shader, None);
        }
        run_res
    })();

    ctx.destroy_buffer(in_buf);
    ctx.destroy_buffer(out_buf);
    res
}

// ---------------------------------------------------------------------------
// Test 5: vk_timeline_semaphores (200x multi-step GPU/host chain)
// ---------------------------------------------------------------------------

fn test_vk_timeline_semaphores(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let (ctx, _) = match VkContext::new(&[], &[], &[], false, wd) {
        Ok(c) => c,
        Err(e) => {
            return CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            };
        }
    };
    if !ctx.info.timeline_semaphore {
        return CaseOutcome::Fail {
            error: "device does not support Vulkan 1.2 timelineSemaphore".to_string(),
            metrics: TestMetrics {
                vram_mb: Some(ctx.info.vram_mb),
                ..Default::default()
            },
        };
    }

    match run_timeline_semaphores_inner(&ctx, wd) {
        Ok(metrics) => CaseOutcome::Pass(metrics),
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics {
                vram_mb: Some(ctx.info.vram_mb),
                ..Default::default()
            },
        },
    }
}

fn run_timeline_semaphores_inner(
    ctx: &VkContext,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    const ITERATIONS: u64 = 200;

    wd.beat("create_timeline_semaphore", 0);
    let mut type_ci = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut type_ci);
    // SAFETY: Valid device and timeline semaphore create info.
    let sem = unsafe { ctx.device.create_semaphore(&sem_ci, None) }
        .map_err(|e| format!("vkCreateSemaphore(TIMELINE) failed: {e}"))?;

    // Record a reusable minimal primary command buffer (empty begin/end) so every queue submit
    // carries a valid command buffer even on drivers that optimize empty submits differently.
    let cbs = match ctx.alloc_cmd_buffers(1) {
        Ok(v) => v,
        Err(e) => {
            unsafe { ctx.device.destroy_semaphore(sem, None) };
            return Err(e);
        }
    };
    let noop_cb = cbs[0];
    let cb_init = (|| -> Result<(), String> {
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
        // SAFETY: Valid primary command buffer.
        unsafe {
            ctx.device
                .begin_command_buffer(noop_cb, &begin)
                .map_err(|e| format!("vkBeginCommandBuffer(noop) failed: {e}"))?;
            ctx.device
                .end_command_buffer(noop_cb)
                .map_err(|e| format!("vkEndCommandBuffer(noop) failed: {e}"))?;
        }
        Ok(())
    })();
    if let Err(e) = cb_init {
        unsafe {
            ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
            ctx.device.destroy_semaphore(sem, None);
        }
        return Err(e);
    }

    let res = (|| -> Result<TestMetrics, String> {
        let mut iter_times_ms = Vec::with_capacity(ITERATIONS as usize);
        let sem_arr = [sem];
        let cb_arr = [noop_cb];
        let wait_stages = [vk::PipelineStageFlags::TOP_OF_PIPE];

        for iter in 0..ITERATIONS {
            let t0 = Instant::now();
            let base = iter * 3;
            let v1 = base + 1;
            let v2 = base + 2;
            let v3 = base + 3;

            // Step 1: GPU signal v1
            wd.beat("timeline_gpu_sig1", iter);
            {
                let sig_vals = [v1];
                let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                    .signal_semaphore_values(&sig_vals);
                let submit = [vk::SubmitInfo::default()
                    .command_buffers(&cb_arr)
                    .signal_semaphores(&sem_arr)
                    .push_next(&mut tl)];
                // SAFETY: Timeline semaphore value `v1` strictly exceeds previous counter.
                unsafe { ctx.device.queue_submit(ctx.queue, &submit, vk::Fence::null()) }
                    .map_err(|e| format!("iter {iter} GPU signal {v1} failed: {e}"))?;
            }

            // Step 2: GPU wait v1 & signal v2
            wd.beat("timeline_gpu_wait1_sig2", iter);
            {
                let wait_vals = [v1];
                let sig_vals = [v2];
                let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&wait_vals)
                    .signal_semaphore_values(&sig_vals);
                let submit = [vk::SubmitInfo::default()
                    .wait_semaphores(&sem_arr)
                    .wait_dst_stage_mask(&wait_stages)
                    .command_buffers(&cb_arr)
                    .signal_semaphores(&sem_arr)
                    .push_next(&mut tl)];
                // SAFETY: `v1` submitted above, `v2 > v1`.
                unsafe { ctx.device.queue_submit(ctx.queue, &submit, vk::Fence::null()) }
                    .map_err(|e| format!("iter {iter} GPU wait {v1}/sig {v2} failed: {e}"))?;
            }

            // Step 3: Host wait v2
            wd.beat("timeline_host_wait2", iter);
            {
                let wait_vals = [v2];
                let wi = vk::SemaphoreWaitInfo::default()
                    .semaphores(&sem_arr)
                    .values(&wait_vals);
                // SAFETY: `sem` is a valid timeline semaphore.
                unsafe { ctx.device.wait_semaphores(&wi, FENCE_TIMEOUT_NS) }
                    .map_err(|e| format!("iter {iter} host wait {v2} failed: {e}"))?;
                // SAFETY: Valid timeline semaphore.
                let counter = unsafe { ctx.device.get_semaphore_counter_value(sem) }
                    .map_err(|e| format!("iter {iter} get_semaphore_counter_value failed: {e}"))?;
                if counter < v2 {
                    return Err(format!(
                        "iter {iter} counter regression after host wait: got {counter}, expected >= {v2}"
                    ));
                }
            }

            // Step 4: GPU wait v2 & signal v3, then host verify v3
            wd.beat("timeline_gpu_wait2_sig3", iter);
            {
                let wait_vals = [v2];
                let sig_vals = [v3];
                let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&wait_vals)
                    .signal_semaphore_values(&sig_vals);
                let submit = [vk::SubmitInfo::default()
                    .wait_semaphores(&sem_arr)
                    .wait_dst_stage_mask(&wait_stages)
                    .command_buffers(&cb_arr)
                    .signal_semaphores(&sem_arr)
                    .push_next(&mut tl)];
                // SAFETY: `v2` reached, `v3 > v2`.
                unsafe { ctx.device.queue_submit(ctx.queue, &submit, vk::Fence::null()) }
                    .map_err(|e| format!("iter {iter} GPU wait {v2}/sig {v3} failed: {e}"))?;
            }

            wd.beat("timeline_host_wait3", iter);
            {
                let wait_vals = [v3];
                let wi = vk::SemaphoreWaitInfo::default()
                    .semaphores(&sem_arr)
                    .values(&wait_vals);
                // SAFETY: Valid timeline semaphore.
                unsafe { ctx.device.wait_semaphores(&wi, FENCE_TIMEOUT_NS) }
                    .map_err(|e| format!("iter {iter} host wait {v3} failed: {e}"))?;
                // SAFETY: Valid timeline semaphore.
                let counter = unsafe { ctx.device.get_semaphore_counter_value(sem) }
                    .map_err(|e| format!("iter {iter} get_semaphore_counter_value failed: {e}"))?;
                if counter != v3 {
                    return Err(format!(
                        "iter {iter} counter mismatch: got {counter}, expected {v3}"
                    ));
                }
            }

            iter_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let (fps, p50_ms, p99_ms) = compute_frame_stats(&iter_times_ms);
        Ok(TestMetrics {
            frames: ITERATIONS,
            fps,
            p50_ms,
            p99_ms,
            vram_mb: Some(ctx.info.vram_mb),
            notes: format!(
                "{ITERATIONS} chains (final counter={}) zero monotonic stalls",
                ITERATIONS * 3
            ),
            ..Default::default()
        })
    })();

    // SAFETY: Wait idle before destroying semaphore and command buffer.
    unsafe {
        let _ = ctx.device.device_wait_idle();
        ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
        ctx.device.destroy_semaphore(sem, None);
    }
    res
}

// ---------------------------------------------------------------------------
// Test 6: vk_wsi_swapchain_present
// ---------------------------------------------------------------------------

fn test_vk_wsi_swapchain_present(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    #[cfg(windows)]
    let inst_exts: &[&CStr] = &[ash::khr::surface::NAME, ash::khr::win32_surface::NAME];
    #[cfg(not(windows))]
    let inst_exts: &[&CStr] = &[ash::khr::surface::NAME, ash::ext::headless_surface::NAME];

    let req_dev_exts: &[&CStr] = &[ash::khr::swapchain::NAME];
    let opt_dev_exts: &[&CStr] = &[ash::khr::present_id::NAME, ash::khr::present_wait::NAME];

    let (ctx, enabled_inst_exts) =
        match VkContext::new(inst_exts, req_dev_exts, opt_dev_exts, true, wd) {
            Ok(c) => c,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        };

    #[cfg(windows)]
    let surface_ext_ok = enabled_inst_exts.iter().any(|e| e == "VK_KHR_win32_surface");
    #[cfg(not(windows))]
    let surface_ext_ok = enabled_inst_exts
        .iter()
        .any(|e| e == "VK_EXT_headless_surface");

    if !surface_ext_ok {
        #[cfg(not(windows))]
        {
            return CaseOutcome::Skip(
                "VK_EXT_headless_surface unavailable on this Linux Vulkan driver".to_string(),
            );
        }
        #[cfg(windows)]
        {
            return CaseOutcome::Fail {
                error: "VK_KHR_win32_surface instance extension not advertised".to_string(),
                metrics: TestMetrics {
                    vram_mb: Some(ctx.info.vram_mb),
                    ..Default::default()
                },
            };
        }
    }

    match run_wsi_swapchain_present_inner(&ctx, cfg, wd) {
        Ok(outcome) => outcome,
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics {
                vram_mb: Some(ctx.info.vram_mb),
                ..Default::default()
            },
        },
    }
}

struct SwapchainState {
    swapchain: vk::SwapchainKHR,
    extent: vk::Extent2D,
    format: vk::Format,
    present_mode: vk::PresentModeKHR,
    supports_transfer_src: bool,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    present_id_seq: u64,
}

impl SwapchainState {
    #[allow(clippy::too_many_arguments)]
    fn create(
        ctx: &VkContext,
        surface_loader: &ash::khr::surface::Instance,
        swapchain_loader: &ash::khr::swapchain::Device,
        surface: vk::SurfaceKHR,
        render_pass: vk::RenderPass,
        req_w: u32,
        req_h: u32,
        old_swapchain: vk::SwapchainKHR,
    ) -> Result<Self, String> {
        // SAFETY: Valid physical device and surface.
        let caps = unsafe {
            surface_loader.get_physical_device_surface_capabilities(ctx.info.phys, surface)
        }
        .map_err(|e| format!("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed: {e}"))?;
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(ctx.info.phys, surface) }
                .map_err(|e| format!("vkGetPhysicalDeviceSurfaceFormatsKHR failed: {e}"))?;
        let modes = unsafe {
            surface_loader.get_physical_device_surface_present_modes(ctx.info.phys, surface)
        }
        .map_err(|e| format!("vkGetPhysicalDeviceSurfacePresentModesKHR failed: {e}"))?;

        let chosen_fmt = formats
            .iter()
            .copied()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_UNORM
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| {
                formats
                    .iter()
                    .copied()
                    .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
            })
            .or_else(|| {
                formats
                    .iter()
                    .copied()
                    .find(|f| f.format == vk::Format::B8G8R8A8_SRGB)
            })
            .or_else(|| formats.first().copied())
            .ok_or_else(|| "surface reported zero supported formats".to_string())?;

        // Prefer MAILBOX -> IMMEDIATE -> FIFO so DirectZeroCopy + encoder backpressure is exercised
        // without artificially capping throughput at 60 Hz during stress tests.
        let present_mode = [
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
            vk::PresentModeKHR::FIFO,
        ]
        .into_iter()
        .find(|m| modes.contains(m))
        .unwrap_or(vk::PresentModeKHR::FIFO);

        let extent = if caps.current_extent.width != u32::MAX
            && caps.current_extent.width > 0
            && caps.current_extent.height > 0
        {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: req_w.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: req_h.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        let max_img = if caps.max_image_count == 0 {
            8
        } else {
            caps.max_image_count
        };
        let min_image_count = 3u32.clamp(caps.min_image_count, max_img);

        let supports_transfer_src = caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC);
        let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if supports_transfer_src {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }

        let composite_alpha = if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
        {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        } else {
            vk::CompositeAlphaFlagsKHR::INHERIT
        };

        let sci = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(min_image_count)
            .image_format(chosen_fmt.format)
            .image_color_space(chosen_fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        // SAFETY: Valid swapchain create info referencing live `surface`.
        let swapchain = unsafe { swapchain_loader.create_swapchain(&sci, None) }
            .map_err(|e| format!("vkCreateSwapchainKHR({}x{}) failed: {e}", extent.width, extent.height))?;

        let images = match unsafe { swapchain_loader.get_swapchain_images(swapchain) } {
            Ok(v) if !v.is_empty() => v,
            Ok(_) => {
                unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                return Err("vkGetSwapchainImagesKHR returned 0 images".to_string());
            }
            Err(e) => {
                unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                return Err(format!("vkGetSwapchainImagesKHR failed: {e}"));
            }
        };

        let mut views = Vec::with_capacity(images.len());
        let mut framebuffers = Vec::with_capacity(images.len());
        for &img in &images {
            let iv_ci = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(chosen_fmt.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: Valid swapchain image.
            let view = match unsafe { ctx.device.create_image_view(&iv_ci, None) } {
                Ok(v) => v,
                Err(e) => {
                    for fb in framebuffers {
                        unsafe { ctx.device.destroy_framebuffer(fb, None) };
                    }
                    for v in views {
                        unsafe { ctx.device.destroy_image_view(v, None) };
                    }
                    unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                    return Err(format!("vkCreateImageView failed: {e}"));
                }
            };
            views.push(view);

            let att = [view];
            let fb_ci = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&att)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            // SAFETY: Valid render pass and image view matching `extent`.
            let fb = match unsafe { ctx.device.create_framebuffer(&fb_ci, None) } {
                Ok(f) => f,
                Err(e) => {
                    for f in framebuffers {
                        unsafe { ctx.device.destroy_framebuffer(f, None) };
                    }
                    for v in views {
                        unsafe { ctx.device.destroy_image_view(v, None) };
                    }
                    unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                    return Err(format!("vkCreateFramebuffer failed: {e}"));
                }
            };
            framebuffers.push(fb);
        }

        Ok(Self {
            swapchain,
            extent,
            format: chosen_fmt.format,
            present_mode,
            supports_transfer_src,
            images,
            views,
            framebuffers,
            present_id_seq: 0,
        })
    }

    fn destroy(
        self,
        ctx: &VkContext,
        swapchain_loader: &ash::khr::swapchain::Device,
    ) {
        // SAFETY: Caller has ensured device/queue work on this swapchain is idle.
        unsafe {
            for fb in self.framebuffers {
                ctx.device.destroy_framebuffer(fb, None);
            }
            for v in self.views {
                ctx.device.destroy_image_view(v, None);
            }
            swapchain_loader.destroy_swapchain(self.swapchain, None);
        }
    }
}

fn vk_format_name(fmt: vk::Format) -> &'static str {
    match fmt {
        vk::Format::B8G8R8A8_UNORM => "BGRA8_UNORM",
        vk::Format::B8G8R8A8_SRGB => "BGRA8_SRGB",
        vk::Format::R8G8B8A8_UNORM => "RGBA8_UNORM",
        vk::Format::R8G8B8A8_SRGB => "RGBA8_SRGB",
        _ => "VK_FORMAT_OTHER",
    }
}

fn vk_present_mode_name(mode: vk::PresentModeKHR) -> &'static str {
    match mode {
        vk::PresentModeKHR::IMMEDIATE => "IMMEDIATE",
        vk::PresentModeKHR::MAILBOX => "MAILBOX",
        vk::PresentModeKHR::FIFO => "FIFO",
        vk::PresentModeKHR::FIFO_RELAXED => "FIFO_RELAXED",
        _ => "OTHER",
    }
}

fn create_wsi_render_pass(
    ctx: &VkContext,
    format: vk::Format,
) -> Result<vk::RenderPass, String> {
    // End in COLOR_ATTACHMENT_OPTIMAL so we can transition either directly to PRESENT_SRC_KHR
    // or to TRANSFER_SRC_OPTIMAL -> readback -> PRESENT_SRC_KHR cleanly within one command buffer.
    let attachments = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let color_refs = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_refs)];
    let deps = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
    let rp_ci = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&deps);
    // SAFETY: Valid render pass description.
    unsafe { ctx.device.create_render_pass(&rp_ci, None) }
        .map_err(|e| format!("vkCreateRenderPass failed: {e}"))
}

fn create_wsi_graphics_pipeline(
    ctx: &VkContext,
    render_pass: vk::RenderPass,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let vert_mod = ctx.create_shader_module(FULLSCREEN_VERT_SPV)?;
    let frag_mod = match ctx.create_shader_module(ANIMATED_FRAG_SPV) {
        Ok(m) => m,
        Err(e) => {
            unsafe { ctx.device.destroy_shader_module(vert_mod, None) };
            return Err(e);
        }
    };

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(16)];
    let pl_ci = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges);
    // SAFETY: Valid pipeline layout info.
    let layout = match unsafe { ctx.device.create_pipeline_layout(&pl_ci, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe {
                ctx.device.destroy_shader_module(frag_mod, None);
                ctx.device.destroy_shader_module(vert_mod, None);
            }
            return Err(format!("vkCreatePipelineLayout(graphics) failed: {e}"));
        }
    };

    let entry_name = match CString::new("main") {
        Ok(c) => c,
        Err(e) => {
            unsafe {
                ctx.device.destroy_pipeline_layout(layout, None);
                ctx.device.destroy_shader_module(frag_mod, None);
                ctx.device.destroy_shader_module(vert_mod, None);
            }
            return Err(e.to_string());
        }
    };

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let color_blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let gp_ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0)];

    // SAFETY: All pipeline state structs and shader modules are valid.
    let pipe_res =
        unsafe { ctx.device.create_graphics_pipelines(vk::PipelineCache::null(), &gp_ci, None) };

    // SAFETY: Shader modules can be destroyed immediately after pipeline creation.
    unsafe {
        ctx.device.destroy_shader_module(frag_mod, None);
        ctx.device.destroy_shader_module(vert_mod, None);
    }

    match pipe_res {
        Ok(pipes) => Ok((layout, pipes[0])),
        Err((_, e)) => {
            unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
            Err(format!("vkCreateGraphicsPipelines failed: {e}"))
        }
    }
}

fn run_wsi_swapchain_present_inner(
    ctx: &VkContext,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<CaseOutcome, String> {
    let surface_loader = ash::khr::surface::Instance::new(&ctx._entry, &ctx.instance);
    let swapchain_loader = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);
    let present_wait_loader = if ctx.present_wait_enabled {
        Some(ash::khr::present_wait::Device::new(&ctx.instance, &ctx.device))
    } else {
        None
    };

    wd.beat("create_window_and_surface", 0);

    #[cfg(windows)]
    let mut window = crate::win32_window::TestWindow::new(
        "Helios GPU Suite - Vulkan WSI",
        cfg.width,
        cfg.height,
        cfg.fullscreen,
    )?;

    #[cfg(windows)]
    let surface = {
        let win32_loader = ash::khr::win32_surface::Instance::new(&ctx._entry, &ctx.instance);
        let ci = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(window.hinstance() as vk::HINSTANCE)
            .hwnd(window.hwnd() as vk::HWND);
        // SAFETY: `window` holds a live Win32 HWND/HINSTANCE for the entire test scope.
        unsafe { win32_loader.create_win32_surface(&ci, None) }
            .map_err(|e| format!("vkCreateWin32SurfaceKHR failed: {e}"))?
    };

    #[cfg(not(windows))]
    let surface = {
        let headless_loader =
            ash::ext::headless_surface::Instance::new(&ctx._entry, &ctx.instance);
        let ci = vk::HeadlessSurfaceCreateInfoEXT::default();
        // SAFETY: Valid headless surface create info.
        unsafe { headless_loader.create_headless_surface(&ci, None) }
            .map_err(|e| format!("vkCreateHeadlessSurfaceEXT failed: {e}"))?
    };

    let res = (|| -> Result<CaseOutcome, String> {
        // SAFETY: Valid physical device, queue family, and surface.
        let supported = unsafe {
            surface_loader.get_physical_device_surface_support(
                ctx.info.phys,
                ctx.info.queue_family_index,
                surface,
            )
        }
        .map_err(|e| format!("vkGetPhysicalDeviceSurfaceSupportKHR failed: {e}"))?;
        if !supported {
            #[cfg(not(windows))]
            {
                return Ok(CaseOutcome::Skip(format!(
                    "VK_EXT_headless_surface presentation not supported on queue family {} ({})",
                    ctx.info.queue_family_index, ctx.info.name
                )));
            }
            #[cfg(windows)]
            {
                return Err(format!(
                    "queue family {} does not support presentation to Win32 surface",
                    ctx.info.queue_family_index
                ));
            }
        }

        // Determine surface format first so RenderPass matches swapchain format.
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(ctx.info.phys, surface) }
                .map_err(|e| format!("vkGetPhysicalDeviceSurfaceFormatsKHR failed: {e}"))?;
        let chosen_fmt = formats
            .iter()
            .copied()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
            .or_else(|| {
                formats
                    .iter()
                    .copied()
                    .find(|f| f.format == vk::Format::B8G8R8A8_SRGB)
            })
            .or_else(|| formats.first().copied())
            .ok_or_else(|| "surface returned no formats".to_string())?;

        wd.beat("create_render_pass_pipeline", 0);
        let render_pass = create_wsi_render_pass(ctx, chosen_fmt.format)?;
        let (pipe_layout, pipeline) = match create_wsi_graphics_pipeline(ctx, render_pass) {
            Ok(p) => p,
            Err(e) => {
                unsafe { ctx.device.destroy_render_pass(render_pass, None) };
                return Err(e);
            }
        };

        wd.beat("create_swapchain", 0);
        let mut sc = match SwapchainState::create(
            ctx,
            &surface_loader,
            &swapchain_loader,
            surface,
            render_pass,
            cfg.width,
            cfg.height,
            vk::SwapchainKHR::null(),
        ) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    ctx.device.destroy_pipeline(pipeline, None);
                    ctx.device.destroy_pipeline_layout(pipe_layout, None);
                    ctx.device.destroy_render_pass(render_pass, None);
                }
                return Err(e);
            }
        };

        const MAX_IN_FLIGHT: usize = 2;
        let cbs = ctx.alloc_cmd_buffers(MAX_IN_FLIGHT as u32)?;
        let mut img_avail = Vec::with_capacity(MAX_IN_FLIGHT);
        let mut render_done = Vec::with_capacity(MAX_IN_FLIGHT);
        let mut in_flight = Vec::with_capacity(MAX_IN_FLIGHT);
        let sem_ci = vk::SemaphoreCreateInfo::default();
        for _ in 0..MAX_IN_FLIGHT {
            // SAFETY: Valid device.
            let s1 = unsafe { ctx.device.create_semaphore(&sem_ci, None) }
                .map_err(|e| format!("vkCreateSemaphore failed: {e}"))?;
            let s2 = unsafe { ctx.device.create_semaphore(&sem_ci, None) }
                .map_err(|e| format!("vkCreateSemaphore failed: {e}"))?;
            let f = ctx.create_fence(true)?;
            img_avail.push(s1);
            render_done.push(s2);
            in_flight.push(f);
        }

        // Readback buffer sized for the initial swapchain extent (used on frame 1 and frame 10).
        let readback_bytes =
            (sc.extent.width as u64) * (sc.extent.height as u64) * 4;
        let readback_buf = if sc.supports_transfer_src {
            Some(ctx.create_buffer(
                readback_bytes.max(4),
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?)
        } else {
            None
        };

        let total_frames = u64::from(cfg.effective_frames(1000).max(2));
        let capture_f1: u64 = 1;
        let capture_f10: u64 = 10u64.min(total_frames - 1);
        let resize_shrink_frame: Option<u64> = if cfg.stream_stress && total_frames >= 60 {
            Some(total_frames / 3)
        } else {
            None
        };
        let resize_restore_frame: Option<u64> = if cfg.stream_stress && total_frames >= 60 {
            Some((total_frames * 2) / 3)
        } else {
            None
        };

        let loop_res = (|| -> Result<TestMetrics, String> {
            let mut frame_times_ms = Vec::with_capacity(total_frames as usize);
            let mut fc_f1 = None;
            let mut fc_f10 = None;
            let mut resizes_done = 0u32;

            let recreate_sc = |sc_cur: &mut SwapchainState,
                               target_w: u32,
                               target_h: u32|
             -> Result<(), String> {
                // SAFETY: Wait idle before replacing swapchain.
                unsafe { ctx.device.device_wait_idle() }
                    .map_err(|e| format!("vkDeviceWaitIdle(resize) failed: {e}"))?;
                let old_handle = sc_cur.swapchain;
                let next = SwapchainState::create(
                    ctx,
                    &surface_loader,
                    &swapchain_loader,
                    surface,
                    render_pass,
                    target_w,
                    target_h,
                    old_handle,
                )?;
                let prev = std::mem::replace(sc_cur, next);
                prev.destroy(ctx, &swapchain_loader);
                Ok(())
            };

            for frame in 0..total_frames {
                let frame_start = Instant::now();

                #[cfg(windows)]
                {
                    if !window.pump_messages() {
                        return Err(format!("Win32 window received WM_QUIT at frame {frame}"));
                    }
                }

                // Mid-test resize sequence in `--stream-stress`: 1920x1080 -> 1280x720 -> 1920x1080
                if Some(frame) == resize_shrink_frame {
                    wd.beat("resize_1280x720", frame);
                    #[cfg(windows)]
                    if !window.is_fullscreen() {
                        window.resize(1280, 720)?;
                    }
                    recreate_sc(&mut sc, 1280, 720)?;
                    resizes_done += 1;
                } else if Some(frame) == resize_restore_frame {
                    wd.beat("resize_restore", frame);
                    #[cfg(windows)]
                    if !window.is_fullscreen() {
                        window.resize(cfg.width, cfg.height)?;
                    }
                    recreate_sc(&mut sc, cfg.width, cfg.height)?;
                    resizes_done += 1;
                }

                let slot = (frame as usize) % MAX_IN_FLIGHT;
                wd.beat("wait_in_flight_fence", frame);
                // SAFETY: Valid fence for `slot`.
                unsafe {
                    ctx.device
                        .wait_for_fences(&[in_flight[slot]], true, FENCE_TIMEOUT_NS)
                }
                .map_err(|e| format!("vkWaitForFences(slot={slot}, frame={frame}) failed: {e}"))?;

                // Acquire next swapchain image (handle OUT_OF_DATE with one recreate).
                let image_index = {
                    wd.beat("acquire", frame);
                    // SAFETY: `img_avail[slot]` is unsignaled after previous frame's fence completed.
                    match unsafe {
                        swapchain_loader.acquire_next_image(
                            sc.swapchain,
                            FENCE_TIMEOUT_NS,
                            img_avail[slot],
                            vk::Fence::null(),
                        )
                    } {
                        Ok((idx, _suboptimal)) => idx,
                        Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                            wd.beat("recreate_on_acquire", frame);
                            let (w, h) = (sc.extent.width, sc.extent.height);
                            recreate_sc(&mut sc, w, h)?;
                            resizes_done += 1;
                            // SAFETY: Retry acquire on recreated swapchain.
                            unsafe {
                                swapchain_loader.acquire_next_image(
                                    sc.swapchain,
                                    FENCE_TIMEOUT_NS,
                                    img_avail[slot],
                                    vk::Fence::null(),
                                )
                            }
                            .map_err(|e| {
                                format!("vkAcquireNextImageKHR(retry, frame={frame}) failed: {e}")
                            })?
                            .0
                        }
                        Err(e) => {
                            return Err(format!(
                                "vkAcquireNextImageKHR(frame={frame}) failed: {e}"
                            ));
                        }
                    }
                };

                let do_readback = (frame == capture_f1 || frame == capture_f10)
                    && readback_buf.as_ref().is_some_and(|rb| {
                        rb.size >= (sc.extent.width as u64) * (sc.extent.height as u64) * 4
                    });

                let cb = cbs[slot];
                // SAFETY: Reset fence & command buffer only after acquire succeeded.
                unsafe {
                    ctx.device
                        .reset_fences(&[in_flight[slot]])
                        .map_err(|e| format!("vkResetFences failed: {e}"))?;
                    ctx.device
                        .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("vkResetCommandBuffer failed: {e}"))?;
                    let begin = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    ctx.device
                        .begin_command_buffer(cb, &begin)
                        .map_err(|e| format!("vkBeginCommandBuffer failed: {e}"))?;

                    let clear_vals = [vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [0.05, 0.08, 0.14, 1.0],
                        },
                    }];
                    let rp_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(render_pass)
                        .framebuffer(sc.framebuffers[image_index as usize])
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: sc.extent,
                        })
                        .clear_values(&clear_vals);
                    ctx.device
                        .cmd_begin_render_pass(cb, &rp_begin, vk::SubpassContents::INLINE);
                    ctx.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    let vp = [vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: sc.extent.width as f32,
                        height: sc.extent.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }];
                    let scissor = [vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: sc.extent,
                    }];
                    ctx.device.cmd_set_viewport(cb, 0, &vp);
                    ctx.device.cmd_set_scissor(cb, 0, &scissor);

                    let pc: [u32; 4] = [frame as u32, sc.extent.width, sc.extent.height, 0];
                    ctx.device.cmd_push_constants(
                        cb,
                        pipe_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::cast_slice(&pc),
                    );
                    ctx.device.cmd_draw(cb, 3, 1, 0, 0);
                    ctx.device.cmd_end_render_pass(cb);

                    let img = sc.images[image_index as usize];
                    let subresource = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };

                    if do_readback {
                        if let Some(ref rb) = readback_buf {
                            let to_src = [vk::ImageMemoryBarrier::default()
                                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(img)
                                .subresource_range(subresource)
                                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                            ctx.device.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(),
                                &[],
                                &[],
                                &to_src,
                            );

                            let copy_region = [vk::BufferImageCopy::default()
                                .buffer_offset(0)
                                .buffer_row_length(0)
                                .buffer_image_height(0)
                                .image_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                                .image_extent(vk::Extent3D {
                                    width: sc.extent.width,
                                    height: sc.extent.height,
                                    depth: 1,
                                })];
                            ctx.device.cmd_copy_image_to_buffer(
                                cb,
                                img,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                rb.buffer,
                                &copy_region,
                            );

                            let to_present = [vk::ImageMemoryBarrier::default()
                                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(img)
                                .subresource_range(subresource)
                                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                                .dst_access_mask(vk::AccessFlags::empty())];
                            let host_bar = [vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::HOST_READ)];
                            ctx.device.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE
                                    | vk::PipelineStageFlags::HOST,
                                vk::DependencyFlags::empty(),
                                &host_bar,
                                &[],
                                &to_present,
                            );
                        }
                    } else {
                        let to_present = [vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(img)
                            .subresource_range(subresource)
                            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                            .dst_access_mask(vk::AccessFlags::empty())];
                        ctx.device.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &to_present,
                        );
                    }

                    ctx.device
                        .end_command_buffer(cb)
                        .map_err(|e| format!("vkEndCommandBuffer failed: {e}"))?;
                }

                // Submit
                wd.beat("submit", frame);
                {
                    let wait_sems = [img_avail[slot]];
                    let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
                    let sig_sems = [render_done[slot]];
                    let cmd_slice = [cb];
                    let submits = [vk::SubmitInfo::default()
                        .wait_semaphores(&wait_sems)
                        .wait_dst_stage_mask(&wait_stages)
                        .command_buffers(&cmd_slice)
                        .signal_semaphores(&sig_sems)];
                    // SAFETY: Command buffer recorded and semaphores valid.
                    unsafe { ctx.device.queue_submit(ctx.queue, &submits, in_flight[slot]) }
                        .map_err(|e| format!("vkQueueSubmit(frame={frame}) failed: {e}"))?;
                }

                // If this is a readback frame (frame 1 or frame 10), wait for the GPU copy now and inspect CRC32!
                if do_readback {
                    if let Some(ref rb) = readback_buf {
                        wd.beat("readback_wait_fence", frame);
                        // SAFETY: Valid fence submitted above.
                        unsafe {
                            ctx.device.wait_for_fences(
                                &[in_flight[slot]],
                                true,
                                FENCE_TIMEOUT_NS,
                            )
                        }
                        .map_err(|e| {
                            format!("vkWaitForFences(readback frame={frame}) failed: {e}")
                        })?;

                        let byte_len =
                            (sc.extent.width as usize) * (sc.extent.height as usize) * 4;
                        // SAFETY: GPU transfer completed; `rb` is HOST_COHERENT.
                        let rptr = unsafe {
                            ctx.device
                                .map_memory(rb.memory, 0, rb.size, vk::MemoryMapFlags::empty())
                        }
                        .map_err(|e| format!("vkMapMemory(wsi readback) failed: {e}"))?;
                        let check = {
                            // SAFETY: Mapped memory covers `byte_len` bytes.
                            let px = unsafe { slice::from_raw_parts(rptr.cast::<u8>(), byte_len) };
                            inspect_packed_frame(px, sc.extent.width, sc.extent.height)
                        };
                        // SAFETY: Paired with `map_memory`.
                        unsafe { ctx.device.unmap_memory(rb.memory) };

                        verify_non_blank(&check)
                            .map_err(|e| format!("frame {frame} readback check failed: {e}"))?;
                        if frame == capture_f1 {
                            fc_f1 = Some(check);
                        } else if frame == capture_f10 {
                            fc_f10 = Some(check);
                        }
                    }
                }

                // Present
                wd.beat("present", frame);
                sc.present_id_seq += 1;
                let cur_present_id = sc.present_id_seq;
                let present_ids = [cur_present_id];
                let mut present_id_info =
                    vk::PresentIdKHR::default().present_ids(&present_ids);

                let wait_sems = [render_done[slot]];
                let swapchains = [sc.swapchain];
                let indices = [image_index];
                let mut pi = vk::PresentInfoKHR::default()
                    .wait_semaphores(&wait_sems)
                    .swapchains(&swapchains)
                    .image_indices(&indices);
                if present_wait_loader.is_some() {
                    pi = pi.push_next(&mut present_id_info);
                }

                // SAFETY: Valid swapchain, acquired image index, and signaled semaphore.
                let present_res = unsafe { swapchain_loader.queue_present(ctx.queue, &pi) };
                match present_res {
                    Ok(_suboptimal) => {}
                    Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                        wd.beat("recreate_on_present", frame);
                        let (w, h) = (sc.extent.width, sc.extent.height);
                        recreate_sc(&mut sc, w, h)?;
                        resizes_done += 1;
                    }
                    Err(e) => {
                        return Err(format!("vkQueuePresentKHR(frame={frame}) failed: {e}"));
                    }
                }

                // Wait for presentation completion (keeps 1 frame pipelined when VK_KHR_present_wait is active).
                wd.beat("wait_present", frame);
                if let Some(ref pw) = present_wait_loader {
                    if cur_present_id > 1 {
                        // SAFETY: `cur_present_id - 1` was submitted on the current `sc.swapchain`.
                        if let Err(e) = unsafe {
                            pw.wait_for_present(sc.swapchain, cur_present_id - 1, FENCE_TIMEOUT_NS)
                        } {
                            if e != vk::Result::ERROR_OUT_OF_DATE_KHR {
                                return Err(format!(
                                    "vkWaitForPresentKHR(frame={frame}, id={}) failed: {e}",
                                    cur_present_id - 1
                                ));
                            }
                        }
                    }
                }

                frame_times_ms.push(frame_start.elapsed().as_secs_f64() * 1000.0);
            }

            // Verify readback frames changed and are non-blank.
            let mut unique_frames = 0u32;
            let mut reported_crc = None;
            let readback_note = match (fc_f1, fc_f10) {
                (Some(f1), Some(f10)) => {
                    verify_frame_change(&f1, &f10, true)?;
                    unique_frames = 2;
                    reported_crc = Some(f10.crc32);
                    format!("f1=0x{:08X} f10=0x{:08X}", f1.crc32, f10.crc32)
                }
                (Some(f1), None) => {
                    unique_frames = 1;
                    reported_crc = Some(f1.crc32);
                    format!("f1=0x{:08X}", f1.crc32)
                }
                _ => "readback-skipped(no TRANSFER_SRC)".to_string(),
            };

            let (fps, p50_ms, p99_ms) = compute_frame_stats(&frame_times_ms);
            Ok(TestMetrics {
                frames: total_frames,
                fps,
                p50_ms,
                p99_ms,
                crc32: reported_crc,
                unique_frames,
                vram_mb: Some(ctx.info.vram_mb),
                notes: format!(
                    "{}x{} {} {} | {} | resizes={} pwait={}",
                    sc.extent.width,
                    sc.extent.height,
                    vk_format_name(sc.format),
                    vk_present_mode_name(sc.present_mode),
                    readback_note,
                    resizes_done,
                    present_wait_loader.is_some(),
                ),
            })
        })();

        // SAFETY: Wait idle before tearing down swapchain, sync, readback, and pipeline objects.
        unsafe {
            let _ = ctx.device.device_wait_idle();
        }
        if let Some(rb) = readback_buf {
            ctx.destroy_buffer(rb);
        }
        unsafe {
            for s in img_avail {
                ctx.device.destroy_semaphore(s, None);
            }
            for s in render_done {
                ctx.device.destroy_semaphore(s, None);
            }
            for f in in_flight {
                ctx.device.destroy_fence(f, None);
            }
            ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
        }
        sc.destroy(ctx, &swapchain_loader);
        unsafe {
            ctx.device.destroy_pipeline(pipeline, None);
            ctx.device.destroy_pipeline_layout(pipe_layout, None);
            ctx.device.destroy_render_pass(render_pass, None);
        }

        loop_res.map(CaseOutcome::Pass)
    })();

    // SAFETY: Swapchain destroyed above; now safe to destroy surface (before `window` drops).
    unsafe {
        surface_loader.destroy_surface(surface, None);
    }
    let _ = &ctx.enabled_device_exts;
    res
}

// ---------------------------------------------------------------------------
// Unit tests (compile & run cleanly without GPU hardware)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_spirv_headers_valid() {
        for (name, spv) in [
            ("COMPUTE_SPV", COMPUTE_SPV),
            ("FULLSCREEN_VERT_SPV", FULLSCREEN_VERT_SPV),
            ("ANIMATED_FRAG_SPV", ANIMATED_FRAG_SPV),
        ] {
            assert!(spv.len() >= 16, "{name} too short");
            assert_eq!(spv[0], 0x0723_0203, "{name} invalid SPIR-V magic");
        }
    }

    #[test]
    fn prng_deterministic_and_compute_transform() {
        let mut a = vec![0u32; 1024];
        let mut b = vec![0u32; 1024];
        fill_prng_u32(&mut a, 42);
        fill_prng_u32(&mut b, 42);
        assert_eq!(a, b);
        assert_ne!(crc32_u32(&a), 0);

        let mut c = vec![0u32; 1024];
        fill_prng_u32(&mut c, 43);
        assert_ne!(a, c);

        let add_val = 0x1357_9BDFu32;
        let transformed: Vec<u32> = a
            .iter()
            .map(|&v| v.wrapping_mul(3).wrapping_add(add_val))
            .collect();
        assert_ne!(crc32_u32(&transformed), crc32_u32(&a));
    }
}
