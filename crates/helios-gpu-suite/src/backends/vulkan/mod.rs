//! Vulkan 1.2/1.3+ deep test suite backend for Helios (`vulkan-1.dll` / `libvulkan.so.1` via `ash`).
//!
//! 255 real, deterministic GPU tests organized into 7 submodules:
//! - `sync_ordering` (40 tests: `vk_sync_*`, `vk_order_*`) — fences, binary & timeline semaphores,
//!   out-of-order submits, VkEvent, RAW/WAR/WAW hazards, Compute<->Graphics, COHERENT_SHM torture,
//!   4-thread parallel recording & serialized submits.
//! - `memory_shm` (34 tests: `vk_mem_*`) — 4B..140MB size matrix, suballocation, aliasing,
//!   HostShadow 1,024-page sparse dirty-page test, non-coherent flush/invalidate, BDA, churn.
//! - `formats_images` (38 tests: `vk_fmt_*`) — 16 color formats, depth/stencil ops, 9-level mipchain,
//!   2D_ARRAY, CUBE, 3D, subrect pitch copies, blit nearest/linear/flip-Y, MSAA 2x/4x, MRT 4/8.
//! - `pipelines_compute` (45 tests: `vk_pipe_*`, `vk_compute_*`) — blend modes, rasterizer states,
//!   indexed/instanced/indirect draws, 128B push constants, UBO/dynamic UBO/SSBO/storage images,
//!   samplers, descriptor churn, shared-memory reduction, atomicAdd, 2D/3D compute, occlusion &
//!   timestamp queries, pipeline cache, specialization constants, conditional rendering.
//! - `modern_ext` (44 tests) — Vulkan 1.3 `synchronization2`, `dynamic_rendering` (MRT, MSAA resolve,
//!   LOAD_OP_LOAD, secondary CBs), `VK_EXT_extended_dynamic_state`, bindless `descriptor_indexing`
//!   (`PARTIALLY_BOUND`, `UPDATE_AFTER_BIND`, 256-texture array), `VK_KHR_push_descriptor`,
//!   `VK_EXT_robustness2` null descriptors, `VK_EXT_transform_feedback`, HostShadow 64x rapid cycles.
//! - `compressed_tess` (38 tests) — BC1/BC2/BC3/BC4/BC5/BC6H/BC7 (+ sRGB & mipchains), TCS+TES
//!   triangle/quad tessellation, layered & multi-viewport GS, shadow-map D32 PCF, Reverse-Z,
//!   subgroups, `vkCmdDrawIndexedIndirectCount`, pipeline statistics, SNORM/UNORM16/SINT/UINT16/CUBE_ARRAY.
//! - `wsi_stress` (16 tests: `vk_device_info`, `vk_wsi_*`, `vk_stress_*`) — device enumeration,
//!   surface caps, animated swapchain present + CRC verification, 5-step resize matrix, present modes,
//!   swapchain recreation, present_wait pacing, device lifecycle, rapid bursts & VRAM pressure.

pub mod compressed_tess;
pub mod fixture;
pub mod formats_images;
pub mod memory_shm;
pub mod modern_ext;
pub mod pipelines_compute;
pub mod spirv;
pub mod sync_ordering;
pub mod wsi_stress;

use crate::backends::vulkan::fixture::{VkFixture, API_NAME};
use crate::backends::vulkan::sync_ordering::FixtureCaseFn;
use crate::backends::{run_case, CaseOutcome};
use crate::report::{SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;

fn all_fixture_cases() -> impl Iterator<Item = (&'static str, FixtureCaseFn)> {
    sync_ordering::CASES
        .iter()
        .copied()
        .chain(memory_shm::CASES.iter().copied())
        .chain(formats_images::CASES.iter().copied())
        .chain(pipelines_compute::CASES.iter().copied())
        .chain(modern_ext::CASES.iter().copied())
        .chain(compressed_tess::CASES.iter().copied())
        .chain(wsi_stress::FIXTURE_STRESS_CASES.iter().copied())
}

/// Run all Vulkan tests matching `cfg.matches_test(...)`.
pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut results = Vec::new();

    // 1. Run `vk_device_info` first if matched.
    if let Some(&(name, func)) = wsi_stress::STANDALONE_CASES.first() {
        if let Some(res) = run_case(API_NAME, name, cfg, wd, func) {
            results.push(res);
        }
    }

    // 2. Lazily initialize ONE shared `VkFixture` only if at least one fixture test matches!
    let matching_fixture_cases: Vec<(&'static str, FixtureCaseFn)> = all_fixture_cases()
        .filter(|&(name, _)| cfg.matches_test(name))
        .collect();

    if !matching_fixture_cases.is_empty() {
        match VkFixture::new(wd) {
            Ok(fix) => {
                for (name, func) in matching_fixture_cases {
                    if let Some(res) = run_case(API_NAME, name, cfg, wd, |_cfg, wd| func(&fix, wd)) {
                        results.push(res);
                    }
                }
                // Drop shared fixture cleanly before WSI & lifecycle stress tests run.
                drop(fix);
            }
            Err(init_err) => {
                for (name, _) in matching_fixture_cases {
                    if let Some(res) = run_case(API_NAME, name, cfg, wd, |_cfg, _wd| {
                        CaseOutcome::Fail {
                            error: format!("shared VkFixture init failed: {init_err}"),
                            metrics: TestMetrics::default(),
                        }
                    }) {
                        results.push(res);
                    }
                }
            }
        }
    }

    // 3. Run remaining standalone WSI & device lifecycle tests.
    for &(name, func) in &wsi_stress::STANDALONE_CASES[1..] {
        if let Some(res) = run_case(API_NAME, name, cfg, wd, func) {
            results.push(res);
        }
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn spirv_modules_have_valid_headers() {
        assert_eq!(spirv::ALL_SHADERS.len(), 48);
        for &(name, words) in spirv::ALL_SHADERS {
            assert!(
                words.len() >= 5,
                "SPIR-V module {name} too short ({} words)",
                words.len()
            );
            assert_eq!(
                words[0], 0x0723_0203,
                "SPIR-V module {name} has invalid magic 0x{:08X}",
                words[0]
            );
        }
    }

    #[test]
    fn test_registry_count_and_uniqueness() {
        let mut names = HashSet::new();
        for &(n, _) in wsi_stress::STANDALONE_CASES {
            assert!(names.insert(n), "duplicate test name: {n}");
        }
        for (n, _) in all_fixture_cases() {
            assert!(names.insert(n), "duplicate test name: {n}");
        }
        assert!(
            names.len() >= 245,
            "expected >= 245 Vulkan tests, got {}",
            names.len()
        );
        assert_eq!(names.len(), 256);
    }

    #[test]
    fn format_decoders_are_accurate() {
        // f16: 1.5 = 0x3E00, -2.25 = 0xC080, 0.125 = 0x3000, 4.0 = 0x4400
        assert!((fixture::f16_to_f32(0x3E00) - 1.5).abs() < 1e-5);
        assert!((fixture::f16_to_f32(0xC080) - (-2.25)).abs() < 1e-5);
        assert!((fixture::f16_to_f32(0x3000) - 0.125).abs() < 1e-5);
        assert!((fixture::f16_to_f32(0x4400) - 4.0).abs() < 1e-5);

        // A2B10G10R10: r=1023, g=512, b=0, a=3
        let packed = 1023u32 | (512u32 << 10) | (3u32 << 30);
        let rgba = fixture::unpack_a2b10g10r10(packed);
        assert!((rgba[0] - 1.0).abs() < 1e-3);
        assert!((rgba[1] - 0.5).abs() < 2e-3);
        assert!(rgba[2].abs() < 1e-5);
        assert!((rgba[3] - 1.0).abs() < 1e-3);

        // B10G11R11: r=1.5 (exp=15, mant=32 -> (15<<6)|32 = 992)
        let p11 = 992u32 | (992u32 << 11) | (((15u32 << 5) | 16) << 22);
        let rgb = fixture::unpack_b10g11r11(p11);
        assert!((rgb[0] - 1.5).abs() < 1e-3);
        assert!((rgb[1] - 1.5).abs() < 1e-3);
        assert!((rgb[2] - 1.5).abs() < 1e-3);
    }
}
