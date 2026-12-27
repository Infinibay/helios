//! DirectX 11 deep GPU test backend (runs through DXVK `d3d11.dll` + `dxgi.dll` -> Helios Vulkan).
//!
//! Organized into a shared `Dx11Fixture` (single device/context + HLSL SM5 shader cache) and four
//! focused test modules totaling 152 distinct, deterministic GPU verification tests:
//! - `sync_ordering`: 35 sync, query, hazard-chain, and multi-threaded deferred context tests
//! - `formats_rt`: 48 color/depth/stencil format, MRT, mipmap, texture topology, MSAA, and memory tests
//! - `pipeline_compute`: 47 CB, draw-mode, GS, SM5 compute/atomic, blend, rasterizer, sampler, and IA tests
//! - `wsi_stress`: 22 swapchain/WSI, multi-resolution resize, and resource/submit stress tests

#[cfg(windows)]
mod fixture;
#[cfg(windows)]
mod formats_rt;
#[cfg(windows)]
mod pipeline_compute;
#[cfg(windows)]
mod sync_ordering;
#[cfg(windows)]
mod wsi_stress;

use crate::backends::{run_case, CaseOutcome};
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;

const API: &str = "dx11";

pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    #[cfg(not(windows))]
    {
        let mut results = Vec::new();
        for name in [
            "dx11_device_and_adapter",
            "dx11_device_and_rt",
            "dx11_dynamic_vb_stream",
            "dx11_swapchain_present",
            "dx11_swapchain_resize",
            "dx11_swapchain_present_stress",
        ] {
            if let Some(r) = run_case(API, name, cfg, wd, |_, _| {
                CaseOutcome::Skip("DirectX 11 tests require Windows".to_string())
            }) {
                results.push(r);
            }
        }
        results
    }

    #[cfg(windows)]
    {
        let mut results = Vec::new();
        let mut fx = match fixture::Dx11Fixture::new() {
            Ok(f) => f,
            Err(e) => {
                let is_skip = e.contains("LoadLibraryA") || e.contains("GetProcAddress");
                if let Some(r) = run_case(API, "dx11_device_and_adapter", cfg, wd, |_, _| {
                    if is_skip {
                        CaseOutcome::Skip(e.clone())
                    } else {
                        CaseOutcome::Fail {
                            error: e.clone(),
                            metrics: Default::default(),
                        }
                    }
                }) {
                    results.push(r);
                }
                return results;
            }
        };

        sync_ordering::run_tests(&mut fx, cfg, wd, &mut results);
        formats_rt::run_tests(&mut fx, cfg, wd, &mut results);
        pipeline_compute::run_tests(&mut fx, cfg, wd, &mut results);
        wsi_stress::run_tests(&mut fx, cfg, wd, &mut results);
        results
    }
}
