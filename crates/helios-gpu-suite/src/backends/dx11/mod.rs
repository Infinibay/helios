//! DirectX 11 deep GPU test backend (runs through DXVK `d3d11.dll` + `dxgi.dll` -> Helios Vulkan).
//!
//! Organized into a shared `Dx11Fixture` (single device/context + HLSL SM5 shader cache) and five
//! focused test modules totaling 220 distinct, deterministic GPU verification tests:
//! - `sync_ordering`: 35 sync, query, hazard-chain, and multi-threaded deferred context tests
//! - `formats_rt`: 48 color/depth/stencil format, MRT, mipmap, texture topology, MSAA, and memory tests
//! - `pipeline_compute`: 47 CB, draw-mode, GS, SM5 compute/atomic, blend, rasterizer, sampler, and IA tests
//! - `wsi_stress`: 22 swapchain/WSI, multi-resolution resize, and resource/submit stress tests
//! - `advanced_game`: 68 Wave 2 real-game tests (BC1-BC7, typeless shadow maps, SM5 tessellation,
//!   Stream Output + DrawAuto, Context1 CB offsets, indirect append counts, pipeline/SO stats,
//!   4-thread MT deferred Map(DISCARD), deferred G-buffer, extended formats, and SM5 intrinsics)

#[cfg(windows)]
mod advanced_game;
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
        advanced_game::run_tests(&mut fx, cfg, wd, &mut results);
        results
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    /// Complete catalog of the 68 Wave 2 DirectX 11 tests in `advanced_game.rs`.
    const DX11_WAVE2_TEST_NAMES: &[&str] = &[
        // BC compressed textures (12)
        "dx11_fmt_bc1_unorm",
        "dx11_fmt_bc1_unorm_srgb",
        "dx11_fmt_bc2_unorm",
        "dx11_fmt_bc3_unorm",
        "dx11_fmt_bc3_unorm_srgb",
        "dx11_fmt_bc4_unorm",
        "dx11_fmt_bc5_unorm",
        "dx11_fmt_bc6h_uf16",
        "dx11_fmt_bc7_unorm",
        "dx11_fmt_bc7_unorm_srgb",
        "dx11_fmt_bc3_mipchain_4lvl",
        "dx11_fmt_bc7_copy_subresource_rect",
        // Shadow maps & depth (4)
        "dx11_pipe_shadow_r32_typeless_pcf",
        "dx11_pipe_shadow_r24g8_typeless_pcf",
        "dx11_pipe_shadow_reverse_z",
        "dx11_pipe_shadow_readonly_dsv_srv",
        // Tessellation SM5 (4)
        "dx11_pipe_tess_tri_patch",
        "dx11_pipe_tess_quad_patch",
        "dx11_pipe_tess_fractional_even",
        "dx11_pipe_tess_to_gs",
        // SO + DrawAuto, CB1 offsets, Indirect, Queries, MT Deferred, Deferred Shading (14)
        "dx11_pipe_so_vs_draw_auto",
        "dx11_pipe_so_gs_expand_draw_auto",
        "dx11_pipe_cb1_vs_offsets",
        "dx11_pipe_cb1_ps_offsets",
        "dx11_compute_append_copy_structure_count_indirect",
        "dx11_sync_query_pipeline_stats_gfx",
        "dx11_sync_query_pipeline_stats_cs",
        "dx11_sync_query_so_stats",
        "dx11_order_deferred_mt_4thread_map_discard",
        "dx11_pipe_deferred_gbuffer_lighting",
        "dx11_pipe_ps_rtv_and_uav",
        "dx11_pipe_draw_indexed_instanced_indirect",
        "dx11_pipe_uav_clear_float",
        "dx11_pipe_so_multi_slot",
        // Extra formats (14)
        "dx11_fmt_r8_snorm",
        "dx11_fmt_r8g8b8a8_snorm",
        "dx11_fmt_r16_unorm",
        "dx11_fmt_r16g16_unorm",
        "dx11_fmt_r16g16b16a16_unorm",
        "dx11_fmt_r16_uint",
        "dx11_fmt_r16g16b16a16_uint",
        "dx11_fmt_r32_sint",
        "dx11_fmt_r32g32b32a32_sint",
        "dx11_fmt_b5g6r5_unorm",
        "dx11_fmt_r11g11b10_float",
        "dx11_fmt_texcube_array_2cubes",
        "dx11_fmt_typed_buffer_srv",
        "dx11_fmt_typed_buffer_uav",
        // Shader intrinsics & advanced pipeline states (20)
        "dx11_pipe_shader_ddx_ddy",
        "dx11_pipe_shader_sample_grad",
        "dx11_pipe_shader_sample_bias",
        "dx11_pipe_shader_gather_red",
        "dx11_pipe_gs_viewport_array_4",
        "dx11_pipe_msaa4x_alpha_to_coverage",
        "dx11_pipe_ps_is_front_face",
        "dx11_pipe_shader_bitcast_asuint_asfloat",
        "dx11_pipe_shader_discard_clip",
        "dx11_pipe_shader_sv_depth_export",
        "dx11_pipe_gs_rt_array_index_4",
        "dx11_pipe_rs_slope_scaled_depth_bias",
        "dx11_pipe_rs_multi_scissor_4",
        "dx11_pipe_blend_factor_dual",
        "dx11_pipe_sampler_aniso_16x",
        "dx11_pipe_vs_srv_vertex_fetch",
        "dx11_pipe_ds_srv_displacement",
        "dx11_pipe_shader_sample_level_cube",
        "dx11_pipe_shader_tex2d_load_ms",
        "dx11_stress_mixed_pipeline_100x",
    ];

    #[test]
    fn dx11_wave2_catalog_has_68_unique_tests() {
        assert_eq!(DX11_WAVE2_TEST_NAMES.len(), 68);
        let uniq: HashSet<&str> = DX11_WAVE2_TEST_NAMES.iter().copied().collect();
        assert_eq!(uniq.len(), DX11_WAVE2_TEST_NAMES.len());
    }
}
