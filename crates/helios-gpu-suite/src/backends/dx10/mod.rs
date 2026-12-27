//! DirectX 10 deep GPU test suite (runs through DXVK `d3d10core.dll` + `d3d11.dll` + `dxgi.dll`
//! behind Windows `d3d10.dll`).
//!
//! Executes 144 rigorous GPU tests (sync, ordering, DXGI formats, BC1-BC5 compression, shadow maps,
//! depth/stencil, MRT, mipmaps, 2D arrays, cubemaps, 3D textures, MSAA resolve & AlphaToCoverage,
//! buffer matrix, SM4 VS/GS/PS, stream output + DrawAuto, pipeline/SO/predicate queries,
//! blend/rasterizer/sampler states, deferred G-buffer, WSI swapchain/resize, and stress) on a
//! shared `Dx10Fixture`.

#[cfg(windows)]
mod advanced_game;
#[cfg(windows)]
mod fixture;
#[cfg(windows)]
mod pipeline_stress;
#[cfg(windows)]
mod sync_formats;

use crate::backends::{run_case, CaseOutcome};
#[cfg(windows)]
use crate::report::TestMetrics;
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;

const API: &str = "dx10";

/// Complete list of all 144 DirectX 10 test names (used on non-Windows stubs and unit tests).
#[cfg_attr(windows, allow(dead_code))]
const ALL_DX10_TEST_NAMES: &[&str] = &[
    // Sync & Ordering (24)
    "dx10_sync_event_single",
    "dx10_sync_event_20x_sequential",
    "dx10_sync_occlusion_visible",
    "dx10_sync_occlusion_depth_culled",
    "dx10_sync_occlusion_partial",
    "dx10_sync_timestamp_delta",
    "dx10_sync_flush_ordering",
    "dx10_order_copy_raw_10hop",
    "dx10_order_copy_waw_16step",
    "dx10_order_copy_subresource_4tile",
    "dx10_order_copy_subresource_buf_slices",
    "dx10_order_rtv_srv_pingpong_8pass",
    "dx10_order_map_write_discard_24x",
    "dx10_order_map_discard_vb_24x",
    "dx10_order_map_no_overwrite_16slices",
    "dx10_order_update_subresource_16x",
    "dx10_order_update_subresource_box_tex",
    "dx10_order_clear_state_isolation",
    "dx10_order_tex_raw_chain_6hop",
    "dx10_order_tex_waw_clear_draw",
    "dx10_order_cb_vs_ps_coherency",
    "dx10_order_rtv_clear_after_draw",
    "dx10_order_depth_clear_reuse",
    "dx10_order_staging_read_write_roundtrip",
    // Formats, Depth/Stencil, MRT, Textures & MSAA (28)
    "dx10_fmt_r8_unorm",
    "dx10_fmt_r8g8_unorm",
    "dx10_fmt_r8g8b8a8_unorm",
    "dx10_fmt_r8g8b8a8_unorm_srgb",
    "dx10_fmt_b8g8r8a8_unorm",
    "dx10_fmt_r16_float",
    "dx10_fmt_r16g16_float",
    "dx10_fmt_r16g16b16a16_float",
    "dx10_fmt_r32_float",
    "dx10_fmt_r32g32b32a32_float",
    "dx10_fmt_r32_uint",
    "dx10_fmt_r10g10b10a2_unorm",
    "dx10_fmt_d16_unorm_depth",
    "dx10_fmt_d32_float_depth",
    "dx10_fmt_d24_s8_depth",
    "dx10_fmt_d24_s8_stencil_replace",
    "dx10_fmt_d24_s8_stencil_incr_invert",
    "dx10_fmt_mrt_2_rtvs",
    "dx10_fmt_mrt_4_rtvs",
    "dx10_fmt_mrt_8_rtvs",
    "dx10_fmt_generate_mips_9lvl",
    "dx10_fmt_tex2d_array_6slices",
    "dx10_fmt_texcube_6faces",
    "dx10_fmt_tex3d_slices",
    "dx10_fmt_msaa_2x_resolve",
    "dx10_fmt_msaa_4x_resolve",
    "dx10_fmt_msaa_4x_depth",
    "dx10_fmt_non_pow2_rt",
    // Memory Buffer Matrix (8)
    "dx10_mem_buf_16b",
    "dx10_mem_buf_256b",
    "dx10_mem_buf_4kb",
    "dx10_mem_buf_64kb",
    "dx10_mem_buf_256kb",
    "dx10_mem_buf_1mb",
    "dx10_mem_buf_4mb",
    "dx10_mem_buf_16mb",
    // Pipeline, SM4 Shaders, GS, SO, States (36)
    "dx10_pipe_vs_ps_sm4_basic",
    "dx10_pipe_gs_point_to_quad",
    "dx10_pipe_gs_multi_prim_strip",
    "dx10_pipe_stream_output_vs",
    "dx10_pipe_stream_output_gs",
    "dx10_pipe_input_layout_multi_slot",
    "dx10_pipe_cb_16b",
    "dx10_pipe_cb_256b",
    "dx10_pipe_cb_4kb",
    "dx10_pipe_cb_64kb",
    "dx10_pipe_draw_indexed_u16",
    "dx10_pipe_draw_indexed_u32",
    "dx10_pipe_draw_indexed_base_vertex",
    "dx10_pipe_draw_instanced_64",
    "dx10_pipe_draw_indexed_instanced_64",
    "dx10_pipe_blend_alpha",
    "dx10_pipe_blend_add",
    "dx10_pipe_blend_sub",
    "dx10_pipe_blend_rev_sub",
    "dx10_pipe_blend_min",
    "dx10_pipe_blend_max",
    "dx10_pipe_blend_write_mask",
    "dx10_pipe_blend_independent_mrt",
    "dx10_pipe_rs_cull_none",
    "dx10_pipe_rs_cull_back",
    "dx10_pipe_rs_cull_front",
    "dx10_pipe_rs_wireframe",
    "dx10_pipe_rs_scissor",
    "dx10_pipe_rs_depth_bias",
    "dx10_pipe_rs_viewport_subrect",
    "dx10_pipe_sampler_point",
    "dx10_pipe_sampler_linear",
    "dx10_pipe_sampler_wrap",
    "dx10_pipe_sampler_clamp",
    "dx10_pipe_sampler_mirror",
    "dx10_pipe_sampler_border",
    // WSI & Stress (8)
    "dx10_device_and_rt",
    "dx10_swapchain_present",
    "dx10_wsi_resize_6res",
    "dx10_wsi_sequential_swapchain_5x",
    "dx10_stress_resource_churn_300x",
    "dx10_stress_150_draw_burst",
    "dx10_stress_sustained_present",
    "dx10_stress_multi_pass_pipeline_chain",
    // Wave 2 Advanced Real-Game Coverage (40)
    "dx10_fmt_bc1_unorm",
    "dx10_fmt_bc1_unorm_srgb",
    "dx10_fmt_bc2_unorm",
    "dx10_fmt_bc3_unorm",
    "dx10_fmt_bc3_unorm_srgb",
    "dx10_fmt_bc4_unorm",
    "dx10_fmt_bc5_unorm",
    "dx10_pipe_shadow_r32_typeless_pcf",
    "dx10_pipe_shadow_r24g8_typeless_pcf",
    "dx10_pipe_shadow_reverse_z",
    "dx10_pipe_so_vs_draw_auto",
    "dx10_pipe_so_gs_expand_draw_auto",
    "dx10_sync_query_pipeline_stats",
    "dx10_sync_query_so_stats",
    "dx10_sync_query_occlusion_predicate",
    "dx10_sync_predication_skip_draw",
    "dx10_fmt_r8_snorm",
    "dx10_fmt_r8g8b8a8_snorm",
    "dx10_fmt_r16_unorm",
    "dx10_fmt_r16g16_unorm",
    "dx10_fmt_r16g16b16a16_unorm",
    "dx10_fmt_r16_uint",
    "dx10_fmt_r16g16b16a16_uint",
    "dx10_fmt_r32_sint",
    "dx10_fmt_r32g32b32a32_sint",
    "dx10_fmt_r11g11b10_float",
    "dx10_pipe_shader_ddx_ddy",
    "dx10_pipe_shader_sample_grad",
    "dx10_pipe_shader_sample_bias",
    "dx10_pipe_shader_sample_level",
    "dx10_pipe_gs_viewport_array_4",
    "dx10_pipe_gs_rt_array_index_4",
    "dx10_pipe_msaa4x_alpha_to_coverage",
    "dx10_pipe_ps_is_front_face",
    "dx10_pipe_rs_slope_scaled_depth_bias",
    "dx10_pipe_rs_multi_scissor_4",
    "dx10_fmt_typed_buffer_srv",
    "dx10_pipe_deferred_gbuffer_lighting",
    "dx10_pipe_shader_discard_clip",
    "dx10_stress_mixed_resource_state_100x",
];

pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    #[cfg(windows)]
    {
        run_tests_win(cfg, wd)
    }

    #[cfg(not(windows))]
    {
        let mut results = Vec::new();
        for &name in ALL_DX10_TEST_NAMES {
            if let Some(r) = run_case(API, name, cfg, wd, |_cfg, _wd| {
                CaseOutcome::Skip("DirectX 10 tests require Windows".to_string())
            }) {
                results.push(r);
            }
        }
        results
    }
}

#[cfg(windows)]
fn run_tests_win(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut results = Vec::new();
    let sf_cases = sync_formats::test_list();
    let ps_cases = pipeline_stress::test_list();
    let adv_cases = advanced_game::test_list();
    let adv_outcome_cases = advanced_game::outcome_test_list();

    let any_matching = sf_cases.iter().any(|(n, _)| cfg.matches_test(n))
        || ps_cases.iter().any(|(n, _)| cfg.matches_test(n))
        || adv_cases.iter().any(|(n, _)| cfg.matches_test(n))
        || adv_outcome_cases.iter().any(|(n, _)| cfg.matches_test(n));
    if !any_matching {
        return results;
    }

    wd.beat("dx10_fixture_init", 0);
    let fx = match fixture::Dx10Libs::get() {
        Err(skip_reason) => {
            for (name, _) in sf_cases.iter() {
                if let Some(r) = run_case(API, name, cfg, wd, |_, _| {
                    CaseOutcome::Skip(skip_reason.clone())
                }) {
                    results.push(r);
                }
            }
            for (name, _) in ps_cases.iter() {
                if let Some(r) = run_case(API, name, cfg, wd, |_, _| {
                    CaseOutcome::Skip(skip_reason.clone())
                }) {
                    results.push(r);
                }
            }
            for (name, _) in adv_cases.iter() {
                if let Some(r) = run_case(API, name, cfg, wd, |_, _| {
                    CaseOutcome::Skip(skip_reason.clone())
                }) {
                    results.push(r);
                }
            }
            for (name, _) in adv_outcome_cases.iter() {
                if let Some(r) = run_case(API, name, cfg, wd, |_, _| {
                    CaseOutcome::Skip(skip_reason.clone())
                }) {
                    results.push(r);
                }
            }
            return results;
        }
        Ok(_) => match fixture::Dx10Fixture::new() {
            Ok(f) => f,
            Err(err) => {
                for (name, _) in sf_cases.iter() {
                    if let Some(r) = run_case(API, name, cfg, wd, |_, _| CaseOutcome::Fail {
                        error: format!("Dx10Fixture init failed: {err}"),
                        metrics: TestMetrics::default(),
                    }) {
                        results.push(r);
                    }
                }
                for (name, _) in ps_cases.iter() {
                    if let Some(r) = run_case(API, name, cfg, wd, |_, _| CaseOutcome::Fail {
                        error: format!("Dx10Fixture init failed: {err}"),
                        metrics: TestMetrics::default(),
                    }) {
                        results.push(r);
                    }
                }
                for (name, _) in adv_cases.iter() {
                    if let Some(r) = run_case(API, name, cfg, wd, |_, _| CaseOutcome::Fail {
                        error: format!("Dx10Fixture init failed: {err}"),
                        metrics: TestMetrics::default(),
                    }) {
                        results.push(r);
                    }
                }
                for (name, _) in adv_outcome_cases.iter() {
                    if let Some(r) = run_case(API, name, cfg, wd, |_, _| CaseOutcome::Fail {
                        error: format!("Dx10Fixture init failed: {err}"),
                        metrics: TestMetrics::default(),
                    }) {
                        results.push(r);
                    }
                }
                return results;
            }
        },
    };

    for &(name, func) in &sf_cases {
        if let Some(r) = run_case(API, name, cfg, wd, |_cfg, wd| match func(&fx, wd) {
            Ok(m) => CaseOutcome::Pass(m),
            Err(e) => CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            },
        }) {
            results.push(r);
        }
    }

    for &(name, func) in &ps_cases {
        if let Some(r) = run_case(API, name, cfg, wd, |cfg, wd| match func(&fx, cfg, wd) {
            Ok(m) => CaseOutcome::Pass(m),
            Err(e) => CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            },
        }) {
            results.push(r);
        }
    }

    for &(name, func) in &adv_cases {
        if let Some(r) = run_case(API, name, cfg, wd, |_cfg, wd| match func(&fx, wd) {
            Ok(m) => CaseOutcome::Pass(m),
            Err(e) => CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            },
        }) {
            results.push(r);
        }
    }

    for &(name, func) in &adv_outcome_cases {
        if let Some(r) = run_case(API, name, cfg, wd, |_cfg, wd| func(&fx, wd)) {
            results.push(r);
        }
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn dx10_catalog_has_144_unique_tests() {
        assert_eq!(ALL_DX10_TEST_NAMES.len(), 144);
        let uniq: HashSet<&str> = ALL_DX10_TEST_NAMES.iter().copied().collect();
        assert_eq!(uniq.len(), ALL_DX10_TEST_NAMES.len());
        assert!(uniq.contains("dx10_device_and_rt"));
        assert!(uniq.contains("dx10_swapchain_present"));
        assert!(uniq.contains("dx10_fmt_bc1_unorm"));
        assert!(uniq.contains("dx10_pipe_so_vs_draw_auto"));
    }
}
