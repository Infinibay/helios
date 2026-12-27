//! OpenGL 4.6 (Mesa Zink / WGL) deep GPU test backend.
//!
//! Organized into modular suites sharing a single WGL 4.6 Core `GlFixture` for
//! fast execution across 207 distinct GPU-verified test cases:
//! - [`fixture`]: WGL loader (Mesa Zink standalone DLL support) + GL 4.6 procs + helpers
//! - [`sync_ordering`]: `gl_sync_*`, `gl_order_*` (28 tests)
//! - [`formats_fbo`]: `gl_fmt_*`, `gl_mem_*` (44 tests)
//! - [`shaders_compute`]: `gl_pipe_*`, `gl_compute_*` (48 tests)
//! - [`advanced_game`]: Wave 2 BC1-BC7, tessellation, shadow/Reverse-Z, GL 4.5 DSA,
//!   shared WGL contexts, SSO, texture views, cubemap array, layered/multi-VP GS,
//!   `gl_DrawID`, `MultiDrawElementsIndirectCount`, extra formats & deferred (71 tests)
//! - [`wsi_stress`]: `gl_context_info`, `gl_fbo_shader_readback`, `gl_swap_buffers_present`,
//!   `gl_resize_stress`, `gl_wsi_*`, `gl_stress_*` (16 tests)

#[cfg(any(windows, target_os = "linux"))]
mod advanced_game;
#[cfg(any(windows, target_os = "linux"))]
mod fixture;
#[cfg(any(windows, target_os = "linux"))]
mod formats_fbo;
#[cfg(any(windows, target_os = "linux"))]
mod shaders_compute;
#[cfg(any(windows, target_os = "linux"))]
mod sync_ordering;
#[cfg(any(windows, target_os = "linux"))]
mod wsi_stress;

use crate::backends::{run_case, CaseOutcome};
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;

/// Parsed OpenGL `major.minor` version from `GL_VERSION`.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct GlVersion {
    pub(crate) major: u32,
    pub(crate) minor: u32,
}

#[cfg_attr(not(any(windows, target_os = "linux")), allow(dead_code))]
impl GlVersion {
    pub(crate) fn parse(version_str: &str) -> Self {
        let token = version_str.split_whitespace().next().unwrap_or("");
        let mut parts = token.split('.');
        let major = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
        let minor = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
        Self { major, minor }
    }

    pub(crate) fn at_least(self, major: u32, minor: u32) -> bool {
        (self.major, self.minor) >= (major, minor)
    }
}

/// Classification of the active OpenGL renderer string.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RendererKind {
    /// Microsoft inbox `opengl32.dll` GDI Generic 1.1 software fallback.
    GdiGeneric,
    /// Mesa software rasterizer (`llvmpipe`, `softpipe`, `swrast`).
    MesaSoftware,
    /// Hardware-accelerated Zink / Helios / native GPU renderer.
    HardwareOrZink,
}

#[cfg_attr(not(any(windows, target_os = "linux")), allow(dead_code))]
pub(crate) fn classify_renderer(renderer: &str) -> RendererKind {
    let lower = renderer.to_ascii_lowercase();
    if lower.contains("gdi generic") {
        RendererKind::GdiGeneric
    } else if lower.contains("llvmpipe")
        || lower.contains("softpipe")
        || lower.contains("swrast")
    {
        RendererKind::MesaSoftware
    } else {
        RendererKind::HardwareOrZink
    }
}

/// Complete catalog of all 207 OpenGL 4.6 test names (used on unsupported platforms and unit tests).
#[cfg(any(not(any(windows, target_os = "linux")), test))]
const ALL_GL_TEST_NAMES: &[&str] = &[
    // Context & core readback (2)
    "gl_context_info",
    "gl_fbo_shader_readback",
    // Sync & ordering (28)
    "gl_sync_fence_single",
    "gl_sync_fence_30x_sequential",
    "gl_sync_fence_timeout_zero",
    "gl_sync_wait_sync_server_side",
    "gl_sync_barrier_shader_storage",
    "gl_sync_barrier_shader_image_access",
    "gl_sync_barrier_texture_fetch",
    "gl_sync_barrier_buffer_update",
    "gl_sync_barrier_command_draw_indirect",
    "gl_sync_barrier_command_dispatch_indirect",
    "gl_sync_barrier_element_array",
    "gl_sync_barrier_framebuffer",
    "gl_sync_barrier_pixel_buffer_read",
    "gl_sync_barrier_pixel_buffer_upload",
    "gl_sync_barrier_combined_chain",
    "gl_sync_finish_vs_flush_ordering",
    "gl_sync_fence_multi_outstanding",
    "gl_sync_barrier_vertex_attrib_array",
    "gl_sync_barrier_uniform",
    "gl_order_pbo_async_readback_ring",
    "gl_order_pbo_async_upload_ring",
    "gl_order_fbo_pingpong_12_passes",
    "gl_order_copy_buffer_raw_10hop",
    "gl_order_copy_buffer_waw_16_overwrites",
    "gl_order_copy_buffer_subrange_offsets",
    "gl_order_fbo_waw_rapid_clear_draw",
    "gl_order_tex_subimage_waw_updates",
    "gl_order_ssbo_pingpong_8_dispatches",
    // Formats, FBOs, textures & memory (44)
    "gl_fmt_r8",
    "gl_fmt_rg8",
    "gl_fmt_rgba8",
    "gl_fmt_srgb8_alpha8",
    "gl_fmt_r16f",
    "gl_fmt_rg16f",
    "gl_fmt_rgba16f",
    "gl_fmt_r32f",
    "gl_fmt_rgba32f",
    "gl_fmt_r32ui",
    "gl_fmt_rgba32ui",
    "gl_fmt_rgb10_a2",
    "gl_fmt_r11f_g11f_b10f",
    "gl_fmt_depth24_stencil8",
    "gl_fmt_depth_component32f",
    "gl_fmt_mrt_2_attachments",
    "gl_fmt_mrt_4_attachments",
    "gl_fmt_mrt_8_attachments",
    "gl_fmt_mipmap_9_levels",
    "gl_fmt_tex_2d_array_6_layers",
    "gl_fmt_tex_cubemap_6_faces",
    "gl_fmt_tex_3d_16x16x16",
    "gl_fmt_tex_3d_trilinear_interp",
    "gl_fmt_msaa_2x_resolve",
    "gl_fmt_msaa_4x_resolve",
    "gl_fmt_msaa_4x_depth",
    "gl_fmt_copy_image_sub_data_full",
    "gl_fmt_copy_image_sub_data_subrect",
    "gl_fmt_blit_flip_y",
    "gl_fmt_blit_nearest_vs_linear",
    "gl_fmt_blit_subrect",
    "gl_fmt_clear_tex_image",
    "gl_mem_buf_16b",
    "gl_mem_buf_256b",
    "gl_mem_buf_4kb",
    "gl_mem_buf_64kb",
    "gl_mem_buf_1mb",
    "gl_mem_buf_8mb",
    "gl_mem_buf_32mb",
    "gl_mem_clear_buffer_data",
    "gl_mem_clear_buffer_sub_data",
    "gl_mem_buffer_subdata_16_offsets",
    "gl_mem_tex_upload_unpack_row_length",
    "gl_mem_fbo_readback_pack_alignment",
    // Shaders, buffers, compute, pipeline states & queries (48)
    "gl_pipe_vao_vbo_ebo_u16",
    "gl_pipe_vao_vbo_ebo_u32",
    "gl_pipe_draw_elements_base_vertex",
    "gl_pipe_map_buffer_invalidate_24x",
    "gl_pipe_map_buffer_unsynchronized_16_slices",
    "gl_pipe_persistent_coherent_storage_16x",
    "gl_pipe_ubo_std140_aligned_offsets",
    "gl_pipe_ssbo_fragment_read_write",
    "gl_pipe_ssbo_vertex_read",
    "gl_pipe_atomic_counter_fragment",
    "gl_pipe_atomic_counter_compute",
    "gl_pipe_image2d_rgba8_load_store",
    "gl_pipe_image2d_r32ui_atomic",
    "gl_compute_ssbo",
    "gl_compute_dispatch_indirect",
    "gl_compute_shared_mem_reduction",
    "gl_compute_atomic_add_65536",
    "gl_compute_image2d_to_fragment",
    "gl_compute_multipass_3_dispatches",
    "gl_compute_3d_workgroup_dispatch",
    "gl_compute_float_fma_matrix",
    "gl_compute_ssbo_write_read_large",
    "gl_pipe_instanced_arrays_64",
    "gl_pipe_instanced_elements_64",
    "gl_pipe_instanced_attrib_divisor",
    "gl_pipe_multi_draw_arrays_indirect",
    "gl_pipe_multi_draw_elements_indirect",
    "gl_pipe_geometry_shader_point_to_quad",
    "gl_pipe_transform_feedback_capture",
    "gl_pipe_blend_alpha",
    "gl_pipe_blend_add",
    "gl_pipe_blend_sub",
    "gl_pipe_blend_min_max",
    "gl_pipe_color_mask",
    "gl_pipe_depth_less",
    "gl_pipe_depth_greater",
    "gl_pipe_depth_equal",
    "gl_pipe_stencil_replace",
    "gl_pipe_stencil_incr",
    "gl_pipe_stencil_invert",
    "gl_pipe_face_culling",
    "gl_pipe_scissor_test",
    "gl_pipe_polygon_mode_wireframe",
    "gl_pipe_sampler_objects",
    "gl_pipe_query_time_elapsed",
    "gl_pipe_query_timestamp_monotonic",
    "gl_pipe_query_samples_passed",
    "gl_pipe_query_any_samples_passed",
    // Wave 2: Compressed textures, tessellation, shadow/Reverse-Z, DSA, shared WGL, GL 4.6 (71)
    "gl_fmt_bc1_rgba_dxt1",
    "gl_fmt_bc1_srgb_alpha",
    "gl_fmt_bc2_rgba_dxt3",
    "gl_fmt_bc3_rgba_dxt5",
    "gl_fmt_bc3_srgb_alpha",
    "gl_fmt_bc4_r_rgtc1",
    "gl_fmt_bc4_signed_rgtc1",
    "gl_fmt_bc5_rg_rgtc2",
    "gl_fmt_bc6h_rgb_ufloat",
    "gl_fmt_bc7_rgba_unorm",
    "gl_fmt_bc7_srgb_alpha",
    "gl_fmt_bc3_compressed_subimage",
    "gl_pipe_tess_triangle_patch",
    "gl_pipe_tess_quad_patch",
    "gl_pipe_tess_fractional_even",
    "gl_pipe_tess_to_geometry_pipeline",
    "gl_pipe_shadow_map_pcf",
    "gl_pipe_shadow_reverse_z_upper_left",
    "gl_pipe_shadow_clip_control_zero_to_one",
    "gl_pipe_shadow_depth_clamp",
    "gl_mem_dsa_buffer_storage_subdata",
    "gl_mem_dsa_copy_named_buffer",
    "gl_mem_dsa_clear_named_buffer",
    "gl_mem_dsa_map_named_buffer_range",
    "gl_fmt_dsa_texture_storage_subimage",
    "gl_fmt_dsa_texture_mipmap",
    "gl_fmt_dsa_framebuffer_clear_read",
    "gl_fmt_dsa_framebuffer_blit",
    "gl_pipe_dsa_vao_vertex_binding",
    "gl_pipe_dsa_vao_multi_stream_divisor",
    "gl_sync_shared_ctx_tex_upload_same_thread",
    "gl_sync_shared_ctx_fbo_render_to_b",
    "gl_sync_shared_ctx_cross_thread_tex",
    "gl_sync_shared_ctx_compute_ssbo_pingpong",
    "gl_pipe_separate_shader_objects",
    "gl_pipe_sso_program_uniform_swap",
    "gl_fmt_texture_view_rgba8_as_r32ui",
    "gl_fmt_texture_view_2d_array_slice",
    "gl_fmt_tex_cubemap_array_12_faces",
    "gl_pipe_gs_layered_render_4_layers",
    "gl_pipe_gs_multi_viewport_4",
    "gl_pipe_draw_id_multi_indirect",
    "gl_pipe_multi_draw_elements_indirect_count",
    "gl_pipe_query_primitives_generated_gs",
    "gl_pipe_query_tfb_primitives_written",
    "gl_fmt_r8_snorm",
    "gl_fmt_rgba8_snorm",
    "gl_fmt_r16_unorm",
    "gl_fmt_rgba16_unorm",
    "gl_fmt_r16_snorm",
    "gl_fmt_rgba16_snorm",
    "gl_fmt_r32i",
    "gl_fmt_rgba32i",
    "gl_fmt_r16ui",
    "gl_fmt_rgba16ui",
    "gl_fmt_depth32f_stencil8",
    "gl_pipe_shader_dfdx_dfdy",
    "gl_pipe_shader_texture_grad",
    "gl_pipe_shader_texture_gather",
    "gl_pipe_shader_front_facing",
    "gl_pipe_alpha_to_coverage_msaa4",
    "gl_pipe_polygon_offset_depth_bias",
    "gl_pipe_user_clip_distance",
    "gl_pipe_provoking_vertex_first",
    "gl_pipe_dual_source_blending",
    "gl_pipe_logic_op_xor",
    "gl_pipe_mrt_independent_blend",
    "gl_compute_image3d_load_store",
    "gl_compute_ssbo_atomics_min_max_cas",
    "gl_pipe_deferred_gbuffer_multipass",
    "gl_stress_dsa_compute_fbo_soak_60x",
    // Fixture stress (7)
    "gl_stress_vbo_churn_300",
    "gl_stress_fbo_tex_churn_300",
    "gl_stress_program_churn_100",
    "gl_stress_mixed_resource_churn_300",
    "gl_stress_200_draw_burst_fbo",
    "gl_stress_compute_burst_100",
    "gl_stress_state_thrash_100",
    // Standalone WSI & present stress (7)
    "gl_swap_buffers_present",
    "gl_resize_stress",
    "gl_wsi_resize_oscillate_12x",
    "gl_wsi_context_churn_5x",
    "gl_wsi_swap_interval_toggle",
    "gl_wsi_backbuffer_readback",
    "gl_stress_swapbuffers_sustained",
];

/// Run all OpenGL / WGL tests enabled by `cfg`.
pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut results = Vec::new();

    #[cfg(any(windows, target_os = "linux"))]
    {
        use crate::report::TestMetrics;
        use fixture::GlFixture;

        type FixtureFn = fn(&GlFixture, &WatchdogHandle) -> CaseOutcome;

        // Ordered fixture test plan: info/readback -> sync/order -> formats/mem -> shaders/compute -> wave2 -> stress
        let mut fixture_cases: Vec<(&str, FixtureFn)> = Vec::with_capacity(210);
        fixture_cases.extend_from_slice(&wsi_stress::FIXTURE_TESTS[..2]);
        fixture_cases.extend_from_slice(sync_ordering::TESTS);
        fixture_cases.extend_from_slice(formats_fbo::TESTS);
        fixture_cases.extend_from_slice(shaders_compute::TESTS);
        fixture_cases.extend_from_slice(advanced_game::TESTS);
        fixture_cases.extend_from_slice(&wsi_stress::FIXTURE_TESTS[2..]);

        let any_fixture_match = fixture_cases.iter().any(|&(name, _)| cfg.matches_test(name));
        if any_fixture_match {
            let shared_fx = GlFixture::create(wd);
            for &(name, func) in &fixture_cases {
                if let Some(res) = run_case("gl", name, cfg, wd, |_cfg, wd| match &shared_fx {
                    Ok(fx) => {
                        fx.reset_state();
                        func(fx, wd)
                    }
                    Err(err) => CaseOutcome::Fail {
                        error: format!("GlFixture init failed: {err}"),
                        metrics: TestMetrics::default(),
                    },
                }) {
                    results.push(res);
                }
            }
            // Drop shared fixture BEFORE standalone WSI tests create fresh windows & WGL contexts.
            drop(shared_fx);
        }

        for &(name, func) in wsi_stress::STANDALONE_TESTS {
            if let Some(res) = run_case("gl", name, cfg, wd, func) {
                results.push(res);
            }
        }
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        for &name in ALL_GL_TEST_NAMES {
            if let Some(res) = run_case("gl", name, cfg, wd, |_cfg, _wd| {
                CaseOutcome::Skip("OpenGL backend is only supported on Windows and Linux".to_string())
            }) {
                results.push(res);
            }
        }
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::infer_category;
    use std::collections::HashSet;

    #[test]
    fn parses_gl_version_strings() {
        assert_eq!(
            GlVersion::parse("4.6 (Core Profile) Mesa 26.3.2 (git-fe31263565)"),
            GlVersion { major: 4, minor: 6 }
        );
        assert_eq!(GlVersion::parse("1.1.0"), GlVersion { major: 1, minor: 1 });
        assert_eq!(GlVersion::parse("3.3.0 NVIDIA 570.12"), GlVersion { major: 3, minor: 3 });
        assert!(GlVersion::parse("4.6 Mesa").at_least(4, 3));
        assert!(!GlVersion::parse("3.3 Mesa").at_least(4, 3));
        assert!(!GlVersion::parse("1.1.0").at_least(3, 3));
    }

    #[test]
    fn classifies_renderers_accurately() {
        assert_eq!(classify_renderer("GDI Generic"), RendererKind::GdiGeneric);
        assert_eq!(
            classify_renderer("llvmpipe (LLVM 19.1.0, 256 bits)"),
            RendererKind::MesaSoftware
        );
        assert_eq!(
            classify_renderer("zink Vulkan 1.3(Infinibay Helios (NVIDIA RTX A5000))"),
            RendererKind::HardwareOrZink
        );
    }

    #[test]
    fn gl_test_catalog_is_unique_and_meets_deep_target() {
        assert_eq!(ALL_GL_TEST_NAMES.len(), 207);
        let unique: HashSet<&str> = ALL_GL_TEST_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), ALL_GL_TEST_NAMES.len(), "duplicate GL test name detected");

        // Verify required legacy/preserved & Wave 2 names are present
        for required in [
            "gl_context_info",
            "gl_fbo_shader_readback",
            "gl_swap_buffers_present",
            "gl_resize_stress",
            "gl_compute_ssbo",
            "gl_fmt_bc1_rgba_dxt1",
            "gl_fmt_bc6h_rgb_ufloat",
            "gl_fmt_bc7_rgba_unorm",
            "gl_pipe_tess_triangle_patch",
            "gl_pipe_shadow_reverse_z_upper_left",
            "gl_mem_dsa_buffer_storage_subdata",
            "gl_sync_shared_ctx_cross_thread_tex",
            "gl_pipe_separate_shader_objects",
            "gl_pipe_multi_draw_elements_indirect_count",
            "gl_pipe_deferred_gbuffer_multipass",
        ] {
            assert!(unique.contains(required), "missing required test {required}");
        }

        // Verify every category has healthy representation
        let mut counts = std::collections::BTreeMap::<&str, usize>::new();
        for &name in ALL_GL_TEST_NAMES {
            *counts.entry(infer_category(name)).or_default() += 1;
        }
        assert!(counts.get("sync").copied().unwrap_or(0) >= 22);
        assert!(counts.get("ordering").copied().unwrap_or(0) >= 8);
        assert!(counts.get("fmt").copied().unwrap_or(0) >= 60);
        assert!(counts.get("mem").copied().unwrap_or(0) >= 14);
        assert!(counts.get("pipe").copied().unwrap_or(0) >= 65);
        assert!(counts.get("compute").copied().unwrap_or(0) >= 10);
        assert!(counts.get("wsi").copied().unwrap_or(0) >= 5);
        assert!(counts.get("stress").copied().unwrap_or(0) >= 9);
    }
}
