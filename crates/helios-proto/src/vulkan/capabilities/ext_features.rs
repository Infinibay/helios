//! Host-probed extension feature snapshot (`HostExtensionFeaturesSnapshot`, `eds3_bit`).

use crate::codec::{BinReader, BinWriter, ProtoError};

/// Host-probed extension feature flags mirrored 1:1 from the physical GPU into `PhysicalDeviceSnapshot`
/// so the guest ICD never advertises a feature that the host `VkDevice` did not probe and enable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostExtensionFeaturesSnapshot {
    // EDS2 (VK_EXT_extended_dynamic_state2)
    pub eds2: bool,
    pub eds2_logic_op: bool,
    pub eds2_patch_control_points: bool,
    // EDS3 (VK_EXT_extended_dynamic_state3) — 32-bit bitmask matching enabled EDS3 features
    pub eds3_mask: u32,
    // Maintenance5 & Maintenance6
    pub maintenance5: bool,
    pub maintenance6: bool,
    // Vertex attribute divisor (VK_KHR_vertex_attribute_divisor / EXT)
    pub vertex_attribute_instance_rate_divisor: bool,
    pub vertex_attribute_instance_rate_zero_divisor: bool,
    // Line rasterization (VK_KHR_line_rasterization / EXT)
    pub rectangular_lines: bool,
    pub bresenham_lines: bool,
    pub smooth_lines: bool,
    pub stippled_rectangular_lines: bool,
    pub stippled_bresenham_lines: bool,
    pub stippled_smooth_lines: bool,
    // Depth clip enable / depth clip control / provoking vertex / barycentric / color write / transform feedback
    pub depth_clip_enable: bool,
    pub depth_clip_control: bool,
    pub provoking_vertex_last: bool,
    pub transform_feedback_preserves_provoking_vertex: bool,
    pub fragment_shader_barycentric: bool,
    pub color_write_enable: bool,
    pub transform_feedback: bool,
    pub geometry_streams: bool,
    pub custom_border_color: bool,
    pub custom_border_color_without_format: bool,
    pub border_color_swizzle: bool,
    pub border_color_swizzle_from_image: bool,
    pub image_2d_view_of_3d: bool,
    pub sampler_2d_view_of_3d: bool,
    pub image_view_min_lod: bool,
    pub attachment_feedback_loop_layout: bool,
    pub dynamic_rendering_local_read: bool,
    pub primitive_topology_list_restart: bool,
    pub format_a4r4g4b4: bool,
    pub format_a4b4g4r4: bool,
    pub mutable_descriptor_type: bool,
    pub compute_full_subgroups: bool,
    pub multiview_geometry_shader: bool,
    pub multiview_tessellation_shader: bool,
    pub uniform_and_storage_buffer_16bit_access: bool,
    pub storage_push_constant_16: bool,
    // Wave 1 FL 12_0 / 12_1 / SM 6.6 / VRS / Mesh Shader / Conditional Rendering / Interlock:
    pub fragment_shader_sample_interlock: bool,
    pub fragment_shader_pixel_interlock: bool,
    pub fragment_shader_shading_rate_interlock: bool,
    pub workgroup_memory_explicit_layout: bool,
    pub workgroup_memory_explicit_layout_scalar_block_layout: bool,
    pub workgroup_memory_explicit_layout_8bit_access: bool,
    pub workgroup_memory_explicit_layout_16bit_access: bool,
    pub shader_image_int64_atomics: bool,
    pub sparse_image_int64_atomics: bool,
    pub compute_derivative_group_quads: bool,
    pub compute_derivative_group_linear: bool,
    pub shader_subgroup_uniform_control_flow: bool,
    pub shader_maximal_reconvergence: bool,
    pub shader_quad_control: bool,
    pub shader_subgroup_rotate: bool,
    pub shader_subgroup_rotate_clustered: bool,
    pub shader_subgroup_clock: bool,
    pub shader_device_clock: bool,
    pub shader_buffer_float32_atomics: bool,
    pub shader_buffer_float32_atomic_add: bool,
    pub shader_buffer_float64_atomics: bool,
    pub shader_buffer_float64_atomic_add: bool,
    pub shader_shared_float32_atomics: bool,
    pub shader_shared_float32_atomic_add: bool,
    pub shader_shared_float64_atomics: bool,
    pub shader_shared_float64_atomic_add: bool,
    pub shader_image_float32_atomics: bool,
    pub shader_image_float32_atomic_add: bool,
    pub sparse_image_float32_atomics: bool,
    pub sparse_image_float32_atomic_add: bool,
    pub conditional_rendering: bool,
    pub inherited_conditional_rendering: bool,
    pub pipeline_fragment_shading_rate: bool,
    pub primitive_fragment_shading_rate: bool,
    pub attachment_fragment_shading_rate: bool,
    pub task_shader: bool,
    pub mesh_shader: bool,
    pub multiview_mesh_shader: bool,
    pub primitive_fragment_shading_rate_mesh_shader: bool,
    pub mesh_shader_queries: bool,
    pub calibrated_timestamps: bool,
    pub conservative_rasterization: bool,
}

/// Bit positions for `HostExtensionFeaturesSnapshot::eds3_mask`.
pub mod eds3_bit {
    pub const POLYGON_MODE: u32 = 1 << 0;
    pub const RASTERIZATION_SAMPLES: u32 = 1 << 1;
    pub const SAMPLE_MASK: u32 = 1 << 2;
    pub const ALPHA_TO_COVERAGE_ENABLE: u32 = 1 << 3;
    pub const ALPHA_TO_ONE_ENABLE: u32 = 1 << 4;
    pub const LOGIC_OP_ENABLE: u32 = 1 << 5;
    pub const COLOR_BLEND_ENABLE: u32 = 1 << 6;
    pub const COLOR_BLEND_EQUATION: u32 = 1 << 7;
    pub const COLOR_WRITE_MASK: u32 = 1 << 8;
    pub const DEPTH_CLAMP_ENABLE: u32 = 1 << 9;
    pub const DEPTH_CLIP_ENABLE: u32 = 1 << 10;
    pub const PROVOKING_VERTEX_MODE: u32 = 1 << 11;
    pub const LINE_RASTERIZATION_MODE: u32 = 1 << 12;
    pub const LINE_STIPPLE_ENABLE: u32 = 1 << 13;
    pub const DEPTH_CLIP_NEGATIVE_ONE_TO_ONE: u32 = 1 << 14;
    pub const TESSELLATION_DOMAIN_ORIGIN: u32 = 1 << 15;
    pub const RASTERIZATION_STREAM: u32 = 1 << 16;
    pub const CONSERVATIVE_RASTERIZATION_MODE: u32 = 1 << 17;
    pub const EXTRA_PRIMITIVE_OVERESTIMATION_SIZE: u32 = 1 << 18;
}

impl HostExtensionFeaturesSnapshot {
    pub fn pack_flags(&self) -> u64 {
        let mut f = 0u64;
        let bits = [
            self.eds2,
            self.eds2_logic_op,
            self.eds2_patch_control_points,
            self.maintenance5,
            self.maintenance6,
            self.vertex_attribute_instance_rate_divisor,
            self.vertex_attribute_instance_rate_zero_divisor,
            self.rectangular_lines,
            self.bresenham_lines,
            self.smooth_lines,
            self.stippled_rectangular_lines,
            self.stippled_bresenham_lines,
            self.stippled_smooth_lines,
            self.depth_clip_enable,
            self.depth_clip_control,
            self.provoking_vertex_last,
            self.transform_feedback_preserves_provoking_vertex,
            self.fragment_shader_barycentric,
            self.color_write_enable,
            self.transform_feedback,
            self.geometry_streams,
            self.custom_border_color,
            self.custom_border_color_without_format,
            self.border_color_swizzle,
            self.border_color_swizzle_from_image,
            self.image_2d_view_of_3d,
            self.sampler_2d_view_of_3d,
            self.image_view_min_lod,
            self.attachment_feedback_loop_layout,
            self.dynamic_rendering_local_read,
            self.primitive_topology_list_restart,
            self.format_a4r4g4b4,
            self.format_a4b4g4r4,
            self.mutable_descriptor_type,
            self.compute_full_subgroups,
            self.multiview_geometry_shader,
            self.multiview_tessellation_shader,
            self.uniform_and_storage_buffer_16bit_access,
            self.storage_push_constant_16,
        ];
        for (i, &b) in bits.iter().enumerate() {
            if b {
                f |= 1u64 << i;
            }
        }
        f
    }

    pub fn pack_flags2(&self) -> u64 {
        let mut f = 0u64;
        let bits = [
            self.fragment_shader_sample_interlock,
            self.fragment_shader_pixel_interlock,
            self.fragment_shader_shading_rate_interlock,
            self.workgroup_memory_explicit_layout,
            self.workgroup_memory_explicit_layout_scalar_block_layout,
            self.workgroup_memory_explicit_layout_8bit_access,
            self.workgroup_memory_explicit_layout_16bit_access,
            self.shader_image_int64_atomics,
            self.sparse_image_int64_atomics,
            self.compute_derivative_group_quads,
            self.compute_derivative_group_linear,
            self.shader_subgroup_uniform_control_flow,
            self.shader_maximal_reconvergence,
            self.shader_quad_control,
            self.shader_subgroup_rotate,
            self.shader_subgroup_rotate_clustered,
            self.shader_subgroup_clock,
            self.shader_device_clock,
            self.shader_buffer_float32_atomics,
            self.shader_buffer_float32_atomic_add,
            self.shader_buffer_float64_atomics,
            self.shader_buffer_float64_atomic_add,
            self.shader_shared_float32_atomics,
            self.shader_shared_float32_atomic_add,
            self.shader_shared_float64_atomics,
            self.shader_shared_float64_atomic_add,
            self.shader_image_float32_atomics,
            self.shader_image_float32_atomic_add,
            self.sparse_image_float32_atomics,
            self.sparse_image_float32_atomic_add,
            self.conditional_rendering,
            self.inherited_conditional_rendering,
            self.pipeline_fragment_shading_rate,
            self.primitive_fragment_shading_rate,
            self.attachment_fragment_shading_rate,
            self.task_shader,
            self.mesh_shader,
            self.multiview_mesh_shader,
            self.primitive_fragment_shading_rate_mesh_shader,
            self.mesh_shader_queries,
            self.calibrated_timestamps,
            self.conservative_rasterization,
        ];
        for (i, &b) in bits.iter().enumerate() {
            if b {
                f |= 1u64 << i;
            }
        }
        f
    }

    pub fn unpack(flags: u64, eds3_mask: u32, flags2: u64) -> Self {
        let b = |i: u32| ((flags >> i) & 1) != 0;
        let b2 = |i: u32| ((flags2 >> i) & 1) != 0;
        Self {
            eds2: b(0),
            eds2_logic_op: b(1),
            eds2_patch_control_points: b(2),
            eds3_mask,
            maintenance5: b(3),
            maintenance6: b(4),
            vertex_attribute_instance_rate_divisor: b(5),
            vertex_attribute_instance_rate_zero_divisor: b(6),
            rectangular_lines: b(7),
            bresenham_lines: b(8),
            smooth_lines: b(9),
            stippled_rectangular_lines: b(10),
            stippled_bresenham_lines: b(11),
            stippled_smooth_lines: b(12),
            depth_clip_enable: b(13),
            depth_clip_control: b(14),
            provoking_vertex_last: b(15),
            transform_feedback_preserves_provoking_vertex: b(16),
            fragment_shader_barycentric: b(17),
            color_write_enable: b(18),
            transform_feedback: b(19),
            geometry_streams: b(20),
            custom_border_color: b(21),
            custom_border_color_without_format: b(22),
            border_color_swizzle: b(23),
            border_color_swizzle_from_image: b(24),
            image_2d_view_of_3d: b(25),
            sampler_2d_view_of_3d: b(26),
            image_view_min_lod: b(27),
            attachment_feedback_loop_layout: b(28),
            dynamic_rendering_local_read: b(29),
            primitive_topology_list_restart: b(30),
            format_a4r4g4b4: b(31),
            format_a4b4g4r4: b(32),
            mutable_descriptor_type: b(33),
            compute_full_subgroups: b(34),
            multiview_geometry_shader: b(35),
            multiview_tessellation_shader: b(36),
            uniform_and_storage_buffer_16bit_access: b(37),
            storage_push_constant_16: b(38),
            fragment_shader_sample_interlock: b2(0),
            fragment_shader_pixel_interlock: b2(1),
            fragment_shader_shading_rate_interlock: b2(2),
            workgroup_memory_explicit_layout: b2(3),
            workgroup_memory_explicit_layout_scalar_block_layout: b2(4),
            workgroup_memory_explicit_layout_8bit_access: b2(5),
            workgroup_memory_explicit_layout_16bit_access: b2(6),
            shader_image_int64_atomics: b2(7),
            sparse_image_int64_atomics: b2(8),
            compute_derivative_group_quads: b2(9),
            compute_derivative_group_linear: b2(10),
            shader_subgroup_uniform_control_flow: b2(11),
            shader_maximal_reconvergence: b2(12),
            shader_quad_control: b2(13),
            shader_subgroup_rotate: b2(14),
            shader_subgroup_rotate_clustered: b2(15),
            shader_subgroup_clock: b2(16),
            shader_device_clock: b2(17),
            shader_buffer_float32_atomics: b2(18),
            shader_buffer_float32_atomic_add: b2(19),
            shader_buffer_float64_atomics: b2(20),
            shader_buffer_float64_atomic_add: b2(21),
            shader_shared_float32_atomics: b2(22),
            shader_shared_float32_atomic_add: b2(23),
            shader_shared_float64_atomics: b2(24),
            shader_shared_float64_atomic_add: b2(25),
            shader_image_float32_atomics: b2(26),
            shader_image_float32_atomic_add: b2(27),
            sparse_image_float32_atomics: b2(28),
            sparse_image_float32_atomic_add: b2(29),
            conditional_rendering: b2(30),
            inherited_conditional_rendering: b2(31),
            pipeline_fragment_shading_rate: b2(32),
            primitive_fragment_shading_rate: b2(33),
            attachment_fragment_shading_rate: b2(34),
            task_shader: b2(35),
            mesh_shader: b2(36),
            multiview_mesh_shader: b2(37),
            primitive_fragment_shading_rate_mesh_shader: b2(38),
            mesh_shader_queries: b2(39),
            calibrated_timestamps: b2(40),
            conservative_rasterization: b2(41),
        }
    }

    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u64(self.pack_flags());
        w.write_u32(self.eds3_mask);
        w.write_u64(self.pack_flags2());
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let flags = r.read_u64()?;
        let eds3_mask = r.read_u32()?;
        let flags2 = if r.remaining() >= 8 { r.read_u64()? } else { 0 };
        Ok(Self::unpack(flags, eds3_mask, flags2))
    }
}
