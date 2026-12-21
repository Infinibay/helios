//! Complete Vulkan 1.3 object, descriptor, pipeline, render pass, framebuffer, query, event,
//! timeline semaphore, BDA, and `vkCmd*` recording entrypoints for `helios-vk-icd` (C7 fix).
//!
//! Every `extern "system" fn` is wrapped in [`crate::ffi_guard`] and uses aliasing-safe
//! pointer conversions (`as usize as *const`/`*mut`) for Linux x64, Windows x64, and Windows i686.

use crate::cmd_recorder::{
    clear_color_to_pod, clear_value_to_pod, subresource_layers_to_pod, subresource_range_to_pod,
};
use crate::{
    cb_ref, cstr_to_string, device_inner_from_vk, ffi_guard, find_pnext_const, find_pnext_mut,
};
use ash::vk::{self, Handle};
use helios_proto::cmd_stream::{
    cmd_op, CmdBufferBarrier2Pod, CmdBufferCopyRegion, CmdBufferImageCopyRegion,
    CmdClearAttachmentPod, CmdClearRectPod, CmdClearValuePod, CmdImageBarrier2Pod,
    CmdImageBlitRegion, CmdImageCopyRegion, CmdImageResolveRegion, CmdImageSubresourceRangePod,
    CmdMemoryBarrier2Pod, CmdRect2DPod, CmdSetColorBlendEquationPod, CmdViewportPod,
};
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::handle::{HandleType, HeliosHandle};
use helios_proto::opcodes::{
    OP_VK_ALLOCATE_DESC_SETS, OP_VK_CREATE_BUFFER_VIEW, OP_VK_CREATE_COMPUTE_PIPELINES,
    OP_VK_CREATE_DESC_POOL, OP_VK_CREATE_DESC_SET_LAYOUT, OP_VK_CREATE_EVENT,
    OP_VK_CREATE_FRAMEBUFFER, OP_VK_CREATE_GRAPHICS_PIPELINES, OP_VK_CREATE_IMAGE_VIEW,
    OP_VK_CREATE_PIPELINE_CACHE, OP_VK_CREATE_PIPELINE_LAYOUT, OP_VK_CREATE_QUERY_POOL,
    OP_VK_CREATE_RENDER_PASS2, OP_VK_CREATE_SAMPLER, OP_VK_CREATE_SAMPLER_YCBCR,
    OP_VK_CREATE_SHADER_MODULE, OP_VK_DESTROY_BUFFER_VIEW, OP_VK_DESTROY_DESC_POOL,
    OP_VK_DESTROY_DESC_SET_LAYOUT, OP_VK_DESTROY_EVENT, OP_VK_DESTROY_FRAMEBUFFER,
    OP_VK_DESTROY_IMAGE_VIEW, OP_VK_DESTROY_PIPELINE, OP_VK_DESTROY_PIPELINE_CACHE,
    OP_VK_DESTROY_PIPELINE_LAYOUT, OP_VK_DESTROY_QUERY_POOL, OP_VK_DESTROY_RENDER_PASS,
    OP_VK_DESTROY_SAMPLER, OP_VK_DESTROY_SAMPLER_YCBCR, OP_VK_DESTROY_SHADER_MODULE,
    OP_VK_FREE_DESC_SETS, OP_VK_GET_BUFFER_DEVICE_ADDRESS,
    OP_VK_GET_BUFFER_OPAQUE_CAPTURE_ADDRESS, OP_VK_GET_DEVICE_IMAGE_MEM_REQS,
    OP_VK_GET_DEVICE_IMAGE_SUBRESOURCE_LAYOUT, OP_VK_GET_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS,
    OP_VK_GET_EVENT_STATUS, OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT, OP_VK_GET_PIPELINE_CACHE_DATA,
    OP_VK_GET_QUERY_POOL_RESULTS, OP_VK_MERGE_PIPELINE_CACHES, OP_VK_RESET_DESC_POOL,
    OP_VK_RESET_EVENT, OP_VK_RESET_QUERY_POOL, OP_VK_SET_EVENT, OP_VK_SIGNAL_SEMAPHORE,
    OP_VK_UPDATE_DESC_SETS, OP_VK_WAIT_SEMAPHORES,
};
use helios_proto::vulkan::{
    AllocateDescriptorSetsReq, AttachmentDescriptionDesc, AttachmentReferenceDesc,
    ComputePipelineDesc, CopyDescriptorSetDesc, CreateBufferViewReq, CreateComputePipelinesReq,
    CreateDescriptorPoolReq, CreateDescriptorSetLayoutReq, CreateEventReq, CreateFramebufferReq,
    CreateGraphicsPipelinesReq, CreateImageViewReq, CreatePipelineCacheReq,
    CreatePipelineLayoutReq, CreateQueryPoolReq, CreateRenderPassReq, CreateSamplerReq,
    CreateSamplerYcbcrConversionReq, CreateShaderModuleReq, DescriptorBufferInfoDesc,
    DescriptorImageInfoDesc, DescriptorPoolSizeDesc, DescriptorSetLayoutBindingDesc,
    DestroyHandleReq, FreeDescriptorSetsReq, GetBufferDeviceAddressReq,
    GetBufferDeviceAddressResp, GetDeviceImageSubresourceLayoutReq, GetEventStatusReq,
    GetImageSubresourceLayoutReq, GetPipelineCacheDataReq, GetPipelineCacheDataResp,
    GetQueryPoolResultsReq, GetQueryPoolResultsResp, GraphicsPipelineDesc,
    ImageSubresourceLayoutResp, MemoryRequirementsResp, MergePipelineCachesReq,
    PipelineColorBlendAttachmentDesc, PipelineShaderStageDesc, PushConstantRangeDesc,
    ResetDescriptorPoolReq, ResetEventReq, ResetQueryPoolReq, SetEventReq, SignalSemaphoreReq,
    SpecializationMapEntryDesc, StencilOpStateDesc, SubpassDependencyDesc, SubpassDescriptionDesc,
    UpdateDescriptorSetsReq, VertexInputAttributeDesc, VertexInputBindingDesc, VkResultResp,
    WaitSemaphoresReq, WriteDescriptorSetDesc,
};
use std::ffi::c_void;
use std::ptr;
use std::slice;
use std::time::{Duration, Instant};

pub(crate) fn get_device_proc_addr(name: &str) -> *mut c_void {
    match name {
        // Views & Samplers
        "vkCreateImageView" => vk_create_image_view as *mut c_void,
        "vkDestroyImageView" => vk_destroy_image_view as *mut c_void,
        "vkCreateBufferView" => vk_create_buffer_view as *mut c_void,
        "vkDestroyBufferView" => vk_destroy_buffer_view as *mut c_void,
        "vkCreateSampler" => vk_create_sampler as *mut c_void,
        "vkDestroySampler" => vk_destroy_sampler as *mut c_void,
        "vkCreateSamplerYcbcrConversion" | "vkCreateSamplerYcbcrConversionKHR" => {
            vk_create_sampler_ycbcr_conversion as *mut c_void
        }
        "vkDestroySamplerYcbcrConversion" | "vkDestroySamplerYcbcrConversionKHR" => {
            vk_destroy_sampler_ycbcr_conversion as *mut c_void
        }
        "vkGetDeviceGroupPeerMemoryFeatures" | "vkGetDeviceGroupPeerMemoryFeaturesKHR" => {
            vk_get_device_group_peer_memory_features as *mut c_void
        }
        "vkGetImageSubresourceLayout" => vk_get_image_subresource_layout as *mut c_void,
        "vkGetDeviceImageSubresourceLayout" | "vkGetDeviceImageSubresourceLayoutKHR" => {
            vk_get_device_image_subresource_layout as *mut c_void
        }
        "vkGetRenderingAreaGranularity" | "vkGetRenderingAreaGranularityKHR" => {
            vk_get_rendering_area_granularity as *mut c_void
        }
        // Descriptors
        "vkCreateDescriptorSetLayout" => vk_create_descriptor_set_layout as *mut c_void,
        "vkDestroyDescriptorSetLayout" => vk_destroy_descriptor_set_layout as *mut c_void,
        "vkCreateDescriptorPool" => vk_create_descriptor_pool as *mut c_void,
        "vkDestroyDescriptorPool" => vk_destroy_descriptor_pool as *mut c_void,
        "vkResetDescriptorPool" => vk_reset_descriptor_pool as *mut c_void,
        "vkAllocateDescriptorSets" => vk_allocate_descriptor_sets as *mut c_void,
        "vkFreeDescriptorSets" => vk_free_descriptor_sets as *mut c_void,
        "vkUpdateDescriptorSets" => vk_update_descriptor_sets as *mut c_void,
        // Pipelines & Caches
        "vkCreatePipelineLayout" => vk_create_pipeline_layout as *mut c_void,
        "vkDestroyPipelineLayout" => vk_destroy_pipeline_layout as *mut c_void,
        "vkCreatePipelineCache" => vk_create_pipeline_cache as *mut c_void,
        "vkDestroyPipelineCache" => vk_destroy_pipeline_cache as *mut c_void,
        "vkGetPipelineCacheData" => vk_get_pipeline_cache_data as *mut c_void,
        "vkMergePipelineCaches" => vk_merge_pipeline_caches as *mut c_void,
        "vkCreateGraphicsPipelines" => vk_create_graphics_pipelines as *mut c_void,
        "vkCreateComputePipelines" => vk_create_compute_pipelines as *mut c_void,
        "vkDestroyPipeline" => vk_destroy_pipeline as *mut c_void,
        // Render Passes & Framebuffers
        "vkCreateRenderPass" => vk_create_render_pass as *mut c_void,
        "vkCreateRenderPass2" | "vkCreateRenderPass2KHR" => vk_create_render_pass2 as *mut c_void,
        "vkDestroyRenderPass" => vk_destroy_render_pass as *mut c_void,
        "vkCreateFramebuffer" => vk_create_framebuffer as *mut c_void,
        "vkDestroyFramebuffer" => vk_destroy_framebuffer as *mut c_void,
        // Queries, Events, Timeline Semaphores & BDA
        "vkCreateQueryPool" => vk_create_query_pool as *mut c_void,
        "vkDestroyQueryPool" => vk_destroy_query_pool as *mut c_void,
        "vkResetQueryPool" | "vkResetQueryPoolEXT" => vk_reset_query_pool as *mut c_void,
        "vkGetQueryPoolResults" => vk_get_query_pool_results as *mut c_void,
        "vkCreateEvent" => vk_create_event as *mut c_void,
        "vkDestroyEvent" => vk_destroy_event as *mut c_void,
        "vkSetEvent" => vk_set_event as *mut c_void,
        "vkResetEvent" => vk_reset_event as *mut c_void,
        "vkGetEventStatus" => vk_get_event_status as *mut c_void,
        "vkSignalSemaphore" | "vkSignalSemaphoreKHR" => vk_signal_semaphore as *mut c_void,
        "vkWaitSemaphores" | "vkWaitSemaphoresKHR" => vk_wait_semaphores as *mut c_void,
        "vkGetBufferDeviceAddress"
        | "vkGetBufferDeviceAddressKHR"
        | "vkGetBufferDeviceAddressEXT" => vk_get_buffer_device_address as *mut c_void,
        "vkGetBufferOpaqueCaptureAddress" | "vkGetBufferOpaqueCaptureAddressKHR" => {
            vk_get_buffer_opaque_capture_address as *mut c_void
        }
        "vkGetDeviceMemoryOpaqueCaptureAddress" | "vkGetDeviceMemoryOpaqueCaptureAddressKHR" => {
            vk_get_device_memory_opaque_capture_address as *mut c_void
        }
        // Command Buffer Recording (RenderPass, Transfers, Clears, Indirect, Queries, EDS1/2/3)
        "vkCmdBeginRenderPass" => vk_cmd_begin_render_pass as *mut c_void,
        "vkCmdBeginRenderPass2" | "vkCmdBeginRenderPass2KHR" => {
            vk_cmd_begin_render_pass2 as *mut c_void
        }
        "vkCmdNextSubpass" => vk_cmd_next_subpass as *mut c_void,
        "vkCmdNextSubpass2" | "vkCmdNextSubpass2KHR" => vk_cmd_next_subpass2 as *mut c_void,
        "vkCmdEndRenderPass" => vk_cmd_end_render_pass as *mut c_void,
        "vkCmdEndRenderPass2" | "vkCmdEndRenderPass2KHR" => vk_cmd_end_render_pass2 as *mut c_void,
        "vkCmdCopyBuffer2" | "vkCmdCopyBuffer2KHR" => vk_cmd_copy_buffer2 as *mut c_void,
        "vkCmdCopyImage" => vk_cmd_copy_image as *mut c_void,
        "vkCmdCopyImage2" | "vkCmdCopyImage2KHR" => vk_cmd_copy_image2 as *mut c_void,
        "vkCmdCopyBufferToImage" => vk_cmd_copy_buffer_to_image as *mut c_void,
        "vkCmdCopyBufferToImage2" | "vkCmdCopyBufferToImage2KHR" => {
            vk_cmd_copy_buffer_to_image2 as *mut c_void
        }
        "vkCmdCopyImageToBuffer" => vk_cmd_copy_image_to_buffer as *mut c_void,
        "vkCmdCopyImageToBuffer2" | "vkCmdCopyImageToBuffer2KHR" => {
            vk_cmd_copy_image_to_buffer2 as *mut c_void
        }
        "vkCmdBlitImage" => vk_cmd_blit_image as *mut c_void,
        "vkCmdBlitImage2" | "vkCmdBlitImage2KHR" => vk_cmd_blit_image2 as *mut c_void,
        "vkCmdResolveImage" => vk_cmd_resolve_image as *mut c_void,
        "vkCmdResolveImage2" | "vkCmdResolveImage2KHR" => vk_cmd_resolve_image2 as *mut c_void,
        "vkCmdClearColorImage" => vk_cmd_clear_color_image as *mut c_void,
        "vkCmdClearDepthStencilImage" => vk_cmd_clear_depth_stencil_image as *mut c_void,
        "vkCmdClearAttachments" => vk_cmd_clear_attachments as *mut c_void,
        "vkCmdUpdateBuffer" => vk_cmd_update_buffer as *mut c_void,
        "vkCmdDrawIndirect" => vk_cmd_draw_indirect as *mut c_void,
        "vkCmdDrawIndexedIndirect" => vk_cmd_draw_indexed_indirect as *mut c_void,
        "vkCmdDrawIndirectCount" | "vkCmdDrawIndirectCountKHR" => {
            vk_cmd_draw_indirect_count as *mut c_void
        }
        "vkCmdDrawIndexedIndirectCount" | "vkCmdDrawIndexedIndirectCountKHR" => {
            vk_cmd_draw_indexed_indirect_count as *mut c_void
        }
        "vkCmdDispatchIndirect" => vk_cmd_dispatch_indirect as *mut c_void,
        "vkCmdPushDescriptorSet" | "vkCmdPushDescriptorSetKHR" => {
            vk_cmd_push_descriptor_set_khr as *mut c_void
        }
        "vkCmdPushDescriptorSetWithTemplate" | "vkCmdPushDescriptorSetWithTemplateKHR" => {
            vk_cmd_push_descriptor_set_with_template as *mut c_void
        }
        "vkCreateDescriptorUpdateTemplate" | "vkCreateDescriptorUpdateTemplateKHR" => {
            vk_create_descriptor_update_template as *mut c_void
        }
        "vkDestroyDescriptorUpdateTemplate" | "vkDestroyDescriptorUpdateTemplateKHR" => {
            vk_destroy_descriptor_update_template as *mut c_void
        }
        "vkUpdateDescriptorSetWithTemplate" | "vkUpdateDescriptorSetWithTemplateKHR" => {
            vk_update_descriptor_set_with_template as *mut c_void
        }
        "vkGetRenderAreaGranularity" => vk_get_render_area_granularity as *mut c_void,
        "vkGetDeviceMemoryCommitment" => vk_get_device_memory_commitment as *mut c_void,
        "vkGetImageSubresourceLayout2"
        | "vkGetImageSubresourceLayout2KHR"
        | "vkGetImageSubresourceLayout2EXT" => vk_get_image_subresource_layout2 as *mut c_void,
        "vkCmdDispatchBase" | "vkCmdDispatchBaseKHR" => vk_cmd_dispatch_base as *mut c_void,
        "vkCmdSetDeviceMask" | "vkCmdSetDeviceMaskKHR" => vk_cmd_set_device_mask as *mut c_void,
        "vkCmdSetEvent" => vk_cmd_set_event as *mut c_void,
        "vkCmdResetEvent" => vk_cmd_reset_event as *mut c_void,
        "vkCmdWaitEvents" => vk_cmd_wait_events as *mut c_void,
        "vkCmdSetEvent2" | "vkCmdSetEvent2KHR" => vk_cmd_set_event2 as *mut c_void,
        "vkCmdResetEvent2" | "vkCmdResetEvent2KHR" => vk_cmd_reset_event2 as *mut c_void,
        "vkCmdWaitEvents2" | "vkCmdWaitEvents2KHR" => vk_cmd_wait_events2 as *mut c_void,
        "vkCmdSetLineStipple" | "vkCmdSetLineStippleKHR" | "vkCmdSetLineStippleEXT" => {
            vk_cmd_set_line_stipple as *mut c_void
        }
        "vkCmdSetLineStippleEnableEXT" => vk_cmd_set_line_stipple_enable_ext as *mut c_void,
        "vkCmdSetDepthClipNegativeOneToOneEXT" => {
            vk_cmd_set_depth_clip_negative_one_to_one_ext as *mut c_void
        }
        "vkCmdSetSampleLocationsEnableEXT" => vk_cmd_set_bool_noop as *mut c_void,
        "vkCmdSetTessellationDomainOriginEXT" => {
            vk_cmd_set_tessellation_domain_origin_ext as *mut c_void
        }
        "vkCmdSetRasterizationStreamEXT" => vk_cmd_set_rasterization_stream_ext as *mut c_void,
        "vkCmdSetConservativeRasterizationModeEXT" => vk_cmd_set_u32_noop as *mut c_void,
        "vkCmdSetExtraPrimitiveOverestimationSizeEXT" => vk_cmd_set_f32_noop as *mut c_void,
        "vkCmdSetColorBlendAdvancedEXT" => vk_cmd_set_color_blend_advanced_noop as *mut c_void,
        "vkCmdBeginConditionalRenderingEXT" => vk_cmd_begin_conditional_rendering_noop as *mut c_void,
        "vkCmdEndConditionalRenderingEXT" => vk_cmd_end_conditional_rendering_noop as *mut c_void,
        "vkCmdBindTransformFeedbackBuffersEXT" => {
            vk_cmd_bind_transform_feedback_buffers as *mut c_void
        }
        "vkCmdBeginTransformFeedbackEXT" => vk_cmd_begin_transform_feedback as *mut c_void,
        "vkCmdEndTransformFeedbackEXT" => vk_cmd_end_transform_feedback as *mut c_void,
        "vkCmdBeginQueryIndexedEXT" => vk_cmd_begin_query_indexed as *mut c_void,
        "vkCmdEndQueryIndexedEXT" => vk_cmd_end_query_indexed as *mut c_void,
        "vkCmdDrawIndirectByteCountEXT" => vk_cmd_draw_indirect_byte_count as *mut c_void,
        "vkCmdBeginQuery" => vk_cmd_begin_query as *mut c_void,
        "vkCmdEndQuery" => vk_cmd_end_query as *mut c_void,
        "vkCmdResetQueryPool" => vk_cmd_reset_query_pool as *mut c_void,
        "vkCmdCopyQueryPoolResults" => vk_cmd_copy_query_pool_results as *mut c_void,
        "vkCmdWriteTimestamp" => vk_cmd_write_timestamp as *mut c_void,
        "vkCmdSetBlendConstants" => vk_cmd_set_blend_constants as *mut c_void,
        "vkCmdSetLineWidth" => vk_cmd_set_line_width as *mut c_void,
        "vkCmdSetDepthBias" => vk_cmd_set_depth_bias as *mut c_void,
        "vkCmdSetDepthBounds" => vk_cmd_set_depth_bounds as *mut c_void,
        "vkCmdSetStencilCompareMask" => vk_cmd_set_stencil_compare_mask as *mut c_void,
        "vkCmdSetStencilWriteMask" => vk_cmd_set_stencil_write_mask as *mut c_void,
        "vkCmdSetStencilReference" => vk_cmd_set_stencil_reference as *mut c_void,
        "vkCmdSetViewportWithCount" | "vkCmdSetViewportWithCountEXT" => {
            vk_cmd_set_viewport_with_count as *mut c_void
        }
        "vkCmdSetScissorWithCount" | "vkCmdSetScissorWithCountEXT" => {
            vk_cmd_set_scissor_with_count as *mut c_void
        }
        "vkCmdSetCullMode" | "vkCmdSetCullModeEXT" => vk_cmd_set_cull_mode as *mut c_void,
        "vkCmdSetFrontFace" | "vkCmdSetFrontFaceEXT" => vk_cmd_set_front_face as *mut c_void,
        "vkCmdSetPrimitiveTopology" | "vkCmdSetPrimitiveTopologyEXT" => {
            vk_cmd_set_primitive_topology as *mut c_void
        }
        "vkCmdSetDepthTestEnable" | "vkCmdSetDepthTestEnableEXT" => {
            vk_cmd_set_depth_test_enable as *mut c_void
        }
        "vkCmdSetDepthWriteEnable" | "vkCmdSetDepthWriteEnableEXT" => {
            vk_cmd_set_depth_write_enable as *mut c_void
        }
        "vkCmdSetDepthCompareOp" | "vkCmdSetDepthCompareOpEXT" => {
            vk_cmd_set_depth_compare_op as *mut c_void
        }
        "vkCmdSetDepthBoundsTestEnable" | "vkCmdSetDepthBoundsTestEnableEXT" => {
            vk_cmd_set_depth_bounds_test_enable as *mut c_void
        }
        "vkCmdSetStencilTestEnable" | "vkCmdSetStencilTestEnableEXT" => {
            vk_cmd_set_stencil_test_enable as *mut c_void
        }
        "vkCmdSetStencilOp" | "vkCmdSetStencilOpEXT" => vk_cmd_set_stencil_op as *mut c_void,
        "vkCmdSetRasterizerDiscardEnable" | "vkCmdSetRasterizerDiscardEnableEXT" => {
            vk_cmd_set_rasterizer_discard_enable as *mut c_void
        }
        "vkCmdSetDepthBiasEnable" | "vkCmdSetDepthBiasEnableEXT" => {
            vk_cmd_set_depth_bias_enable as *mut c_void
        }
        "vkCmdSetPrimitiveRestartEnable" | "vkCmdSetPrimitiveRestartEnableEXT" => {
            vk_cmd_set_primitive_restart_enable as *mut c_void
        }
        "vkCmdSetPolygonModeEXT" => vk_cmd_set_polygon_mode_ext as *mut c_void,
        "vkCmdSetRasterizationSamplesEXT" => vk_cmd_set_rasterization_samples_ext as *mut c_void,
        "vkCmdSetAlphaToCoverageEnableEXT" => vk_cmd_set_alpha_to_coverage_enable_ext as *mut c_void,
        "vkCmdSetAlphaToOneEnableEXT" => vk_cmd_set_alpha_to_one_enable_ext as *mut c_void,
        "vkCmdSetLogicOpEnableEXT" => vk_cmd_set_logic_op_enable_ext as *mut c_void,
        "vkCmdSetDepthClampEnableEXT" => vk_cmd_set_depth_clamp_enable_ext as *mut c_void,
        "vkCmdSetDepthClipEnableEXT" => vk_cmd_set_depth_clip_enable_ext as *mut c_void,
        "vkCmdSetProvokingVertexModeEXT" => vk_cmd_set_provoking_vertex_mode_ext as *mut c_void,
        "vkCmdSetLineRasterizationModeEXT" => vk_cmd_set_line_rasterization_mode_ext as *mut c_void,
        "vkCmdSetColorBlendEnableEXT" => vk_cmd_set_color_blend_enable_ext as *mut c_void,
        "vkCmdSetColorBlendEquationEXT" => vk_cmd_set_color_blend_equation_ext as *mut c_void,
        "vkCmdSetColorWriteMaskEXT" => vk_cmd_set_color_write_mask_ext as *mut c_void,
        "vkCmdSetColorWriteEnableEXT" => vk_cmd_set_color_write_enable_ext as *mut c_void,
        "vkCmdSetPatchControlPointsEXT" => vk_cmd_set_patch_control_points_ext as *mut c_void,
        "vkCmdSetLogicOpEXT" => vk_cmd_set_logic_op_ext as *mut c_void,
        "vkCmdSetSampleMaskEXT" => vk_cmd_set_sample_mask_ext as *mut c_void,
        "vkCmdBindVertexBuffers2" | "vkCmdBindVertexBuffers2EXT" => {
            vk_cmd_bind_vertex_buffers2 as *mut c_void
        }
        "vkCmdBindIndexBuffer2" | "vkCmdBindIndexBuffer2KHR" => {
            vk_cmd_bind_index_buffer2_khr as *mut c_void
        }
        "vkCmdBindDescriptorSets2" | "vkCmdBindDescriptorSets2KHR" => {
            vk_cmd_bind_descriptor_sets2 as *mut c_void
        }
        "vkCmdPushConstants2" | "vkCmdPushConstants2KHR" => {
            vk_cmd_push_constants2 as *mut c_void
        }
        "vkCmdPushDescriptorSet2" | "vkCmdPushDescriptorSet2KHR" => {
            vk_cmd_push_descriptor_set2 as *mut c_void
        }
        "vkCmdPushDescriptorSetWithTemplate2" | "vkCmdPushDescriptorSetWithTemplate2KHR" => {
            vk_cmd_push_descriptor_set_with_template2 as *mut c_void
        }
        "vkCmdSetRenderingAttachmentLocations" | "vkCmdSetRenderingAttachmentLocationsKHR" => {
            vk_cmd_set_rendering_attachment_locations as *mut c_void
        }
        "vkCmdSetRenderingInputAttachmentIndices"
        | "vkCmdSetRenderingInputAttachmentIndicesKHR" => {
            vk_cmd_set_rendering_input_attachment_indices as *mut c_void
        }
        "vkTrimCommandPool" | "vkTrimCommandPoolKHR" => vk_trim_command_pool as *mut c_void,
        "vkGetDescriptorSetLayoutSupport" | "vkGetDescriptorSetLayoutSupportKHR" => {
            vk_get_descriptor_set_layout_support as *mut c_void
        }
        "vkGetDeviceBufferMemoryRequirements" | "vkGetDeviceBufferMemoryRequirementsKHR" => {
            vk_get_device_buffer_memory_requirements as *mut c_void
        }
        "vkGetDeviceImageMemoryRequirements" | "vkGetDeviceImageMemoryRequirementsKHR" => {
            vk_get_device_image_memory_requirements as *mut c_void
        }
        "vkGetImageSparseMemoryRequirements" => {
            vk_get_image_sparse_memory_requirements as *mut c_void
        }
        "vkGetImageSparseMemoryRequirements2" | "vkGetImageSparseMemoryRequirements2KHR" => {
            vk_get_image_sparse_memory_requirements2 as *mut c_void
        }
        "vkGetDeviceImageSparseMemoryRequirements"
        | "vkGetDeviceImageSparseMemoryRequirementsKHR" => {
            vk_get_device_image_sparse_memory_requirements as *mut c_void
        }
        "vkQueueBindSparse" => vk_queue_bind_sparse as *mut c_void,
        "vkCreatePrivateDataSlot" | "vkCreatePrivateDataSlotEXT" => {
            vk_create_private_data_slot as *mut c_void
        }
        "vkDestroyPrivateDataSlot" | "vkDestroyPrivateDataSlotEXT" => {
            vk_destroy_private_data_slot as *mut c_void
        }
        "vkSetPrivateData" | "vkSetPrivateDataEXT" => vk_set_private_data as *mut c_void,
        "vkGetPrivateData" | "vkGetPrivateDataEXT" => vk_get_private_data as *mut c_void,
        _ => ptr::null_mut(),
    }
}

// ---------------------------------------------------------------------------
// Shared internal helpers
// ---------------------------------------------------------------------------

pub(crate) fn ensure_deps_on_queue(dev: &crate::IcdDeviceInner, q: u16, deps: &[HeliosHandle]) {
    // Snapshot origins under `dev.handles.lock()` and DROP the lock BEFORE calling
    // `ensure_cross_queue_order`, which may block on SHM ring space or acquire a queue mutex.
        let stamps: Vec<(HeliosHandle, Option<crate::handles::OriginStamp>)> = {
            let h = dev.handles.lock();
            deps.iter().map(|&dep| (dep, h.origin_of(dep))).collect()
        };
        for (dep, maybe_o) in stamps {
            if let Some(o) = maybe_o {
                let cseq = dev.transport.consumed_cmd_seq(o.origin_queue);
                if crate::helios_profile_enabled() && o.origin_queue != q {
                    eprintln!(
                        "[HELIOS_TRACE] ensure_dep q={q} dep={:#x} origin=({},{}) consumed={cseq}",
                        dep.raw(),
                        o.origin_queue,
                        o.origin_seq
                    );
                }
                let _ = dev.transport.ensure_cross_queue_order(
                    q,
                    dev.context_id,
                    o.origin_queue,
                    o.origin_seq,
                );
            } else if crate::helios_profile_enabled() && !dep.is_null() {
                eprintln!(
                    "[HELIOS_TRACE] ensure_dep MISSING_ORIGIN q={q} dep={:#x}",
                    dep.raw()
                );
            }
        }
}

fn destroy_simple_handle(device: vk::Device, ty: HandleType, opcode: u16, raw_handle: u64) {
    if raw_handle == 0 {
        return;
    }
    // SAFETY: `device` is a valid dispatchable `IcdDevice`.
    let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
        return;
    };
    let h = HeliosHandle(raw_handle);
    let q = dev.transport.select_thread_queue();
    // Wait for all other SHM queues before destroying `h` so an async `vkCreatePipelineLayout` /
    // `vkCreate*Pipelines` / `vkQueueSubmit2` referencing `h` on another queue never races with
    // immediate post-call `vkDestroy*` (legal per Vulkan spec).
    dev.transport.barrier_all_queues_on(q, dev.context_id);
    let mut w = BinWriter::with_capacity(16);
    DestroyHandleReq { handle: h }.encode(&mut w);
    let (q_used, seq) = dev
        .transport
        .send_async_on_queue(q, opcode, 0, dev.context_id, w.as_slice())
        .unwrap_or((0, 0));
    dev.handles.lock().free_quarantined(ty, h, q_used, seq);
}

unsafe fn encode_shader_stage(
    dev: &crate::IcdDeviceInner,
    q: u16,
    stage: &vk::PipelineShaderStageCreateInfo<'_>,
    temp_modules: &mut Vec<HeliosHandle>,
) -> Result<PipelineShaderStageDesc, vk::Result> {
    // SAFETY: `stage.p_name` is a valid NUL-terminated C string per Vulkan spec.
    let entry_name = unsafe { cstr_to_string(stage.p_name, "main") };
    let mut module_h = HeliosHandle(stage.module.as_raw());
    // `VK_KHR_maintenance5`: support inline `VkShaderModuleCreateInfo` in `stage.p_next`
    // when `stage.module == VK_NULL_HANDLE` by synthesizing a transient shader module on `q`.
    if module_h.is_null() {
        // SAFETY: Valid Vulkan `pNext` chain.
        if let Some(sm_ci) = unsafe {
            find_pnext_const::<vk::ShaderModuleCreateInfo<'_>>(
                stage.p_next,
                vk::StructureType::SHADER_MODULE_CREATE_INFO,
            )
        } {
            if sm_ci.code_size > 0 && sm_ci.code_size.is_multiple_of(4) && !sm_ci.p_code.is_null() {
                // SAFETY: Caller supplies `code_size` valid bytes of SPIR-V bytecode.
                let spirv =
                    unsafe { slice::from_raw_parts(sm_ci.p_code.cast::<u8>(), sm_ci.code_size) };
                let tmp_h = {
                    let mut h = dev.handles.lock();
                    h.alloc(HandleType::ShaderModule, |qid| {
                        dev.transport.consumed_cmd_seq(qid)
                    })
                    .ok_or(vk::Result::ERROR_TOO_MANY_OBJECTS)?
                };
                let req = CreateShaderModuleReq {
                    shader_handle: tmp_h,
                    blake3_hash: [0u8; 32],
                    spirv_bytes: spirv.to_vec(),
                };
                let mut w = BinWriter::with_capacity(spirv.len() + 64);
                req.encode(&mut w)
                    .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
                let (q_used, seq) = dev
                    .transport
                    .send_async_on_queue(
                        q,
                        OP_VK_CREATE_SHADER_MODULE,
                        0,
                        dev.context_id,
                        w.as_slice(),
                    )
                    .map_err(|_| vk::Result::ERROR_DEVICE_LOST)?;
                dev.handles.lock().stamp_origin(tmp_h, q_used, seq);
                module_h = tmp_h;
                temp_modules.push(tmp_h);
            }
        }
    }
    let mut spec_map_entries = Vec::new();
    let mut spec_data = Vec::new();
    if !stage.p_specialization_info.is_null() {
        // SAFETY: Non-null `VkSpecializationInfo`.
        let si = unsafe { &*stage.p_specialization_info };
        if si.map_entry_count > 0 && !si.p_map_entries.is_null() {
            // SAFETY: Caller supplies `map_entry_count` entries.
            let entries =
                unsafe { slice::from_raw_parts(si.p_map_entries, si.map_entry_count as usize) };
            for e in entries {
                spec_map_entries.push(SpecializationMapEntryDesc {
                    constant_id: e.constant_id,
                    offset: e.offset,
                    size: e.size as u32,
                });
            }
        }
        if si.data_size > 0 && !si.p_data.is_null() {
            // SAFETY: Caller supplies `data_size` valid bytes.
            spec_data.extend_from_slice(unsafe {
                slice::from_raw_parts(si.p_data.cast::<u8>(), si.data_size)
            });
        }
    }
    Ok(PipelineShaderStageDesc {
        flags: stage.flags.as_raw(),
        stage: stage.stage.as_raw(),
        module: module_h,
        entry_name,
        spec_map_entries,
        spec_data,
    })
}

fn destroy_temp_shader_modules(dev: &crate::IcdDeviceInner, q: u16, temp_modules: &[HeliosHandle]) {
    for &tmp_h in temp_modules {
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: tmp_h }.encode(&mut w);
        if let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_DESTROY_SHADER_MODULE,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            dev.handles
                .lock()
                .free_quarantined(HandleType::ShaderModule, tmp_h, q_used, seq);
        }
    }
}

unsafe extern "system" fn vk_get_rendering_area_granularity(
    _device: vk::Device,
    _p_rendering_area_info: *const vk::RenderingAreaInfoKHR<'_>,
    p_granularity: *mut vk::Extent2D,
) {
    ffi_guard((), || {
        if p_granularity.is_null() {
            return;
        }
        // SAFETY: `p_granularity` checked non-null above.
        unsafe {
            *p_granularity = vk::Extent2D {
                width: 1,
                height: 1,
            };
        }
    });
}

unsafe extern "system" fn vk_get_device_image_subresource_layout(
    device: vk::Device,
    p_info: *const vk::DeviceImageSubresourceInfoKHR<'_>,
    p_layout: *mut vk::SubresourceLayout2KHR<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() || p_layout.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let info = unsafe { &*p_info };
        let out = unsafe { &mut *p_layout };
        if info.p_create_info.is_null() {
            out.subresource_layout = vk::SubresourceLayout::default();
            return;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*info.p_create_info };
        let sub = if info.p_subresource.is_null() {
            vk::ImageSubresource {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                array_layer: 0,
            }
        } else {
            // SAFETY: `p_subresource` checked non-null above.
            unsafe { (*info.p_subresource).image_subresource }
        };
        if let Some(dev) = unsafe { device_inner_from_vk(device) } {
            let q = dev.transport.select_thread_queue();
            let req = GetDeviceImageSubresourceLayoutReq {
                image: unsafe { crate::build_create_image_req(HeliosHandle::NULL, ci, true) },
                aspect_mask: sub.aspect_mask.as_raw(),
                mip_level: sub.mip_level,
                array_layer: sub.array_layer,
            };
            let mut w = BinWriter::with_capacity(80);
            req.encode(&mut w);
            if let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
                q,
                OP_VK_GET_DEVICE_IMAGE_SUBRESOURCE_LAYOUT,
                0,
                dev.context_id,
                w.as_slice(),
            ) {
                let mut r = BinReader::new(&resp_bytes);
                if let Ok(resp) = ImageSubresourceLayoutResp::decode(&mut r) {
                    out.subresource_layout = vk::SubresourceLayout {
                        offset: resp.offset,
                        size: resp.size,
                        row_pitch: resp.row_pitch,
                        array_pitch: resp.array_pitch,
                        depth_pitch: resp.depth_pitch,
                    };
                    return;
                }
            }
        }
        let bpp = match ci.format {
            vk::Format::R8_UNORM | vk::Format::R8_UINT | vk::Format::R8_SINT => 1u64,
            vk::Format::R16_UNORM
            | vk::Format::R16_SFLOAT
            | vk::Format::R8G8_UNORM
            | vk::Format::R5G6B5_UNORM_PACK16 => 2u64,
            vk::Format::R32G32_SFLOAT | vk::Format::R16G16B16A16_SFLOAT => 8u64,
            vk::Format::R32G32B32A32_SFLOAT => 16u64,
            _ => 4u64,
        };
        let row_pitch = (ci.extent.width.max(1) as u64 * bpp).next_multiple_of(256);
        let depth_pitch = row_pitch * ci.extent.height.max(1) as u64;
        let size = depth_pitch * ci.extent.depth.max(1) as u64;
        out.subresource_layout = vk::SubresourceLayout {
            offset: 0,
            size,
            row_pitch,
            array_pitch: size,
            depth_pitch,
        };
    });
}

unsafe fn encode_write_descriptor_sets(
    writes: &[vk::WriteDescriptorSet<'_>],
) -> Vec<WriteDescriptorSetDesc> {
    let mut out = Vec::with_capacity(writes.len());
    for wr in writes {
        let mut image_infos = Vec::new();
        let mut buffer_infos = Vec::new();
        let mut texel_buffer_views = Vec::new();
        let mut inline_uniform_block = Vec::new();

        let count = wr.descriptor_count as usize;
        match wr.descriptor_type {
            vk::DescriptorType::SAMPLER
            | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            | vk::DescriptorType::SAMPLED_IMAGE
            | vk::DescriptorType::STORAGE_IMAGE
            | vk::DescriptorType::INPUT_ATTACHMENT => {
                if count > 0 && !wr.p_image_info.is_null() {
                    // SAFETY: Caller supplies `descriptor_count` image infos.
                    for i in unsafe { slice::from_raw_parts(wr.p_image_info, count) } {
                        let (sampler, image_view, image_layout) = match wr.descriptor_type {
                            vk::DescriptorType::SAMPLER => {
                                (HeliosHandle(i.sampler.as_raw()), HeliosHandle::NULL, 0)
                            }
                            vk::DescriptorType::SAMPLED_IMAGE
                            | vk::DescriptorType::STORAGE_IMAGE
                            | vk::DescriptorType::INPUT_ATTACHMENT => (
                                HeliosHandle::NULL,
                                HeliosHandle(i.image_view.as_raw()),
                                i.image_layout.as_raw(),
                            ),
                            _ => (
                                HeliosHandle(i.sampler.as_raw()),
                                HeliosHandle(i.image_view.as_raw()),
                                i.image_layout.as_raw(),
                            ),
                        };
                        image_infos.push(DescriptorImageInfoDesc {
                            sampler,
                            image_view,
                            image_layout,
                        });
                    }
                }
            }
            vk::DescriptorType::UNIFORM_BUFFER
            | vk::DescriptorType::STORAGE_BUFFER
            | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => {
                if count > 0 && !wr.p_buffer_info.is_null() {
                    // SAFETY: Caller supplies `descriptor_count` buffer infos.
                    for b in unsafe { slice::from_raw_parts(wr.p_buffer_info, count) } {
                        buffer_infos.push(DescriptorBufferInfoDesc {
                            buffer: HeliosHandle(b.buffer.as_raw()),
                            offset: b.offset,
                            range: b.range,
                        });
                    }
                }
            }
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                if count > 0 && !wr.p_texel_buffer_view.is_null() {
                    // SAFETY: Caller supplies `descriptor_count` texel buffer views.
                    for &v in unsafe { slice::from_raw_parts(wr.p_texel_buffer_view, count) } {
                        texel_buffer_views.push(HeliosHandle(v.as_raw()));
                    }
                }
            }
            vk::DescriptorType::INLINE_UNIFORM_BLOCK => {
                // SAFETY: `wr.p_next` is a valid Vulkan pNext chain.
                if let Some(iub) = unsafe {
                    find_pnext_const::<vk::WriteDescriptorSetInlineUniformBlock<'_>>(
                        wr.p_next,
                        vk::StructureType::WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
                    )
                } {
                    if iub.data_size > 0 && !iub.p_data.is_null() {
                        // SAFETY: Caller supplies `data_size` bytes.
                        inline_uniform_block.extend_from_slice(unsafe {
                            slice::from_raw_parts(iub.p_data.cast::<u8>(), iub.data_size as usize)
                        });
                    }
                }
            }
            _ => {}
        }

        out.push(WriteDescriptorSetDesc {
            dst_set: HeliosHandle(wr.dst_set.as_raw()),
            dst_binding: wr.dst_binding,
            dst_array_element: wr.dst_array_element,
            descriptor_count: wr.descriptor_count,
            descriptor_type: wr.descriptor_type.as_raw(),
            image_infos,
            buffer_infos,
            texel_buffer_views,
            inline_uniform_block,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Image Views, Buffer Views, Samplers & Subresource Layout
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_image_view(
    device: vk::Device,
    p_create_info: *const vk::ImageViewCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_view: *mut vk::ImageView,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_view.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let view_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::ImageView, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let img_h = HeliosHandle(ci.image.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[img_h]);

        let usage = unsafe {
            find_pnext_const::<vk::ImageViewUsageCreateInfo<'_>>(
                ci.p_next,
                vk::StructureType::IMAGE_VIEW_USAGE_CREATE_INFO,
            )
            .map(|u| u.usage.as_raw())
            .unwrap_or(0)
        };
        let min_lod = unsafe {
            find_pnext_const::<vk::ImageViewMinLodCreateInfoEXT<'_>>(
                ci.p_next,
                vk::StructureType::IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
            )
            .map(|m| m.min_lod)
            .unwrap_or(0.0)
        };

        let mut w = BinWriter::with_capacity(88);
        CreateImageViewReq {
            view_handle: view_h,
            flags: ci.flags.as_raw(),
            image_handle: img_h,
            view_type: ci.view_type.as_raw(),
            format: ci.format.as_raw(),
            components: [
                ci.components.r.as_raw(),
                ci.components.g.as_raw(),
                ci.components.b.as_raw(),
                ci.components.a.as_raw(),
            ],
            aspect_mask: ci.subresource_range.aspect_mask.as_raw(),
            base_mip_level: ci.subresource_range.base_mip_level,
            level_count: ci.subresource_range.level_count,
            base_array_layer: ci.subresource_range.base_array_layer,
            layer_count: ci.subresource_range.layer_count,
            usage,
            min_lod,
        }
        .encode(&mut w);

        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_IMAGE_VIEW,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(view_h, q_used, seq);
        // SAFETY: `p_view` checked non-null above.
        unsafe {
            *p_view = vk::ImageView::from_raw(view_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_image_view(
    device: vk::Device,
    image_view: vk::ImageView,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::ImageView,
            OP_VK_DESTROY_IMAGE_VIEW,
            image_view.as_raw(),
        );
    });
}

unsafe extern "system" fn vk_create_buffer_view(
    device: vk::Device,
    p_create_info: *const vk::BufferViewCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_view: *mut vk::BufferView,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_view.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let view_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::BufferView, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let buf_h = HeliosHandle(ci.buffer.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[buf_h]);

        let mut w = BinWriter::with_capacity(48);
        CreateBufferViewReq {
            view_handle: view_h,
            flags: ci.flags.as_raw(),
            buffer_handle: buf_h,
            format: ci.format.as_raw(),
            offset: ci.offset,
            range: ci.range,
        }
        .encode(&mut w);
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_BUFFER_VIEW,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            h.buffer_views.insert(view_h.raw(), (buf_h, ci.offset, ci.range));
            h.stamp_origin(view_h, q_used, seq);
        }
        // SAFETY: `p_view` checked non-null above.
        unsafe {
            *p_view = vk::BufferView::from_raw(view_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_buffer_view(
    device: vk::Device,
    buffer_view: vk::BufferView,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if let Some(dev) = unsafe { device_inner_from_vk(device) } {
            dev.handles.lock().buffer_views.remove(&buffer_view.as_raw());
        }
        destroy_simple_handle(
            device,
            HandleType::BufferView,
            OP_VK_DESTROY_BUFFER_VIEW,
            buffer_view.as_raw(),
        );
    });
}

unsafe extern "system" fn vk_create_sampler(
    device: vk::Device,
    p_create_info: *const vk::SamplerCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_sampler: *mut vk::Sampler,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_sampler.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let samp_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::Sampler, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let (has_custom_border_color, custom_border_color, custom_border_format) = unsafe {
            if let Some(cbc) = find_pnext_const::<vk::SamplerCustomBorderColorCreateInfoEXT<'_>>(
                ci.p_next,
                vk::StructureType::SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
            ) {
                (true, cbc.custom_border_color.uint32, cbc.format.as_raw())
            } else {
                (false, [0; 4], 0)
            }
        };
        let reduction_mode = unsafe {
            find_pnext_const::<vk::SamplerReductionModeCreateInfo<'_>>(
                ci.p_next,
                vk::StructureType::SAMPLER_REDUCTION_MODE_CREATE_INFO,
            )
            .map(|rm| rm.reduction_mode.as_raw())
            .unwrap_or(0)
        };
        let (has_border_swizzle, border_swizzle, border_swizzle_srgb) = unsafe {
            if let Some(bc) =
                find_pnext_const::<vk::SamplerBorderColorComponentMappingCreateInfoEXT<'_>>(
                    ci.p_next,
                    vk::StructureType::SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT,
                )
            {
                (
                    true,
                    [
                        bc.components.r.as_raw(),
                        bc.components.g.as_raw(),
                        bc.components.b.as_raw(),
                        bc.components.a.as_raw(),
                    ],
                    bc.srgb != vk::FALSE,
                )
            } else {
                (false, [0; 4], false)
            }
        };
        let mut w = BinWriter::with_capacity(128);
        CreateSamplerReq {
            sampler_handle: samp_h,
            flags: ci.flags.as_raw(),
            mag_filter: ci.mag_filter.as_raw(),
            min_filter: ci.min_filter.as_raw(),
            mipmap_mode: ci.mipmap_mode.as_raw(),
            address_mode_u: ci.address_mode_u.as_raw(),
            address_mode_v: ci.address_mode_v.as_raw(),
            address_mode_w: ci.address_mode_w.as_raw(),
            mip_lod_bias: ci.mip_lod_bias,
            anisotropy_enable: ci.anisotropy_enable != vk::FALSE,
            max_anisotropy: ci.max_anisotropy,
            compare_enable: ci.compare_enable != vk::FALSE,
            compare_op: ci.compare_op.as_raw(),
            min_lod: ci.min_lod,
            max_lod: ci.max_lod,
            border_color: ci.border_color.as_raw(),
            unnormalized_coordinates: ci.unnormalized_coordinates != vk::FALSE,
            has_custom_border_color,
            custom_border_color,
            custom_border_format,
            reduction_mode,
            has_border_swizzle,
            border_swizzle,
            border_swizzle_srgb,
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_SAMPLER, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(samp_h, q, seq);
        // SAFETY: `p_sampler` checked non-null above.
        unsafe {
            *p_sampler = vk::Sampler::from_raw(samp_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_sampler(
    device: vk::Device,
    sampler: vk::Sampler,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::Sampler,
            OP_VK_DESTROY_SAMPLER,
            sampler.as_raw(),
        );
    });
}

unsafe extern "system" fn vk_create_sampler_ycbcr_conversion(
    device: vk::Device,
    p_create_info: *const vk::SamplerYcbcrConversionCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_ycbcr_conversion: *mut vk::SamplerYcbcrConversion,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_ycbcr_conversion.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let conv_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::SamplerYcbcrConversion, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let mut w = BinWriter::with_capacity(64);
        CreateSamplerYcbcrConversionReq {
            conversion_handle: conv_h,
            format: ci.format.as_raw(),
            ycbcr_model: ci.ycbcr_model.as_raw(),
            ycbcr_range: ci.ycbcr_range.as_raw(),
            components: [
                ci.components.r.as_raw(),
                ci.components.g.as_raw(),
                ci.components.b.as_raw(),
                ci.components.a.as_raw(),
            ],
            x_chroma_offset: ci.x_chroma_offset.as_raw(),
            y_chroma_offset: ci.y_chroma_offset.as_raw(),
            chroma_filter: ci.chroma_filter.as_raw(),
            force_explicit_reconstruction: ci.force_explicit_reconstruction != vk::FALSE,
        }
        .encode(&mut w);
        let q = dev.transport.select_thread_queue();
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_CREATE_SAMPLER_YCBCR,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            dev.handles
                .lock()
                .free_quarantined(HandleType::SamplerYcbcrConversion, conv_h, q, 0);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut r = BinReader::new(&resp_bytes);
        let vr = VkResultResp::decode(&mut r)
            .map(|vr| vk::Result::from_raw(vr.vk_result))
            .unwrap_or(vk::Result::ERROR_INITIALIZATION_FAILED);
        if vr != vk::Result::SUCCESS {
            dev.handles
                .lock()
                .free_quarantined(HandleType::SamplerYcbcrConversion, conv_h, q, 0);
            return vr;
        }
        // SAFETY: `p_ycbcr_conversion` checked non-null above.
        unsafe {
            *p_ycbcr_conversion = vk::SamplerYcbcrConversion::from_raw(conv_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_sampler_ycbcr_conversion(
    device: vk::Device,
    ycbcr_conversion: vk::SamplerYcbcrConversion,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::SamplerYcbcrConversion,
            OP_VK_DESTROY_SAMPLER_YCBCR,
            ycbcr_conversion.as_raw(),
        );
    });
}

unsafe extern "system" fn vk_get_device_group_peer_memory_features(
    _device: vk::Device,
    _heap_index: u32,
    _local_device_index: u32,
    _remote_device_index: u32,
    p_peer_memory_features: *mut vk::PeerMemoryFeatureFlags,
) {
    ffi_guard((), || {
        if !p_peer_memory_features.is_null() {
            // SAFETY: Single-device group; `p_peer_memory_features` checked non-null.
            unsafe {
                *p_peer_memory_features = vk::PeerMemoryFeatureFlags::COPY_SRC
                    | vk::PeerMemoryFeatureFlags::COPY_DST
                    | vk::PeerMemoryFeatureFlags::GENERIC_SRC
                    | vk::PeerMemoryFeatureFlags::GENERIC_DST;
            }
        }
    });
}

unsafe extern "system" fn vk_get_image_subresource_layout(
    device: vk::Device,
    image: vk::Image,
    p_subresource: *const vk::ImageSubresource,
    p_layout: *mut vk::SubresourceLayout,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_subresource.is_null() || p_layout.is_null() {
            return;
        }
        // SAFETY: `p_subresource` checked non-null above.
        let sub = unsafe { &*p_subresource };
        let img_h = HeliosHandle(image.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[img_h]);
        let mut w = BinWriter::with_capacity(24);
        GetImageSubresourceLayoutReq {
            image_handle: img_h,
            aspect_mask: sub.aspect_mask.as_raw(),
            mip_level: sub.mip_level,
            array_layer: sub.array_layer,
        }
        .encode(&mut w);
        if let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            let mut r = BinReader::new(&resp_bytes);
            if let Ok(resp) = ImageSubresourceLayoutResp::decode(&mut r) {
                // SAFETY: `p_layout` checked non-null above.
                unsafe {
                    *p_layout = vk::SubresourceLayout {
                        offset: resp.offset,
                        size: resp.size,
                        row_pitch: resp.row_pitch,
                        array_pitch: resp.array_pitch,
                        depth_pitch: resp.depth_pitch,
                    };
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Descriptor Set Layouts, Descriptor Pools & Descriptor Sets
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_descriptor_set_layout(
    device: vk::Device,
    p_create_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_set_layout: *mut vk::DescriptorSetLayout,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_set_layout.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let layout_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::DescriptorSetLayout, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        // Optional `VkDescriptorSetLayoutBindingFlagsCreateInfo` in `pNext`.
        // SAFETY: Valid Vulkan `pNext` chain.
        let binding_flags: &[vk::DescriptorBindingFlags] = unsafe {
            find_pnext_const::<vk::DescriptorSetLayoutBindingFlagsCreateInfo<'_>>(
                ci.p_next,
                vk::StructureType::DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
            )
            .and_then(|bf| {
                if bf.binding_count > 0 && !bf.p_binding_flags.is_null() {
                    Some(slice::from_raw_parts(
                        bf.p_binding_flags,
                        bf.binding_count as usize,
                    ))
                } else {
                    None
                }
            })
            .unwrap_or(&[])
        };

        let mut bindings = Vec::new();
        let mut deps = Vec::new();
        if ci.binding_count > 0 && !ci.p_bindings.is_null() {
            // SAFETY: Caller supplies `binding_count` bindings.
            let raw_b = unsafe { slice::from_raw_parts(ci.p_bindings, ci.binding_count as usize) };
            for (idx, b) in raw_b.iter().enumerate() {
                let mut immutable_samplers = Vec::new();
                if b.descriptor_count > 0 && !b.p_immutable_samplers.is_null() {
                    // SAFETY: Caller supplies `descriptor_count` samplers.
                    for &s in unsafe {
                        slice::from_raw_parts(b.p_immutable_samplers, b.descriptor_count as usize)
                    } {
                        let sh = HeliosHandle(s.as_raw());
                        deps.push(sh);
                        immutable_samplers.push(sh);
                    }
                }
                bindings.push(DescriptorSetLayoutBindingDesc {
                    binding: b.binding,
                    descriptor_type: b.descriptor_type.as_raw(),
                    descriptor_count: b.descriptor_count,
                    stage_flags: b.stage_flags.as_raw(),
                    binding_flags: binding_flags.get(idx).map(|f| f.as_raw()).unwrap_or(0),
                    immutable_samplers,
                });
            }
        }

        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &deps);

        // SAFETY: `ci.p_next` is a valid Vulkan `pNext` chain.
        let mutable_descriptor_type_lists =
            unsafe { extract_mutable_descriptor_type_lists(ci.p_next) };

        let req = CreateDescriptorSetLayoutReq {
            layout_handle: layout_h,
            flags: ci.flags.as_raw(),
            bindings,
            mutable_descriptor_type_lists,
        };
        let mut w = BinWriter::with_capacity(128);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_DESC_SET_LAYOUT,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(layout_h, q_used, seq);
        if crate::helios_profile_enabled() {
            eprintln!(
                "[HELIOS_TRACE] CREATE_DSL h={:#x} q={q_used} seq={seq}",
                layout_h.raw(),
            );
        }
        // SAFETY: `p_set_layout` checked non-null above.
        unsafe {
            *p_set_layout = vk::DescriptorSetLayout::from_raw(layout_h.raw());
        }
        vk::Result::SUCCESS
    })
}

/// Extracts optional `VkMutableDescriptorTypeCreateInfoEXT` (`_VALVE` shares the exact same
/// `sType` and ABI layout) from a `VkDescriptorSetLayoutCreateInfo` or `VkDescriptorPoolCreateInfo`
/// `pNext` chain.
unsafe fn extract_mutable_descriptor_type_lists(p_next: *const c_void) -> Vec<Vec<i32>> {
    // SAFETY: Caller passes a valid Vulkan `pNext` chain.
    let Some(mdt) = (unsafe {
        find_pnext_const::<vk::MutableDescriptorTypeCreateInfoEXT<'_>>(
            p_next,
            vk::StructureType::MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
        )
    }) else {
        return Vec::new();
    };
    if mdt.mutable_descriptor_type_list_count == 0 || mdt.p_mutable_descriptor_type_lists.is_null() {
        return Vec::new();
    }
    // SAFETY: Caller supplies `mutable_descriptor_type_list_count` list descriptors.
    let lists = unsafe {
        slice::from_raw_parts(
            mdt.p_mutable_descriptor_type_lists,
            mdt.mutable_descriptor_type_list_count as usize,
        )
    };
    lists
        .iter()
        .map(|l| {
            if l.descriptor_type_count > 0 && !l.p_descriptor_types.is_null() {
                // SAFETY: Each list supplies `descriptor_type_count` `VkDescriptorType` entries.
                unsafe { slice::from_raw_parts(l.p_descriptor_types, l.descriptor_type_count as usize) }
                    .iter()
                    .map(|t| t.as_raw())
                    .collect()
            } else {
                Vec::new()
            }
        })
        .collect()
}

unsafe extern "system" fn vk_destroy_descriptor_set_layout(
    device: vk::Device,
    descriptor_set_layout: vk::DescriptorSetLayout,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::DescriptorSetLayout,
            OP_VK_DESTROY_DESC_SET_LAYOUT,
            descriptor_set_layout.as_raw(),
        );
    });
}

unsafe extern "system" fn vk_create_descriptor_pool(
    device: vk::Device,
    p_create_info: *const vk::DescriptorPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_descriptor_pool: *mut vk::DescriptorPool,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_descriptor_pool.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let pool_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::DescriptorPool, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let pool_sizes = if ci.pool_size_count > 0 && !ci.p_pool_sizes.is_null() {
            // SAFETY: Caller supplies `pool_size_count` pool sizes.
            unsafe { slice::from_raw_parts(ci.p_pool_sizes, ci.pool_size_count as usize) }
                .iter()
                .map(|s| DescriptorPoolSizeDesc {
                    descriptor_type: s.ty.as_raw(),
                    descriptor_count: s.descriptor_count,
                })
                .collect()
        } else {
            Vec::new()
        };
        // SAFETY: `ci.p_next` is a valid Vulkan `pNext` chain.
        let mutable_descriptor_type_lists =
            unsafe { extract_mutable_descriptor_type_lists(ci.p_next) };
        let req = CreateDescriptorPoolReq {
            pool_handle: pool_h,
            flags: ci.flags.as_raw(),
            max_sets: ci.max_sets,
            pool_sizes,
            mutable_descriptor_type_lists,
        };
        let mut w = BinWriter::with_capacity(64);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_DESC_POOL, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(pool_h, q, seq);
        // SAFETY: `p_descriptor_pool` checked non-null above.
        unsafe {
            *p_descriptor_pool = vk::DescriptorPool::from_raw(pool_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_descriptor_pool(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if descriptor_pool == vk::DescriptorPool::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let pool_h = HeliosHandle(descriptor_pool.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: pool_h }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_DESC_POOL, 0, dev.context_id, w.as_slice())
            .unwrap_or((0, 0));
        let mut h = dev.handles.lock();
        h.release_pool_descriptor_sets(pool_h, q_used, seq);
        h.free_quarantined(HandleType::DescriptorPool, pool_h, q_used, seq);
    });
}

unsafe extern "system" fn vk_reset_descriptor_pool(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    flags: vk::DescriptorPoolResetFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let pool_h = HeliosHandle(descriptor_pool.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        ResetDescriptorPoolReq {
            pool_handle: pool_h,
            flags: flags.as_raw(),
        }
        .encode(&mut w);
        match dev.transport.send_async_on_queue(
            q,
            OP_VK_RESET_DESC_POOL,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((q_used, seq)) => {
                let mut h = dev.handles.lock();
                h.release_pool_descriptor_sets(pool_h, q_used, seq);
                h.stamp_origin(pool_h, q_used, seq);
                vk::Result::SUCCESS
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

unsafe extern "system" fn vk_allocate_descriptor_sets(
    device: vk::Device,
    p_allocate_info: *const vk::DescriptorSetAllocateInfo<'_>,
    p_descriptor_sets: *mut vk::DescriptorSet,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_POOL_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_allocate_info.is_null() || p_descriptor_sets.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_allocate_info` checked non-null above.
        let ai = unsafe { &*p_allocate_info };
        let count = ai.descriptor_set_count as usize;
        if count == 0 {
            return vk::Result::SUCCESS;
        }
        if ai.p_set_layouts.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let pool_h = HeliosHandle(ai.descriptor_pool.as_raw());
        // SAFETY: Caller supplies `descriptor_set_count` layouts.
        let set_layouts: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(ai.p_set_layouts, count) }
                .iter()
                .map(|l| HeliosHandle(l.as_raw()))
                .collect();

        // SAFETY: Valid Vulkan `pNext` chain.
        let variable_descriptor_counts: Vec<u32> = unsafe {
            find_pnext_const::<vk::DescriptorSetVariableDescriptorCountAllocateInfo<'_>>(
                ai.p_next,
                vk::StructureType::DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
            )
            .and_then(|v| {
                if v.descriptor_set_count > 0 && !v.p_descriptor_counts.is_null() {
                    Some(
                        slice::from_raw_parts(
                            v.p_descriptor_counts,
                            v.descriptor_set_count as usize,
                        )
                        .to_vec(),
                    )
                } else {
                    None
                }
            })
            .unwrap_or_default()
        };

        let mut set_handles = Vec::with_capacity(count);
        {
            let mut h = dev.handles.lock();
            for _ in 0..count {
                match h.alloc(HandleType::DescriptorSet, |q| {
                    dev.transport.consumed_cmd_seq(q)
                }) {
                    Some(sh) => set_handles.push(sh),
                    None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
                }
            }
        }

        let q = dev.transport.select_thread_queue();
        let mut deps = Vec::with_capacity(1 + set_layouts.len());
        deps.push(pool_h);
        deps.extend_from_slice(&set_layouts);
        ensure_deps_on_queue(&dev, q, &deps);

        let req = AllocateDescriptorSetsReq {
            pool_handle: pool_h,
            set_handles: set_handles.clone(),
            set_layouts,
            variable_descriptor_counts,
        };
        let mut w = BinWriter::with_capacity(64 + count * 16);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // Class C Sync because pool exhaustion (`VK_ERROR_OUT_OF_POOL_MEMORY`) is a normal
        // application control-flow signal (e.g. Blender/DXVK/VKD3D allocate a new pool on OOM!).
        let res = match dev.transport.call_sync_on_queue(
            q,
            OP_VK_ALLOCATE_DESC_SETS,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, resp_bytes)) => {
                let mut r = BinReader::new(&resp_bytes);
                VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::ERROR_DEVICE_LOST)
            }
            Err(crate::transport::TransportError::HostError { payload, .. }) => {
                let mut r = BinReader::new(&payload);
                helios_proto::ErrorReplyPayload::decode(&mut r)
                    .map(|ep| vk::Result::from_raw(ep.vk_result))
                    .unwrap_or(vk::Result::ERROR_OUT_OF_POOL_MEMORY)
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        };
        if res != vk::Result::SUCCESS {
            let mut h = dev.handles.lock();
            for sh in set_handles {
                h.free_quarantined(HandleType::DescriptorSet, sh, q, 0);
            }
            return res;
        }
        {
            let mut h = dev.handles.lock();
            h.pool_descriptor_sets
                .entry(pool_h.raw())
                .or_default()
                .extend_from_slice(&set_handles);
        }
        // SAFETY: Caller supplies array of `count` `VkDescriptorSet` outputs.
        unsafe {
            for (i, sh) in set_handles.iter().enumerate() {
                *p_descriptor_sets.add(i) = vk::DescriptorSet::from_raw(sh.raw());
            }
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_free_descriptor_sets(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_count: u32,
    p_descriptor_sets: *const vk::DescriptorSet,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if descriptor_set_count == 0 || p_descriptor_sets.is_null() {
            return vk::Result::SUCCESS;
        }
        // SAFETY: Caller supplies `descriptor_set_count` sets.
        let set_handles: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(p_descriptor_sets, descriptor_set_count as usize) }
                .iter()
                .filter(|s| **s != vk::DescriptorSet::null())
                .map(|s| HeliosHandle(s.as_raw()))
                .collect();
        if set_handles.is_empty() {
            return vk::Result::SUCCESS;
        }
        let pool_h = HeliosHandle(descriptor_pool.as_raw());
        let q = dev.transport.select_thread_queue();
        let mut deps = Vec::with_capacity(1 + set_handles.len());
        deps.push(pool_h);
        deps.extend_from_slice(&set_handles);
        ensure_deps_on_queue(&dev, q, &deps);
        let req = FreeDescriptorSetsReq {
            pool_handle: pool_h,
            set_handles: set_handles.clone(),
        };
        let mut w = BinWriter::with_capacity(32 + set_handles.len() * 8);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_FREE_DESC_SETS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut h = dev.handles.lock();
        if let Some(owned) = h.pool_descriptor_sets.get_mut(&pool_h.raw()) {
            owned.retain(|s| !set_handles.contains(s));
        }
        for sh in set_handles {
            h.free_quarantined(HandleType::DescriptorSet, sh, q_used, seq);
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_update_descriptor_sets(
    device: vk::Device,
    descriptor_write_count: u32,
    p_descriptor_writes: *const vk::WriteDescriptorSet<'_>,
    descriptor_copy_count: u32,
    p_descriptor_copies: *const vk::CopyDescriptorSet<'_>,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let writes = if descriptor_write_count > 0 && !p_descriptor_writes.is_null() {
            // SAFETY: Caller supplies `descriptor_write_count` write descriptors.
            let slice_w =
                unsafe { slice::from_raw_parts(p_descriptor_writes, descriptor_write_count as usize) };
            unsafe { encode_write_descriptor_sets(slice_w) }
        } else {
            Vec::new()
        };
        let copies = if descriptor_copy_count > 0 && !p_descriptor_copies.is_null() {
            // SAFETY: Caller supplies `descriptor_copy_count` copy descriptors.
            unsafe { slice::from_raw_parts(p_descriptor_copies, descriptor_copy_count as usize) }
                .iter()
                .map(|c| CopyDescriptorSetDesc {
                    src_set: HeliosHandle(c.src_set.as_raw()),
                    src_binding: c.src_binding,
                    src_array_element: c.src_array_element,
                    dst_set: HeliosHandle(c.dst_set.as_raw()),
                    dst_binding: c.dst_binding,
                    dst_array_element: c.dst_array_element,
                    descriptor_count: c.descriptor_count,
                })
                .collect()
        } else {
            Vec::new()
        };
        if writes.is_empty() && copies.is_empty() {
            return;
        }

        let q = dev.transport.select_thread_queue();
        let mut deps = Vec::new();
        let mut storage_buf_bindings: Vec<(HeliosHandle, u64, u64, bool)> = Vec::new();
        let mut storage_texel_views: Vec<HeliosHandle> = Vec::new();
        for wr in &writes {
            deps.push(wr.dst_set);
            for i in &wr.image_infos {
                if !i.sampler.is_null() {
                    deps.push(i.sampler);
                }
                if !i.image_view.is_null() {
                    deps.push(i.image_view);
                }
            }
            let is_storage_buf = wr.descriptor_type == vk::DescriptorType::STORAGE_BUFFER.as_raw();
            let is_storage_dyn =
                wr.descriptor_type == vk::DescriptorType::STORAGE_BUFFER_DYNAMIC.as_raw();
            for b in &wr.buffer_infos {
                if !b.buffer.is_null() {
                    deps.push(b.buffer);
                    if is_storage_buf || is_storage_dyn {
                        storage_buf_bindings.push((b.buffer, b.offset, b.range, is_storage_dyn));
                    }
                }
            }
            if wr.descriptor_type == vk::DescriptorType::STORAGE_TEXEL_BUFFER.as_raw() {
                for &vh in &wr.texel_buffer_views {
                    if !vh.is_null() {
                        storage_texel_views.push(vh);
                    }
                }
            }
            deps.extend_from_slice(&wr.texel_buffer_views);
        }
        if !storage_buf_bindings.is_empty() || !storage_texel_views.is_empty() {
            let mem_ranges: Vec<(HeliosHandle, u64, u64)> = {
                let h = dev.handles.lock();
                let mut out = Vec::new();
                for (bh, off, rng, is_dyn) in storage_buf_bindings {
                    if let Some(m) = h.buffers.get(&bh.raw()) {
                        if !m.bound_memory.is_null() && m.size > 0 {
                            if is_dyn {
                                out.push((m.bound_memory, m.bound_offset, m.size));
                            } else if off < m.size {
                                let avail = m.size.saturating_sub(off);
                                let eff = if rng == vk::WHOLE_SIZE { avail } else { rng.min(avail) };
                                if eff > 0 {
                                    out.push((m.bound_memory, m.bound_offset.saturating_add(off), eff));
                                }
                            }
                        }
                    }
                }
                for vh in storage_texel_views {
                    if let Some(&(bh, off, rng)) = h.buffer_views.get(&vh.raw()) {
                        if let Some(m) = h.buffers.get(&bh.raw()) {
                            if !m.bound_memory.is_null() && m.size > 0 && off < m.size {
                                let avail = m.size.saturating_sub(off);
                                let eff = if rng == vk::WHOLE_SIZE { avail } else { rng.min(avail) };
                                if eff > 0 {
                                    out.push((m.bound_memory, m.bound_offset.saturating_add(off), eff));
                                }
                            }
                        }
                    }
                }
                out
            };
            if !mem_ranges.is_empty() {
                let mut mem = dev.memory.lock();
                for (mh, off, sz) in mem_ranges {
                    mem.mark_storage_writable_range(mh, off, sz);
                }
            }
        }
        for c in &copies {
            if !c.src_set.is_null() {
                deps.push(c.src_set);
            }
            if !c.dst_set.is_null() {
                deps.push(c.dst_set);
            }
        }
        ensure_deps_on_queue(&dev, q, &deps);

        // Split arbitrarily large `vkUpdateDescriptorSets` calls (e.g. Blender EEVEE render-graph
        // batches with >8,192 writes across 16-64+ TAA samples) into bounded chunks that stay
        // comfortably within a single SHM bulk arena (<= 512 KiB, <= 1024 entries per packet).
        // Per the Vulkan spec, all writes are emitted strictly before all copies.
        const MAX_DESC_WRITES_PER_CHUNK: usize = 1024;
        const MAX_DESC_INFOS_PER_WRITE: usize = 1024;
        const MAX_DESC_BYTES_PER_CHUNK: usize = 512 * 1024;

        let mut normalized_writes: Vec<WriteDescriptorSetDesc> = Vec::with_capacity(writes.len());
        for wr in writes {
            if wr.image_infos.len() > MAX_DESC_INFOS_PER_WRITE {
                let mut elem = wr.dst_array_element;
                for chunk in wr.image_infos.chunks(MAX_DESC_INFOS_PER_WRITE) {
                    normalized_writes.push(WriteDescriptorSetDesc {
                        dst_set: wr.dst_set,
                        dst_binding: wr.dst_binding,
                        dst_array_element: elem,
                        descriptor_count: chunk.len() as u32,
                        descriptor_type: wr.descriptor_type,
                        image_infos: chunk.to_vec(),
                        buffer_infos: Vec::new(),
                        texel_buffer_views: Vec::new(),
                        inline_uniform_block: Vec::new(),
                    });
                    elem = elem.saturating_add(chunk.len() as u32);
                }
            } else if wr.buffer_infos.len() > MAX_DESC_INFOS_PER_WRITE {
                let mut elem = wr.dst_array_element;
                for chunk in wr.buffer_infos.chunks(MAX_DESC_INFOS_PER_WRITE) {
                    normalized_writes.push(WriteDescriptorSetDesc {
                        dst_set: wr.dst_set,
                        dst_binding: wr.dst_binding,
                        dst_array_element: elem,
                        descriptor_count: chunk.len() as u32,
                        descriptor_type: wr.descriptor_type,
                        image_infos: Vec::new(),
                        buffer_infos: chunk.to_vec(),
                        texel_buffer_views: Vec::new(),
                        inline_uniform_block: Vec::new(),
                    });
                    elem = elem.saturating_add(chunk.len() as u32);
                }
            } else if wr.texel_buffer_views.len() > MAX_DESC_INFOS_PER_WRITE {
                let mut elem = wr.dst_array_element;
                for chunk in wr.texel_buffer_views.chunks(MAX_DESC_INFOS_PER_WRITE) {
                    normalized_writes.push(WriteDescriptorSetDesc {
                        dst_set: wr.dst_set,
                        dst_binding: wr.dst_binding,
                        dst_array_element: elem,
                        descriptor_count: chunk.len() as u32,
                        descriptor_type: wr.descriptor_type,
                        image_infos: Vec::new(),
                        buffer_infos: Vec::new(),
                        texel_buffer_views: chunk.to_vec(),
                        inline_uniform_block: Vec::new(),
                    });
                    elem = elem.saturating_add(chunk.len() as u32);
                }
            } else {
                normalized_writes.push(wr);
            }
        }

        let flush_chunk = |chunk_writes: Vec<WriteDescriptorSetDesc>,
                           chunk_copies: Vec<CopyDescriptorSetDesc>| {
            if chunk_writes.is_empty() && chunk_copies.is_empty() {
                return;
            }
            let req = UpdateDescriptorSetsReq {
                writes: chunk_writes,
                copies: chunk_copies,
            };
            let mut w = BinWriter::with_capacity(1024);
            if let Err(e) = req.encode(&mut w) {
                log::warn!("helios-vk-icd: UpdateDescriptorSetsReq encode failed: {e:?}");
                return;
            }
            match dev.transport.send_async_on_queue(
                q,
                OP_VK_UPDATE_DESC_SETS,
                0,
                dev.context_id,
                w.as_slice(),
            ) {
                Ok((q_used, seq)) => {
                    let mut h = dev.handles.lock();
                    for wr in &req.writes {
                        h.stamp_origin(wr.dst_set, q_used, seq);
                    }
                    for c in &req.copies {
                        h.stamp_origin(c.dst_set, q_used, seq);
                    }
                }
                Err(e) => {
                    log::warn!("helios-vk-icd: OP_VK_UPDATE_DESC_SETS send failed: {e:?}");
                }
            }
        };

        let mut cur_writes: Vec<WriteDescriptorSetDesc> = Vec::new();
        let mut cur_bytes: usize = 16;
        for wr in normalized_writes {
            let est = 48
                + wr.image_infos.len() * 20
                + wr.buffer_infos.len() * 24
                + wr.texel_buffer_views.len() * 8
                + wr.inline_uniform_block.len();
            if !cur_writes.is_empty()
                && (cur_writes.len() >= MAX_DESC_WRITES_PER_CHUNK
                    || cur_bytes.saturating_add(est) > MAX_DESC_BYTES_PER_CHUNK)
            {
                flush_chunk(std::mem::take(&mut cur_writes), Vec::new());
                cur_bytes = 16;
            }
            cur_bytes = cur_bytes.saturating_add(est);
            cur_writes.push(wr);
        }

        if copies.is_empty() {
            flush_chunk(cur_writes, Vec::new());
        } else if cur_writes.len() + copies.len() <= MAX_DESC_WRITES_PER_CHUNK
            && cur_bytes + copies.len() * 36 <= MAX_DESC_BYTES_PER_CHUNK
        {
            flush_chunk(cur_writes, copies);
        } else {
            flush_chunk(cur_writes, Vec::new());
            for chunk in copies.chunks(MAX_DESC_WRITES_PER_CHUNK) {
                flush_chunk(Vec::new(), chunk.to_vec());
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Pipeline Layouts, Pipeline Caches, Graphics & Compute Pipelines
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_pipeline_layout(
    device: vk::Device,
    p_create_info: *const vk::PipelineLayoutCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipeline_layout: *mut vk::PipelineLayout,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_pipeline_layout.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let layout_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::PipelineLayout, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let set_layouts: Vec<HeliosHandle> =
            if ci.set_layout_count > 0 && !ci.p_set_layouts.is_null() {
                // SAFETY: Caller supplies `set_layout_count` layouts.
                unsafe { slice::from_raw_parts(ci.p_set_layouts, ci.set_layout_count as usize) }
                    .iter()
                    .map(|l| HeliosHandle(l.as_raw()))
                    .collect()
            } else {
                Vec::new()
            };
        let push_constant_ranges =
            if ci.push_constant_range_count > 0 && !ci.p_push_constant_ranges.is_null() {
                // SAFETY: Caller supplies `push_constant_range_count` ranges.
                unsafe {
                    slice::from_raw_parts(
                        ci.p_push_constant_ranges,
                        ci.push_constant_range_count as usize,
                    )
                }
                .iter()
                .map(|r| PushConstantRangeDesc {
                    stage_flags: r.stage_flags.as_raw(),
                    offset: r.offset,
                    size: r.size,
                })
                .collect()
            } else {
                Vec::new()
            };

        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &set_layouts);

        let req = CreatePipelineLayoutReq {
            layout_handle: layout_h,
            flags: ci.flags.as_raw(),
            set_layouts,
            push_constant_ranges,
        };
        let mut w = BinWriter::with_capacity(64);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_PIPELINE_LAYOUT,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(layout_h, q_used, seq);
        if crate::helios_profile_enabled() {
            eprintln!(
                "[HELIOS_TRACE] CREATE_PL h={:#x} q={q_used} seq={seq} set_layouts={:?}",
                layout_h.raw(),
                req.set_layouts.iter().map(|x| format!("{:#x}", x.raw())).collect::<Vec<_>>()
            );
        }
        // SAFETY: `p_pipeline_layout` checked non-null above.
        unsafe {
            *p_pipeline_layout = vk::PipelineLayout::from_raw(layout_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_pipeline_layout(
    device: vk::Device,
    pipeline_layout: vk::PipelineLayout,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::PipelineLayout,
            OP_VK_DESTROY_PIPELINE_LAYOUT,
            pipeline_layout.as_raw(),
        );
    });
}

unsafe extern "system" fn vk_create_pipeline_cache(
    device: vk::Device,
    p_create_info: *const vk::PipelineCacheCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipeline_cache: *mut vk::PipelineCache,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_pipeline_cache.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let cache_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::PipelineCache, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        // Security invariant (Spec 03 §4): Guest `pInitialData` is NEVER sent to host!
        let mut w = BinWriter::with_capacity(16);
        CreatePipelineCacheReq {
            cache_handle: cache_h,
            flags: ci.flags.as_raw(),
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_PIPELINE_CACHE, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(cache_h, q, seq);
        // SAFETY: `p_pipeline_cache` checked non-null above.
        unsafe {
            *p_pipeline_cache = vk::PipelineCache::from_raw(cache_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_pipeline_cache(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::PipelineCache,
            OP_VK_DESTROY_PIPELINE_CACHE,
            pipeline_cache.as_raw(),
        );
    });
}

unsafe extern "system" fn vk_get_pipeline_cache_data(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    p_data_size: *mut usize,
    p_data: *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_data_size.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let cache_h = HeliosHandle(pipeline_cache.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[cache_h]);
        // SAFETY: `p_data_size` checked non-null above.
        let cap = if p_data.is_null() {
            0u32
        } else {
            (unsafe { *p_data_size }).min(u32::MAX as usize) as u32
        };
        let mut w = BinWriter::with_capacity(16);
        GetPipelineCacheDataReq {
            cache_handle: cache_h,
            max_bytes: cap,
        }
        .encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_PIPELINE_CACHE_DATA,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = GetPipelineCacheDataResp::decode(&mut r) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let vr = vk::Result::from_raw(resp.vk_result);
        if vr != vk::Result::SUCCESS && vr != vk::Result::INCOMPLETE {
            return vr;
        }
        if p_data.is_null() {
            // SAFETY: `p_data_size` checked non-null above.
            unsafe {
                *p_data_size = resp.data.len();
            }
            return vk::Result::SUCCESS;
        }
        // SAFETY: Caller supplies `*p_data_size` writable bytes in `p_data`.
        let out_cap = unsafe { *p_data_size };
        let n = out_cap.min(resp.data.len());
        unsafe {
            ptr::copy_nonoverlapping(resp.data.as_ptr(), p_data.cast::<u8>(), n);
            *p_data_size = n;
        }
        if n < resp.data.len() {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    })
}

unsafe extern "system" fn vk_merge_pipeline_caches(
    device: vk::Device,
    dst_cache: vk::PipelineCache,
    src_cache_count: u32,
    p_src_caches: *const vk::PipelineCache,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if src_cache_count == 0 || p_src_caches.is_null() {
            return vk::Result::SUCCESS;
        }
        let dst_h = HeliosHandle(dst_cache.as_raw());
        // SAFETY: Caller supplies `src_cache_count` caches.
        let src_caches: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(p_src_caches, src_cache_count as usize) }
                .iter()
                .map(|c| HeliosHandle(c.as_raw()))
                .collect();
        let q = dev.transport.select_thread_queue();
        let mut deps = Vec::with_capacity(1 + src_caches.len());
        deps.push(dst_h);
        deps.extend_from_slice(&src_caches);
        ensure_deps_on_queue(&dev, q, &deps);

        let req = MergePipelineCachesReq {
            dst_cache: dst_h,
            src_caches,
        };
        let mut w = BinWriter::with_capacity(64);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        match dev.transport.send_async_on_queue(
            q,
            OP_VK_MERGE_PIPELINE_CACHES,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((q_used, seq)) => {
                dev.handles.lock().stamp_origin(dst_h, q_used, seq);
                vk::Result::SUCCESS
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

unsafe extern "system" fn vk_create_graphics_pipelines(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if create_info_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_create_infos.is_null() || p_pipelines.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `create_info_count` graphics pipeline create infos.
        let infos = unsafe { slice::from_raw_parts(p_create_infos, create_info_count as usize) };
        let mut descs = Vec::with_capacity(infos.len());
        let q = dev.transport.select_thread_queue();
        let mut handles_out = Vec::with_capacity(infos.len());
        let mut temp_modules = Vec::new();
        let mut deps = Vec::new();
        let cache_h = HeliosHandle(pipeline_cache.as_raw());
        if !cache_h.is_null() {
            deps.push(cache_h);
        }

        for ci in infos {
            let pipe_h = {
                let mut h = dev.handles.lock();
                match h.alloc(HandleType::Pipeline, |qid| dev.transport.consumed_cmd_seq(qid)) {
                    Some(handle) => handle,
                    None => {
                        destroy_temp_shader_modules(&dev, q, &temp_modules);
                        return vk::Result::ERROR_TOO_MANY_OBJECTS;
                    }
                }
            };
            handles_out.push(pipe_h);

            let mut stages = Vec::new();
            if ci.stage_count > 0 && !ci.p_stages.is_null() {
                // SAFETY: Caller supplies `stage_count` stages.
                for st in unsafe { slice::from_raw_parts(ci.p_stages, ci.stage_count as usize) } {
                    let sd = match unsafe { encode_shader_stage(&dev, q, st, &mut temp_modules) } {
                        Ok(sd) => sd,
                        Err(err) => {
                            destroy_temp_shader_modules(&dev, q, &temp_modules);
                            return err;
                        }
                    };
                    deps.push(sd.module);
                    stages.push(sd);
                }
            }

            let mut vertex_bindings = Vec::new();
            let mut vertex_attributes = Vec::new();
            let mut vertex_binding_divisors = Vec::new();
            if !ci.p_vertex_input_state.is_null() {
                // SAFETY: Non-null vertex input state.
                let vi = unsafe { &*ci.p_vertex_input_state };
                if vi.vertex_binding_description_count > 0
                    && !vi.p_vertex_binding_descriptions.is_null()
                {
                    for b in unsafe {
                        slice::from_raw_parts(
                            vi.p_vertex_binding_descriptions,
                            vi.vertex_binding_description_count as usize,
                        )
                    } {
                        vertex_bindings.push(VertexInputBindingDesc {
                            binding: b.binding,
                            stride: b.stride,
                            input_rate: b.input_rate.as_raw(),
                        });
                    }
                }
                if vi.vertex_attribute_description_count > 0
                    && !vi.p_vertex_attribute_descriptions.is_null()
                {
                    for a in unsafe {
                        slice::from_raw_parts(
                            vi.p_vertex_attribute_descriptions,
                            vi.vertex_attribute_description_count as usize,
                        )
                    } {
                        vertex_attributes.push(VertexInputAttributeDesc {
                            location: a.location,
                            binding: a.binding,
                            format: a.format.as_raw(),
                            offset: a.offset,
                        });
                    }
                }
                if let Some(div) = unsafe {
                    find_pnext_const::<vk::PipelineVertexInputDivisorStateCreateInfoKHR<'_>>(
                        vi.p_next,
                        vk::StructureType::PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_KHR,
                    )
                } {
                    if div.vertex_binding_divisor_count > 0
                        && !div.p_vertex_binding_divisors.is_null()
                    {
                        for d in unsafe {
                            slice::from_raw_parts(
                                div.p_vertex_binding_divisors,
                                div.vertex_binding_divisor_count as usize,
                            )
                        } {
                            vertex_binding_divisors.push((d.binding, d.divisor));
                        }
                    }
                }
            }

            let (topology, primitive_restart_enable) = if !ci.p_input_assembly_state.is_null() {
                let ia = unsafe { &*ci.p_input_assembly_state };
                (ia.topology.as_raw(), ia.primitive_restart_enable != vk::FALSE)
            } else {
                (vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(), false)
            };

            let has_tessellation_state = !ci.p_tessellation_state.is_null();
            let (patch_control_points, has_tess_domain_origin, tess_domain_origin) =
                if has_tessellation_state {
                    let ts = unsafe { &*ci.p_tessellation_state };
                    let (has_dom, dom_origin) = unsafe {
                        if let Some(tdo) =
                            find_pnext_const::<vk::PipelineTessellationDomainOriginStateCreateInfo<'_>>(
                                ts.p_next,
                                vk::StructureType::PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO,
                            )
                        {
                            (true, tdo.domain_origin.as_raw())
                        } else {
                            (false, 0)
                        }
                    };
                    (ts.patch_control_points, has_dom, dom_origin)
                } else {
                    (0, false, 0)
                };

            let mut viewports = Vec::new();
            let mut scissors = Vec::new();
            let mut viewport_count = 0u32;
            let mut scissor_count = 0u32;
            let mut negative_one_to_one = false;
            if !ci.p_viewport_state.is_null() {
                let vp = unsafe { &*ci.p_viewport_state };
                viewport_count = vp.viewport_count;
                scissor_count = vp.scissor_count;
                if vp.viewport_count > 0 && !vp.p_viewports.is_null() {
                    for v in unsafe { slice::from_raw_parts(vp.p_viewports, vp.viewport_count as usize) } {
                        viewports.push(CmdViewportPod {
                            x: v.x,
                            y: v.y,
                            width: v.width,
                            height: v.height,
                            min_depth: v.min_depth,
                            max_depth: v.max_depth,
                        });
                    }
                }
                if vp.scissor_count > 0 && !vp.p_scissors.is_null() {
                    for s in unsafe { slice::from_raw_parts(vp.p_scissors, vp.scissor_count as usize) } {
                        scissors.push(CmdRect2DPod {
                            x: s.offset.x,
                            y: s.offset.y,
                            width: s.extent.width,
                            height: s.extent.height,
                        });
                    }
                }
                if let Some(dcc) = unsafe {
                    find_pnext_const::<vk::PipelineViewportDepthClipControlCreateInfoEXT<'_>>(
                        vp.p_next,
                        vk::StructureType::PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
                    )
                } {
                    negative_one_to_one = dcc.negative_one_to_one != vk::FALSE;
                }
            }

            // Strip DERIVATIVE_BIT since basePipelineHandle is not forwarded across RPC.
            let clean_flags = ci.flags & !vk::PipelineCreateFlags::DERIVATIVE;
            let mut desc = GraphicsPipelineDesc {
                pipeline_handle: pipe_h,
                flags: clean_flags.as_raw(),
                stages,
                vertex_bindings,
                vertex_attributes,
                topology,
                primitive_restart_enable,
                patch_control_points,
                viewports,
                scissors,
                viewport_count,
                scissor_count,
                line_width: 1.0,
                rasterization_samples: 1,
                layout: HeliosHandle(ci.layout.as_raw()),
                render_pass: HeliosHandle(ci.render_pass.as_raw()),
                subpass: ci.subpass,
                vertex_binding_divisors,
                has_tess_domain_origin,
                tess_domain_origin,
                negative_one_to_one,
                has_tessellation_state,
                ..Default::default()
            };
            deps.push(desc.layout);
            if !desc.render_pass.is_null() {
                deps.push(desc.render_pass);
            }

            if !ci.p_rasterization_state.is_null() {
                let rs = unsafe { &*ci.p_rasterization_state };
                desc.depth_clamp_enable = rs.depth_clamp_enable != vk::FALSE;
                desc.rasterizer_discard_enable = rs.rasterizer_discard_enable != vk::FALSE;
                desc.polygon_mode = rs.polygon_mode.as_raw();
                desc.cull_mode = rs.cull_mode.as_raw();
                desc.front_face = rs.front_face.as_raw();
                desc.depth_bias_enable = rs.depth_bias_enable != vk::FALSE;
                desc.depth_bias_constant_factor = rs.depth_bias_constant_factor;
                desc.depth_bias_clamp = rs.depth_bias_clamp;
                desc.depth_bias_slope_factor = rs.depth_bias_slope_factor;
                desc.line_width = rs.line_width;
                if let Some(dc) = unsafe {
                    find_pnext_const::<vk::PipelineRasterizationDepthClipStateCreateInfoEXT<'_>>(
                        rs.p_next,
                        vk::StructureType::PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
                    )
                } {
                    desc.has_depth_clip_enable = true;
                    desc.depth_clip_enable = dc.depth_clip_enable != vk::FALSE;
                }
                if let Some(st) = unsafe {
                    find_pnext_const::<vk::PipelineRasterizationStateStreamCreateInfoEXT<'_>>(
                        rs.p_next,
                        vk::StructureType::PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT,
                    )
                } {
                    desc.has_rasterization_stream = true;
                    desc.rasterization_stream = st.rasterization_stream;
                }
                if let Some(pv) = unsafe {
                    find_pnext_const::<vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT<'_>>(
                        rs.p_next,
                        vk::StructureType::PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
                    )
                } {
                    desc.has_provoking_vertex = true;
                    desc.provoking_vertex_mode = pv.provoking_vertex_mode.as_raw();
                }
                if let Some(ls) = unsafe {
                    find_pnext_const::<vk::PipelineRasterizationLineStateCreateInfoKHR<'_>>(
                        rs.p_next,
                        vk::StructureType::PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR,
                    )
                } {
                    desc.has_line_state = true;
                    desc.line_rasterization_mode = ls.line_rasterization_mode.as_raw();
                    desc.stippled_line_enable = ls.stippled_line_enable != vk::FALSE;
                    desc.line_stipple_factor = ls.line_stipple_factor;
                    desc.line_stipple_pattern = ls.line_stipple_pattern;
                }
            }

            if !ci.p_multisample_state.is_null() {
                let ms = unsafe { &*ci.p_multisample_state };
                desc.rasterization_samples = ms.rasterization_samples.as_raw().max(1);
                desc.sample_shading_enable = ms.sample_shading_enable != vk::FALSE;
                desc.min_sample_shading = ms.min_sample_shading;
                if !ms.p_sample_mask.is_null() {
                    let words = (desc.rasterization_samples as usize).div_ceil(32).max(1);
                    desc.sample_mask
                        .extend_from_slice(unsafe { slice::from_raw_parts(ms.p_sample_mask, words) });
                }
                desc.alpha_to_coverage_enable = ms.alpha_to_coverage_enable != vk::FALSE;
                desc.alpha_to_one_enable = ms.alpha_to_one_enable != vk::FALSE;
            }

            if !ci.p_depth_stencil_state.is_null() {
                let ds = unsafe { &*ci.p_depth_stencil_state };
                desc.depth_test_enable = ds.depth_test_enable != vk::FALSE;
                desc.depth_write_enable = ds.depth_write_enable != vk::FALSE;
                desc.depth_compare_op = ds.depth_compare_op.as_raw();
                desc.depth_bounds_test_enable = ds.depth_bounds_test_enable != vk::FALSE;
                desc.stencil_test_enable = ds.stencil_test_enable != vk::FALSE;
                let cvt = |s: vk::StencilOpState| StencilOpStateDesc {
                    fail_op: s.fail_op.as_raw(),
                    pass_op: s.pass_op.as_raw(),
                    depth_fail_op: s.depth_fail_op.as_raw(),
                    compare_op: s.compare_op.as_raw(),
                    compare_mask: s.compare_mask,
                    write_mask: s.write_mask,
                    reference: s.reference,
                };
                desc.front_stencil = cvt(ds.front);
                desc.back_stencil = cvt(ds.back);
                desc.min_depth_bounds = ds.min_depth_bounds;
                desc.max_depth_bounds = ds.max_depth_bounds;
            }

            if !ci.p_color_blend_state.is_null() {
                let cb = unsafe { &*ci.p_color_blend_state };
                desc.logic_op_enable = cb.logic_op_enable != vk::FALSE;
                desc.logic_op = cb.logic_op.as_raw();
                desc.blend_constants = cb.blend_constants;
                if cb.attachment_count > 0 && !cb.p_attachments.is_null() {
                    for a in unsafe {
                        slice::from_raw_parts(cb.p_attachments, cb.attachment_count as usize)
                    } {
                        desc.color_blend_attachments
                            .push(PipelineColorBlendAttachmentDesc {
                                blend_enable: a.blend_enable != vk::FALSE,
                                src_color_blend_factor: a.src_color_blend_factor.as_raw(),
                                dst_color_blend_factor: a.dst_color_blend_factor.as_raw(),
                                color_blend_op: a.color_blend_op.as_raw(),
                                src_alpha_blend_factor: a.src_alpha_blend_factor.as_raw(),
                                dst_alpha_blend_factor: a.dst_alpha_blend_factor.as_raw(),
                                alpha_blend_op: a.alpha_blend_op.as_raw(),
                                color_write_mask: a.color_write_mask.as_raw(),
                            });
                    }
                }
                if let Some(cw) = unsafe {
                    find_pnext_const::<vk::PipelineColorWriteCreateInfoEXT<'_>>(
                        cb.p_next,
                        vk::StructureType::PIPELINE_COLOR_WRITE_CREATE_INFO_EXT,
                    )
                } {
                    if cw.attachment_count > 0 && !cw.p_color_write_enables.is_null() {
                        desc.color_write_enables.extend_from_slice(unsafe {
                            slice::from_raw_parts(
                                cw.p_color_write_enables,
                                cw.attachment_count as usize,
                            )
                        });
                    }
                }
            }

            if !ci.p_dynamic_state.is_null() {
                let dy = unsafe { &*ci.p_dynamic_state };
                if dy.dynamic_state_count > 0 && !dy.p_dynamic_states.is_null() {
                    for s in unsafe {
                        slice::from_raw_parts(dy.p_dynamic_states, dy.dynamic_state_count as usize)
                    } {
                        desc.dynamic_states.push(s.as_raw());
                    }
                }
            }

            // `VK_KHR_dynamic_rendering`: parse `VkPipelineRenderingCreateInfo` from `pNext`.
            // SAFETY: Valid Vulkan `pNext` chain.
            if let Some(pr) = unsafe {
                find_pnext_const::<vk::PipelineRenderingCreateInfo<'_>>(
                    ci.p_next,
                    vk::StructureType::PIPELINE_RENDERING_CREATE_INFO,
                )
            } {
                desc.rendering_view_mask = pr.view_mask;
                if pr.color_attachment_count > 0 && !pr.p_color_attachment_formats.is_null() {
                    for f in unsafe {
                        slice::from_raw_parts(
                            pr.p_color_attachment_formats,
                            pr.color_attachment_count as usize,
                        )
                    } {
                        desc.rendering_color_formats.push(f.as_raw());
                    }
                }
                desc.rendering_depth_format = pr.depth_attachment_format.as_raw();
                desc.rendering_stencil_format = pr.stencil_attachment_format.as_raw();
            }

            descs.push(desc);
        }

        ensure_deps_on_queue(&dev, q, &deps);

        let req = CreateGraphicsPipelinesReq {
            pipeline_cache: cache_h,
            pipelines: descs,
        };
        let mut w = BinWriter::with_capacity(512);
        if req.encode(&mut w).is_err() {
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_GRAPHICS_PIPELINES,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            for (i, ph) in handles_out.iter().enumerate() {
                h.stamp_origin(*ph, q_used, seq);
                // SAFETY: Caller supplies array of `create_info_count` outputs.
                unsafe {
                    *p_pipelines.add(i) = vk::Pipeline::from_raw(ph.raw());
                }
            }
        }
        destroy_temp_shader_modules(&dev, q, &temp_modules);
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_create_compute_pipelines(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::ComputePipelineCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if create_info_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_create_infos.is_null() || p_pipelines.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `create_info_count` compute pipeline create infos.
        let infos = unsafe { slice::from_raw_parts(p_create_infos, create_info_count as usize) };
        let q = dev.transport.select_thread_queue();
        let mut descs = Vec::with_capacity(infos.len());
        let mut handles_out = Vec::with_capacity(infos.len());
        let mut temp_modules = Vec::new();
        let mut deps = Vec::new();
        let cache_h = HeliosHandle(pipeline_cache.as_raw());
        if !cache_h.is_null() {
            deps.push(cache_h);
        }

        for ci in infos {
            let pipe_h = {
                let mut h = dev.handles.lock();
                match h.alloc(HandleType::Pipeline, |qid| dev.transport.consumed_cmd_seq(qid)) {
                    Some(handle) => handle,
                    None => {
                        destroy_temp_shader_modules(&dev, q, &temp_modules);
                        return vk::Result::ERROR_TOO_MANY_OBJECTS;
                    }
                }
            };
            handles_out.push(pipe_h);
            let stage = match unsafe { encode_shader_stage(&dev, q, &ci.stage, &mut temp_modules) } {
                Ok(sd) => sd,
                Err(err) => {
                    destroy_temp_shader_modules(&dev, q, &temp_modules);
                    return err;
                }
            };
            let layout = HeliosHandle(ci.layout.as_raw());
            deps.push(stage.module);
            deps.push(layout);
            let clean_flags = ci.flags & !vk::PipelineCreateFlags::DERIVATIVE;
            descs.push(ComputePipelineDesc {
                pipeline_handle: pipe_h,
                flags: clean_flags.as_raw(),
                stage,
                layout,
            });
        }

        ensure_deps_on_queue(&dev, q, &deps);

        let req = CreateComputePipelinesReq {
            pipeline_cache: cache_h,
            pipelines: descs,
        };
        let mut w = BinWriter::with_capacity(256);
        if req.encode(&mut w).is_err() {
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_COMPUTE_PIPELINES,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            for (i, ph) in handles_out.iter().enumerate() {
                h.stamp_origin(*ph, q_used, seq);
                // SAFETY: Caller supplies array of `create_info_count` outputs.
                unsafe {
                    *p_pipelines.add(i) = vk::Pipeline::from_raw(ph.raw());
                }
            }
        }
        destroy_temp_shader_modules(&dev, q, &temp_modules);
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_pipeline(
    device: vk::Device,
    pipeline: vk::Pipeline,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::Pipeline,
            OP_VK_DESTROY_PIPELINE,
            pipeline.as_raw(),
        );
    });
}

// ---------------------------------------------------------------------------
// Render Passes & Framebuffers
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_render_pass(
    device: vk::Device,
    p_create_info: *const vk::RenderPassCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_render_pass: *mut vk::RenderPass,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_render_pass.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let rp_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::RenderPass, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        let attachments = if ci.attachment_count > 0 && !ci.p_attachments.is_null() {
            unsafe { slice::from_raw_parts(ci.p_attachments, ci.attachment_count as usize) }
                .iter()
                .map(|a| AttachmentDescriptionDesc {
                    flags: a.flags.as_raw(),
                    format: a.format.as_raw(),
                    samples: a.samples.as_raw().max(1),
                    load_op: a.load_op.as_raw(),
                    store_op: a.store_op.as_raw(),
                    stencil_load_op: a.stencil_load_op.as_raw(),
                    stencil_store_op: a.stencil_store_op.as_raw(),
                    initial_layout: a.initial_layout.as_raw(),
                    final_layout: a.final_layout.as_raw(),
                })
                .collect()
        } else {
            Vec::new()
        };

        let cvt_refs = |ptr: *const vk::AttachmentReference, cnt: u32| -> Vec<AttachmentReferenceDesc> {
            if cnt == 0 || ptr.is_null() {
                return Vec::new();
            }
            unsafe { slice::from_raw_parts(ptr, cnt as usize) }
                .iter()
                .map(|r| AttachmentReferenceDesc {
                    attachment: r.attachment,
                    layout: r.layout.as_raw(),
                    aspect_mask: 0,
                })
                .collect()
        };

        let subpasses = if ci.subpass_count > 0 && !ci.p_subpasses.is_null() {
            unsafe { slice::from_raw_parts(ci.p_subpasses, ci.subpass_count as usize) }
                .iter()
                .map(|s| SubpassDescriptionDesc {
                    flags: s.flags.as_raw(),
                    pipeline_bind_point: s.pipeline_bind_point.as_raw(),
                    view_mask: 0,
                    input_attachments: cvt_refs(s.p_input_attachments, s.input_attachment_count),
                    color_attachments: cvt_refs(s.p_color_attachments, s.color_attachment_count),
                    resolve_attachments: if !s.p_resolve_attachments.is_null() {
                        cvt_refs(s.p_resolve_attachments, s.color_attachment_count)
                    } else {
                        Vec::new()
                    },
                    depth_stencil_attachment: if !s.p_depth_stencil_attachment.is_null() {
                        let d = unsafe { &*s.p_depth_stencil_attachment };
                        Some(AttachmentReferenceDesc {
                            attachment: d.attachment,
                            layout: d.layout.as_raw(),
                            aspect_mask: 0,
                        })
                    } else {
                        None
                    },
                    preserve_attachments: if s.preserve_attachment_count > 0
                        && !s.p_preserve_attachments.is_null()
                    {
                        unsafe {
                            slice::from_raw_parts(
                                s.p_preserve_attachments,
                                s.preserve_attachment_count as usize,
                            )
                        }
                        .to_vec()
                    } else {
                        Vec::new()
                    },
                })
                .collect()
        } else {
            Vec::new()
        };

        let dependencies = if ci.dependency_count > 0 && !ci.p_dependencies.is_null() {
            unsafe { slice::from_raw_parts(ci.p_dependencies, ci.dependency_count as usize) }
                .iter()
                .map(|d| SubpassDependencyDesc {
                    src_subpass: d.src_subpass,
                    dst_subpass: d.dst_subpass,
                    src_stage_mask: d.src_stage_mask.as_raw(),
                    dst_stage_mask: d.dst_stage_mask.as_raw(),
                    src_access_mask: d.src_access_mask.as_raw(),
                    dst_access_mask: d.dst_access_mask.as_raw(),
                    dependency_flags: d.dependency_flags.as_raw(),
                    view_offset: 0,
                })
                .collect()
        } else {
            Vec::new()
        };

        let req = CreateRenderPassReq {
            render_pass_handle: rp_h,
            flags: ci.flags.as_raw(),
            attachments,
            subpasses,
            dependencies,
            correlated_view_masks: Vec::new(),
        };
        let mut w = BinWriter::with_capacity(256);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_RENDER_PASS2, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(rp_h, q, seq);
        // SAFETY: `p_render_pass` checked non-null above.
        unsafe {
            *p_render_pass = vk::RenderPass::from_raw(rp_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_create_render_pass2(
    device: vk::Device,
    p_create_info: *const vk::RenderPassCreateInfo2<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_render_pass: *mut vk::RenderPass,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_render_pass.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let rp_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::RenderPass, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        let attachments = if ci.attachment_count > 0 && !ci.p_attachments.is_null() {
            unsafe { slice::from_raw_parts(ci.p_attachments, ci.attachment_count as usize) }
                .iter()
                .map(|a| AttachmentDescriptionDesc {
                    flags: a.flags.as_raw(),
                    format: a.format.as_raw(),
                    samples: a.samples.as_raw().max(1),
                    load_op: a.load_op.as_raw(),
                    store_op: a.store_op.as_raw(),
                    stencil_load_op: a.stencil_load_op.as_raw(),
                    stencil_store_op: a.stencil_store_op.as_raw(),
                    initial_layout: a.initial_layout.as_raw(),
                    final_layout: a.final_layout.as_raw(),
                })
                .collect()
        } else {
            Vec::new()
        };

        let cvt_refs2 =
            |ptr: *const vk::AttachmentReference2<'_>, cnt: u32| -> Vec<AttachmentReferenceDesc> {
                if cnt == 0 || ptr.is_null() {
                    return Vec::new();
                }
                unsafe { slice::from_raw_parts(ptr, cnt as usize) }
                    .iter()
                    .map(|r| AttachmentReferenceDesc {
                        attachment: r.attachment,
                        layout: r.layout.as_raw(),
                        aspect_mask: r.aspect_mask.as_raw(),
                    })
                    .collect()
            };

        let subpasses = if ci.subpass_count > 0 && !ci.p_subpasses.is_null() {
            unsafe { slice::from_raw_parts(ci.p_subpasses, ci.subpass_count as usize) }
                .iter()
                .map(|s| SubpassDescriptionDesc {
                    flags: s.flags.as_raw(),
                    pipeline_bind_point: s.pipeline_bind_point.as_raw(),
                    view_mask: s.view_mask,
                    input_attachments: cvt_refs2(s.p_input_attachments, s.input_attachment_count),
                    color_attachments: cvt_refs2(s.p_color_attachments, s.color_attachment_count),
                    resolve_attachments: if !s.p_resolve_attachments.is_null() {
                        cvt_refs2(s.p_resolve_attachments, s.color_attachment_count)
                    } else {
                        Vec::new()
                    },
                    depth_stencil_attachment: if !s.p_depth_stencil_attachment.is_null() {
                        let d = unsafe { &*s.p_depth_stencil_attachment };
                        Some(AttachmentReferenceDesc {
                            attachment: d.attachment,
                            layout: d.layout.as_raw(),
                            aspect_mask: d.aspect_mask.as_raw(),
                        })
                    } else {
                        None
                    },
                    preserve_attachments: if s.preserve_attachment_count > 0
                        && !s.p_preserve_attachments.is_null()
                    {
                        unsafe {
                            slice::from_raw_parts(
                                s.p_preserve_attachments,
                                s.preserve_attachment_count as usize,
                            )
                        }
                        .to_vec()
                    } else {
                        Vec::new()
                    },
                })
                .collect()
        } else {
            Vec::new()
        };

        let dependencies = if ci.dependency_count > 0 && !ci.p_dependencies.is_null() {
            unsafe { slice::from_raw_parts(ci.p_dependencies, ci.dependency_count as usize) }
                .iter()
                .map(|d| SubpassDependencyDesc {
                    src_subpass: d.src_subpass,
                    dst_subpass: d.dst_subpass,
                    src_stage_mask: d.src_stage_mask.as_raw(),
                    dst_stage_mask: d.dst_stage_mask.as_raw(),
                    src_access_mask: d.src_access_mask.as_raw(),
                    dst_access_mask: d.dst_access_mask.as_raw(),
                    dependency_flags: d.dependency_flags.as_raw(),
                    view_offset: d.view_offset,
                })
                .collect()
        } else {
            Vec::new()
        };

        let correlated_view_masks =
            if ci.correlated_view_mask_count > 0 && !ci.p_correlated_view_masks.is_null() {
                unsafe {
                    slice::from_raw_parts(
                        ci.p_correlated_view_masks,
                        ci.correlated_view_mask_count as usize,
                    )
                }
                .to_vec()
            } else {
                Vec::new()
            };

        let req = CreateRenderPassReq {
            render_pass_handle: rp_h,
            flags: ci.flags.as_raw(),
            attachments,
            subpasses,
            dependencies,
            correlated_view_masks,
        };
        let mut w = BinWriter::with_capacity(256);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_RENDER_PASS2, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(rp_h, q, seq);
        // SAFETY: `p_render_pass` checked non-null above.
        unsafe {
            *p_render_pass = vk::RenderPass::from_raw(rp_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_render_pass(
    device: vk::Device,
    render_pass: vk::RenderPass,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::RenderPass,
            OP_VK_DESTROY_RENDER_PASS,
            render_pass.as_raw(),
        );
    });
}

unsafe extern "system" fn vk_create_framebuffer(
    device: vk::Device,
    p_create_info: *const vk::FramebufferCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_framebuffer: *mut vk::Framebuffer,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_framebuffer.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let fb_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::Framebuffer, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let render_pass = HeliosHandle(ci.render_pass.as_raw());
        let attachments: Vec<HeliosHandle> =
            if ci.attachment_count > 0 && !ci.p_attachments.is_null() {
                unsafe { slice::from_raw_parts(ci.p_attachments, ci.attachment_count as usize) }
                    .iter()
                    .map(|v| HeliosHandle(v.as_raw()))
                    .collect()
            } else {
                Vec::new()
            };

        let q = dev.transport.select_thread_queue();
        let mut deps = Vec::with_capacity(1 + attachments.len());
        deps.push(render_pass);
        deps.extend_from_slice(&attachments);
        ensure_deps_on_queue(&dev, q, &deps);

        let req = CreateFramebufferReq {
            framebuffer_handle: fb_h,
            flags: ci.flags.as_raw(),
            render_pass,
            attachments,
            width: ci.width,
            height: ci.height,
            layers: ci.layers,
        };
        let mut w = BinWriter::with_capacity(64);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_FRAMEBUFFER,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(fb_h, q_used, seq);
        // SAFETY: `p_framebuffer` checked non-null above.
        unsafe {
            *p_framebuffer = vk::Framebuffer::from_raw(fb_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_framebuffer(
    device: vk::Device,
    framebuffer: vk::Framebuffer,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::Framebuffer,
            OP_VK_DESTROY_FRAMEBUFFER,
            framebuffer.as_raw(),
        );
    });
}

// ---------------------------------------------------------------------------
// Query Pools, Events, Timeline Semaphores & Buffer Device Address
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_query_pool(
    device: vk::Device,
    p_create_info: *const vk::QueryPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_query_pool: *mut vk::QueryPool,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_query_pool.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let qp_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::QueryPool, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let mut w = BinWriter::with_capacity(32);
        CreateQueryPoolReq {
            query_pool_handle: qp_h,
            flags: ci.flags.as_raw(),
            query_type: ci.query_type.as_raw(),
            query_count: ci.query_count,
            pipeline_statistics: ci.pipeline_statistics.as_raw(),
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_QUERY_POOL, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(qp_h, q, seq);
        // SAFETY: `p_query_pool` checked non-null above.
        unsafe {
            *p_query_pool = vk::QueryPool::from_raw(qp_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_query_pool(
    device: vk::Device,
    query_pool: vk::QueryPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::QueryPool,
            OP_VK_DESTROY_QUERY_POOL,
            query_pool.as_raw(),
        );
    });
}

unsafe extern "system" fn vk_reset_query_pool(
    device: vk::Device,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let qp_h = HeliosHandle(query_pool.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[qp_h]);
        let mut w = BinWriter::with_capacity(16);
        ResetQueryPoolReq {
            query_pool_handle: qp_h,
            first_query,
            query_count,
        }
        .encode(&mut w);
        if let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_RESET_QUERY_POOL,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            dev.handles.lock().stamp_origin(qp_h, q_used, seq);
        }
    });
}

unsafe extern "system" fn vk_get_query_pool_results(
    device: vk::Device,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
    data_size: usize,
    p_data: *mut c_void,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if data_size > 0 && p_data.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let qp_h = HeliosHandle(query_pool.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[qp_h]);
        let mut w = BinWriter::with_capacity(40);
        GetQueryPoolResultsReq {
            query_pool_handle: qp_h,
            first_query,
            query_count,
            data_size: data_size as u64,
            stride,
            flags: flags.as_raw(),
        }
        .encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_QUERY_POOL_RESULTS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = GetQueryPoolResultsResp::decode(&mut r) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let vr = vk::Result::from_raw(resp.vk_result);
        if (vr == vk::Result::SUCCESS || vr == vk::Result::NOT_READY) && !p_data.is_null() {
            let n = data_size.min(resp.data.len());
            // SAFETY: Caller supplies `data_size` writable bytes in `p_data`.
            unsafe {
                ptr::copy_nonoverlapping(resp.data.as_ptr(), p_data.cast::<u8>(), n);
            }
        }
        vr
    })
}

unsafe extern "system" fn vk_create_event(
    device: vk::Device,
    p_create_info: *const vk::EventCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_event: *mut vk::Event,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_event.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let ev_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::Event, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let mut w = BinWriter::with_capacity(16);
        CreateEventReq {
            event_handle: ev_h,
            flags: ci.flags.as_raw(),
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_EVENT, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(ev_h, q, seq);
        // SAFETY: `p_event` checked non-null above.
        unsafe {
            *p_event = vk::Event::from_raw(ev_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_event(
    device: vk::Device,
    event: vk::Event,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(device, HandleType::Event, OP_VK_DESTROY_EVENT, event.as_raw());
    });
}

unsafe extern "system" fn vk_set_event(device: vk::Device, event: vk::Event) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let ev_h = HeliosHandle(event.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[ev_h]);
        let mut w = BinWriter::with_capacity(16);
        SetEventReq { event_handle: ev_h }.encode(&mut w);
        match dev
            .transport
            .send_async_on_queue(q, OP_VK_SET_EVENT, 0, dev.context_id, w.as_slice())
        {
            Ok((q_used, seq)) => {
                dev.handles.lock().stamp_origin(ev_h, q_used, seq);
                vk::Result::SUCCESS
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

unsafe extern "system" fn vk_reset_event(device: vk::Device, event: vk::Event) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let ev_h = HeliosHandle(event.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[ev_h]);
        let mut w = BinWriter::with_capacity(16);
        ResetEventReq { event_handle: ev_h }.encode(&mut w);
        match dev
            .transport
            .send_async_on_queue(q, OP_VK_RESET_EVENT, 0, dev.context_id, w.as_slice())
        {
            Ok((q_used, seq)) => {
                dev.handles.lock().stamp_origin(ev_h, q_used, seq);
                vk::Result::SUCCESS
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

unsafe extern "system" fn vk_get_event_status(device: vk::Device, event: vk::Event) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let ev_h = HeliosHandle(event.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[ev_h]);
        let mut w = BinWriter::with_capacity(16);
        GetEventStatusReq { event_handle: ev_h }.encode(&mut w);
        match dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_EVENT_STATUS,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, bytes)) => {
                let mut r = BinReader::new(&bytes);
                let vr = VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::ERROR_DEVICE_LOST);
                if vr == vk::Result::EVENT_SET {
                    crate::sync_mapped_shadows_from_host(&dev, q);
                }
                vr
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

unsafe extern "system" fn vk_signal_semaphore(
    device: vk::Device,
    p_signal_info: *const vk::SemaphoreSignalInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_signal_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_signal_info` checked non-null above.
        let si = unsafe { &*p_signal_info };
        let sh = HeliosHandle(si.semaphore.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[sh]);
        let mut w = BinWriter::with_capacity(24);
        SignalSemaphoreReq {
            semaphore_handle: sh,
            value: si.value,
        }
        .encode(&mut w);
        match dev.transport.send_async_on_queue(
            q,
            OP_VK_SIGNAL_SEMAPHORE,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((q_used, seq)) => {
                dev.handles.lock().stamp_origin(sh, q_used, seq);
                vk::Result::SUCCESS
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

unsafe extern "system" fn vk_wait_semaphores(
    device: vk::Device,
    p_wait_info: *const vk::SemaphoreWaitInfo<'_>,
    timeout: u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if dev.transport.is_device_lost() {
            return vk::Result::ERROR_DEVICE_LOST;
        }
        if p_wait_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_wait_info` checked non-null above.
        let wi = unsafe { &*p_wait_info };
        let count = wi.semaphore_count as usize;
        if count == 0 {
            return vk::Result::SUCCESS;
        }
        if wi.p_semaphores.is_null() || wi.p_values.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `semaphore_count` semaphores and values.
        let semaphores: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(wi.p_semaphores, count) }
                .iter()
                .map(|s| HeliosHandle(s.as_raw()))
                .collect();
        let values: Vec<u64> = unsafe { slice::from_raw_parts(wi.p_values, count) }.to_vec();

        // ~15 ns SHM sync_slot local wait for timeline semaphores — NEVER blocks the host SHM
        // queue worker thread, eliminating Vulkan 1.2 wait-before-signal & multithreaded
        // submission deadlocks (e.g. Blender EEVEE background shader compilation).
        let wait_any = wi.flags.contains(vk::SemaphoreWaitFlags::ANY);
        if dev.transport.is_shm() {
            let slot_states: Vec<Option<(u16, crate::handles::OriginStamp)>> = {
                let h = dev.handles.lock();
                semaphores
                    .iter()
                    .map(|sh| {
                        h.semaphores
                            .get(&sh.raw())
                            .filter(|s| s.is_timeline && s.sync_slot != u16::MAX)
                            .map(|s| (s.sync_slot, s.origin))
                    })
                    .collect()
            };
            if slot_states.iter().all(|opt| opt.is_some()) {
                let slots: Vec<(u16, crate::handles::OriginStamp)> =
                    slot_states.into_iter().flatten().collect();
                let satisfied = || -> bool {
                    let mut any_ok = false;
                    let mut all_ok = true;
                    for (&(slot, origin), &target) in slots.iter().zip(values.iter()) {
                        let ready = dev.transport.consumed_cmd_seq(origin.origin_queue)
                            >= origin.origin_seq;
                        let ok = ready
                            && dev
                                .transport
                                .read_sync_slot(slot)
                                .is_some_and(|cur| cur >= target);
                        any_ok |= ok;
                        all_ok &= ok;
                    }
                    if wait_any { any_ok } else { all_ok }
                };
                if satisfied() {
                    let q = dev.transport.select_thread_queue();
                    crate::sync_mapped_shadows_from_host(&dev, q);
                    return vk::Result::SUCCESS;
                }
                if timeout == 0 {
                    return vk::Result::TIMEOUT;
                }
                let start = Instant::now();
                let spin_deadline = start.checked_add(Duration::from_micros(100));
                let total_deadline = if timeout == u64::MAX {
                    None
                } else {
                    start.checked_add(Duration::from_nanos(timeout))
                };
                let mut yields = 0u32;
                let mut sleep_us = 100u64;
                loop {
                    if dev.transport.is_device_lost() {
                        return vk::Result::ERROR_DEVICE_LOST;
                    }
                    if satisfied() {
                        let q = dev.transport.select_thread_queue();
                        crate::sync_mapped_shadows_from_host(&dev, q);
                        return vk::Result::SUCCESS;
                    }
                    let now = Instant::now();
                    if let Some(dl) = total_deadline {
                        if now >= dl {
                            return vk::Result::TIMEOUT;
                        }
                    }
                    if spin_deadline.is_some_and(|sd| now < sd) {
                        std::hint::spin_loop();
                    } else if yields < 16 {
                        yields += 1;
                        std::thread::yield_now();
                    } else {
                        let nap = Duration::from_micros(sleep_us);
                        let capped = total_deadline
                            .map_or(nap, |dl| nap.min(dl.saturating_duration_since(now)));
                        if !capped.is_zero() {
                            std::thread::sleep(capped);
                        }
                        sleep_us = (sleep_us * 2).min(500);
                    }
                }
            }
        }

        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &semaphores);
        let total_deadline = if timeout == u64::MAX {
            None
        } else {
            Instant::now().checked_add(Duration::from_nanos(timeout))
        };
        const MAX_SLICE_NS: u64 = 25_000_000;
        loop {
            if dev.transport.is_device_lost() {
                return vk::Result::ERROR_DEVICE_LOST;
            }
            let slice_ns = match total_deadline {
                None => MAX_SLICE_NS,
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() && timeout != 0 {
                        return vk::Result::TIMEOUT;
                    }
                    (rem.as_nanos().min(MAX_SLICE_NS as u128)) as u64
                }
            };
            let req = WaitSemaphoresReq {
                flags: wi.flags.as_raw(),
                semaphores: semaphores.clone(),
                values: values.clone(),
                timeout_ns: slice_ns,
            };
            let mut w = BinWriter::with_capacity(32 + count * 16);
            if req.encode(&mut w).is_err() {
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            match dev.transport.call_sync_on_queue_with_timeout(
                q,
                OP_VK_WAIT_SEMAPHORES,
                0,
                dev.context_id,
                w.as_slice(),
                Some(Duration::from_secs(5)),
            ) {
                Ok((_, bytes)) => {
                    let mut r = BinReader::new(&bytes);
                    let vr = VkResultResp::decode(&mut r)
                        .map(|vr| vk::Result::from_raw(vr.vk_result))
                        .unwrap_or(vk::Result::ERROR_DEVICE_LOST);
                    if vr == vk::Result::SUCCESS {
                        crate::sync_mapped_shadows_from_host(&dev, q);
                        return vk::Result::SUCCESS;
                    }
                    if vr != vk::Result::TIMEOUT || timeout == 0 {
                        return vr;
                    }
                }
                Err(_) => return vk::Result::ERROR_DEVICE_LOST,
            }
        }
    })
}

unsafe extern "system" fn vk_get_buffer_device_address(
    device: vk::Device,
    p_info: *const vk::BufferDeviceAddressInfo<'_>,
) -> vk::DeviceAddress {
    ffi_guard(0, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return 0;
        };
        if p_info.is_null() {
            return 0;
        }
        // SAFETY: `p_info` checked non-null above.
        let info = unsafe { &*p_info };
        let buf_h = HeliosHandle(info.buffer.as_raw());
        if let Some(addr) = dev
            .handles
            .lock()
            .buffers
            .get(&buf_h.raw())
            .and_then(|m| m.cached_device_address)
        {
            return addr;
        }
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[buf_h]);
        let mut w = BinWriter::with_capacity(16);
        GetBufferDeviceAddressReq {
            buffer_handle: buf_h,
        }
        .encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_BUFFER_DEVICE_ADDRESS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return 0;
        };
        let mut r = BinReader::new(&resp_bytes);
        if let Ok(resp) = GetBufferDeviceAddressResp::decode(&mut r) {
            if resp.vk_result == 0 && resp.device_address != 0 {
                if let Some(meta) = dev.handles.lock().buffers.get_mut(&buf_h.raw()) {
                    meta.cached_device_address = Some(resp.device_address);
                }
                return resp.device_address;
            }
        }
        0
    })
}

unsafe extern "system" fn vk_get_buffer_opaque_capture_address(
    device: vk::Device,
    p_info: *const vk::BufferDeviceAddressInfo<'_>,
) -> u64 {
    ffi_guard(0, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return 0;
        };
        if p_info.is_null() {
            return 0;
        }
        // SAFETY: `p_info` checked non-null above.
        let buf_h = HeliosHandle(unsafe { (*p_info).buffer.as_raw() });
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[buf_h]);
        let mut w = BinWriter::with_capacity(16);
        GetBufferDeviceAddressReq {
            buffer_handle: buf_h,
        }
        .encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_BUFFER_OPAQUE_CAPTURE_ADDRESS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return 0;
        };
        let mut r = BinReader::new(&resp_bytes);
        GetBufferDeviceAddressResp::decode(&mut r)
            .ok()
            .filter(|resp| resp.vk_result == 0)
            .map_or(0, |resp| resp.device_address)
    })
}

unsafe extern "system" fn vk_get_device_memory_opaque_capture_address(
    device: vk::Device,
    p_info: *const vk::DeviceMemoryOpaqueCaptureAddressInfo<'_>,
) -> u64 {
    ffi_guard(0, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return 0;
        };
        if p_info.is_null() {
            return 0;
        }
        // SAFETY: `p_info` checked non-null above.
        let mem_h = HeliosHandle(unsafe { (*p_info).memory.as_raw() });
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[mem_h]);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: mem_h }.encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return 0;
        };
        let mut r = BinReader::new(&resp_bytes);
        GetBufferDeviceAddressResp::decode(&mut r)
            .ok()
            .filter(|resp| resp.vk_result == 0)
            .map_or(0, |resp| resp.device_address)
    })
}

// ---------------------------------------------------------------------------
// Command Buffer Recording Entrypoints (Class A Pure Local HCMD)
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_cmd_begin_render_pass(
    cb: vk::CommandBuffer,
    p_begin: *const vk::RenderPassBeginInfo<'_>,
    contents: vk::SubpassContents,
) {
    ffi_guard((), || {
        if p_begin.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_begin` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let bi = unsafe { &*p_begin };
            let clears: Vec<CmdClearValuePod> =
                if bi.clear_value_count > 0 && !bi.p_clear_values.is_null() {
                    unsafe { slice::from_raw_parts(bi.p_clear_values, bi.clear_value_count as usize) }
                        .iter()
                        .map(clear_value_to_pod)
                        .collect()
                } else {
                    Vec::new()
                };
            cmd.recorder.lock().cmd_begin_render_pass2(
                bi.render_pass,
                bi.framebuffer,
                bi.render_area,
                contents,
                &clears,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_begin_render_pass2(
    cb: vk::CommandBuffer,
    p_begin: *const vk::RenderPassBeginInfo<'_>,
    p_subpass_begin: *const vk::SubpassBeginInfo<'_>,
) {
    ffi_guard((), || {
        if p_begin.is_null() {
            return;
        }
        let contents = if p_subpass_begin.is_null() {
            vk::SubpassContents::INLINE
        } else {
            // SAFETY: `p_subpass_begin` checked non-null above.
            unsafe { (*p_subpass_begin).contents }
        };
        // SAFETY: Validated non-null `p_begin`.
        unsafe { vk_cmd_begin_render_pass(cb, p_begin, contents) };
    });
}

unsafe extern "system" fn vk_cmd_next_subpass(
    cb: vk::CommandBuffer,
    contents: vk::SubpassContents,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_next_subpass2(contents);
        }
    });
}

unsafe extern "system" fn vk_cmd_next_subpass2(
    cb: vk::CommandBuffer,
    p_subpass_begin: *const vk::SubpassBeginInfo<'_>,
    _p_subpass_end: *const vk::SubpassEndInfo<'_>,
) {
    ffi_guard((), || {
        let contents = if p_subpass_begin.is_null() {
            vk::SubpassContents::INLINE
        } else {
            // SAFETY: `p_subpass_begin` checked non-null above.
            unsafe { (*p_subpass_begin).contents }
        };
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_next_subpass2(contents);
        }
    });
}

unsafe extern "system" fn vk_cmd_end_render_pass(cb: vk::CommandBuffer) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_end_render_pass2();
        }
    });
}

unsafe extern "system" fn vk_cmd_end_render_pass2(
    cb: vk::CommandBuffer,
    _p_subpass_end: *const vk::SubpassEndInfo<'_>,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_end_render_pass2();
        }
    });
}

unsafe extern "system" fn vk_cmd_copy_buffer2(
    cb: vk::CommandBuffer,
    p_info: *const vk::CopyBufferInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdBufferCopyRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdBufferCopyRegion {
                        src_offset: r.src_offset,
                        dst_offset: r.dst_offset,
                        size: r.size,
                    })
                    .collect();
            cmd.recorder
                .lock()
                .cmd_copy_buffer(info.src_buffer, info.dst_buffer, &regs);
        }
    });
}

unsafe extern "system" fn vk_cmd_copy_image(
    cb: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageCopy,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_regions` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<CmdImageCopyRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| CmdImageCopyRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offset: [r.src_offset.x, r.src_offset.y, r.src_offset.z],
                        _pad0: 0,
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offset: [r.dst_offset.x, r.dst_offset.y, r.dst_offset.z],
                        _pad1: 0,
                        extent: [r.extent.width, r.extent.height, r.extent.depth],
                        _pad2: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_copy_image2(
                src_image,
                src_image_layout,
                dst_image,
                dst_image_layout,
                &regs,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_copy_image2(
    cb: vk::CommandBuffer,
    p_info: *const vk::CopyImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdImageCopyRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdImageCopyRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offset: [r.src_offset.x, r.src_offset.y, r.src_offset.z],
                        _pad0: 0,
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offset: [r.dst_offset.x, r.dst_offset.y, r.dst_offset.z],
                        _pad1: 0,
                        extent: [r.extent.width, r.extent.height, r.extent.depth],
                        _pad2: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_copy_image2(
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                &regs,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_copy_buffer_to_image(
    cb: vk::CommandBuffer,
    src_buffer: vk::Buffer,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::BufferImageCopy,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_regions` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<CmdBufferImageCopyRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| CmdBufferImageCopyRegion {
                        buffer_offset: r.buffer_offset,
                        buffer_row_length: r.buffer_row_length,
                        buffer_image_height: r.buffer_image_height,
                        image_subresource: subresource_layers_to_pod(&r.image_subresource),
                        image_offset: [r.image_offset.x, r.image_offset.y, r.image_offset.z],
                        _pad0: 0,
                        image_extent: [
                            r.image_extent.width,
                            r.image_extent.height,
                            r.image_extent.depth,
                        ],
                        _pad1: 0,
                    })
                    .collect();
            cmd.recorder
                .lock()
                .cmd_copy_buffer_to_image2(src_buffer, dst_image, dst_image_layout, &regs);
        }
    });
}

unsafe extern "system" fn vk_cmd_copy_buffer_to_image2(
    cb: vk::CommandBuffer,
    p_info: *const vk::CopyBufferToImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdBufferImageCopyRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdBufferImageCopyRegion {
                        buffer_offset: r.buffer_offset,
                        buffer_row_length: r.buffer_row_length,
                        buffer_image_height: r.buffer_image_height,
                        image_subresource: subresource_layers_to_pod(&r.image_subresource),
                        image_offset: [r.image_offset.x, r.image_offset.y, r.image_offset.z],
                        _pad0: 0,
                        image_extent: [
                            r.image_extent.width,
                            r.image_extent.height,
                            r.image_extent.depth,
                        ],
                        _pad1: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_copy_buffer_to_image2(
                info.src_buffer,
                info.dst_image,
                info.dst_image_layout,
                &regs,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_copy_image_to_buffer(
    cb: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_buffer: vk::Buffer,
    region_count: u32,
    p_regions: *const vk::BufferImageCopy,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_regions` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<CmdBufferImageCopyRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| CmdBufferImageCopyRegion {
                        buffer_offset: r.buffer_offset,
                        buffer_row_length: r.buffer_row_length,
                        buffer_image_height: r.buffer_image_height,
                        image_subresource: subresource_layers_to_pod(&r.image_subresource),
                        image_offset: [r.image_offset.x, r.image_offset.y, r.image_offset.z],
                        _pad0: 0,
                        image_extent: [
                            r.image_extent.width,
                            r.image_extent.height,
                            r.image_extent.depth,
                        ],
                        _pad1: 0,
                    })
                    .collect();
            cmd.recorder
                .lock()
                .cmd_copy_image_to_buffer2(src_image, src_image_layout, dst_buffer, &regs);
        }
    });
}

unsafe extern "system" fn vk_cmd_copy_image_to_buffer2(
    cb: vk::CommandBuffer,
    p_info: *const vk::CopyImageToBufferInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdBufferImageCopyRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdBufferImageCopyRegion {
                        buffer_offset: r.buffer_offset,
                        buffer_row_length: r.buffer_row_length,
                        buffer_image_height: r.buffer_image_height,
                        image_subresource: subresource_layers_to_pod(&r.image_subresource),
                        image_offset: [r.image_offset.x, r.image_offset.y, r.image_offset.z],
                        _pad0: 0,
                        image_extent: [
                            r.image_extent.width,
                            r.image_extent.height,
                            r.image_extent.depth,
                        ],
                        _pad1: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_copy_image_to_buffer2(
                info.src_image,
                info.src_image_layout,
                info.dst_buffer,
                &regs,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_blit_image(
    cb: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageBlit,
    filter: vk::Filter,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_regions` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<CmdImageBlitRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| CmdImageBlitRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offsets: [
                            [r.src_offsets[0].x, r.src_offsets[0].y, r.src_offsets[0].z],
                            [r.src_offsets[1].x, r.src_offsets[1].y, r.src_offsets[1].z],
                        ],
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offsets: [
                            [r.dst_offsets[0].x, r.dst_offsets[0].y, r.dst_offsets[0].z],
                            [r.dst_offsets[1].x, r.dst_offsets[1].y, r.dst_offsets[1].z],
                        ],
                    })
                    .collect();
            cmd.recorder.lock().cmd_blit_image2(
                src_image,
                src_image_layout,
                dst_image,
                dst_image_layout,
                filter,
                &regs,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_blit_image2(
    cb: vk::CommandBuffer,
    p_info: *const vk::BlitImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdImageBlitRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdImageBlitRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offsets: [
                            [r.src_offsets[0].x, r.src_offsets[0].y, r.src_offsets[0].z],
                            [r.src_offsets[1].x, r.src_offsets[1].y, r.src_offsets[1].z],
                        ],
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offsets: [
                            [r.dst_offsets[0].x, r.dst_offsets[0].y, r.dst_offsets[0].z],
                            [r.dst_offsets[1].x, r.dst_offsets[1].y, r.dst_offsets[1].z],
                        ],
                    })
                    .collect();
            cmd.recorder.lock().cmd_blit_image2(
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                info.filter,
                &regs,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_resolve_image(
    cb: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageResolve,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_regions` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<CmdImageResolveRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| CmdImageResolveRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offset: [r.src_offset.x, r.src_offset.y, r.src_offset.z],
                        _pad0: 0,
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offset: [r.dst_offset.x, r.dst_offset.y, r.dst_offset.z],
                        _pad1: 0,
                        extent: [r.extent.width, r.extent.height, r.extent.depth],
                        _pad2: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_resolve_image2(
                src_image,
                src_image_layout,
                dst_image,
                dst_image_layout,
                &regs,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_resolve_image2(
    cb: vk::CommandBuffer,
    p_info: *const vk::ResolveImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_info` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let info = unsafe { &*p_info };
            if info.region_count == 0 || info.p_regions.is_null() {
                return;
            }
            let regs: Vec<CmdImageResolveRegion> =
                unsafe { slice::from_raw_parts(info.p_regions, info.region_count as usize) }
                    .iter()
                    .map(|r| CmdImageResolveRegion {
                        src_subresource: subresource_layers_to_pod(&r.src_subresource),
                        src_offset: [r.src_offset.x, r.src_offset.y, r.src_offset.z],
                        _pad0: 0,
                        dst_subresource: subresource_layers_to_pod(&r.dst_subresource),
                        dst_offset: [r.dst_offset.x, r.dst_offset.y, r.dst_offset.z],
                        _pad1: 0,
                        extent: [r.extent.width, r.extent.height, r.extent.depth],
                        _pad2: 0,
                    })
                    .collect();
            cmd.recorder.lock().cmd_resolve_image2(
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                &regs,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_clear_color_image(
    cb: vk::CommandBuffer,
    image: vk::Image,
    image_layout: vk::ImageLayout,
    p_color: *const vk::ClearColorValue,
    range_count: u32,
    p_ranges: *const vk::ImageSubresourceRange,
) {
    ffi_guard((), || {
        if p_color.is_null() || range_count == 0 || p_ranges.is_null() {
            return;
        }
        // SAFETY: `cb`, `p_color`, and `p_ranges` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let color = clear_color_to_pod(unsafe { &*p_color });
            let ranges: Vec<CmdImageSubresourceRangePod> =
                unsafe { slice::from_raw_parts(p_ranges, range_count as usize) }
                    .iter()
                    .map(subresource_range_to_pod)
                    .collect();
            cmd.recorder
                .lock()
                .cmd_clear_color_image(image, image_layout, color, &ranges);
        }
    });
}

unsafe extern "system" fn vk_cmd_clear_depth_stencil_image(
    cb: vk::CommandBuffer,
    image: vk::Image,
    image_layout: vk::ImageLayout,
    p_ds: *const vk::ClearDepthStencilValue,
    range_count: u32,
    p_ranges: *const vk::ImageSubresourceRange,
) {
    ffi_guard((), || {
        if p_ds.is_null() || range_count == 0 || p_ranges.is_null() {
            return;
        }
        // SAFETY: `cb`, `p_ds`, and `p_ranges` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let ds = unsafe { &*p_ds };
            let ranges: Vec<CmdImageSubresourceRangePod> =
                unsafe { slice::from_raw_parts(p_ranges, range_count as usize) }
                    .iter()
                    .map(subresource_range_to_pod)
                    .collect();
            cmd.recorder.lock().cmd_clear_depth_stencil_image(
                image,
                image_layout,
                ds.depth,
                ds.stencil,
                &ranges,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_clear_attachments(
    cb: vk::CommandBuffer,
    attachment_count: u32,
    p_attachments: *const vk::ClearAttachment,
    rect_count: u32,
    p_rects: *const vk::ClearRect,
) {
    ffi_guard((), || {
        if attachment_count == 0
            || p_attachments.is_null()
            || rect_count == 0
            || p_rects.is_null()
        {
            return;
        }
        // SAFETY: `cb` and slices validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let atts: Vec<CmdClearAttachmentPod> =
                unsafe { slice::from_raw_parts(p_attachments, attachment_count as usize) }
                    .iter()
                    .map(|a| CmdClearAttachmentPod {
                        aspect_mask: a.aspect_mask.as_raw(),
                        color_attachment: a.color_attachment,
                        clear_value: clear_value_to_pod(&a.clear_value),
                    })
                    .collect();
            let rects: Vec<CmdClearRectPod> =
                unsafe { slice::from_raw_parts(p_rects, rect_count as usize) }
                    .iter()
                    .map(|r| CmdClearRectPod {
                        rect: CmdRect2DPod {
                            x: r.rect.offset.x,
                            y: r.rect.offset.y,
                            width: r.rect.extent.width,
                            height: r.rect.extent.height,
                        },
                        base_array_layer: r.base_array_layer,
                        layer_count: r.layer_count,
                    })
                    .collect();
            cmd.recorder.lock().cmd_clear_attachments(&atts, &rects);
        }
    });
}

unsafe extern "system" fn vk_cmd_update_buffer(
    cb: vk::CommandBuffer,
    dst_buffer: vk::Buffer,
    dst_offset: vk::DeviceSize,
    data_size: vk::DeviceSize,
    p_data: *const c_void,
) {
    ffi_guard((), || {
        if data_size == 0 || p_data.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_data` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let bytes = unsafe { slice::from_raw_parts(p_data.cast::<u8>(), data_size as usize) };
            cmd.recorder
                .lock()
                .cmd_update_buffer(dst_buffer, dst_offset, bytes);
        }
    });
}

unsafe extern "system" fn vk_cmd_draw_indirect(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_draw_indirect(buffer, offset, draw_count, stride);
        }
    });
}

unsafe extern "system" fn vk_cmd_draw_indexed_indirect(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_draw_indexed_indirect(buffer, offset, draw_count, stride);
        }
    });
}

unsafe extern "system" fn vk_cmd_draw_indirect_count(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_buffer_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_draw_indirect_count(
                false,
                buffer,
                offset,
                count_buffer,
                count_buffer_offset,
                max_draw_count,
                stride,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_draw_indexed_indirect_count(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_buffer_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_draw_indirect_count(
                true,
                buffer,
                offset,
                count_buffer,
                count_buffer_offset,
                max_draw_count,
                stride,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_dispatch_indirect(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_dispatch_indirect(buffer, offset);
        }
    });
}

unsafe extern "system" fn vk_cmd_push_descriptor_set_khr(
    cb: vk::CommandBuffer,
    pipeline_bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    set: u32,
    descriptor_write_count: u32,
    p_descriptor_writes: *const vk::WriteDescriptorSet<'_>,
) {
    ffi_guard((), || {
        if descriptor_write_count == 0 || p_descriptor_writes.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_descriptor_writes` validated non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let raw_w = unsafe {
                slice::from_raw_parts(p_descriptor_writes, descriptor_write_count as usize)
            };
            let writes = unsafe { encode_write_descriptor_sets(raw_w) };
            let mut push_storage_ranges: Vec<(HeliosHandle, u64, u64)> = Vec::new();
            for wr in &writes {
                let is_sb = wr.descriptor_type == vk::DescriptorType::STORAGE_BUFFER.as_raw();
                let is_sbd =
                    wr.descriptor_type == vk::DescriptorType::STORAGE_BUFFER_DYNAMIC.as_raw();
                if is_sb || is_sbd {
                    for b in &wr.buffer_infos {
                        if !b.buffer.is_null() {
                            if is_sbd {
                                push_storage_ranges.push((b.buffer, 0, u64::MAX));
                            } else {
                                push_storage_ranges.push((b.buffer, b.offset, b.range));
                            }
                        }
                    }
                }
            }
            let req = UpdateDescriptorSetsReq {
                writes,
                copies: Vec::new(),
            };
            let mut w = BinWriter::with_capacity(128);
            if req.encode(&mut w).is_ok() {
                let mut rec = cmd.recorder.lock();
                rec.gpu_write_ranges.extend_from_slice(&push_storage_ranges);
                rec.cmd_push_descriptor_set(
                    pipeline_bind_point,
                    layout,
                    set,
                    w.as_slice(),
                );
            }
        }
    });
}

unsafe extern "system" fn vk_cmd_begin_query(
    cb: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
    flags: vk::QueryControlFlags,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_begin_query(query_pool, query, flags.as_raw());
        }
    });
}

unsafe extern "system" fn vk_cmd_end_query(
    cb: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_end_query(query_pool, query);
        }
    });
}

unsafe extern "system" fn vk_cmd_reset_query_pool(
    cb: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_reset_query_pool(query_pool, first_query, query_count);
        }
    });
}

unsafe extern "system" fn vk_cmd_copy_query_pool_results(
    cb: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
    dst_buffer: vk::Buffer,
    dst_offset: vk::DeviceSize,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_copy_query_pool_results(
                query_pool,
                first_query,
                query_count,
                dst_buffer,
                dst_offset,
                stride,
                flags.as_raw(),
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_write_timestamp(
    cb: vk::CommandBuffer,
    pipeline_stage: vk::PipelineStageFlags,
    query_pool: vk::QueryPool,
    query: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_write_timestamp2(
                vk::PipelineStageFlags2::from_raw(pipeline_stage.as_raw() as u64),
                query_pool,
                query,
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Dynamic State Entrypoints (Core + EDS1 / EDS2 / EDS3)
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_cmd_set_blend_constants(
    cb: vk::CommandBuffer,
    blend_constants: *const [f32; 4],
) {
    ffi_guard((), || {
        if blend_constants.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_blend_constants(unsafe { *blend_constants });
        }
    });
}

unsafe extern "system" fn vk_cmd_set_line_width(cb: vk::CommandBuffer, line_width: f32) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_line_width(line_width);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_depth_bias(
    cb: vk::CommandBuffer,
    constant_factor: f32,
    clamp: f32,
    slope_factor: f32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_bias(constant_factor, clamp, slope_factor);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_depth_bounds(
    cb: vk::CommandBuffer,
    min_depth_bounds: f32,
    max_depth_bounds: f32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_bounds(min_depth_bounds, max_depth_bounds);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_stencil_compare_mask(
    cb: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    compare_mask: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_stencil_mask_ref(face_mask.as_raw(), compare_mask, 0);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_stencil_write_mask(
    cb: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    write_mask: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_stencil_mask_ref(face_mask.as_raw(), write_mask, 1);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_stencil_reference(
    cb: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    reference: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_stencil_mask_ref(face_mask.as_raw(), reference, 2);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_viewport_with_count(
    cb: vk::CommandBuffer,
    viewport_count: u32,
    p_viewports: *const vk::Viewport,
) {
    ffi_guard((), || {
        if viewport_count == 0 || p_viewports.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let vps = unsafe { slice::from_raw_parts(p_viewports, viewport_count as usize) };
            cmd.recorder.lock().cmd_set_viewports_raw(0xFFFF, vps);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_scissor_with_count(
    cb: vk::CommandBuffer,
    scissor_count: u32,
    p_scissors: *const vk::Rect2D,
) {
    ffi_guard((), || {
        if scissor_count == 0 || p_scissors.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let scs = unsafe { slice::from_raw_parts(p_scissors, scissor_count as usize) };
            cmd.recorder.lock().cmd_set_scissors_raw(0xFFFF, scs);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_cull_mode(
    cb: vk::CommandBuffer,
    cull_mode: vk::CullModeFlags,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_cull_front_topology(0, cull_mode.as_raw());
        }
    });
}

unsafe extern "system" fn vk_cmd_set_front_face(cb: vk::CommandBuffer, front_face: vk::FrontFace) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_cull_front_topology(1, front_face.as_raw() as u32);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_primitive_topology(
    cb: vk::CommandBuffer,
    topology: vk::PrimitiveTopology,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_cull_front_topology(2, topology.as_raw() as u32);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_depth_test_enable(cb: vk::CommandBuffer, enable: vk::Bool32) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_stencil_enable_ops(0, enable, 0, 0, 0, 0);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_depth_write_enable(cb: vk::CommandBuffer, enable: vk::Bool32) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_stencil_enable_ops(1, enable, 0, 0, 0, 0);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_depth_compare_op(
    cb: vk::CommandBuffer,
    compare_op: vk::CompareOp,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_depth_stencil_enable_ops(
                2,
                compare_op.as_raw() as u32,
                0,
                0,
                0,
                0,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_set_depth_bounds_test_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_stencil_enable_ops(3, enable, 0, 0, 0, 0);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_stencil_test_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_stencil_enable_ops(4, enable, 0, 0, 0, 0);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_stencil_op(
    cb: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    fail_op: vk::StencilOp,
    pass_op: vk::StencilOp,
    depth_fail_op: vk::StencilOp,
    compare_op: vk::CompareOp,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_depth_stencil_enable_ops(
                5,
                face_mask.as_raw(),
                fail_op.as_raw(),
                pass_op.as_raw(),
                depth_fail_op.as_raw(),
                compare_op.as_raw(),
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_set_rasterizer_discard_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_eds2_state(0, enable);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_depth_bias_enable(cb: vk::CommandBuffer, enable: vk::Bool32) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_eds2_state(1, enable);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_primitive_restart_enable(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_set_eds2_state(2, enable);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_polygon_mode_ext(
    cb: vk::CommandBuffer,
    mode: vk::PolygonMode,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_POLYGON_MODE, mode.as_raw() as u32);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_rasterization_samples_ext(
    cb: vk::CommandBuffer,
    samples: vk::SampleCountFlags,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_RASTERIZATION_SAMPLES, samples.as_raw());
        }
    });
}

unsafe extern "system" fn vk_cmd_set_alpha_to_coverage_enable_ext(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_ALPHA_TO_COVERAGE_ENABLE, enable);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_alpha_to_one_enable_ext(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_ALPHA_TO_ONE_ENABLE, enable);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_logic_op_enable_ext(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_LOGIC_OP_ENABLE, enable);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_depth_clamp_enable_ext(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_DEPTH_CLAMP_ENABLE, enable);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_depth_clip_enable_ext(
    cb: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_DEPTH_CLIP_ENABLE, enable);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_provoking_vertex_mode_ext(
    cb: vk::CommandBuffer,
    mode: vk::ProvokingVertexModeEXT,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_PROVOKING_VERTEX_MODE, mode.as_raw() as u32);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_line_rasterization_mode_ext(
    cb: vk::CommandBuffer,
    mode: vk::LineRasterizationModeEXT,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_u32_state(cmd_op::SET_LINE_RASTERIZATION_MODE, mode.as_raw() as u32);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_color_blend_enable_ext(
    cb: vk::CommandBuffer,
    first_attachment: u32,
    attachment_count: u32,
    p_enables: *const vk::Bool32,
) {
    ffi_guard((), || {
        if attachment_count == 0 || p_enables.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let enables = unsafe { slice::from_raw_parts(p_enables, attachment_count as usize) };
            cmd.recorder
                .lock()
                .cmd_set_color_blend_enable(first_attachment, enables);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_color_blend_equation_ext(
    cb: vk::CommandBuffer,
    first_attachment: u32,
    attachment_count: u32,
    p_equations: *const vk::ColorBlendEquationEXT,
) {
    ffi_guard((), || {
        if attachment_count == 0 || p_equations.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let eqs: Vec<CmdSetColorBlendEquationPod> =
                unsafe { slice::from_raw_parts(p_equations, attachment_count as usize) }
                    .iter()
                    .map(|e| CmdSetColorBlendEquationPod {
                        src_color_blend_factor: e.src_color_blend_factor.as_raw(),
                        dst_color_blend_factor: e.dst_color_blend_factor.as_raw(),
                        color_blend_op: e.color_blend_op.as_raw(),
                        src_alpha_blend_factor: e.src_alpha_blend_factor.as_raw(),
                        dst_alpha_blend_factor: e.dst_alpha_blend_factor.as_raw(),
                        alpha_blend_op: e.alpha_blend_op.as_raw(),
                    })
                    .collect();
            cmd.recorder
                .lock()
                .cmd_set_color_blend_equation(first_attachment, &eqs);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_color_write_mask_ext(
    cb: vk::CommandBuffer,
    first_attachment: u32,
    attachment_count: u32,
    p_masks: *const vk::ColorComponentFlags,
) {
    ffi_guard((), || {
        if attachment_count == 0 || p_masks.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let masks: Vec<u32> =
                unsafe { slice::from_raw_parts(p_masks, attachment_count as usize) }
                    .iter()
                    .map(|m| m.as_raw())
                    .collect();
            cmd.recorder
                .lock()
                .cmd_set_color_write_mask(first_attachment, &masks);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_color_write_enable_ext(
    cb: vk::CommandBuffer,
    attachment_count: u32,
    p_enables: *const vk::Bool32,
) {
    ffi_guard((), || {
        if attachment_count == 0 || p_enables.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let enables = unsafe { slice::from_raw_parts(p_enables, attachment_count as usize) };
            cmd.recorder.lock().cmd_set_color_write_enable(enables);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_patch_control_points_ext(
    cb: vk::CommandBuffer,
    patch_control_points: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_eds2_state(3, patch_control_points);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_logic_op_ext(cb: vk::CommandBuffer, logic_op: vk::LogicOp) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_set_eds2_state(4, logic_op.as_raw() as u32);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_sample_mask_ext(
    cb: vk::CommandBuffer,
    samples: vk::SampleCountFlags,
    p_sample_mask: *const vk::SampleMask,
) {
    ffi_guard((), || {
        if p_sample_mask.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let words = (samples.as_raw().max(1) as usize).div_ceil(32).max(1);
            let masks = unsafe { slice::from_raw_parts(p_sample_mask, words) };
            cmd.recorder
                .lock()
                .cmd_set_sample_mask(samples.as_raw(), masks);
        }
    });
}

unsafe extern "system" fn vk_cmd_bind_vertex_buffers2(
    cb: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const vk::Buffer,
    p_offsets: *const vk::DeviceSize,
    p_sizes: *const vk::DeviceSize,
    p_strides: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        if binding_count == 0 || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let n = binding_count as usize;
            let bufs = unsafe { slice::from_raw_parts(p_buffers, n) };
            let offs = unsafe { slice::from_raw_parts(p_offsets, n) };
            let sizes = if p_sizes.is_null() {
                &[]
            } else {
                unsafe { slice::from_raw_parts(p_sizes, n) }
            };
            let strides = if p_strides.is_null() {
                &[]
            } else {
                unsafe { slice::from_raw_parts(p_strides, n) }
            };
            cmd.recorder
                .lock()
                .cmd_bind_vertex_buffers2(first_binding, bufs, offs, sizes, strides);
        }
    });
}

unsafe extern "system" fn vk_cmd_bind_index_buffer2_khr(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_bind_index_buffer2(buffer, offset, size, index_type);
        }
    });
}

unsafe extern "system" fn vk_trim_command_pool(
    _device: vk::Device,
    _command_pool: vk::CommandPool,
    _flags: vk::CommandPoolTrimFlags,
) {
    ffi_guard((), || {});
}

unsafe extern "system" fn vk_get_descriptor_set_layout_support(
    _device: vk::Device,
    _p_create_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    p_support: *mut vk::DescriptorSetLayoutSupport<'_>,
) {
    ffi_guard((), || {
        if !p_support.is_null() {
            // SAFETY: `p_support` checked non-null above.
            unsafe {
                (*p_support).supported = vk::TRUE;
            }
        }
    });
}

unsafe extern "system" fn vk_get_device_buffer_memory_requirements(
    device: vk::Device,
    p_info: *const vk::DeviceBufferMemoryRequirements<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        if info.p_create_info.is_null() {
            return;
        }
        let bci = unsafe { &*info.p_create_info };
        let reqs = if let Some((size, alignment, memory_type_bits)) = dev
            .buffer_req_table
            .lookup_local(bci.usage.as_raw(), bci.size)
        {
            vk::MemoryRequirements {
                size,
                alignment,
                memory_type_bits,
            }
        } else {
            let align = dev
                .buffer_req_table
                .max_coherent_buffer_alignment
                .max(256);
            vk::MemoryRequirements {
                size: bci.size.max(align).div_ceil(align) * align,
                alignment: align,
                memory_type_bits: (1u32 << dev.snapshot.memory_types.len().min(31))
                    .saturating_sub(1)
                    .max(1),
            }
        };
        unsafe {
            (*p_memory_requirements).memory_requirements = reqs;
            if let Some(ded) = find_pnext_mut::<vk::MemoryDedicatedRequirements<'_>>(
                (*p_memory_requirements).p_next,
                vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS,
            ) {
                ded.prefers_dedicated_allocation = vk::FALSE;
                ded.requires_dedicated_allocation = vk::FALSE;
            }
        }
    });
}

unsafe extern "system" fn vk_get_device_image_memory_requirements(
    device: vk::Device,
    p_info: *const vk::DeviceImageMemoryRequirements<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        if info.p_create_info.is_null() {
            return;
        }
        let ici = unsafe { &*info.p_create_info };
        let q = dev.transport.select_thread_queue();
        let req = unsafe { crate::build_create_image_req(HeliosHandle::NULL, ici, true) };
        let mut w = BinWriter::with_capacity(64);
        req.encode(&mut w);
        let (reqs, prefers_ded, requires_ded) = if let Ok((_, resp_bytes)) = dev
            .transport
            .call_sync_on_queue(
                q,
                OP_VK_GET_DEVICE_IMAGE_MEM_REQS,
                0,
                dev.context_id,
                w.as_slice(),
            )
        {
            let mut r = BinReader::new(&resp_bytes);
            if let Ok(resp) = MemoryRequirementsResp::decode(&mut r) {
                (
                    vk::MemoryRequirements {
                        size: resp.size,
                        alignment: resp.alignment,
                        memory_type_bits: resp.memory_type_bits,
                    },
                    vk::FALSE,
                    vk::FALSE,
                )
            } else {
                let pixels = (ici.extent.width.max(1) as u64)
                    .saturating_mul(ici.extent.height.max(1) as u64)
                    .saturating_mul(ici.extent.depth.max(1) as u64)
                    .saturating_mul(ici.array_layers.max(1) as u64);
                let est = pixels.saturating_mul(16).div_ceil(4096) * 4096;
                let mem_bits = (1u32 << dev.snapshot.memory_types.len().min(31))
                    .saturating_sub(1)
                    .max(1);
                (
                    vk::MemoryRequirements {
                        size: est.max(4096),
                        alignment: 4096,
                        memory_type_bits: mem_bits,
                    },
                    vk::FALSE,
                    vk::FALSE,
                )
            }
        } else {
            let pixels = (ici.extent.width.max(1) as u64)
                .saturating_mul(ici.extent.height.max(1) as u64)
                .saturating_mul(ici.extent.depth.max(1) as u64)
                .saturating_mul(ici.array_layers.max(1) as u64);
            let est = pixels.saturating_mul(16).div_ceil(4096) * 4096;
            let mem_bits = (1u32 << dev.snapshot.memory_types.len().min(31))
                .saturating_sub(1)
                .max(1);
            (
                vk::MemoryRequirements {
                    size: est.max(4096),
                    alignment: 4096,
                    memory_type_bits: mem_bits,
                },
                vk::FALSE,
                vk::FALSE,
            )
        };
        unsafe {
            (*p_memory_requirements).memory_requirements = reqs;
            if let Some(ded) = find_pnext_mut::<vk::MemoryDedicatedRequirements<'_>>(
                (*p_memory_requirements).p_next,
                vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS,
            ) {
                ded.prefers_dedicated_allocation = prefers_ded;
                ded.requires_dedicated_allocation = requires_ded;
            }
        }
    });
}

unsafe extern "system" fn vk_get_image_sparse_memory_requirements(
    _device: vk::Device,
    _image: vk::Image,
    p_sparse_memory_requirement_count: *mut u32,
    _p_sparse_memory_requirements: *mut vk::SparseImageMemoryRequirements,
) {
    ffi_guard((), || {
        if !p_sparse_memory_requirement_count.is_null() {
            // SAFETY: Non-null output count; sparseBinding is disabled on Helios.
            unsafe {
                *p_sparse_memory_requirement_count = 0;
            }
        }
    });
}

unsafe extern "system" fn vk_get_image_sparse_memory_requirements2(
    _device: vk::Device,
    _p_info: *const vk::ImageSparseMemoryRequirementsInfo2<'_>,
    p_sparse_memory_requirement_count: *mut u32,
    _p_sparse_memory_requirements: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        if !p_sparse_memory_requirement_count.is_null() {
            // SAFETY: Non-null output count; sparseBinding is disabled on Helios.
            unsafe {
                *p_sparse_memory_requirement_count = 0;
            }
        }
    });
}

unsafe extern "system" fn vk_get_device_image_sparse_memory_requirements(
    _device: vk::Device,
    _p_info: *const vk::DeviceImageMemoryRequirements<'_>,
    p_sparse_memory_requirement_count: *mut u32,
    _p_sparse_memory_requirements: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        if !p_sparse_memory_requirement_count.is_null() {
            // SAFETY: Non-null output count; sparseBinding is disabled on Helios.
            unsafe {
                *p_sparse_memory_requirement_count = 0;
            }
        }
    });
}

unsafe extern "system" fn vk_queue_bind_sparse(
    _queue: vk::Queue,
    bind_info_count: u32,
    _p_bind_info: *const vk::BindSparseInfo<'_>,
    _fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_FEATURE_NOT_PRESENT, || {
        if bind_info_count == 0 {
            vk::Result::SUCCESS
        } else {
            vk::Result::ERROR_FEATURE_NOT_PRESENT
        }
    })
}

unsafe extern "system" fn vk_create_private_data_slot(
    device: vk::Device,
    _p_create_info: *const vk::PrivateDataSlotCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_slot: *mut vk::PrivateDataSlot,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_slot.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let slot_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::PrivateDataSlot, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        // SAFETY: `p_slot` checked non-null above.
        unsafe {
            *p_slot = vk::PrivateDataSlot::from_raw(slot_h.raw());
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_private_data_slot(
    device: vk::Device,
    slot: vk::PrivateDataSlot,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if slot == vk::PrivateDataSlot::null() {
            return;
        }
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let slot_raw = slot.as_raw();
        dev.private_data.lock().retain(|&(s, _, _), _| s != slot_raw);
        dev.handles.lock().free_quarantined(
            HandleType::PrivateDataSlot,
            HeliosHandle(slot_raw),
            0,
            0,
        );
    });
}

unsafe extern "system" fn vk_set_private_data(
    device: vk::Device,
    object_type: vk::ObjectType,
    object_handle: u64,
    slot: vk::PrivateDataSlot,
    data: u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.private_data
            .lock()
            .insert((slot.as_raw(), object_type.as_raw(), object_handle), data);
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_get_private_data(
    device: vk::Device,
    object_type: vk::ObjectType,
    object_handle: u64,
    slot: vk::PrivateDataSlot,
    p_data: *mut u64,
) {
    ffi_guard((), || {
        if p_data.is_null() {
            return;
        }
        let val = unsafe { device_inner_from_vk(device) }
            .and_then(|dev| {
                dev.private_data
                    .lock()
                    .get(&(slot.as_raw(), object_type.as_raw(), object_handle))
                    .copied()
            })
            .unwrap_or(0);
        // SAFETY: `p_data` checked non-null above.
        unsafe {
            *p_data = val;
        }
    });
}

// ---------------------------------------------------------------------------
// Descriptor Update Templates (Vulkan 1.1 core + VK_KHR_push_descriptor)
// ---------------------------------------------------------------------------

struct IcdDescriptorUpdateTemplate {
    entries: Vec<vk::DescriptorUpdateTemplateEntry>,
    pipeline_bind_point: vk::PipelineBindPoint,
    pipeline_layout: vk::PipelineLayout,
    set: u32,
}

unsafe fn expand_descriptor_template(
    tmpl: &IcdDescriptorUpdateTemplate,
    dst_set: vk::DescriptorSet,
    p_data: *const c_void,
    image_infos_storage: &mut Vec<Vec<vk::DescriptorImageInfo>>,
    buffer_infos_storage: &mut Vec<Vec<vk::DescriptorBufferInfo>>,
    texel_views_storage: &mut Vec<Vec<vk::BufferView>>,
    inline_blocks_storage: &mut Vec<vk::WriteDescriptorSetInlineUniformBlock<'static>>,
) -> Vec<vk::WriteDescriptorSet<'static>> {
    let mut writes = Vec::with_capacity(tmpl.entries.len());
    let mut inline_fixups: Vec<(usize, usize)> = Vec::new();
    if p_data.is_null() {
        return writes;
    }
    let base = p_data.cast::<u8>();
    for e in &tmpl.entries {
        let count = e.descriptor_count as usize;
        if count == 0 {
            continue;
        }
        let mut w = vk::WriteDescriptorSet::default()
            .dst_set(dst_set)
            .dst_binding(e.dst_binding)
            .dst_array_element(e.dst_array_element)
            .descriptor_type(e.descriptor_type);
        w.descriptor_count = e.descriptor_count;

        match e.descriptor_type {
            vk::DescriptorType::SAMPLER
            | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            | vk::DescriptorType::SAMPLED_IMAGE
            | vk::DescriptorType::STORAGE_IMAGE
            | vk::DescriptorType::INPUT_ATTACHMENT => {
                let mut vec = Vec::with_capacity(count);
                for i in 0..count {
                    let off = e.offset + i * e.stride;
                    // SAFETY: Vulkan spec guarantees `p_data + offset + i * stride` holds a `VkDescriptorImageInfo`.
                    let item = unsafe { ptr::read_unaligned(base.add(off).cast::<vk::DescriptorImageInfo>()) };
                    vec.push(item);
                }
                w.p_image_info = vec.as_ptr();
                image_infos_storage.push(vec);
                writes.push(w);
            }
            vk::DescriptorType::UNIFORM_BUFFER
            | vk::DescriptorType::STORAGE_BUFFER
            | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => {
                let mut vec = Vec::with_capacity(count);
                for i in 0..count {
                    let off = e.offset + i * e.stride;
                    // SAFETY: Vulkan spec guarantees `p_data + offset + i * stride` holds a `VkDescriptorBufferInfo`.
                    let item = unsafe { ptr::read_unaligned(base.add(off).cast::<vk::DescriptorBufferInfo>()) };
                    vec.push(item);
                }
                w.p_buffer_info = vec.as_ptr();
                buffer_infos_storage.push(vec);
                writes.push(w);
            }
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                let mut vec = Vec::with_capacity(count);
                for i in 0..count {
                    let off = e.offset + i * e.stride;
                    // SAFETY: Vulkan spec guarantees `p_data + offset + i * stride` holds a `VkBufferView`.
                    let item = unsafe { ptr::read_unaligned(base.add(off).cast::<vk::BufferView>()) };
                    vec.push(item);
                }
                w.p_texel_buffer_view = vec.as_ptr();
                texel_views_storage.push(vec);
                writes.push(w);
            }
            vk::DescriptorType::INLINE_UNIFORM_BLOCK => {
                let iub = vk::WriteDescriptorSetInlineUniformBlock {
                    data_size: e.descriptor_count,
                    // SAFETY: Vulkan spec guarantees `p_data + offset` holds `descriptor_count` bytes.
                    p_data: unsafe { base.add(e.offset).cast::<c_void>() },
                    ..Default::default()
                };
                let iub_idx = inline_blocks_storage.len();
                inline_blocks_storage.push(iub);
                inline_fixups.push((writes.len(), iub_idx));
                writes.push(w);
            }
            _ => {}
        }
    }
    // Bind `p_next` pointers only after `inline_blocks_storage` has finished growing so reallocation
    // can never invalidate earlier `WriteDescriptorSetInlineUniformBlock` pointers.
    for (w_idx, iub_idx) in inline_fixups {
        writes[w_idx].p_next = (&inline_blocks_storage[iub_idx]
            as *const vk::WriteDescriptorSetInlineUniformBlock<'static>)
            .cast::<c_void>();
    }
    writes
}

unsafe extern "system" fn vk_create_descriptor_update_template(
    _device: vk::Device,
    p_create_info: *const vk::DescriptorUpdateTemplateCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_template: *mut vk::DescriptorUpdateTemplate,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        if p_create_info.is_null() || p_template.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let entries = if ci.descriptor_update_entry_count > 0
            && !ci.p_descriptor_update_entries.is_null()
        {
            // SAFETY: Caller supplies `descriptor_update_entry_count` valid entries.
            unsafe {
                slice::from_raw_parts(
                    ci.p_descriptor_update_entries,
                    ci.descriptor_update_entry_count as usize,
                )
            }
            .to_vec()
        } else {
            Vec::new()
        };
        let boxed = Box::new(IcdDescriptorUpdateTemplate {
            entries,
            pipeline_bind_point: ci.pipeline_bind_point,
            pipeline_layout: ci.pipeline_layout,
            set: ci.set,
        });
        let raw = Box::into_raw(boxed) as usize as u64;
        // SAFETY: `p_template` checked non-null above.
        unsafe {
            *p_template = vk::DescriptorUpdateTemplate::from_raw(raw);
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_descriptor_update_template(
    _device: vk::Device,
    template: vk::DescriptorUpdateTemplate,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if template == vk::DescriptorUpdateTemplate::null() {
            return;
        }
        let raw = template.as_raw() as usize as *mut IcdDescriptorUpdateTemplate;
        if !raw.is_null() {
            // SAFETY: `raw` was allocated by `Box::into_raw` in `vk_create_descriptor_update_template`.
            unsafe {
                drop(Box::from_raw(raw));
            }
        }
    });
}

unsafe extern "system" fn vk_update_descriptor_set_with_template(
    device: vk::Device,
    descriptor_set: vk::DescriptorSet,
    template: vk::DescriptorUpdateTemplate,
    p_data: *const c_void,
) {
    ffi_guard((), || {
        if template == vk::DescriptorUpdateTemplate::null() || p_data.is_null() {
            return;
        }
        let raw = template.as_raw() as usize as *const IcdDescriptorUpdateTemplate;
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` is a live `IcdDescriptorUpdateTemplate`.
        let tmpl = unsafe { &*raw };
        let mut img_storage = Vec::new();
        let mut buf_storage = Vec::new();
        let mut view_storage = Vec::new();
        let mut inline_storage = Vec::new();
        // SAFETY: `p_data` conforms to `tmpl.entries` per Vulkan spec.
        let writes = unsafe {
            expand_descriptor_template(
                tmpl,
                descriptor_set,
                p_data,
                &mut img_storage,
                &mut buf_storage,
                &mut view_storage,
                &mut inline_storage,
            )
        };
        if !writes.is_empty() {
            // SAFETY: `writes` slices borrow from `*_storage` which live for the duration of this call.
            unsafe {
                vk_update_descriptor_sets(
                    device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    ptr::null(),
                );
            }
        }
    });
}

unsafe extern "system" fn vk_cmd_push_descriptor_set_with_template(
    command_buffer: vk::CommandBuffer,
    template: vk::DescriptorUpdateTemplate,
    layout: vk::PipelineLayout,
    set: u32,
    p_data: *const c_void,
) {
    ffi_guard((), || {
        if template == vk::DescriptorUpdateTemplate::null() || p_data.is_null() {
            return;
        }
        let raw = template.as_raw() as usize as *const IcdDescriptorUpdateTemplate;
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` is a live `IcdDescriptorUpdateTemplate`.
        let tmpl = unsafe { &*raw };
        let use_layout = if layout == vk::PipelineLayout::null() {
            tmpl.pipeline_layout
        } else {
            layout
        };
        let use_set = if layout == vk::PipelineLayout::null() {
            tmpl.set
        } else {
            set
        };
        let mut img_storage = Vec::new();
        let mut buf_storage = Vec::new();
        let mut view_storage = Vec::new();
        let mut inline_storage = Vec::new();
        // SAFETY: `p_data` conforms to `tmpl.entries` per Vulkan spec.
        let writes = unsafe {
            expand_descriptor_template(
                tmpl,
                vk::DescriptorSet::null(),
                p_data,
                &mut img_storage,
                &mut buf_storage,
                &mut view_storage,
                &mut inline_storage,
            )
        };
        if !writes.is_empty() {
            // SAFETY: `writes` slices borrow from `*_storage` which live for the duration of this call.
            unsafe {
                vk_cmd_push_descriptor_set_khr(
                    command_buffer,
                    tmpl.pipeline_bind_point,
                    use_layout,
                    use_set,
                    writes.len() as u32,
                    writes.as_ptr(),
                );
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Additional Vulkan 1.0/1.1/1.3 & Zink Extension Entrypoints
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_get_render_area_granularity(
    _device: vk::Device,
    _render_pass: vk::RenderPass,
    p_granularity: *mut vk::Extent2D,
) {
    ffi_guard((), || {
        if !p_granularity.is_null() {
            // SAFETY: `p_granularity` checked non-null above.
            unsafe {
                *p_granularity = vk::Extent2D {
                    width: 1,
                    height: 1,
                };
            }
        }
    });
}

unsafe extern "system" fn vk_get_device_memory_commitment(
    _device: vk::Device,
    _memory: vk::DeviceMemory,
    p_committed_memory_in_bytes: *mut vk::DeviceSize,
) {
    ffi_guard((), || {
        if !p_committed_memory_in_bytes.is_null() {
            // SAFETY: `p_committed_memory_in_bytes` checked non-null above.
            unsafe {
                *p_committed_memory_in_bytes = 0;
            }
        }
    });
}

unsafe extern "system" fn vk_get_image_subresource_layout2(
    device: vk::Device,
    image: vk::Image,
    p_subresource: *const vk::ImageSubresource2KHR<'_>,
    p_layout: *mut vk::SubresourceLayout2KHR<'_>,
) {
    ffi_guard((), || {
        if p_subresource.is_null() || p_layout.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let sub = unsafe { &*p_subresource };
        let out = unsafe { &mut *p_layout };
        unsafe {
            vk_get_image_subresource_layout(
                device,
                image,
                &sub.image_subresource,
                &mut out.subresource_layout,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_dispatch_base(
    command_buffer: vk::CommandBuffer,
    base_group_x: u32,
    base_group_y: u32,
    base_group_z: u32,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder.lock().cmd_dispatch_base(
                base_group_x,
                base_group_y,
                base_group_z,
                group_count_x,
                group_count_y,
                group_count_z,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_set_device_mask(_command_buffer: vk::CommandBuffer, _mask: u32) {}

unsafe fn extract_dependency_info_barriers(
    dep: &vk::DependencyInfo<'_>,
    mem_out: &mut Vec<CmdMemoryBarrier2Pod>,
    buf_out: &mut Vec<CmdBufferBarrier2Pod>,
    img_out: &mut Vec<CmdImageBarrier2Pod>,
) {
    if dep.memory_barrier_count > 0 && !dep.p_memory_barriers.is_null() {
        // SAFETY: Caller supplies `memory_barrier_count` valid barriers.
        for m in unsafe {
            slice::from_raw_parts(dep.p_memory_barriers, dep.memory_barrier_count as usize)
        } {
            mem_out.push(CmdMemoryBarrier2Pod {
                src_stage_mask: m.src_stage_mask.as_raw(),
                src_access_mask: m.src_access_mask.as_raw(),
                dst_stage_mask: m.dst_stage_mask.as_raw(),
                dst_access_mask: m.dst_access_mask.as_raw(),
            });
        }
    }
    if dep.buffer_memory_barrier_count > 0 && !dep.p_buffer_memory_barriers.is_null() {
        // SAFETY: Caller supplies `buffer_memory_barrier_count` valid barriers.
        for b in unsafe {
            slice::from_raw_parts(
                dep.p_buffer_memory_barriers,
                dep.buffer_memory_barrier_count as usize,
            )
        } {
            buf_out.push(CmdBufferBarrier2Pod {
                src_stage_mask: b.src_stage_mask.as_raw(),
                src_access_mask: b.src_access_mask.as_raw(),
                dst_stage_mask: b.dst_stage_mask.as_raw(),
                dst_access_mask: b.dst_access_mask.as_raw(),
                buffer: HeliosHandle(b.buffer.as_raw()),
                offset: b.offset,
                size: b.size,
                src_queue_family: b.src_queue_family_index,
                dst_queue_family: b.dst_queue_family_index,
            });
        }
    }
    if dep.image_memory_barrier_count > 0 && !dep.p_image_memory_barriers.is_null() {
        // SAFETY: Caller supplies `image_memory_barrier_count` valid barriers.
        for im in unsafe {
            slice::from_raw_parts(
                dep.p_image_memory_barriers,
                dep.image_memory_barrier_count as usize,
            )
        } {
            img_out.push(CmdImageBarrier2Pod {
                src_stage_mask: im.src_stage_mask.as_raw(),
                src_access_mask: im.src_access_mask.as_raw(),
                dst_stage_mask: im.dst_stage_mask.as_raw(),
                dst_access_mask: im.dst_access_mask.as_raw(),
                image: HeliosHandle(im.image.as_raw()),
                old_layout: im.old_layout.as_raw(),
                new_layout: im.new_layout.as_raw(),
                src_queue_family: im.src_queue_family_index,
                dst_queue_family: im.dst_queue_family_index,
                aspect_mask: im.subresource_range.aspect_mask.as_raw(),
                base_mip_level: im.subresource_range.base_mip_level,
                level_count: im.subresource_range.level_count,
                base_array_layer: im.subresource_range.base_array_layer,
                layer_count: im.subresource_range.layer_count,
                _pad: 0,
            });
        }
    }
}

unsafe extern "system" fn vk_cmd_set_event(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    stage_mask: vk::PipelineStageFlags,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            let mem = [CmdMemoryBarrier2Pod {
                src_stage_mask: stage_mask.as_raw() as u64,
                src_access_mask: 0,
                dst_stage_mask: 0,
                dst_access_mask: 0,
            }];
            cmd.recorder
                .lock()
                .cmd_set_event2(event, 0, &mem, &[], &[]);
        }
    });
}

unsafe extern "system" fn vk_cmd_reset_event(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    stage_mask: vk::PipelineStageFlags,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_reset_event2(event, stage_mask.as_raw() as u64);
        }
    });
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn vk_cmd_wait_events(
    command_buffer: vk::CommandBuffer,
    event_count: u32,
    p_events: *const vk::Event,
    src_stage_mask: vk::PipelineStageFlags,
    dst_stage_mask: vk::PipelineStageFlags,
    memory_barrier_count: u32,
    p_memory_barriers: *const vk::MemoryBarrier<'_>,
    buffer_memory_barrier_count: u32,
    p_buffer_memory_barriers: *const vk::BufferMemoryBarrier<'_>,
    image_memory_barrier_count: u32,
    p_image_memory_barriers: *const vk::ImageMemoryBarrier<'_>,
) {
    ffi_guard((), || {
        if event_count == 0 || p_events.is_null() {
            return;
        }
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        // SAFETY: Caller supplies `event_count` valid events.
        let events = unsafe { slice::from_raw_parts(p_events, event_count as usize) };
        let src_s = src_stage_mask.as_raw() as u64;
        let dst_s = dst_stage_mask.as_raw() as u64;

        let mut mems = Vec::new();
        if memory_barrier_count > 0 && !p_memory_barriers.is_null() {
            for m in unsafe {
                slice::from_raw_parts(p_memory_barriers, memory_barrier_count as usize)
            } {
                mems.push(CmdMemoryBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: m.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: m.dst_access_mask.as_raw() as u64,
                });
            }
        }
        let mut bufs = Vec::new();
        if buffer_memory_barrier_count > 0 && !p_buffer_memory_barriers.is_null() {
            for b in unsafe {
                slice::from_raw_parts(
                    p_buffer_memory_barriers,
                    buffer_memory_barrier_count as usize,
                )
            } {
                bufs.push(CmdBufferBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: b.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: b.dst_access_mask.as_raw() as u64,
                    buffer: HeliosHandle(b.buffer.as_raw()),
                    offset: b.offset,
                    size: b.size,
                    src_queue_family: b.src_queue_family_index,
                    dst_queue_family: b.dst_queue_family_index,
                });
            }
        }
        let mut imgs = Vec::new();
        if image_memory_barrier_count > 0 && !p_image_memory_barriers.is_null() {
            for im in unsafe {
                slice::from_raw_parts(p_image_memory_barriers, image_memory_barrier_count as usize)
            } {
                imgs.push(CmdImageBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: im.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: im.dst_access_mask.as_raw() as u64,
                    image: HeliosHandle(im.image.as_raw()),
                    old_layout: im.old_layout.as_raw(),
                    new_layout: im.new_layout.as_raw(),
                    src_queue_family: im.src_queue_family_index,
                    dst_queue_family: im.dst_queue_family_index,
                    aspect_mask: im.subresource_range.aspect_mask.as_raw(),
                    base_mip_level: im.subresource_range.base_mip_level,
                    level_count: im.subresource_range.level_count,
                    base_array_layer: im.subresource_range.base_array_layer,
                    layer_count: im.subresource_range.layer_count,
                    _pad: 0,
                });
            }
        }
        if mems.is_empty() && bufs.is_empty() && imgs.is_empty() {
            mems.push(CmdMemoryBarrier2Pod {
                src_stage_mask: src_s,
                src_access_mask: 0,
                dst_stage_mask: dst_s,
                dst_access_mask: 0,
            });
        }
        cmd.recorder
            .lock()
            .cmd_wait_events2(events, 0, &mems, &bufs, &imgs);
    });
}

unsafe extern "system" fn vk_cmd_set_event2(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    p_dependency_info: *const vk::DependencyInfo<'_>,
) {
    ffi_guard((), || {
        if p_dependency_info.is_null() {
            return;
        }
        // SAFETY: `command_buffer` and `p_dependency_info` validated non-null.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let dep = unsafe { &*p_dependency_info };
        let (mut mems, mut bufs, mut imgs) = (Vec::new(), Vec::new(), Vec::new());
        unsafe { extract_dependency_info_barriers(dep, &mut mems, &mut bufs, &mut imgs) };
        cmd.recorder.lock().cmd_set_event2(
            event,
            dep.dependency_flags.as_raw(),
            &mems,
            &bufs,
            &imgs,
        );
    });
}

unsafe extern "system" fn vk_cmd_reset_event2(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    stage_mask: vk::PipelineStageFlags2,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_reset_event2(event, stage_mask.as_raw());
        }
    });
}

unsafe extern "system" fn vk_cmd_wait_events2(
    command_buffer: vk::CommandBuffer,
    event_count: u32,
    p_events: *const vk::Event,
    p_dependency_infos: *const vk::DependencyInfo<'_>,
) {
    ffi_guard((), || {
        if event_count == 0 || p_events.is_null() || p_dependency_infos.is_null() {
            return;
        }
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        // SAFETY: Caller supplies `event_count` events and `event_count` dependency infos.
        let events = unsafe { slice::from_raw_parts(p_events, event_count as usize) };
        let deps = unsafe { slice::from_raw_parts(p_dependency_infos, event_count as usize) };
        let mut rec = cmd.recorder.lock();
        // Record each `(event[i], dep[i])` preserving exact per-event dependency flags and barriers!
        for (ev, dep) in events.iter().zip(deps.iter()) {
            let (mut mems, mut bufs, mut imgs) = (Vec::new(), Vec::new(), Vec::new());
            unsafe { extract_dependency_info_barriers(dep, &mut mems, &mut bufs, &mut imgs) };
            rec.cmd_wait_events2(
                std::slice::from_ref(ev),
                dep.dependency_flags.as_raw(),
                &mems,
                &bufs,
                &imgs,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_set_line_stipple(
    command_buffer: vk::CommandBuffer,
    line_stipple_factor: u32,
    line_stipple_pattern: u16,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_line_stipple(line_stipple_factor, line_stipple_pattern);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_line_stipple_enable_ext(
    command_buffer: vk::CommandBuffer,
    stippled_line_enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_line_stipple_enable(stippled_line_enable != vk::FALSE);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_depth_clip_negative_one_to_one_ext(
    command_buffer: vk::CommandBuffer,
    negative_one_to_one: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_depth_clip_negative_one_to_one(negative_one_to_one != vk::FALSE);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_tessellation_domain_origin_ext(
    command_buffer: vk::CommandBuffer,
    domain_origin: vk::TessellationDomainOrigin,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_tessellation_domain_origin(domain_origin.as_raw());
        }
    });
}

unsafe extern "system" fn vk_cmd_set_rasterization_stream_ext(
    command_buffer: vk::CommandBuffer,
    rasterization_stream: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_set_rasterization_stream(rasterization_stream);
        }
    });
}

unsafe extern "system" fn vk_cmd_set_bool_noop(
    _command_buffer: vk::CommandBuffer,
    _enable: vk::Bool32,
) {
}

unsafe extern "system" fn vk_cmd_set_u32_noop(_command_buffer: vk::CommandBuffer, _val: u32) {}

unsafe extern "system" fn vk_cmd_set_f32_noop(_command_buffer: vk::CommandBuffer, _val: f32) {}

unsafe extern "system" fn vk_cmd_set_color_blend_advanced_noop(
    _command_buffer: vk::CommandBuffer,
    _first_attachment: u32,
    _attachment_count: u32,
    _p_color_blend_advanced: *const c_void,
) {
}

unsafe extern "system" fn vk_cmd_begin_conditional_rendering_noop(
    _command_buffer: vk::CommandBuffer,
    _p_conditional_rendering_begin: *const c_void,
) {
}

unsafe extern "system" fn vk_cmd_end_conditional_rendering_noop(_command_buffer: vk::CommandBuffer) {}

unsafe extern "system" fn vk_cmd_bind_transform_feedback_buffers(
    command_buffer: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const vk::Buffer,
    p_offsets: *const vk::DeviceSize,
    p_sizes: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        if binding_count == 0 || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let n = (binding_count as usize).min(32);
        // SAFETY: Caller supplies `binding_count` buffers/offsets (and optional sizes).
        let raw_bufs = unsafe { std::slice::from_raw_parts(p_buffers, n) };
        let offsets = unsafe { std::slice::from_raw_parts(p_offsets, n) };
        let sizes: &[u64] = if p_sizes.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(p_sizes, n) }
        };
        let handles: Vec<HeliosHandle> = raw_bufs
            .iter()
            .map(|b| HeliosHandle(b.as_raw()))
            .collect();
        cmd.recorder
            .lock()
            .cmd_bind_transform_feedback_buffers(first_binding, &handles, offsets, sizes);
    })
}

unsafe extern "system" fn vk_cmd_begin_transform_feedback(
    command_buffer: vk::CommandBuffer,
    first_counter_buffer: u32,
    counter_buffer_count: u32,
    p_counter_buffers: *const vk::Buffer,
    p_counter_buffer_offsets: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let n = if p_counter_buffers.is_null() {
            0
        } else {
            (counter_buffer_count as usize).min(32)
        };
        let handles: Vec<HeliosHandle> = if n > 0 {
            // SAFETY: Caller supplies `counter_buffer_count` buffer handles.
            unsafe { std::slice::from_raw_parts(p_counter_buffers, n) }
                .iter()
                .map(|b| HeliosHandle(b.as_raw()))
                .collect()
        } else {
            Vec::new()
        };
        let offsets: &[u64] = if n > 0 && !p_counter_buffer_offsets.is_null() {
            // SAFETY: Caller supplies `counter_buffer_count` offsets.
            unsafe { std::slice::from_raw_parts(p_counter_buffer_offsets, n) }
        } else {
            &[]
        };
        cmd.recorder
            .lock()
            .cmd_begin_transform_feedback(first_counter_buffer, &handles, offsets);
    })
}

unsafe extern "system" fn vk_cmd_end_transform_feedback(
    command_buffer: vk::CommandBuffer,
    first_counter_buffer: u32,
    counter_buffer_count: u32,
    p_counter_buffers: *const vk::Buffer,
    p_counter_buffer_offsets: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let n = if p_counter_buffers.is_null() {
            0
        } else {
            (counter_buffer_count as usize).min(32)
        };
        let handles: Vec<HeliosHandle> = if n > 0 {
            // SAFETY: Caller supplies `counter_buffer_count` buffer handles.
            unsafe { std::slice::from_raw_parts(p_counter_buffers, n) }
                .iter()
                .map(|b| HeliosHandle(b.as_raw()))
                .collect()
        } else {
            Vec::new()
        };
        let offsets: &[u64] = if n > 0 && !p_counter_buffer_offsets.is_null() {
            // SAFETY: Caller supplies `counter_buffer_count` offsets.
            unsafe { std::slice::from_raw_parts(p_counter_buffer_offsets, n) }
        } else {
            &[]
        };
        cmd.recorder
            .lock()
            .cmd_end_transform_feedback(first_counter_buffer, &handles, offsets);
    })
}

unsafe extern "system" fn vk_cmd_begin_query_indexed(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
    flags: vk::QueryControlFlags,
    index: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_begin_query_indexed(query_pool, query, flags.as_raw(), index);
        }
    })
}

unsafe extern "system" fn vk_cmd_end_query_indexed(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
    index: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder
                .lock()
                .cmd_end_query_indexed(query_pool, query, index);
        }
    })
}

unsafe extern "system" fn vk_cmd_draw_indirect_byte_count(
    command_buffer: vk::CommandBuffer,
    instance_count: u32,
    first_instance: u32,
    counter_buffer: vk::Buffer,
    counter_buffer_offset: vk::DeviceSize,
    counter_offset: u32,
    vertex_stride: u32,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(command_buffer) } {
            cmd.recorder.lock().cmd_draw_indirect_byte_count(
                instance_count,
                first_instance,
                counter_buffer,
                counter_buffer_offset,
                counter_offset,
                vertex_stride,
            );
        }
    })
}

#[inline]
fn stage_flags_to_bind_points(
    stage_flags: vk::ShaderStageFlags,
) -> ([vk::PipelineBindPoint; 2], usize) {
    let has_compute = stage_flags.contains(vk::ShaderStageFlags::COMPUTE);
    let has_graphics = stage_flags.intersects(
        vk::ShaderStageFlags::ALL_GRAPHICS
            | vk::ShaderStageFlags::TASK_EXT
            | vk::ShaderStageFlags::MESH_EXT,
    );
    if has_graphics && has_compute {
        (
            [vk::PipelineBindPoint::GRAPHICS, vk::PipelineBindPoint::COMPUTE],
            2,
        )
    } else if has_compute {
        (
            [vk::PipelineBindPoint::COMPUTE, vk::PipelineBindPoint::COMPUTE],
            1,
        )
    } else {
        (
            [vk::PipelineBindPoint::GRAPHICS, vk::PipelineBindPoint::GRAPHICS],
            1,
        )
    }
}

unsafe extern "system" fn vk_cmd_bind_descriptor_sets2(
    command_buffer: vk::CommandBuffer,
    p_bind_descriptor_sets_info: *const vk::BindDescriptorSetsInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_bind_descriptor_sets_info.is_null() {
            return;
        }
        // SAFETY: `p_bind_descriptor_sets_info` checked non-null above.
        let info = unsafe { &*p_bind_descriptor_sets_info };
        let (bps, count) = stage_flags_to_bind_points(info.stage_flags);
        for &bp in &bps[..count] {
            // SAFETY: Delegates to `vk_cmd_bind_descriptor_sets`.
            unsafe {
                crate::vk_cmd_bind_descriptor_sets(
                    command_buffer,
                    bp,
                    info.layout,
                    info.first_set,
                    info.descriptor_set_count,
                    info.p_descriptor_sets,
                    info.dynamic_offset_count,
                    info.p_dynamic_offsets,
                );
            }
        }
    });
}

unsafe extern "system" fn vk_cmd_push_constants2(
    command_buffer: vk::CommandBuffer,
    p_push_constants_info: *const vk::PushConstantsInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_push_constants_info.is_null() {
            return;
        }
        // SAFETY: `p_push_constants_info` checked non-null above.
        let info = unsafe { &*p_push_constants_info };
        // SAFETY: Delegates to `vk_cmd_push_constants`.
        unsafe {
            crate::vk_cmd_push_constants(
                command_buffer,
                info.layout,
                info.stage_flags,
                info.offset,
                info.size,
                info.p_values,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_push_descriptor_set2(
    command_buffer: vk::CommandBuffer,
    p_push_descriptor_set_info: *const vk::PushDescriptorSetInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_push_descriptor_set_info.is_null() {
            return;
        }
        // SAFETY: `p_push_descriptor_set_info` checked non-null above.
        let info = unsafe { &*p_push_descriptor_set_info };
        let (bps, count) = stage_flags_to_bind_points(info.stage_flags);
        for &bp in &bps[..count] {
            // SAFETY: Delegates to `vk_cmd_push_descriptor_set_khr`.
            unsafe {
                vk_cmd_push_descriptor_set_khr(
                    command_buffer,
                    bp,
                    info.layout,
                    info.set,
                    info.descriptor_write_count,
                    info.p_descriptor_writes,
                );
            }
        }
    });
}

unsafe extern "system" fn vk_cmd_push_descriptor_set_with_template2(
    command_buffer: vk::CommandBuffer,
    p_push_descriptor_set_with_template_info: *const vk::PushDescriptorSetWithTemplateInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_push_descriptor_set_with_template_info.is_null() {
            return;
        }
        // SAFETY: `p_push_descriptor_set_with_template_info` checked non-null above.
        let info = unsafe { &*p_push_descriptor_set_with_template_info };
        // SAFETY: Delegates to `vk_cmd_push_descriptor_set_with_template`.
        unsafe {
            vk_cmd_push_descriptor_set_with_template(
                command_buffer,
                info.descriptor_update_template,
                info.layout,
                info.set,
                info.p_data,
            );
        }
    });
}

unsafe extern "system" fn vk_cmd_set_rendering_attachment_locations(
    _command_buffer: vk::CommandBuffer,
    _p_location_info: *const vk::RenderingAttachmentLocationInfoKHR<'_>,
) {
}

unsafe extern "system" fn vk_cmd_set_rendering_input_attachment_indices(
    _command_buffer: vk::CommandBuffer,
    _p_input_attachment_index_info: *const vk::RenderingInputAttachmentIndexInfoKHR<'_>,
) {
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_write_descriptor_sets_sanitizes_ignored_image_info_fields() {
        let garbage_sampler = vk::Sampler::from_raw(0xDEAD_BEEF_1234_5678);
        let garbage_view = vk::ImageView::from_raw(0xCAFE_BABE_8765_4321);
        let img_info = vk::DescriptorImageInfo {
            sampler: garbage_sampler,
            image_view: garbage_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let writes = [
            vk::WriteDescriptorSet::default()
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&img_info)),
            vk::WriteDescriptorSet::default()
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&img_info)),
            vk::WriteDescriptorSet::default()
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&img_info)),
        ];
        let encoded = unsafe { encode_write_descriptor_sets(&writes) };
        assert_eq!(encoded.len(), 3);
        assert_eq!(encoded[0].image_infos[0].sampler.raw(), garbage_sampler.as_raw());
        assert!(encoded[0].image_infos[0].image_view.is_null());
        assert_eq!(encoded[0].image_infos[0].image_layout, 0);

        assert!(encoded[1].image_infos[0].sampler.is_null());
        assert_eq!(encoded[1].image_infos[0].image_view.raw(), garbage_view.as_raw());
        assert_eq!(
            encoded[1].image_infos[0].image_layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL.as_raw()
        );

        assert_eq!(encoded[2].image_infos[0].sampler.raw(), garbage_sampler.as_raw());
        assert_eq!(encoded[2].image_infos[0].image_view.raw(), garbage_view.as_raw());
    }

    #[test]
    fn expand_descriptor_template_handles_multiple_inline_uniform_blocks() {
        let data: [u8; 24] = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        ];
        let tmpl = IcdDescriptorUpdateTemplate {
            entries: vec![
                vk::DescriptorUpdateTemplateEntry {
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 8,
                    descriptor_type: vk::DescriptorType::INLINE_UNIFORM_BLOCK,
                    offset: 0,
                    stride: 0,
                },
                vk::DescriptorUpdateTemplateEntry {
                    dst_binding: 1,
                    dst_array_element: 4,
                    descriptor_count: 12,
                    descriptor_type: vk::DescriptorType::INLINE_UNIFORM_BLOCK,
                    offset: 12,
                    stride: 0,
                },
            ],
            pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
            pipeline_layout: vk::PipelineLayout::null(),
            set: 0,
        };
        let mut imgs = Vec::new();
        let mut bufs = Vec::new();
        let mut views = Vec::new();
        let mut inlines = Vec::new();
        let writes = unsafe {
            expand_descriptor_template(
                &tmpl,
                vk::DescriptorSet::from_raw(42),
                data.as_ptr().cast::<c_void>(),
                &mut imgs,
                &mut bufs,
                &mut views,
                &mut inlines,
            )
        };
        let encoded = unsafe { encode_write_descriptor_sets(&writes) };
        assert_eq!(encoded.len(), 2);
        assert_eq!(encoded[0].inline_uniform_block, &data[0..8]);
        assert_eq!(encoded[1].inline_uniform_block, &data[12..24]);
        assert_eq!(encoded[1].dst_array_element, 4);
    }

    #[test]
    fn stage_flags_to_bind_points_emits_both_for_all_and_mixed() {
        let (bps, n) = stage_flags_to_bind_points(vk::ShaderStageFlags::ALL);
        assert_eq!(n, 2);
        assert!(bps[..n] == [vk::PipelineBindPoint::GRAPHICS, vk::PipelineBindPoint::COMPUTE]);
        let (bps, n) =
            stage_flags_to_bind_points(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE);
        assert_eq!(n, 2);
        assert!(bps[..n] == [vk::PipelineBindPoint::GRAPHICS, vk::PipelineBindPoint::COMPUTE]);
        let (bps, n) = stage_flags_to_bind_points(vk::ShaderStageFlags::COMPUTE);
        assert_eq!(n, 1);
        assert!(bps[..n] == [vk::PipelineBindPoint::COMPUTE]);
        let (bps, n) = stage_flags_to_bind_points(vk::ShaderStageFlags::FRAGMENT);
        assert_eq!(n, 1);
        assert!(bps[..n] == [vk::PipelineBindPoint::GRAPHICS]);
    }
}
