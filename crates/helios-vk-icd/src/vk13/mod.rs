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
    OP_VK_FREE_DESC_SETS, OP_VK_GET_BUFFER_DEVICE_ADDRESS, OP_VK_GET_BUFFER_OPAQUE_CAPTURE_ADDRESS,
    OP_VK_GET_CALIBRATED_TIMESTAMPS, OP_VK_GET_DEVICE_IMAGE_MEM_REQS,
    OP_VK_GET_DEVICE_IMAGE_SPARSE_MEM_REQS, OP_VK_GET_DEVICE_IMAGE_SUBRESOURCE_LAYOUT,
    OP_VK_GET_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS, OP_VK_GET_EVENT_STATUS,
    OP_VK_GET_IMAGE_SPARSE_MEM_REQS, OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT,
    OP_VK_GET_PIPELINE_CACHE_DATA, OP_VK_GET_QUERY_POOL_RESULTS, OP_VK_MERGE_PIPELINE_CACHES,
    OP_VK_QUEUE_BIND_SPARSE, OP_VK_RESET_DESC_POOL, OP_VK_RESET_EVENT, OP_VK_RESET_QUERY_POOL,
    OP_VK_SET_EVENT, OP_VK_SIGNAL_SEMAPHORE, OP_VK_UPDATE_DESC_SETS, OP_VK_WAIT_SEMAPHORES,
};
use helios_proto::vulkan::{
    AllocateDescriptorSetsReq, AttachmentDescriptionDesc, AttachmentReferenceDesc,
    BindSparseBatchDesc, ComputePipelineDesc, CopyDescriptorSetDesc, CreateBufferViewReq,
    CreateComputePipelinesReq, CreateDescriptorPoolReq, CreateDescriptorSetLayoutReq,
    CreateEventReq, CreateFramebufferReq, CreateGraphicsPipelinesReq, CreateImageViewReq,
    CreatePipelineCacheReq, CreatePipelineLayoutReq, CreateQueryPoolReq, CreateRenderPassReq,
    CreateSamplerReq, CreateSamplerYcbcrConversionReq, CreateShaderModuleReq,
    DescriptorBufferInfoDesc, DescriptorImageInfoDesc, DescriptorPoolSizeDesc,
    DescriptorSetLayoutBindingDesc, DestroyHandleReq, FreeDescriptorSetsReq,
    GetBufferDeviceAddressReq, GetBufferDeviceAddressResp, GetCalibratedTimestampsReq,
    GetCalibratedTimestampsResp, GetDeviceImageSparseMemReqsReq,
    GetDeviceImageSubresourceLayoutReq, GetEventStatusReq, GetImageSparseMemReqsReq,
    GetImageSparseMemReqsResp, GetImageSubresourceLayoutReq, GetPipelineCacheDataReq,
    GetPipelineCacheDataResp, GetQueryPoolResultsReq, GetQueryPoolResultsResp,
    GraphicsPipelineDesc, ImageSubresourceLayoutResp, MemoryRequirementsResp,
    MergePipelineCachesReq, PipelineColorBlendAttachmentDesc, PipelineShaderStageDesc,
    PushConstantRangeDesc, QueueBindSparseReq, ResetDescriptorPoolReq, ResetEventReq,
    ResetQueryPoolReq, SemaphoreSubmitDesc, SetEventReq, SignalSemaphoreReq,
    SparseBufferMemoryBindInfoDesc, SparseImageMemoryBindDesc, SparseImageMemoryBindInfoDesc,
    SparseImageOpaqueMemoryBindInfoDesc, SparseMemoryBindDesc, SpecializationMapEntryDesc,
    StencilOpStateDesc, SubpassDependencyDesc, SubpassDescriptionDesc, UpdateDescriptorSetsReq,
    VertexInputAttributeDesc, VertexInputBindingDesc, VkResultResp, WaitSemaphoresReq,
    WriteDescriptorSetDesc,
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
        "vkGetSemaphoreWin32HandleKHR" => vk_get_semaphore_win32_handle_khr as *mut c_void,
        "vkImportSemaphoreWin32HandleKHR" => vk_import_semaphore_win32_handle_khr as *mut c_void,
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
        "vkCmdSetConservativeRasterizationModeEXT" => {
            vk_cmd_set_conservative_rasterization_mode_ext as *mut c_void
        }
        "vkCmdSetExtraPrimitiveOverestimationSizeEXT" => {
            vk_cmd_set_extra_primitive_overestimation_size_ext as *mut c_void
        }
        "vkCmdSetColorBlendAdvancedEXT" => vk_cmd_set_color_blend_advanced_noop as *mut c_void,
        "vkCmdBeginConditionalRenderingEXT" => {
            vk_cmd_begin_conditional_rendering_ext as *mut c_void
        }
        "vkCmdEndConditionalRenderingEXT" => vk_cmd_end_conditional_rendering_ext as *mut c_void,
        "vkCmdSetFragmentShadingRateKHR" => vk_cmd_set_fragment_shading_rate_khr as *mut c_void,
        "vkCmdDrawMeshTasksEXT" => vk_cmd_draw_mesh_tasks_ext as *mut c_void,
        "vkCmdDrawMeshTasksIndirectEXT" => vk_cmd_draw_mesh_tasks_indirect_ext as *mut c_void,
        "vkCmdDrawMeshTasksIndirectCountEXT" => {
            vk_cmd_draw_mesh_tasks_indirect_count_ext as *mut c_void
        }
        "vkGetCalibratedTimestampsKHR" | "vkGetCalibratedTimestampsEXT" => {
            vk_get_calibrated_timestamps as *mut c_void
        }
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
        "vkCmdSetAlphaToCoverageEnableEXT" => {
            vk_cmd_set_alpha_to_coverage_enable_ext as *mut c_void
        }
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
        "vkCmdPushConstants2" | "vkCmdPushConstants2KHR" => vk_cmd_push_constants2 as *mut c_void,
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
        _ => ray_tracing::get_rt_device_proc_addr(name),
    }
}

// ---------------------------------------------------------------------------
// Shared internal helpers
// ---------------------------------------------------------------------------

pub(crate) fn ensure_deps_on_queue(dev: &crate::IcdDeviceInner, q: u16, deps: &[HeliosHandle]) {
    // Snapshot origins under `dev.handles.lock()` and DROP the lock BEFORE calling
    // `ensure_cross_queue_order`, which may block on SHM ring space or acquire a queue mutex.
    let origins: Vec<crate::handles::OriginStamp> = {
        let h = dev.handles.lock();
        deps.iter().filter_map(|&dep| h.origin_of(dep)).collect()
    };
    for o in origins {
        let _ =
            dev.transport
                .ensure_cross_queue_order(q, dev.context_id, o.origin_queue, o.origin_seq);
    }
}

pub(super) fn destroy_simple_handle(
    device: vk::Device,
    ty: HandleType,
    opcode: u16,
    raw_handle: u64,
) {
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

pub(super) unsafe fn encode_shader_stage(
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
    let required_subgroup_size = unsafe {
        find_pnext_const::<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>>(
            stage.p_next,
            vk::StructureType::PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        )
        .map(|s| s.required_subgroup_size)
        .unwrap_or(0)
    };
    Ok(PipelineShaderStageDesc {
        flags: stage.flags.as_raw(),
        stage: stage.stage.as_raw(),
        module: module_h,
        entry_name,
        spec_map_entries,
        spec_data,
        required_subgroup_size,
    })
}

pub(super) fn destroy_temp_shader_modules(
    dev: &crate::IcdDeviceInner,
    q: u16,
    temp_modules: &[HeliosHandle],
) {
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

pub(super) unsafe fn encode_write_descriptor_sets(
    writes: &[vk::WriteDescriptorSet<'_>],
) -> Vec<WriteDescriptorSetDesc> {
    let mut out = Vec::with_capacity(writes.len());
    for wr in writes {
        let mut image_infos = Vec::new();
        let mut buffer_infos = Vec::new();
        let mut texel_buffer_views = Vec::new();
        let mut inline_uniform_block = Vec::new();
        let mut acceleration_structures = Vec::new();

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
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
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
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => {
                // SAFETY: `wr.p_next` is a valid Vulkan pNext chain.
                if let Some(as_w) = unsafe {
                    find_pnext_const::<vk::WriteDescriptorSetAccelerationStructureKHR<'_>>(
                        wr.p_next,
                        vk::StructureType::WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
                    )
                } {
                    if as_w.acceleration_structure_count > 0
                        && !as_w.p_acceleration_structures.is_null()
                    {
                        // SAFETY: Caller supplies `acceleration_structure_count` AS handles.
                        for &a in unsafe {
                            slice::from_raw_parts(
                                as_w.p_acceleration_structures,
                                as_w.acceleration_structure_count as usize,
                            )
                        } {
                            acceleration_structures.push(HeliosHandle(a.as_raw()));
                        }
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
            acceleration_structures,
        });
    }
    out
}

mod cmd_record;
mod descriptors;
mod dynamic_state;
mod extensions;
pub(crate) mod external_win32;
mod pipelines;
mod ray_tracing;
mod render_pass;
mod sparse;
mod sync_queries;
mod templates;
#[cfg(test)]
mod tests;
mod views;

#[allow(unused_imports)]
use cmd_record::*;
#[allow(unused_imports)]
use descriptors::*;
#[allow(unused_imports)]
use dynamic_state::*;
#[allow(unused_imports)]
use extensions::*;
#[allow(unused_imports)]
pub(crate) use external_win32::*;
#[allow(unused_imports)]
pub(crate) use pipelines::*;
#[allow(unused_imports)]
use render_pass::*;
#[allow(unused_imports)]
use sparse::*;
#[allow(unused_imports)]
pub(crate) use sync_queries::*;
#[allow(unused_imports)]
use templates::*;
#[allow(unused_imports)]
use views::*;
