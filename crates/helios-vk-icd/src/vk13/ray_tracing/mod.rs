//! Guest Vulkan ICD entrypoints for:
//! - `VK_KHR_deferred_host_operations` (guest-side synchronous completion objects)
//! - `VK_KHR_acceleration_structure`
//! - `VK_KHR_ray_query`
//! - `VK_KHR_pipeline_library`
//! - `VK_KHR_ray_tracing_pipeline`
//! - `VK_KHR_ray_tracing_maintenance1`

use super::*;
use crate::handles::AccelerationStructureMeta;
use helios_proto::cmd_stream::rt_records::{
    CmdAsBuildRangePod, CmdAsGeometryPod, CmdBuildAsInfoPod, CmdStridedDeviceAddressRegionPod,
};
use helios_proto::vulkan::ray_tracing::{
    rt_op, AsGeometryDesc, CreateAsReq, CreateAsResp, CreateRayTracingPipelinesReq,
    GetAsBuildSizesReq, GetAsBuildSizesResp, GetAsDeviceAddressReq, GetAsDeviceAddressResp,
    GetDeviceAsCompatibilityReq, GetDeviceAsCompatibilityResp, GetRtShaderGroupHandlesReq,
    GetRtShaderGroupHandlesResp, GetRtShaderGroupStackSizeReq, GetRtShaderGroupStackSizeResp,
    RayTracingPipelineDesc, RtShaderGroupDesc, RtShaderStageDesc, RtSpecializationMapEntryDesc,
};

pub(crate) fn get_rt_device_proc_addr(name: &str) -> *mut c_void {
    match name {
        // VK_KHR_deferred_host_operations
        "vkCreateDeferredOperationKHR" => vk_create_deferred_operation_khr as *mut c_void,
        "vkDestroyDeferredOperationKHR" => vk_destroy_deferred_operation_khr as *mut c_void,
        "vkGetDeferredOperationMaxConcurrencyKHR" => {
            vk_get_deferred_operation_max_concurrency_khr as *mut c_void
        }
        "vkGetDeferredOperationResultKHR" => vk_get_deferred_operation_result_khr as *mut c_void,
        "vkDeferredOperationJoinKHR" => vk_deferred_operation_join_khr as *mut c_void,

        // VK_KHR_acceleration_structure
        "vkCreateAccelerationStructureKHR" => vk_create_acceleration_structure_khr as *mut c_void,
        "vkDestroyAccelerationStructureKHR" => vk_destroy_acceleration_structure_khr as *mut c_void,
        "vkGetAccelerationStructureBuildSizesKHR" => {
            vk_get_acceleration_structure_build_sizes_khr as *mut c_void
        }
        "vkGetAccelerationStructureDeviceAddressKHR" => {
            vk_get_acceleration_structure_device_address_khr as *mut c_void
        }
        "vkGetDeviceAccelerationStructureCompatibilityKHR" => {
            vk_get_device_acceleration_structure_compatibility_khr as *mut c_void
        }
        "vkCmdBuildAccelerationStructuresKHR" => {
            vk_cmd_build_acceleration_structures_khr as *mut c_void
        }
        "vkCmdBuildAccelerationStructuresIndirectKHR" => {
            vk_cmd_build_acceleration_structures_indirect_khr as *mut c_void
        }
        "vkCmdCopyAccelerationStructureKHR" => {
            vk_cmd_copy_acceleration_structure_khr as *mut c_void
        }
        "vkCmdCopyAccelerationStructureToMemoryKHR" => {
            vk_cmd_copy_acceleration_structure_to_memory_khr as *mut c_void
        }
        "vkCmdCopyMemoryToAccelerationStructureKHR" => {
            vk_cmd_copy_memory_to_acceleration_structure_khr as *mut c_void
        }
        "vkCmdWriteAccelerationStructuresPropertiesKHR" => {
            vk_cmd_write_acceleration_structures_properties_khr as *mut c_void
        }
        // Host AS operations (accelerationStructureHostCommands = VK_FALSE)
        "vkBuildAccelerationStructuresKHR" => {
            vk_build_acceleration_structures_host_unsupported as *mut c_void
        }
        "vkCopyAccelerationStructureKHR" => {
            vk_copy_acceleration_structure_host_unsupported as *mut c_void
        }
        "vkCopyAccelerationStructureToMemoryKHR" => {
            vk_copy_acceleration_structure_to_memory_host_unsupported as *mut c_void
        }
        "vkCopyMemoryToAccelerationStructureKHR" => {
            vk_copy_memory_to_acceleration_structure_host_unsupported as *mut c_void
        }
        "vkWriteAccelerationStructuresPropertiesKHR" => {
            vk_write_acceleration_structures_properties_host_unsupported as *mut c_void
        }

        // VK_KHR_ray_tracing_pipeline
        "vkCreateRayTracingPipelinesKHR" => vk_create_ray_tracing_pipelines_khr as *mut c_void,
        "vkGetRayTracingShaderGroupHandlesKHR" => {
            vk_get_ray_tracing_shader_group_handles_khr as *mut c_void
        }
        "vkGetRayTracingCaptureReplayShaderGroupHandlesKHR" => {
            vk_get_ray_tracing_capture_replay_shader_group_handles_khr as *mut c_void
        }
        "vkGetRayTracingShaderGroupStackSizeKHR" => {
            vk_get_ray_tracing_shader_group_stack_size_khr as *mut c_void
        }
        "vkCmdTraceRaysKHR" => vk_cmd_trace_rays_khr as *mut c_void,
        "vkCmdTraceRaysIndirectKHR" => vk_cmd_trace_rays_indirect_khr as *mut c_void,
        "vkCmdSetRayTracingPipelineStackSizeKHR" => {
            vk_cmd_set_ray_tracing_pipeline_stack_size_khr as *mut c_void
        }

        // VK_KHR_ray_tracing_maintenance1
        "vkCmdTraceRaysIndirect2KHR" => vk_cmd_trace_rays_indirect2_khr as *mut c_void,

        _ => ptr::null_mut(),
    }
}

mod as_ops;
mod pipelines;

use as_ops::*;
use pipelines::*;

// ---------------------------------------------------------------------------
// VK_KHR_deferred_host_operations (Guest-Side Synchronous Completion Objects)
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_deferred_operation_khr(
    device: vk::Device,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_deferred_operation: *mut vk::DeferredOperationKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_deferred_operation.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let op_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::DeferredOperation, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        // SAFETY: `p_deferred_operation` checked non-null above.
        unsafe {
            *p_deferred_operation = vk::DeferredOperationKHR::from_raw(op_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_deferred_operation_khr(
    device: vk::Device,
    operation: vk::DeferredOperationKHR,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if operation.is_null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        dev.handles.lock().free_quarantined(
            HandleType::DeferredOperation,
            HeliosHandle(operation.as_raw()),
            0,
            0,
        );
    });
}

pub(crate) unsafe extern "system" fn vk_get_deferred_operation_max_concurrency_khr(
    _device: vk::Device,
    _operation: vk::DeferredOperationKHR,
) -> u32 {
    // All Helios deferred operations complete synchronously (returning OPERATION_NOT_DEFERRED_KHR);
    // per Vulkan spec, a completed/idle deferred operation reports max concurrency 0.
    0
}

pub(crate) unsafe extern "system" fn vk_get_deferred_operation_result_khr(
    _device: vk::Device,
    _operation: vk::DeferredOperationKHR,
) -> vk::Result {
    vk::Result::SUCCESS
}

pub(crate) unsafe extern "system" fn vk_deferred_operation_join_khr(
    _device: vk::Device,
    _operation: vk::DeferredOperationKHR,
) -> vk::Result {
    vk::Result::SUCCESS
}
