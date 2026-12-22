//! Live GPU & protocol tests for Helios Vulkan Ray Tracing (`VK_KHR_acceleration_structure`,
//! `VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_tracing_maintenance1`,
//! `VK_KHR_pipeline_library`, `VK_KHR_deferred_host_operations`).

use super::*;
use crate::cache::{PipelineCas, SpirvCas};
use crate::capabilities::{HostVulkanInstance, SandboxMode};
use crate::present::PresentIpcClient;
use crate::scheduler::DrrScheduler;
use crate::vram_ledger::HeliosVramLedger;
use helios_proto::cmd_stream::{
    cmd_op, CmdAsBuildRangePod, CmdAsGeometryPod, CmdBuildAsHeader, CmdBuildAsInfoPod,
    CmdMemoryBarrier2Pod, CmdStreamWriter, CmdWriteAsPropertiesHeader,
};
use helios_proto::handle::HandleType;
use helios_proto::vulkan::{
    AllocateDescriptorSetsReq, AllocateMemoryReq, BindMemoryBatchReq, BindMemoryEntry,
    CreateBufferReq, CreateDescriptorPoolReq, CreateDescriptorSetLayoutReq, CreateQueryPoolReq,
    DescriptorPoolSizeDesc, DescriptorSetLayoutBindingDesc, GetBufferDeviceAddressReq,
    GetBufferDeviceAddressResp, GetQueryPoolResultsReq, GetQueryPoolResultsResp, QueueSubmit2Req,
    UpdateDescriptorSetsReq, WriteDescriptorSetDesc, WriteMemoryRangeReq,
};
use helios_shm::FLAG_SYNC_REPLY;

#[test]
fn live_gpu_ray_tracing_probe_blas_build_descriptors_and_teardown() {
    let Ok(inst) = HostVulkanInstance::new() else {
        return;
    };
    let caps = inst.select_gpu(0);

    // Sandbox invariant: disabling BDA MUST strip all RT extensions & features from snapshot.
    let snap_no_bda = caps.build_guest_snapshot(
        inst.instance(),
        4 * 1024 * 1024 * 1024,
        0,
        false,
        false,
        SandboxMode::InProcess,
        true, // multi_tenant=true in InProcess disables BDA
    );
    assert!(!snap_no_bda.bda_supported);
    assert!(!snap_no_bda.ray_tracing.supports_acceleration_structure);
    assert!(!snap_no_bda
        .supported_extensions
        .iter()
        .any(|e| e.name == "VK_KHR_acceleration_structure"
            || e.name == "VK_KHR_ray_tracing_pipeline"
            || e.name == "VK_KHR_ray_query"));

    // Skip live RT execution on non-RT GPUs (e.g. llvmpipe CI without RT support).
    if !caps.ray_tracing.supports_acceleration_structure || !caps.supports_bda {
        return;
    }

    // Verify probed RT capabilities & snapshot fidelity (host commands always disabled).
    assert!(!caps.ray_tracing.feat_as_host_commands);
    assert!(
        caps.ray_tracing
            .min_acceleration_structure_scratch_offset_alignment
            > 0
    );

    let snap_bda = caps.build_guest_snapshot(
        inst.instance(),
        4 * 1024 * 1024 * 1024,
        0,
        false,
        false,
        SandboxMode::ProcessPerVm,
        false,
    );
    assert!(snap_bda.bda_supported);
    assert!(snap_bda.ray_tracing.supports_acceleration_structure);
    assert!(snap_bda
        .supported_extensions
        .iter()
        .any(|e| e.name == "VK_KHR_acceleration_structure"));
    if caps.ray_tracing.supports_ray_tracing_pipeline {
        assert!(snap_bda.ray_tracing.shader_group_handle_size > 0);
        assert!(snap_bda.ray_tracing.max_ray_recursion_depth >= 1);
        assert!(snap_bda
            .supported_extensions
            .iter()
            .any(|e| e.name == "VK_KHR_ray_tracing_pipeline"));
    }

    // Snapshot encode/decode roundtrip preserves RT capabilities.
    let mut sw = BinWriter::new();
    snap_bda.encode(&mut sw).unwrap();
    let mut sr = BinReader::new(sw.as_slice());
    let decoded_snap = helios_proto::vulkan::PhysicalDeviceSnapshot::decode(&mut sr).unwrap();
    assert_eq!(decoded_snap.ray_tracing, snap_bda.ray_tracing);

    let ledger = Arc::new(HeliosVramLedger::new(caps.device_local_vram_bytes));
    ledger.register_vm("rt-test", 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024);
    let sched = Arc::new(DrrScheduler::new(10_000_000));
    sched.register_vm("rt-test", 100);
    let spirv_cas = Arc::new(SpirvCas::new(16 * 1024 * 1024));
    let partition = partition_for_caps(caps);
    let pipeline_cas = Arc::new(PipelineCas::new(&partition, None, 16 * 1024 * 1024));

    let mut dev = VmVkDevice::new(
        "rt-test",
        1,
        Arc::new(inst),
        0,
        SandboxMode::ProcessPerVm,
        false,
        true,
        ledger,
        sched,
        spirv_cas,
        pipeline_cas,
        PresentIpcClient::connect_optional(None),
        None,
    )
    .expect("create RT-enabled VmVkDevice");

    // Verify BufferMemoryReqTable covers AS storage/build-input (+ SBT if RT pipeline enabled).
    let resp = dev.create_device_response();
    assert!(
        resp.buffer_req_table
            .entries
            .iter()
            .any(|e| e.usage_mask
                == vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR.as_raw())
    );
    assert!(resp.buffer_req_table.entries.iter().any(|e| {
        e.usage_mask
            == vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR.as_raw()
    }));
    if dev.ray_tracing_pipeline_ext.is_some() {
        assert!(resp
            .buffer_req_table
            .entries
            .iter()
            .any(|e| e.usage_mask == vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR.as_raw()));
    }

    let mut seq = 1u64;
    let mut call_ok = |dev: &mut VmVkDevice, opcode: u16, payload: &[u8]| -> Vec<u8> {
        let s = seq;
        seq += 1;
        let out = dev.dispatch_packet(opcode, FLAG_SYNC_REPLY, s, 0, payload, None, None);
        let (flags, body) = out.reply.expect("sync reply");
        assert_eq!(flags, 0, "opcode {opcode:#06x} returned error reply");
        body
    };

    // 1. Create & upload 1 triangle vertex buffer (HOST_VISIBLE fallback type 1 + BDA).
    let vb_mem = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 1);
    let vb_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 1);
    let mut w = BinWriter::new();
    AllocateMemoryReq {
        memory_handle: vb_mem,
        allocation_size: 4096,
        memory_type_index: 1,
        allocate_flags: vk::MemoryAllocateFlags::DEVICE_ADDRESS.as_raw(),
        dedicated_image: HeliosHandle::NULL,
        dedicated_buffer: HeliosHandle::NULL,
    }
    .encode(&mut w);
    call_ok(&mut dev, op::OP_VK_ALLOCATE_MEMORY, w.as_slice());

    w.clear();
    CreateBufferReq {
        buffer_handle: vb_h,
        flags: 0,
        size: 64,
        usage: (vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .as_raw(),
        usage2: 0,
        sharing_mode: vk::SharingMode::EXCLUSIVE.as_raw() as u32,
        queue_family_indices: vec![],
    }
    .encode(&mut w);
    call_ok(&mut dev, op::OP_VK_CREATE_BUFFER, w.as_slice());

    w.clear();
    BindMemoryBatchReq {
        binds: vec![BindMemoryEntry {
            resource_handle: vb_h,
            memory_handle: vb_mem,
            memory_offset: 0,
        }],
    }
    .encode(&mut w)
    .unwrap();
    call_ok(&mut dev, op::OP_VK_BIND_BUFFER_MEMORY2, w.as_slice());

    let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    w.clear();
    WriteMemoryRangeReq {
        memory_handle: vb_mem,
        offset: 0,
        data: bytemuck::cast_slice(&verts).to_vec(),
    }
    .encode(&mut w)
    .unwrap();
    call_ok(&mut dev, op::OP_VK_WRITE_MEMORY_RANGE, w.as_slice());

    w.clear();
    GetBufferDeviceAddressReq {
        buffer_handle: vb_h,
    }
    .encode(&mut w);
    let bda_bytes = call_ok(&mut dev, op::OP_VK_GET_BUFFER_DEVICE_ADDRESS, w.as_slice());
    let vb_bda = GetBufferDeviceAddressResp::decode(&mut BinReader::new(&bda_bytes))
        .unwrap()
        .device_address;
    assert_ne!(vb_bda, 0);

    // 2. Query BLAS build sizes.
    let tri_geom = AsGeometryDesc {
        geometry_type: vk::GeometryTypeKHR::TRIANGLES.as_raw(),
        flags: vk::GeometryFlagsKHR::OPAQUE.as_raw(),
        addr0: vb_bda,
        addr1: 0,
        addr2: 0,
        stride: 12,
        format_or_aop: vk::Format::R32G32B32_SFLOAT.as_raw(),
        max_vertex: 2,
        index_type: vk::IndexType::NONE_KHR.as_raw(),
    };
    w.clear();
    GetAsBuildSizesReq {
        build_type: vk::AccelerationStructureBuildTypeKHR::DEVICE.as_raw(),
        as_type: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL.as_raw(),
        flags: (vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
            | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION)
            .as_raw(),
        mode: vk::BuildAccelerationStructureModeKHR::BUILD.as_raw(),
        geometries: vec![tri_geom],
        max_primitive_counts: vec![1],
    }
    .encode(&mut w)
    .unwrap();
    let sz_bytes = call_ok(&mut dev, op::OP_VK_GET_AS_BUILD_SIZES, w.as_slice());
    let sz_resp = GetAsBuildSizesResp::decode(&mut BinReader::new(&sz_bytes)).unwrap();
    assert_eq!(sz_resp.vk_result, 0);
    assert!(sz_resp.acceleration_structure_size > 0);
    assert!(sz_resp.build_scratch_size > 0);

    // 3. Allocate DEVICE_LOCAL backing buffers for AS storage and scratch (aligned to scratch alignment).
    let scratch_align = dev
        .caps
        .ray_tracing
        .min_acceleration_structure_scratch_offset_alignment
        .max(256) as u64;
    let as_buf_size = (sz_resp.acceleration_structure_size + 4095) & !4095;
    let scratch_buf_size = (sz_resp.build_scratch_size + scratch_align + 4095) & !4095;

    let dl_mem = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 2);
    let as_buf = HeliosHandle::pack(HandleType::Buffer, 1, 1, 2);
    let scratch_buf = HeliosHandle::pack(HandleType::Buffer, 1, 1, 3);

    w.clear();
    AllocateMemoryReq {
        memory_handle: dl_mem,
        allocation_size: as_buf_size + scratch_buf_size + 65536,
        memory_type_index: 0,
        allocate_flags: vk::MemoryAllocateFlags::DEVICE_ADDRESS.as_raw(),
        dedicated_image: HeliosHandle::NULL,
        dedicated_buffer: HeliosHandle::NULL,
    }
    .encode(&mut w);
    call_ok(&mut dev, op::OP_VK_ALLOCATE_MEMORY, w.as_slice());

    w.clear();
    CreateBufferReq {
        buffer_handle: as_buf,
        flags: 0,
        size: as_buf_size,
        usage: (vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .as_raw(),
        usage2: 0,
        sharing_mode: vk::SharingMode::EXCLUSIVE.as_raw() as u32,
        queue_family_indices: vec![],
    }
    .encode(&mut w);
    call_ok(&mut dev, op::OP_VK_CREATE_BUFFER, w.as_slice());

    w.clear();
    CreateBufferReq {
        buffer_handle: scratch_buf,
        flags: 0,
        size: scratch_buf_size,
        usage: (vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .as_raw(),
        usage2: 0,
        sharing_mode: vk::SharingMode::EXCLUSIVE.as_raw() as u32,
        queue_family_indices: vec![],
    }
    .encode(&mut w);
    call_ok(&mut dev, op::OP_VK_CREATE_BUFFER, w.as_slice());

    let scratch_mem_offset = (as_buf_size + 4095) & !4095;
    w.clear();
    BindMemoryBatchReq {
        binds: vec![
            BindMemoryEntry {
                resource_handle: as_buf,
                memory_handle: dl_mem,
                memory_offset: 0,
            },
            BindMemoryEntry {
                resource_handle: scratch_buf,
                memory_handle: dl_mem,
                memory_offset: scratch_mem_offset,
            },
        ],
    }
    .encode(&mut w)
    .unwrap();
    call_ok(&mut dev, op::OP_VK_BIND_BUFFER_MEMORY2, w.as_slice());

    w.clear();
    GetBufferDeviceAddressReq {
        buffer_handle: scratch_buf,
    }
    .encode(&mut w);
    let sc_bytes = call_ok(&mut dev, op::OP_VK_GET_BUFFER_DEVICE_ADDRESS, w.as_slice());
    let raw_scratch_bda = GetBufferDeviceAddressResp::decode(&mut BinReader::new(&sc_bytes))
        .unwrap()
        .device_address;
    assert_ne!(raw_scratch_bda, 0);
    let aligned_scratch_bda = (raw_scratch_bda + scratch_align - 1) & !(scratch_align - 1);

    // 4. Create BLAS via OP_VK_CREATE_AS and verify device address match.
    let blas_h = HeliosHandle::pack(HandleType::AccelerationStructure, 1, 1, 1);
    w.clear();
    CreateAsReq {
        as_handle: blas_h,
        create_flags: 0,
        buffer_handle: as_buf,
        offset: 0,
        size: sz_resp.acceleration_structure_size,
        as_type: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL.as_raw(),
        device_address: 0,
    }
    .encode(&mut w);
    let cas_bytes = call_ok(&mut dev, op::OP_VK_CREATE_AS, w.as_slice());
    let cas_resp = CreateAsResp::decode(&mut BinReader::new(&cas_bytes)).unwrap();
    assert_eq!(cas_resp.vk_result, 0);
    assert_ne!(cas_resp.device_address, 0);

    w.clear();
    GetAsDeviceAddressReq { as_handle: blas_h }.encode(&mut w);
    let addr_bytes = call_ok(&mut dev, op::OP_VK_GET_AS_DEVICE_ADDRESS, w.as_slice());
    let addr_resp = GetAsDeviceAddressResp::decode(&mut BinReader::new(&addr_bytes)).unwrap();
    assert_eq!(addr_resp.vk_result, 0);
    assert_eq!(addr_resp.device_address, cas_resp.device_address);

    // 5. Verify GetDeviceAccelerationStructureCompatibility returns INCOMPATIBLE for bogus UUID.
    w.clear();
    GetDeviceAsCompatibilityReq {
        version_data: [0xEE; 32],
    }
    .encode(&mut w);
    let compat_bytes = call_ok(
        &mut dev,
        op::OP_VK_GET_DEVICE_AS_COMPATIBILITY,
        w.as_slice(),
    );
    let compat_resp =
        GetDeviceAsCompatibilityResp::decode(&mut BinReader::new(&compat_bytes)).unwrap();
    assert_eq!(compat_resp.vk_result, 0);
    assert_eq!(
        compat_resp.compatibility,
        vk::AccelerationStructureCompatibilityKHR::INCOMPATIBLE.as_raw()
    );

    // 6. Bind the BLAS into an ACCELERATION_STRUCTURE_KHR descriptor set.
    let dsl_h = HeliosHandle::pack(HandleType::DescriptorSetLayout, 1, 1, 1);
    let dp_h = HeliosHandle::pack(HandleType::DescriptorPool, 1, 1, 1);
    let ds_h = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 1);
    w.clear();
    CreateDescriptorSetLayoutReq {
        layout_handle: dsl_h,
        flags: 0,
        bindings: vec![DescriptorSetLayoutBindingDesc {
            binding: 0,
            descriptor_type: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR.as_raw(),
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE.as_raw(),
            binding_flags: 0,
            immutable_samplers: vec![],
        }],
        mutable_descriptor_type_lists: vec![],
    }
    .encode(&mut w)
    .unwrap();
    call_ok(&mut dev, op::OP_VK_CREATE_DESC_SET_LAYOUT, w.as_slice());

    w.clear();
    CreateDescriptorPoolReq {
        pool_handle: dp_h,
        flags: 0,
        max_sets: 2,
        pool_sizes: vec![DescriptorPoolSizeDesc {
            descriptor_type: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR.as_raw(),
            descriptor_count: 2,
        }],
        mutable_descriptor_type_lists: vec![],
    }
    .encode(&mut w)
    .unwrap();
    call_ok(&mut dev, op::OP_VK_CREATE_DESC_POOL, w.as_slice());

    w.clear();
    AllocateDescriptorSetsReq {
        pool_handle: dp_h,
        set_handles: vec![ds_h],
        set_layouts: vec![dsl_h],
        variable_descriptor_counts: vec![],
    }
    .encode(&mut w)
    .unwrap();
    call_ok(&mut dev, op::OP_VK_ALLOCATE_DESC_SETS, w.as_slice());

    w.clear();
    UpdateDescriptorSetsReq {
        writes: vec![WriteDescriptorSetDesc {
            dst_set: ds_h,
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR.as_raw(),
            image_infos: vec![],
            buffer_infos: vec![],
            texel_buffer_views: vec![],
            inline_uniform_block: vec![],
            acceleration_structures: vec![blas_h],
        }],
        copies: vec![],
    }
    .encode(&mut w)
    .unwrap();
    call_ok(&mut dev, op::OP_VK_UPDATE_DESC_SETS, w.as_slice());

    // 7. Create compacted-size query pool, record HCMD BUILD_AS + barrier + WRITE_AS_PROPERTIES, submit!
    let qp_h = HeliosHandle::pack(HandleType::QueryPool, 1, 1, 1);
    w.clear();
    CreateQueryPoolReq {
        query_pool_handle: qp_h,
        flags: 0,
        query_type: vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR.as_raw(),
        query_count: 1,
        pipeline_statistics: 0,
    }
    .encode(&mut w);
    call_ok(&mut dev, op::OP_VK_CREATE_QUERY_POOL, w.as_slice());

    let mut cw = CmdStreamWriter::new(0);
    cw.push_pod(
        cmd_op::RESET_QUERY_POOL,
        0,
        &helios_proto::cmd_stream::CmdResetQueryPoolArgs {
            query_pool: qp_h,
            first_query: 0,
            query_count: 1,
        },
    );
    let build_info = CmdBuildAsInfoPod {
        ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL.as_raw(),
        flags: (vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
            | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION)
            .as_raw(),
        mode: vk::BuildAccelerationStructureModeKHR::BUILD.as_raw(),
        geometry_count: 1,
        src_as: HeliosHandle::NULL,
        dst_as: blas_h,
        scratch_data_addr: aligned_scratch_bda,
        first_geometry: 0,
        _pad: 0,
    };
    let build_geom = CmdAsGeometryPod {
        geometry_type: tri_geom.geometry_type,
        flags: tri_geom.flags,
        addr0: tri_geom.addr0,
        addr1: tri_geom.addr1,
        addr2: tri_geom.addr2,
        stride: tri_geom.stride,
        format_or_aop: tri_geom.format_or_aop,
        max_vertex: tri_geom.max_vertex,
        index_type: tri_geom.index_type,
        _pad: 0,
    };
    let build_range = CmdAsBuildRangePod {
        primitive_count: 1,
        primitive_offset: 0,
        first_vertex: 0,
        transform_offset: 0,
    };
    cw.push_record_with(cmd_op::BUILD_AS, 0, |rb| {
        rb.write_pod(&CmdBuildAsHeader {
            info_count: 1,
            total_geometries: 1,
            _pad: 0,
        });
        rb.write_pod_slice(&[build_info]);
        rb.write_pod_slice(&[build_geom]);
        rb.write_pod_slice(&[build_range]);
    });
    cw.push_record_with(cmd_op::PIPELINE_BARRIER2, 0, |rb| {
        rb.write_pod_slice(&[CmdMemoryBarrier2Pod {
            src_stage_mask: vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw(),
            src_access_mask: vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw(),
            dst_stage_mask: vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw(),
            dst_access_mask: vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw(),
        }]);
        rb.write_pod_slice::<helios_proto::cmd_stream::CmdBufferBarrier2Pod>(&[]);
        rb.write_pod_slice::<helios_proto::cmd_stream::CmdImageBarrier2Pod>(&[]);
    });
    cw.push_record_with(cmd_op::WRITE_AS_PROPERTIES, 0, |rb| {
        rb.write_pod(&CmdWriteAsPropertiesHeader {
            query_pool: qp_h,
            query_type: vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR.as_raw(),
            first_query: 0,
        });
        rb.write_pod_slice(&[blas_h]);
    });
    let hcmd = cw.finish().to_vec();

    w.clear();
    QueueSubmit2Req {
        queue_family_index: dev.primary_queue_family(),
        queue_index: 0,
        fence_handle: HeliosHandle::NULL,
        fence_signal_epoch: 0,
        wait_semaphores: vec![],
        signal_semaphores: vec![],
        cmd_streams: vec![hcmd],
    }
    .encode(&mut w)
    .unwrap();
    call_ok(&mut dev, op::OP_VK_QUEUE_SUBMIT2, w.as_slice());
    call_ok(&mut dev, op::OP_VK_DEVICE_WAIT_IDLE, &[]);

    w.clear();
    GetQueryPoolResultsReq {
        query_pool_handle: qp_h,
        first_query: 0,
        query_count: 1,
        data_size: 8,
        stride: 8,
        flags: (vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).as_raw(),
    }
    .encode(&mut w);
    let qr_bytes = call_ok(&mut dev, op::OP_VK_GET_QUERY_POOL_RESULTS, w.as_slice());
    let qr_resp = GetQueryPoolResultsResp::decode(&mut BinReader::new(&qr_bytes)).unwrap();
    assert_eq!(qr_resp.vk_result, 0);
    assert_eq!(qr_resp.data.len(), 8);
    let compacted_size = u64::from_le_bytes(qr_resp.data[..8].try_into().unwrap());
    assert!(
        compacted_size > 0 && compacted_size <= sz_resp.acceleration_structure_size,
        "unexpected compacted BLAS size {compacted_size} (built size {})",
        sz_resp.acceleration_structure_size
    );

    // 8. Leave `blas_h` live to exercise Stage 14b deterministic teardown BEFORE Stage 17 Buffers!
    dev.destroy(None);
}
