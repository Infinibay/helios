//! Unit tests for Vulkan Ray Tracing protocol codecs.

use super::*;
use crate::handle::HeliosHandle;

#[test]
fn ray_tracing_snapshot_roundtrip() {
    let snap = RayTracingSnapshot {
        supports_deferred_host_operations: true,
        supports_acceleration_structure: true,
        supports_ray_query: true,
        supports_pipeline_library: true,
        supports_ray_tracing_pipeline: true,
        supports_ray_tracing_maintenance1: true,
        supports_ray_tracing_position_fetch: true,
        supports_pipeline_library_group_handles: true,
        feat_acceleration_structure: true,
        feat_as_capture_replay: true,
        feat_as_indirect_build: true,
        feat_as_host_commands: false,
        feat_descriptor_binding_as_update_after_bind: true,
        feat_ray_query: true,
        feat_ray_tracing_pipeline: true,
        feat_rt_shader_group_handle_capture_replay: true,
        feat_rt_shader_group_handle_capture_replay_mixed: false,
        feat_rt_trace_rays_indirect: true,
        feat_ray_traversal_primitive_culling: true,
        feat_ray_tracing_maintenance1: true,
        feat_ray_tracing_pipeline_trace_rays_indirect2: true,
        feat_ray_tracing_position_fetch: true,
        feat_pipeline_library_group_handles: true,
        max_geometry_count: 1 << 24,
        max_instance_count: 1 << 24,
        max_primitive_count: 1 << 29,
        max_per_stage_descriptor_acceleration_structures: 1_048_576,
        max_per_stage_descriptor_update_after_bind_acceleration_structures: 1_048_576,
        max_descriptor_set_acceleration_structures: 1_048_576,
        max_descriptor_set_update_after_bind_acceleration_structures: 1_048_576,
        min_acceleration_structure_scratch_offset_alignment: 128,
        shader_group_handle_size: 32,
        max_ray_recursion_depth: 31,
        max_shader_group_stride: 4096,
        shader_group_base_alignment: 64,
        shader_group_handle_capture_replay_size: 32,
        max_ray_dispatch_invocation_count: 1 << 30,
        shader_group_handle_alignment: 32,
        max_ray_hit_attribute_size: 32,
    };
    let mut w = BinWriter::new();
    snap.encode(&mut w);
    let mut r = BinReader::new(w.as_slice());
    let decoded = RayTracingSnapshot::decode(&mut r).expect("decode RayTracingSnapshot");
    r.ensure_eof().expect("eof");
    assert_eq!(decoded, snap);
}

#[test]
fn as_rpc_codecs_roundtrip() {
    let req = GetAsBuildSizesReq {
        build_type: 1,
        as_type: 1,
        flags: 0x5,
        mode: 0,
        geometries: vec![
            AsGeometryDesc {
                geometry_type: 0,
                flags: 1,
                addr0: 0x1000_0000,
                addr1: 0x2000_0000,
                addr2: 0x3000_0000,
                stride: 24,
                format_or_aop: 106,
                max_vertex: 1024,
                index_type: 1,
            },
            AsGeometryDesc {
                geometry_type: 2,
                flags: 0,
                addr0: 0x4000_0000,
                addr1: 0,
                addr2: 0,
                stride: 0,
                format_or_aop: 1,
                max_vertex: 0,
                index_type: 0,
            },
        ],
        max_primitive_counts: vec![512, 64],
    };
    let mut w = BinWriter::new();
    req.encode(&mut w).expect("encode GetAsBuildSizesReq");
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(GetAsBuildSizesReq::decode(&mut r).expect("decode"), req);
    r.ensure_eof().expect("eof");

    let resp = GetAsBuildSizesResp {
        vk_result: 0,
        acceleration_structure_size: 65536,
        update_scratch_size: 4096,
        build_scratch_size: 16384,
    };
    w.clear();
    resp.encode(&mut w);
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(GetAsBuildSizesResp::decode(&mut r).expect("decode"), resp);
    r.ensure_eof().expect("eof");

    let create_req = CreateAsReq {
        as_handle: HeliosHandle(0x1F01_0001_0000_0001),
        create_flags: 1,
        buffer_handle: HeliosHandle(0x0701_0001_0000_0002),
        offset: 256,
        size: 65536,
        as_type: 0,
        device_address: 0xDEAD_BEEF_0000,
    };
    w.clear();
    create_req.encode(&mut w);
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(CreateAsReq::decode(&mut r).expect("decode"), create_req);
    r.ensure_eof().expect("eof");

    let create_resp = CreateAsResp {
        vk_result: 0,
        device_address: 0x7F00_1234_0000,
    };
    w.clear();
    create_resp.encode(&mut w);
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(CreateAsResp::decode(&mut r).expect("decode"), create_resp);
    r.ensure_eof().expect("eof");

    let compat_req = GetDeviceAsCompatibilityReq {
        version_data: [0xAB; 32],
    };
    w.clear();
    compat_req.encode(&mut w);
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(
        GetDeviceAsCompatibilityReq::decode(&mut r).expect("decode"),
        compat_req
    );
    r.ensure_eof().expect("eof");
}

#[test]
fn rt_pipeline_rpc_codecs_roundtrip() {
    let req = CreateRayTracingPipelinesReq {
        pipeline_cache: HeliosHandle(0x1301_0001_0000_0001),
        pipelines: vec![RayTracingPipelineDesc {
            pipeline_handle: HeliosHandle(0x1201_0001_0000_0010),
            flags: 0x0000_0800,
            has_flags2: true,
            flags2: 0x0000_0000_0000_0800,
            stages: vec![RtShaderStageDesc {
                flags: 0,
                stage: 0x0000_0100, // RAYGEN_KHR
                module: HeliosHandle(0x0D01_0001_0000_0001),
                entry_name: "raygen_main".to_owned(),
                spec_map_entries: vec![RtSpecializationMapEntryDesc {
                    constant_id: 0,
                    offset: 0,
                    size: 4,
                }],
                spec_data: vec![1, 0, 0, 0],
                required_subgroup_size: 32,
            }],
            groups: vec![RtShaderGroupDesc {
                ty: 0,
                general_shader: 0,
                closest_hit_shader: u32::MAX,
                any_hit_shader: u32::MAX,
                intersection_shader: u32::MAX,
                capture_replay_handle: vec![0x55; 32],
            }],
            max_pipeline_ray_recursion_depth: 2,
            libraries: vec![HeliosHandle(0x1201_0001_0000_0005)],
            has_library_interface: true,
            max_pipeline_ray_payload_size: 64,
            max_pipeline_ray_hit_attribute_size: 8,
            dynamic_states: vec![1000347000], // RAY_TRACING_PIPELINE_STACK_SIZE_KHR
            layout: HeliosHandle(0x1101_0001_0000_0002),
        }],
    };
    let mut w = BinWriter::new();
    req.encode(&mut w)
        .expect("encode CreateRayTracingPipelinesReq");
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(
        CreateRayTracingPipelinesReq::decode(&mut r).expect("decode"),
        req
    );
    r.ensure_eof().expect("eof");

    let hreq = GetRtShaderGroupHandlesReq {
        pipeline_handle: HeliosHandle(0x1201_0001_0000_0010),
        first_group: 1,
        group_count: 4,
        data_size: 128,
    };
    w.clear();
    hreq.encode(&mut w);
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(
        GetRtShaderGroupHandlesReq::decode(&mut r).expect("decode"),
        hreq
    );
    r.ensure_eof().expect("eof");

    let hresp = GetRtShaderGroupHandlesResp {
        vk_result: 0,
        data: vec![0xCD; 128],
    };
    w.clear();
    hresp.encode(&mut w).expect("encode handles resp");
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(
        GetRtShaderGroupHandlesResp::decode(&mut r).expect("decode"),
        hresp
    );
    r.ensure_eof().expect("eof");

    let sreq = GetRtShaderGroupStackSizeReq {
        pipeline_handle: HeliosHandle(0x1201_0001_0000_0010),
        group: 2,
        group_shader: 1,
    };
    w.clear();
    sreq.encode(&mut w);
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(
        GetRtShaderGroupStackSizeReq::decode(&mut r).expect("decode"),
        sreq
    );
    r.ensure_eof().expect("eof");

    let sresp = GetRtShaderGroupStackSizeResp {
        vk_result: 0,
        stack_size: 512,
    };
    w.clear();
    sresp.encode(&mut w);
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(
        GetRtShaderGroupStackSizeResp::decode(&mut r).expect("decode"),
        sresp
    );
    r.ensure_eof().expect("eof");
}
