use super::*;

#[test]
fn live_http_control_api_health_gpus_register_and_delete() {
    let services = HostServices::new(HostConfig {
        cache_root: None,
        present_sock_path: None,
        auth_secret: Some(b"control-api-secret".to_vec()),
        ..HostConfig::default()
    })
    .expect("HostServices init");
    let registry = Arc::new(VmRegistry::new());
    let stop = Arc::new(AtomicBool::new(false));
    let _guard = StopGuard(Arc::clone(&stop));

    let (addr, server_thread) = spawn_control_api_server(
        "127.0.0.1:0",
        Arc::clone(&services),
        Arc::clone(&registry),
        Arc::clone(&stop),
    )
    .expect("spawn control API");

    let http_call = |method: &str,
                     path: &str,
                     secret: Option<&str>,
                     body: Option<&str>|
     -> (u16, String) {
        let mut s = TcpStream::connect(addr).expect("connect control API");
        let body_bytes = body.unwrap_or("").as_bytes();
        let secret_line = secret
            .map(|v| format!("X-Helios-Secret: {v}\r\n"))
            .unwrap_or_default();
        let req = format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{secret_line}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body_bytes.len()
            );
        s.write_all(req.as_bytes()).unwrap();
        if !body_bytes.is_empty() {
            s.write_all(body_bytes).unwrap();
        }
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let status: u16 = resp
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        let json = resp
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_owned())
            .unwrap_or_default();
        (status, json)
    };

    // GET /v1/health stays unauthenticated for Docker HEALTHCHECK.
    let (st, health) = http_call("GET", "/v1/health", None, None);
    assert_eq!(st, 200);
    assert!(health.contains("\"status\":\"ok\""));

    let (st, gpus) = http_call("GET", "/v1/gpus", None, None);
    assert_eq!(st, 200);
    assert!(gpus.contains("device_name"));

    let shm_path =
        std::env::temp_dir().join(format!("helios-ctrl-test-{}.shm", std::process::id()));
    let _ = std::fs::remove_file(&shm_path);
    let reg_body = serde_json::json!({
        "shm_path": shm_path.display().to_string(),
        "shm_size_mib": 64,
        "vsock_cid": 42,
        "vram_soft_mb": 1024,
        "vram_hard_mb": 2048,
        "queues": 1
    })
    .to_string();

    // Mutating endpoints MUST reject missing or invalid X-Helios-Secret with 401!
    let (st, _) = http_call("POST", "/v1/vms/ctrl-vm-1/register", None, Some(&reg_body));
    assert_eq!(st, 401);
    let (st, _) = http_call(
        "POST",
        "/v1/vms/ctrl-vm-1/register",
        Some("wrong"),
        Some(&reg_body),
    );
    assert_eq!(st, 401);

    let (st, reg_resp) = http_call(
        "POST",
        "/v1/vms/ctrl-vm-1/register",
        Some("control-api-secret"),
        Some(&reg_body),
    );
    assert_eq!(st, 200, "register failed: {reg_resp}");
    assert!(shm_path.exists());

    let (st, vms) = http_call("GET", "/v1/vms", None, None);
    assert_eq!(st, 200);
    assert!(vms.contains("ctrl-vm-1"));

    let (st, pol) = http_call(
        "POST",
        "/v1/vms/ctrl-vm-1/vram-policy",
        Some("control-api-secret"),
        Some(r#"{"vram_soft_mb":512,"vram_hard_mb":1536}"#),
    );
    assert_eq!(st, 200, "vram-policy failed: {pol}");
    assert!(pol.contains("\"status\":\"updated\""));

    let (st, del) = http_call(
        "DELETE",
        "/v1/vms/ctrl-vm-1",
        Some("control-api-secret"),
        None,
    );
    assert_eq!(st, 200, "delete failed: {del}");
    assert!(del.contains("\"status\":\"deleted\""));

    stop.store(true, Ordering::Release);
    server_thread.join().unwrap();
    let _ = std::fs::remove_file(&shm_path);
}

#[test]
fn live_cuda_dispatcher_vram_ledger_accounting() {
    let ledger = Arc::new(HeliosVramLedger::new(8 * 1024 * 1024 * 1024));
    ledger.register_vm("cuda-vm", 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024);
    let cuda = CudaSessionDispatcher::new("cuda-vm".to_owned(), Arc::clone(&ledger));

    let call = |cuda: &CudaSessionDispatcher, req: CudaRpcReq| -> CudaRpcResp {
        let op = req.opcode();
        let mut w = BinWriter::new();
        req.encode(&mut w).unwrap();
        let out = cuda.dispatch(op, 0, &w.into_vec(), None);
        CudaRpcResp::decode(&mut BinReader::new(&out.reply_payload)).unwrap()
    };

    let init_resp = call(&cuda, CudaRpcReq::Init { flags: 0 });
    if !CudaSessionDispatcher::is_driver_available() {
        assert_eq!(
            init_resp,
            CudaRpcResp::Status {
                cu_result: CUDA_ERROR_NO_DEVICE
            }
        );
        return;
    }
    assert_eq!(
        init_resp,
        CudaRpcResp::Status {
            cu_result: CUDA_SUCCESS
        }
    );

    let CudaRpcResp::I32 {
        cu_result,
        value: count,
    } = call(&cuda, CudaRpcReq::DeviceGetCount)
    else {
        panic!("expected I32 response");
    };
    assert_eq!(cu_result, CUDA_SUCCESS);
    if count <= 0 {
        return;
    }

    let CudaRpcResp::U64 {
        cu_result,
        value: ctx_id,
    } = call(
        &cuda,
        CudaRpcReq::CtxCreate {
            ordinal: 0,
            flags: 0,
        },
    )
    else {
        panic!("expected U64 ctx_id");
    };
    assert_eq!(cu_result, CUDA_SUCCESS);

    // Allocate 1 MiB -> verify unified HeliosVramLedger immediately accounts 1 MiB!
    let alloc_bytes = 1024 * 1024u64;
    let CudaRpcResp::U64 {
        cu_result,
        value: dptr,
    } = call(
        &cuda,
        CudaRpcReq::MemAlloc {
            ctx_id,
            byte_size: alloc_bytes,
        },
    )
    else {
        panic!("expected U64 dptr");
    };
    assert_eq!(cu_result, CUDA_SUCCESS);
    assert_eq!(ledger.snapshot("cuda-vm").unwrap().used_bytes, alloc_bytes);

    // Round-trip HtoD -> DtoH and verify data integrity!
    let payload = vec![0xA5u8; 4096];
    assert_eq!(
        call(
            &cuda,
            CudaRpcReq::MemcpyHtoD {
                ctx_id,
                dst_dptr: dptr,
                data: payload.clone(),
            }
        ),
        CudaRpcResp::Status {
            cu_result: CUDA_SUCCESS
        }
    );
    let CudaRpcResp::Data { cu_result, data } = call(
        &cuda,
        CudaRpcReq::MemcpyDtoH {
            ctx_id,
            src_dptr: dptr,
            byte_size: 4096,
        },
    ) else {
        panic!("expected Data response");
    };
    assert_eq!(cu_result, CUDA_SUCCESS);
    assert_eq!(data, payload);

    // Free -> verify HeliosVramLedger drops back to 0!
    assert_eq!(
        call(&cuda, CudaRpcReq::MemFree { ctx_id, dptr }),
        CudaRpcResp::Status {
            cu_result: CUDA_SUCCESS
        }
    );
    assert_eq!(ledger.snapshot("cuda-vm").unwrap().used_bytes, 0);
    assert_eq!(
        call(&cuda, CudaRpcReq::CtxDestroy { ctx_id }),
        CudaRpcResp::Status {
            cu_result: CUDA_SUCCESS
        }
    );
}

#[test]
fn live_gpu_wave1_capabilities_format_props3_sparse_vrs_and_mesh() {
    let vk_inst = Arc::new(HostVulkanInstance::new().expect("Vulkan host"));
    let gpu = vk_inst.select_gpu(0);
    let snap = gpu.build_guest_snapshot(
        vk_inst.instance(),
        4 * 1024 * 1024 * 1024,
        64 * 1024 * 1024,
        true,
        true,
        SandboxMode::ProcessPerVm,
        false,
    );

    // 1. Snapshot binary roundtrip preserves all Wave 1 fields, 64-bit FormatProperties3, and core feature bitmasks.
    let mut w = BinWriter::new();
    snap.encode(&mut w).expect("encode PhysicalDeviceSnapshot");
    let decoded =
        helios_proto::vulkan::PhysicalDeviceSnapshot::decode(&mut BinReader::new(w.as_slice()))
            .expect("decode PhysicalDeviceSnapshot");
    assert_eq!(decoded, snap);
    assert!(decoded.has_core_feature_bits);

    // 2. Verify 64-bit FormatProperties3 upper bits (> 31) are preserved (e.g., STORAGE_READ/WRITE_WITHOUT_FORMAT).
    let has_upper_fp3_bits = decoded.format_properties.iter().any(|fp| {
        (fp.optimal_tiling_features >> 32) != 0
            || (fp.linear_tiling_features >> 32) != 0
            || (fp.buffer_features >> 32) != 0
    });
    assert!(
        has_upper_fp3_bits,
        "expected non-zero 64-bit FormatProperties3 upper bits on Vulkan 1.3 GPU"
    );

    // 3. Verify Heap 2 host-visible staging heap default >= 4 GiB.
    assert!(decoded.memory_heaps.len() >= 3);
    assert!(
        decoded.memory_heaps[2].size >= 4 * 1024 * 1024 * 1024,
        "expected Heap 2 >= 4 GiB, got {}",
        decoded.memory_heaps[2].size
    );

    // 4. Verify real sparse buffer/image queries & `vkQueueBindSparse` when host supports sparseBinding.
    let sparse_supported =
        (decoded.features10_bits & helios_proto::vulkan::f10_bit::SPARSE_BINDING) != 0;
    if sparse_supported {
        let vram_ledger = Arc::new(HeliosVramLedger::new(gpu.device_local_vram_bytes));
        vram_ledger.register_vm("wave1-sparse", 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024);
        let scheduler = Arc::new(DrrScheduler::new(DEFAULT_QUANTUM_NS));
        scheduler.register_vm("wave1-sparse", 1);
        let spirv_cas = Arc::new(SpirvCas::new(4 * 1024 * 1024));
        let pipeline_cas = Arc::new(PipelineCas::new(
            &partition_for_caps(gpu),
            None,
            4 * 1024 * 1024,
        ));
        let mut dev = VmVkDevice::new(
            "wave1-sparse",
            1,
            Arc::clone(&vk_inst),
            0,
            SandboxMode::ProcessPerVm,
            false,
            false,
            Arc::clone(&vram_ledger),
            Arc::clone(&scheduler),
            Arc::clone(&spirv_cas),
            Arc::clone(&pipeline_cas),
            PresentIpcClient::connect_optional(None),
            None,
        )
        .expect("VmVkDevice creation");

        // Create SPARSE_BINDING buffer -> must materialize eagerly on host and report sparse mem reqs!
        let sbuf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 0);
        let mut w = BinWriter::new();
        CreateBufferReq {
            buffer_handle: sbuf_h,
            flags: vk::BufferCreateFlags::SPARSE_BINDING.as_raw(),
            size: 128 * 1024,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER.as_raw(),
            usage2: 0,
            sharing_mode: 0,
            queue_family_indices: Vec::new(),
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_BUFFER,
                FLAG_SYNC_REPLY,
                1,
                0,
                &w.into_vec(),
                None,
                None,
            )
            .reply
            .unwrap()
            .0,
            0
        );
        let mut w = BinWriter::new();
        helios_proto::vulkan::DestroyHandleReq { handle: sbuf_h }.encode(&mut w);
        let req_out = dev.dispatch_packet(
            op::OP_VK_GET_BUFFER_MEM_REQS,
            FLAG_SYNC_REPLY,
            2,
            0,
            &w.into_vec(),
            None,
            None,
        );
        let reqs = helios_proto::vulkan::MemoryRequirementsResp::decode(&mut BinReader::new(
            &req_out.reply.unwrap().1,
        ))
        .unwrap();
        assert!(reqs.size >= 128 * 1024 && reqs.alignment > 0);

        // Allocate DEVICE_LOCAL backing page and bind via `OP_VK_QUEUE_BIND_SPARSE` + fence!
        let mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        let mut w = BinWriter::new();
        AllocateMemoryReq {
            memory_handle: mem_h,
            allocation_size: reqs.alignment.max(65536),
            memory_type_index: 1,
            allocate_flags: 0,
            dedicated_image: HeliosHandle::NULL,
            dedicated_buffer: HeliosHandle::NULL,
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_ALLOCATE_MEMORY,
                FLAG_SYNC_REPLY,
                3,
                0,
                &w.into_vec(),
                None,
                None,
            )
            .reply
            .unwrap()
            .0,
            0
        );
        let fence_h = HeliosHandle::pack(HandleType::Fence, 1, 1, 0);
        let mut w = BinWriter::new();
        CreateFenceReq {
            fence_handle: fence_h,
            signaled: false,
            sync_slot_idx: u16::MAX,
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_FENCE,
                FLAG_SYNC_REPLY,
                4,
                0,
                &w.into_vec(),
                None,
                None,
            )
            .reply
            .unwrap()
            .0,
            0
        );

        let mut w = BinWriter::new();
        helios_proto::vulkan::QueueBindSparseReq {
            queue_family_index: dev.primary_queue_family(),
            queue_index: 0,
            fence_handle: fence_h,
            fence_signal_epoch: 1,
            batches: vec![helios_proto::vulkan::BindSparseBatchDesc {
                wait_semaphores: Vec::new(),
                signal_semaphores: Vec::new(),
                buffer_binds: vec![helios_proto::vulkan::SparseBufferMemoryBindInfoDesc {
                    buffer: sbuf_h,
                    binds: vec![helios_proto::vulkan::SparseMemoryBindDesc {
                        resource_offset: 0,
                        size: reqs.alignment.max(65536),
                        memory: mem_h,
                        memory_offset: 0,
                        flags: 0,
                    }],
                }],
                image_opaque_binds: Vec::new(),
                image_binds: Vec::new(),
            }],
        }
        .encode(&mut w)
        .unwrap();
        let bind_out = dev.dispatch_packet(
            op::OP_VK_QUEUE_BIND_SPARSE,
            FLAG_SYNC_REPLY,
            5,
            0,
            &w.into_vec(),
            None,
            None,
        );
        let vr = helios_proto::vulkan::VkResultResp::decode(&mut BinReader::new(
            &bind_out.reply.unwrap().1,
        ))
        .unwrap();
        assert_eq!(vr.vk_result, 0, "OP_VK_QUEUE_BIND_SPARSE failed");

        let mut w = BinWriter::new();
        WaitForFencesReq {
            fences: vec![fence_h],
            wait_all: true,
            timeout_ns: 2_000_000_000,
        }
        .encode(&mut w)
        .unwrap();
        let wait_out = dev.dispatch_packet(
            op::OP_VK_WAIT_FOR_FENCES,
            FLAG_SYNC_REPLY,
            6,
            0,
            &w.into_vec(),
            None,
            None,
        );
        let vr2 = helios_proto::vulkan::VkResultResp::decode(&mut BinReader::new(
            &wait_out.reply.unwrap().1,
        ))
        .unwrap();
        assert_eq!(vr2.vk_result, 0, "sparse bind fence did not signal");

        dev.destroy(None);
        drop(dev);
        assert_eq!(vram_ledger.unregister_vm("wave1-sparse"), 0);
    }

    // 5. Verify pre-probed Class A sparse image format properties & calibrateable time domains.
    assert!(
        !decoded.calibrateable_time_domains.is_empty(),
        "expected non-empty pre-probed calibrateable_time_domains"
    );
    if (decoded.features10_bits & helios_proto::vulkan::f10_bit::SPARSE_RESIDENCY_IMAGE2D) != 0 {
        assert!(
            !decoded.sparse_image_format_properties.is_empty(),
            "expected non-empty pre-probed sparse_image_format_properties"
        );
        let rgba2d = decoded
            .sparse_image_format_properties
            .iter()
            .find(|e| {
                e.format == vk::Format::R8G8B8A8_UNORM.as_raw()
                    && e.image_type == vk::ImageType::TYPE_2D.as_raw()
                    && e.samples == vk::SampleCountFlags::TYPE_1.as_raw()
            })
            .expect("expected R8G8B8A8_UNORM 2D 1x entry in pre-probed sparse table");
        let direct = unsafe {
            vk_inst
                .instance()
                .get_physical_device_sparse_image_format_properties(
                    gpu.physical_device,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageType::TYPE_2D,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageUsageFlags::SAMPLED,
                    vk::ImageTiling::OPTIMAL,
                )
        };
        assert_eq!(rgba2d.properties.len(), direct.len());
        assert_eq!(
            rgba2d.properties[0].image_granularity,
            [
                direct[0].image_granularity.width,
                direct[0].image_granularity.height,
                direct[0].image_granularity.depth,
            ]
        );
    }

    // 6. If host supports VRS or Mesh Shaders, verify probed properties are populated.
    if decoded.ext_features.pipeline_fragment_shading_rate {
        assert!(
            !decoded
                .fragment_shading_rate_properties
                .supported_rates
                .is_empty(),
            "expected non-empty supported fragment shading rates"
        );
    }
    if decoded.ext_features.mesh_shader {
        assert!(
            decoded.mesh_shader_properties.max_mesh_output_vertices > 0,
            "expected non-zero max_mesh_output_vertices"
        );
    }
}
