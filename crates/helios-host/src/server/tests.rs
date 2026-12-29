//! Unit tests for `helios-host::server` authentication, multi-context isolation, and listeners.

use super::*;
use helios_proto::vulkan::sign_auth_ticket;

#[test]
fn auth_manager_rejects_viewer_replayed_jti_and_bad_hmac() {
    let secret = b"helios-test-secret";
    let auth = AuthManager::new(Some(secret.to_vec()));
    let exp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + 300;
    let ticket = sign_auth_ticket(secret, "vm-1", "jti-unique-1", exp);

    // Viewer client MUST be strictly rejected even with a valid HMAC!
    let viewer_req = AuthHelloReq {
        client_kind: ClientKind::Viewer,
        protocol_version: HELIOS_PROTO_VERSION,
        vm_id: "vm-1".to_owned(),
        jti: "jti-unique-1".to_owned(),
        expires_unix_s: exp,
        ticket_hmac_hex: ticket.clone(),
        requested_features: FEAT_ALL_V1,
    };
    assert_eq!(
        auth.verify_hello(&viewer_req).unwrap_err().0,
        HeliosErrorCode::ViewerClientRejected
    );

    // Valid GpuGuest accepted once, then replay rejected!
    let guest_req = AuthHelloReq {
        client_kind: ClientKind::GpuGuest,
        ..viewer_req
    };
    assert!(auth.verify_hello(&guest_req).is_ok());
    assert_eq!(
        auth.verify_hello(&guest_req).unwrap_err().0,
        HeliosErrorCode::AuthRejected
    );

    // Tampered HMAC rejected!
    let bad_req = AuthHelloReq {
        jti: "jti-unique-2".to_owned(),
        ticket_hmac_hex: "00".repeat(32),
        ..guest_req
    };
    assert_eq!(
        auth.verify_hello(&bad_req).unwrap_err().0,
        HeliosErrorCode::AuthRejected
    );
}

#[test]
fn tcp_listener_refuses_non_loopback_without_tls() {
    let services = HostServices::new(HostConfig {
        cache_root: None,
        present_sock_path: None,
        ..HostConfig::default()
    })
    .expect("HostServices init");
    let stop = Arc::new(AtomicBool::new(false));
    let err = spawn_tcp_listener("0.0.0.0:19456", services, stop).unwrap_err();
    assert!(err.contains("refusing plaintext non-loopback"));
}

#[test]
fn hypervisor_bound_shm_auth_accepts_guest_without_secret_but_rejects_viewer_and_tcp_requires_hmac()
{
    let services = HostServices::new(HostConfig {
        auth_secret: Some(b"host-only-tokenkey".to_vec()),
        cache_root: None,
        present_sock_path: None,
        ..HostConfig::default()
    })
    .expect("HostServices init");

    let encode_hello = |kind: ClientKind| {
        let mut w = BinWriter::new();
        AuthHelloReq {
            client_kind: kind,
            protocol_version: HELIOS_PROTO_VERSION,
            vm_id: "vm-guest".to_owned(),
            jti: String::new(),
            expires_unix_s: 0,
            ticket_hmac_hex: String::new(),
            requested_features: FEAT_ALL_V1,
        }
        .encode(&mut w)
        .unwrap();
        w.into_vec()
    };

    // 1. Hypervisor-bound SHM session: rejects Viewer, accepts GpuGuest without TOKENKEY!
    let shm_sess = VmSession::new("vm-shm", Arc::clone(&services), None);
    shm_sess.set_shm_hypervisor_bound(true);

    let viewer_out = shm_sess.handle_packet(
        op::OP_CTRL_AUTH_HELLO,
        FLAG_SYNC_REPLY,
        1,
        0,
        &encode_hello(ClientKind::Viewer),
        None,
        None,
    );
    let (vflags, vbytes) = viewer_out.reply.unwrap();
    assert_ne!(vflags & FLAG_ERROR, 0);
    let vack = AuthAckResp::decode(&mut BinReader::new(&vbytes)).unwrap();
    assert!(!vack.accepted);
    assert_eq!(
        vack.error_code,
        HeliosErrorCode::ViewerClientRejected as u32
    );
    assert!(!shm_sess.is_authenticated());

    let guest_out = shm_sess.handle_packet(
        op::OP_CTRL_AUTH_HELLO,
        FLAG_SYNC_REPLY,
        2,
        0,
        &encode_hello(ClientKind::GpuGuest),
        None,
        None,
    );
    let (gflags, gbytes) = guest_out.reply.unwrap();
    assert_eq!(gflags & FLAG_ERROR, 0);
    let gack = AuthAckResp::decode(&mut BinReader::new(&gbytes)).unwrap();
    assert!(gack.accepted);
    assert!(shm_sess.is_authenticated());

    // 2. Non-SHM stream session (TCP/TLS/AF_VSOCK): STILL strictly rejects missing HMAC!
    let tcp_sess = VmSession::new("vm-tcp", Arc::clone(&services), None);
    let tcp_out = tcp_sess.handle_packet(
        op::OP_CTRL_AUTH_HELLO,
        FLAG_SYNC_REPLY,
        1,
        0,
        &encode_hello(ClientKind::GpuGuest),
        None,
        None,
    );
    let (tflags, tbytes) = tcp_out.reply.unwrap();
    assert_ne!(tflags & FLAG_ERROR, 0);
    let tack = AuthAckResp::decode(&mut BinReader::new(&tbytes)).unwrap();
    assert!(!tack.accepted);
    assert_eq!(tack.error_code, HeliosErrorCode::AuthRejected as u32);
    assert!(!tcp_sess.is_authenticated());
}

#[test]
fn multi_context_devices_do_not_clobber_each_other() {
    let services = HostServices::new(HostConfig {
        present_sock_path: None,
        ..HostConfig::default()
    })
    .expect("HostServices init");
    let sess = VmSession::new("vm-multi-app", Arc::clone(&services), None);
    sess.set_shm_hypervisor_bound(true);

    // Two independent guest processes both allocate `device_slot = 1` under distinct contexts.
    let mut w_ctx = BinWriter::new();
    CreateContextReq {
        app_name: "app1".to_owned(),
        api_version: ash::vk::API_VERSION_1_3,
    }
    .encode(&mut w_ctx)
    .unwrap();
    let (_, r1) = sess
        .handle_packet(
            op::OP_CTRL_CREATE_CONTEXT,
            FLAG_SYNC_REPLY,
            1,
            0,
            w_ctx.as_slice(),
            None,
            None,
        )
        .reply
        .unwrap();
    let ctx1 = CreateContextResp::decode(&mut BinReader::new(&r1))
        .unwrap()
        .context_id;
    let (_, r2) = sess
        .handle_packet(
            op::OP_CTRL_CREATE_CONTEXT,
            FLAG_SYNC_REPLY,
            2,
            0,
            w_ctx.as_slice(),
            None,
            None,
        )
        .reply
        .unwrap();
    let ctx2 = CreateContextResp::decode(&mut BinReader::new(&r2))
        .unwrap()
        .context_id;
    assert_ne!(ctx1, ctx2);

    let dev1_ctx = (ctx1 << 8) | 1;
    let dev2_ctx = (ctx2 << 8) | 1;
    let dev_handle =
        helios_proto::handle::HeliosHandle::pack(helios_proto::handle::HandleType::Device, 1, 1, 0);
    let mut w_dev = BinWriter::new();
    CreateDeviceReq {
        device_handle: dev_handle,
        physical_device_index: 0,
        enabled_extensions: Vec::new(),
        queue_families: vec![(0, 1)],
        request_bda: false,
    }
    .encode(&mut w_dev)
    .unwrap();

    let (f1, _) = sess
        .handle_packet_with_drr(
            op::OP_VK_CREATE_DEVICE,
            FLAG_SYNC_REPLY,
            3,
            0,
            dev1_ctx,
            w_dev.as_slice(),
            None,
            None,
            None,
        )
        .reply
        .unwrap();
    assert_eq!(f1 & FLAG_ERROR, 0);

    let (f2, _) = sess
        .handle_packet_with_drr(
            op::OP_VK_CREATE_DEVICE,
            FLAG_SYNC_REPLY,
            4,
            1,
            dev2_ctx,
            w_dev.as_slice(),
            None,
            None,
            None,
        )
        .reply
        .unwrap();
    assert_eq!(f2 & FLAG_ERROR, 0);
    assert_eq!(sess.device_count(), 2);

    // Cross-queue isolation: queue 0 CANNOT access or destroy queue 1's device, and
    // OP_CTRL_SHUTDOWN from a shared guest queue MUST be rejected!
    assert!(sess.resolve_target_key(dev2_ctx, 0).is_none());
    assert!(sess.resolve_target_key(dev1_ctx, 1).is_none());
    let (sf, _) = sess
        .handle_packet_with_drr(
            op::OP_CTRL_SHUTDOWN,
            FLAG_SYNC_REPLY,
            5,
            0,
            0,
            &[],
            None,
            None,
            None,
        )
        .reply
        .unwrap();
    assert_ne!(sf & FLAG_ERROR, 0);
    assert!(!sess.shutdown_requested());
    assert_eq!(sess.device_count(), 2);

    // Queue 0 attempting to destroy ctx2 MUST leave queue 1's VkDevice intact!
    let _ = sess.handle_packet_with_drr(
        op::OP_CTRL_DESTROY_CONTEXT,
        0,
        6,
        0,
        ctx2,
        &[],
        None,
        None,
        None,
    );
    assert_eq!(sess.device_count(), 2);

    // Destroying context 1 on its owning queue (0) MUST leave context 2's VkDevice intact!
    let _ = sess.handle_packet_with_drr(
        op::OP_CTRL_DESTROY_CONTEXT,
        0,
        7,
        0,
        ctx1,
        &[],
        None,
        None,
        None,
    );
    assert_eq!(sess.device_count(), 1);
    assert!(sess.resolve_target_key(dev1_ctx, 0).is_none());
    assert_eq!(
        sess.resolve_target_key(dev2_ctx, 1).map(|(k, _)| k),
        Some((dev2_ctx, 1))
    );
}

#[test]
fn multi_queue_client_shares_device_across_authenticated_queues_while_isolating_peers() {
    let Ok(services) = HostServices::new(HostConfig::default()) else {
        return;
    };
    let sess = VmSession::new("vm-multi-q", services, None);
    sess.set_shm_hypervisor_bound(true);

    let send_hello = |q: u16, jti: &str| {
        let mut w = BinWriter::new();
        AuthHelloReq {
            client_kind: ClientKind::GpuGuest,
            protocol_version: HELIOS_PROTO_VERSION,
            vm_id: "vm-multi-q".to_owned(),
            jti: jti.to_owned(),
            expires_unix_s: u64::MAX,
            ticket_hmac_hex: String::new(),
            requested_features: FEAT_ALL_V1,
        }
        .encode(&mut w)
        .unwrap();
        let (flags, _) = sess
            .handle_packet_with_drr(
                op::OP_CTRL_AUTH_HELLO,
                FLAG_SYNC_REPLY,
                1,
                q,
                0,
                w.as_slice(),
                None,
                None,
                None,
            )
            .reply
            .unwrap();
        assert_eq!(flags & FLAG_ERROR, 0);
    };

    // Client A leases queues 0 and 4; Client B leases queue 1.
    send_hello(0, "client-a-secret-nonce");
    send_hello(4, "client-a-secret-nonce");
    send_hello(1, "client-b-secret-nonce");

    let mut w_ctx = BinWriter::new();
    CreateContextReq {
        app_name: "blender".to_owned(),
        api_version: ash::vk::API_VERSION_1_3,
    }
    .encode(&mut w_ctx)
    .unwrap();
    let (_, r_a) = sess
        .handle_packet(
            op::OP_CTRL_CREATE_CONTEXT,
            FLAG_SYNC_REPLY,
            2,
            0,
            w_ctx.as_slice(),
            None,
            None,
        )
        .reply
        .unwrap();
    let ctx_a = CreateContextResp::decode(&mut BinReader::new(&r_a))
        .unwrap()
        .context_id;
    let (_, r_b) = sess
        .handle_packet(
            op::OP_CTRL_CREATE_CONTEXT,
            FLAG_SYNC_REPLY,
            2,
            1,
            w_ctx.as_slice(),
            None,
            None,
        )
        .reply
        .unwrap();
    let ctx_b = CreateContextResp::decode(&mut BinReader::new(&r_b))
        .unwrap()
        .context_id;

    let dev_a_ctx = (ctx_a << 8) | 1;
    let dev_b_ctx = (ctx_b << 8) | 1;
    let dev_handle =
        helios_proto::handle::HeliosHandle::pack(helios_proto::handle::HandleType::Device, 1, 1, 0);
    let mut w_dev = BinWriter::new();
    CreateDeviceReq {
        device_handle: dev_handle,
        physical_device_index: 0,
        enabled_extensions: Vec::new(),
        queue_families: vec![(0, 1)],
        request_bda: false,
    }
    .encode(&mut w_dev)
    .unwrap();

    let (fa, _) = sess
        .handle_packet_with_drr(
            op::OP_VK_CREATE_DEVICE,
            FLAG_SYNC_REPLY,
            3,
            0,
            dev_a_ctx,
            w_dev.as_slice(),
            None,
            None,
            None,
        )
        .reply
        .unwrap();
    assert_eq!(fa & FLAG_ERROR, 0);

    let (fb, _) = sess
        .handle_packet_with_drr(
            op::OP_VK_CREATE_DEVICE,
            FLAG_SYNC_REPLY,
            3,
            1,
            dev_b_ctx,
            w_dev.as_slice(),
            None,
            None,
            None,
        )
        .reply
        .unwrap();
    assert_eq!(fb & FLAG_ERROR, 0);

    // Client A's sibling queue 4 CAN access dev_a, while Client B (queue 1) CANNOT!
    assert_eq!(
        sess.resolve_target_key(dev_a_ctx, 4).map(|(k, _)| k),
        Some((dev_a_ctx, 1))
    );
    assert!(sess.resolve_target_key(dev_a_ctx, 1).is_none());
    assert!(sess.resolve_target_key(dev_b_ctx, 0).is_none());
    assert!(sess.resolve_target_key(dev_b_ctx, 4).is_none());

    // New Client C taking over queue 0 reclaims Client A's device without harming Client B.
    send_hello(0, "client-c-secret-nonce");
    assert!(sess.resolve_target_key(dev_a_ctx, 0).is_none());
    assert!(sess.resolve_target_key(dev_a_ctx, 4).is_none());
    assert_eq!(
        sess.resolve_target_key(dev_b_ctx, 1).map(|(k, _)| k),
        Some((dev_b_ctx, 1))
    );
}

#[test]
fn vm_session_uses_per_vm_gpu_index_and_snapshot_propagates_eds3_and_pcc() {
    use helios_proto::vulkan::f13_bit;

    let services = HostServices::new(HostConfig {
        cache_root: None,
        present_sock_path: None,
        ..HostConfig::default()
    })
    .expect("HostServices init");
    let gpu_count = services.vk_instance.gpus().len() as u32;
    let target_gpu = gpu_count.saturating_sub(1);
    services
        .vm_gpu_map
        .lock()
        .insert("vm-per-gpu".to_owned(), target_gpu);

    let sess = VmSession::new("vm-per-gpu", Arc::clone(&services), None);
    assert_eq!(sess.gpu_index(), target_gpu);

    let mut w_ctx = BinWriter::new();
    CreateContextReq {
        app_name: "per-vm-gpu-test".to_owned(),
        api_version: ash::vk::API_VERSION_1_3,
    }
    .encode(&mut w_ctx)
    .unwrap();
    let (flags, resp_bytes) = sess
        .handle_packet(
            op::OP_CTRL_CREATE_CONTEXT,
            FLAG_SYNC_REPLY,
            1,
            0,
            w_ctx.as_slice(),
            None,
            None,
        )
        .reply
        .unwrap();
    assert_eq!(flags & FLAG_ERROR, 0);
    let resp = CreateContextResp::decode(&mut BinReader::new(&resp_bytes)).unwrap();
    let host_gpu = services.vk_instance.select_gpu(target_gpu);
    assert_eq!(
        resp.snapshot.dynamic_primitive_topology_unrestricted,
        host_gpu.dynamic_primitive_topology_unrestricted
    );
    // 4-type guest memory layout invariant: Type 3 is always Heap 2 fallback.
    assert_eq!(resp.snapshot.memory_types.len(), 4);
    assert_eq!(resp.snapshot.memory_types[3].heap_index, 2);
    // pipelineCreationCacheControl must be advertised as false for async pipeline creation.
    assert_eq!(
        resp.snapshot.features13_bits & f13_bit::PIPELINE_CREATION_CACHE_CONTROL,
        0
    );
}
