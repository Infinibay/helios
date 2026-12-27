//! Live GPU HPRS `DirectZeroCopy` end-to-end test: `Hybrid` export, single-shot `sem_fd`,
//! `RetirePoller` GPU-driven timeline retirement, `PRESENT_FLAG_DEMOTE_DESKTOP`, and `drain_semaphore`.

use super::*;
use helios_proto::present::{
    PresentAck, PresentSlot, RegisterSwapchainImage, SetCursorHeader, UnregisterSurface,
    WsiSetCursorReq, CURSOR_FLAG_VISIBLE, HELIOS_PRESENT_MAGIC, HPRS_MSG_PRESENT_ACK,
    HPRS_MSG_PRESENT_SLOT, HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE, HPRS_MSG_SET_CURSOR,
    HPRS_MSG_UNREGISTER_SURFACE, PRESENT_ACK_STATUS_OK, PRESENT_FLAG_DEMOTE_DESKTOP,
    REG_FLAG_HAS_DEVICE_UUID, REG_FLAG_HAS_TIMELINE_SEM,
};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

#[test]
fn live_gpu_hybrid_hprs_export_single_sem_fd_retire_poller_and_demote() {
    let Ok(vk_inst) = HostVulkanInstance::new() else {
        return;
    };
    let vk_inst = Arc::new(vk_inst);
    let best_gpu_idx = vk_inst.select_best_gpu_index();
    let gpu = vk_inst.select_gpu(best_gpu_idx);
    if !gpu.supports_external_memory_fd || !gpu.supports_external_semaphore_fd {
        return;
    }

    let sock_path = std::env::temp_dir().join(format!(
        "helios-hprs-test-{}-{}.sock",
        std::process::id(),
        crate::present::monotonic_ns()
    ));
    let _ = std::fs::remove_file(&sock_path);

    // Bind mock AF_UNIX SOCK_SEQPACKET HPRS server.
    let listen_fd = unsafe {
        let fd = libc::socket(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC, 0);
        assert!(fd >= 0);
        let owned = OwnedFd::from_raw_fd(fd);
        let mut addr: libc::sockaddr_un = core::mem::zeroed();
        addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
        for (i, &b) in sock_path.as_os_str().as_encoded_bytes().iter().enumerate() {
            addr.sun_path[i] = b as libc::c_char;
        }
        assert_eq!(
            libc::bind(
                owned.as_raw_fd(),
                (&addr as *const libc::sockaddr_un).cast(),
                core::mem::size_of::<libc::sockaddr_un>() as libc::socklen_t
            ),
            0
        );
        assert_eq!(libc::listen(owned.as_raw_fd(), 4), 0);
        owned
    };

    let (sem_fd_tx, sem_fd_rx) = std::sync::mpsc::channel::<OwnedFd>();
    let expected_uuid = gpu.device_uuid;
    let srv = std::thread::spawn(move || {
        let client_fd = unsafe {
            let fd = libc::accept4(
                listen_fd.as_raw_fd(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                libc::SOCK_CLOEXEC,
            );
            assert!(fd >= 0);
            OwnedFd::from_raw_fd(fd)
        };
        let recv_pkt = |fd: i32| -> (Vec<u8>, Vec<i32>) {
            let mut data = [0u8; 256];
            let mut iov = libc::iovec {
                iov_base: data.as_mut_ptr().cast(),
                iov_len: data.len(),
            };
            #[repr(C, align(8))]
            struct Cmsg([u8; 64]);
            let mut cbuf = Cmsg([0u8; 64]);
            let mut msg: libc::msghdr = unsafe { core::mem::zeroed() };
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;
            msg.msg_control = cbuf.0.as_mut_ptr().cast();
            msg.msg_controllen = cbuf.0.len() as _;
            let n = unsafe { libc::recvmsg(fd, &mut msg, 0) };
            assert!(n > 0, "recvmsg failed: {}", std::io::Error::last_os_error());
            let mut fds = Vec::new();
            unsafe {
                let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
                while !cmsg.is_null() {
                    if (*cmsg).cmsg_level == libc::SOL_SOCKET
                        && (*cmsg).cmsg_type == libc::SCM_RIGHTS
                    {
                        let fd_bytes = (*cmsg).cmsg_len as usize - libc::CMSG_LEN(0) as usize;
                        let count = fd_bytes / core::mem::size_of::<i32>();
                        let ptr = libc::CMSG_DATA(cmsg).cast::<i32>();
                        for i in 0..count {
                            fds.push(core::ptr::read_unaligned(ptr.add(i)));
                        }
                    }
                    cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
                }
            }
            (data[..n as usize].to_vec(), fds)
        };

        // 1. Expect 2 RegisterSwapchainImage packets: slot 0 with sem FD, slot 1 without sem FD.
        let (b0, fds0) = recv_pkt(client_fd.as_raw_fd());
        assert_eq!(
            b0.len(),
            168,
            "RegisterSwapchainImage wire size must be 168 B"
        );
        let reg0: RegisterSwapchainImage = bytemuck::pod_read_unaligned(&b0);
        assert_eq!(reg0.msg_type, HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE);
        assert_eq!(reg0.image_index, 0);
        assert_ne!(reg0.flags & REG_FLAG_HAS_TIMELINE_SEM, 0);
        assert_eq!(reg0.device_uuid, expected_uuid);
        if expected_uuid != [0u8; 16] {
            assert_ne!(reg0.flags & REG_FLAG_HAS_DEVICE_UUID, 0);
        }
        assert_eq!(fds0.len(), 2, "slot 0 must carry image_fd + sem_fd");
        unsafe { libc::close(fds0[0]) };
        // Keep `sem_fd` open so the main thread can verify `destroy_swapchain_entry` host-signals
        // the exported timeline semaphore to `>= 2` before `UnregisterSurface`!
        let _ = sem_fd_tx.send(unsafe { OwnedFd::from_raw_fd(fds0[1]) });

        let (b1, fds1) = recv_pkt(client_fd.as_raw_fd());
        assert_eq!(b1.len(), 168);
        let reg1: RegisterSwapchainImage = bytemuck::pod_read_unaligned(&b1);
        assert_eq!(reg1.msg_type, HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE);
        assert_eq!(reg1.image_index, 1);
        assert_eq!(reg1.flags & REG_FLAG_HAS_TIMELINE_SEM, 0);
        assert_eq!(reg1.device_uuid, expected_uuid);
        if expected_uuid != [0u8; 16] {
            assert_ne!(reg1.flags & REG_FLAG_HAS_DEVICE_UUID, 0);
        }
        assert_eq!(fds1.len(), 1, "slot 1 must carry ONLY image_fd");
        for fd in fds1 {
            unsafe { libc::close(fd) };
        }

        // 2. Expect DirectZeroCopy PresentSlot (wait=1, signal=2); ACK without signaling GPU sem!
        let (p0, _) = recv_pkt(client_fd.as_raw_fd());
        let slot0: PresentSlot = bytemuck::pod_read_unaligned(&p0);
        assert_eq!(slot0.msg_type, HPRS_MSG_PRESENT_SLOT);
        assert_eq!(
            (slot0.wait_timeline_value, slot0.signal_timeline_value),
            (1, 2)
        );
        assert_eq!(slot0.present_id, 101);
        let ack0 = PresentAck {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_PRESENT_ACK,
            status: PRESENT_ACK_STATUS_OK,
            surface_id: slot0.surface_id,
            image_index: slot0.image_index,
            encoder_queue_depth: 0,
            present_id: slot0.present_id,
            encode_complete_ns: 1_797_000_000_000_000_000, // host Unix epoch (must NOT clamp encode_us!)
            target_refresh_mhz: 120_000,
            reserved: 0,
        };
        let raw_ack = bytemuck::bytes_of(&ack0);
        assert_eq!(
            unsafe {
                libc::send(
                    client_fd.as_raw_fd(),
                    raw_ack.as_ptr().cast(),
                    raw_ack.len(),
                    0,
                )
            },
            raw_ack.len() as isize
        );

        // 2b. Expect HPRS_MSG_SET_CURSOR visible (4x4 RGBA8) + hidden updates during DirectZeroCopy.
        let (c0, _) = recv_pkt(client_fd.as_raw_fd());
        assert_eq!(c0.len(), core::mem::size_of::<SetCursorHeader>() + 4 * 4 * 4);
        let ch0: SetCursorHeader =
            bytemuck::pod_read_unaligned(&c0[..core::mem::size_of::<SetCursorHeader>()]);
        assert_eq!(ch0.msg_type, HPRS_MSG_SET_CURSOR);
        assert_ne!(ch0.flags & CURSOR_FLAG_VISIBLE, 0);
        assert_eq!(ch0.surface_id, reg0.surface_id);
        assert_eq!((ch0.width, ch0.height, ch0.hotspot_x, ch0.hotspot_y), (4, 4, 1, 2));
        assert_eq!(&c0[core::mem::size_of::<SetCursorHeader>()..][..4], &[0x11, 0x22, 0x33, 0xFF]);

        let (c1, _) = recv_pkt(client_fd.as_raw_fd());
        assert_eq!(c1.len(), core::mem::size_of::<SetCursorHeader>());
        let ch1: SetCursorHeader = bytemuck::pod_read_unaligned(&c1);
        assert_eq!(ch1.msg_type, HPRS_MSG_SET_CURSOR);
        assert_eq!(ch1.flags & CURSOR_FLAG_VISIBLE, 0);
        assert_eq!((ch1.width, ch1.height), (0, 0));

        // 3. Expect immediate PRESENT_FLAG_DEMOTE_DESKTOP notify (wait=0, signal=0).
        let (p1, _) = recv_pkt(client_fd.as_raw_fd());
        let demote: PresentSlot = bytemuck::pod_read_unaligned(&p1);
        assert_eq!(demote.msg_type, HPRS_MSG_PRESENT_SLOT);
        assert_ne!(demote.flags & PRESENT_FLAG_DEMOTE_DESKTOP, 0);
        assert_eq!(
            (demote.wait_timeline_value, demote.signal_timeline_value),
            (0, 0)
        );
        let raw_ack = bytemuck::bytes_of(&ack0);
        let _ = unsafe {
            libc::send(
                client_fd.as_raw_fd(),
                raw_ack.as_ptr().cast(),
                raw_ack.len(),
                0,
            )
        };

        // 4. Expect UnregisterSurface on swapchain destroy.
        let (u0, _) = recv_pkt(client_fd.as_raw_fd());
        let unreg: UnregisterSurface = bytemuck::pod_read_unaligned(&u0);
        assert_eq!(unreg.msg_type, HPRS_MSG_UNREGISTER_SURFACE);
        assert_eq!(unreg.surface_id, reg0.surface_id);
    });

    let shm_size = 64 * 1024 * 1024u64;
    let region = ShmRegion::create_memfd("helios-hprs-live-test", shm_size).expect("memfd");
    let cfg = ShmLayoutConfig {
        total_shm_size: shm_size,
        queue_count: 1,
        ..ShmLayoutConfig::default()
    };
    let shm_host = ShmHostSession::init(region.clone(), cfg).expect("host init");
    let (_, heap_off, heap_len) = shm_host.coherent_heap_raw().expect("non-empty heap");
    let vram_ledger = Arc::new(HeliosVramLedger::new(gpu.device_local_vram_bytes));
    vram_ledger.register_vm("hprs-vm", 512 * 1024 * 1024, 1024 * 1024 * 1024);
    let scheduler = Arc::new(DrrScheduler::new(DEFAULT_QUANTUM_NS));
    scheduler.register_vm("hprs-vm", 1);
    let spirv_cas = Arc::new(SpirvCas::new(16 * 1024 * 1024));
    let pipeline_cas = Arc::new(PipelineCas::new(
        &partition_for_caps(gpu),
        None,
        16 * 1024 * 1024,
    ));
    let present_ipc = PresentIpcClient::connect_optional(Some(&sock_path));
    assert!(present_ipc.is_connected());

    let dev = VmVkDevice::new(
        "hprs-vm",
        1,
        Arc::clone(&vk_inst),
        best_gpu_idx,
        SandboxMode::ProcessPerVm,
        false,
        true,
        Arc::clone(&vram_ledger),
        scheduler,
        spirv_cas,
        pipeline_cas,
        present_ipc,
        Some((region.clone(), heap_off, heap_len as u64)),
    )
    .expect("create VmVkDevice");
    let dev_mutex = parking_lot::Mutex::new(dev);

    // Hybrid swapchain: initial mode ReadbackShm + allow_direct_export = true -> exports to HPRS!
    let sc_h = HeliosHandle::pack(HandleType::Swapchain, 1, 1, 0);
    let img0 = HeliosHandle::pack(HandleType::Image, 1, 1, 10);
    let img1 = HeliosHandle::pack(HandleType::Image, 1, 1, 11);
    let mut w = BinWriter::new();
    WsiCreateSwapchainReq {
        swapchain_handle: sc_h,
        old_swapchain: HeliosHandle::NULL,
        image_handles: vec![img0, img1],
        width: 64,
        height: 64,
        vk_format: vk::Format::B8G8R8A8_UNORM.as_raw(),
        image_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw(),
        present_mode_vk: vk::PresentModeKHR::FIFO.as_raw(),
        helios_present_mode: PresentMode::ReadbackShm,
        view_formats: Vec::new(),
        allow_direct_export: true,
    }
    .encode(&mut w)
    .unwrap();
    let sc_out = VmVkDevice::dispatch_with_mutex(
        &dev_mutex,
        op::OP_WSI_CREATE_SWAPCHAIN,
        FLAG_SYNC_REPLY,
        1,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
        None,
    );
    let sc_resp =
        WsiCreateSwapchainResp::decode(&mut BinReader::new(&sc_out.reply.unwrap().1)).unwrap();
    assert_eq!(sc_resp.vk_result, 0);
    assert!(
        sc_resp.direct_present_capable,
        "Hybrid swapchain with live HPRS must set direct_present_capable = true"
    );

    // DirectZeroCopy present: must NOT prematurely write encode_done_val=2 on PresentAck!
    let mut w = BinWriter::new();
    WsiPresentReq {
        swapchain_handle: sc_h,
        queue_family_index: 0,
        queue_index: 0,
        image_index: 0,
        mode: PresentMode::DirectZeroCopy,
        flags: 0,
        present_id: 101,
        guest_submit_ns: 500,
        readback_buffer_handle: HeliosHandle::NULL,
        wait_semaphores: vec![],
    }
    .encode(&mut w)
    .unwrap();
    let p_out = VmVkDevice::dispatch_with_mutex(
        &dev_mutex,
        op::OP_WSI_PRESENT,
        0,
        2,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
        None,
    );
    assert!(p_out.reply.is_none());
    assert_eq!(
        region
            .status_block()
            .read_sync_slot(sc_resp.timeline_sync_slot),
        Some(0),
        "timeline_sync_slot must stay 0 until GPU signals encode_done_val via RetirePoller"
    );
    let encode_us = region
        .status_block()
        .last_encode_us()
        .load(std::sync::atomic::Ordering::Acquire);
    assert!(
        encode_us < 100_000,
        "last_encode_us must measure host monotonic duration (not clamp to 100_000 us on Unix epoch ACK), got {encode_us}"
    );

    // DirectZeroCopy hardware cursor updates: visible 4x4 RGBA8 followed by hidden cursor.
    let mut cursor_rgba = vec![0u8; 4 * 4 * 4];
    cursor_rgba[..4].copy_from_slice(&[0x11, 0x22, 0x33, 0xFF]);
    let mut w = BinWriter::new();
    WsiSetCursorReq {
        swapchain_handle: sc_h,
        visible: true,
        width: 4,
        height: 4,
        hotspot_x: 1,
        hotspot_y: 2,
        rgba: cursor_rgba,
    }
    .encode(&mut w)
    .unwrap();
    let _ = VmVkDevice::dispatch_with_mutex(
        &dev_mutex,
        op::OP_WSI_SET_CURSOR,
        0,
        20,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
        None,
    );

    let mut w = BinWriter::new();
    WsiSetCursorReq {
        swapchain_handle: sc_h,
        visible: false,
        width: 0,
        height: 0,
        hotspot_x: 0,
        hotspot_y: 0,
        rgba: Vec::new(),
    }
    .encode(&mut w)
    .unwrap();
    let _ = VmVkDevice::dispatch_with_mutex(
        &dev_mutex,
        op::OP_WSI_SET_CURSOR,
        0,
        21,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
        None,
    );

    // Hybrid demotion: ReadbackStream with PRESENT_FLAG_DEMOTE_DESKTOP notifies HPRS immediately!
    let mut w = BinWriter::new();
    WsiPresentReq {
        swapchain_handle: sc_h,
        queue_family_index: 0,
        queue_index: 0,
        image_index: 1,
        mode: PresentMode::ReadbackStream,
        flags: PRESENT_FLAG_DEMOTE_DESKTOP,
        present_id: 102,
        guest_submit_ns: 600,
        readback_buffer_handle: HeliosHandle::NULL,
        wait_semaphores: vec![],
    }
    .encode(&mut w)
    .unwrap();
    let _ = VmVkDevice::dispatch_with_mutex(
        &dev_mutex,
        op::OP_WSI_PRESENT,
        FLAG_SYNC_REPLY,
        3,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
        None,
    );

    // Import the exported `sem_fd` into a peer timeline semaphore on the same physical GPU to
    // prove `destroy_swapchain_entry` host-signals the timeline semaphore to `>= 2` (unblocking
    // any in-flight `infinigpu-host` CUDA external wait even when a guest OOMs/crashes mid-frame).
    let peer_sem_fd = sem_fd_rx.recv().expect("received exported sem_fd");
    let imported_sem = {
        let dev = dev_mutex.lock();
        let mut tci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sci = vk::SemaphoreCreateInfo::default().push_next(&mut tci);
        let sem = unsafe { dev.device.create_semaphore(&sci, None) }.expect("peer timeline sem");
        let ext_sem = ash::khr::external_semaphore_fd::Device::new(vk_inst.instance(), &dev.device);
        let import_info = vk::ImportSemaphoreFdInfoKHR::default()
            .semaphore(sem)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)
            .fd(std::os::fd::IntoRawFd::into_raw_fd(peer_sem_fd));
        unsafe { ext_sem.import_semaphore_fd(&import_info) }.expect("import exported sem_fd");
        assert!(
            unsafe { dev.device.get_semaphore_counter_value(sem) }.unwrap() < 2,
            "imported sem counter must be < 2 prior to swapchain destroy"
        );
        sem
    };

    // Destroy swapchain while RetirePoller is parked on sc.timeline_sem @ 2 -> host-signal +
    // drain_semaphore MUST unblock external waiters & RetirePoller with zero UAF/hang!
    let mut w = BinWriter::new();
    helios_proto::present::WsiDestroySwapchainReq {
        swapchain_handle: sc_h,
    }
    .encode(&mut w);
    let _ = VmVkDevice::dispatch_with_mutex(
        &dev_mutex,
        op::OP_WSI_DESTROY_SWAPCHAIN,
        0,
        4,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
        None,
    );

    {
        let dev = dev_mutex.lock();
        let final_counter = unsafe { dev.device.get_semaphore_counter_value(imported_sem) }
            .expect("query imported sem counter");
        assert!(
            final_counter >= 2,
            "destroy_swapchain_entry must host-signal exported timeline sem to >= 2, got {final_counter}"
        );
        unsafe { dev.device.destroy_semaphore(imported_sem, None) };
    }

    srv.join().expect("mock HPRS server passed all assertions");
    let mut dev = dev_mutex.into_inner();
    dev.destroy(Some(region.status_block()));
    drop(dev);
    let _ = std::fs::remove_file(&sock_path);
    assert_eq!(vram_ledger.unregister_vm("hprs-vm"), 0);
}
