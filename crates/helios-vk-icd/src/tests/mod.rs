//! Integration and FFI safety tests for `helios-vk-icd`.

mod subsystem_coverage;
mod wave_features;

use super::*;
use helios_proto::opcodes::{
    OP_CTRL_CREATE_CONTEXT, OP_VK_CREATE_DEVICE, OP_WSI_CREATE_SWAPCHAIN, OP_WSI_PRESENT,
};
use helios_proto::present::WsiCreateSwapchainResp;
use helios_proto::vulkan::{
    BufferMemoryReqEntry, MemoryHeapSnapshot, MemoryTypeSnapshot, QueueFamilySnapshot,
};
use helios_shm::layout::{
    ShmLayoutConfig, FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS,
};
use helios_shm::region::{ShmGuestSession, ShmHostSession, ShmRegion};
use std::thread;

#[test]
fn ffi_guard_null_pointers_and_loader_negotiation() {
    let mut ver = 7u32;
    // SAFETY: Valid pointer to stack `u32`.
    assert_eq!(
        unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(&mut ver) },
        vk::Result::SUCCESS
    );
    assert_eq!(ver, 7);

    let mut old_ver = 4u32;
    assert_eq!(
        unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(&mut old_ver) },
        vk::Result::ERROR_INCOMPATIBLE_DRIVER
    );
    assert_eq!(
        unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(ptr::null_mut()) },
        vk::Result::ERROR_INITIALIZATION_FAILED
    );
    assert!(unsafe { vk_icdGetInstanceProcAddr(vk::Instance::null(), ptr::null()) }.is_none());
    assert!(unsafe {
        vk_icdGetInstanceProcAddr(vk::Instance::null(), c"vkCreateInstance".as_ptr())
    }
    .is_some());

    // Null pointer guards must never panic or UB.
    assert_eq!(
        unsafe { vk_create_instance(ptr::null(), ptr::null(), ptr::null_mut()) },
        vk::Result::ERROR_INITIALIZATION_FAILED
    );
    assert_eq!(
        unsafe {
            vk_create_buffer(
                vk::Device::null(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
            )
        },
        vk::Result::ERROR_DEVICE_LOST
    );
    unsafe { vk_destroy_instance(vk::Instance::null(), ptr::null()) };
    unsafe { vk_destroy_device(vk::Device::null(), ptr::null()) };
}

#[test]
fn device_slot_never_allocates_zero_and_pnext_guards_cycles() {
    // C1 fix: verify device_slot wraps 255 -> 1 and never returns 0.
    for _ in 0..300 {
        let slot = alloc_device_slot();
        assert_ne!(slot, 0, "device_slot must stay in 1..=255");
    }

    // H4 fix: cyclic pNext chain must terminate safely at MAX_PNEXT_NODES instead of hanging.
    let mut node = vk::BaseInStructure {
        s_type: vk::StructureType::APPLICATION_INFO,
        p_next: ptr::null(),
        _marker: core::marker::PhantomData,
    };
    node.p_next = (&node as *const vk::BaseInStructure<'_>).cast();
    // SAFETY: Valid self-referential test node checking cycle cap.
    let found = unsafe {
        find_pnext_const::<vk::TimelineSemaphoreSubmitInfo<'_>>(
            (&node as *const vk::BaseInStructure<'_>).cast::<c_void>(),
            vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO,
        )
    };
    assert!(found.is_none());

    // C7 fix: verify all core Vulkan 1.3 device entrypoints resolve non-null.
    for name in [
        "vkCreateImageView",
        "vkCreateBufferView",
        "vkCreateSampler",
        "vkGetImageSubresourceLayout",
        "vkCreateDescriptorSetLayout",
        "vkCreateDescriptorPool",
        "vkResetDescriptorPool",
        "vkAllocateDescriptorSets",
        "vkFreeDescriptorSets",
        "vkUpdateDescriptorSets",
        "vkCreatePipelineLayout",
        "vkCreatePipelineCache",
        "vkGetPipelineCacheData",
        "vkMergePipelineCaches",
        "vkCreateGraphicsPipelines",
        "vkCreateComputePipelines",
        "vkDestroyPipeline",
        "vkCreateRenderPass",
        "vkCreateRenderPass2",
        "vkCreateFramebuffer",
        "vkCreateQueryPool",
        "vkResetQueryPool",
        "vkGetQueryPoolResults",
        "vkCreateEvent",
        "vkSetEvent",
        "vkResetEvent",
        "vkGetEventStatus",
        "vkSignalSemaphore",
        "vkWaitSemaphores",
        "vkGetBufferDeviceAddress",
        "vkCmdBeginRenderPass",
        "vkCmdBeginRenderPass2",
        "vkCmdCopyImage",
        "vkCmdCopyBufferToImage",
        "vkCmdCopyImageToBuffer",
        "vkCmdBlitImage",
        "vkCmdResolveImage",
        "vkCmdClearColorImage",
        "vkCmdClearAttachments",
        "vkCmdUpdateBuffer",
        "vkCmdDrawIndirect",
        "vkCmdDrawIndexedIndirect",
        "vkCmdDispatchIndirect",
        "vkCmdPushDescriptorSetKHR",
        "vkCmdBeginQuery",
        "vkCmdEndQuery",
        "vkCmdResetQueryPool",
        "vkCmdSetBlendConstants",
        "vkCmdSetCullMode",
        "vkCmdSetPolygonModeEXT",
    ] {
        assert!(
            !resolve_device_proc_addr(name).is_null(),
            "missing Vulkan 1.3 entrypoint {name}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn end_to_end_shm_icd_async_compute_fence_epoch_and_wsi() {
    // Spin up a real `ShmHostSession` + `ShmGuestSession` over a 32 MiB memfd
    // (16 MiB+ COHERENT_SHM heap -> 1 x 16 MiB super-slab!).
    let mut cfg = ShmLayoutConfig::compact_for_testing(2);
    cfg.total_shm_size = 32 * 1024 * 1024;
    cfg.host_features =
        FEAT_COHERENT_SHM | FEAT_BULK_ARENA | FEAT_MULTI_QUEUE | FEAT_TIMELINE_SLOTS;
    let region = ShmRegion::create_memfd("helios-icd-e2e", cfg.total_shm_size).unwrap();
    let guest_region = region.clone();

    let mut host = ShmHostSession::init(region, cfg).unwrap();
    let host_thread = thread::spawn(move || {
        let _ = host
            .wait_guest_handshake(Duration::from_secs(3))
            .expect("handshake");
        let mut ch0 = host.take_queue_channel(0, None).unwrap();
        let mut ch1 = host.take_queue_channel(1, None).unwrap();
        let mut raw = Vec::new();
        let mut fence_slots: HashMap<u64, u16> = HashMap::new();
        let mut stop = false;
        while !stop {
            for ch in [&mut ch0, &mut ch1] {
                while let Ok(Some(hdr)) = ch.cmd_rx.try_pop(&mut raw) {
                    let body = &raw[helios_shm::HeliosPacketHeader::SIZE..];
                    match hdr.opcode {
                        OP_CTRL_CREATE_CONTEXT => {
                            let snap = PhysicalDeviceSnapshot {
                                api_version: vk::make_api_version(0, 1, 3, 296),
                                vendor_id: 0x10DE,
                                device_id: 0x2231,
                                device_type: vk::PhysicalDeviceType::DISCRETE_GPU.as_raw(),
                                device_name: "Helios Mock RTX A5000".to_owned(),
                                driver_name: "Helios".to_owned(),
                                driver_info: "0.1.0".to_owned(),
                                coherent_shm_enabled: true,
                                coherent_shm_memory_type_index: 0,
                                robustness2_enabled: true,
                                queue_families: vec![QueueFamilySnapshot {
                                    queue_flags: (vk::QueueFlags::GRAPHICS
                                        | vk::QueueFlags::COMPUTE
                                        | vk::QueueFlags::TRANSFER)
                                        .as_raw(),
                                    queue_count: 1,
                                    timestamp_valid_bits: 64,
                                    min_image_transfer_granularity: [1, 1, 1],
                                }],
                                memory_types: vec![MemoryTypeSnapshot {
                                    property_flags: (vk::MemoryPropertyFlags::HOST_VISIBLE
                                        | vk::MemoryPropertyFlags::HOST_COHERENT)
                                        .as_raw(),
                                    heap_index: 0,
                                }],
                                memory_heaps: vec![MemoryHeapSnapshot {
                                    size: 8 * 1024 * 1024 * 1024,
                                    flags: vk::MemoryHeapFlags::DEVICE_LOCAL.as_raw(),
                                }],
                                ..Default::default()
                            };
                            // Publish live VRAM telemetry into HostStatusBlock CL1
                            host.status_block().mirror_vram_telemetry(
                                512 * 1024 * 1024,
                                2 * 1024 * 1024 * 1024,
                                4 * 1024 * 1024 * 1024,
                                0,
                                1,
                            );
                            let mut w = BinWriter::with_capacity(512);
                            CreateContextResp {
                                context_id: 42,
                                snapshot: snap,
                            }
                            .encode(&mut w)
                            .unwrap();
                            ch.comp_tx
                                .push_blocking(hdr.opcode, 0, hdr.seq_id, 42, w.as_slice(), None)
                                .unwrap();
                        }
                        OP_VK_CREATE_DEVICE => {
                            let table = BufferMemoryReqTable {
                                entries: vec![BufferMemoryReqEntry {
                                    usage_mask: vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
                                        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
                                    alignment: 256,
                                    size_granularity: 256,
                                    memory_type_bits: 0x1,
                                    sync_fallback: false,
                                }],
                                max_coherent_buffer_alignment: 256,
                                min_memory_map_alignment: 64,
                            };
                            let mut w = BinWriter::with_capacity(128);
                            CreateDeviceResp {
                                vk_result: 0,
                                coherent_shm_active: true,
                                super_slab_size: 16 * 1024 * 1024,
                                super_slab_count: 1,
                                bda_active: false,
                                buffer_req_table: table,
                            }
                            .encode(&mut w)
                            .unwrap();
                            ch.comp_tx
                                .push_blocking(hdr.opcode, 0, hdr.seq_id, 42, w.as_slice(), None)
                                .unwrap();
                        }
                        OP_VK_CREATE_FENCE => {
                            let mut r = BinReader::new(body);
                            let req = CreateFenceReq::decode(&mut r).unwrap();
                            fence_slots.insert(req.fence_handle.raw(), req.sync_slot_idx);
                        }
                        OP_VK_QUEUE_SUBMIT2 => {
                            let mut r = BinReader::new(body);
                            let req = QueueSubmit2Req::decode(&mut r).unwrap();
                            if let Some(&slot) = fence_slots.get(&req.fence_handle.raw()) {
                                host.status_block()
                                    .write_sync_slot(slot, req.fence_signal_epoch);
                            }
                        }
                        OP_WSI_CREATE_SWAPCHAIN => {
                            let mut w = BinWriter::with_capacity(32);
                            WsiCreateSwapchainResp {
                                vk_result: 0,
                                timeline_sync_slot: 400,
                                present_id_sync_slot: 401,
                                image_count: 3,
                                direct_present_capable: false,
                            }
                            .encode(&mut w);
                            ch.comp_tx
                                .push_blocking(hdr.opcode, 0, hdr.seq_id, 42, w.as_slice(), None)
                                .unwrap();
                        }
                        OP_WSI_PRESENT => {
                            // Simulate zero-copy encoder completing frame 1 (`signal = 2`)
                            host.status_block().write_sync_slot(400, 2);
                            host.status_block().write_sync_slot(401, 1);
                        }
                        OP_VK_DESTROY_DEVICE => {
                            let mut w = BinWriter::with_capacity(8);
                            VkResultResp { vk_result: 0 }.encode(&mut w);
                            ch.comp_tx
                                .push_blocking(hdr.opcode, 0, hdr.seq_id, 42, w.as_slice(), None)
                                .unwrap();
                        }
                        OP_CTRL_DESTROY_CONTEXT => {
                            stop = true;
                        }
                        _ => {}
                    }
                    ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                }
            }
            thread::sleep(Duration::from_micros(50));
        }
    });

    let guest = ShmGuestSession::attach(
        guest_region,
        FEAT_COHERENT_SHM | FEAT_BULK_ARENA | FEAT_MULTI_QUEUE | FEAT_TIMELINE_SLOTS,
        2,
        Duration::from_secs(3),
    )
    .unwrap();
    let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
    let instance = create_instance_with_transport(transport, "icd-e2e", vk::API_VERSION_1_3)
        .expect("create_instance");

    // Enumerate physical device & verify live CL1 VRAM budget
    let mut pdev_count = 1u32;
    let mut pdev = vk::PhysicalDevice::null();
    assert_eq!(
        unsafe { vk_enumerate_physical_devices(instance, &mut pdev_count, &mut pdev) },
        vk::Result::SUCCESS
    );
    assert_eq!(pdev_count, 1);

    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut mp2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    unsafe { vk_get_physical_device_memory_properties2(pdev, &mut mp2) };
    assert_eq!(budget.heap_usage[0], 512 * 1024 * 1024);
    assert_eq!(budget.heap_budget[0], 2 * 1024 * 1024 * 1024);

    // Create device
    let dci = vk::DeviceCreateInfo::default();
    let mut device = vk::Device::null();
    assert_eq!(
        unsafe { vk_create_device(pdev, &dci, ptr::null(), &mut device) },
        vk::Result::SUCCESS
    );
    let mut queue = vk::Queue::null();
    unsafe { vk_get_device_queue(device, 0, 0, &mut queue) };
    assert_ne!(queue, vk::Queue::null());

    // Zero-copy COHERENT_SHM memory + local BufferMemoryReqTable lookup
    let bci = vk::BufferCreateInfo::default()
        .size(1024)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
    let mut buf = vk::Buffer::null();
    assert_eq!(
        unsafe { vk_create_buffer(device, &bci, ptr::null(), &mut buf) },
        vk::Result::SUCCESS
    );
    let mut reqs = vk::MemoryRequirements::default();
    unsafe { vk_get_buffer_memory_requirements(device, buf, &mut reqs) };
    assert_eq!(reqs.size, 1024);
    assert_eq!(reqs.alignment, 256);

    let mai = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(0);
    let mut mem = vk::DeviceMemory::null();
    assert_eq!(
        unsafe { vk_allocate_memory(device, &mai, ptr::null(), &mut mem) },
        vk::Result::SUCCESS
    );
    let mut mapped: *mut c_void = ptr::null_mut();
    assert_eq!(
        unsafe {
            vk_map_memory(
                device,
                mem,
                0,
                reqs.size,
                vk::MemoryMapFlags::empty(),
                &mut mapped,
            )
        },
        vk::Result::SUCCESS
    );
    assert!(!mapped.is_null());
    unsafe { vk_unmap_memory(device, mem) };
    assert_eq!(
        unsafe { vk_bind_buffer_memory(device, buf, mem, 0) },
        vk::Result::SUCCESS
    );

    // Fence monotonic epoch + async QueueSubmit2 + ~15 ns SHM fence completion
    let fci = vk::FenceCreateInfo::default();
    let mut fence = vk::Fence::null();
    assert_eq!(
        unsafe { vk_create_fence(device, &fci, ptr::null(), &mut fence) },
        vk::Result::SUCCESS
    );
    assert_eq!(
        unsafe { vk_reset_fences(device, 1, &fence) },
        vk::Result::SUCCESS
    );
    let mut pool = vk::CommandPool::null();
    let cpci = vk::CommandPoolCreateInfo::default();
    assert_eq!(
        unsafe { vk_create_command_pool(device, &cpci, ptr::null(), &mut pool) },
        vk::Result::SUCCESS
    );
    let cbai = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let mut cb = vk::CommandBuffer::null();
    assert_eq!(
        unsafe { vk_allocate_command_buffers(device, &cbai, &mut cb) },
        vk::Result::SUCCESS
    );
    let cbbi = vk::CommandBufferBeginInfo::default();
    assert_eq!(
        unsafe { vk_begin_command_buffer(cb, &cbbi) },
        vk::Result::SUCCESS
    );
    unsafe { vk_cmd_dispatch(cb, 8, 1, 1) };
    assert_eq!(unsafe { vk_end_command_buffer(cb) }, vk::Result::SUCCESS);

    let si = vk::SubmitInfo::default().command_buffers(core::slice::from_ref(&cb));
    assert_eq!(
        unsafe { vk_queue_submit(queue, 1, &si, fence) },
        vk::Result::SUCCESS
    );
    // Wait for host to mirror monotonic `fence_epoch == 2` into `HostStatusBlock::sync_slots`!
    let start = Instant::now();
    while unsafe { vk_get_fence_status(device, fence) } == vk::Result::NOT_READY {
        assert!(start.elapsed() < Duration::from_secs(2), "fence timed out");
        thread::sleep(Duration::from_micros(100));
    }
    assert_eq!(
        unsafe { vk_get_fence_status(device, fence) },
        vk::Result::SUCCESS
    );

    // Headless Zero-Copy Swapchain + Acquire + Present + WaitForPresent
    let create_surface = wsi::get_instance_proc_addr("vkCreateHeadlessSurfaceEXT");
    let create_sc = wsi::get_device_proc_addr("vkCreateSwapchainKHR");
    let acq = wsi::get_device_proc_addr("vkAcquireNextImageKHR");
    let pres = wsi::get_device_proc_addr("vkQueuePresentKHR");
    let wait_p = wsi::get_device_proc_addr("vkWaitForPresentKHR");
    let dest_sc = wsi::get_device_proc_addr("vkDestroySwapchainKHR");
    let dest_surf = wsi::get_instance_proc_addr("vkDestroySurfaceKHR");
    assert!(!create_surface.is_null() && !create_sc.is_null() && !wait_p.is_null());

    type CreateHeadlessFn = unsafe extern "system" fn(
        vk::Instance,
        *const vk::HeadlessSurfaceCreateInfoEXT<'_>,
        *const vk::AllocationCallbacks<'_>,
        *mut vk::SurfaceKHR,
    ) -> vk::Result;
    type CreateScFn = unsafe extern "system" fn(
        vk::Device,
        *const vk::SwapchainCreateInfoKHR<'_>,
        *const vk::AllocationCallbacks<'_>,
        *mut vk::SwapchainKHR,
    ) -> vk::Result;
    type AcqFn = unsafe extern "system" fn(
        vk::Device,
        vk::SwapchainKHR,
        u64,
        vk::Semaphore,
        vk::Fence,
        *mut u32,
    ) -> vk::Result;
    type PresFn = unsafe extern "system" fn(vk::Queue, *const vk::PresentInfoKHR<'_>) -> vk::Result;
    type WaitPFn = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, u64, u64) -> vk::Result;
    type DestScFn =
        unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *const vk::AllocationCallbacks<'_>);
    type DestSurfFn =
        unsafe extern "system" fn(vk::Instance, vk::SurfaceKHR, *const vk::AllocationCallbacks<'_>);

    let mut surf = vk::SurfaceKHR::null();
    let hci = vk::HeadlessSurfaceCreateInfoEXT::default();
    assert_eq!(
        unsafe {
            std::mem::transmute::<*mut c_void, CreateHeadlessFn>(create_surface)(
                instance,
                &hci,
                ptr::null(),
                &mut surf,
            )
        },
        vk::Result::SUCCESS
    );
    let mut sc = vk::SwapchainKHR::null();
    let scci = vk::SwapchainCreateInfoKHR::default()
        .surface(surf)
        .min_image_count(3)
        .image_format(vk::Format::B8G8R8A8_SRGB)
        .image_extent(vk::Extent2D {
            width: 1920,
            height: 1080,
        })
        .present_mode(vk::PresentModeKHR::FIFO);
    assert_eq!(
        unsafe {
            std::mem::transmute::<*mut c_void, CreateScFn>(create_sc)(
                device,
                &scci,
                ptr::null(),
                &mut sc,
            )
        },
        vk::Result::SUCCESS
    );
    let mut img_idx = u32::MAX;
    assert_eq!(
        unsafe {
            std::mem::transmute::<*mut c_void, AcqFn>(acq)(
                device,
                sc,
                u64::MAX,
                vk::Semaphore::null(),
                vk::Fence::null(),
                &mut img_idx,
            )
        },
        vk::Result::SUCCESS
    );
    assert_eq!(img_idx, 0);

    let pids = [1u64];
    let pid_info = vk::PresentIdKHR::default().present_ids(&pids);
    let scs = [sc];
    let idxs = [img_idx];
    let mut pi = vk::PresentInfoKHR::default()
        .swapchains(&scs)
        .image_indices(&idxs);
    pi.p_next = (&pid_info as *const vk::PresentIdKHR<'_>).cast::<c_void>();
    assert_eq!(
        unsafe { std::mem::transmute::<*mut c_void, PresFn>(pres)(queue, &pi) },
        vk::Result::SUCCESS
    );
    assert_eq!(
        unsafe {
            std::mem::transmute::<*mut c_void, WaitPFn>(wait_p)(
                device,
                sc,
                1,
                Duration::from_secs(2).as_nanos() as u64,
            )
        },
        vk::Result::SUCCESS
    );

    // Clean teardown
    unsafe {
        std::mem::transmute::<*mut c_void, DestScFn>(dest_sc)(device, sc, ptr::null());
        std::mem::transmute::<*mut c_void, DestSurfFn>(dest_surf)(instance, surf, ptr::null());
        vk_free_command_buffers(device, pool, 1, &cb);
        vk_destroy_command_pool(device, pool, ptr::null());
        vk_destroy_fence(device, fence, ptr::null());
        vk_destroy_buffer(device, buf, ptr::null());
        vk_free_memory(device, mem, ptr::null());
        vk_destroy_device(device, ptr::null());
        vk_destroy_instance(instance, ptr::null());
    }
    host_thread.join().expect("host thread clean exit");
}

#[test]
fn coherent_shm_eligibility_rejects_device_local_and_non_coherent_types() {
    let hv_hc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let dl_hv_hc = vk::MemoryPropertyFlags::DEVICE_LOCAL | hv_hc;
    let hv_hc_cached = hv_hc | vk::MemoryPropertyFlags::HOST_CACHED;

    // Only the dedicated coherent SHM type index (without DEVICE_LOCAL) is eligible.
    assert!(entry::is_memory_type_eligible_for_shm(2, 2, hv_hc));
    // Unified-heap / APU DEVICE_LOCAL | HOST_VISIBLE types must NEVER be hijacked into COHERENT_SHM!
    assert!(!entry::is_memory_type_eligible_for_shm(0, 2, dl_hv_hc));
    assert!(!entry::is_memory_type_eligible_for_shm(2, 2, dl_hv_hc));
    // Fallback HOST_CACHED type (index 3) is NOT eligible when coherent_shm_index == 2.
    assert!(!entry::is_memory_type_eligible_for_shm(3, 2, hv_hc_cached));
    // Upload type (index 1) is NOT eligible when coherent_shm_index == 2.
    assert!(!entry::is_memory_type_eligible_for_shm(1, 2, hv_hc));
}

#[test]
fn pipeline_create_flags_strip_compile_required_and_early_return() {
    let flags = vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
        | vk::PipelineCreateFlags::DERIVATIVE
        | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
        | vk::PipelineCreateFlags::EARLY_RETURN_ON_FAILURE;
    let sanitized = vk13::sanitize_pipeline_create_flags(flags);
    assert!(sanitized.contains(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION));
    assert!(!sanitized.contains(vk::PipelineCreateFlags::DERIVATIVE));
    assert!(!sanitized.contains(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED));
    assert!(!sanitized.contains(vk::PipelineCreateFlags::EARLY_RETURN_ON_FAILURE));

    let flags2 = vk::PipelineCreateFlags2KHR::DISABLE_OPTIMIZATION
        | vk::PipelineCreateFlags2KHR::DERIVATIVE
        | vk::PipelineCreateFlags2KHR::FAIL_ON_PIPELINE_COMPILE_REQUIRED
        | vk::PipelineCreateFlags2KHR::EARLY_RETURN_ON_FAILURE;
    let sanitized2 = vk13::sanitize_pipeline_create_flags2(flags2);
    assert!(sanitized2.contains(vk::PipelineCreateFlags2KHR::DISABLE_OPTIMIZATION));
    assert!(!sanitized2.contains(vk::PipelineCreateFlags2KHR::DERIVATIVE));
    assert!(!sanitized2.contains(vk::PipelineCreateFlags2KHR::FAIL_ON_PIPELINE_COMPILE_REQUIRED));
    assert!(!sanitized2.contains(vk::PipelineCreateFlags2KHR::EARLY_RETURN_ON_FAILURE));
}

#[cfg(target_os = "linux")]
#[test]
fn standalone_khr_ext_features_eds3_prop_and_multi_queue_barriers() {
    use helios_proto::opcodes::{
        OP_CTRL_WAIT_QUEUE_SEQ, OP_VK_CREATE_EVENT, OP_VK_CREATE_QUERY_POOL,
        OP_VK_GET_EVENT_STATUS, OP_VK_GET_QUERY_POOL_RESULTS, OP_VK_RESET_QUERY_POOL,
    };
    use helios_proto::vulkan::GetQueryPoolResultsResp;

    let mut cfg = ShmLayoutConfig::compact_for_testing(2);
    cfg.total_shm_size = 16 * 1024 * 1024;
    cfg.host_features = FEAT_BULK_ARENA | FEAT_MULTI_QUEUE | FEAT_TIMELINE_SLOTS;
    let region = ShmRegion::create_memfd("helios-icd-features-barriers", cfg.total_shm_size).unwrap();
    let guest_region = region.clone();

    let mut host = ShmHostSession::init(region, cfg).unwrap();
    let seen_ops = Arc::new(Mutex::new(Vec::<(usize, u16)>::new()));
    let seen_ops_srv = Arc::clone(&seen_ops);

    let host_thread = thread::spawn(move || {
        let _ = host
            .wait_guest_handshake(Duration::from_secs(3))
            .expect("handshake");
        let mut ch0 = host.take_queue_channel(0, None).unwrap();
        let mut ch1 = host.take_queue_channel(1, None).unwrap();
        let mut raw = Vec::new();
        let mut stop = false;
        while !stop {
            for (qi, ch) in [&mut ch0, &mut ch1].into_iter().enumerate() {
                while let Ok(Some(hdr)) = ch.cmd_rx.try_pop(&mut raw) {
                    seen_ops_srv.lock().push((qi, hdr.opcode));
                    match hdr.opcode {
                        OP_CTRL_CREATE_CONTEXT => {
                            let snap = PhysicalDeviceSnapshot {
                                api_version: vk::make_api_version(0, 1, 3, 296),
                                vendor_id: 0x1002,
                                device_id: 0x744C,
                                device_type: vk::PhysicalDeviceType::DISCRETE_GPU.as_raw(),
                                device_name: "Helios Mock RADV".to_owned(),
                                driver_name: "radv".to_owned(),
                                driver_info: "24.0".to_owned(),
                                has_core_feature_bits: true,
                                // Deliberately leave scalar_block_layout, inline_uniform_block,
                                // subgroup_size_control, dynamic_rendering, and synchronization2
                                // FALSE, while enabling timeline_semaphore and maintenance4.
                                features11_bits: 0,
                                features12_bits: f12_bit::TIMELINE_SEMAPHORE,
                                features13_bits: f13_bit::MAINTENANCE4
                                    | f13_bit::PIPELINE_CREATION_CACHE_CONTROL,
                                supported_extensions: vec![], // no VK_EXT_extended_dynamic_state
                                dynamic_primitive_topology_unrestricted: false,
                                queue_families: vec![QueueFamilySnapshot {
                                    queue_flags: vk::QueueFlags::GRAPHICS.as_raw(),
                                    queue_count: 1,
                                    timestamp_valid_bits: 64,
                                    min_image_transfer_granularity: [1, 1, 1],
                                }],
                                ..Default::default()
                            };
                            let mut w = BinWriter::with_capacity(512);
                            CreateContextResp {
                                context_id: 7,
                                snapshot: snap,
                            }
                            .encode(&mut w)
                            .unwrap();
                            ch.comp_tx
                                .push_blocking(hdr.opcode, 0, hdr.seq_id, 7, w.as_slice(), None)
                                .unwrap();
                        }
                        OP_VK_CREATE_DEVICE => {
                            let mut w = BinWriter::with_capacity(64);
                            CreateDeviceResp {
                                vk_result: 0,
                                coherent_shm_active: false,
                                super_slab_size: 0,
                                super_slab_count: 0,
                                bda_active: false,
                                buffer_req_table: BufferMemoryReqTable::default(),
                            }
                            .encode(&mut w)
                            .unwrap();
                            ch.comp_tx
                                .push_blocking(hdr.opcode, 0, hdr.seq_id, 7, w.as_slice(), None)
                                .unwrap();
                        }
                        OP_VK_GET_QUERY_POOL_RESULTS => {
                            let mut w = BinWriter::with_capacity(32);
                            GetQueryPoolResultsResp {
                                vk_result: 0,
                                data: vec![0u8; 8],
                            }
                            .encode(&mut w)
                            .unwrap();
                            ch.comp_tx
                                .push_blocking(hdr.opcode, 0, hdr.seq_id, 7, w.as_slice(), None)
                                .unwrap();
                        }
                        OP_VK_GET_EVENT_STATUS | OP_VK_DESTROY_DEVICE => {
                            let mut w = BinWriter::with_capacity(8);
                            VkResultResp { vk_result: 0 }.encode(&mut w);
                            ch.comp_tx
                                .push_blocking(hdr.opcode, 0, hdr.seq_id, 7, w.as_slice(), None)
                                .unwrap();
                        }
                        OP_CTRL_DESTROY_CONTEXT => stop = true,
                        _ => {}
                    }
                    ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                }
            }
            thread::sleep(Duration::from_micros(50));
        }
    });

    let guest = ShmGuestSession::attach(
        guest_region,
        FEAT_BULK_ARENA | FEAT_MULTI_QUEUE | FEAT_TIMELINE_SLOTS,
        2,
        Duration::from_secs(3),
    )
    .unwrap();
    let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
    let instance = create_instance_with_transport(
        Arc::clone(&transport),
        "icd-feat-test",
        vk::API_VERSION_1_3,
    )
    .expect("create_instance");

    let mut pdev_count = 1u32;
    let mut pdev = vk::PhysicalDevice::null();
    assert_eq!(
        unsafe { vk_enumerate_physical_devices(instance, &mut pdev_count, &mut pdev) },
        vk::Result::SUCCESS
    );

    // 1. Verify standalone KHR/EXT feature structs obey real host snapshot bits (and PCC == FALSE).
    let mut pcc = vk::PhysicalDevicePipelineCreationCacheControlFeatures::default();
    let mut dyn_rend = vk::PhysicalDeviceDynamicRenderingFeatures::default();
    let mut sync2 = vk::PhysicalDeviceSynchronization2Features::default();
    let mut maint4 = vk::PhysicalDeviceMaintenance4Features::default();
    let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
    let mut scalar = vk::PhysicalDeviceScalarBlockLayoutFeatures::default();
    let mut inline_ub = vk::PhysicalDeviceInlineUniformBlockFeatures::default();
    let mut sg_ctrl = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut eds = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut feat2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut pcc)
        .push_next(&mut dyn_rend)
        .push_next(&mut sync2)
        .push_next(&mut maint4)
        .push_next(&mut timeline)
        .push_next(&mut scalar)
        .push_next(&mut inline_ub)
        .push_next(&mut sg_ctrl)
        .push_next(&mut eds)
        .push_next(&mut f13);
    unsafe { entry::vk_get_physical_device_features2(pdev, &mut feat2) };
    assert_eq!(pcc.pipeline_creation_cache_control, vk::FALSE);
    assert_eq!(f13.pipeline_creation_cache_control, vk::FALSE);
    assert_eq!(dyn_rend.dynamic_rendering, vk::FALSE);
    assert_eq!(sync2.synchronization2, vk::FALSE);
    assert_eq!(maint4.maintenance4, vk::TRUE);
    assert_eq!(timeline.timeline_semaphore, vk::TRUE);
    assert_eq!(scalar.scalar_block_layout, vk::FALSE);
    assert_eq!(inline_ub.inline_uniform_block, vk::FALSE);
    assert_eq!(sg_ctrl.subgroup_size_control, vk::FALSE);
    assert_eq!(eds.extended_dynamic_state, vk::FALSE);

    // 2. Verify ExtendedDynamicState3PropertiesEXT propagates host `false` instead of hardcoded TRUE!
    let mut eds3_props = vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut eds3_props);
    unsafe { entry::vk_get_physical_device_properties2(pdev, &mut props2) };
    assert_eq!(eds3_props.dynamic_primitive_topology_unrestricted, vk::FALSE);

    // 3. Create device and send async traffic on queue 1 so queue 0 & queue 1 both have active seqs,
    //    then verify `OP_CTRL_WAIT_QUEUE_SEQ` is emitted before query/event ops and `vkDestroyDevice`.
    let dci = vk::DeviceCreateInfo::default();
    let mut device = vk::Device::null();
    assert_eq!(
        unsafe { vk_create_device(pdev, &dci, ptr::null(), &mut device) },
        vk::Result::SUCCESS
    );

    let mut qpool = vk::QueryPool::null();
    let qpci = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(1);
    assert_eq!(
        unsafe { vk13::vk_create_query_pool(device, &qpci, ptr::null(), &mut qpool) },
        vk::Result::SUCCESS
    );
    let mut ev = vk::Event::null();
    let eci = vk::EventCreateInfo::default();
    assert_eq!(
        unsafe { vk13::vk_create_event(device, &eci, ptr::null(), &mut ev) },
        vk::Result::SUCCESS
    );

    // Put traffic on the sibling queue (distinct from this thread's assigned queue) so
    // `barrier_all_queues_on` deterministically has a sibling queue seq to wait on
    // regardless of which thread/queue ID cargo test assigns.
    let sibling_q = if transport.select_thread_queue() == 0 { 1 } else { 0 };
    transport.send_async_on_queue(sibling_q, OP_VK_CREATE_EVENT, 0, 7, &[]).unwrap();
    unsafe { vk13::vk_reset_query_pool(device, qpool, 0, 1) };

    transport.send_async_on_queue(sibling_q, OP_VK_CREATE_QUERY_POOL, 0, 7, &[]).unwrap();
    let mut out_buf = [0u8; 8];
    assert_eq!(
        unsafe {
            vk13::vk_get_query_pool_results(
                device,
                qpool,
                0,
                1,
                out_buf.len(),
                out_buf.as_mut_ptr().cast(),
                8,
                vk::QueryResultFlags::TYPE_64,
            )
        },
        vk::Result::SUCCESS
    );

    transport.send_async_on_queue(sibling_q, OP_VK_CREATE_EVENT, 0, 7, &[]).unwrap();
    assert_eq!(
        unsafe { vk13::vk_get_event_status(device, ev) },
        vk::Result::SUCCESS
    );

    // `vkDestroyDevice` always runs on queue 0, so put traffic on queue 1.
    transport.send_async_on_queue(1, OP_VK_CREATE_EVENT, 0, 7, &[]).unwrap();
    unsafe {
        vk_destroy_device(device, ptr::null());
        vk_destroy_instance(instance, ptr::null());
    }
    host_thread.join().expect("host thread clean exit");

    let ops = seen_ops.lock().clone();
    let wait_count = ops
        .iter()
        .filter(|(_, op)| *op == OP_CTRL_WAIT_QUEUE_SEQ)
        .count();
    assert!(
        wait_count >= 4,
        "expected >= 4 OP_CTRL_WAIT_QUEUE_SEQ barriers (reset_query_pool, get_query_pool_results, get_event_status, destroy_device), got {wait_count}: {ops:?}"
    );
    // Verify the final destroy_device was preceded on queue 0 by a barrier.
    let q0_ops: Vec<u16> = ops.iter().filter(|(q, _)| *q == 0).map(|(_, op)| *op).collect();
    let destroy_pos = q0_ops
        .iter()
        .rposition(|op| *op == OP_VK_DESTROY_DEVICE)
        .expect("OP_VK_DESTROY_DEVICE on queue 0");
    assert!(
        destroy_pos > 0 && q0_ops[destroy_pos - 1] == OP_CTRL_WAIT_QUEUE_SEQ,
        "OP_VK_DESTROY_DEVICE must be immediately preceded by OP_CTRL_WAIT_QUEUE_SEQ on queue 0: {q0_ops:?}"
    );
    let _ = OP_VK_RESET_QUERY_POOL;
}
