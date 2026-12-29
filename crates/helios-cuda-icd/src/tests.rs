//! Unit tests for `helios-cuda-icd`.

use super::*;
use helios_shm::layout::{
    FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS,
};
use helios_shm::{ShmGuestSession, ShmHostSession, ShmLayoutConfig, ShmRegion};
use std::sync::Mutex as StdMutex;
use std::thread;

static CUDA_GLOBAL_STATE_TEST_LOCK: StdMutex<()> = StdMutex::new(());

#[test]
fn elf64_cubin_and_fatbin_length_parsing() {
    // 1. Minimal synthetic ELF64 cubin with 1 section header at offset 128 (64 bytes) and
    //    section data at offset 64..128 -> total length = 192 bytes.
    let mut elf = [0u8; 192];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[40..48].copy_from_slice(&128u64.to_le_bytes()); // e_shoff
    elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    elf[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum
                                                      // Section 0: PROGBITS (type 1), offset 64, size 64
    elf[128 + 4..128 + 8].copy_from_slice(&1u32.to_le_bytes());
    elf[128 + 24..128 + 32].copy_from_slice(&64u64.to_le_bytes());
    elf[128 + 32..128 + 40].copy_from_slice(&64u64.to_le_bytes());
    // SAFETY: Valid 192-byte synthetic ELF64 buffer.
    assert_eq!(
        unsafe { parse_elf64_cubin_len_from_ptr(elf.as_ptr()) },
        Some(192)
    );
    let extracted = unsafe { extract_module_image(elf.as_ptr().cast(), 0) }.unwrap();
    assert_eq!(extracted.len(), 192);

    // 2. Modern CUDA fatbin (0xBA55ED50): headerSize = 16, fatSize = 80 -> total 96 bytes.
    let mut fat = [0xAAu8; 96];
    fat[0..4].copy_from_slice(&FATBIN_MAGIC_MODERN.to_le_bytes());
    fat[4..6].copy_from_slice(&1u16.to_le_bytes());
    fat[6..8].copy_from_slice(&16u16.to_le_bytes());
    fat[8..16].copy_from_slice(&80u64.to_le_bytes());
    assert_eq!(parse_fatbin_header_len(&fat), Some(96));
    let extracted_fat = unsafe { extract_module_image(fat.as_ptr().cast(), 0) }.unwrap();
    assert_eq!(extracted_fat.len(), 96);

    // 3. Legacy CUDA fatbin (0x1EE55A01): headerSize = 16, fatSize = 32 -> total 48 bytes.
    let mut legacy = [0xBBu8; 48];
    legacy[0..4].copy_from_slice(&FATBIN_MAGIC_LEGACY.to_le_bytes());
    legacy[6..8].copy_from_slice(&16u16.to_le_bytes());
    legacy[8..16].copy_from_slice(&32u64.to_le_bytes());
    assert_eq!(parse_fatbin_header_len(&legacy), Some(48));
}

#[test]
fn get_proc_address_v1_vs_v2_and_ctx_unbinding() {
    let mut pfn: *mut c_void = std::ptr::null_mut();
    // Existing symbol
    assert_eq!(
        unsafe { cuGetProcAddress(c"cuDeviceGetUuid_v2".as_ptr(), &mut pfn, 12060, 0) },
        CUDA_SUCCESS
    );
    assert!(!pfn.is_null());

    // Missing symbol: v1 returns CUDA_ERROR_NOT_FOUND (500)
    assert_eq!(
        unsafe { cuGetProcAddress(c"cuDefinitelyMissingSymbol".as_ptr(), &mut pfn, 12060, 0) },
        CUDA_ERROR_NOT_FOUND
    );
    assert!(pfn.is_null());

    // Missing symbol: v2 returns CUDA_SUCCESS and sets symbol_status = 1
    let mut status: c_int = -1;
    assert_eq!(
        unsafe {
            cuGetProcAddress_v2(
                c"cuDefinitelyMissingSymbol".as_ptr(),
                &mut pfn,
                12060,
                0,
                &mut status,
            )
        },
        CUDA_SUCCESS
    );
    assert!(pfn.is_null());
    assert_eq!(status, CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);

    // `cuCtxSetCurrent(NULL)` unbinds thread context instead of falling back to `default_ctx`.
    unsafe {
        assert_eq!(cuCtxSetCurrent(handle_from_id(42)), CUDA_SUCCESS);
        let mut cur: CuContext = std::ptr::null_mut();
        assert_eq!(cuCtxGetCurrent(&mut cur), CUDA_SUCCESS);
        assert_eq!(id_from_handle(cur), 42);
        assert_eq!(cuCtxSetCurrent(std::ptr::null_mut()), CUDA_SUCCESS);
        assert_eq!(cuCtxGetCurrent(&mut cur), CUDA_SUCCESS);
        assert!(cur.is_null());
    }
}

#[test]
fn cuda_shim_roundtrip_over_shm() {
    let _serial = CUDA_GLOBAL_STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_client_state();
    let host_region = ShmRegion::create_memfd("helios-cuda-test", 64 * 1024 * 1024).unwrap();
    let guest_region = host_region.clone();
    let mut host =
        ShmHostSession::init(host_region, ShmLayoutConfig::compact_for_testing(1)).unwrap();

    let server = thread::spawn(move || {
        while host.poll_guest_handshake().is_none() {
            thread::sleep(Duration::from_millis(1));
        }
        let mut ch = host.take_queue_channel(0, None).unwrap();
        let mut buf = Vec::new();
        let mut stored: Vec<u8> = Vec::new();
        for _ in 0..8 {
            let hdr = ch
                .cmd_rx
                .pop_blocking(&mut buf, Some(Duration::from_secs(2)))
                .unwrap()
                .unwrap();
            let body = &buf[helios_shm::HeliosPacketHeader::SIZE..];
            let mut r = BinReader::new(body);
            let req = CudaRpcReq::decode(hdr.opcode, &mut r).unwrap();
            let resp = match req {
                CudaRpcReq::Init { .. } => CudaRpcResp::Status { cu_result: 0 },
                CudaRpcReq::DeviceGetCount => CudaRpcResp::I32 {
                    cu_result: 0,
                    value: 1,
                },
                CudaRpcReq::DeviceGetName { .. } => CudaRpcResp::Name {
                    cu_result: 0,
                    name: "Infinibay Helios (Mock RTX A5000)".to_owned(),
                },
                CudaRpcReq::CtxCreate { .. } => CudaRpcResp::U64 {
                    cu_result: 0,
                    value: 7,
                },
                CudaRpcReq::MemAlloc { byte_size, .. } => {
                    stored.resize(byte_size as usize, 0);
                    CudaRpcResp::U64 {
                        cu_result: 0,
                        value: 0x1000_0000,
                    }
                }
                CudaRpcReq::MemcpyHtoD { data, .. } => {
                    stored = data;
                    CudaRpcResp::Status { cu_result: 0 }
                }
                CudaRpcReq::MemcpyDtoH { .. } => CudaRpcResp::Data {
                    cu_result: 0,
                    data: stored.clone(),
                },
                CudaRpcReq::MemFree { .. } => CudaRpcResp::Status { cu_result: 0 },
                _ => CudaRpcResp::Status { cu_result: 0 },
            };
            let mut w = BinWriter::new();
            resp.encode(&mut w).unwrap();
            ch.comp_tx
                .push_blocking(
                    hdr.opcode,
                    0,
                    hdr.seq_id,
                    hdr.context_id,
                    w.as_slice(),
                    None,
                )
                .unwrap();
            ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
        }
    });

    let guest = ShmGuestSession::attach(
        guest_region,
        FEAT_COHERENT_SHM | FEAT_BULK_ARENA | FEAT_MULTI_QUEUE | FEAT_TIMELINE_SLOTS,
        1,
        Duration::from_secs(3),
    )
    .unwrap();
    let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
    assert_eq!(init_with_transport(transport), CUDA_SUCCESS);

    unsafe {
        let mut count = 0;
        assert_eq!(cuDeviceGetCount(&mut count), CUDA_SUCCESS);
        assert_eq!(count, 1);

        let mut name_buf = [0 as c_char; 128];
        assert_eq!(cuDeviceGetName(name_buf.as_mut_ptr(), 128, 0), CUDA_SUCCESS);
        let name = CStr::from_ptr(name_buf.as_ptr()).to_str().unwrap();
        assert!(name.contains("Infinibay Helios"));

        let mut ctx: CuContext = std::ptr::null_mut();
        assert_eq!(cuCtxCreate_v2(&mut ctx, 0, 0), CUDA_SUCCESS);
        assert!(!ctx.is_null());

        let mut dptr: CuDevicePtr = 0;
        assert_eq!(cuMemAlloc_v2(&mut dptr, 16), CUDA_SUCCESS);
        assert_eq!(dptr, 0x1000_0000);

        let src = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        assert_eq!(
            cuMemcpyHtoD_v2(dptr, src.as_ptr().cast(), src.len()),
            CUDA_SUCCESS
        );
        let mut dst = [0u8; 16];
        assert_eq!(
            cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), dptr, dst.len()),
            CUDA_SUCCESS
        );
        assert_eq!(dst, src);
        assert_eq!(cuMemFree_v2(dptr), CUDA_SUCCESS);
    }

    server.join().unwrap();
    reset_client_state();
}

#[test]
fn failed_init_releases_transport_lease_and_uninitialized_state_is_rejected() {
    let _serial = CUDA_GLOBAL_STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_client_state();

    let host_region = ShmRegion::create_memfd("helios-cuda-fail-init", 32 * 1024 * 1024).unwrap();
    let guest_region = host_region.clone();
    let mut host =
        ShmHostSession::init(host_region, ShmLayoutConfig::compact_for_testing(1)).unwrap();

    let server = thread::spawn(move || {
        while host.poll_guest_handshake().is_none() {
            thread::sleep(Duration::from_millis(1));
        }
        let mut ch = host.take_queue_channel(0, None).unwrap();
        let mut buf = Vec::new();
        let hdr = ch
            .cmd_rx
            .pop_blocking(&mut buf, Some(Duration::from_secs(2)))
            .unwrap()
            .unwrap();
        // Simulate AMD/Intel host rejecting CUDA init with CUDA_ERROR_NO_DEVICE (100).
        let resp = CudaRpcResp::Status {
            cu_result: CUDA_ERROR_NO_DEVICE,
        };
        let mut w = BinWriter::new();
        resp.encode(&mut w).unwrap();
        ch.comp_tx
            .push_blocking(
                hdr.opcode,
                0,
                hdr.seq_id,
                hdr.context_id,
                w.as_slice(),
                None,
            )
            .unwrap();
        ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
    });

    let guest = ShmGuestSession::attach(
        guest_region,
        FEAT_COHERENT_SHM | FEAT_BULK_ARENA | FEAT_MULTI_QUEUE | FEAT_TIMELINE_SLOTS,
        1,
        Duration::from_secs(3),
    )
    .unwrap();
    let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
    assert_eq!(
        init_with_transport(Arc::clone(&transport)),
        CUDA_ERROR_NO_DEVICE
    );
    server.join().unwrap();

    // Global state MUST be cleared so the SHM broker lease is immediately released!
    assert!(state_lock().lock().is_none());
    assert_eq!(
        Arc::strong_count(&transport),
        1,
        "failed Init must not retain Arc<TransportClient> in global state"
    );

    // Even if an uninitialized ClientState somehow exists, entrypoints MUST reject it with
    // CUDA_ERROR_NOT_INITIALIZED instead of issuing RPCs or allocating host memory.
    {
        let mut guard = state_lock().lock();
        *guard = Some(CudaClientState {
            transport: Arc::clone(&transport),
            initialized: false,
            ctx_ordinals: HashMap::new(),
            primary_ctxs: HashMap::new(),
            primary_ctx_flags: HashMap::new(),
            default_ctx: 0,
            func_params: HashMap::new(),
            module_funcs: HashMap::new(),
            host_allocs: HashMap::new(),
        });
    }
    assert!(matches!(active_transport(), Err(CUDA_ERROR_NOT_INITIALIZED)));
    unsafe {
        let mut ptr_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            cuMemAllocHost_v2(&mut ptr_out, 64),
            CUDA_ERROR_NOT_INITIALIZED
        );
        let mut pctx: CuContext = std::ptr::null_mut();
        assert_eq!(
            cuDevicePrimaryCtxRetain(&mut pctx, 0),
            CUDA_ERROR_NOT_INITIALIZED
        );
        let mut flags = 0u32;
        let mut active = 0i32;
        assert_eq!(
            cuDevicePrimaryCtxGetState(0, &mut flags, &mut active),
            CUDA_ERROR_NOT_INITIALIZED
        );
    }
    reset_client_state();
}

#[test]
fn launch_kernel_without_param_layout_returns_not_supported_instead_of_oob() {
    let _serial = CUDA_GLOBAL_STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_client_state();

    let host_region = ShmRegion::create_memfd("helios-cuda-launch-oob", 32 * 1024 * 1024).unwrap();
    let guest_region = host_region.clone();
    let host =
        ShmHostSession::init(host_region, ShmLayoutConfig::compact_for_testing(1)).unwrap();
    let handshake = thread::spawn(move || {
        while host.poll_guest_handshake().is_none() {
            thread::sleep(Duration::from_millis(1));
        }
        host
    });
    let guest = ShmGuestSession::attach(
        guest_region,
        FEAT_BULK_ARENA | FEAT_MULTI_QUEUE,
        1,
        Duration::from_secs(3),
    )
    .unwrap();
    let _host = handshake.join().unwrap();
    let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
    {
        let mut guard = state_lock().lock();
        *guard = Some(CudaClientState {
            transport,
            initialized: true,
            ctx_ordinals: HashMap::new(),
            primary_ctxs: HashMap::new(),
            primary_ctx_flags: HashMap::new(),
            default_ctx: 1,
            func_params: HashMap::new(), // deliberately NO param layout for function 99!
            module_funcs: HashMap::new(),
            host_allocs: HashMap::new(),
        });
    }
    // Single-element array WITHOUT a trailing NULL sentinel (valid CUDA API contract):
    // old code would scan out of bounds reading past `arg_ptrs[0]`!
    let mut arg0: u64 = 0x1234_5678;
    let mut arg_ptrs: [*mut c_void; 1] = [(&mut arg0 as *mut u64).cast()];
    let rc = unsafe {
        cuLaunchKernel(
            handle_from_id(99),
            1,
            1,
            1,
            32,
            1,
            1,
            0,
            std::ptr::null_mut(),
            arg_ptrs.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc, CUDA_ERROR_NOT_SUPPORTED);
    reset_client_state();
}
