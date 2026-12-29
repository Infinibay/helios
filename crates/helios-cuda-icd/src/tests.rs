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

#[test]
fn driver_version_error_names_module_parse_edges_and_proc_addr_versioning() {
    unsafe {
        // cuDriverGetVersion + null check
        assert_eq!(cuDriverGetVersion(std::ptr::null_mut()), CUDA_ERROR_INVALID_VALUE);
        let mut ver = 0;
        assert_eq!(cuDriverGetVersion(&mut ver), CUDA_SUCCESS);
        assert_eq!(ver, 12060);

        // cuGetErrorName / cuGetErrorString for all known codes + unknown + null check
        assert_eq!(cuGetErrorName(CUDA_SUCCESS, std::ptr::null_mut()), CUDA_ERROR_INVALID_VALUE);
        for &(code, expected) in &[
            (CUDA_SUCCESS, "CUDA_SUCCESS"),
            (CUDA_ERROR_INVALID_VALUE, "CUDA_ERROR_INVALID_VALUE"),
            (CUDA_ERROR_OUT_OF_MEMORY, "CUDA_ERROR_OUT_OF_MEMORY"),
            (CUDA_ERROR_NOT_INITIALIZED, "CUDA_ERROR_NOT_INITIALIZED"),
            (CUDA_ERROR_NO_DEVICE, "CUDA_ERROR_NO_DEVICE"),
            (CUDA_ERROR_INVALID_HANDLE, "CUDA_ERROR_INVALID_HANDLE"),
            (CUDA_ERROR_NOT_FOUND, "CUDA_ERROR_NOT_FOUND"),
            (CUDA_ERROR_NOT_READY, "CUDA_ERROR_NOT_READY"),
            (CUDA_ERROR_NOT_SUPPORTED, "CUDA_ERROR_NOT_SUPPORTED"),
            (9999, "CUDA_ERROR_UNKNOWN"),
        ] {
            let mut s: *const c_char = std::ptr::null();
            assert_eq!(cuGetErrorName(code, &mut s), CUDA_SUCCESS);
            assert_eq!(CStr::from_ptr(s).to_str().unwrap(), expected);
            assert_eq!(cuGetErrorString(code, &mut s), CUDA_SUCCESS);
            assert_eq!(CStr::from_ptr(s).to_str().unwrap(), expected);
        }

        // cuInit rejects non-zero flags immediately
        assert_eq!(cuInit(1), CUDA_ERROR_INVALID_VALUE);

        // cuGetProcAddress version dispatch (v1 < 3020 vs v2 >= 3020) and null checks
        let mut pfn_v1: *mut c_void = std::ptr::null_mut();
        let mut pfn_v2: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            cuGetProcAddress(std::ptr::null(), &mut pfn_v1, 12060, 0),
            CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            cuGetProcAddress_v2(c"cuInit".as_ptr(), std::ptr::null_mut(), 12060, 0, std::ptr::null_mut()),
            CUDA_ERROR_INVALID_VALUE
        );
        for sym in [
            c"cuDeviceTotalMem",
            c"cuMemAlloc",
            c"cuMemFree",
            c"cuMemAllocHost",
            c"cuMemcpyHtoD",
            c"cuMemcpyHtoDAsync",
            c"cuMemcpyDtoH",
            c"cuMemcpyDtoHAsync",
            c"cuMemcpyDtoD",
            c"cuMemcpyDtoDAsync",
            c"cuMemsetD8",
            c"cuMemsetD32",
            c"cuMemGetInfo",
        ] {
            assert_eq!(cuGetProcAddress(sym.as_ptr(), &mut pfn_v1, 3010, 0), CUDA_SUCCESS);
            assert_eq!(cuGetProcAddress(sym.as_ptr(), &mut pfn_v2, 3020, 0), CUDA_SUCCESS);
            assert_ne!(pfn_v1, pfn_v2, "expected distinct v1/v2 fn ptrs for {:?}", sym);
        }

        // module_parse edge cases: null ptr, depth > 2, PTX C-string, fatbin wrapper, ELF with program header & SHT_NOBITS
        assert_eq!(extract_module_image(std::ptr::null(), 0), Err(CUDA_ERROR_INVALID_VALUE));
        let ptx = b".version 7.0\n.target sm_80\n\0";
        assert_eq!(extract_module_image(ptx.as_ptr().cast(), 3), Err(CUDA_ERROR_INVALID_VALUE));
        assert_eq!(extract_module_image(ptx.as_ptr().cast(), 0).unwrap(), ptx);

        // Fatbin wrapper pointing to modern fatbin
        let mut fat = [0xCCu8; 48];
        fat[0..4].copy_from_slice(&FATBIN_MAGIC_MODERN.to_le_bytes());
        fat[6..8].copy_from_slice(&16u16.to_le_bytes());
        fat[8..16].copy_from_slice(&32u64.to_le_bytes());
        #[repr(C)]
        struct Wrapper {
            magic: u32,
            version: u32,
            data: *const c_void,
            unused: *const c_void,
        }
        let wrap = Wrapper {
            magic: FATBIN_WRAPPER_MAGIC,
            version: 1,
            data: fat.as_ptr().cast(),
            unused: std::ptr::null(),
        };
        let unwrapped = extract_module_image((&wrap as *const Wrapper).cast(), 0).unwrap();
        assert_eq!(unwrapped, fat);

        // Invalid fatbin headers
        assert_eq!(parse_fatbin_header_len(&[0u8; 8]), None);
        assert_eq!(parse_fatbin_header_len(&[0u8; 16]), None);
        let mut bad_hdr = [0u8; 16];
        bad_hdr[0..4].copy_from_slice(&FATBIN_MAGIC_MODERN.to_le_bytes());
        bad_hdr[6..8].copy_from_slice(&8u16.to_le_bytes()); // header_size < 16
        assert_eq!(parse_fatbin_header_len(&bad_hdr), None);

        // ELF64 with program header and SHT_NOBITS section (which should be ignored in file length)
        let mut elf = [0u8; 256];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        elf[40..48].copy_from_slice(&128u64.to_le_bytes()); // e_shoff
        elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
        elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        elf[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum
        // Program header: p_offset = 192, p_filesz = 32 => seg_end = 224
        elf[64 + 8..64 + 16].copy_from_slice(&192u64.to_le_bytes());
        elf[64 + 32..64 + 40].copy_from_slice(&32u64.to_le_bytes());
        // Section header: SHT_NOBITS (8), offset = 1000, size = 4096 (must be ignored!)
        elf[128 + 4..128 + 8].copy_from_slice(&8u32.to_le_bytes());
        elf[128 + 24..128 + 32].copy_from_slice(&1000u64.to_le_bytes());
        elf[128 + 32..128 + 40].copy_from_slice(&4096u64.to_le_bytes());
        assert_eq!(parse_elf64_cubin_len_from_ptr(elf.as_ptr()), Some(224));
    }
}

#[test]
fn cuda_full_device_context_memory_module_stream_event_roundtrip() {
    let _serial = CUDA_GLOBAL_STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_client_state();

    let host_region = ShmRegion::create_memfd("helios-cuda-full", 32 * 1024 * 1024).unwrap();
    let guest_region = host_region.clone();
    let mut host =
        ShmHostSession::init(host_region, ShmLayoutConfig::compact_for_testing(1)).unwrap();

    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_s = stop.clone();
    let server = thread::spawn(move || {
        while host.poll_guest_handshake().is_none() {
            thread::sleep(Duration::from_millis(1));
        }
        let mut ch = host.take_queue_channel(0, None).unwrap();
        let mut buf = Vec::new();
        let mut next_ctx = 100u64;
        while !stop_s.load(std::sync::atomic::Ordering::Acquire) {
            let Ok(Some(hdr)) = ch.cmd_rx.pop_blocking(&mut buf, Some(Duration::from_millis(20)))
            else {
                continue;
            };
            let body = &buf[helios_shm::HeliosPacketHeader::SIZE..];
            let mut r = BinReader::new(body);
            let req = CudaRpcReq::decode(hdr.opcode, &mut r).unwrap();
            let resp = match req {
                CudaRpcReq::Init { .. }
                | CudaRpcReq::CtxDestroy { .. }
                | CudaRpcReq::CtxSynchronize { .. }
                | CudaRpcReq::CtxSetLimit { .. }
                | CudaRpcReq::MemFree { .. }
                | CudaRpcReq::MemcpyHtoD { .. }
                | CudaRpcReq::MemcpyHtoDAsync { .. }
                | CudaRpcReq::MemcpyDtoD { .. }
                | CudaRpcReq::MemcpyDtoDAsync { .. }
                | CudaRpcReq::MemsetD8 { .. }
                | CudaRpcReq::MemsetD32 { .. }
                | CudaRpcReq::ModuleUnload { .. }
                | CudaRpcReq::LaunchKernel { .. }
                | CudaRpcReq::StreamDestroy { .. }
                | CudaRpcReq::StreamSynchronize { .. }
                | CudaRpcReq::StreamWaitEvent { .. }
                | CudaRpcReq::StreamQuery { .. }
                | CudaRpcReq::EventDestroy { .. }
                | CudaRpcReq::EventRecord { .. }
                | CudaRpcReq::EventSynchronize { .. }
                | CudaRpcReq::EventQuery { .. } => CudaRpcResp::Status { cu_result: 0 },
                CudaRpcReq::DeviceGetCount => CudaRpcResp::I32 {
                    cu_result: 0,
                    value: 2,
                },
                CudaRpcReq::DeviceGetUuid { .. } => CudaRpcResp::Data {
                    cu_result: 0,
                    data: vec![0x42; 16],
                },
                CudaRpcReq::DeviceGetPciBusId { .. } => CudaRpcResp::Name {
                    cu_result: 0,
                    name: "0000:01:00.0".into(),
                },
                CudaRpcReq::DeviceTotalMem { .. } => CudaRpcResp::U64 {
                    cu_result: 0,
                    value: 8 * 1024 * 1024 * 1024,
                },
                CudaRpcReq::DeviceGetAttribute { attribute, .. } => CudaRpcResp::I32 {
                    cu_result: 0,
                    value: if attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR {
                        8
                    } else {
                        9
                    },
                },
                CudaRpcReq::CtxCreate { .. } => {
                    next_ctx += 1;
                    CudaRpcResp::U64 {
                        cu_result: 0,
                        value: next_ctx,
                    }
                }
                CudaRpcReq::CtxGetLimit { .. } => CudaRpcResp::U64 {
                    cu_result: 0,
                    value: 16384,
                },
                CudaRpcReq::CtxGetStreamPriorityRange { .. } => CudaRpcResp::I32Pair {
                    cu_result: 0,
                    a: 0,
                    b: -5,
                },
                CudaRpcReq::MemAlloc { .. } => CudaRpcResp::U64 {
                    cu_result: 0,
                    value: 0x2000_0000,
                },
                CudaRpcReq::MemcpyDtoH { byte_size, .. }
                | CudaRpcReq::MemcpyDtoHAsync { byte_size, .. } => CudaRpcResp::Data {
                    cu_result: 0,
                    data: vec![0x7A; byte_size as usize],
                },
                CudaRpcReq::MemGetInfo { .. } => CudaRpcResp::MemInfo {
                    cu_result: 0,
                    free_bytes: 4_000_000_000,
                    total_bytes: 8_000_000_000,
                },
                CudaRpcReq::ModuleLoadData { .. } => CudaRpcResp::U64 {
                    cu_result: 0,
                    value: 501,
                },
                CudaRpcReq::ModuleGetFunction { .. } => CudaRpcResp::U64 {
                    cu_result: 0,
                    value: 601,
                },
                CudaRpcReq::FuncGetParamInfo { .. } => CudaRpcResp::ParamInfo {
                    cu_result: 0,
                    offsets: vec![0, 8],
                    sizes: vec![8, 4],
                },
                CudaRpcReq::StreamCreate { .. } => CudaRpcResp::U64 {
                    cu_result: 0,
                    value: 701,
                },
                CudaRpcReq::EventCreate { .. } => CudaRpcResp::U64 {
                    cu_result: 0,
                    value: 801,
                },
                CudaRpcReq::EventElapsedTime { .. } => CudaRpcResp::F32 {
                    cu_result: 0,
                    value: 2.5,
                },
                _ => CudaRpcResp::Status { cu_result: 0 },
            };
            let mut w = BinWriter::new();
            resp.encode(&mut w).unwrap();
            ch.comp_tx
                .push_blocking(hdr.opcode, 0, hdr.seq_id, hdr.context_id, w.as_slice(), None)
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
        // Device APIs
        let mut dev: CuDevice = -1;
        assert_eq!(cuDeviceGet(&mut dev, 1), CUDA_SUCCESS);
        assert_eq!(dev, 1);
        assert_eq!(cuDeviceGet(&mut dev, 5), CUDA_ERROR_INVALID_VALUE);
        assert_eq!(cuDeviceGet(&mut dev, -1), CUDA_ERROR_INVALID_VALUE);

        let mut uuid = [0u8; 16];
        assert_eq!(cuDeviceGetUuid_v2(&mut uuid, 0), CUDA_SUCCESS);
        assert_eq!(uuid, [0x42; 16]);

        let mut bus = [0 as c_char; 32];
        assert_eq!(cuDeviceGetPCIBusId(bus.as_mut_ptr(), 32, 0), CUDA_SUCCESS);
        assert_eq!(CStr::from_ptr(bus.as_ptr()).to_str().unwrap(), "0000:01:00.0");

        let (mut maj, mut min) = (0, 0);
        assert_eq!(cuDeviceComputeCapability(&mut maj, &mut min, 0), CUDA_SUCCESS);
        assert_eq!((maj, min), (8, 9));

        let mut tot64 = 0usize;
        let mut tot32 = 0u32;
        assert_eq!(cuDeviceTotalMem_v2(&mut tot64, 0), CUDA_SUCCESS);
        assert_eq!(cuDeviceTotalMem(&mut tot32, 0), CUDA_SUCCESS);
        assert_eq!(tot64, 8 * 1024 * 1024 * 1024);

        // Primary context retain / flags / state / release / reset + push/pop + limits
        assert_eq!(cuDevicePrimaryCtxSetFlags_v2(0, 7), CUDA_SUCCESS);
        let mut pctx1: CuContext = std::ptr::null_mut();
        let mut pctx2: CuContext = std::ptr::null_mut();
        assert_eq!(cuDevicePrimaryCtxRetain(&mut pctx1, 0), CUDA_SUCCESS);
        assert_eq!(cuDevicePrimaryCtxRetain(&mut pctx2, 0), CUDA_SUCCESS);
        assert_eq!(pctx1, pctx2);
        let (mut fl, mut active) = (0, 0);
        assert_eq!(cuDevicePrimaryCtxGetState(0, &mut fl, &mut active), CUDA_SUCCESS);
        assert_eq!((fl, active), (7, 1));
        assert_eq!(cuCtxPushCurrent_v2(pctx1), CUDA_SUCCESS);
        let mut cur_dev = -1;
        assert_eq!(cuCtxGetDevice(&mut cur_dev), CUDA_SUCCESS);
        assert_eq!(cur_dev, 0);
        let mut api_ver = 0;
        assert_eq!(cuCtxGetApiVersion(pctx1, &mut api_ver), CUDA_SUCCESS);
        assert_eq!(api_ver, 3020);
        let mut lim = 0;
        assert_eq!(cuCtxGetLimit(&mut lim, 0), CUDA_SUCCESS);
        assert_eq!(lim, 16384);
        assert_eq!(cuCtxSetLimit(0, 32768), CUDA_SUCCESS);
        let (mut least, mut greatest) = (1, 1);
        assert_eq!(cuCtxGetStreamPriorityRange(&mut least, &mut greatest), CUDA_SUCCESS);
        assert_eq!((least, greatest), (0, -5));
        assert_eq!(cuCtxSynchronize(), CUDA_SUCCESS);

        // Host pinned alloc/free + async memcpy + memset + meminfo
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(cuMemHostAlloc(&mut host_ptr, 128, 0), CUDA_SUCCESS);
        assert!(!host_ptr.is_null());
        assert_eq!(cuMemFreeHost(host_ptr), CUDA_SUCCESS);
        assert_eq!(cuMemFreeHost(host_ptr), CUDA_ERROR_INVALID_VALUE); // double-free rejected
        assert_eq!(cuMemFreeHost(std::ptr::null_mut()), CUDA_SUCCESS);

        let mut dptr: CuDevicePtr = 0;
        assert_eq!(cuMemAlloc_v2(&mut dptr, 32), CUDA_SUCCESS);
        let src = [0x11u8; 32];
        let mut dst = [0u8; 32];
        assert_eq!(cuMemcpyHtoDAsync_v2(dptr, src.as_ptr().cast(), 32, std::ptr::null_mut()), CUDA_SUCCESS);
        assert_eq!(cuMemcpyDtoHAsync_v2(dst.as_mut_ptr().cast(), dptr, 32, std::ptr::null_mut()), CUDA_SUCCESS);
        assert_eq!(dst, [0x7A; 32]);
        assert_eq!(cuMemcpyDtoD_v2(dptr, dptr, 32), CUDA_SUCCESS);
        assert_eq!(cuMemcpyDtoDAsync_v2(dptr, dptr, 32, std::ptr::null_mut()), CUDA_SUCCESS);
        assert_eq!(cuMemsetD8_v2(dptr, 0xAB, 32), CUDA_SUCCESS);
        assert_eq!(cuMemsetD32_v2(dptr, 0xDEAD_BEEF, 8), CUDA_SUCCESS);
        let (mut free_b, mut total_b) = (0usize, 0usize);
        assert_eq!(cuMemGetInfo_v2(&mut free_b, &mut total_b), CUDA_SUCCESS);
        assert_eq!((free_b, total_b), (4_000_000_000, 8_000_000_000));
        assert_eq!(cuMemFree_v2(dptr), CUDA_SUCCESS);

        // Module, function param layout caching, kernel launch (params & extra), unload eviction
        let ptx = b".version 7.0\0";
        let mut hmod: CuModule = std::ptr::null_mut();
        assert_eq!(cuModuleLoadData(&mut hmod, ptx.as_ptr().cast()), CUDA_SUCCESS);
        let mut hfunc: CuFunction = std::ptr::null_mut();
        assert_eq!(cuModuleGetFunction(&mut hfunc, hmod, c"k".as_ptr()), CUDA_SUCCESS);
        let mut a0: u64 = 0x1000;
        let mut a1: u32 = 42;
        let mut params: [*mut c_void; 2] = [(&mut a0 as *mut u64).cast(), (&mut a1 as *mut u32).cast()];
        assert_eq!(
            cuLaunchKernel(hfunc, 1, 1, 1, 32, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()),
            CUDA_SUCCESS
        );
        // Launch using `extra` buffer
        let mut packed = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut sz = packed.len();
        let mut extra: [*mut c_void; 5] = [
            CU_LAUNCH_PARAM_BUFFER_POINTER as *mut c_void,
            packed.as_mut_ptr().cast(),
            CU_LAUNCH_PARAM_BUFFER_SIZE as *mut c_void,
            (&mut sz as *mut usize).cast(),
            CU_LAUNCH_PARAM_END as *mut c_void,
        ];
        assert_eq!(
            cuLaunchKernel(hfunc, 1, 1, 1, 32, 1, 1, 0, std::ptr::null_mut(), std::ptr::null_mut(), extra.as_mut_ptr()),
            CUDA_SUCCESS
        );
        assert_eq!(cuModuleUnload(hmod), CUDA_SUCCESS);
        // After unload, cached param layout is evicted so launching with `params` returns NOT_SUPPORTED
        assert_eq!(
            cuLaunchKernel(hfunc, 1, 1, 1, 32, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()),
            CUDA_ERROR_NOT_SUPPORTED
        );

        // Streams & Events
        let mut stream: CuStream = std::ptr::null_mut();
        assert_eq!(cuStreamCreate(&mut stream, 0), CUDA_SUCCESS);
        let mut ev: CuEvent = std::ptr::null_mut();
        assert_eq!(cuEventCreate(&mut ev, 0), CUDA_SUCCESS);
        assert_eq!(cuEventRecord(ev, stream), CUDA_SUCCESS);
        assert_eq!(cuStreamWaitEvent(stream, ev, 0), CUDA_SUCCESS);
        assert_eq!(cuStreamQuery(stream), CUDA_SUCCESS);
        assert_eq!(cuStreamSynchronize(stream), CUDA_SUCCESS);
        assert_eq!(cuEventQuery(ev), CUDA_SUCCESS);
        assert_eq!(cuEventSynchronize(ev), CUDA_SUCCESS);
        let mut ms = 0.0f32;
        assert_eq!(cuEventElapsedTime(&mut ms, ev, ev), CUDA_SUCCESS);
        assert_eq!(ms, 2.5);
        assert_eq!(cuEventDestroy_v2(ev), CUDA_SUCCESS);
        assert_eq!(cuStreamDestroy_v2(stream), CUDA_SUCCESS);

        // Pop & release primary ctx
        let mut popped: CuContext = std::ptr::null_mut();
        assert_eq!(cuCtxPopCurrent_v2(&mut popped), CUDA_SUCCESS);
        assert_eq!(popped, pctx1);
        assert_eq!(cuDevicePrimaryCtxRelease_v2(0), CUDA_SUCCESS);
        assert_eq!(cuDevicePrimaryCtxReset_v2(0), CUDA_SUCCESS);
    }

    stop.store(true, std::sync::atomic::Ordering::Release);
    server.join().unwrap();
    reset_client_state();
}
