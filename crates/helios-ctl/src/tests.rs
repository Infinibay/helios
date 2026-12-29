use crate::binder::{bind_path, inspect_status, rebind_all, unbind_path, BindOptions};
use crate::ledger::{ApiProfile, BindingsLedger};
use crate::pe::{parse_pe_bytes, PeArch};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "helios-ctl-test-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Builds a synthetic minimal valid PE32 / PE32+ executable with optional static imports,
/// delay imports, and export symbol names for deterministic cross-platform unit testing.
fn build_synthetic_pe(
    arch: PeArch,
    static_imports: &[&str],
    delay_imports: &[&str],
    exports: &[&str],
) -> Vec<u8> {
    let pe_off: usize = 0x80;
    let opt_size: usize = match arch {
        PeArch::X64 => 240,
        PeArch::X32 => 224,
    };
    let sections_off = pe_off + 4 + 20 + opt_size;
    let raw_off: usize = 0x400;
    let rdata_rva: u32 = 0x1000;

    let mut rdata = Vec::<u8>::new();
    let push_cstr = |buf: &mut Vec<u8>, s: &str| -> u32 {
        let rva = rdata_rva + buf.len() as u32;
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
        rva
    };

    // Static import descriptors (20 bytes each + zero terminator)
    let mut imp_rva = 0u32;
    let mut imp_size = 0u32;
    if !static_imports.is_empty() {
        let name_rvas: Vec<u32> = static_imports
            .iter()
            .map(|n| push_cstr(&mut rdata, n))
            .collect();
        imp_rva = rdata_rva + rdata.len() as u32;
        for nr in name_rvas {
            rdata.extend_from_slice(&0u32.to_le_bytes()); // OriginalFirstThunk
            rdata.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
            rdata.extend_from_slice(&0u32.to_le_bytes()); // ForwarderChain
            rdata.extend_from_slice(&nr.to_le_bytes()); // Name
            rdata.extend_from_slice(&1u32.to_le_bytes()); // FirstThunk (non-zero)
        }
        rdata.extend_from_slice(&[0u8; 20]);
        imp_size = (rdata_rva + rdata.len() as u32) - imp_rva;
    }

    // Delay import descriptors (32 bytes each + zero terminator)
    let mut delay_rva = 0u32;
    let mut delay_size = 0u32;
    if !delay_imports.is_empty() {
        let name_rvas: Vec<u32> = delay_imports
            .iter()
            .map(|n| push_cstr(&mut rdata, n))
            .collect();
        delay_rva = rdata_rva + rdata.len() as u32;
        for nr in name_rvas {
            rdata.extend_from_slice(&1u32.to_le_bytes()); // grAttrs = dlattrRva (bit 0)
            rdata.extend_from_slice(&nr.to_le_bytes()); // rvaDLLName
            rdata.extend_from_slice(&[0u8; 24]);
        }
        rdata.extend_from_slice(&[0u8; 32]);
        delay_size = (rdata_rva + rdata.len() as u32) - delay_rva;
    }

    // Export directory (40 bytes) + Name Pointer Table
    let mut exp_rva = 0u32;
    let mut exp_size = 0u32;
    if !exports.is_empty() {
        let sym_rvas: Vec<u32> = exports.iter().map(|s| push_cstr(&mut rdata, s)).collect();
        let names_tbl_rva = rdata_rva + rdata.len() as u32;
        for sr in &sym_rvas {
            rdata.extend_from_slice(&sr.to_le_bytes());
        }
        exp_rva = rdata_rva + rdata.len() as u32;
        let mut dir = [0u8; 40];
        dir[24..28].copy_from_slice(&(sym_rvas.len() as u32).to_le_bytes()); // NumberOfNames
        dir[32..36].copy_from_slice(&names_tbl_rva.to_le_bytes()); // AddressOfNames
        rdata.extend_from_slice(&dir);
        exp_size = 40;
    }

    if rdata.len() < 0x200 {
        rdata.resize(0x200, 0);
    }

    let mut img = vec![0u8; raw_off + rdata.len()];
    // DOS header
    img[0..2].copy_from_slice(b"MZ");
    img[0x3c..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());

    // PE signature + COFF header
    img[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
    let coff = pe_off + 4;
    let machine: u16 = match arch {
        PeArch::X64 => 0x8664,
        PeArch::X32 => 0x014c,
    };
    img[coff..coff + 2].copy_from_slice(&machine.to_le_bytes());
    img[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections
    img[coff + 16..coff + 18].copy_from_slice(&(opt_size as u16).to_le_bytes());

    // Optional header
    let opt = coff + 20;
    let (magic, dd_rel): (u16, usize) = match arch {
        PeArch::X64 => (0x020b, 112),
        PeArch::X32 => (0x010b, 96),
    };
    img[opt..opt + 2].copy_from_slice(&magic.to_le_bytes());
    img[opt + dd_rel - 4..opt + dd_rel].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    let dd = opt + dd_rel;
    // Dir 0: Export
    img[dd..dd + 4].copy_from_slice(&exp_rva.to_le_bytes());
    img[dd + 4..dd + 8].copy_from_slice(&exp_size.to_le_bytes());
    // Dir 1: Import
    img[dd + 8..dd + 12].copy_from_slice(&imp_rva.to_le_bytes());
    img[dd + 12..dd + 16].copy_from_slice(&imp_size.to_le_bytes());
    // Dir 13: Delay Import
    img[dd + 13 * 8..dd + 13 * 8 + 4].copy_from_slice(&delay_rva.to_le_bytes());
    img[dd + 13 * 8 + 4..dd + 13 * 8 + 8].copy_from_slice(&delay_size.to_le_bytes());

    // Section header `.rdata`
    img[sections_off..sections_off + 6].copy_from_slice(b".rdata");
    let raw_sz = rdata.len() as u32;
    img[sections_off + 8..sections_off + 12].copy_from_slice(&raw_sz.to_le_bytes());
    img[sections_off + 12..sections_off + 16].copy_from_slice(&rdata_rva.to_le_bytes());
    img[sections_off + 16..sections_off + 20].copy_from_slice(&raw_sz.to_le_bytes());
    img[sections_off + 20..sections_off + 24].copy_from_slice(&(raw_off as u32).to_le_bytes());

    img[raw_off..].copy_from_slice(&rdata);
    img
}

fn seed_helios_runtimes(helios_dir: &Path, tag: &str) {
    for arch in ["x64", "x32"] {
        let dxvk = helios_dir.join("dxvk").join(arch);
        let vkd3d = helios_dir.join("vkd3d").join(arch);
        let zink = helios_dir.join("zink").join(arch);
        fs::create_dir_all(&dxvk).unwrap();
        fs::create_dir_all(&vkd3d).unwrap();
        fs::create_dir_all(&zink).unwrap();

        for dll in [
            "dxgi.dll",
            "d3d11.dll",
            "d3d10core.dll",
            "d3d9.dll",
            "d3d8.dll",
        ] {
            fs::write(dxvk.join(dll), format!("helios-{tag}-{arch}-{dll}")).unwrap();
        }
        for dll in ["d3d12.dll", "d3d12core.dll"] {
            fs::write(vkd3d.join(dll), format!("helios-{tag}-{arch}-{dll}")).unwrap();
        }
        for dll in ["opengl32.dll", "libgallium_wgl.dll"] {
            fs::write(zink.join(dll), format!("helios-{tag}-{arch}-{dll}")).unwrap();
        }
    }
    fs::create_dir_all(helios_dir.join("bin")).unwrap();
    fs::write(helios_dir.join("bin").join("helios_vk_icd.dll"), b"icd64").unwrap();
    fs::write(
        helios_dir.join("dxvk").join("dxvk.conf"),
        b"dxgi.hideNvidiaGpu = False\n",
    )
    .unwrap();
}

#[test]
fn parses_pe64_and_pe32_imports_delay_imports_and_agility_exports() {
    let pe64 = build_synthetic_pe(
        PeArch::X64,
        &["KERNEL32.dll", "dxgi.dll", "d3d12.dll"],
        &["vulkan-1.dll"],
        &["D3D12SDKVersion", "D3D12SDKPath"],
    );
    let info = parse_pe_bytes(&pe64).expect("valid PE64");
    assert_eq!(info.arch, PeArch::X64);
    assert!(info.exports_d3d12_agility);
    assert!(info.imports_graphics_api());
    assert!(info.imports_any(&["DXGI.DLL"]));
    assert!(info.imports_any(&["vulkan-1.dll"]));

    let pe32 = build_synthetic_pe(PeArch::X32, &["KERNEL32.dll", "USER32.dll"], &[], &[]);
    let info32 = parse_pe_bytes(&pe32).expect("valid PE32");
    assert_eq!(info32.arch, PeArch::X32);
    assert!(!info32.exports_d3d12_agility);
    assert!(!info32.imports_graphics_api());

    assert!(parse_pe_bytes(b"not a pe file").is_none());
}

#[test]
fn recursive_bind_skips_jre_and_d3d12_agility_dir_and_preserves_backups() {
    let tmp = TempDir::new("3dmark-tree");
    let helios_dir = tmp.path().join("helios");
    let ledger_path = tmp.path().join("bindings.json");
    seed_helios_runtimes(&helios_dir, "v1");

    // Simulate a realistic 3DMark directory hierarchy:
    // - 3DMark/bin/x64: 3DMark.exe (CEF UI) + adapter_info.exe (dxgi + d3d12) + pre-existing dxgi.dll
    // - 3DMark/jre/bin: javaw.exe (no graphics imports -> must be skipped!)
    // - 3DMark/dlc/speed-way-test/windows/bin/x64: 3DMarkSpeedWay.exe (d3d12 + Agility SDK)
    // - 3DMark/dlc/speed-way-test/windows/bin/x64/D3D12: D3D12Core.dll (Agility SDK -> must be skipped!)
    // - 3DMark/tools32: legacy32.exe (x86 d3d11)
    let app_root = tmp.path().join("3DMark");
    let ui_dir = app_root.join("bin").join("x64");
    let jre_dir = app_root.join("jre").join("bin");
    let sw_dir = app_root
        .join("dlc")
        .join("speed-way-test")
        .join("windows")
        .join("bin")
        .join("x64");
    let sw_agility = sw_dir.join("D3D12");
    let tools32_dir = app_root.join("tools32");

    for d in [&ui_dir, &jre_dir, &sw_dir, &sw_agility, &tools32_dir] {
        fs::create_dir_all(d).unwrap();
    }

    fs::write(
        ui_dir.join("3DMark.exe"),
        build_synthetic_pe(PeArch::X64, &["KERNEL32.dll"], &[], &[]),
    )
    .unwrap();
    fs::write(
        ui_dir.join("adapter_info.exe"),
        build_synthetic_pe(
            PeArch::X64,
            &["dxgi.dll", "d3d12.dll", "vulkan-1.dll"],
            &[],
            &[],
        ),
    )
    .unwrap();
    fs::write(ui_dir.join("libcef.dll"), b"cef").unwrap();
    // Simulate a pre-existing vendor/mod dxgi.dll to verify safe backup + restore.
    fs::write(ui_dir.join("dxgi.dll"), b"original-vendor-dxgi").unwrap();

    fs::write(
        jre_dir.join("javaw.exe"),
        build_synthetic_pe(PeArch::X64, &["KERNEL32.dll", "ADVAPI32.dll"], &[], &[]),
    )
    .unwrap();

    fs::write(
        sw_dir.join("3DMarkSpeedWay.exe"),
        build_synthetic_pe(
            PeArch::X64,
            &["dxgi.dll", "d3d12.dll"],
            &[],
            &["D3D12SDKVersion", "D3D12SDKPath"],
        ),
    )
    .unwrap();
    fs::write(sw_agility.join("D3D12Core.dll"), b"ms-agility-sdk").unwrap();

    fs::write(
        tools32_dir.join("legacy32.exe"),
        build_synthetic_pe(PeArch::X32, &["d3d11.dll", "dxgi.dll"], &[], &[]),
    )
    .unwrap();

    let opts = BindOptions {
        recursive: true,
        api: ApiProfile::Dx,
        with_d3d9: true,
        skip_d3d9_ui: true,
        all_exes: false,
        arch_override: None,
        ..BindOptions::default()
    };
    let outcomes = bind_path(&helios_dir, &ledger_path, &app_root, &opts).unwrap();
    assert_eq!(outcomes.len(), 3, "expected ui_dir, sw_dir, tools32_dir");

    // 1. JRE and D3D12 Agility SDK folders were NOT touched
    assert!(!jre_dir.join("dxgi.dll").exists());
    assert_eq!(
        fs::read(sw_agility.join("D3D12Core.dll")).unwrap(),
        b"ms-agility-sdk"
    );
    assert!(!sw_agility.join("dxgi.dll").exists());

    // 2. UI dir got dxgi/d3d11/d3d10core/d3d12/d3d12core (x64), skipped d3d9.dll, and backed up original dxgi.dll
    assert!(ui_dir.join("dxgi.dll").exists());
    assert!(ui_dir.join("d3d12.dll").exists());
    assert!(ui_dir.join("d3d12core.dll").exists());
    assert!(
        !ui_dir.join("d3d9.dll").exists(),
        "CEF UI dir must skip d3d9.dll"
    );
    assert_eq!(
        fs::read(ui_dir.join("dxgi.dll.helios-bak")).unwrap(),
        b"original-vendor-dxgi"
    );
    assert_eq!(
        fs::read_to_string(ui_dir.join("dxgi.dll")).unwrap(),
        "helios-v1-x64-dxgi.dll"
    );

    // 3. Speed Way workload dir got x64 vkd3d + dxvk (including d3d9 because it's not a UI dir)
    assert_eq!(
        fs::read_to_string(sw_dir.join("d3d12core.dll")).unwrap(),
        "helios-v1-x64-d3d12core.dll"
    );
    assert!(sw_dir.join("d3d9.dll").exists());

    // 4. 32-bit tool dir got x32 DLLs
    assert_eq!(
        fs::read_to_string(tools32_dir.join("d3d11.dll")).unwrap(),
        "helios-v1-x32-d3d11.dll"
    );

    // 5. Rebind after upgrading Helios runtimes refreshes all dirs while preserving backups
    seed_helios_runtimes(&helios_dir, "v2");
    let rebind = rebind_all(&helios_dir, &ledger_path).unwrap();
    assert_eq!(rebind.rebound_dirs, 3);
    assert_eq!(rebind.pruned_dirs, 0);
    assert_eq!(
        fs::read_to_string(sw_dir.join("d3d12.dll")).unwrap(),
        "helios-v2-x64-d3d12.dll"
    );
    assert_eq!(
        fs::read(ui_dir.join("dxgi.dll.helios-bak")).unwrap(),
        b"original-vendor-dxgi"
    );

    // 6. Status reports healthy runtimes and 3 bindings
    let status = inspect_status(&helios_dir, &ledger_path).unwrap();
    assert!(status.icd_x64_present);
    assert!(status.dxvk_conf_present);
    assert_eq!(status.bindings.len(), 3);
    assert!(status
        .bindings
        .iter()
        .all(|b| b.dir_exists && b.present_files == b.total_files));

    // 7. Unbind root cleans every bound subdir AND restores original dxgi.dll backup
    let unbind = unbind_path(&ledger_path, Some(&app_root)).unwrap();
    assert_eq!(unbind.unbound_dirs, 3);
    assert_eq!(unbind.restored_backups, 1);
    assert_eq!(
        fs::read(ui_dir.join("dxgi.dll")).unwrap(),
        b"original-vendor-dxgi"
    );
    assert!(!ui_dir.join("dxgi.dll.helios-bak").exists());
    assert!(!ui_dir.join("d3d12.dll").exists());
    assert!(!sw_dir.join("d3d12.dll").exists());
    assert!(!tools32_dir.join("d3d11.dll").exists());

    let ledger = BindingsLedger::load(&ledger_path).unwrap();
    assert!(ledger.bindings.is_empty());
}

#[test]
fn narrowing_profile_restores_obsolete_backups_and_rebind_prunes_deleted_dirs() {
    let tmp = TempDir::new("narrow-prune");
    let helios_dir = tmp.path().join("helios");
    let ledger_path = tmp.path().join("bindings.json");
    seed_helios_runtimes(&helios_dir, "v1");

    let app_a = tmp.path().join("app_a");
    let app_b = tmp.path().join("app_b");
    fs::create_dir_all(&app_a).unwrap();
    fs::create_dir_all(&app_b).unwrap();

    fs::write(
        app_a.join("game.exe"),
        build_synthetic_pe(PeArch::X64, &["d3d11.dll", "d3d12.dll"], &[], &[]),
    )
    .unwrap();
    fs::write(app_a.join("d3d11.dll"), b"vendor-d3d11").unwrap();

    fs::write(
        app_b.join("app_b.exe"),
        build_synthetic_pe(PeArch::X64, &["dxgi.dll"], &[], &[]),
    )
    .unwrap();

    // Bind app_a with default --api dx (places dxgi, d3d11, d3d10core, d3d12, d3d12core)
    let out_a = bind_path(
        &helios_dir,
        &ledger_path,
        &app_a.join("game.exe"),
        &BindOptions::default(),
    )
    .unwrap();
    assert_eq!(out_a.len(), 1);
    assert_eq!(out_a[0].backed_up, 1);
    assert!(app_a.join("d3d11.dll.helios-bak").exists());

    // Bind app_b
    bind_path(&helios_dir, &ledger_path, &app_b, &BindOptions::default()).unwrap();

    // Narrow app_a from `dx` -> `dx12`: d3d11.dll is dropped AND vendor-d3d11 backup is restored!
    let dx12_opts = BindOptions {
        api: ApiProfile::Dx12,
        ..BindOptions::default()
    };
    bind_path(&helios_dir, &ledger_path, &app_a, &dx12_opts).unwrap();
    assert_eq!(fs::read(app_a.join("d3d11.dll")).unwrap(), b"vendor-d3d11");
    assert!(!app_a.join("d3d11.dll.helios-bak").exists());
    assert!(!app_a.join("d3d10core.dll").exists());
    assert!(app_a.join("d3d12.dll").exists());
    assert!(app_a.join("d3d12core.dll").exists());

    // Delete app_b on disk and run `rebind`: stale entry must be pruned cleanly.
    fs::remove_dir_all(&app_b).unwrap();
    let rebind = rebind_all(&helios_dir, &ledger_path).unwrap();
    assert_eq!(rebind.rebound_dirs, 1);
    assert_eq!(rebind.pruned_dirs, 1);

    // `unbind --all` cleans up remaining bindings.
    let unbind = unbind_path(&ledger_path, None).unwrap();
    assert_eq!(unbind.unbound_dirs, 1);
    assert!(!app_a.join("d3d12.dll").exists());
    assert_eq!(fs::read(app_a.join("d3d11.dll")).unwrap(), b"vendor-d3d11");
}

#[test]
fn recursive_all_exes_and_arch_override_bind_non_iat_loaders() {
    let tmp = TempDir::new("all-exes");
    let helios_dir = tmp.path().join("helios");
    let ledger_path = tmp.path().join("bindings.json");
    seed_helios_runtimes(&helios_dir, "v1");

    let app_dir = tmp.path().join("dynamic_loader_app");
    fs::create_dir_all(&app_dir).unwrap();
    // Executable that only statically imports KERNEL32 (uses LoadLibraryA at runtime)
    fs::write(
        app_dir.join("loader.exe"),
        build_synthetic_pe(PeArch::X32, &["KERNEL32.dll"], &[], &[]),
    )
    .unwrap();

    // Without --all-exes, recursive scan skips non-graphics-importing dir
    let skip_opts = BindOptions {
        recursive: true,
        all_exes: false,
        ..BindOptions::default()
    };
    let skipped = bind_path(&helios_dir, &ledger_path, &app_dir, &skip_opts).unwrap();
    assert!(skipped.is_empty());

    // With --all-exes, it binds using detected x32 arch
    let all_opts = BindOptions {
        recursive: true,
        all_exes: true,
        ..BindOptions::default()
    };
    let bound = bind_path(&helios_dir, &ledger_path, &app_dir, &all_opts).unwrap();
    assert_eq!(bound.len(), 1);
    assert_eq!(bound[0].arch, PeArch::X32);
    assert_eq!(
        fs::read_to_string(app_dir.join("dxgi.dll")).unwrap(),
        "helios-v1-x32-dxgi.dll"
    );

    // Explicit --arch x64 override replaces with x64 DLLs
    let x64_opts = BindOptions {
        recursive: true,
        all_exes: true,
        arch_override: Some(PeArch::X64),
        ..BindOptions::default()
    };
    let bound64 = bind_path(&helios_dir, &ledger_path, &app_dir, &x64_opts).unwrap();
    assert_eq!(bound64[0].arch, PeArch::X64);
    assert_eq!(
        fs::read_to_string(app_dir.join("dxgi.dll")).unwrap(),
        "helios-v1-x64-dxgi.dll"
    );
}

#[test]
fn recursive_bind_binds_dxgi_for_vulkan_and_dynamic_loadlibrary_workloads() {
    let tmp = TempDir::new("solar-bay-vulkan");
    let helios_dir = tmp.path().join("helios");
    let ledger_path = tmp.path().join("bindings.json");
    seed_helios_runtimes(&helios_dir, "v1");

    let app_root = tmp.path().join("3DMark");
    // Case 1: Native Vulkan exe statically importing `vulkan-1.dll` (dynamically loads dxgi at runtime)
    let vk_static_dir = app_root
        .join("dlc")
        .join("solar-bay-static")
        .join("windows")
        .join("bin")
        .join("x64");
    // Case 2: Native Vulkan exe using `volk` (`LoadLibraryA("vulkan-1.dll")` in `.rdata`, no static IAT)
    let vk_volk_dir = app_root
        .join("dlc")
        .join("solar-bay-volk")
        .join("windows")
        .join("bin")
        .join("x64");
    // Case 3: Thin launcher exe + sibling engine DLL that imports `vulkan-1.dll`
    let vk_engine_dir = app_root
        .join("dlc")
        .join("solar-bay-engine")
        .join("windows")
        .join("bin")
        .join("x64");

    for d in [&vk_static_dir, &vk_volk_dir, &vk_engine_dir] {
        fs::create_dir_all(d).unwrap();
    }

    fs::write(
        vk_static_dir.join("3DMarkSolarBay.exe"),
        build_synthetic_pe(PeArch::X64, &["KERNEL32.dll", "vulkan-1.dll"], &[], &[]),
    )
    .unwrap();

    // Embed NUL-terminated "vulkan-1.dll\0" in `.rdata` without putting it in the IAT
    let mut volk_pe = build_synthetic_pe(PeArch::X64, &["KERNEL32.dll"], &[], &[]);
    let marker = b"vulkan-1.dll\0";
    let insert_at = volk_pe.len() - 64;
    volk_pe[insert_at..insert_at + marker.len()].copy_from_slice(marker);
    fs::write(vk_volk_dir.join("3DMarkSolarBay.exe"), volk_pe).unwrap();

    fs::write(
        vk_engine_dir.join("3DMarkSolarBay.exe"),
        build_synthetic_pe(PeArch::X64, &["KERNEL32.dll", "solar_engine.dll"], &[], &[]),
    )
    .unwrap();
    fs::write(
        vk_engine_dir.join("solar_engine.dll"),
        build_synthetic_pe(PeArch::X64, &["KERNEL32.dll", "vulkan-1.dll"], &[], &[]),
    )
    .unwrap();

    let opts = BindOptions {
        recursive: true,
        api: ApiProfile::Dx,
        with_d3d9: true, // even with --with-d3d9, Vulkan-only dirs must NOT get d3d9.dll
        skip_d3d9_ui: true,
        all_exes: false,
        arch_override: None,
        ..BindOptions::default()
    };
    let outcomes = bind_path(&helios_dir, &ledger_path, &app_root, &opts).unwrap();
    assert_eq!(
        outcomes.len(),
        3,
        "all 3 Solar Bay Vulkan dirs must be bound"
    );

    for dir in [&vk_static_dir, &vk_volk_dir, &vk_engine_dir] {
        assert_eq!(
            fs::read_to_string(dir.join("dxgi.dll")).unwrap(),
            "helios-v1-x64-dxgi.dll"
        );
        assert!(
            !dir.join("d3d9.dll").exists(),
            "Vulkan-only workload dir must not receive d3d9.dll"
        );
        assert!(
            !dir.join("d3d12.dll").exists(),
            "Vulkan-only workload dir only needs dxgi.dll"
        );
    }
}

#[test]
fn parses_modern_and_legacy_steam_libraryfolders_vdf() {
    use crate::steam::parse_library_folders_vdf;

    let modern = r#"
// Steam library config
"libraryfolders"
{
	"0"
	{
		"path"		"C:\\Program Files (x86)\\Steam"
		"label"		""
		"apps"
		{
			"223850"		"123456789"
			"251570"		"987654321"
		}
	}
	"1"
	{
		"path"		"D:\\SteamLibrary"
		"label"		"Games"
	}
}
"#;
    let parsed = parse_library_folders_vdf(modern);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0], PathBuf::from(r"C:\Program Files (x86)\Steam"));
    assert_eq!(parsed[1], PathBuf::from(r"D:\SteamLibrary"));

    let legacy = r#"
"LibraryFolders"
{
	"TimeNextStatsReport"		"1700000000"
	"1"		"E:\\Games\\SteamLib"
	"2"		"F:\\MoreGames"
}
"#;
    let parsed_legacy = parse_library_folders_vdf(legacy);
    assert_eq!(parsed_legacy.len(), 2);
    assert_eq!(parsed_legacy[0], PathBuf::from(r"E:\Games\SteamLib"));
    assert_eq!(parsed_legacy[1], PathBuf::from(r"F:\MoreGames"));
}

#[test]
fn bind_steam_discovers_vdf_libraries_binds_unity_and_skips_redist_with_dry_run_and_only_new() {
    use crate::steam::bind_steam_libraries;

    let tmp = TempDir::new("steam-auto");
    let helios_dir = tmp.path().join("helios");
    let ledger_path = tmp.path().join("bindings.json");
    seed_helios_runtimes(&helios_dir, "v1");

    let steam_root = tmp.path().join("Steam");
    let lib2 = tmp.path().join("SteamLibrary2");
    let game_7dtd = steam_root
        .join("steamapps")
        .join("common")
        .join("7 Days To Die");
    let redist = steam_root
        .join("steamapps")
        .join("common")
        .join("Steamworks Shared");
    let game_witness = lib2.join("steamapps").join("common").join("The Witness");

    for d in [&game_7dtd, &redist, &game_witness] {
        fs::create_dir_all(d).unwrap();
    }

    // Write libraryfolders.vdf referencing both steam_root and lib2
    let vdf = format!(
        "\"libraryfolders\"\n{{\n  \"0\"\n  {{\n    \"path\" \"{}\"\n  }}\n  \"1\"\n  {{\n    \"path\" \"{}\"\n  }}\n}}\n",
        steam_root.to_string_lossy().replace('\\', "\\\\"),
        lib2.to_string_lossy().replace('\\', "\\\\"),
    );
    fs::write(steam_root.join("steamapps").join("libraryfolders.vdf"), vdf).unwrap();

    // 7 Days to Die: Unity thin .exe + UnityPlayer.dll importing d3d11.dll/dxgi.dll
    fs::write(
        game_7dtd.join("7DaysToDie.exe"),
        build_synthetic_pe(PeArch::X64, &["KERNEL32.dll", "UnityPlayer.dll"], &[], &[]),
    )
    .unwrap();
    fs::write(
        game_7dtd.join("UnityPlayer.dll"),
        build_synthetic_pe(PeArch::X64, &["d3d11.dll", "dxgi.dll"], &[], &[]),
    )
    .unwrap();

    // Steamworks Shared (should be skipped!)
    fs::write(
        redist.join("vcredist.exe"),
        build_synthetic_pe(PeArch::X64, &["dxgi.dll"], &[], &[]),
    )
    .unwrap();

    // The Witness in secondary library
    fs::write(
        game_witness.join("witness64_d3d11.exe"),
        build_synthetic_pe(PeArch::X64, &["d3d11.dll", "dxgi.dll"], &[], &[]),
    )
    .unwrap();

    // 1. Dry-run finds both games without creating any DLLs or ledger
    let dry_opts = BindOptions {
        recursive: true,
        dry_run: true,
        ..BindOptions::default()
    };
    let dry =
        bind_steam_libraries(&helios_dir, &ledger_path, Some(&steam_root), &dry_opts).unwrap();
    assert_eq!(dry.library_roots.len(), 2);
    assert_eq!(
        dry.game_dirs_scanned, 2,
        "Steamworks Shared must be skipped"
    );
    assert_eq!(dry.outcomes.len(), 2);
    assert!(dry.outcomes.iter().all(|o| o.dry_run && o.placed == 5));
    assert!(!game_7dtd.join("dxgi.dll").exists());
    assert!(!ledger_path.exists());

    // 2. Real bind places DLLs in both libraries
    let real_opts = BindOptions {
        recursive: true,
        ..BindOptions::default()
    };
    let bound =
        bind_steam_libraries(&helios_dir, &ledger_path, Some(&steam_root), &real_opts).unwrap();
    assert_eq!(bound.outcomes.len(), 2);
    assert!(game_7dtd.join("dxgi.dll").is_file());
    assert!(game_7dtd.join("d3d11.dll").is_file());
    assert!(game_witness.join("dxgi.dll").is_file());
    assert!(!redist.join("dxgi.dll").exists());

    // 3. Re-running with --only-new skips already healthy games
    let only_new_opts = BindOptions {
        recursive: true,
        only_new: true,
        ..BindOptions::default()
    };
    let second =
        bind_steam_libraries(&helios_dir, &ledger_path, Some(&steam_root), &only_new_opts).unwrap();
    assert_eq!(second.outcomes.len(), 2);
    assert!(second.outcomes.iter().all(|o| o.skipped_already_bound));
}

#[test]
fn cli_parsing_ledger_helpers_status_and_launcher_errors() {
    use crate::launcher::{launch_exe, LaunchOptions};
    use crate::ledger::{is_same_or_subpath, paths_equal, ApiProfile, BindingsLedger, DirBinding};
    use crate::{cmd_bind, cmd_bind_steam, cmd_launch, cmd_rebind, cmd_status, cmd_unbind, parse_arch};

    // parse_arch
    assert_eq!(parse_arch("x64").unwrap(), PeArch::X64);
    assert_eq!(parse_arch("AMD64").unwrap(), PeArch::X64);
    assert_eq!(parse_arch("64").unwrap(), PeArch::X64);
    assert_eq!(parse_arch("x32").unwrap(), PeArch::X32);
    assert_eq!(parse_arch("x86").unwrap(), PeArch::X32);
    assert_eq!(parse_arch("i386").unwrap(), PeArch::X32);
    assert!(parse_arch("arm64").is_err());

    // ApiProfile parse & as_str roundtrip
    for (input, expected, canonical) in [
        ("dx", ApiProfile::Dx, "dx"),
        ("d3d", ApiProfile::Dx, "dx"),
        ("default", ApiProfile::Dx, "dx"),
        ("dxgi", ApiProfile::Dxgi, "dxgi"),
        ("dx12", ApiProfile::Dx12, "dx12"),
        ("d3d12", ApiProfile::Dx12, "dx12"),
        ("dx11", ApiProfile::Dx11, "dx11"),
        ("d3d11", ApiProfile::Dx11, "dx11"),
        ("dx9", ApiProfile::Dx9, "dx9"),
        ("d3d9", ApiProfile::Dx9, "dx9"),
        ("gl", ApiProfile::Gl, "gl"),
        ("opengl", ApiProfile::Gl, "gl"),
        ("zink", ApiProfile::Gl, "gl"),
        ("all", ApiProfile::All, "all"),
    ] {
        let p = ApiProfile::parse(input).unwrap();
        assert_eq!(p, expected);
        assert_eq!(p.as_str(), canonical);
    }
    assert!(ApiProfile::parse("metal").is_err());

    // Path helpers & ledger upsert/save/load
    assert!(paths_equal("/tmp/game/", "/tmp/game"));
    assert!(is_same_or_subpath("/tmp/game/bin", "/tmp/game"));
    assert!(!is_same_or_subpath("/tmp/game2/bin", "/tmp/game"));

    let tmp = TempDir::new("cli-ledger");
    let ledger_path = tmp.path.join("bindings.json");
    let mut ledger = BindingsLedger::load(&ledger_path).unwrap();
    assert!(ledger.bindings.is_empty());
    ledger.upsert(DirBinding {
        target_dir: "/tmp/app".into(),
        arch: PeArch::X64,
        api_profile: ApiProfile::Dx,
        with_d3d9: false,
        skip_d3d9_ui: true,
        files: vec![],
    });
    ledger.upsert(DirBinding {
        target_dir: "/tmp/app".into(),
        arch: PeArch::X64,
        api_profile: ApiProfile::All,
        with_d3d9: true,
        skip_d3d9_ui: false,
        files: vec![],
    });
    assert_eq!(ledger.bindings.len(), 1);
    assert_eq!(ledger.find_dir("/tmp/app").unwrap().api_profile, ApiProfile::All);
    ledger.save(&ledger_path).unwrap();
    let loaded = BindingsLedger::load(&ledger_path).unwrap();
    assert_eq!(loaded, ledger);

    // CLI subcommand validation & help flags
    let helios_dir = tmp.path.join("helios");
    seed_helios_runtimes(&helios_dir, "v1");
    assert_eq!(cmd_bind(&helios_dir, &ledger_path, &["--help".into()]).unwrap(), 0);
    assert!(cmd_bind(&helios_dir, &ledger_path, &[]).is_err());
    assert!(cmd_bind(&helios_dir, &ledger_path, &["--bogus".into()]).is_err());
    assert!(cmd_bind(&helios_dir, &ledger_path, &["--api".into()]).is_err());
    assert!(cmd_bind(&helios_dir, &ledger_path, &["--arch".into()]).is_err());
    assert_eq!(cmd_bind_steam(&helios_dir, &ledger_path, &["--help".into()]).unwrap(), 0);
    assert!(cmd_bind_steam(&helios_dir, &ledger_path, &["--bogus".into()]).is_err());
    assert_eq!(cmd_unbind(&ledger_path, &["--help".into()]).unwrap(), 0);
    assert!(cmd_unbind(&ledger_path, &[]).is_err());
    assert!(cmd_unbind(&ledger_path, &["--bogus".into()]).is_err());
    assert_eq!(cmd_rebind(&helios_dir, &ledger_path, &["--help".into()]).unwrap(), 0);
    assert!(cmd_rebind(&helios_dir, &ledger_path, &["extra".into()]).is_err());
    assert_eq!(cmd_status(&helios_dir, &ledger_path, &[]).unwrap(), 0);
    assert_eq!(cmd_launch(&helios_dir, &ledger_path, &["--help".into()]).unwrap(), 0);
    assert!(cmd_launch(&helios_dir, &ledger_path, &[]).is_err());
    assert!(cmd_launch(&helios_dir, &ledger_path, &["--bogus".into()]).is_err());

    // Launcher error on missing executable
    let missing_exe = tmp.path.join("does-not-exist.exe");
    let launch_opts = LaunchOptions {
        bind: BindOptions::default(),
        transport: Some("shm".into()),
        ephemeral: true,
    };
    assert!(launch_exe(&helios_dir, &ledger_path, &missing_exe, &[], &launch_opts).is_err());
}
