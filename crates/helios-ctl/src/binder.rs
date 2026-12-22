//! Manifest-tracked NTFS hardlink / copy binder, unbinder, rebinder, and status reporter
//! for Helios Windows DXVK / VKD3D-Proton / Mesa Zink translation layers.

use crate::discover::{
    choose_arch_for_dir, discover_recursive_targets, inspect_exes_in_dir, is_ui_shell_dir,
    DirGraphicsKind,
};
use crate::ledger::{
    is_same_or_subpath, normalize_dir_key, ApiProfile, BindingsLedger, BoundFile, DirBinding,
    LinkMode,
};
use crate::pe::{inspect_pe_file, PeArch};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct BindOptions {
    pub recursive: bool,
    pub api: ApiProfile,
    pub with_d3d9: bool,
    pub skip_d3d9_ui: bool,
    pub all_exes: bool,
    pub arch_override: Option<PeArch>,
    pub dry_run: bool,
    pub only_new: bool,
}

impl Default for BindOptions {
    fn default() -> Self {
        Self {
            recursive: false,
            api: ApiProfile::Dx,
            with_d3d9: false,
            skip_d3d9_ui: true,
            all_exes: false,
            arch_override: None,
            dry_run: false,
            only_new: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BindOutcome {
    pub target_dir: String,
    pub arch: PeArch,
    pub api_profile: ApiProfile,
    pub placed: usize,
    pub hardlinked: usize,
    pub copied: usize,
    pub backed_up: usize,
    pub missing_sources: Vec<String>,
    pub skipped_d3d9_for_ui: bool,
    pub skipped_already_bound: bool,
    pub dry_run: bool,
}

#[derive(Debug, Clone)]
pub struct UnbindOutcome {
    pub unbound_dirs: usize,
    pub removed_files: usize,
    pub restored_backups: usize,
}

#[derive(Debug, Clone)]
pub struct RebindOutcome {
    pub rebound_dirs: usize,
    pub pruned_dirs: usize,
    pub placed_files: usize,
}

#[derive(Debug, Clone)]
pub struct RuntimeLayerStatus {
    pub layer: String,
    pub arch: PeArch,
    pub present_dlls: Vec<String>,
    pub missing_dlls: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct BindingHealth {
    pub target_dir: String,
    pub arch: PeArch,
    pub api_profile: ApiProfile,
    pub total_files: usize,
    pub present_files: usize,
    pub dir_exists: bool,
}

#[derive(Debug, Clone)]
pub struct StatusReport {
    pub helios_dir: String,
    pub ledger_path: String,
    pub icd_x64_present: bool,
    pub icd_x86_present: bool,
    pub dxvk_conf_present: bool,
    pub runtimes: Vec<RuntimeLayerStatus>,
    pub bindings: Vec<BindingHealth>,
}

pub fn default_helios_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("HELIOS_INSTALL_DIR") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    #[cfg(target_os = "windows")]
    {
        PathBuf::from(r"C:\Program Files\Infinibay\Helios")
    }
    #[cfg(not(target_os = "windows"))]
    {
        PathBuf::from("/usr/local/share/helios")
    }
}

/// Returns `(layer_subdir, dll_name)` pairs required for the given profile and flags.
pub fn required_dll_specs(
    api: ApiProfile,
    with_d3d9: bool,
    suppress_d3d9: bool,
) -> Vec<(&'static str, &'static str)> {
    let mut specs: Vec<(&'static str, &'static str)> = Vec::new();
    let mut push = |layer: &'static str, dll: &'static str| {
        if !specs.iter().any(|(_, d)| d.eq_ignore_ascii_case(dll)) {
            specs.push((layer, dll));
        }
    };

    match api {
        ApiProfile::Dx => {
            push("dxvk", "dxgi.dll");
            push("dxvk", "d3d11.dll");
            push("dxvk", "d3d10core.dll");
            push("vkd3d", "d3d12.dll");
            push("vkd3d", "d3d12core.dll");
            if with_d3d9 && !suppress_d3d9 {
                push("dxvk", "d3d9.dll");
                push("dxvk", "d3d8.dll");
            }
        }
        ApiProfile::Dxgi => {
            push("dxvk", "dxgi.dll");
        }
        ApiProfile::Dx12 => {
            push("dxvk", "dxgi.dll");
            push("vkd3d", "d3d12.dll");
            push("vkd3d", "d3d12core.dll");
        }
        ApiProfile::Dx11 => {
            push("dxvk", "dxgi.dll");
            push("dxvk", "d3d11.dll");
            push("dxvk", "d3d10core.dll");
        }
        ApiProfile::Dx9 => {
            push("dxvk", "dxgi.dll");
            if !suppress_d3d9 {
                push("dxvk", "d3d9.dll");
                push("dxvk", "d3d8.dll");
            }
        }
        ApiProfile::Gl => {
            push("zink", "opengl32.dll");
            push("zink", "libgallium_wgl.dll");
        }
        ApiProfile::All => {
            push("dxvk", "dxgi.dll");
            push("dxvk", "d3d11.dll");
            push("dxvk", "d3d10core.dll");
            push("vkd3d", "d3d12.dll");
            push("vkd3d", "d3d12core.dll");
            if !suppress_d3d9 {
                push("dxvk", "d3d9.dll");
                push("dxvk", "d3d8.dll");
            }
            push("zink", "opengl32.dll");
            push("zink", "libgallium_wgl.dll");
        }
    }
    specs
}

/// Finds a case-insensitive matching file in `dir` (important on Linux tests where case matters
/// and on Windows when existing files have uppercase names like `D3D12Core.dll`).
fn find_existing_ci(dir: &Path, file_name: &str) -> Option<PathBuf> {
    let exact = dir.join(file_name);
    if exact.exists() {
        return Some(exact);
    }
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        if entry
            .file_name()
            .to_string_lossy()
            .eq_ignore_ascii_case(file_name)
        {
            return Some(entry.path());
        }
    }
    None
}

fn backup_path_for(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".helios-bak");
    dest.with_file_name(name)
}

fn link_or_copy(src: &Path, dst: &Path) -> io::Result<LinkMode> {
    match fs::hard_link(src, dst) {
        Ok(()) => Ok(LinkMode::HardLink),
        Err(_) => {
            fs::copy(src, dst)?;
            Ok(LinkMode::Copy)
        }
    }
}

fn is_binding_healthy(binding: &DirBinding) -> bool {
    !binding.files.is_empty()
        && binding
            .files
            .iter()
            .all(|f| Path::new(&f.dest_path).is_file())
}

fn bind_single_dir(
    helios_dir: &Path,
    target_dir: &Path,
    arch: PeArch,
    opts: &BindOptions,
    ledger: &mut BindingsLedger,
) -> io::Result<BindOutcome> {
    let dir_key = normalize_dir_key(target_dir);
    let ui_dir = is_ui_shell_dir(target_dir);
    let wants_d3d9 = matches!(opts.api, ApiProfile::Dx9 | ApiProfile::All) || opts.with_d3d9;
    let suppress_d3d9 = opts.skip_d3d9_ui && ui_dir;
    let skipped_d3d9_for_ui = wants_d3d9 && suppress_d3d9;

    if opts.only_new {
        if let Some(existing) = ledger.find_dir(&dir_key) {
            if is_binding_healthy(existing) {
                return Ok(BindOutcome {
                    target_dir: dir_key,
                    arch: existing.arch,
                    api_profile: existing.api_profile,
                    placed: 0,
                    hardlinked: 0,
                    copied: 0,
                    backed_up: 0,
                    missing_sources: Vec::new(),
                    skipped_d3d9_for_ui,
                    skipped_already_bound: true,
                    dry_run: opts.dry_run,
                });
            }
        }
    }

    let specs = required_dll_specs(opts.api, opts.with_d3d9, suppress_d3d9);

    if opts.dry_run {
        let mut would_place = 0usize;
        let mut missing_sources = Vec::new();
        for (layer, dll_name) in &specs {
            let src_dir = helios_dir.join(layer).join(arch.dir_name());
            if find_existing_ci(&src_dir, dll_name).is_some() {
                would_place += 1;
            } else {
                missing_sources.push(format!("{layer}/{}/{dll_name}", arch.dir_name()));
            }
        }
        return Ok(BindOutcome {
            target_dir: dir_key,
            arch,
            api_profile: opts.api,
            placed: would_place,
            hardlinked: 0,
            copied: 0,
            backed_up: 0,
            missing_sources,
            skipped_d3d9_for_ui,
            skipped_already_bound: false,
            dry_run: true,
        });
    }

    // Preserve prior Helios-managed file records (and any original `.helios-bak` pointers).
    let mut prev_by_dll: BTreeMap<String, BoundFile> = BTreeMap::new();
    if let Some(prev) = ledger.find_dir(&dir_key) {
        for bf in &prev.files {
            prev_by_dll.insert(bf.dll_name.to_ascii_lowercase(), bf.clone());
        }
    }

    let mut new_files: Vec<BoundFile> = Vec::new();
    let mut hardlinked = 0usize;
    let mut copied = 0usize;
    let mut backed_up = 0usize;
    let mut missing_sources = Vec::new();

    for (layer, dll_name) in &specs {
        let src_dir = helios_dir.join(layer).join(arch.dir_name());
        let Some(src_path) = find_existing_ci(&src_dir, dll_name) else {
            missing_sources.push(format!("{layer}/{}/{dll_name}", arch.dir_name()));
            continue;
        };

        let key = dll_name.to_ascii_lowercase();
        let prev_entry = prev_by_dll.remove(&key);
        let dest_path = target_dir.join(dll_name);
        let mut backup_path_str = prev_entry.as_ref().and_then(|p| p.backup_path.clone());

        if let Some(existing_path) = find_existing_ci(target_dir, dll_name) {
            if prev_entry.is_some() {
                // Previously placed by Helios — safe to replace directly while preserving any backup.
                fs::remove_file(&existing_path)?;
            } else {
                // Unknown pre-existing DLL — NEVER silently clobber; back up first!
                let bak = backup_path_for(&existing_path);
                if !bak.exists() {
                    fs::rename(&existing_path, &bak)?;
                    backed_up += 1;
                } else {
                    // Keep the original untouched `.helios-bak` if one already exists.
                    fs::remove_file(&existing_path)?;
                }
                backup_path_str = Some(bak.to_string_lossy().into_owned());
            }
        }

        let mode = link_or_copy(&src_path, &dest_path)?;
        match mode {
            LinkMode::HardLink => hardlinked += 1,
            LinkMode::Copy => copied += 1,
        }

        new_files.push(BoundFile {
            dll_name: (*dll_name).to_owned(),
            source_path: src_path.to_string_lossy().into_owned(),
            dest_path: dest_path.to_string_lossy().into_owned(),
            backup_path: backup_path_str,
            mode,
        });
    }

    // If re-binding with a narrower profile (e.g., `all` -> `dx12`), cleanly remove previously
    // Helios-placed DLLs that are no longer requested and restore any original backup.
    for (_, obsolete) in prev_by_dll {
        let dst = Path::new(&obsolete.dest_path);
        if dst.exists() {
            let _ = fs::remove_file(dst);
        }
        if let Some(bak_str) = obsolete.backup_path {
            let bak = Path::new(&bak_str);
            if bak.exists() {
                let _ = fs::rename(bak, dst);
            }
        }
    }

    let placed = new_files.len();
    if placed > 0 {
        ledger.upsert(DirBinding {
            target_dir: dir_key.clone(),
            arch,
            api_profile: opts.api,
            with_d3d9: opts.with_d3d9,
            skip_d3d9_ui: opts.skip_d3d9_ui,
            files: new_files,
        });
    }

    Ok(BindOutcome {
        target_dir: dir_key,
        arch,
        api_profile: opts.api,
        placed,
        hardlinked,
        copied,
        backed_up,
        missing_sources,
        skipped_d3d9_for_ui,
        skipped_already_bound: false,
        dry_run: false,
    })
}

/// Binds a single `.exe` file, a single directory, or recursively binds all graphics-importing
/// executable directories under `target`.
pub fn bind_path(
    helios_dir: &Path,
    ledger_path: &Path,
    target: &Path,
    opts: &BindOptions,
) -> io::Result<Vec<BindOutcome>> {
    if !target.exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("target path does not exist: {}", target.display()),
        ));
    }

    let mut targets: Vec<(PathBuf, PeArch, DirGraphicsKind)> = Vec::new();
    if target.is_file() {
        let parent = target.parent().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "target file has no parent dir")
        })?;
        let detected = inspect_pe_file(target)?.map(|p| p.arch);
        let arch = opts.arch_override.or(detected).unwrap_or(PeArch::X64);
        targets.push((parent.to_path_buf(), arch, DirGraphicsKind::DirectX));
    } else if opts.recursive {
        discover_recursive_targets(target, opts.all_exes, opts.arch_override, &mut targets)?;
    } else {
        let exes = inspect_exes_in_dir(target)?;
        let detected = choose_arch_for_dir(&exes, false);
        let arch = opts.arch_override.or(detected).unwrap_or(PeArch::X64);
        targets.push((target.to_path_buf(), arch, DirGraphicsKind::DirectX));
    }

    let mut ledger = BindingsLedger::load(ledger_path)?;
    let mut outcomes = Vec::with_capacity(targets.len());
    let mut mutated = false;
    for (dir, arch, kind) in targets {
        // For native Vulkan-only directories (e.g. 3DMark Solar Bay importing/loading `vulkan-1.dll`
        // and dynamically loading `dxgi.dll` for adapter LUID/monitor matching), bind only `dxgi.dll`
        // under DirectX profiles without dropping `d3d9.dll`.
        let effective_opts = if kind == DirGraphicsKind::VulkanOnly
            && matches!(
                opts.api,
                ApiProfile::Dx | ApiProfile::Dx12 | ApiProfile::Dx11
            ) {
            BindOptions {
                api: ApiProfile::Dxgi,
                with_d3d9: false,
                ..opts.clone()
            }
        } else {
            opts.clone()
        };
        let outcome = bind_single_dir(helios_dir, &dir, arch, &effective_opts, &mut ledger)?;
        if !outcome.dry_run && !outcome.skipped_already_bound && outcome.placed > 0 {
            mutated = true;
        }
        outcomes.push(outcome);
    }
    if mutated && !opts.dry_run {
        ledger.save(ledger_path)?;
    }
    Ok(outcomes)
}

/// Unbinds either all recorded bindings (`target == None`) or every binding equal to / nested
/// beneath `target` (e.g. unbinding an entire 3DMark root directory in one command).
pub fn unbind_path(ledger_path: &Path, target: Option<&Path>) -> io::Result<UnbindOutcome> {
    let mut ledger = BindingsLedger::load(ledger_path)?;
    let filter_root = target.map(|t| {
        if t.is_file() {
            t.parent().map(normalize_dir_key).unwrap_or_default()
        } else {
            normalize_dir_key(t)
        }
    });

    let mut remaining = Vec::new();
    let mut unbound_dirs = 0usize;
    let mut removed_files = 0usize;
    let mut restored_backups = 0usize;

    for binding in ledger.bindings {
        let matches = match &filter_root {
            None => true,
            Some(root) => is_same_or_subpath(&binding.target_dir, root),
        };
        if !matches {
            remaining.push(binding);
            continue;
        }
        unbound_dirs += 1;
        for bf in binding.files {
            let dst = Path::new(&bf.dest_path);
            if dst.exists() && fs::remove_file(dst).is_ok() {
                removed_files += 1;
            }
            if let Some(bak_str) = bf.backup_path {
                let bak = Path::new(&bak_str);
                if bak.exists() {
                    fs::rename(bak, dst)?;
                    restored_backups += 1;
                }
            }
        }
    }

    ledger.bindings = remaining;
    ledger.save(ledger_path)?;
    Ok(UnbindOutcome {
        unbound_dirs,
        removed_files,
        restored_backups,
    })
}

/// Refreshes all active bindings in `bindings.json` from the current `helios_dir` (e.g. after
/// upgrading DXVK / VKD3D-Proton), pruning entries whose target directories were deleted.
pub fn rebind_all(helios_dir: &Path, ledger_path: &Path) -> io::Result<RebindOutcome> {
    let mut ledger = BindingsLedger::load(ledger_path)?;
    let existing = ledger.bindings.clone();

    let mut rebound_dirs = 0usize;
    let mut pruned_dirs = 0usize;
    let mut placed_files = 0usize;

    for entry in existing {
        let target = Path::new(&entry.target_dir);
        if !target.is_dir() {
            ledger.bindings.retain(|b| b.target_dir != entry.target_dir);
            pruned_dirs += 1;
            continue;
        }
        let opts = BindOptions {
            recursive: false,
            api: entry.api_profile,
            with_d3d9: entry.with_d3d9,
            skip_d3d9_ui: entry.skip_d3d9_ui,
            all_exes: false,
            arch_override: Some(entry.arch),
            dry_run: false,
            only_new: false,
        };
        let out = bind_single_dir(helios_dir, target, entry.arch, &opts, &mut ledger)?;
        rebound_dirs += 1;
        placed_files += out.placed;
    }

    ledger.save(ledger_path)?;
    Ok(RebindOutcome {
        rebound_dirs,
        pruned_dirs,
        placed_files,
    })
}

pub fn inspect_status(helios_dir: &Path, ledger_path: &Path) -> io::Result<StatusReport> {
    let ledger = BindingsLedger::load(ledger_path)?;

    let icd_x64_present = helios_dir.join("bin").join("helios_vk_icd.dll").is_file();
    let icd_x86_present = helios_dir
        .join("bin")
        .join("helios_vk_icd_x86.dll")
        .is_file();
    let dxvk_conf_present = helios_dir.join("dxvk").join("dxvk.conf").is_file();

    let expected_layers: &[(&str, &[&str])] = &[
        (
            "dxvk",
            &["dxgi.dll", "d3d11.dll", "d3d10core.dll", "d3d9.dll"],
        ),
        ("vkd3d", &["d3d12.dll", "d3d12core.dll"]),
        ("zink", &["opengl32.dll", "libgallium_wgl.dll"]),
    ];

    let mut runtimes = Vec::new();
    for (layer, dlls) in expected_layers {
        for arch in [PeArch::X64, PeArch::X32] {
            let dir = helios_dir.join(layer).join(arch.dir_name());
            let mut present_dlls = Vec::new();
            let mut missing_dlls = Vec::new();
            for dll in *dlls {
                if find_existing_ci(&dir, dll).is_some() {
                    present_dlls.push((*dll).to_owned());
                } else {
                    missing_dlls.push((*dll).to_owned());
                }
            }
            runtimes.push(RuntimeLayerStatus {
                layer: (*layer).to_owned(),
                arch,
                present_dlls,
                missing_dlls,
            });
        }
    }

    let bindings = ledger
        .bindings
        .iter()
        .map(|b| {
            let dir_exists = Path::new(&b.target_dir).is_dir();
            let present_files = b
                .files
                .iter()
                .filter(|f| Path::new(&f.dest_path).is_file())
                .count();
            BindingHealth {
                target_dir: b.target_dir.clone(),
                arch: b.arch,
                api_profile: b.api_profile,
                total_files: b.files.len(),
                present_files,
                dir_exists,
            }
        })
        .collect();

    Ok(StatusReport {
        helios_dir: helios_dir.to_string_lossy().into_owned(),
        ledger_path: ledger_path.to_string_lossy().into_owned(),
        icd_x64_present,
        icd_x86_present,
        dxvk_conf_present,
        runtimes,
        bindings,
    })
}
