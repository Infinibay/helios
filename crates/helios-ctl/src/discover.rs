//! Target directory discovery and PE graphics-API classification for `helios-ctl`.

use crate::pe::{inspect_pe_file, PeArch, PeInfo};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Subdirectory names skipped during recursive scans (case-insensitive).
/// Notably skips Microsoft Direct3D 12 Agility SDK `D3D12\` folders so vkd3d-proton's
/// `d3d12.dll` + `d3d12core.dll` sit directly beside the `.exe` in the parent folder.
const SKIP_SUBDIR_NAMES: &[&str] = &["d3d12", ".git", "node_modules", "__pycache__"];

/// Files indicating a Chromium/CEF/Electron/WPF desktop UI directory where dropping `d3d9.dll`
/// can break DWM shared-surface composition.
pub(crate) const UI_SHELL_MARKERS: &[&str] = &[
    "libcef.dll",
    "chrome_elf.dll",
    "wpfgfx_v0400.dll",
    "wpfgfx_cor3.dll",
    "3dmark.exe",
    "3dmarkui.exe",
    "steamwebhelper.exe",
];

/// Helios's own translation DLLs (ignored when inspecting sibling `.dll`s in a target dir
/// so previously bound Helios DLLs never affect graphics-API classification).
const HELIOS_MANAGED_DLLS: &[&str] = &[
    "dxgi.dll",
    "d3d12.dll",
    "d3d12core.dll",
    "d3d11.dll",
    "d3d10core.dll",
    "d3d9.dll",
    "d3d8.dll",
    "opengl32.dll",
    "libgallium_wgl.dll",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DirGraphicsKind {
    /// Directory uses DirectX (D3D/DXGI) or was explicitly requested via `--all-exes`/non-recursive bind.
    DirectX,
    /// Directory only references `vulkan-1.dll` (native Vulkan apps that may dynamically load `dxgi.dll`
    /// for adapter LUID / monitor matching, e.g. 3DMark Solar Bay).
    VulkanOnly,
}

pub(crate) fn is_ui_shell_dir(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if UI_SHELL_MARKERS.contains(&name.as_str()) {
            return true;
        }
    }
    false
}

fn should_skip_subdir(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    SKIP_SUBDIR_NAMES.contains(&lower.as_str())
}

pub(crate) fn inspect_exes_in_dir(dir: &Path) -> io::Result<Vec<(PathBuf, PeInfo)>> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_exe = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"));
        if !is_exe {
            continue;
        }
        if let Ok(Some(info)) = inspect_pe_file(&path) {
            found.push((path, info));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(found)
}

pub(crate) fn choose_arch_for_dir(
    exes: &[(PathBuf, PeInfo)],
    prefer_graphics: bool,
) -> Option<PeArch> {
    let mut x64_gfx = 0usize;
    let mut x32_gfx = 0usize;
    let mut x64_any = 0usize;
    let mut x32_any = 0usize;

    for (_, info) in exes {
        match info.arch {
            PeArch::X64 => {
                x64_any += 1;
                if info.imports_graphics_api() {
                    x64_gfx += 1;
                }
            }
            PeArch::X32 => {
                x32_any += 1;
                if info.imports_graphics_api() {
                    x32_gfx += 1;
                }
            }
        }
    }

    if x64_gfx > 0 || x32_gfx > 0 {
        return Some(if x64_gfx >= x32_gfx {
            PeArch::X64
        } else {
            PeArch::X32
        });
    }
    if prefer_graphics {
        return None;
    }
    if x64_any > 0 {
        Some(PeArch::X64)
    } else if x32_any > 0 {
        Some(PeArch::X32)
    } else {
        None
    }
}

fn inspect_sibling_engine_dlls(dir: &Path) -> io::Result<Vec<PeInfo>> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_dll = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("dll"));
        if !is_dll {
            continue;
        }
        let fname = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if HELIOS_MANAGED_DLLS.contains(&fname.as_str())
            || UI_SHELL_MARKERS.contains(&fname.as_str())
            || fname == "vulkan-1.dll"
        {
            continue;
        }
        if let Ok(Some(info)) = inspect_pe_file(&path) {
            if info.imports_graphics_api() {
                found.push(info);
            }
        }
    }
    Ok(found)
}

fn classify_dir_for_recursive_bind(
    dir: &Path,
    exes: &[(PathBuf, PeInfo)],
    all_exes: bool,
) -> io::Result<Option<(PeArch, DirGraphicsKind)>> {
    if exes.is_empty() {
        return Ok(None);
    }

    let mut x64_dx = 0usize;
    let mut x32_dx = 0usize;
    let mut x64_vk = 0usize;
    let mut x32_vk = 0usize;
    let mut x64_any = 0usize;
    let mut x32_any = 0usize;

    for (_, info) in exes {
        match info.arch {
            PeArch::X64 => {
                x64_any += 1;
                if info.imports_directx() || info.imports_opengl() {
                    x64_dx += 1;
                } else if info.imports_vulkan() {
                    x64_vk += 1;
                }
            }
            PeArch::X32 => {
                x32_any += 1;
                if info.imports_directx() || info.imports_opengl() {
                    x32_dx += 1;
                } else if info.imports_vulkan() {
                    x32_vk += 1;
                }
            }
        }
    }

    // If no `.exe` directly imported/referenced a graphics API, inspect sibling engine DLLs
    // (e.g. Unity `UnityPlayer.dll` for 7 Days to Die or modular benchmark engines).
    if x64_dx == 0 && x32_dx == 0 && x64_vk == 0 && x32_vk == 0 {
        for dll_info in inspect_sibling_engine_dlls(dir)? {
            match dll_info.arch {
                PeArch::X64 => {
                    if dll_info.imports_directx() || dll_info.imports_opengl() {
                        x64_dx += 1;
                    } else if dll_info.imports_vulkan() {
                        x64_vk += 1;
                    }
                }
                PeArch::X32 => {
                    if dll_info.imports_directx() || dll_info.imports_opengl() {
                        x32_dx += 1;
                    } else if dll_info.imports_vulkan() {
                        x32_vk += 1;
                    }
                }
            }
        }
    }

    if x64_dx > 0 || x32_dx > 0 {
        let arch = if x64_dx >= x32_dx {
            PeArch::X64
        } else {
            PeArch::X32
        };
        return Ok(Some((arch, DirGraphicsKind::DirectX)));
    }
    if x64_vk > 0 || x32_vk > 0 {
        let arch = if x64_vk >= x32_vk {
            PeArch::X64
        } else {
            PeArch::X32
        };
        return Ok(Some((arch, DirGraphicsKind::VulkanOnly)));
    }
    if all_exes {
        let arch = if x64_any >= x32_any {
            PeArch::X64
        } else {
            PeArch::X32
        };
        return Ok(Some((arch, DirGraphicsKind::DirectX)));
    }
    Ok(None)
}

pub(crate) fn discover_recursive_targets(
    root: &Path,
    all_exes: bool,
    arch_override: Option<PeArch>,
    out: &mut Vec<(PathBuf, PeArch, DirGraphicsKind)>,
) -> io::Result<()> {
    let exes = inspect_exes_in_dir(root)?;
    if let Some((detected_arch, kind)) = classify_dir_for_recursive_bind(root, &exes, all_exes)? {
        out.push((
            root.to_path_buf(),
            arch_override.unwrap_or(detected_arch),
            kind,
        ));
    }

    let mut subdirs: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if should_skip_subdir(&name) {
            continue;
        }
        subdirs.push(path);
    }
    subdirs.sort();

    for sub in subdirs {
        discover_recursive_targets(&sub, all_exes, arch_override, out)?;
    }
    Ok(())
}
