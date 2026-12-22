//! Steam installation & `libraryfolders.vdf` auto-discovery for `helios-ctl bind-steam`.
//!
//! Discovers Steam roots via Windows Registry (`HKCU\Software\Valve\Steam`,
//! `HKLM\SOFTWARE\WOW6432Node\Valve\Steam`, `HKLM\SOFTWARE\Valve\Steam`) and standard
//! install paths, parses `steamapps\libraryfolders.vdf` (both modern nested and legacy flat
//! Valve VDF formats), enumerates every installed game directory under `steamapps\common`,
//! and recursively binds DirectX/Vulkan titles to Helios translation layers.

use crate::binder::{bind_path, BindOptions, BindOutcome};
use crate::ledger::{normalize_dir_key, paths_equal};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Non-game Steam runtime/redistributable folders under `steamapps\common` skipped by default.
const SKIP_STEAM_COMMON_PREFIXES: &[&str] = &[
    "steamworks shared",
    "steamlinuxruntime",
    "proton ",
    "proton-",
    "steam controller configs",
    "steamvr",
];

#[derive(Debug, Clone)]
pub struct SteamBindSummary {
    pub steam_roots: Vec<PathBuf>,
    pub library_roots: Vec<PathBuf>,
    pub game_dirs_scanned: usize,
    pub outcomes: Vec<BindOutcome>,
}

/// Parses Valve's `libraryfolders.vdf` text and returns all declared library root paths.
///
/// Handles both:
/// - Modern Steam VDF (`"0" { "path" "C:\\Program Files (x86)\\Steam" ... }`)
/// - Legacy flat VDF (`"1" "D:\\SteamLibrary"`)
pub fn parse_library_folders_vdf(vdf_text: &str) -> Vec<PathBuf> {
    let tokens = tokenize_vdf(vdf_text);
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut depth: usize = 0;
    let mut i: usize = 0;

    while i < tokens.len() {
        match tokens[i].as_str() {
            "{" => {
                depth += 1;
                i += 1;
            }
            "}" => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            key => {
                // Pair of `"key" "value"` (not followed by `{`)
                if let Some(val) = tokens.get(i + 1) {
                    if val != "{" && val != "}" {
                        let is_modern_path = depth >= 2 && key.eq_ignore_ascii_case("path");
                        let is_legacy_entry = depth == 1
                            && !key.is_empty()
                            && key.bytes().all(|b| b.is_ascii_digit());
                        if (is_modern_path || is_legacy_entry) && !val.trim().is_empty() {
                            push_unique_path(&mut paths, PathBuf::from(val.trim()));
                        }
                        i += 2;
                        continue;
                    }
                }
                i += 1;
            }
        }
    }

    paths
}

fn tokenize_vdf(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        // Skip `//` line comments
        if ch == '/' && chars.get(i + 1) == Some(&'/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if ch == '{' || ch == '}' {
            tokens.push(ch.to_string());
            i += 1;
            continue;
        }
        if ch == '"' {
            i += 1;
            let mut s = String::new();
            while i < chars.len() {
                if chars[i] == '\\' {
                    if let Some(&next) = chars.get(i + 1) {
                        match next {
                            '\\' => s.push('\\'),
                            '"' => s.push('"'),
                            'n' => s.push('\n'),
                            't' => s.push('\t'),
                            other => {
                                s.push('\\');
                                s.push(other);
                            }
                        }
                        i += 2;
                        continue;
                    }
                }
                if chars[i] == '"' {
                    i += 1;
                    break;
                }
                s.push(chars[i]);
                i += 1;
            }
            tokens.push(s);
            continue;
        }
        // Unquoted token fallback
        let mut s = String::new();
        while i < chars.len()
            && !chars[i].is_whitespace()
            && chars[i] != '{'
            && chars[i] != '}'
            && chars[i] != '"'
        {
            s.push(chars[i]);
            i += 1;
        }
        if !s.is_empty() {
            tokens.push(s);
        }
    }

    tokens
}

fn push_unique_path(list: &mut Vec<PathBuf>, path: PathBuf) {
    let key = normalize_dir_key(&path);
    if !list
        .iter()
        .any(|p| paths_equal(&normalize_dir_key(p), &key))
    {
        list.push(path);
    }
}

fn should_skip_steam_common_dir(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    SKIP_STEAM_COMMON_PREFIXES
        .iter()
        .any(|prefix| lower == *prefix || lower.starts_with(prefix))
}

#[cfg(target_os = "windows")]
mod win_reg {
    use std::path::PathBuf;

    const HKEY_CURRENT_USER: isize = 0x8000_0001u32 as i32 as isize;
    const HKEY_LOCAL_MACHINE: isize = 0x8000_0002u32 as i32 as isize;
    const KEY_READ: u32 = 0x0002_0019;
    const REG_SZ: u32 = 1;
    const REG_EXPAND_SZ: u32 = 2;

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegOpenKeyExW(
            hkey: isize,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut isize,
        ) -> i32;
        fn RegQueryValueExW(
            hkey: isize,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegCloseKey(hkey: isize) -> i32;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(core::iter::once(0)).collect()
    }

    fn read_reg_string(root: isize, subkey: &str, value_name: &str) -> Option<String> {
        let sub_w = to_wide(subkey);
        let val_w = to_wide(value_name);
        let mut hkey: isize = 0;
        // SAFETY: Standard Win32 registry open with NUL-terminated UTF-16 subkey.
        let rc = unsafe { RegOpenKeyExW(root, sub_w.as_ptr(), 0, KEY_READ, &mut hkey) };
        if rc != 0 || hkey == 0 {
            return None;
        }
        let mut reg_type: u32 = 0;
        let mut byte_len: u32 = 0;
        // SAFETY: Query required buffer size on opened registry key.
        let rc_sz = unsafe {
            RegQueryValueExW(
                hkey,
                val_w.as_ptr(),
                core::ptr::null_mut(),
                &mut reg_type,
                core::ptr::null_mut(),
                &mut byte_len,
            )
        };
        if rc_sz != 0 || byte_len < 2 || (reg_type != REG_SZ && reg_type != REG_EXPAND_SZ) {
            unsafe {
                let _ = RegCloseKey(hkey);
            }
            return None;
        }
        let mut buf = vec![0u8; byte_len as usize];
        // SAFETY: Buffer allocated to `byte_len` bytes reported above.
        let rc_val = unsafe {
            let r = RegQueryValueExW(
                hkey,
                val_w.as_ptr(),
                core::ptr::null_mut(),
                &mut reg_type,
                buf.as_mut_ptr(),
                &mut byte_len,
            );
            let _ = RegCloseKey(hkey);
            r
        };
        if rc_val != 0 {
            return None;
        }
        let u16s: Vec<u16> = buf[..(byte_len as usize).min(buf.len())]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .take_while(|&w| w != 0)
            .collect();
        let s = String::from_utf16_lossy(&u16s).trim().to_owned();
        (!s.is_empty()).then_some(s)
    }

    pub fn registry_steam_roots() -> Vec<PathBuf> {
        let mut roots = Vec::new();
        let queries = [
            (HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
            (
                HKEY_LOCAL_MACHINE,
                r"SOFTWARE\WOW6432Node\Valve\Steam",
                "InstallPath",
            ),
            (HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath"),
        ];
        for (hive, subkey, val) in queries {
            if let Some(p) = read_reg_string(hive, subkey, val) {
                let normalized = p.replace('/', "\\");
                roots.push(PathBuf::from(normalized));
            }
        }
        roots
    }
}

/// Discovers Steam installation root directories on the current machine.
pub fn discover_steam_roots(explicit_root: Option<&Path>) -> Vec<PathBuf> {
    let mut roots = Vec::new();

    if let Some(root) = explicit_root {
        if root.is_dir() {
            push_unique_path(&mut roots, root.to_path_buf());
        }
        return roots;
    }

    if let Ok(env_root) = std::env::var("HELIOS_STEAM_ROOT") {
        let p = PathBuf::from(env_root.trim());
        if p.is_dir() {
            push_unique_path(&mut roots, p);
        }
    }

    #[cfg(target_os = "windows")]
    {
        for p in win_reg::registry_steam_roots() {
            if p.is_dir() {
                push_unique_path(&mut roots, p);
            }
        }
        for fallback in [r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam"] {
            let p = PathBuf::from(fallback);
            if p.is_dir() {
                push_unique_path(&mut roots, p);
            }
        }
    }

    roots
}

fn find_steamapps_dir(library_root: &Path) -> Option<PathBuf> {
    for sub in ["steamapps", "SteamApps"] {
        let cand = library_root.join(sub);
        if cand.is_dir() {
            return Some(cand);
        }
    }
    None
}

/// Expands a set of Steam install roots into all Steam library roots (including secondary
/// drives declared in `steamapps\libraryfolders.vdf` or `config\libraryfolders.vdf`).
pub fn discover_steam_libraries(steam_roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut libs = Vec::new();
    for root in steam_roots {
        if root.is_dir() {
            push_unique_path(&mut libs, root.clone());
        }
        let vdf_candidates = [
            root.join("steamapps").join("libraryfolders.vdf"),
            root.join("SteamApps").join("libraryfolders.vdf"),
            root.join("config").join("libraryfolders.vdf"),
        ];
        for vdf_path in vdf_candidates {
            if let Ok(text) = fs::read_to_string(&vdf_path) {
                for parsed in parse_library_folders_vdf(&text) {
                    if parsed.is_dir() {
                        push_unique_path(&mut libs, parsed);
                    }
                }
            }
        }
    }
    libs
}

/// Enumerates all installed game directories (`<library>\steamapps\common\<Game>`) across all
/// discovered Steam libraries, skipping non-game Steam runtime folders.
pub fn discover_steam_game_dirs(library_roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut games = Vec::new();
    for lib in library_roots {
        let Some(steamapps) = find_steamapps_dir(lib) else {
            continue;
        };
        let common = steamapps.join("common");
        let Ok(entries) = fs::read_dir(&common) else {
            continue;
        };
        let mut local_games = Vec::new();
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if should_skip_steam_common_dir(&name) {
                continue;
            }
            local_games.push(entry.path());
        }
        local_games.sort();
        for g in local_games {
            push_unique_path(&mut games, g);
        }
    }
    games
}

/// Discovers all Steam libraries and recursively binds every DirectX/Vulkan game directory.
pub fn bind_steam_libraries(
    helios_dir: &Path,
    ledger_path: &Path,
    explicit_root: Option<&Path>,
    opts: &BindOptions,
) -> io::Result<SteamBindSummary> {
    let steam_roots = discover_steam_roots(explicit_root);
    let library_roots = discover_steam_libraries(&steam_roots);
    let game_dirs = discover_steam_game_dirs(&library_roots);

    let mut recursive_opts = opts.clone();
    recursive_opts.recursive = true;

    let mut all_outcomes = Vec::new();
    for game_dir in &game_dirs {
        let outcomes = bind_path(helios_dir, ledger_path, game_dir, &recursive_opts)?;
        all_outcomes.extend(outcomes);
    }

    Ok(SteamBindSummary {
        steam_roots,
        library_roots,
        game_dirs_scanned: game_dirs.len(),
        outcomes: all_outcomes,
    })
}
