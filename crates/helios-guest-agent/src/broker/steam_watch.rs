//! Lightweight background Steam library auto-bind watcher for Windows `HeliosGuestAgent`.
//!
//! Periodically checks directory metadata (game folder names + `appmanifest_*.acf` mtimes)
//! across Steam libraries and invokes sibling `helios-ctl.exe bind-steam --only-new` whenever
//! a new or updated Steam game is detected — ensuring newly downloaded Steam titles (e.g.
//! 7 Days to Die, 3DMark) automatically receive Helios GPU acceleration without manual steps.

#![cfg_attr(not(windows), allow(dead_code))]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Environment variable controlling the automatic Steam game binder (default: enabled).
#[cfg_attr(not(windows), allow(dead_code))]
pub const ENV_AUTO_BIND_STEAM: &str = "HELIOS_AUTO_BIND_STEAM";

/// Returns `true` unless `HELIOS_AUTO_BIND_STEAM` explicitly disables auto-binding (`0`/`false`/`off`/`no`).
pub fn is_auto_bind_enabled(env_val: Option<&str>) -> bool {
    !matches!(
        env_val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Computes a fast, deterministic metadata fingerprint of `steamapps` (`libraryfolders.vdf`,
/// `appmanifest_*.acf` mtimes/sizes, and `common/*` game directory names). Returns `None` if
/// no Steam `steamapps` directories exist yet.
pub fn compute_steam_fingerprint(steam_roots: &[PathBuf]) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut libs: Vec<PathBuf> = Vec::new();

    for root in steam_roots {
        if root.is_dir() && !libs.iter().any(|p| p == root) {
            libs.push(root.clone());
        }
        for sub in ["steamapps", "SteamApps", "config"] {
            let vdf = root.join(sub).join("libraryfolders.vdf");
            if let Ok(text) = fs::read_to_string(&vdf) {
                for extra in extract_vdf_paths(&text) {
                    if extra.is_dir() && !libs.iter().any(|p| p == &extra) {
                        libs.push(extra);
                    }
                }
            }
        }
    }

    for lib in &libs {
        let steamapps = ["steamapps", "SteamApps"]
            .into_iter()
            .map(|s| lib.join(s))
            .find(|p| p.is_dir());
        let Some(steamapps) = steamapps else {
            continue;
        };
        parts.push(format!(
            "lib:{}",
            steamapps.to_string_lossy().to_ascii_lowercase()
        ));

        if let Ok(entries) = fs::read_dir(&steamapps) {
            let mut manifests = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if name == "libraryfolders.vdf"
                    || (name.starts_with("appmanifest_") && name.ends_with(".acf"))
                {
                    let (mtime, len) = entry
                        .metadata()
                        .ok()
                        .map(|m| {
                            let secs = m
                                .modified()
                                .ok()
                                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                                .map(|d| d.as_secs())
                                .unwrap_or(0);
                            (secs, m.len())
                        })
                        .unwrap_or((0, 0));
                    manifests.push(format!("{name}:{mtime}:{len}"));
                }
            }
            manifests.sort();
            parts.extend(manifests);
        }

        let common = steamapps.join("common");
        if let Ok(entries) = fs::read_dir(&common) {
            let mut games = Vec::new();
            for entry in entries.flatten() {
                if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                    games.push(format!(
                        "game:{}",
                        entry.file_name().to_string_lossy().to_ascii_lowercase()
                    ));
                }
            }
            games.sort();
            parts.extend(games);
        }
    }

    if parts.is_empty() {
        None
    } else {
        Some(parts.join("|"))
    }
}

/// Minimal path extractor for `libraryfolders.vdf` (matches both `"path" "..."` and legacy `"1" "..."`).
fn extract_vdf_paths(text: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.split("//").next().unwrap_or("").trim();
        let quoted: Vec<String> = parse_quoted_strings(trimmed);
        if quoted.len() >= 2 {
            let key = &quoted[0];
            let val = &quoted[1];
            let is_path_key = key.eq_ignore_ascii_case("path")
                || (!key.is_empty() && key.bytes().all(|b| b.is_ascii_digit()));
            if is_path_key && (val.contains('\\') || val.contains('/')) {
                out.push(PathBuf::from(val));
            }
        }
    }
    out
}

fn parse_quoted_strings(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] != '"' {
            i += 1;
            continue;
        }
        i += 1;
        let mut s = String::new();
        while i < chars.len() {
            if chars[i] == '\\' && i + 1 < chars.len() {
                let next = chars[i + 1];
                if next == '\\' || next == '"' {
                    s.push(next);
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
        out.push(s);
    }
    out
}

/// Resolves sibling `helios-ctl.exe` next to the running `helios-guest-agent.exe`.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn sibling_helios_ctl(current_exe: &Path) -> Option<PathBuf> {
    let dir = current_exe.parent()?;
    let ctl = dir.join("helios-ctl.exe");
    ctl.is_file().then_some(ctl)
}

/// Spawns the lightweight background Steam auto-bind watcher thread on Windows.
#[cfg(windows)]
pub fn spawn_windows_steam_watcher(stop_flag: &'static std::sync::atomic::AtomicBool) {
    use std::process::Command;
    use std::sync::atomic::Ordering;
    use std::thread;
    use std::time::Duration;

    let env_val = std::env::var(ENV_AUTO_BIND_STEAM).ok();
    if !is_auto_bind_enabled(env_val.as_deref()) {
        log::info!(
            "helios-guest-agent: Steam auto-bind watcher disabled via {ENV_AUTO_BIND_STEAM}"
        );
        return;
    }

    let Some(ctl_path) = std::env::current_exe()
        .ok()
        .and_then(|exe| sibling_helios_ctl(&exe))
    else {
        log::info!("helios-guest-agent: sibling helios-ctl.exe not found; Steam auto-bind watcher inactive");
        return;
    };

    thread::spawn(move || {
        log::info!(
            "helios-guest-agent: Steam auto-bind watcher started (using {})",
            ctl_path.display()
        );
        let mut last_fingerprint: Option<String> = None;

        while !stop_flag.load(Ordering::Acquire) {
            let roots = candidate_windows_steam_roots();
            let fp = compute_steam_fingerprint(&roots);
            if fp.is_some() && fp != last_fingerprint {
                log::info!("helios-guest-agent: Steam library change detected; running helios-ctl bind-steam --only-new");
                match Command::new(&ctl_path)
                    .args(["bind-steam", "--only-new"])
                    .output()
                {
                    Ok(out) if out.status.success() => {
                        let stdout = String::from_utf8_lossy(&out.stdout);
                        for line in stdout.lines() {
                            if !line.trim().is_empty() {
                                log::info!("{line}");
                            }
                        }
                        last_fingerprint = fp;
                    }
                    Ok(out) => {
                        log::warn!(
                            "helios-guest-agent: helios-ctl bind-steam exited with {}: {}",
                            out.status,
                            String::from_utf8_lossy(&out.stderr).trim()
                        );
                    }
                    Err(e) => {
                        log::warn!(
                            "helios-guest-agent: failed to launch helios-ctl bind-steam: {e}"
                        );
                    }
                }
            }

            // Sleep 15s in 1s slices so service stop remains responsive.
            for _ in 0..15 {
                if stop_flag.load(Ordering::Acquire) {
                    return;
                }
                thread::sleep(Duration::from_secs(1));
            }
        }
    });
}

#[cfg(windows)]
fn candidate_windows_steam_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(env_root) = std::env::var("HELIOS_STEAM_ROOT") {
        let p = PathBuf::from(env_root.trim());
        if p.is_dir() {
            roots.push(p);
        }
    }
    for cand in [r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam"] {
        let p = PathBuf::from(cand);
        if p.is_dir() && !roots.contains(&p) {
            roots.push(p);
        }
    }
    for drive in b'D'..=b'Z' {
        let d = drive as char;
        for sub in ["SteamLibrary", "Steam"] {
            let p = PathBuf::from(format!("{d}:\\{sub}"));
            if p.is_dir() && !roots.contains(&p) {
                roots.push(p);
            }
        }
    }
    roots
}
