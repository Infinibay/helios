//! Windows single-owner SHM lease overflow policy (`HeliosGuestAgent`).
//!
//! Red Hat's `ivshmem.sys` only allows a single active BAR2 mapping guest-wide. Lightweight
//! launcher UIs, Chromium/CEF helpers, and hardware probes (e.g. `3DMark.exe`, `DXR_info.exe`,
//! `steamwebhelper.exe`) should smoothly use `AF_VSOCK` so foreground 3D workloads receive the
//! exclusive zero-copy `COHERENT_SHM` BAR2 lease.

use std::collections::HashSet;
use std::path::PathBuf;

/// Default lowercase executable basenames routed to `AF_VSOCK` on Windows so they never
/// monopolize the single `ivshmem.sys` BAR2 SHM lease.
pub const DEFAULT_OVERFLOW_PROCS: &[&str] = &[
    "3dmark.exe",
    "3dmarkui.exe",
    "adapter_info.exe",
    "dxr_info.exe",
    "dxinfo.exe",
    "easyfmsi.exe",
    "fmsiscan.exe",
    "fmsisvc.exe",
    "systeminfohelper.exe",
    "slinfo.exe",
    "steam.exe",
    "steamwebhelper.exe",
    "epicgameslauncher.exe",
    "epicwebhelper.exe",
    "msedgewebview2.exe",
    "cefprocess.exe",
    "crashreporter.exe",
];

/// Environment variable overriding/extending the overflow executable list.
pub const ENV_OVERFLOW_PROCS: &str = "HELIOS_BROKER_OVERFLOW_PROCS";

/// Policy deciding whether a connecting Windows client executable should be routed straight
/// to `AF_VSOCK` rather than acquiring the exclusive `ivshmem.sys` BAR2 SHM lease.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverflowPolicy {
    procs: HashSet<String>,
}

impl Default for OverflowPolicy {
    fn default() -> Self {
        Self::from_sources(None, None)
    }
}

impl OverflowPolicy {
    /// Default config file path on Windows (`%ProgramData%\Infinibay\Helios\shm-broker-overflow.txt`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn default_config_path() -> PathBuf {
        let base = std::env::var("ProgramData").unwrap_or_else(|_| r"C:\ProgramData".to_owned());
        PathBuf::from(base)
            .join("Infinibay")
            .join("Helios")
            .join("shm-broker-overflow.txt")
    }

    /// Loads policy from built-in defaults + optional config file + `HELIOS_BROKER_OVERFLOW_PROCS`.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn load_default() -> Self {
        let path = Self::default_config_path();
        let file_text = std::fs::read_to_string(&path).ok();
        let env_text = std::env::var(ENV_OVERFLOW_PROCS).ok();
        Self::from_sources(file_text.as_deref(), env_text.as_deref())
    }

    /// Builds a policy deterministically from optional config file text and env var value.
    ///
    /// Supported directives (in either file lines or comma/semicolon-separated env tokens):
    /// - `# ...` comments (file lines)
    /// - `!clear-defaults` clears the built-in default list before applying subsequent entries
    /// - `-foo.exe` removes `foo.exe` from the overflow set (allows it to claim SHM)
    /// - `foo.exe` or `+foo.exe` adds `foo.exe` to the overflow set
    pub fn from_sources(file_contents: Option<&str>, env_val: Option<&str>) -> Self {
        let mut procs: HashSet<String> = DEFAULT_OVERFLOW_PROCS
            .iter()
            .map(|s| (*s).to_owned())
            .collect();

        if let Some(text) = file_contents {
            for raw_line in text.lines() {
                let line = raw_line.split('#').next().unwrap_or("").trim();
                if !line.is_empty() {
                    apply_rule(&mut procs, line);
                }
            }
        }

        if let Some(env_str) = env_val {
            for token in env_str.split([',', ';', '\n', '\r']) {
                let trimmed = token.trim();
                if !trimmed.is_empty() {
                    apply_rule(&mut procs, trimmed);
                }
            }
        }

        Self { procs }
    }

    /// Returns `true` if the given full image path or executable basename matches the overflow policy.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn should_overflow(&self, image_path_or_name: &str) -> bool {
        let Some(base) = extract_exe_basename(image_path_or_name) else {
            return false;
        };
        self.procs.contains(&base)
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.procs.len()
    }
}

fn apply_rule(procs: &mut HashSet<String>, token: &str) {
    if token.eq_ignore_ascii_case("!clear-defaults") {
        procs.clear();
        return;
    }
    if let Some(rest) = token.strip_prefix('-') {
        if let Some(base) = extract_exe_basename(rest) {
            procs.remove(&base);
        }
        return;
    }
    let clean = token.strip_prefix('+').unwrap_or(token);
    if let Some(base) = extract_exe_basename(clean) {
        procs.insert(base);
    }
}

/// Extracts a normalized lowercase executable filename from a Windows (`\`) or POSIX (`/`) path.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn extract_exe_basename(path: &str) -> Option<String> {
    let trimmed = path.trim().trim_matches('"');
    if trimmed.is_empty() {
        return None;
    }
    let leaf = trimmed.rsplit(['\\', '/']).next()?.trim();
    if leaf.is_empty() {
        return None;
    }
    Some(leaf.to_ascii_lowercase())
}
