//! Persistent JSON ledger recording every DLL link/copy and original-file backup placed by
//! `helios-ctl` so `unbind` and `rebind` are always deterministic and reversible.

use crate::pe::PeArch;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const LEDGER_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApiProfile {
    /// DXGI + D3D11 + D3D10 + D3D12 + D3D12Core (safe default: omits D3D9/D3D8 to avoid WPF/CEF issues).
    Dx,
    /// DXGI only (`dxgi.dll`) — ideal for native Vulkan apps that dynamically load DXGI for adapter/LUID matching.
    Dxgi,
    /// DXGI + D3D12 + D3D12Core only.
    Dx12,
    /// DXGI + D3D11 + D3D10 only.
    Dx11,
    /// DXGI + D3D9 + D3D8 only.
    Dx9,
    /// Mesa Zink OpenGL (`opengl32.dll`, `libgallium_wgl.dll`).
    Gl,
    /// All DirectX (DX8–DX12) + Zink OpenGL layers.
    All,
}

impl ApiProfile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "dx" | "d3d" | "default" => Ok(Self::Dx),
            "dxgi" => Ok(Self::Dxgi),
            "dx12" | "d3d12" => Ok(Self::Dx12),
            "dx11" | "d3d11" => Ok(Self::Dx11),
            "dx9" | "d3d9" => Ok(Self::Dx9),
            "gl" | "opengl" | "zink" => Ok(Self::Gl),
            "all" => Ok(Self::All),
            other => Err(format!(
                "unknown --api profile '{other}' (expected: dx, dxgi, dx12, dx11, dx9, gl, all)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dx => "dx",
            Self::Dxgi => "dxgi",
            Self::Dx12 => "dx12",
            Self::Dx11 => "dx11",
            Self::Dx9 => "dx9",
            Self::Gl => "gl",
            Self::All => "all",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LinkMode {
    HardLink,
    Copy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundFile {
    pub dll_name: String,
    pub source_path: String,
    pub dest_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backup_path: Option<String>,
    pub mode: LinkMode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirBinding {
    pub target_dir: String,
    pub arch: PeArch,
    pub api_profile: ApiProfile,
    #[serde(default)]
    pub with_d3d9: bool,
    #[serde(default)]
    pub skip_d3d9_ui: bool,
    pub files: Vec<BoundFile>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindingsLedger {
    pub version: u32,
    pub bindings: Vec<DirBinding>,
}

impl Default for BindingsLedger {
    fn default() -> Self {
        Self {
            version: LEDGER_VERSION,
            bindings: Vec::new(),
        }
    }
}

impl BindingsLedger {
    pub fn default_path() -> PathBuf {
        if let Ok(custom) = std::env::var("HELIOS_BINDINGS_FILE") {
            if !custom.trim().is_empty() {
                return PathBuf::from(custom);
            }
        }
        #[cfg(target_os = "windows")]
        {
            let base =
                std::env::var("ProgramData").unwrap_or_else(|_| r"C:\ProgramData".to_owned());
            PathBuf::from(base)
                .join("Infinibay")
                .join("Helios")
                .join("bindings.json")
        }
        #[cfg(not(target_os = "windows"))]
        {
            let base = std::env::var("XDG_DATA_HOME").unwrap_or_else(|_| "/tmp".to_owned());
            PathBuf::from(base)
                .join("infinibay-helios")
                .join("bindings.json")
        }
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)?;
        serde_json::from_str(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json.as_bytes())?;
        // On Windows `fs::rename` fails if the destination already exists.
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn find_dir(&self, canonical_dir: &str) -> Option<&DirBinding> {
        self.bindings
            .iter()
            .find(|b| paths_equal(&b.target_dir, canonical_dir))
    }

    pub fn upsert(&mut self, binding: DirBinding) {
        if let Some(existing) = self
            .bindings
            .iter_mut()
            .find(|b| paths_equal(&b.target_dir, &binding.target_dir))
        {
            *existing = binding;
        } else {
            self.bindings.push(binding);
        }
    }
}

/// Normalizes a path string for consistent comparison (case-insensitive on Windows).
pub fn normalize_dir_key(path: &Path) -> String {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let s = resolved.to_string_lossy().into_owned();
    // Strip Windows extended-length prefix `\\?\` when present so paths stay human-readable.
    #[cfg(target_os = "windows")]
    let s = s.strip_prefix(r"\\?\").unwrap_or(&s).to_owned();
    s.trim_end_matches(['/', '\\']).to_owned()
}

pub fn paths_equal(a: &str, b: &str) -> bool {
    let a = a.trim_end_matches(['/', '\\']);
    let b = b.trim_end_matches(['/', '\\']);
    #[cfg(target_os = "windows")]
    {
        a.eq_ignore_ascii_case(b)
    }
    #[cfg(not(target_os = "windows"))]
    {
        a == b
    }
}

pub fn is_same_or_subpath(candidate: &str, root: &str) -> bool {
    let cand = candidate.trim_end_matches(['/', '\\']);
    let base = root.trim_end_matches(['/', '\\']);
    if paths_equal(cand, base) {
        return true;
    }
    #[cfg(target_os = "windows")]
    let (cand_cmp, base_cmp) = (cand.to_ascii_lowercase(), base.to_ascii_lowercase());
    #[cfg(not(target_os = "windows"))]
    let (cand_cmp, base_cmp) = (cand.to_owned(), base.to_owned());

    if let Some(rest) = cand_cmp.strip_prefix(&base_cmp) {
        rest.starts_with('/') || rest.starts_with('\\')
    } else {
        false
    }
}
