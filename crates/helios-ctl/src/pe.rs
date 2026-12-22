//! Lightweight, safe PE32 / PE32+ parser for architecture detection, static/delay DLL import
//! inspection, and Direct3D 12 Agility SDK export detection.

use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::Path;

const IMAGE_FILE_MACHINE_I386: u16 = 0x014c;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const PE32_OPTIONAL_MAGIC: u16 = 0x010b;
const PE32PLUS_OPTIONAL_MAGIC: u16 = 0x020b;

/// DirectX / Streamline DLLs indicating Direct3D / DXGI usage.
const DIRECTX_IMPORT_DLLS: &[&str] = &[
    "dxgi.dll",
    "d3d12.dll",
    "d3d11.dll",
    "d3d10core.dll",
    "d3d10.dll",
    "d3d10_1.dll",
    "d3d9.dll",
    "d3d8.dll",
    "sl.interposer.dll",
];

/// DLL names scanned in read-only/data sections for dynamic `LoadLibrary` / `volk` callers
/// (e.g., native Vulkan titles like 3DMark Solar Bay that load `vulkan-1.dll` and `dxgi.dll`
/// via `LoadLibraryA`/`LoadLibraryW` rather than static IAT imports).
const DYNAMIC_LOAD_SCAN_DLLS: &[&str] = &[
    "vulkan-1.dll",
    "dxgi.dll",
    "d3d12.dll",
    "d3d11.dll",
    "d3d10core.dll",
];

const MAX_DYNAMIC_SCAN_SECTION_BYTES: usize = 32 * 1024 * 1024;
const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PeArch {
    X64,
    X32,
}

impl PeArch {
    pub fn dir_name(self) -> &'static str {
        match self {
            PeArch::X64 => "x64",
            PeArch::X32 => "x32",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeInfo {
    pub arch: PeArch,
    pub imports: Vec<String>,
    pub dynamic_refs: Vec<String>,
    pub exports_d3d12_agility: bool,
}

impl PeInfo {
    /// Returns `true` if the binary statically/delay-imports or dynamically references DirectX
    /// (`dxgi.dll`, `d3d*.dll`, `sl.interposer.dll`) or exports D3D12 Agility SDK symbols.
    pub fn imports_directx(&self) -> bool {
        if self.exports_d3d12_agility {
            return true;
        }
        self.imports
            .iter()
            .chain(self.dynamic_refs.iter())
            .any(|dll| {
                let lower = dll.to_ascii_lowercase();
                DIRECTX_IMPORT_DLLS.contains(&lower.as_str())
            })
    }

    /// Returns `true` if the binary statically/delay-imports or dynamically loads `vulkan-1.dll`.
    pub fn imports_vulkan(&self) -> bool {
        self.imports
            .iter()
            .chain(self.dynamic_refs.iter())
            .any(|dll| dll.eq_ignore_ascii_case("vulkan-1.dll"))
    }

    /// Returns `true` if the binary statically/delay-imports `opengl32.dll`.
    pub fn imports_opengl(&self) -> bool {
        self.imports
            .iter()
            .any(|dll| dll.eq_ignore_ascii_case("opengl32.dll"))
    }

    /// Returns `true` if the executable uses any DirectX, Vulkan, or OpenGL graphics API.
    pub fn imports_graphics_api(&self) -> bool {
        self.imports_directx() || self.imports_vulkan() || self.imports_opengl()
    }

    #[cfg(test)]
    pub fn imports_any(&self, names: &[&str]) -> bool {
        self.imports
            .iter()
            .chain(self.dynamic_refs.iter())
            .any(|dll| {
                let lower = dll.to_ascii_lowercase();
                names.iter().any(|n| lower == n.to_ascii_lowercase())
            })
    }
}

#[derive(Debug, Clone, Copy)]
struct SectionHeader {
    virtual_address: u32,
    virtual_size: u32,
    size_of_raw_data: u32,
    pointer_to_raw_data: u32,
    characteristics: u32,
}

fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let bytes: [u8; 2] = buf.get(off..off.checked_add(2)?)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_cstr(buf: &[u8], off: usize) -> Option<String> {
    let tail = buf.get(off..)?;
    let max_len = tail.len().min(512);
    let nul = tail[..max_len].iter().position(|&b| b == 0)?;
    if nul == 0 {
        return None;
    }
    Some(String::from_utf8_lossy(&tail[..nul]).into_owned())
}

fn rva_to_offset(sections: &[SectionHeader], rva: u32) -> Option<usize> {
    if rva == 0 {
        return None;
    }
    for sec in sections {
        let span = sec.virtual_size.max(sec.size_of_raw_data);
        let end = sec.virtual_address.checked_add(span)?;
        if rva >= sec.virtual_address && rva < end {
            let delta = rva - sec.virtual_address;
            if delta < sec.size_of_raw_data {
                return sec
                    .pointer_to_raw_data
                    .checked_add(delta)
                    .map(|v| v as usize);
            }
        }
    }
    None
}

fn push_unique_ci(out: &mut Vec<String>, name: String) {
    if !out.iter().any(|s| s.eq_ignore_ascii_case(&name)) {
        out.push(name);
    }
}

fn is_token_boundary(b: u8) -> bool {
    !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
}

/// Scans a slice for exact case-insensitive NUL-terminated ASCII or UTF-16LE DLL tokens
/// (e.g. `LoadLibraryA("vulkan-1.dll")` or `LoadLibraryW(L"dxgi.dll")`).
fn scan_dynamic_dll_refs(slice: &[u8], out: &mut Vec<String>) {
    for &dll in DYNAMIC_LOAD_SCAN_DLLS {
        if out.iter().any(|s| s.eq_ignore_ascii_case(dll)) {
            continue;
        }
        let needle = dll.as_bytes();
        let n = needle.len();

        // 1. ASCII NUL-terminated match (`...\0` preceded by start or non-identifier byte)
        if slice.len() > n {
            let mut found = false;
            for i in 0..=(slice.len() - n - 1) {
                if slice[i + n] != 0 {
                    continue;
                }
                if i > 0 && !is_token_boundary(slice[i - 1]) {
                    continue;
                }
                if slice[i..i + n].eq_ignore_ascii_case(needle) {
                    push_unique_ci(out, dll.to_owned());
                    found = true;
                    break;
                }
            }
            if found {
                continue;
            }
        }

        // 2. UTF-16LE NUL-terminated match
        let wide_len = n * 2;
        if slice.len() >= wide_len + 2 {
            for i in 0..=(slice.len() - wide_len - 2) {
                if slice[i + wide_len] != 0 || slice[i + wide_len + 1] != 0 {
                    continue;
                }
                if i >= 2 && slice[i - 1] == 0 && !is_token_boundary(slice[i - 2]) {
                    continue;
                }
                let mut matched = true;
                for (k, &ch) in needle.iter().enumerate() {
                    let lo = slice[i + k * 2];
                    let hi = slice[i + k * 2 + 1];
                    if hi != 0 || !lo.eq_ignore_ascii_case(&ch) {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    push_unique_ci(out, dll.to_owned());
                    break;
                }
            }
        }
    }
}

/// Parses a PE binary buffer and extracts its target architecture, static/delay imported DLL
/// names, dynamic `LoadLibrary` graphics DLL references, and D3D12 Agility SDK exports.
pub fn parse_pe_bytes(data: &[u8]) -> Option<PeInfo> {
    if data.len() < 0x40 || &data[0..2] != b"MZ" {
        return None;
    }
    let pe_off = read_u32_le(data, 0x3c)? as usize;
    if data.get(pe_off..pe_off.checked_add(4)?)? != b"PE\0\0" {
        return None;
    }

    let coff_off = pe_off.checked_add(4)?;
    let machine = read_u16_le(data, coff_off)?;
    let arch = match machine {
        IMAGE_FILE_MACHINE_AMD64 => PeArch::X64,
        IMAGE_FILE_MACHINE_I386 => PeArch::X32,
        _ => return None,
    };

    let num_sections = read_u16_le(data, coff_off + 2)? as usize;
    let opt_size = read_u16_le(data, coff_off + 16)? as usize;
    let opt_off = coff_off.checked_add(20)?;
    let sections_off = opt_off.checked_add(opt_size)?;

    let mut sections = Vec::with_capacity(num_sections.min(128));
    for i in 0..num_sections.min(128) {
        let sh = sections_off.checked_add(i.checked_mul(40)?)?;
        let virtual_size = read_u32_le(data, sh + 8)?;
        let virtual_address = read_u32_le(data, sh + 12)?;
        let size_of_raw_data = read_u32_le(data, sh + 16)?;
        let pointer_to_raw_data = read_u32_le(data, sh + 20)?;
        let characteristics = read_u32_le(data, sh + 36).unwrap_or(0);
        sections.push(SectionHeader {
            virtual_address,
            virtual_size,
            size_of_raw_data,
            pointer_to_raw_data,
            characteristics,
        });
    }

    let mut imports = Vec::new();
    let mut dynamic_refs = Vec::new();
    let mut exports_d3d12_agility = false;

    if opt_size >= 2 {
        let opt_magic = read_u16_le(data, opt_off)?;
        let (dd_rel, image_base_32) = match opt_magic {
            PE32_OPTIONAL_MAGIC => (96usize, read_u32_le(data, opt_off + 28)),
            PE32PLUS_OPTIONAL_MAGIC => (112usize, None),
            _ => {
                return Some(PeInfo {
                    arch,
                    imports,
                    dynamic_refs,
                    exports_d3d12_agility,
                });
            }
        };

        if opt_size >= dd_rel + 4 {
            let num_rva = read_u32_le(data, opt_off + dd_rel - 4).unwrap_or(0) as usize;
            let dd_off = opt_off + dd_rel;

            let get_dir = |index: usize| -> Option<(u32, u32)> {
                if index >= num_rva || dd_rel + (index + 1) * 8 > opt_size {
                    return None;
                }
                let base = dd_off + index * 8;
                let rva = read_u32_le(data, base)?;
                let size = read_u32_le(data, base + 4)?;
                if rva == 0 {
                    None
                } else {
                    Some((rva, size))
                }
            };

            // DataDirectory[0]: Export Table (check for D3D12SDKVersion / D3D12SDKPath)
            if let Some((exp_rva, _)) = get_dir(0) {
                if let Some(exp_off) = rva_to_offset(&sections, exp_rva) {
                    let num_names = read_u32_le(data, exp_off + 24).unwrap_or(0).min(4096) as usize;
                    let names_rva = read_u32_le(data, exp_off + 32).unwrap_or(0);
                    if let Some(names_off) = rva_to_offset(&sections, names_rva) {
                        for i in 0..num_names {
                            let Some(name_rva) = read_u32_le(data, names_off + i * 4) else {
                                break;
                            };
                            if let Some(name_off) = rva_to_offset(&sections, name_rva) {
                                if let Some(sym) = read_cstr(data, name_off) {
                                    if sym == "D3D12SDKVersion" || sym == "D3D12SDKPath" {
                                        exports_d3d12_agility = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // DataDirectory[1]: Import Table (IMAGE_IMPORT_DESCRIPTOR = 20 bytes)
            if let Some((imp_rva, _)) = get_dir(1) {
                if let Some(mut desc_off) = rva_to_offset(&sections, imp_rva) {
                    for _ in 0..512 {
                        let orig_first_thunk = read_u32_le(data, desc_off).unwrap_or(0);
                        let name_rva = read_u32_le(data, desc_off + 12).unwrap_or(0);
                        let first_thunk = read_u32_le(data, desc_off + 16).unwrap_or(0);
                        if orig_first_thunk == 0 && name_rva == 0 && first_thunk == 0 {
                            break;
                        }
                        if let Some(name_off) = rva_to_offset(&sections, name_rva) {
                            if let Some(dll_name) = read_cstr(data, name_off) {
                                push_unique_ci(&mut imports, dll_name);
                            }
                        }
                        desc_off = match desc_off.checked_add(20) {
                            Some(next) => next,
                            None => break,
                        };
                    }
                }
            }

            // DataDirectory[13]: Delay Import Descriptor (ImgDelayDescr = 32 bytes)
            if let Some((delay_rva, _)) = get_dir(13) {
                if let Some(mut desc_off) = rva_to_offset(&sections, delay_rva) {
                    for _ in 0..512 {
                        let gr_attrs = read_u32_le(data, desc_off).unwrap_or(0);
                        let name_rva = read_u32_le(data, desc_off + 4).unwrap_or(0);
                        if name_rva == 0 {
                            break;
                        }
                        // Bit 0 == 1 means RVA-based delay descriptor; 0 means VA-based (legacy PE32).
                        let effective_rva = if (gr_attrs & 1) != 0 {
                            Some(name_rva)
                        } else {
                            image_base_32.and_then(|base| name_rva.checked_sub(base))
                        };
                        if let Some(rva) = effective_rva {
                            if let Some(name_off) = rva_to_offset(&sections, rva) {
                                if let Some(dll_name) = read_cstr(data, name_off) {
                                    push_unique_ci(&mut imports, dll_name);
                                }
                            }
                        }
                        desc_off = match desc_off.checked_add(32) {
                            Some(next) => next,
                            None => break,
                        };
                    }
                }
            }
        }
    }

    // Scan initialized non-code sections (`.rdata`, `.data`, etc.) for dynamic `LoadLibrary`
    // references such as `volk` (`vulkan-1.dll`) or dynamic `dxgi.dll` adapter enumeration.
    for sec in &sections {
        if (sec.characteristics & IMAGE_SCN_CNT_CODE) != 0 || sec.size_of_raw_data == 0 {
            continue;
        }
        let raw_start = sec.pointer_to_raw_data as usize;
        let raw_len = (sec.size_of_raw_data as usize).min(MAX_DYNAMIC_SCAN_SECTION_BYTES);
        if let Some(end) = raw_start.checked_add(raw_len) {
            if let Some(slice) = data.get(raw_start..end.min(data.len())) {
                scan_dynamic_dll_refs(slice, &mut dynamic_refs);
            }
        }
    }

    Some(PeInfo {
        arch,
        imports,
        dynamic_refs,
        exports_d3d12_agility,
    })
}

/// Reads a file from disk and parses its PE headers/imports.
pub fn inspect_pe_file(path: &Path) -> io::Result<Option<PeInfo>> {
    let data = fs::read(path)?;
    Ok(parse_pe_bytes(&data))
}
