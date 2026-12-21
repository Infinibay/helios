//! Module binary length parsing for ELF64 cubin, CUDA fatbin, and PTX images.

use crate::*;

// ---------------------------------------------------------------------------
// Module Binary Length Parsing (ELF64 cubin, CUDA Fatbin, PTX)
// ---------------------------------------------------------------------------

/// Computes the exact byte length of a little-endian ELF64 cubin from its in-memory pointer.
///
/// # Safety
/// `ptr` must point to a valid ELF64 cubin image whose headers and section/program tables
/// reside within readable memory.
pub(crate) unsafe fn parse_elf64_cubin_len_from_ptr(ptr: *const u8) -> Option<usize> {
    // SAFETY: Caller supplies a valid ELF64 cubin beginning with at least the 64-byte header.
    let ehdr = unsafe { std::slice::from_raw_parts(ptr, 64) };
    if &ehdr[0..4] != b"\x7fELF" || ehdr[4] != 2 || ehdr[5] != 1 {
        return None;
    }
    let e_phoff = u64::from_le_bytes(ehdr[32..40].try_into().ok()?);
    let e_shoff = u64::from_le_bytes(ehdr[40..48].try_into().ok()?);
    let e_phentsize = u16::from_le_bytes(ehdr[54..56].try_into().ok()?) as u64;
    let e_phnum = u16::from_le_bytes(ehdr[56..58].try_into().ok()?) as u64;
    let e_shentsize = u16::from_le_bytes(ehdr[58..60].try_into().ok()?) as u64;
    let e_shnum = u16::from_le_bytes(ehdr[60..62].try_into().ok()?) as u64;

    let mut max_end: u64 = 64;
    if e_phoff > 0 && e_phnum > 0 && e_phentsize >= 56 && e_phnum <= 4096 {
        let ph_table_end = e_phoff.checked_add(e_phnum.checked_mul(e_phentsize)?)?;
        if ph_table_end > MAX_MODULE_IMAGE_BYTES as u64 {
            return None;
        }
        max_end = max_end.max(ph_table_end);
        for i in 0..e_phnum {
            let off = e_phoff.checked_add(i.checked_mul(e_phentsize)?)? as usize;
            // SAFETY: Valid ELF program header table entry inside the cubin image.
            let ph = unsafe { std::slice::from_raw_parts(ptr.add(off), 56) };
            let p_offset = u64::from_le_bytes(ph[8..16].try_into().ok()?);
            let p_filesz = u64::from_le_bytes(ph[32..40].try_into().ok()?);
            let seg_end = p_offset.checked_add(p_filesz)?;
            if seg_end <= MAX_MODULE_IMAGE_BYTES as u64 {
                max_end = max_end.max(seg_end);
            }
        }
    }
    if e_shoff > 0 && e_shnum > 0 && e_shentsize >= 64 && e_shnum <= 65_535 {
        let sh_table_end = e_shoff.checked_add(e_shnum.checked_mul(e_shentsize)?)?;
        if sh_table_end > MAX_MODULE_IMAGE_BYTES as u64 {
            return None;
        }
        max_end = max_end.max(sh_table_end);
        for i in 0..e_shnum {
            let off = e_shoff.checked_add(i.checked_mul(e_shentsize)?)? as usize;
            // SAFETY: Valid ELF section header table entry inside the cubin image.
            let sh = unsafe { std::slice::from_raw_parts(ptr.add(off), 64) };
            let sh_type = u32::from_le_bytes(sh[4..8].try_into().ok()?);
            let sh_offset = u64::from_le_bytes(sh[24..32].try_into().ok()?);
            let sh_size = u64::from_le_bytes(sh[32..40].try_into().ok()?);
            // Skip `SHT_NOBITS` (8), which occupies no bytes in the file image.
            if sh_type != 8 {
                let sec_end = sh_offset.checked_add(sh_size)?;
                if sec_end <= MAX_MODULE_IMAGE_BYTES as u64 {
                    max_end = max_end.max(sec_end);
                }
            }
        }
    }
    usize::try_from(max_end)
        .ok()
        .filter(|len| (64..=MAX_MODULE_IMAGE_BYTES).contains(len))
}

/// Computes the exact byte length of a raw CUDA fatbin (`0xBA55ED50` / `0x1EE55A01`) from its
/// 16-byte header (`headerSize` at `+6`, `fatSize` at `+8`).
pub(crate) fn parse_fatbin_header_len(header: &[u8]) -> Option<usize> {
    if header.len() < 16 {
        return None;
    }
    let magic = u32::from_le_bytes(header[0..4].try_into().ok()?);
    if magic != FATBIN_MAGIC_MODERN && magic != FATBIN_MAGIC_LEGACY {
        return None;
    }
    let header_size = u16::from_le_bytes(header[6..8].try_into().ok()?) as u64;
    let fat_size = u64::from_le_bytes(header[8..16].try_into().ok()?);
    if header_size < 16 {
        return None;
    }
    let total = header_size.checked_add(fat_size)?;
    usize::try_from(total)
        .ok()
        .filter(|len| (16..=MAX_MODULE_IMAGE_BYTES).contains(len))
}

/// Extracts a complete module payload (ELF64 cubin, CUDA fatbin / wrapper, or NUL-terminated PTX)
/// from an unsized guest pointer.
///
/// # Safety
/// `image` must point to a valid cubin, fatbin, fatbin wrapper, or NUL-terminated PTX string.
pub(crate) unsafe fn extract_module_image(
    image: *const c_void,
    depth: u8,
) -> Result<Vec<u8>, CuResult> {
    if image.is_null() || depth > 2 {
        return Err(CUDA_ERROR_INVALID_VALUE);
    }
    let base = image.cast::<u8>();
    // SAFETY: Any valid cubin/fatbin/PTX buffer has at least 4 readable magic bytes.
    let magic_bytes = unsafe { std::slice::from_raw_parts(base, 4) };
    let magic = u32::from_le_bytes([
        magic_bytes[0],
        magic_bytes[1],
        magic_bytes[2],
        magic_bytes[3],
    ]);

    if magic_bytes == b"\x7fELF" {
        // SAFETY: ELF64 cubin header verified by magic.
        let len =
            unsafe { parse_elf64_cubin_len_from_ptr(base) }.ok_or(CUDA_ERROR_INVALID_VALUE)?;
        // SAFETY: `len` bounded by parsed ELF64 headers and `MAX_MODULE_IMAGE_BYTES`.
        return Ok(unsafe { std::slice::from_raw_parts(base, len) }.to_vec());
    }

    if magic == FATBIN_WRAPPER_MAGIC {
        // `__fatBinC_Wrapper_t`: `{ u32 magic; u32 version; const void* data; void* filename_or_fatbins; }`.
        // SAFETY: Wrapper struct has `data` pointer at byte offset 8.
        let data_ptr = unsafe { std::ptr::read_unaligned(base.add(8).cast::<*const c_void>()) };
        return unsafe { extract_module_image(data_ptr, depth + 1) };
    }

    if magic == FATBIN_MAGIC_MODERN || magic == FATBIN_MAGIC_LEGACY {
        // SAFETY: Fatbin header is at least 16 bytes.
        let hdr = unsafe { std::slice::from_raw_parts(base, 16) };
        let len = parse_fatbin_header_len(hdr).ok_or(CUDA_ERROR_INVALID_VALUE)?;
        // SAFETY: `len` = `headerSize + fatSize` bounded by `MAX_MODULE_IMAGE_BYTES`.
        return Ok(unsafe { std::slice::from_raw_parts(base, len) }.to_vec());
    }

    // Fallback: NUL-terminated PTX source string.
    // SAFETY: Caller supplies a NUL-terminated PTX C-string.
    let cstr = unsafe { CStr::from_ptr(image.cast::<c_char>()) };
    let bytes = cstr.to_bytes_with_nul();
    if bytes.len() > MAX_MODULE_IMAGE_BYTES {
        return Err(CUDA_ERROR_INVALID_VALUE);
    }
    Ok(bytes.to_vec())
}
