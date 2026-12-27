//! Fast IEEE 802.3 CRC32 and pixel-buffer non-blank / frame-change verification.

/// Precomputed IEEE 802.3 CRC32 lookup table (polynomial 0xEDB88320).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Update a running CRC32 state (start with `0`, pass returned value back in).
#[inline]
pub fn crc32_update(prev_crc: u32, data: &[u8]) -> u32 {
    let mut crc = !prev_crc;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

/// Compute IEEE 802.3 CRC32 over a byte slice.
#[inline]
pub fn crc32(data: &[u8]) -> u32 {
    crc32_update(0, data)
}

/// Compute IEEE 802.3 CRC32 over a `u32` slice (little-endian byte order).
#[inline]
pub fn crc32_u32(data: &[u32]) -> u32 {
    crc32(bytemuck::cast_slice(data))
}

/// Compute deterministic IEEE 802.3 CRC32 hash over an arbitrary byte slice.
#[inline]
pub fn hash_bytes_crc32(data: &[u8]) -> u32 {
    crc32(data)
}

/// Verify an RGBA8/BGRA8 buffer with arbitrary `row_pitch_bytes` matches a solid expected color
/// within per-channel `tolerance`. Returns the CRC32 over active row bytes on success.
pub fn verify_rgba8_solid(
    pixels: &[u8],
    width: u32,
    height: u32,
    row_pitch_bytes: usize,
    expected: [u8; 4],
    tolerance: u8,
) -> Result<u32, String> {
    if width == 0 || height == 0 {
        return Err(format!("invalid dimensions {width}x{height}"));
    }
    let row_bytes = (width as usize).saturating_mul(4);
    let pitch = row_pitch_bytes.max(row_bytes);
    let required = (height as usize - 1)
        .saturating_mul(pitch)
        .saturating_add(row_bytes);
    if pixels.len() < required {
        return Err(format!(
            "pixel buffer too small for {width}x{height} (pitch={pitch}): got {} bytes, need >= {required}",
            pixels.len()
        ));
    }

    let mut crc = 0u32;
    for y in 0..(height as usize) {
        let start = y.saturating_mul(pitch);
        let row = &pixels[start..start + row_bytes];
        crc = crc32_update(crc, row);
        for (x, px) in row.as_chunks::<4>().0.iter().enumerate() {
            for c in 0..4 {
                if px[c].abs_diff(expected[c]) > tolerance {
                    return Err(format!(
                        "pixel mismatch at ({x},{y}): got {:?}, expected {:?} (tol={tolerance})",
                        px, expected
                    ));
                }
            }
        }
    }
    Ok(crc)
}

/// Verify two `u32` slices are equal element-for-element. Returns CRC32 of `actual` on success.
pub fn verify_u32_slice_eq(actual: &[u32], expected: &[u32]) -> Result<u32, String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "u32 slice length mismatch: got {}, expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a != e {
            return Err(format!(
                "u32 mismatch at index {i}: got 0x{a:08X} ({a}), expected 0x{e:08X} ({e})"
            ));
        }
    }
    Ok(crc32_u32(actual))
}

/// Verify two `f32` slices match within `epsilon` per element (rejecting NaN mismatches).
/// Returns CRC32 of `actual` bytes on success.
pub fn verify_f32_approx(actual: &[f32], expected: &[f32], epsilon: f32) -> Result<u32, String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "f32 slice length mismatch: got {}, expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let ok = if a == e {
            true
        } else if a.is_finite() && e.is_finite() {
            (a - e).abs() <= epsilon
        } else {
            false
        };
        if !ok {
            return Err(format!(
                "f32 mismatch at index {i}: got {a}, expected {e} (eps={epsilon})"
            ));
        }
    }
    Ok(crc32(bytemuck::cast_slice(actual)))
}

/// Summary of an inspected 4-byte-per-pixel (RGBA8 or BGRA8) frame buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameCheck {
    pub crc32: u32,
    pub non_zero: bool,
    pub non_constant: bool,
    pub width: u32,
    pub height: u32,
}

impl FrameCheck {
    /// True when the buffer has non-zero content and is not a single flat color.
    pub fn is_valid_non_blank(&self) -> bool {
        self.non_zero && self.non_constant
    }
}

/// Inspect an RGBA8/BGRA8 pixel buffer with an arbitrary `row_pitch_bytes` (>= `width * 4`).
///
/// Computes CRC32 over only the active `width * 4` bytes per row (ignoring row-pitch padding),
/// and checks whether the frame contains non-zero bytes and more than one unique 4-byte pixel.
pub fn inspect_rgba_frame(
    pixels: &[u8],
    width: u32,
    height: u32,
    row_pitch_bytes: usize,
) -> FrameCheck {
    let row_bytes = (width as usize).saturating_mul(4);
    let pitch = row_pitch_bytes.max(row_bytes);
    if width == 0 || height == 0 || pixels.len() < row_bytes {
        return FrameCheck {
            crc32: 0,
            non_zero: false,
            non_constant: false,
            width,
            height,
        };
    }

    let first_pixel = [pixels[0], pixels[1], pixels[2], pixels[3]];
    let mut crc = 0u32;
    let mut non_zero = false;
    let mut non_constant = false;

    for y in 0..(height as usize) {
        let start = y.saturating_mul(pitch);
        let end = start.saturating_add(row_bytes);
        if end > pixels.len() {
            break;
        }
        let row = &pixels[start..end];
        crc = crc32_update(crc, row);

        if !non_zero && row.iter().any(|&b| b != 0) {
            non_zero = true;
        }
        if !non_constant {
            for px in row.as_chunks::<4>().0 {
                if *px != first_pixel {
                    non_constant = true;
                    break;
                }
            }
        }
    }

    FrameCheck {
        crc32: crc,
        non_zero,
        non_constant,
        width,
        height,
    }
}

/// Convenience wrapper for tightly-packed RGBA8/BGRA8 pixel buffers.
pub fn inspect_packed_frame(pixels: &[u8], width: u32, height: u32) -> FrameCheck {
    inspect_rgba_frame(pixels, width, height, (width as usize).saturating_mul(4))
}

/// Verify a single frame is neither all-zero nor all-constant.
pub fn verify_non_blank(frame: &FrameCheck) -> Result<(), String> {
    if !frame.non_zero {
        return Err(format!(
            "frame ({}x{}) is all-zero (blank)",
            frame.width, frame.height
        ));
    }
    if !frame.non_constant {
        return Err(format!(
            "frame ({}x{}) is constant/flat color (crc=0x{:08X})",
            frame.width, frame.height, frame.crc32
        ));
    }
    Ok(())
}

/// Verify two frames are non-zero and have distinct CRC32 hashes.
///
/// Set `require_non_constant = true` for triangle/gradient renders, or `false`
/// for solid-color animated `ClearRenderTargetView` renders.
pub fn verify_frame_change(
    frame_a: &FrameCheck,
    frame_b: &FrameCheck,
    require_non_constant: bool,
) -> Result<(), String> {
    if !frame_a.non_zero {
        return Err("frame A is all-zero (blank)".to_string());
    }
    if !frame_b.non_zero {
        return Err("frame B is all-zero (blank)".to_string());
    }
    if require_non_constant {
        verify_non_blank(frame_a).map_err(|e| format!("frame A: {e}"))?;
        verify_non_blank(frame_b).map_err(|e| format!("frame B: {e}"))?;
    }
    if frame_a.crc32 == frame_b.crc32 {
        return Err(format!(
            "frame A and frame B have identical CRC32 (0x{:08X}); animation did not advance",
            frame_a.crc32
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ieee_crc32_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        let partial = crc32_update(0, b"1234");
        assert_eq!(crc32_update(partial, b"56789"), 0xCBF4_3926);
    }

    #[test]
    fn frame_blank_and_change_detection() {
        let zeros = vec![0u8; 4 * 4 * 4];
        let z = inspect_packed_frame(&zeros, 4, 4);
        assert!(!z.non_zero);
        assert!(!z.non_constant);
        assert!(verify_non_blank(&z).is_err());

        let solid = [10u8, 20, 30, 255].repeat(16);
        let s = inspect_packed_frame(&solid, 4, 4);
        assert!(s.non_zero);
        assert!(!s.non_constant);
        assert!(verify_non_blank(&s).is_err());

        let mut grad_a = solid.clone();
        grad_a[4] = 99;
        let mut grad_b = grad_a.clone();
        grad_b[8] = 188;

        let a = inspect_packed_frame(&grad_a, 4, 4);
        let b = inspect_packed_frame(&grad_b, 4, 4);
        assert!(a.is_valid_non_blank());
        assert!(b.is_valid_non_blank());
        assert!(verify_frame_change(&a, &b, true).is_ok());
        assert!(verify_frame_change(&a, &a, true).is_err());
    }

    #[test]
    fn row_pitch_padding_ignored() {
        // 2x2 image, 8 active bytes per row, 16 byte pitch with different padding garbage.
        let mut buf1 = vec![0xAAu8; 32];
        let mut buf2 = vec![0x55u8; 32];
        let row0 = [1u8, 2, 3, 255, 4, 5, 6, 255];
        let row1 = [7u8, 8, 9, 255, 10, 11, 12, 255];
        buf1[0..8].copy_from_slice(&row0);
        buf1[16..24].copy_from_slice(&row1);
        buf2[0..8].copy_from_slice(&row0);
        buf2[16..24].copy_from_slice(&row1);

        let c1 = inspect_rgba_frame(&buf1, 2, 2, 16);
        let c2 = inspect_rgba_frame(&buf2, 2, 2, 16);
        assert_eq!(c1.crc32, c2.crc32);
        assert!(c1.is_valid_non_blank());
    }

    #[test]
    fn deterministic_readback_verification_helpers() {
        assert_eq!(hash_bytes_crc32(b"123456789"), 0xCBF4_3926);

        // Solid RGBA8 with row pitch padding ignored and tolerance check.
        let mut pitched = vec![0xEEu8; 32];
        let row0 = [100u8, 150, 200, 255, 101, 149, 200, 255];
        let row1 = [99u8, 150, 201, 255, 100, 151, 199, 255];
        pitched[0..8].copy_from_slice(&row0);
        pitched[16..24].copy_from_slice(&row1);
        assert!(verify_rgba8_solid(&pitched, 2, 2, 16, [100, 150, 200, 255], 1).is_ok());
        assert!(verify_rgba8_solid(&pitched, 2, 2, 16, [100, 150, 200, 255], 0).is_err());
        assert!(verify_rgba8_solid(&pitched[..10], 2, 2, 16, [100, 150, 200, 255], 2).is_err());

        // u32 slice verification.
        let a = [1u32, 2, 3, 4];
        let b = [1u32, 2, 99, 4];
        assert_eq!(verify_u32_slice_eq(&a, &a).unwrap(), crc32_u32(&a));
        assert!(verify_u32_slice_eq(&a, &b).is_err());
        assert!(verify_u32_slice_eq(&a, &a[..3]).is_err());

        // f32 approx verification.
        let fa = [1.0f32, 2.001, -3.5];
        let fb = [1.0f32, 2.0, -3.5005];
        assert!(verify_f32_approx(&fa, &fb, 0.01).is_ok());
        assert!(verify_f32_approx(&fa, &fb, 0.0001).is_err());
        assert!(verify_f32_approx(&[f32::NAN], &[f32::NAN], 0.01).is_err());
    }
}
