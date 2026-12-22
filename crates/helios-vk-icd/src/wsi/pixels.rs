//! SIMD-accelerated (AVX2 / SSE4.1 / scalar) `ReadbackShm` pixel copy and RGBA/BGRA swizzle.

use super::*;

pub(super) fn is_rgba_format(format: i32) -> bool {
    format == vk::Format::R8G8B8A8_UNORM.as_raw()
        || format == vk::Format::R8G8B8A8_SRGB.as_raw()
        || format == vk::Format::R8G8B8A8_SNORM.as_raw()
        || format == vk::Format::R8G8B8A8_UINT.as_raw()
}

pub(super) fn format_bytes_per_pixel(format: i32) -> usize {
    if format == vk::Format::R16G16B16A16_SFLOAT.as_raw()
        || format == vk::Format::R16G16B16A16_UNORM.as_raw()
    {
        8
    } else {
        4
    }
}

pub(super) fn is_hdr_or_10bit_format(format: i32) -> bool {
    format == vk::Format::A2B10G10R10_UNORM_PACK32.as_raw()
        || format == vk::Format::A2R10G10B10_UNORM_PACK32.as_raw()
        || format == vk::Format::R16G16B16A16_SFLOAT.as_raw()
}

#[inline]
fn f16_to_u8_srgb(bits: u16) -> u8 {
    let sign = (bits >> 15) & 1;
    if sign != 0 {
        return 0;
    }
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x3FF) as u32;
    let val = if exp == 0 {
        (mant as f32) * (1.0 / 16_777_216.0)
    } else if exp == 31 {
        if mant == 0 {
            1.0
        } else {
            0.0
        }
    } else {
        let f_bits = (((exp + (127 - 15)) as u32) << 23) | (mant << 13);
        f32::from_bits(f_bits)
    };
    let clamped = val.clamp(0.0, 1.0);
    let encoded = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[inline]
fn convert_row_to_bgra8(s_row: &[u8], d_row: &mut [u8], width: usize, format: i32) {
    if format == vk::Format::A2B10G10R10_UNORM_PACK32.as_raw() {
        for x in 0..width {
            let s = x * 4;
            let px = u32::from_le_bytes([s_row[s], s_row[s + 1], s_row[s + 2], s_row[s + 3]]);
            let r = ((px & 0x3FF) >> 2) as u8;
            let g = (((px >> 10) & 0x3FF) >> 2) as u8;
            let b = (((px >> 20) & 0x3FF) >> 2) as u8;
            let a = (((px >> 30) & 0x3) * 85) as u8;
            d_row[s] = b;
            d_row[s + 1] = g;
            d_row[s + 2] = r;
            d_row[s + 3] = a;
        }
    } else if format == vk::Format::A2R10G10B10_UNORM_PACK32.as_raw() {
        for x in 0..width {
            let s = x * 4;
            let px = u32::from_le_bytes([s_row[s], s_row[s + 1], s_row[s + 2], s_row[s + 3]]);
            let b = ((px & 0x3FF) >> 2) as u8;
            let g = (((px >> 10) & 0x3FF) >> 2) as u8;
            let r = (((px >> 20) & 0x3FF) >> 2) as u8;
            let a = (((px >> 30) & 0x3) * 85) as u8;
            d_row[s] = b;
            d_row[s + 1] = g;
            d_row[s + 2] = r;
            d_row[s + 3] = a;
        }
    } else if format == vk::Format::R16G16B16A16_SFLOAT.as_raw() {
        for x in 0..width {
            let s = x * 8;
            let d = x * 4;
            let r = u16::from_le_bytes([s_row[s], s_row[s + 1]]);
            let g = u16::from_le_bytes([s_row[s + 2], s_row[s + 3]]);
            let b = u16::from_le_bytes([s_row[s + 4], s_row[s + 5]]);
            let a = u16::from_le_bytes([s_row[s + 6], s_row[s + 7]]);
            d_row[d] = f16_to_u8_srgb(b);
            d_row[d + 1] = f16_to_u8_srgb(g);
            d_row[d + 2] = f16_to_u8_srgb(r);
            d_row[d + 3] = f16_to_u8_srgb(a);
        }
    }
}

/// Format-aware variant of [`copy_rows_to_bgra`] supporting 8-bit BGRA/RGBA, 10-bit
/// `A2B10G10R10`/`A2R10G10B10`, and 16-bit float `R16G16B16A16_SFLOAT` swapchains.
#[allow(clippy::too_many_arguments)]
pub(super) fn copy_rows_format_to_bgra(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    format: i32,
) -> bool {
    if !is_hdr_or_10bit_format(format) {
        return copy_rows_to_bgra(
            src,
            src_stride,
            dst,
            dst_stride,
            width,
            height,
            is_rgba_format(format),
        );
    }
    let src_bpp = format_bytes_per_pixel(format);
    let Some(src_row_bytes) = width.checked_mul(src_bpp) else {
        return false;
    };
    let Some(dst_row_bytes) = width.checked_mul(4) else {
        return false;
    };
    if dst_row_bytes == 0 || height == 0 {
        return true;
    }
    if src_stride < src_row_bytes || dst_stride < dst_row_bytes {
        return false;
    }
    let Some(src_needed) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(src_row_bytes))
    else {
        return false;
    };
    let Some(dst_needed) = (height - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(dst_row_bytes))
    else {
        return false;
    };
    if src.len() < src_needed || dst.len() < dst_needed {
        return false;
    }
    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + src_row_bytes];
        let d_row = &mut dst[y * dst_stride..y * dst_stride + dst_row_bytes];
        convert_row_to_bgra8(s_row, d_row, width, format);
    }
    true
}

/// Format-aware zero-staging copy from raw SHM pointer into a 32bpp BGRA8 destination buffer.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn copy_rows_format_to_bgra_from_ptr(
    src_ptr: *const u8,
    src_len: usize,
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    format: i32,
) -> bool {
    if !is_hdr_or_10bit_format(format) {
        return unsafe {
            copy_rows_to_bgra_from_ptr(
                src_ptr,
                src_len,
                src_stride,
                dst,
                dst_stride,
                width,
                height,
                is_rgba_format(format),
            )
        };
    }
    let src_bpp = format_bytes_per_pixel(format);
    let Some(src_row_bytes) = width.checked_mul(src_bpp) else {
        return false;
    };
    let Some(dst_row_bytes) = width.checked_mul(4) else {
        return false;
    };
    if dst_row_bytes == 0 || height == 0 {
        return true;
    }
    if src_ptr.is_null() || src_stride < src_row_bytes || dst_stride < dst_row_bytes {
        return false;
    }
    let Some(src_needed) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(src_row_bytes))
    else {
        return false;
    };
    let Some(dst_needed) = (height - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(dst_row_bytes))
    else {
        return false;
    };
    if src_len < src_needed || dst.len() < dst_needed {
        return false;
    }
    let mut row_tmp = vec![0u8; src_row_bytes];
    for y in 0..height {
        // SAFETY: `y * src_stride + src_row_bytes <= src_needed <= src_len`.
        let s_ptr = unsafe { src_ptr.add(y * src_stride) };
        unsafe {
            stream_copy_from_shm(s_ptr, row_tmp.as_mut_ptr(), src_row_bytes, false);
        }
        let d_row = &mut dst[y * dst_stride..y * dst_stride + dst_row_bytes];
        convert_row_to_bgra8(&row_tmp, d_row, width, format);
    }
    true
}

/// Copies a `width x height` 32bpp image row-by-row from `src` (`src_stride`) into `dst`
/// (`dst_stride`, typically exact tight `width * 4`), swizzling RGBA -> BGRA when `swizzle_rb` is true.
pub fn copy_rows_to_bgra(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    swizzle_rb: bool,
) -> bool {
    let Some(row_bytes) = width.checked_mul(4) else {
        return false;
    };
    if row_bytes == 0 || height == 0 {
        return true;
    }
    if src_stride < row_bytes || dst_stride < row_bytes {
        return false;
    }
    let Some(src_needed) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    let Some(dst_needed) = (height - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    if src.len() < src_needed || dst.len() < dst_needed {
        return false;
    }

    if src_stride == row_bytes && dst_stride == row_bytes {
        let total = row_bytes * height;
        if swizzle_rb {
            copy_swizzle_rb_cached(&src[..total], &mut dst[..total]);
        } else {
            dst[..total].copy_from_slice(&src[..total]);
        }
        return true;
    }

    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        if swizzle_rb {
            copy_swizzle_rb_cached(s_row, d_row);
        } else {
            d_row.copy_from_slice(s_row);
        }
    }
    true
}

/// Decodes a tight-stride `PIXEL_ENCODING_RLE4` 32bpp frame directly into a 32bpp BGRA8
/// destination buffer (such as `Win32Presenter::dib_bits`), fusing RGBA -> BGRA swizzle.
#[cfg_attr(not(any(target_os = "windows", test)), allow(dead_code))]
pub(super) fn decode_rle4_format_to_bgra(
    encoded: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    format: i32,
) -> bool {
    if is_hdr_or_10bit_format(format) {
        return false;
    }
    let Some(total) = width.checked_mul(height).and_then(|n| n.checked_mul(4)) else {
        return false;
    };
    if total == 0 {
        return true;
    }
    if dst.len() < total {
        return false;
    }
    decompress_pixels_rle4(encoded, &mut dst[..total], is_rgba_format(format))
}

/// SIMD-accelerated cached-RAM copy with fused RGBA8 <-> BGRA8 red/blue channel swizzle.
fn copy_swizzle_rb_cached(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified above; `src` and `dst` have at least `len` bytes.
            unsafe { copy_swizzle_rb_avx2(src.as_ptr(), dst.as_mut_ptr(), len) };
            return;
        }
        if std::arch::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 verified above; `src` and `dst` have at least `len` bytes.
            unsafe { copy_swizzle_rb_ssse3(src.as_ptr(), dst.as_mut_ptr(), len) };
            return;
        }
    }
    for (d, s) in dst[..len]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src[..len].as_chunks::<4>().0.iter())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = s[3];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_swizzle_rb_avx2(mut src: *const u8, mut dst: *mut u8, mut rem: usize) {
    use core::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
    };

    let mask = _mm256_setr_epi8(
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15, 2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11,
        14, 13, 12, 15,
    );
    while rem >= 128 {
        unsafe {
            let s = src.cast::<__m256i>();
            let d = dst.cast::<__m256i>();
            let v0 = _mm256_shuffle_epi8(_mm256_loadu_si256(s), mask);
            let v1 = _mm256_shuffle_epi8(_mm256_loadu_si256(s.add(1)), mask);
            let v2 = _mm256_shuffle_epi8(_mm256_loadu_si256(s.add(2)), mask);
            let v3 = _mm256_shuffle_epi8(_mm256_loadu_si256(s.add(3)), mask);
            _mm256_storeu_si256(d, v0);
            _mm256_storeu_si256(d.add(1), v1);
            _mm256_storeu_si256(d.add(2), v2);
            _mm256_storeu_si256(d.add(3), v3);
            src = src.add(128);
            dst = dst.add(128);
        }
        rem -= 128;
    }
    while rem >= 32 {
        unsafe {
            let v = _mm256_shuffle_epi8(_mm256_loadu_si256(src.cast::<__m256i>()), mask);
            _mm256_storeu_si256(dst.cast::<__m256i>(), v);
            src = src.add(32);
            dst = dst.add(32);
        }
        rem -= 32;
    }
    while rem >= 4 {
        unsafe {
            *dst = *src.add(2);
            *dst.add(1) = *src.add(1);
            *dst.add(2) = *src;
            *dst.add(3) = *src.add(3);
            src = src.add(4);
            dst = dst.add(4);
        }
        rem -= 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn copy_swizzle_rb_ssse3(mut src: *const u8, mut dst: *mut u8, mut rem: usize) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_setr_epi8, _mm_shuffle_epi8, _mm_storeu_si128,
    };

    let mask = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    while rem >= 64 {
        unsafe {
            let s = src.cast::<__m128i>();
            let d = dst.cast::<__m128i>();
            let v0 = _mm_shuffle_epi8(_mm_loadu_si128(s), mask);
            let v1 = _mm_shuffle_epi8(_mm_loadu_si128(s.add(1)), mask);
            let v2 = _mm_shuffle_epi8(_mm_loadu_si128(s.add(2)), mask);
            let v3 = _mm_shuffle_epi8(_mm_loadu_si128(s.add(3)), mask);
            _mm_storeu_si128(d, v0);
            _mm_storeu_si128(d.add(1), v1);
            _mm_storeu_si128(d.add(2), v2);
            _mm_storeu_si128(d.add(3), v3);
            src = src.add(64);
            dst = dst.add(64);
        }
        rem -= 64;
    }
    while rem >= 16 {
        unsafe {
            let v = _mm_shuffle_epi8(_mm_loadu_si128(src.cast::<__m128i>()), mask);
            _mm_storeu_si128(dst.cast::<__m128i>(), v);
            src = src.add(16);
            dst = dst.add(16);
        }
        rem -= 16;
    }
    while rem >= 4 {
        unsafe {
            *dst = *src.add(2);
            *dst.add(1) = *src.add(1);
            *dst.add(2) = *src;
            *dst.add(3) = *src.add(3);
            src = src.add(4);
            dst = dst.add(4);
        }
        rem -= 4;
    }
}

/// High-bandwidth streaming copy from PCIe BAR2 Write-Combining (`resource2_wc`) SHM into
/// cached guest RAM using AVX2 `VMOVNTDQA` / SSE4.1 `MOVNTDQA` streaming loads (~10-20 GB/s vs
/// ~240 MB/s for normal loads on WC/UC PCIe BARs).
///
/// When `swizzle_rb` is true (`len` must be a multiple of 4), RGBA8 -> BGRA8 channel swap is
/// fused directly in SIMD registers (`VPSHUFB` / `PSHUFB`) in a single pass with zero extra
/// memory traffic.
///
/// # Safety
/// `src` must be valid for reads of `len` bytes, `dst` must be valid for writes of `len` bytes,
/// and the two regions must not overlap.
pub(crate) unsafe fn stream_copy_from_shm(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    swizzle_rb: bool,
) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            if !swizzle_rb || ((src as usize) & 3) == 0 {
                // SAFETY: AVX2 runtime-checked above; caller guarantees bounds & non-overlap.
                unsafe { stream_copy_avx2(src, dst, len, swizzle_rb) };
                return;
            }
            // Rare non-4-byte-aligned source with swizzle: stream raw then swizzle in cached RAM.
            unsafe {
                stream_copy_avx2(src, dst, len, false);
                swizzle_rb_in_place(dst, len);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3")
        {
            if !swizzle_rb || ((src as usize) & 3) == 0 {
                // SAFETY: SSE4.1+SSSE3 runtime-checked above; caller guarantees bounds & non-overlap.
                unsafe { stream_copy_sse41(src, dst, len, swizzle_rb) };
                return;
            }
            unsafe {
                stream_copy_sse41(src, dst, len, false);
                swizzle_rb_in_place(dst, len);
            }
            return;
        }
    }
    // Portable fallback: bulk copy into cached RAM then optional in-place swizzle.
    // SAFETY: Caller guarantees valid non-overlapping `src` and `dst` of `len` bytes.
    unsafe {
        ptr::copy_nonoverlapping(src, dst, len);
        if swizzle_rb {
            swizzle_rb_in_place(dst, len);
        }
    }
}

#[inline]
unsafe fn swizzle_rb_in_place(dst: *mut u8, len: usize) {
    let slice = unsafe { slice::from_raw_parts_mut(dst, len) };
    for px in slice.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_copy_avx2(mut src: *const u8, mut dst: *mut u8, mut rem: usize, swizzle_rb: bool) {
    use core::arch::x86_64::{
        __m256i, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
        _mm256_stream_load_si256, _mm_lfence,
    };

    _mm_lfence();
    let misalign = (src as usize) & 31;
    if misalign != 0 {
        let prefix = (32 - misalign).min(rem);
        unsafe {
            ptr::copy_nonoverlapping(src, dst, prefix);
            if swizzle_rb {
                swizzle_rb_in_place(dst, prefix);
            }
            src = src.add(prefix);
            dst = dst.add(prefix);
        }
        rem -= prefix;
    }

    if swizzle_rb {
        let mask = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15, 2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8,
            11, 14, 13, 12, 15,
        );
        while rem >= 128 {
            unsafe {
                let s = src.cast::<__m256i>();
                let d = dst.cast::<__m256i>();
                let v0 = _mm256_shuffle_epi8(_mm256_stream_load_si256(s), mask);
                let v1 = _mm256_shuffle_epi8(_mm256_stream_load_si256(s.add(1)), mask);
                let v2 = _mm256_shuffle_epi8(_mm256_stream_load_si256(s.add(2)), mask);
                let v3 = _mm256_shuffle_epi8(_mm256_stream_load_si256(s.add(3)), mask);
                _mm256_storeu_si256(d, v0);
                _mm256_storeu_si256(d.add(1), v1);
                _mm256_storeu_si256(d.add(2), v2);
                _mm256_storeu_si256(d.add(3), v3);
                src = src.add(128);
                dst = dst.add(128);
            }
            rem -= 128;
        }
        while rem >= 32 {
            unsafe {
                let v = _mm256_shuffle_epi8(_mm256_stream_load_si256(src.cast::<__m256i>()), mask);
                _mm256_storeu_si256(dst.cast::<__m256i>(), v);
                src = src.add(32);
                dst = dst.add(32);
            }
            rem -= 32;
        }
    } else {
        while rem >= 128 {
            unsafe {
                let s = src.cast::<__m256i>();
                let d = dst.cast::<__m256i>();
                let v0 = _mm256_stream_load_si256(s);
                let v1 = _mm256_stream_load_si256(s.add(1));
                let v2 = _mm256_stream_load_si256(s.add(2));
                let v3 = _mm256_stream_load_si256(s.add(3));
                _mm256_storeu_si256(d, v0);
                _mm256_storeu_si256(d.add(1), v1);
                _mm256_storeu_si256(d.add(2), v2);
                _mm256_storeu_si256(d.add(3), v3);
                src = src.add(128);
                dst = dst.add(128);
            }
            rem -= 128;
        }
        while rem >= 32 {
            unsafe {
                let v = _mm256_stream_load_si256(src.cast::<__m256i>());
                _mm256_storeu_si256(dst.cast::<__m256i>(), v);
                src = src.add(32);
                dst = dst.add(32);
            }
            rem -= 32;
        }
    }

    if rem > 0 {
        unsafe {
            ptr::copy_nonoverlapping(src, dst, rem);
            if swizzle_rb {
                swizzle_rb_in_place(dst, rem);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn stream_copy_sse41(
    mut src: *const u8,
    mut dst: *mut u8,
    mut rem: usize,
    swizzle_rb: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_lfence, _mm_setr_epi8, _mm_shuffle_epi8, _mm_storeu_si128,
        _mm_stream_load_si128,
    };

    _mm_lfence();
    let misalign = (src as usize) & 15;
    if misalign != 0 {
        let prefix = (16 - misalign).min(rem);
        unsafe {
            ptr::copy_nonoverlapping(src, dst, prefix);
            if swizzle_rb {
                swizzle_rb_in_place(dst, prefix);
            }
            src = src.add(prefix);
            dst = dst.add(prefix);
        }
        rem -= prefix;
    }

    if swizzle_rb {
        let mask = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
        while rem >= 64 {
            unsafe {
                let s = src.cast::<__m128i>();
                let d = dst.cast::<__m128i>();
                let v0 = _mm_shuffle_epi8(_mm_stream_load_si128(s), mask);
                let v1 = _mm_shuffle_epi8(_mm_stream_load_si128(s.add(1)), mask);
                let v2 = _mm_shuffle_epi8(_mm_stream_load_si128(s.add(2)), mask);
                let v3 = _mm_shuffle_epi8(_mm_stream_load_si128(s.add(3)), mask);
                _mm_storeu_si128(d, v0);
                _mm_storeu_si128(d.add(1), v1);
                _mm_storeu_si128(d.add(2), v2);
                _mm_storeu_si128(d.add(3), v3);
                src = src.add(64);
                dst = dst.add(64);
            }
            rem -= 64;
        }
        while rem >= 16 {
            unsafe {
                let v = _mm_shuffle_epi8(_mm_stream_load_si128(src.cast::<__m128i>()), mask);
                _mm_storeu_si128(dst.cast::<__m128i>(), v);
                src = src.add(16);
                dst = dst.add(16);
            }
            rem -= 16;
        }
    } else {
        while rem >= 64 {
            unsafe {
                let s = src.cast::<__m128i>();
                let d = dst.cast::<__m128i>();
                let v0 = _mm_stream_load_si128(s);
                let v1 = _mm_stream_load_si128(s.add(1));
                let v2 = _mm_stream_load_si128(s.add(2));
                let v3 = _mm_stream_load_si128(s.add(3));
                _mm_storeu_si128(d, v0);
                _mm_storeu_si128(d.add(1), v1);
                _mm_storeu_si128(d.add(2), v2);
                _mm_storeu_si128(d.add(3), v3);
                src = src.add(64);
                dst = dst.add(64);
            }
            rem -= 64;
        }
        while rem >= 16 {
            unsafe {
                let v = _mm_stream_load_si128(src.cast::<__m128i>());
                _mm_storeu_si128(dst.cast::<__m128i>(), v);
                src = src.add(16);
                dst = dst.add(16);
            }
            rem -= 16;
        }
    }

    if rem > 0 {
        unsafe {
            ptr::copy_nonoverlapping(src, dst, rem);
            if swizzle_rb {
                swizzle_rb_in_place(dst, rem);
            }
        }
    }
}

/// Zero-staging variant of [`copy_rows_to_bgra`] copying directly from a raw SHM pointer into
/// a destination buffer without forming `&[u8]` over `MAP_SHARED`.
///
/// # Safety
/// `src_ptr` must be valid for reads of `src_len` bytes and not overlap `dst`.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn copy_rows_to_bgra_from_ptr(
    src_ptr: *const u8,
    src_len: usize,
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    swizzle_rb: bool,
) -> bool {
    let Some(row_bytes) = width.checked_mul(4) else {
        return false;
    };
    if row_bytes == 0 || height == 0 {
        return true;
    }
    if src_ptr.is_null() || src_stride < row_bytes || dst_stride < row_bytes {
        return false;
    }
    let Some(src_needed) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    let Some(dst_needed) = (height - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    if src_len < src_needed || dst.len() < dst_needed {
        return false;
    }

    if src_stride == row_bytes && dst_stride == row_bytes {
        let total = row_bytes * height;
        // Single-pass VMOVNTDQA streaming read + fused VPSHUFB swizzle (critical for PCIe BAR2 WC).
        // SAFETY: Validated non-overlapping bounds above; `total` is a multiple of 4.
        unsafe {
            stream_copy_from_shm(src_ptr, dst.as_mut_ptr(), total, swizzle_rb);
        }
        return true;
    }

    for y in 0..height {
        // SAFETY: `y * src_stride + row_bytes <= src_needed <= src_len`.
        let s_ptr = unsafe { src_ptr.add(y * src_stride) };
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        // SAFETY: Validated non-overlapping row bounds; `row_bytes` is a multiple of 4.
        unsafe {
            stream_copy_from_shm(s_ptr, d_row.as_mut_ptr(), row_bytes, swizzle_rb);
        }
    }
    true
}
