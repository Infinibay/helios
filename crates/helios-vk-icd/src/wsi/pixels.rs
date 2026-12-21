//! SIMD-accelerated (AVX2 / SSE4.1 / scalar) `ReadbackShm` pixel copy and RGBA/BGRA swizzle.

use super::*;

pub(super) fn is_rgba_format(format: i32) -> bool {
    format == vk::Format::R8G8B8A8_UNORM.as_raw()
        || format == vk::Format::R8G8B8A8_SRGB.as_raw()
        || format == vk::Format::R8G8B8A8_SNORM.as_raw()
        || format == vk::Format::R8G8B8A8_UINT.as_raw()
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

    if !swizzle_rb && src_stride == row_bytes && dst_stride == row_bytes {
        let total = row_bytes * height;
        dst[..total].copy_from_slice(&src[..total]);
        return true;
    }

    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        if swizzle_rb {
            for x in (0..row_bytes).step_by(4) {
                d_row[x] = s_row[x + 2];
                d_row[x + 1] = s_row[x + 1];
                d_row[x + 2] = s_row[x];
                d_row[x + 3] = s_row[x + 3];
            }
        } else {
            d_row.copy_from_slice(s_row);
        }
    }
    true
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
