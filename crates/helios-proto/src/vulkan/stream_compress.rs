//! Fast, zero-dependency, `#![forbid(unsafe_code)]` LZ4-block stream payload codec
//! (`FLAG_COMPRESSED`) for `AF_VSOCK` and `TCP + TLS 1.3` transports.

use crate::codec::ProtoError;

/// Minimum uncompressed payload size (bytes) eligible for `FLAG_COMPRESSED` stream compression.
pub const STREAM_COMPRESS_MIN_BYTES: usize = 1024;

const LZ4_HASH_LOG: usize = 12;
const LZ4_HASH_SIZE: usize = 1 << LZ4_HASH_LOG;
const LZ4_MIN_MATCH: usize = 4;
const LZ4_LAST_LITERALS: usize = 5;
const LZ4_MFLIMIT: usize = 12;
const LZ4_MAX_OFFSET: usize = 65_535;

#[inline]
fn lz4_read32(src: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]])
}

#[inline]
fn lz4_hash(val: u32) -> usize {
    (val.wrapping_mul(2_654_435_761) >> (32 - LZ4_HASH_LOG)) as usize
}

#[inline]
fn lz4_write_ext_len(out: &mut Vec<u8>, mut extra: usize) {
    while extra >= 255 {
        out.push(255);
        extra -= 255;
    }
    out.push(extra as u8);
}

#[inline]
fn lz4_read_ext_len(src: &[u8], pos: &mut usize, base: usize) -> Result<usize, ProtoError> {
    let mut total = base;
    loop {
        let Some(&b) = src.get(*pos) else {
            return Err(ProtoError::StreamFraming(
                "truncated compressed length".into(),
            ));
        };
        *pos += 1;
        total = total
            .checked_add(b as usize)
            .ok_or_else(|| ProtoError::StreamFraming("compressed length overflow".into()))?;
        if b != 255 {
            return Ok(total);
        }
    }
}

/// Compresses `src` using a fast LZ4-block codec with a 4-byte LE uncompressed-length prefix
/// for `FLAG_COMPRESSED` stream packets (`AF_VSOCK` / TCP).
///
/// Returns `None` when `src` is smaller than [`STREAM_COMPRESS_MIN_BYTES`] or incompressible
/// (fails to save at least 12.5% and 128 bytes), aborting early on high-entropy payloads.
pub fn compress_stream_payload(src: &[u8]) -> Option<Vec<u8>> {
    if src.len() < STREAM_COMPRESS_MIN_BYTES || src.len() > u32::MAX as usize {
        return None;
    }
    let max_out = src.len().saturating_sub((src.len() / 8).max(128));
    let mut out = Vec::with_capacity((src.len() / 2).min(max_out));
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());

    let mut table = [0u32; LZ4_HASH_SIZE];
    let limit = src.len() - LZ4_MFLIMIT;
    let match_limit = src.len() - LZ4_LAST_LITERALS;
    table[lz4_hash(lz4_read32(src, 0))] = 0;

    let (mut anchor, mut ip) = (0usize, 1usize);
    while ip < limit {
        let (mut forward_ip, mut step, mut search_nb) = (ip, 1usize, 1usize << 6);
        let candidate = loop {
            ip = forward_ip;
            forward_ip = ip + step;
            search_nb += 1;
            step = search_nb >> 6;
            if forward_ip > limit {
                break None;
            }
            let val = lz4_read32(src, ip);
            let h = lz4_hash(val);
            let cand = table[h] as usize;
            table[h] = ip as u32;
            if ip > cand && (ip - cand) <= LZ4_MAX_OFFSET && lz4_read32(src, cand) == val {
                break Some(cand);
            }
        };
        let Some(mut cand) = candidate else {
            break;
        };
        while ip > anchor && cand > 0 && src[ip - 1] == src[cand - 1] {
            ip -= 1;
            cand -= 1;
        }
        let offset = (ip - cand) as u16;
        let (mut m_ip, mut m_cand) = (ip + LZ4_MIN_MATCH, cand + LZ4_MIN_MATCH);
        let mut found_mismatch = false;
        while m_ip + 8 <= match_limit {
            let a = u64::from_le_bytes(src[m_ip..m_ip + 8].try_into().unwrap());
            let b = u64::from_le_bytes(src[m_cand..m_cand + 8].try_into().unwrap());
            if a != b {
                m_ip += ((a ^ b).trailing_zeros() / 8) as usize;
                found_mismatch = true;
                break;
            }
            m_ip += 8;
            m_cand += 8;
        }
        if !found_mismatch {
            while m_ip < match_limit && src[m_ip] == src[m_cand] {
                m_ip += 1;
                m_cand += 1;
            }
        }

        let lit_len = ip - anchor;
        let match_extra = (m_ip - ip) - LZ4_MIN_MATCH;
        if out.len() + 1 + lit_len + lit_len / 255 + 3 + match_extra / 255 >= max_out {
            return None;
        }
        out.push(((lit_len.min(15) as u8) << 4) | (match_extra.min(15) as u8));
        if lit_len >= 15 {
            lz4_write_ext_len(&mut out, lit_len - 15);
        }
        out.extend_from_slice(&src[anchor..ip]);
        out.extend_from_slice(&offset.to_le_bytes());
        if match_extra >= 15 {
            lz4_write_ext_len(&mut out, match_extra - 15);
        }
        ip = m_ip;
        anchor = ip;
        if ip >= limit {
            break;
        }
        table[lz4_hash(lz4_read32(src, ip - 2))] = (ip - 2) as u32;
    }

    let lit_len = src.len() - anchor;
    if out.len() + 1 + lit_len / 255 + 1 + lit_len > max_out {
        return None;
    }
    out.push((lit_len.min(15) as u8) << 4);
    if lit_len >= 15 {
        lz4_write_ext_len(&mut out, lit_len - 15);
    }
    out.extend_from_slice(&src[anchor..]);
    (out.len() <= max_out).then_some(out)
}

/// Decompresses a `FLAG_COMPRESSED` stream payload into `out`, enforcing `max_uncompressed`
/// BEFORE allocating to prevent decompression bombs.
pub fn decompress_stream_payload(
    src: &[u8],
    max_uncompressed: usize,
    out: &mut Vec<u8>,
) -> Result<(), ProtoError> {
    if src.len() < 4 {
        return Err(ProtoError::UnexpectedEof {
            need: 4,
            have: src.len(),
        });
    }
    let expected_len = u32::from_le_bytes([src[0], src[1], src[2], src[3]]) as usize;
    if expected_len > max_uncompressed {
        return Err(ProtoError::CapExceeded {
            len: expected_len,
            cap: max_uncompressed,
        });
    }
    out.clear();
    out.reserve(expected_len);

    let mut pos = 4usize;
    while pos < src.len() {
        let token = src[pos];
        pos += 1;
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            lit_len = lz4_read_ext_len(src, &mut pos, lit_len)?;
        }
        let lit_end = pos
            .checked_add(lit_len)
            .filter(|&e| e <= src.len())
            .ok_or_else(|| ProtoError::StreamFraming("compressed literals out of bounds".into()))?;
        if out
            .len()
            .checked_add(lit_len)
            .is_none_or(|e| e > expected_len)
        {
            return Err(ProtoError::StreamFraming(
                "compressed literal overflow".into(),
            ));
        }
        out.extend_from_slice(&src[pos..lit_end]);
        pos = lit_end;
        if pos == src.len() {
            break;
        }
        if pos + 2 > src.len() {
            return Err(ProtoError::StreamFraming("truncated match offset".into()));
        }
        let offset = u16::from_le_bytes([src[pos], src[pos + 1]]) as usize;
        pos += 2;
        if offset == 0 || offset > out.len() {
            return Err(ProtoError::StreamFraming("invalid match offset".into()));
        }
        let mut match_len = ((token & 0x0F) as usize) + LZ4_MIN_MATCH;
        if (token & 0x0F) == 15 {
            match_len = lz4_read_ext_len(src, &mut pos, match_len)?;
        }
        if out
            .len()
            .checked_add(match_len)
            .is_none_or(|e| e > expected_len)
        {
            return Err(ProtoError::StreamFraming(
                "compressed match overflow".into(),
            ));
        }
        let start = out.len() - offset;
        if offset == 1 {
            out.resize(out.len() + match_len, out[start]);
        } else if offset >= match_len {
            out.extend_from_within(start..start + match_len);
        } else {
            let mut rem = match_len;
            while rem > 0 {
                let step = (out.len() - start).min(rem);
                out.extend_from_within(start..start + step);
                rem -= step;
            }
        }
    }
    if out.len() != expected_len {
        return Err(ProtoError::StreamFraming(format!(
            "compressed size mismatch: expected {expected_len}, got {}",
            out.len()
        )));
    }
    Ok(())
}
