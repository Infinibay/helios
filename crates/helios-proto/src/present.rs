//! Zero-Copy Present IPC (`HPRS` structs re-exported from `helios-shm`) and WSI wire payloads
//! (`0x0801..=0x0805`, Spec 04 §2.5 & §5.3).

use crate::codec::{BinReader, BinWriter, ProtoError};
use crate::handle::HeliosHandle;

pub use helios_shm::layout::{
    ExtraPlaneLayout, PresentAck, PresentSlot, RegisterSwapchainImage, SetCursorHeader,
    UnregisterSurface, CURSOR_FLAG_VISIBLE, HELIOS_PRESENT_MAGIC, HPRS_MSG_PRESENT_ACK,
    HPRS_MSG_PRESENT_SLOT, HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE, HPRS_MSG_SET_CURSOR,
    HPRS_MSG_UNREGISTER_SURFACE, MAX_HPRS_CURSOR_DIM, PRESENT_ACK_RESERVED_CLIENT_VRR,
    PRESENT_ACK_STATUS_FALLBACK_STAGING, PRESENT_ACK_STATUS_OK,
    PRESENT_ACK_STATUS_SURFACE_NOT_FOUND, PRESENT_FLAG_DEMOTE_DESKTOP, PRESENT_FLAG_FORCE_IDR,
    PRESENT_FLAG_HAS_SYNC_FD, PRESENT_FLAG_HDR10, PRESENT_FLAG_RESIZE_PENDING,
    REG_FLAG_HAS_DEVICE_UUID, REG_FLAG_HAS_TIMELINE_SEM, REG_FLAG_MULTI_PLANE, REG_FLAG_OPAQUE_FD,
};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentMode {
    DirectZeroCopy = 0,
    ReadbackShm = 1,
    ReadbackStream = 2,
}

impl TryFrom<u8> for PresentMode {
    type Error = ProtoError;
    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        match raw {
            0 => Ok(Self::DirectZeroCopy),
            1 => Ok(Self::ReadbackShm),
            2 => Ok(Self::ReadbackStream),
            _ => Err(ProtoError::InvalidEnumValue {
                field: "PresentMode",
                value: raw as u64,
            }),
        }
    }
}

/// `OP_WSI_CREATE_SWAPCHAIN` (`0x0801`, Explicit Sync).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsiCreateSwapchainReq {
    pub swapchain_handle: HeliosHandle,
    pub old_swapchain: HeliosHandle,
    pub image_handles: Vec<HeliosHandle>,
    pub width: u32,
    pub height: u32,
    pub vk_format: i32,
    pub image_usage: u32,
    pub present_mode_vk: i32,
    pub helios_present_mode: PresentMode,
    /// Optional `VkImageFormatListCreateInfo` view formats for `VK_KHR_swapchain_mutable_format`.
    pub view_formats: Vec<i32>,
    /// `true` when guest policy (`Direct` or `Hybrid`) allows HPRS zero-copy export of swapchain
    /// images so the swapchain can seamlessly promote/demote without recreation.
    pub allow_direct_export: bool,
}

impl WsiCreateSwapchainReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.swapchain_handle);
        w.write_handle(self.old_swapchain);
        w.write_slice_with(&self.image_handles, |w, h| {
            w.write_handle(*h);
            Ok(())
        })?;
        w.write_u32(self.width);
        w.write_u32(self.height);
        w.write_i32(self.vk_format);
        w.write_u32(self.image_usage);
        w.write_i32(self.present_mode_vk);
        w.write_u8(self.helios_present_mode as u8);
        w.write_slice_with(&self.view_formats, |w, &f| {
            w.write_i32(f);
            Ok(())
        })?;
        w.write_bool(self.allow_direct_export);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let swapchain_handle = r.read_handle()?;
        let old_swapchain = r.read_handle()?;
        let image_handles = r.read_vec_capped(16, |r| r.read_handle())?;
        let width = r.read_u32()?;
        let height = r.read_u32()?;
        let vk_format = r.read_i32()?;
        let image_usage = r.read_u32()?;
        let present_mode_vk = r.read_i32()?;
        let helios_present_mode = PresentMode::try_from(r.read_u8()?)?;
        let view_formats = if r.remaining() >= 4 {
            r.read_vec_capped(64, |r| r.read_i32())?
        } else {
            Vec::new()
        };
        let allow_direct_export = if r.remaining() >= 1 {
            r.read_bool()?
        } else {
            helios_present_mode == PresentMode::DirectZeroCopy
        };
        Ok(Self {
            swapchain_handle,
            old_swapchain,
            image_handles,
            width,
            height,
            vk_format,
            image_usage,
            present_mode_vk,
            helios_present_mode,
            view_formats,
            allow_direct_export,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsiCreateSwapchainResp {
    pub vk_result: i32,
    pub timeline_sync_slot: u16,
    pub present_id_sync_slot: u16,
    pub image_count: u32,
    /// `true` iff the host swapchain exported all images to a live `HPRS` compositor/encoder
    /// and can safely accept `PresentMode::DirectZeroCopy` promotion from `Hybrid` mode.
    pub direct_present_capable: bool,
}

impl WsiCreateSwapchainResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
        w.write_u16(self.timeline_sync_slot);
        w.write_u16(self.present_id_sync_slot);
        w.write_u32(self.image_count);
        if self.direct_present_capable {
            w.write_bool(true);
        }
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let vk_result = r.read_i32()?;
        let timeline_sync_slot = r.read_u16()?;
        let present_id_sync_slot = r.read_u16()?;
        let image_count = r.read_u32()?;
        let direct_present_capable = if r.remaining() >= 1 {
            r.read_bool()?
        } else {
            false
        };
        Ok(Self {
            vk_result,
            timeline_sync_slot,
            present_id_sync_slot,
            image_count,
            direct_present_capable,
        })
    }
}

/// `OP_WSI_DESTROY_SWAPCHAIN` (`0x0802`, Async Fire-and-Forget).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WsiDestroySwapchainReq {
    pub swapchain_handle: HeliosHandle,
}

impl WsiDestroySwapchainReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.swapchain_handle);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            swapchain_handle: r.read_handle()?,
        })
    }
}

/// `OP_WSI_ACQUIRE_SYNC` (`0x0803`, Async Fire-and-Forget on SHM / Sync on stream fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WsiAcquireSyncReq {
    pub swapchain_handle: HeliosHandle,
    pub image_index: u32,
    pub semaphore_handle: HeliosHandle,
    pub fence_handle: HeliosHandle,
    pub fence_epoch: u64,
}

impl WsiAcquireSyncReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.swapchain_handle);
        w.write_u32(self.image_index);
        w.write_handle(self.semaphore_handle);
        w.write_handle(self.fence_handle);
        w.write_u64(self.fence_epoch);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            swapchain_handle: r.read_handle()?,
            image_index: r.read_u32()?,
            semaphore_handle: r.read_handle()?,
            fence_handle: r.read_handle()?,
            fence_epoch: r.read_u64()?,
        })
    }
}

/// `OP_WSI_PRESENT` (`0x0804`, Async on `DirectZeroCopy` / Sync on `ReadbackShm`/`ReadbackStream`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsiPresentReq {
    pub swapchain_handle: HeliosHandle,
    pub queue_family_index: u32,
    pub queue_index: u32,
    pub image_index: u32,
    pub mode: PresentMode,
    pub flags: u16,
    pub present_id: u64,
    pub guest_submit_ns: u64,
    /// Guest-allocated `COHERENT_SHM` `VkBuffer` handle when `mode == ReadbackShm` (or `NULL`).
    pub readback_buffer_handle: HeliosHandle,
    pub wait_semaphores: Vec<HeliosHandle>,
}

impl WsiPresentReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.swapchain_handle);
        w.write_u32(self.queue_family_index);
        w.write_u32(self.queue_index);
        w.write_u32(self.image_index);
        w.write_u8(self.mode as u8);
        w.write_u16(self.flags);
        w.write_u64(self.present_id);
        w.write_u64(self.guest_submit_ns);
        w.write_handle(self.readback_buffer_handle);
        w.write_slice_with(&self.wait_semaphores, |w, h| {
            w.write_handle(*h);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            swapchain_handle: r.read_handle()?,
            queue_family_index: r.read_u32()?,
            queue_index: r.read_u32()?,
            image_index: r.read_u32()?,
            mode: PresentMode::try_from(r.read_u8()?)?,
            flags: r.read_u16()?,
            present_id: r.read_u64()?,
            guest_submit_ns: r.read_u64()?,
            readback_buffer_handle: r.read_handle()?,
            wait_semaphores: r.read_vec_capped(64, |r| r.read_handle())?,
        })
    }
}

/// Uncompressed tight-stride raw pixels in `WsiPresentResp::stream_pixels`.
pub const PIXEL_ENCODING_RAW: u8 = 0;
/// Fast 32-bit pixel RLE encoding (`compress_pixels_rle4` / `decompress_pixels_rle4`).
pub const PIXEL_ENCODING_RLE4: u8 = 1;
/// `WsiPresentReq::flags` opt-in bit requesting async fire-and-forget GPU `ReadbackShm` copy
/// retired via `RetirePoller` into `HostStatusBlock::sync_slots[timeline_sync_slot]` (2-slot pipeline).
pub const WSI_PRESENT_FLAG_ASYNC_READBACK: u16 = 1 << 12;
/// `WsiPresentReq::flags` opt-in bit allowing host-side dirty-row bounding and optional
/// `PIXEL_ENCODING_RLE4` compaction inside the `COHERENT_SHM` readback buffer.
pub const WSI_PRESENT_FLAG_ALLOW_SHM_DELTA: u16 = 1 << 13;
/// `WsiPresentReq::flags` bit requesting a full-frame `ReadbackShm` update (resets dirty diff).
pub const WSI_PRESENT_FLAG_FULL_FRAME: u16 = 1 << 14;
/// `WsiPresentReq::flags` opt-in bit signaling the guest supports `PIXEL_ENCODING_RLE4` replies
/// on `ReadbackStream` or `ReadbackShm` (not forwarded to HPRS `DirectZeroCopy`).
pub const WSI_PRESENT_FLAG_ALLOW_RLE4: u16 = 1 << 15;
/// Maximum stream pixel payload allowed in `WsiPresentResp` (64 MiB, fits 4K 32bpp).
pub const MAX_WSI_STREAM_FRAME_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsiPresentResp {
    pub vk_result: i32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    /// Tight-stride BGRA/RGBA (or `PIXEL_ENCODING_RLE4` compressed) pixels ONLY when
    /// `mode == ReadbackStream`; empty for `DirectZeroCopy` and `ReadbackShm`.
    pub stream_pixels: Vec<u8>,
    /// Pixel payload encoding (`PIXEL_ENCODING_RAW` or `PIXEL_ENCODING_RLE4`).
    pub pixel_encoding: u8,
    /// First modified row (inclusive) for `ReadbackShm` delta updates (`0` = top row).
    pub dirty_y_start: u32,
    /// One-past-last modified row (exclusive) for `ReadbackShm` delta updates (`height` = full;
    /// `dirty_y_start == dirty_y_end` means byte-identical frame -> 0 BAR2 reads).
    pub dirty_y_end: u32,
    /// Compressed byte length written at offset 0 of the `COHERENT_SHM` readback buffer when
    /// `mode == ReadbackShm && pixel_encoding == PIXEL_ENCODING_RLE4`; `0` for raw frames.
    pub shm_payload_len: u32,
}

/// Zero-copy borrowed view of [`WsiPresentResp`] decoded directly from a response buffer
/// without cloning `stream_pixels`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WsiPresentRespBorrowed<'a> {
    pub vk_result: i32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub stream_pixels: &'a [u8],
    pub pixel_encoding: u8,
    pub dirty_y_start: u32,
    pub dirty_y_end: u32,
    pub shm_payload_len: u32,
}

impl WsiPresentResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.vk_result);
        w.write_u32(self.width);
        w.write_u32(self.height);
        w.write_u32(self.stride);
        w.write_bytes(&self.stream_pixels)?;
        let has_delta =
            self.shm_payload_len != 0 || self.dirty_y_start != 0 || self.dirty_y_end != self.height;
        if self.pixel_encoding != PIXEL_ENCODING_RAW || has_delta {
            w.write_u8(self.pixel_encoding);
        }
        if has_delta {
            w.write_u32(self.dirty_y_start);
            w.write_u32(self.dirty_y_end);
            w.write_u32(self.shm_payload_len);
        }
        Ok(())
    }

    pub fn decode_borrowed<'a>(
        r: &mut BinReader<'a>,
    ) -> Result<WsiPresentRespBorrowed<'a>, ProtoError> {
        let vk_result = r.read_i32()?;
        let width = r.read_u32()?;
        let height = r.read_u32()?;
        let stride = r.read_u32()?;
        let stream_pixels = r.read_bytes_capped(MAX_WSI_STREAM_FRAME_BYTES)?;
        let pixel_encoding = if r.remaining() >= 1 {
            r.read_u8()?
        } else {
            PIXEL_ENCODING_RAW
        };
        let (dirty_y_start, dirty_y_end, shm_payload_len) = if r.remaining() >= 12 {
            (r.read_u32()?, r.read_u32()?, r.read_u32()?)
        } else {
            (0, height, 0)
        };
        Ok(WsiPresentRespBorrowed {
            vk_result,
            width,
            height,
            stride,
            stream_pixels,
            pixel_encoding,
            dirty_y_start,
            dirty_y_end,
            shm_payload_len,
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let b = Self::decode_borrowed(r)?;
        Ok(Self {
            vk_result: b.vk_result,
            width: b.width,
            height: b.height,
            stride: b.stride,
            stream_pixels: b.stream_pixels.to_vec(),
            pixel_encoding: b.pixel_encoding,
            dirty_y_start: b.dirty_y_start,
            dirty_y_end: b.dirty_y_end,
            shm_payload_len: b.shm_payload_len,
        })
    }
}

/// Compresses a tight-stride 32bpp pixel buffer using fast zero-dependency 4-byte RLE
/// (`PIXEL_ENCODING_RLE4`), bailing out early if output does not save at least 12.5% over raw.
pub fn compress_pixels_rle4(src: &[u8]) -> Option<Vec<u8>> {
    compress_pixels_rle4_with_ratio(src, 7, 8)
}

/// Compresses a tight-stride 32bpp pixel buffer using `PIXEL_ENCODING_RLE4`, bailing out early
/// if output reaches `src.len() * max_num / max_den` bytes.
///
/// Format:
/// - `0x00..=0x7F`: literal run of `(tag + 1)` pixels (`1..=128` × 4 bytes)
/// - `0x80..=0xFE`: repeat run of `((tag & 0x7F) + 2)` pixels (`2..=128`) + 4-byte pixel
/// - `0xFF`: extended repeat run of `(u16_le + 2)` pixels (`2..=65537`) + 4-byte pixel
pub fn compress_pixels_rle4_with_ratio(
    src: &[u8],
    max_num: usize,
    max_den: usize,
) -> Option<Vec<u8>> {
    if src.len() < 64 || !src.len().is_multiple_of(4) || max_den == 0 || max_num == 0 {
        return None;
    }
    let px_count = src.len() / 4;
    let max_out = ((src.len() as u128).saturating_mul(max_num as u128) / (max_den as u128))
        .min(src.len() as u128) as usize;
    let mut out = Vec::with_capacity((src.len() / 8).clamp(256, 256 * 1024));

    #[inline(always)]
    fn px_at(src: &[u8], idx: usize) -> u32 {
        let o = idx * 4;
        u32::from_ne_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]])
    }

    let mut i = 0usize;
    while i < px_count {
        let cur = px_at(src, i);
        if i + 1 < px_count && px_at(src, i + 1) == cur {
            let max_end = (i + 65_537).min(px_count);
            let mut j = i + 2;
            while j < max_end && px_at(src, j) == cur {
                j += 1;
            }
            let run = j - i;
            if run <= 128 {
                out.push(0x80 | ((run - 2) as u8));
            } else {
                out.push(0xFF);
                out.extend_from_slice(&((run - 2) as u16).to_le_bytes());
            }
            let o = i * 4;
            out.extend_from_slice(&src[o..o + 4]);
            i = j;
        } else {
            let max_end = (i + 128).min(px_count);
            let mut j = i + 1;
            while j < max_end {
                if j + 2 < px_count {
                    let p = px_at(src, j);
                    if px_at(src, j + 1) == p && px_at(src, j + 2) == p {
                        break;
                    }
                }
                j += 1;
            }
            let lit_len = j - i;
            out.push((lit_len - 1) as u8);
            out.extend_from_slice(&src[i * 4..j * 4]);
            i = j;
        }
        if out.len() >= max_out {
            return None;
        }
    }

    (out.len() < max_out).then_some(out)
}

/// Decompresses a `PIXEL_ENCODING_RLE4` stream directly into `dst` (tight-stride 32bpp),
/// optionally fusing RGBA8 <-> BGRA8 red/blue channel swizzle in a single pass.
/// Returns `true` iff the entire `dst` slice was exactly filled without truncation or overflow.
pub fn decompress_pixels_rle4(encoded: &[u8], dst: &mut [u8], swizzle_rb: bool) -> bool {
    if !dst.len().is_multiple_of(4) {
        return false;
    }
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    while in_pos < encoded.len() {
        let tag = encoded[in_pos];
        in_pos += 1;
        if tag < 0x80 {
            let byte_len = ((tag as usize) + 1) * 4;
            if in_pos.saturating_add(byte_len) > encoded.len()
                || out_pos.saturating_add(byte_len) > dst.len()
            {
                return false;
            }
            let src_chunk = &encoded[in_pos..in_pos + byte_len];
            let dst_chunk = &mut dst[out_pos..out_pos + byte_len];
            if swizzle_rb {
                for (d, s) in dst_chunk
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src_chunk.as_chunks::<4>().0.iter())
                {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                    d[3] = s[3];
                }
            } else {
                dst_chunk.copy_from_slice(src_chunk);
            }
            in_pos += byte_len;
            out_pos += byte_len;
        } else {
            let count = if tag == 0xFF {
                if in_pos.saturating_add(2) > encoded.len() {
                    return false;
                }
                let extra = u16::from_le_bytes([encoded[in_pos], encoded[in_pos + 1]]) as usize;
                in_pos += 2;
                extra + 2
            } else {
                ((tag & 0x7F) as usize) + 2
            };
            if in_pos.saturating_add(4) > encoded.len() {
                return false;
            }
            let Some(byte_len) = count.checked_mul(4) else {
                return false;
            };
            if out_pos.saturating_add(byte_len) > dst.len() {
                return false;
            }
            let mut px = [
                encoded[in_pos],
                encoded[in_pos + 1],
                encoded[in_pos + 2],
                encoded[in_pos + 3],
            ];
            if swizzle_rb {
                px.swap(0, 2);
            }
            in_pos += 4;
            let dst_chunk = &mut dst[out_pos..out_pos + byte_len];
            for slot in dst_chunk.as_chunks_mut::<4>().0 {
                *slot = px;
            }
            out_pos += byte_len;
        }
    }
    out_pos == dst.len()
}

/// `OP_WSI_WAIT_FOR_PRESENT` (`0x0805`, stream fallback when SHM unavailable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WsiWaitForPresentReq {
    pub swapchain_handle: HeliosHandle,
    pub present_id: u64,
    pub timeout_ns: u64,
}

impl WsiWaitForPresentReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.swapchain_handle);
        w.write_u64(self.present_id);
        w.write_u64(self.timeout_ns);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            swapchain_handle: r.read_handle()?,
            present_id: r.read_u64()?,
            timeout_ns: r.read_u64()?,
        })
    }
}

/// `OP_WSI_SET_CURSOR` (`0x0806`, Async Fire-and-Forget).
///
/// Carries the guest OS hardware cursor shape & visibility while a swapchain is
/// presenting in `DirectZeroCopy` mode (bypassing the guest desktop compositor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsiSetCursorReq {
    pub swapchain_handle: HeliosHandle,
    pub visible: bool,
    pub width: u16,
    pub height: u16,
    pub hotspot_x: u16,
    pub hotspot_y: u16,
    pub rgba: Vec<u8>,
}

impl WsiSetCursorReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.swapchain_handle);
        w.write_u8(u8::from(self.visible));
        w.write_u8(0);
        w.write_u16(self.width);
        w.write_u16(self.height);
        w.write_u16(self.hotspot_x);
        w.write_u16(self.hotspot_y);
        w.write_u16(0);
        w.write_bytes(&self.rgba)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let swapchain_handle = r.read_handle()?;
        let visible = r.read_u8()? != 0;
        let _pad0 = r.read_u8()?;
        let width = r.read_u16()?;
        let height = r.read_u16()?;
        let hotspot_x = r.read_u16()?;
        let hotspot_y = r.read_u16()?;
        let _pad1 = r.read_u16()?;
        let max_bytes =
            (helios_shm::MAX_HPRS_CURSOR_DIM as usize) * (helios_shm::MAX_HPRS_CURSOR_DIM as usize) * 4;
        let rgba = r.read_bytes_capped(max_bytes)?.to_vec();
        Ok(Self {
            swapchain_handle,
            visible,
            width,
            height,
            hotspot_x,
            hotspot_y,
            rgba,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle4_compresses_ui_frame_and_roundtrips_with_swizzle() {
        // Simulate a 640x360 UI frame with large flat panels + mixed literal edges.
        let w = 640usize;
        let h = 360usize;
        let mut raw = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                if (100..104).contains(&y) && (50..250).contains(&x) {
                    // Mixed literal strip
                    raw[o] = (x & 0xFF) as u8;
                    raw[o + 1] = ((x * 3) & 0xFF) as u8;
                    raw[o + 2] = ((x * 7) & 0xFF) as u8;
                    raw[o + 3] = 0xFF;
                } else if y < 180 {
                    raw[o..o + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0xFF]);
                } else {
                    raw[o..o + 4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xFF]);
                }
            }
        }
        let encoded = compress_pixels_rle4(&raw).expect("UI frame must compress");
        assert!(
            encoded.len() * 20 < raw.len(),
            "expected >20x UI compression, got {} -> {}",
            raw.len(),
            encoded.len()
        );

        let mut decoded = vec![0u8; raw.len()];
        assert!(decompress_pixels_rle4(&encoded, &mut decoded, false));
        assert_eq!(decoded, raw);

        let mut swizzled = vec![0u8; raw.len()];
        assert!(decompress_pixels_rle4(&encoded, &mut swizzled, true));
        for (d, s) in swizzled
            .as_chunks::<4>()
            .0
            .iter()
            .zip(raw.as_chunks::<4>().0.iter())
        {
            assert_eq!(*d, [s[2], s[1], s[0], s[3]]);
        }

        // Verify WsiPresentResp::decode_borrowed zero-copy roundtrip with PIXEL_ENCODING_RLE4.
        let resp = WsiPresentResp {
            vk_result: 0,
            width: w as u32,
            height: h as u32,
            stride: (w * 4) as u32,
            stream_pixels: encoded.clone(),
            pixel_encoding: PIXEL_ENCODING_RLE4,
            dirty_y_start: 0,
            dirty_y_end: h as u32,
            shm_payload_len: 0,
        };
        let mut bw = BinWriter::with_capacity(28 + encoded.len());
        resp.encode(&mut bw).unwrap();
        let mut br = BinReader::new(bw.as_slice());
        let borrowed = WsiPresentResp::decode_borrowed(&mut br).unwrap();
        assert_eq!(borrowed.vk_result, 0);
        assert_eq!(borrowed.width, w as u32);
        assert_eq!(borrowed.height, h as u32);
        assert_eq!(borrowed.pixel_encoding, PIXEL_ENCODING_RLE4);
        assert_eq!(borrowed.stream_pixels, encoded.as_slice());
    }

    #[test]
    fn rle4_bails_out_on_noise_and_rejects_corrupt_streams() {
        let mut noise = vec![0u8; 4096];
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for b in &mut noise {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *b = state as u8;
        }
        assert!(
            compress_pixels_rle4(&noise).is_none(),
            "incompressible noise must bail out to raw"
        );

        let mut dst = vec![0u8; 16];
        assert!(!decompress_pixels_rle4(&[0x00, 1, 2], &mut dst, false)); // truncated literal
        assert!(!decompress_pixels_rle4(&[0xFF, 0x10], &mut dst, false)); // truncated extended run
        assert!(!decompress_pixels_rle4(
            &[0x85, 1, 2, 3, 4],
            &mut dst,
            false
        )); // overflows dst (7px > 4px)
        assert!(!decompress_pixels_rle4(
            &[0x80, 1, 2, 3, 4],
            &mut dst,
            false
        )); // underfills dst (2px < 4px)
    }

    #[test]
    fn wsi_present_resp_raw_omits_trailing_byte_and_supports_4k_cap() {
        let resp = WsiPresentResp {
            vk_result: 0,
            width: 4,
            height: 2,
            stride: 16,
            stream_pixels: vec![0x55; 32],
            pixel_encoding: PIXEL_ENCODING_RAW,
            dirty_y_start: 0,
            dirty_y_end: 2,
            shm_payload_len: 0,
        };
        let mut bw = BinWriter::new();
        resp.encode(&mut bw).unwrap();
        // 4*4 header fields + 4 bytes len + 32 bytes payload = 52 bytes (no trailing encoding/delta bytes).
        assert_eq!(bw.as_slice().len(), 52);
        let mut br = BinReader::new(bw.as_slice());
        let dec = WsiPresentResp::decode_borrowed(&mut br).unwrap();
        assert_eq!(dec.pixel_encoding, PIXEL_ENCODING_RAW);
        assert_eq!(dec.dirty_y_start, 0);
        assert_eq!(dec.dirty_y_end, 2);
        assert_eq!(dec.shm_payload_len, 0);
        assert_eq!(dec.stream_pixels.len(), 32);

        // Verify ReadbackShm delta + RLE4 metadata roundtrip.
        let delta_resp = WsiPresentResp {
            vk_result: 0,
            width: 1920,
            height: 1080,
            stride: 1920 * 4,
            stream_pixels: Vec::new(),
            pixel_encoding: PIXEL_ENCODING_RLE4,
            dirty_y_start: 100,
            dirty_y_end: 420,
            shm_payload_len: 65_536,
        };
        let mut bw_delta = BinWriter::new();
        delta_resp.encode(&mut bw_delta).unwrap();
        let dec_delta =
            WsiPresentResp::decode_borrowed(&mut BinReader::new(bw_delta.as_slice())).unwrap();
        assert_eq!(dec_delta.pixel_encoding, PIXEL_ENCODING_RLE4);
        assert_eq!(dec_delta.dirty_y_start, 100);
        assert_eq!(dec_delta.dirty_y_end, 420);
        assert_eq!(dec_delta.shm_payload_len, 65_536);

        // Verify WsiCreateSwapchainResp direct_present_capable wire compatibility.
        let mut bw_false = BinWriter::new();
        WsiCreateSwapchainResp {
            vk_result: 0,
            timeline_sync_slot: 384,
            present_id_sync_slot: 385,
            image_count: 3,
            direct_present_capable: false,
        }
        .encode(&mut bw_false);
        assert_eq!(bw_false.as_slice().len(), 12);
        let dec_false =
            WsiCreateSwapchainResp::decode(&mut BinReader::new(bw_false.as_slice())).unwrap();
        assert!(!dec_false.direct_present_capable);

        let mut bw_true = BinWriter::new();
        WsiCreateSwapchainResp {
            vk_result: 0,
            timeline_sync_slot: 384,
            present_id_sync_slot: 385,
            image_count: 3,
            direct_present_capable: true,
        }
        .encode(&mut bw_true);
        assert_eq!(bw_true.as_slice().len(), 13);
        let dec_true =
            WsiCreateSwapchainResp::decode(&mut BinReader::new(bw_true.as_slice())).unwrap();
        assert!(dec_true.direct_present_capable);
    }
}
