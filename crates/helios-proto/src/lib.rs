//! `helios-proto`: `#![forbid(unsafe_code)]` wire protocol, generational handles,
//! zero-allocation `HCMD` binary command streams, `HPRS` present IPC, and Vulkan 1.3 codecs.

#![forbid(unsafe_code)]

pub mod cmd_stream;
pub mod codec;
pub mod cuda;
pub mod events;
pub mod handle;
pub mod opcodes;
pub mod present;
pub mod stream;
pub mod vulkan;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_extra;

pub use helios_shm::layout::{
    BulkArenaRef, HeliosPacketHeader, FLAG_ASYNC_EVENT, FLAG_BULK_REF, FLAG_COMPRESSED,
    FLAG_END_OF_FRAME, FLAG_ERROR, FLAG_INLINE_CMD_BATCH, FLAG_SYNC_REPLY, MAX_INLINE_PACKET_CAP,
    MAX_STREAM_PACKET_LEN, PRE_AUTH_MAX_PACKET_LEN,
};

pub use cmd_stream::{
    cmd_op, AlignedBuf, CmdRecordHeader, CmdRecordReader, CmdStreamHeader, CmdStreamReader,
    CmdStreamWriter, HCMD_FLAG_DYNAMIC_RENDERING, HCMD_FLAG_SECONDARY, HCMD_MAGIC, HCMD_VERSION,
};
pub use codec::{BinReader, BinWriter, ProtoError};
pub use cuda::{CudaRpcReq, CudaRpcResp};
pub use events::{
    AsyncErrorEventPayload, ErrorReplyPayload, HeliosCacheBlobHeader, PresentCompleteEvent,
    VramPressureAck, VramPressureEvent, VramPressureLevel, ASYNC_ERR_SEVERITY_DEVICE_LOST,
    ASYNC_ERR_SEVERITY_HANDLE_POISONED, HELIOS_CACHE_BLOB_ABI, HELIOS_CACHE_BLOB_MAGIC,
};
pub use handle::{handle_caps, HandleType, HeliosHandle};
pub use opcodes::{decode_bulk_ref, encode_bulk_ref, HeliosErrorCode, WaitQueueSeqPayload};
pub use present::PresentMode;
pub use stream::{read_stream_packet, write_stream_packet, StreamReadError};

/// Computes the 32-byte SHA-256 digest of `data` (used for verified host pipeline-cache lookup
/// without ever transmitting untrusted guest binary cache blobs to the host driver).
#[inline]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}
