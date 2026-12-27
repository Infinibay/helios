//! Buffered, write-coalescing stream adapter for `AF_VSOCK` and `TCP + TLS 1.3` transports.
//!
//! Eliminates double `send()`/`recv()` syscalls per packet, coalesces bursts of async
//! fire-and-forget Vulkan commands into batched 64 KiB writes, bypasses intermediate copies
//! for large payloads (`>= 64 KiB`), and caches `SO_RCVTIMEO` to avoid per-RPC `setsockopt`.

use super::StreamIo;
use helios_proto::opcodes::{
    OP_CTRL_DESTROY_CONTEXT, OP_CTRL_SHUTDOWN, OP_EVT_VRAM_PRESSURE_ACK, OP_VK_DESTROY_DEVICE,
    OP_VK_DESTROY_INSTANCE, OP_VK_QUEUE_BIND_SPARSE, OP_VK_QUEUE_SUBMIT2, OP_VK_RESET_EVENT,
    OP_VK_SET_EVENT, OP_VK_SIGNAL_SEMAPHORE, OP_WSI_DESTROY_SWAPCHAIN, OP_WSI_PRESENT,
    OP_WSI_SET_CURSOR,
};
use helios_shm::layout::FLAG_END_OF_FRAME;
use std::io::{Read, Write};
use std::time::Duration;

pub(super) const STREAM_RX_BUF_CAP: usize = 256 * 1024;
pub(super) const STREAM_TX_FLUSH_THRESHOLD: usize = 256 * 1024;

/// Returns `true` when an async fire-and-forget opcode must flush the coalesced stream
/// write buffer immediately so host execution / signaling / teardown is never delayed.
#[inline]
pub(super) fn should_flush_async_stream_opcode(opcode: u16, flags: u16) -> bool {
    if (flags & FLAG_END_OF_FRAME) != 0 {
        return true;
    }
    matches!(
        opcode,
        OP_VK_QUEUE_SUBMIT2
            | OP_VK_QUEUE_BIND_SPARSE
            | OP_WSI_PRESENT
            | OP_WSI_SET_CURSOR
            | OP_WSI_DESTROY_SWAPCHAIN
            | OP_VK_SIGNAL_SEMAPHORE
            | OP_VK_SET_EVENT
            | OP_VK_RESET_EVENT
            | OP_VK_DESTROY_DEVICE
            | OP_VK_DESTROY_INSTANCE
            | OP_CTRL_DESTROY_CONTEXT
            | OP_CTRL_SHUTDOWN
            | OP_EVT_VRAM_PRESSURE_ACK
    )
}

pub(super) struct BufferedStream<S: Write> {
    io: S,
    rx_buf: Vec<u8>,
    rx_pos: usize,
    rx_len: usize,
    tx_buf: Vec<u8>,
    last_read_timeout: Option<Option<Duration>>,
}

impl<S: Write> BufferedStream<S> {
    pub(super) fn new(io: S) -> Self {
        Self {
            io,
            rx_buf: vec![0u8; STREAM_RX_BUF_CAP],
            rx_pos: 0,
            rx_len: 0,
            tx_buf: Vec::with_capacity(STREAM_TX_FLUSH_THRESHOLD),
            last_read_timeout: None,
        }
    }

    pub(super) fn flush_tx(&mut self) -> std::io::Result<()> {
        if !self.tx_buf.is_empty() {
            let res = self.io.write_all(&self.tx_buf);
            self.tx_buf.clear();
            res?;
        }
        Ok(())
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn tx_buffered_len(&self) -> usize {
        self.tx_buf.len()
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn inner_ref(&self) -> &S {
        &self.io
    }
}

impl BufferedStream<StreamIo> {
    /// Applies `SO_RCVTIMEO` only when `timeout` differs from the last value set on this socket.
    pub(super) fn set_read_timeout_cached(&mut self, timeout: Option<Duration>) {
        if self.last_read_timeout == Some(timeout) {
            return;
        }
        self.io.set_read_timeout(timeout);
        self.last_read_timeout = Some(timeout);
    }
}

impl<S: Read + Write> Read for BufferedStream<S> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.rx_pos < self.rx_len {
            let avail = self.rx_len - self.rx_pos;
            let n = avail.min(buf.len());
            buf[..n].copy_from_slice(&self.rx_buf[self.rx_pos..self.rx_pos + n]);
            self.rx_pos += n;
            return Ok(n);
        }
        // Large reads bypass `rx_buf` to avoid copying multi-MiB frames or shader blobs twice.
        if buf.len() >= self.rx_buf.len() {
            return self.io.read(buf);
        }
        let n = self.io.read(&mut self.rx_buf)?;
        if n == 0 {
            return Ok(0);
        }
        let take = n.min(buf.len());
        buf[..take].copy_from_slice(&self.rx_buf[..take]);
        self.rx_pos = take;
        self.rx_len = n;
        Ok(take)
    }
}

impl<S: Write> Write for BufferedStream<S> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if buf.len() >= STREAM_TX_FLUSH_THRESHOLD {
            self.flush_tx()?;
            return self.io.write(buf);
        }
        if self.tx_buf.len() + buf.len() > STREAM_TX_FLUSH_THRESHOLD {
            self.flush_tx()?;
        }
        self.tx_buf.extend_from_slice(buf);
        if self.tx_buf.len() >= STREAM_TX_FLUSH_THRESHOLD {
            self.flush_tx()?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.flush_tx()?;
        self.io.flush()
    }
}

impl<S: Write> Drop for BufferedStream<S> {
    fn drop(&mut self) {
        let _ = self.flush_tx();
    }
}
