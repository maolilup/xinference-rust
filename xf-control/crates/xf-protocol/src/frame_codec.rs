use bytes::{BufMut, Bytes, BytesMut};
use futures_util::{SinkExt, StreamExt};
use serde::{de::DeserializeOwned, Serialize};
use thiserror::Error;
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::TcpStream;
use tokio_util::codec::{Framed, FramedRead, FramedWrite, LengthDelimitedCodec};

use crate::wire_constants::{
    FrameType, FLAG_BINARY_PAYLOAD, HARD_MAX_DATA_CHUNK_BYTES, HARD_MAX_FRAME_BYTES,
    IPC_INNER_HEADER_BYTES, IPC_PROTOCOL_MAGIC, IPC_PROTOCOL_VERSION,
};

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON codec error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("frame too short ({0} bytes)")]
    FrameTooShort(usize),
    #[error("frame exceeds hard limit ({0} > {HARD_MAX_FRAME_BYTES})")]
    FrameTooLarge(usize),
    #[error("data chunk exceeds hard limit ({0} > {HARD_MAX_DATA_CHUNK_BYTES})")]
    ChunkTooLarge(usize),
    #[error("invalid protocol magic")]
    InvalidMagic,
    #[error("unsupported protocol version: {0}")]
    UnsupportedVersion(u8),
    #[error("unknown frame type: {0}")]
    UnknownFrameType(u8),
    #[error("unexpected EOF")]
    UnexpectedEof,
}

#[derive(Debug, Clone)]
pub struct FrameEnvelope {
    pub frame_type: FrameType,
    pub flags: u8,
    pub request_seq: u64,
    pub payload: Bytes,
}

impl FrameEnvelope {
    pub fn json<T: Serialize>(
        frame_type: FrameType,
        request_seq: u64,
        value: &T,
    ) -> Result<Self, ProtocolError> {
        let data = serde_json::to_vec(value)?;
        if data.len() + IPC_INNER_HEADER_BYTES > HARD_MAX_FRAME_BYTES {
            return Err(ProtocolError::FrameTooLarge(
                data.len() + IPC_INNER_HEADER_BYTES,
            ));
        }
        Ok(Self {
            frame_type,
            flags: 0,
            request_seq,
            payload: Bytes::from(data),
        })
    }

    pub fn binary_chunk(request_seq: u64, chunk: Bytes) -> Result<Self, ProtocolError> {
        if chunk.len() > HARD_MAX_DATA_CHUNK_BYTES {
            return Err(ProtocolError::ChunkTooLarge(chunk.len()));
        }
        Ok(Self {
            frame_type: FrameType::Chunk,
            flags: FLAG_BINARY_PAYLOAD,
            request_seq,
            payload: chunk,
        })
    }

    pub fn decode_json<T: DeserializeOwned>(&self) -> Result<T, ProtocolError> {
        Ok(serde_json::from_slice(&self.payload)?)
    }

    pub fn is_binary(&self) -> bool {
        (self.flags & FLAG_BINARY_PAYLOAD) != 0
    }

    pub fn encode_inner(&self) -> Result<Bytes, ProtocolError> {
        let total = IPC_INNER_HEADER_BYTES + self.payload.len();
        if total > HARD_MAX_FRAME_BYTES {
            return Err(ProtocolError::FrameTooLarge(total));
        }
        let mut buf = BytesMut::with_capacity(total);
        buf.put_slice(&IPC_PROTOCOL_MAGIC);
        buf.put_u8(IPC_PROTOCOL_VERSION);
        buf.put_u8(self.frame_type as u8);
        buf.put_u8(self.flags);
        buf.put_u8(0);
        buf.put_u64(self.request_seq);
        buf.put_slice(&self.payload);
        Ok(buf.freeze())
    }

    pub fn decode_inner(raw: Bytes) -> Result<Self, ProtocolError> {
        if raw.len() < IPC_INNER_HEADER_BYTES {
            return Err(ProtocolError::FrameTooShort(raw.len()));
        }
        if raw[0..4] != IPC_PROTOCOL_MAGIC {
            return Err(ProtocolError::InvalidMagic);
        }
        if raw[4] != IPC_PROTOCOL_VERSION {
            return Err(ProtocolError::UnsupportedVersion(raw[4]));
        }
        let frame_type =
            FrameType::from_u8(raw[5]).ok_or(ProtocolError::UnknownFrameType(raw[5]))?;
        let flags = raw[6];
        let mut seq_bytes = [0u8; 8];
        seq_bytes.copy_from_slice(&raw[8..16]);
        let request_seq = u64::from_be_bytes(seq_bytes);
        let payload = raw.slice(IPC_INNER_HEADER_BYTES..);
        Ok(Self {
            frame_type,
            flags,
            request_seq,
            payload,
        })
    }
}

fn build_codec() -> LengthDelimitedCodec {
    LengthDelimitedCodec::builder()
        .length_field_length(4)
        .big_endian()
        .max_frame_length(HARD_MAX_FRAME_BYTES)
        .new_codec()
}

/// Framed binary transport powered by `tokio_util::codec::LengthDelimitedCodec`.
pub struct FrameTransport {
    framed: Framed<TcpStream, LengthDelimitedCodec>,
}

impl FrameTransport {
    pub fn new(stream: TcpStream) -> Self {
        let _ = stream.set_nodelay(true);
        Self {
            framed: Framed::new(stream, build_codec()),
        }
    }

    pub async fn send(&mut self, frame: &FrameEnvelope) -> Result<(), ProtocolError> {
        let encoded = frame.encode_inner()?;
        self.framed.send(encoded).await?;
        Ok(())
    }

    pub async fn recv(&mut self) -> Result<FrameEnvelope, ProtocolError> {
        match self.framed.next().await {
            Some(Ok(bytes)) => FrameEnvelope::decode_inner(bytes.freeze()),
            Some(Err(e)) => Err(ProtocolError::Io(e)),
            None => Err(ProtocolError::UnexpectedEof),
        }
    }

    pub fn into_inner(self) -> TcpStream {
        self.framed.into_inner()
    }

    /// Split into independent full-duplex reader and writer halves for multiplexed IPC.
    /// Should be called at a clean frame boundary (immediately after `HELLO`/`HELLO_ACK`).
    pub fn into_split(self) -> (FrameReader, FrameWriter) {
        let parts = self.framed.into_parts();
        let (read_half, write_half) = parts.io.into_split();
        let mut reader = FramedRead::new(read_half, build_codec());
        if !parts.read_buf.is_empty() {
            reader.read_buffer_mut().extend_from_slice(&parts.read_buf);
        }
        let writer = FramedWrite::new(write_half, build_codec());
        (FrameReader { framed: reader }, FrameWriter { framed: writer })
    }
}

pub struct FrameReader {
    framed: FramedRead<OwnedReadHalf, LengthDelimitedCodec>,
}

impl FrameReader {
    pub async fn recv(&mut self) -> Result<FrameEnvelope, ProtocolError> {
        match self.framed.next().await {
            Some(Ok(bytes)) => FrameEnvelope::decode_inner(bytes.freeze()),
            Some(Err(e)) => Err(ProtocolError::Io(e)),
            None => Err(ProtocolError::UnexpectedEof),
        }
    }
}

pub struct FrameWriter {
    framed: FramedWrite<OwnedWriteHalf, LengthDelimitedCodec>,
}

impl FrameWriter {
    pub async fn send(&mut self, frame: &FrameEnvelope) -> Result<(), ProtocolError> {
        let encoded = frame.encode_inner()?;
        self.framed.send(encoded).await?;
        Ok(())
    }
}
