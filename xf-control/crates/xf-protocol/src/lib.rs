pub mod frame_codec;
pub mod messages;
pub mod seq_tracker;
pub mod wire_constants;

pub use frame_codec::{FrameEnvelope, FrameReader, FrameTransport, FrameWriter, ProtocolError};
pub use messages::{
    CancelAckPayload, CancelRequest, ChannelRole, EndPayload, ErrorPayload,
    GenerationInvalidatedPayload, HelloAckPayload, HelloPayload, InvokeRequest,
};
pub use seq_tracker::RequestSeqGenerator;
pub use wire_constants::{
    FrameType, FLAG_BINARY_PAYLOAD, HARD_MAX_DATA_CHUNK_BYTES, HARD_MAX_FRAME_BYTES,
    IPC_INNER_HEADER_BYTES, IPC_PROTOCOL_MAGIC, IPC_PROTOCOL_VERSION,
};

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use serde_json::json;

    #[test]
    fn frame_roundtrip_and_limits_enforced() {
        let req = InvokeRequest {
            method: "echo".into(),
            params: json!({"x": 42}),
        };
        let env = FrameEnvelope::json(FrameType::Invoke, 7, &req).unwrap();
        let raw = env.encode_inner().unwrap();
        let dec = FrameEnvelope::decode_inner(raw).unwrap();
        assert_eq!(dec.frame_type, FrameType::Invoke);
        assert_eq!(dec.request_seq, 7);
        assert!(!dec.is_binary());
        let decoded: InvokeRequest = dec.decode_json().unwrap();
        assert_eq!(decoded.method, "echo");
        assert_eq!(decoded.params["x"], 42);

        // Enforce 64 KiB chunk hard limit
        let too_big = Bytes::from(vec![0u8; HARD_MAX_DATA_CHUNK_BYTES + 1]);
        assert!(matches!(
            FrameEnvelope::binary_chunk(1, too_big),
            Err(ProtocolError::ChunkTooLarge(_))
        ));

        // Monotonic seq starts at 1
        let gen = RequestSeqGenerator::new();
        assert_eq!(gen.allocate(), 1);
        assert_eq!(gen.allocate(), 2);
        assert_eq!(gen.allocate(), 3);
    }
}
