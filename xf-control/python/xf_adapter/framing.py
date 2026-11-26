"""Binary length-delimited frame codec matching Rust `xf-protocol` byte-for-byte."""

from __future__ import annotations

import json
import socket
import struct
from dataclasses import dataclass
from typing import Any

MAGIC = b"XFRP"
PROTOCOL_VERSION = 1
INNER_HEADER_FMT = ">4sBBBxQ"
INNER_HEADER_BYTES = 16
HARD_MAX_FRAME_BYTES = 4 * 1024 * 1024
HARD_MAX_DATA_CHUNK_BYTES = 64 * 1024

FLAG_BINARY_PAYLOAD = 0x01

FRAME_HELLO = 1
FRAME_HELLO_ACK = 2
FRAME_INVOKE = 3
FRAME_CHUNK = 4
FRAME_END = 5
FRAME_ERROR = 6
FRAME_CANCEL = 7
FRAME_CANCEL_ACK = 8
FRAME_PING = 9
FRAME_PONG = 10
FRAME_LOAD_MODEL = 11
FRAME_UNLOAD_MODEL = 12
FRAME_SHUTDOWN = 13
FRAME_GENERATION_INVALIDATED = 14


class FramingError(Exception):
    pass


@dataclass
class Frame:
    frame_type: int
    flags: int
    request_seq: int
    payload: bytes

    def decode_json(self) -> Any:
        return json.loads(self.payload.decode("utf-8"))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed before frame completed")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket) -> Frame:
    length_raw = _recv_exact(sock, 4)
    (frame_len,) = struct.unpack(">I", length_raw)
    if frame_len < INNER_HEADER_BYTES:
        raise FramingError(f"frame too short: {frame_len}")
    if frame_len > HARD_MAX_FRAME_BYTES:
        raise FramingError(f"frame too large: {frame_len}")
    body = _recv_exact(sock, frame_len)
    magic, version, frame_type, flags, request_seq = struct.unpack_from(
        INNER_HEADER_FMT, body, 0
    )
    if magic != MAGIC:
        raise FramingError(f"invalid magic: {magic!r}")
    if version != PROTOCOL_VERSION:
        raise FramingError(f"unsupported version: {version}")
    return Frame(
        frame_type=frame_type,
        flags=flags,
        request_seq=request_seq,
        payload=body[INNER_HEADER_BYTES:],
    )


def encode_frame(
    frame_type: int, request_seq: int, payload: bytes, flags: int = 0
) -> bytes:
    inner_len = INNER_HEADER_BYTES + len(payload)
    if inner_len > HARD_MAX_FRAME_BYTES:
        raise FramingError(f"frame exceeds hard limit: {inner_len}")
    header = struct.pack(
        ">I4sBBBxQ",
        inner_len,
        MAGIC,
        PROTOCOL_VERSION,
        frame_type,
        flags,
        request_seq,
    )
    return header + payload


def send_json_frame(
    sock: socket.socket, frame_type: int, request_seq: int, obj: Any
) -> None:
    payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    sock.sendall(encode_frame(frame_type, request_seq, payload, flags=0))


def send_binary_chunk(
    sock: socket.socket, request_seq: int, chunk: bytes
) -> None:
    if len(chunk) > HARD_MAX_DATA_CHUNK_BYTES:
        raise FramingError(f"chunk exceeds 64 KiB hard limit: {len(chunk)}")
    sock.sendall(
        encode_frame(FRAME_CHUNK, request_seq, chunk, flags=FLAG_BINARY_PAYLOAD)
    )
