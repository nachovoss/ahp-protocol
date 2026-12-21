"""Binary framing and fragmentation for the AHP transport layer.

Header layout (12 bytes total, big-endian), matching Section 5 of the AHP
technical specification with a 1-byte magic marker and 1-byte frame type:

    MAGIC (0xA4, 1B) | FRAME_TYPE (uint8, 1B) | SEQ_NUM (uint16, 2B) |
    TOTAL_SEQS (uint16, 2B) | PAYLOAD_LEN (uint16, 2B) |
    CHECKSUM (CRC-32 uint32, 4B) | PAYLOAD (N B)

The CRC-32 checksum protects both the 8-byte header prefix and the payload.
"""

from __future__ import annotations

import struct
import zlib

from ahp.types import AHPFrame, FrameType

MAGIC: int = 0xA4
_HEADER_PREFIX_FMT = ">BBHHH"
_HEADER_FMT = ">BBHHHI"
HEADER_PREFIX_SIZE: int = struct.calcsize(_HEADER_PREFIX_FMT)  # 8 bytes
HEADER_SIZE: int = struct.calcsize(_HEADER_FMT)  # 12 bytes
MAX_UINT16: int = 0xFFFF


class FrameError(ValueError):
    """Raised when a raw AHP frame fails structural or CRC-32 validation."""


def _compute_crc32(header_prefix: bytes, payload: bytes) -> int:
    return zlib.crc32(header_prefix + payload) & 0xFFFFFFFF


def encode_frame(frame: AHPFrame) -> bytes:
    """Serialize an :class:`AHPFrame` into wire bytes with CRC-32 integrity."""
    if not (0 <= frame.seq_num <= MAX_UINT16):
        raise FrameError(f"seq_num out of uint16 range: {frame.seq_num}")
    if not (0 <= frame.total_seqs <= MAX_UINT16):
        raise FrameError(f"total_seqs out of uint16 range: {frame.total_seqs}")
    payload_len = len(frame.payload)
    if payload_len > MAX_UINT16:
        raise FrameError(f"payload length exceeds uint16 max: {payload_len}")

    header_prefix = struct.pack(
        _HEADER_PREFIX_FMT,
        MAGIC,
        int(frame.frame_type),
        frame.seq_num,
        frame.total_seqs,
        payload_len,
    )
    crc = _compute_crc32(header_prefix, frame.payload)
    return header_prefix + struct.pack(">I", crc) + frame.payload


def decode_frame(raw: bytes) -> AHPFrame:
    """Parse and validate a raw AHP frame, raising :class:`FrameError` on error."""
    if len(raw) < HEADER_SIZE:
        raise FrameError(
            f"Frame too short: expected at least {HEADER_SIZE} bytes, got {len(raw)}."
        )

    magic, ftype_val, seq_num, total_seqs, payload_len, checksum = struct.unpack(
        _HEADER_FMT, raw[:HEADER_SIZE]
    )
    if magic != MAGIC:
        raise FrameError(f"Invalid frame magic: expected 0x{MAGIC:02X}, got 0x{magic:02X}.")

    expected_total_len = HEADER_SIZE + payload_len
    if len(raw) != expected_total_len:
        raise FrameError(
            f"Frame length mismatch: header declares {payload_len} payload bytes "
            f"({expected_total_len} total), got {len(raw)} bytes."
        )

    try:
        frame_type = FrameType(ftype_val)
    except ValueError as exc:
        raise FrameError(f"Unknown frame type: 0x{ftype_val:02X}.") from exc

    payload = raw[HEADER_SIZE:]
    expected_crc = _compute_crc32(raw[:HEADER_PREFIX_SIZE], payload)
    if checksum != expected_crc:
        raise FrameError(
            f"CRC-32 mismatch: expected 0x{expected_crc:08X}, got 0x{checksum:08X}."
        )

    return AHPFrame(
        frame_type=frame_type,
        seq_num=seq_num,
        total_seqs=total_seqs,
        payload=payload,
        checksum=checksum,
    )


def fragment_payload(data: bytes, chunk_size: int = 40) -> list[AHPFrame]:
    """Split an encrypted payload into sequential ``DATA`` frames.

    Always produces at least one frame (empty payload yields a single
    ``seq_num=0, total_seqs=1`` frame).
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    if not data:
        header_prefix = struct.pack(
            _HEADER_PREFIX_FMT, MAGIC, int(FrameType.DATA), 0, 1, 0
        )
        return [
            AHPFrame(
                frame_type=FrameType.DATA,
                seq_num=0,
                total_seqs=1,
                payload=b"",
                checksum=_compute_crc32(header_prefix, b""),
            )
        ]

    chunks = [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)]
    total = len(chunks)
    if total > MAX_UINT16:
        raise FrameError(f"Payload requires {total} fragments, exceeding uint16 max.")

    frames: list[AHPFrame] = []
    for seq_num, chunk in enumerate(chunks):
        header_prefix = struct.pack(
            _HEADER_PREFIX_FMT, MAGIC, int(FrameType.DATA), seq_num, total, len(chunk)
        )
        frames.append(
            AHPFrame(
                frame_type=FrameType.DATA,
                seq_num=seq_num,
                total_seqs=total,
                payload=chunk,
                checksum=_compute_crc32(header_prefix, chunk),
            )
        )
    return frames
