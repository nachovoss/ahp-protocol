"""Shared enums and dataclasses for the AHP protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum


class ProtocolState(str, Enum):
    """States in the AHP protocol state machine."""

    IDLE_VOICE = "IDLE_VOICE"
    HANDSHAKE_WAIT = "HANDSHAKE_WAIT"
    KEY_EXCHANGE = "KEY_EXCHANGE"
    DATA_TRANSFER = "DATA_TRANSFER"
    RESUME_REQUEST = "RESUME_REQUEST"
    DISCONNECT_TO_VOICE = "DISCONNECT_TO_VOICE"


class FrameType(IntEnum):
    """Binary frame type identifiers on the AHP wire."""

    DATA = 0x01
    ACK = 0x02
    RESUME_REQUEST = 0x03
    KEY_EXCHANGE = 0x04
    EOF = 0x05
    EOF_ACK = 0x06


class ToneType(str, Enum):
    """In-band signaling tone categories."""

    NONE = "none"
    PROBE = "probe"
    ACK = "ack"


@dataclass
class DetectionResult:
    """Result returned by the Goertzel dual-tone handshake detector."""

    detected: bool
    tone_type: ToneType
    latency_ms: float
    sample_index: int
    confidence: float
    prominence_db: float
    energy_ratio: float


@dataclass
class AHPFrame:
    """Logical protocol frame exchanged over the acoustic PHY."""

    frame_type: FrameType
    seq_num: int
    total_seqs: int
    payload: bytes
    checksum: int = 0


@dataclass
class SessionMetrics:
    """Telemetry and outcome metrics for a simulated AHP session."""

    success: bool
    fallback_to_voice: bool
    codec_name: str
    phy_name: str
    cipher_name: str
    payload_raw_bytes: int
    payload_compressed_bytes: int
    payload_encrypted_bytes: int
    wire_bytes_sent: int
    detection_latency_ms: float
    context_switch_ms: float
    handshake_total_ms: float
    transfer_audio_ms: float
    disconnect_ms: float
    total_audio_ms: float
    frames_total: int
    frames_sent: int
    frames_retransmitted: int
    resume_requests: int
    crc_failures: int
    aead_verified: bool
    state_timeline: list[tuple[float, str]] = field(default_factory=list)

    delivered: bool = False
    confirmed: bool = False
    outcome: str = "incomplete"
    ack_frames: int = 0
    timeout_retries: int = 0
    data_start_ms: float | None = None
    control_failures: int = 0
    robust_retries: int = 0
    compressed: bool = False
