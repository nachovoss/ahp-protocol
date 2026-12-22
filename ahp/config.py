"""Protocol constants and configuration dataclass for AHP."""

from __future__ import annotations

from dataclasses import dataclass, field

SAMPLE_RATE: int = 16000
PASSBAND_LOW_HZ: float = 300.0
PASSBAND_HIGH_HZ: float = 3400.0

# Exact FFT bins (30, 42) and (34, 46) for N=256 at 16 kHz (62.5 Hz bin spacing).
# Chosen to be non-DTMF and non-harmonic within the telephony passband.
PROBE_FREQS_HZ: tuple[float, float] = (1875.0, 2625.0)
ACK_FREQS_HZ: tuple[float, float] = (2125.0, 2875.0)

TONE_DURATION_MS: float = 80.0
GOERTZEL_WINDOW_SAMPLES: int = 256
GOERTZEL_HOP_SAMPLES: int = 128

DEFAULT_ACK_TIMEOUT_MS: float = 500.0
DEFAULT_COOLDOWN_S: float = 10.0
DEFAULT_CHUNK_SIZE: int = 40


@dataclass
class AHPConfig:
    """Configuration options for an AHP session."""

    sample_rate: int = 16000
    ack_timeout_ms: float = 500.0
    cooldown_s: float = 10.0
    chunk_size: int = 40
    cipher: str = "chacha20"  # "chacha20" | "aesgcm"
    phy_mode: str = "mfsk"  # "mfsk" | "mfsk_fast" | "ofdm_dbpsk" | "ofdm_dqpsk"
    use_fec: bool = True
    fec_nsym: int = 6
    compress: bool = True
    detection_energy_ratio: float = 0.28
    detection_prominence_db: float = 8.5
    detection_confirm_windows: int = 2
    max_retries: int = 5

    # One request at a time. Values in milliseconds after local TX completion.
    reply_timeout_ms: float = 2400.0
    supported_phys: tuple[str, ...] = ("mfsk", "mfsk_fast", "ofdm_dbpsk", "ofdm_dqpsk")
    peer_secret: bytes | None = field(default=None, repr=False)
    adaptive_retry: bool = True
