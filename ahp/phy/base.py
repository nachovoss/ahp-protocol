"""Abstract base modem interface and shared chirp sync / framing utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
import struct

import numpy as np
from scipy.signal import correlate
from scipy.signal.windows import tukey

from ahp.config import SAMPLE_RATE
from ahp.phy.fec import ReedSolomonCodec

# Shared synchronization preamble parameters across all AHP modems.
CHIRP_F_START_HZ: float = 500.0
CHIRP_F_END_HZ: float = 2800.0
CHIRP_DURATION_MS: float = 40.0
POST_CHIRP_GUARD_MS: float = 8.0
LEAD_PAD_MS: float = 4.0
TAIL_PAD_MS: float = 16.0
CHIRP_AMPLITUDE: float = 0.75
SYNC_CORR_THRESHOLD: float = 0.28

_EPS: float = 1e-12


def build_chirp_preamble(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Generate the shared Hann/Tukey-tapered linear FM chirp preamble."""
    n = int(round(sample_rate * CHIRP_DURATION_MS / 1000.0))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    duration_s = float(n) / float(sample_rate)
    k = (CHIRP_F_END_HZ - CHIRP_F_START_HZ) / duration_s
    phase = 2.0 * np.pi * (CHIRP_F_START_HZ * t + 0.5 * k * t * t)
    chirp = np.sin(phase) * tukey(n, alpha=0.15)
    return (CHIRP_AMPLITUDE * chirp).astype(np.float32)


def find_chirp_sync(
    audio: np.ndarray,
    chirp: np.ndarray,
    threshold: float = SYNC_CORR_THRESHOLD,
) -> tuple[bool, int, float, float]:
    """Locate ``chirp`` inside ``audio`` using normalized FFT cross-correlation.

    Returns:
        ``(sync_found, sync_offset, peak_corr, snr_est_db)``.
        ``sync_offset`` is the sample index where ``chirp`` begins in ``audio``.
    """
    rx = np.asarray(audio, dtype=np.float64).reshape(-1)
    ref = np.asarray(chirp, dtype=np.float64).reshape(-1)
    n_ref = ref.shape[0]
    if rx.shape[0] < n_ref:
        return False, -1, 0.0, -20.0

    ref_energy = float(np.dot(ref, ref))
    if ref_energy <= _EPS:
        return False, -1, 0.0, -20.0

    corr = correlate(rx, ref, mode="valid", method="fft")
    # O(N) sliding window energy via cumulative sum.
    cs = np.empty(rx.shape[0] + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(rx * rx, out=cs[1:])
    win_energy = cs[n_ref:] - cs[:-n_ref]

    denom = np.sqrt(np.maximum(win_energy * ref_energy, _EPS))
    norm_corr = corr / denom
    # Suppress false peaks on near-silence windows.
    min_energy = 1e-6 * float(n_ref)
    norm_corr = np.where(win_energy >= min_energy, norm_corr, 0.0)

    best_idx = int(np.argmax(norm_corr))
    best_val = float(norm_corr[best_idx])
    if best_val < threshold:
        return False, -1, best_val, -20.0

    # Orthogonal-projection SNR estimate over the chirp segment.
    seg = rx[best_idx : best_idx + n_ref]
    alpha = float(np.dot(seg, ref) / ref_energy)
    sig_component = alpha * ref
    noise_component = seg - sig_component
    sig_pow = float(np.dot(sig_component, sig_component)) / float(n_ref)
    noise_pow = float(np.dot(noise_component, noise_component)) / float(n_ref)
    snr_db = float(np.clip(10.0 * np.log10((sig_pow + _EPS) / (noise_pow + _EPS)), -20.0, 60.0))

    return True, best_idx, best_val, snr_db


def bytes_to_bits(data: bytes) -> np.ndarray:
    """Unpack bytes into an MSB-first 1D ``uint8`` array of ``0``/``1`` bits."""
    if not data:
        return np.zeros(0, dtype=np.uint8)
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(arr, bitorder="big")


def bits_to_bytes(bits: np.ndarray, num_bytes: int) -> bytes:
    """Pack an MSB-first 1D array of ``0``/``1`` bits into exactly ``num_bytes`` bytes."""
    needed = num_bytes * 8
    if bits.shape[0] < needed:
        raise ValueError(f"Not enough bits: have {bits.shape[0]}, need {needed}")
    packed = np.packbits(bits[:needed].astype(np.uint8, copy=False), bitorder="big")
    return packed.tobytes()


class PacketFramer:
    """Frames payloads with a 2-byte big-endian length header and optional RS FEC.

    When ``use_fec`` is enabled, the 2-byte length header is protected with its
    own RS parity (``min(fec_nsym, 4)`` bytes) so a corrupted byte inside the
    length field cannot break framing of the rest of the burst.
    """

    def __init__(self, use_fec: bool = True, fec_nsym: int = 6) -> None:
        self.use_fec = bool(use_fec) and fec_nsym > 0
        self.fec_nsym = int(fec_nsym) if self.use_fec else 0
        hdr_nsym = min(self.fec_nsym, 4) if self.use_fec else 0
        self.hdr_fec = ReedSolomonCodec(nsym=hdr_nsym)
        self.body_fec = ReedSolomonCodec(nsym=self.fec_nsym)
        self.hdr_wire_bytes = self.hdr_fec.encoded_length(2)

    def encode(self, payload: bytes) -> bytes:
        if len(payload) > 0xFFFF:
            raise ValueError(f"Payload too large for 2-byte length header: {len(payload)}")
        raw_hdr = struct.pack(">H", len(payload))
        wire_hdr = self.hdr_fec.encode(raw_hdr)
        wire_body = self.body_fec.encode(payload)
        return wire_hdr + wire_body

    def encoded_length(self, payload_len: int) -> int:
        return self.hdr_wire_bytes + self.body_fec.encoded_length(payload_len)

    def decode_header(self, wire_hdr: bytes) -> tuple[int, int, int]:
        """Decode the fixed-size header.

        Returns:
            ``(payload_len, body_wire_len, hdr_corrected)``.
        """
        raw_hdr, hdr_corr = self.hdr_fec.decode(wire_hdr)
        (payload_len,) = struct.unpack(">H", raw_hdr)
        body_wire_len = self.body_fec.encoded_length(payload_len)
        return payload_len, body_wire_len, hdr_corr

    def decode_body(self, wire_body: bytes) -> tuple[bytes, int]:
        """Decode the body bytes returning ``(payload_bytes, body_corrected)``."""
        return self.body_fec.decode(wire_body)


class BaseModem(ABC):
    """Abstract base class for AHP physical-layer audio modems."""

    name: str
    sample_rate: int

    def __init__(
        self,
        name: str,
        sample_rate: int = SAMPLE_RATE,
        use_fec: bool = True,
        fec_nsym: int = 6,
    ) -> None:
        self.name = name
        self.sample_rate = int(sample_rate)
        self.use_fec = bool(use_fec)
        self.fec_nsym = int(fec_nsym)
        self.framer = PacketFramer(use_fec=use_fec, fec_nsym=fec_nsym)
        self.chirp = build_chirp_preamble(self.sample_rate)
        self.lead_pad_samples = int(round(self.sample_rate * LEAD_PAD_MS / 1000.0))
        self.guard_samples = int(round(self.sample_rate * POST_CHIRP_GUARD_MS / 1000.0))
        self.tail_pad_samples = int(round(self.sample_rate * TAIL_PAD_MS / 1000.0))

    @property
    @abstractmethod
    def raw_bitrate_bps(self) -> float:
        """Gross physical-layer symbol bitrate in bits per second."""

    @abstractmethod
    def modulate(self, data: bytes) -> np.ndarray:
        """Modulate ``data`` bytes into a 1D ``np.float32`` waveform in ``[-1, 1]``."""

    @abstractmethod
    def demodulate(self, audio: np.ndarray) -> tuple[bytes, dict]:
        """Demodulate ``audio`` and return ``(payload_bytes, info_dict)``.

        ``info_dict`` always contains keys:
        - ``sync_found`` (bool)
        - ``sync_offset`` (int)
        - ``snr_est_db`` (float)
        - ``fec_corrected`` (int)
        - ``fec_failed`` (bool)
        """

    @abstractmethod
    def estimate_duration_ms(self, num_bytes: int) -> float:
        """Estimate total modulated burst duration in ms for ``num_bytes`` payload."""

    def _wrap_burst(self, payload_wave: np.ndarray) -> np.ndarray:
        """Wrap modulated payload symbols with pad, chirp preamble, guard, and tail."""
        lead = np.zeros(self.lead_pad_samples, dtype=np.float32)
        guard = np.zeros(self.guard_samples, dtype=np.float32)
        tail = np.zeros(self.tail_pad_samples, dtype=np.float32)
        burst = np.concatenate([lead, self.chirp, guard, payload_wave.astype(np.float32), tail])
        return np.clip(burst, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _empty_info(
        sync_found: bool = False,
        sync_offset: int = -1,
        snr_est_db: float = -20.0,
        fec_corrected: int = 0,
        fec_failed: bool = False,
    ) -> dict:
        return {
            "sync_found": bool(sync_found),
            "sync_offset": int(sync_offset),
            "snr_est_db": float(snr_est_db),
            "fec_corrected": int(fec_corrected),
            "fec_failed": bool(fec_failed),
        }
