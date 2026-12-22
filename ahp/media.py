"""Streaming PCM interface. Both directions use wall-clock time in milliseconds."""

from __future__ import annotations

import numpy as np

from ahp.endpoint import Burst, Endpoint
from ahp.types import ToneType


def decode_mulaw(payload: bytes) -> np.ndarray:
    """G.711 mu-law bytes to normalized mono float32."""
    code = np.bitwise_not(np.frombuffer(payload, dtype=np.uint8)).astype(np.int32)
    mag = (((code & 15) * 8 + 132) << ((code >> 4) & 7)) - 132
    return np.where(code & 128, -mag, mag).astype(np.float32) / 32768


def encode_mulaw(pcm: np.ndarray) -> bytes:
    """Normalized mono audio to headerless G.711 mu-law."""
    linear = np.rint(np.clip(pcm, -1, 1) * 32768).astype(np.int32)
    biased = np.minimum(np.abs(linear), 32635) + 132
    exponent = np.floor(np.log2(biased)).astype(np.int32) - 7
    value = (exponent << 4) | ((biased >> (exponent + 3)) & 15)
    return (value ^ np.where(linear < 0, 127, 255)).astype(np.uint8).tobytes()


class AudioStream:
    """Incremental half-duplex receiver for mono PCM split at arbitrary sample boundaries.

    Supply a local monotonic timestamp at the end of each chunk. Queue any returned
    burst immediately and call poll() on empty media intervals. No remote metadata.
    """

    def __init__(self, endpoint: Endpoint):
        self.endpoint = endpoint
        self.sr = endpoint.cfg.sample_rate
        self._buf = np.empty(0, dtype=np.float32)
        self._last_scan = -float("inf")
        self._tone_end: int | None = None

    def _clear(self):
        self._buf = np.empty(0, dtype=np.float32)
        self._tone_end = None
        self._last_scan = -float("inf")

    def poll(self, now: float) -> Burst | None:
        out = self.endpoint.tick(now)
        if out is not None:
            self._clear()
        return out

    def feed(self, pcm: np.ndarray, now: float) -> Burst | None:
        ep = self.endpoint
        block = np.asarray(pcm, dtype=np.float32)
        if block.ndim != 1 or len(block) > self.sr:
            raise ValueError("Supply at most one second of mono PCM per call")
        if ep.phase in ("closed", "failed", "fallback"):
            return None
        if ep.deadline is not None and now >= ep.deadline:
            return self.poll(now)
        self._buf = np.concatenate((self._buf, block))
        if ep.phase in ("idle", "probe"):
            if self._tone_end is None:
                self._buf = self._buf[-(len(block) + self.sr // 5) :]
                tone = ToneType.ACK if ep.caller else ToneType.PROBE
                det = ep.detector.detect_stream(self._buf, expected=tone)
                if not det.detected:
                    return self.poll(now)
                # Allow the peer to finish the 80 ms tone and tail before replying.
                self._tone_end = det.sample_index + self.sr // 10
            if len(self._buf) < self._tone_end:
                return None
        else:
            self._buf = self._buf[-6 * self.sr :]
            if now - self._last_scan < 35:
                return self.poll(now)
        self._last_scan = now
        out = ep.receive(self._buf, now)
        if out is not None or ep.last_valid:
            self._clear()
            return out
        return self.poll(now)
