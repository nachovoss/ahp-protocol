"""Dual-tone acoustic handshake generation and low-latency Goertzel detection."""

from __future__ import annotations

import numpy as np

from ahp.config import (
    ACK_FREQS_HZ,
    GOERTZEL_HOP_SAMPLES,
    GOERTZEL_WINDOW_SAMPLES,
    PROBE_FREQS_HZ,
    SAMPLE_RATE,
    TONE_DURATION_MS,
    AHPConfig,
)
from ahp.types import DetectionResult, ToneType

# Guard frequencies placed at exact DFT bins (62.5 Hz spacing for N=256 @ 16 kHz)
# between and around the PROBE (1875, 2625 Hz) and ACK (2125, 2875 Hz) pairs.
GUARD_FREQS_HZ: tuple[float, ...] = (
    1625.0,
    2000.0,
    2250.0,
    2375.0,
    2500.0,
    2750.0,
    3000.0,
)

# Maximum allowed power imbalance between the two tones of a valid dual-tone pair.
MAX_TONE_BALANCE_DB: float = 8.0

# Minimum window RMS below which frames are treated as silence.
MIN_WINDOW_RMS: float = 1e-4

_EPS: float = 1e-12


def _tone_freqs(tone_type: ToneType) -> tuple[float, float]:
    """Return the nominal frequency pair for the requested handshake tone."""
    if tone_type == ToneType.PROBE:
        return PROBE_FREQS_HZ
    if tone_type == ToneType.ACK:
        return ACK_FREQS_HZ
    raise ValueError(f"Cannot generate or match tone type: {tone_type!r}")


def generate_tone(
    tone_type: ToneType,
    sample_rate: int = SAMPLE_RATE,
    duration_ms: float = TONE_DURATION_MS,
    amplitude: float = 0.7,
) -> np.ndarray:
    """Generate a dual-tone AHP handshake signal with cosine fade-in/fade-out.

    Args:
        tone_type: ``ToneType.PROBE`` or ``ToneType.ACK``.
        sample_rate: Audio sampling rate in Hz (default 16000).
        duration_ms: Tone duration in milliseconds (default 80.0).
        amplitude: Peak target amplitude in ``(0, 1]``.

    Returns:
        1D ``np.float32`` array normalized to ``[-1.0, 1.0]``.
    """
    f1, f2 = _tone_freqs(tone_type)
    num_samples = int(round(sample_rate * duration_ms / 1000.0))
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)

    amp = float(np.clip(amplitude, 0.0, 1.0))
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    signal = 0.5 * amp * (np.sin(2.0 * np.pi * f1 * t) + np.sin(2.0 * np.pi * f2 * t))

    # Apply a short raised-cosine fade-in/fade-out (5 ms) to suppress spectral clicks.
    fade_len = min(int(round(sample_rate * 0.005)), num_samples // 4)
    if fade_len > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len, dtype=np.float64) / fade_len))
        signal[:fade_len] *= ramp
        signal[-fade_len:] *= ramp[::-1]

    return np.clip(signal, -1.0, 1.0).astype(np.float32)


def _goertzel_power(windowed: np.ndarray, freq_hz: float, sample_rate: int) -> float:
    """Compute single-frequency DFT power ``|X(f)|^2`` via the Goertzel recurrence."""
    n = windowed.shape[0]
    omega = 2.0 * np.pi * freq_hz / float(sample_rate)
    coeff = 2.0 * np.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in windowed:
        s = float(x) + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
    return max(power, 0.0)


class GoertzelDetector:
    """Low-latency dual-tone detector using Hann-windowed Goertzel banks.

    Processes audio in 16 ms frames (256 samples at 16 kHz) with an 8 ms hop
    (128 samples), requiring ``detection_confirm_windows`` consecutive hits.
    """

    def __init__(self, config: AHPConfig | None = None) -> None:
        self.config = config if config is not None else AHPConfig()
        self.sample_rate = int(self.config.sample_rate)
        # Scale window/hop proportionally if a non-16 kHz sample rate is configured.
        if self.sample_rate == SAMPLE_RATE:
            self.window_size = GOERTZEL_WINDOW_SAMPLES
            self.hop_size = GOERTZEL_HOP_SAMPLES
        else:
            self.window_size = int(round(GOERTZEL_WINDOW_SAMPLES * self.sample_rate / SAMPLE_RATE))
            self.hop_size = int(round(GOERTZEL_HOP_SAMPLES * self.sample_rate / SAMPLE_RATE))

        # Periodic Hann window provides strong sidelobe suppression against DTMF/speech.
        self._window = np.hanning(self.window_size).astype(np.float64)
        self._confirm_windows = max(1, int(self.config.detection_confirm_windows))
        self._energy_ratio_thresh = float(self.config.detection_energy_ratio)
        self._prominence_db_thresh = float(self.config.detection_prominence_db)

        # Precompute exact complex DFT rows for fast vectorized Goertzel-equivalent power.
        # Mathematically identical to |X(f)|^2 from the Goertzel recurrence while avoiding
        # Python sample loops when scanning long streams.
        self._all_freqs: tuple[float, ...] = tuple(
            sorted(set(PROBE_FREQS_HZ) | set(ACK_FREQS_HZ) | set(GUARD_FREQS_HZ))
        )
        self._freq_idx = {f: i for i, f in enumerate(self._all_freqs)}
        n_idx = np.arange(self.window_size, dtype=np.float64)
        freqs_arr = np.asarray(self._all_freqs, dtype=np.float64)[:, None]
        basis = np.exp(-2j * np.pi * freqs_arr * n_idx[None, :] / float(self.sample_rate))
        self._weighted_basis = basis * self._window[None, :]

    def _frame_powers(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Return ``(powers_at_all_freqs, total_windowed_energy)`` for one frame."""
        # Remove DC bias inside the frame so low-frequency drift cannot inflate energy.
        frame_f64 = frame.astype(np.float64, copy=False)
        windowed = frame_f64 * self._window
        total_energy = float(np.dot(windowed, windowed))
        if total_energy <= _EPS:
            return np.zeros(len(self._all_freqs), dtype=np.float64), 0.0
        proj = self._weighted_basis @ frame_f64
        powers = proj.real * proj.real + proj.imag * proj.imag
        return powers, total_energy

    def _frame_powers_goertzel(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Reference scalar Goertzel evaluation (used for cross-verification)."""
        windowed = frame.astype(np.float64, copy=False) * self._window
        total_energy = float(np.dot(windowed, windowed))
        if total_energy <= _EPS:
            return np.zeros(len(self._all_freqs), dtype=np.float64), 0.0
        powers = np.array(
            [_goertzel_power(windowed, f, self.sample_rate) for f in self._all_freqs],
            dtype=np.float64,
        )
        return powers, total_energy

    def _evaluate_tone(
        self,
        powers: np.ndarray,
        total_energy: float,
        tone_type: ToneType,
    ) -> tuple[bool, float, float, float]:
        """Evaluate whether a frame matches ``tone_type``.

        Returns ``(is_hit, energy_ratio, prominence_db, confidence)``.
        """
        f1, f2 = _tone_freqs(tone_type)
        p1 = float(powers[self._freq_idx[f1]])
        p2 = float(powers[self._freq_idx[f2]])

        # Parseval scaling for real signals: positive-frequency bin contributes 2*|X[k]|^2 / N
        # to the windowed time-domain energy.
        tone_energy = 2.0 * (p1 + p2) / float(self.window_size)
        energy_ratio = tone_energy / (total_energy + _EPS)

        # Compare against both guard bins and the opposing handshake tone bins.
        other_freqs = ACK_FREQS_HZ if tone_type == ToneType.PROBE else PROBE_FREQS_HZ
        competitor_powers = [
            float(powers[self._freq_idx[f]]) for f in (*GUARD_FREQS_HZ, *other_freqs)
        ]
        max_guard = max(competitor_powers) if competitor_powers else 0.0
        min_tone = min(p1, p2)
        prominence_db = float(10.0 * np.log10((min_tone + _EPS) / (max_guard + _EPS)))

        balance_db = float(abs(10.0 * np.log10((p1 + _EPS) / (p2 + _EPS))))

        is_hit = (
            energy_ratio >= self._energy_ratio_thresh
            and prominence_db >= self._prominence_db_thresh
            and balance_db < MAX_TONE_BALANCE_DB
        )

        # Map energy ratio and prominence margin into a smooth [0, 1] confidence score.
        ratio_score = np.clip(energy_ratio / max(self._energy_ratio_thresh * 2.0, _EPS), 0.0, 1.0)
        prom_score = np.clip(prominence_db / max(self._prominence_db_thresh * 2.0, _EPS), 0.0, 1.0)
        bal_score = np.clip(1.0 - balance_db / (MAX_TONE_BALANCE_DB * 2.0), 0.0, 1.0)
        confidence = float(0.45 * ratio_score + 0.40 * prom_score + 0.15 * bal_score)
        return is_hit, float(energy_ratio), prominence_db, confidence

    def _scan(
        self,
        audio: np.ndarray,
        expected: ToneType | None,
        onset_sample: int | None,
    ) -> DetectionResult:
        """Scan an audio buffer frame-by-frame for a confirmed handshake tone."""
        buf = np.asarray(audio, dtype=np.float32).reshape(-1)
        if buf.shape[0] < self.window_size:
            return DetectionResult(
                detected=False,
                tone_type=ToneType.NONE,
                latency_ms=0.0,
                sample_index=-1,
                confidence=0.0,
                prominence_db=0.0,
                energy_ratio=0.0,
            )

        if expected is None or expected == ToneType.NONE:
            candidates = (ToneType.PROBE, ToneType.ACK)
        else:
            candidates = (expected,)

        consec = {ToneType.PROBE: 0, ToneType.ACK: 0}
        best_metrics = (0.0, -100.0, 0.0)  # (energy_ratio, prominence_db, confidence)

        # Track the best candidate observed during the scan for diagnostic reporting.
        max_start = buf.shape[0] - self.window_size
        for start in range(0, max_start + 1, self.hop_size):
            frame = buf[start : start + self.window_size]
            rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
            if rms < MIN_WINDOW_RMS:
                consec[ToneType.PROBE] = 0
                consec[ToneType.ACK] = 0
                continue

            powers, total_energy = self._frame_powers(frame)
            if total_energy <= _EPS:
                consec[ToneType.PROBE] = 0
                consec[ToneType.ACK] = 0
                continue

            # Evaluate candidate tones for this window.
            frame_winner: ToneType | None = None
            winner_metrics = (0.0, -100.0, 0.0)
            for cand in candidates:
                hit, er, prom, conf = self._evaluate_tone(powers, total_energy, cand)
                if er > best_metrics[0] and prom > best_metrics[1]:
                    best_metrics = (er, prom, conf)
                if hit and (frame_winner is None or er > winner_metrics[0]):
                    frame_winner = cand
                    winner_metrics = (er, prom, conf)

            if frame_winner is None:
                consec[ToneType.PROBE] = 0
                consec[ToneType.ACK] = 0
                continue

            for t in (ToneType.PROBE, ToneType.ACK):
                consec[t] = consec[t] + 1 if t == frame_winner else 0

            if consec[frame_winner] >= self._confirm_windows:
                end_sample = start + self.window_size
                if onset_sample is None:
                    latency_ms = float(end_sample * 1000.0 / self.sample_rate)
                else:
                    latency_ms = float((end_sample - onset_sample) * 1000.0 / self.sample_rate)
                return DetectionResult(
                    detected=True,
                    tone_type=frame_winner,
                    latency_ms=latency_ms,
                    sample_index=end_sample,
                    confidence=winner_metrics[2],
                    prominence_db=winner_metrics[1],
                    energy_ratio=winner_metrics[0],
                )

        return DetectionResult(
            detected=False,
            tone_type=ToneType.NONE,
            latency_ms=0.0,
            sample_index=-1,
            confidence=best_metrics[2],
            prominence_db=best_metrics[1] if best_metrics[1] > -99.0 else 0.0,
            energy_ratio=best_metrics[0],
        )

    def detect_stream(
        self,
        audio: np.ndarray,
        expected: ToneType | None = None,
    ) -> DetectionResult:
        """Scan ``audio`` from sample 0 and return the first confirmed tone detection."""
        return self._scan(audio, expected=expected, onset_sample=None)

    def detect_with_onset(
        self,
        audio: np.ndarray,
        onset_sample: int,
        expected: ToneType | None = None,
    ) -> DetectionResult:
        """Detect a handshake tone and report latency relative to ``onset_sample``."""
        return self._scan(audio, expected=expected, onset_sample=int(onset_sample))
