"""Synthetic speech, DTMF, and noise generators for AHP testing and demos."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from ahp.config import SAMPLE_RATE

# Standard ITU-T DTMF keypad frequencies: digit -> (low_hz, high_hz)
_DTMF_FREQS: dict[str, tuple[float, float]] = {
    "1": (697.0, 1209.0),
    "2": (697.0, 1336.0),
    "3": (697.0, 1477.0),
    "A": (697.0, 1633.0),
    "4": (770.0, 1209.0),
    "5": (770.0, 1336.0),
    "6": (770.0, 1477.0),
    "B": (770.0, 1633.0),
    "7": (852.0, 1209.0),
    "8": (852.0, 1336.0),
    "9": (852.0, 1477.0),
    "C": (852.0, 1633.0),
    "*": (941.0, 1209.0),
    "0": (941.0, 1336.0),
    "#": (941.0, 1477.0),
    "D": (941.0, 1633.0),
}

# Approximate English vowel formant targets (F1, F2, F3) in Hz and bandwidths (B1, B2, B3)
_VOWEL_FORMANTS: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
    ((730.0, 1090.0, 2440.0), (60.0, 90.0, 130.0)),  # /a/
    ((570.0, 840.0, 2410.0), (55.0, 85.0, 130.0)),   # /o/
    ((300.0, 870.0, 2240.0), (50.0, 80.0, 120.0)),   # /u/
    ((270.0, 2290.0, 3010.0), (50.0, 100.0, 150.0)), # /i/
    ((530.0, 1840.0, 2480.0), (60.0, 95.0, 140.0)),  # /e/
    ((490.0, 1350.0, 2690.0), (60.0, 90.0, 130.0)),  # schwa
]


def _resonator_coeffs(freq_hz: float, bw_hz: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute a second-order all-pole formant resonator (Klatt-style)."""
    r = float(np.exp(-np.pi * bw_hz / sample_rate))
    theta = 2.0 * np.pi * freq_hz / sample_rate
    b = np.array([1.0 - r], dtype=np.float64)
    a = np.array([1.0, -2.0 * r * np.cos(theta), r * r], dtype=np.float64)
    return b, a


def _normalize_rms_and_peak(signal: np.ndarray, target_peak: float = 0.85) -> np.ndarray:
    """Normalize a 1D signal to float32 in [-1.0, 1.0] safely."""
    arr = np.asarray(signal, dtype=np.float64)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1e-12:
        arr = arr * (target_peak / peak)
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def generate_noise(
    duration_s: float,
    noise_type: str = "pink",
    sample_rate: int = SAMPLE_RATE,
    seed: int = 0,
) -> np.ndarray:
    """Generate normalized 1D float32 noise ('white'/'awgn', 'pink', or 'brown')."""
    if duration_s < 0:
        raise ValueError("duration_s must be non-negative")
    n_samples = int(round(duration_s * sample_rate))
    if n_samples == 0:
        return np.zeros(0, dtype=np.float32)

    rng = np.random.default_rng(seed)
    kind = noise_type.lower()
    if kind in ("white", "awgn"):
        raw = rng.standard_normal(n_samples)
        return _normalize_rms_and_peak(raw, target_peak=0.7)

    if kind in ("pink", "brown"):
        white = rng.standard_normal(n_samples)
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
        exponent = 0.5 if kind == "pink" else 1.0
        scale = np.ones_like(freqs)
        nonzero = freqs > 0
        scale[nonzero] = 1.0 / np.power(freqs[nonzero], exponent)
        scale[0] = 0.0
        shaped = np.fft.irfft(spectrum * scale, n=n_samples)
        return _normalize_rms_and_peak(shaped, target_peak=0.7)

    raise ValueError(f"Unsupported noise_type: {noise_type!r}. Expected 'white', 'awgn', 'pink', or 'brown'.")


def generate_dtmf_sequence(
    digits: str = "0123456789*#",
    tone_ms: float = 80.0,
    gap_ms: float = 40.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate a sequence of ITU-T DTMF dual-tone digits with gaps."""
    tone_samples = int(round(tone_ms * 1e-3 * sample_rate))
    gap_samples = int(round(gap_ms * 1e-3 * sample_rate))
    if tone_samples <= 0:
        raise ValueError("tone_ms must produce at least 1 sample")
    if gap_samples < 0:
        raise ValueError("gap_ms must be non-negative")

    t = np.arange(tone_samples, dtype=np.float64) / sample_rate
    fade_len = min(int(round(0.005 * sample_rate)), tone_samples // 4)
    env = np.ones(tone_samples, dtype=np.float64)
    if fade_len > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len)))
        env[:fade_len] = ramp
        env[-fade_len:] = ramp[::-1]

    segments: list[np.ndarray] = []
    gap = np.zeros(gap_samples, dtype=np.float64)
    for ch in digits.upper():
        if ch not in _DTMF_FREQS:
            raise ValueError(f"Unsupported DTMF digit: {ch!r}")
        f_low, f_high = _DTMF_FREQS[ch]
        tone = 0.45 * (np.sin(2.0 * np.pi * f_low * t) + np.sin(2.0 * np.pi * f_high * t)) * env
        segments.append(tone)
        if gap_samples > 0:
            segments.append(gap)

    if not segments:
        return np.zeros(0, dtype=np.float32)
    return np.clip(np.concatenate(segments), -1.0, 1.0).astype(np.float32)


def generate_synthetic_speech(
    duration_s: float,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 0,
) -> np.ndarray:
    """Generate a realistic formant-synthesized speech proxy.

    Combines a pitch-modulated glottal pulse train (F0 in 100-240 Hz),
    time-varying vowel formants (F1/F2/F3), unvoiced fricative bursts,
    syllable-rate amplitude modulation, and brief natural pauses.
    """
    if duration_s < 0:
        raise ValueError("duration_s must be non-negative")
    n_samples = int(round(duration_s * sample_rate))
    if n_samples == 0:
        return np.zeros(0, dtype=np.float32)

    rng = np.random.default_rng(seed)
    out = np.zeros(n_samples, dtype=np.float64)

    # Choose a speaker base F0 between 100 and 240 Hz
    base_f0 = float(rng.uniform(105.0, 225.0))
    phase = 0.0
    cursor = 0
    # Slight soft-clipping / pre-emphasis gives realistic harmonic rolloff
    while cursor < n_samples:
        segment_kind = rng.choice(["vowel", "vowel", "vowel", "fricative", "silence"], p=[0.42, 0.2, 0.13, 0.12, 0.13])
        if segment_kind == "silence":
            seg_ms = float(rng.uniform(40.0, 220.0))
            seg_len = min(int(round(seg_ms * 1e-3 * sample_rate)), n_samples - cursor)
            # Low room tone floor during pauses
            out[cursor : cursor + seg_len] = rng.standard_normal(seg_len) * 0.002
            cursor += seg_len
            continue

        if segment_kind == "fricative":
            seg_ms = float(rng.uniform(45.0, 110.0))
            seg_len = min(int(round(seg_ms * 1e-3 * sample_rate)), n_samples - cursor)
            noise = rng.standard_normal(seg_len)
            # Shape unvoiced fricative energy around 1800-3600 Hz
            center = float(rng.uniform(1800.0, min(3600.0, 0.45 * sample_rate)))
            bw = float(rng.uniform(600.0, 1200.0))
            b, a = _resonator_coeffs(center, bw, sample_rate)
            shaped = lfilter(b, a, noise)
            # Apply smooth syllable envelope
            win = np.hanning(max(seg_len, 3))[:seg_len]
            out[cursor : cursor + seg_len] = shaped * win * float(rng.uniform(0.15, 0.35))
            cursor += seg_len
            continue

        # Voiced syllable with time-varying pitch contour and vowel formants
        seg_ms = float(rng.uniform(110.0, 280.0))
        seg_len = min(int(round(seg_ms * 1e-3 * sample_rate)), n_samples - cursor)
        if seg_len < 4:
            break

        # Pitch glides gently within 100-240 Hz
        f0_start = float(np.clip(base_f0 * rng.uniform(0.85, 1.18), 100.0, 240.0))
        f0_end = float(np.clip(base_f0 * rng.uniform(0.82, 1.16), 100.0, 240.0))
        t_norm = np.linspace(0.0, 1.0, seg_len, endpoint=False)
        vibrato = 2.5 * np.sin(2.0 * np.pi * 5.2 * (np.arange(seg_len) / sample_rate))
        f0_curve = np.clip(f0_start + (f0_end - f0_start) * t_norm + vibrato, 100.0, 240.0)

        # Build glottal pulse excitation using phase accumulation
        phase_inc = 2.0 * np.pi * f0_curve / sample_rate
        phases = phase + np.cumsum(phase_inc)
        phase = float(phases[-1] % (2.0 * np.pi))
        wrapped = np.mod(phases, 2.0 * np.pi) / (2.0 * np.pi)
        # Rosenberg-like asymmetric glottal pulse approximation
        open_q = 0.6
        glottal = np.where(
            wrapped < open_q,
            0.5 * (1.0 - np.cos(np.pi * wrapped / open_q)),
            np.cos(0.5 * np.pi * (wrapped - open_q) / (1.0 - open_q)),
        )
        # Differentiate for lip radiation (+6 dB/oct) and add subtle breathiness
        excitation = np.diff(glottal, prepend=glottal[0]) + 0.04 * rng.standard_normal(seg_len)

        formants, bws = _VOWEL_FORMANTS[int(rng.integers(0, len(_VOWEL_FORMANTS)))]
        # Add small speaker-dependent formant jitter
        f_jitter = float(rng.uniform(0.92, 1.08))
        sig = excitation
        # Cascade formants (natural spectral tilt)
        for freq, bw in zip(formants, bws):
            f_adj = min(freq * f_jitter, 0.44 * sample_rate)
            b, a = _resonator_coeffs(f_adj, bw, sample_rate)
            sig = lfilter(b, a, sig)

        # Syllable attack/release envelope
        attack = max(1, int(0.15 * seg_len))
        release = max(1, int(0.25 * seg_len))
        env = np.ones(seg_len, dtype=np.float64)
        env[:attack] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, attack)))
        env[-release:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, release)))
        gain = float(rng.uniform(0.55, 1.0))

        # Normalize individual syllable gently before applying gain
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-12:
            sig = sig / peak
        out[cursor : cursor + seg_len] = sig * env * gain
        cursor += seg_len

    # Add gentle room tone so speech never contains exact digital zeros only
    out += rng.standard_normal(n_samples) * 0.001
    return _normalize_rms_and_peak(out, target_peak=0.85)
