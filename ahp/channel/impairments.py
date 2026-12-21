"""Telephony channel impairment simulator (bandpass, codec, PLC, noise, delay)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from ahp.channel.base import BaseCodec
from ahp.config import PASSBAND_HIGH_HZ, PASSBAND_LOW_HZ, SAMPLE_RATE


def _generate_channel_noise(
    n_samples: int,
    noise_type: str,
    sample_rate: int,
    rng: np.random.Generator,
) -> np.ndarray:
    kind = noise_type.lower().strip()
    white = rng.standard_normal(n_samples)
    if kind in ("awgn", "white"):
        return white
    if kind in ("pink", "brown"):
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
        exponent = 0.5 if kind == "pink" else 1.0
        scale = np.zeros_like(freqs)
        nonzero = freqs > 0
        scale[nonzero] = 1.0 / np.power(freqs[nonzero], exponent)
        return np.fft.irfft(spectrum * scale, n=n_samples)
    raise ValueError(
        f"Unsupported noise_type {noise_type!r}; expected 'awgn', 'white', 'pink', or 'brown'."
    )


class TelephonyChannel:
    """Simulates a narrowband/VoIP telephony acoustic link."""

    def __init__(
        self,
        codec: BaseCodec | None = None,
        snr_db: float | None = None,
        noise_type: str = "awgn",
        bandpass: bool = True,
        packet_loss_rate: float = 0.0,
        burst_ms: float = 20.0,
        plc_mode: str = "zero",
        one_way_delay_ms: float = 0.0,
        jitter_ms: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if not (0.0 <= packet_loss_rate <= 1.0):
            raise ValueError("packet_loss_rate must be in [0.0, 1.0].")
        if burst_ms <= 0.0:
            raise ValueError("burst_ms must be positive.")
        if plc_mode not in ("zero", "plc"):
            raise ValueError(f"Unsupported plc_mode {plc_mode!r}; expected 'zero' or 'plc'.")
        if one_way_delay_ms < 0.0 or jitter_ms < 0.0:
            raise ValueError("one_way_delay_ms and jitter_ms must be non-negative.")

        self.codec = codec
        self.snr_db = snr_db
        self.noise_type = noise_type
        self.bandpass = bandpass
        self.packet_loss_rate = float(packet_loss_rate)
        self.burst_ms = float(burst_ms)
        self.plc_mode = plc_mode
        self.one_way_delay_ms = float(one_way_delay_ms)
        self.jitter_ms = float(jitter_ms)
        self._rng = np.random.default_rng(seed)

    def _apply_bandpass(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        nyq = 0.5 * sample_rate
        low = max(1.0, PASSBAND_LOW_HZ) / nyq
        high = min(PASSBAND_HIGH_HZ, nyq * 0.99) / nyq
        if low >= high:
            return signal
        sos = butter(4, [low, high], btype="bandpass", output="sos")
        # Zero-phase filtering avoids shifting test waveforms while strongly attenuating stopbands.
        if signal.size > 30:
            return sosfiltfilt(sos, signal)
        return sosfilt(sos, signal)

    def _apply_packet_loss(self, signal: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int, int]:
        frame_len = max(1, int(round(self.burst_ms * 1e-3 * sample_rate)))
        total_frames = int(np.ceil(signal.size / frame_len))
        if self.packet_loss_rate <= 0.0 or signal.size == 0:
            return signal, 0, total_frames

        out = signal.copy()
        dropped = 0
        last_good: np.ndarray | None = None
        consecutive_losses = 0
        fade_len = min(max(1, int(round(0.002 * sample_rate))), frame_len // 4)

        for idx in range(total_frames):
            start = idx * frame_len
            end = min(start + frame_len, signal.size)
            cur_len = end - start
            if self._rng.random() < self.packet_loss_rate:
                dropped += 1
                consecutive_losses += 1
                if self.plc_mode == "plc" and last_good is not None:
                    atten = 0.85 ** consecutive_losses
                    rep = last_good[:cur_len].copy() * atten
                    if fade_len > 0 and cur_len > 2 * fade_len:
                        rep[:fade_len] *= np.linspace(0.7, 1.0, fade_len)
                        rep[-fade_len:] *= np.linspace(1.0, 0.7, fade_len)
                    out[start:end] = rep
                else:
                    out[start:end] = 0.0
            else:
                consecutive_losses = 0
                last_good = out[start:end].copy()

        return out, dropped, total_frames

    def transmit(
        self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE
    ) -> tuple[np.ndarray, dict[str, float | int]]:
        """Pass ``audio`` through the configured channel impairments.

        Returns ``(rx_audio_float32, stats_dict)``.
        """
        sig = np.asarray(audio, dtype=np.float64)
        if sig.ndim != 1:
            raise ValueError(f"Expected 1D audio array, got shape {sig.shape}")
        if sig.size == 0:
            return np.zeros(0, dtype=np.float32), {
                "effective_delay_ms": 0.0,
                "dropped_frames": 0,
                "total_frames": 0,
            }

        if self.bandpass:
            sig = self._apply_bandpass(sig, sample_rate)

        sig = np.clip(sig, -1.0, 1.0)

        if self.codec is not None:
            sig = np.asarray(
                self.codec.process(sig.astype(np.float32), sample_rate=sample_rate),
                dtype=np.float64,
            )

        sig, dropped_frames, total_frames = self._apply_packet_loss(sig, sample_rate)

        if self.snr_db is not None:
            sig_rms = float(np.sqrt(np.mean(sig * sig)))
            if sig_rms > 1e-12:
                noise = _generate_channel_noise(sig.size, self.noise_type, sample_rate, self._rng)
                noise_rms = float(np.sqrt(np.mean(noise * noise)))
                if noise_rms > 1e-12:
                    target_noise_rms = sig_rms / (10.0 ** (self.snr_db / 20.0))
                    sig = sig + noise * (target_noise_rms / noise_rms)

        effective_delay_ms = 0.0
        if self.one_way_delay_ms > 0.0 or self.jitter_ms > 0.0:
            jitter = float(self._rng.uniform(-self.jitter_ms, self.jitter_ms)) if self.jitter_ms > 0.0 else 0.0
            effective_delay_ms = max(0.0, self.one_way_delay_ms + jitter)
            delay_samples = int(round(effective_delay_ms * 1e-3 * sample_rate))
            if delay_samples > 0:
                sig = np.concatenate([np.zeros(delay_samples, dtype=np.float64), sig])

        out = np.clip(sig, -1.0, 1.0).astype(np.float32)
        stats: dict[str, float | int] = {
            "effective_delay_ms": float(effective_delay_ms),
            "dropped_frames": int(dropped_frames),
            "total_frames": int(total_frames),
        }
        return out, stats
