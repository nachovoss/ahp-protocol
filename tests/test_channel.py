"""Tests for AHP telephony codecs, speech simulation, and channel impairments."""

from __future__ import annotations

import numpy as np
import pytest

from ahp.channel import AMRWBCodec, G711Codec, OpusCodec, PCMCodec, TelephonyChannel, create_codec
from ahp.config import ACK_FREQS_HZ, PROBE_FREQS_HZ, SAMPLE_RATE
from ahp.speech_sim import generate_dtmf_sequence, generate_noise, generate_synthetic_speech


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def _tone(freq_hz: float, duration_s: float = 0.25, amp: float = 0.4, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(round(duration_s * sample_rate)), dtype=np.float64) / sample_rate
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _dual_tone(
    f1: float, f2: float, duration_s: float = 0.2, amp: float = 0.35, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    t = np.arange(int(round(duration_s * sample_rate)), dtype=np.float64) / sample_rate
    return (amp * (np.sin(2.0 * np.pi * f1 * t) + np.sin(2.0 * np.pi * f2 * t))).astype(np.float32)


def _max_normalized_xcorr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.astype(np.float64)
    b0 = b.astype(np.float64)
    corr = np.correlate(a0, b0, mode="full")
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float(np.max(np.abs(corr)) / denom) if denom > 1e-12 else 0.0


@pytest.mark.parametrize(
    "codec_spec",
    ["pcm", "g711_ulaw", "g711_alaw", "opus_16k", "opus_24k", "opus_32k"],
)
def test_codec_roundtrip_preserves_length_dtype_and_tones(codec_spec: str) -> None:
    codec = create_codec(codec_spec)
    sig = _dual_tone(*PROBE_FREQS_HZ, duration_s=0.25)
    out = codec.process(sig, sample_rate=SAMPLE_RATE)

    assert out.dtype == np.float32
    assert out.ndim == 1
    assert out.shape == sig.shape
    assert float(np.max(np.abs(out))) <= 1.0
    assert _max_normalized_xcorr(sig, out) > 0.85

    ack_sig = _dual_tone(*ACK_FREQS_HZ, duration_s=0.25)
    ack_out = codec.process(ack_sig, sample_rate=SAMPLE_RATE)
    assert _max_normalized_xcorr(ack_sig, ack_out) > 0.85


def test_create_codec_types_and_errors() -> None:
    assert isinstance(create_codec("pcm"), PCMCodec)
    assert isinstance(create_codec("g711_ulaw"), G711Codec)
    assert isinstance(create_codec("g711_alaw"), G711Codec)
    assert isinstance(create_codec("opus_12k"), OpusCodec)
    assert isinstance(create_codec("opus_48k"), OpusCodec)
    amrwb_default = create_codec("amrwb")
    assert isinstance(amrwb_default, AMRWBCodec)
    assert amrwb_default.name == "amrwb_12.65k"
    assert amrwb_default.bitrate_kbps == 12.65
    with pytest.raises(ValueError):
        AMRWBCodec(bitrate_kbps=11.11)
    with pytest.raises(ValueError):
        create_codec("unknown_codec")


@pytest.mark.parametrize(
    "codec_spec",
    ["amrwb_12.65k", "amrwb_15.85k", "amrwb_23.85k"],
)
def test_amrwb_codec_roundtrip(codec_spec: str) -> None:
    codec = create_codec(codec_spec)
    assert isinstance(codec, AMRWBCodec)
    assert codec.name == codec_spec

    sig = _dual_tone(*PROBE_FREQS_HZ, duration_s=0.25)
    out = codec.process(sig, sample_rate=SAMPLE_RATE)

    assert out.dtype == np.float32
    assert out.ndim == 1
    assert out.shape == sig.shape
    assert float(np.max(np.abs(out))) <= 1.0
    assert _max_normalized_xcorr(sig, out) > 0.70

    ack_sig = _dual_tone(*ACK_FREQS_HZ, duration_s=0.25)
    ack_out = codec.process(ack_sig, sample_rate=SAMPLE_RATE)
    assert _max_normalized_xcorr(ack_sig, ack_out) > 0.70


def test_bandpass_attenuates_out_of_band_frequencies() -> None:
    channel = TelephonyChannel(codec=None, snr_db=None, bandpass=True, packet_loss_rate=0.0)
    low_in = _tone(100.0, duration_s=0.3, amp=0.5)
    mid_in = _tone(1000.0, duration_s=0.3, amp=0.5)
    high_in = _tone(5000.0, duration_s=0.3, amp=0.5)

    low_out, _ = channel.transmit(low_in)
    mid_out, _ = channel.transmit(mid_in)
    high_out, _ = channel.transmit(high_in)

    # Ignore edge transients
    sl = slice(400, -400)
    low_db = 20.0 * np.log10(_rms(low_out[sl]) / _rms(low_in[sl]))
    mid_db = 20.0 * np.log10(_rms(mid_out[sl]) / _rms(mid_in[sl]))
    high_db = 20.0 * np.log10(_rms(high_out[sl]) / _rms(high_in[sl]))

    assert abs(mid_db) < 1.0
    assert low_db < -25.0
    assert high_db < -20.0


@pytest.mark.parametrize("target_snr_db", [0.0, 10.0, 20.0])
@pytest.mark.parametrize("noise_type", ["awgn", "pink"])
def test_snr_calibration_accuracy(target_snr_db: float, noise_type: str) -> None:
    sig = _tone(1000.0, duration_s=1.0, amp=0.3)
    channel = TelephonyChannel(
        codec=None,
        snr_db=target_snr_db,
        noise_type=noise_type,
        bandpass=False,
        packet_loss_rate=0.0,
        seed=42,
    )
    rx, stats = channel.transmit(sig)
    noise_est = rx - sig
    measured_snr_db = 20.0 * np.log10(_rms(sig) / _rms(noise_est))

    assert abs(measured_snr_db - target_snr_db) < 0.5
    assert stats["dropped_frames"] == 0
    assert stats["effective_delay_ms"] == 0.0


def test_packet_loss_zero_and_plc_modes() -> None:
    sig = _tone(1000.0, duration_s=2.0, amp=0.5)
    ch_zero = TelephonyChannel(
        codec=None,
        snr_db=None,
        bandpass=False,
        packet_loss_rate=0.2,
        burst_ms=20.0,
        plc_mode="zero",
        seed=7,
    )
    rx_zero, stats_zero = ch_zero.transmit(sig)

    assert stats_zero["total_frames"] == 100
    assert 5 <= stats_zero["dropped_frames"] <= 40
    # Dropped frames in zero mode produce exact zeros
    frame_len = int(round(0.020 * SAMPLE_RATE))
    zero_frames = sum(
        1 for i in range(0, rx_zero.size, frame_len) if np.all(rx_zero[i : i + frame_len] == 0.0)
    )
    assert zero_frames == stats_zero["dropped_frames"]

    ch_plc = TelephonyChannel(
        codec=None,
        snr_db=None,
        bandpass=False,
        packet_loss_rate=0.2,
        burst_ms=20.0,
        plc_mode="plc",
        seed=7,
    )
    rx_plc, stats_plc = ch_plc.transmit(sig)
    assert stats_plc["dropped_frames"] == stats_zero["dropped_frames"]
    assert _rms(rx_plc) > _rms(rx_zero)


def test_delay_and_jitter_padding() -> None:
    sig = _tone(1000.0, duration_s=0.1, amp=0.4)
    ch = TelephonyChannel(
        codec=None,
        snr_db=None,
        bandpass=False,
        one_way_delay_ms=50.0,
        jitter_ms=10.0,
        seed=123,
    )
    rx, stats = ch.transmit(sig)
    delay_ms = float(stats["effective_delay_ms"])
    assert 40.0 <= delay_ms <= 60.0
    expected_delay_samples = int(round(delay_ms * 1e-3 * SAMPLE_RATE))
    assert rx.size == sig.size + expected_delay_samples
    assert np.all(rx[:expected_delay_samples] == 0.0)


def test_speech_dtmf_and_noise_generators() -> None:
    speech = generate_synthetic_speech(duration_s=1.5, seed=1)
    assert speech.dtype == np.float32
    assert speech.shape == (int(1.5 * SAMPLE_RATE),)
    assert 0.05 < _rms(speech) < 0.6

    dtmf = generate_dtmf_sequence("0123*#", tone_ms=80.0, gap_ms=40.0)
    assert dtmf.dtype == np.float32
    assert dtmf.size == 6 * int(round(0.120 * SAMPLE_RATE))

    pink = generate_noise(0.5, noise_type="pink", seed=2)
    assert pink.dtype == np.float32
    assert pink.shape == (int(0.5 * SAMPLE_RATE),)
    assert float(np.max(np.abs(pink))) <= 1.0
