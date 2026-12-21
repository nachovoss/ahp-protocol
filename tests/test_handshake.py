"""Tests for AHP dual-tone handshake generation and Goertzel detection."""

from __future__ import annotations

import numpy as np
import pytest

from ahp.channel import TelephonyChannel, create_codec
from ahp.config import AHPConfig, SAMPLE_RATE
from ahp.handshake import GoertzelDetector, generate_tone
from ahp.speech_sim import generate_dtmf_sequence, generate_noise, generate_synthetic_speech
from ahp.types import ToneType


def test_generate_tone_properties() -> None:
    for tone_type in (ToneType.PROBE, ToneType.ACK):
        sig = generate_tone(tone_type, sample_rate=SAMPLE_RATE, duration_ms=80.0, amplitude=0.7)
        assert sig.dtype == np.float32
        assert sig.ndim == 1
        assert sig.shape[0] == int(round(SAMPLE_RATE * 0.080))
        assert float(np.max(np.abs(sig))) <= 0.71
        # Smooth cosine fade-in/out should start and end near zero.
        assert abs(float(sig[0])) < 1e-3
        assert abs(float(sig[-1])) < 1e-3

    with pytest.raises(ValueError):
        generate_tone(ToneType.NONE)


def test_goertzel_matches_scalar_reference() -> None:
    detector = GoertzelDetector()
    tone = generate_tone(ToneType.PROBE, amplitude=0.7)
    frame = tone[256:512]
    vec_powers, vec_energy = detector._frame_powers(frame)
    ref_powers, ref_energy = detector._frame_powers_goertzel(frame)
    np.testing.assert_allclose(vec_powers, ref_powers, rtol=1e-6, atol=1e-6)
    assert abs(vec_energy - ref_energy) < 1e-9


@pytest.mark.parametrize("tone_type", [ToneType.PROBE, ToneType.ACK])
@pytest.mark.parametrize("onset_ms", [0.0, 3.0, 7.5, 11.25, 25.0, 123.0])
def test_detection_latency_under_50ms(tone_type: ToneType, onset_ms: float) -> None:
    detector = GoertzelDetector()
    onset_sample = int(round(onset_ms * SAMPLE_RATE / 1000.0))
    prefix = np.zeros(onset_sample, dtype=np.float32)
    tone = generate_tone(tone_type, amplitude=0.7)
    suffix = np.zeros(int(0.05 * SAMPLE_RATE), dtype=np.float32)
    stream = np.concatenate([prefix, tone, suffix])

    res = detector.detect_with_onset(stream, onset_sample=onset_sample, expected=tone_type)
    assert res.detected
    assert res.tone_type == tone_type
    assert 0.0 < res.latency_ms < 50.0
    assert res.confidence > 0.5


def test_probe_vs_ack_separation() -> None:
    detector = GoertzelDetector()
    probe = generate_tone(ToneType.PROBE)
    ack = generate_tone(ToneType.ACK)

    res_p = detector.detect_stream(probe)
    assert res_p.detected and res_p.tone_type == ToneType.PROBE

    res_a = detector.detect_stream(ack)
    assert res_a.detected and res_a.tone_type == ToneType.ACK

    # Expected mismatch must not trigger.
    assert not detector.detect_stream(probe, expected=ToneType.ACK).detected
    assert not detector.detect_stream(ack, expected=ToneType.PROBE).detected


def test_zero_fpr_on_dtmf_speech_and_noise() -> None:
    detector = GoertzelDetector()

    # 1. DTMF sequence (all digits + *#).
    dtmf = generate_dtmf_sequence("0123456789*#ABCD", tone_ms=80.0, gap_ms=40.0)
    assert not detector.detect_stream(dtmf).detected

    # 2. Synthetic speech across multiple seeds.
    speech_false = 0
    for seed in range(10):
        speech = generate_synthetic_speech(duration_s=5.0, seed=seed)
        if detector.detect_stream(speech).detected:
            speech_false += 1
    assert speech_false == 0

    # 3. White, pink, and brown noise across multiple seeds.
    noise_false = 0
    for noise_type in ("white", "pink", "brown"):
        for seed in range(5):
            noise = generate_noise(duration_s=5.0, noise_type=noise_type, seed=seed)
            if detector.detect_stream(noise).detected:
                noise_false += 1
    assert noise_false == 0


@pytest.mark.parametrize("tone_type", [ToneType.PROBE, ToneType.ACK])
@pytest.mark.parametrize("snr_db", [20.0, 10.0, 5.0, 0.0])
def test_robustness_under_awgn_and_bandpass(tone_type: ToneType, snr_db: float) -> None:
    detector = GoertzelDetector()
    tone = generate_tone(tone_type, duration_ms=80.0, amplitude=0.7)
    onset = 800
    padded = np.concatenate([np.zeros(onset, dtype=np.float32), tone, np.zeros(800, dtype=np.float32)])
    channel = TelephonyChannel(codec=create_codec("pcm"), snr_db=snr_db, bandpass=True, seed=42)
    rx, _ = channel.transmit(padded)

    res = detector.detect_with_onset(rx, onset_sample=onset, expected=tone_type)
    assert res.detected, f"Failed for {tone_type} at SNR={snr_db} dB (er={res.energy_ratio:.3f}, prom={res.prominence_db:.2f})"
    assert res.tone_type == tone_type
    assert res.latency_ms < 50.0


@pytest.mark.parametrize("codec_spec", ["pcm", "g711_ulaw", "g711_alaw", "opus_16k", "opus_24k"])
@pytest.mark.parametrize("tone_type", [ToneType.PROBE, ToneType.ACK])
def test_robustness_through_real_codecs(codec_spec: str, tone_type: ToneType) -> None:
    detector = GoertzelDetector()
    tone = generate_tone(tone_type, duration_ms=80.0, amplitude=0.7)
    padded = np.concatenate([np.zeros(1600, dtype=np.float32), tone, np.zeros(1600, dtype=np.float32)])
    codec = create_codec(codec_spec)
    rx = codec.process(padded)

    res = detector.detect_stream(rx, expected=tone_type)
    assert res.detected, (
        f"Failed for {tone_type} on {codec_spec}: er={res.energy_ratio:.3f}, prom={res.prominence_db:.2f}"
    )
    assert res.tone_type == tone_type
    assert res.latency_ms > 0.0


def test_config_thresholds_are_respected() -> None:
    strict_cfg = AHPConfig(detection_energy_ratio=0.99, detection_prominence_db=40.0, detection_confirm_windows=4)
    detector = GoertzelDetector(strict_cfg)
    tone = generate_tone(ToneType.PROBE)
    channel = TelephonyChannel(codec=create_codec("pcm"), snr_db=10.0, bandpass=True, seed=1)
    rx, _ = channel.transmit(tone)
    assert not detector.detect_stream(rx).detected
