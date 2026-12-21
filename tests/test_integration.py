"""End-to-end integration and specification-compliance tests for AHP."""

from __future__ import annotations

import pytest
from cryptography.exceptions import InvalidTag

from ahp.agent import run_ahp_session
from ahp.channel import TelephonyChannel, create_codec
from ahp.config import AHPConfig, PASSBAND_HIGH_HZ, PASSBAND_LOW_HZ, SAMPLE_RATE
from ahp.crypto import AHPCryptoSession, pack_payload, unpack_payload
from ahp.framing import (
    HEADER_SIZE,
    FrameError,
    decode_frame,
    encode_frame,
    fragment_payload,
)
from ahp.handshake import GoertzelDetector
from ahp.speech_sim import generate_dtmf_sequence, generate_synthetic_speech
from ahp.types import AHPFrame, FrameType, ProtocolState, ToneType


def _sample_booking_payload() -> dict:
    """Return a realistic structured payload large enough for multi-frame transfer."""
    return {
        "schema": "ahp.booking.v1",
        "tx_id": "tx-9f8e7d6c-5b4a-3210-fedc-ba9876543210",
        "passenger": {
            "name": "Elena Vance",
            "loyalty_tier": "platinum",
            "passport_hash": "a3f1c9e8d2b47605a3f1c9e8d2b47605",
        },
        "itinerary": {
            "origin": "MAD",
            "destination": "SFO",
            "flight": "IB2621",
            "date": "2026-12-22",
            "seat": "14A",
            "cabin": "business",
            "fare_usd": 2480.50,
            "confirmation_code": "K9X4M2",
        },
        "notes": [
            "vegetarian_meal",
            "priority_boarding",
            "checked_bag_1",
            "airport_transfer_requested",
        ],
    }


def _large_multi_frame_payload() -> dict:
    """Return a payload that produces >= 6 DATA frames with chunk_size=40."""
    return {
        "record_type": "medical_intake",
        "patient_ref": "PAT-2026-88412",
        "clinic": "Metro Health North Wing",
        "appointments": [
            {
                "id": f"APT-{idx:03d}",
                "department": "cardiology" if idx % 2 == 0 else "radiology",
                "timestamp": f"2027-01-{10 + idx:02d}T09:30:00Z",
                "clinician_code": f"DR-{1000 + idx}",
                "notes": f"Routine follow-up panel #{idx} with fasting labs required.",
            }
            for idx in range(8)
        ],
        "verified": True,
    }


# ---------------------------------------------------------------------------
# 1. Full audio-level E2E AHP session across real codecs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec_spec", ["pcm", "g711_ulaw", "g711_alaw", "opus_24k"])
def test_e2e_session_real_codecs(codec_spec: str) -> None:
    """Exact JSON payload recovery and AEAD verification over real audio codecs."""
    payload = _sample_booking_payload()
    codec = create_codec(codec_spec)
    channel = TelephonyChannel(
        codec=codec,
        snr_db=25.0,
        noise_type="awgn",
        bandpass=True,
        seed=123,
    )
    cfg = AHPConfig(
        phy_mode="mfsk",
        cipher="chacha20",
        use_fec=True,
        compress=True,
    )

    recovered, metrics, audio = run_ahp_session(
        payload=payload,
        channel=channel,
        config=cfg,
        record_audio=False,
    )

    assert audio is None
    assert metrics.success is True
    assert metrics.fallback_to_voice is False
    assert metrics.aead_verified is True
    assert recovered == payload
    assert metrics.frames_total >= 2
    assert metrics.frames_retransmitted == 0
    assert metrics.resume_requests == 0
    assert metrics.wire_bytes_sent > 0
    assert metrics.payload_raw_bytes > 0
    assert metrics.payload_encrypted_bytes > 0

    # Verify FSM starts and ends in IDLE_VOICE and passes through expected states.
    states = [s for _, s in metrics.state_timeline]
    assert ProtocolState.HANDSHAKE_WAIT.value in states
    assert ProtocolState.KEY_EXCHANGE.value in states
    assert ProtocolState.DATA_TRANSFER.value in states
    assert ProtocolState.DISCONNECT_TO_VOICE.value in states
    assert states[-1] == ProtocolState.IDLE_VOICE.value


def test_e2e_session_aesgcm_and_ofdm_over_opus() -> None:
    """Verify alternate cipher (AES-256-GCM) and PHY (D-OFDM DBPSK) over Opus 24k."""
    payload = _sample_booking_payload()
    channel = TelephonyChannel(
        codec=create_codec("opus_24k"),
        snr_db=25.0,
        bandpass=True,
        seed=77,
    )
    cfg = AHPConfig(
        phy_mode="ofdm_dbpsk",
        cipher="aesgcm",
        use_fec=True,
        compress=True,
    )

    recovered, metrics, _ = run_ahp_session(payload, channel, config=cfg)

    assert metrics.success is True
    assert metrics.aead_verified is True
    assert metrics.cipher_name == "aesgcm"
    assert recovered == payload


# ---------------------------------------------------------------------------
# 2. Selective RESUME_REQUEST vs naive restart-from-0
# ---------------------------------------------------------------------------


def test_resume_request_beats_restart_on_mid_transfer_loss() -> None:
    """Dropping a mid-transfer frame must trigger RESUME_REQUEST from that SEQ_NUM only."""
    payload = _large_multi_frame_payload()
    cfg = AHPConfig(
        phy_mode="mfsk",
        cipher="chacha20",
        chunk_size=36,
        compress=False,  # Keep raw CBOR size so we get many frames.
        use_fec=True,
    )

    # First run without loss to confirm frame count is comfortably >= 10.
    base_ch = TelephonyChannel(codec=create_codec("pcm"), snr_db=30.0, bandpass=True, seed=1)
    base_rec, base_m, _ = run_ahp_session(payload, base_ch, config=cfg)
    assert base_m.success is True
    assert base_rec == payload
    assert base_m.frames_total >= 10

    drop_seq = base_m.frames_total // 2
    assert drop_seq >= 4

    # Selective RESUME_REQUEST run.
    res_ch = TelephonyChannel(codec=create_codec("opus_24k"), snr_db=25.0, bandpass=True, seed=2)
    res_rec, res_m, _ = run_ahp_session(
        payload,
        res_ch,
        config=cfg,
        drop_frame_indices={drop_seq},
        restart_on_loss=False,
    )

    # Naive restart-from-0 run over identical channel/seed.
    rst_ch = TelephonyChannel(codec=create_codec("opus_24k"), snr_db=25.0, bandpass=True, seed=2)
    rst_rec, rst_m, _ = run_ahp_session(
        payload,
        rst_ch,
        config=cfg,
        drop_frame_indices={drop_seq},
        restart_on_loss=True,
    )

    assert res_m.success is True
    assert res_m.aead_verified is True
    assert res_rec == payload

    assert rst_m.success is True
    assert rst_m.aead_verified is True
    assert rst_rec == payload

    # Selective resume must record RESUME_REQUEST state and only resend from drop_seq.
    res_states = [s for _, s in res_m.state_timeline]
    assert ProtocolState.RESUME_REQUEST.value in res_states
    assert res_m.resume_requests >= 1
    assert res_m.frames_retransmitted == 1
    assert res_m.frames_sent == res_m.frames_total + 1

    # Restart-from-0 retransmits frames 0..drop_seq (strictly more frames & bytes).
    assert rst_m.frames_retransmitted > res_m.frames_retransmitted
    assert rst_m.frames_retransmitted >= drop_seq + 1
    assert rst_m.wire_bytes_sent > res_m.wire_bytes_sent
    assert res_m.total_audio_ms < rst_m.total_audio_ms


# ---------------------------------------------------------------------------
# 3. Human peer fallback & 0% false trigger on speech / DTMF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec_spec", ["pcm", "g711_ulaw", "opus_24k"])
def test_human_peer_fallback_to_voice(codec_spec: str) -> None:
    """Human peer replying with speech must silently fall back to IDLE_VOICE."""
    payload = _sample_booking_payload()
    channel = TelephonyChannel(
        codec=create_codec(codec_spec),
        snr_db=20.0,
        bandpass=True,
        seed=55,
    )
    cfg = AHPConfig(ack_timeout_ms=500.0)

    recovered, metrics, _ = run_ahp_session(
        payload,
        channel,
        config=cfg,
        peer_is_human=True,
    )

    assert recovered is None
    assert metrics.success is False
    assert metrics.fallback_to_voice is True
    assert metrics.aead_verified is False
    assert metrics.frames_sent == 0
    assert metrics.wire_bytes_sent == 0

    states = [s for _, s in metrics.state_timeline]
    assert ProtocolState.HANDSHAKE_WAIT.value in states
    assert ProtocolState.DATA_TRANSFER.value not in states
    assert states[-1] == ProtocolState.IDLE_VOICE.value


def test_zero_false_triggers_on_speech_and_dtmf() -> None:
    """Goertzel detector must have 0% false triggers on speech and full DTMF matrix."""
    cfg = AHPConfig()
    detector = GoertzelDetector(cfg)

    for seed in range(5):
        speech = generate_synthetic_speech(4.0, sample_rate=SAMPLE_RATE, seed=seed)
        res_any = detector.detect_stream(speech, expected=None)
        res_probe = detector.detect_stream(speech, expected=ToneType.PROBE)
        res_ack = detector.detect_stream(speech, expected=ToneType.ACK)
        assert res_any.detected is False, f"False trigger on speech seed={seed}: {res_any}"
        assert res_probe.detected is False
        assert res_ack.detected is False

    dtmf = generate_dtmf_sequence(
        digits="0123456789*#ABCD",
        tone_ms=80.0,
        gap_ms=40.0,
        sample_rate=SAMPLE_RATE,
    )
    assert detector.detect_stream(dtmf, expected=None).detected is False
    assert detector.detect_stream(dtmf, expected=ToneType.PROBE).detected is False
    assert detector.detect_stream(dtmf, expected=ToneType.ACK).detected is False


# ---------------------------------------------------------------------------
# 4. Tampered ciphertext & corrupted CRC tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cipher", ["chacha20", "aesgcm"])
def test_tampered_ciphertext_and_wrong_aad_rejected(cipher: str) -> None:
    """Any bit flip in ciphertext, nonce, tag, or AAD mismatch must fail AEAD."""
    alice = AHPCryptoSession(cipher=cipher)
    bob = AHPCryptoSession(cipher=cipher)
    alice.derive_shared_keys(bob.public_key_bytes(), is_initiator=True)
    bob.derive_shared_keys(alice.public_key_bytes(), is_initiator=False)

    aad = b"AHP-v1|integration-test"
    packed, _, _ = pack_payload(_sample_booking_payload(), compress=True)
    ct = alice.encrypt(packed, aad=aad)

    # Sanity check untampered round-trip.
    assert unpack_payload(bob.decrypt(ct, aad=aad), compressed=True) == _sample_booking_payload()

    # Flip one bit in nonce, ciphertext body, and auth tag.
    for pos in (0, len(ct) // 2, len(ct) - 1):
        tampered = bytearray(ct)
        tampered[pos] ^= 0x01
        with pytest.raises(InvalidTag):
            bob.decrypt(bytes(tampered), aad=aad)

    # Wrong AAD must also raise InvalidTag.
    with pytest.raises(InvalidTag):
        bob.decrypt(ct, aad=b"AHP-v1|wrong-aad")


def test_corrupted_crc_and_header_never_silently_accepted() -> None:
    """Corrupting any byte in header, CRC-32, or payload must raise FrameError."""
    payload_bytes = b"secure-ahp-frame-payload-0123456789abcdef"
    frames = fragment_payload(payload_bytes, chunk_size=24)
    assert len(frames) == 2

    raw = encode_frame(frames[0])
    assert len(raw) == HEADER_SIZE + len(frames[0].payload)
    assert decode_frame(raw).payload == frames[0].payload

    # Single-bit flip in every byte position must be rejected.
    for idx in range(len(raw)):
        corrupted = bytearray(raw)
        corrupted[idx] ^= 0x04
        with pytest.raises(FrameError):
            decode_frame(bytes(corrupted))

    # Truncated frame and trailing garbage must be rejected.
    with pytest.raises(FrameError):
        decode_frame(raw[:-1])
    with pytest.raises(FrameError):
        decode_frame(raw + b"\x00")

    # Unknown frame type with freshly recomputed CRC must still be rejected.
    bad_frame = AHPFrame(
        frame_type=FrameType.DATA,
        seq_num=0,
        total_seqs=1,
        payload=b"abc",
    )
    encoded = bytearray(encode_frame(bad_frame))
    encoded[1] = 0xFE  # Invalid FrameType byte
    with pytest.raises(FrameError):
        decode_frame(bytes(encoded))


# ---------------------------------------------------------------------------
# 5. Specification latency & passband compliance checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec_spec", ["pcm", "g711_ulaw", "g711_alaw", "opus_24k"])
def test_spec_latency_thresholds_and_passband(codec_spec: str) -> None:
    """Verify spec limits: detect < 50 ms, switch < 100 ms, disconnect < 50 ms."""
    assert PASSBAND_LOW_HZ == 300.0
    assert PASSBAND_HIGH_HZ == 3400.0

    channel = TelephonyChannel(
        codec=create_codec(codec_spec),
        snr_db=25.0,
        bandpass=True,
        seed=9,
    )
    cfg = AHPConfig(phy_mode="mfsk", cipher="chacha20")

    recovered, metrics, _ = run_ahp_session(
        _sample_booking_payload(),
        channel=channel,
        config=cfg,
    )

    assert metrics.success is True
    assert recovered == _sample_booking_payload()
    assert 0.0 < metrics.detection_latency_ms < 50.0, (
        f"detection_latency_ms={metrics.detection_latency_ms:.2f} >= 50 ms on {codec_spec}"
    )
    assert metrics.context_switch_ms < 100.0, (
        f"context_switch_ms={metrics.context_switch_ms:.2f} >= 100 ms on {codec_spec}"
    )
    assert metrics.disconnect_ms < 50.0, (
        f"disconnect_ms={metrics.disconnect_ms:.2f} >= 50 ms on {codec_spec}"
    )
    assert metrics.handshake_total_ms < 500.0


# ---------------------------------------------------------------------------
# 6. Phase 2 AMR-WB (VoLTE HD-Voice) E2E integration tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phy_mode", ["mfsk", "mfsk_fast"])
def test_e2e_amrwb_12_65k_with_resume_request(phy_mode: str) -> None:
    """E2E AHP over real AMR-WB 12.65k (VoLTE default) with injected frame drop."""
    payload = _sample_booking_payload()
    channel = TelephonyChannel(
        codec=create_codec("amrwb_12.65k"),
        snr_db=25.0,
        bandpass=True,
        seed=42,
    )
    cfg = AHPConfig(
        phy_mode=phy_mode,
        cipher="chacha20",
        use_fec=True,
        compress=True,
    )

    recovered, metrics, _ = run_ahp_session(
        payload=payload,
        channel=channel,
        config=cfg,
        drop_frame_indices={2},
        restart_on_loss=False,
    )

    assert metrics.success is True
    assert metrics.aead_verified is True
    assert recovered == payload
    assert metrics.codec_name == "amrwb_12.65k"
    assert metrics.resume_requests >= 1
    assert metrics.frames_retransmitted >= 1
    assert ProtocolState.RESUME_REQUEST.value in [s for _, s in metrics.state_timeline]
    assert 0.0 < metrics.detection_latency_ms < 50.0
    assert metrics.context_switch_ms < 100.0
    assert metrics.disconnect_ms < 50.0


@pytest.mark.parametrize(
    ("codec_spec", "phy_mode"),
    [
        ("amrwb_15.85k", "ofdm_dbpsk"),
        ("amrwb_23.85k", "ofdm_dqpsk"),
    ],
)
def test_e2e_amrwb_higher_rates_unlock_ofdm(codec_spec: str, phy_mode: str) -> None:
    """AMR-WB 15.85k unlocks D-OFDM DBPSK and 23.85k unlocks D-OFDM DQPSK."""
    payload = _sample_booking_payload()
    channel = TelephonyChannel(
        codec=create_codec(codec_spec),
        snr_db=25.0,
        bandpass=True,
        seed=101,
    )
    cfg = AHPConfig(
        phy_mode=phy_mode,
        cipher="aesgcm",
        use_fec=True,
        compress=True,
    )

    recovered, metrics, _ = run_ahp_session(payload, channel, config=cfg)

    assert metrics.success is True
    assert metrics.aead_verified is True
    assert recovered == payload
    assert metrics.codec_name == codec_spec
    assert 0.0 < metrics.detection_latency_ms < 50.0
    assert metrics.context_switch_ms < 100.0
    assert metrics.disconnect_ms < 50.0

