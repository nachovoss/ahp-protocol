"""Unit and session-level tests for ahp.protocol and ahp.agent."""

from __future__ import annotations

import numpy as np
import pytest

from ahp.agent import run_ahp_session
from ahp.channel.codecs import PCMCodec
from ahp.channel.impairments import TelephonyChannel
from ahp.config import AHPConfig
from ahp.protocol import AHPStateMachine
from ahp.types import ProtocolState


def _sample_payload() -> dict:
    return {
        "schema": "ahp.booking.v1",
        "booking_id": "MED-2026-88412",
        "patient": {"name": "Jane Doe", "id": "P-90210"},
        "appointment": {
            "clinic": "Central Diagnostics",
            "datetime_utc": "2026-12-22T15:30:00Z",
            "room": "B-204",
        },
        "notes": "Bring prior lab panel results. " * 12,
        "copay_usd": 35.0,
    }


def test_fsm_valid_and_invalid_transitions() -> None:
    fsm = AHPStateMachine(ack_timeout_ms=500.0, cooldown_s=10.0)
    assert fsm.state == ProtocolState.IDLE_VOICE
    assert fsm.state_timeline == [(0.0, ProtocolState.IDLE_VOICE.value)]

    fsm.record_time(120.0)
    fsm.transition(ProtocolState.HANDSHAKE_WAIT, reason="probe")
    fsm.transition(ProtocolState.KEY_EXCHANGE, time_ms=240.0, reason="ack")
    fsm.transition(ProtocolState.DATA_TRANSFER, time_ms=400.0, reason="keys_ready")
    fsm.transition(ProtocolState.DATA_TRANSFER, time_ms=500.0, reason="chunk_1")
    fsm.transition(ProtocolState.RESUME_REQUEST, time_ms=600.0, reason="drop_2")
    fsm.transition(ProtocolState.DATA_TRANSFER, time_ms=650.0, reason="resumed")
    fsm.transition(ProtocolState.DISCONNECT_TO_VOICE, time_ms=900.0, reason="eof")
    fsm.transition(ProtocolState.IDLE_VOICE, time_ms=905.0, reason="restored")

    assert fsm.state == ProtocolState.IDLE_VOICE
    assert len(fsm.state_timeline) == 9
    assert fsm.state_timeline[-1] == (905.0, ProtocolState.IDLE_VOICE.value)

    # Disallowed jumps.
    with pytest.raises(ValueError, match="Invalid AHP transition"):
        fsm.transition(ProtocolState.DATA_TRANSFER)
    with pytest.raises(ValueError, match="Invalid AHP transition"):
        fsm.transition(ProtocolState.KEY_EXCHANGE)

    # Reset restores initial state.
    fsm.reset()
    assert fsm.state == ProtocolState.IDLE_VOICE
    assert fsm.elapsed_ms == 0.0
    assert len(fsm.state_timeline) == 1


def test_fsm_cooldown_behavior() -> None:
    fsm = AHPStateMachine(cooldown_s=10.0)
    assert not fsm.in_cooldown(100.0)

    fsm.trigger_cooldown(100.0)
    assert fsm.in_cooldown(100.0)
    assert fsm.in_cooldown(109.9)
    assert not fsm.in_cooldown(110.0)
    assert not fsm.in_cooldown(125.0)

    fsm.reset()
    assert not fsm.in_cooldown(105.0)


def test_run_ahp_session_happy_path_pcm() -> None:
    payload = _sample_payload()
    cfg = AHPConfig(phy_mode="mfsk", cipher="chacha20", chunk_size=40)
    channel = TelephonyChannel(codec=PCMCodec(), snr_db=None, bandpass=True)

    recovered, metrics, audio = run_ahp_session(
        payload=payload,
        channel=channel,
        config=cfg,
        record_audio=False,
    )

    assert audio is None
    assert recovered == payload
    assert metrics.success is True
    assert metrics.fallback_to_voice is False
    assert metrics.aead_verified is True
    assert metrics.resume_requests == 0
    assert metrics.frames_retransmitted == 0
    assert metrics.crc_failures == 0
    assert metrics.frames_total >= 4
    assert metrics.frames_sent == metrics.frames_total
    assert metrics.wire_bytes_sent > metrics.payload_encrypted_bytes
    assert 0.0 < metrics.detection_latency_ms < 50.0
    assert metrics.context_switch_ms < 100.0
    assert metrics.disconnect_ms < 50.0
    assert metrics.total_audio_ms > 0.0
    states = [s for _, s in metrics.state_timeline]
    assert states[0] == ProtocolState.IDLE_VOICE.value
    assert ProtocolState.HANDSHAKE_WAIT.value in states
    assert ProtocolState.KEY_EXCHANGE.value in states
    assert ProtocolState.DATA_TRANSFER.value in states
    assert ProtocolState.DISCONNECT_TO_VOICE.value in states
    assert states[-1] == ProtocolState.IDLE_VOICE.value


def test_run_ahp_session_resume_vs_restart() -> None:
    payload = _sample_payload()
    cfg = AHPConfig(phy_mode="mfsk", cipher="aesgcm", chunk_size=28)
    channel = TelephonyChannel(codec=PCMCodec(), snr_db=None, bandpass=True)

    rec_resume, m_resume, _ = run_ahp_session(
        payload=payload,
        channel=channel,
        config=cfg,
        drop_frame_indices={3},
        restart_on_loss=False,
    )
    rec_restart, m_restart, _ = run_ahp_session(
        payload=payload,
        channel=channel,
        config=cfg,
        drop_frame_indices={3},
        restart_on_loss=True,
    )

    assert rec_resume == payload
    assert rec_restart == payload
    assert m_resume.success and m_resume.aead_verified
    assert m_restart.success and m_restart.aead_verified
    assert m_resume.resume_requests == 1
    assert m_restart.resume_requests == 1
    # Selective resume retransmits only frame 3; restart-from-0 resends 0..3.
    assert m_resume.frames_retransmitted == 1
    assert m_restart.frames_retransmitted == 4
    assert m_resume.frames_retransmitted < m_restart.frames_retransmitted
    assert m_resume.wire_bytes_sent < m_restart.wire_bytes_sent
    assert any(s == ProtocolState.RESUME_REQUEST.value for _, s in m_resume.state_timeline)


def test_run_ahp_session_human_fallback_and_record_audio() -> None:
    payload = _sample_payload()
    cfg = AHPConfig(phy_mode="mfsk", ack_timeout_ms=500.0)
    channel = TelephonyChannel(codec=PCMCodec(), snr_db=None, bandpass=True)

    recovered, metrics, audio = run_ahp_session(
        payload=payload,
        channel=channel,
        config=cfg,
        peer_is_human=True,
        record_audio=True,
    )

    assert recovered is None
    assert metrics.success is False
    assert metrics.fallback_to_voice is True
    assert metrics.aead_verified is False
    assert metrics.wire_bytes_sent == 0
    assert audio is not None
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert len(audio) > cfg.sample_rate  # includes intro + wait + outro
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) <= 1.0
    assert metrics.state_timeline[-1][1] == ProtocolState.IDLE_VOICE.value
    # Timeline length should match recorded waveform duration closely.
    wav_ms = len(audio) / cfg.sample_rate * 1000.0
    assert abs(metrics.total_audio_ms - wav_ms) < 1.0


def test_run_ahp_session_record_audio_success_matches_timeline() -> None:
    payload = {"ok": True, "code": "AHP-123"}
    cfg = AHPConfig(phy_mode="mfsk", chunk_size=40)
    channel = TelephonyChannel(codec=PCMCodec(), snr_db=None, bandpass=True)

    recovered, metrics, audio = run_ahp_session(
        payload=payload,
        channel=channel,
        config=cfg,
        record_audio=True,
    )

    assert recovered == payload
    assert metrics.success is True
    assert audio is not None
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    wav_ms = len(audio) / cfg.sample_rate * 1000.0
    assert abs(metrics.total_audio_ms - wav_ms) < 1.0
