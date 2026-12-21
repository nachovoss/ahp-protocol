"""Tests for the Phase 2 live streaming AHP event generator (ahp.streaming)."""

from __future__ import annotations

import base64
import json

import numpy as np

from ahp.channel import TelephonyChannel, create_codec
from ahp.config import AHPConfig
from ahp.streaming import (
    PRESET_PAYLOADS,
    SCENARIO_DIALOGUES,
    compute_goertzel_snapshot,
    encode_pcm16_b64,
    stream_ahp_session,
)
from ahp.types import ProtocolState


def _assert_json_serializable(events: list[dict]) -> None:
    for evt in events:
        encoded = json.dumps(evt)
        assert encoded
        assert "type" in evt and "t_ms" in evt and "state" in evt


def test_encode_pcm16_b64_and_goertzel_snapshot() -> None:
    audio = np.linspace(-1.0, 1.0, 512, dtype=np.float32)
    b64 = encode_pcm16_b64(audio)
    raw = base64.b64decode(b64)
    assert len(raw) == 512 * 2
    decoded = np.frombuffer(raw, dtype="<i2")
    assert int(decoded[0]) == -32767
    assert int(decoded[-1]) == 32767

    snap = compute_goertzel_snapshot(np.zeros(256, dtype=np.float32))
    assert set(snap.keys()) == {"probe", "ack", "guard", "all_bins"}
    assert set(snap["probe"].keys()) == {"1875", "2625"}
    assert set(snap["ack"].keys()) == {"2125", "2875"}
    assert len(snap["all_bins"]) == 11
    assert all(b["db"] == -60.0 for b in snap["all_bins"])


def test_presets_and_dialogues_aligned() -> None:
    assert set(PRESET_PAYLOADS.keys()) == {"small_kyc", "medium_medical", "large_flight"}
    assert set(SCENARIO_DIALOGUES.keys()) == set(PRESET_PAYLOADS.keys())


def test_stream_ahp_amrwb_with_scheduled_drop() -> None:
    payload = PRESET_PAYLOADS["small_kyc"]
    cfg = AHPConfig(phy_mode="mfsk", cipher="chacha20", chunk_size=32)
    channel = TelephonyChannel(
        codec=create_codec("amrwb_12.65k"),
        snr_db=20.0,
        bandpass=True,
        seed=11,
    )
    drop_control = {"drop_indices": {2}, "drop_next": False, "stop_requested": False}

    events = list(
        stream_ahp_session(
            payload=payload,
            channel=channel,
            config=cfg,
            drop_control=drop_control,
            scenario_id="small_kyc",
        )
    )
    _assert_json_serializable(events)

    types = [e["type"] for e in events]
    assert types[0] == "call_start"
    assert "handshake_probe" in types
    assert "handshake_ack" in types
    assert "key_exchange" in types
    assert "resume_request" in types
    assert "payload_decrypted" in types
    assert "teardown" in types
    assert types[-1] == "session_complete"

    probe = next(e for e in events if e["type"] == "handshake_probe")
    assert probe["detected"] is True
    assert probe["latency_ms"] < 50.0
    assert len(probe["audio_pcm16_b64"]) > 0
    assert "probe" in probe["bins"] and "ack" in probe["bins"]

    ack = next(e for e in events if e["type"] == "handshake_ack")
    assert ack["detected"] is True
    assert ack["context_switch_ms"] < 100.0
    assert len(ack["audio_pcm16_b64"]) > 0

    dropped = [e for e in events if e["type"] == "frame_tx" and e["status"] == "dropped"]
    retx = [e for e in events if e["type"] == "frame_tx" and e["status"] == "retransmitted"]
    assert len(dropped) == 1 and dropped[0]["seq_num"] == 2
    assert len(retx) >= 1 and retx[0]["seq_num"] == 2
    assert len(dropped[0]["audio_pcm16_b64"]) > 0

    dec = next(e for e in events if e["type"] == "payload_decrypted")
    assert dec["aead_verified"] is True
    assert dec["exact_match"] is True
    assert dec["recovered_payload"] == payload

    done = events[-1]
    assert done["metrics"]["success"] is True
    assert done["metrics"]["aead_verified"] is True
    assert done["metrics"]["resume_requests"] >= 1
    assert done["voice_baseline_s"] > 0.0
    assert done["speedup_x"] > 1.0


def test_stream_ahp_opus_live_drop_next() -> None:
    payload = PRESET_PAYLOADS["medium_medical"]
    cfg = AHPConfig(phy_mode="ofdm_dbpsk", cipher="aesgcm", chunk_size=40)
    channel = TelephonyChannel(
        codec=create_codec("opus_24k"),
        snr_db=25.0,
        bandpass=True,
        seed=22,
    )
    drop_control = {"drop_next": False, "stop_requested": False}

    events: list[dict] = []
    injected = False
    for evt in stream_ahp_session(
        payload=payload,
        channel=channel,
        config=cfg,
        drop_control=drop_control,
        scenario_id="medium_medical",
    ):
        events.append(evt)
        # Toggle live drop_next right after the first DATA frame is transmitted.
        if not injected and evt["type"] == "frame_tx" and evt["seq_num"] == 0:
            drop_control["drop_next"] = True
            injected = True

    _assert_json_serializable(events)
    assert injected is True
    assert drop_control["drop_next"] is False  # auto-cleared by streamer

    dropped = [e for e in events if e["type"] == "frame_tx" and e["status"] == "dropped"]
    assert len(dropped) == 1 and dropped[0]["seq_num"] == 1
    assert any(e["type"] == "resume_request" and e["missing_seq"] == 1 for e in events)

    dec = next(e for e in events if e["type"] == "payload_decrypted")
    assert dec["aead_verified"] is True
    assert dec["exact_match"] is True
    assert dec["recovered_payload"] == payload
    assert events[-1]["metrics"]["success"] is True


def test_stream_ahp_human_fallback() -> None:
    payload = PRESET_PAYLOADS["small_kyc"]
    cfg = AHPConfig(phy_mode="mfsk", ack_timeout_ms=500.0)
    channel = TelephonyChannel(codec=create_codec("pcm"), snr_db=None, bandpass=True)

    events = list(
        stream_ahp_session(
            payload=payload,
            channel=channel,
            config=cfg,
            peer_is_human=True,
            scenario_id="small_kyc",
        )
    )
    _assert_json_serializable(events)

    types = [e["type"] for e in events]
    assert "fallback_event" in types
    assert "key_exchange" not in types
    assert "payload_decrypted" not in types
    assert types[-1] == "session_complete"

    done = events[-1]
    assert done["state"] == ProtocolState.IDLE_VOICE.value
    assert done["metrics"]["fallback_to_voice"] is True
    assert done["metrics"]["success"] is False
    assert done["speedup_x"] == 0.0


def test_stream_ahp_stop_requested_exits_cleanly() -> None:
    payload = PRESET_PAYLOADS["large_flight"]
    cfg = AHPConfig(phy_mode="mfsk", chunk_size=40)
    channel = TelephonyChannel(codec=create_codec("pcm"), snr_db=None, bandpass=True)
    drop_control = {"stop_requested": False}

    events: list[dict] = []
    for evt in stream_ahp_session(
        payload=payload,
        channel=channel,
        config=cfg,
        drop_control=drop_control,
        scenario_id="large_flight",
    ):
        events.append(evt)
        if evt["type"] == "frame_tx" and evt["seq_num"] == 1:
            drop_control["stop_requested"] = True

    _assert_json_serializable(events)
    assert events[-1]["type"] == "session_complete"
    assert events[-1]["state"] == ProtocolState.IDLE_VOICE.value
    assert events[-1]["metrics"]["success"] is False
    assert events[-1]["metrics"]["frames_sent"] == 2
