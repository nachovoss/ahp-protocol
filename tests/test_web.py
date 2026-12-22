"""Tests for the AHP experimental Live Studio FastAPI backend and WebSocket stream."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from web.server import create_app


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


def test_index_serves_offline_html(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.text
    assert "AHP Live Studio" in body
    assert "/static/style.css" in body
    assert "/static/app.js" in body
    # Enforce zero external CDN dependencies.
    assert "https://" not in body
    assert "http://" not in body


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.3.0"


def test_config_endpoint_includes_amrwb_and_presets(client: TestClient) -> None:
    resp = client.get("/api/config")
    assert resp.status_code == 200
    data = resp.json()
    codec_ids = {c["id"] for c in data["codecs"]}
    assert {"pcm", "g711_ulaw", "g711_alaw", "opus_16k", "opus_24k", "opus_32k"}.issubset(codec_ids)
    assert {"amrwb_12.65k", "amrwb_15.85k", "amrwb_23.85k"}.issubset(codec_ids)

    phy_ids = {p["id"] for p in data["phy_modes"]}
    assert phy_ids == {"mfsk", "mfsk_fast", "ofdm_dbpsk", "ofdm_dqpsk"}

    cipher_ids = {c["id"] for c in data["ciphers"]}
    assert cipher_ids == {"chacha20", "aesgcm"}

    assert "presets" in data
    assert "payloads" in data["presets"]
    assert "dialogues" in data["presets"]
    assert {"small_kyc", "medium_medical", "large_flight"}.issubset(data["presets"]["payloads"].keys())


def test_benchmarks_endpoint(client: TestClient) -> None:
    resp = client.get("/api/benchmarks")
    assert resp.status_code == 200
    data = resp.json()
    assert "summary" in data
    assert "figures" in data
    assert isinstance(data["figures"], list)
    fig_ids = {f["id"] for f in data["figures"]}
    assert "fig1_handshake_roc_latency" in fig_ids


@pytest.mark.parametrize(
    "bad_path",
    [
        "/figures/../../pyproject.toml",
        "/figures/%2e%2e/%2e%2e/pyproject.toml",
        "/figures/..\\..\\pyproject.toml",
        "/figures/subdir/fig1.png",
        "/figures/not_an_image.txt",
    ],
)
def test_figure_path_traversal_rejected(client: TestClient, bad_path: str) -> None:
    resp = client.get(bad_path)
    assert resp.status_code in {400, 404}


def test_ws_call_invalid_codec_returns_error(client: TestClient) -> None:
    with client.websocket_connect("/ws/call") as ws:
        ws.send_json({"action": "start", "codec": "nonexistent_codec", "speed": "fast"})
        evt = ws.receive_json()
        assert evt["type"] == "error"
        assert "codec" in evt["message"].lower()


def test_ws_call_ai_to_ai_amrwb_with_drop_and_resume(client: TestClient) -> None:
    events: list[dict] = []
    with client.websocket_connect("/ws/call") as ws:
        ws.send_json(
            {
                "action": "start",
                "codec": "amrwb_12.65k",
                "phy_mode": "mfsk",
                "cipher": "chacha20",
                "snr_db": 20,
                "peer_is_human": False,
                "scenario_id": "small_kyc",
                "drop_frame_idx": 2,
                "speed": "fast",
            }
        )
        while True:
            evt = ws.receive_json()
            events.append(evt)
            if evt["type"] in {"session_complete", "error"}:
                break

    event_types = [e["type"] for e in events]
    assert "error" not in event_types, f"Unexpected error event: {events[-1]}"
    assert "call_start" in event_types
    assert "handshake_probe" in event_types
    assert "handshake_ack" in event_types
    assert "key_exchange" in event_types
    assert "resume_request" in event_types
    assert "payload_decrypted" in event_types
    assert "session_complete" in event_types

    decrypted = next(e for e in events if e["type"] == "payload_decrypted")
    assert decrypted["exact_match"] is True
    assert decrypted["aead_verified"] is True

    complete = events[-1]
    assert complete["type"] == "session_complete"
    assert complete["metrics"]["success"] is True
    assert complete["metrics"]["aead_verified"] is True
    assert complete["metrics"]["resume_requests"] >= 1


def test_ws_call_ai_to_human_fallback(client: TestClient) -> None:
    events: list[dict] = []
    with client.websocket_connect("/ws/call") as ws:
        ws.send_json(
            {
                "action": "start",
                "codec": "amrwb_12.65k",
                "phy_mode": "mfsk",
                "cipher": "chacha20",
                "snr_db": 20,
                "peer_is_human": True,
                "scenario_id": "small_kyc",
                "drop_frame_idx": None,
                "speed": "fast",
            }
        )
        while True:
            evt = ws.receive_json()
            events.append(evt)
            if evt["type"] in {"session_complete", "error"}:
                break

    event_types = [e["type"] for e in events]
    assert "error" not in event_types, f"Unexpected error event: {events[-1]}"
    assert "fallback_event" in event_types
    assert "session_complete" in event_types

    complete = events[-1]
    assert complete["metrics"]["fallback_to_voice"] is True
    assert complete["metrics"]["success"] is False
