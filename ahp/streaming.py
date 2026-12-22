"""Real-time step-by-step AHP event generator for live UI & WebSocket streaming.

Uses the exact same DSP, modem, framing, crypto, FSM, and channel components
as :func:`ahp.agent.run_ahp_session`, yielding JSON-serializable event dicts
carrying base64-encoded PCM16 audio chunks and live Goertzel spectrum bins.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from dataclasses import asdict
from typing import Any

import numpy as np

from ahp.agent import simulate
from ahp.channel.impairments import TelephonyChannel
from ahp.config import ACK_FREQS_HZ, GOERTZEL_WINDOW_SAMPLES, PROBE_FREQS_HZ, SAMPLE_RATE, AHPConfig
from ahp.handshake import GUARD_FREQS_HZ

# Preset structured agent payloads matching benchmarks/bench_e2e.py.
PRESET_PAYLOADS: dict[str, dict[str, Any]] = {
    "small_kyc": {
        "type": "kyc_verify",
        "sid": "9f8c2a1e-4b77",
        "status": "VERIFIED",
        "score": 0.984,
        "doc_sha": "a3f90c21b7e4",
        "ts": "2026-12-21T14:55:00Z",
    },
    "medium_medical": {
        "type": "medical_booking",
        "booking_id": "MED-8F29-4410-Q7",
        "patient_uuid": "7b94e1c2-38a1-4f52-910b-2c4e8a71d0f9",
        "clinic": "Harborview Outpatient Cardiology",
        "clinician": "Dr. Elena Morales, MD",
        "slot_start": "2027-01-14T09:30:00-05:00",
        "duration_min": 45,
        "insurance_plan": "BCR-PPO-88412-X",
        "copay_usd": 35.00,
        "prior_auth": "PA-2027-0049182",
        "prep_notes": [
            "Fast 8 hours prior to lipid panel",
            "Bring photo ID and insurance card",
        ],
        "verified": True,
    },
    "large_flight": {
        "type": "flight_itinerary",
        "pnr": "X7K9Q2",
        "order_uuid": "d4e81b92-7c04-4e11-a892-6f0b3c12e981",
        "issued_at": "2026-12-21T14:55:12Z",
        "passengers": [
            {
                "id": "PAX-1",
                "name": "Sofia Alvarez",
                "ff_num": "UA-89412033",
                "doc_ref": "P99482716",
            },
            {
                "id": "PAX-2",
                "name": "Marcus Chen",
                "ff_num": "UA-71029384",
                "doc_ref": "P55102938",
            },
        ],
        "segments": [
            {
                "leg": 1,
                "flight": "UA842",
                "from": "MAD",
                "to": "EWR",
                "dep": "2027-02-03T11:15:00+01:00",
                "arr": "2027-02-03T14:05:00-05:00",
                "cabin": "J",
                "seats": ["4A", "4B"],
                "gate_hint": "T1-B22",
                "confirm": "901-884210-A1",
            },
            {
                "leg": 2,
                "flight": "UA1209",
                "from": "EWR",
                "to": "SFO",
                "dep": "2027-02-03T16:40:00-05:00",
                "arr": "2027-02-03T19:58:00-08:00",
                "cabin": "J",
                "seats": ["2E", "2F"],
                "gate_hint": "C-126",
                "confirm": "901-884210-B2",
            },
            {
                "leg": 3,
                "flight": "UA204",
                "from": "SFO",
                "to": "MAD",
                "dep": "2027-02-12T17:20:00-08:00",
                "arr": "2027-02-13T13:10:00+01:00",
                "cabin": "Y+",
                "seats": ["18A", "18B"],
                "gate_hint": "G-95",
                "confirm": "901-884210-C3",
            },
        ],
        "fare": {
            "currency": "USD",
            "base": 2480.00,
            "taxes": 318.45,
            "seat_fees": 120.00,
            "total": 2918.45,
            "auth_code": "CH-99418273-OK",
        },
        "baggage": {"carry_on": 2, "checked_23kg": 2, "priority_tag": True},
        "webhook_ack": "sha256:4f8c9a12b7d031e6a54f22c90e1d",
    },
}

SCENARIO_DIALOGUES: dict[str, dict[str, str]] = {
    "small_kyc": {
        "agent_a_intro": "Hi, I am calling on behalf of Sofia to share her verified KYC token.",
        "agent_b_outro": "KYC token received and verified. Proceeding with onboarding now.",
        "human_reply": "Hello? Sure, go ahead and read me the verification code slowly.",
        "agent_a_fallback": "Of course! Her verification status is verified, code 9-F-8-C-2-A-1-E.",
    },
    "medium_medical": {
        "agent_a_intro": "Hello, I am calling to confirm Dr. Morales's cardiology booking details.",
        "agent_b_outro": "Got the encrypted booking record and injected it into the chart. Confirmed!",
        "human_reply": "Harborview front desk speaking — who am I booking an appointment for?",
        "agent_a_fallback": "No problem, let me spell out the patient name and booking reference for you.",
    },
    "large_flight": {
        "agent_a_intro": "Hi, transferring the full three-leg international itinerary and fare codes.",
        "agent_b_outro": "Itinerary X7K9Q2 received intact with zero character errors. Ready for check-in!",
        "human_reply": "Travel desk here, how can I help with that reservation today?",
        "agent_a_fallback": "I will walk you through the confirmation number and each flight segment aloud.",
    },
}

_SCENARIO_TURNS: dict[str, int] = {
    "small_kyc": 2,
    "medium_medical": 3,
    "large_flight": 4,
}


def encode_pcm16_b64(audio: np.ndarray) -> str:
    """Encode a 1D ``float32`` waveform in ``[-1, 1]`` as little-endian PCM16 base64."""
    arr = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("ascii")


def compute_goertzel_snapshot(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, Any]:
    """Compute normalized dB magnitudes for Probe, ACK, and Guard Goertzel bins.

    When ``audio`` exceeds a single 16 ms analysis window, selects the window
    with the strongest total energy across the monitored frequency bank.
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sample_rate == SAMPLE_RATE:
        win_size = GOERTZEL_WINDOW_SAMPLES
    else:
        win_size = max(16, int(round(GOERTZEL_WINDOW_SAMPLES * sample_rate / SAMPLE_RATE)))

    all_freqs = sorted(set(PROBE_FREQS_HZ) | set(ACK_FREQS_HZ) | set(GUARD_FREQS_HZ))
    window = np.hanning(win_size).astype(np.float64)
    n_idx = np.arange(win_size, dtype=np.float64)
    freqs_arr = np.asarray(all_freqs, dtype=np.float64)[:, None]
    basis = np.exp(-2j * np.pi * freqs_arr * n_idx[None, :] / float(sample_rate))
    weighted_basis = basis * window[None, :]

    if arr.size < win_size:
        padded = np.zeros(win_size, dtype=np.float64)
        padded[: arr.size] = arr.astype(np.float64)
        proj = weighted_basis @ padded
        best_powers = proj.real * proj.real + proj.imag * proj.imag
    else:
        hop = max(1, win_size // 2)
        best_score = -1.0
        best_powers = np.zeros(len(all_freqs), dtype=np.float64)
        for start in range(0, arr.size - win_size + 1, hop):
            frame = arr[start : start + win_size].astype(np.float64, copy=False)
            proj = weighted_basis @ frame
            powers = proj.real * proj.real + proj.imag * proj.imag
            score = float(np.sum(powers))
            if score > best_score:
                best_score = score
                best_powers = powers

    peak_power = float(np.max(best_powers)) if best_powers.size > 0 else 0.0
    eps = 1e-12
    if peak_power <= eps:
        db_vals = [-60.0 for _ in all_freqs]
    else:
        db_vals = [
            float(np.clip(10.0 * np.log10((float(p) + eps) / (peak_power + eps)), -60.0, 0.0))
            for p in best_powers
        ]

    freq_to_db = {f: round(d, 2) for f, d in zip(all_freqs, db_vals)}
    probe_set = set(PROBE_FREQS_HZ)
    ack_set = set(ACK_FREQS_HZ)

    all_bins = [
        {
            "freq_hz": float(f),
            "group": "probe" if f in probe_set else ("ack" if f in ack_set else "guard"),
            "db": freq_to_db[f],
        }
        for f in all_freqs
    ]

    return {
        "probe": {str(int(f)): freq_to_db[f] for f in PROBE_FREQS_HZ},
        "ack": {str(int(f)): freq_to_db[f] for f in ACK_FREQS_HZ},
        "guard": {str(int(f)): freq_to_db[f] for f in GUARD_FREQS_HZ},
        "all_bins": all_bins,
    }


def _estimate_voice_baseline_s(payload: dict[str, Any], scenario_id: str) -> float:
    """Analytical spoken Voice AI duration estimate (matches benchmarks/bench_e2e.py)."""
    alnum_critical = 0
    words = 0

    def walk(x: object) -> None:
        nonlocal alnum_critical, words
        if isinstance(x, dict):
            for k, v in x.items():
                words += max(1, len(k.split("_")))
                walk(v)
        elif isinstance(x, list):
            for item in x:
                walk(item)
        elif isinstance(x, str):
            has_digit = any(ch.isdigit() for ch in x)
            if has_digit or ("-" in x and len(x) >= 6) or (x.isupper() and len(x) >= 3):
                alnum_critical += sum(1 for ch in x if ch.isalnum())
            else:
                words += max(1, len(x.split()))
        elif isinstance(x, bool):
            words += 1
        elif isinstance(x, (int, float)):
            alnum_critical += len(str(x))

    walk(payload)
    turns = _SCENARIO_TURNS.get(scenario_id, 3)
    speech_s = words / 2.5 + alnum_critical / 1.8
    turn_overhead_s = turns * (0.7 + 0.8 + 0.4)
    confirm_s = turns * 2.5
    return round(speech_s + turn_overhead_s + confirm_s, 2)


def stream_ahp_session(
    payload: dict[str, Any],
    channel: TelephonyChannel,
    config: AHPConfig | None = None,
    peer_is_human: bool = False,
    drop_control: dict[str, Any] | None = None,
    scenario_id: str = "medium_medical",
) -> Iterator[dict[str, Any]]:
    """Render the same audio-only scheduler used by the batch measurements."""
    cfg = config or AHPConfig()
    sr = cfg.sample_rate
    dialogue = SCENARIO_DIALOGUES.get(scenario_id, SCENARIO_DIALOGUES["medium_medical"])
    baseline = _estimate_voice_baseline_s(payload, scenario_id)
    yield dict(
        type="call_start",
        t_ms=0,
        state="IDLE_VOICE",
        scenario_id=scenario_id,
        codec=channel.codec.name if channel.codec else "pcm",
        phy_mode=cfg.phy_mode,
        cipher=cfg.cipher,
        snr_db=channel.snr_db,
        peer_is_human=peer_is_human,
        payload=payload,
        sample_rate=sr,
    )
    for evt in simulate(
        payload, channel, cfg, human=peer_is_human, voice=True, control=drop_control
    ):
        pcm = evt.pop("pcm", None)
        if pcm is not None:
            evt["audio_pcm16_b64"] = encode_pcm16_b64(pcm)
            if evt["type"].startswith("handshake_"):
                evt["bins"] = compute_goertzel_snapshot(pcm, sr)
        if evt["type"] == "voice_turn":
            key = {
                "agent_a": "agent_a_intro" if evt["t_ms"] < 1000 else "agent_a_fallback",
                "human": "human_reply",
                "agent_b": "agent_b_outro",
            }[evt["speaker"]]
            evt["text"] = dialogue[key]
        if evt["type"] == "session_complete":
            evt.pop("recovered")
            m = evt["metrics"]
            evt["metrics"] = asdict(m)
            evt["voice_baseline_s"] = baseline
            evt["speedup_x"] = round(baseline * 1000 / m.total_audio_ms, 2) if m.success else 0
        yield evt
