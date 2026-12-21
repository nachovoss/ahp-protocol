"""Real-time step-by-step AHP event generator for live UI & WebSocket streaming.

Uses the exact same DSP, modem, framing, crypto, FSM, and channel components
as :func:`ahp.agent.run_ahp_session`, yielding JSON-serializable event dicts
carrying base64-encoded PCM16 audio chunks and live Goertzel spectrum bins.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from collections.abc import Iterator
from typing import Any

import numpy as np
from cryptography.exceptions import InvalidTag

from ahp.channel.impairments import TelephonyChannel
from ahp.config import (
    ACK_FREQS_HZ,
    GOERTZEL_WINDOW_SAMPLES,
    PROBE_FREQS_HZ,
    SAMPLE_RATE,
    TONE_DURATION_MS,
    AHPConfig,
)
from ahp.crypto import AHPCryptoSession, PUBLIC_KEY_SIZE, pack_payload, unpack_payload
from ahp.framing import FrameError, decode_frame, encode_frame, fragment_payload
from ahp.handshake import GUARD_FREQS_HZ, GoertzelDetector, generate_tone
from ahp.phy import create_modem
from ahp.protocol import AHPStateMachine
from ahp.speech_sim import generate_synthetic_speech
from ahp.types import AHPFrame, FrameType, ProtocolState, SessionMetrics, ToneType

_PRE_TONE_SILENCE_MS = 40.0
_POST_TONE_SILENCE_MS = 40.0
_TURNAROUND_GAP_MS = 30.0
_FRAME_GAP_MS = 12.0
_VOICE_INTRO_S = 0.85
_VOICE_OUTRO_S = 0.85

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


def _silence(duration_ms: float, sample_rate: int) -> np.ndarray:
    n = max(0, int(round(sample_rate * duration_ms / 1000.0)))
    return np.zeros(n, dtype=np.float32)


def _samples_to_ms(num_samples: int, sample_rate: int) -> float:
    return (num_samples / float(sample_rate)) * 1000.0


def _metrics_to_dict(m: SessionMetrics) -> dict[str, Any]:
    return {
        "success": m.success,
        "fallback_to_voice": m.fallback_to_voice,
        "codec_name": m.codec_name,
        "phy_name": m.phy_name,
        "cipher_name": m.cipher_name,
        "payload_raw_bytes": m.payload_raw_bytes,
        "payload_compressed_bytes": m.payload_compressed_bytes,
        "payload_encrypted_bytes": m.payload_encrypted_bytes,
        "wire_bytes_sent": m.wire_bytes_sent,
        "detection_latency_ms": round(m.detection_latency_ms, 3),
        "context_switch_ms": round(m.context_switch_ms, 3),
        "handshake_total_ms": round(m.handshake_total_ms, 2),
        "transfer_audio_ms": round(m.transfer_audio_ms, 2),
        "disconnect_ms": round(m.disconnect_ms, 3),
        "total_audio_ms": round(m.total_audio_ms, 2),
        "frames_total": m.frames_total,
        "frames_sent": m.frames_sent,
        "frames_retransmitted": m.frames_retransmitted,
        "resume_requests": m.resume_requests,
        "crc_failures": m.crc_failures,
        "aead_verified": m.aead_verified,
        "state_timeline": [[round(t, 2), s] for t, s in m.state_timeline],
    }


def stream_ahp_session(
    payload: dict[str, Any],
    channel: TelephonyChannel,
    config: AHPConfig | None = None,
    peer_is_human: bool = False,
    drop_control: dict[str, Any] | None = None,
    scenario_id: str = "medium_medical",
) -> Iterator[dict[str, Any]]:
    """Yield live step-by-step protocol events for a two-agent AHP call.

    Args:
        payload: Structured dictionary to transfer.
        channel: Configured :class:`TelephonyChannel`.
        config: Optional :class:`AHPConfig`.
        peer_is_human: Simulate a non-AHP human peer for timeout fallback demo.
        drop_control: Optional mutable dict supporting:
            - ``drop_indices`` (iterable[int]): drop each listed DATA frame once.
            - ``drop_next`` (bool): drop the very next DATA frame (auto-cleared).
            - ``stop_requested`` (bool): gracefully abort the session.
        scenario_id: Key into :data:`SCENARIO_DIALOGUES` for transcript text.
    """
    cfg = config if config is not None else AHPConfig()
    sr = cfg.sample_rate
    ctrl = drop_control if drop_control is not None else {}
    pending_drops = set(int(i) for i in (ctrl.get("drop_indices") or ()))

    dialogue = SCENARIO_DIALOGUES.get(scenario_id, SCENARIO_DIALOGUES["medium_medical"])
    codec_name = channel.codec.name if channel.codec is not None else "pcm"
    voice_baseline_s = _estimate_voice_baseline_s(payload, scenario_id)

    fsm = AHPStateMachine(ack_timeout_ms=cfg.ack_timeout_ms, cooldown_s=cfg.cooldown_s)
    detector = GoertzelDetector(cfg)
    modem = create_modem(
        cfg.phy_mode,
        sample_rate=sr,
        use_fec=cfg.use_fec,
        fec_nsym=cfg.fec_nsym,
    )
    initiator_crypto = AHPCryptoSession(cipher=cfg.cipher)
    responder_crypto = AHPCryptoSession(cipher=cfg.cipher)
    aad = f"AHP-v1|{cfg.cipher}|{cfg.phy_mode}".encode("ascii")

    audio_cursor_ms = 0.0
    wire_bytes_sent = 0
    detection_latency_ms = 0.0
    context_switch_ms = 0.0
    handshake_total_ms = 0.0
    transfer_audio_ms = 0.0
    disconnect_ms = 0.0
    frames_total = 0
    frames_sent = 0
    frames_retransmitted = 0
    resume_requests = 0
    crc_failures = 0
    aead_verified = False
    fallback_to_voice = False
    success = False
    payload_raw_bytes = 0
    payload_compressed_bytes = 0
    payload_encrypted_bytes = 0

    def _stop_requested() -> bool:
        return bool(ctrl.get("stop_requested", False))

    def _make_event(event_type: str, **fields: Any) -> dict[str, Any]:
        evt: dict[str, Any] = {
            "type": event_type,
            "t_ms": round(audio_cursor_ms, 2),
            "state": fsm.state.value,
        }
        evt.update(fields)
        return evt

    def _transition(new_state: ProtocolState, reason: str) -> dict[str, Any]:
        prev = fsm.state.value
        fsm.transition(new_state, time_ms=audio_cursor_ms, reason=reason)
        return _make_event(
            "state_change",
            from_state=prev,
            to_state=new_state.value,
            reason=reason,
        )

    def _transmit(tx_audio: np.ndarray) -> tuple[np.ndarray, dict[str, Any], float]:
        nonlocal audio_cursor_ms
        rx, stats = channel.transmit(np.asarray(tx_audio, dtype=np.float32).reshape(-1), sample_rate=sr)
        rx = np.asarray(rx, dtype=np.float32).reshape(-1)
        dur = _samples_to_ms(len(rx), sr)
        audio_cursor_ms += dur
        return rx, stats, dur

    def _build_complete_event() -> dict[str, Any]:
        metrics = SessionMetrics(
            success=success,
            fallback_to_voice=fallback_to_voice,
            codec_name=codec_name,
            phy_name=modem.name,
            cipher_name=cfg.cipher,
            payload_raw_bytes=payload_raw_bytes,
            payload_compressed_bytes=payload_compressed_bytes,
            payload_encrypted_bytes=payload_encrypted_bytes,
            wire_bytes_sent=wire_bytes_sent,
            detection_latency_ms=detection_latency_ms,
            context_switch_ms=context_switch_ms,
            handshake_total_ms=handshake_total_ms,
            transfer_audio_ms=transfer_audio_ms,
            disconnect_ms=disconnect_ms,
            total_audio_ms=audio_cursor_ms,
            frames_total=frames_total,
            frames_sent=frames_sent,
            frames_retransmitted=frames_retransmitted,
            resume_requests=resume_requests,
            crc_failures=crc_failures,
            aead_verified=aead_verified,
            state_timeline=list(fsm.state_timeline),
        )
        total_s = max(audio_cursor_ms / 1000.0, 1e-6)
        speedup = round(voice_baseline_s / total_s, 2) if success else 0.0
        return _make_event(
            "session_complete",
            metrics=_metrics_to_dict(metrics),
            voice_baseline_s=voice_baseline_s,
            speedup_x=speedup,
        )

    def _abort_to_idle() -> Iterator[dict[str, Any]]:
        if fsm.state in (
            ProtocolState.DATA_TRANSFER,
            ProtocolState.RESUME_REQUEST,
            ProtocolState.KEY_EXCHANGE,
        ):
            yield _transition(ProtocolState.DISCONNECT_TO_VOICE, "stopped_by_user")
            yield _transition(ProtocolState.IDLE_VOICE, "voice_restored")
        elif fsm.state == ProtocolState.HANDSHAKE_WAIT:
            yield _transition(ProtocolState.IDLE_VOICE, "stopped_by_user")
        elif fsm.state == ProtocolState.DISCONNECT_TO_VOICE:
            yield _transition(ProtocolState.IDLE_VOICE, "voice_restored")
        yield _build_complete_event()

    # ------------------------------------------------------------------
    # 0. Call Start + Voice Intro
    # ------------------------------------------------------------------
    yield _make_event(
        "call_start",
        codec=codec_name,
        phy_mode=modem.name,
        cipher=cfg.cipher,
        snr_db=channel.snr_db,
        peer_is_human=peer_is_human,
        scenario_id=scenario_id,
        payload=payload,
        sample_rate=sr,
    )

    if _stop_requested():
        yield from _abort_to_idle()
        return

    intro_tx = generate_synthetic_speech(_VOICE_INTRO_S, sample_rate=sr, seed=42)
    intro_rx, _stats, intro_dur = _transmit(intro_tx)
    yield _make_event(
        "voice_turn",
        speaker="agent_a",
        text=dialogue["agent_a_intro"],
        audio_pcm16_b64=encode_pcm16_b64(intro_rx),
        duration_ms=round(intro_dur, 2),
    )

    if _stop_requested():
        yield from _abort_to_idle()
        return

    # ------------------------------------------------------------------
    # 1. Acoustic Handshake (PROBE -> ACK or Human Fallback)
    # ------------------------------------------------------------------
    hs_start_ms = audio_cursor_ms
    yield _transition(ProtocolState.HANDSHAKE_WAIT, "probe_sent")

    pre_pad = _silence(_PRE_TONE_SILENCE_MS, sr)
    post_pad = _silence(_POST_TONE_SILENCE_MS, sr)
    probe_tone = generate_tone(ToneType.PROBE, sample_rate=sr, duration_ms=TONE_DURATION_MS)
    tx_probe = np.concatenate([pre_pad, probe_tone, post_pad])
    rx_probe, probe_stats, probe_dur = _transmit(tx_probe)
    probe_delay_ms = float(probe_stats.get("effective_delay_ms", 0.0))
    probe_onset = min(
        max(0, len(pre_pad) + int(round(probe_delay_ms * sr / 1000.0))),
        max(0, len(rx_probe) - 1),
    )
    probe_det = detector.detect_with_onset(rx_probe, onset_sample=probe_onset, expected=ToneType.PROBE)
    probe_bins = compute_goertzel_snapshot(rx_probe, sample_rate=sr)

    yield _make_event(
        "handshake_probe",
        detected=bool(probe_det.detected),
        latency_ms=round(float(probe_det.latency_ms), 2),
        prominence_db=round(float(probe_det.prominence_db), 2),
        energy_ratio=round(float(probe_det.energy_ratio), 4),
        bins=probe_bins,
        audio_pcm16_b64=encode_pcm16_b64(rx_probe),
        duration_ms=round(probe_dur, 2),
    )

    if _stop_requested():
        yield from _abort_to_idle()
        return

    if peer_is_human:
        wait_s = max(cfg.ack_timeout_ms, 300.0) / 1000.0
        human_tx = generate_synthetic_speech(wait_s, sample_rate=sr, seed=7)
        human_rx, _stats, human_dur = _transmit(human_tx)
        human_bins = compute_goertzel_snapshot(human_rx, sample_rate=sr)
        ack_det = detector.detect_with_onset(human_rx, onset_sample=0, expected=ToneType.ACK)
        detection_latency_ms = float(ack_det.latency_ms) if ack_det.detected else 0.0
        handshake_total_ms = audio_cursor_ms - hs_start_ms
        fallback_to_voice = True
        success = False

        yield _make_event(
            "voice_turn",
            speaker="human",
            text=dialogue["human_reply"],
            audio_pcm16_b64=encode_pcm16_b64(human_rx),
            duration_ms=round(human_dur, 2),
        )
        fsm.trigger_cooldown(time.monotonic())
        yield _make_event(
            "fallback_event",
            reason="ack_timeout_human_peer",
            ack_timeout_ms=cfg.ack_timeout_ms,
            cooldown_s=cfg.cooldown_s,
            bins=human_bins,
            audio_pcm16_b64=encode_pcm16_b64(human_rx),
            duration_ms=round(human_dur, 2),
        )
        yield _transition(ProtocolState.IDLE_VOICE, "ack_timeout_human_fallback")

        outro_tx = generate_synthetic_speech(_VOICE_OUTRO_S, sample_rate=sr, seed=101)
        outro_rx, _stats, outro_dur = _transmit(outro_tx)
        yield _make_event(
            "voice_turn",
            speaker="agent_a",
            text=dialogue["agent_a_fallback"],
            audio_pcm16_b64=encode_pcm16_b64(outro_rx),
            duration_ms=round(outro_dur, 2),
        )
        yield _build_complete_event()
        return

    if not probe_det.detected:
        handshake_total_ms = audio_cursor_ms - hs_start_ms
        fallback_to_voice = True
        success = False
        fsm.trigger_cooldown(time.monotonic())
        yield _make_event(
            "fallback_event",
            reason="probe_not_detected",
            ack_timeout_ms=cfg.ack_timeout_ms,
            cooldown_s=cfg.cooldown_s,
            bins=probe_bins,
            audio_pcm16_b64=encode_pcm16_b64(rx_probe),
            duration_ms=round(probe_dur, 2),
        )
        yield _transition(ProtocolState.IDLE_VOICE, "probe_not_detected")
        yield _build_complete_event()
        return

    audio_cursor_ms += _TURNAROUND_GAP_MS

    # Responder emits ACK dual-tone.
    ack_tone = generate_tone(ToneType.ACK, sample_rate=sr, duration_ms=TONE_DURATION_MS)
    tx_ack = np.concatenate([pre_pad, ack_tone, post_pad])
    rx_ack, ack_stats, ack_dur = _transmit(tx_ack)
    ack_delay_ms = float(ack_stats.get("effective_delay_ms", 0.0))
    ack_onset = min(
        max(0, len(pre_pad) + int(round(ack_delay_ms * sr / 1000.0))),
        max(0, len(rx_ack) - 1),
    )
    ack_det = detector.detect_with_onset(rx_ack, onset_sample=ack_onset, expected=ToneType.ACK)
    ack_bins = compute_goertzel_snapshot(rx_ack, sample_rate=sr)

    if not ack_det.detected:
        handshake_total_ms = audio_cursor_ms - hs_start_ms
        fallback_to_voice = True
        success = False
        yield _make_event(
            "handshake_ack",
            detected=False,
            latency_ms=0.0,
            prominence_db=round(float(ack_det.prominence_db), 2),
            energy_ratio=round(float(ack_det.energy_ratio), 4),
            context_switch_ms=0.0,
            bins=ack_bins,
            audio_pcm16_b64=encode_pcm16_b64(rx_ack),
            duration_ms=round(ack_dur, 2),
        )
        fsm.trigger_cooldown(time.monotonic())
        yield _make_event(
            "fallback_event",
            reason="ack_not_detected",
            ack_timeout_ms=cfg.ack_timeout_ms,
            cooldown_s=cfg.cooldown_s,
            bins=ack_bins,
            audio_pcm16_b64=encode_pcm16_b64(rx_ack),
            duration_ms=round(ack_dur, 2),
        )
        yield _transition(ProtocolState.IDLE_VOICE, "ack_not_detected")
        yield _build_complete_event()
        return

    detection_latency_ms = float(ack_det.latency_ms)

    t_sw0 = time.perf_counter()
    prev_state = fsm.state.value
    fsm.transition(ProtocolState.KEY_EXCHANGE, time_ms=audio_cursor_ms, reason="ack_verified_switch_to_modem")
    init_pub = initiator_crypto.public_key_bytes()
    resp_pub = responder_crypto.public_key_bytes()
    context_switch_ms = (time.perf_counter() - t_sw0) * 1000.0
    handshake_total_ms = audio_cursor_ms - hs_start_ms

    yield _make_event(
        "handshake_ack",
        detected=True,
        latency_ms=round(detection_latency_ms, 2),
        prominence_db=round(float(ack_det.prominence_db), 2),
        energy_ratio=round(float(ack_det.energy_ratio), 4),
        context_switch_ms=round(context_switch_ms, 3),
        bins=ack_bins,
        audio_pcm16_b64=encode_pcm16_b64(rx_ack),
        duration_ms=round(ack_dur, 2),
    )
    yield _make_event(
        "state_change",
        from_state=prev_state,
        to_state=ProtocolState.KEY_EXCHANGE.value,
        reason="ack_verified_switch_to_modem",
    )

    if _stop_requested():
        yield from _abort_to_idle()
        return

    # ------------------------------------------------------------------
    # 2. Mutual X25519 Key Exchange over the Audio Modem
    # ------------------------------------------------------------------
    def _send_raw_frame(
        frame: AHPFrame,
        simulate_drop: bool = False,
    ) -> tuple[AHPFrame | None, int, np.ndarray, float, dict[str, Any]]:
        nonlocal wire_bytes_sent, crc_failures, audio_cursor_ms
        wire = encode_frame(frame)
        wire_bytes_sent += len(wire)
        tx_sig = np.asarray(modem.modulate(wire), dtype=np.float32).reshape(-1)

        if simulate_drop:
            rx_sig = np.zeros(len(tx_sig), dtype=np.float32)
            dur = _samples_to_ms(len(rx_sig), sr)
            audio_cursor_ms += dur + _FRAME_GAP_MS
            crc_failures += 1
            return None, len(wire), rx_sig, dur, {"sync_found": False, "fec_corrected": 0}

        rx_sig, _ch_stats, dur = _transmit(tx_sig)
        audio_cursor_ms += _FRAME_GAP_MS
        rx_bytes, info = modem.demodulate(rx_sig)
        if not info.get("sync_found", False) or info.get("fec_failed", False):
            crc_failures += 1
            return None, len(wire), rx_sig, dur, info
        try:
            decoded = decode_frame(rx_bytes)
        except FrameError:
            crc_failures += 1
            return None, len(wire), rx_sig, dur, info
        return decoded, len(wire), rx_sig, dur, info

    kex_audio_parts: list[np.ndarray] = []
    kex_wire_bytes = 0
    kex_dur_ms = 0.0

    rx_init_pub: bytes | None = None
    for _ in range(cfg.max_retries + 1):
        f_init = AHPFrame(FrameType.KEY_EXCHANGE, seq_num=0, total_seqs=2, payload=init_pub)
        dec, nb, rx_seg, seg_dur, _info = _send_raw_frame(f_init)
        kex_audio_parts.append(rx_seg)
        kex_wire_bytes += nb
        kex_dur_ms += seg_dur
        if (
            dec is not None
            and dec.frame_type == FrameType.KEY_EXCHANGE
            and dec.seq_num == 0
            and len(dec.payload) == PUBLIC_KEY_SIZE
        ):
            rx_init_pub = dec.payload
            break

    rx_resp_pub: bytes | None = None
    if rx_init_pub is not None:
        for _ in range(cfg.max_retries + 1):
            f_resp = AHPFrame(FrameType.KEY_EXCHANGE, seq_num=1, total_seqs=2, payload=resp_pub)
            dec, nb, rx_seg, seg_dur, _info = _send_raw_frame(f_resp)
            kex_audio_parts.append(rx_seg)
            kex_wire_bytes += nb
            kex_dur_ms += seg_dur
            if (
                dec is not None
                and dec.frame_type == FrameType.KEY_EXCHANGE
                and dec.seq_num == 1
                and len(dec.payload) == PUBLIC_KEY_SIZE
            ):
                rx_resp_pub = dec.payload
                break

    kex_ok = rx_init_pub is not None and rx_resp_pub is not None
    kex_audio = np.concatenate(kex_audio_parts) if kex_audio_parts else np.zeros(0, dtype=np.float32)

    if not kex_ok or rx_init_pub is None or rx_resp_pub is None:
        yield _make_event(
            "key_exchange",
            success=False,
            cipher=cfg.cipher,
            initiator_pub_hex=init_pub.hex(),
            responder_pub_hex=resp_pub.hex(),
            session_fingerprint="",
            wire_bytes=kex_wire_bytes,
            audio_pcm16_b64=encode_pcm16_b64(kex_audio),
            duration_ms=round(kex_dur_ms, 2),
        )
        yield _transition(ProtocolState.DISCONNECT_TO_VOICE, "key_exchange_failed")
        yield _transition(ProtocolState.IDLE_VOICE, "voice_restored")
        yield _build_complete_event()
        return

    initiator_crypto.derive_shared_keys(rx_resp_pub, is_initiator=True)
    responder_crypto.derive_shared_keys(rx_init_pub, is_initiator=False)
    fingerprint = hashlib.sha256(rx_init_pub + rx_resp_pub).hexdigest()[:16].upper()

    yield _make_event(
        "key_exchange",
        success=True,
        cipher=cfg.cipher,
        initiator_pub_hex=rx_init_pub.hex(),
        responder_pub_hex=rx_resp_pub.hex(),
        session_fingerprint=fingerprint,
        wire_bytes=kex_wire_bytes,
        audio_pcm16_b64=encode_pcm16_b64(kex_audio),
        duration_ms=round(kex_dur_ms, 2),
    )

    if _stop_requested():
        yield from _abort_to_idle()
        return

    # ------------------------------------------------------------------
    # 3. Encrypted Fragmented DATA_TRANSFER + Live RESUME_REQUEST
    # ------------------------------------------------------------------
    packed, payload_raw_bytes, payload_compressed_bytes = pack_payload(payload, compress=cfg.compress)
    encrypted = initiator_crypto.encrypt(packed, aad=aad)
    payload_encrypted_bytes = len(encrypted)
    data_frames = fragment_payload(encrypted, chunk_size=cfg.chunk_size)
    frames_total = len(data_frames)

    yield _transition(ProtocolState.DATA_TRANSFER, "keys_established")
    transfer_start_ms = audio_cursor_ms

    ever_sent: set[int] = set()
    received_chunks: dict[int, bytes] = {}
    seq_idx = 0
    retries_at_seq = 0
    max_total_steps = frames_total * (cfg.max_retries + 2) + 20
    steps = 0
    transfer_aborted = False

    while seq_idx < frames_total:
        if _stop_requested():
            yield from _abort_to_idle()
            return

        steps += 1
        if steps > max_total_steps or retries_at_seq > cfg.max_retries:
            transfer_aborted = True
            break

        frame = data_frames[seq_idx]
        simulate_drop = False
        if seq_idx in pending_drops:
            pending_drops.remove(seq_idx)
            simulate_drop = True
        elif ctrl.get("drop_next", False):
            ctrl["drop_next"] = False
            simulate_drop = True

        is_retry = seq_idx in ever_sent
        if is_retry:
            frames_retransmitted += 1
        ever_sent.add(seq_idx)
        frames_sent += 1

        decoded, nbytes, rx_seg, seg_dur, info = _send_raw_frame(frame, simulate_drop=simulate_drop)
        frame_ok = (
            decoded is not None
            and decoded.frame_type == FrameType.DATA
            and decoded.seq_num == seq_idx
            and decoded.total_seqs == frames_total
        )

        if simulate_drop:
            status = "dropped"
        elif not frame_ok:
            status = "crc_fail"
        elif is_retry:
            status = "retransmitted"
        else:
            status = "ok"

        yield _make_event(
            "frame_tx",
            seq_num=seq_idx,
            total_seqs=frames_total,
            wire_bytes=nbytes,
            crc32_hex=f"0x{frame.checksum:08X}",
            payload_hex_preview=frame.payload[:8].hex(),
            status=status,
            fec_corrected=int(info.get("fec_corrected", 0)),
            sync_found=bool(info.get("sync_found", False)),
            audio_pcm16_b64=encode_pcm16_b64(rx_seg),
            duration_ms=round(seg_dur, 2),
        )

        if frame_ok and decoded is not None:
            received_chunks[seq_idx] = decoded.payload
            seq_idx += 1
            retries_at_seq = 0
        else:
            retries_at_seq += 1
            resume_requests += 1
            missing_seq = seq_idx

            yield _transition(ProtocolState.RESUME_REQUEST, f"missing_seq_{missing_seq}")
            req_frame = AHPFrame(
                frame_type=FrameType.RESUME_REQUEST,
                seq_num=missing_seq,
                total_seqs=frames_total,
                payload=b"",
            )
            _req_dec, _req_nb, req_rx, req_dur, _req_info = _send_raw_frame(req_frame)
            yield _make_event(
                "resume_request",
                missing_seq=missing_seq,
                total_seqs=frames_total,
                resume_count=resume_requests,
                audio_pcm16_b64=encode_pcm16_b64(req_rx),
                duration_ms=round(req_dur, 2),
            )
            yield _transition(ProtocolState.DATA_TRANSFER, f"resume_from_{missing_seq}")

    transfer_audio_ms = audio_cursor_ms - transfer_start_ms

    recovered: dict[str, Any] | None = None
    exact_match = False
    if not transfer_aborted and len(received_chunks) == frames_total:
        reassembled = b"".join(received_chunks[i] for i in range(frames_total))
        try:
            decrypted = responder_crypto.decrypt(reassembled, aad=aad)
            aead_verified = True
            recovered = unpack_payload(decrypted, compressed=cfg.compress)
            exact_match = recovered == payload
            success = exact_match
        except (InvalidTag, ValueError):
            aead_verified = False
            recovered = None
            exact_match = False
            success = False

    yield _make_event(
        "payload_decrypted",
        aead_verified=aead_verified,
        exact_match=exact_match,
        payload_raw_bytes=payload_raw_bytes,
        payload_compressed_bytes=payload_compressed_bytes,
        payload_encrypted_bytes=payload_encrypted_bytes,
        recovered_payload=recovered,
    )

    if _stop_requested():
        yield from _abort_to_idle()
        return

    # ------------------------------------------------------------------
    # 4. Clean Teardown (EOF -> EOF_ACK -> DISCONNECT_TO_VOICE -> IDLE_VOICE)
    # ------------------------------------------------------------------
    eof_frame = AHPFrame(FrameType.EOF, seq_num=frames_total, total_seqs=frames_total, payload=b"")
    _d1, _b1, eof_rx, eof_dur, _i1 = _send_raw_frame(eof_frame)
    eof_ack = AHPFrame(FrameType.EOF_ACK, seq_num=frames_total, total_seqs=frames_total, payload=b"")
    _d2, _b2, eack_rx, eack_dur, _i2 = _send_raw_frame(eof_ack)
    td_audio = np.concatenate([eof_rx, eack_rx])

    t_disc0 = time.perf_counter()
    prev_state = fsm.state.value
    fsm.transition(ProtocolState.DISCONNECT_TO_VOICE, time_ms=audio_cursor_ms, reason="eof_exchange_complete")
    received_chunks.clear()
    fsm.transition(ProtocolState.IDLE_VOICE, time_ms=audio_cursor_ms, reason="voice_pipeline_restored")
    disconnect_ms = (time.perf_counter() - t_disc0) * 1000.0

    yield _make_event(
        "teardown",
        disconnect_ms=round(disconnect_ms, 3),
        audio_pcm16_b64=encode_pcm16_b64(td_audio),
        duration_ms=round(eof_dur + eack_dur, 2),
    )
    yield _make_event(
        "state_change",
        from_state=prev_state,
        to_state=ProtocolState.DISCONNECT_TO_VOICE.value,
        reason="eof_exchange_complete",
    )
    yield _make_event(
        "state_change",
        from_state=ProtocolState.DISCONNECT_TO_VOICE.value,
        to_state=ProtocolState.IDLE_VOICE.value,
        reason="voice_pipeline_restored",
    )

    outro_tx = generate_synthetic_speech(_VOICE_OUTRO_S, sample_rate=sr, seed=99)
    outro_rx, _stats, outro_dur = _transmit(outro_tx)
    yield _make_event(
        "voice_turn",
        speaker="agent_b",
        text=dialogue["agent_b_outro"],
        audio_pcm16_b64=encode_pcm16_b64(outro_rx),
        duration_ms=round(outro_dur, 2),
    )

    yield _build_complete_event()
