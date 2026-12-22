"""Event-driven loopback. Sender and receiver share neither decoded data nor retry state."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import numpy as np

from ahp.channel.impairments import TelephonyChannel
from ahp.config import AHPConfig
from ahp.endpoint import Endpoint
from ahp.protocol import AHPStateMachine
from ahp.speech_sim import generate_synthetic_speech
from ahp.types import ProtocolState as S, SessionMetrics


def simulate(
    payload,
    channel,
    config=None,
    *,
    human=False,
    voice=False,
    control=None,
    restart=False,
    receiver_config=None,
) -> Iterator[dict]:
    """Route PCM and scheduler events. Metadata is only used for logging/injection."""
    cfg = config or AHPConfig()
    sr = cfg.sample_rate
    a = Endpoint(True, cfg, restart=restart)
    b = Endpoint(False, receiver_config or cfg)
    if b.cfg.sample_rate != sr:
        raise ValueError("Loopback endpoints must use the same local sample rate")
    ctrl = {} if control is None else control
    drops = set(ctrl.get("drop_indices") or ())
    mute = set(ctrl.get("mute") or ())
    once = set(ctrl.get("mute_once") or ())
    trace = AHPStateMachine(cfg.ack_timeout_ms, cfg.cooldown_s)
    now = 0.0
    sent = wire = requests = acks = invalid = ctl_failed = robust = 0
    seen = set()
    handshake = 0.0
    data_start = transfer = None
    delivery_logged = False

    def event(tag, **fields):
        return dict(type=tag, t_ms=round(now, 3), state=trace.state.value, **fields)

    def state(new, why):
        old = trace.state
        trace.transition(new, now, why)
        return event("state_change", from_state=old.value, to_state=new.value, reason=why)

    def sound(tag, pcm, **fields):
        nonlocal now
        duration = len(pcm) * 1000 / sr
        now += duration
        return event(tag, pcm=pcm, duration_ms=duration, **fields)

    def silence(ms):
        return sound("pause", np.zeros(max(0, round(ms * sr / 1000)), dtype=np.float32))

    def speech(speaker, duration, seed):
        tx = generate_synthetic_speech(duration, sample_rate=sr, seed=seed)
        return sound("voice_turn", channel.transmit(tx, sample_rate=sr)[0], speaker=speaker)

    if voice and not ctrl.get("stop_requested"):
        yield speech("agent_a", 0.8, 42)
        yield silence(150)
    start = now
    yield state(S.HANDSHAKE_WAIT, "probe")
    origin, burst = a, a.start(payload, now)
    while a.phase not in ("closed", "failed", "fallback") and not ctrl.get("stop_requested"):
        if burst is None:
            # Only a local timer can make progress in silence.
            timers = [(t, ep) for ep in (a, b) for t in (ep.deadline, ep.nack_at) if t is not None]
            if not timers:
                break
            due, origin = min(timers, key=lambda x: x[0])
            if due > now:
                yield silence(due - now)
                now = max(now, due)
            burst = origin.tick(now)
            continue
        target = b if origin is a else a
        kind, frame = burst.kind, burst.frame
        seq = frame.seq_num if frame else -1
        duplicate = kind == "DATA" and seq in seen
        dropped = kind in mute or kind in once
        once.discard(kind)
        if kind == "DATA":
            dropped |= seq in drops or bool(ctrl.get("drop_next"))
            ctrl["drop_next"] = False
            drops.discard(seq)
            sent += 1
            seen.add(seq)
            robust += int(duplicate and burst.mode == "mfsk" and a.modem.name != "mfsk")
            if trace.state == S.RESUME_REQUEST:
                yield state(S.DATA_TRANSFER, "retransmit")
        if kind == "RESUME_REQUEST":
            requests += 1
            if trace.state == S.DATA_TRANSFER:
                yield state(S.RESUME_REQUEST, "receiver_timeout")
        if kind == "ACK":
            acks += 1
        wire += len(burst.wire)
        rx = np.zeros_like(burst.pcm) if dropped else channel.transmit(burst.pcm, sample_rate=sr)[0]
        end = now + len(rx) * 1000 / sr
        late = target.deadline is not None and end > target.deadline
        if human and kind == "PROBE":
            nxt = None
            target.last_valid = False
        elif late:
            nxt = target.tick(end)
            target.last_valid = False
        else:
            nxt = target.receive(rx, end)
        valid = target.last_valid
        if frame and not valid:
            invalid += 1
            ctl_failed += int(kind != "DATA")
        meta = dict(wire_bytes=len(burst.wire), kind=kind, received=valid, mode=burst.mode)
        if kind in ("PROBE", "TONE_ACK"):
            d = target.last_detection
            yield sound(
                "handshake_probe" if kind == "PROBE" else "handshake_ack",
                rx,
                detected=valid,
                latency_ms=d.latency_ms if d else 0,
                prominence_db=d.prominence_db if d else 0,
                energy_ratio=d.energy_ratio if d else 0,
                context_switch_ms=a.switch_ms,
                **meta,
            )
            if human:
                yield speech("human", cfg.ack_timeout_ms / 1000, 7)
            if kind == "TONE_ACK" and valid:
                handshake = now - start
                yield state(S.KEY_EXCHANGE, "ack_received")
        elif kind == "KEY_EXCHANGE":
            yield sound(
                "key_exchange" if origin is b else "control",
                rx,
                success=valid,
                cipher=cfg.cipher,
                initiator_pub_hex=a.crypto.public_key_bytes().hex(),
                responder_pub_hex=b.crypto.public_key_bytes().hex(),
                session_fingerprint=a.aad[5:13].hex(),
                **meta,
            )
            if a.phase == "data":
                data_start = now
                yield state(S.DATA_TRANSFER, "parameters_selected")
        elif kind == "DATA":
            status = (
                "dropped"
                if dropped
                else "crc_fail"
                if not valid
                else "retransmitted"
                if duplicate
                else "ok"
            )
            yield sound(
                "frame_tx",
                rx,
                seq_num=seq,
                total_seqs=frame.total_seqs,
                crc32_hex="0x" + burst.wire[8:12].hex(),
                status=status,
                payload_hex_preview=frame.payload[:8].hex(),
                fec_corrected=target.decode_info.get("fec_corrected", 0),
                sync_found=target.decode_info.get("sync_found", False),
                **meta,
            )
        elif kind == "RESUME_REQUEST":
            yield sound(
                "resume_request",
                rx,
                missing_seq=seq,
                total_seqs=frame.total_seqs,
                resume_count=requests,
                **meta,
            )
        else:
            yield sound("control", rx, seq_num=seq, **meta)
        if a.phase == "closing" and transfer is None and data_start is not None:
            transfer = now - data_start
        if b.verified and not delivery_logged:
            delivery_logged = True
            yield event(
                "payload_decrypted",
                recovered_payload=b.record,
                aead_verified=True,
                exact_match=b.record == payload,
                payload_raw_bytes=a.raw_len,
                payload_compressed_bytes=len(a.packed),
                payload_encrypted_bytes=len(a.packed) + 28,
            )
        if nxt is not None:
            gap = 30 if kind == "PROBE" else 12
            yield silence(gap)
            # Charge our own turn-around to our local transmit deadline.
            if target.deadline is not None:
                target.deadline += gap
            if target.nack_at is not None:
                target.nack_at += gap
        origin, burst = target, nxt

    if trace.state == S.HANDSHAKE_WAIT:
        handshake = now - start
        if a.phase == "fallback":
            yield event(
                "fallback_event",
                reason="ack_timeout",
                ack_timeout_ms=cfg.ack_timeout_ms,
                cooldown_s=cfg.cooldown_s,
            )
    started = time.perf_counter()
    if trace.state != S.HANDSHAKE_WAIT:
        disconnect = state(S.DISCONNECT_TO_VOICE, "confirmed" if a.confirmed else "abort")
    else:
        disconnect = None
    idle = state(S.IDLE_VOICE, "voice_restored")
    elapsed = (time.perf_counter() - started) * 1000
    if disconnect:
        yield disconnect
        yield event("teardown", disconnect_ms=elapsed, confirmed=a.confirmed)
    yield idle
    interrupted = ctrl.get("stop_requested", False)
    if voice and not interrupted:
        yield silence(150)
        yield speech("agent_b" if a.confirmed else "agent_a", 0.8, 99)
    ok = a.confirmed and b.verified and b.record == payload
    outcome = (
        "confirmed"
        if ok
        else "unconfirmed"
        if b.verified
        else "stopped"
        if interrupted
        else "fallback"
        if a.phase == "fallback"
        else "failed"
    )
    metrics = SessionMetrics(
        success=ok,
        delivered=b.verified,
        confirmed=a.confirmed,
        outcome=outcome,
        fallback_to_voice=a.phase == "fallback",
        codec_name=channel.codec.name if channel.codec else "pcm",
        phy_name=a.modem.name,
        cipher_name=cfg.cipher,
        compressed=a.compressed,
        payload_raw_bytes=a.raw_len,
        payload_compressed_bytes=len(a.packed),
        payload_encrypted_bytes=len(a.packed) + 28 if a.frames else 0,
        wire_bytes_sent=wire,
        detection_latency_ms=a.last_detection.latency_ms if a.last_detection else 0,
        context_switch_ms=a.switch_ms,
        handshake_total_ms=handshake,
        data_start_ms=data_start,
        transfer_audio_ms=transfer
        if transfer is not None
        else (now - data_start if data_start else 0),
        disconnect_ms=elapsed,
        total_audio_ms=now,
        frames_total=len(a.frames),
        frames_sent=sent,
        frames_retransmitted=sent - len(seen),
        resume_requests=requests,
        ack_frames=acks,
        timeout_retries=a.timeouts,
        control_failures=ctl_failed,
        robust_retries=robust,
        crc_failures=invalid,
        aead_verified=b.verified,
        state_timeline=trace.state_timeline,
    )
    yield event("session_complete", metrics=metrics, recovered=b.record)


def run_ahp_session(
    payload: dict[str, Any],
    channel: TelephonyChannel,
    config: AHPConfig | None = None,
    peer_is_human: bool = False,
    drop_frame_indices: set[int] | None = None,
    record_audio: bool = False,
    restart_on_loss: bool = False,
    *,
    mute: set[str] | None = None,
    mute_once: set[str] | None = None,
    receiver_config: AHPConfig | None = None,
) -> tuple[dict | None, SessionMetrics, np.ndarray | None]:
    """Recovered data can exist without confirmation. Check metrics.confirmed."""
    control = dict(drop_indices=drop_frame_indices, mute=mute, mute_once=mute_once)
    audio = []
    for evt in simulate(
        payload,
        channel,
        config,
        human=peer_is_human,
        voice=record_audio,
        control=control,
        restart=restart_on_loss,
        receiver_config=receiver_config,
    ):
        if record_audio and "pcm" in evt:
            audio.append(evt["pcm"])
    return evt["recovered"], evt["metrics"], np.concatenate(audio) if audio else None
