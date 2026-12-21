"""Two-agent audio-level AHP session runner.

Executes a genuine end-to-end exchange between an initiator (Agent A) and a
responder (Agent B, or a simulated human peer) entirely over ``float32`` PCM
waveforms passed through a :class:`TelephonyChannel`.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from cryptography.exceptions import InvalidTag

from ahp.channel.impairments import TelephonyChannel
from ahp.config import AHPConfig, TONE_DURATION_MS
from ahp.crypto import AHPCryptoSession, PUBLIC_KEY_SIZE, pack_payload, unpack_payload
from ahp.framing import FrameError, decode_frame, encode_frame, fragment_payload
from ahp.handshake import GoertzelDetector, generate_tone
from ahp.phy import create_modem
from ahp.protocol import AHPStateMachine
from ahp.speech_sim import generate_synthetic_speech
from ahp.types import AHPFrame, FrameType, ProtocolState, SessionMetrics, ToneType

_PRE_TONE_SILENCE_MS = 40.0
_POST_TONE_SILENCE_MS = 40.0
_TURNAROUND_GAP_MS = 30.0
_FRAME_GAP_MS = 12.0
_VOICE_INTRO_S = 0.8
_VOICE_OUTRO_S = 0.8
_VOICE_PAUSE_S = 0.15


def _silence(duration_ms: float, sample_rate: int) -> np.ndarray:
    n = max(0, int(round(sample_rate * duration_ms / 1000.0)))
    return np.zeros(n, dtype=np.float32)


def _samples_to_ms(num_samples: int, sample_rate: int) -> float:
    return (num_samples / float(sample_rate)) * 1000.0


def _ensure_float32_1d(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    return arr


def run_ahp_session(
    payload: dict[str, Any],
    channel: TelephonyChannel,
    config: AHPConfig | None = None,
    peer_is_human: bool = False,
    drop_frame_indices: set[int] | None = None,
    record_audio: bool = False,
    restart_on_loss: bool = False,
) -> tuple[dict[str, Any] | None, SessionMetrics, np.ndarray | None]:
    """Run a complete two-agent AHP session over ``channel``.

    Args:
        payload: Structured JSON/CBOR-serializable dictionary to transmit.
        channel: Configured :class:`TelephonyChannel` (codec, SNR, bandpass, loss).
        config: Protocol configuration (defaults to :class:`AHPConfig`).
        peer_is_human: When True, simulate a non-AHP human peer that speaks
            instead of emitting the ACK dual-tone, triggering clean fallback.
        drop_frame_indices: Optional set of DATA frame sequence indices to drop
            **once** on their first transmission to deterministically exercise
            ``RESUME_REQUEST`` recovery.
        record_audio: When True, include synthetic voice intro/outro and return
            the concatenated ``float32`` call waveform.
        restart_on_loss: When True, restart transmission from ``seq_num=0`` on
            frame loss instead of selectively resuming from the missing index
            (used as the naive baseline in ARQ benchmarks).

    Returns:
        Tuple of ``(recovered_payload, metrics, recorded_audio)``.
    """
    cfg = config if config is not None else AHPConfig()
    sr = cfg.sample_rate
    fsm = AHPStateMachine(
        ack_timeout_ms=cfg.ack_timeout_ms,
        cooldown_s=cfg.cooldown_s,
    )
    detector = GoertzelDetector(cfg)
    modem = create_modem(
        cfg.phy_mode,
        sample_rate=sr,
        use_fec=cfg.use_fec,
        fec_nsym=cfg.fec_nsym,
    )

    initiator_crypto = AHPCryptoSession(cipher=cfg.cipher)
    responder_crypto = AHPCryptoSession(cipher=cfg.cipher)

    codec_name = channel.codec.name if channel.codec is not None else "pcm"
    aad = f"AHP-v1|{cfg.cipher}|{cfg.phy_mode}".encode("ascii")

    audio_chunks: list[np.ndarray] = []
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

    def _record_segment(seg: np.ndarray) -> float:
        nonlocal audio_cursor_ms
        s = _ensure_float32_1d(seg)
        dur = _samples_to_ms(len(s), sr)
        if record_audio and len(s) > 0:
            audio_chunks.append(s)
        audio_cursor_ms += dur
        return dur

    def _transmit_segment(tx_audio: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        rx_audio, stats = channel.transmit(_ensure_float32_1d(tx_audio), sample_rate=sr)
        rx_audio = _ensure_float32_1d(rx_audio)
        _record_segment(rx_audio)
        return rx_audio, stats

    def _send_frame(
        frame: AHPFrame,
        simulate_drop: bool = False,
        gap_ms: float = _FRAME_GAP_MS,
    ) -> tuple[AHPFrame | None, int, dict[str, Any]]:
        nonlocal wire_bytes_sent, crc_failures
        wire = encode_frame(frame)
        wire_bytes_sent += len(wire)
        tx_sig = _ensure_float32_1d(modem.modulate(wire))

        if simulate_drop:
            # Record a silence gap matching the dropped burst so the spectrogram
            # faithfully displays the transient loss event.
            dropped_seg = np.zeros(len(tx_sig), dtype=np.float32)
            _record_segment(dropped_seg)
            if gap_ms > 0:
                _record_segment(_silence(gap_ms, sr))
            crc_failures += 1
            return None, len(wire), {"sync_found": False, "dropped_injected": True}

        rx_sig, _ch_stats = _transmit_segment(tx_sig)
        if gap_ms > 0:
            _record_segment(_silence(gap_ms, sr))

        rx_bytes, demod_info = modem.demodulate(rx_sig)
        if not demod_info.get("sync_found", False) or demod_info.get(
            "fec_failed", False
        ):
            crc_failures += 1
            return None, len(wire), demod_info

        try:
            decoded = decode_frame(rx_bytes)
        except FrameError:
            crc_failures += 1
            return None, len(wire), demod_info

        return decoded, len(wire), demod_info

    def _build_metrics() -> SessionMetrics:
        return SessionMetrics(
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

    def _finalize_audio() -> np.ndarray | None:
        if not record_audio:
            return None
        if not audio_chunks:
            return np.zeros(0, dtype=np.float32)
        return np.clip(np.concatenate(audio_chunks), -1.0, 1.0).astype(
            np.float32, copy=False
        )

    def _append_voice_outro(seed: int = 99) -> None:
        if not record_audio:
            return
        _record_segment(_silence(_VOICE_PAUSE_S * 1000.0, sr))
        outro = generate_synthetic_speech(_VOICE_OUTRO_S, sample_rate=sr, seed=seed)
        _transmit_segment(outro)

    # ------------------------------------------------------------------
    # Phase 0: Optional synthetic voice intro (IDLE_VOICE)
    # ------------------------------------------------------------------
    if record_audio:
        intro = generate_synthetic_speech(_VOICE_INTRO_S, sample_rate=sr, seed=42)
        _transmit_segment(intro)
        _record_segment(_silence(_VOICE_PAUSE_S * 1000.0, sr))

    # ------------------------------------------------------------------
    # Phase 1: Acoustic Dual-Tone Handshake (PROBE -> ACK)
    # ------------------------------------------------------------------
    hs_start_ms = audio_cursor_ms
    fsm.transition(
        ProtocolState.HANDSHAKE_WAIT,
        time_ms=audio_cursor_ms,
        reason="probe_sent",
    )

    pre_pad = _silence(_PRE_TONE_SILENCE_MS, sr)
    post_pad = _silence(_POST_TONE_SILENCE_MS, sr)
    probe_tone = generate_tone(
        ToneType.PROBE, sample_rate=sr, duration_ms=TONE_DURATION_MS
    )
    tx_probe = np.concatenate([pre_pad, probe_tone, post_pad])
    rx_probe, probe_stats = _transmit_segment(tx_probe)
    probe_delay_ms = float(probe_stats.get("effective_delay_ms", 0.0))
    probe_onset = min(
        max(0, len(pre_pad) + int(round(probe_delay_ms * sr / 1000.0))),
        max(0, len(rx_probe) - 1),
    )

    if peer_is_human:
        # Human responds with natural speech spanning at least ack_timeout_ms.
        wait_s = max(cfg.ack_timeout_ms, 200.0) / 1000.0
        human_speech = generate_synthetic_speech(wait_s, sample_rate=sr, seed=7)
        rx_human, _ = _transmit_segment(human_speech)
        ack_det = detector.detect_with_onset(
            rx_human, onset_sample=0, expected=ToneType.ACK
        )
        detection_latency_ms = float(ack_det.latency_ms) if ack_det.detected else 0.0
        handshake_total_ms = audio_cursor_ms - hs_start_ms

        fallback_to_voice = True
        success = False
        fsm.trigger_cooldown(time.monotonic())
        fsm.transition(
            ProtocolState.IDLE_VOICE,
            time_ms=audio_cursor_ms,
            reason="ack_timeout_human_fallback",
        )
        _append_voice_outro(seed=101)
        return None, _build_metrics(), _finalize_audio()

    # AI peer detects PROBE.
    probe_det = detector.detect_with_onset(
        rx_probe, onset_sample=probe_onset, expected=ToneType.PROBE
    )
    if not probe_det.detected:
        # Fallback if PROBE itself was masked by extreme noise/codec loss.
        handshake_total_ms = audio_cursor_ms - hs_start_ms
        fallback_to_voice = True
        success = False
        fsm.trigger_cooldown(time.monotonic())
        fsm.transition(
            ProtocolState.IDLE_VOICE,
            time_ms=audio_cursor_ms,
            reason="probe_not_detected",
        )
        _append_voice_outro(seed=102)
        return None, _build_metrics(), _finalize_audio()

    _record_segment(_silence(_TURNAROUND_GAP_MS, sr))

    # Responder emits ACK dual-tone.
    ack_tone = generate_tone(
        ToneType.ACK, sample_rate=sr, duration_ms=TONE_DURATION_MS
    )
    tx_ack = np.concatenate([pre_pad, ack_tone, post_pad])
    rx_ack, ack_stats = _transmit_segment(tx_ack)
    ack_delay_ms = float(ack_stats.get("effective_delay_ms", 0.0))
    ack_onset = min(
        max(0, len(pre_pad) + int(round(ack_delay_ms * sr / 1000.0))),
        max(0, len(rx_ack) - 1),
    )

    ack_det = detector.detect_with_onset(
        rx_ack, onset_sample=ack_onset, expected=ToneType.ACK
    )
    if not ack_det.detected:
        handshake_total_ms = audio_cursor_ms - hs_start_ms
        fallback_to_voice = True
        success = False
        fsm.trigger_cooldown(time.monotonic())
        fsm.transition(
            ProtocolState.IDLE_VOICE,
            time_ms=audio_cursor_ms,
            reason="ack_not_detected",
        )
        _append_voice_outro(seed=103)
        return None, _build_metrics(), _finalize_audio()

    detection_latency_ms = float(ack_det.latency_ms)

    # Measure execution context switch (muting voice pipeline -> modem/crypto).
    t_switch_start = time.perf_counter()
    fsm.transition(
        ProtocolState.KEY_EXCHANGE,
        time_ms=audio_cursor_ms,
        reason="ack_verified_switch_to_modem",
    )
    init_pub = initiator_crypto.public_key_bytes()
    resp_pub = responder_crypto.public_key_bytes()
    t_switch_end = time.perf_counter()
    context_switch_ms = (t_switch_end - t_switch_start) * 1000.0
    handshake_total_ms = audio_cursor_ms - hs_start_ms

    # ------------------------------------------------------------------
    # Phase 2: Mutual X25519 Key Exchange over the Audio Modem
    # ------------------------------------------------------------------
    rx_init_pub: bytes | None = None
    for _ in range(cfg.max_retries + 1):
        frame = AHPFrame(
            frame_type=FrameType.KEY_EXCHANGE,
            seq_num=0,
            total_seqs=2,
            payload=init_pub,
        )
        decoded, _nbytes, _info = _send_frame(frame)
        if (
            decoded is not None
            and decoded.frame_type == FrameType.KEY_EXCHANGE
            and decoded.seq_num == 0
            and len(decoded.payload) == PUBLIC_KEY_SIZE
        ):
            rx_init_pub = decoded.payload
            break

    rx_resp_pub: bytes | None = None
    if rx_init_pub is not None:
        for _ in range(cfg.max_retries + 1):
            frame = AHPFrame(
                frame_type=FrameType.KEY_EXCHANGE,
                seq_num=1,
                total_seqs=2,
                payload=resp_pub,
            )
            decoded, _nbytes, _info = _send_frame(frame)
            if (
                decoded is not None
                and decoded.frame_type == FrameType.KEY_EXCHANGE
                and decoded.seq_num == 1
                and len(decoded.payload) == PUBLIC_KEY_SIZE
            ):
                rx_resp_pub = decoded.payload
                break

    if rx_init_pub is None or rx_resp_pub is None:
        fsm.transition(
            ProtocolState.DISCONNECT_TO_VOICE,
            time_ms=audio_cursor_ms,
            reason="key_exchange_failed",
        )
        fsm.transition(
            ProtocolState.IDLE_VOICE,
            time_ms=audio_cursor_ms,
            reason="voice_restored",
        )
        _append_voice_outro(seed=104)
        return None, _build_metrics(), _finalize_audio()

    initiator_crypto.derive_shared_keys(rx_resp_pub, is_initiator=True)
    responder_crypto.derive_shared_keys(rx_init_pub, is_initiator=False)

    # ------------------------------------------------------------------
    # Phase 3: Encrypted Fragmented DATA_TRANSFER + RESUME_REQUEST
    # ------------------------------------------------------------------
    packed, payload_raw_bytes, payload_compressed_bytes = pack_payload(
        payload, compress=cfg.compress
    )
    encrypted = initiator_crypto.encrypt(packed, aad=aad)
    payload_encrypted_bytes = len(encrypted)

    data_frames = fragment_payload(encrypted, chunk_size=cfg.chunk_size)
    frames_total = len(data_frames)

    fsm.transition(
        ProtocolState.DATA_TRANSFER,
        time_ms=audio_cursor_ms,
        reason="keys_established",
    )
    transfer_start_ms = audio_cursor_ms

    pending_drops = set(drop_frame_indices) if drop_frame_indices else set()
    ever_sent: set[int] = set()
    received_chunks: dict[int, bytes] = {}

    seq_idx = 0
    retries_at_seq = 0
    max_total_steps = frames_total * (cfg.max_retries + 2) + 20
    steps = 0
    transfer_aborted = False

    while seq_idx < frames_total:
        steps += 1
        if steps > max_total_steps or retries_at_seq > cfg.max_retries:
            transfer_aborted = True
            break

        frame = data_frames[seq_idx]
        simulate_drop = seq_idx in pending_drops
        if simulate_drop:
            pending_drops.remove(seq_idx)

        if seq_idx in ever_sent:
            frames_retransmitted += 1
        ever_sent.add(seq_idx)
        frames_sent += 1

        decoded, _nbytes, _info = _send_frame(frame, simulate_drop=simulate_drop)
        frame_ok = (
            decoded is not None
            and decoded.frame_type == FrameType.DATA
            and decoded.seq_num == seq_idx
            and decoded.total_seqs == frames_total
        )

        if frame_ok and decoded is not None:
            received_chunks[seq_idx] = decoded.payload
            seq_idx += 1
            retries_at_seq = 0
        else:
            retries_at_seq += 1
            resume_requests += 1
            missing_seq = seq_idx

            fsm.transition(
                ProtocolState.RESUME_REQUEST,
                time_ms=audio_cursor_ms,
                reason=f"missing_seq_{missing_seq}",
            )
            req_frame = AHPFrame(
                frame_type=FrameType.RESUME_REQUEST,
                seq_num=missing_seq,
                total_seqs=frames_total,
                payload=b"",
            )
            _req_decoded, _req_bytes, _req_info = _send_frame(req_frame)

            if restart_on_loss:
                seq_idx = 0
                retries_at_seq = 0
                resume_reason = "restart_from_0"
            else:
                seq_idx = missing_seq
                resume_reason = f"resume_from_{missing_seq}"

            fsm.transition(
                ProtocolState.DATA_TRANSFER,
                time_ms=audio_cursor_ms,
                reason=resume_reason,
            )

    transfer_audio_ms = audio_cursor_ms - transfer_start_ms

    recovered: dict[str, Any] | None = None
    if not transfer_aborted and len(received_chunks) == frames_total:
        reassembled = b"".join(received_chunks[i] for i in range(frames_total))
        try:
            decrypted = responder_crypto.decrypt(reassembled, aad=aad)
            aead_verified = True
            recovered = unpack_payload(decrypted, compressed=cfg.compress)
            success = True
        except (InvalidTag, ValueError):
            aead_verified = False
            recovered = None
            success = False

    # ------------------------------------------------------------------
    # Phase 4: Clean Teardown (EOF -> EOF_ACK -> DISCONNECT_TO_VOICE)
    # ------------------------------------------------------------------
    eof_frame = AHPFrame(
        frame_type=FrameType.EOF,
        seq_num=frames_total,
        total_seqs=frames_total,
        payload=b"",
    )
    _send_frame(eof_frame, gap_ms=_FRAME_GAP_MS)

    eof_ack_frame = AHPFrame(
        frame_type=FrameType.EOF_ACK,
        seq_num=frames_total,
        total_seqs=frames_total,
        payload=b"",
    )
    _send_frame(eof_ack_frame, gap_ms=_FRAME_GAP_MS)

    t_disc_start = time.perf_counter()
    fsm.transition(
        ProtocolState.DISCONNECT_TO_VOICE,
        time_ms=audio_cursor_ms,
        reason="eof_exchange_complete",
    )
    received_chunks.clear()
    fsm.transition(
        ProtocolState.IDLE_VOICE,
        time_ms=audio_cursor_ms,
        reason="voice_pipeline_restored",
    )
    t_disc_end = time.perf_counter()
    disconnect_ms = (t_disc_end - t_disc_start) * 1000.0

    _append_voice_outro(seed=99)

    return recovered, _build_metrics(), _finalize_audio()
