"""FastAPI backend for the AHP Phase 2 Live 2-Agent Studio.

Serves the 100% offline vanilla HTML/CSS/JS frontend, exposes REST endpoints
for health, configuration, and benchmark artifacts, and streams real-time
AHP acoustic sessions over WebSocket (``/ws/call``).
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ahp.channel import TelephonyChannel, create_codec
from ahp.config import AHPConfig, SAMPLE_RATE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
SUMMARY_PATH = RESULTS_DIR / "summary.json"

CODEC_CATALOG: list[dict[str, str]] = [
    {
        "id": "pcm",
        "label": "PCM 16-bit (Clean)",
        "recommended_phy": "ofdm_dqpsk",
        "note": "Uncompressed 16 kHz reference; supports all PHY modes up to D-OFDM DQPSK.",
    },
    {
        "id": "g711_ulaw",
        "label": "G.711 μ-law (PSTN)",
        "recommended_phy": "ofdm_dqpsk",
        "note": "8 kHz North America/Japan PSTN companding; D-OFDM DQPSK achieves 0% PER.",
    },
    {
        "id": "g711_alaw",
        "label": "G.711 A-law (PSTN)",
        "recommended_phy": "ofdm_dqpsk",
        "note": "8 kHz Europe/ITU PSTN companding; D-OFDM DQPSK achieves 0% PER.",
    },
    {
        "id": "opus_16k",
        "label": "Opus 16 kbps (VoIP)",
        "recommended_phy": "mfsk_fast",
        "note": "Low-bitrate VoIP; non-coherent MFSK is most resilient to aggressive coding.",
    },
    {
        "id": "opus_24k",
        "label": "Opus 24 kbps (VoIP)",
        "recommended_phy": "ofdm_dbpsk",
        "note": "Balanced VoIP wideband; D-OFDM DBPSK achieves 0% PER at 20 dB SNR.",
    },
    {
        "id": "opus_32k",
        "label": "Opus 32 kbps (HD VoIP)",
        "recommended_phy": "ofdm_dqpsk",
        "note": "High-quality VoIP; unlocks D-OFDM DQPSK with RS FEC.",
    },
    {
        "id": "amrwb_12.65k",
        "label": "AMR-WB 12.65k (VoLTE HD-Voice)",
        "recommended_phy": "mfsk",
        "note": "VoLTE default ACELP mode; use 16-FSK or 2-Band 8-FSK (phase distortion breaks OFDM).",
    },
    {
        "id": "amrwb_15.85k",
        "label": "AMR-WB 15.85k (VoLTE Mid)",
        "recommended_phy": "ofdm_dbpsk",
        "note": "Mid-rate VoLTE HD-Voice; unlocks D-OFDM DBPSK with RS FEC.",
    },
    {
        "id": "amrwb_23.85k",
        "label": "AMR-WB 23.85k (VoLTE High)",
        "recommended_phy": "ofdm_dqpsk",
        "note": "Top-rate VoLTE HD-Voice; unlocks D-OFDM DQPSK with RS FEC.",
    },
]

PHY_MODES: list[dict[str, str]] = [
    {"id": "mfsk", "label": "16-FSK Robust"},
    {"id": "mfsk_fast", "label": "2-Band 8-FSK"},
    {"id": "ofdm_dbpsk", "label": "D-OFDM DBPSK"},
    {"id": "ofdm_dqpsk", "label": "D-OFDM DQPSK"},
]

CIPHERS: list[dict[str, str]] = [
    {"id": "chacha20", "label": "ChaCha20-Poly1305"},
    {"id": "aesgcm", "label": "AES-256-GCM"},
]

VALID_CODEC_IDS = {c["id"] for c in CODEC_CATALOG}
VALID_PHY_IDS = {p["id"] for p in PHY_MODES}
VALID_CIPHER_IDS = {c["id"] for c in CIPHERS}

FIGURE_META: dict[str, dict[str, str]] = {
    "fig1_handshake_roc_latency": {
        "title": "Figure 1 — Handshake Detection ROC & Latency",
        "caption": "Goertzel dual-tone detection TPR, false-positive rate, and < 50 ms onset latency across telephony codecs.",
    },
    "fig2_phy_codec_comparison": {
        "title": "Figure 2 — PHY × Codec Goodput & PER",
        "caption": "Non-coherent MFSK vs. differential OFDM performance with/without Reed-Solomon FEC across PSTN, VoIP, and VoLTE AMR-WB.",
    },
    "fig3_arq_resume_vs_restart": {
        "title": "Figure 3 — ARQ RESUME_REQUEST vs. Restart-from-0",
        "caption": "Wire-byte, airtime, and retransmission savings from stateful sequence resumption under packet loss.",
    },
    "fig4_e2e_ahp_vs_voice": {
        "title": "Figure 4 — End-to-End Transfer: AHP vs. Voice AI",
        "caption": "Measured AHP transfer time (incl. handshake, X25519, AEAD, teardown) compared against analytical 150 WPM spoken Voice AI.",
    },
    "fig5_call_spectrogram": {
        "title": "Figure 5 — Complete Annotated Call Spectrogram",
        "caption": "Time-frequency view (0–4000 Hz) of a live AHP call: voice intro, Probe/ACK, X25519, MFSK frames, drop + RESUME, voice outro.",
    },
}


def _load_streaming_presets() -> tuple[dict[str, Any], dict[str, Any]]:
    """Import PRESET_PAYLOADS and SCENARIO_DIALOGUES lazily from ahp.streaming."""
    from ahp.streaming import PRESET_PAYLOADS, SCENARIO_DIALOGUES

    return PRESET_PAYLOADS, SCENARIO_DIALOGUES


def _parse_start_request(msg: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a WS ``start`` command payload."""
    codec = str(msg.get("codec", "amrwb_12.65k")).strip()
    if codec not in VALID_CODEC_IDS:
        raise ValueError(f"Unsupported codec '{codec}'. Expected one of {sorted(VALID_CODEC_IDS)}.")

    phy_mode = str(msg.get("phy_mode", "mfsk")).strip()
    if phy_mode not in VALID_PHY_IDS:
        raise ValueError(f"Unsupported phy_mode '{phy_mode}'. Expected one of {sorted(VALID_PHY_IDS)}.")

    cipher = str(msg.get("cipher", "chacha20")).strip()
    if cipher not in VALID_CIPHER_IDS:
        raise ValueError(f"Unsupported cipher '{cipher}'. Expected one of {sorted(VALID_CIPHER_IDS)}.")

    raw_snr = msg.get("snr_db", 20)
    if raw_snr is None or raw_snr == "":
        snr_db: float | None = None
    else:
        try:
            snr_db = float(raw_snr)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid snr_db value: {raw_snr!r}.") from exc
        if not (-5.0 <= snr_db <= 60.0):
            raise ValueError(f"snr_db must be between -5 and 60 dB (got {snr_db}).")

    peer_is_human = bool(msg.get("peer_is_human", False))

    presets, _ = _load_streaming_presets()
    scenario_id = str(msg.get("scenario_id", "medium_medical")).strip()
    if scenario_id not in presets:
        raise ValueError(f"Unknown scenario_id '{scenario_id}'. Expected one of {sorted(presets.keys())}.")

    payload = msg.get("payload")
    if payload is None:
        payload = presets[scenario_id]
    elif not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object.")
    else:
        # Ensure JSON serializability and reasonable size bound for the live studio.
        encoded = json.dumps(payload)
        if len(encoded) > 16384:
            raise ValueError("Payload JSON exceeds the 16 KB studio limit.")

    raw_drop = msg.get("drop_frame_idx", None)
    if raw_drop is None or raw_drop == "" or str(raw_drop).lower() == "none":
        drop_frame_idx: int | None = None
    else:
        try:
            drop_frame_idx = int(raw_drop)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid drop_frame_idx: {raw_drop!r}.") from exc
        if not (0 <= drop_frame_idx <= 64):
            raise ValueError(f"drop_frame_idx must be between 0 and 64 (got {drop_frame_idx}).")

    speed = str(msg.get("speed", "realtime")).strip().lower()
    if speed not in {"realtime", "fast"}:
        raise ValueError(f"Invalid speed '{speed}'. Expected 'realtime' or 'fast'.")

    return {
        "codec": codec,
        "phy_mode": phy_mode,
        "cipher": cipher,
        "snr_db": snr_db,
        "peer_is_human": peer_is_human,
        "scenario_id": scenario_id,
        "payload": payload,
        "drop_frame_idx": drop_frame_idx,
        "speed": speed,
    }


def _event_delay_s(event: dict[str, Any], speed: str) -> float:
    """Compute server-side pacing delay for a streamed session event."""
    if speed == "fast":
        return 0.008 if event.get("type") not in {"session_complete"} else 0.0

    etype = event.get("type")
    duration_ms = float(event.get("duration_ms") or 0.0)
    if etype in {"voice_turn", "frame_tx", "key_exchange", "resume_request", "handshake_probe", "handshake_ack", "fallback_event", "teardown"}:
        if duration_ms > 0.0:
            # Cap extreme pauses so interactive demo feels snappy and responsive.
            return min(duration_ms / 1000.0, 6.0)
        return 0.08
    if etype in {"state_change", "payload_decrypted"}:
        return 0.06
    return 0.0


def create_app() -> FastAPI:
    """Create and configure the AHP Live Studio FastAPI application."""
    application = FastAPI(
        title="AHP Live Studio",
        version="0.2.0",
        description="Real-time 2-Agent Audio Handshake Protocol demonstration studio.",
    )

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/")
    async def index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @application.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @application.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": "0.2.0"}

    @application.get("/api/config")
    async def get_config() -> dict[str, Any]:
        presets, dialogues = _load_streaming_presets()
        return {
            "sample_rate": SAMPLE_RATE,
            "codecs": CODEC_CATALOG,
            "phy_modes": PHY_MODES,
            "ciphers": CIPHERS,
            "defaults": {
                "codec": "amrwb_12.65k",
                "phy_mode": "mfsk",
                "cipher": "chacha20",
                "snr_db": 20,
                "scenario_id": "medium_medical",
                "drop_frame_idx": 3,
                "speed": "realtime",
            },
            "presets": {
                "payloads": presets,
                "dialogues": dialogues,
            },
        }

    @application.get("/api/benchmarks")
    async def get_benchmarks() -> dict[str, Any]:
        summary: dict[str, Any] | None = None
        if SUMMARY_PATH.is_file():
            try:
                summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                summary = None

        figures_by_stem: dict[str, dict[str, Any]] = {}
        if FIGURES_DIR.is_dir():
            for entry in sorted(FIGURES_DIR.iterdir()):
                if not entry.is_file():
                    continue
                ext = entry.suffix.lower()
                if ext not in {".png", ".pdf"}:
                    continue
                stem = entry.stem
                meta = FIGURE_META.get(stem, {})
                item = figures_by_stem.setdefault(
                    stem,
                    {
                        "id": stem,
                        "title": meta.get("title", stem.replace("_", " ").title()),
                        "caption": meta.get("caption", ""),
                        "png_url": None,
                        "pdf_url": None,
                        "png_bytes": None,
                        "pdf_bytes": None,
                    },
                )
                size_bytes = entry.stat().st_size
                if ext == ".png":
                    item["png_url"] = f"/figures/{entry.name}"
                    item["png_bytes"] = size_bytes
                elif ext == ".pdf":
                    item["pdf_url"] = f"/figures/{entry.name}"
                    item["pdf_bytes"] = size_bytes

        return {
            "summary": summary,
            "figures": list(figures_by_stem.values()),
        }

    @application.get("/figures/{filename:path}")
    async def serve_figure(filename: str) -> FileResponse:
        # Strict path-traversal protection: resolve target and verify containment.
        if not filename or "\x00" in filename or "\\" in filename or ".." in filename.split("/"):
            raise HTTPException(status_code=400, detail="Invalid figure filename.")

        figures_root = FIGURES_DIR.resolve()
        candidate = (figures_root / filename).resolve()
        try:
            candidate.relative_to(figures_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Path traversal rejected.") from exc

        if candidate.parent != figures_root:
            raise HTTPException(status_code=400, detail="Subdirectory access is not allowed.")

        if candidate.suffix.lower() not in {".png", ".pdf"}:
            raise HTTPException(status_code=400, detail="Only PNG and PDF figures may be served.")

        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="Figure not found.")

        media_type = "image/png" if candidate.suffix.lower() == ".png" else "application/pdf"
        return FileResponse(candidate, media_type=media_type)

    @application.websocket("/ws/call")
    async def ws_call(websocket: WebSocket) -> None:
        await websocket.accept()
        active_drop_control: dict[str, Any] | None = None
        sender_task: asyncio.Task[None] | None = None
        worker_thread: threading.Thread | None = None

        async def _stop_active_session() -> None:
            nonlocal active_drop_control, sender_task, worker_thread
            if active_drop_control is not None:
                active_drop_control["stop_requested"] = True
            if sender_task is not None and not sender_task.done():
                sender_task.cancel()
                try:
                    await sender_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
            if worker_thread is not None and worker_thread.is_alive():
                await asyncio.to_thread(worker_thread.join, 2.0)
            sender_task = None
            worker_thread = None
            active_drop_control = None

        try:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "message": "Malformed JSON command."})
                    continue

                if not isinstance(msg, dict):
                    await websocket.send_json({"type": "error", "message": "Command must be a JSON object."})
                    continue

                action = str(msg.get("action", "")).strip().lower()

                if action == "inject_drop":
                    if active_drop_control is not None:
                        active_drop_control["drop_next"] = True
                        await websocket.send_json({"type": "control_ack", "action": "inject_drop", "armed": True})
                    else:
                        await websocket.send_json({"type": "error", "message": "No active call to inject frame drop."})
                    continue

                if action == "stop":
                    await _stop_active_session()
                    await websocket.send_json({"type": "control_ack", "action": "stop"})
                    continue

                if action != "start":
                    await websocket.send_json({"type": "error", "message": f"Unknown action '{action}'."})
                    continue

                # Stop any previous session before launching a new one.
                await _stop_active_session()

                try:
                    params = _parse_start_request(msg)
                except ValueError as exc:
                    await websocket.send_json({"type": "error", "message": str(exc)})
                    continue

                from ahp.streaming import stream_ahp_session

                loop = asyncio.get_running_loop()
                queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
                drop_indices: set[int] = set()
                if params["drop_frame_idx"] is not None:
                    drop_indices.add(params["drop_frame_idx"])

                drop_control: dict[str, Any] = {
                    "drop_indices": drop_indices,
                    "drop_next": False,
                    "stop_requested": False,
                }
                active_drop_control = drop_control

                def _producer() -> None:
                    try:
                        codec = create_codec(params["codec"])
                        channel = TelephonyChannel(
                            codec=codec,
                            snr_db=params["snr_db"],
                            noise_type="awgn",
                            bandpass=True,
                            seed=42,
                        )
                        cfg = AHPConfig(
                            sample_rate=SAMPLE_RATE,
                            phy_mode=params["phy_mode"],
                            cipher=params["cipher"],
                            use_fec=True,
                            fec_nsym=6,
                            compress=True,
                        )
                        for event in stream_ahp_session(
                            payload=params["payload"],
                            channel=channel,
                            config=cfg,
                            peer_is_human=params["peer_is_human"],
                            drop_control=drop_control,
                            scenario_id=params["scenario_id"],
                        ):
                            loop.call_soon_threadsafe(queue.put_nowait, event)
                            if drop_control.get("stop_requested"):
                                break
                    except Exception as exc:  # pragma: no cover - surfaced to client
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            {"type": "error", "message": f"Session error: {type(exc).__name__}: {exc}"},
                        )
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, None)

                speed = params["speed"]

                async def _pump_events() -> None:
                    nonlocal active_drop_control
                    try:
                        while True:
                            event = await queue.get()
                            if event is None:
                                break
                            await websocket.send_json(event)
                            delay = _event_delay_s(event, speed)
                            if delay > 0.0:
                                await asyncio.sleep(delay)
                    except asyncio.CancelledError:
                        drop_control["stop_requested"] = True
                        raise
                    finally:
                        if active_drop_control is drop_control:
                            active_drop_control = None

                worker_thread = threading.Thread(target=_producer, daemon=True, name="ahp-ws-session")
                worker_thread.start()
                sender_task = asyncio.create_task(_pump_events())

        except WebSocketDisconnect:
            pass
        finally:
            await _stop_active_session()

    return application


app = create_app()
