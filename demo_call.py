"""End-to-end AHP audio call demonstrations and annotated spectrogram generator.

Produces:
  - results/demo_ahp_call.wav (Agent A <-> Agent B over Opus 24k with mid-transfer RESUME_REQUEST)
  - results/demo_human_fallback.wav (Agent A <-> Human fallback to IDLE_VOICE)
  - results/figures/fig5_call_spectrogram.(png|pdf)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.patches import Patch
from scipy.signal import spectrogram

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ahp.agent import run_ahp_session
from ahp.channel import TelephonyChannel, create_codec
from ahp.config import AHPConfig, PASSBAND_HIGH_HZ, PASSBAND_LOW_HZ, SAMPLE_RATE
from ahp.crypto import pack_payload
from benchmarks.plotting import OKABE_ITO, apply_paper_style, ensure_dirs, save_figure

STATE_COLORS = {
    "IDLE_VOICE": "#B0BEC5",
    "HANDSHAKE_WAIT": OKABE_ITO["orange"],
    "KEY_EXCHANGE": OKABE_ITO["purple"],
    "DATA_TRANSFER": OKABE_ITO["blue"],
    "RESUME_REQUEST": OKABE_ITO["vermilion"],
    "DISCONNECT_TO_VOICE": OKABE_ITO["green"],
}

SHORT_LABELS = {
    "IDLE_VOICE": "IDLE_VOICE",
    "HANDSHAKE_WAIT": "PROBE/ACK",
    "KEY_EXCHANGE": "KEY_EXCH",
    "DATA_TRANSFER": "DATA_TX",
    "RESUME_REQUEST": "RESUME_REQ",
    "DISCONNECT_TO_VOICE": "EOF/DISC",
}


def _build_demo_payload() -> dict:
    """Create the synthetic appointment handoff used in the audio demo."""
    return {
        "type": "agent_booking_handoff",
        "transaction_uuid": "c4f9b2a1-8e73-4d20-b951-6a8f0c3d2e17",
        "patient_ref": "PT-99481027-X",
        "clinic": "Metro Vascular & Cardiology Center",
        "clinician": "Dr. David K. Patel, MD",
        "appointment_utc": "2027-03-18T14:45:00Z",
        "confirmation": "CONF-8829-AF14-902",
        "insurance_id": "POL-44891203-PPO",
        "prior_auth": "AUTH-2027-77410829",
        "copay_usd": 40.00,
        "notes": "Confirm fasting lipid panel 10h prior and send signed intake PDF hash.",
        "nonce_tag": "7e1b9a4c2d8f0536a1b2c3d4e5f607189a0b1c2d3e4f5a6b",
    }


def _compress_timeline_spans(
    timeline: list[tuple[float, str]], total_duration_ms: float
) -> list[tuple[float, float, str]]:
    """Convert [(t_ms, state), ...] into contiguous (start_s, end_s, state) spans."""
    if not timeline:
        return [(0.0, total_duration_ms / 1000.0, "IDLE_VOICE")]
    ordered = sorted(timeline, key=lambda x: x[0])
    spans: list[tuple[float, float, str]] = []
    for i, (t_ms, state) in enumerate(ordered):
        t_start = max(0.0, float(t_ms))
        t_end = float(ordered[i + 1][0]) if i + 1 < len(ordered) else total_duration_ms
        if t_end <= t_start:
            continue
        state_str = str(state).split(".")[-1]
        if spans and spans[-1][2] == state_str:
            spans[-1] = (spans[-1][0], t_end / 1000.0, state_str)
        else:
            spans.append((t_start / 1000.0, t_end / 1000.0, state_str))
    # Clamp last span end
    if spans and spans[-1][1] < total_duration_ms / 1000.0:
        spans[-1] = (spans[-1][0], total_duration_ms / 1000.0, spans[-1][2])
    return spans


def _plot_call_spectrogram(
    audio: np.ndarray,
    timeline: list[tuple[float, str]],
    sample_rate: int,
    drop_idx: int,
    codec_label: str,
    phy_label: str,
    figures_dir: Path,
) -> tuple[Path, Path]:
    """Generate high-resolution annotated waveform + spectrogram (fig5_call_spectrogram)."""
    apply_paper_style()
    total_s = len(audio) / sample_rate
    spans = _compress_timeline_spans(timeline, total_s * 1000.0)

    fig, (ax_wave, ax_spec) = plt.subplots(
        2,
        1,
        figsize=(13.2, 6.4),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 2.35], "hspace": 0.14},
    )

    # Top panel: waveform envelope shaded by protocol phase
    t_wave = np.arange(len(audio), dtype=np.float32) / sample_rate
    # Lightly downsample plotted points for fast crisp PDF rendering
    step = max(1, len(audio) // 12000)
    ax_wave.plot(t_wave[::step], audio[::step], color="#1F2933", linewidth=0.55, alpha=0.88)
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_ylim(-1.08, 1.18)
    ax_wave.set_title(
        f"AHP simulated call: Agent A ↔ Agent B ({codec_label}, {phy_label}, Burst Loss @ Frame #{drop_idx})",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )

    used_states: list[str] = []
    for s0, s1, st in spans:
        color = STATE_COLORS.get(st, "#CCCCCC")
        ax_wave.axvspan(s0, s1, color=color, alpha=0.22, linewidth=0)
        if st not in used_states:
            used_states.append(st)

    # Annotate key phase bands cleanly along top without crowding
    min_label_width = total_s * 0.045
    stagger_idx = 0
    for s0, s1, st in spans:
        dur = s1 - s0
        mid = 0.5 * (s0 + s1)
        ax_wave.axvline(s0, color="#555555", linestyle=":", linewidth=0.7, alpha=0.65)
        if dur >= min_label_width or st in ("RESUME_REQUEST", "HANDSHAKE_WAIT", "KEY_EXCHANGE", "DISCONNECT_TO_VOICE"):
            y_pos = 1.05 if (stagger_idx % 2 == 0) else 0.80
            lbl = SHORT_LABELS.get(st, st)
            if st == "RESUME_REQUEST":
                ax_wave.annotate(
                    lbl,
                    xy=(mid, 0.55),
                    xytext=(mid, 1.06),
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    fontweight="bold",
                    color=OKABE_ITO["vermilion"],
                    arrowprops={"arrowstyle": "->", "color": OKABE_ITO["vermilion"], "lw": 0.9},
                    bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": OKABE_ITO["vermilion"], "alpha": 0.92},
                )
            elif dur >= total_s * 0.032:
                ax_wave.text(
                    mid,
                    y_pos,
                    lbl,
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    fontweight="bold",
                    color="#1F2933",
                    bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": STATE_COLORS.get(st, "#999999"), "alpha": 0.88},
                )
                stagger_idx += 1

    legend_handles = [
        Patch(facecolor=STATE_COLORS.get(st, "#CCCCCC"), alpha=0.45, edgecolor="#555555", label=st)
        for st in used_states
    ]
    ax_wave.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=min(len(legend_handles), 6),
        fontsize=7.4,
        frameon=True,
    )

    # Bottom panel: high-resolution STFT spectrogram
    freqs, times, sxx = spectrogram(
        audio,
        fs=sample_rate,
        window="hann",
        nperseg=512,
        noverlap=384,
        scaling="spectrum",
        mode="magnitude",
    )
    sxx_db = 20.0 * np.log10(np.maximum(sxx, 1e-7))
    vmax = float(np.percentile(sxx_db, 99.6))
    vmin = vmax - 68.0

    pcm = ax_spec.pcolormesh(
        times, freqs, sxx_db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax, rasterized=True
    )
    ax_spec.set_ylim(0, 4600)
    ax_spec.set_xlim(0, total_s)
    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_xlabel("Session Time (s)")
    ax_spec.grid(False)

    # Telephony passband boundary lines
    ax_spec.axhline(PASSBAND_LOW_HZ, color="#FFFFFF", linestyle="--", linewidth=0.9, alpha=0.75)
    ax_spec.axhline(PASSBAND_HIGH_HZ, color="#FFFFFF", linestyle="--", linewidth=0.9, alpha=0.75)
    ax_spec.text(total_s * 0.01, PASSBAND_HIGH_HZ + 120, "3400 Hz Passband Upper", color="white", fontsize=7.0, alpha=0.9)
    ax_spec.text(total_s * 0.01, PASSBAND_LOW_HZ - 180, "300 Hz", color="white", fontsize=7.0, alpha=0.9)

    # Mark phase boundaries subtly on spectrogram
    for s0, _s1, st in spans:
        if s0 > 0.01:
            ax_spec.axvline(
                s0,
                color="#00E5FF" if st == "RESUME_REQUEST" else "#FFFFFF",
                linestyle=":" if st != "RESUME_REQUEST" else "--",
                linewidth=0.85 if st != "RESUME_REQUEST" else 1.25,
                alpha=0.75,
            )

    cbar = fig.colorbar(pcm, ax=[ax_wave, ax_spec], fraction=0.018, pad=0.015)
    cbar.set_label("Magnitude (dB)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8)

    return save_figure(fig, "fig5_call_spectrogram", figures_dir=figures_dir)


def main() -> int:
    """Execute Call 1 (Agent<->Agent) and Call 2 (Agent<->Human) and generate WAV + spectrogram."""
    results_dir, figures_dir = ensure_dirs()
    payload = _build_demo_payload()

    # Determine whether compressed payload yields >8 frames; disable compress if needed so drop index 8 exists
    packed_comp, raw_cbor_len, comp_len = pack_payload(payload, compress=True)
    chunk_size = 40
    # Account for ~28 B AEAD overhead (12B nonce + 16B tag)
    est_frames_comp = (comp_len + 28 + chunk_size - 1) // chunk_size
    use_compress = est_frames_comp >= 10
    drop_idx = 8 if (use_compress or (raw_cbor_len + 28) // chunk_size >= 9) else 4

    print("=== AHP draft 3 Demo Calls ===")
    print(
        f"Payload JSON size: {len(json.dumps(payload).encode('utf-8'))} B "
        f"(CBOR={raw_cbor_len} B, zlib={comp_len} B, compress={use_compress})"
    )

    # Call 1: Agent A <-> Agent B over REAL Opus 24k with mid-transfer RESUME_REQUEST
    cfg_m2m = AHPConfig(
        phy_mode="mfsk",
        cipher="chacha20",
        use_fec=True,
        fec_nsym=6,
        compress=use_compress,
        chunk_size=chunk_size,
    )
    ch_opus = TelephonyChannel(codec=create_codec("opus_24k"), snr_db=None, bandpass=True, seed=2026)
    rx_payload, metrics_m2m, audio_m2m = run_ahp_session(
        payload,
        ch_opus,
        config=cfg_m2m,
        peer_is_human=False,
        drop_frame_indices={drop_idx},
        record_audio=True,
    )
    assert audio_m2m is not None, "Expected recorded audio waveform for Call 1"

    wav1_path = results_dir / "demo_ahp_call.wav"
    sf.write("results/" + wav1_path.name, audio_m2m, SAMPLE_RATE, subtype="PCM_16")

    print("\n--- Call 1: Agent A <-> Agent B (Opus 24 kbps, MFSK) ---")
    print(f"Success:               {metrics_m2m.success}")
    print(f"AEAD verified:         {metrics_m2m.aead_verified}")
    print(f"Exact payload match:   {rx_payload == payload}")
    print(f"Detection latency:     {metrics_m2m.detection_latency_ms:.2f} ms (local target < 50 ms)")
    print(f"Context switch:        {metrics_m2m.context_switch_ms:.3f} ms (local target < 100 ms)")
    print(f"Disconnect latency:    {metrics_m2m.disconnect_ms:.3f} ms (local target < 50 ms)")
    print(f"Frames total / sent:   {metrics_m2m.frames_total} / {metrics_m2m.frames_sent}")
    print(f"Frames retransmitted:  {metrics_m2m.frames_retransmitted} (RESUME_REQUESTs={metrics_m2m.resume_requests})")
    print(f"Wire bytes sent:       {metrics_m2m.wire_bytes_sent} B")
    print(f"Total audio duration:  {len(audio_m2m) / SAMPLE_RATE:.2f} s")
    print("State timeline:")
    for t_ms, st in metrics_m2m.state_timeline:
        print(f"  {t_ms:8.1f} ms -> {st}")
    print(f"Saved WAV:             {wav1_path}")

    # Generate annotated spectrogram for Call 1
    png_path, pdf_path = _plot_call_spectrogram(
        audio=audio_m2m,
        timeline=metrics_m2m.state_timeline,
        sample_rate=SAMPLE_RATE,
        drop_idx=drop_idx,
        codec_label="Opus 24 kbps",
        phy_label="16-FSK + RS FEC",
        figures_dir=figures_dir,
    )
    print(f"Saved spectrogram:     {png_path} & {pdf_path}")

    # Call 2: Agent A <-> Human (clean timeout fallback)
    cfg_human = AHPConfig(phy_mode="mfsk", cipher="chacha20", ack_timeout_ms=500.0)
    ch_human = TelephonyChannel(codec=create_codec("opus_24k"), snr_db=None, bandpass=True, seed=2027)
    rx_human, metrics_human, audio_human = run_ahp_session(
        payload,
        ch_human,
        config=cfg_human,
        peer_is_human=True,
        record_audio=True,
    )
    assert audio_human is not None, "Expected recorded audio waveform for Call 2"

    wav2_path = results_dir / "demo_human_fallback.wav"
    sf.write("results/" + wav2_path.name, audio_human, SAMPLE_RATE, subtype="PCM_16")

    print("\n--- Call 2: Agent A <-> Human Fallback (Opus 24 kbps) ---")
    print(f"Success:               {metrics_human.success}")
    print(f"Fallback to voice:     {metrics_human.fallback_to_voice}")
    print(f"Payload leaked/parsed: {rx_human is not None}")
    print(f"Total audio duration:  {len(audio_human) / SAMPLE_RATE:.2f} s")
    print("State timeline:")
    for t_ms, st in metrics_human.state_timeline:
        print(f"  {t_ms:8.1f} ms -> {st}")
    print(f"Saved WAV:             {wav2_path}")

    # Write demo metadata JSON for auditability
    meta_path = results_dir / "demo_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "call1_m2m": {
                    "wav_path": "results/" + wav1_path.name,
                    "duration_s": round(len(audio_m2m) / SAMPLE_RATE, 3),
                    "drop_frame_index": drop_idx,
                    "success": metrics_m2m.success,
                    "exact_payload_match": (rx_payload == payload),
                    "aead_verified": metrics_m2m.aead_verified,
                    "confirmed": metrics_m2m.confirmed,
                    "delivered": metrics_m2m.delivered,
                    "detection_latency_ms": round(metrics_m2m.detection_latency_ms, 3),
                    "context_switch_ms": round(metrics_m2m.context_switch_ms, 3),
                    "disconnect_ms": round(metrics_m2m.disconnect_ms, 3),
                    "frames_total": metrics_m2m.frames_total,
                    "frames_sent": metrics_m2m.frames_sent,
                    "frames_retransmitted": metrics_m2m.frames_retransmitted,
                    "resume_requests": metrics_m2m.resume_requests,
                    "wire_bytes_sent": metrics_m2m.wire_bytes_sent,
                    "state_timeline": metrics_m2m.state_timeline,
                },
                "call2_human": {
                    "wav_path": "results/" + wav2_path.name,
                    "duration_s": round(len(audio_human) / SAMPLE_RATE, 3),
                    "success": metrics_human.success,
                    "fallback_to_voice": metrics_human.fallback_to_voice,
                    "state_timeline": metrics_human.state_timeline,
                },
            },
            f,
            indent=2,
        )
    print(f"Saved demo metadata:   {meta_path}")
    return 0 if (metrics_m2m.success and rx_payload == payload and metrics_human.fallback_to_voice) else 1


if __name__ == "__main__":
    raise SystemExit(main())
