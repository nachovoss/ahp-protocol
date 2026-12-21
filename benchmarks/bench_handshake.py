"""Experiment 1: Acoustic handshake ROC, TPR/FPR, and detection latency benchmark."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ahp.channel import create_codec
from ahp.config import AHPConfig, SAMPLE_RATE, TONE_DURATION_MS
from ahp.handshake import GoertzelDetector, generate_tone
from ahp.speech_sim import (
    generate_dtmf_sequence,
    generate_noise,
    generate_synthetic_speech,
)
from ahp.types import ToneType
from benchmarks.plotting import (
    CODEC_STYLES,
    OKABE_ITO,
    add_awgn,
    apply_paper_style,
    ensure_dirs,
    format_codec_label,
    make_sync_chirp,
    measure_codec_delay_samples,
    save_figure,
)

DEFAULT_CODECS = ["pcm", "g711_ulaw", "opus_16k", "opus_24k", "amrwb_12.65k", "amrwb_23.85k"]
DEFAULT_SNR_DB = [-5, 0, 5, 10, 15, 20, 25, 30]


def _run_fpr_suite(detector: GoertzelDetector, sample_rate: int) -> list[dict]:
    """Evaluate false positive rate across speech, pink/white noise, and DTMF matrix."""
    results: list[dict] = []

    # Synthetic speech: 60 s split into 1 s windows
    speech = generate_synthetic_speech(duration_s=60.0, sample_rate=sample_rate, seed=101)
    # Pink noise: 30 s split into 1 s windows
    pink = generate_noise(duration_s=30.0, noise_type="pink", sample_rate=sample_rate, seed=202)
    # White noise: 30 s split into 1 s windows
    white = generate_noise(duration_s=30.0, noise_type="white", sample_rate=sample_rate, seed=303)

    continuous_cases = [
        ("speech_60s", "Synthetic Speech\n(60 s)", speech, 60.0),
        ("pink_noise_30s", "Pink Noise\n(30 s)", pink, 30.0),
        ("white_noise_30s", "White Noise\n(30 s)", white, 30.0),
    ]

    win_len = sample_rate  # 1.0 s non-overlapping windows
    for key, label, sig, dur_s in continuous_cases:
        n_wins = len(sig) // win_len
        fp = 0
        for i in range(n_wins):
            chunk = sig[i * win_len : (i + 1) * win_len]
            res = detector.detect_stream(chunk, expected=None)
            if res.detected:
                fp += 1
        results.append(
            {
                "eval_type": "fpr",
                "codec": "clean",
                "signal_class": key,
                "label": label,
                "duration_s": dur_s,
                "trials": n_wins,
                "false_positives": fp,
                "fpr": fp / max(n_wins, 1),
                "fp_per_min": fp * (60.0 / dur_s),
            }
        )

    # Full DTMF matrix: 16 digits (0-9, *, #, A-D), each tested individually + full sequence
    digits = "0123456789*#ABCD"
    dtmf_fp = 0
    for d in digits:
        tone = generate_dtmf_sequence(digits=d, tone_ms=100.0, gap_ms=60.0, sample_rate=sample_rate)
        res = detector.detect_stream(tone, expected=None)
        if res.detected:
            dtmf_fp += 1
    # Also scan full continuous DTMF sequence
    dtmf_full = generate_dtmf_sequence(digits=digits, tone_ms=100.0, gap_ms=40.0, sample_rate=sample_rate)
    dtmf_dur_s = len(dtmf_full) / sample_rate
    full_res = detector.detect_stream(dtmf_full, expected=None)
    if full_res.detected:
        # Count conservatively without double-counting exact single digit matrix
        dtmf_fp = max(dtmf_fp, 1)

    results.append(
        {
            "eval_type": "fpr",
            "codec": "clean",
            "signal_class": "dtmf_matrix",
            "label": "DTMF Matrix\n(0-9,*,#,A-D)",
            "duration_s": round(dtmf_dur_s, 3),
            "trials": len(digits),
            "false_positives": dtmf_fp,
            "fpr": dtmf_fp / len(digits),
            "fp_per_min": dtmf_fp * (60.0 / max(dtmf_dur_s, 1e-6)),
        }
    )
    return results


def run_handshake_benchmark(
    codecs: list[str] | None = None,
    snr_list: list[float] | None = None,
    trials_per_tone: int = 20,
    seed: int = 42,
) -> dict:
    """Run Experiment 1 and write handshake_metrics.csv and fig1_handshake_roc_latency."""
    t0 = time.perf_counter()
    results_dir, figures_dir = ensure_dirs()
    apply_paper_style()

    codecs = codecs or list(DEFAULT_CODECS)
    snr_list = snr_list or list(DEFAULT_SNR_DB)
    config = AHPConfig()
    sr = config.sample_rate
    detector = GoertzelDetector(config)
    rng = np.random.default_rng(seed)

    # Pre-generate clean Probe and ACK tones
    tone_probe = generate_tone(ToneType.PROBE, sample_rate=sr, duration_ms=TONE_DURATION_MS)
    tone_ack = generate_tone(ToneType.ACK, sample_rate=sr, duration_ms=TONE_DURATION_MS)
    tone_len = len(tone_probe)

    lead_pad = int(round(sr * 0.080))   # 80 ms before tone onset
    tail_pad = int(round(sr * 0.060))   # 60 ms after tone end
    guard_pad = int(round(sr * 0.060))  # 60 ms silence guard between slots
    slot_len = lead_pad + tone_len + tail_pad + guard_pad

    ref_chirp = make_sync_chirp(sample_rate=sr, duration_ms=40.0)
    prefix_silence = np.zeros(int(round(sr * 0.080)), dtype=np.float32)

    # Build one batched waveform containing 1 Probe + 1 ACK? Actually batch multiple copies
    # so codec encoder state varies slightly across trials while calling ffmpeg ONCE per codec!
    n_batch_per_tone = 5
    slots: list[tuple[ToneType, int]] = []
    chunks: list[np.ndarray] = [ref_chirp, prefix_silence]
    cursor = len(ref_chirp) + len(prefix_silence)

    for tone_type, tone_sig in [(ToneType.PROBE, tone_probe), (ToneType.ACK, tone_ack)]:
        for _ in range(n_batch_per_tone):
            slot = np.zeros(slot_len, dtype=np.float32)
            slot[lead_pad : lead_pad + tone_len] = tone_sig
            chunks.append(slot)
            slots.append((tone_type, cursor))
            cursor += slot_len
    chunks.append(np.zeros(int(round(sr * 0.080)), dtype=np.float32))
    batched_tx = np.concatenate(chunks)

    tpr_rows: list[dict] = []
    codec_summary: dict[str, dict] = {}

    for codec_spec in codecs:
        codec = create_codec(codec_spec)
        batched_rx = codec.process(batched_tx, sample_rate=sr)
        delay_samples = 0 if codec_spec == "pcm" else measure_codec_delay_samples(batched_rx, ref_chirp)

        # Slice codec-processed slots cleanly
        sliced_slots: dict[ToneType, list[np.ndarray]] = {ToneType.PROBE: [], ToneType.ACK: []}
        for tone_type, start_idx in slots:
            s0 = max(0, start_idx + delay_samples)
            s1 = s0 + (lead_pad + tone_len + tail_pad)
            if s1 <= len(batched_rx):
                seg = batched_rx[s0:s1].copy()
            else:
                seg = np.zeros(lead_pad + tone_len + tail_pad, dtype=np.float32)
                avail = max(0, len(batched_rx) - s0)
                if avail > 0:
                    seg[:avail] = batched_rx[s0 : s0 + avail]
            sliced_slots[tone_type].append(seg)

        latencies_all_good: list[float] = []
        for snr_db in snr_list:
            hits = 0
            cross_err = 0
            total = 0
            latencies: list[float] = []

            for tone_type in (ToneType.PROBE, ToneType.ACK):
                pool = sliced_slots[tone_type]
                for trial_idx in range(trials_per_tone):
                    clean_seg = pool[trial_idx % len(pool)]
                    tone_region = clean_seg[lead_pad : lead_pad + tone_len]
                    tone_rms = float(np.sqrt(np.mean(np.square(tone_region, dtype=np.float64))))
                    noisy_seg = add_awgn(clean_seg, snr_db=snr_db, rng=rng, ref_rms=tone_rms)

                    det = detector.detect_with_onset(noisy_seg, onset_sample=lead_pad, expected=None)
                    total += 1
                    if det.detected and det.tone_type == tone_type:
                        hits += 1
                        latencies.append(float(det.latency_ms))
                        if snr_db >= 10:
                            latencies_all_good.append(float(det.latency_ms))
                    elif det.detected and det.tone_type != tone_type:
                        cross_err += 1

            tpr = hits / max(total, 1)
            lat_mean = float(np.mean(latencies)) if latencies else float("nan")
            lat_std = float(np.std(latencies)) if latencies else float("nan")
            lat_p95 = float(np.percentile(latencies, 95)) if latencies else float("nan")

            tpr_rows.append(
                {
                    "eval_type": "tpr_latency",
                    "codec": codec_spec,
                    "snr_db": snr_db,
                    "trials": total,
                    "hits": hits,
                    "tpr": round(tpr, 5),
                    "cross_confusion_rate": round(cross_err / max(total, 1), 5),
                    "latency_ms_mean": round(lat_mean, 3) if not np.isnan(lat_mean) else "",
                    "latency_ms_std": round(lat_std, 3) if not np.isnan(lat_std) else "",
                    "latency_ms_p95": round(lat_p95, 3) if not np.isnan(lat_p95) else "",
                    "codec_delay_samples": delay_samples,
                    "signal_class": "",
                    "duration_s": "",
                    "false_positives": "",
                    "fpr": "",
                    "fp_per_min": "",
                }
            )

        rows_c = [r for r in tpr_rows if r["codec"] == codec_spec]
        row_10 = next((r for r in rows_c if r["snr_db"] == 10), rows_c[-1])
        row_20 = next((r for r in rows_c if r["snr_db"] == 20), rows_c[-1])
        codec_summary[codec_spec] = {
            "codec_delay_ms": round(1000.0 * delay_samples / sr, 2),
            "tpr_at_10db": row_10["tpr"],
            "tpr_at_20db": row_20["tpr"],
            "latency_ms_at_20db": row_20["latency_ms_mean"],
            "latency_ms_mean_ge_10db": round(float(np.mean(latencies_all_good)), 2)
            if latencies_all_good
            else None,
            "latency_ms_max_ge_10db": round(float(np.max(latencies_all_good)), 2)
            if latencies_all_good
            else None,
        }

    # FPR evaluation
    fpr_rows = _run_fpr_suite(detector, sample_rate=sr)

    # Save CSV combining TPR/latency and FPR rows with unified schema
    csv_path = results_dir / "handshake_metrics.csv"
    fieldnames = [
        "eval_type",
        "codec",
        "snr_db",
        "trials",
        "hits",
        "tpr",
        "cross_confusion_rate",
        "latency_ms_mean",
        "latency_ms_std",
        "latency_ms_p95",
        "codec_delay_samples",
        "signal_class",
        "duration_s",
        "false_positives",
        "fpr",
        "fp_per_min",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in tpr_rows:
            writer.writerow(r)
        for r in fpr_rows:
            out = {k: "" for k in fieldnames}
            out.update(
                {
                    "eval_type": r["eval_type"],
                    "codec": r["codec"],
                    "trials": r["trials"],
                    "signal_class": r["signal_class"],
                    "duration_s": r["duration_s"],
                    "false_positives": r["false_positives"],
                    "fpr": round(r["fpr"], 5),
                    "fp_per_min": round(r["fp_per_min"], 3),
                }
            )
            writer.writerow(out)

    # Build publication figure: 3 panels
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})

    # (a) TPR vs SNR
    ax = axes[0]
    for codec_spec in codecs:
        rows_c = [r for r in tpr_rows if r["codec"] == codec_spec]
        xs = [r["snr_db"] for r in rows_c]
        ys = [100.0 * r["tpr"] for r in rows_c]
        st = CODEC_STYLES[codec_spec]
        ax.plot(
            xs,
            ys,
            label=format_codec_label(codec_spec),
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
        )
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("True Positive Rate (%)")
    ax.set_title("(a) Detection Rate vs. SNR")
    ax.set_ylim(-4, 106)
    ax.set_xticks(snr_list)
    ax.legend(loc="lower right", fontsize=7.1, ncol=1)

    # (b) Detection latency vs SNR with 50 ms spec threshold
    ax = axes[1]
    for codec_spec in codecs:
        rows_c = [r for r in tpr_rows if r["codec"] == codec_spec and r["latency_ms_mean"] != ""]
        xs = [r["snr_db"] for r in rows_c]
        ys = np.array([float(r["latency_ms_mean"]) for r in rows_c])
        yerr = np.array([float(r["latency_ms_std"]) for r in rows_c])
        st = CODEC_STYLES[codec_spec]
        ax.plot(
            xs,
            ys,
            label=format_codec_label(codec_spec),
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
        )
        ax.fill_between(xs, np.maximum(0.0, ys - yerr), ys + yerr, color=st["color"], alpha=0.12)

    ax.axhline(50.0, color=OKABE_ITO["vermilion"], linestyle="--", linewidth=1.5, label="Spec Limit (50 ms)")
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("Detection Latency (ms)")
    ax.set_title("(b) Goertzel Detection Latency")
    ax.set_ylim(0, 62)
    ax.set_xticks(snr_list)
    ax.legend(loc="upper right", fontsize=6.9, ncol=2)

    # (c) FPR across negative classes
    ax = axes[2]
    labels = [r["label"] for r in fpr_rows]
    fprs_pct = [100.0 * r["fpr"] for r in fpr_rows]
    x_pos = np.arange(len(labels))
    bars = ax.bar(
        x_pos,
        fprs_pct,
        color=[OKABE_ITO["blue"], OKABE_ITO["purple"], OKABE_ITO["gray"], OKABE_ITO["orange"]],
        edgecolor="#333333",
        linewidth=0.7,
        width=0.62,
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_title("(c) False Positive Stress Test")
    y_top = max(5.0, max(fprs_pct) * 1.35 + 1.0)
    ax.set_ylim(0, y_top)
    for bar, row in zip(bars, fpr_rows):
        txt = f"{row['false_positives']}/{row['trials']}\n({100.0 * row['fpr']:.1f}%)"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + y_top * 0.03,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    fig.suptitle(
        f"AHP Dual-Tone Handshake Performance (Probe: 1875/2625 Hz, ACK: 2125/2875 Hz, N={trials_per_tone * 2} trials/pt)",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    png_path, pdf_path = save_figure(fig, "fig1_handshake_roc_latency", figures_dir=figures_dir)

    elapsed = time.perf_counter() - t0
    return {
        "runtime_s": round(elapsed, 2),
        "csv_path": str(csv_path),
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
        "codecs": codec_summary,
        "fpr": {
            r["signal_class"]: {
                "false_positives": r["false_positives"],
                "trials": r["trials"],
                "fpr": round(r["fpr"], 5),
                "fp_per_min": round(r["fp_per_min"], 3),
            }
            for r in fpr_rows
        },
        "spec_50ms_compliant": all(
            (v["latency_ms_max_ge_10db"] is not None and v["latency_ms_max_ge_10db"] < 50.0)
            for v in codec_summary.values()
        ),
    }


if __name__ == "__main__":
    summary = run_handshake_benchmark()
    print("Experiment 1 completed in", summary["runtime_s"], "s")
    print("FPR:", summary["fpr"])
    print("Codecs:", summary["codecs"])
