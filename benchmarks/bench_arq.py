"""Experiment 3: Stop-and-wait retry vs. restart with ideal feedback."""

from __future__ import annotations

import csv
import time

import matplotlib.pyplot as plt
import numpy as np

from ahp.channel import TelephonyChannel, create_codec
from ahp.config import AHPConfig, SAMPLE_RATE
from ahp.framing import encode_frame
from ahp.phy import create_modem
from ahp.types import AHPFrame, FrameType
from benchmarks.plotting import (
    OKABE_ITO,
    apply_paper_style,
    ensure_dirs,
    save_figure,
)

DEFAULT_LOSS_RATES = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]


def _simulate_arq_trial(
    total_frames: int,
    data_wire_bytes: int,
    resume_wire_bytes: int,
    data_dur_s: float,
    resume_dur_s: float,
    turnaround_s: float,
    loss_stream: np.ndarray,
    restart_from_zero: bool,
    max_events: int = 50000,
) -> tuple[int, float, int, int]:
    """Simulate one discrete-event ARQ transfer using real frame sizes and airtimes.

    Returns (wire_bytes, total_duration_s, frames_retransmitted, resume_events).
    """
    seq = 0
    wire_bytes = 0
    duration_s = 0.0
    retransmitted = 0
    resume_events = 0
    seen_once = [False] * total_frames
    step = 0

    while seq < total_frames and step < max_events:
        wire_bytes += data_wire_bytes
        duration_s += data_dur_s + turnaround_s
        if seen_once[seq]:
            retransmitted += 1
        else:
            seen_once[seq] = True

        lost = bool(loss_stream[step])
        step += 1
        # Ideal feedback: each DATA attempt gets one protected ACK or NACK.
        wire_bytes += resume_wire_bytes
        duration_s += resume_dur_s + turnaround_s
        if lost:
            resume_events += 1
            duration_s += 0.400
            if restart_from_zero:
                seq = 0
            # Else selective RESUME_REQUEST keeps seq unchanged (resumes strictly from missing seq)
        else:
            seq += 1

    if seq != total_frames:
        raise RuntimeError("Censored trial, raise max_events before reporting costs")
    return wire_bytes, duration_s, retransmitted, resume_events


def _run_real_session_sanity_check(chunk_size: int = 40, phy_mode: str = "mfsk") -> dict:
    """Cross-check ARQ savings using actual audio-level run_ahp_session()."""
    from ahp.agent import run_ahp_session

    rng = np.random.default_rng(7)
    # Build incompressible 800-byte token list so compressed+encrypted payload yields ~20 fragments
    payload = {
        "schema": "ahp.arq.check.v1",
        "records": [rng.bytes(20).hex() for _ in range(18)],
    }
    cfg = AHPConfig(phy_mode=phy_mode, compress=False, chunk_size=chunk_size, cipher="chacha20")
    ch_resume = TelephonyChannel(codec=create_codec("pcm"), snr_db=None, bandpass=True, seed=11)
    ch_restart = TelephonyChannel(codec=create_codec("pcm"), snr_db=None, bandpass=True, seed=11)

    rx_res, m_res, _ = run_ahp_session(
        payload, ch_resume, config=cfg, drop_frame_indices={10}, restart_on_loss=False
    )
    rx_rst, m_rst, _ = run_ahp_session(
        payload, ch_restart, config=cfg, drop_frame_indices={10}, restart_on_loss=True
    )
    return {
        "phy_mode": phy_mode,
        "frames_total": m_res.frames_total,
        "dropped_index": 10,
        "resume_success": bool(m_res.success and rx_res == payload),
        "resume_wire_bytes": m_res.wire_bytes_sent,
        "resume_retransmitted": m_res.frames_retransmitted,
        "resume_total_audio_s": round(m_res.total_audio_ms / 1000.0, 3),
        "restart_success": bool(m_rst.success and rx_rst == payload),
        "restart_wire_bytes": m_rst.wire_bytes_sent,
        "restart_retransmitted": m_rst.frames_retransmitted,
        "restart_total_audio_s": round(m_rst.total_audio_ms / 1000.0, 3),
        "retransmit_reduction_pct": round(
            100.0 * (1.0 - m_res.frames_retransmitted / max(m_rst.frames_retransmitted, 1)), 1
        ),
    }


def run_arq_benchmark(
    total_frames: int = 20,
    chunk_size: int = 40,
    loss_rates: list[float] | None = None,
    trials: int = 200,
    phy_mode: str = "mfsk",
    seed: int = 2026,
) -> dict:
    """Run Experiment 3 and write arq_metrics.csv + fig3_arq_resume_vs_restart."""
    t0 = time.perf_counter()
    results_dir, figures_dir = ensure_dirs()
    apply_paper_style()

    loss_rates = loss_rates or list(DEFAULT_LOSS_RATES)
    rng = np.random.default_rng(seed)

    # Measure REAL frame sizes and modem burst durations from ahp.framing + ahp.phy
    modem = create_modem(phy_mode, sample_rate=SAMPLE_RATE, use_fec=True, fec_nsym=6)
    sample_data = encode_frame(
        AHPFrame(frame_type=FrameType.DATA, seq_num=0, total_seqs=total_frames, payload=b"\x55" * chunk_size)
    )
    sample_resume = encode_frame(
        AHPFrame(frame_type=FrameType.RESUME_REQUEST, seq_num=10, total_seqs=total_frames, payload=bytes(28))
    )
    sample_eof = encode_frame(
        AHPFrame(frame_type=FrameType.EOF, seq_num=total_frames, total_seqs=total_frames, payload=bytes(28))
    )
    sample_eof_ack = encode_frame(
        AHPFrame(frame_type=FrameType.EOF_ACK, seq_num=total_frames, total_seqs=total_frames, payload=bytes(28))
    )

    data_wire_bytes = len(sample_data)
    resume_wire_bytes = len(sample_resume)
    eof_overhead_bytes = len(sample_eof) + len(sample_eof_ack)

    data_dur_s = len(modem.modulate(sample_data)) / SAMPLE_RATE
    resume_dur_s = len(modem.modulate(sample_resume)) / SAMPLE_RATE
    eof_dur_s = (len(modem.modulate(sample_eof)) + len(modem.modulate(sample_eof_ack))) / SAMPLE_RATE
    turnaround_s = 0.012

    rows: list[dict] = []

    for p_loss in loss_rates:
        # Paired common random numbers across strategies for variance reduction
        res_stats = {"bytes": [], "dur": [], "retx": [], "events": []}
        rst_stats = {"bytes": [], "dur": [], "retx": [], "events": []}

        for _ in range(trials):
            if p_loss == 0.0:
                loss_stream = np.zeros(50000, dtype=bool)
            else:
                loss_stream = rng.random(50000) < p_loss

            b1, d1, r1, e1 = _simulate_arq_trial(
                total_frames,
                data_wire_bytes,
                resume_wire_bytes,
                data_dur_s,
                resume_dur_s,
                turnaround_s,
                loss_stream,
                restart_from_zero=False,
            )
            b2, d2, r2, e2 = _simulate_arq_trial(
                total_frames,
                data_wire_bytes,
                resume_wire_bytes,
                data_dur_s,
                resume_dur_s,
                turnaround_s,
                loss_stream,
                restart_from_zero=True,
            )
            res_stats["bytes"].append(b1 + eof_overhead_bytes)
            res_stats["dur"].append(d1 + eof_dur_s)
            res_stats["retx"].append(r1)
            res_stats["events"].append(e1)

            rst_stats["bytes"].append(b2 + eof_overhead_bytes)
            rst_stats["dur"].append(d2 + eof_dur_s)
            rst_stats["retx"].append(r2)
            rst_stats["events"].append(e2)

        for strategy, st in [("resume_request", res_stats), ("restart_from_zero", rst_stats)]:
            wb = np.array(st["bytes"], dtype=np.float64)
            du = np.array(st["dur"], dtype=np.float64)
            rx = np.array(st["retx"], dtype=np.float64)
            ev = np.array(st["events"], dtype=np.float64)
            rows.append(
                {
                    "methodology": "ideal_feedback_unbounded_retries",
                    "phy_mode": phy_mode,
                    "total_frames": total_frames,
                    "loss_rate": p_loss,
                    "strategy": strategy,
                    "trials": trials,
                    "wire_bytes_mean": round(float(wb.mean()), 1),
                    "wire_bytes_std": round(float(wb.std()), 1),
                    "wire_bytes_median": round(float(np.median(wb)), 1),
                    "wire_bytes_p25": round(float(np.percentile(wb, 25)), 1),
                    "wire_bytes_p75": round(float(np.percentile(wb, 75)), 1),
                    "duration_s_mean": round(float(du.mean()), 3),
                    "duration_s_std": round(float(du.std()), 3),
                    "duration_s_median": round(float(np.median(du)), 3),
                    "duration_s_p25": round(float(np.percentile(du, 25)), 3),
                    "duration_s_p75": round(float(np.percentile(du, 75)), 3),
                    "retransmitted_mean": round(float(rx.mean()), 2),
                    "retransmitted_std": round(float(rx.std()), 2),
                    "retransmitted_median": round(float(np.median(rx)), 2),
                    "retransmitted_p25": round(float(np.percentile(rx, 25)), 2),
                    "retransmitted_p75": round(float(np.percentile(rx, 75)), 2),
                    "resume_events_mean": round(float(ev.mean()), 2),
                }
            )

    csv_path = results_dir / "arq_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Real audio-level sanity check (single mid-transfer loss at frame 10)
    real_check = _run_real_session_sanity_check(chunk_size=chunk_size, phy_mode=phy_mode)

    # Plot 1x3 figure with median + IQR shading
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))
    xs = [100.0 * p for p in loss_rates]

    def extract(strategy: str, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sub = [r for r in rows if r["strategy"] == strategy]
        med = np.array([r[f"{key}_median"] for r in sub], dtype=np.float64)
        p25 = np.array([r[f"{key}_p25"] for r in sub], dtype=np.float64)
        p75 = np.array([r[f"{key}_p75"] for r in sub], dtype=np.float64)
        return med, p25, p75

    panels = [
        (0, "wire_bytes", "Total Wire Bytes (B)", "(a) Wire Overhead (Median ± IQR)"),
        (1, "duration_s", "Transfer Duration (s)", "(b) Transfer Airtime (Median ± IQR)"),
        (2, "retransmitted", "Retransmitted Frames", "(c) Retransmissions (Median ± IQR)"),
    ]

    for idx, key, ylabel, title in panels:
        ax = axes[idx]
        m_res, lo_res, hi_res = extract("resume_request", key)
        m_rst, lo_rst, hi_rst = extract("restart_from_zero", key)

        ax.plot(xs, m_rst, color=OKABE_ITO["vermilion"], marker="s", linestyle="--", label="Naive Restart-from-0")
        ax.fill_between(xs, lo_rst, hi_rst, color=OKABE_ITO["vermilion"], alpha=0.15)

        ax.plot(xs, m_res, color=OKABE_ITO["blue"], marker="o", linestyle="-", label="Stop-and-wait")
        ax.fill_between(xs, lo_res, hi_res, color=OKABE_ITO["blue"], alpha=0.18)

        ax.set_xlabel("Frame Loss Rate (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.legend(loc="upper left")

        # Annotate percentage savings at 20% with crisp non-overlapping placement
        if 20.0 in xs:
            k = xs.index(20.0)
            if m_rst[k] > 0:
                sav = 100.0 * (1.0 - m_res[k] / m_rst[k])
                unit = ["bytes", "time", "frames"][idx]
                ax.annotate(
                    f"−{sav:.0f}% {unit}\n(median @ 20%)",
                    xy=(20.0, m_res[k]),
                    xytext=(10.5, m_res[k] + (m_rst[k] - m_res[k]) * 0.85),
                    arrowprops={"arrowstyle": "->", "color": OKABE_ITO["blue"], "lw": 1.0, "connectionstyle": "arc3,rad=0.18"},
                    fontsize=7.6,
                    fontweight="bold",
                    color=OKABE_ITO["blue"],
                    bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": OKABE_ITO["blue"], "alpha": 0.92},
                )

    fig.suptitle(
        f"Ideal feedback and unlimited retries vs. restart ({total_frames} frames × {chunk_size} B, {phy_mode.upper()} real timings, N={trials} MC trials/pt)",
        fontsize=10.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    png_path, pdf_path = save_figure(fig, "fig3_arq_resume_vs_restart", figures_dir=figures_dir)

    def savings_at(p_val: float) -> dict | None:
        r1 = next((r for r in rows if r["loss_rate"] == p_val and r["strategy"] == "resume_request"), None)
        r2 = next((r for r in rows if r["loss_rate"] == p_val and r["strategy"] == "restart_from_zero"), None)
        if not r1 or not r2:
            return None
        return {
            "byte_savings_pct": round(100.0 * (1.0 - r1["wire_bytes_mean"] / r2["wire_bytes_mean"]), 1),
            "time_savings_pct": round(100.0 * (1.0 - r1["duration_s_mean"] / r2["duration_s_mean"]), 1),
            "retransmit_savings_pct": round(
                100.0 * (1.0 - r1["retransmitted_mean"] / max(r2["retransmitted_mean"], 1e-6)), 1
            ),
            "resume_wire_bytes_mean": r1["wire_bytes_mean"],
            "restart_wire_bytes_mean": r2["wire_bytes_mean"],
            "resume_duration_s_mean": r1["duration_s_mean"],
            "restart_duration_s_mean": r2["duration_s_mean"],
        }

    elapsed = time.perf_counter() - t0
    return {
        "runtime_s": round(elapsed, 2),
        "csv_path": str(csv_path),
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
        "methodology": "Ideal reliable feedback, unlimited retries. Discrete-event Monte Carlo (paired common random numbers) parameterized with exact frame byte lengths from ahp.framing and exact burst durations from ahp.phy.mfsk; cross-checked with audio-level run_ahp_session().",
        "data_frame_wire_bytes": data_wire_bytes,
        "resume_frame_wire_bytes": resume_wire_bytes,
        "data_burst_ms": round(data_dur_s * 1000.0, 2),
        "savings_at_10pct_loss": savings_at(0.10),
        "savings_at_20pct_loss": savings_at(0.20),
        "real_session_single_loss_check": real_check,
    }


if __name__ == "__main__":
    summary = run_arq_benchmark()
    print("Experiment 3 completed in", summary["runtime_s"], "s")
    print("Savings @ 10%:", summary["savings_at_10pct_loss"])
    print("Savings @ 20%:", summary["savings_at_20pct_loss"])
    print("Real session check:", summary["real_session_single_loss_check"])
