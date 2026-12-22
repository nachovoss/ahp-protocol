"""Experiment 2: PHY modulation x voice codec x RS FEC benchmark across SNR."""

from __future__ import annotations

import csv
import time

import matplotlib.pyplot as plt
import numpy as np

from ahp.channel import create_codec
from ahp.config import SAMPLE_RATE
from ahp.phy import create_modem
from benchmarks.plotting import (
    PHY_STYLES,
    add_awgn,
    apply_paper_style,
    ensure_dirs,
    format_codec_label,
    format_phy_label,
    make_sync_chirp,
    measure_codec_delay_samples,
    save_figure,
)

DEFAULT_CODECS = [
    "pcm",
    "g711_ulaw",
    "g711_alaw",
    "opus_16k",
    "opus_24k",
    "opus_32k",
    "amrwb_12.65k",
    "amrwb_15.85k",
    "amrwb_23.85k",
]
DEFAULT_PHY_MODES = ["mfsk", "mfsk_fast", "ofdm_dbpsk", "ofdm_dqpsk"]
DEFAULT_SNR_DB = [0, 5, 10, 15, 20, 25, 30, 35]


def run_phy_benchmark(
    codecs: list[str] | None = None,
    phy_modes: list[str] | None = None,
    snr_list: list[float] | None = None,
    payload_bytes: int = 40,
    trials: int = 12,
    fec_nsym: int = 6,
    seed: int = 123,
) -> dict:
    """Run Experiment 2 with batched ffmpeg codec passes and write phy_metrics.csv + fig2."""
    t0 = time.perf_counter()
    results_dir, figures_dir = ensure_dirs()
    apply_paper_style()

    codecs = codecs or list(DEFAULT_CODECS)
    phy_modes = phy_modes or list(DEFAULT_PHY_MODES)
    snr_list = snr_list or list(DEFAULT_SNR_DB)
    rng = np.random.default_rng(seed)

    # Shared random payloads across all (codec, phy, fec) for paired fairness
    payloads = [rng.bytes(payload_bytes) for _ in range(trials)]
    guard_len = int(round(SAMPLE_RATE * 0.060))  # 60 ms silence guard between bursts
    slice_margin = int(round(SAMPLE_RATE * 0.030))  # 30 ms margin around sliced burst
    ref_chirp = make_sync_chirp(sample_rate=SAMPLE_RATE, duration_ms=40.0)
    prefix_silence = np.zeros(int(round(SAMPLE_RATE * 0.080)), dtype=np.float32)

    rows: list[dict] = []

    for phy_mode in phy_modes:
        for use_fec in (True, False):
            modem = create_modem(phy_mode, sample_rate=SAMPLE_RATE, use_fec=use_fec, fec_nsym=fec_nsym)
            raw_bitrate = float(modem.raw_bitrate_bps)

            # Modulate all trial payloads once per (phy_mode, use_fec)
            bursts = [modem.modulate(p) for p in payloads]
            tx_durations_s = [len(b) / SAMPLE_RATE for b in bursts]
            avg_tx_dur_s = float(np.mean(tx_durations_s))

            # Concatenate into one batched waveform with 60 ms guards
            parts: list[np.ndarray] = [ref_chirp, prefix_silence]
            spans: list[tuple[int, int]] = []
            cursor = len(ref_chirp) + len(prefix_silence)
            for b in bursts:
                parts.append(b)
                spans.append((cursor, cursor + len(b)))
                cursor += len(b)
                parts.append(np.zeros(guard_len, dtype=np.float32))
                cursor += guard_len
            parts.append(np.zeros(int(round(SAMPLE_RATE * 0.080)), dtype=np.float32))
            batched_tx = np.concatenate(parts)

            for codec_spec in codecs:
                codec = create_codec(codec_spec)
                batched_rx = codec.process(batched_tx, sample_rate=SAMPLE_RATE)
                delay_samples = 0 if codec_spec == "pcm" else measure_codec_delay_samples(batched_rx, ref_chirp)

                # Slice out each codec-processed burst with small margin so chirp sync locks cleanly
                rx_bursts: list[np.ndarray] = []
                rx_rms_list: list[float] = []
                for s0, s1 in spans:
                    c0 = max(0, s0 + delay_samples - slice_margin)
                    c1 = min(len(batched_rx), s1 + delay_samples + slice_margin)
                    seg = batched_rx[c0:c1].copy()
                    # Reference RMS computed over the active burst region (excluding margins)
                    b0 = max(0, (s0 + delay_samples) - c0)
                    b1 = min(len(seg), b0 + (s1 - s0))
                    active = seg[b0:b1] if b1 > b0 else seg
                    rms = float(np.sqrt(np.mean(np.square(active, dtype=np.float64))))
                    rx_bursts.append(seg)
                    rx_rms_list.append(rms)

                for snr_db in snr_list:
                    total_bit_errs = 0
                    total_bits = 0
                    erasures = 0
                    pkt_errs = 0
                    sync_hits = 0
                    fec_corr_sum = 0
                    fec_fails = 0
                    good_bits = 0
                    total_airtime_s = 0.0

                    for i in range(trials):
                        noisy = add_awgn(rx_bursts[i], snr_db=snr_db, rng=rng, ref_rms=rx_rms_list[i])
                        rx_bytes, info = modem.demodulate(noisy)
                        sync_found = bool(info.get("sync_found", False))
                        if sync_found:
                            sync_hits += 1
                        fec_corr_sum += int(info.get("fec_corrected", 0))
                        if info.get("fec_failed", False):
                            fec_fails += 1

                        if sync_found and rx_bytes == payloads[i]:
                            good_bits += payload_bytes * 8
                            total_bits += payload_bytes * 8
                        else:
                            pkt_errs += 1
                            if sync_found and len(rx_bytes) == payload_bytes:
                                total_bit_errs += sum((a ^ b).bit_count() for a, b in zip(payloads[i], rx_bytes))
                                total_bits += payload_bytes * 8
                            else:
                                erasures += 1
                        total_airtime_s += tx_durations_s[i]

                    ber = total_bit_errs / max(total_bits, 1)
                    per = pkt_errs / trials
                    goodput_bps = good_bits / max(total_airtime_s, 1e-6)
                    sync_rate = sync_hits / trials

                    rows.append(
                        {
                            "codec": codec_spec,
                            "phy_mode": phy_mode,
                            "use_fec": use_fec,
                            "fec_nsym": fec_nsym if use_fec else 0,
                            "snr_db": snr_db,
                            "trials": trials,
                            "payload_bytes": payload_bytes,
                            "raw_bitrate_bps": round(raw_bitrate, 1),
                            "avg_burst_ms": round(avg_tx_dur_s * 1000.0, 2),
                            "sync_rate": round(sync_rate, 4),
                            "ber": round(ber, 6) if total_bits else None,
                            "erased_frames": erasures,
                            "bits_observed": total_bits,
                            "per": round(per, 4),
                            "goodput_bps": round(goodput_bps, 1),
                            "avg_fec_corrected": round(fec_corr_sum / trials, 3),
                            "fec_fail_rate": round(fec_fails / trials, 4),
                        }
                    )

    csv_path = results_dir / "phy_metrics.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Helper to look up row
    def lookup(codec_s: str, phy_s: str, fec_b: bool, snr_v: float) -> dict:
        return next(
            r
            for r in rows
            if r["codec"] == codec_s
            and r["phy_mode"] == phy_s
            and r["use_fec"] == fec_b
            and r["snr_db"] == snr_v
        )

    # Build publication 2x3 figure sized cleanly for 9 codecs
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.8))
    ref_snr = 20 if 20 in snr_list else snr_list[-1]

    # (a) Goodput heatmap (9 codecs x 4 PHY modes) at 20 dB SNR, RS FEC ON
    ax = axes[0, 0]
    gp_mat = np.array(
        [[lookup(c, p, True, ref_snr)["goodput_bps"] for p in phy_modes] for c in codecs]
    )
    im = ax.imshow(gp_mat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(phy_modes)))
    ax.set_xticklabels([format_phy_label(p) for p in phy_modes], rotation=18, ha="right", fontsize=7.8)
    ax.set_yticks(range(len(codecs)))
    ax.set_yticklabels([format_codec_label(c) for c in codecs], fontsize=7.9)
    ax.set_title(f"(a) Goodput (bps) @ {ref_snr} dB SNR (RS FEC)")
    ax.grid(False)
    for boundary in (0.5, 2.5, 5.5):
        if boundary < len(codecs) - 0.5:
            ax.axhline(boundary, color="white", linewidth=1.2, alpha=0.85)
    for i in range(gp_mat.shape[0]):
        for j in range(gp_mat.shape[1]):
            val = gp_mat[i, j]
            txt_color = "white" if val < 0.55 * gp_mat.max() else "black"
            ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=txt_color, fontsize=7.8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)

    # (b) PER (%) heatmap at 20 dB SNR, RS FEC ON
    ax = axes[0, 1]
    per_mat = np.array(
        [[100.0 * lookup(c, p, True, ref_snr)["per"] for p in phy_modes] for c in codecs]
    )
    im2 = ax.imshow(per_mat, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=100)
    ax.set_xticks(range(len(phy_modes)))
    ax.set_xticklabels([format_phy_label(p) for p in phy_modes], rotation=18, ha="right", fontsize=7.8)
    ax.set_yticks(range(len(codecs)))
    ax.set_yticklabels([format_codec_label(c) for c in codecs], fontsize=7.9)
    ax.set_title(f"(b) PER (%) @ {ref_snr} dB SNR (RS FEC)")
    ax.grid(False)
    for boundary in (0.5, 2.5, 5.5):
        if boundary < len(codecs) - 0.5:
            ax.axhline(boundary, color="white", linewidth=1.2, alpha=0.85)
    for i in range(per_mat.shape[0]):
        for j in range(per_mat.shape[1]):
            val = per_mat[i, j]
            txt_color = "white" if val > 72 or val < 18 else "black"
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_color, fontsize=7.8, fontweight="bold")
    cbar2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
    cbar2.ax.tick_params(labelsize=7.5)

    # (c) RS FEC ON vs OFF PER on Opus 24k
    ax = axes[0, 2]
    for phy_mode in phy_modes:
        st = PHY_STYLES[phy_mode]
        ys_on = [100.0 * lookup("opus_24k", phy_mode, True, s)["per"] for s in snr_list]
        ys_off = [100.0 * lookup("opus_24k", phy_mode, False, s)["per"] for s in snr_list]
        ax.plot(snr_list, ys_on, color=st["color"], marker=st["marker"], linestyle="-", label=f"{format_phy_label(phy_mode)} (FEC)")
        ax.plot(snr_list, ys_off, color=st["color"], marker=st["marker"], linestyle="--", alpha=0.65, markersize=4.0)
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("Packet Error Rate (%)")
    ax.set_title("(c) Opus 24k: PER (Solid=FEC, Dash=No FEC)")
    ax.set_ylim(-4, 106)
    ax.set_xticks(snr_list)
    ax.legend(loc="upper right", fontsize=7.0)

    # Give the AMR-WB rate sweep its own panels, keeping different denominators separate.
    path = results_dir / "extended" / "matrix.csv"
    matrix = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as fh:
            matrix = {(r["phy"], int(r["modem_input_bytes"]), float(r["amrwb_kbps"])): r
                      for r in csv.DictReader(fh) if float(r["snr_db"]) == 20}
    rates = sorted({key[2] for key in matrix})
    counts = {int(row["n"]) for row in matrix.values()}
    for col, size in enumerate((40, 52)):
        ax = axes[1, col]
        if len(rates) != 9 or len(counts) != 1 or any(
            (mode, size, rate) not in matrix for mode in phy_modes for rate in rates
        ):
            ax.axis("off")
            ax.text(.5, .5, "Run python -m benchmarks.extended first", ha="center",
                    va="center", transform=ax.transAxes)
            continue
        for mode in phy_modes:
            st = PHY_STYLES[mode]
            ys = [float(matrix[mode, size, rate]["per_pct"]) for rate in rates]
            ax.plot(range(len(rates)), ys, color=st["color"], marker=st["marker"],
                    label=format_phy_label(mode))
        ax.set_ylim(-4, 106)
        ax.set_xticks(range(len(rates)), [f"{rate:.2f}" for rate in rates], rotation=30)
        ax.set_xlabel("AMR-WB mode (kb/s), 20 dB SNR")
        ax.set_ylabel("Frame errors (%)")
        panel = "d" if col == 0 else "e"
        ax.set_title(f"({panel}) {size} B modem input, {min(counts)} trials per point")
        ax.legend(loc="center right", fontsize=7.0)

    # (f) Goodput vs SNR on Opus 24k (FEC ON vs OFF)
    ax = axes[1, 2]
    for phy_mode in phy_modes:
        st = PHY_STYLES[phy_mode]
        ys_on = [lookup("opus_24k", phy_mode, True, s)["goodput_bps"] for s in snr_list]
        ys_off = [lookup("opus_24k", phy_mode, False, s)["goodput_bps"] for s in snr_list]
        ax.plot(snr_list, ys_on, color=st["color"], marker=st["marker"], linestyle="-", label=f"{format_phy_label(phy_mode)} (FEC)")
        ax.plot(snr_list, ys_off, color=st["color"], marker=st["marker"], linestyle="--", alpha=0.65, markersize=4.0)
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("Effective Goodput (bps)")
    ax.set_title("(f) Opus 24k: Goodput (Solid=FEC, Dash=No FEC)")
    ax.set_xticks(snr_list)
    ax.legend(loc="upper left", fontsize=7.0)

    fig.suptitle(
        f"AHP modem comparison   |   Panels a, b, c and f use {payload_bytes} B inputs, {trials} trials per point",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    png_path, pdf_path = save_figure(fig, "fig2_phy_codec_comparison", figures_dir=figures_dir)

    # Best PHY per codec at 20 dB SNR (RS FEC ON)
    best_per_codec = {}
    for c in codecs:
        candidates = [lookup(c, p, True, ref_snr) for p in phy_modes]
        # Prefer PER <= 0.15 with highest goodput; fallback to highest goodput
        reliable = [x for x in candidates if x["per"] <= 0.15]
        winner = max(reliable, key=lambda x: x["goodput_bps"]) if reliable else max(candidates, key=lambda x: x["goodput_bps"])
        best_per_codec[c] = {
            "phy_mode": winner["phy_mode"],
            "goodput_bps": winner["goodput_bps"],
            "per": winner["per"],
            "ber": winner["ber"],
            "raw_bitrate_bps": winner["raw_bitrate_bps"],
        }

    elapsed = time.perf_counter() - t0
    return {
        "runtime_s": round(elapsed, 2),
        "csv_path": str(csv_path),
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
        "ref_snr_db": ref_snr,
        "raw_bitrates_bps": {
            p: round(create_modem(p, sample_rate=SAMPLE_RATE, use_fec=True, fec_nsym=fec_nsym).raw_bitrate_bps, 1)
            for p in phy_modes
        },
        "best_phy_per_codec_at_ref_snr": best_per_codec,
    }


if __name__ == "__main__":
    summary = run_phy_benchmark()
    print("Experiment 2 completed in", summary["runtime_s"], "s")
    print("Best PHY per codec:", summary["best_phy_per_codec_at_ref_snr"])
