"""Extended 20 dB AMR-WB matrix, 40 B versus a full 52 B DATA frame."""

import argparse
import csv
import hashlib
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import scipy
from ahp.channel import create_codec
from ahp.config import SAMPLE_RATE as FS
from ahp.framing import encode_frame
from ahp.phy import create_modem
from ahp.types import AHPFrame, FrameType
from benchmarks.plotting import add_awgn, make_sync_chirp, measure_codec_delay_samples

RATES = (6.60, 8.85, 12.65, 14.25, 15.85, 18.25, 19.85, 23.05, 23.85)
MODES = ("mfsk", "mfsk_fast", "ofdm_dbpsk", "ofdm_dqpsk")
SEED = 20261221
SNR = 20
BATCH = 50


def build_modem(mode):
    return create_modem(mode, sample_rate=FS, use_fec=True, fec_nsym=6)


def run_phy(out, n):
    # Use identical 40-byte payloads across all profiles.
    rng = np.random.default_rng(SEED)
    payloads = [rng.bytes(40) for _ in range(n)]
    ref = make_sync_chirp(sample_rate=FS, duration_ms=40)
    pause = np.zeros(round(0.080 * FS), dtype=np.float32)
    gap = np.zeros(round(0.060 * FS), dtype=np.float32)
    pad = round(0.030 * FS)
    with (
        (out / "frames.csv").open("w", encoding="utf-8", newline="") as raw,
        (out / "matrix.csv").open("w", encoding="utf-8", newline="") as summary,
    ):
        detail = csv.writer(raw)
        brief = csv.writer(summary)
        detail.writerow(
            [
                "phy",
                "modem_input_bytes",
                "amrwb_kbps",
                "trial",
                "batch",
                "sync",
                "fec_fail",
                "exact",
            ]
        )
        brief.writerow(
            [
                "phy",
                "modem_input_bytes",
                "amrwb_kbps",
                "snr_db",
                "n",
                "errors",
                "per_pct",
                "burst_ms",
                "useful_40B_bps",
            ]
        )
        for mode in MODES:
            modem = build_modem(mode)
            for size in (40, 52):
                frames = (
                    payloads
                    if size == 40
                    else [
                        encode_frame(AHPFrame(FrameType.DATA, i % 16, 16, p))
                        for i, p in enumerate(payloads)
                    ]
                )
                assert all(len(p) == size for p in frames)
                # Pair noise draws across rates within each condition.
                noise = {r: np.random.default_rng([SEED, size, MODES.index(mode)]) for r in RATES}
                errors = dict.fromkeys(RATES, 0)
                duration = 0.0
                for first in range(0, n, BATCH):
                    pieces = [ref, pause]
                    cursor = len(ref) + len(pause)
                    spans = []
                    for i in range(first, min(first + BATCH, n)):
                        burst = modem.modulate(frames[i])
                        duration += len(burst) / FS
                        pieces.extend([burst, gap])
                        spans.append((i, cursor, cursor + len(burst)))
                        cursor += len(burst) + len(gap)
                    tx = np.concatenate(pieces + [pause])
                    for r in RATES:
                        rx = create_codec(f"amrwb_{r:.2f}k").process(tx, sample_rate=FS)
                        offset = measure_codec_delay_samples(rx, ref)
                        for i, left, right in spans:
                            s, e = left + offset, right + offset
                            rms = float(np.sqrt(np.mean(np.square(rx[s:e], dtype=np.float64))))
                            trial = add_awgn(
                                rx[s - pad : e + pad], snr_db=SNR, rng=noise[r], ref_rms=rms
                            )
                            data, info = modem.demodulate(trial)
                            ok = bool(info.get("sync_found") and data == frames[i])
                            errors[r] += int(not ok)
                            detail.writerow(
                                [
                                    mode,
                                    size,
                                    r,
                                    i,
                                    first // BATCH,
                                    int(info["sync_found"]),
                                    int(info.get("fec_failed", False)),
                                    int(ok),
                                ]
                            )
                for r in RATES:
                    brief.writerow(
                        [
                            mode,
                            size,
                            r,
                            SNR,
                            n,
                            errors[r],
                            round(100 * errors[r] / n, 3),
                            round(1000 * duration / n, 2),
                            round(320 * (n - errors[r]) / duration, 1),
                        ]
                    )
                raw.flush()
                summary.flush()
                print(mode, size, "errors", errors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=Path("results/extended"), type=Path)
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args()
    if args.n <= 0:
        parser.error("n must be positive")
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "environment.txt").open("w", encoding="utf-8") as log:
        print(
            "Python",
            platform.python_version(),
            "NumPy",
            np.__version__,
            "SciPy",
            scipy.__version__,
            file=log,
        )
        print(subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0], file=log)
        print("n", args.n, "batch", BATCH, "seed", SEED, "SNR dB", SNR, file=log)
        for src in sorted(list(Path("ahp").rglob("*.py")) + [Path("benchmarks/plotting.py")]):
            print(hashlib.sha256(src.read_bytes()).hexdigest(), src.as_posix(), file=log)
    run_phy(args.output, args.n)
    print("seconds", round(time.monotonic() - start, 1))
