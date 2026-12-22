"""Repeat the flight record, including all failed attempts in the output."""

import argparse
from pathlib import Path
import csv
from ahp.agent import run_ahp_session
from ahp.channel import create_codec, TelephonyChannel
from ahp.config import AHPConfig
from benchmarks.bench_e2e import build_agent_payloads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("results/extended/sessions.csv"))
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()
    msg = build_agent_payloads()["large_flight"]
    combos = [
        ("12.65", "mfsk"),
        ("12.65", "mfsk_fast"),
        ("15.85", "ofdm_dbpsk"),
        ("23.85", "ofdm_dbpsk"),
        ("23.85", "ofdm_dqpsk"),
    ]
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "amrwb_kbps",
                "phy",
                "seed",
                "snr_db",
                "exact_and_verified",
                "handshake_ms",
                "frames_total",
                "retransmitted",
                "failed_frames",
                "audio_s",
                "outcome",
                "delivered",
                "confirmed",
                "robust_retries",
                "timeouts",
            ]
        )
        for rate, phy in combos:
            ok_count = 0
            for i in range(args.n):
                seed = 12001 + i
                channel = TelephonyChannel(
                    codec=create_codec(f"amrwb_{rate}k"), bandpass=True, snr_db=20, seed=seed
                )
                config = AHPConfig(
                    phy_mode=phy,
                    use_fec=True,
                    fec_nsym=6,
                    compress=True,
                    cipher="chacha20",
                    chunk_size=40,
                    max_retries=5,
                )
                rx, metrics, _ = run_ahp_session(msg, channel, config=config, record_audio=False)
                exact = int(metrics.success and metrics.aead_verified and rx == msg)
                ok_count += exact
                writer.writerow(
                    [
                        rate,
                        phy,
                        seed,
                        20,
                        exact,
                        metrics.handshake_total_ms,
                        metrics.frames_total,
                        metrics.frames_retransmitted,
                        metrics.crc_failures,
                        metrics.total_audio_ms / 1000,
                        metrics.outcome,
                        metrics.delivered,
                        metrics.confirmed,
                        metrics.robust_retries,
                        metrics.timeout_retries,
                    ]
                )
                f.flush()
            print(rate, phy, ok_count, "/", args.n, flush=True)


if __name__ == "__main__":
    main()
