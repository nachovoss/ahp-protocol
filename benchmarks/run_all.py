"""Run all AHP draft 3 benchmark experiments and write results/summary.json."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Allow direct execution via `python benchmarks/run_all.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_arq import run_arq_benchmark
from benchmarks.bench_e2e import run_e2e_benchmark
from benchmarks.bench_handshake import run_handshake_benchmark
from benchmarks.bench_phy import run_phy_benchmark
from benchmarks.plotting import ensure_dirs


def main() -> int:
    """Execute Experiments 1-4 and save consolidated summary.json."""
    t_start = time.perf_counter()
    results_dir, _ = ensure_dirs()

    print("=== AHP draft 3 Benchmark Suite ===")

    print("\n[1/4] Running Experiment 1: Acoustic discovery (detection, latency, false alarms)...")
    exp1 = run_handshake_benchmark()
    print(f"      Done in {exp1['runtime_s']:.2f} s -> {exp1['figure_png']}")

    print("\n[2/4] Running Experiment 2: PHY x Voice Codec x RS FEC...")
    exp2 = run_phy_benchmark()
    print(f"      Done in {exp2['runtime_s']:.2f} s -> {exp2['figure_png']}")

    print("\n[3/4] Running Experiment 3: Stop-and-wait retry vs. Restart-from-0...")
    exp3 = run_arq_benchmark()
    print(f"      Done in {exp3['runtime_s']:.2f} s -> {exp3['figure_png']}")

    print("\n[4/4] Running Experiment 4: E2E AHP vs. Voice AI + Compression & Ciphers...")
    exp4 = run_e2e_benchmark()
    print(f"      Done in {exp4['runtime_s']:.2f} s -> {exp4['figure_png']}")

    total_runtime = round(time.perf_counter() - t_start, 2)

    # Extract spec compliance checks across all measured E2E sessions
    successful_e2e = [r for r in exp4["e2e_rows"] if r["method"].startswith("ahp_") and r["success"]]
    max_ctx_switch_ms = max((float(r["context_switch_ms"]) for r in successful_e2e), default=None)
    max_disconnect_ms = max((float(r["disconnect_ms"]) for r in successful_e2e), default=None)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_s": total_runtime,
        "spec_compliance": {
            "handshake_detection_lt_50ms": exp1["spec_50ms_compliant"],
            "context_switch_lt_100ms": (max_ctx_switch_ms is not None and max_ctx_switch_ms < 100.0),
            "max_context_switch_ms": max_ctx_switch_ms,
            "disconnect_lt_50ms": (max_disconnect_ms is not None and max_disconnect_ms < 50.0),
            "max_disconnect_ms": max_disconnect_ms,
            "all_successful_e2e_aead_verified": bool(successful_e2e) and all(r["aead_verified"] for r in successful_e2e),
        },
        "exp1_handshake": exp1,
        "exp2_phy": exp2,
        "exp3_arq": exp3,
        "exp4_e2e": {k: v for k, v in exp4.items() if k != "e2e_rows"},
    }

    for group in summary.values():
        if isinstance(group, dict):
            for k, v in group.items():
                if isinstance(v, str) and v.startswith(str(REPO_ROOT)):
                    group[k] = Path(v).relative_to(REPO_ROOT).as_posix()
    summary_path = results_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Completed in {total_runtime:.2f} s ===")
    print(f"Summary saved to: {summary_path}")
    print("Timing targets and verification:", json.dumps(summary["spec_compliance"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
