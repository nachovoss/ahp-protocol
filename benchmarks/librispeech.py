"""Run offline on the two extracted LibriSpeech clean evaluation splits."""

import argparse
import json
import math
from pathlib import Path

from benchmarks.negative import scan


def evaluate(root):
    results = {
        "corpus": "LibriSpeech ASR",
        "source": "https://www.openslr.org/12/",
        "unit": "non-overlapping detector decisions, per file",
        "paths": [],
    }
    for law in [False, True]:
        splits = {}
        for name, count in (("dev-clean", 2703), ("test-clean", 2620)):
            folder = root / name
            if len(list(folder.rglob("*.flac"))) != count:
                raise ValueError(f"Expected {count} FLACs in {folder}")
            row = scan(folder, law)
            if row["files"] != count:
                raise ValueError(f"Unexpected audio files in {folder}")
            splits[name] = row
            print(name, row, flush=True)
        hours = sum(part["hours"] for part in splits.values())
        events = sum(sum(part["events"].values()) for part in splits.values())
        results["paths"].append(
            dict(
                processing="8 kHz G.711 mu-law round trip" if law else "16 kHz PCM",
                splits=splits,
                hours=hours,
                events=events,
                events_per_hour=events / hours,
                poisson_upper95_zero=-math.log(0.05) / hours if events == 0 else None,
            )
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing dev-clean and test-clean")
    parser.add_argument("--out", type=Path, default=Path("results/librispeech.json"))
    args = parser.parse_args()
    report = evaluate(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
