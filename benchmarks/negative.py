"""Scan a local negative corpus. No audio or file paths are retained."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from ahp import AHPConfig
from ahp.handshake import GoertzelDetector
from ahp.media import decode_mulaw, encode_mulaw


def first_tone(detector, samples):
    """Prune windows by a necessary energy condition and verify candidates exactly.

    Use the same hop grid as detect_stream. The relaxed comparison makes the
    prefilter conservative near a threshold. Only the real detector counts hits.
    """
    width, hop = detector.window_size, detector.hop_size
    k = detector.config.detection_confirm_windows
    span = width + (k - 1) * hop
    if len(samples) < span:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(samples, width)[::hop]
    x = windows * np.hanning(width)
    energy = np.einsum("ij,ij->i", x, x)
    # Both sample rates have exactly 62.5 Hz per bin.
    bins = np.abs(np.fft.rfft(x, axis=1)[:, [30, 42, 34, 46]]) ** 2
    threshold = (detector.config.detection_energy_ratio - 1e-8) * width * energy / 2
    possible = (bins[:, 0] + bins[:, 1] >= threshold) | (bins[:, 2] + bins[:, 3] >= threshold)
    possible &= energy > 0
    runs = np.lib.stride_tricks.sliding_window_view(possible, k).all(axis=1)
    for index in np.flatnonzero(runs):
        start = int(index) * hop
        hit = detector.detect_stream(samples[start : start + span])
        if hit.detected:
            return hit.tone_type.name, start + hit.sample_index
    return None


def scan(root: Path, mulaw=False):
    sr = 8000 if mulaw else 16000
    detector = GoertzelDetector(AHPConfig(sample_rate=sr))
    samples = files = 0
    events = {"PROBE": 0, "ACK": 0}
    paths = [root] if root.is_file() else sorted(root.rglob("*"))
    for path in paths:
        if path.suffix.lower() not in {".wav", ".flac", ".ogg"}:
            continue
        files += 1
        tail = np.empty(0, dtype="float32")
        with sf.SoundFile(path) as f:
            for block in f.blocks(blocksize=f.samplerate * 10, dtype="float32", always_2d=True):
                x = block.mean(axis=1)
                if f.samplerate != sr:
                    x = resample_poly(x, sr, f.samplerate)
                if mulaw:
                    x = decode_mulaw(encode_mulaw(x))
                samples += len(x)
                remaining = np.concatenate((tail, x))
                while True:
                    hit = first_tone(detector, remaining)
                    if hit is None:
                        break
                    events[hit[0]] += 1
                    remaining = remaining[hit[1] :]
                # Keep the last two hops so hits can straddle read boundaries.
                tail = remaining[-2 * detector.hop_size :]
    if not samples:
        raise ValueError("No readable audio samples")
    hours = samples / sr / 3600
    return dict(
        files=files,
        hours=hours,
        sample_rate=sr,
        mulaw=mulaw,
        events=events,
        events_per_hour=sum(events.values()) / hours,
        poisson_upper95_zero=-math.log(0.05) / hours if not any(events.values()) else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("--mulaw", action="store_true")
    args = p.parse_args()
    print(json.dumps(scan(args.corpus, args.mulaw), indent=2))
