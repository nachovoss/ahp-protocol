"""Shared matplotlib styling and output helpers for AHP benchmark figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Colorblind-safe Okabe-Ito palette
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#7F7F7F",
}

CODEC_LABELS = {
    "pcm": "PCM (16 kHz)",
    "g711_ulaw": "G.711 μ-law",
    "g711_alaw": "G.711 A-law",
    "opus_12k": "Opus 12 kbps",
    "opus_16k": "Opus 16 kbps",
    "opus_24k": "Opus 24 kbps",
    "opus_32k": "Opus 32 kbps",
    "opus_48k": "Opus 48 kbps",
    "amrwb_12.65k": "AMR-WB 12.65k",
    "amrwb_15.85k": "AMR-WB 15.85k",
    "amrwb_23.85k": "AMR-WB 23.85k",
}

CODEC_STYLES = {
    "pcm": {"color": OKABE_ITO["black"], "marker": "o", "linestyle": "-"},
    "g711_ulaw": {"color": OKABE_ITO["vermilion"], "marker": "s", "linestyle": "-"},
    "g711_alaw": {"color": OKABE_ITO["orange"], "marker": "D", "linestyle": "--"},
    "opus_16k": {"color": OKABE_ITO["purple"], "marker": "^", "linestyle": "-"},
    "opus_24k": {"color": OKABE_ITO["blue"], "marker": "v", "linestyle": "-"},
    "opus_32k": {"color": OKABE_ITO["green"], "marker": "P", "linestyle": "-."},
    "amrwb_12.65k": {"color": OKABE_ITO["orange"], "marker": "X", "linestyle": "--"},
    "amrwb_15.85k": {"color": OKABE_ITO["sky"], "marker": "h", "linestyle": ":"},
    "amrwb_23.85k": {"color": OKABE_ITO["green"], "marker": "D", "linestyle": ":"},
}

PHY_LABELS = {
    "mfsk": "16-FSK (MFSK)",
    "mfsk_fast": "2×8-FSK (Fast)",
    "ofdm_dbpsk": "D-OFDM (DBPSK)",
    "ofdm_dqpsk": "D-OFDM (DQPSK)",
}

PHY_STYLES = {
    "mfsk": {"color": OKABE_ITO["blue"], "marker": "o"},
    "mfsk_fast": {"color": OKABE_ITO["sky"], "marker": "^"},
    "ofdm_dbpsk": {"color": OKABE_ITO["green"], "marker": "s"},
    "ofdm_dqpsk": {"color": OKABE_ITO["vermilion"], "marker": "D"},
}


def ensure_dirs() -> tuple[Path, Path]:
    """Ensure results/ and results/figures/ directories exist."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR, FIGURES_DIR


def apply_paper_style() -> None:
    """Apply clean IEEE/ACM publication-grade matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#D9D9D9",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: str, figures_dir: Path | None = None) -> tuple[Path, Path]:
    """Save figure as both 300-DPI PNG and vector PDF."""
    if figures_dir is None:
        _, figures_dir = ensure_dirs()
    else:
        figures_dir.mkdir(parents=True, exist_ok=True)

    png_path = figures_dir / f"{stem}.png"
    pdf_path = figures_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return png_path, pdf_path


def format_codec_label(spec: str) -> str:
    """Return human-readable label for a codec spec."""
    return CODEC_LABELS.get(spec, spec)


def format_phy_label(spec: str) -> str:
    """Return human-readable label for a PHY mode spec."""
    return PHY_LABELS.get(spec, spec)


def make_sync_chirp(
    sample_rate: int = 16000,
    duration_ms: float = 40.0,
    f0: float = 2800.0,
    f1: float = 500.0,
) -> "object":
    """Generate a Hann-tapered linear FM down-chirp for batch codec alignment.

    Uses a descending sweep (2800 -> 500 Hz) so it stays orthogonal to the
    ascending modem sync preambles (500 -> 2800 Hz).
    """
    import numpy as np

    n = int(round(sample_rate * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sample_rate
    duration_s = n / sample_rate
    k = (f1 - f0) / duration_s
    phase = 2.0 * np.pi * (f0 * t + 0.5 * k * t * t)
    chirp = 0.7 * np.sin(phase) * np.hanning(n)
    return chirp.astype(np.float32)


def measure_codec_delay_samples(
    rx_audio: "object",
    ref_chirp: "object",
    max_search_samples: int = 1200,
) -> int:
    """Estimate leading codec lookahead delay (in samples) via cross-correlation."""
    import numpy as np
    from scipy.signal import correlate

    search_len = min(len(rx_audio), len(ref_chirp) + max_search_samples)
    seg = np.asarray(rx_audio[:search_len], dtype=np.float64)
    ref = np.asarray(ref_chirp, dtype=np.float64)
    if len(seg) < len(ref):
        return 0
    corr = correlate(seg, ref, mode="valid")
    peak_idx = int(np.argmax(np.abs(corr)))
    return peak_idx


def add_awgn(
    signal: "object",
    snr_db: float,
    rng: "object",
    ref_rms: float | None = None,
) -> "object":
    """Add calibrated additive white Gaussian noise relative to ref_rms (or signal RMS)."""
    import numpy as np

    sig = np.asarray(signal, dtype=np.float32)
    if ref_rms is None:
        ref_rms = float(np.sqrt(np.mean(np.square(sig, dtype=np.float64))))
    if ref_rms <= 1e-12:
        return sig.copy()
    noise_rms = ref_rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=sig.shape).astype(np.float32)
    return np.clip(sig + noise, -1.0, 1.0).astype(np.float32)
