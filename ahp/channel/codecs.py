"""Telephony and VoIP codec implementations backed by ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

try:
    import soundfile as sf  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional [bench] extra
    sf = None  # type: ignore[assignment]

from ahp.channel.base import BaseCodec
from ahp.config import SAMPLE_RATE

_OPUS_SUPPORTED_RATES = (8000, 12000, 16000, 24000, 48000)
_AMRWB_VALID_BITRATES_KBPS: tuple[float, ...] = (
    6.60,
    8.85,
    12.65,
    14.25,
    15.85,
    18.25,
    19.85,
    23.05,
    23.85,
)


def _ensure_float32_1d(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D audio array, got shape {arr.shape}")
    return np.clip(arr, -1.0, 1.0)


def _match_length(audio: np.ndarray, target_len: int) -> np.ndarray:
    if audio.size == target_len:
        return audio
    if audio.size > target_len:
        return audio[:target_len]
    padded = np.zeros(target_len, dtype=np.float32)
    padded[: audio.size] = audio
    return padded


def _find_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable was not found on PATH.")
    return ffmpeg


def _write_pcm16_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    if sf is not None:
        sf.write(str(path), audio, sample_rate, subtype="PCM_16")
        return
    pcm16 = np.clip(np.round(audio * 32768.0), -32768.0, 32767.0).astype(np.int16)
    wavfile.write(str(path), sample_rate, pcm16)


def _read_float32_wav(path: Path) -> np.ndarray:
    if sf is not None:
        decoded, _ = sf.read(str(path), dtype="float32", always_2d=False)
        return np.asarray(decoded, dtype=np.float32).reshape(-1)
    _sr, data = wavfile.read(str(path))
    arr = np.asarray(data)
    if arr.ndim > 1:
        arr = arr[:, 0]
    if np.issubdtype(arr.dtype, np.integer):
        return (arr.astype(np.float32) / 32768.0).reshape(-1)
    return arr.astype(np.float32).reshape(-1)


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed with code {proc.returncode}: {' '.join(cmd)}\n{proc.stderr.strip()}"
        )


class PCMCodec(BaseCodec):
    """Transparent uncompressed PCM pass-through."""

    name = "pcm"

    def process(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        _ = sample_rate
        return _ensure_float32_1d(audio).copy()


class G711Codec(BaseCodec):
    """ITU-T G.711 (8 kHz mu-law or A-law) codec executed via ffmpeg."""

    def __init__(self, variant: str = "ulaw") -> None:
        normalized = variant.lower().strip()
        if normalized not in ("ulaw", "alaw"):
            raise ValueError(f"Unsupported G.711 variant {variant!r}; expected 'ulaw' or 'alaw'.")
        self.variant = normalized
        self.name = f"g711_{normalized}"
        self._ffmpeg_codec = "pcm_mulaw" if normalized == "ulaw" else "pcm_alaw"

    def process(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        src = _ensure_float32_1d(audio)
        if src.size == 0:
            return np.zeros(0, dtype=np.float32)

        ffmpeg = _find_ffmpeg()
        with tempfile.TemporaryDirectory(prefix="ahp_g711_") as tmpdir:
            tmp = Path(tmpdir)
            in_wav = tmp / "in.wav"
            enc_wav = tmp / "enc.wav"
            dec_wav = tmp / "dec.wav"

            _write_pcm16_wav(in_wav, src, sample_rate)
            _run_ffmpeg(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(in_wav),
                    "-ac",
                    "1",
                    "-ar",
                    "8000",
                    "-c:a",
                    self._ffmpeg_codec,
                    str(enc_wav),
                ]
            )
            _run_ffmpeg(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(enc_wav),
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    str(dec_wav),
                ]
            )
            decoded = _read_float32_wav(dec_wav)

        out = _match_length(np.asarray(decoded, dtype=np.float32).reshape(-1), src.size)
        return np.clip(out, -1.0, 1.0).astype(np.float32)


class OpusCodec(BaseCodec):
    """Opus VoIP/audio codec executed via ffmpeg libopus."""

    def __init__(self, bitrate_kbps: int = 24, application: str = "voip") -> None:
        if bitrate_kbps <= 0:
            raise ValueError("bitrate_kbps must be positive.")
        if application not in ("voip", "audio", "lowdelay"):
            raise ValueError(
                f"Unsupported Opus application {application!r}; expected 'voip', 'audio', or 'lowdelay'."
            )
        self.bitrate_kbps = int(bitrate_kbps)
        self.application = application
        self.name = f"opus_{self.bitrate_kbps}k"

    def process(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        src = _ensure_float32_1d(audio)
        if src.size == 0:
            return np.zeros(0, dtype=np.float32)

        ffmpeg = _find_ffmpeg()
        enc_rate = sample_rate if sample_rate in _OPUS_SUPPORTED_RATES else 16000
        with tempfile.TemporaryDirectory(prefix="ahp_opus_") as tmpdir:
            tmp = Path(tmpdir)
            in_wav = tmp / "in.wav"
            enc_ogg = tmp / "enc.ogg"
            dec_wav = tmp / "dec.wav"

            _write_pcm16_wav(in_wav, src, sample_rate)
            _run_ffmpeg(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(in_wav),
                    "-ac",
                    "1",
                    "-ar",
                    str(enc_rate),
                    "-c:a",
                    "libopus",
                    "-b:a",
                    f"{self.bitrate_kbps}k",
                    "-application",
                    self.application,
                    "-frame_duration",
                    "20",
                    str(enc_ogg),
                ]
            )
            _run_ffmpeg(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(enc_ogg),
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    str(dec_wav),
                ]
            )
            decoded = _read_float32_wav(dec_wav)

        out = _match_length(np.asarray(decoded, dtype=np.float32).reshape(-1), src.size)
        return np.clip(out, -1.0, 1.0).astype(np.float32)


class AMRWBCodec(BaseCodec):
    """3GPP AMR-WB (G.722.2) VoLTE HD-Voice codec executed via ffmpeg libvo_amrwbenc."""

    def __init__(self, bitrate_kbps: float = 12.65) -> None:
        rate = round(float(bitrate_kbps), 2)
        if rate not in _AMRWB_VALID_BITRATES_KBPS:
            valid = ", ".join(f"{r:.2f}" for r in _AMRWB_VALID_BITRATES_KBPS)
            raise ValueError(
                f"Unsupported AMR-WB bitrate {bitrate_kbps!r} kbps; expected one of: {valid}."
            )
        self.bitrate_kbps = rate
        self.name = f"amrwb_{rate:.2f}k"

    def process(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        src = _ensure_float32_1d(audio)
        if src.size == 0:
            return np.zeros(0, dtype=np.float32)

        ffmpeg = _find_ffmpeg()
        with tempfile.TemporaryDirectory(prefix="ahp_amrwb_") as tmpdir:
            tmp = Path(tmpdir)
            in_wav = tmp / "in.wav"
            enc_3gp = tmp / "enc.3gp"
            dec_wav = tmp / "dec.wav"

            _write_pcm16_wav(in_wav, src, sample_rate)
            _run_ffmpeg(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(in_wav),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "libvo_amrwbenc",
                    "-b:a",
                    f"{self.bitrate_kbps:.2f}k",
                    str(enc_3gp),
                ]
            )
            _run_ffmpeg(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(enc_3gp),
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    str(dec_wav),
                ]
            )
            decoded = _read_float32_wav(dec_wav)

        out = _match_length(np.asarray(decoded, dtype=np.float32).reshape(-1), src.size)
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def create_codec(spec: str) -> BaseCodec:
    """Instantiate a codec from a canonical specification string.

    Supported specs: ``pcm``, ``g711_ulaw``, ``g711_alaw``,
    ``opus_12k``, ``opus_16k``, ``opus_24k``, ``opus_32k``, ``opus_48k``,
    ``amrwb`` (alias for ``12.65k``), and ``amrwb_<rate>k`` for all 3GPP TS 26.171 rates.
    """
    key = spec.lower().strip()
    if key == "pcm":
        return PCMCodec()
    if key == "g711_ulaw":
        return G711Codec(variant="ulaw")
    if key == "g711_alaw":
        return G711Codec(variant="alaw")
    opus_map = {
        "opus_12k": 12,
        "opus_16k": 16,
        "opus_24k": 24,
        "opus_32k": 32,
        "opus_48k": 48,
    }
    if key in opus_map:
        return OpusCodec(bitrate_kbps=opus_map[key])
    if key == "amrwb":
        return AMRWBCodec(bitrate_kbps=12.65)
    amrwb_map = {f"amrwb_{rate:.2f}k": rate for rate in _AMRWB_VALID_BITRATES_KBPS}
    if key in amrwb_map:
        return AMRWBCodec(bitrate_kbps=amrwb_map[key])
    raise ValueError(
        f"Unknown codec spec {spec!r}. Supported: pcm, g711_ulaw, g711_alaw, "
        "opus_12k, opus_16k, opus_24k, opus_32k, opus_48k, amrwb, "
        + ", ".join(amrwb_map.keys())
        + "."
    )
