import base64
import json
import wave

import numpy as np
import pytest

from ahp import AHPConfig, Endpoint
from ahp.framing import decode_frame
from ahp.media import AudioStream, encode_mulaw, decode_mulaw
from ahp.phy import create_modem
from examples.adapters import twilio
from benchmarks.vectors import generate, ROOT
from benchmarks.negative import scan


def test_vectors(tmp_path):
    generate(tmp_path)
    assert (tmp_path / "session.json").read_text() == (ROOT / "session.json").read_text()
    session = json.loads((ROOT / "session.json").read_text())
    for item in session["bursts"]:
        with wave.open(str(ROOT / item["wav"]), "rb") as wav:
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        if item["wire"]:
            wire, info = create_modem("mfsk", 8000).demodulate(samples.astype(np.float32) / 32768)
            assert info["sync_found"] and wire.hex() == item["wire"]
            assert decode_frame(wire).frame_type.name == item["kind"]


def test_corpus_finds_reference_tone():
    assert scan(ROOT / "00_probe.wav", True)["events"]["PROBE"] >= 1


def test_mulaw_known_values_and_twilio_loopback():
    assert np.array_equal(decode_mulaw(bytes([0, 128, 255, 127])) * 32768, [-32124, 32124, 0, 0])
    assert encode_mulaw(np.array([-1.0, 1.0, 0.0])) == bytes([0, 128, 255])
    callee = AudioStream(Endpoint(False, AHPConfig(sample_rate=8000)))
    caller = Endpoint(True, AHPConfig(sample_rate=8000))
    probe = caller.start({"hello": 1})
    raw = encode_mulaw(probe.pcm) + bytes([255]) * 160
    responses = []
    for i in range(0, len(raw), 160):
        message = {
            "event": "media",
            "streamSid": "test",
            "media": {"payload": base64.b64encode(raw[i : i + 160]).decode()},
        }
        reply = twilio(callee, "test", message, 20 + i / 8)
        if reply:
            responses.append(reply)
    assert len(responses) == 1
    decoded = base64.b64decode(responses[0]["media"]["payload"])
    assert caller.receive(decode_mulaw(decoded), 350).kind == "KEY_EXCHANGE"
    with pytest.raises(ValueError):
        twilio(callee, "other", message, 400)


@pytest.mark.parametrize("rate", [8000, 16000])
def test_negative_prefilter_preserves_detector_decisions(rate):
    from ahp import ToneType
    from ahp.handshake import GoertzelDetector, generate_tone
    from benchmarks.negative import first_tone

    detector = GoertzelDetector(AHPConfig(sample_rate=rate))
    rng = np.random.default_rng(42)
    for tone in (ToneType.PROBE, ToneType.ACK):
        for gain in (0, 0.1, 0.3, 0.9):
            segment = generate_tone(tone, sample_rate=rate)
            x = np.pad(gain * segment, (157, 125)) + rng.normal(0, 0.09, len(segment) + 282)
            x = x.astype(np.float32)
            expected = detector.detect_stream(x)
            first = (expected.tone_type.name, expected.sample_index) if expected.detected else None
            assert first_tone(detector, x) == first


def test_corpus_finds_tone_crossing_block_boundary(tmp_path):
    import soundfile as sf
    from ahp import ToneType
    from ahp.handshake import generate_tone

    # Only one full window before the boundary, so confirmation needs both blocks.
    signal = np.pad(generate_tone(ToneType.PROBE)[:384], (160000 - 256, 200))
    path = tmp_path / "boundary.wav"
    sf.write(path, signal, 16000)
    assert scan(path)["events"]["PROBE"] == 1
