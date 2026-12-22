"""Generate PUBLIC, predictable test fixtures. Never install these keys in a service."""

import json
from pathlib import Path
import wave
import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from ahp import AHPConfig, Endpoint
from ahp.phy import create_modem

ROOT = Path(__file__).resolve().parents[1] / "test_vectors"


def generate(out=ROOT):
    out.mkdir(exist_ok=True, parents=True)
    msg = {"ref": "AHP-003", "seats": 2}
    cfg = AHPConfig(sample_rate=8000)
    a, b = Endpoint(True, cfg), Endpoint(False, cfg)
    seeds = [bytes(range(32)), bytes(range(32, 64))]
    for ep, seed in zip((a, b), seeds):
        ep.crypto._private_key = X25519PrivateKey.from_private_bytes(seed)
    trace = []
    output = {
        "warning": "Public test keys only",
        "input": msg,
        "sample_rate": 8000,
        "private_test_keys": [k.hex() for k in seeds],
        "public_keys": [ep.crypto.public_key_bytes().hex() for ep in (a, b)],
        "bursts": trace,
    }
    tx, receiver, now = a.start(msg), b, 0
    while tx is not None:
        fn = f"{len(trace):02d}_{tx.kind.lower()}.wav"
        with wave.open(str(out / fn), "wb") as w:
            w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            w.writeframes(np.rint(tx.pcm * 32767).astype("<i2").tobytes())
        trace.append(
            dict(
                wav=fn,
                kind=tx.kind,
                wire=tx.wire.hex(),
                rs=a.base.framer.encode(tx.wire).hex() if tx.wire else "",
            )
        )
        now += len(tx.pcm) / 8
        tx = receiver.receive(tx.pcm, now)
        receiver = a if receiver is b else b
    assert a.confirmed and b.record == msg
    output.update(
        aad_prefix=a.aad.hex(), cbor=a.packed.hex(), data_ciphertext=b"".join(b.chunks).hex()
    )
    output["profiles"] = {}
    for rate in (8000, 16000):
        for mode in cfg.supported_phys:
            modem = create_modem(mode, rate)
            output["profiles"][f"{mode}_{rate}"] = len(
                modem.modulate(bytes.fromhex(trace[4]["wire"]))
            )
    (out / "session.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
