"""Exchange actual PCM bursts with the independent Node callee."""

import base64
import json
from pathlib import Path
import shutil
import subprocess

import cbor2
import numpy as np
import pytest

from ahp import AHPConfig, Endpoint


@pytest.mark.skipif(not shutil.which("node"), reason="Node 24 required for TypeScript test")
@pytest.mark.parametrize("record", [{"k": 3}, {"code": "MAD" * 180, "items": list(range(60))}])
def test_typescript_callee(record):
    if int(subprocess.check_output(["node", "-p", "process.versions.node.split('.')[0]"])) < 24:
        pytest.skip("Node 24+ required")
    script = Path(__file__).resolve().parents[1] / "examples" / "interop" / "receiver.mts"
    a = Endpoint(True, AHPConfig(sample_rate=8000, phy_mode="ofdm_dbpsk"))
    tx = a.start(record)
    now = 0
    with subprocess.Popen(
        ["node", str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as peer:
        try:
            for _ in range(24):
                assert tx is not None
                raw = np.rint(tx.pcm * 32767).astype("<i2").tobytes()
                peer.stdin.write(base64.b64encode(raw) + b"\n")
                peer.stdin.flush()
                msg = json.loads(peer.stdout.readline())
                pcm = (
                    np.frombuffer(base64.b64decode(msg["pcm"]), dtype="<i2").astype(np.float32)
                    / 32768
                )
                now += (len(tx.pcm) + len(pcm)) / 8
                tx = a.receive(pcm, now)
                if a.confirmed:
                    break
            assert a.confirmed and a.modem.name == "mfsk"
            assert cbor2.loads(bytes.fromhex(msg["cbor"])) == record
        finally:
            peer.stdin.close()
            peer.wait(timeout=5)
