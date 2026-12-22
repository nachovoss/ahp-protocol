"""Conformance and failure cases for the two independent draft-3 endpoints."""

import numpy as np
import pytest

from ahp import Endpoint, AHPConfig
from ahp.agent import run_ahp_session
from ahp.channel import TelephonyChannel, create_codec
from ahp.media import AudioStream, encode_mulaw, decode_mulaw
from ahp.phy import SUPPORTED_PHY_MODES, create_modem

MSG = {"id": "T-485", "count": 4}


def simulate(**kwargs):
    return run_ahp_session(MSG, TelephonyChannel(create_codec("pcm")), **kwargs)


@pytest.mark.parametrize(
    "kind", ["EOF", "EOF_ACK", "ACK", "KEY_EXCHANGE", "DATA", "TONE_ACK", "PROBE"]
)
def test_silence_never_confirms(kind):
    recovered, report, _ = simulate(mute={kind})
    assert not report.confirmed and not report.success
    assert report.delivered == (kind == "EOF_ACK")
    assert (recovered == MSG) == report.delivered
    if report.delivered:
        assert report.outcome == "unconfirmed"
    assert report.total_audio_ms < 60000


@pytest.mark.parametrize("kind", ["EOF", "EOF_ACK", "ACK", "KEY_EXCHANGE"])
def test_lost_control_retry_is_idempotent(kind):
    data, report, _ = simulate(mute_once={kind})
    assert report.confirmed and report.delivered and data == MSG
    assert report.timeout_retries >= 1


def test_lost_nack_cannot_advance_sender():
    _, m, _ = simulate(drop_frame_indices={0}, mute={"RESUME_REQUEST"})
    assert m.success and m.timeout_retries == 1 and m.resume_requests == 1
    _, m, _ = simulate(
        drop_frame_indices={0}, mute={"RESUME_REQUEST"}, config=AHPConfig(max_retries=0)
    )
    assert not m.success and m.frames_sent == 1


def test_no_out_of_band_parameters_or_peer_claims():
    a = AHPConfig(phy_mode="ofdm_dqpsk", chunk_size=19, peer_secret=b"p" * 32)
    b = AHPConfig(supported_phys=("mfsk",), peer_secret=b"p" * 32)
    data, m, _ = simulate(config=a, receiver_config=b)
    assert m.success and data == MSG and m.phy_name == "mfsk"
    assert not m.compressed and m.payload_raw_bytes == m.payload_compressed_bytes
    for secret in (None, b"x" * 32):
        b.peer_secret = secret
        data, m, _ = simulate(config=a, receiver_config=b)
        assert not m.success and not m.frames_sent and data is None


def test_role_and_time_invariants():
    with pytest.raises(ValueError):
        Endpoint(False).start(MSG)
    caller = Endpoint(True)
    probe = caller.start(MSG)
    assert caller.receive(probe.pcm, 160) is None
    assert caller.tick(660) is None and caller.phase == "fallback"
    assert caller.cooldown_until == 10660
    with pytest.raises(ValueError):
        caller.tick(500)


@pytest.mark.parametrize("mode", SUPPORTED_PHY_MODES)
def test_8k_g711_stream_without_shared_boundaries(mode):
    cfg = AHPConfig(sample_rate=8000, phy_mode=mode)
    a, b = (
        AudioStream(Endpoint(True, cfg)),
        AudioStream(Endpoint(False, AHPConfig(sample_rate=8000))),
    )
    assert create_modem(mode, 8000).raw_bitrate_bps == create_modem(mode).raw_bitrate_bps
    pkt = a.endpoint.start(MSG)
    target = b
    clock = 0
    for _ in range(24):
        assert pkt is not None
        media = np.pad(decode_mulaw(encode_mulaw(pkt.pcm)), (73, 960))
        response = None
        for start in range(0, len(media), 137):
            block = media[start : start + 137]
            clock += len(block) / 8
            response = target.feed(block, clock)
            if response or a.endpoint.confirmed:
                break
        if a.endpoint.confirmed:
            break
        pkt = response
        target = a if target is b else b
    assert a.endpoint.confirmed and b.endpoint.record == MSG


def test_robust_retry_only_after_loss():
    data, m, _ = simulate(config=AHPConfig(phy_mode="ofdm_dbpsk"), drop_frame_indices={0})
    assert data == MSG and m.robust_retries == 1 and m.success


def test_corrupt_or_late_reply_never_implies_success():
    a, b = Endpoint(True), Endpoint(False)
    turn = a.start(MSG)
    target = b
    now = 0
    while turn.kind != "ACK":
        now += len(turn.pcm) / 16
        turn = target.receive(turn.pcm, now)
        target = a if target is b else b
    from ahp.types import AHPFrame, FrameType

    fake = b._encode(AHPFrame(FrameType.ACK, 0, turn.frame.total_seqs, bytes(28)))
    assert a.receive(fake.pcm, now + 1010) is None
    assert a.index == 0 and not a.confirmed
    retry = a.tick(a.deadline)
    assert retry.frame.seq_num == 0
