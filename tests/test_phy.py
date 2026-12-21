"""Tests for Reed-Solomon FEC and AHP physical-layer modems."""

from __future__ import annotations

import numpy as np
import pytest

from ahp.channel import TelephonyChannel, create_codec
from ahp.phy import (
    BaseModem,
    MFSKModem,
    OFDMModem,
    ReedSolomonCodec,
    SUPPORTED_PHY_MODES,
    create_modem,
)


def _corrupt_bytes(data: bytes, positions: list[int], rng: np.random.Generator) -> bytes:
    buf = bytearray(data)
    for pos in positions:
        delta = int(rng.integers(1, 256))
        buf[pos] ^= delta
    return bytes(buf)


def test_rs_roundtrip_and_error_correction() -> None:
    rng = np.random.default_rng(123)
    for nsym in (4, 6, 10):
        codec = ReedSolomonCodec(nsym=nsym)
        max_t = nsym // 2
        for payload_len in (1, 2, 16, 40, 200, 255 - nsym, 300, 520):
            payload = bytes(rng.integers(0, 256, size=payload_len, dtype=np.uint8).tolist())
            encoded = codec.encode(payload)
            assert len(encoded) == codec.encoded_length(payload_len)

            # No errors.
            dec, corr = codec.decode(encoded)
            assert dec == payload
            assert corr == 0

            # Exactly max_t errors in the first block (covering header/boundary/parity).
            first_block_len = min(len(encoded), 255)
            pos = sorted(rng.choice(first_block_len, size=max_t, replace=False).tolist())
            corrupted = _corrupt_bytes(encoded, pos, rng)
            dec, corr = codec.decode(corrupted)
            assert dec == payload
            assert corr == max_t

            # Multi-block: inject max_t errors into every block.
            if len(encoded) > 255:
                all_pos: list[int] = []
                for start in range(0, len(encoded), 255):
                    blk_len = min(255, len(encoded) - start)
                    all_pos.extend(
                        (start + p for p in rng.choice(blk_len, size=max_t, replace=False).tolist())
                    )
                corrupted = _corrupt_bytes(encoded, all_pos, rng)
                dec, corr = codec.decode(corrupted)
                assert dec == payload
                assert corr == len(all_pos)

            # Exceeding max_t in the first block: for shortened blocks the
            # bounded-distance decoder reliably raises ValueError; on full
            # RS(255, k) blocks with small nsym, rare miscorrection to a
            # neighboring valid codeword is mathematically possible (caught
            # by AHP's outer CRC-32).
            bad_pos = sorted(rng.choice(first_block_len, size=max_t + 1, replace=False).tolist())
            too_corrupted = _corrupt_bytes(encoded, bad_pos, rng)
            if first_block_len <= 64 and nsym >= 6:
                with pytest.raises(ValueError):
                    codec.decode(too_corrupted)
            else:
                try:
                    bad_dec, _ = codec.decode(too_corrupted)
                    assert bad_dec != payload
                except ValueError:
                    pass


def test_rs_empty_and_zero_nsym() -> None:
    rs6 = ReedSolomonCodec(nsym=6)
    assert rs6.encode(b"") == b""
    assert rs6.decode(b"") == (b"", 0)

    rs0 = ReedSolomonCodec(nsym=0)
    raw = b"no-fec-test"
    assert rs0.encode(raw) == raw
    assert rs0.decode(raw) == (raw, 0)


def test_factory_and_metadata() -> None:
    for mode in SUPPORTED_PHY_MODES:
        modem = create_modem(mode)
        assert isinstance(modem, BaseModem)
        assert modem.name == mode
        assert modem.raw_bitrate_bps > 0.0
        assert modem.estimate_duration_ms(40) > 0.0

    with pytest.raises(ValueError):
        create_modem("nonexistent_phy")

    assert isinstance(create_modem("mfsk"), MFSKModem)
    assert isinstance(create_modem("ofdm_dbpsk"), OFDMModem)


@pytest.mark.parametrize("phy_mode", SUPPORTED_PHY_MODES)
@pytest.mark.parametrize("use_fec", [False, True])
@pytest.mark.parametrize("lead_samples,tail_samples", [(0, 0), (37, 120), (360, 500), (1537, 2048)])
def test_modem_roundtrip_with_padding(
    phy_mode: str,
    use_fec: bool,
    lead_samples: int,
    tail_samples: int,
) -> None:
    modem = create_modem(phy_mode, use_fec=use_fec, fec_nsym=6)
    payload = bytes(range(64))
    tx = modem.modulate(payload)
    assert tx.dtype == np.float32
    assert tx.ndim == 1
    assert float(np.max(np.abs(tx))) <= 1.0

    rx = np.concatenate(
        [np.zeros(lead_samples, dtype=np.float32), tx, np.zeros(tail_samples, dtype=np.float32)]
    )
    decoded, info = modem.demodulate(rx)
    assert info["sync_found"] is True
    assert info["sync_offset"] >= 0
    assert info["fec_failed"] is False
    assert decoded == payload
    for key in ("sync_found", "sync_offset", "snr_est_db", "fec_corrected", "fec_failed"):
        assert key in info


@pytest.mark.parametrize("phy_mode", SUPPORTED_PHY_MODES)
def test_modem_handles_empty_and_large_payload(phy_mode: str) -> None:
    modem = create_modem(phy_mode, use_fec=True, fec_nsym=6)
    for payload in (b"", b"\x00", b"hello AHP!", bytes((i * 7 + 3) % 256 for i in range(280))):
        tx = modem.modulate(payload)
        decoded, info = modem.demodulate(tx)
        assert info["sync_found"] is True
        assert info["fec_failed"] is False
        assert decoded == payload


@pytest.mark.parametrize("phy_mode", SUPPORTED_PHY_MODES)
@pytest.mark.parametrize("snr_db", [25.0, 15.0, 10.0])
def test_modem_under_awgn_and_bandpass(phy_mode: str, snr_db: float) -> None:
    modem = create_modem(phy_mode, use_fec=True, fec_nsym=6)
    rng = np.random.default_rng(7)
    payload = bytes(rng.integers(0, 256, size=48, dtype=np.uint8).tolist())
    tx = modem.modulate(payload)
    channel = TelephonyChannel(codec=create_codec("pcm"), snr_db=snr_db, bandpass=True, seed=7)
    rx, _ = channel.transmit(tx)

    decoded, info = modem.demodulate(rx)
    assert info["sync_found"] is True
    assert info["fec_failed"] is False
    assert decoded == payload


@pytest.mark.parametrize(
    "phy_mode,codec_spec",
    [
        ("mfsk", "g711_ulaw"),
        ("mfsk", "g711_alaw"),
        ("mfsk", "opus_16k"),
        ("mfsk", "opus_24k"),
        ("mfsk_fast", "g711_ulaw"),
        ("mfsk_fast", "opus_24k"),
        ("ofdm_dbpsk", "g711_ulaw"),
        ("ofdm_dbpsk", "opus_24k"),
        ("ofdm_dqpsk", "g711_ulaw"),
        ("ofdm_dqpsk", "opus_24k"),
    ],
)
def test_modem_through_real_codecs(phy_mode: str, codec_spec: str) -> None:
    modem = create_modem(phy_mode, use_fec=True, fec_nsym=6)
    payload = b"AHP-codec-sanity-check-0123456789ABCDEF"
    tx = modem.modulate(payload)
    padded = np.concatenate([np.zeros(400, dtype=np.float32), tx, np.zeros(800, dtype=np.float32)])
    rx = create_codec(codec_spec).process(padded)

    decoded, info = modem.demodulate(rx)
    assert info["sync_found"] is True, f"Sync failed for {phy_mode} on {codec_spec}"
    assert info["fec_failed"] is False, f"FEC failed for {phy_mode} on {codec_spec}"
    assert decoded == payload


def test_modem_no_sync_on_silence() -> None:
    modem = create_modem("mfsk")
    decoded, info = modem.demodulate(np.zeros(4000, dtype=np.float32))
    assert decoded == b""
    assert info["sync_found"] is False
    assert info["sync_offset"] == -1
