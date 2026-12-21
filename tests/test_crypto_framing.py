"""Unit tests for ahp.crypto and ahp.framing."""

from __future__ import annotations

import struct
import zlib

import pytest
from cryptography.exceptions import InvalidTag

from ahp.crypto import (
    AHPCryptoSession,
    NONCE_SIZE,
    PUBLIC_KEY_SIZE,
    TAG_SIZE,
    pack_payload,
    unpack_payload,
)
from ahp.framing import (
    HEADER_SIZE,
    MAGIC,
    FrameError,
    decode_frame,
    encode_frame,
    fragment_payload,
)
from ahp.types import AHPFrame, FrameType


@pytest.mark.parametrize("cipher", ["chacha20", "aesgcm"])
def test_x25519_directional_encrypt_decrypt(cipher: str) -> None:
    alice = AHPCryptoSession(cipher=cipher)
    bob = AHPCryptoSession(cipher=cipher)

    alice_pub = alice.public_key_bytes()
    bob_pub = bob.public_key_bytes()
    assert len(alice_pub) == PUBLIC_KEY_SIZE
    assert len(bob_pub) == PUBLIC_KEY_SIZE
    assert alice_pub != bob_pub

    alice.derive_shared_keys(bob_pub, is_initiator=True)
    bob.derive_shared_keys(alice_pub, is_initiator=False)

    # Initiator -> Responder
    msg_a = b'{"flight":"AG-421","seat":"12A"}'
    aad = b"AHP-v1|test"
    ct_a = alice.encrypt(msg_a, aad=aad)
    assert len(ct_a) == NONCE_SIZE + len(msg_a) + TAG_SIZE
    assert bob.decrypt(ct_a, aad=aad) == msg_a

    # Responder -> Initiator (distinct directional key)
    msg_b = b'{"ack":true,"status":"confirmed"}'
    ct_b = bob.encrypt(msg_b, aad=aad)
    assert alice.decrypt(ct_b, aad=aad) == msg_b

    # Directional isolation: Alice cannot decrypt her own ciphertext with RX key.
    with pytest.raises(InvalidTag):
        alice.decrypt(ct_a, aad=aad)

    # Second message uses a fresh nonce.
    ct_a2 = alice.encrypt(msg_a, aad=aad)
    assert ct_a2[:NONCE_SIZE] != ct_a[:NONCE_SIZE]
    assert bob.decrypt(ct_a2, aad=aad) == msg_a


@pytest.mark.parametrize("cipher", ["chacha20", "aesgcm"])
def test_tampered_ciphertext_and_wrong_aad_rejected(cipher: str) -> None:
    alice = AHPCryptoSession(cipher=cipher)
    bob = AHPCryptoSession(cipher=cipher)
    alice.derive_shared_keys(bob.public_key_bytes(), is_initiator=True)
    bob.derive_shared_keys(alice.public_key_bytes(), is_initiator=False)

    aad = b"AHP-v1|header"
    ct = alice.encrypt(b"sensitive agent payload", aad=aad)

    # Flip one bit in ciphertext body.
    tampered = bytearray(ct)
    tampered[-1] ^= 0x01
    with pytest.raises(InvalidTag):
        bob.decrypt(bytes(tampered), aad=aad)

    # Wrong AAD.
    with pytest.raises(InvalidTag):
        bob.decrypt(ct, aad=b"AHP-v1|wrong")

    # Truncated ciphertext.
    with pytest.raises(ValueError):
        bob.decrypt(ct[: NONCE_SIZE + TAG_SIZE - 1], aad=aad)


def test_unknown_cipher_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported cipher"):
        AHPCryptoSession(cipher="rot13")


def test_encrypt_before_derive_raises() -> None:
    session = AHPCryptoSession()
    with pytest.raises(RuntimeError):
        session.encrypt(b"data")
    with pytest.raises(RuntimeError):
        session.decrypt(b"x" * (NONCE_SIZE + TAG_SIZE))


@pytest.mark.parametrize("compress", [True, False])
def test_pack_unpack_payload_roundtrip(compress: bool) -> None:
    obj = {
        "type": "flight_itinerary",
        "confirmation": "AG-9X4K2M",
        "passengers": [
            {"name": "Ada Lovelace", "seat": "2A", "tier": "platinum"},
            {"name": "Alan Turing", "seat": "2B", "tier": "platinum"},
        ],
        "notes": "repeat " * 40,
        "amount_usd": 1245.50,
    }
    packed, raw_len, comp_len = pack_payload(obj, compress=compress)
    assert len(packed) == comp_len
    if compress:
        assert comp_len < raw_len
    else:
        assert comp_len == raw_len

    recovered = unpack_payload(packed, compressed=compress)
    assert recovered == obj


def test_frame_header_layout_and_roundtrip() -> None:
    payload = b"hello AHP wire format"
    frame = AHPFrame(
        frame_type=FrameType.DATA,
        seq_num=7,
        total_seqs=20,
        payload=payload,
    )
    raw = encode_frame(frame)
    assert len(raw) == HEADER_SIZE + len(payload)
    assert HEADER_SIZE == 12

    magic, ftype, seq_num, total_seqs, payload_len, crc = struct.unpack(
        ">BBHHHI", raw[:HEADER_SIZE]
    )
    assert magic == MAGIC == 0xA4
    assert ftype == int(FrameType.DATA)
    assert seq_num == 7
    assert total_seqs == 20
    assert payload_len == len(payload)
    expected_crc = zlib.crc32(raw[:8] + payload) & 0xFFFFFFFF
    assert crc == expected_crc

    decoded = decode_frame(raw)
    assert decoded.frame_type == FrameType.DATA
    assert decoded.seq_num == 7
    assert decoded.total_seqs == 20
    assert decoded.payload == payload
    assert decoded.checksum == expected_crc


def test_decode_frame_rejects_errors() -> None:
    valid = encode_frame(
        AHPFrame(frame_type=FrameType.DATA, seq_num=1, total_seqs=3, payload=b"abc")
    )

    # Too short.
    with pytest.raises(FrameError, match="too short"):
        decode_frame(valid[:5])

    # Bad magic.
    bad_magic = bytearray(valid)
    bad_magic[0] = 0x55
    with pytest.raises(FrameError, match="magic"):
        decode_frame(bytes(bad_magic))

    # Length mismatch (truncated).
    with pytest.raises(FrameError, match="length mismatch"):
        decode_frame(valid[:-1])

    # Length mismatch (trailing byte).
    with pytest.raises(FrameError, match="length mismatch"):
        decode_frame(valid + b"\x00")

    # Corrupted payload -> CRC mismatch.
    bad_crc = bytearray(valid)
    bad_crc[-1] ^= 0xFF
    with pytest.raises(FrameError, match="CRC-32"):
        decode_frame(bytes(bad_crc))

    # Unknown frame type with recomputed CRC.
    bad_type = bytearray(valid)
    bad_type[1] = 0x7F
    recomputed = zlib.crc32(bytes(bad_type[:8]) + bytes(bad_type[12:])) & 0xFFFFFFFF
    struct.pack_into(">I", bad_type, 8, recomputed)
    with pytest.raises(FrameError, match="Unknown frame type"):
        decode_frame(bytes(bad_type))


def test_fragment_payload_sequential() -> None:
    data = bytes(range(250))
    frames = fragment_payload(data, chunk_size=40)
    assert len(frames) == 7
    assert [f.seq_num for f in frames] == list(range(7))
    assert all(f.total_seqs == 7 for f in frames)
    assert all(f.frame_type == FrameType.DATA for f in frames)
    assert b"".join(f.payload for f in frames) == data

    # Round-trip each fragment through wire encoding.
    assert [decode_frame(encode_frame(f)).payload for f in frames] == [
        f.payload for f in frames
    ]

    # Empty payload produces a single empty DATA frame.
    empty_frames = fragment_payload(b"", chunk_size=40)
    assert len(empty_frames) == 1
    assert empty_frames[0].seq_num == 0
    assert empty_frames[0].total_seqs == 1
    assert empty_frames[0].payload == b""
