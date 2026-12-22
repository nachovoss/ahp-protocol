"""End-to-end cryptographic session management and payload serialization for AHP.

Implements ephemeral X25519 key agreement with HKDF-SHA256 directional key
derivation and AEAD encryption (ChaCha20-Poly1305 or AES-256-GCM), plus compact
CBOR (+ optional zlib) payload packing.
"""

from __future__ import annotations

import io
import zlib
from typing import Any

import cbor2
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

NONCE_SIZE = 12
TAG_SIZE = 16
KEY_SIZE = 32
PUBLIC_KEY_SIZE = 32

_CIPHER_MAP = {
    "chacha20": ChaCha20Poly1305,
    "aesgcm": AESGCM,
}


class AHPCryptoSession:
    """Ephemeral X25519 + HKDF-SHA256 + AEAD session for a single AHP endpoint.

    Derives separate TX and RX 256-bit keys so the initiator and responder
    never reuse a nonce under the same key across opposite directions.
    """

    def __init__(self, cipher: str = "chacha20") -> None:
        normalized = cipher.lower()
        if normalized not in _CIPHER_MAP:
            supported = ", ".join(sorted(_CIPHER_MAP))
            raise ValueError(
                f"Unsupported cipher {cipher!r}. Expected one of: {supported}."
            )
        self.cipher_name: str = normalized
        self._cipher_cls = _CIPHER_MAP[normalized]
        self._private_key: X25519PrivateKey = X25519PrivateKey.generate()
        self._tx_key: bytes | None = None
        self._rx_key: bytes | None = None
        self._tx_aead: ChaCha20Poly1305 | AESGCM | None = None
        self._rx_aead: ChaCha20Poly1305 | AESGCM | None = None
        self._tx_counter: int = 0

    def public_key_bytes(self) -> bytes:
        """Return this endpoint's raw 32-byte X25519 public key."""
        return self._private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    def derive_shared_keys(self, peer_pub: bytes, is_initiator: bool) -> None:
        """Perform X25519 ECDH and derive directional 32-byte TX/RX AEAD keys.

        Args:
            peer_pub: Remote peer's raw 32-byte X25519 public key.
            is_initiator: True for the session initiator, False for responder.
        """
        if len(peer_pub) != PUBLIC_KEY_SIZE:
            raise ValueError(
                f"Invalid X25519 public key length: expected {PUBLIC_KEY_SIZE}, "
                f"got {len(peer_pub)}."
            )

        peer_public_key = X25519PublicKey.from_public_bytes(peer_pub)
        shared_secret = self._private_key.exchange(peer_public_key)

        my_pub = self.public_key_bytes()
        salt = (my_pub + peer_pub) if is_initiator else (peer_pub + my_pub)

        key_i2r = HKDF(
            algorithm=hashes.SHA256(),
            length=KEY_SIZE,
            salt=salt,
            info=b"ahp-v1-i2r",
        ).derive(shared_secret)
        key_r2i = HKDF(
            algorithm=hashes.SHA256(),
            length=KEY_SIZE,
            salt=salt,
            info=b"ahp-v1-r2i",
        ).derive(shared_secret)

        if is_initiator:
            self._tx_key, self._rx_key = key_i2r, key_r2i
        else:
            self._tx_key, self._rx_key = key_r2i, key_i2r

        self._tx_aead = self._cipher_cls(self._tx_key)
        self._rx_aead = self._cipher_cls(self._rx_key)
        self._tx_counter = 0

    def encrypt(self, plaintext: bytes, aad: bytes = b"") -> bytes:
        """Encrypt plaintext with the TX key and return ``nonce (12B) + ct_and_tag``."""
        if self._tx_aead is None:
            raise RuntimeError("Shared keys have not been derived yet.")
        nonce = self._tx_counter.to_bytes(NONCE_SIZE, byteorder="big")
        self._tx_counter += 1
        ct_with_tag = self._tx_aead.encrypt(nonce, plaintext, aad)
        return nonce + ct_with_tag

    def decrypt(self, ciphertext: bytes, aad: bytes = b"") -> bytes:
        """Verify AEAD tag and decrypt ``nonce (12B) + ct_and_tag`` using RX key.

        Raises:
            ValueError: If ciphertext is shorter than nonce + authentication tag.
            cryptography.exceptions.InvalidTag: If authentication fails.
        """
        if self._rx_aead is None:
            raise RuntimeError("Shared keys have not been derived yet.")
        if len(ciphertext) < NONCE_SIZE + TAG_SIZE:
            raise ValueError(
                f"Ciphertext too short ({len(ciphertext)} bytes); minimum is "
                f"{NONCE_SIZE + TAG_SIZE} bytes."
            )
        nonce = ciphertext[:NONCE_SIZE]
        ct_with_tag = ciphertext[NONCE_SIZE:]
        return self._rx_aead.decrypt(nonce, ct_with_tag, aad)


def pack_payload(obj: dict[str, Any], compress: bool = True) -> tuple[bytes, int, int]:
    """Serialize a Python dict with CBOR and optional zlib compression.

    Returns:
        Tuple of ``(packed_bytes, raw_cbor_bytes_len, compressed_bytes_len)``.
        When ``compress=False``, ``compressed_bytes_len == raw_cbor_bytes_len``.
    """
    raw_cbor = cbor2.dumps(obj)
    raw_len = len(raw_cbor)
    if compress:
        packed = zlib.compress(raw_cbor, level=9)
    else:
        packed = raw_cbor
    return packed, raw_len, len(packed)


def unpack_payload(data: bytes, compressed: bool = True) -> dict[str, Any]:
    """Reverse :func:`pack_payload` and return the decoded dictionary."""
    limit = 1024 * 1024
    if compressed:
        decoder = zlib.decompressobj()
        data = decoder.decompress(data, limit + 1)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("Incomplete, oversized or trailing compressed stream")
    if len(data) > limit:
        raise ValueError("Record exceeds 1 MiB")
    buf = io.BytesIO(data)
    obj = cbor2.load(buf)
    if buf.read(1):
        raise ValueError("Trailing CBOR input")
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict payload, got {type(obj).__name__}.")
    return obj
