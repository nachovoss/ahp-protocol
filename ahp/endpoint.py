"""AHP draft 3. One endpoint per process, one caller-to-callee record per call.

The protocol only sees incoming PCM and a local monotonic clock in milliseconds.
The simulator uses Burst metadata for observation and fault injection only.
"""

from __future__ import annotations

import hashlib
import hmac
import struct
import time
import zlib
from dataclasses import dataclass, replace
from typing import Any

import cbor2
import numpy as np
from cryptography.exceptions import InvalidTag

from ahp.config import AHPConfig
from ahp.crypto import AHPCryptoSession, pack_payload, unpack_payload
from ahp.framing import decode_frame, encode_frame, fragment_payload
from ahp.handshake import GoertzelDetector, generate_tone
from ahp.phy import SUPPORTED_PHY_MODES as MODES, create_modem
from ahp.types import AHPFrame, FrameType as F, ToneType

VERSION = 3
CIPHERS = ("chacha20", "aesgcm")
PARAMS = struct.Struct(">BBBBBBH")
MAX_FRAMES = 4096
MAX_CHUNK = 200
PREFIX = b"AHP/3"


@dataclass(frozen=True)
class Burst:
    pcm: np.ndarray
    kind: str
    frame: AHPFrame | None = None
    wire: bytes = b""
    mode: str = "tone"


def _proof(secret: bytes | None, body: bytes) -> bytes:
    return hmac.digest(secret, PREFIX + body, "sha256") if secret else b""


def _mask(cfg: AHPConfig) -> int:
    return sum(1 << i for i, name in enumerate(MODES) if name in cfg.supported_phys)


class Endpoint:
    """Single-use half-duplex endpoint. Call direction fixes priority before PROBE."""

    def __init__(self, caller: bool, config: AHPConfig | None = None, *, restart=False):
        self.cfg = c = replace(config or AHPConfig())
        if c.sample_rate not in (8000, 16000) or c.phy_mode not in MODES:
            raise ValueError("Unsupported PCM rate or modem")
        if "mfsk" not in c.supported_phys or not set(c.supported_phys) <= set(MODES):
            raise ValueError("The robust mfsk profile is mandatory")
        if c.cipher not in CIPHERS or not 1 <= c.chunk_size <= MAX_CHUNK:
            raise ValueError("Invalid cipher or chunk size")
        if c.max_retries < 0 or min(c.ack_timeout_ms, c.reply_timeout_ms) <= 0:
            raise ValueError("Invalid retry budget or timer")
        if c.peer_secret is not None and (
            not isinstance(c.peer_secret, bytes) or len(c.peer_secret) != 32
        ):
            raise ValueError("Peer secret must be a provisioned 32-byte key")
        if c.use_fec and not 1 <= c.fec_nsym <= 32:
            raise ValueError("Invalid parity size")
        self.caller = caller
        self.restart = restart
        self.phase = "idle"
        self.detector = GoertzelDetector(c)
        self.crypto = AHPCryptoSession(c.cipher)
        self.base = create_modem("mfsk", c.sample_rate, True, 6)
        self.modem = self.base
        self.deadline: float | None = None
        self.nack_at: float | None = None
        self.pending: Burst | None = None
        self.offer = self.answer = self.aad = b""
        self.packed = b""
        self.record: dict[str, Any] | None = None
        self.frames: list[AHPFrame] = []
        self.chunks: list[bytes] = []
        self.total = self.index = self.raw_len = 0
        self.compressed = self.confirmed = self.verified = False
        self.retries = self.timeouts = 0
        self.budget = c.max_retries
        self.last_detection = None
        self.switch_ms = 0.0
        self.decode_info: dict = {}
        self.last_valid = False
        self.cooldown_until = 0.0
        self._clock = 0.0

    def _time(self, now: float) -> None:
        if now < self._clock:
            raise ValueError("Clock moved backwards")
        self._clock = now

    def _tone(self, tone: ToneType) -> Burst:
        pad = self.cfg.sample_rate // 25
        audio = generate_tone(tone, sample_rate=self.cfg.sample_rate, duration_ms=80)
        return Burst(np.pad(audio, (pad, pad)), tone.name if tone == ToneType.PROBE else "TONE_ACK")

    def _encode(self, frame: AHPFrame, *, robust=False) -> Burst:
        modem = self.modem if frame.frame_type == F.DATA and not robust else self.base
        wire = encode_frame(frame)
        return Burst(modem.modulate(wire), frame.frame_type.name, frame, wire, modem.name)

    def _end(self, burst: Burst) -> float:
        return self._clock + len(burst.pcm) * 1000 / self.cfg.sample_rate

    def _wait(self, burst: Burst, phase: str, *, retry=False) -> Burst:
        if not retry:
            self.retries = 0
        self.pending = burst
        self.phase = phase
        wait = self.cfg.ack_timeout_ms if phase == "probe" else self.cfg.reply_timeout_ms
        self.deadline = self._end(burst) + wait
        return burst

    def start(self, payload: dict, now: float = 0.0) -> Burst:
        """Only the calling leg may initiate. Queue reverse work for a new session."""
        self._time(now)
        if not self.caller or self.phase != "idle":
            raise ValueError("Only an idle calling endpoint can initiate")
        if not isinstance(payload, dict):
            raise ValueError("Record must be a map")
        raw, self.raw_len, _ = pack_payload(payload, False)
        if self.raw_len > 1024 * 1024:
            raise ValueError("Record exceeds 1 MiB")
        self.packed = pack_payload(payload, True)[0] if self.cfg.compress else raw
        self.compressed = len(self.packed) < self.raw_len
        if not self.compressed:
            self.packed = raw
        self.total = (len(self.packed) + 28 + self.cfg.chunk_size - 1) // self.cfg.chunk_size
        if self.total > MAX_FRAMES:
            raise ValueError("Too many fragments")
        return self._wait(self._tone(ToneType.PROBE), "probe")

    def _key(self, number: int, body: bytes) -> Burst:
        return self._encode(AHPFrame(F.KEY_EXCHANGE, number, 2, body))

    def _params(self, mode: str) -> bytes:
        c = self.cfg
        return PARAMS.pack(
            VERSION,
            _mask(c),
            MODES.index(mode),
            CIPHERS.index(c.cipher),
            int(self.compressed),
            c.fec_nsym if c.use_fec else 0,
            c.chunk_size,
        )

    def _negotiate(self, frame: AHPFrame) -> Burst | None:
        data = frame.payload
        secret = self.cfg.peer_secret
        if (
            frame.total_seqs != 2
            or frame.seq_num != int(self.caller)
            or len(data) != 40 + (32 if secret else 0)
        ):
            return None
        body = data[:40]
        peer = body[8:]
        prefix = b"R" + self.offer if self.caller else b"I"
        if not hmac.compare_digest(data[40:], _proof(secret, prefix + body)):
            return None
        ver, mask, mode, cipher, comp, fec, chunk = PARAMS.unpack(body[:8])
        if (
            ver != VERSION
            or not mask & 1
            or mask > 15
            or mode >= len(MODES)
            or not mask & (1 << mode)
            or cipher != CIPHERS.index(self.cfg.cipher)
            or comp > 1
            or fec > 32
            or not 1 <= chunk <= MAX_CHUNK
            or peer == self.crypto.public_key_bytes()
        ):
            return None
        if self.caller:
            if body[3:8] != self.offer[3:8] or mode not in (0, self.offer[2]):
                return None
            if MODES[mode] not in self.cfg.supported_phys:
                return None
            self.answer = data
        else:
            if MODES[mode] not in self.cfg.supported_phys:
                mode = 0
            self.offer = data
            self.compressed = bool(comp)
            self.cfg.chunk_size = chunk
            params = bytes([VERSION, _mask(self.cfg), mode]) + body[3:8]
            reply = params + self.crypto.public_key_bytes()
            self.answer = reply + _proof(secret, b"R" + self.offer + reply)
        self.crypto.derive_shared_keys(peer, is_initiator=self.caller)
        self.aad = PREFIX + hashlib.sha256(self.offer + self.answer).digest()
        self.modem = create_modem(MODES[mode], self.cfg.sample_rate, bool(fec), fec)
        if self.caller:
            sealed = self.crypto.encrypt(self.packed, aad=self.aad + b"D")
            self.frames = fragment_payload(sealed, chunk_size=chunk)
            self.budget = self.cfg.max_retries * self.total
            return self._wait(self._encode(self.frames[0]), "data")
        self.phase = "data"
        return self._listen(self._key(1, self.answer))

    def _listen(self, response: Burst) -> Burst:
        # A local gap, even with no chirp, can solicit the next missing fragment.
        upper = self.base.estimate_duration_ms(12 + self.cfg.chunk_size)
        self.nack_at = (
            self._end(response)
            + max(upper, self.modem.estimate_duration_ms(12 + self.cfg.chunk_size))
            + 400
        )
        self.deadline = self.nack_at + (self.cfg.max_retries + 1) * (
            upper + self.cfg.reply_timeout_ms
        )
        return response

    def _control_aad(self, kind: F, seq: int, count: int) -> bytes:
        return self.aad + struct.pack(">BHH", int(kind), seq, count)

    def _control(self, kind: F, seq: int) -> Burst:
        aad = self._control_aad(kind, seq, self.total)
        return self._encode(AHPFrame(kind, seq, self.total, self.crypto.encrypt(b"", aad)))

    def _valid_control(self, frame: AHPFrame) -> bool:
        aad = self._control_aad(frame.frame_type, frame.seq_num, frame.total_seqs)
        return len(frame.payload) == 28 and self.crypto.decrypt(frame.payload, aad) == b""

    def _retry(self) -> Burst | None:
        if self.retries >= self.cfg.max_retries or self.budget <= 0:
            self.phase, self.deadline = "failed", None
            return None
        self.retries += 1
        self.budget -= 1
        assert self.pending is not None
        burst = self.pending
        if self.phase == "data":
            if self.restart:
                self.index = 0
            burst = self._encode(self.frames[self.index], robust=self.cfg.adaptive_retry)
        return self._wait(burst, self.phase, retry=True)

    def tick(self, now: float) -> Burst | None:
        """Drive timeouts even with no incoming samples."""
        self._time(now)
        if self.deadline is not None and now >= self.deadline:
            if self.phase == "probe":
                self.phase = "fallback"
                self.cooldown_until = now + 1000 * self.cfg.cooldown_s
            elif self.caller:
                retry = self._retry()
                self.timeouts += int(retry is not None)
                return retry
            else:
                self.phase = "closed" if self.record is not None else "failed"
            self.deadline = self.nack_at = None
        if self.nack_at is not None and now >= self.nack_at:
            self.nack_at = None
            if not self.total or len(self.chunks) < self.total:
                return self._control(F.RESUME_REQUEST, len(self.chunks))
        return None

    def _feedback(self, frame: AHPFrame) -> Burst | None:
        if frame.total_seqs not in (0, self.total) or not self._valid_control(frame):
            return None
        if self.phase == "closing" and frame.frame_type == F.EOF_ACK:
            if frame.seq_num == frame.total_seqs == self.total:
                self.phase, self.confirmed, self.deadline = "closed", True, None
            return None
        if self.phase != "data" or frame.seq_num != self.index:
            return None
        if frame.frame_type == F.RESUME_REQUEST:
            return self._retry()
        if frame.frame_type == F.ACK and frame.total_seqs == self.total:
            self.index += 1
            if self.index == self.total:
                self.budget = self.cfg.max_retries
                return self._wait(self._control(F.EOF, self.total), "closing")
            return self._wait(self._encode(self.frames[self.index]), "data")
        return None

    def _accept(self, frame: AHPFrame) -> Burst | None:
        seq, n = frame.seq_num, frame.total_seqs
        if (
            frame.frame_type == F.KEY_EXCHANGE
            and seq == 0
            and n == 2
            and frame.payload == self.offer
        ):
            if not self.chunks:
                return self._listen(self._key(1, self.answer))
            return None
        if (
            frame.frame_type == F.EOF
            and seq == n == self.total
            and n
            and self._valid_control(frame)
        ):
            if len(self.chunks) != n:
                return self._control(F.RESUME_REQUEST, len(self.chunks))
            if self.record is None:
                raw = self.crypto.decrypt(b"".join(self.chunks), self.aad + b"D")
                self.record = unpack_payload(raw, self.compressed)
                self.verified, self.phase = True, "linger"
                self.nack_at = None
                self.deadline = self._clock + (self.cfg.max_retries + 1) * (
                    self.cfg.reply_timeout_ms + 2500
                )
            return self._control(F.EOF_ACK, n)
        if self.phase != "data" or frame.frame_type != F.DATA:
            return None
        if not 0 <= seq < n <= MAX_FRAMES or self.total not in (0, n):
            return None
        if not 0 < len(frame.payload) <= self.cfg.chunk_size:
            return None
        if seq < n - 1 and len(frame.payload) != self.cfg.chunk_size:
            return None
        if seq > len(self.chunks):
            return self._control(F.RESUME_REQUEST, len(self.chunks))
        if seq == len(self.chunks):
            self.total = n
            self.chunks.append(frame.payload)
        elif self.chunks[seq] != frame.payload:
            return None
        return self._listen(self._control(F.ACK, seq))

    def receive(self, pcm: np.ndarray, now: float) -> Burst | None:
        """Consume a local PCM observation. Invalid inputs never advance the sender."""
        self._time(now)
        self.last_valid = False
        if self.deadline is not None and now >= self.deadline:
            return self.tick(now)
        if self.phase in ("closed", "failed", "fallback"):
            return None
        if self.phase in ("idle", "probe"):
            if self.caller and self.phase == "idle":
                return None
            tone = ToneType.ACK if self.caller else ToneType.PROBE
            self.last_detection = self.detector.detect_with_onset(
                pcm, onset_sample=self.cfg.sample_rate // 25, expected=tone
            )
            if not self.last_detection.detected:
                return None
            self.last_valid = True
            start = time.perf_counter()
            self.phase = "key"
            if self.caller:
                preferred = (
                    self.cfg.phy_mode if self.cfg.phy_mode in self.cfg.supported_phys else "mfsk"
                )
                body = self._params(preferred) + self.crypto.public_key_bytes()
                self.offer = body + _proof(self.cfg.peer_secret, b"I" + body)
            self.switch_ms = 1000 * (time.perf_counter() - start)
            if self.caller:
                return self._wait(self._key(0, self.offer), "key")
            self.deadline = now + (self.cfg.max_retries + 1) * (self.cfg.reply_timeout_ms + 2500)
            return self._tone(ToneType.ACK)
        modems = [self.base]
        if self.phase == "data" and not self.caller and self.modem is not self.base:
            modems.insert(0, self.modem)
        for modem in modems:
            try:
                raw, self.decode_info = modem.demodulate(pcm)
                if not raw or not self.decode_info["sync_found"]:
                    continue
                frame = decode_frame(raw)
                if self.phase == "key":
                    if frame.frame_type != F.KEY_EXCHANGE:
                        continue
                    response = self._negotiate(frame)
                elif self.caller:
                    response = self._feedback(frame)
                else:
                    response = self._accept(frame)
                self.last_valid = response is not None or self.confirmed
                return response
            except (InvalidTag, ValueError, cbor2.CBORDecodeError, EOFError, zlib.error):
                continue
        return None
