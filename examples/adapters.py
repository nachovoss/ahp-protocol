"""Local media hooks. No account credentials or call origination.
Each hook accepts one mono input frame. Schedule outgoing audio on the remote leg.
"""

from __future__ import annotations

import base64

import numpy as np

from ahp.media import AudioStream, decode_mulaw, encode_mulaw


def to_pcm16(audio):
    return np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


def twilio_message(sid, burst):
    return {
        "event": "media",
        "streamSid": sid,
        "media": {"payload": base64.b64encode(encode_mulaw(burst.pcm)).decode("ascii")},
    }


def twilio(stream: AudioStream, sid: str, message: dict, now: float):
    """Call on inbound media events after validating the WebSocket and start event."""
    if stream.sr != 8000 or message.get("streamSid") != sid:
        raise ValueError("Check stream SID and 8 kHz sample rate")
    if message.get("event") != "media":
        return None
    data = base64.b64decode(message["media"]["payload"], validate=True)
    reply = stream.feed(decode_mulaw(data), now)
    return twilio_message(sid, reply) if reply else None


def _pcm_reply(stream, raw, rate, channels, now):
    if rate != stream.sr or channels != 1:
        raise ValueError("Configure mono PCM at the endpoint rate")
    return stream.feed(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768, now)


def livekit(stream: AudioStream, frame, now: float):
    """Yield short LiveKit frames for AudioSource.capture_frame on the outgoing track."""
    from livekit.rtc import AudioFrame

    reply = _pcm_reply(stream, frame.data, frame.sample_rate, frame.num_channels, now)
    if reply:
        width = stream.sr // 50
        for start in range(0, len(reply.pcm), width):
            chunk = reply.pcm[start : start + width]
            yield AudioFrame(to_pcm16(chunk), stream.sr, 1, len(chunk))


def pipecat(stream: AudioStream, frame, now: float):
    """Call with an InputAudioRawFrame before VAD. Enqueue any output downstream."""
    from pipecat.frames.frames import OutputAudioRawFrame

    reply = _pcm_reply(stream, frame.audio, frame.sample_rate, frame.num_channels, now)
    if reply:
        return OutputAudioRawFrame(audio=to_pcm16(reply.pcm), sample_rate=stream.sr, num_channels=1)
    return None
