# Integrating the experimental transport

Run `python -m examples.minimal` to send the booking reference, flight number and seats for UA842 over local PCM. The example drops the second fragment and checks that one retry recovers those fields exactly. For media servers, [adapters.py](adapters.py) exposes framing helpers. The host owns authentication of its media connection, playout, interruption policy and routing.

## One endpoint per call leg

```python
from ahp import AHPConfig, Endpoint
from ahp.media import AudioStream

config = AHPConfig(sample_rate=8000)
callee = Endpoint(False, config)
incoming = AudioStream(callee)
```

1. On the calling leg create a separate `Endpoint(True, config)` with its own local settings and stream. Route `caller.start(message, now_ms).pcm` to its audio output. Start every new session with a fresh endpoint. Agree on any peer secret outside the call.
2. Feed mono blocks to `incoming.feed(block, now_ms)` before VAD or ASR. Use normalized float32, typically 20 ms per block, and local monotonic milliseconds at the end of each block. Keep feeding silence or call `incoming.poll(now_ms)` periodically during gaps. Forward every returned burst immediately in order. Never feed an endpoint its own playout. Allow for buffering in the timeout budget.
3. Pause speech synthesis and recognition during the exchange. Keep the media stream running for ACKs. On expiry restore voice and observe the probe cooldown. Keep the receiving endpoint listening during linger so it can repeat the receipt.
4. On the first transition to `callee.verified`, validate `callee.record` against the application's schema and authorization rules. A sender with no `caller.confirmed` may have an uncertain outcome. Resolve with the original request ID before retrying an external action.

For Twilio bidirectional Media Streams, validate the WebSocket and start event, then call `twilio(incoming, stream_sid, event, now_ms)` on inbound media events. Send any returned JSON message over the same connection. For timer bursts use `twilio_message(stream_sid, burst)`. These helpers expect raw 8 kHz mu-law. The local test exercises encoding, framing and loopback.

For LiveKit, iterate `livekit(incoming, frame, now_ms)` and enqueue each result to the outgoing AudioSource. For Pipecat pass an InputAudioRawFrame to `pipecat(incoming, frame, now_ms)` and enqueue any returned OutputAudioRawFrame downstream. Configure mono audio at the endpoint rate. Both use optional SDK imports. These conversion examples have not been tested against live SDK services.

## Independent receiver

With Node.js 24 and the Python development dependencies installed, run `python -m pytest -q tests/test_interop.py tests/test_vectors.py`. The [TypeScript receiver](interop/receiver.mts) consumes clean 8 kHz PCM bursts from Python and generates its replies independently. It covers the anonymous base profile, ChaCha20-Poly1305, raw and compressed records, and a subset of CBOR. It checks parity by re-encoding. It relies on known burst boundaries and does not correct errors or implement the full streaming state machine.
