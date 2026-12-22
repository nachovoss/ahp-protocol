# AHP · Audio Handshake Protocol

[![PyPI](https://img.shields.io/pypi/v/ahp-protocol.svg)](https://pypi.org/project/ahp-protocol/)
[![Preprint DOI](https://img.shields.io/badge/Preprint_DOI-10.5281%2Fzenodo.25523987-0A7B83.svg)](https://doi.org/10.5281/zenodo.25523987)
[![Software DOI](https://zenodo.org/badge/github/1506236345.svg)](https://doi.org/10.5281/zenodo.25522879)
[![CI](https://github.com/nachovoss/ahp-protocol/actions/workflows/ci.yml/badge.svg)](https://github.com/nachovoss/ahp-protocol/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Experimental draft 3** · [PyPI](https://pypi.org/project/ahp-protocol/) · [Preprint (Zenodo)](https://doi.org/10.5281/zenodo.25523987) · [Wire specification](SPEC.md) · [Test vectors](test_vectors/session.json) · [Paper PDF](paper/main.pdf) · [Security model](SECURITY.md) · [Changes](CHANGELOG.md)

**AHP lets two voice agents exchange structured data over the audio of a phone call.**

## Why spell out a booking code to another computer?

An airline’s voice agent calls a travel desk after a flight change. The airline already has the itinerary in its database. The travel desk needs the same fields in its own system. The two companies have no shared booking API, so the agents start reading the record aloud.

> **Airline** — “For booking X7K9Q2, the seats on UA842 are 4A and 4B.”

> **Travel desk** — “Did you say 4B or 4D?”

> **Airline** — “4B, as in Bravo. That’s the first flight. There are two more.”

Each field goes from data to speech and back to data. A single wrong character can point to a different seat or reservation. Reading everything back adds time, and both agents still need to agree on which details arrived.

With AHP, both agents agree on a record format in advance. If the answering agent recognizes the caller’s probe, they briefly switch to audible modem tones. Here’s the first flight from the [sample itinerary](benchmarks/bench_e2e.py), reduced to three fields.

```json
{"pnr": "X7K9Q2", "flight": "UA842", "seats": ["4A", "4B"]}
```

The receiver checks the record and sends a receipt. **The caller now knows the itinerary arrived.** Changing a reservation still requires a separate decision by the travel desk. If the probe goes unanswered, the agents can continue speaking.

AHP makes sense when both sides support it and call audio is the only shared channel. If a shared API is available, use it. For a short exchange, setup and acknowledgements alone can take longer than speaking.

## Try losing part of the booking

The [runnable example](examples/minimal.py) sends the three fields above over simulated PCM audio. It deliberately drops the second of two fragments. The receiver requests the missing fragment, verifies the complete record and returns a receipt.

Install from PyPI (`pip install ahp-protocol`) or run from the repository root in a Python 3.11+ virtual environment:

```sh
python -m pip install .
python -m examples.minimal
```

Expected output

```text
UA842 / X7K9Q2 / seats 4A, 4B
2 fragments, 1 retransmission, delivery confirmed
```

The example checks the recovered fields against the original. It takes 11.714 seconds of simulated audio, including the lost fragment and its retry. The core uses NumPy, SciPy, cryptography and cbor2. PCM and the in-memory G.711 mu-law adapter run without FFmpeg.

For separate processes, use one [Endpoint](ahp/endpoint.py) per leg and feed local PCM blocks through [AudioStream](ahp/media.py). See [media integration examples](examples/README.md) for Twilio, LiveKit, Pipecat and a limited TypeScript receiver.

## Hear a recovery

In this separate [synthetic appointment handoff](results/demo_ahp_call.wav), listen for the gap just before **23.37 s**. The receiver requests the missing fragment and the sender starts its retry at **24.38 s**. [Inspect the event timings](results/demo_metadata.json) or [hear what happens when nobody answers the probe](results/demo_human_fallback.wav).

![Spectrogram of a synthetic call, including a request for the missing fragment](results/figures/fig5_call_spectrogram.png)

## Before integrating

* Each session sends one map in one direction. The call originator probes. Both sides need compatible policies. Draft 3 is incompatible with the earlier simulator.
* Anonymous key exchange is the default. **It provides no peer identity assurance.** For provisioned peers set the same random 32-byte `peer_secret` on both endpoints through a separate trusted channel. Never use the fixture keys. See [SECURITY.md](SECURITY.md).
* A fragment ACK only means buffered. A receiver may deliver even when the sender loses the final receipt. Use application request IDs, schema validation, authorization and durable deduplication before any side effect. Keep the original voice path available.
* No carrier, commercial calling service or field deployment has been validated. Results here use offline audio. Start with 16-FSK and evaluate the actual path before selecting a faster profile.

## Inspect the evidence

| Experiment | Observation | Scope |
|---|---|---|
| [Discovery](results/handshake_metrics.csv) | Nominal decision at 24 ms, observed maximum 72 ms at SNR ≥10 dB | Detector time excludes negotiation. The clean simulation finishes key exchange at 2.814 s. |
| [Read speech](results/librispeech.json) and [hold music](results/hold_music.json) | Zero tone detections in 10.79 h of speech and 18.45 min of music on each path | 5,323 LibriSpeech clips and five Asterisk tracks, each processed as 16 kHz PCM and 8 kHz mu-law. The audio is reused. |
| [Physical layer](results/extended/matrix.csv) | 21,600 bursts, 72 conditions, 300 per condition | Nine AMR-WB rates, four modems, two input lengths, 20 dB AWGN. [Trial rows](results/extended/frames.csv) |
| [Full sessions](results/extended/sessions.csv) | 100/100 verified and confirmed, 36 DATA retries in total | One synthetic itinerary, five chosen AMR-WB configurations, 20 runs each at 20 dB |
| [Noise sweep](results/reliability.csv) | 1/30 confirmed at −6 dB, 30/30 at −4 dB | PCM, 16-FSK, one short record, two retries per request |
| [Duration](results/e2e_metrics.csv) | 11.23–40.382 s across 12 clean exchanges | Four codec/profile combinations per record. The 3.08–8.55× ratio uses an **analytical** speech model. No spoken agent was timed. |

The tests use different channel assumptions and units. See the [methods and limitations](paper/paper.md) before comparing rows. Fresh ephemeral keys, codec builds and CPU timings produce some variation.

## Studio and reproducibility

Install FFmpeg with `libopus`, `libvo_amrwbenc`, `pcm_mulaw` and `pcm_alaw` on PATH for the full codec suite. Node.js 24 runs the independent receiver checks. Studio runs from the source checkout. Keep it local and use synthetic records.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

Open [the local studio](http://127.0.0.1:8000) and inject a lost fragment during transfer. For batch runs, use a separate shell from the repository root. These commands regenerate the corresponding artifacts.

```sh
python demo_call.py
python -m benchmarks.extended
python -m benchmarks.sessions
python -m benchmarks.run_all
python -m benchmarks.vectors
python paper/build_overleaf_zip.py
```

The [Overleaf archive](paper/ahp_paper_overleaf.zip) contains the LaTeX source, bibliography and five PDF figures. See [CONTRIBUTING.md](CONTRIBUTING.md) for interoperability checks and real-audio evaluation.

Apache-2.0 · [License](LICENSE) · [Citation](CITATION.cff) · [PyPI `ahp-protocol`](https://pypi.org/project/ahp-protocol/) · [Preprint (`10.5281/zenodo.25523987`)](https://doi.org/10.5281/zenodo.25523987) · [Software (`10.5281/zenodo.25522880`)](https://doi.org/10.5281/zenodo.25522880)
