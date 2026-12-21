# AHP — Audio Handshake Protocol (Phase 2: AMR-WB + Live 2-Agent Studio)

[![CI](https://github.com/nachovoss/ahp-protocol/actions/workflows/ci.yml/badge.svg)](https://github.com/nachovoss/ahp-protocol/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)

> **Deterministic, encrypted machine-to-machine (M2M) data transport over standard voice channels for interactive AI voice agents.**
>
> **Paper:** [`paper/main.pdf`](paper/main.pdf) (IEEEtran, 9 pages) · [`paper/main.tex`](paper/main.tex) · [`paper/paper.md`](paper/paper.md)

This repository implements the **Audio Handshake Protocol (AHP)** reference PoC, reproducible benchmark suite (across **9 real voice codecs** including **VoLTE AMR-WB** via `libvo_amrwbenc`), and offline-first **Live 2-Agent Studio** (`FastAPI` + `WebSocket` + `Web Audio API` + live FFT spectrogram), based on [`Especificación Técnica - Protocolo AHP (Anti-Gravity).md`](./Especificaci%C3%B3n%20T%C3%A9cnica%20-%20Protocolo%20AHP%20(Anti-Gravity).md).

AHP enables two AI voice agents sharing a standard telephony/WebRTC/VoIP audio path (`300–3400 Hz`, lossy codecs such as G.711, Opus, and AMR-WB) to:

1. Detect each other in-band in **< 50 ms** via non-DTMF dual-tone signaling (`GoertzelDetector`).
2. Switch seamlessly from conversational voice into an **E2E-encrypted** (`X25519` + `HKDF-SHA256` + `ChaCha20-Poly1305` / `AES-256-GCM`) binary data link in **< 100 ms**.
3. Recover deterministically from mid-transfer frame loss via selective **`RESUME_REQUEST`** without restarting from frame 0.
4. Tear down cleanly in **< 50 ms** (`EOF` / `EOF_ACK`), or silently fall back to natural voice when talking to a human.

---

## Architecture

```mermaid
flowchart LR
    A["Agent A<br/>(Voice Pipeline / App)"] <--> SM["AHP State Machine<br/>(ahp/protocol.py)"]
    SM <--> CR["Crypto & Packing<br/>CBOR + zlib + X25519<br/>ChaCha20 / AES-256-GCM"]
    CR <--> FR["Framing & ARQ<br/>12 B Header + CRC-32<br/>RESUME_REQUEST"]
    FR <--> PHY["DSP Modem Layer<br/>16-FSK / 2×8-FSK<br/>D-OFDM (DBPSK / DQPSK)<br/>+ RS FEC & Chirp Sync"]
    HS["Dual-Tone Handshake<br/>PROBE 1875/2625 Hz<br/>ACK 2125/2875 Hz<br/>Goertzel (N=256, hop=128)"] <--> CH
    PHY <--> CH["TelephonyChannel<br/>300–3400 Hz Bandpass<br/>ffmpeg G.711 / Opus / AMR-WB<br/>AWGN, Loss, PLC, Jitter"]
    CH <--> B["Agent B / Human"]
```

### Protocol State Machine

`IDLE_VOICE` → `HANDSHAKE_WAIT` → `KEY_EXCHANGE` → `DATA_TRANSFER` ↔ `RESUME_REQUEST` → `DISCONNECT_TO_VOICE` → `IDLE_VOICE`

---

## Mapping to Technical Specification

| Specification Requirement | Spec Target | Implementation | Measured Result |
| :--- | :--- | :--- | :--- |
| Low-latency acoustic detection | `< 50 ms` | `ahp/handshake.py` (`GoertzelDetector`, `N=256`, `hop=128`, 2 confirm windows) | **24.0 ms** (PCM, G.711 μ-law, Opus 16k/24k), **25.1 ms** mean / **32.0 ms** max (AMR-WB 23.85k), **33.1 ms** mean / **48.0 ms** p95 (AMR-WB 12.65k; rare ACELP tail max `72.0 ms`) |
| Context switch (voice → data) | `< 100 ms` | `ahp/agent.py` (`HANDSHAKE_WAIT` → `KEY_EXCHANGE`) | **0.035–0.040 ms** (`perf_counter`, E2E suite); **0.141 ms** (Opus 24k demo) |
| Clean disconnect (data → voice) | `< 50 ms` | `ahp/agent.py` (`EOF` / `EOF_ACK` → `DISCONNECT_TO_VOICE` → `IDLE_VOICE`) | **0.005–0.009 ms** (E2E suite); **0.008 ms** (Opus 24k demo) |
| Telephony voice passband | `300–3400 Hz` | `ahp/config.py`, `ahp/phy/{mfsk,ofdm}.py`, `ahp/channel/impairments.py` | All tones, chirps, FSK & OFDM subcarriers fit within `500–2875 Hz` |
| Human fallback & cooldown | Silent timeout | `ahp/protocol.py` (`ack_timeout_ms=500`, `cooldown_s=10`) + `peer_is_human=True` | **0/136 false positives**; clean fallback to `IDLE_VOICE` in Demo Call 2 |
| E2E encryption & key exchange | X25519 + AEAD | `ahp/crypto.py` (ephemeral X25519 + HKDF-SHA256 directional keys) | 100% of successful E2E sessions AEAD-verified (`aead_verified=True`) |
| Framing & CRC-32 integrity | Lightweight header | `ahp/framing.py` (`MAGIC(1B)│TYPE(1B)│SEQ(2B)│TOTAL(2B)│LEN(2B)│CRC32(4B)`) | 12-byte header; detects corruption before payload reassembly |
| Selective resumption | `RESUME_REQUEST` | `ahp/agent.py` / `ahp/streaming.py` (resumes strictly from missing `SEQ_NUM`) | **−68.4% bytes @ 10% loss**, **−94.5% bytes @ 20% loss** (mean vs. restart) |

---

## Repository Layout

```text
AHP/
├── ahp/
│   ├── config.py              # Constants & AHPConfig dataclass
│   ├── types.py               # ProtocolState, FrameType, ToneType, AHPFrame, SessionMetrics
│   ├── speech_sim.py          # Synthetic formant speech, DTMF matrix, pink/white/brown noise
│   ├── handshake.py           # Dual-tone generator & GoertzelDetector
│   ├── crypto.py              # X25519 + HKDF-SHA256 + ChaCha20-Poly1305 / AES-256-GCM + CBOR/zlib
│   ├── framing.py             # 12-byte binary header, CRC-32 validation, fragmentation
│   ├── protocol.py            # AHPStateMachine with cooldown & transition timeline
│   ├── agent.py               # Two-agent audio-level session runner (run_ahp_session)
│   ├── streaming.py           # Step-by-step WebSocket event generator & presets (Phase 2)
│   ├── channel/
│   │   ├── base.py            # BaseCodec ABC
│   │   ├── codecs.py          # PCM, ffmpeg G.711, ffmpeg Opus (12–48k), ffmpeg AMR-WB (6.60–23.85k)
│   │   └── impairments.py     # TelephonyChannel (bandpass, AWGN/pink, loss, PLC, jitter)
│   └── phy/
│       ├── base.py            # BaseModem ABC, chirp sync preamble, PacketFramer
│       ├── fec.py             # Reed-Solomon GF(2^8) codec (Berlekamp-Massey + Chien + Forney)
│       ├── mfsk.py            # 16-FSK (444.4 bps) & 2×8-FSK (666.7 bps)
│       └── ofdm.py            # D-OFDM DBPSK (1000 bps) & DQPSK (2000 bps)
├── web/                       # Offline-first Live 2-Agent Studio (Phase 2, zero external CDNs)
│   ├── server.py              # FastAPI + WebSocket (/ws/call) + /api/* + safe /figures/*
│   └── static/                # Vanilla HTML/CSS/JS + Web Audio API + live Canvas FFT spectrogram
├── benchmarks/
│   ├── plotting.py            # Publication styling (Okabe-Ito, 300-DPI PNG + PDF), down-chirp sync
│   ├── bench_handshake.py     # Experiment 1: ROC / TPR / FPR / latency (6 codecs incl. AMR-WB)
│   ├── bench_phy.py           # Experiment 2: PHY × 9 voice codecs × RS FEC sweep (N=12 trials/pt)
│   ├── bench_arq.py           # Experiment 3: RESUME_REQUEST vs. restart-from-0
│   ├── bench_e2e.py           # Experiment 4: E2E AHP vs. analytical Voice AI + crypto/compression
│   └── run_all.py             # Runs Experiments 1–4 and writes results/summary.json
├── demo_call.py               # Generates WAV call recordings & annotated spectrogram (fig5)
├── tests/                     # Full unit, integration, streaming & web pytest suite
└── results/                   # Generated CSVs, JSON summaries, WAV demos, and figures (PNG + PDF)
```

---

## Installation & Quickstart

### Prerequisites
- Python `>= 3.11` (verified with CPython 3.12.11)
- `ffmpeg` on `PATH` with `pcm_mulaw`, `pcm_alaw`, `libopus`, and `libvo_amrwbenc` support
- [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`

### Setup (Windows PowerShell / Modular Extras)

```powershell
uv venv .venv

# Core protocol only (numpy, scipy, cryptography, cbor2)
uv pip install --python .venv\Scripts\python.exe -e .

# Core + offline Live 2-Agent Studio (FastAPI, uvicorn, websockets)
uv pip install --python .venv\Scripts\python.exe -e ".[studio]"

# Full development, benchmark & test suite
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

On Linux/macOS with standard `pip`:

```bash
pip install -e .             # Core library
pip install -e ".[studio]"   # + Live Studio UI
pip install -e ".[bench]"    # + Benchmarks & matplotlib/soundfile
pip install -e ".[dev]"      # + Tests & all extras
```

### Run Live 2-Agent Studio (Offline Web/WebSocket App)

```powershell
.\.venv\Scripts\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8765
```

Then open `http://127.0.0.1:8765` in your browser. Zero external CDN dependencies — runs 100% offline with:
- **Live Call Lab:** Select codec (default `AMR-WB 12.65k (VoLTE)`), PHY modem, cipher, SNR, payload preset, or **AI ↔ Human Fallback**; listen live via Web Audio API, watch the scrolling 0–4000 Hz FFT waterfall spectrogram, 6-state FSM diagram, Goertzel tone-bin detector bars, X25519/AEAD telemetry, encrypted frame grid, and click **"Drop Next Frame"** mid-transfer to trigger a live `RESUME_REQUEST`.
- **Paper Figures & Benchmarks Tab:** Live summary KPIs and full `fig1`–`fig5` gallery with PDF downloads.

### Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Reproduce All Benchmarks & Demos

```powershell
# Run Experiments 1–4 (~30 s total; 9 real codecs incl. AMR-WB; writes CSVs, summary.json, fig1–fig4)
.\.venv\Scripts\python.exe benchmarks/run_all.py

# Run live Opus 24k call demos (writes demo WAVs, demo_metadata.json, and rasterized fig5 PDF)
.\.venv\Scripts\python.exe demo_call.py
```

---

## Summary Benchmark Results

All numbers below are generated directly from `results/summary.json` (total benchmark runtime: **30.39 s** using real `ffmpeg` G.711, Opus, and AMR-WB compression).

### 1. Acoustic Handshake (`fig1_handshake_roc_latency`)
- **Probe / ACK tones:** `(1875, 2625 Hz)` / `(2125, 2875 Hz)`, `80 ms` duration, exact bins for `N=256 @ 16 kHz`.
- **TPR & Latency (`N=40` trials/pt, 6 codecs):**
  - `PCM`, `G.711 μ-law`, `Opus 16k`, `Opus 24k`: **100% TPR** at `0–30 dB` SNR, constant **`24.0 ms`** mean/max latency (`≥ 10 dB`).
  - `AMR-WB 23.85k`: **100% TPR** at `0–30 dB` SNR, **`25.12 ms`** mean / **`32.0 ms`** max latency (`≥ 10 dB`).
  - `AMR-WB 12.65k` (VoLTE default): **67.5%** @ `0 dB`, **95.0%** @ `5 dB`, **100% TPR** at `10–30 dB` SNR; **`33.08 ms`** mean (`32.8 ms` @ `20 dB`), **`48.0 ms` p95** (`< 50 ms` spec), with rare ACELP onset tail outlier at `72.0 ms` max (conservatively flagged in `summary.json`).
- **False Positive Stress Test (`0.0%` FPR across all negative classes):**
  - Synthetic speech (60 s): **0 / 60** (`0.0 FP/min`)
  - Pink noise (30 s): **0 / 30** (`0.0 FP/min`)
  - White noise (30 s): **0 / 30** (`0.0 FP/min`)
  - Full DTMF digit matrix (`0–9, *, #, A–D`): **0 / 16** (`0.0 FP/min`)

### 2. Physical Layer × 9 Voice Codecs @ 20 dB SNR with RS FEC (`fig2_phy_codec_comparison`, `N=12` trials/pt)

Raw bitrates: `mfsk` = **444.4 bps**, `mfsk_fast` = **666.7 bps**, `ofdm_dbpsk` = **1000.0 bps**, `ofdm_dqpsk` = **2000.0 bps**.

| Codec Family | Codec | Recommended PHY (`PER ≤ 15%`) | Effective Goodput | PER | BER |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Uncompressed | PCM (16 kHz) | `ofdm_dqpsk` | **1039.0 bps** | 0.0% | 0.0000 |
| PSTN | G.711 μ-law | `ofdm_dqpsk` | **1039.0 bps** | 0.0% | 0.0000 |
| PSTN | G.711 A-law | `ofdm_dqpsk` | **1039.0 bps** | 0.0% | 0.0000 |
| WebRTC / VoIP | Opus 16 kbps | `mfsk_fast` | **458.5 bps** | 0.0% | 0.0000 |
| WebRTC / VoIP | Opus 24 kbps | `ofdm_dbpsk` | **629.9 bps** | 0.0% | 0.0000 |
| WebRTC / VoIP | Opus 32 kbps | `ofdm_dqpsk` | **1039.0 bps** | 0.0% | 0.0000 |
| VoLTE (ACELP) | AMR-WB 12.65k | `mfsk_fast` *(or `mfsk`)* | **458.5 bps** *(319 bps)* | 0.0% | 0.0000 |
| VoLTE (ACELP) | AMR-WB 15.85k | `ofdm_dbpsk` | **577.4 bps** | 8.3% | 0.0417 |
| VoLTE (ACELP) | AMR-WB 23.85k | `ofdm_dqpsk` | **952.4 bps** | 8.3% | 0.0417 |

**AMR-WB ACELP Progression (headline finding):**
- **`AMR-WB 12.65k` (VoLTE default):** Aggressive ACELP phase distortion breaks OFDM (`83%` PER on DBPSK, `100%` PER on DQPSK), while non-coherent **`16-FSK` and `2×8-FSK` achieve 0% PER** in the 40-byte PHY sweep. *(Reliability note: on full 16-frame E2E encrypted payloads, `16-FSK` passed **6/6** sessions whereas dual-tone `2×8-FSK` passed **4/6** due to rare deterministic ACELP algebraic-codebook collisions; `16-FSK` is recommended as the 100% reliable VoLTE 12.65k default.)*
- **`AMR-WB 15.85k`:** Unlocks **`D-OFDM (DBPSK)`** (`577.4 bps`, `8.3%` PER) with RS FEC.
- **`AMR-WB 23.85k`:** Unlocks **`D-OFDM (DQPSK)`** (`952.4 bps`, `8.3%` PER) and **`D-OFDM (DBPSK)`** (`629.9 bps`, `0.0%` PER).

### 3. ARQ Selective `RESUME_REQUEST` vs. Naive Restart-from-0 (`fig3_arq_resume_vs_restart`)

Discrete-event Monte Carlo (`N=200` paired trials/rate) parameterized with exact wire frame sizes (`DATA` = `52 B`, `RESUME_REQUEST` = `12 B`) and exact `mfsk` burst duration (`1220 ms`):

| Frame Loss Rate | Mean Wire Bytes (Resume vs. Restart) | Byte Savings | Mean Airtime (Resume vs. Restart) | Time Savings | Retransmit Savings |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **10%** | `1,210.2 B` vs. `3,835.3 B` | **−68.4%** | `29.70 s` vs. `93.18 s` | **−68.1%** | **−95.6%** |
| **20%** | `1,385.0 B` vs. `25,329.2 B` | **−94.5%** | `34.48 s` vs. `623.54 s` | **−94.5%** | **−98.9%** |

Cross-checked with a real audio-level `run_ahp_session()` (21 frames, deterministic loss at frame `#10`): `RESUME_REQUEST` retransmitted **1 frame** (`1,246 B`, `30.77 s`) vs. **11 frames** for Restart-from-0 (`1,766 B`, `43.09 s`) — a **90.9%** reduction in retransmissions.

### 4. End-to-End AHP vs. Analytical Spoken Voice AI Baseline (`fig4_e2e_ahp_vs_voice`)

> **Baseline transparency:** The Spoken Voice AI baseline is an **analytical model** (`150 WPM` prose, `1.8 chars/s` spelled alphanumeric codes/UUIDs, `1.9 s/turn` ASR+LLM+TTS pipeline latency, `2.5 s/turn` read-back confirmation). All AHP numbers are **measured** from full audio-level `run_ahp_session()` executions over real `ffmpeg` codecs.

| Payload | JSON Size | CBOR | CBOR + zlib | Analytical Voice AI | `AMR-WB 12.65k` (`16-FSK`) | Fastest AHP (`Opus 24k, OFDM-DBPSK`) | Max Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small (KYC Token) | `130 B` | `111 B` (0.854×) | `119 B` (0.915×) | `41.44 s` | `8.24 s` (`5.03×`) | **`4.45 s`** | **9.31×** |
| Medium (Medical Booking) | `437 B` | `396 B` (0.906×) | `315 B` (0.721×) | `94.98 s` | `14.33 s` (`6.63×`) | **`7.51 s`** | **12.65×** |
| Large (Flight Itinerary) | `1,148 B` | `941 B` (0.820×) | `588 B` (0.512×) | `263.49 s` | `22.83 s` (`11.54×`) | **`11.79 s`** | **22.35×** |

### 5. AEAD Cipher Micro-Benchmark (`2,000` ops, CPU)

| Cipher | `150 B` (Enc / Dec) | `500 B` (Enc / Dec) | `1,500 B` (Enc / Dec) |
| :--- | :---: | :---: | :---: |
| `ChaCha20-Poly1305` | `0.757 / 0.713 µs` | `0.901 / 0.880 µs` | `1.308 / 1.256 µs` |
| `AES-256-GCM` | **`0.538 / 0.509 µs`** | **`0.629 / 0.607 µs`** | **`0.788 / 0.791 µs`** |

Both ciphers add negligible overhead (`< 3 µs` round-trip) compared to acoustic frame airtime (`~100–1220 ms`).

### 6. Live Demo Calls (`demo_call.py`, `fig5_call_spectrogram`)
- **Call 1 (`results/demo_ahp_call.wav`, `19.42 s`):** Agent A ↔ Agent B over real **Opus 24 kbps** (`16-FSK + RS FEC`, `532 B` JSON → `367 B` CBOR+zlib, `10` frames) with deterministic burst loss injected at **Frame `#8`**. Triggered `RESUME_REQUEST` at `14.56 s`, retransmitted strictly **1 frame** (`11` sent, `691 B` wire bytes), achieved `exact_payload_match=True`, `aead_verified=True`, `detection_latency_ms=24.00 ms`, `context_switch_ms=0.141 ms`, and `disconnect_ms=0.008 ms`.
- **Call 2 (`results/demo_human_fallback.wav`, `2.56 s`):** Agent A ↔ Human (`peer_is_human=True`) timed out cleanly from `HANDSHAKE_WAIT` back to `IDLE_VOICE` (`fallback_to_voice=True`, `success=False`, zero leaked payload).

---

## Generated Artifacts

- **Figures (300-DPI `.png` + compact vector `.pdf`):**
  - `fig1_handshake_roc_latency.(png|pdf)` (`40 KB` PDF)
  - `fig2_phy_codec_comparison.(png|pdf)` (`63 KB` PDF)
  - `fig3_arq_resume_vs_restart.(png|pdf)` (`37 KB` PDF)
  - `fig4_e2e_ahp_vs_voice.(png|pdf)` (`39 KB` PDF)
  - `fig5_call_spectrogram.(png|pdf)` (**`449 KB` PDF**, rasterized spectrogram mesh with vector axes/labels — down from `12.4 MB`!)
- **Data tables & summaries:** `results/handshake_metrics.csv`, `results/phy_metrics.csv`, `results/arq_metrics.csv`, `results/e2e_metrics.csv`, `results/compression_crypto_metrics.json`, `results/demo_metadata.json`, `results/summary.json`
- **Audio recordings:** `results/demo_ahp_call.wav`, `results/demo_human_fallback.wav`

---

## License & Citation

This project is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) for details.

If you use this software, benchmark suite, or paper artifacts, please cite via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@misc{bares2026ahp,
  author       = {Bares, Ignacio},
  title        = {{AHP}: An Encrypted In-Band Audio Handshake Protocol for Machine-to-Machine Voice {AI} Communication},
  year         = {2026},
  howpublished = {\url{https://github.com/nachovoss/ahp-protocol}},
  note         = {Neurothread AI Lab, v0.2.0, Apache-2.0}
}
```

## Next Steps (Phase 3 Ideas)

1. **Dynamic Codec-Aware Rate Negotiation:** Probe channel SNR and codec phase stability during `KEY_EXCHANGE` to auto-select `16-FSK` (e.g., `AMR-WB 12.65k`), `D-OFDM DBPSK` (`Opus 24k` / `AMR-WB 15.85k`), or `D-OFDM DQPSK` (`G.711` / `Opus 32k` / `AMR-WB 23.85k`).
2. **Acoustic Echo Cancellation & Real PSTN/WebRTC Field Trials:** Evaluate AHP across live carrier VoLTE calls, browser-to-browser WebRTC `PeerConnection` media tracks, and real microphone/speaker acoustic loops.
3. **Interleaving / Dynamic Nonce Re-Masking on Retry:** Prevent deterministic ACELP codebook collisions on retry by applying a fresh lightweight scrambler/mask per retransmission attempt (`mfsk_fast` over `AMR-WB 12.65k`).
