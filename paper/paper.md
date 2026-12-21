# AHP: An Encrypted In-Band Audio Handshake Protocol for Machine-to-Machine Voice AI Communication

> *Markdown preview mirror of [`main.tex`](./main.tex) (IEEEtran conference manuscript), synced with [`ahp_paper_overleaf.zip`](./ahp_paper_overleaf.zip) for Overleaf or arXiv.*

**Ignacio Bares**  
*Neurothread AI Lab — Vidreres, Spain* (`ignacio@ignaciobares.com`)

---

## Abstract

Interactive conversational AI voice agents increasingly interact with other voice agents over legacy telephone networks (PSTN, VoLTE, and SIP trunks), where out-of-band data channels such as REST APIs or WebRTC `RTCDataChannel` are unavailable end to end. Existing systems fall back to serializing structured records through a lossy *LLM → TTS → voice codec → ASR → LLM* cascade, incurring minutes of latency, transcription errors on alphanumeric identifiers, and exposure of sensitive payloads in call recordings. We present the **Audio Handshake Protocol (AHP)**, an end-to-end, application-layer link and transport protocol operating strictly inside the 300–3400 Hz telephony passband. AHP combines: (i) a language-independent dual-tone acoustic handshake detected via a Hann-windowed Goertzel bank in **24.0 ms** on PCM, G.711, and Opus (**0.0% FPR** across 136 stress tests) with silent fallback to human speech; (ii) a pluggable modem layer comparing non-coherent 16-FSK / 2×8-FSK and differential OFDM (DBPSK/DQPSK) protected by Reed–Solomon FEC and chirp synchronization; (iii) ephemeral X25519 key exchange with HKDF-SHA256 directional keys and AEAD encryption (`ChaCha20-Poly1305` or `AES-256-GCM`) over CBOR+zlib payloads; and (iv) a 12-byte CRC-32 frame header with selective `RESUME_REQUEST` retransmission. Across **9 real codecs** via `ffmpeg` (PCM, G.711 μ/A-law, Opus 16/24/32 kbps, and cellular AMR-WB 12.65/15.85/23.85 kbps), results expose a stark VoLTE vocoder threshold: AMR-WB at 12.65 kbps destroys phase-modulated OFDM (83–100% PER) while non-coherent 16-FSK achieves 0% PER, whereas RS FEC unlocks D-OFDM DBPSK at 15.85 kbps (577.4 bps, 8.3% PER) and DQPSK at 23.85 kbps (952.4 bps, 8.3% PER). Selective resumption reduces wire bytes by **68.4%** at 10% loss and **94.5%** at 20% loss compared to full restart, and AHP achieves **5.03×–22.35×** transaction speedups over an analytical spoken Voice AI baseline with 100% AEAD-verified exact recovery.

**Index Terms:** Audio Handshake Protocol, Voice AI Agents, In-Band Modem, Telephony Codecs, AMR-WB, Opus, G.711, Goertzel Algorithm, Authenticated Encryption, Selective ARQ.

---

## I. Introduction

Autonomous voice agents powered by LLMs, ASR, and neural TTS are rapidly being deployed for healthcare scheduling, travel booking, financial verification, and customer support. Inevitably, caller-side AI assistants now routinely place calls to callee-side AI agents over PSTN, VoLTE, or enterprise SIP trunks. When both endpoints share a web session, structured JSON travels out of band via HTTP APIs or WebRTC data channels. Over legacy telephony infrastructure, however, no universal end-to-end data plane exists across heterogeneous carriers and PBXs: the sole guaranteed common denominator is the voice-band audio stream (300–3400 Hz).

Forcing two machines to exchange UUIDs, confirmation codes, dates, amounts, or policy tokens through spoken natural language creates three severe drawbacks:
1. **Latency and compute waste:** Every field traverses TTS, lossy speech coding, ASR, and turn-taking endpointing, expanding sub-kilobyte payloads into multi-minute conversations.
2. **Reliability degradation:** Even low character error rates (CER) render verbatim identifiers unusable, forcing repetitive read-back confirmation turns.
3. **Confidentiality risk:** Sensitive PII spoken aloud is captured verbatim in carrier media taps, PBX call recordings, and ASR transcripts.

Recent hackathon demos such as GibberLink (built atop `ggwave`) popularized switching from speech to acoustic modem bursts, but negotiate verbally (slow, language-dependent, prompt-injection vulnerable), lack E2E encryption, lack selective recovery from burst loss, and target free-field speaker–microphone paths rather than lossy telephony vocoders. Standardized emergency systems such as 3GPP eCall solve cellular in-band transfer, but only for fixed-size, unencrypted emergency telemetry.

**Contributions:**
1. **Complete Voice-AI In-Band Protocol:** Six-state FSM integrating dual-tone Goertzel handshake (< 50 ms nominal), silent human fallback, ephemeral X25519 + HKDF-SHA256 + AEAD E2E encryption, CBOR+zlib packing, 12-byte CRC-32 framing, and selective `RESUME_REQUEST`.
2. **Cross-Codec Evaluation Across 9 Real Codecs:** `ffmpeg`-backed evaluation across PCM, G.711 (μ/A-law), Opus (16/24/32 kbps), and cellular AMR-WB (12.65/15.85/23.85 kbps), revealing the exact ACELP bitrate threshold for phase-coherent modulations.
3. **Quantified Selective ARQ & E2E Gains:** 68.4%–94.5% mean wire-byte reduction at 10–20% loss vs. restart-from-0, and 5.03×–22.35× speedups vs. an analytical spoken Voice AI baseline.
4. **Open Reproducible Testbed & Live Studio:** Python reference stack (173 passed tests), 30.39 s batched benchmark suite, recorded WAV demos, and an offline FastAPI/WebSocket visual studio (*AHP Live Studio*).

---

## II. Background and Related Work

### Table I: Comparison of AHP with Existing Voice-Band and AI-to-AI Audio Systems

| Capability | ITU-T V.8 / V.152 | 3GPP eCall | GibberLink (`ggwave`) | **AHP (This Work)** |
| :--- | :---: | :---: | :---: | :---: |
| In-band non-verbal handshake | Yes (gateway-assisted) | Yes (push tone) | No (spoken prompt) | **Yes (Goertzel, < 50 ms nom.)** |
| Silent fallback to human speech | Partial | Yes | No | **Yes (formal FSM + cooldown)** |
| E2E authenticated encryption | No | No | No | **Yes (X25519 + ChaCha20 / AES-GCM)** |
| Selective frame resumption | Varies | Fixed HARQ (MSD) | No | **Yes (`RESUME_REQUEST` by `SEQ_NUM`)** |
| Arbitrary structured payloads | Yes (stream) | No (fixed MSD) | Small text | **Yes (CBOR + zlib + CRC-32)** |
| Lossy codec evaluation | Primarily G.711 | AMR / AMR-WB | No (free-field) | **PCM, G.711, Opus, AMR-WB (9 codecs)** |

---

## III. Threat Model and Design Goals

- **In-scope adversaries:** Passive eavesdroppers recording RTP/PSTN media; ambient noise, DTMF, and speech that must not cause false triggers; transient packet loss or codec corruption.
- **Out-of-scope / non-goals:** Unauthenticated ephemeral X25519 defends against passive interception (forward secrecy vs. recordings) but not active MITM audio injection; binding keys to STIR/SHAKEN or pinned identities is left for future work.
- **Design targets:** `< 50 ms` detection, `< 100 ms` context switch, `300–3400 Hz` passband, AEAD confidentiality + CRC-32 pre-filter, `< 50 ms` clean disconnect.

---

## IV. AHP Protocol Architecture

### A. Six-State FSM and Timer Harmonization

Two timers are explicitly separated: $T_{\text{ack}} = 500\text{ ms}$ (per-attempt wait, configurable for high-RTT PSTN links) and $T_{\text{cooldown}} = 10\text{ s}$ (after fallback so humans are not repeatedly probed).

| State | Input Event | Action | Next State |
| :--- | :--- | :--- | :--- |
| `IDLE_VOICE` | Data trigger or `PROBE` tone | Emit `PROBE` or start ACK response | `HANDSHAKE_WAIT` |
| `HANDSHAKE_WAIT` | Valid `ACK` within $T_{\text{ack}}$ | Mute ASR/TTS; route PCM to modem | `KEY_EXCHANGE` |
| `HANDSHAKE_WAIT` | Timeout ($> T_{\text{ack}}$) or failure | Trigger $T_{\text{cooldown}}$; preserve voice | `IDLE_VOICE` |
| `KEY_EXCHANGE` | Mutual X25519 keys verified | Derive directional HKDF AEAD keys | `DATA_TRANSFER` |
| `DATA_TRANSFER` | `DATA` frame RX / TX | Encode/decode encrypted framed chunks | `DATA_TRANSFER` |
| `DATA_TRANSFER` | CRC/FEC fail or missing `SEQ_NUM` | Emit `RESUME_REQUEST` ($i_{\text{miss}}$) | `RESUME_REQUEST` |
| `RESUME_REQUEST` | Index $i_{\text{miss}}$ received | Retransmit strictly from $i_{\text{miss}}$ | `DATA_TRANSFER` |
| `DATA_TRANSFER` | All frames ACKed / abort | Exchange `EOF` / `EOF_ACK`; flush | `DISCONNECT_TO_VOICE` |
| `DISCONNECT_TO_VOICE` | Audio pipeline restored | Unmute voice; inject decoded JSON | `IDLE_VOICE` |

### B. In-Band Acoustic Handshake & Goertzel Detector

At $f_s = 16\text{ kHz}$ with window $N = 256$ (16 ms, $\Delta f = 62.5\text{ Hz}$) and hop $H = 128$ (8 ms):
$$\mathcal{F}_{\mathrm{PROBE}} = \{1875.0,\, 2625.0\}\text{ Hz (bins 30, 42)}, \qquad \mathcal{F}_{\mathrm{ACK}} = \{2125.0,\, 2875.0\}\text{ Hz (bins 34, 46)}.$$

Guard bins sit at $\{1625, 2000, 2250, 2375, 2500, 2750, 3000\}\text{ Hz}$. A window triggers only when:

$$\frac{P(f_1) + P(f_2)}{E_{\mathrm{tot}}} \ge 0.28, \qquad 10\log_{10}\frac{\min(P(f_1), P(f_2))}{\max(P_{\mathrm{guard}}, P_{\mathrm{opp}})} \ge 8.5\text{ dB}, \qquad \left|10\log_{10}\frac{P(f_1)}{P(f_2)}\right| < 8.0\text{ dB}.$$

Requiring $K = 2$ consecutive windows yields **24.0 ms** nominal onset-to-decision latency.

### C. Pluggable Physical Layer and RS FEC

Every burst begins with a Tukey-tapered linear FM chirp (`500 → 2800 Hz`, 40 ms) + 8 ms guard for normalized FFT cross-correlation sync. Four modems fit inside `562.5–2812.5 Hz`:
- **`mfsk` (16-FSK Robust):** 625–2500 Hz, 125 Hz spacing, 8+1 ms symbol, **444.4 bps** raw.
- **`mfsk_fast` (2×8-FSK):** 625–1500 Hz & 1875–2750 Hz (375 Hz gap), **666.7 bps** raw.
- **`ofdm_dbpsk`:** 20 subcarriers (`562.5–2812.5 Hz`), $N_{\text{fft}}=256$, $N_{\text{cp}}=64$, $\tanh$ soft-clip, **1000.0 bps** raw.
- **`ofdm_dqpsk`:** Gray-coded DQPSK on same 20 subcarriers, **2000.0 bps** raw.

Optional shortened Reed–Solomon GF(2⁸) FEC (`0x11D`, $n_{\text{sym}}=6$, corrects $t=3$ bytes/block) protects both the 2-byte length header and payload bytes.

### D. E2E Encryption, Packing, Framing & Selective ARQ

Ephemeral X25519 keys are exchanged over the audio modem; HKDF-SHA256 derives directional TX/RX keys. Payloads are packed via CBOR + optional `zlib` (level 9), encrypted with `ChaCha20-Poly1305` or `AES-256-GCM` (AAD = `AHP-v1|cipher|phy`), and segmented into 12-byte-header frames:

| Field | Length | Description |
| :--- | :---: | :--- |
| `MAGIC` | 1 B | Delimiter constant (`0xA4`) |
| `FRAME_TYPE` | 1 B | `DATA`, `ACK`, `RESUME_REQ`, `KEY_EXCH`, `EOF`, `EOF_ACK` |
| `SEQ_NUM` | 2 B | Fragment index (`0x0000–0xFFFF`) |
| `TOTAL_SEQS` | 2 B | Total message fragments |
| `PAYLOAD_LEN` | 2 B | Payload length $N$ in bytes |
| `CHECKSUM` | 4 B | CRC-32 over 8-byte header prefix + payload |
| `PAYLOAD` | $N$ B | Encrypted fragment (default 40 B) |

---

## V. Reference Implementation and Evaluation Testbed

- Python stack (`ahp/`), real `ffmpeg` transcoding (`G.711`, `libopus`, `libvo_amrwbenc` via `.3gp`).
- Orthogonal down-chirp (`2800 → 500 Hz`) batched evaluation running Experiments 1–4 in **30.39 s**.
- **173 passed tests** in `pytest` + offline **AHP Live Studio** (`web/server.py`, FastAPI + WebSocket + Web Audio API + FFT Canvas).

---

## VI. Experimental Evaluation

### A. Acoustic Handshake Performance & False Positives

![Figure 1 — Handshake ROC and Latency](../results/figures/fig1_handshake_roc_latency.png)

- `pcm`, `g711_ulaw`, `opus_16k`, `opus_24k`: **100.0% TPR** at 0–30 dB, constant **24.0 ms** latency (≥ 10 dB).
- `amrwb_23.85k`: **100.0% TPR** at 0–30 dB, **25.12 ms** mean / **32.0 ms** max latency (≥ 10 dB).
- `amrwb_12.65k`: 67.5% @ 0 dB, 95.0% @ 5 dB, **100.0% TPR** @ 10–30 dB; **33.08 ms** mean, **48.0 ms** p95, rare ACELP tail 72.0 ms max.
- **False positives:** **0 / 136 (0.0% FPR)** across 60 s speech, 30 s pink, 30 s white, and 16 DTMF digits.

### B. Physical Layer Across Nine Voice Codecs & RS FEC

![Figure 2 — PHY x Codec Comparison](../results/figures/fig2_phy_codec_comparison.png)

| Family | Codec | `mfsk` No FEC / FEC | `mfsk_fast` No FEC / FEC | `ofdm_dbpsk` No FEC / FEC | `ofdm_dqpsk` No FEC / FEC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Uncomp. | PCM (16 kHz) | 388.3 (0%) / 318.7 (0%) | 559.4 (0%) / 458.5 (0%) | 747.7 (0%) / 629.9 (0%) | 1194.0 (0%) / **1039.0 (0%)** |
| PSTN | G.711 μ-law | 388.3 (0%) / 318.7 (0%) | 559.4 (0%) / 458.5 (0%) | 747.7 (0%) / 629.9 (0%) | 1194.0 (0%) / **1039.0 (0%)** |
| PSTN | G.711 A-law | 388.3 (0%) / 318.7 (0%) | 559.4 (0%) / 458.5 (0%) | 747.7 (0%) / 629.9 (0%) | 1194.0 (0%) / **1039.0 (0%)** |
| VoIP | Opus 16 kbps | 388.3 (0%) / 318.7 (0%) | 559.4 (0%) / **458.5 (0%)** | 373.8 (50%) / 524.9 (16.7%) | 0.0 (100%) / 86.6 (91.7%) |
| VoIP | Opus 24 kbps | 388.3 (0%) / 318.7 (0%) | 559.4 (0%) / 458.5 (0%) | 747.7 (0%) / **629.9 (0%)** | 895.5 (25%) / 865.8 (16.7%) |
| VoIP | Opus 32 kbps | 388.3 (0%) / 318.7 (0%) | 559.4 (0%) / 458.5 (0%) | 747.7 (0%) / 629.9 (0%) | 1094.5 (8.3%) / **1039.0 (0%)** |
| VoLTE | AMR-WB 12.65k | 291.3 (25%) / **318.7 (0%)** | 373.0 (33.3%) / 458.5 (0%) | 0.0 (100%) / 105.0 (83.3%) | 0.0 (100%) / 0.0 (100%) |
| VoLTE | AMR-WB 15.85k | 388.3 (0%) / 318.7 (0%) | 559.4 (0%) / 458.5 (0%) | 186.9 (75%) / **577.4 (8.3%)** | 0.0 (100%) / 0.0 (100%) |
| VoLTE | AMR-WB 23.85k | 388.3 (0%) / 318.7 (0%) | 559.4 (0%) / 458.5 (0%) | 747.7 (0%) / 629.9 (0%) | 597.0 (50%) / **952.4 (8.3%)** |

*(Goodput in bps, PER in parentheses, 20 dB SNR, $N=12$ trials. Note: on full 16-frame encrypted E2E sessions over AMR-WB 12.65k, single-tone `mfsk` achieved 6/6 reliability vs. 4/6 for dual-tone `mfsk_fast` due to rare deterministic ACELP codebook collisions on retry.)*

### C. Selective Resumption vs. Full Restart

![Figure 3 — ARQ RESUME_REQUEST vs Restart](../results/figures/fig3_arq_resume_vs_restart.png)

- **10% loss (MC $N=200$):** 1,210.2 B vs. 3,835.3 B (**−68.4%** bytes), 29.70 s vs. 93.18 s (**−68.1%** time), 2.29 vs. 51.62 retx (**−95.6%**).
- **20% loss (MC $N=200$):** 1,385.0 B vs. 25,329.2 B (**−94.5%** bytes), 34.48 s vs. 623.54 s (**−94.5%** time), 5.01 vs. 445.02 retx (**−98.9%**).
- **Real audio session check (21 frames, drop #10):** 1 vs. 11 retx (**−90.9%**), 1,246 B vs. 1,766 B, 30.77 s vs. 43.09 s.

### D. End-to-End Transfer, Compression & AEAD Benchmarks

![Figure 4 — E2E AHP vs Analytical Voice AI](../results/figures/fig4_e2e_ahp_vs_voice.png)

| Payload Scenario | JSON | CBOR / +zlib | Analytical Voice AI† | AMR-WB 12.65k (`mfsk`) | Opus 24k (`ofdm_dbpsk`) | Max Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Small (KYC Token) | 130 B | 111 / 119 B (0.915×) | 41.44 s | 8.24 s (5.03×) | **4.45 s** | **9.31×** |
| Medium (Medical Booking) | 437 B | 396 / 315 B (0.721×) | 94.98 s | 14.33 s (6.63×) | **7.51 s** | **12.65×** |
| Large (Flight Itinerary) | 1,148 B | 941 / 588 B (0.512×) | 263.49 s | 22.83 s (11.54×) | **11.79 s** | **22.35×** |

† Analytical baseline: 150 WPM prose, 1.8 chars/s spelled alphanumeric codes, 1.9 s/turn ASR+LLM+TTS latency, 2.5 s/turn confirmation read-back.  
CPU timings: context switch **0.033–0.040 ms**, disconnect **0.005–0.009 ms**, `AES-256-GCM` **0.538–0.791 µs/op**, `ChaCha20-Poly1305` **0.713–1.308 µs/op** (< 3 µs round-trip).

### E. End-to-End Call Spectrogram & Human Fallback

![Figure 5 — Annotated Call Spectrogram](../results/figures/fig5_call_spectrogram.png)

Recorded `demo_ahp_call.wav` (`19.42 s`, Opus 24 kbps, `16-FSK`, drop `#8` at `14.56 s`): `24.0 ms` detection, `0.141 ms` switch, `0.008 ms` disconnect, `11` sent frames (`1` retx, `691 B` wire bytes), `exact_payload_match=True`, `aead_verified=True`. Recorded `demo_human_fallback.wav` (`2.56 s`): clean timeout fallback to `IDLE_VOICE` (`fallback_to_voice=True`, `success=False`).

---

## VII. Discussion, Limitations, and Future Work

1. **WebRTC AEC/NS/AGC/DTX & Live Field Trials:** Testing chirp-based handshakes over live VoLTE/PSTN and browser WebRTC media paths.
2. **Live ASR/TTS Baselines & Human Speech Corpora:** Extending analytical baseline and synthetic-speech FPR tests with real corpora (e.g., LibriSpeech) and production ASR/TTS APIs.
3. **Adaptive Rate Negotiation & Per-Retry Scrambling:** Auto-selecting PHY mode from `KEY_EXCHANGE` measurements and applying whitening masks on retry to prevent ACELP `mfsk_fast` collisions.
4. **Active MITM Protection:** Binding ephemeral X25519 keys to STIR/SHAKEN or pinned caller identities.

---

## VIII. Conclusion

AHP provides an encrypted, language-independent in-band data link enabling AI voice agents to exchange structured JSON over unmodified telephony channels. Across nine real codecs, AHP attains 0.0% FPR, 24.0 ms detection on PCM/G.711/Opus (33.1 ms mean on AMR-WB 12.65k), up to 1,039 bps error-free goodput, quantitative characterization of the AMR-WB ACELP phase threshold, 68.4%–94.5% mean byte savings from selective `RESUME_REQUEST`, and 5.03×–22.35× faster structured payload transfer than spoken Voice AI.

## Artifact Availability

Source code, 173-test `pytest` suite, batched benchmark scripts, CSV/JSON summaries, vector PDF figures, demo WAV recordings, and the offline *AHP Live Studio* are publicly available under the Apache License 2.0 at https://github.com/nachovoss/ahp-protocol.

---

## References

1. Reaves, Blue, & Traynor, *"AuthLoop: End-to-End Cryptographic Authentication for Telephony over Voice Channels,"* USENIX Security '16, pp. 963–978, 2016.
2. Werner et al., *"Cellular In-Band Modem Solution for eCall Emergency Data Transmission,"* IEEE VTC Spring 2009.
3. Goertzel, *"An Algorithm for the Evaluation of Finite Trigonometric Series,"* Amer. Math. Monthly, 65(1):34–35, 1958.
4. Reed & Solomon, *"Polynomial Codes Over Certain Finite Fields,"* J. SIAM, 8(2):300–304, 1960.
5. Valin, Vos, & Terriberry, *"Definition of the Opus Audio Codec,"* IETF RFC 6716, 2012.
6. Krawczyk & Eronen, *"HKDF,"* IETF RFC 5869, 2010.
7. Langley, Hamburg, & Turner, *"Elliptic Curves for Security,"* IETF RFC 7748, 2016.
8. Nir & Langley, *"ChaCha20 and Poly1305 for IETF Protocols,"* IETF RFC 8439, 2018.
9. Bormann & Hoffman, *"CBOR,"* IETF RFC 8949, 2020.
10. Dworkin, *"GCM and GMAC,"* NIST SP 800-38D, 2007.
11. ITU-T G.711 (1988), V.8, and V.152; 3GPP TS 26.171 (AMR-WB) and TS 26.267 (eCall).
12. Gerganov, *"ggwave: Tiny Data-over-Sound Library,"* GitHub.
13. Starkov & Pidkuiko, *"GibberLink: Data-over-Sound Communication Protocol for AI Voice Agents,"* ElevenLabs London Hackathon, Feb. 2025.
