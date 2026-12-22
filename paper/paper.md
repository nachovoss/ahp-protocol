# AHP · In-Band Transfer of Structured Records Between Voice Agents over Telephony Codecs

Ignacio Bares · Neurothread AI Lab · experimental draft 3

[Manuscript](main.pdf) · [LaTeX](main.tex) · [References](references.bib) · [Overleaf archive](ahp_paper_overleaf.zip) · [Wire format](../SPEC.md)

## Why transfer a record over a call?

An airline agent needs to pass a three-flight itinerary to a travel desk. The two systems have no shared booking API. Reading the record aloud turns exact fields into speech that the other agent has to transcribe. Hearing seat **4D** in place of **4B** changes a passenger's assignment in the receiving system, even if the booking code is correct.

The [local example](../examples/minimal.py) sends the booking code X7K9Q2, flight UA842 and seats 4A and 4B. It loses one of two fragments and retries just that fragment. The full itinerary used for the measurements below contains all three flights and additional fields.

## Reading the results

The experiment asks how much audio it takes for one agent to receive a map and the other to obtain confirmation. A fragment ACK means buffered. On EOF the receiver verifies and decodes once. If the receipt is lost, the caller can be uncertain even when the map arrived. The application still has to authorize a request. The [threat model](../SECURITY.md) explains the limitations of anonymous exchange.

### Discovery and false alarms

The [aligned discovery experiment](../results/handshake_metrics.csv) reuses five clean slots per tone and codec, adding noise to form 20 trials per tone at each SNR. The nominal detector needs two consecutive windows spanning 24 ms. AMR-WB 12.65 kb/s reached 72 ms at SNR ≥10 dB. The simulation budgets 350 ms for the tone exchange. Anonymous key negotiation ends at 2.814 s. The first DATA burst follows after 12 ms.

The clean negative test contains one-minute synthetic speech, 30 s each of pink and white noise, and the 16 DTMF digits. It produced no detections. These short synthetic controls alone cannot estimate the false-alarm rate of a call center.

We also scanned 5,323 English read-speech recordings from [LibriSpeech](https://www.openslr.org/12/) and the five WAV tracks of [Asterisk Opsound music on hold](https://docs.asterisk.org/About-the-Project/License-Information/Voice-Prompts-and-Music-on-Hold-License/). Each file starts on its own hop grid. Each path reuses the same recordings. Do not add the exposure hours across columns.

| Source | Files | Duration | 16 kHz PCM detections | 8 kHz mu-law detections |
|---|---:|---:|---:|---:|
| [LibriSpeech dev-clean](../results/librispeech.json) | 2,703 | 5.388 h | 0 | 0 |
| [LibriSpeech test-clean](../results/librispeech.json) | 2,620 | 5.403 h | 0 | 0 |
| [Asterisk Opsound 2.03](../results/hold_music.json) | 5 | 18.45 min | 0 | 0 |

Under a stationary Poisson model, the one-sided 95% upper limit with zero events is −ln(0.05) divided by the hours observed. This gives 0.278 detections/h for the two speech sets together on each path and 9.74/h for music. Correlated content and different call conditions limit extrapolation. This counts either tone type and does not measure completed false handshakes.

To repeat, extract dev-clean and test-clean into the same LibriSpeech directory. Verify the [OpenSLR checksums](https://www.openslr.org/resources/12/md5sum.txt). For music use the [WAV archive](https://downloads.asterisk.org/pub/telephony/sounds/releases/asterisk-moh-opsound-wav-2.03.tar.gz) and check the archive digest in the results. Only the aggregate results are distributed here.

```sh
python -m benchmarks.librispeech path/to/LibriSpeech
python -m benchmarks.negative path/to/opsound-wav
python -m benchmarks.negative path/to/opsound-wav --mulaw
```

The scanner uses a conservative FFT energy screen on the same hop grid before passing each candidate to the reference detector. A decision consumes its confirming windows. Files are scanned in 10 s blocks with a two-hop overlap. The mu-law path resamples blocks to 8 kHz as needed, then encodes and decodes each block.

### Frames and sessions

* The [initial sweep](../results/phy_metrics.csv) uses twelve 40-byte modem inputs per condition. A missing or wrong-length output is an erasure. The bit error rate is conditional on observable bits. Packet errors include erasures.
* The [extended matrix](../results/extended/matrix.csv) uses 300 inputs per condition across nine AMR-WB rates, four modems and two input lengths. A 52-byte input wraps the same 40 bytes in a link frame. The waveform content, alignment, noise and duration can all differ between sizes. [All 21,600 attempts](../results/extended/frames.csv) and [environment](../results/extended/environment.txt) are included. Batches of 50 share codec state. Each rate sees paired noise draws within a profile and length. At 12.65 kb/s and 20 dB the 52-byte failures were 0, 1, 282 and 300 for 16-FSK, dual 8-FSK, DBPSK and DQPSK respectively.
* The [100 sessions](../results/extended/sessions.csv) use one itinerary with fresh ephemeral keys. Each burst is filtered, transcoded separately and passed to the opposite endpoint. All 100 attempts delivered and confirmed exactly in these five selected configurations. Across those sessions 36 DATA bursts were retried using base 16-FSK. Audio is supplied in complete burst windows. These are controlled trials.
* The [PCM noise sweep](../results/reliability.csv) uses a short identity record and 30 attempts at each of eleven SNRs. At −6 dB, only one of 30 confirmed. That record was exact. At −8 dB none arrived, so conditional accuracy is undefined.
* The [retry model](../results/arq_metrics.csv) examines 20 full fragments under forward losses with perfect feedback and unlimited retries. It compares with starting from zero. The [summary](../results/summary.json) includes a separate audio-level check with one loss and finite retries.

### Time to confirmation

| Synthetic record | Compact JSON | CBOR | Selected representation | DATA fragments | Base 16-FSK | Opus 24 DBPSK | Speech model |
|---|---:|---:|---:|---:|---:|---:|---:|
| Identity | 130 B | 111 B | 111 B | 4 | 13.460 s | 11.230 s | 41.44 s |
| Medical | 437 B | 396 B | 315 B | 9 | 24.772 s | 19.430 s | 94.98 s |
| Itinerary | 1,148 B | 941 B | 588 B | 16 | 40.382 s | 30.822 s | 263.49 s |

The [duration table](../results/e2e_metrics.csv) includes one clean audio exchange per record and codec/profile combination. The smallest CBOR map would grow to 119 B with zlib. The base column covers G.711 mu-law, Opus 24 and AMR-WB 12.65. The analytical model uses 150 words/min, 1.8 critical characters/s, 1.9 s processing and 2.5 s read-back per turn, with two, three and four turns. Its ratio to measured audio is 3.08–8.55×. No spoken agent pair was timed.

## Reproducing the study

Follow the [setup instructions](../README.md) from the checkout root. Run the extended matrix before plotting so Fig. 2 can read the two 300-trial panels. The deterministic inputs are seeded. Secure session keys remain fresh, so encrypted waveforms and retry counts may change. The test vectors alone use public fixed keys.

```sh
python -m benchmarks.extended
python -m benchmarks.sessions
python -m benchmarks.run_all
python demo_call.py
python -m pytest -q
python paper/build_overleaf_zip.py
tectonic paper/main.tex
```

The packaging script copies the five vector figures and checks citations and internal references. Compile the PDF separately or upload the archive to Overleaf. The offline exchange demo includes synthetic speech before and after the protocol, which is excluded from the clean timing table.

The Python reference handles 8 and 16 kHz PCM. The independent [TypeScript receiver](../examples/interop/receiver.mts) checks the clean anonymous 8 kHz base profile with known burst boundaries. Field testing still needs consenting endpoints, real gateways, diverse background audio and an actual spoken comparison. See the [evaluation checklist](../CONTRIBUTING.md).

Archived v0.3.0 snapshot: [doi:10.5281/zenodo.25522880](https://doi.org/10.5281/zenodo.25522880) (concept DOI: [10.5281/zenodo.25522879](https://doi.org/10.5281/zenodo.25522879)). Package: [`ahp-protocol==0.3.0` on PyPI](https://pypi.org/project/ahp-protocol/).
