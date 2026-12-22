# Audio Handshake Protocol · experimental wire draft 3

This is the normative profile for **ahp-protocol 0.3.x**. Implementations of the earlier simulator are incompatible. The wire version byte is 3. Application schemas, authorization and task completion are outside this transport. “Must” denotes a condition for interoperability. [Fixtures](test_vectors/session.json) contain public test keys, whole frames and modem codewords.

## 1. Roles and timing

One calling leg sends one map to one answering leg. The call originator has priority even when both applications have data pending. Only it can emit PROBE. The answering leg queues its own outbound work for another session. A caller ignores another PROBE. If direction is unknown, the application must assign complementary roles before starting. There is no audio-only election in this draft.

Both devices use local monotonic clocks in milliseconds. There is no global packet counter or out-of-band delivery signal. Submit the emitted audio immediately in order. The reference simulator inserts a 30 ms gap before the tone reply and 12 ms for subsequent turns. Timer origins for responses are the end of local transmission. A host should include any additional playout queue delay.

| State or condition | Action |
|---|---|
| Idle | Caller sends PROBE. Callee listens and sends TONE_ACK only after a detection. |
| Waiting for TONE_ACK | Wait 500 ms by default. On timeout, return to voice. Host observes a 10 s cooldown before another probe. Tones can be audible. |
| Key exchange | Caller sends offer. Callee accepts one valid offer, returns selection and may repeat the same selection for an identical offer before any DATA. |
| DATA | One outstanding fragment. Callee accepts the next index, buffers it once and returns a protected ACK naming the accepted index. ACK means buffered. |
| Missing DATA | On a gap following a response, the callee can request its first missing index once. It uses 400 ms plus the longer of a full DATA burst on the selected and base profiles. Later gaps are handled by caller timeouts. |
| Request or timeout | Retry only the outstanding request. Default reply deadline is 2,400 ms. Default maximum is five retries each for the key offer, each DATA fragment and EOF. Exhaustion stops the sender. |
| Closing | After all DATA ACKs, caller sends EOF. Callee verifies and decodes once, then sends EOF_ACK. The caller needs a valid EOF_ACK for confirmation. |
| Linger | Retain the receipt for duplicate EOF for (retries + 1) × (reply timeout + 2,500 ms) from the first accepted EOF. Respond again without delivering twice. |
| Return to voice | Caller may have an uncertain outcome. Map receipt is distinct from approval or completion of any business action. |

The initial callee key wait uses the linger duration from PROBE reception. After a selection or ACK, the callee expires an incomplete session after the gap timer plus (retries + 1) × (full base DATA duration + reply timeout). Idle expiry discards the session. Timeout values are local defaults. Both legs must budget for the slowest response and the round-trip delay.

## 2. PCM and acoustic discovery

Mono PCM, 8,000 or 16,000 samples/s, normalized to [-1,1]. Reference WAV is signed little-endian 16-bit. G.711 mu-law adapters use raw 8 kHz bytes. Time intervals below apply to either sample rate.

* PROBE uses 1875 and 2625 Hz. TONE_ACK uses 2125 and 2875 Hz. Sum two zero-phase sines at 0.35 peak each for 80 ms. Pad with 40 ms silence on either side. At each end apply the mirrored first 5 ms ramp 0.5 − 0.5 cos(pi i / L), i = 0 … L−1.
* The reference detector uses a symmetric Hann window of 16 ms, hop 8 ms (N/H = 128/64 or 256/128). Absolute bin indices are 30, 42 and 34, 46. Let P be squared unnormalized DFT magnitude, E the windowed sum of squares. Require unwindowed RMS ≥ 0.0001, 2(P1+P2)/(N E) ≥ 0.28, weaker tone ≥ 8.5 dB above the strongest competitor, and absolute pair imbalance < 8 dB.
* Competitors include the other pair and 1625, 2000, 2250, 2375, 2500, 2750, 3000 Hz. Require two consecutive hits. The nominal 24 ms decision is distinct from negotiation and key transfer.

## 3. Link bytes

Integers are unsigned, big-endian. Every frame has exactly 12+L bytes. Reject bad magic, unknown types, bad lengths and CRC errors before use.

| Offset | Bytes | Field |
|---|---:|---|
| 0 | 1 | Magic 0xA4 |
| 1 | 1 | DATA=1, ACK=2, RESUME_REQUEST=3, KEY_EXCHANGE=4, EOF=5, EOF_ACK=6 |
| 2 | 2 | Sequence, zero-based for DATA |
| 4 | 2 | Total DATA fragments N or key count 2 |
| 6 | 2 | Payload length L |
| 8 | 4 | CRC-32/ISO-HDLC over bytes 0–7 followed by payload, as unsigned zlib.crc32 |
| 12 | L | Payload |

CRC detects accidental corruption. A control's cryptographic validation is mandatory even if the CRC passes. A tone ACK is acoustic discovery only.

## 4. Negotiation

KEY_EXCHANGE uses sequence 0 for the offer and 1 for the answer, total 2. Each contains the following 40 bytes and, only in pre-provisioned mode, a 32-byte proof.

| Offset | Width | Description |
|---|---:|---|
| 0 | 1 | Version 3 |
| 1 | 1 | Sender capability mask, bit i enables PHY i, bit 0 mandatory, upper four bits zero |
| 2 | 1 | Preferred PHY in offer, selected PHY in answer. 0 = 16-FSK, 1 = 2×8-FSK, 2 = DBPSK, 3 = DQPSK |
| 3 | 1 | Cipher 0 = ChaCha20-Poly1305, 1 = AES-256-GCM. Must match local policy |
| 4 | 1 | Actual representation, 0 = CBOR, 1 = zlib(CBOR) |
| 5 | 1 | DATA parity bytes. 0 disables coding, 1–32 enabled, default 6 |
| 6 | 2 | DATA chunk size 1–200 bytes, default 40 |
| 8 | 32 | Raw ephemeral X25519 public key |

Each endpoint generates a fresh key for every session. Reject identical keys and invalid exchanges. Selection must be offered and supported. Choose the preference if available, otherwise profile 0. The answer echoes bytes 3–7 exactly. Reject unsupported fields before sending any record. Keys and all controls always use base 16-FSK with six parity bytes. DATA uses the selected profile. A retry may switch that fragment to the base profile including FEC, reusing identical encrypted bytes. Subsequent fragments return to the selected profile. Receivers must check both encodings. This recovery policy does not estimate channel capacity.

## 5. Protection and records

All literal strings below are ASCII without terminators. Concatenation is denoted by ||. Use a standard cryptographic library. The labels containing v1 are preserved HKDF labels, independent of the wire version.

* In provisioned mode use one independently distributed random 32-byte secret per peer pair. Offer proof = HMAC-SHA256(secret, "AHP/3I" || offer40). Answer proof = HMAC-SHA256(secret, "AHP/3R" || entire_offer || answer40). Validate in constant time before accepting, never fall back to anonymous. Proofs establish possession of the configured secret. No certificate, phone number or delegated authorization is inferred. Anonymous mode has no peer identity assurance.
* Compute X25519 with the peer key. HKDF-SHA256 uses that result as input key material and caller_public || callee_public as salt. Derive separate 32-byte keys with info "ahp-v1-i2r" for caller to callee and "ahp-v1-r2i" for the reverse direction.
* Let T = "AHP/3" || SHA256(entire_offer || entire_answer), including any proofs and excluding link headers. Each direction starts its own 96-bit counter at 0. The AEAD envelope is counter in 12 bytes || ciphertext || 16-byte tag. Increment once per new seal. Cached transmissions can repeat exact bytes. Never reuse a nonce for a new seal.
* Serialize one CBOR map. Use JSON-compatible values for interoperability. Try zlib level 9 only when enabled and choose it only when shorter. Seal once with AAD T || "D" and split in order. N is 1–4096. All chunks except the last have full negotiated length. Reject conflicting duplicates. A repeated identical fragment receives another ACK. A future index elicits the first missing index.
* ACK, RESUME_REQUEST, EOF and EOF_ACK carry an AEAD envelope for the empty string, L = 28. AAD is T || type_u8 || sequence_u16 || N_u16. For ACK name the accepted index. For RESUME_REQUEST name the first missing index and use N=0 only while unknown. Caller acts only on its outstanding index. EOF and EOF_ACK require sequence = N and the agreed count.
* On valid EOF with all fragments, verify the reassembled envelope before decompression. Reject invalid tags, trailing bytes, bad zlib, non-map input and records over 1 MiB decompressed. Hand the result to the application once. Do not execute received text as instructions. See [SECURITY.md](SECURITY.md).

## 6. Modem bytes and symbols

The physical bytes are length_u16 of the link frame including CRC, followed by its own parity, then the whole link frame followed by body parity. Systematic shortened Reed–Solomon uses GF(256), polynomial 0x11D, generator 2, consecutive roots starting at exponent 0, highest coefficient first. Header parity is min(4, body parity). With zero parity neither part adds bytes. Bits are sent MSB first. Pad the final symbol with low zero bits.

Every burst starts with 4 ms silence, a 40 ms linear sine chirp from 500 to 2800 Hz, peak 0.75, symmetric Tukey alpha 0.15, then 8 ms silence. Append 16 ms silence after the last symbol.

* Base 16-FSK sends one 4-bit integer k per 9 ms. Use a zero-phase sine at 625 + 125 k Hz, peak 0.72, symmetric Tukey alpha 0.15 over the active 8 ms, then 1 ms zero.
* Fast FSK sends two 3-bit integers simultaneously using 625 + 125 k and 1875 + 125 j Hz, respectively, peak 0.36 each and the same timing.
* OFDM uses a 16 ms real inverse FFT, 4 ms cyclic prefix, positive bins 9,11,13,15,17,19,21,23,25,27,28,30,32,34,36,38,40,42,44,45 in this order. Other independent bins are zero. Prepend the reference signs + − + + − + − + − − + − + + − − + + − +. Multiply previous carriers by +1/−1 for DBPSK 0/1 or +1,+i,−1,−i for DQPSK 00,01,11,10. Normalize the IFFT body to RMS 0.22, apply 0.78 tanh(x/0.78), then copy the prefix from the tail.

Match serialized bytes exactly when replaying the supplied inputs. Waveforms can vary slightly with sampling and rounding. Validate DSP interoperability by decoding the WAVs and the independently generated TypeScript replies.
