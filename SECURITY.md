# Security and deployment boundaries

Draft 3 is experimental and has not received an independent security audit. Use synthetic records in the demo. The Studio, WebSocket events and local debug views intentionally expose the original and decoded examples. Keep the server on loopback. Do not send customer records through it.

## Trust

The default ephemeral exchange protects application data against passive recording under the assumptions of the selected algorithms. It does not establish who answered the call. A tone, valid CRC, matching caller ID, key fingerprint displayed by the simulator, or successful decryption alone does not establish authorization.

For paired endpoints provision a different random 32-byte secret per pair through a trusted channel and configure both endpoints with peer_secret. Never derive that value from a phone number or human password. Keep secrets out of logs, fixtures, Git and browser clients. Rotate them when changing trust. Reject missing or bad proofs. This optional profile has no certificate infrastructure, revocation protocol or automatic identity discovery. Even a provisioned peer may send untrusted application data.

Use maintained cryptographic libraries. [X25519](https://cryptography.io/en/latest/hazmat/primitives/asymmetric/x25519/) and [AEAD](https://cryptography.io/en/latest/hazmat/primitives/aead/) are used through cryptography. Each session is single-use. The test vectors intentionally publish their fixed inputs. Never use these keys outside tests.

## Host responsibilities

* Validate record schema, caller permissions and transaction IDs before acting. Never pass inbound text directly to a model as instructions or automatically execute it as a tool call.
* Store an application idempotency key before side effects. Losing the final confirmation leaves an uncertain outcome. Resolve it before repeating an operation.
* Avoid compression when mixing secrets with peer-controlled content. Audio duration, timing, frame count and whether compression was used remain visible.
* Media loss and interference can prevent service. Use finite host deadlines, rate limits and caller opt-in. Honor cooldown. Voice fallback must not automatically speak sensitive data.
* Keep carrier and WebSocket authentication, consent, data retention and access controls in the host service. AHP does not authenticate the carrier.

Report suspected issues privately to the maintainer identified in CITATION.cff. Use a minimal synthetic reproduction. Do not include production audio, tokens or private keys.
