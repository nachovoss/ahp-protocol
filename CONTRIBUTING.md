# Contributing to AHP

Start with the [wire draft](SPEC.md) and [security assumptions](SECURITY.md). Use synthetic or explicitly authorized data. Do not include production keys, identifiers, private calls or transcripts in a change.

## Test a change

Install the checkout with `python -m pip install -e ".[dev]"`. Run `python -m pytest -q` and `node --check web/static/app.js`. The [README](README.md) lists external codecs and Node requirements. For a PCM-only implementation start with `python -m pytest -q tests/test_draft3.py tests/test_interop.py tests/test_vectors.py`.

Describe the failure, expected behavior and tested environment. Protocol changes should identify compatibility impact, update the specification and include positive and negative tests. Regenerate fixtures with `python -m benchmarks.vectors` only for intentional changes and inspect the bytes. Keep the cross-language receiver independent.

## Reproducing and extending the evidence

* To repeat the [LibriSpeech and Asterisk runs](paper/paper.md#discovery-and-false-alarms) or evaluate other speech or music, use a local directory of authorized WAV, FLAC or Ogg files. Run `python -m benchmarks.negative path/to/corpus` and repeat with `--mulaw`. Report file selection, effective hours, processing, event counts and events per hour separately for each corpus. The zero-count upper bound assumes a stationary Poisson process. Detections are candidate tones, not completed sessions.
* For a field trial, use consenting test endpoints and synthetic maps. Record route, sample rate, known codecs, provider audio processing, delay, interruptions, timeouts, retransmissions, delivery, confirmation and exact match for every attempt. Keep fallback and failed attempts in the denominator. Separate provider and mobile routes. Report aggregate data without phone numbers or credentials.
* For a voice comparison, time a real spoken agent pair on the same records, score exact field recovery and allow corrections under a stated time budget. Report paired time to verified completion, uncertainty and failures. The current model is a sensitivity estimate.

Share the reproduction command and raw trial rows for any new aggregate figure. Include negative results. Report sensitive defects privately as described in [SECURITY.md](SECURITY.md).
