# Changes

## 0.3.0 · experimental draft, unreleased

This revision breaks wire compatibility with the earlier simulator. Upgrade both legs together.

* Two independent endpoints exchange audio, negotiate capabilities and bind the selected parameters to the encrypted session. Provisioned peers can use a 32-byte shared secret.
* Stop-and-wait DATA acknowledgements, local gap timers, bounded retries, duplicate handling, base-profile recovery and a final receipt expose separate delivery and confirmation outcomes.
* Native 8 and 16 kHz PCM, incremental audio input and G.711 mu-law conversion support media adapters. Compression is opportunistic.
* A byte specification, deterministic vectors and a limited independent TypeScript receiver exercise interoperability.
* The revised analysis counts control airtime, separates erasures from observable bit errors, measures noise-sweep completion and includes larger AMR-WB trials. Performance numbers from the earlier simulator are superseded.
