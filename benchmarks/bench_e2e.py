"""Experiment 4: End-to-end AHP vs. analytical Spoken Voice AI baseline, plus compression & cipher micro-benchmarks."""

from __future__ import annotations

import csv
import json
import time

import matplotlib.pyplot as plt
import numpy as np

from ahp.agent import run_ahp_session
from ahp.channel import TelephonyChannel, create_codec
from ahp.config import AHPConfig
from ahp.crypto import AHPCryptoSession, pack_payload
from benchmarks.plotting import (
    OKABE_ITO,
    apply_paper_style,
    ensure_dirs,
    save_figure,
)


def build_agent_payloads() -> dict[str, dict]:
    """Create realistic structured agent-to-agent JSON payloads (~150 B, ~500 B, ~1.5 KB)."""
    small_kyc = {
        "type": "kyc_verify",
        "sid": "9f8c2a1e-4b77",
        "status": "VERIFIED",
        "score": 0.984,
        "doc_sha": "a3f90c21b7e4",
        "ts": "2026-12-21T14:55:00Z",
    }

    medium_medical = {
        "type": "medical_booking",
        "booking_id": "MED-8F29-4410-Q7",
        "patient_uuid": "7b94e1c2-38a1-4f52-910b-2c4e8a71d0f9",
        "clinic": "Harborview Outpatient Cardiology",
        "clinician": "Dr. Elena Morales, MD",
        "slot_start": "2027-01-14T09:30:00-05:00",
        "duration_min": 45,
        "insurance_plan": "BCR-PPO-88412-X",
        "copay_usd": 35.00,
        "prior_auth": "PA-2027-0049182",
        "prep_notes": [
            "Fast 8 hours prior to lipid panel",
            "Bring photo ID and insurance card",
        ],
        "verified": True,
    }

    large_flight = {
        "type": "flight_itinerary",
        "pnr": "X7K9Q2",
        "order_uuid": "d4e81b92-7c04-4e11-a892-6f0b3c12e981",
        "issued_at": "2026-12-21T14:55:12Z",
        "passengers": [
            {"id": "PAX-1", "name": "Sofia Alvarez", "ff_num": "UA-89412033", "doc_ref": "P99482716"},
            {"id": "PAX-2", "name": "Marcus Chen", "ff_num": "UA-71029384", "doc_ref": "P55102938"},
        ],
        "segments": [
            {
                "leg": 1,
                "flight": "UA842",
                "from": "MAD",
                "to": "EWR",
                "dep": "2027-02-03T11:15:00+01:00",
                "arr": "2027-02-03T14:05:00-05:00",
                "cabin": "J",
                "seats": ["4A", "4B"],
                "gate_hint": "T1-B22",
                "confirm": "901-884210-A1",
            },
            {
                "leg": 2,
                "flight": "UA1209",
                "from": "EWR",
                "to": "SFO",
                "dep": "2027-02-03T16:40:00-05:00",
                "arr": "2027-02-03T19:58:00-08:00",
                "cabin": "J",
                "seats": ["2E", "2F"],
                "gate_hint": "C-126",
                "confirm": "901-884210-B2",
            },
            {
                "leg": 3,
                "flight": "UA204",
                "from": "SFO",
                "to": "MAD",
                "dep": "2027-02-12T17:20:00-08:00",
                "arr": "2027-02-13T13:10:00+01:00",
                "cabin": "Y+",
                "seats": ["18A", "18B"],
                "gate_hint": "G-95",
                "confirm": "901-884210-C3",
            },
        ],
        "fare": {
            "currency": "USD",
            "base": 2480.00,
            "taxes": 318.45,
            "seat_fees": 120.00,
            "total": 2918.45,
            "auth_code": "CH-99418273-OK",
        },
        "baggage": {"carry_on": 2, "checked_23kg": 2, "priority_tag": True},
        "webhook_ack": "sha256:4f8c9a12b7d031e6a54f22c90e1d",
    }

    return {
        "small_kyc": small_kyc,
        "medium_medical": medium_medical,
        "large_flight": large_flight,
    }


def _count_structured_tokens(obj: dict) -> tuple[int, int]:
    """Count prose words vs alphanumeric/symbol critical chars to read aloud."""
    alnum_critical = 0
    words = 0

    def walk(x: object) -> None:
        nonlocal alnum_critical, words
        if isinstance(x, dict):
            for k, v in x.items():
                words += max(1, len(k.split("_")))
                walk(v)
        elif isinstance(x, list):
            for item in x:
                walk(item)
        elif isinstance(x, str):
            has_digit = any(ch.isdigit() for ch in x)
            if has_digit or ("-" in x and len(x) >= 6) or (x.isupper() and len(x) >= 3):
                # IDs, UUIDs, timestamps, confirmation codes, airports must be spelled accurately
                alnum_critical += sum(1 for ch in x if ch.isalnum())
            else:
                words += max(1, len(x.split()))
        elif isinstance(x, bool):
            words += 1
        elif isinstance(x, (int, float)):
            alnum_critical += len(str(x))

    walk(obj)
    return words, alnum_critical


def _voice_ai_baseline_duration_s(obj: dict, turns: int) -> dict:
    """Analytical Spoken Voice AI transfer time baseline.

    Assumptions:
    - Natural prose words spoken at 150 WPM (2.5 words/s).
    - Critical alphanumeric characters (UUIDs, timestamps, codes, amounts) spelled at 1.8 chars/s.
    - Per-turn pipeline overhead: ASR endpointing (0.7 s) + LLM (0.8 s) + TTS TTFB (0.4 s) = 1.9 s.
    - Explicit read-back confirmation adds 2.5 s per turn for verification prompt.
    """
    prose_words, critical_chars = _count_structured_tokens(obj)
    speech_s = prose_words / 2.5 + critical_chars / 1.8
    turn_overhead_s = turns * (0.7 + 0.8 + 0.4)
    confirm_s = turns * 2.5
    total_s = speech_s + turn_overhead_s + confirm_s
    return {
        "prose_words": prose_words,
        "critical_chars": critical_chars,
        "turns": turns,
        "speech_s": round(speech_s, 2),
        "turn_overhead_s": round(turn_overhead_s, 2),
        "confirm_s": round(confirm_s, 2),
        "total_s": round(total_s, 2),
    }


def reliability_sweep(out, n=30):
    """Measure, never impute, end-to-end outcomes. PCM with noise, synthetic KYC."""
    msg = build_agent_payloads()["small_kyc"]
    rows = []
    for snr in (-8, -6, -4, -2, 0, 5, 10, 15, 20, 25, 30):
        for trial in range(n):
            seed = 14000 + trial
            ch = TelephonyChannel(codec=create_codec("pcm"), snr_db=snr, seed=seed)
            rx, m, _ = run_ahp_session(msg, ch, config=AHPConfig(max_retries=2))
            rows.append(dict(snr_db=snr, trial=trial, seed=seed, status=m.outcome,
                             delivered=int(m.delivered), exact=int(m.delivered and rx == msg),
                             confirmed=int(m.confirmed and rx == msg), seconds=m.total_audio_ms/1000,
                             retries=m.frames_retransmitted))
    with (out / "reliability.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for snr in (-8, -6, -4, -2, 0, 5, 10, 15, 20, 25, 30):
        group = [r for r in rows if r["snr_db"] == snr]
        accepted = sum(r["delivered"] for r in group)
        exact = sum(r["exact"] for r in group)
        confirmed = sum(r["confirmed"] for r in group)
        summary.append(dict(snr_db=snr, trials=n, deliveries=accepted, exact=exact,
                            confirmations=confirmed, conditional=exact/accepted if accepted else None,
                            completion=confirmed/n))
    return summary


def _benchmark_compression(payloads: dict[str, dict]) -> list[dict]:
    """Compare JSON UTF-8 vs CBOR vs CBOR+zlib sizes."""
    out: list[dict] = []
    for name, obj in payloads.items():
        json_bytes = len(json.dumps(obj, separators=(",", ":")).encode("utf-8"))
        _, cbor_len, _ = pack_payload(obj, compress=False)
        _, _, zlib_len = pack_payload(obj, compress=True)
        out.append(
            {
                "payload": name,
                "json_bytes": json_bytes,
                "cbor_bytes": cbor_len,
                "cbor_zlib_bytes": zlib_len,
                "cbor_ratio_vs_json": round(cbor_len / json_bytes, 3),
                "cbor_zlib_ratio_vs_json": round(zlib_len / json_bytes, 3),
            }
        )
    return out


def _benchmark_ciphers(sizes: list[int], iterations: int = 2000) -> list[dict]:
    """Measure ChaCha20-Poly1305 vs AES-256-GCM encrypt/decrypt latency (us/op)."""
    rng = np.random.default_rng(99)
    out: list[dict] = []
    aad = b"ahp-v1-bench"

    for cipher in ("chacha20", "aesgcm"):
        alice = AHPCryptoSession(cipher=cipher)
        bob = AHPCryptoSession(cipher=cipher)
        alice.derive_shared_keys(bob.public_key_bytes(), is_initiator=True)
        bob.derive_shared_keys(alice.public_key_bytes(), is_initiator=False)

        for sz in sizes:
            pt = rng.bytes(sz)
            # Warmup
            for _ in range(50):
                ct = alice.encrypt(pt, aad=aad)
                bob.decrypt(ct, aad=aad)

            cts = []
            t0 = time.perf_counter_ns()
            for _ in range(iterations):
                cts.append(alice.encrypt(pt, aad=aad))
            t1 = time.perf_counter_ns()

            t2 = time.perf_counter_ns()
            for ct in cts:
                bob.decrypt(ct, aad=aad)
            t3 = time.perf_counter_ns()

            enc_us = (t1 - t0) / (iterations * 1000.0)
            dec_us = (t3 - t2) / (iterations * 1000.0)
            out.append(
                {
                    "cipher": cipher,
                    "payload_bytes": sz,
                    "iterations": iterations,
                    "encrypt_us_per_op": round(enc_us, 3),
                    "decrypt_us_per_op": round(dec_us, 3),
                    "roundtrip_us_per_op": round(enc_us + dec_us, 3),
                }
            )
    return out


def run_e2e_benchmark() -> dict:
    """Run Experiment 4 and write e2e_metrics.csv, compression_crypto_metrics.json, and fig4."""
    t0 = time.perf_counter()
    results_dir, figures_dir = ensure_dirs()
    apply_paper_style()

    payloads = build_agent_payloads()
    turn_map = {"small_kyc": 2, "medium_medical": 3, "large_flight": 4}
    payload_labels = {
        "small_kyc": "Small\n(130 B KYC)",
        "medium_medical": "Medium\n(437 B Med)",
        "large_flight": "Large\n(1148 B Flight)",
    }

    # Test real E2E AHP sessions across real G.711 mu-law, Opus 24k, and AMR-WB 12.65k (VoLTE)
    configs_to_run = [
        ("opus_24k", "mfsk", "AHP Opus 24k (16-FSK)"),
        ("opus_24k", "ofdm_dbpsk", "AHP Opus 24k (OFDM-DBPSK)"),
        ("g711_ulaw", "mfsk", "AHP G.711 μ-law (16-FSK)"),
        ("amrwb_12.65k", "mfsk", "AHP AMR-WB 12.65k (16-FSK)"),
    ]

    e2e_rows: list[dict] = []
    voice_baselines: dict[str, dict] = {}

    for pname, obj in payloads.items():
        json_len = len(json.dumps(obj, separators=(",", ":")).encode("utf-8"))
        vb = _voice_ai_baseline_duration_s(obj, turns=turn_map[pname])
        voice_baselines[pname] = vb
        e2e_rows.append(
            {
                "payload": pname,
                "json_bytes": json_len,
                "method": "spoken_voice_ai_analytical",
                "codec": "voice_baseline",
                "phy_mode": "tts_asr_llm",
                "success": "",
                "aead_verified": "", "delivered": "", "confirmed": "", "outcome": "model", "compressed": "", "ack_frames": "", "data_start_ms": "",
                "total_duration_s": vb["total_s"],
                "handshake_ms": "",
                "context_switch_ms": "",
                "disconnect_ms": "",
                "wire_bytes_sent": "",
                "frames_total": "",
                "compressed_bytes": "",
                "speedup_vs_voice": 1.0,
                "methodology": "analytical_baseline (150 WPM prose + 1.8 char/s codes + 1.9 s/turn pipeline + 2.5 s/turn confirm)",
            }
        )

        for codec_spec, phy_mode, _label in configs_to_run:
            cfg = AHPConfig(
                phy_mode=phy_mode,
                cipher="chacha20",
                use_fec=True,
                fec_nsym=6,
                compress=True,
                chunk_size=40,
            )
            channel = TelephonyChannel(
                codec=create_codec(codec_spec),
                snr_db=None,
                bandpass=True,
                seed=77,
            )
            rx_obj, metrics, _ = run_ahp_session(obj, channel, config=cfg, record_audio=False)
            ok = bool(metrics.success and metrics.aead_verified and rx_obj == obj)
            dur_s = round(metrics.total_audio_ms / 1000.0, 3)
            e2e_rows.append(
                {
                    "payload": pname,
                    "json_bytes": json_len,
                    "method": f"ahp_{codec_spec}_{phy_mode}",
                    "codec": codec_spec,
                    "phy_mode": phy_mode,
                    "success": ok, "confirmed": metrics.confirmed, "delivered": metrics.delivered,
                    "outcome": metrics.outcome, "compressed": metrics.compressed,
                    "ack_frames": metrics.ack_frames, "data_start_ms": metrics.data_start_ms,
                    "aead_verified": metrics.aead_verified,
                    "total_duration_s": dur_s,
                    "handshake_ms": round(metrics.handshake_total_ms, 2),
                    "context_switch_ms": round(metrics.context_switch_ms, 3),
                    "disconnect_ms": round(metrics.disconnect_ms, 3),
                    "wire_bytes_sent": metrics.wire_bytes_sent,
                    "frames_total": metrics.frames_total,
                    "compressed_bytes": metrics.payload_compressed_bytes,
                    "speedup_vs_voice": round(vb["total_s"] / max(dur_s, 1e-6), 2) if ok else 0.0,
                    "methodology": "offline_audio_session",
                }
            )

    csv_path = results_dir / "e2e_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(e2e_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e2e_rows)

    # Compression and cipher micro-benchmarks
    compression_stats = _benchmark_compression(payloads)
    cipher_stats = _benchmark_ciphers(sizes=[150, 500, 1500], iterations=2000)

    aux_path = results_dir / "compression_crypto_metrics.json"
    with aux_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "voice_baseline_assumptions": {
                    "prose_wpm": 150,
                    "alnum_spell_chars_per_s": 1.8,
                    "asr_endpointing_s": 0.7,
                    "llm_inference_s": 0.8,
                    "tts_ttfb_s": 0.4,
                    "confirm_readback_s_per_turn": 2.5,

                },
                "compression": compression_stats,
                "ciphers": cipher_stats,
            },
            f,
            indent=2,
        )

    # Build 2x2 publication figure
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    pnames = list(payloads.keys())
    x = np.arange(len(pnames))

    # (a) E2E transfer duration comparison (log or linear? linear with clear values or grouped bars)
    ax = axes[0, 0]
    series = [
        ("spoken_voice_ai_analytical", "Spoken Voice AI (analytical)", OKABE_ITO["gray"]),
        ("ahp_g711_ulaw_mfsk", "AHP G.711 μ-law (16-FSK)", OKABE_ITO["vermilion"]),
        ("ahp_opus_24k_mfsk", "AHP Opus 24k (16-FSK)", OKABE_ITO["blue"]),
        ("ahp_amrwb_12.65k_mfsk", "AHP AMR-WB 12.65k (16-FSK)", OKABE_ITO["orange"]),
        ("ahp_opus_24k_ofdm_dbpsk", "AHP Opus 24k (OFDM-DBPSK)", OKABE_ITO["green"]),
    ]
    # Retain failures and mark their elapsed time.
    active_series = []
    for method_key, lbl, color in series:
        sub = [next(r for r in e2e_rows if r["payload"] == pn and r["method"] == method_key) for pn in pnames]
        active_series.append((method_key, lbl, color, [float(r["total_duration_s"]) for r in sub]))

    max_y = max(val for s in active_series for val in s[3])
    width = 0.84 / len(active_series)
    for idx, (_mk, lbl, color, vals) in enumerate(active_series):
        offset = (idx - (len(active_series) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.93, color=color, edgecolor="#333333", linewidth=0.55, label=lbl)
        for ordinal, (bar, v) in enumerate(zip(bars, vals)):
            row = next(r for r in e2e_rows if r["payload"] == pnames[ordinal] and r["method"] == _mk)
            failed = row["success"] is False
            if failed:
                bar.set_hatch("//")
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + max_y * 0.015,
                "FAIL" if failed else f"{v:.1f}s",
                ha="center",
                va="bottom",
                fontsize=5.9,
                rotation=30 if len(active_series) > 4 else 0,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([payload_labels[p] for p in pnames])
    ax.set_ylabel("Total Transfer Time (s)")
    ax.set_title("(a) End-to-End Latency: AHP vs. Voice AI")
    ax.set_ylim(0, max(v for s in active_series for v in s[3]) * 1.24)
    ax.legend(loc="upper left", fontsize=7.3)

    sweep = reliability_sweep(results_dir)
    ax = axes[0, 1]
    grid = [r["snr_db"] for r in sweep]
    ax.plot(grid, [100*r["completion"] for r in sweep], "o-", label="Exact confirmed / attempts")
    ax.plot(grid, [100*r["conditional"] if r["conditional"] is not None else np.nan
                   for r in sweep], "s--", label="Exact / locally delivered")
    ax.set_xlabel("PCM + white noise · SNR (dB)")
    ax.set_ylabel("Observed rate (%)")
    ax.set_title("(b) KYC · 16-FSK · 30 sessions per point")
    ax.set_ylim(-4, 108)
    ax.legend(loc="lower right", fontsize=7.2)

    # (c) Compression: JSON vs CBOR vs CBOR+zlib
    ax = axes[1, 0]
    w_c = 0.25
    j_vals = [c["json_bytes"] for c in compression_stats]
    c_vals = [c["cbor_bytes"] for c in compression_stats]
    z_vals = [c["cbor_zlib_bytes"] for c in compression_stats]
    b1 = ax.bar(x - w_c, j_vals, width=w_c, color=OKABE_ITO["gray"], edgecolor="#333333", linewidth=0.6, label="JSON (UTF-8)")
    b2 = ax.bar(x, c_vals, width=w_c, color=OKABE_ITO["sky"], edgecolor="#333333", linewidth=0.6, label="CBOR")
    b3 = ax.bar(x + w_c, z_vals, width=w_c, color=OKABE_ITO["blue"], edgecolor="#333333", linewidth=0.6, label="CBOR + zlib")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 22, f"{int(v)}", ha="center", va="bottom", fontsize=7.1)
    ax.set_xticks(x)
    ax.set_xticklabels([payload_labels[p] for p in pnames])
    ax.set_ylabel("Serialized Payload Size (bytes)")
    ax.set_title("(c) Serialization & Compression Overhead")
    ax.set_ylim(0, max(j_vals) * 1.18)
    ax.legend(loc="upper left", fontsize=7.6)

    # (d) Cipher latency (us/op) ChaCha20-Poly1305 vs AES-256-GCM
    ax = axes[1, 1]
    sizes = [150, 500, 1500]
    sx = np.arange(len(sizes))
    w_k = 0.19
    def cval(cipher: str, sz: int, key: str) -> float:
        return next(c[key] for c in cipher_stats if c["cipher"] == cipher and c["payload_bytes"] == sz)

    ax.bar(sx - 1.5 * w_k, [cval("chacha20", s, "encrypt_us_per_op") for s in sizes], width=w_k, color=OKABE_ITO["blue"], edgecolor="#333333", linewidth=0.6, label="ChaCha20 Enc")
    ax.bar(sx - 0.5 * w_k, [cval("chacha20", s, "decrypt_us_per_op") for s in sizes], width=w_k, color=OKABE_ITO["sky"], edgecolor="#333333", linewidth=0.6, label="ChaCha20 Dec")
    ax.bar(sx + 0.5 * w_k, [cval("aesgcm", s, "encrypt_us_per_op") for s in sizes], width=w_k, color=OKABE_ITO["vermilion"], edgecolor="#333333", linewidth=0.6, label="AES-256-GCM Enc")
    ax.bar(sx + 1.5 * w_k, [cval("aesgcm", s, "decrypt_us_per_op") for s in sizes], width=w_k, color=OKABE_ITO["orange"], edgecolor="#333333", linewidth=0.6, label="AES-256-GCM Dec")
    ax.set_xticks(sx)
    ax.set_xticklabels([f"{s} B" for s in sizes])
    ax.set_ylabel("Latency (µs / operation)")
    ax.set_title("(d) AEAD Cipher Timing (2000 ops, CPU)")
    ax.legend(loc="upper left", fontsize=7.2, ncol=2)

    fig.suptitle(
        "AHP End-to-End Agent Exchange vs. Analytical Spoken Voice AI Baseline",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    png_path, pdf_path = save_figure(fig, "fig4_e2e_ahp_vs_voice", figures_dir=figures_dir)

    # Headline speedups
    speedups = {}
    for pname in pnames:
        ahp_ok = [r for r in e2e_rows if r["payload"] == pname and r["method"].startswith("ahp_") and r["success"]]
        if ahp_ok:
            fastest = min(ahp_ok, key=lambda r: r["total_duration_s"])
            speedups[pname] = {
                "voice_baseline_s": voice_baselines[pname]["total_s"],
                "fastest_ahp_method": fastest["method"],
                "fastest_ahp_s": fastest["total_duration_s"],
                "speedup_x": fastest["speedup_vs_voice"],
                "context_switch_ms": fastest["context_switch_ms"],
                "disconnect_ms": fastest["disconnect_ms"],
            }

    elapsed = time.perf_counter() - t0
    return {
        "runtime_s": round(elapsed, 2),
        "csv_path": str(csv_path),
        "aux_json_path": str(aux_path),
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
        "speedups": speedups,
        "reliability": sweep,
        "compression": compression_stats,
        "ciphers": cipher_stats,
        "e2e_rows": e2e_rows,
    }


if __name__ == "__main__":
    summary = run_e2e_benchmark()
    print("Experiment 4 completed in", summary["runtime_s"], "s")
    print("Speedups:", summary["speedups"])
