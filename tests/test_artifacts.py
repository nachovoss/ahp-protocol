"""Check internal consistency of the released tables without hardcoding success rates."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
import json

import pytest

OUT = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with (OUT / name).open(newline="", encoding="utf-8") as file:
        yield from csv.DictReader(file)


def test_matrix_has_one_row_for_every_attempt():
    def condition(row):
        return row["phy"], int(row["modem_input_bytes"]), float(row["amrwb_kbps"])

    grouped = defaultdict(dict)
    for r in rows("extended/frames.csv"):
        key, index = condition(r), int(r["trial"])
        assert index not in grouped[key]
        grouped[key][index] = int(r["exact"])
    assert len(grouped) == 4 * 2 * 9
    for r in rows("extended/matrix.csv"):
        outcomes = grouped.pop(condition(r))
        n = int(r["n"])
        assert n == 300 and set(outcomes) == set(range(n))
        errors = n - sum(outcomes.values())
        assert errors == int(r["errors"])
        assert float(r["per_pct"]) == pytest.approx(100 * errors / n, abs=0.00051)
    assert not grouped


def test_session_denominators_and_receipts():
    cases = defaultdict(set)
    for r in rows("extended/sessions.csv"):
        seeds = cases[r["phy"], r["amrwb_kbps"]]
        assert r["seed"] not in seeds
        seeds.add(r["seed"])
        assert 0 <= int(r["robust_retries"]) <= int(r["retransmitted"])
        if int(r["exact_and_verified"]):
            assert r["delivered"] == r["confirmed"] == "True"
            assert r["outcome"] == "confirmed"
    assert len(cases) == 5 and all(len(seeds) == 20 for seeds in cases.values())


def test_noise_sweep_includes_failures():
    data = defaultdict(Counter)
    for r in rows("reliability.csv"):
        group = data[int(r["snr_db"])]
        group["trials"] += 1
        for raw, field in (
            ("confirmed", "confirmations"),
            ("delivered", "deliveries"),
            ("exact", "exact"),
        ):
            group[field] += int(r[raw])
    assert len(data) == 11
    report = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    for entry in report["exp4_e2e"]["reliability"]:
        actual = data.pop(entry["snr_db"])
        assert all(entry[k] == actual[k] for k in actual)
        assert actual["trials"] == 30
        assert actual["confirmations"] <= actual["exact"] <= actual["deliveries"]
        assert entry["completion"] == pytest.approx(actual["confirmations"] / 30, abs=1e-4)
        if not actual["deliveries"]:
            assert entry["conditional"] is None
    assert not data
