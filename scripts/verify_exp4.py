"""Offline stdlib-only verifier for Experiment 4 (Cross-Layer Joint Precision Allocation) result ZIP."""

from __future__ import annotations

import csv
import io
import json
import math
import statistics
import sys
import zipfile
from pathlib import PurePosixPath


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("FAIL: " + msg)


def validate(path: str) -> None:
    with zipfile.ZipFile(path) as z:
        def read(filename: str) -> str:
            matches = [p for p in z.namelist() if PurePosixPath(p).name == filename]
            require(len(matches) == 1, f"missing or duplicate {filename}")
            return z.read(matches[0]).decode("utf-8-sig")

        meta = json.loads(read("config.json"))
        branches = list(csv.DictReader(io.StringIO(read("branches.csv"))))
        summary = list(csv.DictReader(io.StringIO(read("summary.csv"))))
        interactions = list(csv.DictReader(io.StringIO(read("interactions.csv"))))

    n = int(meta["n"])
    layers = meta["layers"]
    require(n > 0 and layers == [1, 7, 14], "invalid n or layers")
    require(len(meta["row_and_offset"]) == n, "row_and_offset length mismatch")
    require(len({v[0] for v in meta["row_and_offset"]}) == n, "duplicate source text rows")
    require(len(meta.get("codebook_hashes", {})) == 3, "missing codebook_hashes")

    expected_codes = [
        "A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8",
        "B1", "B2", "B3", "B4", "B5", "B6", "C1", "C2", "C3",
    ]
    require(len(branches) == n * 18, f"expected {n*18} branch rows, got {len(branches)}")
    require(len(summary) == 18, f"expected 18 summary rows, got {len(summary)}")
    require(len(interactions) >= 11, f"expected >=11 interaction rows, got {len(interactions)}")

    seen = set()
    for r in branches:
        key = (int(r["context"]), r["code"])
        seen.add(key)
        kl_0 = float(r["kl_000"])
        kl_b = float(r["kl_vs_bf16"])
        gain = float(r["gain"])
        require(math.isclose(gain, kl_0 - kl_b, abs_tol=1e-9), f"gain mismatch at {key}")
        require(math.isfinite(gain) and math.isfinite(float(r["nll_gain"])), f"non-finite at {key}")
    require(len(seen) == n * 18, "duplicate or missing (context, code) pairs")

    by_code = {c: [] for c in expected_codes}
    for r in branches:
        by_code[r["code"]].append(float(r["gain"]))
    for s in summary:
        c = s["code"]
        require(math.isclose(statistics.mean(by_code[c]), float(s["gain"]), abs_tol=1e-9), f"summary mean mismatch for {c}")
        if c == "A8":
            require(abs(float(s["vs_uniform_111"])) < 1e-10, "A8 vs_uniform_111 != 0")

    max_noise = max(float(r["noise"]) for r in branches)
    flips = sum(int(r["null_flip"]) for r in branches if r["code"] == "A1")
    print(f"Exp4 Structure OK: {meta.get('gpu')} N={n} START={meta.get('start')} layers={layers} rows={len(branches)} max_noise={max_noise:.2e} null_flips={flips}")
    if (n, meta.get("start")) != (128, 24):
        print("NOTE: non-default run parameters")
    if flips > 0 or max_noise >= statistics.median(abs(float(r["gain"])) for r in branches if r["code"] not in ("A0", "A1", "C3")):
        print("WARNING: check numerical stability before interpreting scores.")


if __name__ == "__main__":
    require(len(sys.argv) == 2, "python3 verify_exp4.py EXP4_RESULTS.zip")
    validate(sys.argv[1])
