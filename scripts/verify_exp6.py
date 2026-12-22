"""Offline stdlib-only verifier for Experiment 6 result ZIP (summary + per-sample + swap log)."""

from __future__ import annotations

import csv
import io
import json
import math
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
        summary = list(csv.DictReader(io.StringIO(read("summary.csv"))))
        per_sample = list(csv.DictReader(io.StringIO(read("per_sample_test.csv"))))
        per_seq = list(csv.DictReader(io.StringIO(read("per_seq_ppl_test.csv"))))
        swap_log = list(csv.DictReader(io.StringIO(read("swap_search_log.csv"))))

    expected_policies = {
        "Uniform-4", "Uniform-2", "Random-3.0", "Depth-3.0",
        "Robust-3.0", "LocalSwap-3.0", "SeqFT-LocalSwap-3.0",
    }
    require({r["policy"] for r in summary} == expected_policies, "summary policies mismatch")
    require(len(per_sample) % 7 == 0 and len(per_sample) >= 7 * 8, "bad per_sample_test row count")
    require(len(per_seq) % 7 == 0 and len(per_seq) >= 7 * 4, "bad per_seq_ppl_test row count")
    require(len(swap_log) >= 5, "swap_search_log too short")
    for r in summary:
        require(math.isfinite(float(r["wikitext2_ppl"])) and float(r["wikitext2_ppl"]) > 1.0, f"bad ppl in {r['policy']}")

    print(
        f"Exp6 Structure OK: {meta.get('gpu')} L={meta.get('num_layers')} "
        f"swaps_evaluated={len(swap_log)-1} per_sample_rows={len(per_sample)} per_seq_rows={len(per_seq)} "
        f"winner_4b={meta.get('winner_4bit_layers')}"
    )


if __name__ == "__main__":
    require(len(sys.argv) == 2, "python3 verify_exp6.py EXP6_RESULTS.zip")
    validate(sys.argv[1])
