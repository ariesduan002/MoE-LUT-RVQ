"""Offline stdlib-only verifier for Experiment 5 (16-Layer Sensitivity Map & Offline Allocation) ZIP."""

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
        stage_a = list(csv.DictReader(io.StringIO(read("stage_a_sensitivity.csv"))))
        policies = json.loads(read("stage_b_policies.json"))
        stage_c = list(csv.DictReader(io.StringIO(read("stage_c_validation.csv"))))

    L = int(meta["num_layers"])
    require(len(stage_a) == L, f"expected {L} rows in stage_a_sensitivity.csv, got {len(stage_a)}")
    require({int(r["layer"]) for r in stage_a} == set(range(L)), "missing layer indices")
    for r in stage_a:
        for k in ("gain_2to4_kl", "loss_4to2_kl", "w5_drop_2to4", "w5_inc_4to2"):
            require(math.isfinite(float(r[k])), f"non-finite {k} at layer {r['layer']}")

    require(len(stage_c) >= 8, f"too few stage_c rows: {len(stage_c)}")
    pnames = {r["policy"] for r in stage_c}
    require("Uniform-2" in pnames and "Uniform-4" in pnames, "missing Uniform-2 or Uniform-4")
    for r in stage_c:
        require(math.isfinite(float(r["wikitext2_ppl"])) and float(r["wikitext2_ppl"]) > 1.0, f"bad ppl in {r['policy']}")

    print(
        f"Exp5 Structure OK: {meta.get('gpu')} L={L} StageA_N={meta.get('n_stage_a_val')} "
        f"StageC_policies={len(stage_c)} Spearman(2->4,4->2)={meta.get('spearman_up_vs_dn')} "
        f"max_noise={meta.get('stage_a_max_noise'):.2e} flips={meta.get('stage_a_null_flips')}"
    )


if __name__ == "__main__":
    require(len(sys.argv) == 2, "python3 verify_exp5.py EXP5_RESULTS.zip")
    validate(sys.argv[1])
