#!/usr/bin/env python3
"""Verify integrity and exact greedy output parity of Exp-S1 archive."""
import csv
import io
import json
import sys
import zipfile


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python3 scripts/verify_exp_s1.py <exp_s1_archive.zip>")
        sys.exit(1)
    zp = sys.argv[1]
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        required = {"config.json", "summary.csv", "per_round_log.csv", "per_layer_overlap.csv"}
        missing = required - names
        assert not missing, f"Missing files in archive: {missing}"

        cfg = json.loads(zf.read("config.json"))
        summary = list(csv.DictReader(io.StringIO(zf.read("summary.csv").decode("utf-8-sig"))))
        rounds = list(csv.DictReader(io.StringIO(zf.read("per_round_log.csv").decode("utf-8-sig"))))
        layers = list(csv.DictReader(io.StringIO(zf.read("per_layer_overlap.csv").decode("utf-8-sig"))))

        expected_cfgs = len(cfg["draft_topks"]) * len(cfg["draft_ks"])
        assert len(summary) == expected_cfgs, f"Summary rows {len(summary)} != {expected_cfgs}"
        assert len(layers) == expected_cfgs * cfg["num_layers"], f"Layer rows mismatch"
        for r in summary:
            assert float(r["exact_tok_parity_pct"]) == 100.0, f"Greedy parity failed for {r['draft_cfg']} K={r['K']}: {r['exact_tok_parity_pct']}%"

        print(
            f"Exp-S1 Structure OK: {cfg['gpu']} L={cfg['num_layers']} configs={len(summary)} "
            f"rounds={len(rounds)} all_parity=100.0% total={cfg['total_elapsed_sec']}s"
        )


if __name__ == "__main__":
    main()
