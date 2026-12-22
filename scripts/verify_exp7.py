#!/usr/bin/env python3
"""Verify integrity of Exp7 fair control & ablation archive."""
import csv
import io
import json
import sys
import zipfile


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python3 scripts/verify_exp7.py <exp7_archive.zip>")
        sys.exit(1)
    zp = sys.argv[1]
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        required = {"config.json", "summary.csv", "per_seq_nll.csv", "per_win_metrics.csv"}
        missing = required - names
        assert not missing, f"Missing files in archive: {missing}"

        cfg = json.loads(zf.read("config.json"))
        summary = list(csv.DictReader(io.StringIO(zf.read("summary.csv").decode("utf-8-sig"))))
        seq_rows = list(csv.DictReader(io.StringIO(zf.read("per_seq_nll.csv").decode("utf-8-sig"))))
        win_rows = list(csv.DictReader(io.StringIO(zf.read("per_win_metrics.csv").decode("utf-8-sig"))))

        expected_groups = {
            "Uniform-4", "LocalSwap-3", "SeqFT-LocalSwap-3",
            "SeqFT-Uniform-4", "PlainFT-LocalSwap-3", "SeqFT-Robust-3",
        }
        got_groups = {r["group"] for r in summary}
        assert got_groups == expected_groups, f"Group mismatch: {got_groups} != {expected_groups}"

        expected_seq_rows = 6 * (cfg["reg_n_seqs"] + cfg["new_n_seqs"])
        expected_win_rows = 6 * (cfg["reg_n_wins"] + cfg["new_n_wins"])
        assert len(seq_rows) == expected_seq_rows, f"Seq row count {len(seq_rows)} != {expected_seq_rows}"
        assert len(win_rows) == expected_win_rows, f"Win row count {len(win_rows)} != {expected_win_rows}"

        print(
            f"Exp7 Structure OK: {cfg['gpu']} L={cfg['num_layers']} groups=6 "
            f"seq_rows={len(seq_rows)} win_rows={len(win_rows)} "
            f"peak_vram={cfg['peak_vram_gib']}GiB total={cfg['total_elapsed_sec']}s"
        )


if __name__ == "__main__":
    main()
