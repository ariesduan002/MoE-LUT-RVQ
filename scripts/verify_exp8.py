#!/usr/bin/env python3
"""Verify integrity of Exp8 LUT vs Scale contribution ablation archive."""
import csv
import io
import json
import sys
import zipfile


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python3 scripts/verify_exp8.py <exp8_archive.zip>")
        sys.exit(1)
    zp = sys.argv[1]
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        required = {"config.json", "summary.csv", "per_seq_nll.csv", "per_win_metrics.csv"}
        missing = required - names
        assert not missing, f"Missing files: {missing}"

        cfg = json.loads(zf.read("config.json"))
        summary = list(csv.DictReader(io.StringIO(zf.read("summary.csv").decode("utf-8-sig"))))
        seq_rows = list(csv.DictReader(io.StringIO(zf.read("per_seq_nll.csv").decode("utf-8-sig"))))
        win_rows = list(csv.DictReader(io.StringIO(zf.read("per_win_metrics.csv").decode("utf-8-sig"))))

        assert len(summary) == 7, f"Expected 7 groups (A-G), got {len(summary)}"
        expected_seq = 7 * (cfg["reg_n_seqs"] + cfg["new_n_seqs"])
        expected_win = 7 * (cfg["reg_n_wins"] + cfg["new_n_wins"])
        assert len(seq_rows) == expected_seq, f"Seq rows {len(seq_rows)} != {expected_seq}"
        assert len(win_rows) == expected_win, f"Win rows {len(win_rows)} != {expected_win}"

        print(
            f"Exp8 Structure OK: {cfg['gpu']} L={cfg['num_layers']} groups=7 "
            f"seq_rows={len(seq_rows)} win_rows={len(win_rows)} "
            f"R_LUT={cfg['r_lut_new_pct']}% R_Scale={cfg['r_scale_new_pct']}% "
            f"peak_vram={cfg['peak_vram_gib']}GiB total={cfg['total_elapsed_sec']}s"
        )


if __name__ == "__main__":
    main()
