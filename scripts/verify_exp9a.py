#!/usr/bin/env python3
"""Verify integrity of Exp9-A fair industry quality benchmark archive."""
import csv
import io
import json
import sys
import zipfile


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python3 scripts/verify_exp9a.py <exp9a_archive.zip>")
        sys.exit(1)
    with zipfile.ZipFile(sys.argv[1], "r") as zf:
        names = set(zf.namelist())
        required = {"config.json", "summary.csv", "per_seq_nll.csv", "per_task_items.csv"}
        assert not (required - names), f"Missing files: {required - names}"
        cfg = json.loads(zf.read("config.json"))
        summary = list(csv.DictReader(io.StringIO(zf.read("summary.csv").decode("utf-8-sig"))))
        seq_rows = list(csv.DictReader(io.StringIO(zf.read("per_seq_nll.csv").decode("utf-8-sig"))))
        task_rows = list(csv.DictReader(io.StringIO(zf.read("per_task_items.csv").decode("utf-8-sig"))))
        n_models = len(summary)
        assert n_models >= 5, f"Expected >=5 models, got {n_models}"
        print(
            f"Exp9-A Structure OK: {cfg['gpu']} models={n_models} "
            f"seq_rows={len(seq_rows)} task_rows={len(task_rows)} "
            f"c4={cfg['c4_source']} total={cfg['total_elapsed_sec']}s"
        )


if __name__ == "__main__":
    main()
