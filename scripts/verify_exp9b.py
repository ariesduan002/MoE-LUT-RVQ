#!/usr/bin/env python3
"""Verify integrity of Exp9-B standalone VRAM & throughput benchmark archive."""
import csv
import io
import json
import sys
import zipfile


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python3 scripts/verify_exp9b.py <exp9b_archive.zip>")
        sys.exit(1)
    with zipfile.ZipFile(sys.argv[1], "r") as zf:
        names = set(zf.namelist())
        required = {"config.json", "summary.csv"}
        assert not (required - names), f"Missing files: {required - names}"
        cfg = json.loads(zf.read("config.json"))
        summary = list(csv.DictReader(io.StringIO(zf.read("summary.csv").decode("utf-8-sig"))))
        assert len(summary) == 4, f"Expected 4 standalone workers, got {len(summary)}"
        print(
            f"Exp9-B Structure OK: {cfg['gpu']} workers=4 batches={cfg['batches']} "
            + " | ".join(f"{r['model']}={r['peak_load_vram_gib']}GiB/{r['bs1_tok_s']}tok/s" for r in summary)
        )


if __name__ == "__main__":
    main()
