"""Local CPU mock unit test for Phase A: scripts/eval_streaming_3stage_general.py."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_streaming_3stage_general import run_cross_arch_extrapolation


def test_cross_arch_extrapolation_mock(tmp_path: Path) -> None:
    report = run_cross_arch_extrapolation(
        model_name="mock",
        output_dir=str(tmp_path),
        use_mock=True,
    )
    assert report["base_bf16_ppl"] > 1.0
    assert "stage1_2bit" in report["pure_stage_wikitext2"]
    assert "stage2_4bit" in report["pure_stage_wikitext2"]
    assert "stage3_6bit" in report["pure_stage_wikitext2"]
    assert len(report["tristage_entropy_pareto"]) == 4
    assert (tmp_path / "phase_a_extrapolation_results.json").is_file()
