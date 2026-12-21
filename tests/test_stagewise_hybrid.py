"""Local CPU mock unit test for scripts/eval_stagewise_hybrid.py."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_stagewise_hybrid import run_stagewise_hybrid_experiment


def test_stagewise_hybrid_mock(tmp_path: Path) -> None:
    report = run_stagewise_hybrid_experiment(
        model_name="mock",
        config_path=str(PROJECT_ROOT / "configs" / "exp_config.yaml"),
        output_dir=str(tmp_path),
        use_mock=True,
    )
    assert "stage1_2bit" in report["pure_stage_task_a"]
    assert "stage2_4bit" in report["pure_stage_task_a"]
    assert "stage3_6bit" in report["pure_stage_task_a"]
    assert len(report["gsm8k_hybrid_gate"]) == 4
    assert (tmp_path / "exp2b_stagewise_hybrid_results.json").is_file()
