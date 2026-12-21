"""Local CPU mock unit test for Experiment 2: scripts/eval_3stage_matryoshka.py."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_3stage_matryoshka import run_3stage_matryoshka_experiment


def test_3stage_matryoshka_mock(tmp_path: Path) -> None:
    report = run_3stage_matryoshka_experiment(
        model_name="mock",
        config_path=str(PROJECT_ROOT / "configs" / "exp_config.yaml"),
        output_dir=str(tmp_path),
        use_mock=True,
    )
    sf = report["storage_and_fidelity"]
    assert sf["w_cos_0shot_6bit"] >= sf["w_cos_0shot_4bit"] >= sf["w_cos_0shot_2bit"]
    assert "stage1_2bit" in report["pure_stage_task_a"]
    assert "stage2_4bit" in report["pure_stage_task_a"]
    assert "stage3_6bit" in report["pure_stage_task_a"]
    assert len(report["gsm8k_accuracy_ladder"]) == 3
    assert (tmp_path / "exp2_3stage_matryoshka_results.json").is_file()
