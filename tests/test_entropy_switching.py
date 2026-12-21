"""Local CPU mock unit tests for Experiment 1: scripts/eval_entropy_switching.py."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_entropy_switching import (
    _extract_gsm8k_answer,
    run_entropy_switching_experiment,
)


def test_extract_gsm8k_answer() -> None:
    assert _extract_gsm8k_answer("3 + 5 = 8. #### 8") == "8"
    assert _extract_gsm8k_answer("Total is 1,250.00 dollars #### 1,250.0") == "1250"
    assert _extract_gsm8k_answer("So the final answer is 42.") == "42"
    assert _extract_gsm8k_answer("No numbers here") is None


def test_entropy_switching_experiment_mock(tmp_path: Path) -> None:
    report = run_entropy_switching_experiment(
        model_name="mock",
        config_path=str(PROJECT_ROOT / "configs" / "exp_config.yaml"),
        output_dir=str(tmp_path),
        use_mock=True,
    )
    tf = report["benchmark_a_teacher_forced_pareto"]
    gsm = report["benchmark_b_gsm8k_generation"]

    assert tf[0]["mode"] == "pure_4bit"
    assert tf[0]["pct_2bit_tokens"] == 0.0
    assert tf[-1]["mode"] == "pure_2bit"
    assert tf[-1]["pct_2bit_tokens"] == 100.0
    assert len(gsm) == 4  # pure_4bit, 2 thresholds, pure_2bit
    assert gsm[0]["pct_2bit_tokens"] == 0.0
    assert gsm[-1]["pct_2bit_tokens"] == 100.0
    assert (tmp_path / "exp1_entropy_switching_results.json").is_file()
