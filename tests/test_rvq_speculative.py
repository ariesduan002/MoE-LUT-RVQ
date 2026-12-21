"""Local CPU mock unit test for scripts/eval_rvq_speculative.py."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_rvq_speculative import run_speculative_verification


def test_rvq_speculative_verification_mock(tmp_path: Path) -> None:
    report = run_speculative_verification(
        model_name="mock",
        config_path=str(PROJECT_ROOT / "configs" / "exp_config.yaml"),
        output_dir=str(tmp_path),
        use_mock=True,
    )
    assert 0.0 <= report["mode_a_2bit_full"]["acceptance_rate"] <= 1.0
    assert 0.0 <= report["mode_b_2bit_pruned_topk"]["acceptance_rate"] <= 1.0
    assert report["mode_a_2bit_full"]["mean_tokens_per_step"] >= 1.0
    assert (tmp_path / "rvq_speculative_results.json").is_file()
