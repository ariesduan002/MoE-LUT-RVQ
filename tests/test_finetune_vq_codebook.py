"""Local CPU mock unit test for scripts/finetune_vq_codebook.py."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.finetune_vq_codebook import run_codebook_finetuning


def test_codebook_finetuning_mock_end_to_end(tmp_path: Path) -> None:
    results = run_codebook_finetuning(
        model_name="mock",
        config_path=str(PROJECT_ROOT / "configs" / "exp_config.yaml"),
        output_dir=str(tmp_path),
        ft_steps=5,
        lr=5e-3,
        calib_batches=2,
        use_mock=True,
    )
    assert len(results) == 3
    assert results[0]["mode"] == "original_bf16"
    assert results[1]["mode"] == "direct_vq_lut_4bit_ft"
    assert results[2]["mode"] == "direct_vq_lut_2bit_ft"
    # Block MSE must strictly decrease after codebook fine-tuning
    assert results[1]["avg_block_mse_reduction_pct"] > 0.0
    assert results[2]["avg_block_mse_reduction_pct"] > 0.0
    assert (tmp_path / "vq_codebook_ft_results.json").is_file()
