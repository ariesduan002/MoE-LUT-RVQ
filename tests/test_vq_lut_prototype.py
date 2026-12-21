"""Local CPU unit tests for Path 1 VQ-LUT expert compression prototype."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_vq_lut_prototype import run_prototype_benchmark
from src.vq_lut_experts import (
    quantize_tensor_vq_lut,
    reconstruct_direct_vq_lut,
    reconstruct_uncompressed_lora,
    reconstruct_vq_lut_lora,
)


def test_vq_codebook_and_rvq2_accuracy_and_compression() -> None:
    torch.manual_seed(0)
    W = torch.randn(16, 48, 64, dtype=torch.bfloat16)

    # 1-stage 4D VQ (2.0 bpw) vs 2-stage 4D RVQ (4.0 bpw)
    _, st_2bit = reconstruct_direct_vq_lut(W, vec_dim=4, num_stages=1, num_iters=10)
    _, st_4bit = reconstruct_direct_vq_lut(W, vec_dim=4, num_stages=2, num_iters=10)

    assert st_2bit["compression_ratio"] > 4.0
    assert st_4bit["compression_ratio"] > 2.5
    # 2-stage RVQ (4-bit) must achieve strictly higher cosine similarity & lower error than 1-stage (2-bit)
    assert st_4bit["weight_cosine_sim"] > st_2bit["weight_cosine_sim"]
    assert st_4bit["rel_frob_error"] < st_2bit["rel_frob_error"]
    assert st_4bit["weight_cosine_sim"] > 0.90


def test_lora_vs_vq_lut_lora_compression() -> None:
    torch.manual_seed(1)
    W = torch.randn(16, 48, 64, dtype=torch.bfloat16)
    _, st_lora = reconstruct_uncompressed_lora(W, rank=16)
    _, st_vq_lora = reconstruct_vq_lut_lora(W, rank=16, vec_dim=2, num_stages=1, num_iters=10)
    assert st_vq_lora["comp_bytes"] < st_lora["comp_bytes"]
    assert st_vq_lora["compression_ratio"] > st_lora["compression_ratio"]


def test_prototype_benchmark_end_to_end_mock(tmp_path: Path) -> None:
    results = run_prototype_benchmark(
        model_name="mock",
        config_path=str(PROJECT_ROOT / "configs" / "exp_config.yaml"),
        output_dir=str(tmp_path),
        modes=[
            "original_bf16",
            "uncompressed_lora_r128",
            "vq_lut_lora_r128",
            "direct_vq_lut_4bit",
            "direct_vq_lut_2bit",
        ],
        lora_rank=8,
        use_mock=True,
    )
    assert len(results) == 5
    assert results[0]["compression_ratio"] == 1.0
    assert results[0]["nll_recovery_pct"] == 100.0
    assert (tmp_path / "vq_prototype_results.json").is_file()
