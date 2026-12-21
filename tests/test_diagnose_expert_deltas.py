"""Unit tests for scripts/diagnose_expert_deltas.py (CPU mock + HF 5.x fused 3D tensor format)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.diagnose_expert_deltas import (
    analyze_expert_delta_tensor,
    extract_moe_expert_tensors,
    run_diagnosis,
    synthesize_verdict,
)


class _Fused3DMoEBlock(nn.Module):
    """Mimics HF 5.x OlmoeExperts / Qwen2MoeExperts fused 3D parameters."""

    def __init__(self, num_experts: int = 16, d_model: int = 32, d_ff: int = 48) -> None:
        super().__init__()
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * d_ff, d_model) * 0.05)
        self.experts.down_proj = nn.Parameter(torch.randn(num_experts, d_model, d_ff) * 0.05)


class _Fused3DMoEModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Fused3DMoEBlock() for _ in range(2)])


def test_extract_fused_3d_experts_splits_gate_and_up() -> None:
    model = _Fused3DMoEModel()
    extracted = extract_moe_expert_tensors(model)
    assert len(extracted) == 2
    projs = extracted[0]["projections"]
    assert set(projs.keys()) == {"gate_proj", "up_proj", "down_proj"}
    assert projs["gate_proj"].shape == (16, 48, 32)
    assert projs["up_proj"].shape == (16, 48, 32)
    assert projs["down_proj"].shape == (16, 32, 48)


def test_path1_vs_path2_verdict_discrimination() -> None:
    torch.manual_seed(0)
    # Case A: Nearly orthogonal independent experts -> should recommend Path 1 (VQ-LUT Codebook)
    W_orth = torch.randn(32, 48, 64)
    m_orth = analyze_expert_delta_tensor(W_orth)
    v_orth = synthesize_verdict([{"layer_idx": 0, "layer_name": "l0", "projections": {"gate_proj": m_orth}}])
    assert "Path 1" in v_orth["recommended_path"]
    assert m_orth["expert_axis_r90"] >= 20

    # Case B: Strongly clustered / shared-template experts (only 3 latent templates) -> should recommend Path 2
    base = torch.randn(1, 48, 64)
    templates = torch.randn(3, 48, 64)
    coeffs = torch.randn(32, 3, 1, 1)
    W_clust = base + (coeffs * templates.unsqueeze(0)).sum(dim=1) + 0.01 * torch.randn(32, 48, 64)
    m_clust = analyze_expert_delta_tensor(W_clust)
    v_clust = synthesize_verdict([{"layer_idx": 0, "layer_name": "l0", "projections": {"gate_proj": m_clust}}])
    assert "Path 2" in v_clust["recommended_path"]
    assert m_clust["expert_axis_r90"] <= 4


def test_run_diagnosis_mock_end_to_end(tmp_path: Path) -> None:
    report = run_diagnosis(model_name="mock", output_dir=str(tmp_path), dtype="fp32", use_mock=True)
    assert report["verdict"]["num_layers"] == 3
    assert (tmp_path / "diagnostic_report.json").is_file()
    assert (tmp_path / "diagnostic_summary.md").is_file()
