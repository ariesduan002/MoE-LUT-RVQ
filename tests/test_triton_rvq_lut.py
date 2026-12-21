"""Local CPU unit test verifying exact mathematical equivalence of Precomputed-LUT RVQ-LUT GEMV."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.triton_rvq_lut import pack_indices_for_triton, rvq_lut_moe_gemv


def test_precomputed_lut_exact_equivalence_all_stages() -> None:
    """Verify Precomputed-LUT inner product equals direct dequantized F.linear for stages 1, 2, 3."""
    torch.manual_seed(0)
    E, K_act, N, K = 8, 3, 32, 64
    K_vec = K // 4

    x = torch.randn(K)
    expert_ids = torch.tensor([1, 4, 7], dtype=torch.long)
    w_base = torch.randn(N, K) * 0.05

    idx1_raw = torch.randint(0, 256, (E, N, K_vec), dtype=torch.uint8)
    idx2_raw = torch.randint(0, 256, (E, N, K_vec), dtype=torch.uint8)
    idx3_raw = torch.randint(0, 256, (E, N, K_vec), dtype=torch.uint8)
    C1 = torch.randn(256, 4) * 0.05
    C2 = torch.randn(256, 4) * 0.02
    C3 = torch.randn(256, 4) * 0.01
    scales = torch.rand(E, N) + 0.5
    scale3 = (torch.rand(E, N) + 0.5) * 0.25

    idx1_col = pack_indices_for_triton(idx1_raw)
    idx2_col = pack_indices_for_triton(idx2_raw)
    idx3_col = pack_indices_for_triton(idx3_raw)

    for num_stages in (1, 2, 3):
        y_lut = rvq_lut_moe_gemv(
            x, expert_ids, w_base, idx1_col, C1, scales, num_stages=num_stages,
            idx2_col=idx2_col, C2=C2, idx3_col=idx3_col, C3=C3, scale3=scale3,
        )

        # Direct materialized weight baseline
        expected = []
        for e in expert_ids.tolist():
            d12 = F.embedding(idx1_raw[e].long(), C1).reshape(N, K)
            if num_stages >= 2:
                d12 = d12 + F.embedding(idx2_raw[e].long(), C2).reshape(N, K)
            W_e = w_base + scales[e].unsqueeze(1) * d12
            if num_stages >= 3:
                d3 = F.embedding(idx3_raw[e].long(), C3).reshape(N, K)
                W_e = W_e + scale3[e].unsqueeze(1) * d3
            expected.append(F.linear(x, W_e))
        y_direct = torch.stack(expected, dim=0)

        assert torch.allclose(y_lut, y_direct, atol=1e-4, rtol=1e-4), (
            f"Stage {num_stages} mismatch: max err={(y_lut - y_direct).abs().max().item()}"
        )
