"""Unit test proving Activation-Weighted VQ-LUT reduces output MSE on outlier-heavy activations."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vq_lut_experts import quantize_tensor_vq_lut


def test_activation_weighted_vq_beats_unweighted_on_outliers() -> None:
    """When activations have heavy outlier channels (like real LLMs), Activation-Weighted
    K-Means must produce strictly lower linear output MSE than standard unweighted K-Means."""
    torch.manual_seed(7)
    E, N, K = 8, 64, 128
    W = torch.randn(E, N, K) * 0.05

    # Construct activations with 8 massive outlier channels (20x scale, mimicking LLM outliers)
    x = torch.randn(256, K)
    outlier_idx = torch.arange(0, K, 16)
    x[:, outlier_idx] *= 20.0
    channel_w = x.pow(2).mean(dim=0)  # E[x_j^2]

    vq_std = quantize_tensor_vq_lut(W, vec_dim=4, num_stages=1, num_iters=12, seed=42)
    vq_aw = quantize_tensor_vq_lut(
        W, vec_dim=4, num_stages=1, num_iters=12, seed=42, channel_weights=channel_w
    )

    # Identical byte footprint!
    assert vq_aw.nbytes() == vq_std.nbytes()

    W_std = vq_std.dequantize(dtype=torch.float32)
    W_aw = vq_aw.dequantize(dtype=torch.float32)

    y_true = torch.einsum("tk,enk->ten", x, W)
    y_std = torch.einsum("tk,enk->ten", x, W_std)
    y_aw = torch.einsum("tk,enk->ten", x, W_aw)

    mse_std = F.mse_loss(y_std, y_true).item()
    mse_aw = F.mse_loss(y_aw, y_true).item()
    assert mse_aw < mse_std * 0.65, f"Expected AW-VQ to cut MSE significantly: std={mse_std:.4f} vs aw={mse_aw:.4f}"
