"""
Layer-wise Expert Delta (ΔW_i = W_i - W_base) Diagnostic Script for Fine-Grained MoE.

Analyzes:
1. Shared Base Energy Ratio: How much Frobenius energy is captured by W_base = mean(W_i).
2. Singular Value Decay of ΔW_i: Energy retained at r = 8, 16, 32, 64, 128, 256,
   exact rank for 50/80/90/95% energy, and Shannon Effective Rank.
3. Inter-Expert Cosine Similarity & Expert-Axis Gram Spectrum:
   - Pairwise off-diagonal cosine similarity of raw W_i and ΔW_i.
   - Exact number of shared basis templates (`expert_axis_r90`) needed to capture
     90% of variance across all E experts via the (E x E) Gram matrix.
4. Automated Architectural Verdict:
   - Path 1 (Shared Codebook / VQ-LUT weight compression) vs.
   - Path 2 (Shared LoRA Template Bank + LUT indexing).

Usage:
  # Local CPU mock sanity test
  python scripts/diagnose_expert_deltas.py --mock --output_dir ./outputs/diag_mock

  # Colab L4 (22GB) / A100 (40GB+) native BF16 exact weight diagnosis on OLMoE-1B-7B
  python scripts/diagnose_expert_deltas.py \
      --model allenai/OLMoE-1B-7B-0924-Instruct \
      --dtype bf16 \
      --output_dir /content/drive/MyDrive/MoE_LUT_Experiment/outputs/diag_olmoe
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train import MockMoEForCausalLM, _resolve_model_for_drive_fuse


# ---------------------------------------------------------------------------
# Universal Expert Weight Extractor (HF 4.x ModuleList + HF 5.x Fused 3D)
# ---------------------------------------------------------------------------


def extract_moe_expert_tensors(model: nn.Module) -> List[Dict[str, torch.Tensor]]:
    """Extract per-layer stacked expert weight tensors of shape `(E, out_dim, in_dim)`.

    Returns a list (one dict per MoE layer) mapping projection name
    (e.g. `gate_proj`, `up_proj`, `down_proj`, or `w1`, `w2`) to a `(E, M, N)` tensor.
    """
    layers_data: List[Dict[str, torch.Tensor]] = []

    for mod_name, mod in model.named_modules():
        if not hasattr(mod, "experts"):
            continue
        experts = getattr(mod, "experts")
        proj_map: Dict[str, torch.Tensor] = {}

        # Case 1: HF 4.x / Mock nn.ModuleList of individual expert MLPs
        if isinstance(experts, nn.ModuleList) and len(experts) > 1:
            first_exp = experts[0]
            for attr in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
                sub = getattr(first_exp, attr, None)
                if isinstance(sub, nn.Linear) and hasattr(sub, "weight"):
                    stacked = torch.stack([getattr(e, attr).weight.detach() for e in experts], dim=0)
                    proj_map[attr] = stacked
            if proj_map:
                layers_data.append({"layer_name": mod_name, "projections": proj_map})
            continue

        # Case 2: HF 5.x Fused 3D Expert Module (e.g., OlmoeExperts, Qwen2MoeExperts, Qwen3MoeExperts)
        if isinstance(experts, nn.Module):
            for pname, param in experts.named_parameters(recurse=False):
                if param.ndim != 3:
                    continue
                t = param.detach()
                # HF 5.x `gate_up_proj` has shape (E, 2*I, D) or (E, D, 2*I)
                if "gate_up" in pname:
                    if t.shape[1] % 2 == 0 and t.shape[1] >= t.shape[2]:
                        g, u = torch.chunk(t, 2, dim=1)
                    elif t.shape[2] % 2 == 0:
                        g, u = torch.chunk(t, 2, dim=2)
                    else:
                        proj_map[pname] = t
                        continue
                    proj_map["gate_proj"] = g
                    proj_map["up_proj"] = u
                elif "down" in pname:
                    proj_map["down_proj"] = t
                else:
                    proj_map[pname] = t

            if proj_map:
                layers_data.append({"layer_name": mod_name, "projections": proj_map})

    return layers_data


# ---------------------------------------------------------------------------
# Core Mathematical Diagnostics
# ---------------------------------------------------------------------------


@torch.no_grad()
def analyze_expert_delta_tensor(
    weights: torch.Tensor,
    ranks: Tuple[int, ...] = (8, 16, 32, 64, 128, 256),
    compute_device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Compute full SVD decay, shared-base energy, and inter-expert cosine diagnostics.

    Args:
        weights: Tensor of shape `(E, M, N)`.
        ranks: Candidate LoRA ranks to measure Frobenius energy retention.
        compute_device: Optional CUDA device for fast batched SVD.
    """
    dev = compute_device if compute_device is not None else weights.device
    W = weights.to(device=dev, dtype=torch.float32)  # (E, M, N)
    E, M, N = W.shape
    min_dim = min(M, N)

    # 1. Shared base centroid W_base = mean(W_i) and residual ΔW_i = W_i - W_base
    W_base = W.mean(dim=0, keepdim=True)  # (1, M, N)
    dW = W - W_base  # (E, M, N)

    total_energy = float(W.pow(2).sum().item())
    resid_energy = float(dW.pow(2).sum().item())
    shared_energy_ratio = 1.0 - (resid_energy / max(total_energy, 1e-12))

    # 2. Batched Singular Value Decomposition of ΔW_i: (E, min(M, N))
    svals = torch.linalg.svdvals(dW)  # descending per expert
    s2 = svals.pow(2)
    s2_sum = s2.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p = s2 / s2_sum  # normalized singular energy spectrum per expert
    cum_energy = torch.cumsum(p, dim=-1)  # (E, min_dim)

    energy_at_rank: Dict[str, float] = {}
    for r in ranks:
        r_eff = min(int(r), min_dim)
        val = float(cum_energy[:, r_eff - 1].mean().item())
        energy_at_rank[f"r{r}"] = round(val, 4)

    def _mean_rank_for_threshold(thresh: float) -> float:
        # First index where cumulative energy >= thresh (1-based)
        hits = (cum_energy >= thresh).float().argmax(dim=-1) + 1
        return round(float(hits.float().mean().item()), 1)

    # Shannon Effective Rank: exp(-sum(p * log(p)))
    entropy = -(p * p.clamp_min(1e-12).log()).sum(dim=-1)
    eff_rank = float(torch.exp(entropy).mean().item())

    # 3. Pairwise Off-Diagonal Cosine Similarity (Raw W_i vs Residual ΔW_i)
    W_flat = W.reshape(E, -1)
    dW_flat = dW.reshape(E, -1)

    W_norm = W_flat / W_flat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    dW_norm = dW_flat / dW_flat.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    off_mask = ~torch.eye(E, dtype=torch.bool, device=dev)
    raw_cos = (W_norm @ W_norm.t())[off_mask]
    delta_cos = (dW_norm @ dW_norm.t())[off_mask]

    # 4. Expert-Axis Gram Spectrum: how many shared templates M <= E capture 80/90% of all E experts?
    # Note: since sum_i ΔW_i = 0, max rank of dW_flat is E - 1.
    gram = dW_flat @ dW_flat.t()  # (E, E)
    eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0).flip(0)  # descending
    eig_cum = torch.cumsum(eigvals, dim=0) / eigvals.sum().clamp_min(1e-12)
    expert_axis_r50 = int((eig_cum >= 0.50).nonzero(as_tuple=False)[0].item()) + 1
    expert_axis_r80 = int((eig_cum >= 0.80).nonzero(as_tuple=False)[0].item()) + 1
    expert_axis_r90 = int((eig_cum >= 0.90).nonzero(as_tuple=False)[0].item()) + 1

    # 5. Weight Distribution Kurtosis of ΔW_i (VQ-LUT codebook friendliness)
    std = dW_flat.std().clamp_min(1e-12)
    kurtosis = float(((dW_flat - dW_flat.mean()) / std).pow(4).mean().item())

    return {
        "shape": [int(E), int(M), int(N)],
        "shared_base_energy_ratio": round(shared_energy_ratio, 4),
        "residual_energy_ratio": round(1.0 - shared_energy_ratio, 4),
        "svd_energy_at_rank": energy_at_rank,
        "rank_for_50pct": _mean_rank_for_threshold(0.50),
        "rank_for_80pct": _mean_rank_for_threshold(0.80),
        "rank_for_90pct": _mean_rank_for_threshold(0.90),
        "rank_for_95pct": _mean_rank_for_threshold(0.95),
        "shannon_effective_rank": round(eff_rank, 1),
        "effective_rank_ratio": round(eff_rank / float(min_dim), 4),
        "raw_W_cos_mean": round(float(raw_cos.mean().item()), 4),
        "raw_W_cos_p95": round(float(torch.quantile(raw_cos, 0.95).item()), 4),
        "delta_W_cos_mean": round(float(delta_cos.mean().item()), 4),
        "delta_W_cos_abs_mean": round(float(delta_cos.abs().mean().item()), 4),
        "delta_W_cos_p95": round(float(torch.quantile(delta_cos, 0.95).item()), 4),
        "delta_W_cos_max": round(float(delta_cos.max().item()), 4),
        "expert_axis_r50": expert_axis_r50,
        "expert_axis_r80": expert_axis_r80,
        "expert_axis_r90": expert_axis_r90,
        "expert_axis_r90_ratio": round(expert_axis_r90 / max(E - 1, 1), 4),
        "delta_W_kurtosis": round(kurtosis, 3),
    }


def synthesize_verdict(layer_reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-layer metrics and issue an automated Path 1 vs Path 2 recommendation."""
    all_projs = [p for lr in layer_reports for p in lr["projections"].values()]
    n = max(len(all_projs), 1)

    def _avg(key: str) -> float:
        return round(sum(float(p[key]) for p in all_projs) / n, 4)

    avg_shared = _avg("shared_base_energy_ratio")
    avg_eff_ratio = _avg("effective_rank_ratio")
    avg_cos_abs = _avg("delta_W_cos_abs_mean")
    avg_cos_p95 = _avg("delta_W_cos_p95")
    avg_exp_r90_ratio = _avg("expert_axis_r90_ratio")
    avg_r64 = round(sum(float(p["svd_energy_at_rank"]["r64"]) for p in all_projs) / n, 4)
    avg_r128 = round(sum(float(p["svd_energy_at_rank"]["r128"]) for p in all_projs) / n, 4)

    # Decision logic:
    # - Path 2 (Template Reuse) requires strong inter-expert clustering / low expert_axis_r90_ratio (< 0.55)
    #   and high |cos| (> 0.15).
    # - Path 1 (VQ-LUT Codebook) thrives even when experts are nearly orthogonal (expert_axis_r90_ratio >= 0.65)
    #   because VQ compresses local weight sub-vectors rather than assuming whole-expert similarity.
    if avg_exp_r90_ratio < 0.55 and avg_cos_abs > 0.15:
        recommended_path = "Path 2: Shared LoRA Template Bank + LUT Indexing"
        rationale = (
            f"Experts show strong inter-expert redundancy (expert_axis_r90_ratio={avg_exp_r90_ratio:.2f}, "
            f"|cos|={avg_cos_abs:.3f}). A compact bank of shared LoRA templates indexed by LUT can capture "
            "most expert variance at extreme compression."
        )
    elif avg_exp_r90_ratio >= 0.70:
        recommended_path = "Path 1: Shared Codebook / Vector Quantization (VQ-LUT) on Low-Rank Factors"
        rationale = (
            f"Expert deltas ΔW_i are nearly orthogonal across experts (expert_axis_r90_ratio={avg_exp_r90_ratio:.2f}, "
            f"mean |cos|={avg_cos_abs:.3f}, p95 cos={avg_cos_p95:.3f}). Whole-expert template reuse (Path 2) "
            "would suffer severe reconstruction loss; Shared Codebook VQ-LUT (Path 1) compresses local factor "
            "blocks without requiring expert-level similarity."
        )
    else:
        recommended_path = "Hybrid: Shared Base + Medium-Rank Factors with VQ-LUT Codebook (Path 1 Primary)"
        rationale = (
            f"Moderate inter-expert correlation (expert_axis_r90_ratio={avg_exp_r90_ratio:.2f}, "
            f"|cos|={avg_cos_abs:.3f}). Start with Path 1 (VQ-LUT codebook) for higher fidelity, and "
            "optionally test Path 2 template sharing on deeper layers."
        )

    low_rank_note = (
        "Strong low-rank structure (LoRA rank 64-128 captures high energy)."
        if avg_r128 >= 0.65
        else "Broad singular spectrum (slow decay): consider higher LoRA rank (128-256) or direct VQ-LUT on ΔW_i + brief distillation."
    )

    return {
        "num_layers": len(layer_reports),
        "num_projection_tensors": len(all_projs),
        "avg_shared_base_energy_ratio": avg_shared,
        "avg_svd_energy_r64": avg_r64,
        "avg_svd_energy_r128": avg_r128,
        "avg_effective_rank_ratio": avg_eff_ratio,
        "avg_delta_W_cos_abs_mean": avg_cos_abs,
        "avg_delta_W_cos_p95": avg_cos_p95,
        "avg_expert_axis_r90_ratio": avg_exp_r90_ratio,
        "recommended_path": recommended_path,
        "rationale": rationale,
        "low_rank_assessment": low_rank_note,
    }


def format_markdown_report(model_name: str, verdict: Dict[str, Any], layer_reports: List[Dict[str, Any]]) -> str:
    lines = [
        f"# Expert Delta (ΔW_i) Diagnostic Report — `{model_name}`",
        "",
        "## 1. Overall Verdict & Path Recommendation",
        f"- **Recommended Path**: **{verdict['recommended_path']}**",
        f"- **Rationale**: {verdict['rationale']}",
        f"- **Low-Rank Assessment**: {verdict['low_rank_assessment']}",
        "",
        "## 2. Global Averages Across All Layers & Projections",
        f"- Shared Base (`W_base = mean(W_i)`) Energy Ratio: **{verdict['avg_shared_base_energy_ratio'] * 100:.2f}%**",
        f"- ΔW_i SVD Energy Retained @ `r=64`: **{verdict['avg_svd_energy_r64'] * 100:.2f}%** | @ `r=128`: **{verdict['avg_svd_energy_r128'] * 100:.2f}%**",
        f"- Shannon Effective Rank / min(M,N): **{verdict['avg_effective_rank_ratio'] * 100:.1f}%**",
        f"- Inter-Expert ΔW_i `|cos|` Mean: **{verdict['avg_delta_W_cos_abs_mean']:.4f}** (p95: **{verdict['avg_delta_W_cos_p95']:.4f}**)",
        f"- Expert-Axis 90% Variance Templates Ratio (`expert_axis_r90 / (E-1)`): **{verdict['avg_expert_axis_r90_ratio'] * 100:.1f}%**",
        "",
        "## 3. Layer-by-Layer Breakdown",
        "| Layer | Proj | Shape (E,M,N) | Base Energy | SVD@r32 | SVD@r64 | SVD@r128 | EffRank | ΔW |cos| | ΔW p95 cos | ExpAxis r90 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, lr in enumerate(layer_reports):
        for pname, m in lr["projections"].items():
            sh = "x".join(str(x) for x in m["shape"])
            e32 = m["svd_energy_at_rank"].get("r32", 0.0) * 100
            e64 = m["svd_energy_at_rank"].get("r64", 0.0) * 100
            e128 = m["svd_energy_at_rank"].get("r128", 0.0) * 100
            lines.append(
                f"| L{idx:02d} | `{pname}` | `{sh}` | {m['shared_base_energy_ratio']*100:.1f}% | "
                f"{e32:.1f}% | {e64:.1f}% | {e128:.1f}% | {m['shannon_effective_rank']:.0f} | "
                f"{m['delta_W_cos_abs_mean']:.4f} | {m['delta_W_cos_p95']:.4f} | "
                f"{m['expert_axis_r90']}/{m['shape'][0]-1} |"
            )
    return "\n".join(lines) + "\n"


def run_diagnosis(
    model_name: str,
    output_dir: str,
    dtype: str = "bf16",
    use_mock: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    os.makedirs(output_dir, exist_ok=True)
    compute_device = torch.device("cuda" if torch.cuda.is_available() and not use_mock else "cpu")

    if use_mock:
        model = MockMoEForCausalLM(vocab_size=64, d_model=32, d_ff=48, num_layers=3, num_experts=16, top_k=2)
        display_name = "MockMoEForCausalLM"
    else:
        from transformers import AutoModelForCausalLM

        resolved_path = _resolve_model_for_drive_fuse(model_name)
        torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
        print(f"[Diag] Loading {resolved_path} in {dtype} (exact unquantized weights)...")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                resolved_path,
                torch_dtype=torch_dtype,
                device_map="cpu",  # Load to CPU RAM first, stream one layer at a time to GPU for SVD!
                use_kernels=False,
                trust_remote_code=True,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                resolved_path,
                torch_dtype=torch_dtype,
                device_map="cpu",
                trust_remote_code=True,
            )
        display_name = model_name

    extracted = extract_moe_expert_tensors(model)
    if not extracted:
        raise RuntimeError(f"No MoE expert weight tensors found in {display_name}!")

    print(f"[Diag] Discovered {len(extracted)} MoE layers. Running batched SVD & cosine analysis on {compute_device}...")
    layer_reports: List[Dict[str, Any]] = []
    for idx, layer_info in enumerate(extracted):
        proj_results: Dict[str, Any] = {}
        for pname, tensor in layer_info["projections"].items():
            proj_results[pname] = analyze_expert_delta_tensor(tensor, compute_device=compute_device)
        layer_reports.append(
            {
                "layer_idx": idx,
                "layer_name": layer_info["layer_name"],
                "projections": proj_results,
            }
        )
        # Concise progress line per layer
        first_p = next(iter(proj_results.values()))
        print(
            f"  [L{idx:02d}] BaseEnergy={first_p['shared_base_energy_ratio']*100:.1f}% | "
            f"SVD@r64={first_p['svd_energy_at_rank']['r64']*100:.1f}% | "
            f"SVD@r128={first_p['svd_energy_at_rank']['r128']*100:.1f}% | "
            f"|cos|={first_p['delta_W_cos_abs_mean']:.4f} | "
            f"ExpAxis_r90={first_p['expert_axis_r90']}/{first_p['shape'][0]-1}"
        )

    verdict = synthesize_verdict(layer_reports)
    full_report = {
        "model_name": display_name,
        "dtype": dtype,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "verdict": verdict,
        "layers": layer_reports,
    }

    json_path = os.path.join(output_dir, "diagnostic_report.json")
    md_path = os.path.join(output_dir, "diagnostic_summary.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    md_text = format_markdown_report(display_name, verdict, layer_reports)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print("\n" + "=" * 72)
    print(f"✅ Diagnosis complete in {full_report['elapsed_sec']}s!")
    print(f"📌 Recommended Path: {verdict['recommended_path']}")
    print(f"   {verdict['rationale']}")
    print(f"   {verdict['low_rank_assessment']}")
    print(f"📄 Saved JSON -> {json_path}")
    print(f"📄 Saved MD   -> {md_path}")
    print("=" * 72)
    return full_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose MoE Expert ΔW_i SVD Decay & Inter-Expert Cosine Similarity")
    parser.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct", help="HF model ID or local path")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"], help="Weight loading precision")
    parser.add_argument("--output_dir", type=str, default="./outputs/diag_olmoe", help="Output directory for JSON/MD report")
    parser.add_argument("--mock", action="store_true", help="Run fast local CPU mock diagnosis")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_diagnosis(model_name=args.model, output_dir=args.output_dir, dtype=args.dtype, use_mock=args.mock)
