"""
Minimum Viable Prototype Benchmark for Path 1 (Shared Base + VQ-LUT Compressed Experts).

Compares 5 configurations apples-to-apples on OLMoE-1B-7B-0924-Instruct (or CPU Mock):
1. `original_bf16`          : Unmodified BF16 experts (16.0 bpw, 1.0x reference)
2. `uncompressed_lora_r128` : W_base + SVD(ΔW_i, r=128) in BF16 (~2.7x compression)
3. `vq_lut_lora_r128`       : Path 1A — W_base + VQ-LUT(A_i, B_i) 4-bit factors (~10x compression)
4. `direct_vq_lut_4bit`     : Path 1B — W_base + RVQ2-4D-LUT(ΔW_i) 4.0 bpw (~3.9x compression)
5. `direct_vq_lut_2bit`     : Path 1B — W_base + VQ1-4D-LUT(ΔW_i) 2.0 bpw (~7.8x compression)

Measures:
- Expert Storage Size (MB) & Compression Ratio (x)
- Dequantization / Load Time (ms) & Weight Cosine Similarity
- Downstream Task A Eval NLL, Perplexity & NLL Recovery Rate

Usage:
  # Local CPU mock test
  python scripts/eval_vq_lut_prototype.py --mock --output_dir ./outputs/vq_proto_mock

  # Colab L4 (22GB) BF16 prototype benchmark on OLMoE-1B-7B
  python scripts/eval_vq_lut_prototype.py \
      --model allenai/OLMoE-1B-7B-0924-Instruct \
      --output_dir /content/drive/MyDrive/MoE_LUT_Experiment/outputs/vq_proto_olmoe
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_loader import SimpleMockTokenizer, build_dataloaders
from src.eval_metrics import evaluate_nll
from src.vq_lut_experts import (
    reconstruct_direct_vq_lut,
    reconstruct_uncompressed_lora,
    reconstruct_vq_lut_lora,
)
from train import MockMoEForCausalLM, _resolve_model_for_drive_fuse


def _find_expert_parameter_targets(model: nn.Module) -> List[Tuple[str, nn.Module, str]]:
    """Locate all MoE expert weight parameter containers (both HF 5.x 3D and HF 4.x/Mock ModuleList)."""
    targets: List[Tuple[str, nn.Module, str]] = []
    for mod_name, mod in model.named_modules():
        if not hasattr(mod, "experts"):
            continue
        experts = getattr(mod, "experts")
        if isinstance(experts, nn.ModuleList) and len(experts) > 1:
            targets.append((mod_name, experts, "module_list"))
        elif isinstance(experts, nn.Module):
            has_3d = any(p.ndim == 3 for _, p in experts.named_parameters(recurse=False))
            if has_3d:
                targets.append((mod_name, experts, "fused_3d"))
    return targets


@torch.no_grad()
def _compress_and_replace_experts(
    model: nn.Module,
    mode: str,
    lora_rank: int,
    device: torch.device,
) -> Dict[str, Any]:
    """In-place replace expert weights with their compressed-then-dequantized reconstruction.

    Returns aggregated compression size, ratio, cosine similarity, and dequant latency.
    """
    targets = _find_expert_parameter_targets(model)
    total_orig_bytes = 0
    total_comp_bytes = 0
    total_dequant_ms = 0.0
    total_fit_sec = 0.0
    cos_list: List[float] = []
    err_list: List[float] = []

    def _apply_one(W: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        W_dev = W.to(device=device)
        if mode == "uncompressed_lora_r128":
            W_hat, st = reconstruct_uncompressed_lora(W_dev, rank=lora_rank)
        elif mode == "vq_lut_lora_r128":
            W_hat, st = reconstruct_vq_lut_lora(W_dev, rank=lora_rank, vec_dim=2, num_stages=1, num_iters=10)
        elif mode == "direct_vq_lut_4bit":
            W_hat, st = reconstruct_direct_vq_lut(W_dev, vec_dim=4, num_stages=2, num_iters=10)
        elif mode == "direct_vq_lut_2bit":
            W_hat, st = reconstruct_direct_vq_lut(W_dev, vec_dim=4, num_stages=1, num_iters=10)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return W_hat.to(device=W.device, dtype=W.dtype), st

    for layer_idx, (mod_name, experts_mod, kind) in enumerate(targets):
        if kind == "fused_3d":
            for pname, param in experts_mod.named_parameters(recurse=False):
                if param.ndim != 3:
                    continue
                if "gate_up" in pname and param.shape[1] % 2 == 0 and param.shape[1] >= param.shape[2]:
                    g, u = torch.chunk(param.data, 2, dim=1)
                    g_hat, st_g = _apply_one(g)
                    u_hat, st_u = _apply_one(u)
                    param.data.copy_(torch.cat([g_hat, u_hat], dim=1))
                    for st in (st_g, st_u):
                        total_orig_bytes += st["orig_bytes"]
                        total_comp_bytes += st["comp_bytes"]
                        total_dequant_ms += st["dequant_ms"]
                        total_fit_sec += st["fit_sec"]
                        cos_list.append(st["weight_cosine_sim"])
                        err_list.append(st["rel_frob_error"])
                else:
                    w_hat, st = _apply_one(param.data)
                    param.data.copy_(w_hat)
                    total_orig_bytes += st["orig_bytes"]
                    total_comp_bytes += st["comp_bytes"]
                    total_dequant_ms += st["dequant_ms"]
                    total_fit_sec += st["fit_sec"]
                    cos_list.append(st["weight_cosine_sim"])
                    err_list.append(st["rel_frob_error"])
        else:
            # ModuleList of individual expert MLPs
            first_exp = experts_mod[0]
            for attr in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
                sub = getattr(first_exp, attr, None)
                if isinstance(sub, nn.Linear):
                    stacked = torch.stack([getattr(e, attr).weight.data for e in experts_mod], dim=0)
                    w_hat, st = _apply_one(stacked)
                    for ei, e in enumerate(experts_mod):
                        getattr(e, attr).weight.data.copy_(w_hat[ei])
                    total_orig_bytes += st["orig_bytes"]
                    total_comp_bytes += st["comp_bytes"]
                    total_dequant_ms += st["dequant_ms"]
                    total_fit_sec += st["fit_sec"]
                    cos_list.append(st["weight_cosine_sim"])
                    err_list.append(st["rel_frob_error"])

    return {
        "orig_expert_mb": round(total_orig_bytes / (1024 ** 2), 2),
        "comp_expert_mb": round(total_comp_bytes / (1024 ** 2), 2),
        "compression_ratio": round(total_orig_bytes / max(total_comp_bytes, 1), 3),
        "effective_bits_per_weight": round(16.0 * total_comp_bytes / max(total_orig_bytes, 1), 2),
        "avg_weight_cosine_sim": round(sum(cos_list) / max(len(cos_list), 1), 4),
        "avg_rel_frob_error": round(sum(err_list) / max(len(err_list), 1), 4),
        "total_dequant_ms": round(total_dequant_ms, 2),
        "compression_fit_sec": round(total_fit_sec, 2),
    }


def _snapshot_expert_weights_cpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Backup original expert parameters in CPU RAM so we can cleanly reset between modes."""
    backup: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if "experts" in name:
            backup[name] = param.detach().cpu().clone()
    return backup


@torch.no_grad()
def _restore_expert_weights(model: nn.Module, backup: Dict[str, torch.Tensor]) -> None:
    for name, param in model.named_parameters():
        if name in backup:
            param.data.copy_(backup[name].to(device=param.device, dtype=param.dtype))


def run_prototype_benchmark(
    model_name: str,
    config_path: str,
    output_dir: str,
    modes: List[str],
    lora_rank: int = 128,
    eval_samples: int = 100,
    use_mock: bool = False,
) -> List[Dict[str, Any]]:
    os.makedirs(output_dir, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if use_mock:
        config.setdefault("datasets", {})["use_mock_data"] = True
        config["datasets"]["task_a"]["max_train_samples"] = 8
        config["datasets"]["task_a"]["max_eval_samples"] = 8
        config["datasets"]["task_a"]["max_seq_length"] = 64
        lora_rank = min(lora_rank, 8)
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(vocab_size=260, d_model=32, d_ff=48, num_layers=2, num_experts=16, top_k=2)
        device = torch.device("cpu")
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config["datasets"]["task_a"]["max_eval_samples"] = int(eval_samples)
        resolved = _resolve_model_for_drive_fuse(model_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"[VQ-Proto] Loading {resolved} in BF16 onto {device}...")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                resolved,
                torch_dtype=torch.bfloat16,
                device_map={"": 0} if device.type == "cuda" else None,
                use_kernels=False,
                trust_remote_code=True,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                resolved,
                torch_dtype=torch.bfloat16,
                device_map={"": 0} if device.type == "cuda" else None,
                trust_remote_code=True,
            )
        if device.type == "cpu":
            model.to(device)

    _, eval_loader, _, _ = build_dataloaders(
        task="task_a",
        tokenizer=tokenizer,
        config=config,
        train_batch_size=4,
        eval_batch_size=4,
        seed=42,
    )

    # Backup original expert weights on CPU RAM (only ~12 GB for OLMoE, fits easily in 52 GB High-RAM)
    print("[VQ-Proto] Backing up original expert weights to CPU RAM...")
    expert_backup = _snapshot_expert_weights_cpu(model)
    orig_expert_bytes = sum(t.numel() * 2 for t in expert_backup.values())

    results: List[Dict[str, Any]] = []
    base_nll = None

    for mode in modes:
        print(f"\n==================== Running Mode: {mode} ====================")
        _restore_expert_weights(model, expert_backup)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if mode == "original_bf16":
            comp_stats = {
                "orig_expert_mb": round(orig_expert_bytes / (1024 ** 2), 2),
                "comp_expert_mb": round(orig_expert_bytes / (1024 ** 2), 2),
                "compression_ratio": 1.0,
                "effective_bits_per_weight": 16.0,
                "avg_weight_cosine_sim": 1.0,
                "avg_rel_frob_error": 0.0,
                "total_dequant_ms": 0.0,
                "compression_fit_sec": 0.0,
            }
        else:
            comp_stats = _compress_and_replace_experts(
                model=model,
                mode=mode,
                lora_rank=lora_rank,
                device=device,
            )

        nll_metrics = evaluate_nll(model, eval_loader, device)
        cur_nll = float(nll_metrics["nll"])
        if base_nll is None:
            base_nll = cur_nll

        # NLL recovery ratio: 100% when cur_nll == base_nll, lower as NLL degrades
        nll_delta = cur_nll - base_nll
        nll_recovery_pct = round(100.0 * (base_nll / max(cur_nll, 1e-6)), 2)

        row = {
            "mode": mode,
            "expert_mb": comp_stats["comp_expert_mb"],
            "orig_expert_mb": comp_stats["orig_expert_mb"],
            "compression_ratio": comp_stats["compression_ratio"],
            "effective_bpw": comp_stats["effective_bits_per_weight"],
            "weight_cos_sim": comp_stats["avg_weight_cosine_sim"],
            "rel_frob_err": comp_stats["avg_rel_frob_error"],
            "dequant_ms": comp_stats["total_dequant_ms"],
            "eval_nll": round(cur_nll, 4),
            "eval_ppl": round(float(nll_metrics["perplexity"]), 3),
            "nll_delta": round(nll_delta, 4),
            "nll_recovery_pct": nll_recovery_pct,
        }
        results.append(row)
        print(
            f"  [{mode}] Size={row['expert_mb']:.1f} MB ({row['compression_ratio']:.2f}x, {row['effective_bpw']:.2f} bpw) | "
            f"W_cos={row['weight_cos_sim']:.4f} | Dequant={row['dequant_ms']:.1f} ms | "
            f"NLL={row['eval_nll']:.4f} (Δ={row['nll_delta']:+.4f}, Recovery={row['nll_recovery_pct']:.1f}%)"
        )

    json_path = os.path.join(output_dir, "vq_prototype_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Prototype benchmark complete! Results saved -> {json_path}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Path 1 VQ-LUT Expert Compression Prototype Benchmark")
    parser.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    parser.add_argument("--config", type=str, default="configs/exp_config.yaml")
    parser.add_argument("--output_dir", type=str, default="./outputs/vq_proto_olmoe")
    parser.add_argument("--lora_rank", type=int, default=128)
    parser.add_argument("--eval_samples", type=int, default=100)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "original_bf16",
            "uncompressed_lora_r128",
            "vq_lut_lora_r128",
            "direct_vq_lut_4bit",
            "direct_vq_lut_2bit",
        ],
    )
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_prototype_benchmark(
        model_name=args.model,
        config_path=args.config,
        output_dir=args.output_dir,
        modes=args.modes,
        lora_rank=args.lora_rank,
        eval_samples=args.eval_samples,
        use_mock=args.mock,
    )
