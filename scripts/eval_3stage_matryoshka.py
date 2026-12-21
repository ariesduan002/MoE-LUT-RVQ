"""
Experiment 2: 3-Stage Matryoshka Progressive RVQ-LUT (2-bit / 4-bit / 6-bit on ONE Weight Set)

Validates extending our Shared-Codebook Progressive RVQ-LUT from 2 stages to 3 stages:
  - Stage 1 (2-bit, 2.26 bpw): Skim / Draft   -> W_base + C1[idx1] * s
  - Stage 2 (4-bit, 4.26 bpw): Balanced       -> W_base + (C1[idx1] + C2[idx2]) * s
  - Stage 3 (6-bit, 6.26 bpw): Near-Lossless  -> W_base + (C1[idx1] + C2[idx2] + C3[idx3]) * s

All 3 precision levels live inside ONE single 4.81 GB weight payload (vs 12.29 GB BF16,
2.56x compression; and 2.04x smaller than storing 3 separate 2/4/6-bit models = 9.82 GB).

Uses 3-Stage Joint Matryoshka Block Distillation (sequential backward to avoid OOM on L4 22GB):
    L = MSE(y_6bit, y_bf16) + 0.5 * MSE(y_4bit, y_bf16) + 0.25 * MSE(y_2bit, y_bf16)

Measures:
  1. Weight Cosine Similarity (W_cos) & Storage Footprint for 2-bit / 4-bit / 6-bit
  2. Task A NLL & Recovery % vs Original BF16 for all 3 tiers + 3-Tier Entropy-Gated Pareto
  3. GSM8K CoT Accuracy Ladder across Stage 1 (2-bit) -> Stage 2 (4-bit) -> Stage 3 (6-bit)

Usage:
  python scripts/eval_3stage_matryoshka.py --mock --output_dir ./outputs/exp2_mock
  python scripts/eval_3stage_matryoshka.py \
      --model allenai/OLMoE-1B-7B-0924-Instruct \
      --output_dir /content/drive/MyDrive/MoE_LUT_Experiment/outputs/exp2_3stage_matryoshka
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_entropy_switching import (
    _extract_gsm8k_answer,
    _fast_dequant,
    _free_block_expert_weights,
    _load_gsm8k_problems,
    _shannon_entropy,
    ProgressiveRVQLayerState,
)
from scripts.eval_rvq_speculative import _extract_logits
from scripts.finetune_vq_codebook import _collect_layer_io, _differentiable_dequant, _find_moe_blocks
from src.dataset_loader import SimpleMockTokenizer, build_dataloaders
from src.eval_metrics import evaluate_nll
from src.vq_lut_experts import VQCompressedTensor, quantize_tensor_vq_lut
from train import MockMoEForCausalLM, _resolve_model_for_drive_fuse


BPW_STAGE = {1: 2.26, 2: 4.26, 3: 6.26}


class TriStageRVQController:
    """Supports instant switching across Stage 1 (2-bit), Stage 2 (4-bit), and Stage 3 (6-bit)."""

    def __init__(
        self,
        moe_blocks: List[Tuple[str, nn.Module, str]],
        layer_states: List[ProgressiveRVQLayerState],
    ) -> None:
        self.moe_blocks = moe_blocks
        self.layer_states = layer_states
        self.pinned_stage: Optional[int] = None

    @torch.no_grad()
    def pin_stage(self, num_stages: int) -> None:
        if num_stages not in (1, 2, 3):
            raise ValueError(f"num_stages must be 1, 2, or 3, got {num_stages}")
        if self.pinned_stage == num_stages:
            return
        self.unpin()
        self.pinned_stage = num_stages
        for (_, blk, kind), state in zip(self.moe_blocks, self.layer_states):
            w_map = state.materialize(num_stages)
            if kind == "fused_3d":
                for k, v in w_map.items():
                    pname = k.split(".", 1)[1]
                    blk.experts._parameters[pname] = nn.Parameter(v, requires_grad=False)
            else:
                for k, v in w_map.items():
                    parts = k.split(".")
                    ei, attr = int(parts[1]), parts[2]
                    getattr(blk.experts[ei], attr)._parameters["weight"] = nn.Parameter(v, requires_grad=False)

    @torch.no_grad()
    def unpin(self) -> None:
        if self.pinned_stage is None:
            return
        self.pinned_stage = None
        for (_, blk, kind), state in zip(self.moe_blocks, self.layer_states):
            _free_block_expert_weights(blk, kind, state)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _matryoshka_3stage_calibrate_layer(
    mlp_block: nn.Module,
    kind: str,
    layer_io: List[Tuple[torch.Tensor, torch.Tensor]],
    *,
    ft_steps: int = 25,
    lr: float = 3e-3,
    lambda_4bit: float = 0.5,
    lambda_2bit: float = 0.25,
    device: torch.device,
) -> Tuple[ProgressiveRVQLayerState, Dict[str, Any]]:
    """3-Stage Joint Matryoshka calibration (`6-bit + 0.5*4-bit + 0.25*2-bit`) with sequential backward."""
    param_specs: List[Dict[str, Any]] = []
    trainable_params: List[nn.Parameter] = []
    cos_sums = {1: 0.0, 2: 0.0, 3: 0.0}
    cos_cnt = 0
    orig_bytes = 0
    comp_bytes_by_stage = {1: 0, 2: 0, 3: 0}

    def _quantize_one(W: torch.Tensor) -> Dict[str, Any]:
        nonlocal cos_cnt, orig_bytes
        W_dev = W.detach().to(device=device, dtype=torch.float32)
        w_base = W_dev.mean(dim=0, keepdim=True)
        dW = W_dev - w_base
        vq: VQCompressedTensor = quantize_tensor_vq_lut(dW, vec_dim=4, num_stages=3, num_iters=10)

        orig_bytes += W.numel() * 2  # BF16 reference bytes
        base_overhead = w_base.numel() * 2 + vq.row_scales.numel() * 2
        for s in (1, 2, 3):
            cb_bytes = sum(cb.numel() * 2 for cb in vq.codebooks[:s])
            idx_bytes = sum(idx.numel() for idx in vq.indices[:s])
            comp_bytes_by_stage[s] += base_overhead + cb_bytes + idx_bytes

        cbs = [nn.Parameter(cb.to(device=device, dtype=torch.float32)) for cb in vq.codebooks]
        idxs = [idx.to(device=device) for idx in vq.indices]
        scales = nn.Parameter(vq.row_scales.to(device=device, dtype=torch.float32))
        trainable_params.extend(cbs)
        trainable_params.append(scales)

        # Measure 0-shot weight cosine similarity for stages 1, 2, 3
        with torch.no_grad():
            w_flat = W_dev.reshape(-1)
            for s in (1, 2, 3):
                w_hat = _fast_dequant(w_base, vq.orig_shape, cbs[:s], idxs[:s], scales, torch.float32)
                c = F.cosine_similarity(w_flat, w_hat.reshape(-1), dim=0).item()
                cos_sums[s] += c
            cos_cnt += 1

        return {
            "w_base": w_base,
            "orig_shape": vq.orig_shape,
            "codebooks": cbs,
            "indices": idxs,
            "scales": scales,
            "dtype": W.dtype,
        }

    if kind == "fused_3d":
        for pname, param in mlp_block.experts.named_parameters(recurse=False):
            if param.ndim != 3:
                continue
            full_key = f"experts.{pname}"
            if "gate_up" in pname and param.shape[1] % 2 == 0 and param.shape[1] >= param.shape[2]:
                g, u = torch.chunk(param.data, 2, dim=1)
                param_specs.append({"key": full_key, "split": True, "g": _quantize_one(g), "u": _quantize_one(u)})
            else:
                param_specs.append({"key": full_key, "split": False, "q": _quantize_one(param.data)})
    else:
        first_exp = mlp_block.experts[0]
        for attr in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
            sub = getattr(first_exp, attr, None)
            if isinstance(sub, nn.Linear):
                stacked = torch.stack([getattr(e, attr).weight.data for e in mlp_block.experts], dim=0)
                param_specs.append({"attr": attr, "q": _quantize_one(stacked)})

    def _build_override(num_stages: int) -> Dict[str, torch.Tensor]:
        overrides: Dict[str, torch.Tensor] = {}
        if kind == "fused_3d":
            for spec in param_specs:
                if spec["split"]:
                    g, u = spec["g"], spec["u"]
                    g_hat = _differentiable_dequant(
                        g["w_base"], g["orig_shape"], g["codebooks"][:num_stages], g["indices"][:num_stages], g["scales"], g["dtype"]
                    )
                    u_hat = _differentiable_dequant(
                        u["w_base"], u["orig_shape"], u["codebooks"][:num_stages], u["indices"][:num_stages], u["scales"], u["dtype"]
                    )
                    overrides[spec["key"]] = torch.cat([g_hat, u_hat], dim=1)
                else:
                    q = spec["q"]
                    overrides[spec["key"]] = _differentiable_dequant(
                        q["w_base"], q["orig_shape"], q["codebooks"][:num_stages], q["indices"][:num_stages], q["scales"], q["dtype"]
                    )
        else:
            for spec in param_specs:
                q = spec["q"]
                w_hat = _differentiable_dequant(
                    q["w_base"], q["orig_shape"], q["codebooks"][:num_stages], q["indices"][:num_stages], q["scales"], q["dtype"]
                )
                attr = spec["attr"]
                for ei in range(w_hat.shape[0]):
                    overrides[f"experts.{ei}.{attr}.weight"] = w_hat[ei]
        return overrides

    base_params = {k: v for k, v in mlp_block.named_parameters()}
    base_buffers = {k: v for k, v in mlp_block.named_buffers()}

    # 3-Stage sequential backward: exact gradient of (loss6 + 0.5*loss4 + 0.25*loss2) at 1/3 peak VRAM
    if ft_steps > 0 and layer_io:
        opt = torch.optim.Adam(trainable_params, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_steps, eta_min=lr * 0.1)
        n_b = len(layer_io)
        stage_weights = [(3, 1.0), (2, lambda_4bit), (1, lambda_2bit)]
        for step in range(ft_steps):
            x_cpu, y_cpu = layer_io[step % n_b]
            x_b, y_b = x_cpu.to(device), y_cpu.to(device)
            opt.zero_grad()

            for st_num, weight in stage_weights:
                ov = _build_override(st_num)
                out = functional_call(mlp_block, {**base_params, **ov, **base_buffers}, (x_b,))
                y_hat = out[0] if isinstance(out, tuple) else out
                loss = weight * F.mse_loss(y_hat.float(), y_b.float())
                loss.backward()
                del ov, out, y_hat, loss

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()

    def _pack_q(q: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "w_base": q["w_base"].detach().to(device=device, dtype=torch.float16),
            "orig_shape": q["orig_shape"],
            "codebooks": [cb.detach().to(device=device, dtype=torch.float16) for cb in q["codebooks"]],
            "indices": [idx.detach().to(device=device) for idx in q["indices"]],
            "scales": q["scales"].detach().to(device=device, dtype=torch.float16),
            "dtype": q["dtype"],
        }

    packed_specs: List[Dict[str, Any]] = []
    for spec in param_specs:
        if kind == "fused_3d":
            if spec["split"]:
                packed_specs.append({"key": spec["key"], "split": True, "g": _pack_q(spec["g"]), "u": _pack_q(spec["u"])})
            else:
                packed_specs.append({"key": spec["key"], "split": False, "q": _pack_q(spec["q"])})
        else:
            packed_specs.append({"attr": spec["attr"], "q": _pack_q(spec["q"])})

    if device.type == "cuda":
        torch.cuda.empty_cache()

    stats = {
        "orig_bytes": orig_bytes,
        "comp_bytes_by_stage": comp_bytes_by_stage,
        "w_cos_0shot": {s: cos_sums[s] / max(cos_cnt, 1) for s in (1, 2, 3)},
    }
    return ProgressiveRVQLayerState(kind=kind, param_specs=packed_specs, device=device), stats


@torch.no_grad()
def evaluate_tristage_pareto(
    model: nn.Module,
    controller: TriStageRVQController,
    eval_loader: Any,
    base_nll: float,
    bf16_preds: List[torch.Tensor],
    tri_configs: List[Tuple[str, float, float]],
    device: torch.device,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate pure 2/4/6-bit NLL + 3-Tier Entropy-Gated Pareto (2-bit / 4-bit / 6-bit)."""
    model.eval()
    batches = list(eval_loader)

    stage_nlls: Dict[int, List[torch.Tensor]] = {1: [], 2: [], 3: []}
    stage_preds: Dict[int, List[torch.Tensor]] = {1: [], 2: [], 3: []}
    ent_2bit: List[torch.Tensor] = []

    for st in (1, 2, 3):
        controller.pin_stage(st)
        for batch in batches:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            logits = _extract_logits(model(input_ids=input_ids))
            shift_l = logits[:, :-1, :].contiguous()
            shift_y = labels[:, 1:].contiguous()
            mask = shift_y != -100
            if not mask.any():
                continue
            flat_l = shift_l[mask]
            flat_y = shift_y[mask]
            stage_nlls[st].append(F.cross_entropy(flat_l.float(), flat_y, reduction="none").cpu())
            stage_preds[st].append(flat_l.argmax(dim=-1).cpu())
            if st == 1:
                ent_2bit.append(_shannon_entropy(flat_l).cpu())
        controller.unpin()

    H = torch.cat(ent_2bit)
    nll1 = torch.cat(stage_nlls[1])
    nll2 = torch.cat(stage_nlls[2])
    nll3 = torch.cat(stage_nlls[3])
    p1 = torch.cat(stage_preds[1])
    p2 = torch.cat(stage_preds[2])
    p3 = torch.cat(stage_preds[3])
    p_bf16 = torch.cat(bf16_preds)

    pure_summary: Dict[str, Any] = {}
    for st, nll_v, p_v in [(1, nll1, p1), (2, nll2, p2), (3, nll3, p3)]:
        mean_nll = float(nll_v.mean().item())
        pure_summary[f"stage{st}_{st*2}bit"] = {
            "bpw": BPW_STAGE[st],
            "nll": round(mean_nll, 4),
            "delta_nll": round(mean_nll - base_nll, 4),
            "recovery_pct": round(100.0 * base_nll / max(mean_nll, 1e-6), 2),
            "top1_agree_with_bf16_pct": round(float((p_v == p_bf16).float().mean().item()) * 100.0, 2),
            "top1_agree_with_6bit_pct": round(float((p_v == p3).float().mean().item()) * 100.0, 2),
        }

    pareto_rows: List[Dict[str, Any]] = []
    for name, tau_low, tau_high in tri_configs:
        m1 = H <= tau_low
        m2 = (H > tau_low) & (H <= tau_high)
        m3 = H > tau_high

        f1 = float(m1.float().mean().item())
        f2 = float(m2.float().mean().item())
        f3 = float(m3.float().mean().item())

        mixed_nll = float(torch.where(m1, nll1, torch.where(m2, nll2, nll3)).mean().item())
        mixed_p = torch.where(m1, p1, torch.where(m2, p2, p3))
        agree_bf16 = float((mixed_p == p_bf16).float().mean().item()) * 100.0
        agree_6bit = float((mixed_p == p3).float().mean().item()) * 100.0

        eff_bpw = f1 * BPW_STAGE[1] + f2 * BPW_STAGE[2] + f3 * BPW_STAGE[3]
        hbm_saved_vs_6bit = (1.0 - eff_bpw / BPW_STAGE[3]) * 100.0
        hbm_saved_vs_bf16 = (1.0 - eff_bpw / 16.0) * 100.0

        pareto_rows.append({
            "mode": name,
            "tau_low": tau_low,
            "tau_high": tau_high,
            "pct_2bit": round(f1 * 100.0, 1),
            "pct_4bit": round(f2 * 100.0, 1),
            "pct_6bit": round(f3 * 100.0, 1),
            "eff_bpw_progressive": round(eff_bpw, 3),
            "hbm_saved_vs_6bit_pct": round(hbm_saved_vs_6bit, 1),
            "hbm_saved_vs_bf16_pct": round(hbm_saved_vs_bf16, 1),
            "nll": round(mixed_nll, 4),
            "recovery_pct": round(100.0 * base_nll / max(mixed_nll, 1e-6), 2),
            "top1_agree_bf16_pct": round(agree_bf16, 2),
            "top1_agree_6bit_pct": round(agree_6bit, 2),
        })

    return pure_summary, pareto_rows


@torch.no_grad()
def evaluate_gsm8k_tristage(
    model: nn.Module,
    controller: TriStageRVQController,
    tokenizer: Any,
    problems: List[Dict[str, str]],
    *,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Evaluate GSM8K accuracy ladder across Stage 3 (6-bit), Stage 2 (4-bit), and Stage 1 (2-bit)."""
    model.eval()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0

    rows: List[Dict[str, Any]] = []
    for st in (3, 2, 1):
        t0 = time.perf_counter()
        controller.pin_stage(st)
        all_texts: List[str] = []

        for start in range(0, len(problems), batch_size):
            batch_probs = problems[start : start + batch_size]
            encoded = [
                tokenizer(p["prompt"], truncation=True, max_length=320, return_tensors="pt")["input_ids"][0]
                for p in batch_probs
            ]
            B = len(encoded)
            max_len = max(t.numel() for t in encoded)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
            for i, t in enumerate(encoded):
                L = t.numel()
                input_ids[i, max_len - L :] = t.to(device)
                attn_mask[i, max_len - L :] = 1

            finished = torch.zeros(B, dtype=torch.bool, device=device)
            gen_ids: List[List[int]] = [[] for _ in range(B)]

            for _ in range(max_new_tokens):
                if finished.all():
                    break
                logits = _extract_logits(model(input_ids=input_ids, attention_mask=attn_mask))[:, -1, :]
                next_tok = logits.argmax(dim=-1)
                next_tok_w = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
                for i in range(B):
                    if not finished[i]:
                        tid = int(next_tok[i].item())
                        gen_ids[i].append(tid)
                        if eos_id is not None and tid == eos_id:
                            finished[i] = True
                input_ids = torch.cat([input_ids, next_tok_w.unsqueeze(1)], dim=1)
                attn_mask = torch.cat([attn_mask, (~finished).long().unsqueeze(1)], dim=1)

            for i in range(B):
                txt = tokenizer.decode(gen_ids[i], skip_special_tokens=True) if hasattr(tokenizer, "decode") else ""
                all_texts.append(txt.strip())

        controller.unpin()
        preds = [_extract_gsm8k_answer(t) for t in all_texts]
        correct = sum(1 for pred, p in zip(preds, problems) if pred is not None and pred == p["gold"])
        acc = 100.0 * correct / max(len(problems), 1)
        row = {
            "stage": f"stage{st}_{st*2}bit",
            "bpw": BPW_STAGE[st],
            "num_problems": len(problems),
            "gsm8k_correct": correct,
            "gsm8k_accuracy_pct": round(acc, 2),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        print(
            f"  [GSM8K | {row['stage']:12s}] BPW={row['bpw']:.2f} | "
            f"Acc={row['gsm8k_accuracy_pct']:5.1f}% ({correct}/{len(problems)}) | {row['elapsed_sec']}s"
        )
    return rows


def run_3stage_matryoshka_experiment(
    model_name: str,
    config_path: str,
    output_dir: str,
    *,
    ft_steps: int = 25,
    calib_batches: int = 12,
    num_gsm8k: int = 24,
    gsm8k_max_new_tokens: int = 220,
    gsm8k_batch_size: int = 12,
    use_mock: bool = False,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    t_start = time.perf_counter()

    if use_mock:
        config.setdefault("datasets", {})["use_mock_data"] = True
        config["datasets"]["task_a"]["max_train_samples"] = 8
        config["datasets"]["task_a"]["max_eval_samples"] = 8
        config["datasets"]["task_a"]["max_seq_length"] = 64
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(vocab_size=260, d_model=32, d_ff=48, num_layers=2, num_experts=16, top_k=2)
        device = torch.device("cpu")
        ft_steps = 4
        calib_batches = 2
        num_gsm8k = 4
        gsm8k_max_new_tokens = 12
        gsm8k_batch_size = 2
        tri_configs = [
            ("pure_6bit", -1.0, -1.0),
            ("tri_balanced", 2.0, 4.5),
            ("pure_4bit", -1.0, 1e9),
            ("pure_2bit", 1e9, 1e9),
        ]
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config["datasets"]["task_a"]["max_eval_samples"] = 100
        resolved = _resolve_model_for_drive_fuse(model_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"[Exp2-3Stage] Loading {resolved} in BF16 onto {device}...")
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
        tri_configs = [
            ("pure_6bit", -1.0, -1.0),
            ("tri_ultra_high (0.05/0.35)", 0.05, 0.35),
            ("tri_balanced (0.15/0.70)", 0.15, 0.70),
            ("tri_fast_skim (0.35/1.20)", 0.35, 1.20),
            ("pure_4bit", -1.0, 1e9),
            ("pure_2bit", 1e9, 1e9),
        ]

    train_loader, eval_loader, _, _ = build_dataloaders(
        task="task_a", tokenizer=tokenizer, config=config, train_batch_size=4, eval_batch_size=4, seed=42
    )

    # Collect original BF16 NLL + exact Top-1 predictions for BF16 parity check
    model.eval()
    bf16_preds: List[torch.Tensor] = []
    bf16_nlls: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            logits = _extract_logits(model(input_ids=input_ids))
            shift_l = logits[:, :-1, :].contiguous()
            shift_y = labels[:, 1:].contiguous()
            mask = shift_y != -100
            if mask.any():
                bf16_nlls.append(F.cross_entropy(shift_l[mask].float(), shift_y[mask], reduction="none").cpu())
                bf16_preds.append(shift_l[mask].argmax(dim=-1).cpu())
    base_nll = float(torch.cat(bf16_nlls).mean().item())
    print(f"[Exp2-3Stage] Original BF16 Task-A NLL = {base_nll:.4f}")

    moe_blocks = _find_moe_blocks(model)
    print(f"[Exp2-3Stage] Collecting calibration I/O for {len(moe_blocks)} MoE layers...")
    layer_ios = _collect_layer_io(model, moe_blocks, train_loader, device, max_batches=calib_batches)

    print(f"[Exp2-3Stage] Running 3-Stage Joint Matryoshka Calibration (2/4/6-bit, {ft_steps} steps/layer)...")
    t_cal = time.perf_counter()
    layer_states: List[ProgressiveRVQLayerState] = []
    tot_orig_b = 0
    tot_comp_b = {1: 0, 2: 0, 3: 0}
    cos_accum = {1: 0.0, 2: 0.0, 3: 0.0}

    for idx, (_, blk, kind) in enumerate(moe_blocks):
        st, lstats = _matryoshka_3stage_calibrate_layer(
            blk, kind, layer_ios[idx], ft_steps=ft_steps, lr=3e-3, device=device
        )
        _free_block_expert_weights(blk, kind, st)
        layer_states.append(st)
        tot_orig_b += lstats["orig_bytes"]
        for s in (1, 2, 3):
            tot_comp_b[s] += lstats["comp_bytes_by_stage"][s]
            cos_accum[s] += lstats["w_cos_0shot"][s]
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if idx % 4 == 0 or idx == len(moe_blocks) - 1:
            print(f"  [L{idx:02d}] 3-Stage 2/4/6-bit packed ({time.perf_counter() - t_cal:.1f}s)")

    del layer_ios
    n_layers = len(moe_blocks)
    storage_summary = {
        "orig_bf16_experts_mb": round(tot_orig_b / (1024 ** 2), 1),
        "stage1_2bit_mb": round(tot_comp_b[1] / (1024 ** 2), 1),
        "stage2_4bit_mb": round(tot_comp_b[2] / (1024 ** 2), 1),
        "stage3_6bit_mb": round(tot_comp_b[3] / (1024 ** 2), 1),
        "separate_3models_total_mb": round((tot_comp_b[1] + tot_comp_b[2] + tot_comp_b[3]) / (1024 ** 2), 1),
        "progressive_savings_vs_3separate_x": round(
            (tot_comp_b[1] + tot_comp_b[2] + tot_comp_b[3]) / max(tot_comp_b[3], 1), 2
        ),
        "w_cos_0shot_2bit": round(cos_accum[1] / n_layers, 4),
        "w_cos_0shot_4bit": round(cos_accum[2] / n_layers, 4),
        "w_cos_0shot_6bit": round(cos_accum[3] / n_layers, 4),
    }
    print(
        f"\n[Exp2-3Stage] Storage & 0-shot Weight Fidelity:\n"
        f"  BF16={storage_summary['orig_bf16_experts_mb']} MB | "
        f"2-bit={storage_summary['stage1_2bit_mb']} MB (cos={storage_summary['w_cos_0shot_2bit']}) | "
        f"4-bit={storage_summary['stage2_4bit_mb']} MB (cos={storage_summary['w_cos_0shot_4bit']}) | "
        f"6-bit={storage_summary['stage3_6bit_mb']} MB (cos={storage_summary['w_cos_0shot_6bit']}) | "
        f"All-in-1 saves {storage_summary['progressive_savings_vs_3separate_x']}x vs 3 separate models!"
    )

    controller = TriStageRVQController(moe_blocks, layer_states)
    if device.type == "cuda":
        vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
        print(f"[Exp2-3Stage] Compressed 3-Stage Resident GPU VRAM = {vram_gb:.2f} GB")

    print("\n[Exp2-3Stage] Evaluating Pure 2/4/6-bit & 3-Tier Entropy-Gated Pareto (Task A)...")
    pure_summary, pareto_rows = evaluate_tristage_pareto(
        model, controller, eval_loader, base_nll, bf16_preds, tri_configs, device
    )
    for k, v in pure_summary.items():
        print(
            f"  [Pure | {k:12s}] BPW={v['bpw']:.2f} | NLL={v['nll']:.4f} "
            f"(Δ={v['delta_nll']:+.4f}, Recovery={v['recovery_pct']:5.1f}%) | "
            f"Top1AgreeBF16={v['top1_agree_with_bf16_pct']:5.1f}%"
        )
    print("\n  --- 3-Tier Dynamic Entropy-Gated Pareto (2-bit / 4-bit / 6-bit) ---")
    for r in pareto_rows:
        print(
            f"  [Tri  | {r['mode']:26s}] 2b/4b/6b={r['pct_2bit']:4.1f}%/{r['pct_4bit']:4.1f}%/{r['pct_6bit']:4.1f}% | "
            f"EffBPW={r['eff_bpw_progressive']:.2f} (Saved vs 6b: {r['hbm_saved_vs_6bit_pct']:4.1f}%) | "
            f"NLL={r['nll']:.4f} ({r['recovery_pct']:5.1f}%) | AgreeBF16={r['top1_agree_bf16_pct']:5.1f}%"
        )

    print(f"\n[Exp2-3Stage] Evaluating GSM8K CoT Accuracy Ladder ({num_gsm8k} problems, max_new={gsm8k_max_new_tokens})...")
    problems = _load_gsm8k_problems(num_gsm8k, tokenizer, use_mock=use_mock)
    gsm8k_rows = evaluate_gsm8k_tristage(
        model, controller, tokenizer, problems,
        max_new_tokens=gsm8k_max_new_tokens, batch_size=gsm8k_batch_size, device=device,
    )

    report = {
        "experiment": "Exp2_3Stage_Matryoshka_Progressive_RVQ_LUT",
        "model_name": "MockMoEForCausalLM" if use_mock else model_name,
        "base_bf16_task_a_nll": round(base_nll, 4),
        "storage_and_fidelity": storage_summary,
        "pure_stage_task_a": pure_summary,
        "tristage_entropy_pareto": pareto_rows,
        "gsm8k_accuracy_ladder": gsm8k_rows,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
    }

    out_json = os.path.join(output_dir, "exp2_3stage_matryoshka_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Experiment 2 results saved -> {out_json} (Total: {report['total_elapsed_sec']}s)")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 2: 3-Stage Matryoshka Progressive RVQ-LUT (2/4/6-bit)")
    parser.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    parser.add_argument("--config", type=str, default="configs/exp_config.yaml")
    parser.add_argument("--output_dir", type=str, default="./outputs/exp2_3stage_matryoshka")
    parser.add_argument("--ft_steps", type=int, default=25)
    parser.add_argument("--calib_batches", type=int, default=12)
    parser.add_argument("--num_gsm8k", type=int, default=24)
    parser.add_argument("--gsm8k_max_new_tokens", type=int, default=220)
    parser.add_argument("--gsm8k_batch_size", type=int, default=12)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_3stage_matryoshka_experiment(
        model_name=args.model,
        config_path=args.config,
        output_dir=args.output_dir,
        ft_steps=args.ft_steps,
        calib_batches=args.calib_batches,
        num_gsm8k=args.num_gsm8k,
        gsm8k_max_new_tokens=args.gsm8k_max_new_tokens,
        gsm8k_batch_size=args.gsm8k_batch_size,
        use_mock=args.mock,
    )
