"""
Self-Speculative Decoding Verification for Progressive (Matryoshka) 2-Stage RVQ-LUT.

Validates zero-extra-memory, instant precision switching on a SINGLE weight set:
  - Draft (`num_stages=1`): 2-bit coarse layer `W_base + C1[idx1] * s` (optional Top-4 experts!)
  - Verify (`num_stages=2`): 4-bit full layer `W_base + (C1[idx1] + C2[idx2]) * s` (Top-8 experts)

Uses Joint Matryoshka Block Distillation (`MSE_4bit + 0.5 * MSE_2bit`) so ONE shared
`(C1, idx1)` serves both Draft and Verify with 0 extra storage bytes.

Measures on real OLMoE-1B-7B (or CPU Mock):
1. Joint 4-bit Target NLL & 2-bit Draft NLL
2. Exact Greedy Token Acceptance Rate (alpha) for:
   - Mode A: `2-bit + Top-8` Draft -> `4-bit + Top-8` Verify (2.0x less expert HBM read)
   - Mode B: `2-bit + Top-4` Draft -> `4-bit + Top-8` Verify (4.0x less expert HBM read)
3. Mean Tokens Produced per Verify Step (gamma=4 -> max 5.0 tokens/step)
4. HBM-Bound Theoretical Net Speedup

Usage:
  # Local CPU mock sanity test
  python scripts/eval_rvq_speculative.py --mock --output_dir ./outputs/spec_mock

  # Colab L4 verification on OLMoE-1B-7B
  python scripts/eval_rvq_speculative.py \
      --model allenai/OLMoE-1B-7B-0924-Instruct \
      --output_dir /content/drive/MyDrive/MoE_LUT_Experiment/outputs/spec_olmoe
"""

from __future__ import annotations

import argparse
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

from scripts.finetune_vq_codebook import _collect_layer_io, _differentiable_dequant, _find_moe_blocks
from src.dataset_loader import SimpleMockTokenizer, build_dataloaders
from src.eval_metrics import evaluate_nll
from src.moe_lut import MoELUTWrapper
from src.vq_lut_experts import VQCompressedTensor, quantize_tensor_vq_lut
from train import MockMoEForCausalLM, _resolve_model_for_drive_fuse


def _extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, dict):
        return out["logits"]
    if hasattr(out, "logits"):
        return out.logits
    return out[0]


def _matryoshka_finetune_layer(
    mlp_block: nn.Module,
    kind: str,
    layer_io: List[Tuple[torch.Tensor, torch.Tensor]],
    *,
    ft_steps: int = 25,
    lr: float = 3e-3,
    lambda_2bit: float = 0.5,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Jointly optimize shared `(C1, C2, scales)` with frozen `(idx1, idx2)` so BOTH
    1-stage (2-bit) and 2-stage (4-bit) outputs match the unmodified BF16 block.

    Returns `(weights_2bit_cpu, weights_4bit_cpu, stats)` for instant zero-copy switching.
    """
    param_specs: List[Dict[str, Any]] = []
    trainable_params: List[nn.Parameter] = []

    def _quantize_one(W: torch.Tensor) -> Dict[str, Any]:
        W_dev = W.detach().to(device=device, dtype=torch.float32)
        w_base = W_dev.mean(dim=0, keepdim=True)
        dW = W_dev - w_base
        vq: VQCompressedTensor = quantize_tensor_vq_lut(dW, vec_dim=4, num_stages=2, num_iters=10)

        cbs = [nn.Parameter(cb.to(device=device, dtype=torch.float32)) for cb in vq.codebooks]
        idxs = [idx.to(device=device) for idx in vq.indices]
        scales = nn.Parameter(vq.row_scales.to(device=device, dtype=torch.float32))
        trainable_params.extend(cbs)
        trainable_params.append(scales)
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

    # Joint Matryoshka optimization: sequential backward for 4-bit then 2-bit
    # (mathematically identical gradient to `(loss4 + lambda_2bit * loss2).backward()`,
    # but cuts peak autograd VRAM in half so it never OOMs on L4 22GB!)
    if ft_steps > 0 and layer_io:
        opt = torch.optim.Adam(trainable_params, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_steps, eta_min=lr * 0.1)
        n_b = len(layer_io)
        for step in range(ft_steps):
            x_cpu, y_cpu = layer_io[step % n_b]
            x_b, y_b = x_cpu.to(device), y_cpu.to(device)
            opt.zero_grad()

            ov4 = _build_override(2)
            out4 = functional_call(mlp_block, {**base_params, **ov4, **base_buffers}, (x_b,))
            y4 = out4[0] if isinstance(out4, tuple) else out4
            loss4 = F.mse_loss(y4.float(), y_b.float())
            loss4.backward()
            del ov4, out4, y4, loss4

            ov2 = _build_override(1)
            out2 = functional_call(mlp_block, {**base_params, **ov2, **base_buffers}, (x_b,))
            y2 = out2[0] if isinstance(out2, tuple) else out2
            loss2 = lambda_2bit * F.mse_loss(y2.float(), y_b.float())
            loss2.backward()
            del ov2, out2, y2, loss2

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()

    # Quantize codebooks & scales to fp16 and materialize both 2-bit and 4-bit views
    with torch.no_grad():
        for p in trainable_params:
            p.copy_(p.to(dtype=torch.float16).to(dtype=torch.float32))
        ov2_final = {k: v.detach().cpu() for k, v in _build_override(1).items()}
        ov4_final = {k: v.detach().cpu() for k, v in _build_override(2).items()}
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return ov2_final, ov4_final, {"ft_steps": ft_steps}


class _TopKOverrideContext:
    """Temporarily restrict active experts per token (e.g., Top-8 -> Top-4) during Draft."""

    def __init__(self, model: nn.Module, draft_top_k: Optional[int]) -> None:
        self.model = model
        self.draft_top_k = draft_top_k
        self.handles: List[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self) -> "_TopKOverrideContext":
        if self.draft_top_k is None:
            return self
        targets = MoELUTWrapper._discover_routers(self.model)
        k_keep = int(self.draft_top_k)

        for t in targets:
            def _make_hook(k_limit: int):
                def _hook(_m, _inp, out):
                    if isinstance(out, tuple):
                        out_list = list(out)
                        idx_pos, w_pos = None, None
                        for i, item in enumerate(out_list):
                            if isinstance(item, torch.Tensor) and item.dtype in (torch.int32, torch.int64, torch.long):
                                idx_pos = i
                                break
                        if idx_pos is not None:
                            for i, item in enumerate(out_list):
                                if i != idx_pos and isinstance(item, torch.Tensor) and item.is_floating_point() and item.shape == out_list[idx_pos].shape:
                                    w_pos = i
                                    break
                        if w_pos is not None and out_list[w_pos].shape[-1] > k_limit:
                            w = out_list[w_pos].clone()
                            # Keep top-k_limit weights, zero out the rest (simulating Top-k_limit dispatch)
                            _, top_pos = torch.topk(w, k=k_limit, dim=-1)
                            mask = torch.zeros_like(w)
                            mask.scatter_(-1, top_pos, 1.0)
                            w_pruned = w * mask
                            # Preserve total routing mass so activation scale stays intact
                            orig_sum = w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                            new_sum = w_pruned.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                            out_list[w_pos] = w_pruned * (orig_sum / new_sum)
                            return tuple(out_list)
                    return out
                return _hook
            self.handles.append(t.module.register_forward_hook(_make_hook(k_keep)))
        return self

    def __exit__(self, *args: Any) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.no_grad()
def _load_stage_weights(
    moe_blocks: List[Tuple[str, nn.Module, str]],
    stage_weights: List[Dict[str, torch.Tensor]],
) -> None:
    for (_, blk, _), w_map in zip(moe_blocks, stage_weights):
        pdict = dict(blk.named_parameters())
        for k, v in w_map.items():
            pdict[k].data.copy_(v.to(device=pdict[k].device, dtype=pdict[k].dtype))


@torch.no_grad()
def evaluate_speculative_acceptance(
    model: nn.Module,
    moe_blocks: List[Tuple[str, nn.Module, str]],
    weights_2bit: List[Dict[str, torch.Tensor]],
    weights_4bit: List[Dict[str, torch.Tensor]],
    prompts: List[torch.Tensor],
    *,
    gamma: int = 4,
    num_steps: int = 4,
    draft_top_k: Optional[int] = None,
    expert_hbm_ratio: float = 0.5,
    device: torch.device,
) -> Dict[str, Any]:
    """Exact greedy self-speculative decoding simulation.

    Each step:
      1. Draft (`2-bit`, optional `draft_top_k`) autoregressively proposes `gamma` tokens.
      2. Verify (`4-bit`, full `Top-8`) evaluates all `gamma + 1` positions in ONE batched forward.
      3. Count exact consecutive accepted prefix `m in [0..gamma]`; append `m` accepted tokens +
         1 target correction/bonus token (total `m + 1` tokens guaranteed 100% identical to 4-bit!).
    """
    model.eval()
    total_drafted = 0
    total_accepted = 0
    total_tokens_emitted = 0
    total_verify_steps = 0

    # To avoid copying weights back and forth per token in Python, we run all prompts in a
    # synchronized round-robin: Draft all prompts for gamma tokens -> switch to 4-bit -> Verify all!
    active_seqs = [p.to(device) for p in prompts]

    for _ in range(num_steps):
        # --- Phase 1: Switch to 2-bit Draft (0 extra VRAM, instant stage=1 switch) ---
        _load_stage_weights(moe_blocks, weights_2bit)
        drafted_tokens_per_prompt: List[List[int]] = [[] for _ in active_seqs]

        with _TopKOverrideContext(model, draft_top_k=draft_top_k):
            for pi, seq in enumerate(active_seqs):
                cur = seq
                for _g in range(gamma):
                    logits = _extract_logits(model(input_ids=cur))
                    next_tok = int(logits[0, -1, :].argmax(dim=-1).item())
                    drafted_tokens_per_prompt[pi].append(next_tok)
                    cur = torch.cat([cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1)

        # --- Phase 2: Switch to 4-bit Target (stage=2) & Verify all gamma+1 positions in 1 pass ---
        _load_stage_weights(moe_blocks, weights_4bit)
        for pi, seq in enumerate(active_seqs):
            draft_toks = drafted_tokens_per_prompt[pi]
            draft_t = torch.tensor([draft_toks], dtype=torch.long, device=device)
            candidate = torch.cat([seq, draft_t], dim=1)  # len = L + gamma
            logits = _extract_logits(model(input_ids=candidate))  # (1, L + gamma, V)

            L = seq.shape[1]
            # Target predictions at positions L-1, L, ..., L+gamma-1
            target_preds = logits[0, L - 1 : L + gamma, :].argmax(dim=-1).tolist()

            accepted = 0
            for j in range(gamma):
                if target_preds[j] == draft_toks[j]:
                    accepted += 1
                else:
                    break

            # Append `accepted` matched draft tokens + 1 target token (correction or bonus)
            new_toks = draft_toks[:accepted] + [target_preds[accepted]]
            active_seqs[pi] = torch.cat(
                [seq, torch.tensor([new_toks], dtype=torch.long, device=device)], dim=1
            )

            total_drafted += gamma
            total_accepted += accepted
            total_tokens_emitted += accepted + 1
            total_verify_steps += 1

    alpha = total_accepted / max(total_drafted, 1)
    mean_emitted = total_tokens_emitted / max(total_verify_steps, 1)

    # Effective HBM-bound cost of 1 draft step relative to 1 verify step:
    # ~85% of MoE Decode HBM reads are expert weights, ~15% are attention/KV/embeddings
    c_eff = 0.85 * expert_hbm_ratio + 0.15
    theoretical_speedup = mean_emitted / (gamma * c_eff + 1.0)

    return {
        "gamma": gamma,
        "draft_top_k": draft_top_k,
        "total_draft_tokens": total_drafted,
        "total_accepted_tokens": total_accepted,
        "acceptance_rate": round(alpha, 4),
        "mean_tokens_per_step": round(mean_emitted, 3),
        "effective_draft_cost_ratio": round(c_eff, 3),
        "theoretical_hbm_speedup": round(theoretical_speedup, 3),
    }


def run_speculative_verification(
    model_name: str,
    config_path: str,
    output_dir: str,
    *,
    ft_steps: int = 25,
    calib_batches: int = 12,
    num_prompts: int = 16,
    gamma: int = 4,
    num_steps: int = 4,
    use_mock: bool = False,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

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
        num_prompts = 3
        num_steps = 2
        draft_k_alt = 1
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config["datasets"]["task_a"]["max_eval_samples"] = 100
        resolved = _resolve_model_for_drive_fuse(model_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"[RVQ-Spec] Loading {resolved} in BF16 onto {device}...")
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
        draft_k_alt = 4

    train_loader, eval_loader, _, eval_raw = build_dataloaders(
        task="task_a", tokenizer=tokenizer, config=config, train_batch_size=4, eval_batch_size=4, seed=42
    )

    base_nll = float(evaluate_nll(model, eval_loader, device)["nll"])
    print(f"[RVQ-Spec] Original BF16 NLL = {base_nll:.4f}")

    moe_blocks = _find_moe_blocks(model)
    print(f"[RVQ-Spec] Collecting calibration I/O for {len(moe_blocks)} MoE layers...")
    layer_ios = _collect_layer_io(model, moe_blocks, train_loader, device, max_batches=calib_batches)

    # Joint Matryoshka RVQ-LUT codebook calibration (ONE shared idx1 + C1 for both 2-bit and 4-bit!)
    t0 = time.perf_counter()
    weights_2bit: List[Dict[str, torch.Tensor]] = []
    weights_4bit: List[Dict[str, torch.Tensor]] = []
    print(f"[RVQ-Spec] Running Joint Matryoshka Codebook Calibration ({ft_steps} steps/layer)...")
    for idx, (_, blk, kind) in enumerate(moe_blocks):
        w2, w4, _ = _matryoshka_finetune_layer(
            blk, kind, layer_ios[idx], ft_steps=ft_steps, lr=3e-3, lambda_2bit=0.5, device=device
        )
        weights_2bit.append(w2)
        weights_4bit.append(w4)
        if idx % 4 == 0 or idx == len(moe_blocks) - 1:
            print(f"  [L{idx:02d}] Joint 2-bit + 4-bit calibration done ({time.perf_counter() - t0:.1f}s)")

    # Verify NLL of both views from the SINGLE Matryoshka weight set
    _load_stage_weights(moe_blocks, weights_4bit)
    nll_4bit = float(evaluate_nll(model, eval_loader, device)["nll"])
    _load_stage_weights(moe_blocks, weights_2bit)
    nll_2bit = float(evaluate_nll(model, eval_loader, device)["nll"])
    print(
        f"[RVQ-Spec] Joint Matryoshka NLLs -> 4-bit Target: {nll_4bit:.4f} (Recovery {100*base_nll/nll_4bit:.1f}%) | "
        f"2-bit Draft: {nll_2bit:.4f} (Recovery {100*base_nll/nll_2bit:.1f}%)"
    )

    # Build tokenized prompts for exact greedy speculative acceptance evaluation
    prompt_tensors: List[torch.Tensor] = []
    for ex in eval_raw[:num_prompts]:
        enc = tokenizer(ex.prompt, truncation=True, max_length=256, return_tensors="pt")
        prompt_tensors.append(enc["input_ids"])

    print(f"\n[RVQ-Spec] Evaluating Mode A: 2-bit Top-Full Draft -> 4-bit Top-Full Verify (gamma={gamma})...")
    mode_a = evaluate_speculative_acceptance(
        model, moe_blocks, weights_2bit, weights_4bit, prompt_tensors,
        gamma=gamma, num_steps=num_steps, draft_top_k=None, expert_hbm_ratio=0.5, device=device
    )
    print(
        f"  ✅ Mode A (2-bit Full): Acceptance={mode_a['acceptance_rate']*100:.1f}% | "
        f"Tokens/Step={mode_a['mean_tokens_per_step']:.2f}/{gamma+1} | "
        f"Theoretical HBM Speedup={mode_a['theoretical_hbm_speedup']:.2f}x"
    )

    print(f"\n[RVQ-Spec] Evaluating Mode B: 2-bit Top-{draft_k_alt} Draft -> 4-bit Top-Full Verify (gamma={gamma})...")
    mode_b = evaluate_speculative_acceptance(
        model, moe_blocks, weights_2bit, weights_4bit, prompt_tensors,
        gamma=gamma, num_steps=num_steps, draft_top_k=draft_k_alt, expert_hbm_ratio=0.25, device=device
    )
    print(
        f"  ✅ Mode B (2-bit Top-{draft_k_alt}): Acceptance={mode_b['acceptance_rate']*100:.1f}% | "
        f"Tokens/Step={mode_b['mean_tokens_per_step']:.2f}/{gamma+1} | "
        f"Theoretical HBM Speedup={mode_b['theoretical_hbm_speedup']:.2f}x"
    )

    report = {
        "model_name": "MockMoEForCausalLM" if use_mock else model_name,
        "base_bf16_nll": round(base_nll, 4),
        "joint_4bit_target_nll": round(nll_4bit, 4),
        "joint_4bit_recovery_pct": round(100.0 * base_nll / max(nll_4bit, 1e-6), 2),
        "joint_2bit_draft_nll": round(nll_2bit, 4),
        "joint_2bit_recovery_pct": round(100.0 * base_nll / max(nll_2bit, 1e-6), 2),
        "mode_a_2bit_full": mode_a,
        "mode_b_2bit_pruned_topk": mode_b,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    out_path = os.path.join(output_dir, "rvq_speculative_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Self-Speculative Decoding verification saved -> {out_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify Progressive RVQ-LUT Self-Speculative Decoding")
    parser.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    parser.add_argument("--config", type=str, default="configs/exp_config.yaml")
    parser.add_argument("--output_dir", type=str, default="./outputs/spec_olmoe")
    parser.add_argument("--ft_steps", type=int, default=25)
    parser.add_argument("--calib_batches", type=int, default=12)
    parser.add_argument("--num_prompts", type=int, default=16)
    parser.add_argument("--gamma", type=int, default=4)
    parser.add_argument("--num_steps", type=int, default=4)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_speculative_verification(
        model_name=args.model,
        config_path=args.config,
        output_dir=args.output_dir,
        ft_steps=args.ft_steps,
        calib_batches=args.calib_batches,
        num_prompts=args.num_prompts,
        gamma=args.gamma,
        num_steps=args.num_steps,
        use_mock=args.mock,
    )
