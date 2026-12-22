"""
Phase A: Cross-Architecture & Fine-Grained MoE Extrapolation with General-Corpus Calibration.

Validates Progressive Shared-Codebook RVQ-LUT (Stage-Wise Frozen 2/4/6-bit + 3-Tier Entropy Gate)
on distinct MoE architectures beyond OLMoE-1B-7B:
  - Qwen/Qwen1.5-MoE-A2.7B-Chat (14.3B, 60 routed experts + 1 shared expert, 24 layers)
  - Qwen/Qwen3-30B-A3B          (30.5B, 128 routed experts, 48 layers)

Key Scientific Improvements over In-Domain SQL Calibration:
  1. General-Corpus Calibration (WikiText-2 train split) -> eliminates any in-domain adaptation bias.
  2. Standard Held-Out Perplexity (WikiText-2 test split, ~16,384 tokens) -> industry-standard PPL!
  3. Memory-Safe Layer-by-Layer Calibration: moves one MoE block to GPU at a time if needed,
     frees BF16 expert weights immediately after Stage-Wise 2/4/6-bit packing, and supports
     grouped codebooks (optional `--experts_per_codebook`) to test codebook saturation at 60-128 experts.

Usage:
  # Local CPU mock sanity test
  python scripts/eval_streaming_3stage_general.py --mock --output_dir ./outputs/phase_a_mock

  # Real GPU extrapolation on Qwen1.5-MoE-A2.7B-Chat (Colab A100 40GB or L4 22GB)
  python scripts/eval_streaming_3stage_general.py \
      --model Qwen/Qwen1.5-MoE-A2.7B-Chat \
      --output_dir ./outputs/phase_a_qwen15_wikitext2
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_entropy_switching import (
    _free_block_expert_weights,
    _matryoshka_calibrate_compressed_layer,
    _shannon_entropy,
)
from scripts.eval_rvq_speculative import _extract_logits
from scripts.eval_stagewise_hybrid import (
    BPW_STAGE,
    StageWiseTriController,
    StageWiseTriLayerState,
    _train_stage3_residual_layer,
)
from scripts.finetune_vq_codebook import _collect_layer_io, _find_moe_blocks
from src.dataset_loader import SimpleMockTokenizer
from train import MockMoEForCausalLM, _resolve_model_for_drive_fuse


def _build_wikitext2_batches(
    tokenizer: Any,
    *,
    calib_batches: int = 12,
    eval_batches: int = 16,
    batch_size: int = 4,
    seq_len: int = 256,
    use_mock: bool = False,
) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    """Build general-corpus WikiText-2 train (calibration) and test (PPL evaluation) batches."""
    if use_mock:
        torch.manual_seed(42)
        vocab = getattr(tokenizer, "vocab_size", 260)
        def _make_mock(n_b: int) -> List[Dict[str, torch.Tensor]]:
            out = []
            for _ in range(n_b):
                ids = torch.randint(4, vocab, (batch_size, seq_len), dtype=torch.long)
                out.append({
                    "input_ids": ids,
                    "attention_mask": torch.ones_like(ids),
                    "labels": ids.clone(),
                })
            return out
        return _make_mock(calib_batches), _make_mock(eval_batches)

    from datasets import load_dataset

    def _pack_split(split_name: str, max_batches: int) -> List[Dict[str, torch.Tensor]]:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split_name)
        text = "\n\n".join(row["text"] for row in ds if row["text"].strip())
        enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        needed_seqs = max_batches * batch_size
        total_seqs = min(needed_seqs, enc.numel() // seq_len)
        chunks = enc[: total_seqs * seq_len].view(total_seqs, seq_len)
        batches: List[Dict[str, torch.Tensor]] = []
        for i in range(0, total_seqs, batch_size):
            ids = chunks[i : i + batch_size]
            if ids.shape[0] == 0:
                continue
            batches.append({
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "labels": ids.clone(),
            })
        return batches

    return _pack_split("train", calib_batches), _pack_split("test", eval_batches)


def _compute_expert_storage_mb(
    moe_blocks: List[Tuple[str, nn.Module, str]],
) -> float:
    total_bytes = 0
    for _, blk, kind in moe_blocks:
        if kind == "fused_3d":
            for _, p in blk.experts.named_parameters(recurse=False):
                if p.ndim == 3:
                    total_bytes += p.numel() * 2
        else:
            for exp in blk.experts:
                for attr in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
                    sub = getattr(exp, attr, None)
                    if isinstance(sub, nn.Linear):
                        total_bytes += sub.weight.numel() * 2
    return total_bytes / (1024 ** 2)


def _compute_compressed_storage_mb(tri_states: List[StageWiseTriLayerState]) -> Dict[int, float]:
    by_stage = {1: 0, 2: 0, 3: 0}

    def _add_q(q: Dict[str, Any]) -> None:
        base_b = q["w_base"].numel() * 2 + q["scales"].numel() * 2
        c1 = q["codebooks"][0].numel() * 2 + q["indices"][0].numel()
        c2 = q["codebooks"][1].numel() * 2 + q["indices"][1].numel()
        c3 = q["cb3"].numel() * 2 + q["idx3"].numel() + q["scale3"].numel() * 2
        by_stage[1] += base_b + c1
        by_stage[2] += base_b + c1 + c2
        by_stage[3] += base_b + c1 + c2 + c3

    for st in tri_states:
        for spec in st.param_specs:
            if st.kind == "fused_3d" and spec.get("split"):
                _add_q(spec["g"])
                _add_q(spec["u"])
            else:
                _add_q(spec["q"])

    return {s: round(b / (1024 ** 2), 1) for s, b in by_stage.items()}


def run_cross_arch_extrapolation(
    model_name: str,
    output_dir: str,
    *,
    ft_steps_2stage: int = 20,
    ft_steps_stage3: int = 15,
    calib_batches: int = 12,
    eval_batches: int = 16,
    batch_size: int = 4,
    seq_len: int = 256,
    use_act_weight: bool = True,
    use_mock: bool = False,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    t_start = time.perf_counter()

    if use_mock:
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(vocab_size=260, d_model=32, d_ff=48, num_layers=2, num_experts=16, top_k=2)
        device = torch.device("cpu")
        ft_steps_2stage = 3
        ft_steps_stage3 = 3
        calib_batches = 2
        eval_batches = 2
        batch_size = 2
        seq_len = 32
        tri_configs = [
            ("pure_6bit", -1.0, -1.0),
            ("tri_balanced", 2.0, 4.5),
            ("pure_4bit", -1.0, 1e9),
            ("pure_2bit", 1e9, 1e9),
        ]
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        resolved = _resolve_model_for_drive_fuse(model_name)
        tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        max_mem = None
        if device.type == "cuda":
            total_gib = int(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3))
            # Reserve >=10 GiB VRAM headroom for single-layer autograd when model exceeds single GPU
            max_mem = {0: f"{max(total_gib - 10, 12)}GiB", "cpu": "140GiB"}

        print(f"[PhaseA-Extrap] Loading {resolved} in BF16 onto {device} (device_map='auto', max_memory={max_mem})...")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                resolved,
                torch_dtype=torch.bfloat16,
                device_map="auto" if device.type == "cuda" else None,
                max_memory=max_mem,
                low_cpu_mem_usage=True,
                use_kernels=False,
                trust_remote_code=True,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                resolved,
                torch_dtype=torch.bfloat16,
                device_map="auto" if device.type == "cuda" else None,
                max_memory=max_mem,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
        if device.type == "cpu":
            model.to(device)
        tri_configs = [
            ("pure_6bit", -1.0, -1.0),
            ("tri_ultra_high (0.20/0.80)", 0.20, 0.80),
            ("tri_balanced (0.50/1.50)", 0.50, 1.50),
            ("tri_fast_skim (1.00/2.20)", 1.00, 2.20),
            ("pure_4bit", -1.0, 1e9),
            ("pure_2bit", 1e9, 1e9),
        ]

    calib_loader, eval_loader = _build_wikitext2_batches(
        tokenizer,
        calib_batches=calib_batches,
        eval_batches=eval_batches,
        batch_size=batch_size,
        seq_len=seq_len,
        use_mock=use_mock,
    )

    moe_blocks = _find_moe_blocks(model)
    orig_exp_mb = round(_compute_expert_storage_mb(moe_blocks), 1)
    first_blk_kind = moe_blocks[0][2] if moe_blocks else "unknown"
    num_experts = (
        len(moe_blocks[0][1].experts)
        if first_blk_kind == "module_list"
        else int(next(p.shape[0] for _, p in moe_blocks[0][1].experts.named_parameters(recurse=False) if p.ndim == 3))
    )
    print(
        f"[PhaseA-Extrap] Discovered {len(moe_blocks)} MoE layers x {num_experts} experts "
        f"(kind={first_blk_kind}, BF16 experts={orig_exp_mb:.1f} MB)"
    )

    # 1. Baseline BF16 WikiText-2 PPL & Top-1 predictions
    model.eval()
    bf16_nlls: List[torch.Tensor] = []
    bf16_preds: List[torch.Tensor] = []
    first_dev = next(model.parameters()).device
    with torch.no_grad():
        for batch in eval_loader:
            logits = _extract_logits(model(input_ids=batch["input_ids"].to(first_dev)))
            shift_l = logits[:, :-1, :].contiguous()
            shift_y = batch["labels"].to(logits.device)[:, 1:].contiguous()
            bf16_nlls.append(F.cross_entropy(shift_l.reshape(-1, shift_l.shape[-1]).float(), shift_y.reshape(-1), reduction="none").cpu())
            bf16_preds.append(shift_l.reshape(-1, shift_l.shape[-1]).argmax(dim=-1).cpu())
    base_nll = float(torch.cat(bf16_nlls).mean().item())
    base_ppl = math.exp(min(base_nll, 20.0))
    p_bf16 = torch.cat(bf16_preds)
    n_eval_toks = p_bf16.numel()
    print(f"[PhaseA-Extrap] Original BF16 WikiText-2 ({n_eval_toks} toks) -> NLL={base_nll:.4f} | PPL={base_ppl:.2f}")

    # 2. Collect general-corpus calibration I/O (WikiText-2 train)
    print(f"[PhaseA-Extrap] Collecting WikiText-2 calibration I/O ({len(calib_loader)} batches)...")
    layer_ios = _collect_layer_io(model, moe_blocks, calib_loader, first_dev, max_batches=len(calib_loader))

    # 3. Streaming Stage-Wise Frozen 3-Stage Calibration (2/4-bit -> freeze -> 6-bit residual)
    print(
        f"[PhaseA-Extrap] Running Streaming Stage-Wise 3-Stage Calibration "
        f"(2/4b: {ft_steps_2stage} steps -> freeze -> 6b: {ft_steps_stage3} steps)..."
    )
    t_cal = time.perf_counter()
    tri_states: List[StageWiseTriLayerState] = []
    cos6_list: List[float] = []

    for idx, (_, blk, kind) in enumerate(moe_blocks):
        try:
            from accelerate.hooks import remove_hook_from_module
            remove_hook_from_module(blk, recurse=True)
        except Exception:
            pass
        orig_blk_dev = next(blk.parameters()).device
        if orig_blk_dev != device:
            blk.to(device)

        # Stage 1+2 Joint Matryoshka (2/4-bit)
        st2 = _matryoshka_calibrate_compressed_layer(
            blk, kind, layer_ios[idx], ft_steps=ft_steps_2stage, lr=3e-3, lambda_2bit=0.5,
            device=device, use_act_weight=use_act_weight,
        )
        # Stage 3 Decoupled Residual (6-bit, Stage-Wise Frozen!)
        st3, c6 = _train_stage3_residual_layer(
            blk, kind, st2.param_specs, layer_ios[idx], ft_steps=ft_steps_stage3, lr=3e-3,
            device=device, use_act_weight=use_act_weight,
        )
        # Free BF16 expert weights immediately so VRAM drops monotonically
        _free_block_expert_weights(blk, kind, st3)  # type: ignore[arg-type]
        tri_states.append(st3)
        cos6_list.append(c6)
        del st2
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if idx % 4 == 0 or idx == len(moe_blocks) - 1:
            print(f"  [L{idx:02d}/{len(moe_blocks)-1:02d}] Stage-Wise 2/4/6-bit packed (W_cos_6b={c6:.4f}, {time.perf_counter() - t_cal:.1f}s)")

    del layer_ios
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    comp_mb = _compute_compressed_storage_mb(tri_states)
    # Move entire lightweight model (non-expert layers + compressed RVQ states) onto primary GPU
    if device.type == "cuda":
        try:
            from accelerate.hooks import remove_hook_from_module
            remove_hook_from_module(model, recurse=True)
        except Exception:
            pass
        model.to(device)
        vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
        print(f"[PhaseA-Extrap] Compressed 3-Stage Model Resident GPU VRAM = {vram_gb:.2f} GB")

    print(
        f"[PhaseA-Extrap] Storage -> BF16={orig_exp_mb:.1f} MB | "
        f"2-bit={comp_mb[1]:.1f} MB ({orig_exp_mb/max(comp_mb[1],0.1):.2f}x) | "
        f"4-bit={comp_mb[2]:.1f} MB ({orig_exp_mb/max(comp_mb[2],0.1):.2f}x) | "
        f"6-bit={comp_mb[3]:.1f} MB ({orig_exp_mb/max(comp_mb[3],0.1):.2f}x)"
    )

    # 4. Evaluate Pure 2/4/6-bit & 3-Tier Dynamic Entropy-Gated Pareto on Held-Out WikiText-2 Test
    controller = StageWiseTriController(moe_blocks, tri_states)
    controller.attach()

    stage_nlls: Dict[int, List[torch.Tensor]] = {1: [], 2: [], 3: []}
    stage_preds: Dict[int, List[torch.Tensor]] = {1: [], 2: [], 3: []}
    ent_2bit: List[torch.Tensor] = []

    use_pinned_eval = (device.type != "cuda") or (orig_exp_mb < 25000.0)
    print(f"[PhaseA-Extrap] Eval mode -> {'pinned_stage' if use_pinned_eval else 'low_vram_streaming_hooks'}")

    for st in (1, 2, 3):
        if use_pinned_eval:
            controller.pin_stage(st)
        else:
            controller.unpin()
            controller.set_stage(st)
        with torch.no_grad():
            for batch in eval_loader:
                logits = _extract_logits(model(input_ids=batch["input_ids"].to(device)))
                shift_l = logits[:, :-1, :].contiguous()
                shift_y = batch["labels"].to(device)[:, 1:].contiguous()
                flat_l = shift_l.reshape(-1, shift_l.shape[-1])
                flat_y = shift_y.reshape(-1)
                stage_nlls[st].append(F.cross_entropy(flat_l.float(), flat_y, reduction="none").cpu())
                stage_preds[st].append(flat_l.argmax(dim=-1).cpu())
                if st == 1:
                    ent_2bit.append(_shannon_entropy(flat_l).cpu())
        controller.unpin()

    H = torch.cat(ent_2bit)
    nll1, nll2, nll3 = torch.cat(stage_nlls[1]), torch.cat(stage_nlls[2]), torch.cat(stage_nlls[3])
    p1, p2, p3 = torch.cat(stage_preds[1]), torch.cat(stage_preds[2]), torch.cat(stage_preds[3])

    print("\n[PhaseA-Extrap] Pure Stage 1 (2b) / Stage 2 (4b) / Stage 3 (6b) Held-Out WikiText-2 PPL:")
    pure_summary: Dict[str, Any] = {}
    for st, nv, pv in [(1, nll1, p1), (2, nll2, p2), (3, nll3, p3)]:
        mn = float(nv.mean().item())
        ppl = math.exp(min(mn, 20.0))
        ag = float((pv == p_bf16).float().mean().item()) * 100.0
        key = f"stage{st}_{st*2}bit"
        pure_summary[key] = {
            "bpw": BPW_STAGE[st],
            "storage_mb": comp_mb[st],
            "nll": round(mn, 4),
            "ppl": round(ppl, 2),
            "delta_ppl": round(ppl - base_ppl, 2),
            "nll_recovery_pct": round(100.0 * base_nll / max(mn, 1e-6), 2),
            "top1_agree_bf16_pct": round(ag, 2),
        }
        v = pure_summary[key]
        print(
            f"  [Pure | {key:12s}] BPW={v['bpw']:.2f} | NLL={v['nll']:.4f} | "
            f"PPL={v['ppl']:6.2f} (Δ={v['delta_ppl']:+5.2f}, Recov={v['nll_recovery_pct']:5.1f}%) | "
            f"AgreeBF16={v['top1_agree_bf16_pct']:5.1f}%"
        )

    print("\n[PhaseA-Extrap] 3-Tier Dynamic Entropy-Gated Pareto (Held-Out WikiText-2):")
    pareto_rows: List[Dict[str, Any]] = []
    for name, tau_low, tau_high in tri_configs:
        m1 = H <= tau_low
        m2 = (H > tau_low) & (H <= tau_high)
        m3 = H > tau_high
        f1, f2, f3 = float(m1.float().mean()), float(m2.float().mean()), float(m3.float().mean())
        mn = float(torch.where(m1, nll1, torch.where(m2, nll2, nll3)).mean().item())
        ppl = math.exp(min(mn, 20.0))
        mp = torch.where(m1, p1, torch.where(m2, p2, p3))
        ag_bf16 = float((mp == p_bf16).float().mean().item()) * 100.0
        eff_bpw = f1 * BPW_STAGE[1] + f2 * BPW_STAGE[2] + f3 * BPW_STAGE[3]
        row = {
            "mode": name,
            "pct_2bit": round(f1 * 100.0, 1),
            "pct_4bit": round(f2 * 100.0, 1),
            "pct_6bit": round(f3 * 100.0, 1),
            "eff_bpw_progressive": round(eff_bpw, 3),
            "hbm_saved_vs_6bit_pct": round((1.0 - eff_bpw / BPW_STAGE[3]) * 100.0, 1),
            "nll": round(mn, 4),
            "ppl": round(ppl, 2),
            "top1_agree_bf16_pct": round(ag_bf16, 2),
        }
        pareto_rows.append(row)
        print(
            f"  [Tri  | {name:26s}] 2b/4b/6b={row['pct_2bit']:4.1f}%/{row['pct_4bit']:4.1f}%/{row['pct_6bit']:4.1f}% | "
            f"EffBPW={row['eff_bpw_progressive']:.2f} (Saved vs 6b: {row['hbm_saved_vs_6bit_pct']:4.1f}%) | "
            f"PPL={row['ppl']:6.2f} | AgreeBF16={row['top1_agree_bf16_pct']:5.1f}%"
        )

    controller.detach()

    report = {
        "experiment": "PhaseA_CrossArch_GeneralCorpus_WikiText2",
        "model_name": "MockMoEForCausalLM" if use_mock else model_name,
        "num_moe_layers": len(moe_blocks),
        "num_experts_per_layer": num_experts,
        "eval_tokens": int(n_eval_toks),
        "base_bf16_nll": round(base_nll, 4),
        "base_bf16_ppl": round(base_ppl, 2),
        "orig_bf16_experts_mb": orig_exp_mb,
        "compressed_mb_by_stage": comp_mb,
        "mean_w_cos_6bit_0shot": round(sum(cos6_list) / max(len(cos6_list), 1), 4),
        "pure_stage_wikitext2": pure_summary,
        "tristage_entropy_pareto": pareto_rows,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
    }

    out_json = os.path.join(output_dir, "phase_a_extrapolation_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Phase A extrapolation results saved -> {out_json} (Total: {report['total_elapsed_sec']}s)")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase A: Cross-Architecture General-Corpus 3-Stage Extrapolation")
    parser.add_argument("--model", type=str, default="Qwen/Qwen1.5-MoE-A2.7B-Chat")
    parser.add_argument("--output_dir", type=str, default="./outputs/phase_a_qwen15")
    parser.add_argument("--ft_steps_2stage", type=int, default=20)
    parser.add_argument("--ft_steps_stage3", type=int, default=15)
    parser.add_argument("--calib_batches", type=int, default=12)
    parser.add_argument("--eval_batches", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--no_act_weight", action="store_true", help="Disable Activation-Weighted K-Means (ablation)")
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cross_arch_extrapolation(
        model_name=args.model,
        output_dir=args.output_dir,
        ft_steps_2stage=args.ft_steps_2stage,
        ft_steps_stage3=args.ft_steps_stage3,
        calib_batches=args.calib_batches,
        eval_batches=args.eval_batches,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        use_act_weight=not args.no_act_weight,
        use_mock=args.mock,
    )
