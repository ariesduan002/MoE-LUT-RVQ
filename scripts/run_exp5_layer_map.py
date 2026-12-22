"""
Experiment 5: Full 16-Layer Precision Sensitivity Map + Offline Budget Allocation + Independent Validation
(OLMoE-1B-7B-0924-Instruct, L4 Single GPU)

Three clean, zero-leakage stages in one reproducible run:
  - Calibration (WikiText-2 train):
      Activation-Weighted Joint Matryoshka 2-Stage RVQ-LUT (2-bit & 4-bit) across all 16 MoE layers.
  - Stage A (WikiText-2 validation, N=64 contexts x 36 branches = 2,304 branches):
      Full bidirectional 16-layer sensitivity scan:
        * BF16 reference (1)
        * Base2 (all 16 layers 2-bit) (1) + 16 single-layer upgrades (2->4): G_l^{2->4}
        * Base4 (all 16 layers 4-bit) (1) + 16 single-layer downgrades (4->2): Loss_l^{4->2}
        * Noise duplicate Base2_dup (1)
      Reports both Mean KL sensitivity AND Worst-5% Final KL sensitivity, plus rank correlation
      between forward (2->4) and backward (4->2) layer rankings.
  - Stage B (Offline Precision Budget Tables):
      Generates candidate mixed-precision layer tables at average index bpw in {2.0, 2.5, 3.0, 3.5, 4.0}
      under: Uniform, Depth-based, Sensitivity-Up, Sensitivity-Down, Sensitivity-Sym, Robust (mean + tail),
      and Random controls.
  - Stage C (Independent Held-Out WikiText-2 test):
      Evaluates every candidate policy on unseen WikiText-2 test data:
        * Full WikiText-2 PPL (and % increase vs Uniform-4; target <= 3%)
        * Mean Final KL & Worst-5% Final KL vs BF16
        * Real-label NLL & Top-1 Agreement with BF16 (target drop <= 1.0 pp vs Uniform-4)
        * Exact actual expert storage MB (and % reduction vs Uniform-4; target >= 15%)

Usage:
  python3 scripts/run_exp5_layer_map.py --mock --output_dir /tmp/exp5_mock
  python3 scripts/run_exp5_layer_map.py --output_dir /content/exp5_formal_20261222
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_entropy_switching import (
    ProgressiveRVQLayerState,
    _free_block_expert_weights,
    _matryoshka_calibrate_compressed_layer,
)
from scripts.eval_rvq_speculative import _extract_logits
from scripts.finetune_vq_codebook import _collect_layer_io, _find_moe_blocks
from src.dataset_loader import SimpleMockTokenizer
from train import MockMoEForCausalLM


class LayerWiseMixedPrecisionController:
    """Allows instant per-layer switching between BF16 (stage=0), 2-bit (stage=1), and 4-bit (stage=2)."""

    def __init__(
        self,
        moe_blocks: List[Tuple[str, nn.Module, str]],
        layer_states: List[ProgressiveRVQLayerState],
    ) -> None:
        self.moe_blocks = moe_blocks
        self.layer_states = layer_states
        self.current_stages: List[int] = [-1] * len(moe_blocks)

    @torch.no_grad()
    def set_layer_stage(self, layer_idx: int, stage: int) -> None:
        if self.current_stages[layer_idx] == stage:
            return
        _, blk, kind = self.moe_blocks[layer_idx]
        state = self.layer_states[layer_idx]
        w_map = state.materialize(stage)
        if kind == "fused_3d":
            for k, v in w_map.items():
                pname = k.split(".", 1)[1]
                blk.experts._parameters[pname] = nn.Parameter(v, requires_grad=False)
        else:
            for k, v in w_map.items():
                parts = k.split(".")
                ei, attr = int(parts[1]), parts[2]
                getattr(blk.experts[ei], attr)._parameters["weight"] = nn.Parameter(v, requires_grad=False)
        self.current_stages[layer_idx] = stage

    @torch.no_grad()
    def apply_policy(self, stage_list: List[int]) -> None:
        for l_idx, st in enumerate(stage_list):
            self.set_layer_stage(l_idx, st)

    def policy_storage_mb(self, stage_list: List[int]) -> float:
        total_bytes = 0
        for st, state in zip(stage_list, self.layer_states):
            for spec in state.param_specs:
                qs = [spec["g"], spec["u"]] if (state.kind == "fused_3d" and spec.get("split")) else [spec["q"]]
                for q in qs:
                    # Shared base + FP16 row scales + codebooks[:st] + uint8 indices[:st]
                    total_bytes += q["w_base"].numel() * 2 + q["scales"].numel() * 2
                    for m in range(st):
                        total_bytes += q["codebooks"][m].numel() * 2 + q["indices"][m].numel()
        return total_bytes / (1024 ** 2)


def _save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _spearman(a: List[float], b: List[float]) -> float:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    def _rk(v: np.ndarray) -> np.ndarray:
        d = v[:, None] - v[None, :]
        return (d > 0).sum(1) + 0.5 * (d == 0).sum(1)
    rx, ry = _rk(x), _rk(y)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float((rx @ ry) / den) if den > 0 else float("nan")


def _load_wikitext2_splits(
    tokenizer: Any,
    *,
    calib_batches: int = 8,
    calib_bs: int = 4,
    calib_seq_len: int = 256,
    n_stage_a: int = 64,
    n_stage_c_win: int = 128,
    win_width: int = 48,
    ppl_batches: int = 16,
    ppl_bs: int = 4,
    ppl_seq_len: int = 256,
    seed: int = 42,
    use_mock: bool = False,
) -> Dict[str, Any]:
    """Load strictly disjoint WikiText-2 splits: train (codebooks), validation (Stage A), test (Stage C)."""
    if use_mock:
        torch.manual_seed(seed)
        V = getattr(tokenizer, "vocab_size", 260)
        calib = [
            {
                "input_ids": torch.randint(4, V, (calib_bs, calib_seq_len), dtype=torch.long),
                "attention_mask": torch.ones((calib_bs, calib_seq_len), dtype=torch.long),
            }
            for _ in range(calib_batches)
        ]
        val_win = torch.randint(4, V, (n_stage_a, win_width + 1), dtype=torch.long)
        test_win = torch.randint(4, V, (n_stage_c_win, win_width + 1), dtype=torch.long)
        test_ppl = [torch.randint(4, V, (ppl_bs, ppl_seq_len), dtype=torch.long) for _ in range(ppl_batches)]
        return {
            "calib_loader": calib,
            "val_windows": val_win,
            "test_windows": test_win,
            "test_ppl_batches": test_ppl,
            "data_revision": "mock",
        }

    from datasets import load_dataset
    from huggingface_hub import dataset_info

    data_id = "Salesforce/wikitext"
    dr = dataset_info(data_id).sha

    def _pack_chunks(split: str, n_b: int, bs: int, slen: int) -> List[torch.Tensor]:
        ds = load_dataset(data_id, "wikitext-2-raw-v1", split=split)
        text = "\n\n".join(r["text"] for r in ds if r["text"].strip())
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        n_seq = min(n_b * bs, ids.numel() // slen)
        chunks = ids[: n_seq * slen].view(n_seq, slen)
        return [chunks[i : i + bs] for i in range(0, n_seq, bs) if chunks[i : i + bs].shape[0] > 0]

    def _sample_windows(split: str, count: int, width: int, s: int) -> torch.Tensor:
        ds = load_dataset(data_id, "wikitext-2-raw-v1", split=split)
        texts = [r["text"] for r in ds]
        idxs = list(range(len(texts)))
        random.Random(s).shuffle(idxs)
        wins = []
        for i in idxs:
            if not texts[i].strip():
                continue
            ids = tokenizer.encode(texts[i], add_special_tokens=False)
            if len(ids) < width + 1:
                continue
            j = random.Random(s + i).randrange(len(ids) - width)
            wins.append(ids[j : j + width + 1])
            if len(wins) == count:
                break
        assert len(wins) == count, f"Only found {len(wins)} windows in {split}"
        return torch.tensor(wins, dtype=torch.long)

    calib_chunks = _pack_chunks("train", calib_batches, calib_bs, calib_seq_len)
    calib_loader = [{"input_ids": c, "attention_mask": torch.ones_like(c)} for c in calib_chunks]
    val_windows = _sample_windows("validation", n_stage_a, win_width, seed)
    test_windows = _sample_windows("test", n_stage_c_win, win_width, seed + 1000)
    test_ppl_batches = _pack_chunks("test", ppl_batches, ppl_bs, ppl_seq_len)

    return {
        "calib_loader": calib_loader,
        "val_windows": val_windows,
        "test_windows": test_windows,
        "test_ppl_batches": test_ppl_batches,
        "data_revision": dr,
    }


@torch.inference_mode()
def _eval_windows_logprobs(
    model: nn.Module,
    windows: torch.Tensor,  # (N, W+1)
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return final-position log_probs (N, V) float64, top1 (N,), and gold_nll (N,)."""
    lps, tops, nlls = [], [], []
    N = windows.shape[0]
    for i in range(0, N, batch_size):
        chunk = windows[i : i + batch_size].to(device)
        inp, gold = chunk[:, :-1], chunk[:, -1]
        logits = _extract_logits(model(input_ids=inp))[:, -1, :].double()
        lp = logits - logits.logsumexp(dim=-1, keepdim=True)
        nll = -lp.gather(-1, gold[:, None]).squeeze(-1)
        lps.append(lp.cpu())
        tops.append(lp.argmax(dim=-1).cpu())
        nlls.append(nll.cpu())
    return torch.cat(lps, dim=0), torch.cat(tops, dim=0), torch.cat(nlls, dim=0)


def _kl_vec(lp_ref: torch.Tensor, lp_q: torch.Tensor) -> torch.Tensor:
    return (lp_ref.exp() * (lp_ref - lp_q)).sum(dim=-1)


@torch.inference_mode()
def _eval_full_ppl(
    model: nn.Module,
    ppl_batches: List[torch.Tensor],
    device: torch.device,
) -> Tuple[float, float]:
    nll_sum, tok_cnt = 0.0, 0
    for ids in ppl_batches:
        ids_d = ids.to(device)
        logits = _extract_logits(model(input_ids=ids_d))
        sl = logits[:, :-1, :].contiguous()
        sy = ids_d[:, 1:].contiguous()
        loss = F.cross_entropy(sl.reshape(-1, sl.shape[-1]).float(), sy.reshape(-1), reduction="sum")
        nll_sum += float(loss.item())
        tok_cnt += int(sy.numel())
    mean_nll = nll_sum / max(tok_cnt, 1)
    return mean_nll, math.exp(min(mean_nll, 20.0))


def _worst5_mean(vals: torch.Tensor) -> float:
    k = max(1, int(math.ceil(0.05 * vals.numel())))
    return float(torch.sort(vals, descending=True).values[:k].mean().item())


def _normalize_scores(vals: List[float]) -> List[float]:
    arr = np.asarray(vals, dtype=np.float64)
    span = float(arr.max() - arr.min())
    if span < 1e-12:
        return [0.0 for _ in vals]
    return ((arr - arr.min()) / span).tolist()


def run_experiment5(
    *,
    model_name: str = "allenai/OLMoE-1B-7B-0924-Instruct",
    ft_steps: int = 15,
    n_stage_a: int = 64,
    n_stage_c_win: int = 128,
    ppl_batches: int = 16,
    seed: int = 42,
    output_dir: str = "/content/exp5_formal_20261222",
    use_mock: bool = False,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t_start = time.perf_counter()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if use_mock:
        device = torch.device("cpu")
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(vocab_size=260, d_model=32, d_ff=48, num_layers=4, num_experts=16, top_k=2)
        ft_steps = 3
        n_stage_a = 8
        n_stage_c_win = 8
        ppl_batches = 2
        calib_batches = 2
        calib_bs = 2
        calib_seq_len = 32
        ppl_bs = 2
        ppl_seq_len = 32
        win_width = 16
        model_rev = "mock"
        gpu_name = "CPU_MOCK"
    else:
        from huggingface_hub import model_info
        from transformers import AutoModelForCausalLM, AutoTokenizer

        assert torch.cuda.is_available(), "CUDA GPU required"
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name()
        model_rev = model_info(model_name).sha
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_rev, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"[Exp5] Loading {model_name} ({model_rev[:8]}) in BF16 onto {gpu_name}...")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, revision=model_rev, torch_dtype=torch.bfloat16,
                device_map={"": 0}, low_cpu_mem_usage=True, use_kernels=False, trust_remote_code=True,
            ).eval()
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, revision=model_rev, torch_dtype=torch.bfloat16,
                device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True,
            ).eval()
        calib_batches, calib_bs, calib_seq_len = 8, 4, 256
        ppl_bs, ppl_seq_len, win_width = 4, 256, 48

    splits = _load_wikitext2_splits(
        tokenizer,
        calib_batches=calib_batches,
        calib_bs=calib_bs,
        calib_seq_len=calib_seq_len,
        n_stage_a=n_stage_a,
        n_stage_c_win=n_stage_c_win,
        win_width=win_width,
        ppl_batches=ppl_batches,
        ppl_bs=ppl_bs,
        ppl_seq_len=ppl_seq_len,
        seed=seed,
        use_mock=use_mock,
    )

    moe_blocks = _find_moe_blocks(model)
    L = len(moe_blocks)
    print(f"[Exp5] Discovered {L} MoE layers (kind={moe_blocks[0][2]})")

    # 1. Capture exact BF16 references BEFORE quantizing (Validation for Stage A, Test for Stage C)
    print("[Exp5] Computing exact BF16 references on Validation (Stage A) and Test (Stage C)...")
    val_lp_bf16, val_top_bf16, val_nll_bf16 = _eval_windows_logprobs(model, splits["val_windows"], device)
    test_lp_bf16, test_top_bf16, test_nll_bf16 = _eval_windows_logprobs(model, splits["test_windows"], device)
    test_nll_full_bf16, test_ppl_bf16 = _eval_full_ppl(model, splits["test_ppl_batches"], device)
    print(f"[Exp5] BF16 Held-Out WikiText-2 Test -> NLL={test_nll_full_bf16:.4f} | PPL={test_ppl_bf16:.2f}")

    # 2. Calibrate ALL L layers using Activation-Weighted Joint Matryoshka 2-Stage RVQ-LUT (WikiText-2 train)
    print(f"[Exp5] Collecting calibration I/O on WikiText-2 train ({len(splits['calib_loader'])} batches)...")
    layer_ios = _collect_layer_io(model, moe_blocks, splits["calib_loader"], device, max_batches=len(splits["calib_loader"]))

    print(f"[Exp5] Calibrating all {L} layers (Activation-Weighted 2/4-bit Matryoshka, {ft_steps} steps/layer)...")
    t_cal = time.perf_counter()
    layer_states: List[ProgressiveRVQLayerState] = []
    for idx, (_, blk, kind) in enumerate(moe_blocks):
        st = _matryoshka_calibrate_compressed_layer(
            blk, kind, layer_ios[idx], ft_steps=ft_steps, lr=3e-3, lambda_2bit=0.5,
            device=device, use_act_weight=True,
        )
        _free_block_expert_weights(blk, kind, st)
        layer_states.append(st)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if idx % 4 == 0 or idx == L - 1:
            print(f"  [L{idx:02d}/{L-1:02d}] AW-RVQ 2/4-bit calibrated ({time.perf_counter()-t_cal:.1f}s)")
    del layer_ios
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ctrl = LayerWiseMixedPrecisionController(moe_blocks, layer_states)
    u2_mb = ctrl.policy_storage_mb([1] * L)
    u4_mb = ctrl.policy_storage_mb([2] * L)

    # 3. STAGE A: Full 16-Layer Bidirectional Sensitivity Scan (36 branches on Validation N=64)
    print(f"\n=== STAGE A: Full {L}-Layer Bidirectional Sensitivity Scan (N={n_stage_a} val contexts, {2*L+4} branches) ===")
    t_a = time.perf_counter()
    ctrl.apply_policy([1] * L)
    lp_b2, top_b2, nll_b2 = _eval_windows_logprobs(model, splits["val_windows"], device)
    kl_b2 = _kl_vec(val_lp_bf16, lp_b2)
    w5_b2 = _worst5_mean(kl_b2)

    # Duplicate Base2 noise check
    lp_b2_dup, top_b2_dup, _ = _eval_windows_logprobs(model, splits["val_windows"], device)
    kl_b2_dup = _kl_vec(val_lp_bf16, lp_b2_dup)
    max_noise = float((kl_b2 - kl_b2_dup).abs().max().item())
    null_flips = int((top_b2 != top_b2_dup).sum().item())

    # 16 Upgrades (2 -> 4)
    up_gain, up_w5_drop, up_nll_gain, up_top1_gain = [], [], [], []
    for l_idx in range(L):
        ctrl.set_layer_stage(l_idx, 2)
        lp_u, top_u, nll_u = _eval_windows_logprobs(model, splits["val_windows"], device)
        ctrl.set_layer_stage(l_idx, 1)
        kl_u = _kl_vec(val_lp_bf16, lp_u)
        up_gain.append(float((kl_b2 - kl_u).mean().item()))
        up_w5_drop.append(w5_b2 - _worst5_mean(kl_u))
        up_nll_gain.append(float((nll_b2 - nll_u).mean().item()))
        up_top1_gain.append(float(((top_u == val_top_bf16).float() - (top_b2 == val_top_bf16).float()).mean().item()))

    # Base4 + 16 Downgrades (4 -> 2)
    ctrl.apply_policy([2] * L)
    lp_b4, top_b4, nll_b4 = _eval_windows_logprobs(model, splits["val_windows"], device)
    kl_b4 = _kl_vec(val_lp_bf16, lp_b4)
    w5_b4 = _worst5_mean(kl_b4)

    dn_loss, dn_w5_inc, dn_nll_loss, dn_top1_loss = [], [], [], []
    for l_idx in range(L):
        ctrl.set_layer_stage(l_idx, 1)
        lp_d, top_d, nll_d = _eval_windows_logprobs(model, splits["val_windows"], device)
        ctrl.set_layer_stage(l_idx, 2)
        kl_d = _kl_vec(val_lp_bf16, lp_d)
        dn_loss.append(float((kl_d - kl_b4).mean().item()))
        dn_w5_inc.append(_worst5_mean(kl_d) - w5_b4)
        dn_nll_loss.append(float((nll_d - nll_b4).mean().item()))
        dn_top1_loss.append(float(((top_b4 == val_top_bf16).float() - (top_d == val_top_bf16).float()).mean().item()))

    rho_up_dn = _spearman(up_gain, dn_loss)
    rho_w5 = _spearman(up_w5_drop, dn_w5_inc)
    norm_up = _normalize_scores(up_gain)
    norm_dn = _normalize_scores(dn_loss)
    norm_w5 = _normalize_scores([0.5 * (a + b) for a, b in zip(up_w5_drop, dn_w5_inc)])
    sym_score = [0.5 * (a + b) for a, b in zip(norm_up, norm_dn)]
    robust_score = [0.5 * s + 0.5 * w for s, w in zip(sym_score, norm_w5)]

    stage_a_rows: List[Dict[str, Any]] = []
    print(f"  Stage A done in {time.perf_counter()-t_a:.1f}s | Base2 KL={kl_b2.mean():.4f} (W5%={w5_b2:.4f}) | Base4 KL={kl_b4.mean():.4f} (W5%={w5_b4:.4f}) | max_noise={max_noise:.2e}, flips={null_flips}")
    print(f"  Spearman(G_2->4, Loss_4->2) = {rho_up_dn:+.3f} | Spearman(W5%_up, W5%_dn) = {rho_w5:+.3f}")
    print(f"  {'Layer':>5} {'G(2->4)':>10} {'Loss(4->2)':>10} {'W5_Drop':>10} {'W5_Inc':>10} {'SymScore':>9} {'Robust':>9}")
    for l_idx in range(L):
        row = {
            "layer": l_idx,
            "gain_2to4_kl": round(up_gain[l_idx], 6),
            "loss_4to2_kl": round(dn_loss[l_idx], 6),
            "w5_drop_2to4": round(up_w5_drop[l_idx], 6),
            "w5_inc_4to2": round(dn_w5_inc[l_idx], 6),
            "nll_gain_2to4": round(up_nll_gain[l_idx], 6),
            "nll_loss_4to2": round(dn_nll_loss[l_idx], 6),
            "top1_gain_2to4": round(up_top1_gain[l_idx], 5),
            "top1_loss_4to2": round(dn_top1_loss[l_idx], 5),
            "sym_score": round(sym_score[l_idx], 4),
            "robust_score": round(robust_score[l_idx], 4),
        }
        stage_a_rows.append(row)
        print(
            f"  L{l_idx:02d}   {row['gain_2to4_kl']:+10.5f} {row['loss_4to2_kl']:+10.5f} "
            f"{row['w5_drop_2to4']:+10.5f} {row['w5_inc_4to2']:+10.5f} "
            f"{row['sym_score']:9.3f} {row['robust_score']:9.3f}"
        )
    _save_csv(out_dir / "stage_a_sensitivity.csv", stage_a_rows)

    # 4. STAGE B: Generate Offline Precision Budget Tables for avg index bpw in {2.0, 2.5, 3.0, 3.5, 4.0}
    k_grid = sorted(set([0, max(1, L // 4), L // 2, min(L - 1, (3 * L) // 4), L]))
    order_depth = list(range(L - 1, -1, -1))
    order_sens_up = sorted(range(L), key=lambda i: up_gain[i], reverse=True)
    order_sens_dn = sorted(range(L), key=lambda i: dn_loss[i], reverse=True)
    order_sens_sym = sorted(range(L), key=lambda i: sym_score[i], reverse=True)
    order_robust = sorted(range(L), key=lambda i: robust_score[i], reverse=True)
    order_rand = list(range(L))
    random.Random(seed + 777).shuffle(order_rand)

    policies: List[Tuple[str, str, int, List[int]]] = []
    for k4 in k_grid:
        if k4 == 0:
            policies.append(("Uniform-2", "uniform", 0, [1] * L))
        elif k4 == L:
            policies.append(("Uniform-4", "uniform", L, [2] * L))
        else:
            avg_bpw = 2.0 + 2.0 * (k4 / L)
            for pname, order in [
                (f"Depth-{avg_bpw:.1f}b", order_depth),
                (f"SensUp-{avg_bpw:.1f}b", order_sens_up),
                (f"SensDn-{avg_bpw:.1f}b", order_sens_dn),
                (f"SensSym-{avg_bpw:.1f}b", order_sens_sym),
                (f"Robust-{avg_bpw:.1f}b", order_robust),
                (f"Random-{avg_bpw:.1f}b", order_rand),
            ]:
                st_list = [2 if i in order[:k4] else 1 for i in range(L)]
                policies.append((pname, pname.split("-")[0].lower(), k4, st_list))

    # 5. STAGE C: Independent Held-Out WikiText-2 Test Evaluation
    print(f"\n=== STAGE C: Independent Held-Out WikiText-2 Test Validation ({len(policies)} policies) ===")
    stage_c_rows: List[Dict[str, Any]] = []
    u4_ref: Optional[Dict[str, Any]] = None

    # Evaluate Uniform-4 first so we can compute exact delta vs Uniform-4 immediately
    ordered_policies = [p for p in policies if p[0] == "Uniform-4"] + [p for p in policies if p[0] != "Uniform-4"]
    for pname, family, k4, st_list in ordered_policies:
        ctrl.apply_policy(st_list)
        lp_t, top_t, nll_t = _eval_windows_logprobs(model, splits["test_windows"], device)
        kl_t = _kl_vec(test_lp_bf16, lp_t)
        full_nll, full_ppl = _eval_full_ppl(model, splits["test_ppl_batches"], device)
        storage_mb = ctrl.policy_storage_mb(st_list)
        avg_idx_bpw = 2.0 + 2.0 * (k4 / L)
        top1_pct = float((top_t == test_top_bf16).float().mean().item()) * 100.0

        row = {
            "policy": pname,
            "family": family,
            "n_4bit_layers": k4,
            "avg_index_bpw": round(avg_idx_bpw, 2),
            "storage_mb": round(storage_mb, 1),
            "storage_saved_vs_u4_pct": round((1.0 - storage_mb / max(u4_mb, 1e-6)) * 100.0, 2),
            "wikitext2_ppl": round(full_ppl, 3),
            "wikitext2_nll": round(full_nll, 4),
            "mean_final_kl": round(float(kl_t.mean().item()), 5),
            "worst5pct_final_kl": round(_worst5_mean(kl_t), 5),
            "win_nll": round(float(nll_t.mean().item()), 4),
            "top1_agree_bf16_pct": round(top1_pct, 2),
            "layers_4bit": ",".join(str(i) for i, s in enumerate(st_list) if s == 2),
        }
        if pname == "Uniform-4":
            u4_ref = row
        stage_c_rows.append(row)

    assert u4_ref is not None
    for row in stage_c_rows:
        row["ppl_inc_vs_u4_pct"] = round((row["wikitext2_ppl"] / max(u4_ref["wikitext2_ppl"], 1e-6) - 1.0) * 100.0, 2)
        row["top1_drop_vs_u4_pp"] = round(u4_ref["top1_agree_bf16_pct"] - row["top1_agree_bf16_pct"], 2)

    # Sort neatly by avg_index_bpw then wikitext2_ppl
    stage_c_rows.sort(key=lambda r: (r["avg_index_bpw"], r["wikitext2_ppl"]))
    _save_csv(out_dir / "stage_c_validation.csv", stage_c_rows)

    print(
        f"  BF16 Test PPL={test_ppl_bf16:.2f} | Uniform-4 Test PPL={u4_ref['wikitext2_ppl']:.2f} "
        f"(Storage={u4_mb:.1f} MB, Top1={u4_ref['top1_agree_bf16_pct']:.1f}%)"
    )
    print(f"  {'Policy':16s} {'BPW':>4} {'MB':>7} {'Save%':>6} {'PPL':>7} {'ΔPPL%':>7} {'MeanKL':>8} {'W5%KL':>8} {'Top1%':>6} {'ΔTop1':>6}")
    for r in stage_c_rows:
        print(
            f"  {r['policy']:16s} {r['avg_index_bpw']:4.1f} {r['storage_mb']:7.1f} {r['storage_saved_vs_u4_pct']:6.1f} "
            f"{r['wikitext2_ppl']:7.2f} {r['ppl_inc_vs_u4_pct']:+7.2f} {r['mean_final_kl']:8.4f} "
            f"{r['worst5pct_final_kl']:8.4f} {r['top1_agree_bf16_pct']:6.1f} {r['top1_drop_vs_u4_pp']:+6.2f}"
        )

    policies_json = {
        "rankings": {
            "depth": order_depth,
            "sens_up_2to4": order_sens_up,
            "sens_dn_4to2": order_sens_dn,
            "sens_sym": order_sens_sym,
            "robust": order_robust,
            "random": order_rand,
        },
        "spearman_up_vs_dn": round(rho_up_dn, 4),
        "spearman_w5_up_vs_dn": round(rho_w5, 4),
    }
    (out_dir / "stage_b_policies.json").write_text(json.dumps(policies_json, indent=2), encoding="utf-8")

    meta = {
        "experiment": "Exp5_Full_Layer_Sensitivity_Map_and_Offline_Allocation",
        "model": "MockMoEForCausalLM" if use_mock else model_name,
        "revision": model_rev,
        "data_revision": splits["data_revision"],
        "gpu": gpu_name,
        "num_layers": L,
        "ft_steps": ft_steps,
        "n_stage_a_val": n_stage_a,
        "n_stage_c_test_win": n_stage_c_win,
        "bf16_test_ppl": round(test_ppl_bf16, 3),
        "u2_storage_mb": round(u2_mb, 1),
        "u4_storage_mb": round(u4_mb, 1),
        "stage_a_max_noise": max_noise,
        "stage_a_null_flips": null_flips,
        "spearman_up_vs_dn": round(rho_up_dn, 4),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    archive_path = Path(shutil.make_archive(str(out_dir), "zip", out_dir))
    print(f"\n✅ Exp5 results archive -> {archive_path} (Total: {meta['total_elapsed_sec']}s)")
    return archive_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 5: Full 16-Layer Precision Sensitivity Map")
    parser.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    parser.add_argument("--ft_steps", type=int, default=15)
    parser.add_argument("--n_stage_a", type=int, default=64)
    parser.add_argument("--n_stage_c_win", type=int, default=128)
    parser.add_argument("--ppl_batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="/content/exp5_formal_20261222")
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment5(
        model_name=args.model,
        ft_steps=args.ft_steps,
        n_stage_a=args.n_stage_a,
        n_stage_c_win=args.n_stage_c_win,
        ppl_batches=args.ppl_batches,
        seed=args.seed,
        output_dir=args.output_dir,
        use_mock=args.mock,
    )
