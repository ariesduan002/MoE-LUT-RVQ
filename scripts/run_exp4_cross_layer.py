"""
Experiment 4: Cross-Layer Joint Precision Allocation (OLMoE-1B-7B, L4 Single GPU)

Pre-registered design:
  - Model: allenai/OLMoE-1B-7B-0924-Instruct (transformers==4.52.4, BF16, sdpa)
  - Dataset: Salesforce/wikitext (wikitext-2-raw-v1, test split), N=128 NEW contexts (START=24, WIDTH=48, SEED=42)
  - Target layers: [1, 7, 14] simultaneously quantized at the final token position (t=-1)
  - Codebooks: Same uncalibrated 2-stage 4D K=256 RVQ (32768 samples, 8 Lloyd iters) as Exp3,
    built once per layer with SHA-256 hashes logged in config.json.
  - 18 branches:
      A0: BF16 reference
      A1..A8: Full 2^3 factorial over (L1, L7, L14) in {0, 1}^3
      B1..B6: Concentrated budgets (0,0,2), (0,0,3), (1,0,2), (0,1,2), (3,0,0), (0,3,0)
      C1..C3: Whole-layer (0,0,8), ceiling (8,8,8), duplicate low-tier noise check (0,0,0)_dup
  - Primary pre-registered comparison: B2 (0,0,3) vs A8 (1,1,1) paired 95% bootstrap CI (20,000 resamples).

Usage:
  # Local CPU mock test
  python3 run_exp4_cross_layer.py --mock --output_dir ./outputs/exp4_mock

  # Quick check on Colab L4
  python3 run_exp4_cross_layer.py --n 8 --batch 1 --output_dir /content/exp4_quick

  # Formal run on Colab L4 (exact pre-registered defaults)
  python3 run_exp4_cross_layer.py --n 128 --start 24 --batch 1 --output_dir /content/exp4_formal
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Exact 18 pre-registered experimental branches: (code, name, budget_tuple_or_None)
BRANCHES: List[Tuple[str, str, Optional[Tuple[int, int, int]]]] = [
    ("A0", "bf16_ref", None),
    ("A1", "(0,0,0)", (0, 0, 0)),
    ("A2", "(1,0,0)", (1, 0, 0)),
    ("A3", "(0,1,0)", (0, 1, 0)),
    ("A4", "(0,0,1)", (0, 0, 1)),
    ("A5", "(1,1,0)", (1, 1, 0)),
    ("A6", "(1,0,1)", (1, 0, 1)),
    ("A7", "(0,1,1)", (0, 1, 1)),
    ("A8", "(1,1,1)", (1, 1, 1)),
    ("B1", "(0,0,2)", (0, 0, 2)),
    ("B2", "(0,0,3)", (0, 0, 3)),
    ("B3", "(1,0,2)", (1, 0, 2)),
    ("B4", "(0,1,2)", (0, 1, 2)),
    ("B5", "(3,0,0)", (3, 0, 0)),
    ("B6", "(0,3,0)", (0, 3, 0)),
    ("C1", "(0,0,8)", (0, 0, 8)),
    ("C2", "(8,8,8)", (8, 8, 8)),
    ("C3", "(0,0,0)_dup", (0, 0, 0)),
]

TARGET_LAYERS = [1, 7, 14]


def nearest(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return (c.square().sum(1) - 2.0 * (x @ c.T)).argmin(1)


def fit(v: torch.Tensor, k: int = 256, steps: int = 8) -> torch.Tensor:
    k_eff = min(k, len(v))
    c = v[torch.randperm(len(v), device=v.device)[:k_eff]].clone()
    if k_eff < k:
        pad = v[torch.randint(len(v), (k - k_eff,), device=v.device)]
        c = torch.cat([c, pad], dim=0)
    for _ in range(steps):
        j = nearest(v, c)
        sums = torch.zeros_like(c).index_add_(0, j, v)
        counts = torch.bincount(j, minlength=k)[:, None]
        c = torch.where(counts > 0, sums / counts.clamp_min(1), c)
    return c.half().float()


@torch.no_grad()
def pack_layer(block: nn.Module, nfit: int = 32768) -> Tuple[Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]], str]:
    """Exact same 2-stage uncalibrated RVQ pack_layer as Exp3, plus SHA-256 hash of codebooks."""
    pack: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    hasher = hashlib.sha256()

    for name in ["gate_proj", "up_proj", "down_proj"]:
        ws = [getattr(e, name).weight for e in block.experts]
        mean = torch.zeros_like(ws[0], dtype=torch.float)
        for w in ws:
            mean.add_(w)
        mean.div_(len(ws))

        def vectors(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            r = w.float() - mean
            s = r.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
            return (r / s).reshape(-1, 4), s.half().float()

        samples = []
        per_e = max(1, nfit // len(ws))
        for w in ws:
            v, _ = vectors(w)
            samples.append(v[torch.randint(len(v), (min(per_e, len(v)),), device=v.device)])
        v = torch.cat(samples)
        c1 = fit(v)
        c2 = fit(v - c1[nearest(v, c1)])
        hasher.update(c1.half().cpu().numpy().tobytes())
        hasher.update(c2.half().cpu().numpy().tobytes())

        pair: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for w in ws:
            v, s = vectors(w)
            lo, hi = [], []
            for t in v.split(16384):
                a = c1[nearest(t, c1)]
                lo.append(a)
                hi.append(a + c2[nearest(t - a, c2)])
            pair.append(tuple((mean + s * torch.cat(z).view_as(w)).to(w.dtype) for z in (lo, hi)))  # type: ignore[arg-type]
        pack[name] = pair

    return pack, hasher.hexdigest()[:16]


@torch.no_grad()
def _compute_mixed_mlp_last_token(
    x_arms: torch.Tensor,          # (M, D) where M = B * A
    w_topk: torch.Tensor,          # (M, K) sorted descending by Router weight
    e_topk: torch.Tensor,          # (M, K) expert indices
    budgets_per_row: List[Optional[int]],  # len M; None -> untouched BF16
    pack: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
) -> torch.Tensor:
    """Compute exact mixed 2-bit/4-bit MoE output at t=-1 for all intervened rows in one pass."""
    M, D = x_arms.shape
    K = e_topk.shape[1]
    out_y = torch.zeros((M, D), device=x_arms.device, dtype=torch.float32)

    # Group (row_idx, slot_idx, stage) by physical expert e to minimize kernel launches
    # stage: 0 = 2-bit, 1 = 4-bit
    tasks_by_expert: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for m in range(M):
        k_hi = budgets_per_row[m]
        if k_hi is None:
            continue
        for j in range(K):
            st = 1 if j < k_hi else 0
            e_id = int(e_topk[m, j].item())
            tasks_by_expert.setdefault((e_id, st), []).append((m, j))

    for (e_id, st), pairs in tasks_by_expert.items():
        row_ids = torch.tensor([p[0] for p in pairs], device=x_arms.device, dtype=torch.long)
        slot_ids = torch.tensor([p[1] for p in pairs], device=x_arms.device, dtype=torch.long)
        u = x_arms[row_ids]  # (P, D)
        a_w = pack["gate_proj"][e_id][st]
        b_w = pack["up_proj"][e_id][st]
        d_w = pack["down_proj"][e_id][st]
        y_e = F.linear(F.silu(F.linear(u, a_w)) * F.linear(u, b_w), d_w).float()
        g_w = w_topk[row_ids, slot_ids].to(x_arms.dtype).float().unsqueeze(-1)
        out_y.index_add_(0, row_ids, g_w * y_e)

    return out_y


@torch.inference_mode()
def run_joint_batch(
    model: nn.Module,
    target_layers: List[int],
    packs: Dict[int, Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]]],
    tokens: torch.Tensor,   # (B, T)
    gold: torch.Tensor,     # (B,)
    offset: int,
) -> List[Dict[str, Any]]:
    """Run all 18 branches simultaneously across target_layers with natural downstream routing."""
    base = model.model
    B, T = tokens.shape
    A = len(BRANCHES)
    K = base.layers[target_layers[0]].mlp.top_k

    # Precompute budget list per row (length B * A) for each target layer index (0, 1, 2)
    budgets_by_layer: Dict[int, List[Optional[int]]] = {}
    for l_pos, l_idx in enumerate(target_layers):
        b_list: List[Optional[int]] = []
        for _bi in range(B):
            for _, _, b_tuple in BRANCHES:
                b_list.append(None if b_tuple is None else b_tuple[l_pos])
        budgets_by_layer[l_idx] = b_list

    handles = []

    def _make_hook(l_idx: int):
        b_list = budgets_by_layer[l_idx]
        pack = packs[l_idx]

        def _hook(mod: nn.Module, args: Tuple[Any, ...], outputs: Tuple[torch.Tensor, torch.Tensor]):
            raw, router_logits = outputs
            # router_logits: (B*A*T, E) or (B*A, T, E)
            route = router_logits.reshape(B * A, T, -1)[:, -1].float().softmax(-1)
            w, e = route.topk(K, dim=-1, sorted=True)  # (B*A, K) sorted descending
            if getattr(mod, "norm_topk_prob", False):
                w = w / w.sum(dim=-1, keepdim=True)
            x_last = args[0].reshape(B * A, T, -1)[:, -1]  # (B*A, D)
            y_mixed = _compute_mixed_mlp_last_token(x_last, w, e, b_list, pack)

            out = raw.clone()
            for m, k_hi in enumerate(b_list):
                if k_hi is not None:
                    out[m, -1] = y_mixed[m].to(raw.dtype)
            return out, router_logits

        return _hook

    for l_idx in target_layers:
        handles.append(base.layers[l_idx].mlp.register_forward_hook(_make_hook(l_idx)))

    try:
        result = base(
            input_ids=tokens.repeat_interleave(A, dim=0),
            use_cache=False,
            output_router_logits=True,
            return_dict=True,
        )
        z = model.lm_head(result.last_hidden_state[:, -1]).float().reshape(B, A, -1)
    finally:
        for h in handles:
            h.remove()

    # High-precision log-probabilities & KL(P_BF16 || Q_b)
    p = z.double()
    p = p - p.logsumexp(dim=-1, keepdim=True)
    kl = (p[:, 0:1].exp() * (p[:, 0:1] - p)).sum(dim=-1)  # (B, A)
    hits = p.argmax(dim=-1)  # (B, A)
    nll = -p.gather(-1, gold[:, None, None].expand(B, A, 1)).squeeze(-1)  # (B, A)
    assert torch.isfinite(kl).all(), "Non-finite KL detected"

    # Downstream routing drift vs A1 (0,0,0) across layers > target_layers[0]
    drift_list = []
    router_logits_all = getattr(result, "router_logits", None) or ()
    for li, r_log in enumerate(router_logits_all):
        if li <= target_layers[0]:
            continue
        top = r_log.detach().reshape(B, A, T, -1)[:, :, -1].float().softmax(-1).topk(K, dim=-1).indices
        # Compare each arm vs arm 1 = A1 (0,0,0)
        frac_replaced = 1.0 - (top[:, :, :, None] == top[:, 1:2, None, :]).any(dim=-1).float().mean(dim=-1)
        drift_list.append(frac_replaced)
    drift = torch.stack(drift_list, dim=0).mean(dim=0) if drift_list else torch.zeros((B, A), device=z.device)

    rows: List[Dict[str, Any]] = []
    for bi in range(B):
        kl_000 = float(kl[bi, 1].item())
        nll_000 = float(nll[bi, 1].item())
        ref_top = int(hits[bi, 0].item())
        low_top = int(hits[bi, 1].item())
        noise_val = float(abs(kl[bi, 1].item() - kl[bi, -1].item()))
        null_flip = int(hits[bi, 1].item() != hits[bi, -1].item())

        for ai, (code, bname, b_tuple) in enumerate(BRANCHES):
            kl_b = float(kl[bi, ai].item())
            nll_b = float(nll[bi, ai].item())
            top_b = int(hits[bi, ai].item())
            budget = sum(b_tuple) if b_tuple is not None else -1
            l1_k = b_tuple[0] if b_tuple is not None else -1
            l7_k = b_tuple[1] if b_tuple is not None else -1
            l14_k = b_tuple[2] if b_tuple is not None else -1

            rows.append({
                "context": offset + bi,
                "code": code,
                "branch": bname,
                "l1_k": l1_k,
                "l7_k": l7_k,
                "l14_k": l14_k,
                "budget": budget,
                "target": int(gold[bi].item()),
                "ref_top": ref_top,
                "low_top": low_top,
                "branch_top": top_b,
                "kl_vs_bf16": kl_b,
                "kl_000": kl_000,
                "gain": kl_000 - kl_b,
                "nll": nll_b,
                "nll_000": nll_000,
                "nll_gain": nll_000 - nll_b,
                "top1_match_bf16": int(top_b == ref_top),
                "recover": int(top_b == ref_top) - int(low_top == ref_top),
                "route_change_vs_000": float(drift[bi, ai].item()),
                "noise": noise_val,
                "null_flip": null_flip,
            })
    return rows


def save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_exp4(rows: List[Dict[str, Any]], out_dir: Path, seed: int = 42, n_boot: int = 20000) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute pre-registered summary table (paired 20,000-bootstrap CIs vs A8 (1,1,1)) and cross-layer interactions."""
    by_code: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for r in rows:
        by_code.setdefault(r["code"], {})[int(r["context"])] = r

    contexts = sorted(by_code["A1"].keys())
    n_ctx = len(contexts)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(n_ctx, size=(n_boot, n_ctx))

    def _vec(code: str, field: str) -> np.ndarray:
        return np.array([float(by_code[code][c][field]) for c in contexts], dtype=np.float64)

    g_uniform = _vec("A8", "gain")  # (1,1,1)

    summary_rows: List[Dict[str, Any]] = []
    for code, bname, b_tuple in BRANCHES:
        g = _vec(code, "gain")
        nll_g = _vec(code, "nll_gain")
        t1 = _vec(code, "top1_match_bf16")
        rec = _vec(code, "recover")
        rc = _vec(code, "route_change_vs_000")
        budget = sum(b_tuple) if b_tuple is not None else 0

        diff_uni = g - g_uniform
        ci_lo, ci_hi = np.quantile(diff_uni[boot_idx].mean(axis=1), [0.025, 0.975])
        k_worst = max(1, int(math.ceil(0.05 * n_ctx)))
        worst_5pct = float(np.sort(g)[:k_worst].mean())

        summary_rows.append({
            "code": code,
            "branch": bname,
            "budget": budget if b_tuple is not None else -1,
            "n_context": n_ctx,
            "mean_kl": float(_vec(code, "kl_vs_bf16").mean()),
            "gain": float(g.mean()),
            "median_gain": float(np.median(g)),
            "efficiency": float(g.mean() / budget) if budget > 0 else float("nan"),
            "vs_uniform_111": float(diff_uni.mean()),
            "ci95_low_vs_111": float(ci_lo),
            "ci95_high_vs_111": float(ci_hi),
            "win_rate_vs_111": float((diff_uni > 0).mean()),
            "nll_gain": float(nll_g.mean()),
            "top1_match_bf16": float(t1.mean()),
            "recover": float(rec.mean()),
            "harm_rate": float((g < 0).mean()),
            "worst_5pct_gain": worst_5pct,
            "route_change_vs_000": float(rc.mean()),
        })

    save_csv(out_dir / "summary.csv", summary_rows)

    # Cross-layer interaction effects
    g100, g010, g001 = _vec("A2", "gain"), _vec("A3", "gain"), _vec("A4", "gain")
    g110, g101, g011 = _vec("A5", "gain"), _vec("A6", "gain"), _vec("A7", "gain")
    g111 = _vec("A8", "gain")
    g003, g102, g008, g888 = _vec("B2", "gain"), _vec("B3", "gain"), _vec("C1", "gain"), _vec("C2", "gain")

    inter_defs = [
        ("I_1_7", "G(110) - G(100) - G(010)", g110 - g100 - g010),
        ("I_1_14", "G(101) - G(100) - G(001)", g101 - g100 - g001),
        ("I_7_14", "G(011) - G(010) - G(001)", g011 - g010 - g001),
        ("I_1_7_14_3way", "G(111)-G(110)-G(101)-G(011)+G(100)+G(010)+G(001)", g111 - g110 - g101 - g011 + g100 + g010 + g001),
        ("Total_NonAdd_111", "G(111) - [G(100)+G(010)+G(001)]", g111 - (g100 + g010 + g001)),
        ("PRIMARY_B2_vs_A8", "G(003) - G(111)", g003 - g111),
        ("EXPLORE_B3_vs_A8", "G(102) - G(111)", g102 - g111),
        ("EXPLORE_A6_vs_A8", "G(101) - G(111)", g101 - g111),
        ("EXPLORE_A4_vs_A8", "G(001) - G(111)", g001 - g111),
        ("EXPLORE_C1_vs_A8", "G(008) - G(111)", g008 - g111),
        ("EXPLORE_C1_vs_C2", "G(008) - G(888)", g008 - g888),
    ]
    inter_rows: List[Dict[str, Any]] = []
    for name, formula, vec in inter_defs:
        lo, hi = np.quantile(vec[boot_idx].mean(axis=1), [0.025, 0.975])
        inter_rows.append({
            "contrast": name,
            "formula": formula,
            "mean": float(vec.mean()),
            "median": float(np.median(vec)),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "pos_frac": float((vec > 0).mean()),
        })
    save_csv(out_dir / "interactions.csv", inter_rows)

    print("\n=== Experiment 4 Summary (N={} contexts, 20,000 paired bootstrap) ===".format(n_ctx))
    print(f"{'Code':4} {'Branch':10} {'Bdg':>3} {'MeanGain':>10} {'Eff/Bdg':>9} {'vs(1,1,1) [95% CI]':>30} {'ΔNLL':>9} {'Top1':>6} {'Harm':>6} {'W5%':>9}")
    for r in summary_rows:
        eff_s = f"{r['efficiency']:9.5f}" if not math.isnan(r["efficiency"]) else "      nan"
        ci_s = f"{r['vs_uniform_111']:+.5f} [{r['ci95_low_vs_111']:+.5f},{r['ci95_high_vs_111']:+.5f}]"
        print(
            f"{r['code']:4} {r['branch']:10} {r['budget']:3d} {r['gain']:+10.5f} {eff_s} "
            f"{ci_s:>30} {r['nll_gain']:+9.5f} {r['top1_match_bf16']:6.1%} {r['harm_rate']:6.1%} {r['worst_5pct_gain']:+9.5f}"
        )

    print("\n=== Pre-Registered Primary Contrast & Cross-Layer Interactions ===")
    for ir in inter_rows:
        print(f"  {ir['contrast']:18s}: {ir['mean']:+.5f} [{ir['ci95_low']:+.5f}, {ir['ci95_high']:+.5f}] (pos={ir['pos_frac']:.1%}) | {ir['formula']}")

    max_noise = max(float(r["noise"]) for r in rows)
    n_flips = sum(int(r["null_flip"]) for r in rows if r["code"] == "A1")
    med_gain = float(np.median([abs(float(r["gain"])) for r in rows if r["code"] not in ("A0", "A1", "C3")]))
    print(f"\nNumerical check: max duplicate |ΔKL|={max_noise:.3e}, null_flips={n_flips}/{n_ctx}, median |gain|={med_gain:.5f}")
    return summary_rows, inter_rows


class _MiniMockExpert(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniMockMoEBlock(nn.Module):
    def __init__(self, d: int, h: int, n_exp: int = 16, top_k: int = 8) -> None:
        super().__init__()
        self.top_k = top_k
        self.norm_topk_prob = False
        self.gate = nn.Linear(d, n_exp, bias=False)
        self.experts = nn.ModuleList([_MiniMockExpert(d, h) for _ in range(n_exp)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        logits = self.gate(x)
        probs = logits.float().softmax(-1)
        w, idx = probs.topk(self.top_k, dim=-1, sorted=True)
        out = torch.zeros_like(x)
        for b in range(B):
            for t in range(T):
                acc = torch.zeros(D, device=x.device, dtype=x.dtype)
                for j in range(self.top_k):
                    acc = acc + w[b, t, j].to(x.dtype) * self.experts[int(idx[b, t, j].item())](x[b, t])
                out[b, t] = acc
        return out, logits.reshape(B * T, -1)


class _MiniMockLayer(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.mlp = _MiniMockMoEBlock(d, h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y, rlog = self.mlp(x)
        return x + y, rlog


class _MiniMockBackbone(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 32, h: int = 16, n_layers: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_MiniMockLayer(d, h) for _ in range(n_layers)])

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, output_router_logits: bool = True, return_dict: bool = True):
        x = self.embed(input_ids)
        rlogs = []
        for layer in self.layers:
            x, rl = layer(x)
            rlogs.append(rl)

        class _Out:
            def __init__(self, h, r):
                self.last_hidden_state = h
                self.router_logits = tuple(r)

        return _Out(x, rlogs)


class _MiniMockOLMoE(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 32, h: int = 16, n_layers: int = 16) -> None:
        super().__init__()
        self.model = _MiniMockBackbone(vocab, d, h, n_layers)
        self.lm_head = nn.Linear(d, vocab, bias=False)


def run_experiment4(
    *,
    n: int = 128,
    start: int = 24,
    width: int = 48,
    batch: int = 1,
    seed: int = 42,
    output_dir: str = "/content/exp4_formal",
    use_mock: bool = False,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision("highest")

    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    if use_mock:
        device = torch.device("cpu")
        model = _MiniMockOLMoE().eval().requires_grad_(False)
        seq = torch.randint(0, 128, (n, width + 1), dtype=torch.long)
        selected = [(i, 0) for i in range(start, start + n)]
        meta: Dict[str, Any] = dict(
            experiment="Exp4_CrossLayer_Joint_Precision_Allocation",
            model="MiniMockOLMoE",
            revision="mock",
            data="mock",
            data_revision="mock",
            split="test",
            row_and_offset=selected,
            layers=TARGET_LAYERS,
            n=n,
            start=start,
            width=width,
            batch=batch,
            seed=seed,
            torch=torch.__version__,
            transformers="mock",
            gpu="CPU_MOCK",
            branches=[{"code": c, "name": nm, "budget": list(bt) if bt is not None else None} for c, nm, bt in BRANCHES],
        )
    else:
        import pyarrow.parquet as pq
        import transformers
        from huggingface_hub import dataset_info, hf_hub_download, model_info
        from transformers import AutoTokenizer, OlmoeForCausalLM

        assert torch.cuda.is_available(), "CUDA GPU required for formal Exp4 run"
        device = torch.device("cuda")
        model_id = "allenai/OLMoE-1B-7B-0924-Instruct"
        data_id = "Salesforce/wikitext"
        mr = model_info(model_id).sha
        dr = dataset_info(data_id).sha
        tok = AutoTokenizer.from_pretrained(model_id, revision=mr)
        pq_path = hf_hub_download(data_id, "wikitext-2-raw-v1/test-00000-of-00001.parquet", revision=dr, repo_type="dataset")
        texts = pq.read_table(pq_path, columns=["text"])["text"].to_pylist()
        indices = list(range(len(texts)))
        random.Random(seed).shuffle(indices)
        windows, selected = [], []
        for i in indices:
            if not texts[i].strip():
                continue
            ids = tok.encode(texts[i], add_special_tokens=False)
            if len(ids) < width + 1:
                continue
            j = random.Random(seed + i).randrange(len(ids) - width)
            selected.append((i, j))
            windows.append(ids[j : j + width + 1])
            if len(windows) == start + n:
                break
        assert len(windows) == start + n, f"Found only {len(windows)} valid rows, needed {start + n}"
        seq = torch.tensor(windows[start:], device=device)

        model = OlmoeForCausalLM.from_pretrained(
            model_id,
            revision=mr,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).eval().requires_grad_(False)
        assert len(model.model.layers) == 16 and model.config.num_experts_per_tok == 8
        assert len(model.model.layers[0].mlp.experts) == 64

        meta = dict(
            experiment="Exp4_CrossLayer_Joint_Precision_Allocation",
            model=model_id,
            revision=mr,
            data=data_id,
            data_revision=dr,
            split="test",
            row_and_offset=selected[start:],
            layers=TARGET_LAYERS,
            n=n,
            start=start,
            width=width,
            batch=batch,
            seed=seed,
            torch=torch.__version__,
            transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(),
            mode="joint 3-layer final position, two-stage uncalibrated RVQ (2 to 4), natural routing",
            quant="4D, K256, shared per projection, row RMS, 32768 samples, 8 Lloyd iterations per stage",
            branches=[{"code": c, "name": nm, "budget": list(bt) if bt is not None else None} for c, nm, bt in BRANCHES],
        )
        print(f"[Exp4] Loaded {model_id} ({mr[:8]}) | GPU={meta['gpu']} | Allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB")

    # Build codebooks ONCE for all 3 target layers with exact Exp3 seeds
    t_pack = time.perf_counter()
    packs: Dict[int, Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]]] = {}
    cb_hashes: Dict[str, str] = {}
    for l_idx in TARGET_LAYERS:
        torch.manual_seed(seed + l_idx)
        p_l, h_l = pack_layer(model.model.layers[l_idx].mlp, nfit=256 if use_mock else 32768)
        packs[l_idx] = p_l
        cb_hashes[f"layer_{l_idx}"] = h_l
        print(f"[Exp4] Packed Layer {l_idx:2d} codebook (sha256[:16]={h_l}, {time.perf_counter()-t_pack:.1f}s)")
    meta["codebook_hashes"] = cb_hashes
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    all_rows: List[Dict[str, Any]] = []
    for i in range(0, n, batch):
        data = seq[i : i + batch]
        batch_rows = run_joint_batch(model, TARGET_LAYERS, packs, data[:, :-1], data[:, -1], offset=i)
        all_rows.extend(batch_rows)
        if (i // batch) % 8 == 0 or i + len(data) == n:
            save_csv(run_dir / "branches.csv", all_rows)
            peak_str = f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB" if device.type == "cuda" else "CPU"
            print(
                f"[Exp4] Context {i+len(data):3d}/{n} | rows={len(all_rows):4d} | "
                f"{time.perf_counter()-t0:.1f}s | peak={peak_str}",
                flush=True,
            )

    assert len(all_rows) == n * len(BRANCHES)
    meta["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    meta["pack_sec"] = round(t_pack - t0 + (t0 - t_pack), 2)
    meta["peak_allocated_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3) if device.type == "cuda" else 0.0
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    summarize_exp4(all_rows, run_dir, seed=seed, n_boot=2000 if use_mock else 20000)

    archive_path = Path(shutil.make_archive(str(run_dir), "zip", run_dir))
    print(f"\n✅ Exp4 results archive -> {archive_path}")
    return archive_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 4: Cross-Layer Joint Precision Allocation")
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--start", type=int, default=24)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="/content/exp4_formal")
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment4(
        n=args.n,
        start=args.start,
        width=args.width,
        batch=args.batch,
        seed=args.seed,
        output_dir=args.output_dir,
        use_mock=args.mock,
    )
