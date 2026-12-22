"""
Experiment 1: Token-Level Entropy-Gated Elastic Precision Switching
("一目十行 + 字斟句酌" on a SINGLE Progressive RVQ-LUT Weight Set)

Validates that on ONE 3.20 GB Joint Matryoshka RVQ-LUT weight set (0 extra VRAM),
routing each token dynamically between 2-bit (stage=1, 2.26 bpw) and 4-bit (stage=2, 4.26 bpw)
using the 2-bit predictive Shannon entropy H(p_2bit) yields a strictly superior
Quality-vs-Bandwidth Pareto frontier compared to static quantization or random switching.

Two complementary evaluations in one run:
  1. Benchmark A (Teacher-Forced Entropy-Gated vs Random Switching Ablation on Task A):
     - Evaluates ~100 samples (~5k tokens) in seconds.
     - Sweeps entropy thresholds tau and compares Entropy-Gated vs Random Switching
       at the EXACT same 2-bit token ratio (proving entropy gating targets the right tokens!).
  2. Benchmark B (Real End-to-End Autoregressive CoT Generation on GSM8K):
     - Runs batched autoregressive greedy decoding with on-GPU progressive RVQ-LUT
       switching (stage=1 <-> stage=2 in microseconds, < 6 GB VRAM on L4).
     - Measures GSM8K Exact-Match Accuracy, Token Agreement with Pure 4-bit,
       % 2-bit Tokens, Effective Bit-Width (Progressive Incremental & Conservative 2-Pass),
       and HBM Bandwidth Saved (%).

Usage:
  # Local CPU mock sanity test
  python scripts/eval_entropy_switching.py --mock --output_dir ./outputs/exp1_mock

  # Colab L4 real experiment on OLMoE-1B-7B
  python scripts/eval_entropy_switching.py \
      --model allenai/OLMoE-1B-7B-0924-Instruct \
      --output_dir /content/drive/MyDrive/MoE_LUT_Experiment/outputs/exp1_entropy_switching
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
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

from scripts.eval_rvq_speculative import _extract_logits
from scripts.finetune_vq_codebook import _collect_layer_io, _differentiable_dequant, _find_moe_blocks
from src.dataset_loader import SimpleMockTokenizer, build_dataloaders
from src.eval_metrics import evaluate_nll
from src.vq_lut_experts import VQCompressedTensor, quantize_tensor_vq_lut
from train import MockMoEForCausalLM, _resolve_model_for_drive_fuse


BPW_2BIT = 2.26
BPW_4BIT = 4.26


# ---------------------------------------------------------------------------
# On-GPU Progressive RVQ-LUT Engine (0 extra VRAM, microsecond stage switch)
# ---------------------------------------------------------------------------

def _fast_dequant(
    w_base: torch.Tensor,
    orig_shape: Tuple[int, ...],
    codebooks: List[torch.Tensor],
    indices: List[torch.Tensor],
    row_scales: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fast inference LUT gather using int32 F.embedding (2x less index bandwidth than int64)."""
    acc = None
    for cb, idx in zip(codebooks, indices):
        gathered = F.embedding(idx.int(), cb)
        acc = gathered if acc is None else (acc + gathered)
    flat_last = acc.reshape(orig_shape[:-1] + (-1,))
    if flat_last.shape[-1] != orig_shape[-1]:
        flat_last = flat_last[..., : orig_shape[-1]]
    return (w_base + flat_last * row_scales).to(dtype=out_dtype)


class ProgressiveRVQLayerState:
    """Holds compressed RVQ-LUT tensors (idx1, idx2, C1, C2, scales, w_base) for one MoE layer.

    Total GPU memory across all 16 OLMoE layers is ~3.20 GB (vs 12.29 GB BF16).
    Switching between 2-bit (stage=1) and 4-bit (stage=2) is a single integer flip.
    """

    def __init__(self, kind: str, param_specs: List[Dict[str, Any]], device: torch.device) -> None:
        self.kind = kind
        self.device = device
        self.param_specs = param_specs

    @torch.no_grad()
    def materialize(self, num_stages: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        if self.kind == "fused_3d":
            for spec in self.param_specs:
                if spec["split"]:
                    g, u = spec["g"], spec["u"]
                    g_hat = _fast_dequant(
                        g["w_base"], g["orig_shape"], g["codebooks"][:num_stages],
                        g["indices"][:num_stages], g["scales"], g["dtype"],
                    )
                    u_hat = _fast_dequant(
                        u["w_base"], u["orig_shape"], u["codebooks"][:num_stages],
                        u["indices"][:num_stages], u["scales"], u["dtype"],
                    )
                    out[spec["key"]] = torch.cat([g_hat, u_hat], dim=1)
                else:
                    q = spec["q"]
                    out[spec["key"]] = _fast_dequant(
                        q["w_base"], q["orig_shape"], q["codebooks"][:num_stages],
                        q["indices"][:num_stages], q["scales"], q["dtype"],
                    )
        else:
            for spec in self.param_specs:
                q = spec["q"]
                w_hat = _fast_dequant(
                    q["w_base"], q["orig_shape"], q["codebooks"][:num_stages],
                    q["indices"][:num_stages], q["scales"], q["dtype"],
                )
                attr = spec["attr"]
                for ei in range(w_hat.shape[0]):
                    out[f"experts.{ei}.{attr}.weight"] = w_hat[ei]
        return out


def _free_block_expert_weights(
    blk: nn.Module, kind: str, state: ProgressiveRVQLayerState
) -> None:
    """Release original BF16 expert weight tensors for one block to keep VRAM low."""
    if kind == "fused_3d":
        for spec in state.param_specs:
            pname = spec["key"].split(".", 1)[1]
            old_p = blk.experts._parameters[pname]
            if old_p.numel() > 0:
                blk.experts._parameters[pname] = nn.Parameter(
                    torch.empty(0, dtype=old_p.dtype, device=old_p.device), requires_grad=False
                )
    else:
        for spec in state.param_specs:
            attr = spec["attr"]
            for exp in blk.experts:
                lin = getattr(exp, attr)
                old_p = lin._parameters["weight"]
                if old_p.numel() > 0:
                    lin._parameters["weight"] = nn.Parameter(
                        torch.empty(0, dtype=old_p.dtype, device=old_p.device), requires_grad=False
                    )


class ProgressiveRVQController:
    """Attaches lightweight pre/post hooks to MoE blocks so each layer dequantizes on-the-fly
    from compressed GPU RVQ-LUT buffers at `self.num_stages` (1 = 2-bit, 2 = 4-bit).

    Frees original BF16 expert weights on attach so peak GPU VRAM stays < 6 GB on L4.
    """

    def __init__(
        self,
        moe_blocks: List[Tuple[str, nn.Module, str]],
        layer_states: List[ProgressiveRVQLayerState],
    ) -> None:
        self.moe_blocks = moe_blocks
        self.layer_states = layer_states
        self.num_stages: int = 2
        self.pinned_stage: Optional[int] = None
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._dummy_tensors: List[Tuple[nn.Module, str, torch.Tensor]] = []

    def set_stage(self, num_stages: int) -> None:
        if num_stages not in (1, 2):
            raise ValueError(f"num_stages must be 1 or 2, got {num_stages}")
        if self.pinned_stage is not None and self.pinned_stage != num_stages:
            self.unpin()
        self.num_stages = num_stages

    @torch.no_grad()
    def pin_stage(self, num_stages: int) -> None:
        """Materialize all layers ONCE for pure-stage evaluation (40x faster than per-step dequant)."""
        if self.pinned_stage == num_stages:
            return
        self.num_stages = num_stages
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
        """Release pinned materialized weights and return to low-VRAM dynamic per-layer mode."""
        if self.pinned_stage is None:
            return
        self.pinned_stage = None
        for (_, blk, kind), state in zip(self.moe_blocks, self.layer_states):
            _free_block_expert_weights(blk, kind, state)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def attach(self) -> None:
        """Free any remaining original BF16 expert params and register on-the-fly dequant hooks."""
        for (_, blk, kind), state in zip(self.moe_blocks, self.layer_states):
            _free_block_expert_weights(blk, kind, state)

            def _make_hooks(blk_ref: nn.Module, kind_ref: str, state_ref: ProgressiveRVQLayerState):
                def _pre_hook(_module, _inputs):
                    if self.pinned_stage is not None:
                        return
                    w_map = state_ref.materialize(self.num_stages)
                    if kind_ref == "fused_3d":
                        for k, v in w_map.items():
                            pname = k.split(".", 1)[1]
                            blk_ref.experts._parameters[pname] = nn.Parameter(v, requires_grad=False)
                    else:
                        for k, v in w_map.items():
                            parts = k.split(".")
                            ei, attr = int(parts[1]), parts[2]
                            getattr(blk_ref.experts[ei], attr)._parameters["weight"] = nn.Parameter(
                                v, requires_grad=False
                            )

                def _post_hook(_module, _inputs, _output):
                    if self.pinned_stage is not None:
                        return
                    if kind_ref == "fused_3d":
                        for spec in state_ref.param_specs:
                            pname = spec["key"].split(".", 1)[1]
                            old_p = blk_ref.experts._parameters[pname]
                            blk_ref.experts._parameters[pname] = nn.Parameter(
                                torch.empty(0, dtype=old_p.dtype, device=old_p.device), requires_grad=False
                            )
                    else:
                        for spec in state_ref.param_specs:
                            attr = spec["attr"]
                            for exp in blk_ref.experts:
                                lin = getattr(exp, attr)
                                old_p = lin._parameters["weight"]
                                lin._parameters["weight"] = nn.Parameter(
                                    torch.empty(0, dtype=old_p.dtype, device=old_p.device), requires_grad=False
                                )

                return _pre_hook, _post_hook

            pre_h, post_h = _make_hooks(blk, kind, state)
            self._handles.append(blk.register_forward_pre_hook(pre_h))
            self._handles.append(blk.register_forward_hook(post_h))

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@torch.no_grad()
def _estimate_layer_channel_weights(
    mlp_block: nn.Module,
    kind: str,
    layer_io: List[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute per-input-channel activation saliency E[x^2] for (gate/up, down) projections."""
    if not layer_io:
        return None, None
    # Gate/Up input saliency directly from captured MoE block inputs
    x_list = [x.reshape(-1, x.shape[-1]).float() for x, _ in layer_io]
    x_all = torch.cat(x_list, dim=0)  # (T, D)
    in_w = x_all.pow(2).mean(dim=0).to(device)  # (D,)

    # Down-proj input saliency from SiLU(gate(x)) * up(x) on a compact token subsample
    down_w: Optional[torch.Tensor] = None
    try:
        x_sub = x_all[: min(128, x_all.shape[0])].to(device)  # (T_sub, D)
        if kind == "fused_3d":
            pdict = dict(mlp_block.experts.named_parameters(recurse=False))
            for pname, p in pdict.items():
                if "gate_up" in pname and p.ndim == 3 and p.shape[1] % 2 == 0 and p.shape[1] >= p.shape[2]:
                    g, u = torch.chunk(p.data.to(device=device, dtype=torch.float32), 2, dim=1)
                    # Sample up to 16 experts for fast, low-VRAM intermediate RMS estimate
                    step = max(1, g.shape[0] // 16)
                    g_s, u_s = g[::step], u[::step]
                    h_g = torch.einsum("td,eid->tei", x_sub, g_s)
                    h_u = torch.einsum("td,eid->tei", x_sub, u_s)
                    h_mid = F.silu(h_g) * h_u
                    down_w = h_mid.pow(2).mean(dim=(0, 1))  # (I,)
                    break
        else:
            first_exp = mlp_block.experts[0]
            if hasattr(first_exp, "gate_proj") and hasattr(first_exp, "up_proj"):
                step = max(1, len(mlp_block.experts) // 16)
                sq_acc = None
                cnt = 0
                for exp in mlp_block.experts[::step]:
                    g_w = exp.gate_proj.weight.data.to(device=device, dtype=torch.float32)
                    u_w = exp.up_proj.weight.data.to(device=device, dtype=torch.float32)
                    h_mid = F.silu(F.linear(x_sub, g_w)) * F.linear(x_sub, u_w)
                    s = h_mid.pow(2).mean(dim=0)
                    sq_acc = s if sq_acc is None else (sq_acc + s)
                    cnt += 1
                if sq_acc is not None and cnt > 0:
                    down_w = sq_acc / cnt
    except Exception:
        down_w = None

    return in_w, down_w


def _matryoshka_calibrate_compressed_layer(
    mlp_block: nn.Module,
    kind: str,
    layer_io: List[Tuple[torch.Tensor, torch.Tensor]],
    *,
    ft_steps: int = 25,
    lr: float = 3e-3,
    lambda_2bit: float = 0.5,
    device: torch.device,
    use_act_weight: bool = True,
) -> ProgressiveRVQLayerState:
    """Joint Matryoshka codebook calibration returning compact GPU-resident RVQ-LUT state."""
    param_specs: List[Dict[str, Any]] = []
    trainable_params: List[nn.Parameter] = []
    in_w, down_w = (
        _estimate_layer_channel_weights(mlp_block, kind, layer_io, device)
        if use_act_weight
        else (None, None)
    )

    def _quantize_one(W: torch.Tensor, cw: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        W_dev = W.detach().to(device=device, dtype=torch.float32)
        w_base = W_dev.mean(dim=0, keepdim=True)
        dW = W_dev - w_base
        vq: VQCompressedTensor = quantize_tensor_vq_lut(
            dW, vec_dim=4, num_stages=2, num_iters=10, channel_weights=cw
        )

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
                param_specs.append({"key": full_key, "split": True, "g": _quantize_one(g, in_w), "u": _quantize_one(u, in_w)})
            else:
                cw = down_w if (down_w is not None and param.shape[-1] == down_w.numel()) else in_w
                param_specs.append({"key": full_key, "split": False, "q": _quantize_one(param.data, cw)})
    else:
        first_exp = mlp_block.experts[0]
        for attr in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
            sub = getattr(first_exp, attr, None)
            if isinstance(sub, nn.Linear):
                stacked = torch.stack([getattr(e, attr).weight.data for e in mlp_block.experts], dim=0)
                cw = down_w if ("down" in attr or attr == "w2") else in_w
                param_specs.append({"attr": attr, "q": _quantize_one(stacked, cw)})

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

    # Sequential backward for 4-bit then 2-bit (halves peak VRAM on L4 22GB)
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

    # Pack compact detached FP16/uint8 state on device for fast on-the-fly inference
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

    return ProgressiveRVQLayerState(kind=kind, param_specs=packed_specs, device=device)


# ---------------------------------------------------------------------------
# Benchmark A: Teacher-Forced Entropy-Gated vs Random Switching Ablation
# ---------------------------------------------------------------------------

def _shannon_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Compute per-token Shannon entropy H(p) = -sum(p * log(p)) in nats."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    p = log_p.exp()
    return -(p * log_p).sum(dim=-1)


def _compute_bpw_metrics(frac_2bit: float) -> Dict[str, float]:
    eff_prog = frac_2bit * BPW_2BIT + (1.0 - frac_2bit) * BPW_4BIT
    hbm_saved_prog = (1.0 - eff_prog / BPW_4BIT) * 100.0
    eff_twopass = frac_2bit * BPW_2BIT + (1.0 - frac_2bit) * (BPW_2BIT + BPW_4BIT)
    hbm_saved_twopass = (1.0 - eff_twopass / BPW_4BIT) * 100.0
    return {
        "pct_2bit_tokens": round(frac_2bit * 100.0, 2),
        "eff_bpw_progressive": round(eff_prog, 3),
        "hbm_saved_progressive_pct": round(hbm_saved_prog, 2),
        "eff_bpw_naive_twopass": round(eff_twopass, 3),
        "hbm_saved_naive_twopass_pct": round(hbm_saved_twopass, 2),
    }


@torch.no_grad()
def evaluate_teacher_forced_pareto(
    model: nn.Module,
    controller: ProgressiveRVQController,
    eval_loader: Any,
    base_nll: float,
    thresholds: List[float],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Evaluate exact per-token NLL & Top-1 agreement with 4-bit across entropy thresholds,
    and compare against Random Switching at the exact same % 2-bit ratio (ablation).
    """
    model.eval()
    entropies_all: List[torch.Tensor] = []
    nll2_all: List[torch.Tensor] = []
    nll4_all: List[torch.Tensor] = []
    match2_vs_4_all: List[torch.Tensor] = []

    # Collect per-token stats for 2-bit and 4-bit over eval_loader
    batches = list(eval_loader)
    per_batch_2bit: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    controller.pin_stage(1)
    for batch in batches:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits2 = _extract_logits(model(input_ids=input_ids))
        shift_logits2 = logits2[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        mask = shift_labels != -100
        if not mask.any():
            per_batch_2bit.append((torch.empty(0), torch.empty(0), torch.empty(0, dtype=torch.long)))
            continue
        flat_l2 = shift_logits2[mask]
        flat_y = shift_labels[mask]
        ent = _shannon_entropy(flat_l2).cpu()
        nll2 = F.cross_entropy(flat_l2.float(), flat_y, reduction="none").cpu()
        pred2 = flat_l2.argmax(dim=-1).cpu()
        per_batch_2bit.append((ent, nll2, pred2))

    controller.pin_stage(2)
    for bi, batch in enumerate(batches):
        ent, nll2, pred2 = per_batch_2bit[bi]
        if ent.numel() == 0:
            continue
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits4 = _extract_logits(model(input_ids=input_ids))
        shift_logits4 = logits4[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        mask = shift_labels != -100
        flat_l4 = shift_logits4[mask]
        flat_y = shift_labels[mask]
        nll4 = F.cross_entropy(flat_l4.float(), flat_y, reduction="none").cpu()
        pred4 = flat_l4.argmax(dim=-1).cpu()

        entropies_all.append(ent)
        nll2_all.append(nll2)
        nll4_all.append(nll4)
        match2_vs_4_all.append((pred2 == pred4).float())

    H = torch.cat(entropies_all)
    nll2_vec = torch.cat(nll2_all)
    nll4_vec = torch.cat(nll4_all)
    agree2_vec = torch.cat(match2_vs_4_all)
    n_tok = H.numel()

    gen = torch.Generator().manual_seed(42)
    rand_u = torch.rand(n_tok, generator=gen)

    rows: List[Dict[str, Any]] = []
    sweep_points: List[Tuple[str, Optional[float]]] = [("pure_4bit", -1.0)]
    for tau in thresholds:
        sweep_points.append((f"entropy_tau_{tau:.2f}", tau))
    sweep_points.append(("pure_2bit", float("inf")))

    for label, tau in sweep_points:
        if tau is not None and tau < 0:
            use_2bit = torch.zeros(n_tok, dtype=torch.bool)
        elif tau is not None and math.isinf(tau):
            use_2bit = torch.ones(n_tok, dtype=torch.bool)
        else:
            use_2bit = H <= float(tau)

        frac_2bit = float(use_2bit.float().mean().item())
        mixed_nll = float(torch.where(use_2bit, nll2_vec, nll4_vec).mean().item())
        mixed_agree = float(torch.where(use_2bit, agree2_vec, torch.ones_like(agree2_vec)).mean().item())

        # Matched-ratio Random Switching ablation
        rand_use_2bit = rand_u < frac_2bit
        rand_nll = float(torch.where(rand_use_2bit, nll2_vec, nll4_vec).mean().item())
        rand_agree = float(torch.where(rand_use_2bit, agree2_vec, torch.ones_like(agree2_vec)).mean().item())

        row = {
            "mode": label,
            "entropy_threshold": None if (tau is None or tau < 0 or math.isinf(tau)) else round(float(tau), 3),
            "num_tokens": int(n_tok),
            **_compute_bpw_metrics(frac_2bit),
            "entropy_gated_nll": round(mixed_nll, 4),
            "entropy_gated_recovery_pct": round(100.0 * base_nll / max(mixed_nll, 1e-6), 2),
            "entropy_gated_agree_with_4bit_pct": round(mixed_agree * 100.0, 2),
            "random_switch_nll": round(rand_nll, 4),
            "random_switch_recovery_pct": round(100.0 * base_nll / max(rand_nll, 1e-6), 2),
            "random_switch_agree_with_4bit_pct": round(rand_agree * 100.0, 2),
            "entropy_gain_nll": round(rand_nll - mixed_nll, 4),
        }
        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Benchmark B: Real Autoregressive CoT Generation on GSM8K
# ---------------------------------------------------------------------------

_GSM8K_FEW_SHOT = (
    "Solve the math problem step by step and write the final numeric answer after '#### '.\n\n"
    "Question: Janet has 3 apples and buys 5 more. How many apples does she have now?\n"
    "Answer: Janet starts with 3 apples and buys 5 more, so 3 + 5 = 8. #### 8\n\n"
    "Question: A store sells 4 boxes with 6 pens each. How many pens in total?\n"
    "Answer: There are 4 boxes with 6 pens each, so 4 * 6 = 24. #### 24\n\n"
)


def _extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract numeric answer after '####' or fallback to the last number in text."""
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    raw = m.group(1) if m else None
    if raw is None:
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
        if not nums:
            return None
        raw = nums[-1]
    cleaned = raw.replace(",", "").strip()
    try:
        val = float(cleaned)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return cleaned


def _format_gsm8k_prompt(question: str, tokenizer: Any) -> str:
    user_msg = (
        "Solve the following math problem step by step. "
        "At the very end, write the final numeric answer on a new line in the exact format: #### <number>\n\n"
        f"Problem: {question}"
    )
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return _GSM8K_FEW_SHOT + f"Question: {question}\nAnswer:"


def _load_gsm8k_problems(num_samples: int, tokenizer: Any, use_mock: bool) -> List[Dict[str, str]]:
    if use_mock:
        return [
            {
                "question": f"What is {i + 2} + {i + 3}?",
                "prompt": _format_gsm8k_prompt(f"What is {i + 2} + {i + 3}?", tokenizer),
                "gold": str(2 * i + 5),
            }
            for i in range(num_samples)
        ]

    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems: List[Dict[str, str]] = []
    for i in range(min(num_samples, len(ds))):
        q = ds[i]["question"].strip()
        gold = _extract_gsm8k_answer(ds[i]["answer"]) or ""
        prompt = _format_gsm8k_prompt(q, tokenizer)
        problems.append({"question": q, "prompt": prompt, "gold": gold})
    return problems


@torch.no_grad()
def _generate_entropy_gated_batch(
    model: nn.Module,
    controller: ProgressiveRVQController,
    tokenizer: Any,
    prompts: List[str],
    *,
    entropy_threshold: Optional[float],  # None -> pure 4-bit; inf -> pure 2-bit; float -> entropy-gated
    max_new_tokens: int,
    device: torch.device,
) -> Tuple[List[str], List[List[int]], int, int]:
    """Autoregressive greedy decoding with token-level entropy-gated 2-bit <-> 4-bit switching."""
    model.eval()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0

    # Left-pad batch so the last position [:, -1] is always the active decode position
    encoded = [tokenizer(p, truncation=True, max_length=320, return_tensors="pt")["input_ids"][0] for p in prompts]
    B = len(encoded)
    max_len = max(t.numel() for t in encoded)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, t in enumerate(encoded):
        L = t.numel()
        input_ids[i, max_len - L :] = t.to(device)
        attn_mask[i, max_len - L :] = 1

    finished = torch.zeros(B, dtype=torch.bool, device=device)
    generated_ids: List[List[int]] = [[] for _ in range(B)]
    tokens_2bit = 0
    tokens_total = 0

    pure_4bit = entropy_threshold is None
    pure_2bit = entropy_threshold is not None and math.isinf(entropy_threshold)

    if pure_4bit:
        controller.pin_stage(2)
    elif pure_2bit:
        controller.pin_stage(1)
    else:
        controller.unpin()

    for _step in range(max_new_tokens):
        if finished.all():
            break

        active_mask = ~finished

        if pure_4bit:
            out4 = model(input_ids=input_ids, attention_mask=attn_mask)
            logits = _extract_logits(out4)[:, -1, :]
            next_tok = logits.argmax(dim=-1)
            tokens_total += int(active_mask.sum().item())
        elif pure_2bit:
            out2 = model(input_ids=input_ids, attention_mask=attn_mask)
            logits = _extract_logits(out2)[:, -1, :]
            next_tok = logits.argmax(dim=-1)
            n_act = int(active_mask.sum().item())
            tokens_2bit += n_act
            tokens_total += n_act
        else:
            # Step 1: Fast 2-bit forward
            controller.set_stage(1)
            out2 = model(input_ids=input_ids, attention_mask=attn_mask)
            logits2 = _extract_logits(out2)[:, -1, :]
            ent = _shannon_entropy(logits2)
            pred2 = logits2.argmax(dim=-1)

            escalate = (ent > float(entropy_threshold)) & active_mask
            stay_2bit = (~escalate) & active_mask
            tokens_2bit += int(stay_2bit.sum().item())
            tokens_total += int(active_mask.sum().item())

            if escalate.any():
                # Step 2: Escalate ONLY the high-entropy samples in this batch to 4-bit!
                controller.set_stage(2)
                esc_idx = torch.nonzero(escalate, as_tuple=False).squeeze(-1)
                out4 = model(input_ids=input_ids[esc_idx], attention_mask=attn_mask[esc_idx])
                pred4 = _extract_logits(out4)[:, -1, :].argmax(dim=-1)
                next_tok = pred2.clone()
                next_tok[esc_idx] = pred4
            else:
                next_tok = pred2

        # Record tokens & stop on EOS or newline-after-answer ("Question:")
        next_tok_write = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
        for i in range(B):
            if not finished[i]:
                tid = int(next_tok[i].item())
                generated_ids[i].append(tid)
                if eos_id is not None and tid == eos_id:
                    finished[i] = True

        input_ids = torch.cat([input_ids, next_tok_write.unsqueeze(1)], dim=1)
        attn_mask = torch.cat([attn_mask, (~finished).long().unsqueeze(1)], dim=1)

    decoded: List[str] = []
    for i in range(B):
        if hasattr(tokenizer, "decode"):
            txt = tokenizer.decode(generated_ids[i], skip_special_tokens=True)
        else:
            txt = " ".join(str(x) for x in generated_ids[i])
        # Stop at next few-shot "Question:" if model keeps generating
        if "Question:" in txt:
            txt = txt.split("Question:", 1)[0]
        decoded.append(txt.strip())

    return decoded, generated_ids, tokens_2bit, tokens_total


def evaluate_gsm8k_entropy_switching(
    model: nn.Module,
    controller: ProgressiveRVQController,
    tokenizer: Any,
    problems: List[Dict[str, str]],
    *,
    thresholds: List[float],
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Run real autoregressive GSM8K evaluation across operating points."""
    sweep_points: List[Tuple[str, Optional[float]]] = [("pure_4bit", None)]
    for tau in thresholds:
        sweep_points.append((f"entropy_tau_{tau:.2f}", tau))
    sweep_points.append(("pure_2bit", float("inf")))

    ref_4bit_answers: Optional[List[Optional[str]]] = None
    ref_4bit_toks: Optional[List[List[int]]] = None
    results: List[Dict[str, Any]] = []

    for label, tau in sweep_points:
        t0 = time.perf_counter()
        all_texts: List[str] = []
        all_toks: List[List[int]] = []
        tot_2bit = 0
        tot_toks = 0

        for start in range(0, len(problems), batch_size):
            batch_probs = problems[start : start + batch_size]
            texts, toks, n2, nt = _generate_entropy_gated_batch(
                model,
                controller,
                tokenizer,
                [p["prompt"] for p in batch_probs],
                entropy_threshold=tau,
                max_new_tokens=max_new_tokens,
                device=device,
            )
            all_texts.extend(texts)
            all_toks.extend(toks)
            tot_2bit += n2
            tot_toks += nt

        preds = [_extract_gsm8k_answer(t) for t in all_texts]
        correct = sum(1 for pred, p in zip(preds, problems) if pred is not None and pred == p["gold"])
        acc = correct / max(len(problems), 1)

        if ref_4bit_answers is None:
            ref_4bit_answers = preds
            ref_4bit_toks = all_toks

        ans_agree = sum(
            1 for pred, ref in zip(preds, ref_4bit_answers) if pred == ref
        ) / max(len(problems), 1)

        # Prefix/position token match rate against pure 4-bit generation
        tok_matches = 0
        tok_denom = 0
        for gen_t, ref_t in zip(all_toks, ref_4bit_toks or []):
            L = max(len(gen_t), len(ref_t), 1)
            tok_denom += L
            tok_matches += sum(1 for a, b in zip(gen_t, ref_t) if a == b)
        tok_agree = tok_matches / max(tok_denom, 1)

        frac_2bit = tot_2bit / max(tot_toks, 1)
        row = {
            "mode": label,
            "entropy_threshold": None if (tau is None or math.isinf(tau)) else round(float(tau), 3),
            "num_problems": len(problems),
            "total_generated_tokens": tot_toks,
            **_compute_bpw_metrics(frac_2bit),
            "gsm8k_correct": correct,
            "gsm8k_accuracy_pct": round(acc * 100.0, 2),
            "answer_agree_with_4bit_pct": round(ans_agree * 100.0, 2),
            "token_agree_with_4bit_pct": round(tok_agree * 100.0, 2),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        results.append(row)
        print(
            f"  [GSM8K | {label:16s}] 2-bit={row['pct_2bit_tokens']:5.1f}% | "
            f"EffBPW={row['eff_bpw_progressive']:.2f} (Saved {row['hbm_saved_progressive_pct']:4.1f}%) | "
            f"Acc={row['gsm8k_accuracy_pct']:5.1f}% ({correct}/{len(problems)}) | "
            f"AnsAgree4b={row['answer_agree_with_4bit_pct']:5.1f}% | {row['elapsed_sec']}s"
        )

    return results


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def run_entropy_switching_experiment(
    model_name: str,
    config_path: str,
    output_dir: str,
    *,
    ft_steps: int = 25,
    calib_batches: int = 12,
    num_gsm8k: int = 24,
    gsm8k_max_new_tokens: int = 220,
    gsm8k_batch_size: int = 24,
    state_cache: Optional[str] = None,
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
        tf_thresholds = [1.0, 3.0, 5.0]
        gen_thresholds = [2.0, 4.5]
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config["datasets"]["task_a"]["max_eval_samples"] = 100
        resolved = _resolve_model_for_drive_fuse(model_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"[Exp1-Entropy] Loading {resolved} in BF16 onto {device}...")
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
        tf_thresholds = [0.05, 0.15, 0.35, 0.70, 1.20, 2.00]
        gen_thresholds = [0.15, 0.45, 0.90]

    train_loader, eval_loader, _, _ = build_dataloaders(
        task="task_a", tokenizer=tokenizer, config=config, train_batch_size=4, eval_batch_size=4, seed=42
    )

    base_nll = float(evaluate_nll(model, eval_loader, device)["nll"])
    print(f"[Exp1-Entropy] Original BF16 Task-A NLL = {base_nll:.4f}")

    moe_blocks = _find_moe_blocks(model)
    if state_cache and os.path.isfile(state_cache):
        print(f"[Exp1-Entropy] Loading cached Matryoshka RVQ-LUT state from {state_cache} ...")
        saved_specs = torch.load(state_cache, map_location=device, weights_only=False)
        layer_states = []
        for (_, blk, kind), pspecs in zip(moe_blocks, saved_specs):
            st = ProgressiveRVQLayerState(kind=kind, param_specs=pspecs, device=device)
            _free_block_expert_weights(blk, kind, st)
            layer_states.append(st)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print(f"[Exp1-Entropy] Collecting calibration I/O for {len(moe_blocks)} MoE layers...")
        layer_ios = _collect_layer_io(model, moe_blocks, train_loader, device, max_batches=calib_batches)

        print(f"[Exp1-Entropy] Running Joint Matryoshka RVQ-LUT Calibration ({ft_steps} steps/layer)...")
        t_cal = time.perf_counter()
        layer_states = []
        for idx, (_, blk, kind) in enumerate(moe_blocks):
            st = _matryoshka_calibrate_compressed_layer(
                blk, kind, layer_ios[idx], ft_steps=ft_steps, lr=3e-3, lambda_2bit=0.5, device=device
            )
            # Immediately free this layer's original BF16 expert weights so VRAM drops monotonically
            _free_block_expert_weights(blk, kind, st)
            layer_states.append(st)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if idx % 4 == 0 or idx == len(moe_blocks) - 1:
                print(f"  [L{idx:02d}] Joint 2-bit + 4-bit calibration packed ({time.perf_counter() - t_cal:.1f}s)")
        del layer_ios
        if state_cache:
            os.makedirs(os.path.dirname(os.path.abspath(state_cache)), exist_ok=True)
            torch.save([st.param_specs for st in layer_states], state_cache)
            print(f"[Exp1-Entropy] Saved Matryoshka RVQ-LUT state cache -> {state_cache}")

    controller = ProgressiveRVQController(moe_blocks, layer_states)
    controller.attach()
    if device.type == "cuda":
        vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
        print(f"[Exp1-Entropy] Attached ProgressiveRVQController -> Live GPU VRAM = {vram_gb:.2f} GB")

    # Benchmark A: Teacher-Forced Entropy-Gated vs Random Switching Ablation
    print("\n[Exp1-Entropy] Benchmark A: Teacher-Forced Entropy-Gated vs Random Switching (Task A)...")
    tf_rows = evaluate_teacher_forced_pareto(
        model, controller, eval_loader, base_nll, tf_thresholds, device
    )
    controller.unpin()
    for r in tf_rows:
        print(
            f"  [TF | {r['mode']:16s}] 2-bit={r['pct_2bit_tokens']:5.1f}% | "
            f"EffBPW={r['eff_bpw_progressive']:.2f} (Saved {r['hbm_saved_progressive_pct']:4.1f}%) | "
            f"EntropyNLL={r['entropy_gated_nll']:.4f} ({r['entropy_gated_recovery_pct']:5.1f}%) vs "
            f"RandomNLL={r['random_switch_nll']:.4f} (Gain={r['entropy_gain_nll']:+.4f}) | "
            f"Top1Agree4b={r['entropy_gated_agree_with_4bit_pct']:5.1f}%"
        )

    # Benchmark B: Real Autoregressive GSM8K CoT Generation
    print(f"\n[Exp1-Entropy] Benchmark B: Autoregressive GSM8K CoT ({num_gsm8k} problems, max_new={gsm8k_max_new_tokens}, bs={gsm8k_batch_size})...")
    problems = _load_gsm8k_problems(num_gsm8k, tokenizer, use_mock=use_mock)
    gsm8k_rows = evaluate_gsm8k_entropy_switching(
        model,
        controller,
        tokenizer,
        problems,
        thresholds=gen_thresholds,
        max_new_tokens=gsm8k_max_new_tokens,
        batch_size=gsm8k_batch_size,
        device=device,
    )

    controller.detach()

    report = {
        "experiment": "Exp1_TokenLevel_EntropyGated_Elastic_Switching",
        "model_name": "MockMoEForCausalLM" if use_mock else model_name,
        "base_bf16_task_a_nll": round(base_nll, 4),
        "bpw_2bit": BPW_2BIT,
        "bpw_4bit": BPW_4BIT,
        "benchmark_a_teacher_forced_pareto": tf_rows,
        "benchmark_b_gsm8k_generation": gsm8k_rows,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
    }

    out_json = os.path.join(output_dir, "exp1_entropy_switching_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Experiment 1 results saved -> {out_json} (Total: {report['total_elapsed_sec']}s)")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 1: Token-Level Entropy-Gated Elastic Precision Switching")
    parser.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    parser.add_argument("--config", type=str, default="configs/exp_config.yaml")
    parser.add_argument("--output_dir", type=str, default="./outputs/exp1_entropy_switching")
    parser.add_argument("--ft_steps", type=int, default=25)
    parser.add_argument("--calib_batches", type=int, default=12)
    parser.add_argument("--num_gsm8k", type=int, default=24)
    parser.add_argument("--gsm8k_max_new_tokens", type=int, default=220)
    parser.add_argument("--gsm8k_batch_size", type=int, default=24)
    parser.add_argument("--state_cache", type=str, default=None)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_entropy_switching_experiment(
        model_name=args.model,
        config_path=args.config,
        output_dir=args.output_dir,
        ft_steps=args.ft_steps,
        calib_batches=args.calib_batches,
        num_gsm8k=args.num_gsm8k,
        gsm8k_max_new_tokens=args.gsm8k_max_new_tokens,
        gsm8k_batch_size=args.gsm8k_batch_size,
        state_cache=args.state_cache,
        use_mock=args.mock,
    )
