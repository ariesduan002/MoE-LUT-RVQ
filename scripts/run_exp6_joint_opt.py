"""
Experiment 6: Persisted Calibrated Checkpoint + Equal-Budget Local Swap Search (Exp6-A)
              + Sequential Quantized-Input Error Compensation (Exp6-B)
              + Per-Sample Held-Out WikiText-2 Test Audit with 20,000 Paired Bootstrap CIs

Decomposes the 11.23% PPL gap between Robust-3.0b and Uniform-4 into:
  1. Allocation Sub-optimality (Exp6-A): 8x8 = 64 equal-budget single-layer swaps on WikiText-2 validation
     starting from Exp5's Robust-3.0b ([1,2,3,6,9,13,14,15] at 4-bit; rest at 2-bit).
  2. Independent-Calibration Error Accumulation (Exp6-B): Sequential quantized-input codebook FT
     on the winning 3.0-bit layer table (0 extra bytes, frozen uint8 indices).
  3. Residual 2-bit Base Capacity Limit: whatever gap remains after Exp6-A + Exp6-B!

Also decouples calibration from evaluation by persisting the full 16-layer calibrated state
(w_base, codebooks, uint8 indices, scales, config, seed, SHA-256) to `--checkpoint_path`.

Usage:
  python3 scripts/run_exp6_joint_opt.py --mock --output_dir /tmp/exp6_mock
  python3 scripts/run_exp6_joint_opt.py \
      --checkpoint_path /content/olmoe_aw_rvq_24bit.pt \
      --output_dir /content/exp6_formal_20261222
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
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_entropy_switching import (
    ProgressiveRVQLayerState,
    _free_block_expert_weights,
    _matryoshka_calibrate_compressed_layer,
)
from scripts.eval_rvq_speculative import _extract_logits
from scripts.finetune_vq_codebook import _collect_layer_io, _differentiable_dequant, _find_moe_blocks
from scripts.run_exp5_layer_map import (
    LayerWiseMixedPrecisionController,
    _eval_windows_logprobs,
    _kl_vec,
    _load_wikitext2_splits,
    _save_csv,
    _worst5_mean,
)
from src.dataset_loader import SimpleMockTokenizer
from train import MockMoEForCausalLM


EXP5_ROBUST_3B_LAYERS = [1, 2, 3, 6, 9, 13, 14, 15]


def _pack_state_to_cpu(state: ProgressiveRVQLayerState) -> Dict[str, Any]:
    def _q_cpu(q: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "w_base": q["w_base"].detach().cpu(),
            "orig_shape": q["orig_shape"],
            "codebooks": [cb.detach().cpu() for cb in q["codebooks"]],
            "indices": [idx.detach().cpu() for idx in q["indices"]],
            "scales": q["scales"].detach().cpu(),
            "dtype": q["dtype"],
        }

    specs_cpu = []
    for spec in state.param_specs:
        if state.kind == "fused_3d":
            if spec["split"]:
                specs_cpu.append({"key": spec["key"], "split": True, "g": _q_cpu(spec["g"]), "u": _q_cpu(spec["u"])})
            else:
                specs_cpu.append({"key": spec["key"], "split": False, "q": _q_cpu(spec["q"])})
        else:
            specs_cpu.append({"attr": spec["attr"], "q": _q_cpu(spec["q"])})
    return {"kind": state.kind, "param_specs": specs_cpu}


def _unpack_state_to_device(packed: Dict[str, Any], device: torch.device) -> ProgressiveRVQLayerState:
    def _q_dev(q: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "w_base": q["w_base"].to(device),
            "orig_shape": q["orig_shape"],
            "codebooks": [cb.to(device) for cb in q["codebooks"]],
            "indices": [idx.to(device) for idx in q["indices"]],
            "scales": q["scales"].to(device),
            "dtype": q["dtype"],
        }

    specs_dev = []
    kind = packed["kind"]
    for spec in packed["param_specs"]:
        if kind == "fused_3d":
            if spec["split"]:
                specs_dev.append({"key": spec["key"], "split": True, "g": _q_dev(spec["g"]), "u": _q_dev(spec["u"])})
            else:
                specs_dev.append({"key": spec["key"], "split": False, "q": _q_dev(spec["q"])})
        else:
            specs_dev.append({"attr": spec["attr"], "q": _q_dev(spec["q"])})
    return ProgressiveRVQLayerState(kind=kind, param_specs=specs_dev, device=device)


def _hash_states(layer_states: List[ProgressiveRVQLayerState]) -> str:
    h = hashlib.sha256()
    for st in layer_states:
        for spec in st.param_specs:
            qs = [spec["g"], spec["u"]] if (st.kind == "fused_3d" and spec.get("split")) else [spec["q"]]
            for q in qs:
                for cb in q["codebooks"]:
                    h.update(cb.detach().cpu().numpy().tobytes())
                h.update(q["scales"].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


@torch.inference_mode()
def _eval_per_seq_nll(
    model: nn.Module,
    ppl_batches: List[torch.Tensor],
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    """Return per-sequence mean NLL array (N_seq,), overall mean NLL, and overall PPL."""
    seq_nlls: List[float] = []
    nll_sum, tok_cnt = 0.0, 0
    for ids in ppl_batches:
        ids_d = ids.to(device)
        logits = _extract_logits(model(input_ids=ids_d))
        sl = logits[:, :-1, :].contiguous()
        sy = ids_d[:, 1:].contiguous()
        per_tok = F.cross_entropy(sl.reshape(-1, sl.shape[-1]).float(), sy.reshape(-1), reduction="none")
        per_tok = per_tok.view(sy.shape[0], sy.shape[1])
        for row_loss in per_tok.mean(dim=1).tolist():
            seq_nlls.append(float(row_loss))
        nll_sum += float(per_tok.sum().item())
        tok_cnt += int(sy.numel())
    mean_nll = nll_sum / max(tok_cnt, 1)
    return np.array(seq_nlls, dtype=np.float64), mean_nll, math.exp(min(mean_nll, 20.0))


def _load_val_ppl_batches(tokenizer: Any, n_batches: int, bs: int, seq_len: int, use_mock: bool, seed: int) -> List[torch.Tensor]:
    if use_mock:
        torch.manual_seed(seed + 55)
        V = getattr(tokenizer, "vocab_size", 260)
        return [torch.randint(4, V, (bs, seq_len), dtype=torch.long) for _ in range(n_batches)]
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    text = "\n\n".join(r["text"] for r in ds if r["text"].strip())
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_seq = min(n_batches * bs, ids.numel() // seq_len)
    chunks = ids[: n_seq * seq_len].view(n_seq, seq_len)
    return [chunks[i : i + bs] for i in range(0, n_seq, bs) if chunks[i : i + bs].shape[0] > 0]


def _sequential_ft_single_layer(
    mlp_block: nn.Module,
    kind: str,
    state: ProgressiveRVQLayerState,
    num_stages: int,
    x_quant_list: List[torch.Tensor],
    y_bf16_list: List[torch.Tensor],
    *,
    ft_steps: int = 15,
    lr: float = 2e-3,
    device: torch.device,
) -> ProgressiveRVQLayerState:
    """Fine-tune ONLY active codebooks[:num_stages] & scales of layer l to match Y_bf16 given real X_quant."""
    trainable: List[nn.Parameter] = []
    work_specs: List[Dict[str, Any]] = []

    def _clone_q(q: Dict[str, Any]) -> Dict[str, Any]:
        cbs = [nn.Parameter(cb.detach().to(device=device, dtype=torch.float32)) for cb in q["codebooks"][:num_stages]]
        scales = nn.Parameter(q["scales"].detach().to(device=device, dtype=torch.float32))
        trainable.extend(cbs)
        trainable.append(scales)
        return {
            "w_base": q["w_base"].detach().to(device=device, dtype=torch.float32),
            "orig_shape": q["orig_shape"],
            "codebooks": cbs,
            "all_codebooks_orig": q["codebooks"],
            "indices": [idx.detach().to(device) for idx in q["indices"]],
            "scales": scales,
            "dtype": q["dtype"],
        }

    for spec in state.param_specs:
        if kind == "fused_3d":
            if spec["split"]:
                work_specs.append({"key": spec["key"], "split": True, "g": _clone_q(spec["g"]), "u": _clone_q(spec["u"])})
            else:
                work_specs.append({"key": spec["key"], "split": False, "q": _clone_q(spec["q"])})
        else:
            work_specs.append({"attr": spec["attr"], "q": _clone_q(spec["q"])})

    def _build_ov() -> Dict[str, torch.Tensor]:
        ov: Dict[str, torch.Tensor] = {}
        if kind == "fused_3d":
            for ws in work_specs:
                if ws["split"]:
                    g, u = ws["g"], ws["u"]
                    gh = _differentiable_dequant(g["w_base"], g["orig_shape"], g["codebooks"], g["indices"][:num_stages], g["scales"], g["dtype"])
                    uh = _differentiable_dequant(u["w_base"], u["orig_shape"], u["codebooks"], u["indices"][:num_stages], u["scales"], u["dtype"])
                    ov[ws["key"]] = torch.cat([gh, uh], dim=1)
                else:
                    q = ws["q"]
                    ov[ws["key"]] = _differentiable_dequant(q["w_base"], q["orig_shape"], q["codebooks"], q["indices"][:num_stages], q["scales"], q["dtype"])
        else:
            for ws in work_specs:
                q = ws["q"]
                wh = _differentiable_dequant(q["w_base"], q["orig_shape"], q["codebooks"], q["indices"][:num_stages], q["scales"], q["dtype"])
                for ei in range(wh.shape[0]):
                    ov[f"experts.{ei}.{ws['attr']}.weight"] = wh[ei]
        return ov

    base_params = {k: v for k, v in mlp_block.named_parameters()}
    base_buffers = {k: v for k, v in mlp_block.named_buffers()}

    if ft_steps > 0 and x_quant_list:
        opt = torch.optim.Adam(trainable, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_steps, eta_min=lr * 0.1)
        n_b = len(x_quant_list)
        for step in range(ft_steps):
            xb = x_quant_list[step % n_b].detach().clone().to(device)
            yb = y_bf16_list[step % n_b].detach().clone().to(device)
            opt.zero_grad()
            ov = _build_ov()
            out = functional_call(mlp_block, {**base_params, **ov, **base_buffers}, (xb,))
            yhat = out[0] if isinstance(out, tuple) else out
            loss = F.mse_loss(yhat.float(), yb.float())
            loss.backward()
            del ov, out, yhat, loss
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()

    def _repack(q: Dict[str, Any]) -> Dict[str, Any]:
        new_cbs = [cb.detach().to(device=device, dtype=torch.float16) for cb in q["codebooks"]]
        # Preserve unused higher-stage codebook if num_stages == 1
        if len(new_cbs) < len(q["all_codebooks_orig"]):
            new_cbs.extend([cb.detach().to(device=device, dtype=torch.float16) for cb in q["all_codebooks_orig"][len(new_cbs):]])
        return {
            "w_base": q["w_base"].detach().to(device=device, dtype=torch.float16),
            "orig_shape": q["orig_shape"],
            "codebooks": new_cbs,
            "indices": q["indices"],
            "scales": q["scales"].detach().to(device=device, dtype=torch.float16),
            "dtype": q["dtype"],
        }

    packed_specs = []
    for ws in work_specs:
        if kind == "fused_3d":
            if ws["split"]:
                packed_specs.append({"key": ws["key"], "split": True, "g": _repack(ws["g"]), "u": _repack(ws["u"])})
            else:
                packed_specs.append({"key": ws["key"], "split": False, "q": _repack(ws["q"])})
        else:
            packed_specs.append({"attr": ws["attr"], "q": _repack(ws["q"])})

    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ProgressiveRVQLayerState(kind=kind, param_specs=packed_specs, device=device)


def run_experiment6(
    *,
    model_name: str = "allenai/OLMoE-1B-7B-0924-Instruct",
    checkpoint_path: str = "/content/olmoe_aw_rvq_24bit.pt",
    ft_steps: int = 15,
    seq_ft_steps: int = 15,
    max_swap_rounds: int = 2,
    seed: int = 42,
    output_dir: str = "/content/exp6_formal_20261222",
    use_mock: bool = False,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t_start = time.perf_counter()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = Path(checkpoint_path)

    if use_mock:
        device = torch.device("cpu")
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(vocab_size=260, d_model=32, d_ff=48, num_layers=4, num_experts=16, top_k=2)
        ft_steps, seq_ft_steps = 3, 3
        calib_batches, calib_bs, calib_seq_len = 2, 2, 32
        n_stage_c_win, ppl_batches, ppl_bs, ppl_seq_len, win_width = 8, 2, 2, 32, 16
        val_ppl_n = 2
        model_rev, gpu_name = "mock", "CPU_MOCK"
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
        print(f"[Exp6] Loading {model_name} ({model_rev[:8]}) in BF16 onto {gpu_name}...")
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
        n_stage_c_win, ppl_batches, ppl_bs, ppl_seq_len, win_width = 128, 16, 4, 256, 48
        val_ppl_n = 8

    splits = _load_wikitext2_splits(
        tokenizer,
        calib_batches=calib_batches, calib_bs=calib_bs, calib_seq_len=calib_seq_len,
        n_stage_a=8, n_stage_c_win=n_stage_c_win, win_width=win_width,
        ppl_batches=ppl_batches, ppl_bs=ppl_bs, ppl_seq_len=ppl_seq_len,
        seed=seed, use_mock=use_mock,
    )
    val_ppl_batches = _load_val_ppl_batches(tokenizer, val_ppl_n, ppl_bs, ppl_seq_len, use_mock, seed)

    moe_blocks = _find_moe_blocks(model)
    L = len(moe_blocks)

    # Capture BF16 references & BF16 calibration targets Y_bf16 BEFORE touching weights
    print("[Exp6] Capturing BF16 test references & calibration block targets...")
    test_lp_bf16, test_top_bf16, test_nll_bf16 = _eval_windows_logprobs(model, splits["test_windows"], device)
    bf16_seq_nlls, bf16_mean_nll, bf16_ppl = _eval_per_seq_nll(model, splits["test_ppl_batches"], device)
    layer_ios_bf16 = _collect_layer_io(model, moe_blocks, splits["calib_loader"], device, max_batches=len(splits["calib_loader"]))
    print(f"[Exp6] BF16 Held-Out WikiText-2 Test -> PPL={bf16_ppl:.3f} (NLL={bf16_mean_nll:.4f})")

    # STEP 1: Load OR Calibrate & Persist 16-layer AW-RVQ-LUT 2/4-bit Checkpoint
    if ckpt_file.is_file():
        print(f"[Exp6] Loading persisted calibrated checkpoint -> {ckpt_file}")
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        layer_states = [_unpack_state_to_device(p, device) for p in ckpt["layers"]]
        for (_, blk, kind), st in zip(moe_blocks, layer_states):
            _free_block_expert_weights(blk, kind, st)
    else:
        print(f"[Exp6] Calibrating all {L} layers (AW-RVQ-LUT 2/4-bit, {ft_steps} steps) and persisting to {ckpt_file}...")
        t_cal = time.perf_counter()
        layer_states = []
        for idx, (_, blk, kind) in enumerate(moe_blocks):
            st = _matryoshka_calibrate_compressed_layer(
                blk, kind, layer_ios_bf16[idx], ft_steps=ft_steps, lr=3e-3, lambda_2bit=0.5,
                device=device, use_act_weight=True,
            )
            _free_block_expert_weights(blk, kind, st)
            layer_states.append(st)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if idx % 4 == 0 or idx == L - 1:
                print(f"  [L{idx:02d}/{L-1:02d}] calibrated & packed ({time.perf_counter()-t_cal:.1f}s)")

        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        ckpt_payload = {
            "model_name": model_name,
            "model_revision": model_rev,
            "data_revision": splits["data_revision"],
            "seed": seed,
            "ft_steps": ft_steps,
            "use_act_weight": True,
            "state_hash": _hash_states(layer_states),
            "layers": [_pack_state_to_cpu(st) for st in layer_states],
        }
        torch.save(ckpt_payload, ckpt_file)
        print(f"[Exp6] Persisted calibrated weights -> {ckpt_file} ({ckpt_file.stat().st_size/(1024**2):.1f} MB, hash={ckpt_payload['state_hash']})")

    state_hash = _hash_states(layer_states)
    ctrl = LayerWiseMixedPrecisionController(moe_blocks, layer_states)
    u4_mb = ctrl.policy_storage_mb([2] * L)

    # STEP 2 (Exp6-A): Equal-Budget Local Swap Search (8x8 = 64 neighbors/round) on WikiText-2 Validation
    k4_target = L // 2
    if L == 16:
        cur_4bit = list(EXP5_ROBUST_3B_LAYERS)
    else:
        cur_4bit = list(range(k4_target))
    cur_stages = [2 if i in cur_4bit else 1 for i in range(L)]

    ctrl.apply_policy(cur_stages)
    _, _, cur_val_ppl = _eval_per_seq_nll(model, val_ppl_batches, device)
    print(f"\n=== EXP6-A: Equal-Budget Local Swap Search (Validation PPL, start={cur_val_ppl:.3f}, 4b={sorted(cur_4bit)}) ===")

    swap_logs: List[Dict[str, Any]] = [{
        "round": 0, "drop_4b": -1, "promote_2b": -1,
        "val_ppl": round(cur_val_ppl, 4), "delta_ppl": 0.0,
        "layers_4bit": ",".join(map(str, sorted(cur_4bit))),
    }]

    t_swap = time.perf_counter()
    for rnd in range(1, max_swap_rounds + 1):
        cur_2bit = [i for i in range(L) if i not in cur_4bit]
        best_ppl = cur_val_ppl
        best_pair: Optional[Tuple[int, int]] = None
        for d_l in sorted(cur_4bit):
            ctrl.set_layer_stage(d_l, 1)
            for p_l in sorted(cur_2bit):
                ctrl.set_layer_stage(p_l, 2)
                _, _, ppl_cand = _eval_per_seq_nll(model, val_ppl_batches, device)
                cand_4b = sorted([x for x in cur_4bit if x != d_l] + [p_l])
                swap_logs.append({
                    "round": rnd, "drop_4b": d_l, "promote_2b": p_l,
                    "val_ppl": round(ppl_cand, 4), "delta_ppl": round(ppl_cand - cur_val_ppl, 4),
                    "layers_4bit": ",".join(map(str, cand_4b)),
                })
                if ppl_cand < best_ppl:
                    best_ppl = ppl_cand
                    best_pair = (d_l, p_l)
                ctrl.set_layer_stage(p_l, 1)
            ctrl.set_layer_stage(d_l, 2)

        if best_pair is not None and (cur_val_ppl - best_ppl) > 0.01:
            d_l, p_l = best_pair
            cur_4bit = sorted([x for x in cur_4bit if x != d_l] + [p_l])
            cur_stages = [2 if i in cur_4bit else 1 for i in range(L)]
            ctrl.apply_policy(cur_stages)
            print(f"  [Round {rnd}] Accepted swap drop L{d_l:02d} -> promote L{p_l:02d} | val PPL {cur_val_ppl:.3f} -> {best_ppl:.3f} (Δ={best_ppl-cur_val_ppl:+.3f})")
            cur_val_ppl = best_ppl
        else:
            print(f"  [Round {rnd}] Converged (no swap improves val PPL by > 0.01; best={best_ppl:.3f})")
            break
    print(f"  Local swap search finished in {time.perf_counter()-t_swap:.1f}s | Winner 4-bit layers={sorted(cur_4bit)}")
    _save_csv(out_dir / "swap_search_log.csv", swap_logs)

    # Evaluate baseline & Exp6-A policies on Independent Held-Out WikiText-2 Test BEFORE Sequential FT
    rand_order = list(range(L))
    random.Random(seed + 777).shuffle(rand_order)
    policies_pre_seq: List[Tuple[str, List[int]]] = [
        ("Uniform-4", [2] * L),
        ("Uniform-2", [1] * L),
        ("Random-3.0", [2 if i in rand_order[:k4_target] else 1 for i in range(L)]),
        ("Depth-3.0", [2 if i >= L - k4_target else 1 for i in range(L)]),
        ("Robust-3.0", [2 if i in (EXP5_ROBUST_3B_LAYERS if L == 16 else list(range(k4_target))) else 1 for i in range(L)]),
        ("LocalSwap-3.0", list(cur_stages)),
    ]

    per_sample_win_rows: List[Dict[str, Any]] = []
    per_seq_ppl_rows: List[Dict[str, Any]] = []
    policy_metrics: Dict[str, Dict[str, Any]] = {}

    def _eval_and_record(pname: str, st_list: List[int], controller_ref: Optional[LayerWiseMixedPrecisionController], override_mb: Optional[float] = None) -> None:
        if controller_ref is not None:
            controller_ref.apply_policy(st_list)
        lp_t, top_t, nll_t = _eval_windows_logprobs(model, splits["test_windows"], device)
        kl_t = _kl_vec(test_lp_bf16, lp_t)
        seq_nlls, full_nll, full_ppl = _eval_per_seq_nll(model, splits["test_ppl_batches"], device)
        mb = override_mb if override_mb is not None else controller_ref.policy_storage_mb(st_list)

        for ci in range(kl_t.numel()):
            per_sample_win_rows.append({
                "policy": pname, "context": ci,
                "kl_vs_bf16": float(kl_t[ci].item()),
                "gold_nll": float(nll_t[ci].item()),
                "top1_match_bf16": int(top_t[ci].item() == test_top_bf16[ci].item()),
            })
        for si, sn in enumerate(seq_nlls.tolist()):
            per_seq_ppl_rows.append({"policy": pname, "seq_id": si, "seq_nll": float(sn)})

        policy_metrics[pname] = {
            "policy": pname,
            "n_4bit_layers": sum(1 for s in st_list if s == 2),
            "avg_index_bpw": round(2.0 + 2.0 * (sum(1 for s in st_list if s == 2) / L), 2),
            "storage_mb": round(mb, 1),
            "storage_saved_vs_u4_pct": round((1.0 - mb / max(u4_mb, 1e-6)) * 100.0, 2),
            "wikitext2_ppl": round(full_ppl, 3),
            "wikitext2_nll": round(full_nll, 4),
            "mean_final_kl": round(float(kl_t.mean().item()), 5),
            "worst5pct_final_kl": round(_worst5_mean(kl_t), 5),
            "win_nll": round(float(nll_t.mean().item()), 4),
            "top1_agree_bf16_pct": round(float((top_t == test_top_bf16).float().mean().item()) * 100.0, 2),
            "layers_4bit": ",".join(str(i) for i, s in enumerate(st_list) if s == 2),
            "_seq_nlls": seq_nlls,
            "_kl_vec": kl_t.numpy(),
        }

    print("\n=== Evaluating Pre-SeqFT Policies on Independent WikiText-2 Test ===")
    for pname, st_list in policies_pre_seq:
        _eval_and_record(pname, st_list, ctrl)

    # STEP 3 (Exp6-B): Sequential Quantized-Input Error Compensation on LocalSwap-3.0 (0 extra bytes!)
    # Offload all 16 packed RVQ states to CPU before SeqFT so L4 (22 GiB) has ~4+ GiB headroom for autograd!
    print(f"\n=== EXP6-B: Sequential Error-Aware Codebook FT on LocalSwap-3.0 ({seq_ft_steps} steps/layer, 0 extra bytes) ===")
    t_seq = time.perf_counter()
    ctrl.apply_policy(cur_stages)
    seq_policy_mb = ctrl.policy_storage_mb(cur_stages)
    seq_states_cpu = [_pack_state_to_cpu(st) for st in layer_states]
    del layer_states, ctrl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for l_idx in range(L):
        _, blk, kind = moe_blocks[l_idx]
        # Capture REAL quantized input arriving at layer l_idx given layers 0..l_idx-1 already quantized!
        captured_x: List[torch.Tensor] = []
        def _cap_hook(_m, inputs, _out):
            captured_x.append(inputs[0].detach().cpu())
        h = blk.register_forward_hook(_cap_hook)
        model.eval()
        with torch.inference_mode():
            for batch in splits["calib_loader"]:
                model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
        h.remove()

        y_targets = [y for _, y in layer_ios_bf16[l_idx]]
        cur_layer_gpu = _unpack_state_to_device(seq_states_cpu[l_idx], device)
        updated_st = _sequential_ft_single_layer(
            blk, kind, cur_layer_gpu, cur_stages[l_idx], captured_x, y_targets,
            ft_steps=seq_ft_steps, lr=2e-3, device=device,
        )
        # Materialize updated layer directly into model and offload packed state back to CPU
        LayerWiseMixedPrecisionController([moe_blocks[l_idx]], [updated_st]).set_layer_stage(0, cur_stages[l_idx])
        seq_states_cpu[l_idx] = _pack_state_to_cpu(updated_st)
        del cur_layer_gpu, updated_st, captured_x
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if l_idx % 4 == 0 or l_idx == L - 1:
            print(f"  [SeqFT L{l_idx:02d}/{L-1:02d}] stage={cur_stages[l_idx]} ({cur_stages[l_idx]*2}-bit) compensated ({time.perf_counter()-t_seq:.1f}s)")

    _eval_and_record("SeqFT-LocalSwap-3.0", list(cur_stages), None, override_mb=seq_policy_mb)

    # Save persisted SeqFT winning 3.0-bit checkpoint as well!
    seq_ckpt_path = ckpt_file.with_name(ckpt_file.stem + "_seqft_3b.pt")
    torch.save({
        "model_name": model_name, "model_revision": model_rev, "seed": seed,
        "layers_4bit": sorted(cur_4bit), "stage_list": cur_stages,
        "layers": seq_states_cpu,
    }, seq_ckpt_path)

    # Paired 20,000-Bootstrap CIs vs Robust-3.0 and Uniform-4 on per-sequence NLL & per-window KL
    n_seq = len(policy_metrics["Uniform-4"]["_seq_nlls"])
    n_win = len(policy_metrics["Uniform-4"]["_kl_vec"])
    rng = np.random.default_rng(seed)
    n_boot = 2000 if use_mock else 20000
    boot_seq = rng.integers(n_seq, size=(n_boot, n_seq))
    boot_win = rng.integers(n_win, size=(n_boot, n_win))

    u4 = policy_metrics["Uniform-4"]
    r3 = policy_metrics["Robust-3.0"]

    summary_rows: List[Dict[str, Any]] = []
    print(f"\n=== EXP6 FINAL INDEPENDENT TEST SUMMARY (BF16 PPL={bf16_ppl:.3f} | Uniform-4 PPL={u4['wikitext2_ppl']:.3f}) ===")
    print(f"{'Policy':20s} {'MB':>7} {'Save%':>6} {'PPL':>7} {'ΔPPL%':>7} {'ΔNLL vs Rob3 [95% CI]':>28} {'MeanKL':>7} {'W5%KL':>7} {'Top1%':>6}")
    for pname in ["Uniform-4", "Uniform-2", "Random-3.0", "Depth-3.0", "Robust-3.0", "LocalSwap-3.0", "SeqFT-LocalSwap-3.0"]:
        m = policy_metrics[pname]
        diff_nll_r3 = m["_seq_nlls"] - r3["_seq_nlls"]  # negative = better than Robust-3.0
        lo_n, hi_n = np.quantile(diff_nll_r3[boot_seq].mean(axis=1), [0.025, 0.975])
        diff_kl_r3 = m["_kl_vec"] - r3["_kl_vec"]
        lo_k, hi_k = np.quantile(diff_kl_r3[boot_win].mean(axis=1), [0.025, 0.975])

        row = {k: v for k, v in m.items() if not k.startswith("_")}
        row["ppl_inc_vs_u4_pct"] = round((m["wikitext2_ppl"] / max(u4["wikitext2_ppl"], 1e-6) - 1.0) * 100.0, 2)
        row["top1_drop_vs_u4_pp"] = round(u4["top1_agree_bf16_pct"] - m["top1_agree_bf16_pct"], 2)
        row["nll_diff_vs_robust3"] = round(float(diff_nll_r3.mean()), 5)
        row["nll_diff_ci95_low"] = round(float(lo_n), 5)
        row["nll_diff_ci95_high"] = round(float(hi_n), 5)
        row["kl_diff_vs_robust3"] = round(float(diff_kl_r3.mean()), 5)
        row["kl_diff_ci95_low"] = round(float(lo_k), 5)
        row["kl_diff_ci95_high"] = round(float(hi_k), 5)
        summary_rows.append(row)

        ci_str = f"{row['nll_diff_vs_robust3']:+.4f} [{row['nll_diff_ci95_low']:+.4f},{row['nll_diff_ci95_high']:+.4f}]"
        print(
            f"{pname:20s} {row['storage_mb']:7.1f} {row['storage_saved_vs_u4_pct']:6.1f} "
            f"{row['wikitext2_ppl']:7.2f} {row['ppl_inc_vs_u4_pct']:+7.2f} {ci_str:>28} "
            f"{row['mean_final_kl']:7.4f} {row['worst5pct_final_kl']:7.4f} {row['top1_agree_bf16_pct']:6.1f}"
        )

    _save_csv(out_dir / "summary.csv", summary_rows)
    _save_csv(out_dir / "per_sample_test.csv", per_sample_win_rows)
    _save_csv(out_dir / "per_seq_ppl_test.csv", per_seq_ppl_rows)

    meta = {
        "experiment": "Exp6_Persisted_LocalSwap_and_SeqFT",
        "model": "MockMoEForCausalLM" if use_mock else model_name,
        "revision": model_rev,
        "data_revision": splits["data_revision"],
        "gpu": gpu_name,
        "num_layers": L,
        "checkpoint_path": str(ckpt_file),
        "seqft_checkpoint_path": str(seq_ckpt_path),
        "state_hash": state_hash,
        "start_4bit_layers": EXP5_ROBUST_3B_LAYERS if L == 16 else list(range(k4_target)),
        "winner_4bit_layers": sorted(cur_4bit),
        "bf16_test_ppl": round(bf16_ppl, 3),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    archive_path = Path(shutil.make_archive(str(out_dir), "zip", out_dir))
    print(f"\n✅ Exp6 results archive -> {archive_path} (Total: {meta['total_elapsed_sec']}s)")
    return archive_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 6: Local Swap Search + Sequential Error-Aware FT")
    parser.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    parser.add_argument("--checkpoint_path", type=str, default="/content/olmoe_aw_rvq_24bit.pt")
    parser.add_argument("--ft_steps", type=int, default=15)
    parser.add_argument("--seq_ft_steps", type=int, default=15)
    parser.add_argument("--max_swap_rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="/content/exp6_formal_20261222")
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment6(
        model_name=args.model,
        checkpoint_path=args.checkpoint_path,
        ft_steps=args.ft_steps,
        seq_ft_steps=args.seq_ft_steps,
        max_swap_rounds=args.max_swap_rounds,
        seed=args.seed,
        output_dir=args.output_dir,
        use_mock=args.mock,
    )
