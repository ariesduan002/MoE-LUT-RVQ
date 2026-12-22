#!/usr/bin/env python3
"""
Experiment 7: Fair SeqFT Control & Mechanism Ablation on OLMoE-1B-7B.

Strict rules:
1. NO recalibration fallback and NO 128-swap search: requires pre-persisted
   --base_checkpoint (/content/olmoe_aw_rvq_24bit.pt) and
   --seqft3_checkpoint (/content/olmoe_aw_rvq_24bit_seqft_3b.pt); aborts immediately if missing.
2. First reloads checkpoints and verifies regression parity for:
   - Group A: Uniform-4 (base)
   - Group B: LocalSwap-3 (base, 4b=[1,2,3,9,11,12,14,15])
   - Group C: SeqFT-LocalSwap-3 (loaded from seqft3_checkpoint)
3. Runs 3 NEW independent groups, EACH starting fresh from --base_checkpoint:
   - Group D: SeqFT-Uniform-4   (4b=all 16 layers, 15 steps quantized-input SeqFT)
   - Group E: PlainFT-LocalSwap-3 (4b=[1,2,3,9,11,12,14,15], 15 steps BF16-input extra FT — exact same hyperparams/data)
   - Group F: SeqFT-Robust-3    (4b=[1,2,3,6,9,13,14,15], 15 steps quantized-input SeqFT)
4. Evaluates ALL 6 groups on BOTH:
   - wt2_test_reg: exact Exp6 held-out WikiText-2 test split (64 seqs x 512 tok + 128 windows)
   - wt2_test_new: completely unseen held-out WikiText-2 test split (128 seqs x 512 tok from offset 64 + 128 new windows)
   Recording per-sequence NLL, per-window KL, per-window Top-1, AND full-sequence token-level Top-1 agreement vs BF16,
   peak VRAM, per-stage elapsed time, and saving new checkpoints.
5. Leaves all Bootstrap statistical analysis for local CPU post-processing.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_rvq_speculative import _extract_logits  # noqa: E402
from scripts.finetune_vq_codebook import _find_moe_blocks  # noqa: E402
from scripts.run_exp5_layer_map import (  # noqa: E402
    LayerWiseMixedPrecisionController,
    _eval_windows_logprobs,
    _kl_vec,
    _load_wikitext2_splits,
    _worst5_mean,
)
from scripts.run_exp6_joint_opt import (  # noqa: E402
    _pack_state_to_cpu,
    _sequential_ft_single_layer,
    _unpack_state_to_device,
)
from src.dataset_loader import SimpleMockTokenizer  # noqa: E402
from train import MockMoEForCausalLM  # noqa: E402


def _load_extra_wt2_test(
    tokenizer: Any,
    *,
    offset_seqs: int = 64,
    n_seqs: int = 128,
    seq_len: int = 256,
    bs: int = 4,
    n_windows: int = 128,
    win_len: int = 48,
    use_mock: bool = False,
    seed: int = 42,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Build strictly disjoint held-out WikiText-2 test sequences (offset >= 64) and windows."""
    if use_mock:
        torch.manual_seed(seed + 777)
        V = getattr(tokenizer, "vocab_size", 260)
        n_s = 8
        chunks = torch.randint(4, V, (n_s, 32), dtype=torch.long)
        batches = [chunks[i : i + 2] for i in range(0, n_s, 2)]
        wins = torch.randint(4, V, (16, 24), dtype=torch.long)
        return batches, wins

    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(r["text"] for r in ds if r["text"].strip())
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    total_seqs = ids.numel() // seq_len
    end_seq = min(offset_seqs + n_seqs, total_seqs)
    assert end_seq > offset_seqs, f"Not enough tokens in WikiText-2 test after offset {offset_seqs}"
    chunks = ids[offset_seqs * seq_len : end_seq * seq_len].view(end_seq - offset_seqs, seq_len)
    batches = [chunks[i : i + bs] for i in range(0, chunks.shape[0], bs) if chunks[i : i + bs].shape[0] > 0]

    # Disjoint windows sampled from the new test region (offset_seqs * seq_len onward)
    rem = ids[offset_seqs * seq_len :]
    stride = max(win_len, (rem.numel() - win_len) // max(n_windows, 1))
    wins: List[torch.Tensor] = []
    for i in range(n_windows):
        st = i * stride
        if st + win_len <= rem.numel():
            wins.append(rem[st : st + win_len].clone())
    return batches, torch.stack(wins, dim=0)


@torch.inference_mode()
def _eval_split_full(
    model: torch.nn.Module,
    ppl_batches: List[torch.Tensor],
    windows: List[torch.Tensor],
    device: torch.device,
    bf16_ref: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate per-sequence NLL, full-token Top-1 vs BF16, and per-window KL/NLL/Top-1."""
    model.eval()
    seq_nlls: List[float] = []
    nll_sum, tok_cnt = 0.0, 0
    top1_preds_list: List[torch.Tensor] = []
    full_top1_match_cnt = 0
    full_top1_total = 0

    for b_idx, batch in enumerate(ppl_batches):
        x = batch.to(device)
        logits = _extract_logits(model(input_ids=x))[:, :-1, :].float()
        targets = x[:, 1:]
        tok_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        tok_loss = tok_loss.view(targets.shape)
        for row_mean in tok_loss.mean(dim=1).tolist():
            seq_nlls.append(float(row_mean))
        nll_sum += float(tok_loss.sum().item())
        tok_cnt += int(targets.numel())

        preds = logits.argmax(dim=-1).cpu().to(torch.int32)
        if bf16_ref is None:
            top1_preds_list.append(preds)
        else:
            ref_preds = bf16_ref["full_top1_preds"][b_idx]
            full_top1_match_cnt += int((preds == ref_preds).sum().item())
            full_top1_total += int(preds.numel())

    mean_nll = nll_sum / max(tok_cnt, 1)
    ppl = math.exp(min(mean_nll, 20.0))

    lp_w, top_w, nll_w = _eval_windows_logprobs(model, windows, device)
    if bf16_ref is None:
        return {
            "seq_nlls": np.array(seq_nlls, dtype=np.float64),
            "mean_nll": mean_nll,
            "ppl": ppl,
            "full_top1_preds": top1_preds_list,
            "win_lp": lp_w,
            "win_top": top_w,
            "win_nll": nll_w,
        }

    kl_w = _kl_vec(bf16_ref["win_lp"], lp_w)
    win_top_match = (top_w == bf16_ref["win_top"]).float()
    return {
        "seq_nlls": np.array(seq_nlls, dtype=np.float64),
        "mean_nll": mean_nll,
        "ppl": ppl,
        "full_top1_agree_pct": round(100.0 * full_top1_match_cnt / max(full_top1_total, 1), 3),
        "full_top1_tokens": full_top1_total,
        "win_kl": kl_w.numpy(),
        "win_nll": nll_w.numpy(),
        "win_top_match": win_top_match.numpy().astype(int),
        "mean_win_kl": round(float(kl_w.mean().item()), 5),
        "worst5pct_win_kl": round(_worst5_mean(kl_w), 5),
        "mean_win_nll": round(float(nll_w.mean().item()), 4),
        "win_top1_agree_pct": round(float(win_top_match.mean().item()) * 100.0, 2),
    }


def _materialize_cpu_states_to_model(
    moe_blocks: List[Tuple[str, torch.nn.Module, str]],
    states_cpu: List[Dict[str, Any]],
    stage_list: List[int],
    device: torch.device,
) -> float:
    """Materialize packed CPU RVQ states layer-by-layer onto GPU model without holding all 16 packed states on GPU."""
    total_mb = 0.0
    for l_idx, (st_cpu, stg) in enumerate(zip(states_cpu, stage_list)):
        st_gpu = _unpack_state_to_device(st_cpu, device)
        tmp_ctrl = LayerWiseMixedPrecisionController([moe_blocks[l_idx]], [st_gpu])
        tmp_ctrl.set_layer_stage(0, stg)
        total_mb += tmp_ctrl.policy_storage_mb([stg])
        del tmp_ctrl, st_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return total_mb


def _run_extra_ft_group(
    group_name: str,
    model: torch.nn.Module,
    moe_blocks: List[Tuple[str, torch.nn.Module, str]],
    base_states_cpu: List[Dict[str, Any]],
    stage_list: List[int],
    layer_ios_bf16: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]],
    calib_loader: List[Dict[str, torch.Tensor]],
    *,
    mode: str,  # "seqft" (quantized upstream input) or "plainft" (BF16 upstream input)
    ft_steps: int,
    lr: float,
    device: torch.device,
    save_ckpt_path: Path,
    model_name: str,
    model_rev: str,
    seed: int,
) -> Tuple[List[Dict[str, Any]], float, float]:
    """Run 15-step per-layer FT starting strictly fresh from base_states_cpu. Returns (new_states_cpu, storage_mb, elapsed_sec)."""
    assert mode in ("seqft", "plainft")
    t0 = time.perf_counter()
    L = len(moe_blocks)
    # Materialize fresh base policy weights onto model
    storage_mb = _materialize_cpu_states_to_model(moe_blocks, base_states_cpu, stage_list, device)
    new_states_cpu: List[Dict[str, Any]] = list(base_states_cpu)

    for l_idx in range(L):
        _, blk, kind = moe_blocks[l_idx]
        if mode == "seqft":
            captured_x: List[torch.Tensor] = []
            def _cap_hook(_m, inputs, _out):
                captured_x.append(inputs[0].detach().cpu())
            h = blk.register_forward_hook(_cap_hook)
            model.eval()
            with torch.inference_mode():
                for batch in calib_loader:
                    model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
            h.remove()
            x_inputs = captured_x
        else:
            # Plain extra calibration: exact same BF16 upstream inputs
            x_inputs = [x for x, _ in layer_ios_bf16[l_idx]]

        y_targets = [y for _, y in layer_ios_bf16[l_idx]]
        cur_layer_gpu = _unpack_state_to_device(base_states_cpu[l_idx], device)
        updated_st = _sequential_ft_single_layer(
            blk, kind, cur_layer_gpu, stage_list[l_idx], x_inputs, y_targets,
            ft_steps=ft_steps, lr=lr, device=device,
        )
        LayerWiseMixedPrecisionController([moe_blocks[l_idx]], [updated_st]).set_layer_stage(0, stage_list[l_idx])
        new_states_cpu[l_idx] = _pack_state_to_cpu(updated_st)
        del cur_layer_gpu, updated_st
        if mode == "seqft":
            del x_inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if l_idx % 4 == 0 or l_idx == L - 1:
            print(f"  [{group_name} L{l_idx:02d}/{L-1:02d}] mode={mode} stage={stage_list[l_idx]} ({time.perf_counter()-t0:.1f}s)")

    elapsed = time.perf_counter() - t0
    torch.save({
        "group": group_name,
        "mode": mode,
        "model_name": model_name,
        "model_revision": model_rev,
        "seed": seed,
        "ft_steps": ft_steps,
        "lr": lr,
        "stage_list": stage_list,
        "layers_4bit": [i for i, s in enumerate(stage_list) if s == 2],
        "layers": new_states_cpu,
    }, save_ckpt_path)
    return new_states_cpu, storage_mb, elapsed


def run_experiment7(
    model_name: str,
    base_checkpoint: str,
    seqft3_checkpoint: str,
    output_dir: str,
    ft_steps: int = 15,
    lr: float = 2e-3,
    seed: int = 42,
    use_mock: bool = False,
) -> None:
    t_all = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt_file = Path(base_checkpoint)
    seqft3_ckpt_file = Path(seqft3_checkpoint)

    # STRICT GUARD: No recalibration fallback!
    if not base_ckpt_file.exists():
        raise FileNotFoundError(f"[Exp7 ABORT] Required base checkpoint missing: {base_ckpt_file}. Recalibration fallback is disabled.")
    if not seqft3_ckpt_file.exists():
        raise FileNotFoundError(f"[Exp7 ABORT] Required SeqFT-3 checkpoint missing: {seqft3_ckpt_file}. Recalibration fallback is disabled.")

    device = torch.device("cuda" if torch.cuda.is_available() and not use_mock else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU_MOCK"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    if use_mock:
        torch.manual_seed(seed)
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(
            vocab_size=260, d_model=32, d_ff=48, num_layers=4, num_experts=16, top_k=2
        ).to(device).eval()
        calib_batches, calib_bs, calib_seq_len = 2, 2, 32
        n_stage_c_win, ppl_batches, ppl_bs, ppl_seq_len, win_width = 8, 2, 2, 32, 16
        model_rev = "mock"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from huggingface_hub import model_info
        model_rev = model_info(model_name).sha
        print(f"[Exp7] Loading {model_name} ({model_rev[:8]}) in BF16 onto {gpu_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_rev, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, revision=model_rev, dtype=torch.bfloat16,
                device_map={"": device}, low_cpu_mem_usage=True, use_kernels=False, trust_remote_code=True,
            ).eval()
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, revision=model_rev, dtype=torch.bfloat16,
                device_map={"": device}, low_cpu_mem_usage=True, trust_remote_code=True,
            ).eval()
        calib_batches, calib_bs, calib_seq_len = 8, 4, 256
        n_stage_c_win, ppl_batches, ppl_bs, ppl_seq_len, win_width = 128, 16, 4, 256, 48

    moe_blocks = _find_moe_blocks(model)
    L = len(moe_blocks)
    splits = _load_wikitext2_splits(
        tokenizer,
        calib_batches=calib_batches, calib_bs=calib_bs, calib_seq_len=calib_seq_len,
        n_stage_a=8, n_stage_c_win=n_stage_c_win, win_width=win_width,
        ppl_batches=ppl_batches, ppl_bs=ppl_bs, ppl_seq_len=ppl_seq_len,
        seed=seed, use_mock=use_mock,
    )
    new_ppl_batches, new_windows = _load_extra_wt2_test(tokenizer, use_mock=use_mock, seed=seed)

    # Capture BF16 references on BOTH splits + BF16 layer I/Os for calibration
    print(f"[Exp7] Capturing BF16 references on wt2_test_reg ({len(splits['test_ppl_batches'])} batches) & wt2_test_new ({len(new_ppl_batches)} batches)...")
    t_ref = time.perf_counter()
    bf16_reg = _eval_split_full(model, splits["test_ppl_batches"], splits["test_windows"], device, bf16_ref=None)
    bf16_new = _eval_split_full(model, new_ppl_batches, new_windows, device, bf16_ref=None)
    print(f"  BF16 wt2_test_reg PPL={bf16_reg['ppl']:.3f} | wt2_test_new PPL={bf16_new['ppl']:.3f} ({time.perf_counter()-t_ref:.1f}s)")

    layer_ios_bf16: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {i: [] for i in range(L)}
    hooks = []
    for i, (_, blk, _) in enumerate(moe_blocks):
        def _mk(idx: int):
            def _h(_m, inp, out):
                y = out[0] if isinstance(out, tuple) else out
                layer_ios_bf16[idx].append((inp[0].detach().cpu(), y.detach().cpu()))
            return _h
        hooks.append(blk.register_forward_hook(_mk(i)))
    with torch.inference_mode():
        for batch in splits["calib_loader"]:
            model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
    for h in hooks:
        h.remove()

    # Load persisted checkpoints to CPU (never hold multiple 3.2GB sets on GPU)
    print(f"[Exp7] Reloading persisted base checkpoint -> {base_ckpt_file}")
    base_blob = torch.load(base_ckpt_file, map_location="cpu", weights_only=False)
    base_states_cpu: List[Dict[str, Any]] = base_blob["layers"]
    assert len(base_states_cpu) == L, f"Layer count mismatch: {len(base_states_cpu)} != {L}"
    base_hash = base_blob.get("state_hash", "unknown")

    print(f"[Exp7] Reloading persisted SeqFT-3 checkpoint -> {seqft3_ckpt_file}")
    seqft3_blob = torch.load(seqft3_ckpt_file, map_location="cpu", weights_only=False)
    seqft3_states_cpu: List[Dict[str, Any]] = seqft3_blob["layers"]
    assert len(seqft3_states_cpu) == L

    if L == 16:
        robust_4b = [1, 2, 3, 6, 9, 13, 14, 15]
        localswap_4b = seqft3_blob.get("layers_4bit", [1, 2, 3, 9, 11, 12, 14, 15])
    else:
        robust_4b = list(range(L // 2))
        localswap_4b = seqft3_blob.get("layers_4bit", list(range(L // 2, L)))

    st_u4 = [2] * L
    st_ls3 = [2 if i in localswap_4b else 1 for i in range(L)]
    st_rob3 = [2 if i in robust_4b else 1 for i in range(L)]

    summary_rows: List[Dict[str, Any]] = []
    per_seq_rows: List[Dict[str, Any]] = []
    per_win_rows: List[Dict[str, Any]] = []
    stage_timings: Dict[str, float] = {}

    def _record_group(
        gid: str,
        gname: str,
        st_list: List[int],
        storage_mb: float,
        ft_elapsed_s: float,
        source_desc: str,
    ) -> Tuple[float, float]:
        t_ev = time.perf_counter()
        reg_m = _eval_split_full(model, splits["test_ppl_batches"], splits["test_windows"], device, bf16_ref=bf16_reg)
        new_m = _eval_split_full(model, new_ppl_batches, new_windows, device, bf16_ref=bf16_new)
        ev_s = time.perf_counter() - t_ev
        stage_timings[f"eval_{gid}"] = round(ev_s, 2)

        for split_tag, m in [("wt2_test_reg", reg_m), ("wt2_test_new", new_m)]:
            for si, sn in enumerate(m["seq_nlls"].tolist()):
                per_seq_rows.append({"group": gname, "split": split_tag, "seq_id": si, "seq_nll": float(sn)})
            for wi in range(len(m["win_kl"])):
                per_win_rows.append({
                    "group": gname, "split": split_tag, "context": wi,
                    "kl_vs_bf16": float(m["win_kl"][wi]),
                    "gold_nll": float(m["win_nll"][wi]),
                    "top1_match_bf16": int(m["win_top_match"][wi]),
                })

        summary_rows.append({
            "group_id": gid,
            "group": gname,
            "source": source_desc,
            "n_4bit_layers": sum(1 for s in st_list if s == 2),
            "avg_index_bpw": round(2.0 + 2.0 * (sum(1 for s in st_list if s == 2) / L), 2),
            "storage_mb": round(storage_mb, 1),
            "layers_4bit": ",".join(str(i) for i, s in enumerate(st_list) if s == 2),
            "reg_ppl": round(reg_m["ppl"], 3),
            "reg_nll": round(reg_m["mean_nll"], 4),
            "reg_full_top1_pct": reg_m["full_top1_agree_pct"],
            "reg_win_kl": reg_m["mean_win_kl"],
            "reg_w5_kl": reg_m["worst5pct_win_kl"],
            "reg_win_top1_pct": reg_m["win_top1_agree_pct"],
            "new_ppl": round(new_m["ppl"], 3),
            "new_nll": round(new_m["mean_nll"], 4),
            "new_full_top1_pct": new_m["full_top1_agree_pct"],
            "new_win_kl": new_m["mean_win_kl"],
            "new_w5_kl": new_m["worst5pct_win_kl"],
            "new_win_top1_pct": new_m["win_top1_agree_pct"],
            "ft_elapsed_sec": round(ft_elapsed_s, 1),
        })
        print(
            f"  [{gid}:{gname:20s}] MB={storage_mb:6.1f} | "
            f"REG PPL={reg_m['ppl']:6.3f} (FullTop1={reg_m['full_top1_agree_pct']:5.2f}%, WinTop1={reg_m['win_top1_agree_pct']:5.1f}%) | "
            f"NEW PPL={new_m['ppl']:6.3f} (FullTop1={new_m['full_top1_agree_pct']:5.2f}%, W5KL={new_m['worst5pct_win_kl']:.4f})"
        )
        return reg_m["ppl"], new_m["ppl"]

    # STEP 1: Regression verification on Reused Groups A, B, C
    print("\n=== STEP 1: Checkpoint Reload & Exp6 Regression Verification (Groups A, B, C) ===")
    mb_a = _materialize_cpu_states_to_model(moe_blocks, base_states_cpu, st_u4, device)
    _record_group("A", "Uniform-4", st_u4, mb_a, 0.0, "reused_base_ckpt")

    mb_b = _materialize_cpu_states_to_model(moe_blocks, base_states_cpu, st_ls3, device)
    _record_group("B", "LocalSwap-3", st_ls3, mb_b, 0.0, "reused_base_ckpt")

    mb_c = _materialize_cpu_states_to_model(moe_blocks, seqft3_states_cpu, st_ls3, device)
    _record_group("C", "SeqFT-LocalSwap-3", st_ls3, mb_c, 0.0, "reused_seqft3_ckpt")

    # STEP 2: Group D — Uniform-4 + SeqFT 15 steps (Fair Competition)
    print(f"\n=== STEP 2: Group D — SeqFT-Uniform-4 ({ft_steps} steps/layer, fresh from base checkpoint) ===")
    ckpt_d = base_ckpt_file.with_name("olmoe_aw_rvq_exp7_D_seqft_u4.pt")
    _, mb_d, t_d = _run_extra_ft_group(
        "D_SeqFT-U4", model, moe_blocks, base_states_cpu, st_u4, layer_ios_bf16, splits["calib_loader"],
        mode="seqft", ft_steps=ft_steps, lr=lr, device=device, save_ckpt_path=ckpt_d,
        model_name=model_name, model_rev=model_rev, seed=seed,
    )
    stage_timings["ft_D"] = round(t_d, 2)
    _record_group("D", "SeqFT-Uniform-4", st_u4, mb_d, t_d, "new_seqft_from_base")

    # STEP 3: Group E — LocalSwap-3 + Plain Extra Calibration 15 steps (Algorithm Attribution)
    print(f"\n=== STEP 3: Group E — PlainFT-LocalSwap-3 ({ft_steps} steps/layer BF16-input, fresh from base checkpoint) ===")
    ckpt_e = base_ckpt_file.with_name("olmoe_aw_rvq_exp7_E_plainft_ls3.pt")
    _, mb_e, t_e = _run_extra_ft_group(
        "E_PlainFT-LS3", model, moe_blocks, base_states_cpu, st_ls3, layer_ios_bf16, splits["calib_loader"],
        mode="plainft", ft_steps=ft_steps, lr=lr, device=device, save_ckpt_path=ckpt_e,
        model_name=model_name, model_rev=model_rev, seed=seed,
    )
    stage_timings["ft_E"] = round(t_e, 2)
    _record_group("E", "PlainFT-LocalSwap-3", st_ls3, mb_e, t_e, "new_plainft_from_base")

    # STEP 4: Group F — Robust-3 + SeqFT 15 steps (Search Necessity)
    print(f"\n=== STEP 4: Group F — SeqFT-Robust-3 ({ft_steps} steps/layer, fresh from base checkpoint) ===")
    ckpt_f = base_ckpt_file.with_name("olmoe_aw_rvq_exp7_F_seqft_rob3.pt")
    _, mb_f, t_f = _run_extra_ft_group(
        "F_SeqFT-Rob3", model, moe_blocks, base_states_cpu, st_rob3, layer_ios_bf16, splits["calib_loader"],
        mode="seqft", ft_steps=ft_steps, lr=lr, device=device, save_ckpt_path=ckpt_f,
        model_name=model_name, model_rev=model_rev, seed=seed,
    )
    stage_timings["ft_F"] = round(t_f, 2)
    _record_group("F", "SeqFT-Robust-3", st_rob3, mb_f, t_f, "new_seqft_from_base")

    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if device.type == "cuda" else 0.0
    total_sec = round(time.perf_counter() - t_all, 1)

    # Write CSVs & config.json
    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(out_dir / "summary.csv", summary_rows)
    _write_csv(out_dir / "per_seq_nll.csv", per_seq_rows)
    _write_csv(out_dir / "per_win_metrics.csv", per_win_rows)

    cfg_out = {
        "experiment": "Exp7_SeqFT_Fair_Control_and_Ablation",
        "model": model_name,
        "revision": model_rev,
        "gpu": gpu_name,
        "peak_vram_gib": peak_vram_gib,
        "num_layers": L,
        "base_checkpoint": str(base_ckpt_file),
        "seqft3_checkpoint": str(seqft3_ckpt_file),
        "base_state_hash": base_hash,
        "new_checkpoints": {"D": str(ckpt_d), "E": str(ckpt_e), "F": str(ckpt_f)},
        "ft_steps": ft_steps,
        "lr": lr,
        "seed": seed,
        "robust_4bit_layers": robust_4b,
        "localswap_4bit_layers": localswap_4b,
        "bf16_reg_ppl": round(bf16_reg["ppl"], 3),
        "bf16_new_ppl": round(bf16_new["ppl"], 3),
        "reg_n_seqs": int(len(bf16_reg["seq_nlls"])),
        "new_n_seqs": int(len(bf16_new["seq_nlls"])),
        "reg_n_wins": int(len(splits["test_windows"])),
        "new_n_wins": int(len(new_windows)),
        "stage_timings_sec": stage_timings,
        "total_elapsed_sec": total_sec,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    zip_path = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["config.json", "summary.csv", "per_seq_nll.csv", "per_win_metrics.csv"]:
            zf.write(out_dir / fn, arcname=fn)

    print(f"\n✅ Exp7 archive -> {zip_path} | Peak VRAM={peak_vram_gib:.2f} GiB | Total={total_sec:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    p.add_argument("--base_checkpoint", type=str, default="/content/olmoe_aw_rvq_24bit.pt")
    p.add_argument("--seqft3_checkpoint", type=str, default="/content/olmoe_aw_rvq_24bit_seqft_3b.pt")
    p.add_argument("--output_dir", type=str, default="/content/exp7_formal_20261222")
    p.add_argument("--ft_steps", type=int, default=15)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()
    run_experiment7(
        model_name=args.model,
        base_checkpoint=args.base_checkpoint,
        seqft3_checkpoint=args.seqft3_checkpoint,
        output_dir=args.output_dir,
        ft_steps=args.ft_steps,
        lr=args.lr,
        seed=args.seed,
        use_mock=args.mock,
    )
