#!/usr/bin/env python3
"""
Experiment 8: LUT vs Scale Contribution Ablation on OLMoE-1B-7B.

Core question:
With all uint8 indices and shared base weights W_base strictly frozen, how much of the
PlainFT quality gain comes from Codebooks (LUT) vs per-expert/channel Scales?

Groups (ALL start strictly fresh from persisted base checkpoint, NO recalibration/search):
  - A (Reused): 3-bit LocalSwap-3 base               (olmoe_aw_rvq_24bit.pt)
  - B (Reused): 3-bit LocalSwap-3 PlainFT LUT+Scale  (olmoe_aw_rvq_exp7_E_plainft_ls3.pt)
  - C (NEW)   : 3-bit LocalSwap-3 PlainFT LUT-only   (scales frozen, 15 steps BF16-input)
  - D (NEW)   : 3-bit LocalSwap-3 PlainFT Scale-only (codebooks frozen, 15 steps BF16-input)
  - E (Reused): 4-bit Uniform-4 base                 (olmoe_aw_rvq_24bit.pt)
  - F (Reused): 4-bit Uniform-4 SeqFT LUT+Scale      (olmoe_aw_rvq_exp7_D_seqft_u4.pt)
  - G (NEW)   : 4-bit Uniform-4 PlainFT LUT+Scale    (15 steps BF16-input)
  - H (NEW)   : 3-bit Base + Closed-Form Per-Channel Affine (a*y + b, OLS, 0 grad steps)
  - I (NEW)   : 3-bit PlainFT LUT+Scale + Closed-Form Per-Channel Affine (a*y + b, OLS, 0 grad steps)

Evaluates all 7 groups on BOTH wt2_test_reg (64 seqs) and wt2_test_new (128 seqs),
saves per-sequence NLL, per-window metrics, full-token Top-1, exact LUT/Scale byte sizes,
peak VRAM, per-stage timings, and new checkpoints. Bootstrap analysis runs locally on CPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_entropy_switching import ProgressiveRVQLayerState  # noqa: E402
from scripts.finetune_vq_codebook import _differentiable_dequant, _find_moe_blocks  # noqa: E402
from scripts.run_exp5_layer_map import LayerWiseMixedPrecisionController, _load_wikitext2_splits  # noqa: E402
from scripts.run_exp6_joint_opt import _pack_state_to_cpu, _unpack_state_to_device  # noqa: E402
from scripts.run_exp7_ablation import (  # noqa: E402
    _eval_split_full,
    _load_extra_wt2_test,
    _materialize_cpu_states_to_model,
)
from src.dataset_loader import SimpleMockTokenizer  # noqa: E402
from train import MockMoEForCausalLM  # noqa: E402


def _selective_ft_single_layer(
    mlp_block: nn.Module,
    kind: str,
    state: ProgressiveRVQLayerState,
    num_stages: int,
    x_list: List[torch.Tensor],
    y_list: List[torch.Tensor],
    *,
    train_lut: bool,
    train_scale: bool,
    ft_steps: int = 15,
    lr: float = 2e-3,
    device: torch.device,
) -> Tuple[ProgressiveRVQLayerState, int, int]:
    """Fine-tune ONLY selected subset (codebooks and/or scales) of layer l. Returns (updated_state, lut_bytes, scale_bytes)."""
    assert train_lut or train_scale
    trainable: List[nn.Parameter] = []
    work_specs: List[Dict[str, Any]] = []
    lut_bytes = 0
    scale_bytes = 0

    def _clone_q(q: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal lut_bytes, scale_bytes
        cbs: List[torch.Tensor] = []
        for cb in q["codebooks"][:num_stages]:
            t = cb.detach().to(device=device, dtype=torch.float32)
            lut_bytes += cb.numel() * 2  # fp16 stored size
            if train_lut:
                p = nn.Parameter(t)
                trainable.append(p)
                cbs.append(p)
            else:
                cbs.append(t)
        s_t = q["scales"].detach().to(device=device, dtype=torch.float32)
        scale_bytes += q["scales"].numel() * 2  # fp16 stored size
        if train_scale:
            s_p = nn.Parameter(s_t)
            trainable.append(s_p)
            scales_obj: torch.Tensor = s_p
        else:
            scales_obj = s_t
        return {
            "w_base": q["w_base"].detach().to(device=device, dtype=torch.float32),
            "orig_shape": q["orig_shape"],
            "codebooks": cbs,
            "all_codebooks_orig": q["codebooks"],
            "indices": [idx.detach().to(device) for idx in q["indices"]],
            "scales": scales_obj,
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

    if ft_steps > 0 and x_list:
        opt = torch.optim.Adam(trainable, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_steps, eta_min=lr * 0.1)
        n_b = len(x_list)
        for step in range(ft_steps):
            xb = x_list[step % n_b].detach().clone().to(device)
            yb = y_list[step % n_b].detach().clone().to(device)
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

    return ProgressiveRVQLayerState(
        kind=kind, param_specs=packed_specs, device=device,
    ), lut_bytes, scale_bytes


def _fit_closed_form_channel_affine(
    moe_blocks: List[Tuple[str, nn.Module, str]],
    layer_ios_bf16: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]],
    device: torch.device,
    ridge_eps: float = 1e-5,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], int, float]:
    """
    KBVQ-MoE inspired closed-form per-channel affine compensation: y_hat = a * y_q + b.
    Fits (a, b) in R^{d_model} per layer via closed-form OLS on calibration inputs (0 grad steps).
    Returns (affine_params_per_layer, total_fp16_bytes, elapsed_sec).
    """
    t0 = time.perf_counter()
    affine_params: List[Tuple[torch.Tensor, torch.Tensor]] = []
    total_bytes = 0
    with torch.inference_mode():
        for l_idx, (_, blk, _) in enumerate(moe_blocks):
            yq_chunks, yb_chunks = [], []
            for x_cpu, y_cpu in layer_ios_bf16[l_idx]:
                out = blk(x_cpu.to(device))
                yq = out[0] if isinstance(out, tuple) else out
                yq_chunks.append(yq.float().reshape(-1, yq.shape[-1]))
                yb_chunks.append(y_cpu.to(device).float().reshape(-1, y_cpu.shape[-1]))
            yq_all = torch.cat(yq_chunks, dim=0)  # (N, D)
            yb_all = torch.cat(yb_chunks, dim=0)  # (N, D)
            mq = yq_all.mean(dim=0)
            mb = yb_all.mean(dim=0)
            dq = yq_all - mq
            db = yb_all - mb
            var_q = (dq * dq).mean(dim=0)
            cov_qb = (dq * db).mean(dim=0)
            a = cov_qb / (var_q + ridge_eps)
            # Clamp extreme slopes for numerical stability on near-dead channels
            a = torch.clamp(a, 0.2, 5.0)
            b = mb - a * mq
            a_fp16 = a.to(dtype=torch.float16).cpu()
            b_fp16 = b.to(dtype=torch.float16).cpu()
            affine_params.append((a_fp16, b_fp16))
            total_bytes += (a_fp16.numel() + b_fp16.numel()) * 2
    return affine_params, total_bytes, time.perf_counter() - t0


def _attach_affine_hooks(
    moe_blocks: List[Tuple[str, nn.Module, str]],
    affine_params: List[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> List[Any]:
    handles = []
    for l_idx, (_, blk, _) in enumerate(moe_blocks):
        a_dev = affine_params[l_idx][0].to(device=device)
        b_dev = affine_params[l_idx][1].to(device=device)
        def _mk(a_t: torch.Tensor, b_t: torch.Tensor):
            def _h(_m, _inp, out):
                if isinstance(out, tuple):
                    y = out[0]
                    y_adj = (y.float() * a_t.float() + b_t.float()).to(y.dtype)
                    return (y_adj,) + out[1:]
                return (out.float() * a_t.float() + b_t.float()).to(out.dtype)
            return _h
        handles.append(blk.register_forward_hook(_mk(a_dev, b_dev)))
    return handles


def _run_plainft_ablation_group(
    group_name: str,
    moe_blocks: List[Tuple[str, nn.Module, str]],
    base_states_cpu: List[Dict[str, Any]],
    stage_list: List[int],
    layer_ios_bf16: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]],
    *,
    train_lut: bool,
    train_scale: bool,
    ft_steps: int,
    lr: float,
    device: torch.device,
    save_ckpt_path: Path,
    model_name: str,
    model_rev: str,
    seed: int,
) -> Tuple[float, float, int, int]:
    t0 = time.perf_counter()
    L = len(moe_blocks)
    storage_mb = _materialize_cpu_states_to_model(moe_blocks, base_states_cpu, stage_list, device)
    new_states_cpu: List[Dict[str, Any]] = list(base_states_cpu)
    total_lut_bytes, total_scale_bytes = 0, 0

    for l_idx in range(L):
        _, blk, kind = moe_blocks[l_idx]
        x_in = [x for x, _ in layer_ios_bf16[l_idx]]
        y_tgt = [y for _, y in layer_ios_bf16[l_idx]]
        cur_gpu = _unpack_state_to_device(base_states_cpu[l_idx], device)
        upd_st, lb, sb = _selective_ft_single_layer(
            blk, kind, cur_gpu, stage_list[l_idx], x_in, y_tgt,
            train_lut=train_lut, train_scale=train_scale,
            ft_steps=ft_steps, lr=lr, device=device,
        )
        total_lut_bytes += lb
        total_scale_bytes += sb
        LayerWiseMixedPrecisionController([moe_blocks[l_idx]], [upd_st]).set_layer_stage(0, stage_list[l_idx])
        new_states_cpu[l_idx] = _pack_state_to_cpu(upd_st)
        del cur_gpu, upd_st
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if l_idx % 4 == 0 or l_idx == L - 1:
            print(f"  [{group_name} L{l_idx:02d}/{L-1:02d}] lut={train_lut} scale={train_scale} ({time.perf_counter()-t0:.1f}s)")

    elapsed = time.perf_counter() - t0
    torch.save({
        "group": group_name,
        "train_lut": train_lut,
        "train_scale": train_scale,
        "model_name": model_name,
        "model_revision": model_rev,
        "seed": seed,
        "ft_steps": ft_steps,
        "lr": lr,
        "stage_list": stage_list,
        "layers_4bit": [i for i, s in enumerate(stage_list) if s == 2],
        "layers": new_states_cpu,
    }, save_ckpt_path)
    return storage_mb, elapsed, total_lut_bytes, total_scale_bytes


def run_experiment8(
    model_name: str,
    base_checkpoint: str,
    plainft_ls3_checkpoint: str,
    seqft_u4_checkpoint: str,
    output_dir: str,
    ft_steps: int = 15,
    lr: float = 2e-3,
    seed: int = 42,
    use_mock: bool = False,
) -> None:
    t_all = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_f = Path(base_checkpoint)
    ls3_plain_f = Path(plainft_ls3_checkpoint)
    u4_seq_f = Path(seqft_u4_checkpoint)

    for label, fp in [("base", base_f), ("Exp7-E PlainFT-LS3", ls3_plain_f), ("Exp7-D SeqFT-U4", u4_seq_f)]:
        if not fp.exists():
            raise FileNotFoundError(f"[Exp8 ABORT] Required {label} checkpoint missing: {fp}. Recalibration is disabled.")

    device = torch.device("cuda" if torch.cuda.is_available() and not use_mock else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU_MOCK"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    if use_mock:
        torch.manual_seed(seed)
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(vocab_size=260, d_model=32, d_ff=48, num_layers=4, num_experts=16, top_k=2).to(device).eval()
        calib_batches, calib_bs, calib_seq_len = 2, 2, 32
        n_stage_c_win, ppl_batches, ppl_bs, ppl_seq_len, win_width = 8, 2, 2, 32, 16
        model_rev = "mock"
    else:
        from huggingface_hub import model_info
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_rev = model_info(model_name).sha
        print(f"[Exp8] Loading {model_name} ({model_rev[:8]}) in BF16 onto {gpu_name}...")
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

    print("[Exp8] Capturing BF16 references & BF16 calibration I/Os...")
    bf16_reg = _eval_split_full(model, splits["test_ppl_batches"], splits["test_windows"], device, bf16_ref=None)
    bf16_new = _eval_split_full(model, new_ppl_batches, new_windows, device, bf16_ref=None)
    print(f"  BF16 wt2_test_reg PPL={bf16_reg['ppl']:.3f} | wt2_test_new PPL={bf16_new['ppl']:.3f}")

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

    base_blob = torch.load(base_f, map_location="cpu", weights_only=False)
    base_states_cpu = base_blob["layers"]
    ls3_plain_blob = torch.load(ls3_plain_f, map_location="cpu", weights_only=False)
    ls3_plain_cpu = ls3_plain_blob["layers"]
    u4_seq_blob = torch.load(u4_seq_f, map_location="cpu", weights_only=False)
    u4_seq_cpu = u4_seq_blob["layers"]

    localswap_4b = ls3_plain_blob.get("layers_4bit", [1, 2, 3, 9, 11, 12, 14, 15] if L == 16 else list(range(L // 2, L)))
    st_ls3 = [2 if i in localswap_4b else 1 for i in range(L)]
    st_u4 = [2] * L

    summary_rows: List[Dict[str, Any]] = []
    per_seq_rows: List[Dict[str, Any]] = []
    per_win_rows: List[Dict[str, Any]] = []
    stage_timings: Dict[str, float] = {}

    def _record_group(gid: str, gname: str, bpw: int, st_list: List[int], mb: float, ft_s: float, src: str) -> None:
        reg_m = _eval_split_full(model, splits["test_ppl_batches"], splits["test_windows"], device, bf16_ref=bf16_reg)
        new_m = _eval_split_full(model, new_ppl_batches, new_windows, device, bf16_ref=bf16_new)
        for stag, m in [("wt2_test_reg", reg_m), ("wt2_test_new", new_m)]:
            for si, sn in enumerate(m["seq_nlls"].tolist()):
                per_seq_rows.append({"group": gname, "split": stag, "seq_id": si, "seq_nll": float(sn)})
            for wi in range(len(m["win_kl"])):
                per_win_rows.append({
                    "group": gname, "split": stag, "context": wi,
                    "kl_vs_bf16": float(m["win_kl"][wi]),
                    "gold_nll": float(m["win_nll"][wi]),
                    "top1_match_bf16": int(m["win_top_match"][wi]),
                })
        summary_rows.append({
            "group_id": gid,
            "group": gname,
            "bpw": bpw,
            "source": src,
            "storage_mb": round(mb, 1),
            "reg_ppl": round(reg_m["ppl"], 3),
            "reg_nll": round(reg_m["mean_nll"], 4),
            "reg_full_top1_pct": reg_m["full_top1_agree_pct"],
            "reg_win_kl": reg_m["mean_win_kl"],
            "reg_w5_kl": reg_m["worst5pct_win_kl"],
            "new_ppl": round(new_m["ppl"], 3),
            "new_nll": round(new_m["mean_nll"], 4),
            "new_full_top1_pct": new_m["full_top1_agree_pct"],
            "new_win_kl": new_m["mean_win_kl"],
            "new_w5_kl": new_m["worst5pct_win_kl"],
            "ft_elapsed_sec": round(ft_s, 1),
        })
        print(
            f"  [{gid}:{gname:22s}] REG PPL={reg_m['ppl']:6.3f} (FullTop1={reg_m['full_top1_agree_pct']:5.2f}%) | "
            f"NEW PPL={new_m['ppl']:6.3f} (FullTop1={new_m['full_top1_agree_pct']:5.2f}%, W5KL={new_m['worst5pct_win_kl']:.4f})"
        )

    print("\n=== STEP 1: Reused Reference Groups (A, B, E, F) ===")
    mb_a = _materialize_cpu_states_to_model(moe_blocks, base_states_cpu, st_ls3, device)
    _record_group("A", "3b-Base", 3, st_ls3, mb_a, 0.0, "reused_Exp7B")

    mb_b = _materialize_cpu_states_to_model(moe_blocks, ls3_plain_cpu, st_ls3, device)
    _record_group("B", "3b-PlainFT-LUT+Scale", 3, st_ls3, mb_b, 0.0, "reused_Exp7E")

    mb_e = _materialize_cpu_states_to_model(moe_blocks, base_states_cpu, st_u4, device)
    _record_group("E", "4b-Base", 4, st_u4, mb_e, 0.0, "reused_Exp7A")

    mb_f = _materialize_cpu_states_to_model(moe_blocks, u4_seq_cpu, st_u4, device)
    _record_group("F", "4b-SeqFT-LUT+Scale", 4, st_u4, mb_f, 0.0, "reused_Exp7D")

    print(f"\n=== STEP 2: Group C — 3b-PlainFT-LUT-only ({ft_steps} steps, scales frozen) ===")
    ckpt_c = base_f.with_name("olmoe_aw_rvq_exp8_C_3b_lut_only.pt")
    mb_c, t_c, lut_b_3, scale_b_3 = _run_plainft_ablation_group(
        "C_3b-LUT", moe_blocks, base_states_cpu, st_ls3, layer_ios_bf16,
        train_lut=True, train_scale=False, ft_steps=ft_steps, lr=lr, device=device,
        save_ckpt_path=ckpt_c, model_name=model_name, model_rev=model_rev, seed=seed,
    )
    stage_timings["ft_C"] = round(t_c, 2)
    _record_group("C", "3b-PlainFT-LUT-only", 3, st_ls3, mb_c, t_c, "new_lut_only_from_base")

    print(f"\n=== STEP 3: Group D — 3b-PlainFT-Scale-only ({ft_steps} steps, LUT frozen) ===")
    ckpt_d = base_f.with_name("olmoe_aw_rvq_exp8_D_3b_scale_only.pt")
    mb_d, t_d, _, _ = _run_plainft_ablation_group(
        "D_3b-Scale", moe_blocks, base_states_cpu, st_ls3, layer_ios_bf16,
        train_lut=False, train_scale=True, ft_steps=ft_steps, lr=lr, device=device,
        save_ckpt_path=ckpt_d, model_name=model_name, model_rev=model_rev, seed=seed,
    )
    stage_timings["ft_D"] = round(t_d, 2)
    _record_group("D", "3b-PlainFT-Scale-only", 3, st_ls3, mb_d, t_d, "new_scale_only_from_base")

    print(f"\n=== STEP 4: Group G — 4b-PlainFT-LUT+Scale ({ft_steps} steps, BF16-input) ===")
    ckpt_g = base_f.with_name("olmoe_aw_rvq_exp8_G_4b_plainft.pt")
    mb_g, t_g, lut_b_4, scale_b_4 = _run_plainft_ablation_group(
        "G_4b-PlainFT", moe_blocks, base_states_cpu, st_u4, layer_ios_bf16,
        train_lut=True, train_scale=True, ft_steps=ft_steps, lr=lr, device=device,
        save_ckpt_path=ckpt_g, model_name=model_name, model_rev=model_rev, seed=seed,
    )
    stage_timings["ft_G"] = round(t_g, 2)
    _record_group("G", "4b-PlainFT-LUT+Scale", 4, st_u4, mb_g, t_g, "new_4b_plainft_from_base")

    print("\n=== STEP 5: Group H — 3b-Base + Closed-Form Per-Channel Affine (OLS, 0 grad steps) ===")
    mb_h = _materialize_cpu_states_to_model(moe_blocks, base_states_cpu, st_ls3, device)
    aff_h, aff_bytes_h, t_h = _fit_closed_form_channel_affine(moe_blocks, layer_ios_bf16, device)
    stage_timings["ols_H"] = round(t_h, 2)
    h_handles = _attach_affine_hooks(moe_blocks, aff_h, device)
    _record_group("H", "3b-Base+AffineOLS", 3, st_ls3, mb_h + aff_bytes_h / (1024 ** 2), t_h, "new_ols_affine_on_base")
    for hh in h_handles:
        hh.remove()

    print("\n=== STEP 6: Group I — 3b-PlainFT-LUT+Scale + Closed-Form Per-Channel Affine (OLS, 0 grad steps) ===")
    mb_i = _materialize_cpu_states_to_model(moe_blocks, ls3_plain_cpu, st_ls3, device)
    aff_i, aff_bytes_i, t_i = _fit_closed_form_channel_affine(moe_blocks, layer_ios_bf16, device)
    stage_timings["ols_I"] = round(t_i, 2)
    i_handles = _attach_affine_hooks(moe_blocks, aff_i, device)
    _record_group("I", "3b-PlainFT+AffineOLS", 3, st_ls3, mb_i + aff_bytes_i / (1024 ** 2), t_i, "new_ols_affine_on_plainft")
    for hh in i_handles:
        hh.remove()

    # Save affine OLS parameters cleanly
    aff_ckpt = base_f.with_name("olmoe_aw_rvq_exp8_HI_affine_ols.pt")
    torch.save({"H_affine_on_base": aff_h, "I_affine_on_plainft": aff_i, "affine_bytes": aff_bytes_h}, aff_ckpt)

    # Quick print of R_LUT & R_Scale on NEW test split
    by_id = {r["group_id"]: r for r in summary_rows}
    denom = max(by_id["A"]["new_nll"] - by_id["B"]["new_nll"], 1e-8)
    r_lut = (by_id["A"]["new_nll"] - by_id["C"]["new_nll"]) / denom
    r_scale = (by_id["A"]["new_nll"] - by_id["D"]["new_nll"]) / denom
    print(
        f"\n[Exp8 Quick Summary on NEW split] R_LUT={r_lut*100:.1f}% ({lut_b_3/1024:.1f} KB) | "
        f"R_Scale={r_scale*100:.1f}% ({scale_b_3/1024**2:.2f} MB) | "
        f"AffineOLS({aff_bytes_h/1024:.1f} KB): Base {by_id['A']['new_ppl']:.3f}->{by_id['H']['new_ppl']:.3f}, "
        f"PlainFT {by_id['B']['new_ppl']:.3f}->{by_id['I']['new_ppl']:.3f} | "
        f"4b PlainFT={by_id['G']['new_ppl']:.3f} vs SeqFT={by_id['F']['new_ppl']:.3f}"
    )

    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if device.type == "cuda" else 0.0
    total_sec = round(time.perf_counter() - t_all, 1)

    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(out_dir / "summary.csv", summary_rows)
    _write_csv(out_dir / "per_seq_nll.csv", per_seq_rows)
    _write_csv(out_dir / "per_win_metrics.csv", per_win_rows)

    cfg_out = {
        "experiment": "Exp8_LUT_vs_Scale_Contribution_Ablation",
        "model": model_name,
        "revision": model_rev,
        "gpu": gpu_name,
        "peak_vram_gib": peak_vram_gib,
        "num_layers": L,
        "ft_steps": ft_steps,
        "lr": lr,
        "seed": seed,
        "localswap_4bit_layers": localswap_4b,
        "bf16_reg_ppl": round(bf16_reg["ppl"], 3),
        "bf16_new_ppl": round(bf16_new["ppl"], 3),
        "reg_n_seqs": int(len(bf16_reg["seq_nlls"])),
        "new_n_seqs": int(len(bf16_new["seq_nlls"])),
        "reg_n_wins": int(len(splits["test_windows"])),
        "new_n_wins": int(len(new_windows)),
        "lut_bytes_3b": lut_b_3,
        "scale_bytes_3b": scale_b_3,
        "lut_bytes_4b": lut_b_4,
        "scale_bytes_4b": scale_b_4,
        "affine_bytes_3b": aff_bytes_h,
        "r_lut_new_pct": round(r_lut * 100.0, 2),
        "r_scale_new_pct": round(r_scale * 100.0, 2),
        "new_checkpoints": {"C": str(ckpt_c), "D": str(ckpt_d), "G": str(ckpt_g), "HI_affine": str(aff_ckpt)},
        "stage_timings_sec": stage_timings,
        "total_elapsed_sec": total_sec,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    zip_path = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["config.json", "summary.csv", "per_seq_nll.csv", "per_win_metrics.csv"]:
            zf.write(out_dir / fn, arcname=fn)

    print(f"✅ Exp8 archive -> {zip_path} | Peak VRAM={peak_vram_gib:.2f} GiB | Total={total_sec:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    p.add_argument("--base_checkpoint", type=str, default="/content/olmoe_aw_rvq_24bit.pt")
    p.add_argument("--plainft_ls3_checkpoint", type=str, default="/content/olmoe_aw_rvq_exp7_E_plainft_ls3.pt")
    p.add_argument("--seqft_u4_checkpoint", type=str, default="/content/olmoe_aw_rvq_exp7_D_seqft_u4.pt")
    p.add_argument("--output_dir", type=str, default="/content/exp8_formal_20261222")
    p.add_argument("--ft_steps", type=int, default=15)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()
    run_experiment8(
        model_name=args.model,
        base_checkpoint=args.base_checkpoint,
        plainft_ls3_checkpoint=args.plainft_ls3_checkpoint,
        seqft_u4_checkpoint=args.seqft_u4_checkpoint,
        output_dir=args.output_dir,
        ft_steps=args.ft_steps,
        lr=args.lr,
        seed=args.seed,
        use_mock=args.mock,
    )
