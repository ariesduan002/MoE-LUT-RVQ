#!/usr/bin/env python3
"""
Exp9-A: Fair Industry Head-to-Head Quality Benchmark on OLMoE-1B-7B.

Compares 6 models under identical evaluation splits (zero leakage):
  1. BF16           (Unquantized reference)
  2. BnB-NF4        (bitsandbytes 4-bit NormalFloat + Double Quant, native HF)
  3. Group-INT4-g128 (Symmetric per-group g=128 INT4 on MoE experts, 4.125 bpw)
  4. Group-INT3-g128 (Symmetric per-group g=128 INT3 on MoE experts, 3.125 bpw)
  5. Ours-4b        (Reused AW-RVQ-LUT 4.26 bpw + 63s Scale-only PlainFT)
  6. Ours-3b        (Reused AW-RVQ-LUT 3.26 bpw Robust-3 + 63s Scale-only PlainFT)

Four evaluation dimensions:
  - WikiText-2 NEW (128 unseen seqs x 256 tok): PPL + Full-Token Top-1 vs BF16
  - C4 OOD         (128 real web seqs x 256 tok): PPL + Full-Token Top-1 vs BF16
  - ARC-Challenge  (200 test questions): length-normalized log-likelihood accuracy
  - GSM8K          (50 test problems): official chat template greedy exact-match accuracy

Also persists /content/olmoe_exp9_ours4b_scaleft.pt and /content/olmoe_exp9_ours3b_scaleft.pt
for Exp9-B standalone VRAM & Triton speed benchmarking.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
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
from scripts.run_exp5_layer_map import _load_wikitext2_splits  # noqa: E402
from scripts.run_exp7_ablation import _load_extra_wt2_test, _materialize_cpu_states_to_model  # noqa: E402
from scripts.run_exp8_lut_vs_scale import _run_plainft_ablation_group  # noqa: E402
from src.dataset_loader import SimpleMockTokenizer  # noqa: E402
from train import MockMoEForCausalLM  # noqa: E402


def _quantize_tensor_group_int(w: torch.Tensor, bits: int, group_size: int = 128) -> torch.Tensor:
    """Symmetric per-group uniform quantization (exact Marlin/AWQ/GPTQ group-wise INT4/INT3 grid)."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    w_f = w.float()
    K = orig_shape[-1]
    pad = (group_size - (K % group_size)) % group_size
    if pad > 0:
        w_f = F.pad(w_f, (0, pad))
    w_g = w_f.reshape(-1, group_size)
    qmax = (1 << (bits - 1)) - 1
    scale = w_g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    w_q = torch.round(w_g / scale).clamp(-qmax, qmax) * scale
    w_q = w_q.reshape(*orig_shape[:-1], K + pad)
    if pad > 0:
        w_q = w_q[..., :K]
    return w_q.to(dtype=orig_dtype)


def _apply_group_int_to_moe(
    moe_blocks: List[Tuple[str, torch.nn.Module, str]],
    bf16_backup: List[Dict[str, torch.Tensor]],
    bits: int,
    group_size: int = 128,
) -> float:
    """Quantize all MoE expert weights from BF16 backup using group-wise INT4/INT3. Returns expert storage MB."""
    total_bits = 0
    with torch.no_grad():
        for l_idx, (_, blk, kind) in enumerate(moe_blocks):
            bmap = bf16_backup[l_idx]
            for pname, p in blk.named_parameters():
                if pname in bmap:
                    w_orig = bmap[pname].to(device=p.device, dtype=p.dtype)
                    p.data.copy_(_quantize_tensor_group_int(w_orig, bits=bits, group_size=group_size))
                    n = w_orig.numel()
                    total_bits += n * bits + (n // group_size) * 16  # indices + fp16 group scales
    return total_bits / (8.0 * 1024 ** 2)


def _restore_bf16_moe(
    moe_blocks: List[Tuple[str, torch.nn.Module, str]],
    bf16_backup: List[Dict[str, torch.Tensor]],
) -> None:
    with torch.no_grad():
        for l_idx, (_, blk, _) in enumerate(moe_blocks):
            bmap = bf16_backup[l_idx]
            for pname, p in blk.named_parameters():
                if pname in bmap:
                    p.data.copy_(bmap[pname].to(device=p.device, dtype=p.dtype))


def _load_c4_ood_batches(
    tokenizer: Any, n_seqs: int = 128, seq_len: int = 256, bs: int = 4, use_mock: bool = False, seed: int = 42
) -> Tuple[List[torch.Tensor], str]:
    if use_mock:
        torch.manual_seed(seed + 909)
        chunks = torch.randint(4, 260, (8, 32), dtype=torch.long)
        return [chunks[i : i + 2] for i in range(0, 8, 2)], "mock_c4"

    from datasets import load_dataset
    needed_tokens = n_seqs * seq_len
    toks: List[int] = []
    source_name = "allenai/c4:en:validation"
    try:
        ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        for row in ds:
            txt = row.get("text", "").strip()
            if len(txt) < 100:
                continue
            toks.extend(tokenizer.encode(txt, add_special_tokens=False))
            if len(toks) >= needed_tokens:
                break
    except Exception as exc:
        print(f"[Exp9-A WARN] C4 streaming unavailable ({exc}); falling back to Salesforce/wikitext-103 validation")
        source_name = "Salesforce/wikitext-103-raw-v1:validation"
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        text = "\n\n".join(r["text"] for r in ds if r["text"].strip())
        toks = tokenizer.encode(text, add_special_tokens=False)[:needed_tokens]

    ids = torch.tensor(toks[:needed_tokens], dtype=torch.long)
    actual_seqs = ids.numel() // seq_len
    chunks = ids[: actual_seqs * seq_len].view(actual_seqs, seq_len)
    batches = [chunks[i : i + bs] for i in range(0, actual_seqs, bs) if chunks[i : i + bs].shape[0] > 0]
    return batches, source_name


def _load_arc_challenge(n_items: int = 200, use_mock: bool = False) -> List[Dict[str, Any]]:
    if use_mock:
        return [
            {"id": f"m{i}", "question": f"Mock question {i}?", "choices": ["alpha", "beta", "gamma", "delta"], "answer_idx": i % 4}
            for i in range(4)
        ]
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for row in ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ans_key = row["answerKey"]
        if ans_key not in labels:
            continue
        items.append({
            "id": row["id"],
            "question": row["question"],
            "choices": texts,
            "answer_idx": labels.index(ans_key),
        })
        if len(items) >= n_items:
            break
    return items


def _load_gsm8k(n_items: int = 50, use_mock: bool = False) -> List[Dict[str, Any]]:
    if use_mock:
        return [{"id": i, "question": "What is 2 + 2?", "gold": "4"} for i in range(2)]
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for i, row in enumerate(ds):
        if i >= n_items:
            break
        m = re.search(r"####\s*(-?[\d,\.]+)", row["answer"])
        gold = m.group(1).replace(",", "").strip() if m else ""
        items.append({"id": i, "question": row["question"], "gold": gold})
    return items


def _extract_last_number(text: str) -> str:
    # Prefer #### answer format if present, else last number in generation
    m = re.search(r"####\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return ""
    return nums[-1].replace(",", "").strip().rstrip(".")


@torch.inference_mode()
def _eval_lm_batches(
    model: torch.nn.Module,
    batches: List[torch.Tensor],
    device: torch.device,
    bf16_top1_ref: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Any]:
    model.eval()
    seq_nlls: List[float] = []
    nll_sum, tok_cnt = 0.0, 0
    top1_list: List[torch.Tensor] = []
    match_cnt, total_cnt = 0, 0

    for b_idx, batch in enumerate(batches):
        x = batch.to(device)
        logits = _extract_logits(model(input_ids=x))[:, :-1, :].float()
        targets = x[:, 1:]
        tok_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view(targets.shape)
        for rm in tok_loss.mean(dim=1).tolist():
            seq_nlls.append(float(rm))
        nll_sum += float(tok_loss.sum().item())
        tok_cnt += int(targets.numel())

        preds = logits.argmax(dim=-1).cpu().to(torch.int32)
        if bf16_top1_ref is None:
            top1_list.append(preds)
        else:
            ref_p = bf16_top1_ref[b_idx]
            match_cnt += int((preds == ref_p).sum().item())
            total_cnt += int(preds.numel())

    mean_nll = nll_sum / max(tok_cnt, 1)
    return {
        "seq_nlls": np.array(seq_nlls, dtype=np.float64),
        "mean_nll": mean_nll,
        "ppl": math.exp(min(mean_nll, 20.0)),
        "top1_preds": top1_list if bf16_top1_ref is None else None,
        "full_top1_pct": 100.0 if bf16_top1_ref is None else round(100.0 * match_cnt / max(total_cnt, 1), 3),
    }


@torch.inference_mode()
def _eval_arc_challenge(
    model: torch.nn.Module,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    device: torch.device,
    use_mock: bool = False,
) -> Tuple[float, List[int]]:
    model.eval()
    correct_flags: List[int] = []
    for item in items:
        if use_mock:
            correct_flags.append(1)
            continue
        prefix = f"Question: {item['question']}\nAnswer:"
        pref_ids = tokenizer.encode(prefix, add_special_tokens=True)
        scores = []
        for choice in item["choices"]:
            full_ids = tokenizer.encode(f"{prefix} {choice}", add_special_tokens=True)
            cand_start = len(pref_ids)
            if len(full_ids) <= cand_start:
                scores.append(-1e9)
                continue
            inp = torch.tensor([full_ids], device=device, dtype=torch.long)
            logits = _extract_logits(model(input_ids=inp))[0, :-1, :].float()
            targets = inp[0, 1:]
            log_probs = F.log_softmax(logits, dim=-1)
            tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            # Length-normalized log-likelihood over candidate answer tokens
            cand_lp = tok_lp[cand_start - 1 :].mean().item()
            scores.append(cand_lp)
        pred = int(np.argmax(scores))
        correct_flags.append(int(pred == item["answer_idx"]))
    acc = 100.0 * sum(correct_flags) / max(len(correct_flags), 1)
    return round(acc, 2), correct_flags


@torch.inference_mode()
def _eval_gsm8k(
    model: torch.nn.Module,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    device: torch.device,
    max_new_tokens: int = 256,
    batch_size: int = 8,
    use_mock: bool = False,
) -> Tuple[float, List[int]]:
    model.eval()
    if use_mock:
        return 50.0, [1, 0][: len(items)]

    # Left-pad for batched greedy generation
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    correct_flags: List[int] = []
    prompts = []
    for item in items:
        msg = [{"role": "user", "content": f"Solve the following math problem step by step. Put the final numeric answer after ####.\n\n{item['question']}"}]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            p_txt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        else:
            p_txt = f"Question: {item['question']}\nLet's solve step by step:\n"
        prompts.append(p_txt)

    for i in range(0, len(prompts), batch_size):
        batch_p = prompts[i : i + batch_size]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        for j, g_row in enumerate(gen_ids):
            txt = tokenizer.decode(g_row[in_len:], skip_special_tokens=True)
            pred_num = _extract_last_number(txt)
            gold_num = items[i + j]["gold"]
            try:
                ok = int(abs(float(pred_num) - float(gold_num)) < 1e-4)
            except ValueError:
                ok = int(pred_num == gold_num and gold_num != "")
            correct_flags.append(ok)

    tokenizer.padding_side = orig_padding_side
    acc = 100.0 * sum(correct_flags) / max(len(correct_flags), 1)
    return round(acc, 2), correct_flags


def run_exp9a(
    model_name: str,
    base_checkpoint: str,
    output_dir: str,
    ft_steps: int = 15,
    arc_n: int = 200,
    gsm_n: int = 50,
    seed: int = 42,
    use_mock: bool = False,
) -> None:
    t_all = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_f = Path(base_checkpoint)
    if not base_f.exists():
        raise FileNotFoundError(f"[Exp9-A ABORT] Base checkpoint missing: {base_f}")

    device = torch.device("cuda" if torch.cuda.is_available() and not use_mock else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU_MOCK"

    if use_mock:
        torch.manual_seed(seed)
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(vocab_size=260, d_model=32, d_ff=48, num_layers=4, num_experts=16, top_k=2).to(device).eval()
        calib_batches, calib_bs, calib_seq_len = 2, 2, 32
        n_stage_c_win, ppl_batches, ppl_bs, ppl_seq_len, win_width = 8, 2, 2, 32, 16
        model_rev = "mock"
        ft_steps = 3
    else:
        from huggingface_hub import model_info
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_rev = model_info(model_name).sha
        print(f"[Exp9-A] Loading {model_name} ({model_rev[:8]}) in BF16 onto {gpu_name}...")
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
        tokenizer, calib_batches=calib_batches, calib_bs=calib_bs, calib_seq_len=calib_seq_len,
        n_stage_a=8, n_stage_c_win=n_stage_c_win, win_width=win_width,
        ppl_batches=ppl_batches, ppl_bs=ppl_bs, ppl_seq_len=ppl_seq_len,
        seed=seed, use_mock=use_mock,
    )
    wt2_new_batches, _ = _load_extra_wt2_test(tokenizer, use_mock=use_mock, seed=seed)
    c4_batches, c4_source = _load_c4_ood_batches(tokenizer, n_seqs=128, seq_len=256, bs=4, use_mock=use_mock, seed=seed)
    arc_items = _load_arc_challenge(n_items=arc_n, use_mock=use_mock)
    gsm_items = _load_gsm8k(n_items=gsm_n, use_mock=use_mock)
    print(f"[Exp9-A] Loaded benchmarks: WT2-NEW({len(wt2_new_batches)}b), C4-OOD({len(c4_batches)}b, {c4_source}), ARC-C({len(arc_items)}), GSM8K({len(gsm_items)})")

    # Backup original BF16 MoE expert weights to CPU for Group-INT4 / Group-INT3 baselines & capture calib I/O
    bf16_backup: List[Dict[str, torch.Tensor]] = []
    bf16_expert_mb = 0.0
    for _, blk, _ in moe_blocks:
        bmap = {}
        for pname, p in blk.named_parameters():
            if "expert" in pname:
                bmap[pname] = p.detach().cpu().clone()
                bf16_expert_mb += p.numel() * p.element_size() / (1024 ** 2)
        bf16_backup.append(bmap)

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

    summary_rows: List[Dict[str, Any]] = []
    per_seq_rows: List[Dict[str, Any]] = []
    per_task_rows: List[Dict[str, Any]] = []

    bf16_wt2_ref = None
    bf16_c4_ref = None

    def _eval_and_log(mname: str, bpw: float, exp_mb: float, mdl: torch.nn.Module, is_bf16: bool = False) -> None:
        nonlocal bf16_wt2_ref, bf16_c4_ref
        t0 = time.perf_counter()
        wt2_m = _eval_lm_batches(mdl, wt2_new_batches, device, bf16_top1_ref=None if is_bf16 else bf16_wt2_ref)
        c4_m = _eval_lm_batches(mdl, c4_batches, device, bf16_top1_ref=None if is_bf16 else bf16_c4_ref)
        if is_bf16:
            bf16_wt2_ref = wt2_m["top1_preds"]
            bf16_c4_ref = c4_m["top1_preds"]
        arc_acc, arc_flags = _eval_arc_challenge(mdl, tokenizer, arc_items, device, use_mock=use_mock)
        gsm_acc, gsm_flags = _eval_gsm8k(mdl, tokenizer, gsm_items, device, use_mock=use_mock)

        for si, sn in enumerate(wt2_m["seq_nlls"].tolist()):
            per_seq_rows.append({"model": mname, "dataset": "wt2_new", "seq_id": si, "seq_nll": float(sn)})
        for si, sn in enumerate(c4_m["seq_nlls"].tolist()):
            per_seq_rows.append({"model": mname, "dataset": "c4_ood", "seq_id": si, "seq_nll": float(sn)})
        for qi, ok in enumerate(arc_flags):
            per_task_rows.append({"model": mname, "task": "arc_c", "item_id": qi, "correct": int(ok)})
        for qi, ok in enumerate(gsm_flags):
            per_task_rows.append({"model": mname, "task": "gsm8k", "item_id": qi, "correct": int(ok)})

        row = {
            "model": mname,
            "bpw": round(bpw, 2),
            "expert_mb": round(exp_mb, 1),
            "wt2_ppl": round(wt2_m["ppl"], 3),
            "wt2_nll": round(wt2_m["mean_nll"], 4),
            "wt2_top1_pct": wt2_m["full_top1_pct"],
            "c4_ppl": round(c4_m["ppl"], 3),
            "c4_nll": round(c4_m["mean_nll"], 4),
            "c4_top1_pct": c4_m["full_top1_pct"],
            "arc_c_acc_pct": arc_acc,
            "gsm8k_acc_pct": gsm_acc,
            "eval_sec": round(time.perf_counter() - t0, 1),
        }
        summary_rows.append(row)
        print(
            f"  [{mname:16s}] bpw={row['bpw']:4.2f} MB={row['expert_mb']:6.1f} | "
            f"WT2={row['wt2_ppl']:6.3f} (Top1={row['wt2_top1_pct']:5.2f}%) | "
            f"C4={row['c4_ppl']:6.3f} (Top1={row['c4_top1_pct']:5.2f}%) | "
            f"ARC-C={row['arc_c_acc_pct']:5.1f}% | GSM8K={row['gsm8k_acc_pct']:5.1f}% ({row['eval_sec']}s)"
        )

    print("\n=== 1. BF16 Reference ===")
    _eval_and_log("BF16", 16.0, bf16_expert_mb, model, is_bf16=True)

    print("\n=== 2. Group-INT4-g128 (Industry AWQ/Marlin Grid) ===")
    mb_i4 = _apply_group_int_to_moe(moe_blocks, bf16_backup, bits=4, group_size=128)
    _eval_and_log("Group-INT4-g128", 4.13, mb_i4, model)

    print("\n=== 3. Group-INT3-g128 (Industry 3-bit Grid) ===")
    mb_i3 = _apply_group_int_to_moe(moe_blocks, bf16_backup, bits=3, group_size=128)
    _eval_and_log("Group-INT3-g128", 3.13, mb_i3, model)

    # Restore BF16 and free bf16_backup before Scale-only PlainFT
    _restore_bf16_moe(moe_blocks, bf16_backup)
    del bf16_backup
    gc.collect()

    base_blob = torch.load(base_f, map_location="cpu", weights_only=False)
    base_states_cpu = base_blob["layers"]
    st_u4 = [2] * L
    robust_4b = [1, 2, 3, 6, 9, 13, 14, 15] if L == 16 else list(range(L // 2))
    st_rob3 = [2 if i in robust_4b else 1 for i in range(L)]

    print(f"\n=== 4. Ours-4b (AW-RVQ-LUT 4.26 bpw + {ft_steps}-step Scale-only PlainFT) ===")
    ckpt_4b = base_f.with_name("olmoe_exp9_ours4b_scaleft.pt")
    mb_o4, t_o4, _, _ = _run_plainft_ablation_group(
        "Ours-4b-Scale", moe_blocks, base_states_cpu, st_u4, layer_ios_bf16,
        train_lut=False, train_scale=True, ft_steps=ft_steps, lr=2e-3, device=device,
        save_ckpt_path=ckpt_4b, model_name=model_name, model_rev=model_rev, seed=seed,
    )
    _eval_and_log("Ours-4b", 4.26, mb_o4, model)

    print(f"\n=== 5. Ours-3b (AW-RVQ-LUT 3.26 bpw Robust-3 + {ft_steps}-step Scale-only PlainFT) ===")
    ckpt_3b = base_f.with_name("olmoe_exp9_ours3b_scaleft.pt")
    mb_o3, t_o3, _, _ = _run_plainft_ablation_group(
        "Ours-3b-Scale", moe_blocks, base_states_cpu, st_rob3, layer_ios_bf16,
        train_lut=False, train_scale=True, ft_steps=ft_steps, lr=2e-3, device=device,
        save_ckpt_path=ckpt_3b, model_name=model_name, model_rev=model_rev, seed=seed,
    )
    _eval_and_log("Ours-3b", 3.26, mb_o3, model)

    # Free BF16 model before loading standalone BnB-NF4 (prevents L4 22GB OOM!)
    del model, moe_blocks, base_blob, base_states_cpu, layer_ios_bf16
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not use_mock:
        print("\n=== 6. BitsAndBytes NF4 (Double Quant, Native HF 4-bit Baseline) ===")
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        bnb_model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=model_rev, quantization_config=bnb_cfg,
            device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True,
        ).eval()
        bnb_vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        _eval_and_log("BnB-NF4", 4.50, bnb_vram_mb, bnb_model)
        del bnb_model
        gc.collect()
        torch.cuda.empty_cache()

    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(out_dir / "summary.csv", summary_rows)
    _write_csv(out_dir / "per_seq_nll.csv", per_seq_rows)
    _write_csv(out_dir / "per_task_items.csv", per_task_rows)

    cfg_out = {
        "experiment": "Exp9A_Industry_Head_to_Head_Quality",
        "model": model_name,
        "revision": model_rev,
        "gpu": gpu_name,
        "c4_source": c4_source,
        "n_wt2_seqs": len(wt2_new_batches) * wt2_new_batches[0].shape[0],
        "n_c4_seqs": len(c4_batches) * c4_batches[0].shape[0],
        "n_arc_items": len(arc_items),
        "n_gsm8k_items": len(gsm_items),
        "ours4b_ckpt": str(ckpt_4b),
        "ours3b_ckpt": str(ckpt_3b),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    zip_path = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["config.json", "summary.csv", "per_seq_nll.csv", "per_task_items.csv"]:
            zf.write(out_dir / fn, arcname=fn)
    print(f"\n✅ Exp9-A archive -> {zip_path} (Total: {cfg_out['total_elapsed_sec']}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    p.add_argument("--base_checkpoint", type=str, default="/content/olmoe_aw_rvq_24bit.pt")
    p.add_argument("--output_dir", type=str, default="/content/exp9a_formal_20261222")
    p.add_argument("--ft_steps", type=int, default=15)
    p.add_argument("--arc_n", type=int, default=200)
    p.add_argument("--gsm_n", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()
    run_exp9a(
        model_name=args.model,
        base_checkpoint=args.base_checkpoint,
        output_dir=args.output_dir,
        ft_steps=args.ft_steps,
        arc_n=args.arc_n,
        gsm_n=args.gsm_n,
        seed=args.seed,
        use_mock=args.mock,
    )
