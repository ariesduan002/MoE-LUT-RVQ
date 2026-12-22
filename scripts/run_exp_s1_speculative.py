#!/usr/bin/env python3
"""
Exp-S1: MoE Speculative Decoding Gain Boundary Analysis on OLMoE-1B-7B.

Zero training — reuses persisted AW-RVQ-LUT checkpoint (/content/olmoe_aw_rvq_24bit.pt).
Evaluates Batch=1 greedy speculative decoding with REAL KV Cache (DynamicCache) across:
  - Draft configs: 2-bit Top-8, 2-bit Top-4
  - Target config: 4-bit Top-8
  - Draft lengths: K in {1, 2, 4, 8}

Measures all 8 required boundary metrics:
  1. Draft / Target Top-1 agreement rate (first-token & all-position)
  2. Mean consecutive accepted length & tokens produced per round (1 + alpha_mean)
  3. Draft / Target active expert overlap rate (Recall = |D∩T|/|T|, Precision = |D∩T|/|D|, Jaccard)
  4. Verify unique active expert count per layer across K+1 positions (out of 64)
  5. Draft single-step wall-clock latency (unfused materialized-PyTorch reference only!)
  6. Verify multi-position (K+1) wall-clock latency (unfused materialized-PyTorch reference only!)
  7. KV Cache delta VRAM (MB)
  8. Exact greedy output parity (100% token-for-token match vs pure Target 4-bit greedy)

Note: Before fused Triton kernel integration, routing overlap, acceptance length, and unique
expert counts are hardware-invariant architectural truths; materialized-PyTorch wall-clock
timings are logged strictly as unfused reference and NOT used to claim deployment speedup.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_rvq_speculative import _extract_logits  # noqa: E402
from scripts.finetune_vq_codebook import _find_moe_blocks  # noqa: E402
from scripts.run_exp5_layer_map import LayerWiseMixedPrecisionController  # noqa: E402
from scripts.run_exp6_joint_opt import _unpack_state_to_device  # noqa: E402
from src.dataset_loader import SimpleMockTokenizer  # noqa: E402
from train import MockMoEForCausalLM  # noqa: E402


def _set_moe_topk(moe_blocks: List[Tuple[str, torch.nn.Module, str]], top_k: int) -> None:
    """Temporarily set top_k on every MoE router/block (supports OLMoE & MockMoE)."""
    for _, blk, _ in moe_blocks:
        if hasattr(blk, "top_k"):
            blk.top_k = top_k
        if hasattr(blk, "num_experts_per_tok"):
            blk.num_experts_per_tok = top_k
        if hasattr(blk, "gate") and hasattr(blk.gate, "top_k"):
            blk.gate.top_k = top_k
        if hasattr(blk, "router") and hasattr(blk.router, "top_k"):
            blk.router.top_k = top_k


class _RouterCapture:
    """Captures active top-k expert indices per layer for every forward pass."""

    def __init__(self, moe_blocks: List[Tuple[str, torch.nn.Module, str]]) -> None:
        self.moe_blocks = moe_blocks
        self.L = len(moe_blocks)
        self.records: Dict[int, List[torch.Tensor]] = {i: [] for i in range(self.L)}
        self._handles: List[Any] = []

    def clear(self) -> None:
        for i in range(self.L):
            self.records[i].clear()

    def attach(self) -> None:
        self.detach()
        for idx, (_, blk, _) in enumerate(self.moe_blocks):
            gate = getattr(blk, "gate", None) or getattr(blk, "router", None)
            if gate is None:
                continue

            def _mk_hook(layer_i: int, block_ref: torch.nn.Module):
                def _hook(_m, _inp, out):
                    # Case 1: router returns (weights, indices) or (logits, weights, indices)
                    if isinstance(out, tuple):
                        # Find integer tensor of expert indices
                        idx_t = None
                        for item in out:
                            if torch.is_tensor(item) and item.dtype in (torch.int32, torch.int64):
                                idx_t = item
                                break
                        if idx_t is not None:
                            self.records[layer_i].append(idx_t.detach().cpu())
                            return
                        logits = out[0]
                    else:
                        logits = out
                    if torch.is_tensor(logits):
                        k = getattr(block_ref, "top_k", None) or getattr(block_ref, "num_experts_per_tok", 8)
                        top_idx = torch.topk(logits, k=int(k), dim=-1).indices
                        self.records[layer_i].append(top_idx.detach().cpu())
                return _hook

            self._handles.append(gate.register_forward_hook(_mk_hook(idx, blk)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def pop_last_positions(self, n_pos: int) -> List[List[set]]:
        """Return per-layer list of length n_pos of expert-id sets from the latest forward pass."""
        out: List[List[set]] = []
        for i in range(self.L):
            if not self.records[i]:
                out.append([set() for _ in range(n_pos)])
                continue
            t = self.records[i][-1]  # shape (T, K) or (B, T, K)
            if t.ndim == 3:
                t = t[0]
            # Keep last n_pos rows
            t = t[-n_pos:]
            out.append([set(row.tolist()) for row in t])
        return out


def _crop_kv_cache(past_kv: Any, new_len: int) -> Any:
    """Crop HuggingFace DynamicCache (v4/v5) or legacy tuple KV cache to exact length new_len."""
    if past_kv is None:
        return None
    if hasattr(past_kv, "crop") and hasattr(past_kv, "get_seq_length"):
        cur_len = int(past_kv.get_seq_length())
        n_remove = cur_len - int(new_len)
        if n_remove > 0:
            try:
                past_kv.crop(-n_remove)
            except ValueError:
                past_kv.crop(int(new_len))
        return past_kv
    if hasattr(past_kv, "crop"):
        past_kv.crop(int(new_len))
        return past_kv
    # Legacy tuple of (k, v) per layer
    cropped = []
    for k, v in past_kv:
        cropped.append((k[:, :, :new_len, :].contiguous(), v[:, :, :new_len, :].contiguous()))
    return tuple(cropped)


def _kv_cache_bytes(past_kv: Any) -> int:
    if past_kv is None:
        return 0
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        return sum(t.numel() * t.element_size() for t in past_kv.key_cache) + sum(
            t.numel() * t.element_size() for t in past_kv.value_cache
        )
    if hasattr(past_kv, "layers"):
        total = 0
        for layer in past_kv.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if torch.is_tensor(t):
                    total += t.numel() * t.element_size()
        return total
    if isinstance(past_kv, tuple):
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in past_kv)
    return 0


def _load_prompts(tokenizer: Any, n_prompts: int, prompt_len: int, use_mock: bool, seed: int) -> List[torch.Tensor]:
    if use_mock:
        torch.manual_seed(seed + 101)
        return [torch.randint(4, 260, (1, 16), dtype=torch.long) for _ in range(2)]
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(r["text"] for r in ds if r["text"].strip())
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    # Sample well-spaced prompts from the held-out test split
    stride = max(prompt_len * 2, (ids.numel() - prompt_len) // max(n_prompts, 1))
    prompts = []
    for i in range(n_prompts):
        st = i * stride
        prompts.append(ids[st : st + prompt_len].unsqueeze(0).clone())
    return prompts


@torch.inference_mode()
def _forward_with_cache(model: torch.nn.Module, input_ids: torch.Tensor, past_kv: Any, use_mock: bool) -> Tuple[torch.Tensor, Any]:
    if use_mock:
        # MockMoEForCausalLM doesn't have KV cache; run full sequence fallback in mock mode
        logits = _extract_logits(model(input_ids=input_ids))
        return logits, None
    out = model(input_ids=input_ids, past_key_values=past_kv, use_cache=True)
    return out.logits, out.past_key_values


@torch.inference_mode()
def _run_pure_target_greedy(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
    use_mock: bool,
) -> Tuple[List[int], float]:
    """Generate exact reference tokens using pure Target 4-bit Top-8 with real KV cache."""
    seq = prompt_ids.to(device)
    generated: List[int] = []
    if use_mock:
        for _ in range(max_new_tokens):
            logits = _extract_logits(model(input_ids=seq))
            nxt = int(logits[0, -1].argmax().item())
            generated.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]], device=device, dtype=torch.long)], dim=1)
        return generated, 0.0

    # Prefill
    logits, past_kv = _forward_with_cache(model, seq, None, use_mock=False)
    nxt = int(logits[0, -1].argmax().item())
    generated.append(nxt)
    for _ in range(max_new_tokens - 1):
        tok_in = torch.tensor([[nxt]], device=device, dtype=torch.long)
        logits, past_kv = _forward_with_cache(model, tok_in, past_kv, use_mock=False)
        nxt = int(logits[0, -1].argmax().item())
        generated.append(nxt)
    kv_mb = _kv_cache_bytes(past_kv) / (1024 ** 2)
    return generated, kv_mb


def run_exp_s1(
    model_name: str,
    checkpoint_path: str,
    output_dir: str,
    n_prompts: int = 8,
    prompt_len: int = 64,
    max_new_tokens: int = 64,
    seed: int = 42,
    use_mock: bool = False,
) -> None:
    t_all = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"[Exp-S1 ABORT] Checkpoint missing: {ckpt_file}")

    device = torch.device("cuda" if torch.cuda.is_available() and not use_mock else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU_MOCK"

    if use_mock:
        torch.manual_seed(seed)
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(vocab_size=260, d_model=32, d_ff=48, num_layers=4, num_experts=16, top_k=2).to(device).eval()
        model_rev = "mock"
        max_new_tokens = 12
        draft_ks = [1, 2, 4]
        draft_topks = [2, 1]
        target_topk = 2
        n_experts = 16
    else:
        from huggingface_hub import model_info
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_rev = model_info(model_name).sha
        print(f"[Exp-S1] Loading {model_name} ({model_rev[:8]}) onto {gpu_name}...")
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
        draft_ks = [1, 2, 4, 8]
        draft_topks = [8, 4]
        target_topk = 8
        n_experts = 64

    moe_blocks = _find_moe_blocks(model)
    L = len(moe_blocks)
    print(f"[Exp-S1] Loading persisted RVQ checkpoint -> {ckpt_file}")
    blob = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    states_gpu = [_unpack_state_to_device(st, device) for st in blob["layers"]]
    ctrl = LayerWiseMixedPrecisionController(moe_blocks, states_gpu)

    prompts = _load_prompts(tokenizer, n_prompts=n_prompts, prompt_len=prompt_len, use_mock=use_mock, seed=seed)
    router_cap = _RouterCapture(moe_blocks)

    # 1. Pure Target 4-bit Top-8 Greedy Reference (Ground Truth for Exact Parity)
    print(f"[Exp-S1] Generating pure Target 4-bit Top-{target_topk} greedy references ({len(prompts)} prompts x {max_new_tokens} tokens)...")
    ctrl.apply_policy([2] * L)
    _set_moe_topk(moe_blocks, target_topk)
    target_refs: List[List[int]] = []
    base_kv_mbs: List[float] = []
    for p_ids in prompts:
        toks, kv_mb = _run_pure_target_greedy(model, p_ids, max_new_tokens, device, use_mock)
        target_refs.append(toks)
        base_kv_mbs.append(kv_mb)
    mean_base_kv_mb = float(np.mean(base_kv_mbs))
    print(f"  Target 4-bit reference done | Base KV Cache @ {prompt_len + max_new_tokens} tok = {mean_base_kv_mb:.2f} MB")

    # 2. Speculative Decoding Boundary Sweep
    summary_rows: List[Dict[str, Any]] = []
    round_rows: List[Dict[str, Any]] = []
    layer_rows: List[Dict[str, Any]] = []

    router_cap.attach()
    for d_topk in draft_topks:
        draft_label = f"2bit-Top{d_topk}"
        for K in draft_ks:
            t_cfg = time.perf_counter()
            all_accepted: List[int] = []
            first_tok_agree: List[int] = []
            all_pos_agree: List[int] = []
            draft_step_ms: List[float] = []
            verify_ms: List[float] = []
            kv_delta_mbs: List[float] = []
            exact_matches = 0
            total_tokens_checked = 0
            exact_token_matches = 0

            # Per-layer accumulators
            layer_recall = [[] for _ in range(L)]
            layer_prec = [[] for _ in range(L)]
            layer_jacc = [[] for _ in range(L)]
            layer_verify_uniq = [[] for _ in range(L)]

            for p_idx, p_ids in enumerate(prompts):
                seq = p_ids.to(device)
                gen_tokens: List[int] = []
                # Prefill Target & Draft KV caches with prompt
                if not use_mock:
                    ctrl.apply_policy([2] * L)
                    _set_moe_topk(moe_blocks, target_topk)
                    router_cap.clear()
                    t_logits, t_kv = _forward_with_cache(model, seq, None, use_mock=False)
                    first_tok = int(t_logits[0, -1].argmax().item())
                    gen_tokens.append(first_tok)
                    # Prefill Draft KV cache with prompt
                    ctrl.apply_policy([1] * L)
                    _set_moe_topk(moe_blocks, d_topk)
                    router_cap.clear()
                    _, d_kv = _forward_with_cache(model, seq, None, use_mock=False)
                    prefix_len = seq.shape[1]  # prompt tokens already in both caches
                    last_accepted_tok = first_tok
                else:
                    ctrl.apply_policy([2] * L)
                    _set_moe_topk(moe_blocks, target_topk)
                    t_logits, _ = _forward_with_cache(model, seq, None, use_mock=True)
                    first_tok = int(t_logits[0, -1].argmax().item())
                    gen_tokens.append(first_tok)
                    seq = torch.cat([seq, torch.tensor([[first_tok]], device=device, dtype=torch.long)], dim=1)
                    t_kv, d_kv = None, None
                    prefix_len = seq.shape[1]
                    last_accepted_tok = first_tok

                round_idx = 0
                while len(gen_tokens) < max_new_tokens:
                    cur_k = min(K, max_new_tokens - len(gen_tokens))
                    # --- DRAFT PHASE (2-bit, cur_k autoregressive steps) ---
                    ctrl.apply_policy([1] * L)
                    _set_moe_topk(moe_blocks, d_topk)
                    draft_tokens: List[int] = []
                    draft_experts_per_pos: List[List[set]] = [[] for _ in range(L)]  # [L][cur_k]
                    cur_tok = last_accepted_tok
                    mock_seq_d = seq.clone() if use_mock else None

                    for step_i in range(cur_k):
                        router_cap.clear()
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        ts = time.perf_counter()
                        if not use_mock:
                            tok_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
                            d_logits, d_kv = _forward_with_cache(model, tok_in, d_kv, use_mock=False)
                        else:
                            d_logits, _ = _forward_with_cache(model, mock_seq_d, None, use_mock=True)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        draft_step_ms.append((time.perf_counter() - ts) * 1000.0)

                        # Record Draft active experts for this step's input token
                        step_exps = router_cap.pop_last_positions(1)
                        for l_i in range(L):
                            draft_experts_per_pos[l_i].append(step_exps[l_i][0])

                        d_next = int(d_logits[0, -1].argmax().item())
                        draft_tokens.append(d_next)
                        cur_tok = d_next
                        if use_mock:
                            mock_seq_d = torch.cat([mock_seq_d, torch.tensor([[d_next]], device=device, dtype=torch.long)], dim=1)

                    # --- TARGET VERIFY PHASE (4-bit Top-8, parallel cur_k + 1 positions) ---
                    ctrl.apply_policy([2] * L)
                    _set_moe_topk(moe_blocks, target_topk)
                    verify_input_list = [last_accepted_tok] + draft_tokens  # length cur_k + 1
                    router_cap.clear()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    tv = time.perf_counter()
                    if not use_mock:
                        v_in = torch.tensor([verify_input_list], device=device, dtype=torch.long)
                        v_logits, t_kv = _forward_with_cache(model, v_in, t_kv, use_mock=False)
                        v_preds = v_logits[0].argmax(dim=-1).tolist()  # length cur_k + 1
                    else:
                        mock_v_seq = torch.cat([seq, torch.tensor([draft_tokens], device=device, dtype=torch.long)], dim=1)
                        v_logits, _ = _forward_with_cache(model, mock_v_seq, None, use_mock=True)
                        v_preds = v_logits[0, -(cur_k + 1) :].argmax(dim=-1).tolist()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    verify_ms.append((time.perf_counter() - tv) * 1000.0)

                    # Extract Target active experts for all cur_k + 1 verified positions
                    target_exps_all = router_cap.pop_last_positions(cur_k + 1)
                    # Measure overlap on the first cur_k positions (the exact same input tokens Draft ran on!)
                    round_recalls, round_uniqs = [], []
                    for l_i in range(L):
                        u_set = set()
                        for pos_i in range(cur_k + 1):
                            u_set |= target_exps_all[l_i][pos_i]
                        layer_verify_uniq[l_i].append(len(u_set))
                        round_uniqs.append(len(u_set))
                        for pos_i in range(cur_k):
                            d_set = draft_experts_per_pos[l_i][pos_i]
                            t_set = target_exps_all[l_i][pos_i]
                            inter = len(d_set & t_set)
                            union = len(d_set | t_set)
                            rec = inter / max(len(t_set), 1)
                            prec = inter / max(len(d_set), 1)
                            jacc = inter / max(union, 1)
                            layer_recall[l_i].append(rec)
                            layer_prec[l_i].append(prec)
                            layer_jacc[l_i].append(jacc)
                            round_recalls.append(rec)

                    # Greedy acceptance check
                    n_acc = 0
                    for pos_i in range(cur_k):
                        agree = int(draft_tokens[pos_i] == v_preds[pos_i])
                        all_pos_agree.append(agree)
                        if pos_i == 0:
                            first_tok_agree.append(agree)
                    for pos_i in range(cur_k):
                        if draft_tokens[pos_i] == v_preds[pos_i]:
                            n_acc += 1
                        else:
                            break
                    # Emit n_acc accepted draft tokens + 1 bonus/correction token from Target v_preds[n_acc]
                    emitted = draft_tokens[:n_acc] + [v_preds[n_acc]]
                    if len(gen_tokens) + len(emitted) > max_new_tokens:
                        emitted = emitted[: max_new_tokens - len(gen_tokens)]
                    gen_tokens.extend(emitted)
                    all_accepted.append(n_acc)

                    # Update KV caches cleanly to exact accepted prefix (excluding the newest last_accepted_tok which is fed next round)
                    if not use_mock:
                        # KV cache overhead = extra Draft KV cache + temporary K speculative slots
                        kv_delta_mbs.append(_kv_cache_bytes(d_kv) / (1024 ** 2))
                        new_prefix_len = prefix_len + n_acc + 1  # includes old last_accepted_tok + n_acc accepted draft tokens
                        t_kv = _crop_kv_cache(t_kv, new_prefix_len)
                        d_kv = _crop_kv_cache(d_kv, new_prefix_len)
                        # If all cur_k draft tokens were accepted, Draft KV cache is only at prefix_len + cur_k,
                        # whereas new_prefix_len = prefix_len + cur_k + 1; feed the last accepted draft token to sync Draft KV!
                        if n_acc == cur_k and len(gen_tokens) < max_new_tokens:
                            ctrl.apply_policy([1] * L)
                            _set_moe_topk(moe_blocks, d_topk)
                            sync_tok = torch.tensor([[draft_tokens[-1]]], device=device, dtype=torch.long)
                            _, d_kv = _forward_with_cache(model, sync_tok, d_kv, use_mock=False)
                        prefix_len = new_prefix_len
                        last_accepted_tok = emitted[-1]
                    else:
                        seq = torch.cat([seq, torch.tensor([emitted], device=device, dtype=torch.long)], dim=1)
                        last_accepted_tok = emitted[-1]

                    round_rows.append({
                        "draft_cfg": draft_label,
                        "K": K,
                        "prompt_id": p_idx,
                        "round": round_idx,
                        "cur_k": cur_k,
                        "accepted": n_acc,
                        "emitted": len(emitted),
                        "mean_expert_recall": round(float(np.mean(round_recalls)), 4),
                        "mean_verify_unique_experts": round(float(np.mean(round_uniqs)), 2),
                    })
                    round_idx += 1

                # Verify exact greedy parity vs pure Target 4-bit reference
                ref_toks = target_refs[p_idx]
                if gen_tokens == ref_toks:
                    exact_matches += 1
                for a, b in zip(gen_tokens, ref_toks):
                    total_tokens_checked += 1
                    if a == b:
                        exact_token_matches += 1

            mean_acc = float(np.mean(all_accepted))
            toks_per_round = 1.0 + mean_acc
            mean_rec = float(np.mean([np.mean(x) for x in layer_recall]))
            mean_prec = float(np.mean([np.mean(x) for x in layer_prec]))
            mean_jacc = float(np.mean([np.mean(x) for x in layer_jacc]))
            mean_uniq = float(np.mean([np.mean(x) for x in layer_verify_uniq]))
            # Bandwidth-idealized speedup estimate:
            # Target baseline reads 8 experts at 4-bit (8 * 4 = 32 expert-bit-units per token)
            # Speculative round reads: K * (d_topk * 2) [draft] + mean_uniq * 4 [verify, or (mean_uniq - overlapped)*2 if prefetch]
            # Without prefetch: cost_round = K * d_topk * 2 + mean_uniq * 4; speedup_no_prefetch = (toks_per_round * 32) / cost_round
            # With residual-only prefetch (reuse 2-bit base for overlapped experts, only read +2-bit Stage-2):
            overlapped_exps = mean_rec * target_topk
            cost_no_prefetch = K * d_topk * 2.0 + mean_uniq * 4.0
            cost_with_rvq_reuse = K * d_topk * 2.0 + max(0.0, mean_uniq - overlapped_exps) * 4.0 + overlapped_exps * 2.0
            bw_speedup_no_reuse = (toks_per_round * (target_topk * 4.0)) / max(cost_no_prefetch, 1e-6)
            bw_speedup_rvq_reuse = (toks_per_round * (target_topk * 4.0)) / max(cost_with_rvq_reuse, 1e-6)

            for l_i in range(L):
                layer_rows.append({
                    "draft_cfg": draft_label,
                    "K": K,
                    "layer": l_i,
                    "expert_recall": round(float(np.mean(layer_recall[l_i])), 4),
                    "expert_precision": round(float(np.mean(layer_prec[l_i])), 4),
                    "expert_jaccard": round(float(np.mean(layer_jacc[l_i])), 4),
                    "verify_unique_experts": round(float(np.mean(layer_verify_uniq[l_i])), 2),
                })

            row = {
                "draft_cfg": draft_label,
                "draft_topk": d_topk,
                "K": K,
                "first_tok_top1_agree_pct": round(float(np.mean(first_tok_agree)) * 100.0, 2),
                "all_pos_top1_agree_pct": round(float(np.mean(all_pos_agree)) * 100.0, 2),
                "mean_accepted_len": round(mean_acc, 3),
                "tokens_per_round": round(toks_per_round, 3),
                "expert_overlap_recall_pct": round(mean_rec * 100.0, 2),
                "expert_overlap_prec_pct": round(mean_prec * 100.0, 2),
                "expert_overlap_jaccard_pct": round(mean_jacc * 100.0, 2),
                "verify_unique_experts_per_layer": round(mean_uniq, 2),
                "verify_expert_reuse_ratio": round(((K + 1) * target_topk) / max(mean_uniq, 1e-6), 2),
                "bw_speedup_no_reuse_x": round(bw_speedup_no_reuse, 3),
                "bw_speedup_rvq_reuse_x": round(bw_speedup_rvq_reuse, 3),
                "pytorch_ref_draft_step_ms": round(float(np.mean(draft_step_ms)), 2),
                "pytorch_ref_verify_ms": round(float(np.mean(verify_ms)), 2),
                "kv_cache_delta_mb": round(float(np.mean(kv_delta_mbs)) if kv_delta_mbs else 0.0, 2),
                "exact_seq_parity": f"{exact_matches}/{len(prompts)}",
                "exact_tok_parity_pct": round(100.0 * exact_token_matches / max(total_tokens_checked, 1), 3),
            }
            summary_rows.append(row)
            print(
                f"  [{draft_label:10s} K={K}] Top1={row['first_tok_top1_agree_pct']:5.1f}% | "
                f"Acc={row['mean_accepted_len']:.2f} (Tok/Rnd={row['tokens_per_round']:.2f}) | "
                f"ExpOverlap={row['expert_overlap_recall_pct']:5.1f}% | UniqExp={row['verify_unique_experts_per_layer']:4.1f}/{n_experts} | "
                f"BW_Speedup={row['bw_speedup_no_reuse_x']:.2f}x (RVQ-Reuse {row['bw_speedup_rvq_reuse_x']:.2f}x) | "
                f"Parity={row['exact_seq_parity']} ({time.perf_counter()-t_cfg:.1f}s)"
            )

    router_cap.detach()

    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(out_dir / "summary.csv", summary_rows)
    _write_csv(out_dir / "per_round_log.csv", round_rows)
    _write_csv(out_dir / "per_layer_overlap.csv", layer_rows)

    cfg_out = {
        "experiment": "Exp_S1_MoE_Speculative_Boundary_Analysis",
        "model": model_name,
        "revision": model_rev,
        "gpu": gpu_name,
        "checkpoint": str(ckpt_file),
        "num_layers": L,
        "num_experts": n_experts,
        "target_config": f"4bit-Top{target_topk}",
        "draft_topks": draft_topks,
        "draft_ks": draft_ks,
        "n_prompts": len(prompts),
        "prompt_len": prompt_len,
        "max_new_tokens": max_new_tokens,
        "base_kv_cache_mb": round(mean_base_kv_mb, 2),
        "timing_note": "pytorch_ref_*_ms are unfused materialized-PyTorch timings only; use verify_unique_experts, expert_overlap, mean_accepted_len, and bw_speedup_*_x for hardware-invariant boundary analysis.",
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    zip_path = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["config.json", "summary.csv", "per_round_log.csv", "per_layer_overlap.csv"]:
            zf.write(out_dir / fn, arcname=fn)

    print(f"\n✅ Exp-S1 archive -> {zip_path} (Total: {cfg_out['total_elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    p.add_argument("--checkpoint", type=str, default="/content/olmoe_aw_rvq_24bit.pt")
    p.add_argument("--output_dir", type=str, default="/content/exp_s1_formal_20261222")
    p.add_argument("--n_prompts", type=int, default=8)
    p.add_argument("--prompt_len", type=int, default=64)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()
    run_exp_s1(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        n_prompts=args.n_prompts,
        prompt_len=args.prompt_len,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        use_mock=args.mock,
    )
