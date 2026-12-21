"""
Evaluation and benchmarking suite for MoE-LUT experiments:
1. NLL (Negative Log-Likelihood) & Perplexity
2. Exact Match (EM) + Strict JSON Validity (Task A)
3. Adapter Storage Size (bytes & KB)
4. Expert Load Imbalance (`Max / Avg` dispatch ratio across all MoE layers)
5. Batch=64 Heterogeneous Multi-Tenant Serving Latency Benchmark
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset_loader import QAExample
from src.moe_lut import MoELUTWrapper
from src.moe_lut_v2 import MoELUTv2Wrapper


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _extract_logits(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, torch.Tensor):
        return outputs
    if hasattr(outputs, "logits"):
        return outputs.logits
    if isinstance(outputs, dict) and "logits" in outputs:
        return outputs["logits"]
    if isinstance(outputs, tuple):
        return outputs[0]
    raise TypeError(f"Cannot extract logits from model output of type {type(outputs)}")


def compute_causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Compute shifted causal LM cross-entropy loss and valid target token count."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    valid_mask = shift_labels != -100
    num_tokens = int(valid_mask.sum().item())
    if num_tokens == 0:
        return torch.tensor(0.0, device=logits.device, dtype=logits.dtype), 0
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )
    return loss, num_tokens


@torch.no_grad()
def evaluate_nll(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate token-averaged Negative Log-Likelihood (NLL) and Perplexity."""
    was_training = model.training
    model.eval()
    total_nll_sum = 0.0
    total_tokens = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = _extract_logits(outputs)
        loss, n_tok = compute_causal_lm_loss(logits, labels)
        if n_tok > 0:
            total_nll_sum += float(loss.item()) * n_tok
            total_tokens += n_tok

    if was_training:
        model.train()

    avg_nll = total_nll_sum / max(total_tokens, 1)
    ppl = math.exp(min(avg_nll, 20.0))
    return {
        "nll": avg_nll,
        "perplexity": ppl,
        "num_eval_tokens": total_tokens,
    }


def _normalize_text(s: str) -> str:
    return " ".join(s.strip().lower().split())


def _check_strict_json_sql(pred: str, gold_json: str) -> Tuple[bool, bool]:
    """Return `(is_valid_json, is_exact_match)` for Task A strict JSON SQL."""
    try:
        pred_obj = json.loads(pred.strip())
        is_valid = isinstance(pred_obj, dict) and "sql" in pred_obj and isinstance(pred_obj["sql"], str)
    except Exception:
        return False, False

    if not is_valid:
        return False, False

    try:
        gold_obj = json.loads(gold_json.strip())
        gold_sql = str(gold_obj.get("sql", ""))
    except Exception:
        gold_sql = gold_json

    em = _normalize_text(pred_obj["sql"]) == _normalize_text(gold_sql)
    return True, em


@torch.no_grad()
def evaluate_exact_match(
    model: nn.Module,
    tokenizer: Any,
    raw_examples: Sequence[QAExample],
    task: str,
    device: torch.device,
    max_new_tokens: int = 64,
    max_samples: int = 50,
) -> Dict[str, Any]:
    """Autoregressively generate predictions and compute Exact Match (+ JSON validity)."""
    was_training = model.training
    model.eval()

    subset = list(raw_examples)[:max_samples]
    em_hits = 0
    json_valid_hits = 0
    samples_preview: List[Dict[str, str]] = []

    eos_id = getattr(tokenizer, "eos_token_id", None)
    inner_model = model.model if isinstance(model, (MoELUTWrapper, MoELUTv2Wrapper)) else model

    for ex in subset:
        enc = tokenizer(ex.prompt, truncation=True, max_length=384, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask", torch.ones_like(input_ids)).to(device)

        if hasattr(inner_model, "generate"):
            gen_ids = inner_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=getattr(tokenizer, "pad_token_id", eos_id),
                eos_token_id=eos_id,
            )
            new_tokens = gen_ids[0, input_ids.shape[1] :].tolist()
        else:
            # Greedy fallback for Mock models without `.generate()`
            cur_ids = input_ids
            new_tokens = []
            for _ in range(max_new_tokens):
                out = model(input_ids=cur_ids)
                logits = _extract_logits(out)
                next_tok = int(logits[0, -1, :].argmax(dim=-1).item())
                if eos_id is not None and next_tok == int(eos_id):
                    break
                new_tokens.append(next_tok)
                cur_ids = torch.cat(
                    [cur_ids, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1
                )

        pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        if task == "task_a":
            valid_json, is_em = _check_strict_json_sql(pred_text, ex.target)
            json_valid_hits += int(valid_json)
            em_hits += int(is_em)
        else:
            is_em = _normalize_text(pred_text) == _normalize_text(ex.target)
            em_hits += int(is_em)

        if len(samples_preview) < 3:
            samples_preview.append({"pred": pred_text[:160], "gold": ex.target[:160]})

    if was_training:
        model.train()

    n = max(len(subset), 1)
    result: Dict[str, Any] = {
        "exact_match": em_hits / n,
        "num_em_samples": len(subset),
        "samples_preview": samples_preview,
    }
    if task == "task_a":
        result["json_valid_rate"] = json_valid_hits / n
    return result


@torch.no_grad()
def evaluate_expert_load_imbalance(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Measure Expert Load Imbalance (`Max / Avg`) across all MoE layers.

    Works uniformly for both `MoELUTWrapper` and standard/LoRA/Router-Only models
    by attaching read-only observer hooks when needed.
    """
    was_training = model.training
    model.eval()

    if isinstance(model, (MoELUTWrapper, MoELUTv2Wrapper)):
        model.reset_expert_stats()
        for step, batch in enumerate(dataloader):
            if max_batches is not None and step >= max_batches:
                break
            model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
        stats = model.get_expert_load_imbalance()
        if was_training:
            model.train()
        return stats

    # Non-MoE-LUT model: attach temporary read-only router observer hooks
    targets = MoELUTWrapper._discover_routers(model)
    if not targets:
        if was_training:
            model.train()
        return {"mean_max_over_avg": 1.0, "max_layer_imbalance": 1.0, "per_layer_imbalance": []}

    layer_counts = [torch.zeros(t.num_experts, dtype=torch.long) for t in targets]
    handles = []

    for idx, t in enumerate(targets):
        def _make_obs(layer_i: int, top_k: int, num_e: int):
            def _obs(_m, _inp, out):
                if isinstance(out, tuple):
                    # Locate integer topk_indices tensor in tuple
                    idx_tensor = None
                    for item in out:
                        if isinstance(item, torch.Tensor) and item.dtype in (torch.int32, torch.int64, torch.long):
                            idx_tensor = item
                            break
                    if idx_tensor is None:
                        return
                    flat = idx_tensor.detach().cpu().reshape(-1).long()
                elif isinstance(out, torch.Tensor):
                    k = min(top_k, out.shape[-1])
                    _, topk_idx = torch.topk(out.detach(), k=k, dim=-1)
                    flat = topk_idx.cpu().reshape(-1).long()
                else:
                    return
                layer_counts[layer_i] += torch.bincount(flat, minlength=num_e)

            return _obs

        handles.append(t.module.register_forward_hook(_make_obs(idx, t.top_k, t.num_experts)))

    try:
        for step, batch in enumerate(dataloader):
            if max_batches is not None and step >= max_batches:
                break
            model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    per_layer = []
    for c in layer_counts:
        avg = c.float().mean().item()
        per_layer.append(float(c.float().max().item() / avg) if avg > 0 else 1.0)

    return {
        "mean_max_over_avg": sum(per_layer) / max(len(per_layer), 1),
        "max_layer_imbalance": max(per_layer) if per_layer else 1.0,
        "per_layer_imbalance": per_layer,
    }


@torch.no_grad()
def benchmark_multi_tenant_latency(
    model: nn.Module,
    vocab_size: int,
    device: torch.device,
    *,
    batch_size: int = 64,
    num_skills: int = 8,
    seq_len: int = 64,
    warmup_iters: int = 3,
    bench_iters: int = 10,
) -> Dict[str, Any]:
    """Benchmark Batch=64 heterogeneous multi-tenant serving latency.

    - For `MoELUTWrapper`: executes a single fused batched forward pass where every
      request in the Batch=64 cohort uses its own tenant `uint8` LUT
      (`skill_luts[batch_skill_ids, layer_idx, topk_indices]`).
    - For non-LUT models (`lora`, `router_only`, `base`): measures batched latency
      and (for `lora`) also reports segmented per-tenant sequential micro-batching
      latency to reflect heterogeneous adapter switching overhead without S-LoRA fusion.
    """
    was_training = model.training
    model.eval()

    input_ids = torch.randint(0, max(vocab_size, 16), (batch_size, seq_len), device=device)
    attention_mask = torch.ones_like(input_ids)
    batch_skill_ids = torch.arange(batch_size, device=device) % max(num_skills, 1)

    is_lut_v1 = isinstance(model, MoELUTWrapper)
    is_lut_v2 = isinstance(model, MoELUTv2Wrapper)
    is_lut = is_lut_v1 or is_lut_v2
    if is_lut_v1:
        # Stack `num_skills` distinct uint8 LUTs: (S, L, E)
        skill_luts = torch.randint(
            0,
            model.num_experts,
            (num_skills, model.num_layers, model.num_experts),
            dtype=torch.uint8,
            device=device,
        )
        model.set_multi_tenant_context(skill_luts, batch_skill_ids)
    elif is_lut_v2:
        model.set_multi_tenant_context(num_skills=num_skills, batch_skill_ids=batch_skill_ids, device=device)

    def _run_once() -> None:
        model(input_ids=input_ids, attention_mask=attention_mask)

    # Warmup
    for _ in range(warmup_iters):
        _run_once()
    _sync_device(device)

    latencies_ms: List[float] = []
    for _ in range(bench_iters):
        _sync_device(device)
        t0 = time.perf_counter()
        _run_once()
        _sync_device(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    if is_lut:
        model.clear_multi_tenant_context()

    latencies_sorted = sorted(latencies_ms)
    mean_ms = sum(latencies_ms) / max(len(latencies_ms), 1)
    p95_idx = min(len(latencies_sorted) - 1, int(0.95 * len(latencies_sorted)))
    p95_ms = latencies_sorted[p95_idx]
    total_tokens = batch_size * seq_len
    tokens_per_sec = total_tokens / max(mean_ms / 1000.0, 1e-9)

    result: Dict[str, Any] = {
        "batch_size": batch_size,
        "num_skills": num_skills,
        "seq_len": seq_len,
        "fused_multi_tenant": is_lut,
        "mean_latency_ms": mean_ms,
        "p95_latency_ms": p95_ms,
        "throughput_tokens_per_sec": tokens_per_sec,
    }

    # For non-fused adapters, also measure segmented per-skill micro-batch execution
    if not is_lut and num_skills > 1:
        seg_latencies_ms: List[float] = []
        skill_slices = [torch.where(batch_skill_ids == s)[0] for s in range(num_skills)]
        skill_slices = [idx for idx in skill_slices if len(idx) > 0]

        for _ in range(max(1, bench_iters // 2)):
            _sync_device(device)
            t0 = time.perf_counter()
            for idx in skill_slices:
                model(input_ids=input_ids[idx], attention_mask=attention_mask[idx])
            _sync_device(device)
            seg_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        seg_mean_ms = sum(seg_latencies_ms) / max(len(seg_latencies_ms), 1)
        result["segmented_multi_tenant_mean_ms"] = seg_mean_ms
        result["segmented_throughput_tokens_per_sec"] = total_tokens / max(seg_mean_ms / 1000.0, 1e-9)

    if was_training:
        model.train()
    return result


@torch.no_grad()
def benchmark_multi_tenant_sweep(
    model: nn.Module,
    vocab_size: int,
    device: torch.device,
    *,
    batch_size: int = 64,
    skill_counts: Sequence[int] = (1, 8, 64),
    seq_len: int = 64,
    warmup_iters: int = 3,
    bench_iters: int = 10,
) -> Dict[str, Any]:
    """Sweep heterogeneous tenant counts (e.g., S = 1, 8, 64) at fixed Batch=64.

    Directly measures how serving latency scales with tenant heterogeneity for
    MoE-LUT (fused O(1) lookup) vs Router-Only / LoRA (per-tenant segmented overhead).
    """
    sweep_results: Dict[str, Dict[str, Any]] = {}
    for s in skill_counts:
        s_int = int(s)
        res = benchmark_multi_tenant_latency(
            model=model,
            vocab_size=vocab_size,
            device=device,
            batch_size=batch_size,
            num_skills=s_int,
            seq_len=seq_len,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
        )
        sweep_results[f"skills_{s_int}"] = res
    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "skill_counts": [int(s) for s in skill_counts],
        "by_skill_count": sweep_results,
    }


@torch.no_grad()
def benchmark_hot_swap_latency(
    adapter_tensors_cpu: Sequence[torch.Tensor],
    device: torch.device,
    *,
    num_swaps: int = 100,
    warmup_swaps: int = 10,
) -> Dict[str, Any]:
    """Measure real adapter hot-swap latency (CPU->Device H2D and Device-to-Device).

    Compares microsecond-scale ~1-6 KB uint8 LUT swapping against millisecond-scale
    Router-Only / LoRA weight tensor swapping.
    """
    total_bytes = sum(t.numel() * t.element_size() for t in adapter_tensors_cpu)
    if total_bytes == 0 or not adapter_tensors_cpu:
        return {
            "adapter_payload_bytes": 0,
            "num_swaps": num_swaps,
            "h2d_swap_mean_us": 0.0,
            "h2d_swap_p95_us": 0.0,
            "device_swap_mean_us": 0.0,
            "h2d_swaps_per_sec": float("inf"),
        }

    # Pack contiguous CPU buffer (pinned on CUDA for fair optimal H2D transfer)
    cpu_buffers = [t.detach().cpu().contiguous() for t in adapter_tensors_cpu]
    if device.type == "cuda":
        cpu_buffers = [b.pin_memory() for b in cpu_buffers]
    dev_targets = [torch.empty_like(b, device=device) for b in cpu_buffers]
    dev_sources = [b.to(device=device) for b in cpu_buffers]

    # Warmup H2D
    for _ in range(warmup_swaps):
        for dst, src in zip(dev_targets, cpu_buffers):
            dst.copy_(src, non_blocking=False)
    _sync_device(device)

    h2d_us: List[float] = []
    for _ in range(num_swaps):
        _sync_device(device)
        t0 = time.perf_counter()
        for dst, src in zip(dev_targets, cpu_buffers):
            dst.copy_(src, non_blocking=False)
        _sync_device(device)
        h2d_us.append((time.perf_counter() - t0) * 1e6)

    # Warmup Device-to-Device (VRAM-resident hot swap)
    for _ in range(warmup_swaps):
        for dst, src in zip(dev_targets, dev_sources):
            dst.copy_(src)
    _sync_device(device)

    d2d_us: List[float] = []
    for _ in range(num_swaps):
        _sync_device(device)
        t0 = time.perf_counter()
        for dst, src in zip(dev_targets, dev_sources):
            dst.copy_(src)
        _sync_device(device)
        d2d_us.append((time.perf_counter() - t0) * 1e6)

    h2d_sorted = sorted(h2d_us)
    h2d_mean = sum(h2d_us) / max(len(h2d_us), 1)
    h2d_p95 = h2d_sorted[min(len(h2d_sorted) - 1, int(0.95 * len(h2d_sorted)))]
    d2d_mean = sum(d2d_us) / max(len(d2d_us), 1)

    return {
        "adapter_payload_bytes": int(total_bytes),
        "num_swaps": int(num_swaps),
        "h2d_swap_mean_us": round(h2d_mean, 3),
        "h2d_swap_p95_us": round(h2d_p95, 3),
        "device_swap_mean_us": round(d2d_mean, 3),
        "h2d_swaps_per_sec": round(1e6 / max(h2d_mean, 1e-6), 1),
    }


def compute_multi_tenant_memory_scaling(
    adapter_size_bytes: int,
    tenant_counts: Sequence[int] = (1, 64, 1000, 10000),
    gpu_l2_cache_mb: float = 40.0,
) -> Dict[str, Any]:
    """Compute multi-tenant adapter VRAM scaling curve across 1..10,000 tenants."""
    scaling_mb: Dict[str, float] = {}
    for n in tenant_counts:
        n_int = int(n)
        mb = (int(adapter_size_bytes) * n_int) / (1024.0 * 1024.0)
        scaling_mb[f"tenants_{n_int}_mb"] = round(mb, 4)

    mb_1000 = (int(adapter_size_bytes) * 1000) / (1024.0 * 1024.0)
    return {
        "single_adapter_bytes": int(adapter_size_bytes),
        "single_adapter_kb": round(int(adapter_size_bytes) / 1024.0, 3),
        "scaling_mb": scaling_mb,
        "fits_1000_tenants_in_l2_cache": mb_1000 <= gpu_l2_cache_mb,
    }

