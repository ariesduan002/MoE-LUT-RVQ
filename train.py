"""
Unified training and evaluation entrypoint for MoE-LUT experiments.

Usage examples:
  # Local CPU mock smoke test
  python train.py --config configs/exp_config.yaml --method moe_lut --task task_a --mock

  # Colab L4 (24GB, 4-bit debugging)
  python train.py --config configs/exp_config.yaml --method moe_lut --task task_a --precision 4bit \
      --output_dir /content/drive/MyDrive/MoE_LUT_Experiment/outputs/task_a_moe_lut

  # Colab A100 (80GB, native BF16 formal run)
  python train.py --config configs/exp_config.yaml --method moe_lut --task task_a --precision bf16 \
      --output_dir /content/drive/MyDrive/MoE_LUT_Experiment/outputs/a100_task_a_moe_lut
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.baselines import BaselineAdapter, build_baseline
from src.dataset_loader import SimpleMockTokenizer, build_dataloaders
from src.eval_metrics import (
    benchmark_hot_swap_latency,
    benchmark_multi_tenant_latency,
    benchmark_multi_tenant_sweep,
    compute_causal_lm_loss,
    compute_multi_tenant_memory_scaling,
    evaluate_exact_match,
    evaluate_expert_load_imbalance,
    evaluate_nll,
)
from src.moe_lut import MoELUTWrapper, compute_model_weight_hash
from src.moe_lut_v2 import MoELUTv2Wrapper


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Lightweight Mock Fine-Grained MoE Causal LM (for `--mock` CPU smoke runs)
# ---------------------------------------------------------------------------


class _MockMoERouter(nn.Module):
    returns_topk_tuple = True

    def __init__(self, d_model: int, num_experts: int, top_k: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.proj = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.proj(x)
        probs = F.softmax(logits, dim=-1)
        topk_weights, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return topk_weights, topk_indices


class _MockExpertMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))


class _MockSparseMoEBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int = 2) -> None:
        super().__init__()
        self.router = _MockMoERouter(d_model, num_experts, top_k)
        self.experts = nn.ModuleList([_MockExpertMLP(d_model, d_ff) for _ in range(num_experts)])
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, D)
        topk_weights, topk_indices = self.router(x)  # (B, S, K)
        out = torch.zeros_like(x)
        for k in range(self.top_k):
            idx_k = topk_indices[..., k]  # (B, S)
            w_k = topk_weights[..., k].unsqueeze(-1)  # (B, S, 1)
            for e_id, expert in enumerate(self.experts):
                mask = idx_k == e_id
                if mask.any():
                    out[mask] = out[mask] + w_k[mask] * expert(x[mask])
        return out


class _MockTransformerLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int = 2) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.moe = _MockSparseMoEBlock(d_model, d_ff, num_experts, top_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        # Lightweight causal mixing via projections (CPU-friendly)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        attn_out = self.o_proj(v * torch.sigmoid(q + k))
        x = x + attn_out
        x = x + self.moe(self.ln2(x))
        return x


class MockMoEForCausalLM(nn.Module):
    """Minimal fine-grained MoE Causal LM for fast CPU smoke testing."""

    def __init__(
        self,
        vocab_size: int = 260,
        d_model: int = 32,
        d_ff: int = 48,
        num_layers: int = 3,
        num_experts: int = 8,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_MockTransformerLayer(d_model, d_ff, num_experts, top_k) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(self.ln_f(x))
        return {"logits": logits}


# ---------------------------------------------------------------------------
# Model & Tokenizer Loader (Real HF MoE vs Mock CPU)
# ---------------------------------------------------------------------------


def _is_valid_safetensors_file(path: str) -> bool:
    """Quickly verify a safetensors file has a valid 8-byte little-endian header length."""
    try:
        if not os.path.isfile(path):
            return False
        fsize = os.path.getsize(path)
        if fsize < 16:
            return False
        with open(path, "rb") as f:
            header_len = int.from_bytes(f.read(8), byteorder="little", signed=False)
        return 0 < header_len < min(fsize, 100_000_000)
    except Exception:
        return False


def _resolve_model_for_drive_fuse(model_name: str) -> str:
    """Resolve HF cache snapshots on Google Drive FUSE where POSIX symlinks may be broken.

    Google Drive does not support POSIX symlinks: `snapshots/<rev>/*.safetensors` may be
    stored as tiny text files containing `../../blobs/<sha256>`. This helper resolves the
    real blob files into a clean local directory (`/content/local_models/<model>`), testing
    `safetensors.safe_open` and falling back to local copy only if Drive FUSE rejects mmap.
    """
    if os.path.isdir(model_name):
        return model_name

    # Fast-path: if already cleanly resolved/downloaded on local Colab NVMe SSD, reuse immediately!
    local_root = "/content/local_models" if os.path.isdir("/content") else "/tmp/local_models"
    local_dir = os.path.join(local_root, model_name.replace("/", "__"))
    if os.path.isdir(local_dir):
        local_st = [e for e in os.listdir(local_dir) if e.endswith(".safetensors")]
        if local_st and all(_is_valid_safetensors_file(os.path.join(local_dir, e)) for e in local_st):
            print(f"[MoE-LUT] Reusing verified local SSD model: {local_dir}")
            return local_dir

    hub_dir = os.environ.get("HF_HUB_CACHE")
    if not hub_dir and os.environ.get("HF_HOME"):
        hub_dir = os.path.join(os.environ["HF_HOME"], "hub")
    if not hub_dir or not os.path.isdir(hub_dir):
        return model_name

    repo_cache = os.path.join(hub_dir, "models--" + model_name.replace("/", "--"))
    snapshots_root = os.path.join(repo_cache, "snapshots")
    if not os.path.isdir(snapshots_root):
        return model_name

    # Pick latest snapshot revision
    rev = None
    ref_main = os.path.join(repo_cache, "refs", "main")
    if os.path.isfile(ref_main):
        with open(ref_main, "r", encoding="utf-8") as f:
            cand = f.read().strip()
        if cand and os.path.isdir(os.path.join(snapshots_root, cand)):
            rev = cand
    if rev is None:
        subdirs = [d for d in os.listdir(snapshots_root) if os.path.isdir(os.path.join(snapshots_root, d))]
        if not subdirs:
            return model_name
        rev = sorted(subdirs)[-1]

    snap_dir = os.path.join(snapshots_root, rev)
    # Check whether any safetensors file in snap_dir is invalid (e.g., Drive FUSE broken symlink)
    entries = os.listdir(snap_dir)
    st_files = [e for e in entries if e.endswith(".safetensors")]
    if st_files and all(_is_valid_safetensors_file(os.path.join(snap_dir, e)) for e in st_files):
        return model_name

    import shutil

    local_root = "/content/local_models" if os.path.isdir("/content") else "/tmp/local_models"
    local_dir = os.path.join(local_root, model_name.replace("/", "__"))
    os.makedirs(local_dir, exist_ok=True)

    print(f"[MoE-LUT] Resolving Drive FUSE HF snapshot into local dir: {local_dir} ...")
    all_valid = True
    for fname in entries:
        src_path = os.path.join(snap_dir, fname)
        dst_path = os.path.join(local_dir, fname)
        if os.path.isdir(src_path):
            continue

        resolved = os.path.realpath(src_path)
        # Detect Drive FUSE text-serialized symlink (e.g. "../../blobs/<hash>")
        if os.path.isfile(src_path) and os.path.getsize(src_path) < 512:
            try:
                with open(src_path, "r", encoding="utf-8") as f:
                    txt = f.read().strip()
                if txt.startswith("../") and "blobs/" in txt:
                    cand_blob = os.path.normpath(os.path.join(snap_dir, txt))
                    if os.path.isfile(cand_blob):
                        resolved = cand_blob
            except Exception:
                pass

        if fname.endswith(".safetensors") and not _is_valid_safetensors_file(resolved):
            all_valid = False
            print(f"  [Warn] Shard still invalid after blob resolution: {fname} ({resolved})")
            continue

        if os.path.lexists(dst_path):
            os.remove(dst_path)
        try:
            os.symlink(resolved, dst_path)
        except OSError:
            shutil.copy2(resolved, dst_path)

    if all_valid and st_files:
        # Verify safetensors mmap works on the first shard; if Drive FUSE blocks mmap, copy shards locally
        try:
            from safetensors import safe_open

            test_shard = os.path.join(local_dir, st_files[0])
            with safe_open(test_shard, framework="pt") as _:
                pass
            print(f"[MoE-LUT] Local resolved model ready (zero-copy symlinks): {local_dir}")
            return local_dir
        except Exception as exc:
            print(f"[MoE-LUT] Drive FUSE mmap failed ({exc}); copying resolved shards to local SSD...")
            for fname in st_files:
                dst_path = os.path.join(local_dir, fname)
                real_src = os.path.realpath(dst_path)
                if os.path.islink(dst_path):
                    os.remove(dst_path)
                shutil.copy2(real_src, dst_path)
            return local_dir

    # Fallback: if Drive blobs themselves were corrupted by FUSE/xet, fetch cleanly to local SSD
    # bypassing the corrupted Drive HF_HUB_CACHE completely.
    print(f"[MoE-LUT] Falling back to clean local snapshot_download (force_download=True) -> {local_dir}")
    from huggingface_hub import snapshot_download

    tmp_cache = os.path.join(local_root, "_clean_hf_cache")
    os.makedirs(tmp_cache, exist_ok=True)
    # Remove any broken symlinks/files already placed in local_dir
    shutil.rmtree(local_dir, ignore_errors=True)
    os.makedirs(local_dir, exist_ok=True)

    snapshot_download(
        repo_id=model_name,
        local_dir=local_dir,
        cache_dir=tmp_cache,
        force_download=True,
        ignore_patterns=["*.msgpack", "*.h5", "original/*"],
    )
    return local_dir


def load_model_and_tokenizer(
    config: Dict[str, Any],
    precision_mode: str,
    use_mock: bool = False,
) -> Tuple[nn.Module, Any, torch.device, int]:
    if use_mock:
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(
            vocab_size=tokenizer.vocab_size,
            d_model=32,
            d_ff=48,
            num_layers=3,
            num_experts=8,
            top_k=2,
        )
        return model, tokenizer, torch.device("cpu"), tokenizer.vocab_size

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_cfg = config["model"]
    model_name = _resolve_model_for_drive_fuse(model_cfg["name_or_path"])
    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "device_map": "auto" if device.type == "cuda" else None,
    }
    if model_cfg.get("attn_implementation"):
        load_kwargs["attn_implementation"] = model_cfg["attn_implementation"]

    if precision_mode == "4bit":
        compute_dtype = (
            torch.bfloat16
            if str(model_cfg.get("bnb_4bit_compute_dtype", "bfloat16")) == "bfloat16"
            else torch.float16
        )
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=str(model_cfg.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=bool(model_cfg.get("bnb_4bit_use_double_quant", True)),
        )
    elif precision_mode == "bf16":
        load_kwargs["torch_dtype"] = torch.bfloat16
    else:
        load_kwargs["torch_dtype"] = torch.float32

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, use_kernels=False, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    if device.type == "cpu":
        model.to(device)
    vocab_size = int(getattr(model.config, "vocab_size", len(tokenizer)))
    return model, tokenizer, device, vocab_size


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------


def _append_jsonl(filepath: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_json(filepath: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def apply_stage_preset(config: Dict[str, Any], stage: str | None) -> Dict[str, Any]:
    """Apply a named stage preset from `config['stages']` in-place."""
    if not stage:
        return config
    stages = config.get("stages", {})
    if stage not in stages:
        raise ValueError(f"Unknown stage '{stage}'. Available stages: {list(stages.keys())}")
    preset = stages[stage]
    config.setdefault("model", {})["name_or_path"] = preset["model_name"]
    if "batch_size" in preset:
        config.setdefault("training", {})["batch_size"] = int(preset["batch_size"])
    if "grad_accum_steps" in preset:
        config.setdefault("training", {})["grad_accum_steps"] = int(preset["grad_accum_steps"])
    if "eval_batch_size" in preset:
        config.setdefault("evaluation", {})["eval_batch_size"] = int(preset["eval_batch_size"])
    if "multi_tenant_seq_len" in preset:
        config.setdefault("evaluation", {}).setdefault("multi_tenant", {})["seq_len"] = int(
            preset["multi_tenant_seq_len"]
        )
    return config


def run_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    stage = getattr(args, "stage", None)
    apply_stage_preset(config, stage)

    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed)

    method = args.method or config["training"]["method"]
    task = args.task or config["training"]["task"]
    precision = args.precision or config["model"].get("precision_mode", "4bit")
    epochs = int(args.epochs if args.epochs is not None else config["training"]["epochs"])

    if args.mock:
        config.setdefault("datasets", {})["use_mock_data"] = True
        config["datasets"].setdefault(task, {})["max_train_samples"] = 16
        config["datasets"][task]["max_eval_samples"] = 8
        config["datasets"][task]["max_seq_length"] = 96
        precision = "fp32"

    stage_prefix = f"{stage}_" if stage else ""
    base_out = args.output_dir or os.path.join(
        config.get("project", {}).get("output_dir", "./outputs"),
        f"{stage_prefix}{task}_{method}_{precision}",
    )
    os.makedirs(base_out, exist_ok=True)
    log_jsonl_path = os.path.join(base_out, "train_log.jsonl")

    model_name = "MockMoEForCausalLM" if args.mock else config["model"]["name_or_path"]
    print(f"[MoE-LUT] Stage={stage or 'custom'} | Model={model_name} | Precision={precision}")
    base_model, tokenizer, device, vocab_size = load_model_and_tokenizer(
        config, precision_mode=precision, use_mock=args.mock
    )

    # Record SHA-256 fingerprint of base weights BEFORE attaching any method
    hash_before = compute_model_weight_hash(base_model)
    print(f"[MoE-LUT] Base weight SHA-256 (before): {hash_before[:16]}...")

    # Build experimental method wrapper
    adapter: BaselineAdapter = build_baseline(method, base_model, config)
    model = adapter.model
    trainable_params = adapter.trainable_parameters()
    print(
        f"[MoE-LUT] Method='{method}' | Trainable params: {adapter.count_trainable_params():,} "
        f"/ {adapter.count_total_params():,}"
    )

    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg["batch_size"])
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    if args.mock:
        batch_size = min(batch_size, 4)
        grad_accum = 1

    train_loader, eval_loader, _, eval_raw = build_dataloaders(
        task=task,
        tokenizer=tokenizer,
        config=config,
        train_batch_size=batch_size,
        eval_batch_size=int(eval_cfg.get("eval_batch_size", 4)),
        seed=seed,
    )

    # Training phase (skipped cleanly for `base` which has 0 trainable params)
    if trainable_params and epochs > 0:
        lr_map = train_cfg.get("lr_by_method", {})
        lr = float(args.lr if args.lr is not None else lr_map.get(method, 1e-3))
        weight_decay = float(train_cfg.get("weight_decay", 0.0))
        max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        log_every = int(train_cfg.get("log_every_steps", 10))

        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        total_opt_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
        warmup_steps = int(float(train_cfg.get("warmup_ratio", 0.05)) * total_opt_steps)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        global_step = 0
        for epoch in range(1, epochs + 1):
            model.train()
            epoch_t0 = time.perf_counter()
            running_loss = 0.0
            running_aux = 0.0
            n_batches = 0
            optimizer.zero_grad()

            for step_idx, batch in enumerate(train_loader, start=1):
                progress = global_step / float(max(1, total_opt_steps))
                adapter.on_step_progress(progress)

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
                task_loss, _ = compute_causal_lm_loss(logits, labels)

                aux_loss = adapter.get_aux_loss()
                total_loss = task_loss + (aux_loss if aux_loss is not None else 0.0)
                (total_loss / grad_accum).backward()

                running_loss += float(task_loss.item())
                running_aux += float(aux_loss.item()) if aux_loss is not None else 0.0
                n_batches += 1

                if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % log_every == 0:
                        print(
                            f"  [Epoch {epoch}/{epochs} | Step {global_step}/{total_opt_steps}] "
                            f"task_loss={running_loss / n_batches:.4f} aux={running_aux / n_batches:.4f}"
                        )

            # End-of-epoch evaluation & automatic checkpoint persistence
            eval_nll_metrics = evaluate_nll(model, eval_loader, device)
            ckpt_info = adapter.save_adapter(base_out, tag=f"epoch_{epoch}")
            flip_stats = model.get_lut_flip_stats() if isinstance(model, (MoELUTWrapper, MoELUTv2Wrapper)) else None
            epoch_record = {
                "epoch": epoch,
                "method": method,
                "task": task,
                "train_task_loss": running_loss / max(n_batches, 1),
                "train_aux_loss": running_aux / max(n_batches, 1),
                "eval_nll": eval_nll_metrics["nll"],
                "eval_perplexity": eval_nll_metrics["perplexity"],
                "lut_flip_rate": flip_stats["flip_rate"] if flip_stats else None,
                "lut_num_flipped": flip_stats["num_flipped"] if flip_stats else None,
                "checkpoint_path": ckpt_info["path"],
                "adapter_size_bytes": ckpt_info["size_bytes"],
                "epoch_time_sec": time.perf_counter() - epoch_t0,
            }
            _append_jsonl(log_jsonl_path, epoch_record)
            _write_json(os.path.join(base_out, f"metrics_epoch_{epoch}.json"), epoch_record)
            flip_msg = (
                f" | flip={flip_stats['flip_rate'] * 100:.1f}% ({flip_stats['num_flipped']}/{flip_stats['total_entries']})"
                if flip_stats
                else ""
            )
            print(
                f"[Epoch {epoch}/{epochs} Done] eval_nll={epoch_record['eval_nll']:.4f}{flip_msg} "
                f"adapter={ckpt_info['size_bytes']} B saved -> {ckpt_info['path']}"
            )

    # Final adapter export + full 5-metric evaluation suite
    final_ckpt = adapter.save_adapter(base_out, tag="final")
    if isinstance(model, MoELUTWrapper):
        for layer in model.lut_layers:
            layer.sync_discrete_lut()
        model.discrete_only = True
    elif isinstance(model, MoELUTv2Wrapper):
        for layer in model.v2_layers:
            layer.lut.sync_discrete_lut()
        model.discrete_only = True

    nll_res = evaluate_nll(model, eval_loader, device)
    em_res = evaluate_exact_match(
        model=model,
        tokenizer=tokenizer,
        raw_examples=eval_raw,
        task=task,
        device=device,
        max_new_tokens=16 if args.mock else int(eval_cfg.get("max_new_tokens", 64)),
        max_samples=4 if args.mock else int(eval_cfg.get("generate_em_samples", 50)),
    )
    imbalance_res = evaluate_expert_load_imbalance(model, eval_loader, device)

    mt_cfg = eval_cfg.get("multi_tenant", {})
    skill_sweep = [1, 8] if args.mock else list(mt_cfg.get("skill_sweep", [1, 8, 64]))
    mt_sweep_res = benchmark_multi_tenant_sweep(
        model=model,
        vocab_size=vocab_size,
        device=device,
        batch_size=int(mt_cfg.get("batch_size", 64)),
        skill_counts=skill_sweep,
        seq_len=16 if args.mock else int(mt_cfg.get("seq_len", 128)),
        warmup_iters=1 if args.mock else int(mt_cfg.get("warmup_iters", 5)),
        bench_iters=2 if args.mock else int(mt_cfg.get("bench_iters", 20)),
    )
    # Keep default `skills_8` (or first entry) as top-level `multi_tenant_latency` for compatibility
    default_mt_key = "skills_8" if "skills_8" in mt_sweep_res["by_skill_count"] else next(
        iter(mt_sweep_res["by_skill_count"])
    )
    mt_res = mt_sweep_res["by_skill_count"][default_mt_key]

    # Hot-swap latency benchmark (uint8 LUT / compact v2 payload vs Router-Only / LoRA parameter tensors)
    if isinstance(model, MoELUTWrapper):
        swap_tensors = [model.get_lut_tensor()]
    elif isinstance(model, MoELUTv2Wrapper):
        swap_tensors = model.get_compact_payload_tensors()
    else:
        swap_tensors = [p.detach().cpu() for p in adapter.trainable_parameters()]
    hot_swap_res = benchmark_hot_swap_latency(
        swap_tensors,
        device=device,
        num_swaps=20 if args.mock else int(mt_cfg.get("hot_swap_iters", 100)),
        warmup_swaps=3 if args.mock else 10,
    )
    mem_scaling_res = compute_multi_tenant_memory_scaling(
        adapter_size_bytes=final_ckpt["size_bytes"],
        tenant_counts=mt_cfg.get("tenant_scaling_counts", [1, 64, 1000, 10000]),
    )

    # Verify base weight hash integrity
    hash_after = compute_model_weight_hash(base_model)
    final_flip_stats = model.get_lut_flip_stats() if isinstance(model, (MoELUTWrapper, MoELUTv2Wrapper)) else None
    summary: Dict[str, Any] = {
        "stage": stage or "custom",
        "model_name": model_name,
        "method": method,
        "task": task,
        "precision": precision,
        "trainable_params": adapter.count_trainable_params(),
        "total_params": adapter.count_total_params(),
        "adapter_path": final_ckpt["path"],
        "adapter_size_bytes": final_ckpt["size_bytes"],
        "adapter_size_kb": round(final_ckpt["size_bytes"] / 1024.0, 3),
        "nll": nll_res["nll"],
        "perplexity": nll_res["perplexity"],
        "exact_match": em_res["exact_match"],
        "json_valid_rate": em_res.get("json_valid_rate", None),
        "lut_flip_stats": final_flip_stats,
        "expert_load_imbalance": imbalance_res,
        "multi_tenant_latency": mt_res,
        "multi_tenant_sweep": mt_sweep_res,
        "hot_swap_latency": hot_swap_res,
        "multi_tenant_memory_scaling": mem_scaling_res,
        "base_weight_hash_before": hash_before,
        "base_weight_hash_after": hash_after,
        "base_weight_hash_unchanged": (hash_before == hash_after),
    }

    summary_path = os.path.join(base_out, "eval_summary.json")
    _write_json(summary_path, summary)
    print(f"[MoE-LUT] Evaluation complete! Summary written to: {summary_path}")
    print(
        f"  NLL={summary['nll']:.4f} | EM={summary['exact_match']:.3f} | "
        f"Size={summary['adapter_size_kb']:.3f} KB | "
        f"1000-Tenants={mem_scaling_res['scaling_mb'].get('tenants_1000_mb', 0.0):.3f} MB | "
        f"HotSwap={hot_swap_res['h2d_swap_mean_us']:.1f} us | "
        f"Batch64={mt_res['mean_latency_ms']:.2f} ms | "
        f"Imbalance={imbalance_res['mean_max_over_avg']:.3f} | "
        f"Hash0Diff={summary['base_weight_hash_unchanged']}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MoE-LUT Unified Training & Evaluation Runner")
    parser.add_argument("--config", type=str, default="configs/exp_config.yaml", help="Path to YAML config")
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        choices=["stage1_olmoe", "stage2_qwen15", "stage3_qwen30b"],
        help="Apply a pre-configured 3-stage experiment preset",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        choices=["base", "moe_lut", "moe_lut_v2", "router_only", "lora"],
        help="Experimental comparison group",
    )
    parser.add_argument("--task", type=str, default=None, choices=["task_a", "task_b"], help="Target task")
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=["4bit", "bf16", "fp32"],
        help="Model precision (4bit for L4 24GB, bf16 for A100 80GB)",
    )
    parser.add_argument("--output_dir", type=str, default=None, help="Directory for logs and checkpoints")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override training batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--mock", action="store_true", help="Run CPU mock smoke test without HF downloads")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
