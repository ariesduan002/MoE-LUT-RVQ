"""
Lightweight Shared-Codebook Fine-Tuning (Layer-wise Block Output Distillation)
for Path 1 Direct VQ-LUT / RVQ-LUT Compressed MoE Experts.

Key properties:
- 100% frozen `uint8` LUT indices (0 extra storage bytes — exact same 3.75x / 7.08x compression!).
- Only optimizes the tiny layer-shared codebooks (`C1`, `C2`, ~4 KB/layer) and per-row `scales`.
- Uses `torch.func.functional_call` one MoE layer at a time to minimize exact activation-weighted
  block output MSE `||MoE_l(X_l; W_hat(C)) - Y_l||^2` — OOM-proof on L4 22GB and finishes in ~3 min!

Usage:
  # Local CPU mock test
  python scripts/finetune_vq_codebook.py --mock --output_dir ./outputs/vq_ft_mock

  # Colab L4 BF16 codebook fine-tuning on OLMoE-1B-7B
  python scripts/finetune_vq_codebook.py \
      --model allenai/OLMoE-1B-7B-0924-Instruct \
      --output_dir /content/drive/MyDrive/MoE_LUT_Experiment/outputs/vq_ft_olmoe
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_loader import SimpleMockTokenizer, build_dataloaders
from src.eval_metrics import evaluate_nll
from src.vq_lut_experts import VQCompressedTensor, quantize_tensor_vq_lut
from train import MockMoEForCausalLM, _resolve_model_for_drive_fuse


def _find_moe_blocks(model: nn.Module) -> List[Tuple[str, nn.Module, str]]:
    """Return `(block_name, mlp_block, kind)` for every MoE block in the model."""
    blocks: List[Tuple[str, nn.Module, str]] = []
    for name, mod in model.named_modules():
        if not hasattr(mod, "experts"):
            continue
        exp = getattr(mod, "experts")
        if isinstance(exp, nn.ModuleList) and len(exp) > 1:
            blocks.append((name, mod, "module_list"))
        elif isinstance(exp, nn.Module) and any(p.ndim == 3 for _, p in exp.named_parameters(recurse=False)):
            blocks.append((name, mod, "fused_3d"))
    return blocks


@torch.no_grad()
def _collect_layer_io(
    model: nn.Module,
    moe_blocks: List[Tuple[str, nn.Module, str]],
    calib_loader: Any,
    device: torch.device,
    max_batches: int = 12,
) -> List[List[Tuple[torch.Tensor, torch.Tensor]]]:
    """Capture `(input_hidden, output_hidden)` on CPU for each MoE block across calibration batches."""
    num_layers = len(moe_blocks)
    captured: List[List[Tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(num_layers)]
    handles = []

    for idx, (_, blk, _) in enumerate(moe_blocks):
        def _make_hook(layer_i: int):
            def _hook(_m, inputs, output):
                x = inputs[0].detach().cpu()
                y = (output[0] if isinstance(output, tuple) else output).detach().cpu()
                captured[layer_i].append((x, y))
            return _hook
        handles.append(blk.register_forward_hook(_make_hook(idx)))

    model.eval()
    try:
        for step, batch in enumerate(calib_loader):
            if step >= max_batches:
                break
            model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
    finally:
        for h in handles:
            h.remove()

    return captured


def _differentiable_dequant(
    w_base: torch.Tensor,
    orig_shape: Tuple[int, ...],
    codebooks: List[nn.Parameter],
    indices: List[torch.Tensor],
    row_scales: nn.Parameter,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Differentiable O(1) LUT gather from trainable codebooks & scales with frozen uint8 indices."""
    acc = None
    for cb, idx in zip(codebooks, indices):
        gathered = cb[idx.long()]
        acc = gathered if acc is None else (acc + gathered)
    flat_last = acc.reshape(orig_shape[:-1] + (-1,))
    if flat_last.shape[-1] != orig_shape[-1]:
        flat_last = flat_last[..., : orig_shape[-1]]
    delta_hat = flat_last * row_scales
    return (w_base + delta_hat).to(dtype=out_dtype)


def _finetune_single_moe_layer(
    mlp_block: nn.Module,
    kind: str,
    layer_io: List[Tuple[torch.Tensor, torch.Tensor]],
    *,
    vec_dim: int = 4,
    num_stages: int = 2,
    ft_steps: int = 30,
    lr: float = 3e-3,
    device: torch.device,
) -> Dict[str, Any]:
    """Quantize one MoE block via Direct VQ-LUT, then fine-tune ONLY its shared codebooks & scales."""
    param_specs: List[Dict[str, Any]] = []
    trainable_params: List[nn.Parameter] = []
    total_orig_bytes = 0
    total_comp_bytes = 0

    def _quantize_param_tensor(W: torch.Tensor) -> Dict[str, Any]:
        nonlocal total_orig_bytes, total_comp_bytes
        W_dev = W.detach().to(device=device, dtype=torch.float32)
        w_base = W_dev.mean(dim=0, keepdim=True)
        dW = W_dev - w_base
        vq: VQCompressedTensor = quantize_tensor_vq_lut(
            dW, vec_dim=vec_dim, num_stages=num_stages, num_iters=10
        )
        total_orig_bytes += int(W.numel() * 2)
        total_comp_bytes += int(w_base.numel() * 2 + vq.nbytes())

        cbs = [nn.Parameter(cb.to(device=device, dtype=torch.float32)) for cb in vq.codebooks]
        idxs = [idx.to(device=device) for idx in vq.indices]  # Frozen uint8!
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

    # 1. Initialize VQ-LUT state for each expert weight tensor in this block
    if kind == "fused_3d":
        for pname, param in mlp_block.experts.named_parameters(recurse=False):
            if param.ndim != 3:
                continue
            full_key = f"experts.{pname}"
            if "gate_up" in pname and param.shape[1] % 2 == 0 and param.shape[1] >= param.shape[2]:
                g, u = torch.chunk(param.data, 2, dim=1)
                param_specs.append({"key": full_key, "split": True, "g": _quantize_param_tensor(g), "u": _quantize_param_tensor(u)})
            else:
                param_specs.append({"key": full_key, "split": False, "q": _quantize_param_tensor(param.data)})
    else:
        first_exp = mlp_block.experts[0]
        for attr in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
            sub = getattr(first_exp, attr, None)
            if isinstance(sub, nn.Linear):
                stacked = torch.stack([getattr(e, attr).weight.data for e in mlp_block.experts], dim=0)
                param_specs.append({"attr": attr, "q": _quantize_param_tensor(stacked)})

    def _build_override_dict() -> Dict[str, torch.Tensor]:
        overrides: Dict[str, torch.Tensor] = {}
        if kind == "fused_3d":
            for spec in param_specs:
                if spec["split"]:
                    g_hat = _differentiable_dequant(
                        spec["g"]["w_base"], spec["g"]["orig_shape"],
                        spec["g"]["codebooks"], spec["g"]["indices"], spec["g"]["scales"], spec["g"]["dtype"]
                    )
                    u_hat = _differentiable_dequant(
                        spec["u"]["w_base"], spec["u"]["orig_shape"],
                        spec["u"]["codebooks"], spec["u"]["indices"], spec["u"]["scales"], spec["u"]["dtype"]
                    )
                    overrides[spec["key"]] = torch.cat([g_hat, u_hat], dim=1)
                else:
                    q = spec["q"]
                    overrides[spec["key"]] = _differentiable_dequant(
                        q["w_base"], q["orig_shape"], q["codebooks"], q["indices"], q["scales"], q["dtype"]
                    )
        else:
            for spec in param_specs:
                q = spec["q"]
                w_hat = _differentiable_dequant(
                    q["w_base"], q["orig_shape"], q["codebooks"], q["indices"], q["scales"], q["dtype"]
                )
                attr = spec["attr"]
                for ei in range(w_hat.shape[0]):
                    overrides[f"experts.{ei}.{attr}.weight"] = w_hat[ei]
        return overrides

    # Base non-expert params of this block (frozen)
    base_params = {k: v for k, v in mlp_block.named_parameters()}
    base_buffers = {k: v for k, v in mlp_block.named_buffers()}

    # Measure pre-finetuning block MSE
    with torch.no_grad():
        ov0 = _build_override_dict()
        merged0 = {**base_params, **ov0, **base_buffers}
        mse_before_vals = []
        for x_cpu, y_cpu in layer_io:
            x_b, y_b = x_cpu.to(device), y_cpu.to(device)
            out0 = functional_call(mlp_block, merged0, (x_b,))
            y_hat0 = out0[0] if isinstance(out0, tuple) else out0
            mse_before_vals.append(float(F.mse_loss(y_hat0.float(), y_b.float()).item()))
        mse_before = sum(mse_before_vals) / max(len(mse_before_vals), 1)

    # 2. Optimize ONLY shared codebooks + row scales via Adam + Cosine LR
    if ft_steps > 0 and layer_io:
        optimizer = torch.optim.Adam(trainable_params, lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ft_steps, eta_min=lr * 0.1)
        n_batches = len(layer_io)

        for step in range(ft_steps):
            x_cpu, y_cpu = layer_io[step % n_batches]
            x_b, y_b = x_cpu.to(device), y_cpu.to(device)

            optimizer.zero_grad()
            ov = _build_override_dict()
            merged = {**base_params, **ov, **base_buffers}
            out = functional_call(mlp_block, merged, (x_b,))
            y_hat = out[0] if isinstance(out, tuple) else out
            loss = F.mse_loss(y_hat.float(), y_b.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

    # 3. Commit final fp16-quantized codebooks & scales into the MoE block weights
    with torch.no_grad():
        for p in trainable_params:
            p.copy_(p.to(dtype=torch.float16).to(dtype=torch.float32))
        ov_final = _build_override_dict()
        merged_final = {**base_params, **ov_final, **base_buffers}
        mse_after_vals = []
        for x_cpu, y_cpu in layer_io:
            x_b, y_b = x_cpu.to(device), y_cpu.to(device)
            out_f = functional_call(mlp_block, merged_final, (x_b,))
            y_hat_f = out_f[0] if isinstance(out_f, tuple) else out_f
            mse_after_vals.append(float(F.mse_loss(y_hat_f.float(), y_b.float()).item()))
        mse_after = sum(mse_after_vals) / max(len(mse_after_vals), 1)

        # Write reconstructed weights in-place into mlp_block
        param_dict = dict(mlp_block.named_parameters())
        for k, v in ov_final.items():
            param_dict[k].data.copy_(v.to(device=param_dict[k].device, dtype=param_dict[k].dtype))

    return {
        "orig_bytes": total_orig_bytes,
        "comp_bytes": total_comp_bytes,
        "mse_before": mse_before,
        "mse_after": mse_after,
        "mse_reduction_pct": round(100.0 * (1.0 - mse_after / max(mse_before, 1e-12)), 2),
        "trainable_codebook_params": sum(p.numel() for p in trainable_params),
    }


def run_codebook_finetuning(
    model_name: str,
    config_path: str,
    output_dir: str,
    *,
    ft_steps: int = 30,
    lr: float = 3e-3,
    calib_batches: int = 12,
    eval_samples: int = 100,
    use_mock: bool = False,
) -> List[Dict[str, Any]]:
    os.makedirs(output_dir, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if use_mock:
        config.setdefault("datasets", {})["use_mock_data"] = True
        config["datasets"]["task_a"]["max_train_samples"] = 8
        config["datasets"]["task_a"]["max_eval_samples"] = 8
        config["datasets"]["task_a"]["max_seq_length"] = 64
        tokenizer = SimpleMockTokenizer(vocab_size=260)
        model = MockMoEForCausalLM(vocab_size=260, d_model=32, d_ff=48, num_layers=2, num_experts=16, top_k=2)
        device = torch.device("cpu")
        calib_batches = 2
        ft_steps = 5
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config["datasets"]["task_a"]["max_eval_samples"] = int(eval_samples)
        resolved = _resolve_model_for_drive_fuse(model_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"[VQ-FT] Loading {resolved} in BF16 onto {device}...")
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

    train_loader, eval_loader, _, _ = build_dataloaders(
        task="task_a",
        tokenizer=tokenizer,
        config=config,
        train_batch_size=4,
        eval_batch_size=4,
        seed=42,
    )

    # 1. Baseline NLL + capture exact calibration layer I/O from unmodified BF16 model
    base_nll = float(evaluate_nll(model, eval_loader, device)["nll"])
    print(f"[VQ-FT] Original BF16 Baseline NLL = {base_nll:.4f}")

    moe_blocks = _find_moe_blocks(model)
    print(f"[VQ-FT] Collecting calibration I/O for {len(moe_blocks)} MoE layers ({calib_batches} batches)...")
    layer_ios = _collect_layer_io(model, moe_blocks, train_loader, device, max_batches=calib_batches)

    # Backup original expert weights on CPU
    backup = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "experts" in n}

    configs_to_run = [
        ("direct_vq_lut_4bit_ft", 4, 2),
        ("direct_vq_lut_2bit_ft", 4, 1),
    ]
    results: List[Dict[str, Any]] = [
        {
            "mode": "original_bf16",
            "expert_mb": round(sum(t.numel() * 2 for t in backup.values()) / (1024 ** 2), 2),
            "compression_ratio": 1.0,
            "eval_nll": round(base_nll, 4),
            "nll_delta": 0.0,
            "nll_recovery_pct": 100.0,
        }
    ]

    for mode_name, vec_dim, num_stages in configs_to_run:
        t0 = time.perf_counter()
        print(f"\n==================== Codebook Fine-Tuning: {mode_name} (vec_dim={vec_dim}, stages={num_stages}, steps={ft_steps}) ====================")
        # Restore exact original weights
        for n, p in model.named_parameters():
            if n in backup:
                p.data.copy_(backup[n].to(device=p.device, dtype=p.dtype))
        if device.type == "cuda":
            torch.cuda.empty_cache()

        tot_orig = 0
        tot_comp = 0
        mse_red_list: List[float] = []
        for idx, (_, blk, kind) in enumerate(moe_blocks):
            st = _finetune_single_moe_layer(
                blk,
                kind,
                layer_ios[idx],
                vec_dim=vec_dim,
                num_stages=num_stages,
                ft_steps=ft_steps,
                lr=lr,
                device=device,
            )
            tot_orig += st["orig_bytes"]
            tot_comp += st["comp_bytes"]
            mse_red_list.append(st["mse_reduction_pct"])
            if idx % 4 == 0 or idx == len(moe_blocks) - 1:
                print(
                    f"  [L{idx:02d}] Block MSE: {st['mse_before']:.6f} -> {st['mse_after']:.6f} "
                    f"(-{st['mse_reduction_pct']:.1f}%)"
                )

        ft_nll = float(evaluate_nll(model, eval_loader, device)["nll"])
        rec_pct = round(100.0 * (base_nll / max(ft_nll, 1e-6)), 2)
        row = {
            "mode": mode_name,
            "expert_mb": round(tot_comp / (1024 ** 2), 2),
            "orig_expert_mb": round(tot_orig / (1024 ** 2), 2),
            "compression_ratio": round(tot_orig / max(tot_comp, 1), 3),
            "effective_bpw": round(16.0 * tot_comp / max(tot_orig, 1), 2),
            "avg_block_mse_reduction_pct": round(sum(mse_red_list) / max(len(mse_red_list), 1), 2),
            "eval_nll": round(ft_nll, 4),
            "nll_delta": round(ft_nll - base_nll, 4),
            "nll_recovery_pct": rec_pct,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        results.append(row)
        print(
            f"  ✅ [{mode_name}] Size={row['expert_mb']:.1f} MB ({row['compression_ratio']:.2f}x, {row['effective_bpw']:.2f} bpw) | "
            f"AvgBlockMSE=-{row['avg_block_mse_reduction_pct']:.1f}% | "
            f"NLL={row['eval_nll']:.4f} (Δ={row['nll_delta']:+.4f}, Recovery={row['nll_recovery_pct']:.1f}%) | "
            f"Time={row['elapsed_sec']}s"
        )

    out_json = os.path.join(output_dir, "vq_codebook_ft_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Codebook fine-tuning complete! Results saved -> {out_json}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lightweight Shared-Codebook Fine-Tuning for VQ-LUT MoE Experts")
    parser.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    parser.add_argument("--config", type=str, default="configs/exp_config.yaml")
    parser.add_argument("--output_dir", type=str, default="./outputs/vq_ft_olmoe")
    parser.add_argument("--ft_steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--calib_batches", type=int, default=12)
    parser.add_argument("--eval_samples", type=int, default=100)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_codebook_finetuning(
        model_name=args.model,
        config_path=args.config,
        output_dir=args.output_dir,
        ft_steps=args.ft_steps,
        lr=args.lr,
        calib_batches=args.calib_batches,
        eval_samples=args.eval_samples,
        use_mock=args.mock,
    )
