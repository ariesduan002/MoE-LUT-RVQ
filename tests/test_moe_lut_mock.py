"""
Local CPU-runnable Mock unit tests for MoE-LUT Experiment.

Covers:
1. 100% frozen base weights & 0-bit SHA-256 hash invariance
2. Gumbel-Softmax + STE gradient flow into LUT logits
3. Both tuple-router and HF-style nn.Linear gate non-invasive hooks + clean detach
4. Load-balancing penalty reducing expert collapse
5. Compact uint8 `.bin` export/load round-trip & ~2KB footprint check
6. All 4 comparison baselines (base, moe_lut, router_only, lora)
7. Task A (Text-to-SQL strict JSON) & Task B (New Knowledge QA) dataset loaders
8. Evaluation metrics (NLL, EM, Load Imbalance Max/Avg, Batch=64 Multi-Tenant Latency)
9. End-to-end `train.py --mock` persistence check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import build_baseline
from src.dataset_loader import SimpleMockTokenizer, build_dataloaders, load_raw_examples
from src.eval_metrics import (
    benchmark_multi_tenant_latency,
    compute_causal_lm_loss,
    evaluate_exact_match,
    evaluate_expert_load_imbalance,
    evaluate_nll,
)
from src.moe_lut import LUT_HEADER_SIZE, MoELUTWrapper, compute_model_weight_hash
from train import MockMoEForCausalLM, run_experiment


class _HFStyleLinearGateMoEBlock(nn.Module):
    """Mimics HF Qwen2MoE / OLMoE / Mixtral where `self.gate` is an `nn.Linear`."""

    def __init__(self, d_model: int, d_ff: int, num_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(d_model, d_ff, bias=False), nn.SiLU(), nn.Linear(d_ff, d_model, bias=False)) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        router_logits = self.gate(x)  # (B, S, E)
        probs = F.softmax(router_logits, dim=-1)
        topk_weights, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        out = torch.zeros_like(x)
        for k in range(self.top_k):
            idx_k = topk_indices[..., k]
            w_k = topk_weights[..., k].unsqueeze(-1)
            for e_id, exp in enumerate(self.experts):
                mask = idx_k == e_id
                if mask.any():
                    out[mask] = out[mask] + w_k[mask] * exp(x[mask])
        return out


class _HFStyleMockMoEModel(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 24, num_layers: int = 2, num_experts: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [_HFStyleLinearGateMoEBlock(d_model, d_model * 2, num_experts=num_experts, top_k=2) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None):
        x = self.embed(input_ids)
        for blk in self.blocks:
            x = x + blk(x)
        return {"logits": self.lm_head(x)}


def test_zero_base_weight_mutation_and_ste_gradients() -> None:
    torch.manual_seed(0)
    base_model = MockMoEForCausalLM(vocab_size=64, d_model=24, d_ff=32, num_layers=3, num_experts=8, top_k=2)
    hash_before = compute_model_weight_hash(base_model)

    wrapper = MoELUTWrapper(base_model, init_diag_bias=1.0, tau_start=1.0, load_balance_coef=0.05)
    assert all(not p.requires_grad for p in base_model.parameters())
    assert len(wrapper.trainable_parameters()) == 3

    optimizer = torch.optim.AdamW(wrapper.trainable_parameters(), lr=5e-2)
    input_ids = torch.randint(0, 64, (4, 12))
    labels = input_ids.clone()

    logits_before = [layer.logits.detach().clone() for layer in wrapper.lut_layers]

    for step in range(3):
        optimizer.zero_grad()
        out = wrapper(input_ids=input_ids)
        task_loss, _ = compute_causal_lm_loss(out["logits"], labels)
        aux_loss = wrapper.get_aux_loss()
        loss = task_loss + aux_loss
        loss.backward()

        # Verify gradients flow into LUT logits while base model has zero grads
        for layer in wrapper.lut_layers:
            assert layer.logits.grad is not None
            assert torch.isfinite(layer.logits.grad).all()
            assert layer.logits.grad.abs().sum().item() > 0.0
        for p in base_model.parameters():
            assert p.grad is None

        optimizer.step()

    # LUT logits must have updated
    assert any(
        not torch.equal(before, layer.logits.detach())
        for before, layer in zip(logits_before, wrapper.lut_layers)
    )

    # Base model weights must remain 100% bit-for-bit unchanged
    hash_after = compute_model_weight_hash(base_model)
    assert hash_before == hash_after


def test_linear_gate_hook_mode_and_clean_detach() -> None:
    torch.manual_seed(1)
    model = _HFStyleMockMoEModel(vocab_size=64, d_model=24, num_layers=2, num_experts=8)
    x = torch.randint(0, 64, (2, 10))
    model.eval()
    with torch.no_grad():
        base_out = model(x)["logits"].clone()

    wrapper = MoELUTWrapper(model, init_diag_bias=5.0, tau_start=1.0, load_balance_coef=0.02)
    assert len(wrapper.router_targets) == 2

    # Training step through linear-gate scatter hook must propagate STE gradients
    wrapper.train()
    out = wrapper(x)["logits"]
    loss = out.pow(2).mean() + wrapper.get_aux_loss()
    loss.backward()
    assert all(layer.logits.grad is not None and layer.logits.grad.abs().sum().item() > 0 for layer in wrapper.lut_layers)

    # Detaching hooks restores exact base model output
    wrapper.detach()
    model.eval()
    with torch.no_grad():
        detached_out = model(x)["logits"]
    assert torch.allclose(base_out, detached_out, atol=1e-6)


def test_uint8_bin_export_load_and_size(tmp_path: Path) -> None:
    torch.manual_seed(2)
    base_model = MockMoEForCausalLM(vocab_size=64, d_model=16, d_ff=24, num_layers=32, num_experts=64, top_k=2)
    wrapper = MoELUTWrapper(base_model, init_diag_bias=2.0)

    # Set non-trivial remappings
    with torch.no_grad():
        for i, layer in enumerate(wrapper.lut_layers):
            perm = torch.roll(torch.arange(64), shifts=i + 1)
            layer.load_uint8_table(perm.to(torch.uint8))

    bin_path = tmp_path / "skill_sql.bin"
    size_bytes = wrapper.export_lut_bin(bin_path)
    # 32 layers x 64 experts = 2048 bytes + 8-byte header = 2056 bytes (~2.0 KB)
    assert size_bytes == 32 * 64 + LUT_HEADER_SIZE
    assert os.path.getsize(bin_path) == size_bytes

    loaded = MoELUTWrapper.read_lut_bin(bin_path)
    assert loaded.dtype == torch.uint8
    assert torch.equal(loaded, wrapper.get_lut_tensor())

    # Reload into a fresh wrapper and check identical discrete output
    wrapper2 = MoELUTWrapper(base_model, auto_attach=False)
    wrapper.detach()
    wrapper2.attach()
    wrapper2.load_lut_bin(bin_path, discrete_only=True)
    assert torch.equal(wrapper2.get_lut_tensor(), loaded)


def test_load_balance_penalty_reduces_collapse() -> None:
    torch.manual_seed(3)
    base_model = MockMoEForCausalLM(vocab_size=64, d_model=16, d_ff=24, num_layers=2, num_experts=8, top_k=2)
    wrapper = MoELUTWrapper(base_model, init_diag_bias=0.0, tau_start=0.5, use_gumbel_noise=False, load_balance_coef=1.0)

    # Force severe collapse: every logical expert maps strongly to physical expert 0
    with torch.no_grad():
        for layer in wrapper.lut_layers:
            layer.logits.zero_()
            layer.logits[:, 0] = 4.0

    x = torch.randint(0, 64, (8, 12))
    optimizer = torch.optim.Adam(wrapper.trainable_parameters(), lr=0.2)

    wrapper.train()
    wrapper(x)
    initial_lb = float(wrapper.get_aux_loss().item())
    assert initial_lb > 4.0  # Near max collapse (E - 1 = 7.0)

    for _ in range(25):
        optimizer.zero_grad()
        wrapper(x)
        lb = wrapper.get_aux_loss()
        lb.backward()
        optimizer.step()

    final_lb = float(wrapper.get_aux_loss().item())
    assert final_lb < initial_lb * 0.25


def test_all_four_baselines(tmp_path: Path) -> None:
    cfg = {
        "moe_lut": {"init_diag_bias": 3.0, "gumbel_tau_start": 1.0, "gumbel_tau_end": 0.2, "load_balance_coef": 0.02},
        "baselines": {
            "router_only": {"unfreeze_patterns": ["router"]},
            "lora": {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
        },
    }
    x = torch.randint(0, 64, (2, 8))
    sizes = {}

    for method in ("base", "moe_lut", "router_only", "lora"):
        model = MockMoEForCausalLM(vocab_size=64, d_model=24, d_ff=32, num_layers=2, num_experts=8, top_k=2)
        adapter = build_baseline(method, model, cfg)
        out = adapter.model(x)["logits"]
        assert out.shape == (2, 8, 64)

        if method == "base":
            assert adapter.count_trainable_params() == 0
        else:
            assert adapter.count_trainable_params() > 0
            loss = out.pow(2).mean()
            aux = adapter.get_aux_loss()
            if aux is not None:
                loss = loss + aux
            loss.backward()
            assert any(p.grad is not None for p in adapter.trainable_parameters())

        ckpt = adapter.save_adapter(str(tmp_path / method), tag="test")
        sizes[method] = ckpt["size_bytes"]

    assert sizes["base"] == 0
    assert sizes["moe_lut"] == 2 * 8 + LUT_HEADER_SIZE
    assert sizes["moe_lut"] < sizes["router_only"]
    assert sizes["moe_lut"] < sizes["lora"]


def test_dataset_loader_and_eval_metrics_and_batch64_benchmark() -> None:
    cfg = {
        "datasets": {
            "use_mock_data": True,
            "task_a": {"max_train_samples": 12, "max_eval_samples": 6, "max_seq_length": 128},
            "task_b": {"max_train_samples": 12, "max_eval_samples": 6, "max_seq_length": 128},
        }
    }
    tok = SimpleMockTokenizer(vocab_size=260)

    # Verify Task A strict JSON & Task B New Knowledge QA
    tr_a, ev_a = load_raw_examples("task_a", cfg)
    assert len(tr_a) == 12 and len(ev_a) == 6
    parsed = json.loads(tr_a[0].target)
    assert "sql" in parsed and parsed["sql"].upper().startswith("SELECT")

    tr_b, ev_b = load_raw_examples("task_b", cfg)
    assert len(tr_b) == 12 and len(ev_b) == 6
    assert len(tr_b[0].target) > 0

    train_loader, eval_loader, _, eval_raw = build_dataloaders("task_a", tok, cfg, train_batch_size=4, eval_batch_size=4)
    batch = next(iter(train_loader))
    assert (batch["labels"] == -100).any()  # Prompt tokens masked
    assert (batch["labels"] != -100).any()  # Target tokens unmasked

    # Eval metrics + Batch=64 Heterogeneous Multi-Tenant Latency Benchmark
    device = torch.device("cpu")
    base_model = MockMoEForCausalLM(vocab_size=260, d_model=16, d_ff=24, num_layers=2, num_experts=8, top_k=2)
    lut_wrapper = MoELUTWrapper(base_model)
    lut_wrapper.discrete_only = True

    nll = evaluate_nll(lut_wrapper, eval_loader, device)
    assert nll["nll"] > 0.0 and nll["num_eval_tokens"] > 0

    em = evaluate_exact_match(lut_wrapper, tok, eval_raw, "task_a", device, max_new_tokens=8, max_samples=2)
    assert 0.0 <= em["exact_match"] <= 1.0
    assert "json_valid_rate" in em

    imb = evaluate_expert_load_imbalance(lut_wrapper, eval_loader, device)
    assert imb["mean_max_over_avg"] >= 1.0
    assert len(imb["per_layer_imbalance"]) == 2

    mt_bench = benchmark_multi_tenant_latency(
        lut_wrapper,
        vocab_size=260,
        device=device,
        batch_size=64,
        num_skills=8,
        seq_len=12,
        warmup_iters=1,
        bench_iters=3,
    )
    assert mt_bench["batch_size"] == 64
    assert mt_bench["fused_multi_tenant"] is True
    assert mt_bench["mean_latency_ms"] > 0.0


def test_end_to_end_train_py_mock(tmp_path: Path) -> None:
    out_dir = tmp_path / "e2e_run"
    args = argparse.Namespace(
        config=str(PROJECT_ROOT / "configs" / "exp_config.yaml"),
        method="moe_lut",
        task="task_a",
        precision="fp32",
        output_dir=str(out_dir),
        epochs=1,
        batch_size=4,
        lr=2e-2,
        mock=True,
    )
    summary = run_experiment(args)
    assert summary["base_weight_hash_unchanged"] is True
    assert (out_dir / "train_log.jsonl").is_file()
    assert (out_dir / "metrics_epoch_1.json").is_file()
    assert (out_dir / "moe_lut_epoch_1.bin").is_file()
    assert (out_dir / "moe_lut_final.bin").is_file()
    assert (out_dir / "eval_summary.json").is_file()


def test_three_stage_presets_and_128_expert_lut_size(tmp_path: Path) -> None:
    import yaml
    from train import apply_stage_preset

    with open(PROJECT_ROOT / "configs" / "exp_config.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    expected_models = {
        "stage1_olmoe": "allenai/OLMoE-1B-7B-0924-Instruct",
        "stage2_qwen15": "Qwen/Qwen1.5-MoE-A2.7B-Chat",
        "stage3_qwen30b": "Qwen/Qwen3-30B-A3B",
    }
    for stage_key, expected_model in expected_models.items():
        cfg_copy = json.loads(json.dumps(base_cfg))
        apply_stage_preset(cfg_copy, stage_key)
        assert cfg_copy["model"]["name_or_path"] == expected_model

    # Verify Stage 3 (Qwen3-30B-A3B) 48 layers x 128 experts uint8 `.bin` footprint = 6,152 B (~6.0 KB)
    mock_30b_shape = MockMoEForCausalLM(vocab_size=32, d_model=8, d_ff=8, num_layers=48, num_experts=128, top_k=8)
    wrapper = MoELUTWrapper(mock_30b_shape, auto_attach=False)
    bin_path = tmp_path / "qwen3_30b_lut.bin"
    size_bytes = wrapper.export_lut_bin(bin_path)
    assert size_bytes == 48 * 128 + LUT_HEADER_SIZE
    loaded = MoELUTWrapper.read_lut_bin(bin_path)
    assert loaded.shape == (48, 128)
    assert loaded.dtype == torch.uint8


def test_system_efficiency_hot_swap_and_skill_sweep() -> None:
    from src.eval_metrics import (
        benchmark_hot_swap_latency,
        benchmark_multi_tenant_sweep,
        compute_multi_tenant_memory_scaling,
    )

    device = torch.device("cpu")
    base_model = MockMoEForCausalLM(vocab_size=64, d_model=16, d_ff=24, num_layers=2, num_experts=8, top_k=2)
    lut_wrapper = MoELUTWrapper(base_model)
    lut_wrapper.discrete_only = True

    # 1. Hot-swap latency benchmark on uint8 LUT tensor
    hs = benchmark_hot_swap_latency([lut_wrapper.get_lut_tensor()], device=device, num_swaps=20, warmup_swaps=3)
    assert hs["adapter_payload_bytes"] == 2 * 8
    assert hs["h2d_swap_mean_us"] >= 0.0
    assert hs["h2d_swaps_per_sec"] > 0.0

    # 2. Multi-tenant memory scaling for 1 / 64 / 1000 / 10000 tenants
    mem = compute_multi_tenant_memory_scaling(adapter_size_bytes=1448, tenant_counts=(1, 64, 1000, 10000))
    assert mem["fits_1000_tenants_in_l2_cache"] is True
    assert mem["scaling_mb"]["tenants_1000_mb"] < 2.0
    assert mem["scaling_mb"]["tenants_10000_mb"] < 20.0

    # 3. Batch=64 skill heterogeneity sweep (S = 1, 8, 64)
    sweep = benchmark_multi_tenant_sweep(
        lut_wrapper,
        vocab_size=64,
        device=device,
        batch_size=64,
        skill_counts=(1, 8, 64),
        seq_len=8,
        warmup_iters=1,
        bench_iters=2,
    )
    assert set(sweep["by_skill_count"].keys()) == {"skills_1", "skills_8", "skills_64"}
    for key in ("skills_1", "skills_8", "skills_64"):
        assert sweep["by_skill_count"][key]["fused_multi_tenant"] is True
        assert sweep["by_skill_count"][key]["mean_latency_ms"] > 0.0


def test_moe_lut_v2_context_aware_and_multi_tenant(tmp_path: Path) -> None:
    from src.eval_metrics import benchmark_hot_swap_latency, benchmark_multi_tenant_sweep
    from src.moe_lut_v2 import MoELUTv2Wrapper

    torch.manual_seed(7)
    base_model = MockMoEForCausalLM(vocab_size=64, d_model=24, d_ff=32, num_layers=3, num_experts=8, top_k=2)
    hash_before = compute_model_weight_hash(base_model)

    x = torch.randint(0, 64, (4, 10))
    labels = x.clone()
    base_model.eval()
    with torch.no_grad():
        base_logits = base_model(x)["logits"].clone()

    # Attach v2 wrapper (rank=2) and verify step-0 exact identity
    v2 = MoELUTv2Wrapper(base_model, rank=2, lora_alpha=4.0, use_lut=True, init_diag_bias=2.5)
    v2.eval()
    with torch.no_grad():
        init_logits = v2(x)["logits"]
    assert torch.allclose(base_logits, init_logits, atol=1e-4)

    # Train 3 steps and verify gradients flow into router_B / router_bias / expert_scale while base is 0-diff
    v2.train()
    opt = torch.optim.AdamW(v2.trainable_parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        out = v2(x)["logits"]
        loss, _ = compute_causal_lm_loss(out, labels)
        total_loss = loss + v2.get_aux_loss()
        total_loss.backward()
        assert any(layer.router_B.grad is not None and layer.router_B.grad.abs().sum().item() > 0 for layer in v2.v2_layers)
        for p in base_model.parameters():
            assert p.grad is None
        opt.step()

    assert compute_model_weight_hash(base_model) == hash_before

    # Export compact int8+fp16+uint8 `.bin` and reload
    bin_path = tmp_path / "skill_v2.bin"
    size_bytes = v2.export_v2_bin(bin_path)
    assert size_bytes > 0 and os.path.getsize(bin_path) == size_bytes
    v2.load_v2_bin(bin_path, discrete_only=True)

    # Fused Batch=64 multi-tenant sweep (S = 1, 8, 64) + Hot-Swap benchmark
    sweep = benchmark_multi_tenant_sweep(
        v2, vocab_size=64, device=torch.device("cpu"), batch_size=64, skill_counts=(1, 8, 64), seq_len=8, warmup_iters=1, bench_iters=2
    )
    assert sweep["by_skill_count"]["skills_64"]["fused_multi_tenant"] is True
    hs = benchmark_hot_swap_latency(v2.get_compact_payload_tensors(), device=torch.device("cpu"), num_swaps=10, warmup_swaps=2)
    assert hs["adapter_payload_bytes"] > 0

    # End-to-end `train.py --method moe_lut_v2 --mock`
    out_dir = tmp_path / "e2e_v2"
    args = argparse.Namespace(
        config=str(PROJECT_ROOT / "configs" / "exp_config.yaml"),
        stage=None,
        method="moe_lut_v2",
        task="task_a",
        precision="fp32",
        output_dir=str(out_dir),
        epochs=1,
        batch_size=4,
        lr=5e-3,
        mock=True,
    )
    summary = run_experiment(args)
    assert summary["method"] == "moe_lut_v2"
    assert summary["base_weight_hash_unchanged"] is True
    assert (out_dir / "moe_lut_v2_final.bin").is_file()



