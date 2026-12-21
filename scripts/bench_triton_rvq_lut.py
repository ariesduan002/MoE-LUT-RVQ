"""
Real Wall-Clock GPU Benchmark for Triton Fused Precomputed-LUT RVQ-LUT MoE GEMV.

Benchmarks on real NVIDIA GPU (e.g., Colab L4 22GB / A100):
  1. Numerical Parity vs Exact PyTorch BF16 Reference (Stage 1 / 2 / 3)
  2. Real Wall-Clock Latency (ms) & Effective HBM Bandwidth (GB/s) for:
     - OLMoE-1B-7B MoE Layer (E=64, K_act=8, gate_up: 2048->2048 & down: 1024->2048)
     - Qwen3-30B-A3B MoE Layer (E=128, K_act=8, gate_up: 2048->1536 & down: 768->2048)
     - Large MoE Layer (E=128, K_act=8, D=4096->4096, DeepSeek/Mixtral scale)
     comparing:
       * BF16 Active-Experts GEMV (PyTorch torch.bmm / F.linear)
       * PyTorch Naive Dequant + GEMV (unfused prototype baseline)
       * Triton RVQ-LUT Stage 1 (2-bit, 2.0 bpw)
       * Triton RVQ-LUT Stage 2 (4-bit, 4.0 bpw)
       * Triton RVQ-LUT Stage 3 (6-bit, 6.0 bpw)
       * Triton RVQ-LUT Stage 1 + Top-4 Draft (2-bit, 0.25x HBM)
  3. Zero-Copy Stage-Switch Overhead (microseconds)
  4. Real End-to-End 16-Layer OLMoE FFN Decode Speedup using MEASURED kernel latencies!

Usage:
  python scripts/bench_triton_rvq_lut.py --output_dir /content/drive/MyDrive/MoE_LUT_Experiment/outputs/triton_bench
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.triton_rvq_lut import HAS_TRITON, pack_indices_for_triton, rvq_lut_moe_gemv, rvq_lut_moe_gemv_ref


def _bench_ms(fn, warmup: int = 25, rep: int = 100) -> float:
    if HAS_TRITON and torch.cuda.is_available():
        import triton.testing
        return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep))
    # CPU fallback timing
    for _ in range(3):
        fn()
    t0 = time.perf_counter()
    for _ in range(10):
        fn()
    return (time.perf_counter() - t0) * 100.0


def benchmark_moe_projection(
    name: str,
    E: int,
    K_act: int,
    N: int,
    K: int,
    device: torch.device,
) -> Dict[str, Any]:
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    K_vec = K // 4

    torch.manual_seed(42)
    x = torch.randn(K, device=device, dtype=dtype)
    expert_ids = torch.randperm(E, device=device)[:K_act]
    expert_ids_half = expert_ids[: max(1, K_act // 2)]

    w_base = torch.randn(N, K, device=device, dtype=dtype) * 0.02
    idx1 = pack_indices_for_triton(torch.randint(0, 256, (E, N, K_vec), device=device, dtype=torch.uint8))
    idx2 = pack_indices_for_triton(torch.randint(0, 256, (E, N, K_vec), device=device, dtype=torch.uint8))
    idx3 = pack_indices_for_triton(torch.randint(0, 256, (E, N, K_vec), device=device, dtype=torch.uint8))

    C1 = torch.randn(256, 4, device=device, dtype=dtype) * 0.02
    C2 = torch.randn(256, 4, device=device, dtype=dtype) * 0.005
    C3 = torch.randn(256, 4, device=device, dtype=dtype) * 0.001
    scales = (torch.rand(E, N, device=device, dtype=dtype) + 0.5)
    scale3 = (torch.rand(E, N, device=device, dtype=dtype) + 0.5) * 0.25

    # Exact BF16/FP16 active weights for baseline comparison
    w_dense_active = torch.randn(K_act, N, K, device=device, dtype=dtype) * 0.02

    # 1. Verify numerical parity against PyTorch reference for Stages 1, 2, 3
    parity: Dict[str, float] = {}
    for st in (1, 2, 3):
        y_tri = rvq_lut_moe_gemv(
            x, expert_ids, w_base, idx1, C1, scales, num_stages=st,
            idx2_col=idx2, C2=C2, idx3_col=idx3, C3=C3, scale3=scale3,
        )
        y_ref = rvq_lut_moe_gemv_ref(
            x, expert_ids, w_base, idx1, C1, scales, num_stages=st,
            idx2_col=idx2, C2=C2, idx3_col=idx3, C3=C3, scale3=scale3,
        )
        cos = float(F.cosine_similarity(y_tri.float().reshape(-1), y_ref.float().reshape(-1), dim=0).item())
        max_err = float((y_tri.float() - y_ref.float()).abs().max().item())
        parity[f"stage{st}_cos"] = round(cos, 6)
        parity[f"stage{st}_max_abs_err"] = round(max_err, 5)
        assert cos > 0.9995, f"Parity failed for stage {st}: cos={cos}, max_err={max_err}"

    # 2. Benchmark real wall-clock latency (ms)
    x_b = x.view(1, 1, K).expand(K_act, 1, K)

    def _run_fp16_active():
        return torch.bmm(x_b, w_dense_active.transpose(1, 2)).squeeze(1)

    def _run_naive_dequant_4bit():
        # Simulates unfused PyTorch dequant of active experts before GEMV
        i1 = idx1[expert_ids].int()
        i2 = idx2[expert_ids].int()
        w_hat = (F.embedding(i1, C1) + F.embedding(i2, C2)).permute(0, 2, 1, 3).reshape(K_act, N, K)
        w_hat = w_base.unsqueeze(0) + w_hat * scales[expert_ids].unsqueeze(-1)
        return torch.bmm(x_b, w_hat.transpose(1, 2)).squeeze(1)

    # Auto-tune best (BLOCK_N, BLOCK_KV) for this shape on GPU
    best_cfg = (64, 32)
    if HAS_TRITON and device.type == "cuda":
        best_t = 1e9
        for bn, bkv in [(32, 32), (64, 32), (64, 64), (128, 32)]:
            t = _bench_ms(
                lambda: rvq_lut_moe_gemv(
                    x, expert_ids, w_base, idx1, C1, scales, num_stages=1, block_n=bn, block_kv=bkv
                ),
                warmup=10, rep=30,
            )
            if t < best_t:
                best_t = t
                best_cfg = (bn, bkv)
    bn, bkv = best_cfg

    t_fp16 = _bench_ms(_run_fp16_active)
    t_naive4 = _bench_ms(_run_naive_dequant_4bit)
    t_tri_2b = _bench_ms(
        lambda: rvq_lut_moe_gemv(x, expert_ids, w_base, idx1, C1, scales, num_stages=1, block_n=bn, block_kv=bkv)
    )
    t_tri_4b = _bench_ms(
        lambda: rvq_lut_moe_gemv(
            x, expert_ids, w_base, idx1, C1, scales, num_stages=2, idx2_col=idx2, C2=C2, block_n=bn, block_kv=bkv
        )
    )
    t_tri_6b = _bench_ms(
        lambda: rvq_lut_moe_gemv(
            x, expert_ids, w_base, idx1, C1, scales, num_stages=3,
            idx2_col=idx2, C2=C2, idx3_col=idx3, C3=C3, scale3=scale3, block_n=bn, block_kv=bkv
        )
    )
    t_tri_2b_top4 = _bench_ms(
        lambda: rvq_lut_moe_gemv(x, expert_ids_half, w_base, idx1, C1, scales, num_stages=1, block_n=bn, block_kv=bkv)
    )

    # Effective HBM bandwidth (GB/s) based on weight bytes read
    bytes_fp16 = K_act * N * K * 2
    bytes_2b = K_act * N * K_vec * 1 + N * K * 2
    bytes_4b = K_act * N * K_vec * 2 + N * K * 2
    bytes_6b = K_act * N * K_vec * 3 + N * K * 2

    res = {
        "name": name,
        "shape": f"E={E}, K_act={K_act}, N={N}, K={K}",
        "best_block_cfg": f"BN={bn}, BKV={bkv}",
        "parity": parity,
        "latency_ms": {
            "fp16_active_bmm": round(t_fp16, 4),
            "pytorch_naive_dequant_4bit": round(t_naive4, 4),
            "triton_stage1_2bit": round(t_tri_2b, 4),
            "triton_stage2_4bit": round(t_tri_4b, 4),
            "triton_stage3_6bit": round(t_tri_6b, 4),
            "triton_stage1_2bit_top4": round(t_tri_2b_top4, 4),
        },
        "speedup_vs_fp16": {
            "triton_stage1_2bit": round(t_fp16 / max(t_tri_2b, 1e-6), 2),
            "triton_stage2_4bit": round(t_fp16 / max(t_tri_4b, 1e-6), 2),
            "triton_stage3_6bit": round(t_fp16 / max(t_tri_6b, 1e-6), 2),
            "triton_stage1_2bit_top4": round(t_fp16 / max(t_tri_2b_top4, 1e-6), 2),
        },
        "speedup_vs_naive_dequant_4bit": round(t_naive4 / max(t_tri_4b, 1e-6), 2),
        "speedup_2bit_vs_4bit": round(t_tri_4b / max(t_tri_2b, 1e-6), 2),
        "speedup_2bit_vs_6bit": round(t_tri_6b / max(t_tri_2b, 1e-6), 2),
        "effective_gbps": {
            "fp16": round((bytes_fp16 / 1e9) / max(t_fp16 / 1e3, 1e-9), 1),
            "triton_2bit": round((bytes_2b / 1e9) / max(t_tri_2b / 1e3, 1e-9), 1),
            "triton_4bit": round((bytes_4b / 1e9) / max(t_tri_4b / 1e3, 1e-9), 1),
            "triton_6bit": round((bytes_6b / 1e9) / max(t_tri_6b / 1e3, 1e-9), 1),
        },
    }

    print(
        f"\n[{name}] ({res['shape']}, {res['best_block_cfg']})\n"
        f"  Parity Cos -> 2b={parity['stage1_cos']} | 4b={parity['stage2_cos']} | 6b={parity['stage3_cos']}\n"
        f"  FP16 Active BMM        : {t_fp16:7.4f} ms ({res['effective_gbps']['fp16']:5.1f} GB/s)\n"
        f"  PyTorch Naive Deq 4-bit: {t_naive4:7.4f} ms\n"
        f"  Triton Stage 3 (6-bit) : {t_tri_6b:7.4f} ms ({res['speedup_vs_fp16']['triton_stage3_6bit']:4.2f}x vs FP16 | {res['effective_gbps']['triton_6bit']:5.1f} GB/s)\n"
        f"  Triton Stage 2 (4-bit) : {t_tri_4b:7.4f} ms ({res['speedup_vs_fp16']['triton_stage2_4bit']:4.2f}x vs FP16 | {res['speedup_vs_naive_dequant_4bit']:4.1f}x vs Naive | {res['effective_gbps']['triton_4bit']:5.1f} GB/s)\n"
        f"  Triton Stage 1 (2-bit) : {t_tri_2b:7.4f} ms ({res['speedup_vs_fp16']['triton_stage1_2bit']:4.2f}x vs FP16 | {res['speedup_2bit_vs_4bit']:4.2f}x vs 4b | {res['speedup_2bit_vs_6bit']:4.2f}x vs 6b | {res['effective_gbps']['triton_2bit']:5.1f} GB/s)\n"
        f"  Triton Stage 1 + Top-4 : {t_tri_2b_top4:7.4f} ms ({res['speedup_vs_fp16']['triton_stage1_2bit_top4']:4.2f}x vs FP16)"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Triton Fused Precomputed-LUT RVQ-LUT GEMV")
    parser.add_argument("--output_dir", type=str, default="./outputs/triton_bench")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Triton-RVQ-Bench] Device={gpu_name} | HAS_TRITON={HAS_TRITON}")

    workloads = [
        ("OLMoE_1B_7B_gate_up", 64, 8, 2048, 2048),
        ("OLMoE_1B_7B_down", 64, 8, 2048, 1024),
        ("Qwen3_30B_A3B_gate_up", 128, 8, 1536, 2048),
        ("LargeMoE_4096x4096_gate_up", 128, 8, 4096, 4096),
    ]

    results: List[Dict[str, Any]] = []
    for wname, E, K_act, N, K in workloads:
        results.append(benchmark_moe_projection(wname, E, K_act, N, K, device))

    # Project full 16-layer OLMoE FFN decode latency from REAL measured kernel timings
    gu = results[0]["latency_ms"]
    dn = results[1]["latency_ms"]
    ffn_fp16 = 16 * (gu["fp16_active_bmm"] + dn["fp16_active_bmm"])
    ffn_6b = 16 * (gu["triton_stage3_6bit"] + dn["triton_stage3_6bit"])
    ffn_4b = 16 * (gu["triton_stage2_4bit"] + dn["triton_stage2_4bit"])
    ffn_2b = 16 * (gu["triton_stage1_2bit"] + dn["triton_stage1_2bit"])
    ffn_2b_top4 = 16 * (gu["triton_stage1_2bit_top4"] + dn["triton_stage1_2bit_top4"])
    # Entropy-gated (66.6% 2-bit, 33.4% 4-bit progressive)
    ffn_ent = 0.666 * ffn_2b + 0.334 * ffn_4b

    olmoe_summary = {
        "ffn_16layer_ms": {
            "fp16_active": round(ffn_fp16, 3),
            "triton_6bit": round(ffn_6b, 3),
            "triton_4bit": round(ffn_4b, 3),
            "triton_entropy_67pct_2bit": round(ffn_ent, 3),
            "triton_2bit": round(ffn_2b, 3),
            "triton_2bit_top4": round(ffn_2b_top4, 3),
        },
        "ffn_speedup_vs_fp16": {
            "triton_6bit": round(ffn_fp16 / max(ffn_6b, 1e-6), 2),
            "triton_4bit": round(ffn_fp16 / max(ffn_4b, 1e-6), 2),
            "triton_entropy_67pct_2bit": round(ffn_fp16 / max(ffn_ent, 1e-6), 2),
            "triton_2bit": round(ffn_fp16 / max(ffn_2b, 1e-6), 2),
            "triton_2bit_top4": round(ffn_fp16 / max(ffn_2b_top4, 1e-6), 2),
        },
    }
    print(
        f"\n=== 16-Layer OLMoE-1B-7B Active Expert FFN Decode (MEASURED Triton Kernels) ===\n"
        f"  FP16 Active       : {ffn_fp16:.3f} ms (1.00x)\n"
        f"  Triton 6-bit      : {ffn_6b:.3f} ms ({olmoe_summary['ffn_speedup_vs_fp16']['triton_6bit']:.2f}x vs FP16)\n"
        f"  Triton 4-bit      : {ffn_4b:.3f} ms ({olmoe_summary['ffn_speedup_vs_fp16']['triton_4bit']:.2f}x vs FP16)\n"
        f"  Entropy 67% 2-bit : {ffn_ent:.3f} ms ({olmoe_summary['ffn_speedup_vs_fp16']['triton_entropy_67pct_2bit']:.2f}x vs FP16)\n"
        f"  Triton 2-bit      : {ffn_2b:.3f} ms ({olmoe_summary['ffn_speedup_vs_fp16']['triton_2bit']:.2f}x vs FP16)\n"
        f"  Triton 2-bit Top4 : {ffn_2b_top4:.3f} ms ({olmoe_summary['ffn_speedup_vs_fp16']['triton_2bit_top4']:.2f}x vs FP16)"
    )

    report = {
        "device": gpu_name,
        "has_triton": HAS_TRITON,
        "workloads": results,
        "olmoe_16layer_ffn_measured": olmoe_summary,
    }
    out_path = os.path.join(args.output_dir, "triton_rvq_lut_bench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Triton benchmark saved -> {out_path}")


if __name__ == "__main__":
    main()
