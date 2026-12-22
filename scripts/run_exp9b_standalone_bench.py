#!/usr/bin/env python3
"""
Exp9-B: True Standalone VRAM & End-to-End Decode Throughput Benchmark on OLMoE-1B-7B.

Runs each model in an ISOLATED fresh subprocess so CUDA peak VRAM measurements have ZERO
cross-model contamination:
  1. bf16      : Native HF BF16 (~13.8 GB)
  2. bnb_nf4   : Native HF BitsAndBytes 4-bit NF4 + Double Quant (~4.8 GB)
  3. ours_4b   : Truly Standalone Compressed RVQ-LUT 4.26 bpw + Fused Triton Kernel (NO 13.8 GB BF16 load!)
  4. ours_3b   : Truly Standalone Compressed RVQ-LUT 3.26 bpw (Stage-2 pruned on 2-bit layers!) + Fused Triton Kernel

Measures:
  - Peak Load VRAM (GiB) & Steady Model VRAM (GiB)
  - Load Time (sec)
  - Real End-to-End Decode Speed (tokens/s & ms/tok) at Batch = 1, 8, 16 (prompt=64, gen=32, real KV cache)
  - Sample coherent generation output
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _benchmark_decode_loop(
    model: torch.nn.Module,
    vocab_size: int,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
    device: torch.device,
) -> Dict[str, float]:
    """Measure real KV-cached autoregressive decode latency (excluding prefill)."""
    model.eval()
    prompt = torch.randint(10, min(vocab_size, 10000), (batch_size, prompt_len), device=device, dtype=torch.long)

    with torch.inference_mode():
        # Warmup prefill + 2 decode steps
        out = model(input_ids=prompt, use_cache=True)
        kv = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(2):
            out = model(input_ids=nxt, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        # Timed prefill
        t_pre0 = time.perf_counter()
        out = model(input_ids=prompt, use_cache=True)
        kv = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        # Timed autoregressive decode
        t_dec0 = time.perf_counter()
        for _ in range(gen_len):
            out = model(input_ids=nxt, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        decode_sec = time.perf_counter() - t_dec0
        peak_infer_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0

    total_toks = batch_size * gen_len
    return {
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms_per_step": round((decode_sec / gen_len) * 1000.0, 2),
        "decode_tok_per_sec": round(total_toks / max(decode_sec, 1e-6), 2),
        "peak_infer_vram_gib": round(peak_infer_gib, 3),
    }


def _run_worker(
    worker: str,
    model_name: str,
    ckpt_4b: str,
    ckpt_3b: str,
    out_json: str,
    batches: List[int],
    prompt_len: int,
    gen_len: int,
) -> None:
    from huggingface_hub import model_info
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from src.standalone_rvq_loader import load_standalone_rvq_olmoe

    assert torch.cuda.is_available(), "CUDA required for Exp9-B"
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model_rev = model_info(model_name).sha
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_rev, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    t_load0 = time.perf_counter()
    if worker == "bf16":
        model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=model_rev, dtype=torch.bfloat16,
            device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True,
        ).eval()
    elif worker == "bnb_nf4":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=model_rev, quantization_config=bnb_cfg,
            device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True,
        ).eval()
    elif worker == "ours_4b":
        model = load_standalone_rvq_olmoe(
            model_name, ckpt_4b, stage_list=[2] * 16, device=device, revision=model_rev,
        )
    elif worker == "ours_3b":
        robust_4b = [1, 2, 3, 6, 9, 13, 14, 15]
        st_3b = [2 if i in robust_4b else 1 for i in range(16)]
        model = load_standalone_rvq_olmoe(
            model_name, ckpt_3b, stage_list=st_3b, device=device, revision=model_rev,
        )
    else:
        raise ValueError(f"Unknown worker: {worker}")

    torch.cuda.synchronize()
    load_sec = round(time.perf_counter() - t_load0, 2)
    steady_vram_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)
    peak_load_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    # Sanity text generation
    sample_in = tokenizer("The key advantage of Mixture-of-Experts models is", return_tensors="pt").to(device)
    with torch.inference_mode():
        gen_out = model.generate(**sample_in, max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    sample_text = tokenizer.decode(gen_out[0], skip_special_tokens=True)

    batch_metrics: Dict[str, Any] = {}
    for bs in batches:
        batch_metrics[f"bs{bs}"] = _benchmark_decode_loop(
            model, vocab_size=tokenizer.vocab_size, batch_size=bs,
            prompt_len=prompt_len, gen_len=gen_len, device=device,
        )

    res = {
        "worker": worker,
        "gpu": torch.cuda.get_device_name(0),
        "load_sec": load_sec,
        "steady_vram_gib": steady_vram_gib,
        "peak_load_vram_gib": peak_load_vram_gib,
        "batches": batch_metrics,
        "sample_text": sample_text,
    }
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"  [Worker:{worker:8s}] Load={load_sec:5.1f}s | SteadyVRAM={steady_vram_gib:5.2f} GiB | "
        f"PeakLoadVRAM={peak_load_vram_gib:5.2f} GiB | "
        + " | ".join(f"B{bs}={batch_metrics[f'bs{bs}']['decode_tok_per_sec']:6.1f} tok/s" for bs in batches)
    )


def run_orchestrator(
    model_name: str,
    ckpt_4b: str,
    ckpt_3b: str,
    output_dir: str,
    batches: List[int],
    prompt_len: int,
    gen_len: int,
) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = ["bf16", "bnb_nf4", "ours_4b", "ours_3b"]
    all_res: List[Dict[str, Any]] = []

    for w in workers:
        wj = out_dir / f"worker_{w}.json"
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker", w,
            "--model", model_name,
            "--ckpt_4b", ckpt_4b,
            "--ckpt_3b", ckpt_3b,
            "--worker_out", str(wj),
            "--batches", ",".join(str(b) for b in batches),
            "--prompt_len", str(prompt_len),
            "--gen_len", str(gen_len),
        ]
        subprocess.run(cmd, check=True)
        all_res.append(json.loads(wj.read_text(encoding="utf-8")))

    summary_rows = []
    for r in all_res:
        row = {
            "model": r["worker"],
            "load_sec": r["load_sec"],
            "steady_vram_gib": r["steady_vram_gib"],
            "peak_load_vram_gib": r["peak_load_vram_gib"],
        }
        for bs in batches:
            bm = r["batches"][f"bs{bs}"]
            row[f"bs{bs}_tok_s"] = bm["decode_tok_per_sec"]
            row[f"bs{bs}_ms_step"] = bm["decode_ms_per_step"]
            row[f"bs{bs}_peak_gib"] = bm["peak_infer_vram_gib"]
        summary_rows.append(row)

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    cfg = {
        "experiment": "Exp9B_Standalone_VRAM_and_Speed_Benchmark",
        "model": model_name,
        "gpu": all_res[0]["gpu"],
        "batches": batches,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "samples": {r["worker"]: r["sample_text"] for r in all_res},
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    zip_path = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_dir / "config.json", arcname="config.json")
        zf.write(out_dir / "summary.csv", arcname="summary.csv")
        for w_name in workers:
            zf.write(out_dir / f"worker_{w_name}.json", arcname=f"worker_{w_name}.json")
    print(f"\n✅ Exp9-B archive -> {zip_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=str, default="")
    p.add_argument("--worker_out", type=str, default="")
    p.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924-Instruct")
    p.add_argument("--ckpt_4b", type=str, default="/content/olmoe_exp9_ours4b_scaleft.pt")
    p.add_argument("--ckpt_3b", type=str, default="/content/olmoe_exp9_ours3b_scaleft.pt")
    p.add_argument("--output_dir", type=str, default="/content/exp9b_formal_20261222")
    p.add_argument("--batches", type=str, default="1,8,16")
    p.add_argument("--prompt_len", type=int, default=64)
    p.add_argument("--gen_len", type=int, default=32)
    args = p.parse_args()
    bs_list = [int(x) for x in args.batches.split(",") if x.strip()]
    if args.worker:
        _run_worker(args.worker, args.model, args.ckpt_4b, args.ckpt_3b, args.worker_out, bs_list, args.prompt_len, args.gen_len)
    else:
        run_orchestrator(args.model, args.ckpt_4b, args.ckpt_3b, args.output_dir, bs_list, args.prompt_len, args.gen_len)
