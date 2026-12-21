# Progressive Shared-Codebook RVQ-LUT for Fine-Grained MoE Models

> **One compressed weight set (`4.81 GB`), three precision tiers (`2-bit / 4-bit / 6-bit`), zero-copy microsecond runtime switching.**

This repository contains the complete experimental codebase, diagnostic tools, unit tests, and LaTeX paper for **Progressive Shared-Codebook RVQ-LUT** — an elastic multi-precision quantization framework for fine-grained Mixture-of-Experts (MoE) models, originating from the lookup-table philosophy of PTE-Tuning.

---

## Key Empirical Highlights (`OLMoE-1B-7B-0924-Instruct`, NVIDIA L4)

1. **Geometric Diagnosis (`scripts/diagnose_expert_deltas.py`)**:
   - Across all 16 layers × 64 experts, expert weight deltas are macroscopically orthogonal (`|cos| = 0.0158`, `56/63` templates for 90% variance) with broad singular spectra (rank-128 LoRA retains only ~41% energy and collapses to NLL `8.6664`), yet microscopically homogeneous across 4D sub-vectors — ideal for tiny layer-shared codebooks (`2–4 KB/layer`).
2. **Stage-Wise Frozen 3-Stage Pyramid (`scripts/eval_stagewise_hybrid.py`)**:
   - All 3 tiers reside inside **ONE single `4.81 GB` weight payload** (`5.70 GB` live GPU VRAM vs. `13.8 GB` BF16; `2.04×` smaller than storing 3 separate 2/4/6-bit models):
     - **Stage 1 (`2.26 bpw`, `1.74 GB`)**: NLL `0.9259` (`84.5%` recovery)
     - **Stage 2 (`4.26 bpw`, `3.27 GB`)**: NLL `0.8220` (`95.2%` recovery)
     - **Stage 3 (`6.27 bpw`, `4.81 GB`)**: NLL **`0.7811`** (BF16 parity vs. `0.7821`, `95.5%` BF16 Top-1 agreement)
3. **Token-Level Entropy-Gated & Hybrid Elastic Switching (`scripts/eval_entropy_switching.py`)**:
   - Routing **49.1%–66.6%** of tokens to 2-bit saves **23.0%–31.3%** HBM bandwidth while retaining **99.0%–99.9%** Top-1 agreement with 4-bit (strictly outperforming matched-ratio random switching).
   - On GSM8K CoT, pure 2-bit collapses (`4.2%`), while escalating only the 21.3% highest-entropy tokens (`2.69 bpw`, `-36.9%` HBM) rescues accuracy to **`29.2%`** (matching/exceeding pure 4-bit's `25.0%`).
   - A 3-tier dynamic policy at **`3.96 bpw`** achieves **`93.4%`** BF16 Top-1 agreement, strictly dominating static 4-bit (`4.26 bpw`, `93.1%`).
4. **Zero-Extra-VRAM Self-Speculative Decoding (`scripts/eval_rvq_speculative.py`)**:
   - `2-bit` Draft → `4-bit` Verify on a single `3.20 GB` weight set achieves **`71.1%`** exact greedy acceptance (`3.84/5` tokens/step; `1.27×` theoretical HBM speedup with Top-4 draft pruning).
5. **Triton Fused Precomputed-LUT MoE GEMV Kernel (`src/triton_rvq_lut.py`, NVIDIA L4)**:
   - Exploiting inner-product linearity ($\langle x_{kv}, C_m[\text{idx}_m] \rangle = T_m[kv, \text{idx}_m]$, zero multiplications in the GEMV loop), achieves exact parity ($\cos = 1.0000$), **`19.2×–33.1×`** faster than unfused PyTorch dequantization, and **`1.58×` (6-bit) / `2.03×` (4-bit) / `2.58×` (entropy-gated) / `2.99×` (2-bit) / `3.38×–3.86×` (2-bit Top-4)** real wall-clock speedups over FP16 active-expert BMM.
6. **Cross-Architecture & 128-Expert General-Corpus Scaling (`scripts/eval_streaming_3stage_general.py`, WikiText-2 PPL)**:
   - **`Qwen1.5-MoE-A2.7B-Chat`** (14.3B, 24L × 60E + shared expert): **14.74 GB** live 3-tier VRAM (vs. 28.6 GB BF16) → WikiText-2 PPL `11.97` (BF16) → **`12.42`** (6-bit, 98.5% NLL recovery) / **`12.84`** (4-bit, 97.2%) / `18.13` (2-bit, 85.7%).
   - **`Qwen3-30B-A3B`** (30.5B, 48L × **128E**): **24.29 GB** live 3-tier VRAM (vs. 61.1 GB BF16; **7.49×** at 2-bit) → WikiText-2 PPL `13.53` (BF16) → **`14.15`** (6-bit, 98.3% NLL recovery, **89.9%** BF16 Top-1 agree) / **`15.35`** (4-bit, 95.4%) — zero codebook saturation at 128 experts, with 3-tier dynamic `4.05 bpw` outperforming static 4-bit (`4.26 bpw`) in BF16 Top-1 agreement (`84.8%` vs. `82.5%`).

---

## Repository Structure

```text
MoE-LUT-RVQ/
├── configs/exp_config.yaml              # Unified model & benchmark configs
├── src/
│   ├── vq_lut_experts.py                # Shared-codebook RVQ-LUT quantization engine
│   ├── moe_lut.py / moe_lut_v2.py       # Routing-side MoE-LUT v1 & v2
│   ├── baselines.py                     # Base / Router-Only / LoRA-r8 baselines
│   ├── dataset_loader.py                # Task A (SQL) & Task B loaders
│   └── eval_metrics.py                  # NLL, EM, imbalance & multi-tenant latency
├── scripts/
│   ├── diagnose_expert_deltas.py        # Layer-wise SVD & orthogonality diagnosis
│   ├── eval_vq_lut_prototype.py         # 5-way Path 1 compression benchmark
│   ├── finetune_vq_codebook.py          # Zero-byte blockwise codebook distillation
│   ├── eval_rvq_speculative.py          # Joint Matryoshka + self-speculative decoding
│   ├── eval_entropy_switching.py        # Exp 1: Token-level entropy-gated switching
│   ├── eval_3stage_matryoshka.py        # Exp 2: 3-stage 2/4/6-bit pyramid
│   ├── eval_stagewise_hybrid.py         # Exp 2B: Stage-wise frozen 6-bit + hybrid gate
│   └── plot_paper_figures.py            # Reproducible vector figure generator
├── paper/
│   ├── progressive_rvq_lut_moe.tex      # Preprint LaTeX manuscript
│   ├── fig1_architecture.pdf            # Architecture & zero-copy switching diagram
│   └── fig2_pareto_curves.pdf           # Empirical Pareto & ablation curves
├── docs/tech_column_elastic_quantization.md
└── tests/                               # Offline CPU mock unit tests (pytest)
```

---

## Quick Start (Local CPU Mock Verification)

```bash
pip install torch pyyaml pytest numpy matplotlib
pytest -v tests/
python scripts/plot_paper_figures.py
```

## Running on GPU (e.g., Colab L4 22GB)

```bash
# Experiment 1: Token-Level Entropy-Gated Elastic Switching
python scripts/eval_entropy_switching.py \
    --model allenai/OLMoE-1B-7B-0924-Instruct \
    --output_dir ./outputs/exp1_entropy_switching \
    --state_cache ./olmoe_matryoshka_state.pt

# Experiment 2B: Stage-Wise Frozen 3-Stage (2/4/6-bit) + Hybrid Digit/Entropy Gate
python scripts/eval_stagewise_hybrid.py \
    --model allenai/OLMoE-1B-7B-0924-Instruct \
    --state_cache_2stage ./olmoe_matryoshka_state.pt \
    --output_dir ./outputs/exp2b_stagewise_hybrid
```

## Citation

```bibtex
@misc{duanxu2026progressivervqlut,
  title={Progressive Shared-Codebook RVQ-LUT: Elastic Multi-Precision Quantization and Zero-Copy Precision Switching for Fine-Grained MoE Models},
  author={duanxu},
  year={2026},
  howpublished={\url{https://github.com/ariesduan002/MoE-LUT-RVQ}}
}
```
