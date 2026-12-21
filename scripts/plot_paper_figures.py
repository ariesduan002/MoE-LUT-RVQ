"""
Generate publication-grade vector figures (.pdf + .png) for:
  paper/progressive_rvq_lut_moe.tex

Outputs:
  1. paper/fig1_architecture.pdf (+ .png):
     Progressive Shared-Codebook RVQ-LUT Architecture & Zero-Copy Precision Switching
  2. paper/fig2_pareto_curves.pdf (+ .png):
     Panel (a): Task-A Entropy-Gated vs. Random Switching + 3-Tier Dominance over Static 4-bit
     Panel (b): 3-Stage Calibration Ablation (Joint vs. Stage-Wise Frozen) & GSM8K CoT Rescue

Usage:
  python scripts/plot_paper_figures.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = PROJECT_ROOT / "paper"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    facecolor: str = "#F4F6F9",
    edgecolor: str = "#2C3E50",
    textcolor: str = "#1A252F",
    fontsize: float = 8.5,
    bold: bool = False,
    lw: float = 1.2,
    linestyle: str = "-",
) -> None:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=textcolor,
        linespacing=1.25,
    )


def _draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = "#34495E",
    lw: float = 1.3,
    linestyle: str = "-",
) -> None:
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color,
        linewidth=lw,
        linestyle=linestyle,
    )
    ax.add_patch(arrow)


def plot_fig1_architecture() -> None:
    """Figure 1: Progressive Shared-Codebook RVQ-LUT & Zero-Copy Runtime Switching."""
    fig, ax = plt.subplots(figsize=(9.2, 4.1), dpi=300)
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    # Title banner
    ax.text(
        5.0, 4.38,
        "Progressive Shared-Codebook RVQ-LUT: One 4.81 GB Weight Set, Zero-Copy Multi-Precision Switching",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="#1B2631",
    )

    # --- Left Panel: Single Frozen Progressive Weight Payload ---
    container_left = FancyBboxPatch(
        (0.15, 0.25), 4.05, 3.80,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#F8FAFC", edgecolor="#5D6D7E", linewidth=1.3, linestyle="--",
    )
    ax.add_patch(container_left)
    ax.text(
        2.17, 3.86, "Single HBM Weight Payload (5.70 GB Live VRAM)",
        ha="center", va="center", fontsize=9.0, fontweight="bold", color="#2C3E50",
    )

    _draw_box(
        ax, 0.35, 3.12, 3.65, 0.52,
        "Shared Centroid W_base + FP16 Row Scales s\n(0.26 bpw, shared across all E=64 experts)",
        facecolor="#EBF5FB", edgecolor="#2E86C1", fontsize=8.0,
    )
    _draw_box(
        ax, 0.35, 2.28, 2.35, 0.65,
        "Stage 1: idx1 (uint8, 2.0 bpw)\n1.74 GB total | Frozen Skeleton",
        facecolor="#E8F8F5", edgecolor="#16A085", fontsize=8.0, bold=True,
    )
    _draw_box(
        ax, 2.82, 2.28, 1.18, 0.65,
        "C1 (2 KB)\n256 x 4D\nShared LUT",
        facecolor="#D1F2EB", edgecolor="#117864", fontsize=7.6, bold=True,
    )
    _draw_box(
        ax, 0.35, 1.40, 2.35, 0.65,
        "Stage 2: idx2 (uint8, +2.0 bpw)\n3.27 GB cumul. | Frozen Residual",
        facecolor="#FEF9E7", edgecolor="#D68910", fontsize=8.0, bold=True,
    )
    _draw_box(
        ax, 2.82, 1.40, 1.18, 0.65,
        "C2 (2 KB)\n256 x 4D\nShared LUT",
        facecolor="#FCF3CF", edgecolor="#B7950B", fontsize=7.6, bold=True,
    )
    _draw_box(
        ax, 0.35, 0.50, 2.35, 0.65,
        "Stage 3: idx3 (uint8, +2.0 bpw)\n4.81 GB cumul. | Decoupled (s3)",
        facecolor="#FDEDEC", edgecolor="#C0392B", fontsize=8.0, bold=True,
    )
    _draw_box(
        ax, 2.82, 0.50, 1.18, 0.65,
        "C3 (2 KB)\n256 x 4D\nStage-Wise FT",
        facecolor="#FADBD8", edgecolor="#922B21", fontsize=7.6, bold=True,
    )

    # --- Center: Runtime Switch / Entropy + Hybrid Gate ---
    _draw_box(
        ax, 4.65, 2.30, 1.85, 1.35,
        "Runtime Precision\nGate (Zero-Copy)\n\n"
        "• H(p_2bit) <= tau\n"
        "• Digit/Op Mask\n"
        "• Self-Speculative",
        facecolor="#F4ECF7", edgecolor="#7D3C98", textcolor="#4A235A",
        fontsize=7.9, bold=True, lw=1.5,
    )

    _draw_box(
        ax, 4.65, 0.55, 1.85, 1.25,
        "O(1) LUT Gather\nin GPU SRAM\n\n"
        "W_hat = W_base +\n"
        "s * sum_{m=1}^{m*} C_m[idx_m]",
        facecolor="#EAEDED", edgecolor="#566573", textcolor="#1C2833",
        fontsize=7.6,
    )

    _draw_arrow(ax, 4.22, 2.60, 4.63, 2.95, color="#16A085")
    _draw_arrow(ax, 4.22, 1.72, 4.63, 1.30, color="#D68910")
    _draw_arrow(ax, 4.22, 0.82, 4.63, 1.00, color="#C0392B")
    _draw_arrow(ax, 5.57, 2.28, 5.57, 1.82, color="#7D3C98", lw=1.6)
    ax.text(5.65, 2.05, "m* in {1,2,3}", fontsize=7.6, fontweight="bold", color="#7D3C98")

    # --- Right Panel: Three Instant Operating Modes ---
    container_right = FancyBboxPatch(
        (6.95, 0.25), 2.90, 3.80,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#F8FAFC", edgecolor="#5D6D7E", linewidth=1.3, linestyle="--",
    )
    ax.add_patch(container_right)
    ax.text(
        8.40, 3.86, "Instant Runtime Tiers (OLMoE-1B-7B)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#2C3E50",
    )

    _draw_box(
        ax, 7.12, 2.68, 2.56, 0.92,
        "m* = 1 : 2-bit Skim (2.26 bpw)\n"
        "7.08x Comp. | 84.5% NLL Recov.\n"
        "Fast prose, boilerplate & draft",
        facecolor="#E8F8F5", edgecolor="#16A085", textcolor="#0E6251",
        fontsize=7.8, bold=True,
    )
    _draw_box(
        ax, 7.12, 1.54, 2.56, 0.92,
        "m* = 2 : 4-bit Balanced (4.26 bpw)\n"
        "3.75x Comp. | 95.2% NLL Recov.\n"
        "General reasoning & verify target",
        facecolor="#FEF9E7", edgecolor="#D68910", textcolor="#7E5109",
        fontsize=7.8, bold=True,
    )
    _draw_box(
        ax, 7.12, 0.40, 2.56, 0.92,
        "m* = 3 : 6-bit Parity (6.27 bpw)\n"
        "2.56x Comp. | NLL 0.7811 vs 0.7821\n"
        "BF16-parity digits & hard pivots",
        facecolor="#FDEDEC", edgecolor="#C0392B", textcolor="#78281F",
        fontsize=7.8, bold=True,
    )

    _draw_arrow(ax, 6.52, 1.45, 7.10, 3.12, color="#16A085", lw=1.4)
    _draw_arrow(ax, 6.52, 1.20, 7.10, 2.00, color="#D68910", lw=1.4)
    _draw_arrow(ax, 6.52, 0.95, 7.10, 0.86, color="#C0392B", lw=1.4)

    plt.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        out = PAPER_DIR / f"fig1_architecture.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"✅ Saved Figure 1 -> {PAPER_DIR / 'fig1_architecture.pdf'}")


def plot_fig2_pareto_curves() -> None:
    """Figure 2: Real L4 Empirical Results (Entropy-Gated Pareto + 3-Stage Freezing & GSM8K Rescue)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7), dpi=300)

    # --- Panel (a): Effective Bit-Width vs Top-1 Token Agreement (Task A) ---
    bpw_ent = np.array([2.26, 2.39, 2.65, 2.93, 3.10, 3.28, 4.26])
    agree_ent = np.array([89.0, 92.7, 96.4, 99.0, 99.7, 99.9, 100.0])
    # Matched-ratio random switching expected Top-1 agreement (linear interpolation between 89.0% and 100.0%)
    frac_2b = (4.26 - bpw_ent) / (4.26 - 2.26)
    agree_rand = frac_2b * 89.0 + (1.0 - frac_2b) * 100.0

    ax1.plot(
        bpw_ent, agree_ent, "-o", color="#1F77B4", lw=2.2, ms=5.5,
        label="Entropy-Gated 2b/4b (Ours)", zorder=4,
    )
    ax1.plot(
        bpw_ent, agree_rand, "--s", color="#7F8C8D", lw=1.6, ms=4.5,
        label="Matched-Ratio Random Switching", zorder=3,
    )
    ax1.fill_between(bpw_ent, agree_rand, agree_ent, color="#1F77B4", alpha=0.12)

    # Annotate key sweet-spot points
    ax1.annotate(
        "tau=0.35 (66.6% 2-bit)\n2.93 bpw (-31.3% HBM)\n99.0% Agree!",
        xy=(2.93, 99.0), xytext=(2.32, 96.2),
        fontsize=7.6, fontweight="bold", color="#154360",
        arrowprops=dict(arrowstyle="->", color="#154360", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="#EBF5FB", ec="#2E86C1", lw=0.8),
    )
    ax1.annotate(
        "tau=0.05\n99.9%",
        xy=(3.28, 99.9), xytext=(3.42, 97.6),
        fontsize=7.5, color="#154360",
        arrowprops=dict(arrowstyle="->", color="#154360", lw=0.9),
    )

    ax1.set_title("(a) Token-Level Entropy Gating vs. Random (Task A)")
    ax1.set_xlabel("Effective Expert Bit-Width (Progressive bpw)")
    ax1.set_ylabel("Top-1 Token Agreement with 4-bit (%)")
    ax1.set_xlim(2.15, 4.40)
    ax1.set_ylim(87.5, 101.2)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

    # --- Panel (b): 3-Stage Calibration Ablation + GSM8K Rescue Inset ---
    tiers = ["Stage 1\n(2.26 bpw)", "Stage 2\n(4.26 bpw)", "Stage 3\n(6.27 bpw)"]
    x = np.arange(len(tiers))
    width = 0.34

    nll_joint = [1.1332, 0.8580, 0.8446]
    nll_frozen = [0.9259, 0.8220, 0.7811]
    bf16_nll = 0.7821

    b1 = ax2.bar(
        x - width / 2, nll_joint, width,
        label="Joint 3-Stage FT (Tension)", color="#E67E22", alpha=0.85, edgecolor="#A04000",
    )
    b2 = ax2.bar(
        x + width / 2, nll_frozen, width,
        label="Stage-Wise Frozen (Ours)", color="#16A085", alpha=0.92, edgecolor="#0E6251",
    )
    ax2.axhline(bf16_nll, color="#C0392B", linestyle="--", lw=1.4, label=f"Original BF16 ({bf16_nll:.4f})")

    for bar, val in zip(b1, nll_joint):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}",
            ha="center", va="bottom", fontsize=7.5, color="#7E5109",
        )
    for bar, val, tag in zip(b2, nll_frozen, ["84.5%", "95.2%", "Parity"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}\n({tag})",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0E6251",
        )

    # Add concise GSM8K callout box in upper right
    ax2.text(
        0.97, 0.94,
        "GSM8K CoT Rescue:\n"
        "• Pure 2-bit: 4.2% (collapse)\n"
        "• Entropy 2.69 bpw: 29.2%\n"
        "• Pure 4-bit (4.26): 25.0%",
        transform=ax2.transAxes,
        ha="right", va="top", fontsize=7.3, color="#1B2631",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF9E7", ec="#D68910", lw=0.9),
    )

    ax2.set_title("(b) 3-Stage Calibration Ablation (Task A NLL $\\downarrow$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(tiers)
    ax2.set_ylabel("Evaluation NLL (lower is better)")
    ax2.set_ylim(0.70, 1.24)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.36, 0.98), frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(pad=0.9)
    for ext in ("pdf", "png"):
        out = PAPER_DIR / f"fig2_pareto_curves.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"✅ Saved Figure 2 -> {PAPER_DIR / 'fig2_pareto_curves.pdf'}")


def main() -> None:
    os.makedirs(PAPER_DIR, exist_ok=True)
    _setup_style()
    plot_fig1_architecture()
    plot_fig2_pareto_curves()


if __name__ == "__main__":
    main()
