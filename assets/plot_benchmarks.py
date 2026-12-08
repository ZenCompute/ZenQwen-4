#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate RTX 5090 benchmark summary figure for ZenQwen-4 README."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
        }
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(16.6, 5.4), dpi=260, gridspec_kw={"width_ratios": [1.28, 1.12, 0.98]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    C_MARLIN = "#94A3B8"    # slate gray (stock baseline)
    C_CUTLASS = "#F59E0B"   # amber (stock CUTLASS)
    C_QSA = "#60A5FA"       # sky blue (+ ZenQSA)
    C_ZEN_FAST = "#0D9488"  # teal (ZenQwen-4 fast)
    C_ZEN_MAX = "#2563EB"   # vivid royal blue (ZenQwen-4 max)
    C_CORAL = "#EF4444"     # coral red (CUTLASS decode regression)
    C_OTHER = "#E2E8F0"     # soft neutral gray

    # ------------------------------------------------------------------
    # Panel A: End-to-End Prefill Throughput (tok/s) + TTFT & Speedup
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    ctxs = ["8K", "32K", "64K", "128K"]
    lens = np.array([8192, 32768, 65536, 131072], dtype=float)

    ttft_base = np.array([0.416705, 1.682207, 3.410348, 7.017511])
    ttft_qsa = np.array([0.372393, 1.532441, 3.154334, 6.625924])
    ttft_cut = np.array([0.308575, 1.276425, 2.642921, 5.607630])
    ttft_max = np.array([0.289836, 1.196775, 2.467545, 5.256195])

    tps_base = lens / ttft_base / 1000.0
    tps_qsa = lens / ttft_qsa / 1000.0
    tps_cut = lens / ttft_cut / 1000.0
    tps_max = lens / ttft_max / 1000.0

    x = np.arange(len(ctxs))
    w = 0.20
    ax.bar(x - 1.5 * w, tps_base, w, label="Stock SGLang (Marlin)", color=C_MARLIN, zorder=3)
    ax.bar(x - 0.5 * w, tps_qsa, w, label="+ ZenQSA (#55960)", color=C_QSA, zorder=3)
    ax.bar(x + 0.5 * w, tps_cut, w, label="+ QSA + CUTLASS", color=C_CUTLASS, zorder=3)
    bars_max = ax.bar(
        x + 1.5 * w, tps_max, w, label="ZenQwen-4 (max)", color=C_ZEN_MAX, zorder=3
    )

    for i, bar in enumerate(bars_max):
        spd = ttft_base[i] / ttft_max[i]
        ttft_lbl = f"{ttft_max[i]*1000:.0f}ms" if ttft_max[i] < 1.0 else f"{ttft_max[i]:.2f}s"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{spd:.2f}×\n({ttft_lbl})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#1D4ED8",
            linespacing=1.08,
        )

    ax.set_title("Prefill Throughput & TTFT (Higher is Better)", fontsize=11.4, fontweight="bold", pad=10)
    ax.set_ylabel("Prefill Throughput (K tok/s)", fontsize=9.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ctxs, fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 39.5)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=7.8,
        ncol=2,
        loc="upper center",
    )

    # ------------------------------------------------------------------
    # Panel B: End-to-End bs=1 Decode Speed (tok/s)
    # ------------------------------------------------------------------
    ax = axes[1]
    ax.set_facecolor("#FFFFFF")
    dctxs = ["2K", "8K", "32K", "128K"]
    dec_cut = np.array([171.2, 170.0, 168.7, 162.4])
    dec_marlin = np.array([185.2, 185.4, 183.4, 176.2])
    dec_zen = np.array([194.6, 193.8, 193.7, 187.6])

    x2 = np.arange(len(dctxs))
    w2 = 0.25
    b_cut = ax.bar(x2 - w2, dec_cut, w2, label="Stock CUTLASS (-8.7% regr.)", color=C_CORAL, alpha=0.86, zorder=3)
    ax.bar(x2, dec_marlin, w2, label="Stock Marlin (default)", color=C_MARLIN, zorder=3)
    b_zen = ax.bar(x2 + w2, dec_zen, w2, label="ZenQwen-4 (fast, vs CUTLASS %)", color=C_ZEN_FAST, zorder=3)

    for i in range(len(dctxs)):
        gain_cut = (dec_zen[i] / dec_cut[i] - 1.0) * 100.0
        ax.text(
            b_zen[i].get_x() + b_zen[i].get_width() / 2,
            b_zen[i].get_height() + 1.5,
            f"{dec_zen[i]:.1f}\n(+{gain_cut:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0F766E",
            linespacing=1.08,
        )
        ax.text(
            b_cut[i].get_x() + b_cut[i].get_width() / 2,
            b_cut[i].get_height() + 1.3,
            f"{dec_cut[i]:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#B91C1C",
        )

    ax.set_title("bs=1 Decode Speed (Higher is Better)", fontsize=11.4, fontweight="bold", pad=10)
    ax.set_ylabel("Decode Throughput (tok/s)", fontsize=9.8, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(dctxs, fontsize=9.8, fontweight="bold")
    ax.set_ylim(140, 232)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=7.7,
        loc="upper center",
    )

    # ------------------------------------------------------------------
    # Panel C: 32K End-to-End GPU Time Stacked Breakdown (ms, Lower is Better)
    # ------------------------------------------------------------------
    ax = axes[2]
    ax.set_facecolor("#FFFFFF")
    arms = ["Pure\nBaseline", "+ ZenQSA\n(#55960)", "ZenQwen-4\n(QSA+MoE)"]
    moe_ms = np.array([394.5, 394.6, 85.8])
    qsa_ms = np.array([251.8, 98.6, 98.8])
    other_ms = np.array([1017.5, 1019.9, 1005.3])
    totals = moe_ms + qsa_ms + other_ms

    x3 = np.arange(len(arms))
    w3 = 0.52
    ax.bar(x3, other_ms, w3, label="Dense GEMM / GDN / Norms", color=C_OTHER, edgecolor="#CBD5E1", linewidth=0.7, zorder=3)
    ax.bar(x3, qsa_ms, w3, bottom=other_ms, label="QSA Sparse Prefill (2.55×)", color=C_QSA, zorder=3)
    ax.bar(x3, moe_ms, w3, bottom=other_ms + qsa_ms, label="NVFP4 SwiGLU MoE (4.60×)", color=C_ZEN_MAX, zorder=3)

    for i, tot in enumerate(totals):
        extra = f"\n(-{(1 - tot/totals[0])*100:.1f}%)" if i > 0 else ""
        color = "#1D4ED8" if i == 2 else "#334155"
        ax.text(
            x3[i],
            tot + 26,
            f"{tot:.0f} ms{extra}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=color,
            linespacing=1.08,
        )

    # Inside segment labels for MoE & QSA across all 3 bars
    for i, (m, q, o) in enumerate(zip(moe_ms, qsa_ms, other_ms)):
        ax.text(
            x3[i], o + q + m / 2, f"{m:.0f} ms" if m > 150 else f"{m:.0f}",
            ha="center", va="center", fontsize=7.9, color="#FFFFFF", fontweight="bold",
        )
        ax.text(
            x3[i], o + q / 2, f"{q:.0f} ms" if q > 150 else f"{q:.0f}",
            ha="center", va="center", fontsize=7.8, color="#0F172A", fontweight="bold",
        )

    ax.set_title("32K GPU Time Breakdown (Lower is Better)", fontsize=11.4, fontweight="bold", pad=10)
    ax.set_ylabel("Total GPU Kernel Time (ms)", fontsize=9.8, fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(arms, fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 2120)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=7.6,
        loc="upper right",
    )

    fig.suptitle(
        "ZenQwen-4 on Single RTX 5090 (32 GB) — Qwen4-35B-A3B-NVFP4  |  Zero Extra VRAM (23.47 GB)  |  13/13 NIAH  |  94.31% Full GSM8K",
        fontsize=12.1,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])

    out_path = Path(__file__).resolve().parent / "benchmark_rtx5090.png"
    fig.savefig(out_path, dpi=260, facecolor=fig.get_facecolor())
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
