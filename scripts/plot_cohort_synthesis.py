"""Regenerate docs/figures/00_Benchmark_Cohort_Synthesis.png from docs/benchmark_cohort_summary.csv."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    bench = pd.read_csv(root / "docs" / "benchmark_cohort_summary.csv")
    out_path = root / "docs" / "figures" / "00_Benchmark_Cohort_Synthesis.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=300)
    fig.patch.set_facecolor("white")
    rivers = bench["River"].tolist()
    short_names = [r.replace(" ", "\n") for r in rivers]
    reg_colors = {
        "Natural_Reference": "#1b7837",
        "Regulated_FlatFloor": "#2b83ba",
        "Moderately_Altered": "#fdae61",
        "Regulated_Hydropeaked": "#d7191c",
    }
    cols = [reg_colors.get(s, "#4a69bd") for s in bench["Regulation_Status"]]
    x = np.arange(len(rivers))

    ax = axes[0, 0]
    y_ets = bench["ETS_Alpha_GW"].to_numpy(dtype=float)
    err_lo = y_ets - bench["ETS_Boot_BC_CI_5"].to_numpy(dtype=float)
    err_hi = bench["ETS_Boot_BC_CI_95"].to_numpy(dtype=float) - y_ets
    ax.bar(x, y_ets, color=cols, alpha=0.88, edgecolor="#2c3e50", lw=0.8, width=0.56)
    ax.errorbar(x, y_ets, yerr=[err_lo, err_hi], fmt="none", ecolor="#1c2833", elinewidth=1.6, capsize=5, capthick=1.5)
    for xi, val, hl in zip(x, y_ets, bench["ETS_HalfLife_Days"]):
        ax.text(xi, val + err_hi[xi] + 0.0022, f"{val:.4f}/d\n(t½={hl:.1f} d)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(y_ets + err_hi) * 1.24)
    ax.set_xticks(x); ax.set_xticklabels(short_names, fontsize=8.6)
    ax.set_ylabel(r"ETS Groundwater $\alpha_{\mathrm{GW}}$ (day$^{-1}$)", fontsize=9.2)
    ax.set_title("A. Non-Circular ETS α_GW & 90% Cycle-Block BC CI", fontsize=10.2, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[0, 1]
    y_mrc = bench["MRC_Alpha"].to_numpy(dtype=float)
    m_lo = y_mrc - bench["MRC_Boot_BC_CI_5"].to_numpy(dtype=float)
    m_hi = bench["MRC_Boot_BC_CI_95"].to_numpy(dtype=float) - y_mrc
    ax.bar(x, y_mrc, color=cols, alpha=0.88, edgecolor="#2c3e50", lw=0.8, width=0.56)
    ax.errorbar(x, y_mrc, yerr=[m_lo, m_hi], fmt="none", ecolor="#1c2833", elinewidth=1.6, capsize=5, capthick=1.5)
    for xi, val, r2 in zip(x, y_mrc, bench["MRC_R2_Log"]):
        ax.text(xi, val + m_hi[xi] + 0.0006, f"{val:.4f}/d\n(R²={r2:.2f})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(y_mrc + m_hi) * 1.25)
    ax.set_xticks(x); ax.set_xticklabels(short_names, fontsize=8.6)
    ax.set_ylabel(r"Unified Cycle MRC $\alpha$ (day$^{-1}$)", fontsize=9.2)
    ax.set_title("B. Unified Cycle Matching-Strip MRC α & Fit R²", fontsize=10.2, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 0]
    kge = bench["Eckhardt_StrictBF_KGE"].to_numpy(dtype=float)
    bfi = bench["Median_Cycle_BFI_%"].to_numpy(dtype=float)
    w = 0.34
    ax.bar(x - w / 2, kge, width=w, color="#1f4e78", alpha=0.90, edgecolor="#1c2833", lw=0.7, label="Eckhardt Strict-BF KGE (left)")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Strict-Baseflow KGE (Xie et al., 2020)", color="#1f4e78", fontsize=9.2)
    ax.tick_params(axis="y", labelcolor="#1f4e78")
    for xi, v in zip(x - w / 2, kge):
        ax.text(xi, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1f4e78")
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, bfi, width=w, color="#2e8b57", alpha=0.82, edgecolor="#1c2833", lw=0.7, label="Median Cycle BF% (right)")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Median Cycle Baseflow Index (%)", color="#2e8b57", fontsize=9.2)
    ax2.tick_params(axis="y", labelcolor="#2e8b57")
    for xi, v in zip(x + w / 2, bfi):
        ax2.text(xi, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1e6b43")
    ax.set_xticks(x); ax.set_xticklabels(short_names, fontsize=8.6)
    ax.set_title("C. Drought-Safe Eckhardt Accuracy (KGE) & Cycle BF%", fontsize=10.2, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.25)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.8, framealpha=0.94)

    ax = axes[1, 1]
    bn_b = bench["ETS_BN_b"].to_numpy(dtype=float)
    bn_r2 = bench["ETS_BN_R2"].to_numpy(dtype=float)
    good_pct = 100.0 * bench["Cycles_Good"].to_numpy(dtype=float) / bench["Cycles_Total"].to_numpy(dtype=float)
    ax.bar(x, bn_b, color=cols, alpha=0.88, edgecolor="#2c3e50", lw=0.8, width=0.56)
    ax.axhline(1.0, color="#34495e", ls="--", lw=1.2, label="Linear reservoir (b = 1.0)")
    for xi, bv, r2v, gp in zip(x, bn_b, bn_r2, good_pct):
        ax.text(xi, bv + 0.04, f"b={bv:.2f} (R²={r2v:.2f})\nGood cyc: {gp:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, max(bn_b) * 1.28)
    ax.set_xticks(x); ax.set_xticklabels(short_names, fontsize=8.6)
    ax.set_ylabel("Brutsaert–Nieber Exponent b", fontsize=9.2)
    ax.set_title("D. Aquifer Nonlinearity (ETS BN b) & Cycle Fit Quality", fontsize=10.2, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.94)

    reg_handles = [
        Patch(facecolor=reg_colors[k], edgecolor="#2c3e50", label=k.replace("_", " "))
        for k in ("Natural_Reference", "Regulated_FlatFloor", "Moderately_Altered", "Regulated_Hydropeaked")
    ]
    fig.suptitle(
        "Multi-Regime Benchmark Cohort Synthesis (4 Gauging Stations, 31 Years Daily Streamflow Each, n = 170 Cycles)",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    fig.legend(handles=reg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.948), ncol=4, fontsize=8.6, frameon=True, framealpha=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved cohort synthesis figure: {out_path}")


if __name__ == "__main__":
    main()
