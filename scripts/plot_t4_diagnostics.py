"""绘制 T4 整图层视觉拥挤度与复杂度诊断四联图（供 reports/T4_image_metrics.md 使用）。"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

UI_ORDER = ["desktop", "mobile", "poster", "web"]
UI_COLORS = {
    "desktop": "#2B6CB0",
    "mobile": "#38A169",
    "poster": "#D69E2E",
    "web": "#C53030",
}


def make_t4_diagnostic_figure(
    clutter_parquet: Path,
    sensitivity_csv: Path,
    out_png: Path,
) -> None:
    df = pd.read_parquet(clutter_parquet)
    sens = pd.read_csv(sensitivity_csv) if sensitivity_csv.exists() else None

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=180)
    fig.subplots_adjust(hspace=0.34, wspace=0.28)

    # Panel A: Feature Congestion across 4 UI types
    ax = axes[0, 0]
    data_fc = [df.loc[df["ui_type"] == u, "feature_congestion"].to_numpy() for u in UI_ORDER]
    bp = ax.boxplot(
        data_fc,
        tick_labels=[u.capitalize() for u in UI_ORDER],
        patch_artist=True,
        widths=0.52,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.35},
        medianprops={"color": "#1A202C", "linewidth": 1.8},
    )
    for patch, u in zip(bp["boxes"], UI_ORDER, strict=True):
        patch.set_facecolor(UI_COLORS[u])
        patch.set_alpha(0.75)
    for i, vals in enumerate(data_fc, start=1):
        med = float(np.median(vals))
        ax.text(i, med + 0.12, f"{med:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("A. Feature Congestion (Primary Clutter) by UI Type")
    ax.set_ylabel("Feature Congestion (Rosenholtz 2007)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Standardized multi-metric profile by UI type
    ax = axes[0, 1]
    z_metrics = [
        ("clutter_z", "Feature Congestion"),
        ("subband_entropy_z", "Subband Entropy"),
        ("edge_density_z", "Edge Density"),
        ("bravo_farid_z", "Bravo-Farid Seg."),
    ]
    x = np.arange(len(UI_ORDER))
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    bar_colors = ["#2B6CB0", "#805AD5", "#DD6B20", "#319795"]
    for (col, label), offset, color in zip(z_metrics, offsets, bar_colors, strict=True):
        means = [float(df.loc[df["ui_type"] == u, col].mean()) for u in UI_ORDER]
        ses = [
            float(df.loc[df["ui_type"] == u, col].std(ddof=1) / np.sqrt(max(int((df["ui_type"] == u).sum()), 1)))
            for u in UI_ORDER
        ]
        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=[1.96 * s for s in ses],
            capsize=2.5,
            label=label,
            color=color,
            alpha=0.85,
        )
    ax.axhline(0.0, color="#4A5568", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([u.capitalize() for u in UI_ORDER])
    ax.set_ylabel("Mean Z-Score (±95% CI)")
    ax.set_title("B. Convergent Clutter Profile Across 4 UI Types (N=1,980)")
    ax.set_ylim(-0.68, 0.62)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Pearson correlation heatmap across 9 core whole-image metrics
    ax = axes[1, 0]
    corr_cols = [
        "feature_congestion",
        "subband_entropy",
        "edge_density",
        "bravo_farid_clutter",
        "colorfulness",
        "whitespace_ratio",
        "jpeg_complexity_ratio",
        "png_complexity_ratio",
        "symmetry_lr",
    ]
    short_labels = ["FC", "SE", "Edge", "BF", "Color", "White", "JPEG", "PNG", "Sym"]
    corr_mat = df[corr_cols].corr(method="pearson").to_numpy()
    im = ax.imshow(corr_mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(short_labels)))
    ax.set_yticklabels(short_labels, fontsize=8.5)
    for i in range(len(short_labels)):
        for j in range(len(short_labels)):
            val = corr_mat[i, j]
            txt_color = "white" if abs(val) > 0.55 else "#1A202C"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=txt_color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_title("C. Whole-Image Clutter & AIM Complexity Correlations")

    # Panel D: Resolution sensitivity scatter (Viewport 960x600 vs Native cap 1280)
    ax = axes[1, 1]
    if sens is not None and len(sens) > 0:
        for u in UI_ORDER:
            sub = sens[sens["ui_type"] == u]
            ax.scatter(
                sub["feature_congestion_vp960"],
                sub["feature_congestion_nat1280"],
                s=28,
                alpha=0.78,
                color=UI_COLORS[u],
                label=u.capitalize(),
            )
        r_p = float(sens["feature_congestion_vp960"].corr(sens["feature_congestion_nat1280"], method="pearson"))
        r_s = float(sens["feature_congestion_vp960"].corr(sens["feature_congestion_nat1280"], method="spearman"))
        lo = float(min(sens["feature_congestion_vp960"].min(), sens["feature_congestion_nat1280"].min())) * 0.95
        hi = float(max(sens["feature_congestion_vp960"].max(), sens["feature_congestion_nat1280"].max())) * 1.05
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#4A5568", linewidth=1.0, label="y = x")
        ax.text(
            0.05,
            0.92,
            f"n = {len(sens)} (25/type)\nPearson r = {r_p:.3f}\nSpearman rho = {r_s:.3f}",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#CBD5E0"},
        )
        ax.set_xlabel("FC at Viewport 960x600 (Primary Visual-Angle Scale)")
        ax.set_ylabel("FC at Native Resolution (Cap max_side=1280)")
        ax.set_title("D. Resolution Sensitivity of Feature Congestion")
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        ax.grid(linestyle="--", alpha=0.35)
    else:
        ax.text(0.5, 0.5, "Sensitivity data unavailable", ha="center", va="center")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"已导出诊断图: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制 T4 整图层拥挤度诊断图")
    parser.add_argument("--clutter-parquet", type=Path, default=Path("data/interim/ueyes_image_clutter.parquet"))
    parser.add_argument("--sensitivity-csv", type=Path, default=Path("reports/T4_resolution_sensitivity.csv"))
    parser.add_argument("--out-png", type=Path, default=Path("reports/figures/T4_image_clutter_distributions.png"))
    args = parser.parse_args()
    make_t4_diagnostic_figure(args.clutter_parquet, args.sensitivity_csv, args.out_png)


if __name__ == "__main__":
    main()
