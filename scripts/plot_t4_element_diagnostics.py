"""绘制 T4 扩展阶段四联诊断图（Octave 原版核对误差、全变量 VIF、最终变量 3×2 重估森林图、DeepGaze IIE 元素分布）。"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_t4_element_figure(
    octave_csv: Path,
    vif_csv: Path,
    reest_csv: Path,
    elem_t4_parquet: Path,
    t2_parquet: Path,
    out_png: Path,
) -> None:
    oct_df = pd.read_csv(octave_csv)
    vif_df = pd.read_csv(vif_csv)
    reest_df = pd.read_csv(reest_csv)
    elem_t4 = pd.read_parquet(elem_t4_parquet)
    t2_df = pd.read_parquet(t2_parquet, columns=["image_name", "element_id", "element_type", "salience_z"])
    merged = elem_t4.merge(t2_df, on=["image_name", "element_id"], how="inner")

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.6), dpi=180)
    fig.subplots_adjust(hspace=0.36, wspace=0.30)

    # Panel A: GNU Octave original MATLAB (2007) vs Python port relative error (%)
    ax = axes[0, 0]
    x = np.arange(len(oct_df))
    w = 0.36
    fc_err = oct_df["fc_rel_err_vs_matlab_pct"].to_numpy()
    se_err = oct_df["se_rel_err_vs_matlab_pct"].to_numpy()
    ax.bar(x - w / 2, fc_err, width=w, color="#2B6CB0", alpha=0.88, label="Feature Congestion (%)")
    ax.bar(x + w / 2, se_err, width=w, color="#38A169", alpha=0.88, label="Subband Entropy (%)")
    ax.axhline(5.0, color="#C53030", linestyle="--", linewidth=1.3, label="5% Acceptance Threshold")
    for i in range(len(oct_df)):
        ax.text(x[i] - w / 2, fc_err[i] + 0.12, f"{fc_err[i]:.2f}%", ha="center", fontsize=7.5)
        ax.text(x[i] + w / 2, se_err[i] + 0.12, f"{se_err[i]:.2f}%", ha="center", fontsize=7.5)
    short_names = [
        n.replace("rosenholtz_", "ref_").replace(".jpg", "").replace(".png", "") for n in oct_df["image"]
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 6.8)
    ax.set_ylabel("Relative Error vs Original MATLAB (%)")
    ax.set_title("A. GNU Octave Original Rosenholtz (2007) MATLAB Check")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right", ncol=1)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Full-variable VIF for Model 2 (+ ring_clutter_z + deep_saliency_z)
    ax = axes[0, 1]
    v_m2 = vif_df[vif_df["model_set"] == "M2_plus_deep_saliency"].sort_values("vif", ascending=True)
    y = np.arange(len(v_m2))
    colors = ["#2B6CB0" if v < 5.0 else "#C53030" for v in v_m2["vif"]]
    ax.barh(y, v_m2["vif"].to_numpy(), color=colors, alpha=0.85, height=0.62)
    ax.axvline(5.0, color="#C53030", linestyle="--", linewidth=1.3, label="VIF = 5 Threshold")
    for i, v in enumerate(v_m2["vif"].to_numpy()):
        ax.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=8.2)
    ax.set_yticks(y)
    ax.set_yticklabels(v_m2["feature"].tolist(), fontsize=8.5)
    ax.set_xlim(0, max(5.6, float(v_m2["vif"].max()) * 1.18))
    ax.set_xlabel("Variance Inflation Factor (VIF, N=103,959)")
    ax.set_title("B. Full-Variable VIF Check (Model 2 incl. Ring Clutter & DeepGaze)")
    ax.legend(frameon=False, fontsize=8.2, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel C: Final T2/T4 3x2 Selection Function Re-estimation Forest Plot (Candidate A & B)
    ax = axes[1, 0]
    comb = reest_df[reest_df["subset"] == "combined"].copy()
    if "salience_spec" in comb.columns:
        comb = comb[comb["salience_spec"] == "salience_z"].copy()
    specs = [
        ("std3", "IoU>=0.5", "std3 | IoU>=0.5 (Primary)"),
        ("std3", "IoU>=0.3", "std3 | IoU>=0.3"),
        ("std3", "Cov>=80%", "std3 | Cov>=80%"),
        ("nostd", "IoU>=0.5", "nostd | IoU>=0.5"),
        ("nostd", "IoU>=0.3", "nostd | IoU>=0.3"),
        ("nostd", "Cov>=80%", "nostd | Cov>=80%"),
    ]
    y_pos = np.arange(len(specs))[::-1]
    for idx, (fk, ml, _) in enumerate(specs):
        row_a = comb[(comb["filter"] == fk) & (comb["match_label"] == ml) & (comb["candidate"] == "Candidate_A")].iloc[0]
        row_b = comb[(comb["filter"] == fk) & (comb["match_label"] == ml) & (comb["candidate"] == "Candidate_B")].iloc[0]
        ya = y_pos[idx] + 0.14
        yb = y_pos[idx] - 0.14
        ax.errorbar(
            row_a["beta_sal_x_clutter"],
            ya,
            xerr=[[row_a["beta_sal_x_clutter"] - row_a["ci95_low"]], [row_a["ci95_high"] - row_a["beta_sal_x_clutter"]]],
            fmt="o",
            color="#2B6CB0",
            capsize=3,
            markersize=5.5,
            label="Candidate A (Primary)" if idx == 0 else None,
        )
        ax.errorbar(
            row_b["beta_sal_x_clutter"],
            yb,
            xerr=[[row_b["beta_sal_x_clutter"] - row_b["ci95_low"]], [row_b["ci95_high"] - row_b["beta_sal_x_clutter"]]],
            fmt="s",
            color="#DD6B20",
            capsize=3,
            markersize=5.0,
            label="Candidate B" if idx == 0 else None,
        )
    ax.axvline(0.0, color="#1A202C", linestyle="--", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[2] for s in specs], fontsize=8.5)
    ax.set_xlabel("Final T2/T4 Selection Interaction β_sal×clutter (95% Cluster CI)")
    ax.set_title("C. Final-Variable 3×2 Selection Function Re-estimation (2,284 Images)")
    ax.legend(frameon=False, fontsize=8.2, loc="lower left")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel D: DeepGaze IIE Relative Density by Element Type (Face vs Text vs Non-Text)
    ax = axes[1, 1]
    etypes = ["face", "text", "non_text"]
    elabels = ["Face", "Text", "Non-Text"]
    ecols = ["#D69E2E", "#2B6CB0", "#38A169"]
    data_dg = [merged.loc[merged["element_type"] == t, "deep_saliency_log_mean"].dropna().to_numpy() for t in etypes]
    bp = ax.boxplot(
        data_dg,
        tick_labels=[f"{lbl}\n(n={len(d):,})" for lbl, d in zip(elabels, data_dg, strict=True)],
        patch_artist=True,
        widths=0.48,
        showfliers=False,
        medianprops={"color": "#1A202C", "linewidth": 1.8},
    )
    for patch, col in zip(bp["boxes"], ecols, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for i, d in enumerate(data_dg, start=1):
        med = float(np.median(d))
        ax.text(i, med + 0.12, f"{med:+.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(0.0, color="#4A5568", linestyle="--", linewidth=0.9)
    r_sal = float(merged["salience_z"].corr(merged["deep_saliency_log_z"]))
    ax.text(
        0.04,
        0.94,
        f"Corr(salience_z, deep_sal_log_z) = {r_sal:+.3f}\n(0 = Uniform Random Baseline)",
        transform=ax.transAxes,
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#CBD5E0"},
    )
    ax.set_ylabel("DeepGaze IIE Mean Log Relative Density")
    ax.set_title("D. DeepGaze IIE Element Saliency by Element Type (N=103,959)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"已导出 T4 扩展诊断图: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制 T4 扩展阶段四联诊断图")
    parser.add_argument("--octave-csv", type=Path, default=Path("reports/T4_octave_matlab_check.csv"))
    parser.add_argument("--vif-csv", type=Path, default=Path("reports/T4_full_vif.csv"))
    parser.add_argument("--reest-csv", type=Path, default=Path("reports/T4_selection_reestimation_3x2.csv"))
    parser.add_argument("--elem-t4-parquet", type=Path, default=Path("data/interim/ueyes_element_clutter_saliency.parquet"))
    parser.add_argument("--t2-parquet", type=Path, default=Path("data/interim/ueyes_element_features.parquet"))
    parser.add_argument("--out-png", type=Path, default=Path("reports/figures/T4_element_clutter_and_reestimation.png"))
    args = parser.parse_args()
    make_t4_element_figure(
        args.octave_csv,
        args.vif_csv,
        args.reest_csv,
        args.elem_t4_parquet,
        args.t2_parquet,
        args.out_png,
    )


if __name__ == "__main__":
    main()
