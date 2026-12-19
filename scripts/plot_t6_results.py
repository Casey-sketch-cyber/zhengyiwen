"""T6 主分析结果出图脚本（300 DPI，英文论文图规范，零硬编码数字）。

产出四张图（存放于 `reports/figures/`）：
1. `T6_fig_ame_by_slice_clutter.png`（论文图 3 草案）：Model 1 分时间片×拥挤度每秒风险 AME 与 H4 时间进程；
2. `T6_fig_gamm_and_shap.png`（论文图 4 草案）：GAMM 2D 风险曲面（S1/S4）与 OOF LightGBM SHAP 交互验证；
3. `T6_fig_e1_forest_and_two_stage.png`（论文图 5 草案）：E1 四类界面森林图（含 ±0.03 等效带）与图像层两阶段元回归；
4. `T6_fig_h5_and_endogeneity.png`（辅助图）：H5 整图层效应、内生性检验与 E2 扫描路径聚类分布。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito 色盲友好配色
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#666666",
    "dark": "#222222",
}

SLICE_LABELS_DISPLAY = {
    "S1": "S1\n(0.08–0.5s)",
    "S2": "S2\n(0.5–1.0s)",
    "S3": "S3\n(1.0–3.0s)",
    "S4": "S4\n(3.0–7.0s)",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def plot_fig1_ame_and_h4(part1: dict, ame_csv: Path, out_path: Path) -> None:
    """图 3 草案：左图分时间片×拥挤度每秒风险 AME；右图 H4 显著性与元素类型时间进程。"""
    ame_df = pd.read_csv(ame_csv)
    slices = ["S1", "S2", "S3", "S4"]
    x_pos = np.arange(len(slices))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)

    # 左图：AME by slice × clutter (-1, 0, +1 SD)
    ax = axes[0]
    clut_styles = [
        (-1, "Low Clutter (-1 SD)", PALETTE["blue"], "o", -0.10),
        (0, "Mean Clutter (0 SD)", PALETTE["gray"], "s", 0.00),
        (1, "High Clutter (+1 SD)", PALETTE["vermillion"], "^", 0.10),
    ]
    for c_val, label, color, marker, offset in clut_styles:
        sub = ame_df[ame_df["clutter_z"] == c_val].set_index("slice").loc[slices]
        y = sub["ame_per_sec"].to_numpy() * 1000.0  # 以每千元素·秒的首次注视风险变化展示更直观
        lo = (sub["ame_per_sec"] - sub["ci95_low"]).to_numpy() * 1000.0
        hi = (sub["ci95_high"] - sub["ame_per_sec"]).to_numpy() * 1000.0
        ax.errorbar(
            x_pos + offset,
            y,
            yerr=[lo, hi],
            fmt=f"{marker}-",
            color=color,
            capsize=3.5,
            linewidth=1.8,
            markersize=6,
            label=label,
        )
    ax.axhline(0.0, color=PALETTE["dark"], linewidth=0.9, linestyle=":")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([SLICE_LABELS_DISPLAY[s] for s in slices])
    ax.set_ylabel("Salience AME (Δ hazard per 1,000 elem·s per +1 SD)")
    ax.set_title("A. Probability-Scale Salience Effect Across Clutter & Time")
    ax.legend(loc="upper right", fontsize=9)

    # 标注整体交互差（放置于中下方留白区，避免触碰 S1 误差棒底端）
    diff = part1["model1_ame_analytic"]["diff_plus1_minus_minus1"]
    ax.text(
        0.34,
        0.05,
        f"Avg ΔAME (+1 vs -1 SD) = {diff['estimate'] * 1000:+.3f} / 1k·s\n"
        f"(95% CI [{diff['ci95_low'] * 1000:+.3f}, {diff['ci95_high'] * 1000:+.3f}])",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    # 右图：H4（Model 1 cloglog 斜率随时间变化：salience_z 与 text vs non_text）
    ax2 = axes[1]
    sl_eff = part1["model1_slice_effects"]
    sal_est = np.array([sl_eff[s]["salience_z"]["estimate"] for s in slices])
    sal_se = np.array([sl_eff[s]["salience_z"]["se"] for s in slices])
    txt_est = np.array([sl_eff[s]["text_vs_nontext"]["estimate"] for s in slices])
    txt_se = np.array([sl_eff[s]["text_vs_nontext"]["se"] for s in slices])
    int_est = np.array([sl_eff[s]["salience_x_clutter"]["estimate"] for s in slices])
    int_se = np.array([sl_eff[s]["salience_x_clutter"]["se"] for s in slices])

    ax2.errorbar(
        x_pos - 0.08,
        sal_est,
        yerr=1.96 * sal_se,
        fmt="o-",
        color=PALETTE["blue"],
        capsize=3.5,
        linewidth=1.8,
        markersize=6,
        label="Physical Salience (salience_z)",
    )
    ax2.errorbar(
        x_pos + 0.00,
        txt_est,
        yerr=1.96 * txt_se,
        fmt="s--",
        color=PALETTE["green"],
        capsize=3.5,
        linewidth=1.8,
        markersize=6,
        label="Element Type (text vs non_text)",
    )
    ax2.errorbar(
        x_pos + 0.08,
        int_est,
        yerr=1.96 * int_se,
        fmt="^:",
        color=PALETTE["vermillion"],
        capsize=3.5,
        linewidth=1.6,
        markersize=6,
        label="Interaction (salience_z × clutter_z)",
    )
    ax2.axhline(0.0, color=PALETTE["dark"], linewidth=0.9, linestyle=":")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([SLICE_LABELS_DISPLAY[s] for s in slices])
    ax2.set_ylabel("Model 1 Log-Hazard Ratio (cloglog β, 95% CI)")
    ax2.set_title("B. Temporal Dynamics of Bottom-Up & Element-Type Cues (H4)")
    ax2.legend(loc="best", fontsize=8.5)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_gamm_and_shap(
    gamm_grid_csv: Path,
    shap_imp_csv: Path,
    shap_bins_csv: Path,
    lgbm_summary: dict,
    out_path: Path,
) -> None:
    """图 4 草案：上排 GAMM S1 & S4 非线性等高面；下排 OOF LightGBM SHAP 重要性与分箱交互斜率。"""
    gdf = pd.read_csv(gamm_grid_csv)
    imp_df = pd.read_csv(shap_imp_csv).head(10).iloc[::-1]
    bins_df = pd.read_csv(shap_bins_csv)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), constrained_layout=True)

    # 上排：S1 与 S4 的 GAMM 1s 风险等高面（单位：每千元素·秒）
    for col_i, (sl, title_tag) in enumerate(
        [("S1", "A. GAMM Hazard Surface: S1 (0.08–0.5s)"), ("S4", "B. GAMM Hazard Surface: S4 (3.0–7.0s)")]
    ):
        ax = axes[0, col_i]
        sub = gdf[gdf["slice"] == sl]
        piv = sub.pivot(index="clutter_z", columns="salience_z", values="hazard_per_sec") * 1000.0
        X, Y = np.meshgrid(piv.columns.to_numpy(), piv.index.to_numpy())
        Z = piv.to_numpy()
        cf = ax.contourf(X, Y, Z, levels=16, cmap="viridis")
        cs = ax.contour(X, Y, Z, levels=6, colors="white", linewidths=0.7, alpha=0.85)
        ax.clabel(cs, inline=True, fontsize=7.5, fmt="%.1f")
        cbar = fig.colorbar(cf, ax=ax, pad=0.02)
        cbar.set_label("Hazard / 1,000 elem·s", fontsize=8.5)
        ax.set_xlabel("Physical Salience (salience_z, SD)")
        ax.set_ylabel("Visual Clutter (clutter_z, SD)")
        ax.set_title(title_tag)
        ax.grid(False)

    # 左下：OOF LightGBM Top-10 SHAP 特征重要性
    ax_imp = axes[1, 0]
    colors = [
        PALETTE["vermillion"]
        if f in ("salience_z", "clutter_z")
        else PALETTE["blue"]
        for f in imp_df["feature"]
    ]
    ax_imp.barh(imp_df["feature"], imp_df["mean_abs_shap"], color=colors, alpha=0.9)
    ax_imp.set_xlabel("Mean |OOF SHAP| (log-odds)")
    ax_imp.set_title("C. LightGBM Out-of-Fold Feature Importance (5-Fold Image-Grouped CV)")
    ov = lgbm_summary["grouped_cv_5fold"]["overall_oof_metrics"]
    ax_imp.text(
        0.97,
        0.08,
        f"OOF ROC-AUC = {ov['roc_auc']:.4f}\nOOF PR-AUC = {ov['pr_auc']:.4f}",
        transform=ax_imp.transAxes,
        ha="right",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    # 右下：OOF SHAP(salience_z) 斜率随拥挤五分位变化
    ax_bin = axes[1, 1]
    bx = np.arange(len(bins_df))
    ax_bin.plot(
        bx,
        bins_df["salience_shap_slope"],
        marker="o",
        color=PALETTE["vermillion"],
        linewidth=2.0,
        markersize=7,
    )
    ax_bin.fill_between(
        bx,
        0.0,
        bins_df["salience_shap_slope"],
        color=PALETTE["vermillion"],
        alpha=0.12,
    )
    ax_bin.axhline(0.0, color=PALETTE["dark"], linewidth=0.9, linestyle=":")
    ax_bin.set_xticks(bx)
    ax_bin.set_xticklabels(
        [f"{r.clutter_bin}\n({r.clutter_mean:+.2f})" for r in bins_df.itertuples()],
        fontsize=9,
    )
    ax_bin.set_xlabel("Clutter Quintile (Mean clutter_z)")
    ax_bin.set_ylabel("OOF SHAP(salience_z) Slope per +1 SD Salience")
    ax_bin.set_title("D. Salience SHAP Sensitivity Across Clutter Quintiles")

    sh = lgbm_summary["grouped_cv_5fold"]["oof_shap"]
    ols_int = sh["salience_shap_ols_on_sal_clut_inter"]["salience_x_clutter"]
    si_slope = sh["shap_interaction_salience_clutter"].get("slope_on_sal_x_clut_product", float("nan"))
    ax_bin.text(
        0.03,
        0.08,
        f"SHAP OLS sal×clut = {ols_int:+.5f}\n"
        f"Exact TreeSHAP inter slope = {si_slope:+.5f}",
        transform=ax_bin.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_e1_and_two_stage(
    part1: dict,
    part2: dict,
    e1_csv: Path,
    ts_meta_csv: Path,
    ts_slopes_csv: Path,
    out_path: Path,
) -> None:
    """图 5 草案：左图 E1 四类界面 + Model 1/2 森林图（含 ±0.03 等效带）；右图两阶段逐图斜率与元回归。"""
    e1_df = pd.read_csv(e1_csv)
    ts_meta = pd.read_csv(ts_meta_csv)
    ts_img = pd.read_csv(ts_slopes_csv)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), constrained_layout=True)

    # 左图：森林图
    ax = axes[0]
    c5 = part1["model1_c1_c7"]["C5"]
    m2_c5 = part1["model2"]["salience_x_clutter"]

    rows = []
    for r in e1_df.itertuples():
        rows.append(
            {
                "label": f"{r.ui_type.capitalize()} (n={r.n_images} imgs)",
                "est": r.interaction_est,
                "lo95": r.interaction_ci95_low,
                "hi95": r.interaction_ci95_high,
                "lo90": r.interaction_ci90_low,
                "hi90": r.interaction_ci90_high,
                "color": PALETTE["blue"],
                "marker": "o",
            }
        )
    rows.append(
        {
            "label": "Model 1 Pooled (Primary C5)",
            "est": c5["estimate"],
            "lo95": c5["ci95_low"],
            "hi95": c5["ci95_high"],
            "lo90": c5["ci90_low"],
            "hi90": c5["ci90_high"],
            "color": PALETTE["vermillion"],
            "marker": "D",
        }
    )
    rows.append(
        {
            "label": "Model 2 (+ Deep Salience)",
            "est": m2_c5["estimate"],
            "lo95": m2_c5["ci95_low"],
            "hi95": m2_c5["ci95_high"],
            "lo90": m2_c5["ci90_low"],
            "hi90": m2_c5["ci90_high"],
            "color": PALETTE["green"],
            "marker": "s",
        }
    )
    rows = rows[::-1]

    # 等效带 ±0.03（主）与 ±0.05（敏感性）
    ax.axvspan(-0.03, 0.03, color="#E0F2F1", alpha=0.8, label="Primary SESOI (±0.03)")
    ax.axvline(-0.05, color="#999999", linestyle=":", linewidth=0.9)
    ax.axvline(0.05, color="#999999", linestyle=":", linewidth=0.9, label="Sensitivity SESOI (±0.05)")
    ax.axvline(0.0, color=PALETTE["dark"], linestyle="--", linewidth=1.0)

    y_pos = np.arange(len(rows))
    for i, r in enumerate(rows):
        # 95% CI 细线 + 90% CI 粗线
        ax.plot([r["lo95"], r["hi95"]], [i, i], color=r["color"], linewidth=1.5)
        ax.plot([r["lo90"], r["hi90"]], [i, i], color=r["color"], linewidth=3.4, alpha=0.7)
        ax.plot(r["est"], i, marker=r["marker"], color=r["color"], markersize=7.5)
        ax.text(
            r["hi95"] + 0.004,
            i,
            f"{r['est']:+.4f}",
            va="center",
            fontsize=8.5,
            color=PALETTE["dark"],
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.axhline(1.5, color="#BBBBBB", linestyle="-", linewidth=0.8)
    ax.set_xlabel("salience_z × clutter_z Log-Hazard Ratio (90% thick / 95% thin CI)")
    ax.set_title("A. H3 Interaction Across UI Types (E1) & Pooled Models")
    ax.legend(loc="lower left", fontsize=8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")
    # 留出左侧图例与右侧文字边距
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(min(xmin - 0.01, -0.075), xmax + 0.045)

    # 右图：图像层两阶段逐图斜率分箱 + REML 拟合线（全程 0.08–7s）与三窗斜率注释
    ax2 = axes[1]
    # 剔除极端离群显示点（仅限散点视觉裁剪，分箱均值用全部数据）
    q_edges = np.quantile(ts_img["clutter_z"], np.linspace(0, 1, 11))
    ts_img["cbin"] = pd.cut(ts_img["clutter_z"], bins=np.unique(q_edges), include_lowest=True)
    # 逆方差加权分箱均值（与 meta-regression 一致）
    ts_img["w"] = 1.0 / (ts_img["se"] ** 2 + float(part2["two_stage"]["full_0.08_7s"]["tau2"]))
    b_rows = []
    for _, grp in ts_img.groupby("cbin", observed=True):
        w = grp["w"].to_numpy()
        y_m = float(np.sum(w * grp["slope"]) / np.sum(w))
        se_m = float(np.sqrt(1.0 / np.sum(w)))
        b_rows.append((float(grp["clutter_z"].mean()), y_m, se_m))
    bdf = pd.DataFrame(b_rows, columns=["clut", "slope", "se"])

    ax2.scatter(
        ts_img["clutter_z"],
        np.clip(ts_img["slope"], -1.5, 2.0),
        s=7,
        alpha=0.12,
        color=PALETTE["sky"],
        edgecolors="none",
        label="Image-level Firth slopes",
    )
    ax2.errorbar(
        bdf["clut"],
        bdf["slope"],
        yerr=1.96 * bdf["se"],
        fmt="o",
        color=PALETTE["blue"],
        capsize=3,
        markersize=5.5,
        label="REML-weighted decile means (95% CI)",
    )
    full_m = part2["two_stage"]["full_0.08_7s"]
    xs = np.linspace(ts_img["clutter_z"].min(), ts_img["clutter_z"].max(), 100)
    ys = full_m["mean_salience_slope"] + full_m["clutter_meta_slope"] * xs
    ax2.plot(xs, ys, color=PALETTE["vermillion"], linewidth=2.2, label="REML Meta-Regression")
    ax2.axhline(0.0, color=PALETTE["dark"], linewidth=0.9, linestyle=":")
    ax2.set_ylim(-0.6, 1.2)
    ax2.set_xlabel("Image Clutter (clutter_z, SD)")
    ax2.set_ylabel("Within-Image Salience Log-Odds Slope (0.08–7s)")
    ax2.set_title("B. Image-Level Two-Stage Firth + REML Meta-Regression")
    ax2.legend(loc="upper right", fontsize=8)

    lines = ["Meta-Regression Clutter Slope:"]
    for r in ts_meta.itertuples():
        lines.append(
            f"  {r.window}: {r.clutter_slope:+.4f} [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]"
        )
    ax2.text(
        0.03,
        0.05,
        "\n".join(lines),
        transform=ax2.transAxes,
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_h5_and_endogeneity(
    part2: dict,
    endo_csv: Path,
    e2_ui_csv: Path,
    out_path: Path,
) -> None:
    """辅助图：H5 注视熵分界面斜率、内生性检验森林图与 E2 扫描路径聚类界面构成。"""
    endo_df = pd.read_csv(endo_csv)
    e2_ui = pd.read_csv(e2_ui_csv)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), constrained_layout=True)

    # Panel A: H5 Entropy clutter_z slopes by ui_type + pooled C8
    ax0 = axes[0]
    c8 = part2["h5_entropy_c8"]
    ui_slopes = c8.get("clutter_slope_by_ui_type", {})
    labels_h5 = ["Desktop", "Mobile", "Poster", "Web", "Pooled (C8)"]
    keys_h5 = ["desktop", "mobile", "poster", "web"]
    ests_h5 = [ui_slopes[k]["estimate"] for k in keys_h5] + [c8["estimate"]]
    los_h5 = [ui_slopes[k]["ci95_low"] for k in keys_h5] + [c8["ci95_low"]]
    his_h5 = [ui_slopes[k]["ci95_high"] for k in keys_h5] + [c8["ci95_high"]]
    cols_h5 = [PALETTE["blue"]] * 4 + [PALETTE["vermillion"]]

    yp0 = np.arange(len(labels_h5))
    ax0.axvline(0.0, color=PALETTE["dark"], linestyle="--", linewidth=0.9)
    for i in range(len(labels_h5)):
        ax0.plot([los_h5[i], his_h5[i]], [i, i], color=cols_h5[i], linewidth=2.0)
        ax0.plot(ests_h5[i], i, marker="D" if i == 4 else "o", color=cols_h5[i], markersize=6.5)
    ax0.set_yticks(yp0)
    ax0.set_yticklabels(labels_h5)
    ax0.set_xlabel("Δ Fixation Entropy (bits per +1 SD Clutter)")
    ax0.set_title("A. H5 Gaze Entropy vs Clutter (C8)")
    c9 = part2["h5_cox_c9"]
    ax0.text(
        0.04,
        0.05,
        f"H5 Key-Element Cox (C9):\nlog-HR = {c9['estimate']:+.4f} (HR={c9['hazard_ratio']:.3f})\n"
        f"p = {c9['p_value']:.3g}",
        transform=ax0.transAxes,
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    # Panel B: Endogeneity checks forest plot
    ax1 = axes[1]
    label_map = {
        "within_type_text": "Within Text Only",
        "within_type_non_text": "Within Non-Text Only",
        "pure_color_delta_c_abs_z": "Pure Chroma (|ΔC*|)",
        "pure_color_delta_h_z": "Pure Hue (ΔH*)",
    }
    ax1.axvspan(-0.03, 0.03, color="#E0F2F1", alpha=0.8, label="SESOI (±0.03)")
    ax1.axvline(0.0, color=PALETTE["dark"], linestyle="--", linewidth=0.9)
    yp1 = np.arange(len(endo_df))
    for i, r in enumerate(endo_df.itertuples()):
        ax1.plot([r.inter_ci95_low, r.inter_ci95_high], [i, i], color=PALETTE["purple"], linewidth=1.6)
        ax1.plot([r.inter_ci90_low, r.inter_ci90_high], [i, i], color=PALETTE["purple"], linewidth=3.4, alpha=0.7)
        ax1.plot(r.inter_est, i, marker="s", color=PALETTE["purple"], markersize=6.5)
        ax1.text(
            r.inter_ci95_high + 0.004,
            i,
            f"{r.inter_est:+.4f}",
            va="center",
            fontsize=8,
            color=PALETTE["dark"],
        )
    ax1.set_yticks(yp1)
    ax1.set_yticklabels([label_map.get(c, c) for c in endo_df["check"]])
    xmin1, xmax1 = ax1.get_xlim()
    ax1.set_xlim(min(xmin1, -0.038), xmax1 + 0.035)
    ax1.set_xticks([-0.03, 0.00, 0.03, 0.06, 0.09, 0.12, 0.15])
    ax1.set_xlabel("Cue × Clutter Interaction (cloglog β)")
    ax1.set_title("B. Endogeneity & Pure Color Controls")
    ax1.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="#DDDDDD")

    # Panel C: E2 Scanpath cluster composition by ui_type
    ax2 = axes[2]
    ui_col = e2_ui.columns[0]
    cluster_cols = [c for c in e2_ui.columns if c != ui_col]
    bottom = np.zeros(len(e2_ui))
    bar_colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["vermillion"], PALETTE["purple"], PALETTE["sky"]]
    x2 = np.arange(len(e2_ui))
    cluster_label_map = {"0": "Cluster 0 (Focused)", "1": "Cluster 1 (Exploratory)"}
    for ci, c_col in enumerate(cluster_cols):
        vals = e2_ui[c_col].to_numpy(dtype=float) * 100.0
        ax2.bar(
            x2,
            vals,
            bottom=bottom,
            color=bar_colors[ci % len(bar_colors)],
            alpha=0.88,
            label=cluster_label_map.get(str(c_col), f"Cluster {c_col}"),
        )
        bottom += vals
    ax2.set_xticks(x2)
    ax2.set_xticklabels([str(v).capitalize() for v in e2_ui[ui_col]])
    ax2.set_ylabel("Share of Trials (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("C. E2 Scanpath Clusters Across UI Types")
    ax2.legend(loc="upper center", ncol=min(3, len(cluster_cols)), fontsize=8)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 T6 主分析四张论文结果图")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "t6")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--fig-dir", type=Path, default=ROOT / "reports" / "figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    part1 = json.loads((args.out_dir / "t6_r_part1_summary.json").read_text(encoding="utf-8"))
    part2 = json.loads((args.out_dir / "t6_r_part2_summary.json").read_text(encoding="utf-8"))
    lgbm = json.loads((args.out_dir / "t6_lgbm_shap_e2_summary.json").read_text(encoding="utf-8"))

    p1 = args.fig_dir / "T6_fig_ame_by_slice_clutter.png"
    plot_fig1_ame_and_h4(
        part1=part1,
        ame_csv=args.reports_dir / "T6_model1_ame_by_slice_clutter.csv",
        out_path=p1,
    )
    print(f"Saved {p1}")

    p2 = args.fig_dir / "T6_fig_gamm_and_shap.png"
    plot_fig2_gamm_and_shap(
        gamm_grid_csv=args.reports_dir / "T6_gamm_surface_grid.csv",
        shap_imp_csv=args.reports_dir / "T6_shap_importance.csv",
        shap_bins_csv=args.reports_dir / "T6_shap_salience_clutter_bins.csv",
        lgbm_summary=lgbm,
        out_path=p2,
    )
    print(f"Saved {p2}")

    p3 = args.fig_dir / "T6_fig_e1_forest_and_two_stage.png"
    plot_fig3_e1_and_two_stage(
        part1=part1,
        part2=part2,
        e1_csv=args.reports_dir / "T6_e1_by_ui_type.csv",
        ts_meta_csv=args.reports_dir / "T6_two_stage_meta.csv",
        ts_slopes_csv=args.out_dir / "t6_two_stage_full_image_slopes.csv",
        out_path=p3,
    )
    print(f"Saved {p3}")

    p4 = args.fig_dir / "T6_fig_h5_and_endogeneity.png"
    plot_fig4_h5_and_endogeneity(
        part2=part2,
        endo_csv=args.reports_dir / "T6_endogeneity_checks.csv",
        e2_ui_csv=args.reports_dir / "T6_e2_cluster_by_ui_type.csv",
        out_path=p4,
    )
    print(f"Saved {p4}")


if __name__ == "__main__":
    main()
