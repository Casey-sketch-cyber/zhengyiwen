"""绘制 T2 元素层视觉特征质检诊断图、20 元素抽查核验拼图与极端异常值样例图。"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

UI_ORDER = ["desktop", "mobile", "poster", "web"]
UI_COLORS = {
    "desktop": "#2B6CB0",
    "mobile": "#38A169",
    "poster": "#D69E2E",
    "web": "#C53030",
}
TYPE_ORDER = ["text", "non_text", "face"]
TYPE_LABELS = {"text": "Text", "non_text": "Non-Text", "face": "Face"}


def plot_diagnostics(feat_df: pd.DataFrame, out_png: Path) -> None:
    """绘制 T2 特征分布、元素类型对比与相关矩阵四联诊断图。"""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2), dpi=180)
    fig.subplots_adjust(hspace=0.34, wspace=0.28)

    # Panel A: salience_z by UI type
    ax = axes[0, 0]
    data_sal = [feat_df.loc[feat_df["category"] == u, "salience_z"].dropna().to_numpy() for u in UI_ORDER]
    bp = ax.boxplot(
        data_sal,
        tick_labels=[u.capitalize() for u in UI_ORDER],
        patch_artist=True,
        widths=0.5,
        showfliers=False,
        medianprops={"color": "#1A202C", "linewidth": 1.8},
    )
    for patch, u in zip(bp["boxes"], UI_ORDER, strict=True):
        patch.set_facecolor(UI_COLORS[u])
        patch.set_alpha(0.75)
    for i, vals in enumerate(data_sal, start=1):
        med = float(np.median(vals))
        ax.text(i, med + 0.08, f"{med:+.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(0.0, color="#4A5568", linestyle="--", linewidth=0.9)
    ax.set_ylabel("Primary salience_z (4% ring, excl. size)")
    ax.set_title("A. Element Salience Distribution by UI Type (N=103,959)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: delta_e2000_r04 vs lum_rms_r04 by element_type (verifying text contrast behavior)
    ax = axes[0, 1]
    x = np.arange(len(TYPE_ORDER))
    w = 0.34
    de_means = [float(feat_df.loc[feat_df["element_type"] == t, "delta_e2000_r04"].mean()) for t in TYPE_ORDER]
    de_iqr = [
        float(
            np.percentile(feat_df.loc[feat_df["element_type"] == t, "delta_e2000_r04"].dropna(), 75)
            - np.percentile(feat_df.loc[feat_df["element_type"] == t, "delta_e2000_r04"].dropna(), 25)
        )
        / 2.0
        for t in TYPE_ORDER
    ]
    rms_means = [float(feat_df.loc[feat_df["element_type"] == t, "lum_rms_r04"].mean()) for t in TYPE_ORDER]
    rms_iqr = [
        float(
            np.percentile(feat_df.loc[feat_df["element_type"] == t, "lum_rms_r04"].dropna(), 75)
            - np.percentile(feat_df.loc[feat_df["element_type"] == t, "lum_rms_r04"].dropna(), 25)
        )
        / 2.0
        for t in TYPE_ORDER
    ]
    ax.bar(x - w / 2, de_means, width=w, yerr=de_iqr, capsize=3, color="#3182CE", alpha=0.85, label="CIELAB ΔE2000 (4% ring)")
    ax.bar(x + w / 2, rms_means, width=w, yerr=rms_iqr, capsize=3, color="#DD6B20", alpha=0.85, label="Luminance RMS (4% ring)")
    for i in range(len(TYPE_ORDER)):
        ax.text(x[i] - w / 2, de_means[i] + de_iqr[i] + 1.2, f"{de_means[i]:.1f}", ha="center", fontsize=8.5)
        ax.text(x[i] + w / 2, rms_means[i] + rms_iqr[i] + 1.2, f"{rms_means[i]:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{TYPE_LABELS[t]}\n(n={int((feat_df['element_type']==t).sum()):,})" for t in TYPE_ORDER])
    ax.set_ylabel("Mean Contrast Value (±0.5 IQR)")
    ax.set_ylim(0, max(max(de_means) + max(de_iqr), max(rms_means) + max(rms_iqr)) * 1.24)
    ax.set_title("B. Color ΔE2000 vs Luminance RMS by Element Type")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Pearson correlation heatmap across key T2 features
    ax = axes[1, 0]
    corr_cols = [
        "salience_z",
        "delta_e2000_r02",
        "delta_e2000_r04",
        "delta_e2000_r08",
        "delta_c_abs_r04",
        "delta_h_r04",
        "lum_rms_r04",
        "size_log",
        "dist_topleft",
        "reading_rank_norm",
    ]
    short_labels = ["Sal_z", "dE_2%", "dE_4%", "dE_8%", "|dC*|", "dH*", "RMS_4%", "Size", "DistTL", "ReadRk"]
    corr_mat = feat_df[corr_cols].corr(method="pearson").to_numpy()
    im = ax.imshow(corr_mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(short_labels)))
    ax.set_yticklabels(short_labels, fontsize=8.5)
    for i in range(len(short_labels)):
        for j in range(len(short_labels)):
            val = corr_mat[i, j]
            txt_color = "white" if abs(val) > 0.55 else "#1A202C"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color=txt_color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_title("C. T2 Element Feature Correlation Matrix")

    # Panel D: salience_z vs size_log hexbin verifying size independence
    ax = axes[1, 1]
    valid = feat_df[["size_log", "salience_z"]].dropna()
    hb = ax.hexbin(valid["size_log"], valid["salience_z"], gridsize=45, cmap="viridis", mincnt=1, bins="log")
    fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.04, label="log10(count)")
    r_sz = float(valid["size_log"].corr(valid["salience_z"]))
    rho_sz = float(valid["size_log"].corr(valid["salience_z"], method="spearman"))
    ax.text(
        0.05,
        0.93,
        f"Pearson r = {r_sz:+.3f}\nSpearman rho = {rho_sz:+.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#CBD5E0"},
    )
    ax.set_xlabel("size_log = log(element_area / image_area)")
    ax.set_ylabel("salience_z (4% ring)")
    ax.set_title("D. Salience vs Relative Size (Size Excluded from salience_z)")
    ax.grid(linestyle="--", alpha=0.3)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"已导出 T2 诊断图: {out_png}")


def _draw_element_crop(ax: plt.Axes, row: pd.Series, img_root: Path, title_prefix: str) -> None:
    """绘制单个元素的放大裁切框（绿框=元素边界，黄虚线框=4% 外扩环带边界）。"""
    img_path = img_root / str(row["image_name"])
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
    ring_px = max(1, int(round(0.04 * min(h, w))))
    rx1, ry1 = max(0, x1 - ring_px), max(0, y1 - ring_px)
    rx2, ry2 = min(w, x2 + ring_px), min(h, y2 + ring_px)

    pad_x = max(ring_px * 2.2, (x2 - x1) * 0.45, 24.0)
    pad_y = max(ring_px * 2.2, (y2 - y1) * 0.45, 24.0)
    cx1 = max(0, int(round(x1 - pad_x)))
    cy1 = max(0, int(round(y1 - pad_y)))
    cx2 = min(w, int(round(x2 + pad_x)))
    cy2 = min(h, int(round(y2 + pad_y)))
    crop = rgb[cy1:cy2, cx1:cx2]

    ax.imshow(crop)
    ax.add_patch(
        patches.Rectangle(
            (rx1 - cx1, ry1 - cy1),
            rx2 - rx1,
            ry2 - ry1,
            linewidth=1.3,
            edgecolor="#ECC94B",
            facecolor="none",
            linestyle="--",
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (x1 - cx1, y1 - cy1),
            x2 - x1,
            y2 - y1,
            linewidth=1.5,
            edgecolor="#38A169",
            facecolor="none",
        )
    )
    ax.set_title(
        f"{title_prefix} | {row['category']}/{row['element_type']}\n"
        f"dE={row['delta_e2000_r04']:.1f} RMS={row['lum_rms_r04']:.1f} Sal={row['salience_z']:+.2f}",
        fontsize=7.6,
        pad=3,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def plot_sample_20(sample_df: pd.DataFrame, img_root: Path, out_png: Path) -> None:
    """绘制 20 个分层抽查元素的 4×5 可视化核验拼图（供 Claude 关口抽查）。"""
    fig, axes = plt.subplots(4, 5, figsize=(16.5, 13.0), dpi=160)
    fig.suptitle(
        "T2 Gate Audit: 20 Stratified UEyes Elements (Green = Element Box, Dashed Yellow = 4% Ring)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    for idx, ax in enumerate(axes.ravel()):
        if idx < len(sample_df):
            _draw_element_crop(ax, sample_df.iloc[idx], img_root, f"#{idx + 1}")
        else:
            ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"已导出 20 元素抽查拼图: {out_png}")


def plot_outliers(feat_df: pd.DataFrame, img_root: Path, out_png: Path) -> None:
    """绘制最高/最低 salience_z 各 4 个极端样例图（剔除同图重复以便覆盖多样界面）。"""
    valid = feat_df.dropna(subset=["salience_z"]).copy()
    top4 = valid.sort_values("salience_z", ascending=False).drop_duplicates("image_name").head(4)
    bot4 = valid.sort_values("salience_z", ascending=True).drop_duplicates("image_name").head(4)

    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.6), dpi=160)
    fig.suptitle(
        "T2 Extreme Salience Examples (Top Row: Highest salience_z | Bottom Row: Lowest salience_z)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    for j in range(4):
        _draw_element_crop(axes[0, j], top4.iloc[j], img_root, f"High #{j + 1}")
        _draw_element_crop(axes[1, j], bot4.iloc[j], img_root, f"Low #{j + 1}")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"已导出极端异常值样例图: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制 T2 元素层特征质检图与抽查样例图")
    parser.add_argument("--features-parquet", type=Path, default=Path("data/interim/ueyes_element_features.parquet"))
    parser.add_argument("--sample20-csv", type=Path, default=Path("reports/T2_sample_20_elements.csv"))
    parser.add_argument("--img-root", type=Path, default=Path("data/raw/ueyes/UEyes_dataset/images"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    feat_df = pd.read_parquet(args.features_parquet)
    sample_df = pd.read_csv(args.sample20_csv)

    plot_diagnostics(feat_df, args.figures_dir / "T2_feature_qc_diagnostics.png")
    if args.img_root.exists():
        plot_sample_20(sample_df, args.img_root, args.figures_dir / "T2_sample_20_elements.png")
        plot_outliers(feat_df, args.img_root, args.figures_dir / "T2_outlier_examples.png")


if __name__ == "__main__":
    main()
