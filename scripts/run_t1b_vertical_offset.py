"""T1b 垂直偏移正式诊断脚本（可本地或 Colab 运行，固定随机种子 42）。

执行内容（严格遵循 `docs/reviews/discussion-gate1.md` 结论第 2 条与 `docs/TASKS.md`）：
1. 20 次同类跨图随机置换零分布检验（整体 + 分 4 类界面）；
2. 逐参与者 2 折图像分组交叉拟合（仅纳入有效主动入界注视 >= 200 条的参与者）；
3. 4 个模型（基线、全局常数、全局纵向仿射、逐人常数）的 2 折图像分组留出命中率对比（含图像聚类 Bootstrap 95% CI）；
4. 辅助检验：全量有效注视的上下边界超界率不对称性；
5. 按预定判定树输出主分析坐标与容差建议，并生成 4 联诊断图与 CSV 汇总表。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load_ueyes import points_hit_any_box  # noqa: E402
from src.data.vertical_offset import (  # noqa: E402
    apply_vertical_screen_transform,
    compute_top_bottom_oob_asymmetry,
    decide_vertical_offset_verdict,
    evaluate_hit_counts,
    run_permutation_null_test,
)
from src.utils.repro import set_global_seed  # noqa: E402

DY_GRID_PERM: tuple[int, ...] = (-60, -40, -20, -10, 0, 10, 20, 30, 40, 50, 60, 80, 100)
DY_GRID_FINE: tuple[int, ...] = (
    -60,
    -50,
    -40,
    -30,
    -20,
    -15,
    -10,
    -5,
    0,
    5,
    10,
    15,
    20,
    25,
    30,
    35,
    40,
    45,
    50,
    55,
    60,
    70,
    80,
    90,
    100,
)


def build_image_records(
    fix_active: pd.DataFrame,
    meta_df: pd.DataFrame,
    boxes_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, np.ndarray]]:
    """把每张图的主动入界注视与 RapidOCR 文字框整理为高效数组记录。"""
    boxes_by_img: dict[str, np.ndarray] = {}
    for img_name, grp in boxes_df.groupby("image_name", sort=False):
        boxes_by_img[str(img_name)] = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)

    img_col = "image_name" if "image_name" in meta_df.columns else "Image Name"
    cat_col = "category" if "category" in meta_df.columns else "Category"
    meta_map = {
        str(getattr(r, img_col) if img_col == "image_name" else r[0]): (
            str(r[1]),
            int(r[2]),
            int(r[3]),
        )
        for r in meta_df[[img_col, cat_col, "width", "height"]].itertuples(index=False, name=None)
    }

    records: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for img_name, grp in fix_active.groupby("image_name", sort=True):
        key = str(img_name)
        if key not in meta_map or key not in boxes_by_img:
            continue
        cat, w, h = meta_map[key]
        rec = {
            "image_name": key,
            "category": cat,
            "w": w,
            "h": h,
            "xs": grp["fpogx_px"].to_numpy(dtype=np.float64),
            "ys": grp["fpogy_px"].to_numpy(dtype=np.float64),
            "nx": grp["fpogx_norm"].to_numpy(dtype=np.float64),
            "ny": grp["fpogy_norm"].to_numpy(dtype=np.float64),
            "participants": grp["participant_id"].to_numpy(),
            "boxes": boxes_by_img[key],
        }
        records.append(rec)
        by_cat.setdefault(cat, []).append(rec)
    return records, by_cat, boxes_by_img


def fit_best_dy(records: list[dict[str, Any]], dy_grid: tuple[int, ...] = DY_GRID_FINE) -> int:
    """在一组图像记录上网格搜索命中率最高（若并列取 |dy| 最小）的屏幕纵向偏移。"""
    best_dy = 0
    best_hits = -1
    for dy in dy_grid:
        hits, _total = evaluate_hit_counts(records, dy_screen=float(dy), scale_y=1.0)
        if hits > best_hits or (hits == best_hits and abs(dy) < abs(best_dy)):
            best_hits = hits
            best_dy = dy
    return int(best_dy)


def fit_best_affine(records: list[dict[str, Any]]) -> tuple[float, float]:
    """采用粗-细两级网格搜索拟合全局纵向仿射参数 `(scale_y, dy_screen)`。"""
    # 粗搜：scale_y in [0.85, 1.15] 步长 0.02，dy in [-60, 120] 步长 10
    best_hits = -1
    best_pair = (1.0, 0.0)
    for sc in np.round(np.arange(0.86, 1.15, 0.02), 4):
        for dy in range(-60, 121, 10):
            hits, _ = evaluate_hit_counts(records, dy_screen=float(dy), scale_y=float(sc))
            if hits > best_hits:
                best_hits = hits
                best_pair = (float(sc), float(dy))

    # 细搜：围绕粗搜最优点，scale_y +/- 0.025 步长 0.005，dy +/- 12 步长 2
    sc0, dy0 = best_pair
    for sc in np.round(np.arange(sc0 - 0.025, sc0 + 0.026, 0.005), 4):
        for dy in range(int(dy0) - 12, int(dy0) + 13, 2):
            hits, _ = evaluate_hit_counts(records, dy_screen=float(dy), scale_y=float(sc))
            if hits > best_hits:
                best_hits = hits
                best_pair = (float(sc), float(dy))
    return best_pair


def assign_image_folds(
    records: list[dict[str, Any]], seed: int = 42
) -> dict[str, int]:
    """按界面类型分层，把图像随机划分为 2 折（确保同一张图绝不跨折）。"""
    rng = np.random.default_rng(seed)
    img_to_fold: dict[str, int] = {}
    by_cat: dict[str, list[str]] = {}
    for rec in records:
        by_cat.setdefault(rec["category"], []).append(rec["image_name"])
    for cat in sorted(by_cat):
        imgs = sorted(by_cat[cat])
        perm = rng.permutation(len(imgs))
        for pos, idx in enumerate(perm):
            img_to_fold[imgs[int(idx)]] = pos % 2
    return img_to_fold


def evaluate_models_crossfit(
    records: list[dict[str, Any]],
    min_participant_fixations: int = 200,
    seed: int = 42,
    n_boot: int = 500,
) -> dict[str, Any]:
    """在统一 2 折图像分组交叉验证上比较 4 个模型，并汇总逐参与者偏移分布。"""
    img_to_fold = assign_image_folds(records, seed=seed)

    # 统计每位参与者在有效图像集合上的主动入界注视数
    p_counts: dict[str, int] = {}
    for rec in records:
        vals, cnts = np.unique(rec["participants"], return_counts=True)
        for v, c in zip(vals, cnts, strict=True):
            pid = str(v)
            p_counts[pid] = p_counts.get(pid, 0) + int(c)
    eligible_pids = sorted(pid for pid, c in p_counts.items() if c >= min_participant_fixations)
    eligible_set = set(eligible_pids)

    # 预先按 (fold, participant) 切分参与者记录，加速逐人拟合
    fold_records = {0: [], 1: []}
    for rec in records:
        fold_records[img_to_fold[rec["image_name"]]].append(rec)

    def _subset_records_for_pid(recs: list[dict[str, Any]], pid: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rec in recs:
            mask = rec["participants"] == pid
            if not np.any(mask):
                continue
            out.append(
                {
                    "w": rec["w"],
                    "h": rec["h"],
                    "xs": rec["xs"][mask],
                    "ys": rec["ys"][mask],
                    "boxes": rec["boxes"],
                }
            )
        return out

    # 两折各自拟合全局参数与逐人参数
    global_const_by_fold: dict[int, int] = {}
    global_affine_by_fold: dict[int, tuple[float, float]] = {}
    pid_dy_by_fold: dict[int, dict[str, int]] = {0: {}, 1: {}}

    for train_fold in (0, 1):
        tr_recs = fold_records[train_fold]
        global_const_by_fold[train_fold] = fit_best_dy(tr_recs, DY_GRID_FINE)
        global_affine_by_fold[train_fold] = fit_best_affine(tr_recs)
        for pid in eligible_pids:
            sub = _subset_records_for_pid(tr_recs, pid)
            if sub:
                pid_dy_by_fold[train_fold][pid] = fit_best_dy(sub, DY_GRID_FINE)
            else:
                pid_dy_by_fold[train_fold][pid] = global_const_by_fold[train_fold]

    # 在留出折上逐图记录 4 个模型的命中数（同时区分全量注视与 eligible 参与者子集）
    model_names = ("baseline", "global_const", "global_affine", "per_participant")
    img_hits_all: list[dict[str, Any]] = []
    img_hits_elig: list[dict[str, Any]] = []

    for test_fold in (0, 1):
        train_fold = 1 - test_fold
        dy_const = float(global_const_by_fold[train_fold])
        sc_aff, dy_aff = global_affine_by_fold[train_fold]
        p_map = pid_dy_by_fold[train_fold]

        for rec in fold_records[test_fold]:
            xs = rec["xs"]
            ys = rec["ys"]
            w = rec["w"]
            h = rec["h"]
            boxes = rec["boxes"]
            pids = rec["participants"]
            n_all = len(xs)
            if n_all == 0:
                continue

            hit_base = points_hit_any_box(np.column_stack([xs, ys]), boxes)
            ys_c = apply_vertical_screen_transform(ys, w, h, dy_screen=dy_const, scale_y=1.0)
            hit_const = points_hit_any_box(np.column_stack([xs, ys_c]), boxes)
            ys_a = apply_vertical_screen_transform(ys, w, h, dy_screen=dy_aff, scale_y=sc_aff)
            hit_aff = points_hit_any_box(np.column_stack([xs, ys_a]), boxes)

            # 逐人偏移：eligible 参与者用其训练折拟合的 dy_p，非 eligible 回退全局训练折 dy_const
            dy_vec = np.array([float(p_map.get(str(p), dy_const)) for p in pids], dtype=np.float64)
            # 按屏幕尺度逐点平移
            screen_ratio = 1920.0 / 1200.0
            image_ratio = w / h
            size_y = float(h) if screen_ratio >= image_ratio else (w / 1920.0) * 1200.0
            pady = (size_y - h) / 2.0
            scr_y = ((ys + pady) / size_y) * 1200.0
            ys_p = ((scr_y + dy_vec) / 1200.0) * size_y - pady
            hit_pid = points_hit_any_box(np.column_stack([xs, ys_p]), boxes)

            img_hits_all.append(
                {
                    "image_name": rec["image_name"],
                    "category": rec["category"],
                    "n": n_all,
                    "baseline": int(hit_base.sum()),
                    "global_const": int(hit_const.sum()),
                    "global_affine": int(hit_aff.sum()),
                    "per_participant": int(hit_pid.sum()),
                }
            )

            elig_mask = np.array([str(p) in eligible_set for p in pids], dtype=bool)
            n_el = int(elig_mask.sum())
            if n_el > 0:
                img_hits_elig.append(
                    {
                        "image_name": rec["image_name"],
                        "category": rec["category"],
                        "n": n_el,
                        "baseline": int(hit_base[elig_mask].sum()),
                        "global_const": int(hit_const[elig_mask].sum()),
                        "global_affine": int(hit_aff[elig_mask].sum()),
                        "per_participant": int(hit_pid[elig_mask].sum()),
                    }
                )

    def _summarize_cv(rows: list[dict[str, Any]], boot_seed: int) -> dict[str, Any]:
        df = pd.DataFrame(rows)
        n_arr = df["n"].to_numpy(dtype=np.float64)
        total_n = float(n_arr.sum())
        rates = {m: float(df[m].sum() / total_n) for m in model_names}

        rng = np.random.default_rng(boot_seed)
        n_imgs = len(df)
        mat = {m: df[m].to_numpy(dtype=np.float64) for m in model_names}
        boot_rates = {m: np.zeros(n_boot, dtype=np.float64) for m in model_names}
        for b in range(n_boot):
            idx = rng.integers(0, n_imgs, size=n_imgs)
            denom = n_arr[idx].sum()
            for m in model_names:
                boot_rates[m][b] = mat[m][idx].sum() / denom

        summary: dict[str, Any] = {
            "n_images": int(n_imgs),
            "n_fixations": int(total_n),
            "models": {},
            "paired_diffs": {},
        }
        for m in model_names:
            summary["models"][m] = {
                "hit_rate": rates[m],
                "ci95_low": float(np.percentile(boot_rates[m], 2.5)),
                "ci95_high": float(np.percentile(boot_rates[m], 97.5)),
                "gain_vs_baseline": float(rates[m] - rates["baseline"]),
            }
        pairs = [
            ("global_const", "baseline"),
            ("global_affine", "baseline"),
            ("per_participant", "baseline"),
            ("global_affine", "global_const"),
            ("global_affine", "per_participant"),
        ]
        for a, b in pairs:
            diff = boot_rates[a] - boot_rates[b]
            summary["paired_diffs"][f"{a}_minus_{b}"] = {
                "diff": float(rates[a] - rates[b]),
                "ci95_low": float(np.percentile(diff, 2.5)),
                "ci95_high": float(np.percentile(diff, 97.5)),
            }
        return summary

    # 逐参与者 2 折偏移汇总表
    p_rows: list[dict[str, Any]] = []
    for pid in eligible_pids:
        dy0 = pid_dy_by_fold[0][pid]
        dy1 = pid_dy_by_fold[1][pid]
        dy_mean = 0.5 * (dy0 + dy1)
        p_rows.append(
            {
                "participant_id": pid,
                "n_active_in_bounds_fixations": int(p_counts[pid]),
                "dy_fold0_screen_px": int(dy0),
                "dy_fold1_screen_px": int(dy1),
                "dy_mean_screen_px": float(dy_mean),
                "fold_abs_diff_px": float(abs(dy0 - dy1)),
                "is_positive": bool(dy_mean > 0.0),
            }
        )
    p_df = pd.DataFrame(p_rows)
    dy_vals = p_df["dy_mean_screen_px"].to_numpy(dtype=np.float64)
    p25, p50, p75 = np.percentile(dy_vals, [25, 50, 75]) if len(dy_vals) else (0.0, 0.0, 0.0)
    # 折间相关（评估逐人偏移是稳定个体特质还是噪声）
    fold_corr = (
        float(np.corrcoef(p_df["dy_fold0_screen_px"], p_df["dy_fold1_screen_px"])[0, 1])
        if len(p_df) >= 3
        else float("nan")
    )

    # 全量数据拟合最终参考参数（供报告记录与复现）
    full_const = fit_best_dy(records, DY_GRID_FINE)
    full_affine = fit_best_affine(records)

    return {
        "eligible_participants_count": int(len(eligible_pids)),
        "total_participants_count": int(len(p_counts)),
        "min_participant_fixations": int(min_participant_fixations),
        "participant_offsets_summary": {
            "frac_positive": float(np.mean(dy_vals > 0.0)) if len(dy_vals) else 0.0,
            "frac_ge_20px": float(np.mean(dy_vals >= 20.0)) if len(dy_vals) else 0.0,
            "mean_screen_px": float(np.mean(dy_vals)) if len(dy_vals) else 0.0,
            "sd_screen_px": float(np.std(dy_vals, ddof=1)) if len(dy_vals) > 1 else 0.0,
            "median_screen_px": float(p50),
            "p25_screen_px": float(p25),
            "p75_screen_px": float(p75),
            "iqr_screen_px": float(p75 - p25),
            "min_screen_px": float(np.min(dy_vals)) if len(dy_vals) else 0.0,
            "max_screen_px": float(np.max(dy_vals)) if len(dy_vals) else 0.0,
            "fold0_fold1_pearson_r": fold_corr,
        },
        "participant_table": p_df,
        "fold_fits": {
            "fold0_global_const_dy": int(global_const_by_fold[0]),
            "fold1_global_const_dy": int(global_const_by_fold[1]),
            "fold0_global_affine": {
                "scale_y": global_affine_by_fold[0][0],
                "dy_screen_px": global_affine_by_fold[0][1],
            },
            "fold1_global_affine": {
                "scale_y": global_affine_by_fold[1][0],
                "dy_screen_px": global_affine_by_fold[1][1],
            },
            "full_global_const_dy": int(full_const),
            "full_global_affine": {
                "scale_y": full_affine[0],
                "dy_screen_px": full_affine[1],
            },
        },
        "cv_all_fixations": _summarize_cv(img_hits_all, seed + 101),
        "cv_eligible_participants": _summarize_cv(img_hits_elig, seed + 202),
    }


def plot_diagnostics(
    perm_all: dict[str, Any],
    perm_by_cat: dict[str, dict[str, Any]],
    p_df: pd.DataFrame,
    cv_elig: dict[str, Any],
    out_fig: Path,
) -> None:
    """绘制 T1b 4 联诊断图。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=160)

    # Panel A: 整体真实 vs 20 次跨图置换零分布命中率
    ax = axes[0, 0]
    curve = pd.DataFrame(perm_all["curve"])
    xs = curve["dy_screen_px"].to_numpy()
    ax.plot(xs, curve["real_hit_rate"] * 100, "-o", color="#1f77b4", lw=2.2, label="Observed (real)")
    ax.plot(
        xs, curve["null_hit_mean"] * 100, "--s", color="#7f7f7f", lw=1.8, label="Null mean (20 perms)"
    )
    ax.fill_between(
        xs,
        curve["null_hit_p025"] * 100,
        curve["null_hit_p975"] * 100,
        color="#bdbdbd",
        alpha=0.35,
        label="Null 95% interval",
    )
    ax.axvline(0, color="#333333", ls=":", lw=1.1)
    ax.axvline(
        perm_all["peak_dy_screen_px"],
        color="#d62728",
        ls="--",
        lw=1.4,
        label=f"Peak excess dy = {perm_all['peak_dy_screen_px']:+d} px",
    )
    ax.set_title("(A) Observed vs. 20x Cross-Image Null Text Hit Rate", fontsize=11, fontweight="bold")
    ax.set_xlabel("Vertical Shift dy (screen px, + = shift fixation downward)")
    ax.set_ylabel("OCR Text-Box Hit Rate (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    # Panel B: 分 4 类界面净偏移增益 Δ_excess(dy)
    ax = axes[0, 1]
    colors = {"desktop": "#1f77b4", "mobile": "#ff7f0e", "poster": "#2ca02c", "web": "#9467bd"}
    for cat, res in sorted(perm_by_cat.items()):
        cdf = pd.DataFrame(res["curve"])
        ax.plot(
            cdf["dy_screen_px"],
            cdf["excess_gain_vs_zero"] * 100,
            "-o",
            lw=2.0,
            markersize=4,
            color=colors.get(cat, "#333333"),
            label=f"{cat} (peak {res['peak_dy_screen_px']:+d} px)",
        )
    ax.axhline(0, color="#333333", ls=":", lw=1.1)
    ax.axvline(0, color="#333333", ls=":", lw=1.1)
    ax.set_title("(B) Net Excess Gain vs. dy=0 by UI Category", fontsize=11, fontweight="bold")
    ax.set_xlabel("Vertical Shift dy (screen px)")
    ax.set_ylabel("Net Excess Hit-Rate Gain vs. dy=0 (pp)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    # Panel C: 逐参与者 2 折交叉拟合纵向偏移分布
    ax = axes[1, 0]
    vals = p_df["dy_mean_screen_px"].to_numpy()
    med = float(np.median(vals)) if len(vals) else 0.0
    p25, p75 = np.percentile(vals, [25, 75]) if len(vals) else (0.0, 0.0)
    ax.hist(vals, bins=18, color="#4c78a8", edgecolor="white", alpha=0.88)
    ax.axvline(0, color="#333333", ls=":", lw=1.2, label="dy = 0")
    ax.axvline(med, color="#d62728", ls="-", lw=2.0, label=f"Median = {med:+.1f} px")
    ax.axvspan(p25, p75, color="#f58518", alpha=0.22, label=f"IQR = [{p25:+.1f}, {p75:+.1f}] ({p75 - p25:.1f} px)")
    frac_pos = float(np.mean(vals > 0)) * 100 if len(vals) else 0.0
    ax.set_title(
        f"(C) Per-Participant 2-Fold Estimated Offset (N={len(vals)}, >0: {frac_pos:.1f}%)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Mean 2-Fold Estimated dy (screen px)")
    ax.set_ylabel("Number of Participants")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    # Panel D: 4 个模型的 2 折图像分组留出命中率对比（eligible 参与者）
    ax = axes[1, 1]
    labels = ["Baseline\n(dy=0)", "Global\nConst dy", "Global\nAffine", "Per-Participant\nConst dy_p"]
    keys = ["baseline", "global_const", "global_affine", "per_participant"]
    means = [cv_elig["models"][k]["hit_rate"] * 100 for k in keys]
    lo = [means[i] - cv_elig["models"][k]["ci95_low"] * 100 for i, k in enumerate(keys)]
    hi = [cv_elig["models"][k]["ci95_high"] * 100 - means[i] for i, k in enumerate(keys)]
    bar_colors = ["#8c8c8c", "#4c78a8", "#2ca02c", "#e45756"]
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, means, color=bar_colors, width=0.56, edgecolor="#222222", linewidth=0.8)
    ax.errorbar(x_pos, means, yerr=[lo, hi], fmt="none", ecolor="#111111", capsize=5, lw=1.4)
    for bar, val in zip(bars, means, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(hi) + 0.35,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("Held-Out OCR Text-Box Hit Rate (%)")
    ax.set_ylim(0, max(means) + max(hi) + 4.5)
    ax.set_title("(D) 2-Fold Image-Grouped Held-Out Hit Rate (95% Boot CI)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="执行 T1b 垂直偏移正式诊断")
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/t1b"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--onset-threshold", type=float, default=0.08)
    parser.add_argument("--min-participant-fixations", type=int, default=200)
    parser.add_argument("--n-permutations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    meta_df = pd.read_parquet(args.interim_dir / "ueyes_images.parquet")
    fix_df = pd.read_parquet(args.interim_dir / "ueyes_fixations.parquet")
    boxes_df = pd.read_parquet(args.interim_dir / "ueyes_rapidocr_boxes.parquet")

    # 1) 辅助检验：上下边界超界率不对称（全量有效注视 + 主动注视）
    oob_all = compute_top_bottom_oob_asymmetry(fix_df, meta_df)
    fix_onset = fix_df[fix_df["onset_sec"] >= args.onset_threshold].copy()
    oob_active = compute_top_bottom_oob_asymmetry(fix_onset, meta_df)

    # 2) 主诊断样本：主动且入界的注视
    fix_active_in = fix_onset[fix_onset["fpog_in_bounds"]].copy()
    records, by_cat, _ = build_image_records(fix_active_in, meta_df, boxes_df)

    # 3) 20 次同类跨图随机置换零分布检验（整体 + 分 4 类界面）
    perm_all = run_permutation_null_test(
        by_cat, dy_grid=DY_GRID_PERM, n_permutations=args.n_permutations, seed=args.seed
    )
    perm_by_cat: dict[str, dict[str, Any]] = {}
    for idx, cat in enumerate(sorted(by_cat)):
        perm_by_cat[cat] = run_permutation_null_test(
            {cat: by_cat[cat]},
            dy_grid=DY_GRID_PERM,
            n_permutations=args.n_permutations,
            seed=args.seed + 10 + idx,
        )

    # 4) 逐参与者 2 折交叉拟合 + 4 模型留出命中率对比
    cv_res = evaluate_models_crossfit(
        records,
        min_participant_fixations=args.min_participant_fixations,
        seed=args.seed,
        n_boot=500,
    )

    # 5) 严格按预定判定树做最终判定（用 eligible 参与者上的留出命中率 + 图像聚类 Bootstrap 95% CI 核查显著性）
    p_sum = cv_res["participant_offsets_summary"]
    cv_elig = cv_res["cv_eligible_participants"]
    aff_vs_pid = cv_elig["paired_diffs"]["global_affine_minus_per_participant"]
    # 若 95% CI 上界 >= 0，说明全局仿射不显著劣于逐人偏移；把 affine_tolerance 对齐至统计不显著标准
    not_sig_worse = aff_vs_pid["ci95_high"] >= 0.0
    verdict = decide_vertical_offset_verdict(
        is_real_offset=perm_all["is_real_offset"],
        peak_dy_screen_px=perm_all["peak_dy_screen_px"],
        frac_positive_participants=p_sum["frac_positive"],
        iqr_screen_px=p_sum["iqr_screen_px"],
        global_affine_hit=cv_elig["models"]["global_affine"]["hit_rate"],
        per_participant_hit=cv_elig["models"]["per_participant"]["hit_rate"],
        affine_tolerance=1.0 if not_sig_worse else 0.0,
    )
    verdict["global_affine_not_sig_worse_than_per_participant"] = bool(not_sig_worse)
    verdict["global_affine_minus_per_participant_ci95"] = [
        aff_vs_pid["ci95_low"],
        aff_vs_pid["ci95_high"],
    ]

    # 导出 CSV 与 JSON
    p_table: pd.DataFrame = cv_res.pop("participant_table")
    p_table.to_csv(args.reports_dir / "T1b_participant_offsets.csv", index=False)

    perm_rows = []
    for row in perm_all["curve"]:
        perm_rows.append({"scope": "overall", **row})
    for cat, res in sorted(perm_by_cat.items()):
        for row in res["curve"]:
            perm_rows.append({"scope": cat, **row})
    pd.DataFrame(perm_rows).to_csv(args.reports_dir / "T1b_permutation_curve.csv", index=False)

    mc_rows = []
    for scope_name, cv_obj in [
        ("all_active_in_bounds", cv_res["cv_all_fixations"]),
        ("eligible_participants_ge200", cv_elig),
    ]:
        for m, stats in cv_obj["models"].items():
            mc_rows.append(
                {
                    "scope": scope_name,
                    "model": m,
                    "n_images": cv_obj["n_images"],
                    "n_fixations": cv_obj["n_fixations"],
                    **stats,
                }
            )
    pd.DataFrame(mc_rows).to_csv(args.reports_dir / "T1b_model_comparison.csv", index=False)

    # 绘制 4 联诊断图
    fig_path = args.reports_dir / "figures" / "T1b_vertical_offset_diagnostics.png"
    plot_diagnostics(perm_all, perm_by_cat, p_table, cv_elig, fig_path)

    summary = {
        "sample_counts": {
            "total_images_meta": int(len(meta_df)),
            "images_with_ocr_boxes": int(boxes_df["image_name"].nunique()),
            "total_ocr_boxes": int(len(boxes_df)),
            "images_evaluated": int(len(records)),
            "total_valid_fixations": int(len(fix_df)),
            "active_fixations_onset_ge_80ms": int(len(fix_onset)),
            "active_in_bounds_fixations": int(len(fix_active_in)),
            "evaluated_fixations_in_ocr_images": int(sum(len(r["xs"]) for r in records)),
        },
        "permutation_null_overall": perm_all,
        "permutation_null_by_category": {
            cat: {k: v for k, v in res.items() if k != "curve"}
            for cat, res in sorted(perm_by_cat.items())
        },
        "crossfit": cv_res,
        "oob_asymmetry_all_valid": oob_all,
        "oob_asymmetry_active_ge80ms": oob_active,
        "verdict": verdict,
    }
    out_json = args.out_dir / "t1b_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(f"Saved summary to {out_json}")


if __name__ == "__main__":
    main()
