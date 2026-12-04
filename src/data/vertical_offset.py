"""T1b 垂直偏移诊断核心算法：坐标变换、20 次同类跨图置换零分布、逐人 2 折交叉拟合与预定判定树。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.load_ueyes import (
    SCREEN_HEIGHT_DEFAULT,
    SCREEN_WIDTH_DEFAULT,
    map_screen_to_image_coords,
    points_hit_any_box,
)


def apply_vertical_screen_transform(
    img_y: np.ndarray,
    img_w: int,
    img_h: int,
    dy_screen: float = 0.0,
    scale_y: float = 1.0,
    screen_w: int = SCREEN_WIDTH_DEFAULT,
    screen_h: int = SCREEN_HEIGHT_DEFAULT,
) -> np.ndarray:
    """在显示器屏幕纵坐标尺度（默认 1200 px）施加纵向仿射变换 `y_scr' = scale_y * y_scr + dy_screen`。"""
    screen_ratio = screen_w / screen_h
    image_ratio = img_w / img_h
    if screen_ratio >= image_ratio:
        size_y = float(img_h)
    else:
        size_y = (img_w / screen_w) * screen_h
    pady = (size_y - img_h) / 2.0

    y_arr = np.asarray(img_y, dtype=np.float64)
    screen_y = ((y_arr + pady) / size_y) * screen_h
    screen_y_new = scale_y * screen_y + dy_screen
    return (screen_y_new / screen_h) * size_y - pady


def evaluate_hit_counts(
    records: list[dict[str, Any]],
    dy_screen: float = 0.0,
    scale_y: float = 1.0,
) -> tuple[int, int]:
    """计算一组图像记录在指定屏幕纵向仿射变换下的总命中数与总注视数。"""
    hits = 0
    total = 0
    for rec in records:
        xs = rec["xs"]
        ys = rec["ys"]
        boxes = rec["boxes"]
        if len(xs) == 0 or len(boxes) == 0:
            continue
        ys_t = apply_vertical_screen_transform(
            ys, rec["w"], rec["h"], dy_screen=dy_screen, scale_y=scale_y
        )
        pts = np.column_stack([xs, ys_t])
        hits += int(points_hit_any_box(pts, boxes).sum())
        total += len(xs)
    return hits, total


def _derangement_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    """生成长度 n 且满足 perm[i] != i 的随机错排（n >= 2）。"""
    if n < 2:
        return np.arange(n)
    idx = np.arange(n)
    for _ in range(100):
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return perm
    # 保底循环移位
    return np.roll(idx, 1)


def run_permutation_null_test(
    records_by_cat: dict[str, list[dict[str, Any]]],
    dy_grid: tuple[int, ...] = (-60, -40, -20, -10, 0, 10, 20, 30, 40, 50, 60, 80, 100),
    n_permutations: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """执行 20 次同类跨图随机置换零分布检验，计算净偏移增益 Δ_excess(dy) 与 95% 置换区间。"""
    all_records = [rec for lst in records_by_cat.values() for rec in lst]
    real_curve: dict[int, float] = {}
    for dy in dy_grid:
        h, t = evaluate_hit_counts(all_records, dy_screen=float(dy), scale_y=1.0)
        real_curve[dy] = h / t if t > 0 else 0.0

    rng = np.random.default_rng(seed)
    null_matrix = np.zeros((n_permutations, len(dy_grid)), dtype=np.float64)

    for p_idx in range(n_permutations):
        perm_records: list[dict[str, Any]] = []
        for _cat, recs in sorted(records_by_cat.items()):
            if len(recs) < 2:
                continue
            donors = _derangement_indices(len(recs), rng)
            for recv_i, donor_i in enumerate(donors):
                recv = recs[recv_i]
                donor = recs[int(donor_i)]
                if len(donor["nx"]) == 0 or len(recv["boxes"]) == 0:
                    continue
                mapped = map_screen_to_image_coords(
                    donor["nx"], donor["ny"], recv["w"], recv["h"]
                )
                in_b = np.asarray(mapped["in_bounds"], dtype=bool)
                if not np.any(in_b):
                    continue
                perm_records.append(
                    {
                        "xs": np.asarray(mapped["img_x"], dtype=np.float64)[in_b],
                        "ys": np.asarray(mapped["img_y"], dtype=np.float64)[in_b],
                        "w": recv["w"],
                        "h": recv["h"],
                        "boxes": recv["boxes"],
                    }
                )
        for d_i, dy in enumerate(dy_grid):
            h, t = evaluate_hit_counts(perm_records, dy_screen=float(dy), scale_y=1.0)
            null_matrix[p_idx, d_i] = h / t if t > 0 else 0.0

    rows: list[dict[str, Any]] = []
    zero_idx = list(dy_grid).index(0)
    real_arr = np.array([real_curve[d] for d in dy_grid], dtype=np.float64)
    null_mean = null_matrix.mean(axis=0)
    null_lo = np.percentile(null_matrix, 2.5, axis=0)
    null_hi = np.percentile(null_matrix, 97.5, axis=0)

    excess_mean = real_arr - null_mean
    # 每次置换下净增益相对 0 偏移的差值，用于判断峰值是否显著超出零分布波动
    null_shift_gain = null_matrix - null_matrix[:, [zero_idx]]
    real_shift_gain = real_arr - real_arr[zero_idx]
    excess_gain = real_shift_gain - null_shift_gain.mean(axis=0)
    null_gain_p975 = np.percentile(null_shift_gain, 97.5, axis=0)

    for d_i, dy in enumerate(dy_grid):
        rows.append(
            {
                "dy_screen_px": int(dy),
                "real_hit_rate": float(real_arr[d_i]),
                "null_hit_mean": float(null_mean[d_i]),
                "null_hit_p025": float(null_lo[d_i]),
                "null_hit_p975": float(null_hi[d_i]),
                "excess_hit_rate": float(excess_mean[d_i]),
                "real_gain_vs_zero": float(real_shift_gain[d_i]),
                "null_gain_p975": float(null_gain_p975[d_i]),
                "excess_gain_vs_zero": float(excess_gain[d_i]),
            }
        )

    best_idx = int(np.argmax(excess_mean))
    peak_dy = int(dy_grid[best_idx])
    peak_real_gain = float(real_shift_gain[best_idx])
    peak_null_gain_p975 = float(null_gain_p975[best_idx])
    peak_excess_gain = float(excess_gain[best_idx])

    return {
        "n_permutations": n_permutations,
        "peak_dy_screen_px": peak_dy,
        "peak_excess_hit_rate": float(excess_mean[best_idx]),
        "zero_excess_hit_rate": float(excess_mean[zero_idx]),
        "peak_excess_gain_vs_zero": peak_excess_gain,
        "peak_real_gain_vs_zero": peak_real_gain,
        "peak_null_gain_p975": peak_null_gain_p975,
        "is_real_offset": bool(
            peak_dy >= 20 and peak_real_gain > peak_null_gain_p975 and peak_excess_gain > 0.0
        ),
        "curve": rows,
    }


def compute_top_bottom_oob_asymmetry(
    fix_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> dict[str, Any]:
    """统计全量有效注视在图像上边缘外 (`img_y < 0`) 与下边缘外 (`img_y >= H`) 的不对称性。"""
    img_col = "image_name" if "image_name" in meta_df.columns else "Image Name"
    h_map = dict(zip(meta_df[img_col], meta_df["height"], strict=False))
    img_h = fix_df["image_name"].map(h_map).to_numpy(dtype=np.float64)
    img_y = fix_df["fpogy_px"].to_numpy(dtype=np.float64)
    scr_y = fix_df["fpogy_norm"].to_numpy(dtype=np.float64)

    def _summarize(mask: np.ndarray) -> dict[str, float | int]:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        top_img = int((img_y[mask] < 0.0).sum())
        bot_img = int((img_y[mask] >= img_h[mask]).sum())
        top_scr = int((scr_y[mask] < 0.0).sum())
        bot_scr = int((scr_y[mask] > 1.0).sum())
        return {
            "n": n,
            "img_top_oob_count": top_img,
            "img_bot_oob_count": bot_img,
            "img_top_oob_rate": top_img / n,
            "img_bot_oob_rate": bot_img / n,
            "img_top_to_bot_ratio": (top_img / bot_img) if bot_img > 0 else float("inf"),
            "screen_top_oob_rate": top_scr / n,
            "screen_bot_oob_rate": bot_scr / n,
        }

    out: dict[str, Any] = {"overall": _summarize(np.ones(len(fix_df), dtype=bool)), "by_category": {}}
    for cat in sorted(fix_df["category"].dropna().unique()):
        out["by_category"][str(cat)] = _summarize((fix_df["category"] == cat).to_numpy())
    return out


def decide_vertical_offset_verdict(
    is_real_offset: bool,
    peak_dy_screen_px: int,
    frac_positive_participants: float,
    iqr_screen_px: float,
    global_affine_hit: float,
    per_participant_hit: float,
    affine_tolerance: float = 0.002,
) -> dict[str, Any]:
    """严格按 `docs/reviews/discussion-gate1.md` 结论第 2 条的预定规则作出 T1b 判定。"""
    if not is_real_offset or peak_dy_screen_px < 20:
        return {
            "verdict": "layout_artifact",
            "verdict_cn": "版式伪影",
            "primary_coords": "raw_fpog",
            "primary_tolerance_deg": 0.5,
            "robustness_note": "维持原计划：原始 FPOG 坐标 + 0.5° 主容差（0°、1.0° 稳健性）",
        }

    consistent_direction = frac_positive_participants >= 0.80
    consistent_magnitude = (iqr_screen_px <= 30.0) or (
        global_affine_hit >= per_participant_hit - affine_tolerance
    )
    if consistent_direction and consistent_magnitude:
        return {
            "verdict": "presentation_geometry_error",
            "verdict_cn": "呈现几何误差（人人一致）",
            "primary_coords": "global_affine_corrected_fpog",
            "primary_tolerance_deg": 0.5,
            "robustness_note": "主分析用全局仿射校正 FPOG + 0.5° 容差；原始坐标 + 1.0° 容差及 0°/0.5°/1.0° 三档作稳健性检验",
        }

    return {
        "verdict": "calibration_drift",
        "verdict_cn": "个体校准漂移（因人而异）",
        "primary_coords": "raw_fpog",
        "primary_tolerance_deg": 1.0,
        "robustness_note": "主分析用原始 FPOG 坐标 + 1.0° 容差；逐人交叉拟合漂移校正及 0°/0.5°/1.0° 三档作稳健性检验",
    }
