"""T6 预注册主分析数据表构建模块（严格遵循 `docs/PREREGISTRATION.md` `prereg-v1`）。

实现功能：
1. 全局纵向仿射坐标校正（`y' = 0.970*y + 66.0`）与 UEyes 屏幕/图像互逆映射；
2. 试次有效界内注视时长过滤（`< 2.0 s` 剔除）与三级回退试次起点估计；
3. 保留元素过滤（`area_ratio ∈ [0.0005, 0.50]`）、`< 3` 元素图像排除与叶节点重算；
4. 单一注视归属（0.5° 视角容差、叶节点优先、最小边界距离、最小中心距离破平局）；
5. 构建四张主分析表与 E2 扫描路径表：
   - `analysis_table.parquet`（元素 × 观看者 × 互斥时间片离散时间风险表，S1 有效时长 0.42 s）
   - `t6_two_stage_element_trials.parquet`（0.08–0.5 / 0.08–1 / 0.08–7 s 累积窗口元素×观看者表）
   - `t6_h5_trial_entropy.parquet`（全 1,980 图有效试次 2°×2° 网格香农熵表）
   - `t6_h5_key_element_cox.parquet`（关键标题元素首次注视时间右删失表）
   - `t6_scanpath_features.parquet`（E2 扫描路径时空特征表）
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.load_ueyes import (
    SCREEN_HEIGHT_DEFAULT,
    SCREEN_WIDTH_DEFAULT,
    assign_time_slice,
    compute_box_nesting_and_overlap,
    map_screen_to_image_coords,
)
from src.data.segmentation import image_tolerance_px_from_deg, screen_deg_to_px
from src.features.element_features import compute_reading_order_ranks

# 预注册 prereg-v1 冻结常量
AFFINE_SCALE_Y: float = 0.970
AFFINE_DY_SCREEN_PX: float = 66.0
MIN_ONSET_SEC: float = 0.080
MAX_ONSET_SEC: float = 7.000
MIN_TRIAL_VALID_DUR_SEC: float = 2.000
MIN_ELEMENT_AREA_RATIO: float = 0.0005
MAX_ELEMENT_AREA_RATIO: float = 0.50
MIN_ELEMENTS_PER_IMAGE: int = 3
PRIMARY_TOLERANCE_DEG: float = 0.5

SLICE_LABELS: tuple[str, ...] = ("S1", "S2", "S3", "S4")
SLICE_EDGES_SEC: tuple[float, ...] = (0.080, 0.500, 1.000, 3.000, 7.000)
SLICE_EFF_DURATIONS: dict[str, float] = {
    "S1": 0.42,
    "S2": 0.50,
    "S3": 2.00,
    "S4": 4.00,
}


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制校验和。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zscore_array(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    """计算样本标准差（ddof=0）标准化数组，返回 `(z, mean, sd)`。"""
    arr = np.asarray(values, dtype=np.float64)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=0))
    if sd <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64), mu, sd
    return (arr - mu) / sd, mu, sd


def apply_global_affine_screen_y(
    norm_y: np.ndarray,
    scale_y: float = AFFINE_SCALE_Y,
    dy_screen: float = AFFINE_DY_SCREEN_PX,
    screen_h: int = SCREEN_HEIGHT_DEFAULT,
) -> np.ndarray:
    """对显示器归一化纵坐标施加 T1b 冻结的全局纵向仿射校正 `y' = scale_y * y + dy_screen`。"""
    ny = np.asarray(norm_y, dtype=np.float64)
    y_scr = ny * float(screen_h)
    y_scr_corr = scale_y * y_scr + dy_screen
    return y_scr_corr / float(screen_h)


def compute_display_geometry(
    img_w: int,
    img_h: int,
    screen_w: int = SCREEN_WIDTH_DEFAULT,
    screen_h: int = SCREEN_HEIGHT_DEFAULT,
) -> dict[str, float]:
    """计算图像在 1920×1200 显示器上的等比呈现矩形参数与显示面积（平方度）。"""
    screen_ratio = screen_w / screen_h
    image_ratio = img_w / img_h
    if screen_ratio >= image_ratio:
        scale = screen_h / float(img_h)
        disp_w = float(img_w) * scale
        disp_h = float(screen_h)
    else:
        scale = screen_w / float(img_w)
        disp_w = float(screen_w)
        disp_h = float(img_h) * scale
    disp_x0 = (float(screen_w) - disp_w) * 0.5
    disp_y0 = (float(screen_h) - disp_h) * 0.5
    px_per_deg = screen_deg_to_px(1.0, screen_w=screen_w)
    disp_area_deg2 = (disp_w / px_per_deg) * (disp_h / px_per_deg)
    return {
        "scale": float(scale),
        "disp_x0": float(disp_x0),
        "disp_y0": float(disp_y0),
        "disp_w": float(disp_w),
        "disp_h": float(disp_h),
        "disp_area_px2": float(disp_w * disp_h),
        "disp_area_deg2": float(disp_area_deg2),
        "px_per_deg": float(px_per_deg),
    }


def image_xy_to_screen_xy(
    img_x: np.ndarray,
    img_y: np.ndarray,
    img_w: int,
    img_h: int,
    screen_w: int = SCREEN_WIDTH_DEFAULT,
    screen_h: int = SCREEN_HEIGHT_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """将截图像素坐标精确逆映射到 UEyes 1920×1200 显示器像素坐标。"""
    geom = compute_display_geometry(img_w, img_h, screen_w=screen_w, screen_h=screen_h)
    sx = geom["disp_x0"] + np.asarray(img_x, dtype=np.float64) * geom["scale"]
    sy = geom["disp_y0"] + np.asarray(img_y, dtype=np.float64) * geom["scale"]
    return sx, sy


def attribute_points_to_elements(
    pts_xy: np.ndarray,
    boxes_xyxy: np.ndarray,
    is_leaf: np.ndarray,
    tol_px: float,
) -> np.ndarray:
    """按预注册 §1.4 规则将每个注视点单一归属给最多一个保留元素，返回 0-based 元素索引（无命中为 -1）。

    规则：
    1. 候选：点到框欧氏距离 <= tol_px（框内距离为 0）；
    2. 候选中只要存在叶节点，就仅在叶节点中选取；
    3. 选边界距离最小者；距离相同时选框中心距注视点最近者；仍相同取索引小者。
    """
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    leaf = np.asarray(is_leaf, dtype=bool).reshape(-1)
    n_pts = len(pts)
    n_boxes = len(boxes)
    if n_pts == 0 or n_boxes == 0:
        return np.full(n_pts, -1, dtype=np.int64)

    px = pts[:, None, 0]
    py = pts[:, None, 1]
    dx = np.maximum(np.maximum(boxes[None, :, 0] - px, 0.0), px - boxes[None, :, 2])
    dy = np.maximum(np.maximum(boxes[None, :, 1] - py, 0.0), py - boxes[None, :, 3])
    d_box = np.hypot(dx, dy)

    cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
    d_center = np.hypot(px - cx[None, :], py - cy[None, :])

    cand = d_box <= (tol_px + 1e-12)
    out = np.full(n_pts, -1, dtype=np.int64)
    for i in range(n_pts):
        idxs = np.flatnonzero(cand[i])
        if len(idxs) == 0:
            continue
        leaf_idxs = idxs[leaf[idxs]]
        pool = leaf_idxs if len(leaf_idxs) > 0 else idxs
        db = d_box[i, pool]
        min_db = float(np.min(db))
        tied = pool[db <= min_db + 1e-12]
        if len(tied) == 1:
            out[i] = int(tied[0])
        else:
            dc = d_center[i, tied]
            best = int(np.argmin(dc))
            out[i] = int(tied[best])
    return out


def compute_grid_shannon_entropy(
    pts_scr_xy: np.ndarray,
    disp_x0: float,
    disp_y0: float,
    cell_px: float,
    weights: np.ndarray | None = None,
) -> float:
    """在显示器坐标系下按 `cell_px × cell_px` 网格计算注视分布的香农熵（单位 bit）。"""
    pts = np.asarray(pts_scr_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return float("nan")
    gx = np.floor((pts[:, 0] - disp_x0) / cell_px).astype(np.int64)
    gy = np.floor((pts[:, 1] - disp_y0) / cell_px).astype(np.int64)
    keys = gx * 100000 + gy
    if weights is None:
        _, counts = np.unique(keys, return_counts=True)
        w_sum = counts.astype(np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        uniq, inv = np.unique(keys, return_inverse=True)
        w_sum = np.bincount(inv, weights=w, minlength=len(uniq)).astype(np.float64)
    total = float(np.sum(w_sum))
    if total <= 0.0:
        return float("nan")
    probs = w_sum / total
    probs = probs[probs > 0.0]
    return float(-np.sum(probs * np.log2(probs)))


def compute_trial_start_points(
    trials_df: pd.DataFrame,
    fix_df: pd.DataFrame,
    min_onset_sec: float = MIN_ONSET_SEC,
    scale_y: float = AFFINE_SCALE_Y,
    dy_screen: float = AFFINE_DY_SCREEN_PX,
    screen_w: int = SCREEN_WIDTH_DEFAULT,
    screen_h: int = SCREEN_HEIGHT_DEFAULT,
) -> pd.DataFrame:
    """按预注册 §2.3 三级回退规则计算每个试次的校正后起点显示器坐标 `(start_x_scr, start_y_scr)`。

    三级回退（按 `(participant_id, block)` 内 `ueyes_trials.parquet` 呈现顺序遍历全部试次）：
    1. 本试次起始 `< min_onset_sec` 的残留有效注视中，起始时刻最晚者的校正后位置；
    2. 否则，同一日志上一试次的最后一个有效注视的校正后位置；
    3. 否则，屏幕中心 `(960, 600)`，并记 `has_observed_start = 0`。
    """
    trials = trials_df.reset_index(drop=True).copy()
    trials["_trial_seq"] = np.arange(len(trials), dtype=np.int64)

    fix = fix_df.copy()
    fix["x_scr_corr"] = fix["fpogx_norm"].to_numpy(dtype=np.float64) * float(screen_w)
    fix["y_scr_corr"] = (
        apply_global_affine_screen_y(
            fix["fpogy_norm"].to_numpy(dtype=np.float64),
            scale_y=scale_y,
            dy_screen=dy_screen,
            screen_h=screen_h,
        )
        * float(screen_h)
    )

    # 预先按 (participant_id, block, image_name) 汇总每个试次的“最晚残留注视”与“末次有效注视”
    key_cols = ["participant_id", "block", "image_name"]
    fix_sorted = fix.sort_values(
        by=[*key_cols, "onset_sec", "fixation_order"], kind="mergesort"
    )
    # 1) 本试次残留注视 (onset_sec < min_onset_sec) 的最晚一条
    pre_mask = fix_sorted["onset_sec"].to_numpy(dtype=np.float64) < min_onset_sec
    pre_last = (
        fix_sorted.loc[pre_mask]
        .groupby(key_cols, sort=False)
        .tail(1)
        .set_index(key_cols)[["x_scr_corr", "y_scr_corr"]]
    )
    # 2) 本试次全部有效注视的最后一条（按 fixation_order 最大）
    last_valid = (
        fix.sort_values(by=[*key_cols, "fixation_order", "onset_sec"], kind="mergesort")
        .groupby(key_cols, sort=False)
        .tail(1)
        .set_index(key_cols)[["x_scr_corr", "y_scr_corr"]]
    )

    pre_dict = {
        idx: (float(r.x_scr_corr), float(r.y_scr_corr)) for idx, r in pre_last.iterrows()
    }
    last_dict = {
        idx: (float(r.x_scr_corr), float(r.y_scr_corr)) for idx, r in last_valid.iterrows()
    }

    start_x = np.empty(len(trials), dtype=np.float64)
    start_y = np.empty(len(trials), dtype=np.float64)
    has_obs = np.zeros(len(trials), dtype=np.int8)
    start_source = np.empty(len(trials), dtype=object)

    center_x = float(screen_w) * 0.5
    center_y = float(screen_h) * 0.5

    for (_pid, _blk), grp in trials.groupby(["participant_id", "block"], sort=False):
        prev_last_xy: tuple[float, float] | None = None
        for row in grp.itertuples(index=True):
            i = int(row.Index)
            key = (row.participant_id, row.block, row.image_name)
            if key in pre_dict:
                sx, sy = pre_dict[key]
                start_x[i] = sx
                start_y[i] = sy
                has_obs[i] = 1
                start_source[i] = "residual_lt80ms"
            elif prev_last_xy is not None:
                start_x[i] = prev_last_xy[0]
                start_y[i] = prev_last_xy[1]
                has_obs[i] = 1
                start_source[i] = "prev_trial_last"
            else:
                start_x[i] = center_x
                start_y[i] = center_y
                has_obs[i] = 0
                start_source[i] = "screen_center"
            prev_last_xy = last_dict.get(key, None)

    trials["start_x_scr"] = start_x
    trials["start_y_scr"] = start_y
    trials["has_observed_start"] = has_obs
    trials["start_source"] = start_source
    return trials


def _select_key_text_element_per_image(elem_df: pd.DataFrame) -> pd.DataFrame:
    """按预注册 §3.6 为每张含保留文本元素的图选出唯一关键元素（OCR 行高最大，并列取最靠上）。"""
    txt = elem_df[elem_df["element_type"] == "text"].copy()
    if len(txt) == 0:
        return pd.DataFrame()
    txt["_ocr_h"] = txt["y2"].to_numpy(dtype=np.float64) - txt["y1"].to_numpy(dtype=np.float64)
    # 降序 _ocr_h，升序 y_norm、x_norm、element_id
    txt = txt.sort_values(
        by=["image_name", "_ocr_h", "y_norm", "x_norm", "element_id"],
        ascending=[True, False, True, True, True],
        kind="mergesort",
    )
    return txt.groupby("image_name", sort=False).head(1).drop(columns=["_ocr_h"]).reset_index(drop=True)


def build_preregistered_analysis_tables(
    interim_dir: Path,
    out_dir: Path,
    summary_json_path: Path | None = None,
    manifest_json_path: Path | None = None,
    min_onset_sec: float = MIN_ONSET_SEC,
    max_onset_sec: float = MAX_ONSET_SEC,
    min_trial_valid_dur_sec: float = MIN_TRIAL_VALID_DUR_SEC,
    min_area_ratio: float = MIN_ELEMENT_AREA_RATIO,
    max_area_ratio: float = MAX_ELEMENT_AREA_RATIO,
    min_elements_per_image: int = MIN_ELEMENTS_PER_IMAGE,
    tolerance_deg: float = PRIMARY_TOLERANCE_DEG,
    scale_y: float = AFFINE_SCALE_Y,
    dy_screen: float = AFFINE_DY_SCREEN_PX,
) -> dict[str, Any]:
    """读取 `data/interim/` 中间表，严格按 `prereg-v1` 构建全套主分析表并写出校验清单。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载全部中间表
    images_df = pd.read_parquet(interim_dir / "ueyes_images.parquet")
    trials_raw = pd.read_parquet(interim_dir / "ueyes_trials.parquet")
    fix_raw = pd.read_parquet(interim_dir / "ueyes_fixations.parquet")
    elems_raw = pd.read_parquet(interim_dir / "ueyes_elements.parquet")
    feats_raw = pd.read_parquet(interim_dir / "ueyes_element_features.parquet")
    clutter_img = pd.read_parquet(interim_dir / "ueyes_image_clutter.parquet")
    elem_clut_sal = pd.read_parquet(interim_dir / "ueyes_element_clutter_saliency.parquet")
    ocr_fonts = pd.read_parquet(interim_dir / "ueyes_ocr_font_sizes.parquet")

    # 统一图像元数据字典
    img_col = "Image Name" if "Image Name" in images_df.columns else "image_name"
    cat_col = "Category" if "Category" in images_df.columns else "category"
    img_meta = images_df[[img_col, cat_col, "width", "height"]].rename(
        columns={img_col: "image_name", cat_col: "ui_type", "width": "img_w", "height": "img_h"}
    )
    img_meta["ui_type"] = img_meta["ui_type"].astype(str).str.lower()
    img_size_map = {
        str(r.image_name): (int(r.img_w), int(r.img_h)) for r in img_meta.itertuples(index=False)
    }
    img_ui_map = dict(zip(img_meta["image_name"], img_meta["ui_type"], strict=True))

    # 校验 (participant_id, image_name) 唯一性
    n_dup_trials = int(trials_raw.duplicated(subset=["participant_id", "image_name"]).sum())
    if n_dup_trials != 0:
        raise ValueError(f"存在重复的 (participant_id, image_name) 试次: {n_dup_trials}")

    # 2. 对全部注视施加 §1.1.2 全局纵向仿射校正并映射到截图像素坐标
    fix = fix_raw.copy()
    fix["img_w"] = fix["image_name"].map(lambda n: img_size_map[n][0]).astype(np.int32)
    fix["img_h"] = fix["image_name"].map(lambda n: img_size_map[n][1]).astype(np.int32)
    fix["x_norm_corr"] = fix["fpogx_norm"].to_numpy(dtype=np.float64)
    fix["y_norm_corr"] = apply_global_affine_screen_y(
        fix["fpogy_norm"].to_numpy(dtype=np.float64), scale_y=scale_y, dy_screen=dy_screen
    )
    fix["x_scr_corr"] = fix["x_norm_corr"] * float(SCREEN_WIDTH_DEFAULT)
    fix["y_scr_corr"] = fix["y_norm_corr"] * float(SCREEN_HEIGHT_DEFAULT)

    img_x_corr = np.empty(len(fix), dtype=np.float64)
    img_y_corr = np.empty(len(fix), dtype=np.float64)
    in_bounds_corr = np.zeros(len(fix), dtype=bool)
    for img_name, idx in fix.groupby("image_name", sort=False).indices.items():
        w, h = img_size_map[str(img_name)]
        mapped = map_screen_to_image_coords(
            fix["x_norm_corr"].to_numpy()[idx],
            fix["y_norm_corr"].to_numpy()[idx],
            w,
            h,
        )
        img_x_corr[idx] = np.asarray(mapped["img_x"], dtype=np.float64)
        img_y_corr[idx] = np.asarray(mapped["img_y"], dtype=np.float64)
        in_bounds_corr[idx] = np.asarray(mapped["in_bounds"], dtype=bool)
    fix["img_x_corr"] = img_x_corr
    fix["img_y_corr"] = img_y_corr
    fix["in_bounds_corr"] = in_bounds_corr

    # 3. 试次起点三级回退（遍历全部 19,089 试次后再做试次剔除，保持上一试次顺序完整）
    trials = compute_trial_start_points(
        trials_raw,
        fix_raw,
        min_onset_sec=min_onset_sec,
        scale_y=scale_y,
        dy_screen=dy_screen,
    )
    trials["ui_type"] = trials["image_name"].map(img_ui_map)

    # 4. 筛选时间窗 [0.080, 7.000] s 内、校正后界内注视并按 §1.2 计算试次有效注视总时长
    onset = fix["onset_sec"].to_numpy(dtype=np.float64)
    end_s = fix["end_sec"].to_numpy(dtype=np.float64)
    dur_s = fix["duration_sec"].to_numpy(dtype=np.float64)
    # 若 end_sec 异常/缺失，用 onset + duration 兜底
    end_safe = np.where(np.isfinite(end_s) & (end_s >= onset), end_s, onset + np.maximum(0.0, dur_s))
    fix["clipped_dur_sec"] = np.maximum(0.0, np.minimum(end_safe, max_onset_sec) - onset)

    active_in_mask = (
        np.isfinite(onset)
        & (onset >= min_onset_sec)
        & (onset <= max_onset_sec)
        & in_bounds_corr
    )
    fix_active = fix.loc[active_in_mask].copy()

    trial_dur_stats = (
        fix_active.groupby(["participant_id", "image_name"], sort=False)
        .agg(
            valid_inbounds_dur_sec=("clipped_dur_sec", "sum"),
            n_active_inbounds_fix=("clipped_dur_sec", "size"),
        )
        .reset_index()
    )
    trials = trials.merge(trial_dur_stats, on=["participant_id", "image_name"], how="left")
    trials["valid_inbounds_dur_sec"] = trials["valid_inbounds_dur_sec"].fillna(0.0)
    trials["n_active_inbounds_fix"] = trials["n_active_inbounds_fix"].fillna(0).astype(np.int32)
    trials["trial_valid"] = trials["valid_inbounds_dur_sec"] >= min_trial_valid_dur_sec

    n_trials_raw = int(len(trials))
    n_trials_zero_active = int((trials["n_active_inbounds_fix"] == 0).sum())
    n_trials_dropped = int((~trials["trial_valid"]).sum())
    valid_trials = trials.loc[trials["trial_valid"]].reset_index(drop=True)
    n_trials_kept = int(len(valid_trials))

    # 5. §1.3 元素过滤、叶节点重算与 `< 3` 元素图像排除
    elem_all = (
        elems_raw.merge(
            feats_raw[
                [
                    "image_name",
                    "element_id",
                    "salience_z",
                    "salience_p90_z",
                    "size_log",
                    "x_norm",
                    "y_norm",
                    "dist_topleft",
                    "delta_c_abs_r04",
                    "delta_h_r04",
                    "delta_e2000_r04",
                    "lum_rms_r04",
                ]
            ],
            on=["image_name", "element_id"],
            how="inner",
            validate="one_to_one",
        )
        .merge(
            elem_clut_sal[
                [
                    "image_name",
                    "element_id",
                    "ring_clutter_z",
                    "deep_saliency_log_z",
                    "deep_saliency_z",
                ]
            ],
            on=["image_name", "element_id"],
            how="inner",
            validate="one_to_one",
        )
        .merge(
            ocr_fonts[
                [
                    "image_name",
                    "element_id",
                    "has_font_size",
                    "font_size_raw_px",
                    "font_size_screen_px",
                    "font_size_log",
                ]
            ],
            on=["image_name", "element_id"],
            how="inner",
            validate="one_to_one",
        )
    )
    if len(elem_all) != len(elems_raw):
        raise RuntimeError(f"元素特征表关联后行数不一致: {len(elem_all)} vs {len(elems_raw)}")

    elem_keep_mask = (elem_all["area_ratio"] >= min_area_ratio) & (
        elem_all["area_ratio"] <= max_area_ratio
    )
    n_elems_raw = int(len(elem_all))
    n_elems_small_dropped = int((elem_all["area_ratio"] < min_area_ratio).sum())
    n_elems_large_dropped = int((elem_all["area_ratio"] > max_area_ratio).sum())
    elem_kept = elem_all.loc[elem_keep_mask].copy().reset_index(drop=True)
    n_elems_kept_all = int(len(elem_kept))

    # 每张图过滤后的保留元素数（全 1,980 图）
    counts_by_img = (
        elem_kept.groupby("image_name").size().reindex(img_meta["image_name"], fill_value=0)
    )
    elem_analysis_images = set(counts_by_img[counts_by_img >= min_elements_per_image].index)
    dropped_lt3_images = sorted(set(img_meta["image_name"]) - elem_analysis_images)
    dropped_lt3_by_ui = (
        img_meta[img_meta["image_name"].isin(dropped_lt3_images)]["ui_type"]
        .value_counts()
        .to_dict()
    )

    elem_model = elem_kept[elem_kept["image_name"].isin(elem_analysis_images)].copy().reset_index(
        drop=True
    )
    n_elems_in_model = int(len(elem_model))

    # 在每张图的保留元素集合上重算叶节点 `is_leaf_kept` 与阅读顺序 `reading_rank_norm_kept`
    is_leaf_arr = np.ones(len(elem_model), dtype=bool)
    read_rank_norm_arr = np.zeros(len(elem_model), dtype=np.float64)
    for img_name, idx in elem_model.groupby("image_name", sort=False).indices.items():
        w, h = img_size_map[str(img_name)]
        b = elem_model.iloc[idx][["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
        nest = compute_box_nesting_and_overlap(b, w, h, containment_threshold=0.90)
        is_leaf_arr[idx] = nest["is_leaf"].to_numpy(dtype=bool)
        ranks = compute_reading_order_ranks(b)
        n_e = len(idx)
        read_rank_norm_arr[idx] = (ranks - 1.0) / float(n_e - 1) if n_e > 1 else 0.0
    elem_model["is_leaf_kept"] = is_leaf_arr
    elem_model["reading_rank_norm_kept"] = read_rank_norm_arr

    # 6. §2.2 在元素层分析集上重新标准化所有连续变量
    elem_std_meta: dict[str, dict[str, float]] = {}
    for col_out, col_in in (
        ("salience_z", "salience_z"),
        ("salience_p90_z", "salience_p90_z"),
        ("size_log", "size_log"),
        ("x", "x_norm"),
        ("y", "y_norm"),
        ("dist_topleft", "dist_topleft"),
        ("reading_rank", "reading_rank_norm_kept"),
        ("deep_sal_z", "deep_saliency_log_z"),
        ("delta_c_abs_z", "delta_c_abs_r04"),
        ("delta_h_z", "delta_h_r04"),
        ("ring_clutter_z", "ring_clutter_z"),
    ):
        z, mu, sd = zscore_array(elem_model[col_in].to_numpy(dtype=np.float64))
        elem_model[col_out] = z
        elem_std_meta[col_out] = {"mean": mu, "sd": sd}

    # font_z：仅在文本元素上对 font_size_log 标准化，非文本与人脸记 0
    is_text_mask = elem_model["element_type"].to_numpy() == "text"
    font_z = np.zeros(len(elem_model), dtype=np.float64)
    z_txt, mu_f, sd_f = zscore_array(
        elem_model.loc[is_text_mask, "font_size_log"].to_numpy(dtype=np.float64)
    )
    font_z[is_text_mask] = z_txt
    elem_model["font_z"] = font_z
    elem_std_meta["font_z_text_only"] = {"mean": mu_f, "sd": sd_f, "n_text": int(is_text_mask.sum())}

    # 图像层 clutter_z（在进入元素层分析的图像上重新标准化）
    clut_elem_imgs = clutter_img[clutter_img["image_name"].isin(elem_analysis_images)].copy()
    clut_z_vals, mu_c, sd_c = zscore_array(
        clut_elem_imgs["feature_congestion"].to_numpy(dtype=np.float64)
    )
    clut_elem_imgs["clutter_z_analysis"] = clut_z_vals
    elem_std_meta["clutter_z_elem_images"] = {
        "mean": mu_c,
        "sd": sd_c,
        "n_images": int(len(clut_elem_imgs)),
    }
    clutter_elem_map = dict(
        zip(clut_elem_imgs["image_name"], clut_elem_imgs["clutter_z_analysis"], strict=True)
    )

    # 7. 构建每张图的快速索引（框坐标、叶节点、中心屏幕坐标、容差像素）
    elem_by_img: dict[str, dict[str, Any]] = {}
    for img_name, grp in elem_model.groupby("image_name", sort=False):
        iname = str(img_name)
        w, h = img_size_map[iname]
        boxes = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
        cx_img = 0.5 * (boxes[:, 0] + boxes[:, 2])
        cy_img = 0.5 * (boxes[:, 1] + boxes[:, 3])
        cx_scr, cy_scr = image_xy_to_screen_xy(cx_img, cy_img, w, h)
        tol_px = image_tolerance_px_from_deg(tolerance_deg, w, h)
        elem_by_img[iname] = {
            "df": grp.reset_index(drop=True),
            "boxes": boxes,
            "is_leaf": grp["is_leaf_kept"].to_numpy(dtype=bool),
            "cx_scr": cx_scr,
            "cy_scr": cy_scr,
            "tol_px": float(tol_px),
            "img_w": w,
            "img_h": h,
        }

    # 按 (participant_id, image_name) 预先对主动界内注视分组（按 onset_sec, fixation_order 升序）
    fix_active_sorted = fix_active.sort_values(
        by=["participant_id", "image_name", "onset_sec", "fixation_order"], kind="mergesort"
    )
    fix_groups: dict[tuple[str, str], pd.DataFrame] = {
        (str(k[0]), str(k[1])): g
        for k, g in fix_active_sorted.groupby(["participant_id", "image_name"], sort=False)
    }

    px_per_deg_1 = screen_deg_to_px(1.0)
    cell_2deg_px = screen_deg_to_px(2.0)
    cell_1deg_px = screen_deg_to_px(1.0)

    # 8. 为全部 1,980 图的有效试次构建 H5 熵表、E2 扫描路径表；为进入元素分析的图像构建风险集表与两阶段表
    # 预先选定 H5 Cox 关键标题元素
    key_elem_df = _select_key_text_element_per_image(elem_model)
    key_elem_map: dict[str, dict[str, Any]] = {}
    for row in key_elem_df.itertuples(index=False):
        key_elem_map[str(row.image_name)] = {
            "element_id": int(row.element_id),
            "size_log_raw": float(row.size_log),
            "x_raw": float(row.x_norm),
            "y_raw": float(row.y_norm),
            "salience_raw": float(row.salience_z),
            "font_size_screen_px": float(row.font_size_screen_px),
        }

    # 收集器（使用列式数组列表分批拼接以控制内存与加速）
    risk_chunks: list[pd.DataFrame] = []
    two_stage_chunks: list[pd.DataFrame] = []
    entropy_rows: list[dict[str, Any]] = []
    cox_rows: list[dict[str, Any]] = []
    scanpath_rows: list[dict[str, Any]] = []

    total_active_inbounds_fix_elem_imgs = 0
    total_attributed_fix_elem_imgs = 0

    for t_row in valid_trials.itertuples(index=False):
        pid = str(t_row.participant_id)
        iname = str(t_row.image_name)
        ui_type = str(t_row.ui_type)
        w, h = img_size_map[iname]
        geom = compute_display_geometry(w, h)
        t_fix = fix_groups.get((pid, iname))
        if t_fix is None or len(t_fix) == 0:
            continue

        pts_scr = t_fix[["x_scr_corr", "y_scr_corr"]].to_numpy(dtype=np.float64)
        pts_img = t_fix[["img_x_corr", "img_y_corr"]].to_numpy(dtype=np.float64)
        f_onsets = t_fix["onset_sec"].to_numpy(dtype=np.float64)
        f_durs = t_fix["clipped_dur_sec"].to_numpy(dtype=np.float64)

        # H5 2°×2° 网格香农熵（以及 1° 与时长加权敏感性备用列）
        ent_2deg = compute_grid_shannon_entropy(pts_scr, geom["disp_x0"], geom["disp_y0"], cell_2deg_px)
        ent_1deg = compute_grid_shannon_entropy(pts_scr, geom["disp_x0"], geom["disp_y0"], cell_1deg_px)
        ent_2deg_dur = compute_grid_shannon_entropy(
            pts_scr, geom["disp_x0"], geom["disp_y0"], cell_2deg_px, weights=f_durs
        )

        # E2 扫描路径特征（供 §3.7 扫描路径聚类使用）
        if len(pts_scr) >= 2:
            diffs = np.diff(pts_scr, axis=0)
            sacc_amp_deg = np.hypot(diffs[:, 0], diffs[:, 1]) / px_per_deg_1
            mean_sacc_deg = float(np.mean(sacc_amp_deg))
            total_scan_len_deg = float(np.sum(sacc_amp_deg))
            horiz_ratio = float(np.mean(np.abs(diffs[:, 0]) >= np.abs(diffs[:, 1])))
            downward_ratio = float(np.mean(diffs[:, 1] > 0.0))
        else:
            mean_sacc_deg = 0.0
            total_scan_len_deg = 0.0
            horiz_ratio = 0.5
            downward_ratio = 0.5
        nx_fix = np.clip(pts_img[:, 0] / float(w), 0.0, 1.0)
        ny_fix = np.clip(pts_img[:, 1] / float(h), 0.0, 1.0)
        first_dist_tl = float(np.hypot(nx_fix[0], ny_fix[0]))

        prop_elem_fix = float("nan")
        n_kept_this_img = int(counts_by_img.loc[iname])

        if iname in elem_by_img:
            einfo = elem_by_img[iname]
            edf = einfo["df"]
            n_e = len(edf)
            e_ids = edf["element_id"].to_numpy(dtype=np.int32)

            # §1.4 注视单一归属
            attr_idx = attribute_points_to_elements(
                pts_img, einfo["boxes"], einfo["is_leaf"], einfo["tol_px"]
            )
            total_active_inbounds_fix_elem_imgs += len(attr_idx)
            total_attributed_fix_elem_imgs += int((attr_idx >= 0).sum())

            # 每个元素在时间窗 [0.08, 7.0] 内的首次注视起始时刻（未注视为 +inf）
            first_onset = np.full(n_e, np.inf, dtype=np.float64)
            for f_i, e_i in enumerate(attr_idx):
                if e_i >= 0 and first_onset[e_i] == np.inf:
                    first_onset[e_i] = f_onsets[f_i]

            prop_elem_fix = float(np.mean(np.isfinite(first_onset)))

            # 试次起点映射与 dist_to_start (deg)、is_start_element
            sx_scr = float(t_row.start_x_scr)
            sy_scr = float(t_row.start_y_scr)
            dist_deg = np.hypot(einfo["cx_scr"] - sx_scr, einfo["cy_scr"] - sy_scr) / px_per_deg_1

            s_map = map_screen_to_image_coords(
                np.array([sx_scr / float(SCREEN_WIDTH_DEFAULT)]),
                np.array([sy_scr / float(SCREEN_HEIGHT_DEFAULT)]),
                w,
                h,
            )
            is_start_el = np.zeros(n_e, dtype=np.int8)
            if bool(np.asarray(s_map["in_bounds"])[0]):
                s_pt = np.array(
                    [[float(np.asarray(s_map["img_x"])[0]), float(np.asarray(s_map["img_y"])[0])]]
                )
                s_attr = attribute_points_to_elements(
                    s_pt, einfo["boxes"], einfo["is_leaf"], einfo["tol_px"]
                )[0]
                if s_attr >= 0:
                    is_start_el[int(s_attr)] = 1

            # 确定每个元素首次注视所在时间片 (1..4，未注视为 0)
            slice_hit = np.zeros(n_e, dtype=np.int8)
            hit_mask = np.isfinite(first_onset)
            if np.any(hit_mask):
                hit_labels = assign_time_slice(
                    first_onset[hit_mask],
                    edges_sec=SLICE_EDGES_SEC,
                    labels=SLICE_LABELS,
                    min_onset_sec=min_onset_sec,
                )
                lbl_to_k = {"S1": 1, "S2": 2, "S3": 3, "S4": 4}
                slice_hit[hit_mask] = np.array(
                    [lbl_to_k.get(str(x), 0) for x in hit_labels], dtype=np.int8
                )

            # 展开风险集行：hit=0 -> 4行(全0); hit=k -> k行(前k-1个0, 第k个1)
            n_rows_per_el = np.where(slice_hit == 0, 4, slice_hit).astype(np.int64)
            el_repeat = np.repeat(np.arange(n_e, dtype=np.int64), n_rows_per_el)
            total_r = len(el_repeat)
            # 计算每行对应的 slice 编号 (1..4)
            # 向量化构造各元素内 1..n_rows_per_el
            cum = np.cumsum(n_rows_per_el)
            starts = np.repeat(cum - n_rows_per_el, n_rows_per_el)
            slice_num = (np.arange(total_r, dtype=np.int64) - starts + 1).astype(np.int8)
            first_fix_y = (
                (slice_hit[el_repeat] > 0) & (slice_num == slice_hit[el_repeat])
            ).astype(np.int8)

            slice_str = np.array(SLICE_LABELS, dtype=object)[slice_num - 1]
            eff_dur = np.array([0.42, 0.50, 2.00, 4.00], dtype=np.float64)[slice_num - 1]

            risk_chunks.append(
                pd.DataFrame(
                    {
                        "participant": np.full(total_r, pid, dtype=object),
                        "image": np.full(total_r, iname, dtype=object),
                        "element_id": e_ids[el_repeat],
                        "ui_type": np.full(total_r, ui_type, dtype=object),
                        "slice": slice_str,
                        "slice_eff_duration": eff_dur.astype(np.float32),
                        "first_fix": first_fix_y,
                        "dist_to_start": dist_deg[el_repeat].astype(np.float32),
                        "is_start_element": is_start_el[el_repeat],
                        "has_observed_start": np.full(
                            total_r, int(t_row.has_observed_start), dtype=np.int8
                        ),
                    }
                )
            )

            # §3.5 两阶段检验表（每元素 × 观看者一行，含三个累积窗口 0/1 标记）
            two_stage_chunks.append(
                pd.DataFrame(
                    {
                        "participant": np.full(n_e, pid, dtype=object),
                        "image": np.full(n_e, iname, dtype=object),
                        "element_id": e_ids,
                        "ui_type": np.full(n_e, ui_type, dtype=object),
                        "fix_0_05": (first_onset < 0.500).astype(np.int8),
                        "fix_0_10": (first_onset < 1.000).astype(np.int8),
                        "fix_0_70": np.isfinite(first_onset).astype(np.int8),
                    }
                )
            )

            # §3.6 H5 关键元素 Cox 表
            if iname in key_elem_map:
                ke = key_elem_map[iname]
                k_pos = int(np.flatnonzero(e_ids == ke["element_id"])[0])
                k_onset = float(first_onset[k_pos])
                if np.isfinite(k_onset):
                    t_cox = max(1e-4, k_onset - min_onset_sec)
                    ev_cox = 1
                else:
                    t_cox = max_onset_sec - min_onset_sec
                    ev_cox = 0
                cox_rows.append(
                    {
                        "participant": pid,
                        "image": iname,
                        "ui_type": ui_type,
                        "key_element_id": ke["element_id"],
                        "t": float(t_cox),
                        "event": int(ev_cox),
                        "key_size_log_raw": ke["size_log_raw"],
                        "key_x_raw": ke["x_raw"],
                        "key_y_raw": ke["y_raw"],
                        "key_salience_raw": ke["salience_raw"],
                        "key_font_size_screen_px": ke["font_size_screen_px"],
                    }
                )

        entropy_rows.append(
            {
                "participant": pid,
                "image": iname,
                "ui_type": ui_type,
                "entropy": float(ent_2deg),
                "entropy_1deg": float(ent_1deg),
                "entropy_dur_2deg": float(ent_2deg_dur),
                "n_elements": int(n_kept_this_img),
                "displayed_area": float(geom["disp_area_deg2"]),
                "n_fix": int(len(pts_scr)),
                "valid_inbounds_dur_sec": float(t_row.valid_inbounds_dur_sec),
                "prop_elements_fixated": float(prop_elem_fix),
            }
        )
        scanpath_rows.append(
            {
                "participant": pid,
                "image": iname,
                "ui_type": ui_type,
                "n_fix": int(len(pts_scr)),
                "mean_fix_dur_sec": float(np.mean(f_durs)),
                "entropy_2deg": float(ent_2deg),
                "mean_sacc_deg": mean_sacc_deg,
                "total_scan_len_deg": total_scan_len_deg,
                "horiz_ratio": horiz_ratio,
                "downward_ratio": downward_ratio,
                "mean_x_norm": float(np.mean(nx_fix)),
                "mean_y_norm": float(np.mean(ny_fix)),
                "std_x_norm": float(np.std(nx_fix)),
                "std_y_norm": float(np.std(ny_fix)),
                "first_dist_topleft": first_dist_tl,
                "prop_elements_fixated": float(prop_elem_fix),
            }
        )

    # 9. 拼接主风险集表并关联标准化元素特征 + 图像拥挤度
    risk_df = pd.concat(risk_chunks, ignore_index=True)
    elem_attach = elem_model[
        [
            "image_name",
            "element_id",
            "element_type",
            "salience_z",
            "salience_p90_z",
            "size_log",
            "x",
            "y",
            "dist_topleft",
            "reading_rank",
            "font_z",
            "deep_sal_z",
            "delta_c_abs_z",
            "delta_h_z",
            "ring_clutter_z",
        ]
    ].rename(columns={"image_name": "image", "element_type": "type"})
    for c in (
        "salience_z",
        "salience_p90_z",
        "size_log",
        "x",
        "y",
        "dist_topleft",
        "reading_rank",
        "font_z",
        "deep_sal_z",
        "delta_c_abs_z",
        "delta_h_z",
        "ring_clutter_z",
    ):
        elem_attach[c] = elem_attach[c].astype(np.float32)

    risk_df = risk_df.merge(elem_attach, on=["image", "element_id"], how="inner", validate="many_to_one")
    risk_df["clutter_z"] = risk_df["image"].map(clutter_elem_map).astype(np.float32)
    risk_df["element_uid"] = risk_df["image"].astype(str) + ":" + risk_df["element_id"].astype(str)

    # 拼接两阶段表并挂接自变量
    two_stage_df = pd.concat(two_stage_chunks, ignore_index=True)
    two_stage_df = two_stage_df.merge(
        elem_attach[["image", "element_id", "type", "salience_z", "size_log", "dist_topleft"]],
        on=["image", "element_id"],
        how="inner",
        validate="many_to_one",
    )
    two_stage_df["is_text"] = (two_stage_df["type"] == "text").astype(np.int8)
    two_stage_df["clutter_z"] = two_stage_df["image"].map(clutter_elem_map).astype(np.float32)

    # H5 熵表：在熵分析图像集上对 feature_congestion 重新标准化
    entropy_df = pd.DataFrame(entropy_rows)
    ent_imgs = set(entropy_df["image"].unique())
    clut_ent = clutter_img[clutter_img["image_name"].isin(ent_imgs)].copy()
    z_ent_c, mu_ec, sd_ec = zscore_array(clut_ent["feature_congestion"].to_numpy(dtype=np.float64))
    ent_clut_map = dict(zip(clut_ent["image_name"], z_ent_c, strict=True))
    entropy_df["clutter_z"] = entropy_df["image"].map(ent_clut_map).astype(np.float64)
    elem_std_meta["clutter_z_h5_entropy_images"] = {
        "mean": mu_ec,
        "sd": sd_ec,
        "n_images": int(len(clut_ent)),
    }

    # H5 Cox 表：在进入 Cox 模型的图像集上重标准化图像/关键元素连续变量
    cox_df = pd.DataFrame(cox_rows)
    cox_imgs = set(cox_df["image"].unique())
    clut_cox = clutter_img[clutter_img["image_name"].isin(cox_imgs)].copy()
    z_cox_c, mu_cc, sd_cc = zscore_array(clut_cox["feature_congestion"].to_numpy(dtype=np.float64))
    cox_clut_map = dict(zip(clut_cox["image_name"], z_cox_c, strict=True))
    cox_df["clutter_z"] = cox_df["image"].map(cox_clut_map).astype(np.float64)
    # 关键元素变量按进入 Cox 的唯一图像重标准化
    cox_key_unique = cox_df[
        ["image", "key_size_log_raw", "key_x_raw", "key_y_raw", "key_salience_raw"]
    ].drop_duplicates("image")
    for out_col, raw_col in (
        ("key_size_log", "key_size_log_raw"),
        ("key_x", "key_x_raw"),
        ("key_y", "key_y_raw"),
        ("key_salience_z", "key_salience_raw"),
    ):
        zv, mu_k, sd_k = zscore_array(cox_key_unique[raw_col].to_numpy(dtype=np.float64))
        kmap = dict(zip(cox_key_unique["image"], zv, strict=True))
        cox_df[out_col] = cox_df["image"].map(kmap).astype(np.float64)
        elem_std_meta[f"cox_{out_col}"] = {"mean": mu_k, "sd": sd_k, "n_images": int(len(cox_key_unique))}
    elem_std_meta["clutter_z_h5_cox_images"] = {
        "mean": mu_cc,
        "sd": sd_cc,
        "n_images": int(len(clut_cox)),
    }

    scanpath_df = pd.DataFrame(scanpath_rows)
    scanpath_df["clutter_z"] = scanpath_df["image"].map(ent_clut_map).astype(np.float64)

    # 10. 持久化输出 Parquet 与校验清单
    p_risk = out_dir / "analysis_table.parquet"
    p_ts = out_dir / "t6_two_stage_element_trials.parquet"
    p_ent = out_dir / "t6_h5_trial_entropy.parquet"
    p_cox = out_dir / "t6_h5_key_element_cox.parquet"
    p_scan = out_dir / "t6_scanpath_features.parquet"

    risk_df.to_parquet(p_risk, index=False)
    two_stage_df.to_parquet(p_ts, index=False)
    entropy_df.to_parquet(p_ent, index=False)
    cox_df.to_parquet(p_cox, index=False)
    scanpath_df.to_parquet(p_scan, index=False)

    checksums = {}
    for p in (p_risk, p_ts, p_ent, p_cox, p_scan):
        checksums[p.name] = {
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "rows": int(len(pd.read_parquet(p, columns=[pd.read_parquet(p).columns[0]]))),
        }

    # 汇总统计（纯描述与排除核验，确保每项均可复现）
    slice_summary = (
        risk_df.groupby("slice", sort=True)
        .agg(
            n_rows=("first_fix", "size"),
            n_events=("first_fix", "sum"),
            event_rate=("first_fix", "mean"),
            eff_dur=("slice_eff_duration", "first"),
        )
        .reset_index()
    )
    slice_summary["hazard_per_sec"] = slice_summary["event_rate"] / slice_summary["eff_dur"]

    summary: dict[str, Any] = {
        "prereg_tag": "prereg-v1",
        "params": {
            "affine_scale_y": scale_y,
            "affine_dy_screen_px": dy_screen,
            "min_onset_sec": min_onset_sec,
            "max_onset_sec": max_onset_sec,
            "min_trial_valid_dur_sec": min_trial_valid_dur_sec,
            "min_area_ratio": min_area_ratio,
            "max_area_ratio": max_area_ratio,
            "min_elements_per_image": min_elements_per_image,
            "tolerance_deg": tolerance_deg,
            "slice_eff_durations": SLICE_EFF_DURATIONS,
        },
        "counts": {
            "n_participants": int(valid_trials["participant_id"].nunique()),
            "n_images_total": int(len(img_meta)),
            "n_images_elem_analysis": int(len(elem_analysis_images)),
            "n_images_dropped_lt3_elem": int(len(dropped_lt3_images)),
            "dropped_lt3_by_ui_type": dropped_lt3_by_ui,
            "n_images_h5_entropy": int(entropy_df["image"].nunique()),
            "n_images_h5_cox": int(cox_df["image"].nunique()),
            "n_trials_raw": n_trials_raw,
            "n_trials_zero_active_inbounds": n_trials_zero_active,
            "n_trials_dropped_lt2s": n_trials_dropped,
            "n_trials_kept_h5_entropy": int(len(entropy_df)),
            "n_trials_kept_elem_analysis": int(
                risk_df[["participant", "image"]].drop_duplicates().shape[0]
            ),
            "n_trials_kept_h5_cox": int(len(cox_df)),
            "n_elements_raw": n_elems_raw,
            "n_elements_dropped_small": n_elems_small_dropped,
            "n_elements_dropped_large": n_elems_large_dropped,
            "n_elements_kept_all_images": n_elems_kept_all,
            "n_elements_in_elem_analysis": n_elems_in_model,
            "n_elements_leaf_in_analysis": int(elem_model["is_leaf_kept"].sum()),
            "element_type_counts_in_analysis": elem_model["element_type"].value_counts().to_dict(),
            "start_source_counts_valid_trials": valid_trials["start_source"].value_counts().to_dict(),
            "has_observed_start_rate": float(valid_trials["has_observed_start"].mean()),
            "active_inbounds_fixations_elem_imgs": int(total_active_inbounds_fix_elem_imgs),
            "attributed_fixations_elem_imgs": int(total_attributed_fix_elem_imgs),
            "attribution_rate_elem_imgs": float(
                total_attributed_fix_elem_imgs / max(1, total_active_inbounds_fix_elem_imgs)
            ),
            "risk_table_rows": int(len(risk_df)),
            "risk_table_events": int(risk_df["first_fix"].sum()),
            "two_stage_rows": int(len(two_stage_df)),
            "cox_events": int(cox_df["event"].sum()),
            "cox_event_rate": float(cox_df["event"].mean()),
            "prop_elements_fixated_mean": float(entropy_df["prop_elements_fixated"].mean()),
            "prop_elements_fixated_median": float(entropy_df["prop_elements_fixated"].median()),
        },
        "slice_summary": slice_summary.to_dict(orient="records"),
        "standardization": elem_std_meta,
        "checksums": checksums,
    }

    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if manifest_json_path is not None:
        manifest_json_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_json_path.write_text(
            json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return summary
