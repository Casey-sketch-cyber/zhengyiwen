"""T2 元素层图像计算特征模块（严格对应研究方案 §6.2）。

包含特征：
1. 局部颜色对比：CIELAB ΔE2000（外扩环带宽度为图像短边的 2%、4%、8%，主分析用 4%）；
2. 色度对比 ΔC*（带符号与绝对值）与色相对比 ΔH*（CIELAB 度量色相差），同上三档环带；
3. 局部亮度对比（RMS 均方根对比与均值绝对差），同上三档环带；
4. 几何与版式特征：相对尺寸对数 `size_log`、归一化中心位置 `(x_norm, y_norm)`、
   到左上角距离 `dist_topleft`、阅读顺序位次 `reading_rank` 与归一化位次 `reading_rank_norm`；
5. 全样本显著性标准化合成函数 `add_standardized_salience`（`salience_z` 仅由颜色与亮度对比合成，不含尺寸）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.segmentation import _integral_2d, bgr_to_cielab_float, ciede2000_vectorized

RING_WIDTH_RATIOS: tuple[float, ...] = (0.02, 0.04, 0.08)


def _rect_sum(ii: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    """利用 `(H+1, W+1)` 二维积分图在 O(1) 时间内求矩形 `[x1, x2) × [y1, y2)` 像素和。"""
    return float(ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1])


def compute_reading_order_ranks(boxes: np.ndarray, row_tol_factor: float = 0.5) -> np.ndarray:
    """按视觉行聚类（从上到下分行、行内按左边界从左到右）计算 1-based 阅读顺序位次。"""
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n = len(arr)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    if n == 1:
        return np.array([1], dtype=np.int64)

    yc = 0.5 * (arr[:, 1] + arr[:, 3])
    xc = 0.5 * (arr[:, 0] + arr[:, 2])
    heights = np.maximum(1.0, arr[:, 3] - arr[:, 1])

    order_y = np.argsort(yc, kind="mergesort")
    rows: list[list[int]] = []
    cur_row: list[int] = [int(order_y[0])]
    cur_y_anchor = float(yc[order_y[0]])
    cur_h_list: list[float] = [float(heights[order_y[0]])]

    for idx in order_y[1:]:
        i = int(idx)
        tol = row_tol_factor * float(np.median(cur_h_list))
        if abs(float(yc[i]) - cur_y_anchor) <= tol:
            cur_row.append(i)
            cur_h_list.append(float(heights[i]))
            cur_y_anchor = float(np.mean([yc[k] for k in cur_row]))
        else:
            rows.append(cur_row)
            cur_row = [i]
            cur_y_anchor = float(yc[i])
            cur_h_list = [float(heights[i])]
    rows.append(cur_row)

    ranks = np.zeros(n, dtype=np.int64)
    rank_val = 1
    for r in rows:
        r_sorted = sorted(r, key=lambda k: (float(arr[k, 0]), float(xc[k])))
        for k in r_sorted:
            ranks[k] = rank_val
            rank_val += 1
    return ranks


def compute_element_visual_features(
    img_bgr: np.ndarray,
    boxes: np.ndarray,
    ring_ratios: tuple[float, ...] = RING_WIDTH_RATIOS,
) -> pd.DataFrame:
    """为单张图像上的全部元素框计算方案 6.2 规定的多环带颜色/亮度对比及几何版式特征。"""
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n = len(arr)
    h, w = img_bgr.shape[:2]
    img_area = float(max(1, h * w))
    short_side = float(min(h, w))

    base_cols = [
        "size_log",
        "x_norm",
        "y_norm",
        "dist_topleft",
        "reading_rank",
        "reading_rank_norm",
    ]
    ring_cols: list[str] = []
    for r in ring_ratios:
        tag = f"r{int(round(r * 100)):02d}"
        ring_cols.extend(
            [
                f"delta_e2000_{tag}",
                f"delta_e2000_p90_{tag}",
                f"delta_c_{tag}",
                f"delta_c_abs_{tag}",
                f"delta_h_{tag}",
                f"lum_rms_{tag}",
                f"lum_diff_p90_{tag}",
                f"lum_mean_diff_{tag}",
                f"ring_area_px_{tag}",
            ]
        )

    if n == 0:
        return pd.DataFrame(columns=base_cols + ring_cols)

    # 1) 几何与版式特征
    bw = np.maximum(0.0, arr[:, 2] - arr[:, 0])
    bh = np.maximum(0.0, arr[:, 3] - arr[:, 1])
    area_ratio = np.maximum((bw * bh) / img_area, 1e-9)
    size_log = np.log(area_ratio)
    x_norm = np.clip(0.5 * (arr[:, 0] + arr[:, 2]) / float(w), 0.0, 1.0)
    y_norm = np.clip(0.5 * (arr[:, 1] + arr[:, 3]) / float(h), 0.0, 1.0)
    dist_topleft = np.hypot(x_norm, y_norm)
    reading_rank = compute_reading_order_ranks(arr)
    reading_rank_norm = (
        (reading_rank - 1.0) / float(n - 1) if n > 1 else np.zeros(n, dtype=np.float64)
    )

    out_data: dict[str, np.ndarray] = {
        "size_log": size_log,
        "x_norm": x_norm,
        "y_norm": y_norm,
        "dist_topleft": dist_topleft,
        "reading_rank": reading_rank,
        "reading_rank_norm": reading_rank_norm,
    }

    # 2) CIELAB 积分图（单次建图，供全部环带宽度共享）
    lab = bgr_to_cielab_float(img_bgr)
    ii = [_integral_2d(lab[:, :, c]) for c in range(3)]
    ii_l2 = _integral_2d(lab[:, :, 0] ** 2)

    ix1 = np.clip(np.floor(arr[:, 0]).astype(np.int64), 0, w - 1)
    iy1 = np.clip(np.floor(arr[:, 1]).astype(np.int64), 0, h - 1)
    ix2 = np.clip(np.ceil(arr[:, 2]).astype(np.int64), ix1 + 1, w)
    iy2 = np.clip(np.ceil(arr[:, 3]).astype(np.int64), iy1 + 1, h)
    area_in = ((ix2 - ix1) * (iy2 - iy1)).astype(np.float64)

    lab_in = np.zeros((n, 3), dtype=np.float64)
    mean_l2_in = np.zeros(n, dtype=np.float64)
    for i in range(n):
        a_in = area_in[i]
        for c in range(3):
            lab_in[i, c] = (
                _rect_sum(ii[c], int(ix1[i]), int(iy1[i]), int(ix2[i]), int(iy2[i])) / a_in
            )
        mean_l2_in[i] = _rect_sum(ii_l2, int(ix1[i]), int(iy1[i]), int(ix2[i]), int(iy2[i])) / a_in

    c_in = np.hypot(lab_in[:, 1], lab_in[:, 2])

    for r in ring_ratios:
        tag = f"r{int(round(r * 100)):02d}"
        ring_px = max(2, int(round(short_side * r)))
        lab_ring = np.zeros((n, 3), dtype=np.float64)
        ring_areas = np.zeros(n, dtype=np.float64)

        for i in range(n):
            ox1 = max(0, int(ix1[i]) - ring_px)
            oy1 = max(0, int(iy1[i]) - ring_px)
            ox2 = min(w, int(ix2[i]) + ring_px)
            oy2 = min(h, int(iy2[i]) + ring_px)
            area_out = float((ox2 - ox1) * (oy2 - oy1))
            area_ring = area_out - area_in[i]
            ring_areas[i] = max(0.0, area_ring)
            if area_ring > 0.0:
                for c in range(3):
                    s_out = _rect_sum(ii[c], ox1, oy1, ox2, oy2)
                    s_in = lab_in[i, c] * area_in[i]
                    lab_ring[i, c] = (s_out - s_in) / area_ring
            else:
                # 仅当元素覆盖整张图像时环带面积为 0，对比度退化为 0
                lab_ring[i] = lab_in[i]

        de2000 = ciede2000_vectorized(lab_in, lab_ring)
        c_ring = np.hypot(lab_ring[:, 1], lab_ring[:, 2])
        dc = c_in - c_ring
        dc_abs = np.abs(dc)
        da = lab_in[:, 1] - lab_ring[:, 1]
        db = lab_in[:, 2] - lab_ring[:, 2]
        dh = np.sqrt(np.maximum(0.0, da * da + db * db - dc * dc))
        l_ring = lab_ring[:, 0]
        # 框内亮度相对环带均值的均方根对比：sqrt(E[(L_in_px - mu_L_ring)^2])
        lum_rms = np.sqrt(
            np.maximum(0.0, mean_l2_in - 2.0 * lab_in[:, 0] * l_ring + l_ring * l_ring)
        )
        lum_mean_diff = np.abs(lab_in[:, 0] - l_ring)

        # T4-r 稳健性特征：框内像素相对环带均值的 CIELAB ΔE2000 与亮度绝对差第 90 百分位（对框松紧不敏感）
        de2000_p90 = np.zeros(n, dtype=np.float64)
        lum_diff_p90 = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if ring_areas[i] <= 0.0:
                continue
            patch = lab[int(iy1[i]) : int(iy2[i]), int(ix1[i]) : int(ix2[i]), :]
            ph, pw = patch.shape[:2]
            n_px = ph * pw
            # 对极大元素框（>40,000 像素）采用确定性等距网格抽样以控算力，常规框全像素精确计算
            if n_px > 40000:
                step = max(2, int(np.ceil(np.sqrt(n_px / 20000.0))))
                pts = patch[::step, ::step, :].reshape(-1, 3)
            else:
                pts = patch.reshape(-1, 3)
            ref = np.broadcast_to(lab_ring[i], pts.shape)
            de_px = ciede2000_vectorized(pts, ref)
            lum_px = np.abs(pts[:, 0] - lab_ring[i, 0])
            de2000_p90[i] = float(np.percentile(de_px, 90))
            lum_diff_p90[i] = float(np.percentile(lum_px, 90))

        out_data[f"delta_e2000_{tag}"] = de2000
        out_data[f"delta_e2000_p90_{tag}"] = de2000_p90
        out_data[f"delta_c_{tag}"] = dc
        out_data[f"delta_c_abs_{tag}"] = dc_abs
        out_data[f"delta_h_{tag}"] = dh
        out_data[f"lum_rms_{tag}"] = lum_rms
        out_data[f"lum_diff_p90_{tag}"] = lum_diff_p90
        out_data[f"lum_mean_diff_{tag}"] = lum_mean_diff
        out_data[f"ring_area_px_{tag}"] = ring_areas

    return pd.DataFrame(out_data)


def add_standardized_salience(
    df: pd.DataFrame,
    ring_ratios: tuple[float, ...] = RING_WIDTH_RATIOS,
    primary_ratio: float = 0.04,
) -> pd.DataFrame:
    """按方案 6.2 将每档环带的 CIELAB ΔE2000 与局部亮度 RMS 对比分别标准化后等权合成为 `salience_z`。

    注意：严格不含尺寸（尺寸在模型中作为独立控制变量 `size_log`）。
    """
    out = df.copy()

    def _z(s: pd.Series) -> pd.Series:
        sd = float(s.std(ddof=0))
        return (s - float(s.mean())) / (sd if sd > 1e-12 else 1.0)

    for r in ring_ratios:
        tag = f"r{int(round(r * 100)):02d}"
        de_col = f"delta_e2000_{tag}"
        lum_col = f"lum_rms_{tag}"
        if de_col in out.columns and lum_col in out.columns:
            z_de = _z(out[de_col])
            z_lum = _z(out[lum_col])
            out[f"delta_e2000_z_{tag}"] = z_de
            out[f"lum_rms_z_{tag}"] = z_lum
            out[f"salience_z_{tag}"] = _z(0.5 * z_de + 0.5 * z_lum)

        de_p90_col = f"delta_e2000_p90_{tag}"
        lum_p90_col = f"lum_diff_p90_{tag}"
        if de_p90_col in out.columns and lum_p90_col in out.columns:
            z_de_p90 = _z(out[de_p90_col])
            z_lum_p90 = _z(out[lum_p90_col])
            out[f"delta_e2000_p90_z_{tag}"] = z_de_p90
            out[f"lum_diff_p90_z_{tag}"] = z_lum_p90
            out[f"salience_p90_z_{tag}"] = _z(0.5 * z_de_p90 + 0.5 * z_lum_p90)

    primary_tag = f"r{int(round(primary_ratio * 100)):02d}"
    if f"salience_z_{primary_tag}" in out.columns:
        out["salience_z"] = out[f"salience_z_{primary_tag}"]
    if f"salience_p90_z_{primary_tag}" in out.columns:
        out["salience_p90_z"] = out[f"salience_p90_z_{primary_tag}"]
    return out
