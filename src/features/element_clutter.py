"""T4 元素层耦合特征模块：元素周边环带拥挤、深度显著性元素聚合与全变量 VIF 检验。

设计说明：
- 元素周边环带拥挤与 T2 保持完全一致的矩形外扩环带几何（图像短边的 2%、4%、8%，主分析用 4%），
  利用二维积分图在像素级 Feature Congestion 图 ``fc_map`` 上 O(1) 精确求均值；
- 深度显著性元素聚合将整图概率密度图归一化为相对注视密度比（全图均值 = 1.0），
  分别汇总每个元素框内的均值密度、峰值密度、概率质量与平均对数密度；
- VIF 检验采用标准化矩阵相关阵求逆（精确等价于各变量对其余变量的 OLS ``1 / (1 - R^2)``）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RING_RATIOS: tuple[float, ...] = (0.02, 0.04, 0.08)


def _build_integral_image(arr: np.ndarray) -> np.ndarray:
    """构建带 0 填充首行首列的二维积分图，支持 O(1) 矩形区域求和。"""
    a = np.asarray(arr, dtype=np.float64)
    h, w = a.shape
    ii = np.zeros((h + 1, w + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(a, axis=0), axis=1)
    return ii


def _rect_sum(ii: np.ndarray, y1: int, x1: int, y2: int, x2: int) -> float:
    """在二维积分图上返回半开区间 ``[y1:y2, x1:x2]`` 的精确元素和。"""
    if y2 <= y1 or x2 <= x1:
        return 0.0
    return float(ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1])


def _map_box_to_grid(
    box: np.ndarray,
    orig_w: int,
    orig_h: int,
    map_w: int,
    map_h: int,
) -> tuple[int, int, int, int]:
    """将原图坐标框 ``[x1, y1, x2, y2]`` 映射到特征图整数半开区间 ``(ix1, iy1, ix2, iy2)``。"""
    sx = map_w / max(float(orig_w), 1.0)
    sy = map_h / max(float(orig_h), 1.0)
    ix1 = int(np.clip(np.floor(float(box[0]) * sx), 0, map_w - 1))
    iy1 = int(np.clip(np.floor(float(box[1]) * sy), 0, map_h - 1))
    ix2 = int(np.clip(np.ceil(float(box[2]) * sx), ix1 + 1, map_w))
    iy2 = int(np.clip(np.ceil(float(box[3]) * sy), iy1 + 1, map_h))
    return ix1, iy1, ix2, iy2


def compute_element_ring_clutter(
    fc_map: np.ndarray,
    boxes: np.ndarray,
    orig_w: int,
    orig_h: int,
    ring_ratios: tuple[float, ...] = RING_RATIOS,
) -> pd.DataFrame:
    """基于像素级 ``fc_map`` 计算每个元素的框内拥挤及 2%/4%/8% 矩形环带拥挤均值。"""
    fmap = np.asarray(fc_map, dtype=np.float64)
    if fmap.ndim != 2:
        raise ValueError(f"fc_map 应为二维数组，实际形状 {fmap.shape}")
    map_h, map_w = fmap.shape
    ii = _build_integral_image(fmap)
    min_side = float(min(map_h, map_w))
    img_mean = float(np.mean(fmap))

    n = len(boxes)
    cols: dict[str, np.ndarray] = {"elem_fc_mean": np.empty(n, dtype=np.float64)}
    for r in ring_ratios:
        tag = f"r{int(round(r * 100)):02d}"
        cols[f"ring_clutter_{tag}"] = np.empty(n, dtype=np.float64)

    for i in range(n):
        ix1, iy1, ix2, iy2 = _map_box_to_grid(boxes[i], orig_w, orig_h, map_w, map_h)
        box_area = float((ix2 - ix1) * (iy2 - iy1))
        box_sum = _rect_sum(ii, iy1, ix1, iy2, ix2)
        cols["elem_fc_mean"][i] = box_sum / max(box_area, 1.0)

        for r in ring_ratios:
            tag = f"r{int(round(r * 100)):02d}"
            pad = max(1, int(round(r * min_side)))
            rx1 = max(0, ix1 - pad)
            ry1 = max(0, iy1 - pad)
            rx2 = min(map_w, ix2 + pad)
            ry2 = min(map_h, iy2 + pad)
            outer_area = float((rx2 - rx1) * (ry2 - ry1))
            ring_area = outer_area - box_area
            if ring_area > 0.0:
                outer_sum = _rect_sum(ii, ry1, rx1, ry2, rx2)
                cols[f"ring_clutter_{tag}"][i] = (outer_sum - box_sum) / ring_area
            else:
                cols[f"ring_clutter_{tag}"][i] = img_mean

    return pd.DataFrame(cols)


def aggregate_saliency_to_elements(
    log_density_map: np.ndarray,
    boxes: np.ndarray,
    orig_w: int,
    orig_h: int,
) -> pd.DataFrame:
    """将深度显著性对数密度图聚合到元素层（相对注视密度均值、峰值、概率质量与对数密度）。

    其中 ``deep_saliency_mean`` 为归一化概率图除以整图均值 ``1/(H*W)`` 后的元素内均值，
    全图期望恒为 1.0（与输入图分辨率及长宽比无关），数值 > 1 表示该元素显著高于随机均匀注视。
    """
    logd = np.asarray(log_density_map, dtype=np.float64)
    if logd.ndim != 2:
        raise ValueError(f"log_density_map 应为二维数组，实际形状 {logd.shape}")
    map_h, map_w = logd.shape
    # 数值稳定 softmax 得到归一化二维概率分布（总和为 1）
    shifted = logd - float(np.max(logd))
    prob = np.exp(shifted)
    prob_sum = float(np.sum(prob))
    prob = prob / prob_sum if prob_sum > 0.0 else np.full((map_h, map_w), 1.0 / (map_h * map_w))
    # 相对注视密度比（全图均值 = 1.0）
    rel_density = prob * float(map_h * map_w)
    log_norm = np.log(np.maximum(rel_density, 1e-12))

    ii_prob = _build_integral_image(prob)
    ii_rel = _build_integral_image(rel_density)
    ii_log = _build_integral_image(log_norm)

    n = len(boxes)
    out_mean = np.empty(n, dtype=np.float64)
    out_max = np.empty(n, dtype=np.float64)
    out_mass = np.empty(n, dtype=np.float64)
    out_log = np.empty(n, dtype=np.float64)

    for i in range(n):
        ix1, iy1, ix2, iy2 = _map_box_to_grid(boxes[i], orig_w, orig_h, map_w, map_h)
        area = float((ix2 - ix1) * (iy2 - iy1))
        out_mean[i] = _rect_sum(ii_rel, iy1, ix1, iy2, ix2) / max(area, 1.0)
        out_max[i] = float(np.max(rel_density[iy1:iy2, ix1:ix2]))
        out_mass[i] = _rect_sum(ii_prob, iy1, ix1, iy2, ix2)
        out_log[i] = _rect_sum(ii_log, iy1, ix1, iy2, ix2) / max(area, 1.0)

    return pd.DataFrame(
        {
            "deep_saliency_mean": out_mean,
            "deep_saliency_max": out_max,
            "deep_saliency_mass": out_mass,
            "deep_saliency_log_mean": out_log,
        }
    )


def compute_vif_table(df: pd.DataFrame, feature_cols: list[str], model_name: str = "") -> pd.DataFrame:
    """计算指定自变量集合的精确方差膨胀因子（VIF = 1 / (1 - R_j^2)）。"""
    sub = df[feature_cols].dropna()
    if len(sub) <= len(feature_cols) + 1:
        raise ValueError("有效样本数不足以计算 VIF")
    x = sub.to_numpy(dtype=np.float64)
    std = np.std(x, axis=0, ddof=1)
    if np.any(std <= 1e-12):
        zero_cols = [c for c, s in zip(feature_cols, std, strict=True) if s <= 1e-12]
        raise ValueError(f"存在零方差列无法计算 VIF: {zero_cols}")
    z = (x - np.mean(x, axis=0)) / std
    corr = np.corrcoef(z, rowvar=False)
    inv_corr = np.linalg.pinv(corr)
    vifs = np.diag(inv_corr)
    rows = []
    for col, vif in zip(feature_cols, vifs, strict=True):
        rows.append(
            {
                "model_set": model_name,
                "feature": col,
                "vif": float(vif),
                "pass_lt_5": bool(vif < 5.0),
                "n_obs": int(len(sub)),
            }
        )
    return pd.DataFrame(rows)
