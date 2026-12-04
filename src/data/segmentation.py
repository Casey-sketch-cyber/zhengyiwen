"""T1c 元素分割管线核心算法：框融合、IoU 匹配、显著性/拥挤度代理、选择偏倚逻辑回归与选型判定。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, sobel
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from skimage.color import rgb2lab


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """向量化计算两组 `[x1, y1, x2, y2]` 框之间的成对 IoU 矩阵，形状 `(N, M)`。"""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def compute_containment_matrix(boxes_inner: np.ndarray, boxes_outer: np.ndarray) -> np.ndarray:
    """计算 `inner` 被 `outer` 覆盖的比例 `inter / area(inner)`，形状 `(N, M)`。"""
    a = np.asarray(boxes_inner, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_outer, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    return np.where(area_a[:, None] > 0.0, inter / area_a[:, None], 0.0)


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray | None = None,
    iou_threshold: float = 0.7,
) -> np.ndarray:
    """按得分（未提供则按面积降序）执行标准 NMS，返回保留索引。"""
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(arr) == 0:
        return np.array([], dtype=np.int64)
    if scores is None:
        order = np.argsort(-((arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])))
    else:
        order = np.argsort(-np.asarray(scores, dtype=np.float64))

    iou_mat = compute_iou_matrix(arr, arr)
    keep: list[int] = []
    suppressed = np.zeros(len(arr), dtype=bool)
    for idx in order:
        i = int(idx)
        if suppressed[i]:
            continue
        keep.append(i)
        suppressed |= iou_mat[i] >= iou_threshold
    return np.asarray(keep, dtype=np.int64)


def fuse_pipeline_boxes(
    text_boxes: np.ndarray,
    non_text_boxes: np.ndarray,
    face_boxes: np.ndarray,
    img_w: int,
    img_h: int,
    non_text_source: str,
    non_text_scores: np.ndarray | None = None,
    face_scores: np.ndarray | None = None,
    min_side_px: float = 4.0,
    min_area_px: float = 16.0,
) -> pd.DataFrame:
    """把文字、人脸与非文字元素框按固定优先级融合去重，返回统一元素表。"""

    def _clean(arr: np.ndarray, sc: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        b = np.asarray(arr, dtype=np.float64).reshape(-1, 4)
        if len(b) == 0:
            return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        b = b.copy()
        b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0.0, float(img_w))
        b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0.0, float(img_h))
        w = b[:, 2] - b[:, 0]
        h = b[:, 3] - b[:, 1]
        valid = (w >= min_side_px) & (h >= min_side_px) & ((w * h) >= min_area_px)
        b = b[valid]
        if sc is None:
            s = np.ones(len(b), dtype=np.float64)
        else:
            s = np.asarray(sc, dtype=np.float64).reshape(-1)[valid]
        return b, s

    t_b, t_s = _clean(text_boxes)
    if len(t_b):
        k = nms_boxes(t_b, None, iou_threshold=0.7)
        t_b, t_s = t_b[k], t_s[k]

    f_b, f_s = _clean(face_boxes, face_scores)
    if len(f_b):
        k = nms_boxes(f_b, f_s, iou_threshold=0.5)
        f_b, f_s = f_b[k], f_s[k]

    nt_b, nt_s = _clean(non_text_boxes, non_text_scores)
    if len(nt_b):
        k = nms_boxes(nt_b, nt_s if non_text_scores is not None else None, iou_threshold=0.7)
        nt_b, nt_s = nt_b[k], nt_s[k]
        keep_mask = np.ones(len(nt_b), dtype=bool)
        if len(t_b):
            iou_t = compute_iou_matrix(nt_b, t_b).max(axis=1)
            cov_t = compute_containment_matrix(nt_b, t_b).max(axis=1)
            keep_mask &= (iou_t < 0.5) & (cov_t < 0.75)
        if len(f_b):
            iou_f = compute_iou_matrix(nt_b, f_b).max(axis=1)
            keep_mask &= iou_f < 0.5
        nt_b, nt_s = nt_b[keep_mask], nt_s[keep_mask]

    rows: list[dict[str, Any]] = []
    for box, score in zip(t_b, t_s, strict=True):
        rows.append(
            {
                "element_type": "text",
                "source": "rapidocr",
                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3]),
                "score": float(score),
            }
        )
    for box, score in zip(f_b, f_s, strict=True):
        rows.append(
            {
                "element_type": "face",
                "source": "yunet",
                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3]),
                "score": float(score),
            }
        )
    for box, score in zip(nt_b, nt_s, strict=True):
        rows.append(
            {
                "element_type": "non_text",
                "source": non_text_source,
                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3]),
                "score": float(score),
            }
        )

    cols = ["element_type", "source", "x1", "y1", "x2", "y2", "score"]
    return pd.DataFrame(rows, columns=cols)


def match_boxes_iou(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """按 IoU >= 阈值执行贪心一对一匹配，返回 TP、Precision、Recall、F1 与逐 GT 检出布尔向量。"""
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    pr = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    n_gt = len(gt)
    n_pr = len(pr)
    gt_detected = np.zeros(n_gt, dtype=bool)
    gt_best_iou = np.zeros(n_gt, dtype=np.float64)

    if n_gt == 0 or n_pr == 0:
        return {
            "n_gt": n_gt,
            "n_pred": n_pr,
            "n_tp": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "gt_detected": gt_detected,
            "gt_best_iou": gt_best_iou,
        }

    iou = compute_iou_matrix(gt, pr)
    gt_best_iou = iou.max(axis=1)
    pairs = np.argwhere(iou >= iou_threshold)
    if len(pairs) > 0:
        vals = iou[pairs[:, 0], pairs[:, 1]]
        order = np.argsort(-vals)
        used_g: set[int] = set()
        used_p: set[int] = set()
        for idx in order:
            g_i = int(pairs[idx, 0])
            p_i = int(pairs[idx, 1])
            if g_i not in used_g and p_i not in used_p:
                used_g.add(g_i)
                used_p.add(p_i)
                gt_detected[g_i] = True

    n_tp = int(gt_detected.sum())
    precision = n_tp / n_pr if n_pr > 0 else 0.0
    recall = n_tp / n_gt if n_gt > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "n_gt": n_gt,
        "n_pred": n_pr,
        "n_tp": n_tp,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "gt_detected": gt_detected,
        "gt_best_iou": gt_best_iou,
    }


def match_boxes_coverage(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    contain_threshold: float = 0.80,
) -> dict[str, Any]:
    """覆盖口径匹配：预测框中心落在真值框内，且预测框 >= contain_threshold (80%) 面积在真值框内。

    返回逐 GT 检出布尔向量（至少存在 1 个满足条件的预测框即算检出）、召回率与命中预测比例。
    """
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    pr = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    n_gt = len(gt)
    n_pr = len(pr)
    gt_detected = np.zeros(n_gt, dtype=bool)
    pred_matched = np.zeros(n_pr, dtype=bool)

    if n_gt == 0 or n_pr == 0:
        return {
            "n_gt": n_gt,
            "n_pred": n_pr,
            "n_gt_detected": 0,
            "n_pred_matched": 0,
            "recall": 0.0,
            "pred_coverage_precision": 0.0,
            "gt_detected": gt_detected,
        }

    # 预测框中心坐标 (M,)
    cx = 0.5 * (pr[:, 0] + pr[:, 2])
    cy = 0.5 * (pr[:, 1] + pr[:, 3])
    # center_in_gt 形状 (N_gt, M_pred)
    center_in = (
        (cx[None, :] >= gt[:, None, 0])
        & (cx[None, :] <= gt[:, None, 2])
        & (cy[None, :] >= gt[:, None, 1])
        & (cy[None, :] <= gt[:, None, 3])
    )
    # pred 被 gt 覆盖比例: compute_containment_matrix(pr, gt) 形状 (M_pred, N_gt)，转置为 (N_gt, M_pred)
    pred_in_gt = compute_containment_matrix(pr, gt).T >= contain_threshold
    valid = center_in & pred_in_gt

    gt_detected = valid.any(axis=1)
    pred_matched = valid.any(axis=0)
    n_det = int(gt_detected.sum())
    n_pm = int(pred_matched.sum())
    return {
        "n_gt": n_gt,
        "n_pred": n_pr,
        "n_gt_detected": n_det,
        "n_pred_matched": n_pm,
        "recall": float(n_det / n_gt) if n_gt > 0 else 0.0,
        "pred_coverage_precision": float(n_pm / n_pr) if n_pr > 0 else 0.0,
        "gt_detected": gt_detected,
    }


def screen_deg_to_px(
    deg: float,
    screen_w: int = 1920,
    screen_width_cm: float = 51.8,
    viewing_dist_cm: float = 60.0,
) -> float:
    """将视角（度）换算为 UEyes 实验显示器（24 寸 16:10 宽 51.8 cm、60 cm 视距、1920 px）的屏幕像素半径。"""
    if deg <= 0.0:
        return 0.0
    cm = viewing_dist_cm * float(np.tan(np.radians(deg)))
    return float(cm * (screen_w / screen_width_cm))


def image_tolerance_px_from_deg(
    deg: float,
    img_w: int,
    img_h: int,
    screen_w: int = 1920,
    screen_h: int = 1200,
) -> float:
    """将视角容差（度）按 UEyes 等比适配规则换算为当前图像坐标系的像素容差半径。"""
    scr_px = screen_deg_to_px(deg, screen_w=screen_w)
    if scr_px <= 0.0:
        return 0.0
    screen_ratio = screen_w / screen_h
    image_ratio = img_w / img_h
    size_y = float(img_h) if screen_ratio >= image_ratio else (img_w / screen_w) * screen_h
    return float(scr_px * (size_y / float(screen_h)))


def points_hit_any_box_with_tolerance(
    pts_xy: np.ndarray,
    boxes: np.ndarray,
    tol_px: float = 0.0,
) -> np.ndarray:
    """判定每个注视点是否落在任意元素框内或距框边界的欧氏距离 <= tol_px。"""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(pts) == 0:
        return np.zeros((0,), dtype=bool)
    if len(b) == 0:
        return np.zeros((len(pts),), dtype=bool)

    px = pts[:, None, 0]
    py = pts[:, None, 1]
    dx = np.maximum(np.maximum(b[None, :, 0] - px, 0.0), px - b[None, :, 2])
    dy = np.maximum(np.maximum(b[None, :, 1] - py, 0.0), py - b[None, :, 3])
    dist_sq = dx * dx + dy * dy
    return (dist_sq <= (tol_px * tol_px + 1e-12)).any(axis=1)


def compute_union_box_area_ratio(boxes: np.ndarray, img_w: int, img_h: int) -> float:
    """用精确像素掩码计算所有元素框并集覆盖整张图像的面积比例（不重复计算重叠区域）。"""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(b) == 0 or img_w <= 0 or img_h <= 0:
        return 0.0
    mask = np.zeros((img_h, img_w), dtype=bool)
    for x1, y1, x2, y2 in b:
        ix1 = int(np.clip(np.floor(x1), 0, img_w))
        iy1 = int(np.clip(np.floor(y1), 0, img_h))
        ix2 = int(np.clip(np.ceil(x2), 0, img_w))
        iy2 = int(np.clip(np.ceil(y2), 0, img_h))
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = True
    return float(mask.mean())


def compute_pipeline_agreement(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    iou_threshold: float = 0.5,
) -> dict[str, float | int]:
    """计算两套管线在同一图像上的框级对称一致率（IoU >= 阈值的一对一匹配 F1）。"""
    m = match_boxes_iou(boxes_a, boxes_b, iou_threshold=iou_threshold)
    return {
        "n_a": m["n_gt"],
        "n_b": m["n_pred"],
        "n_matched": m["n_tp"],
        "rate_in_a": m["recall"],
        "rate_in_b": m["precision"],
        "symmetric_f1": m["f1"],
    }


def ciede2000_vectorized(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """向量化计算标准 CIEDE2000 (ΔE2000) 色差，输入为 `(N, 3)` 的 `(L*, a*, b*)`。"""
    l1, a1, b1 = lab1[:, 0], lab1[:, 1], lab1[:, 2]
    l2, a2, b2 = lab2[:, 0], lab2[:, 1], lab2[:, 2]

    c1 = np.sqrt(a1 * a1 + b1 * b1)
    c2 = np.sqrt(a2 * a2 + b2 * b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar**7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0**7)))

    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.sqrt(a1p * a1p + b1 * b1)
    c2p = np.sqrt(a2p * a2p + b2 * b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dl_p = l2 - l1
    dc_p = c2p - c1p

    dh_raw = h2p - h1p
    dh_p = np.where(
        (c1p * c2p) == 0.0,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )
    d_big_h_p = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(0.5 * dh_p))

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1p + c2p)

    h_sum = h1p + h2p
    h_bar_p = np.where(
        (c1p * c2p) == 0.0,
        h_sum,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7))
    l_bar_m50_sq = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_bar_m50_sq) / np.sqrt(20.0 + l_bar_m50_sq)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    term_l = dl_p / s_l
    term_c = dc_p / s_c
    term_h = d_big_h_p / s_h
    return np.sqrt(
        np.maximum(0.0, term_l * term_l + term_c * term_c + term_h * term_h + r_t * term_c * term_h)
    )


def bgr_to_cielab_float(img_bgr: np.ndarray) -> np.ndarray:
    """把 BGR uint8 图像转换为标准 float64 CIELAB（D65, L* in [0,100], a*,b* in [-128,127]）。

    若环境已安装 OpenCV 则优先走 C++ SIMD 快路径，否则无痛回退 `skimage.color.rgb2lab`。
    """
    try:
        import cv2

        rgb_f32 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2LAB).astype(np.float64)
    except ImportError:
        rgb = img_bgr[:, :, ::-1].astype(np.float64) / 255.0
        return np.asarray(rgb2lab(rgb), dtype=np.float64)


def _integral_2d(arr: np.ndarray) -> np.ndarray:
    """计算与 OpenCV `cv2.integral` 等价的 `(H+1, W+1)` 二维前缀和积分图。"""
    out = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    out[1:, 1:] = np.cumsum(np.cumsum(arr.astype(np.float64), axis=0), axis=1)
    return out


def compute_element_local_salience(
    img_bgr: np.ndarray,
    boxes: np.ndarray,
    ring_frac: float = 0.04,
) -> dict[str, np.ndarray]:
    """计算每个元素相对于周围 4% 短边环带的 CIELAB ΔE2000 颜色对比与局部亮度对比。"""
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n = len(arr)
    if n == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return {"delta_e2000": empty, "lum_contrast": empty, "box_pixel_std": empty}

    h, w = img_bgr.shape[:2]
    lab = bgr_to_cielab_float(img_bgr)
    ring_px = max(3, int(round(min(h, w) * ring_frac)))

    # 用二维前缀和积分图加速框内与扩展框的均值及方差计算
    ii = [_integral_2d(lab[:, :, c]) for c in range(3)]
    ii_l2 = _integral_2d(lab[:, :, 0] ** 2)

    def _rect_sum(integral_img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
        return float(
            integral_img[y2, x2]
            - integral_img[y1, x2]
            - integral_img[y2, x1]
            + integral_img[y1, x1]
        )

    lab_in = np.zeros((n, 3), dtype=np.float64)
    lab_ring = np.zeros((n, 3), dtype=np.float64)
    box_std = np.zeros(n, dtype=np.float64)
    img_l_std = max(float(lab[:, :, 0].std()), 1.0)

    for i, (fx1, fy1, fx2, fy2) in enumerate(arr):
        ix1 = int(np.clip(np.floor(fx1), 0, w - 1))
        iy1 = int(np.clip(np.floor(fy1), 0, h - 1))
        ix2 = int(np.clip(np.ceil(fx2), ix1 + 1, w))
        iy2 = int(np.clip(np.ceil(fy2), iy1 + 1, h))
        area_in = float((ix2 - ix1) * (iy2 - iy1))

        ox1 = max(0, ix1 - ring_px)
        oy1 = max(0, iy1 - ring_px)
        ox2 = min(w, ix2 + ring_px)
        oy2 = min(h, iy2 + ring_px)
        area_out = float((ox2 - ox1) * (oy2 - oy1))
        area_ring = area_out - area_in

        for c in range(3):
            s_in = _rect_sum(ii[c], ix1, iy1, ix2, iy2)
            lab_in[i, c] = s_in / area_in
            if area_ring > 0.0:
                s_out = _rect_sum(ii[c], ox1, oy1, ox2, oy2)
                lab_ring[i, c] = (s_out - s_in) / area_ring
            else:
                lab_ring[i, c] = lab_in[i, c]

        s_l2 = _rect_sum(ii_l2, ix1, iy1, ix2, iy2)
        var_l = max(0.0, s_l2 / area_in - lab_in[i, 0] ** 2)
        box_std[i] = float(np.sqrt(var_l))

    delta_e = ciede2000_vectorized(lab_in, lab_ring)
    lum_contrast = np.abs(lab_in[:, 0] - lab_ring[:, 0]) / img_l_std
    return {
        "delta_e2000": delta_e,
        "lum_contrast": lum_contrast,
        "box_pixel_std": box_std,
    }


def compute_image_clutter_proxy(img_bgr: np.ndarray, max_side: int = 512) -> float:
    """计算与 Feature Congestion + Edge Density 同向的整图视觉拥挤度代理指标。"""
    from PIL import Image

    h, w = img_bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        new_w = max(8, int(round(w * scale)))
        new_h = max(8, int(round(h * scale)))
        img = np.asarray(Image.fromarray(img_bgr).resize((new_w, new_h), Image.Resampling.BILINEAR))
    else:
        img = img_bgr

    # 灰度梯度边缘密度（Sobel 梯度幅值超过高阈值）
    gray = (
        0.114 * img[:, :, 0].astype(np.float64)
        + 0.587 * img[:, :, 1].astype(np.float64)
        + 0.299 * img[:, :, 2].astype(np.float64)
    )
    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    grad_mag = np.hypot(gx, gy)
    edge_density = float(np.mean(grad_mag > 60.0))

    lab = bgr_to_cielab_float(img)
    # 3 个空间尺度上的局部颜色/亮度标准差均值（仿 Rosenholtz Feature Congestion 核心局部方差）
    scale_stds = []
    for sigma in (1.2, 2.5, 5.0):
        ch_vars = []
        for c in range(3):
            ch = lab[:, :, c]
            mu = gaussian_filter(ch, sigma=sigma)
            mu2 = gaussian_filter(ch * ch, sigma=sigma)
            local_std = np.sqrt(np.maximum(0.0, mu2 - mu * mu))
            ch_vars.append(float(local_std.mean()))
        scale_stds.append(float(np.mean(ch_vars)))

    return float(0.5 * (edge_density / 0.15) + 0.5 * (np.mean(scale_stds) / 8.0))


def fit_selection_bias_logit(df: pd.DataFrame) -> dict[str, Any]:
    """拟合带图像聚类稳健标准误（Liang-Zeger 三明治方差）的选择偏倚逻辑回归：
    `detected ~ salience_z + clutter_z + salience_z:clutter_z + size_log + is_text`
    返回系数、聚类 95% CI、p 值及可序列化保存的检出概率预测器参数。
    """
    work = df.copy()
    work["sal_x_clutter"] = work["salience_z"] * work["clutter_z"]
    feat_cols = ["salience_z", "clutter_z", "sal_x_clutter", "size_log", "is_text"]
    names = ["const", *feat_cols]

    x_mat = np.column_stack(
        [np.ones(len(work), dtype=np.float64), work[feat_cols].to_numpy(dtype=np.float64)]
    )
    y_vec = work["detected"].to_numpy(dtype=np.float64)
    groups = work["image_id"].astype(str).to_numpy()
    n_obs, n_feat = x_mat.shape

    def _nll_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(x_mat @ beta, -30.0, 30.0)
        p = expit(eta)
        # 稳定计算负对数似然
        nll = float(np.sum(np.logaddexp(0.0, eta) - y_vec * eta))
        grad = x_mat.T @ (p - y_vec)
        return nll, grad

    opt = minimize(_nll_and_grad, np.zeros(n_feat, dtype=np.float64), jac=True, method="BFGS")
    params = opt.x.astype(np.float64)
    eta = np.clip(x_mat @ params, -30.0, 30.0)
    p = expit(eta)
    w_diag = np.maximum(p * (1.0 - p), 1e-12)

    # 解析 Fisher 信息矩阵（面包）与按图像聚类求和得分外积（肉）
    bread = np.linalg.pinv((x_mat.T * w_diag) @ x_mat)
    scores = x_mat * (y_vec - p)[:, None]

    # 按 image_id 聚合得分向量
    uniq_g, inv = np.unique(groups, return_inverse=True)
    n_groups = len(uniq_g)
    cluster_scores = np.zeros((n_groups, n_feat), dtype=np.float64)
    np.add.at(cluster_scores, inv, scores)
    meat = cluster_scores.T @ cluster_scores

    # 有限样本聚类修正系数 (G/(G-1)) * ((N-1)/(N-k))
    dfc = (n_groups / max(1, n_groups - 1)) * ((n_obs - 1) / max(1, n_obs - n_feat))
    cov_cluster = dfc * (bread @ meat @ bread)
    bse = np.sqrt(np.maximum(np.diag(cov_cluster), 1e-18))

    z_stat = params / bse
    pvals = 2.0 * (1.0 - norm.cdf(np.abs(z_stat)))
    ci_lo = params - 1.959963984540054 * bse
    ci_hi = params + 1.959963984540054 * bse

    # McFadden pseudo-R^2
    p_bar = float(np.clip(y_vec.mean(), 1e-9, 1.0 - 1e-9))
    ll_null = float(np.sum(y_vec * np.log(p_bar) + (1.0 - y_vec) * np.log(1.0 - p_bar)))
    ll_full = -float(np.sum(np.logaddexp(0.0, eta) - y_vec * eta))
    pseudo_r2 = 1.0 - (ll_full / ll_null) if ll_null < 0.0 else 0.0

    coefs: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names):
        coefs[name] = {
            "coef": float(params[i]),
            "se_cluster": float(bse[i]),
            "ci95_low": float(ci_lo[i]),
            "ci95_high": float(ci_hi[i]),
            "p_value": float(pvals[i]),
        }

    return {
        "n_elements": int(n_obs),
        "n_images": int(n_groups),
        "detection_rate": float(y_vec.mean()),
        "pseudo_r2": float(pseudo_r2),
        "coefficients": coefs,
        "predictor_params": {name: float(params[i]) for i, name in enumerate(names)},
        "feature_order": names,
    }


def select_primary_pipeline(
    metrics_a: dict[str, Any],
    metrics_b: dict[str, Any],
    name_a: str = "candidate_a_omniparser",
    name_b: str = "candidate_b_uied",
) -> dict[str, Any]:
    """严格按 `docs/TASKS.md` 与 `discussion-gate1.md` 结论第 3 条执行 T1c 选型判定。

    规则：选择偏倚交互 `|β_sal×clutter|` 更小者为主管线；两者 95% 置信区间重叠时按 F1 选。
    """
    int_a = metrics_a["selection_bias"]["coefficients"]["sal_x_clutter"]
    int_b = metrics_b["selection_bias"]["coefficients"]["sal_x_clutter"]
    ci_overlap = max(int_a["ci95_low"], int_b["ci95_low"]) <= min(
        int_a["ci95_high"], int_b["ci95_high"]
    )
    abs_a = abs(int_a["coef"])
    abs_b = abs(int_b["coef"])
    f1_a = float(metrics_a["f1"])
    f1_b = float(metrics_b["f1"])

    if ci_overlap:
        winner = name_a if f1_a >= f1_b else name_b
        criterion = "ci_overlap_tiebreak_by_f1"
        reason = (
            f"两套管线的 sal×clutter 交互项 95% CI 重叠 "
            f"(A: [{int_a['ci95_low']:.4f}, {int_a['ci95_high']:.4f}], "
            f"B: [{int_b['ci95_low']:.4f}, {int_b['ci95_high']:.4f}])，"
            f"按框级 F1 更高者选定（A={f1_a:.4f}, B={f1_b:.4f}）"
        )
    else:
        winner = name_a if abs_a <= abs_b else name_b
        criterion = "smaller_abs_selection_bias_interaction"
        reason = (
            f"两套管线的 sal×clutter 交互项 95% CI 不重叠，"
            f"按 |β_sal×clutter| 更小者选定（|A|={abs_a:.4f}, |B|={abs_b:.4f}）"
        )

    runner_up = name_b if winner == name_a else name_a
    return {
        "primary_pipeline": winner,
        "secondary_pipeline": runner_up,
        "criterion": criterion,
        "ci_overlap": bool(ci_overlap),
        "reason": reason,
    }


def compute_element_layout_stats(
    boxes: np.ndarray,
    img_w: int,
    img_h: int,
    contain_threshold: float = 0.90,
) -> pd.DataFrame:
    """为单张图的元素计算相对面积、嵌套深度与非包含最大重叠率（供 T5 设定过滤阈值）。"""
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n = len(arr)
    img_area = float(max(1, img_w * img_h))
    if n == 0:
        return pd.DataFrame(
            columns=["area_px", "area_ratio", "nesting_depth", "max_iou_non_nested"]
        )

    areas = np.maximum(0.0, arr[:, 2] - arr[:, 0]) * np.maximum(0.0, arr[:, 3] - arr[:, 1])
    area_ratio = areas / img_area

    if n == 1:
        return pd.DataFrame(
            {
                "area_px": areas,
                "area_ratio": area_ratio,
                "nesting_depth": np.zeros(1, dtype=np.int64),
                "max_iou_non_nested": np.zeros(1, dtype=np.float64),
            }
        )

    cov = compute_containment_matrix(arr, arr)
    iou = compute_iou_matrix(arr, arr)
    np.fill_diagonal(cov, 0.0)
    np.fill_diagonal(iou, 0.0)

    # 元素 i 被元素 j 严格包含：cov[i, j] >= 0.90 且 area[j] > area[i] * 1.05
    strictly_larger = areas[None, :] > (areas[:, None] * 1.05)
    is_nested_in = (cov >= contain_threshold) & strictly_larger
    nesting_depth = is_nested_in.sum(axis=1).astype(np.int64)

    # 非包含关系元素的最大 IoU
    nested_pair = is_nested_in | is_nested_in.T
    iou_non_nested = np.where(nested_pair, 0.0, iou)
    max_iou_non_nested = iou_non_nested.max(axis=1)

    return pd.DataFrame(
        {
            "area_px": areas,
            "area_ratio": area_ratio,
            "nesting_depth": nesting_depth,
            "max_iou_non_nested": max_iou_non_nested,
        }
    )
