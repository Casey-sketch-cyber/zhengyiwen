"""T1c 元素分割核心模块单元测试（使用合成图像与模拟框，不依赖外部权重）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.segmentation import (
    ciede2000_vectorized,
    compute_element_layout_stats,
    compute_element_local_salience,
    compute_image_clutter_proxy,
    compute_iou_matrix,
    compute_pipeline_agreement,
    compute_union_box_area_ratio,
    fit_selection_bias_logit,
    fuse_pipeline_boxes,
    image_tolerance_px_from_deg,
    match_boxes_coverage,
    match_boxes_iou,
    points_hit_any_box_with_tolerance,
    screen_deg_to_px,
    select_primary_pipeline,
)


def test_iou_and_matching_one_to_one() -> None:
    gt = np.array([[0, 0, 100, 100], [200, 200, 300, 300]], dtype=np.float64)
    # 两个预测框都重叠第一个 GT，第三个漏检第二个 GT
    pred = np.array([[5, 5, 100, 100], [10, 10, 100, 100], [500, 500, 550, 550]], dtype=np.float64)
    iou = compute_iou_matrix(gt, pred)
    assert iou.shape == (2, 3)
    assert iou[0, 0] > 0.85

    m = match_boxes_iou(gt, pred, iou_threshold=0.5)
    assert m["n_tp"] == 1
    assert np.array_equal(m["gt_detected"], np.array([True, False]))
    assert np.isclose(m["recall"], 0.5)
    assert np.isclose(m["precision"], 1.0 / 3.0)

    ag = compute_pipeline_agreement(gt, pred[:1], iou_threshold=0.5)
    assert ag["n_matched"] == 1
    assert np.isclose(ag["symmetric_f1"], 2.0 / 3.0)


def test_fuse_pipeline_boxes_dedups_text_and_face() -> None:
    text_b = np.array([[10, 10, 110, 40], [11, 10, 110, 40]], dtype=np.float64)
    face_b = np.array([[200, 200, 280, 280]], dtype=np.float64)
    # 第一个非文字框被文字框完全覆盖，第二个与人脸重叠，第三个是独立图标
    nt_b = np.array(
        [[12, 12, 108, 38], [202, 202, 278, 278], [400, 400, 460, 460]], dtype=np.float64
    )
    df = fuse_pipeline_boxes(
        text_boxes=text_b,
        non_text_boxes=nt_b,
        face_boxes=face_b,
        img_w=600,
        img_h=600,
        non_text_source="omniparser",
        non_text_scores=np.array([0.9, 0.8, 0.7]),
        face_scores=np.array([0.95]),
    )
    assert len(df) == 3
    assert set(df["element_type"]) == {"text", "face", "non_text"}
    nt_row = df[df["element_type"] == "non_text"].iloc[0]
    assert np.isclose(nt_row["x1"], 400.0)


def test_ciede2000_salience_and_clutter_proxy() -> None:
    # 相同颜色 ΔE2000 == 0；纯黑与纯白 ΔE2000 == 100
    de_same = ciede2000_vectorized(np.array([[50.0, 10.0, -20.0]]), np.array([[50.0, 10.0, -20.0]]))
    de_bw = ciede2000_vectorized(np.array([[0.0, 0.0, 0.0]]), np.array([[100.0, 0.0, 0.0]]))
    assert np.isclose(de_same[0], 0.0, atol=1e-6)
    assert np.isclose(de_bw[0], 100.0, atol=1e-4)

    # 白底图像：一个高对比红块 vs 一个低对比浅灰块
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    img[20:60, 20:60] = (0, 0, 255)  # BGR 红
    img[120:160, 120:160] = (240, 240, 240)  # 浅灰
    boxes = np.array([[20, 20, 60, 60], [120, 120, 160, 160]], dtype=np.float64)
    sal = compute_element_local_salience(img, boxes)
    assert sal["delta_e2000"][0] > sal["delta_e2000"][1] * 5.0
    assert sal["lum_contrast"][0] > sal["lum_contrast"][1]

    # 棋盘格拥挤度应显著高于纯色白图
    blank = np.full((200, 200, 3), 255, dtype=np.uint8)
    rng = np.random.default_rng(42)
    noisy = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    assert compute_image_clutter_proxy(noisy) > compute_image_clutter_proxy(blank) + 0.5


def test_selection_bias_logit_and_pipeline_selection() -> None:
    rng = np.random.default_rng(42)
    n_imgs = 40
    rows = []
    for img_idx in range(n_imgs):
        cl = float(rng.normal())
        for _ in range(25):
            sal = float(rng.normal())
            sz = float(rng.normal())
            is_t = int(rng.integers(0, 2))
            # 植入正显著性×拥挤交互偏倚（β = +0.8）
            logit = 0.2 + 0.5 * sal - 0.3 * cl + 0.8 * sal * cl + 0.4 * sz + 0.3 * is_t
            prob = 1.0 / (1.0 + np.exp(-logit))
            det = int(rng.random() < prob)
            rows.append(
                {
                    "image_id": f"img_{img_idx}",
                    "salience_z": sal,
                    "clutter_z": cl,
                    "size_log": sz,
                    "is_text": is_t,
                    "detected": det,
                }
            )
    df = pd.DataFrame(rows)
    res = fit_selection_bias_logit(df)
    assert res["coefficients"]["sal_x_clutter"]["coef"] > 0.3
    assert set(res["predictor_params"].keys()) == {
        "const",
        "salience_z",
        "clutter_z",
        "sal_x_clutter",
        "size_log",
        "is_text",
    }

    # 验证选型规则：CI 不重叠时选 |β| 更小者；CI 重叠时按 F1 选
    m_a = {
        "f1": 0.72,
        "selection_bias": {
            "coefficients": {
                "sal_x_clutter": {"coef": 0.05, "ci95_low": 0.01, "ci95_high": 0.09}
            }
        },
    }
    m_b = {
        "f1": 0.78,
        "selection_bias": {
            "coefficients": {
                "sal_x_clutter": {"coef": 0.25, "ci95_low": 0.18, "ci95_high": 0.32}
            }
        },
    }
    sel1 = select_primary_pipeline(m_a, m_b)
    assert sel1["primary_pipeline"] == "candidate_a_omniparser"
    assert sel1["ci_overlap"] is False

    m_b_overlap = {
        "f1": 0.78,
        "selection_bias": {
            "coefficients": {
                "sal_x_clutter": {"coef": 0.08, "ci95_low": 0.04, "ci95_high": 0.12}
            }
        },
    }
    sel2 = select_primary_pipeline(m_a, m_b_overlap)
    assert sel2["primary_pipeline"] == "candidate_b_uied"
    assert sel2["ci_overlap"] is True


def test_element_layout_stats_nesting_and_overlap() -> None:
    boxes = np.array(
        [
            [0, 0, 200, 200],  # 外层大容器
            [10, 10, 90, 90],  # 被外层严格包含 (nesting_depth=1)
            [50, 50, 130, 130],  # 也被外层严格包含，且与框 1 部分重叠但非包含
        ],
        dtype=np.float64,
    )
    stats = compute_element_layout_stats(boxes, img_w=400, img_h=400)
    assert stats["nesting_depth"].tolist() == [0, 1, 1]
    assert np.isclose(stats["area_ratio"].iloc[0], 0.25)
    assert stats["max_iou_non_nested"].iloc[0] == 0.0
    assert stats["max_iou_non_nested"].iloc[1] > 0.1


def test_coverage_matching_and_union_area_and_tolerance() -> None:
    # 模拟 DOM 整行留白真值框 [0, 0, 300, 40]，OCR 紧贴文字框 [10, 5, 110, 35]
    # 其 IoU 远低于 0.5，但在覆盖口径（中心在 GT 内且 >= 80% 面积在 GT 内）下应检出
    gt = np.array([[0, 0, 300, 40], [0, 100, 100, 140]], dtype=np.float64)
    pred = np.array([[10, 5, 110, 35], [80, 100, 180, 140]], dtype=np.float64)
    m_iou5 = match_boxes_iou(gt, pred, iou_threshold=0.5)
    assert m_iou5["n_tp"] == 0
    m_cov = match_boxes_coverage(gt, pred, contain_threshold=0.80)
    assert m_cov["gt_detected"].tolist() == [True, False]
    assert np.isclose(m_cov["recall"], 0.5)

    # 精确并集面积比：两个重叠 50x50 的 100x100 框，在 200x200 图上并集面积应为 17500/40000 = 0.4375
    boxes = np.array([[0, 0, 100, 100], [50, 50, 150, 150]], dtype=np.float64)
    ratio = compute_union_box_area_ratio(boxes, img_w=200, img_h=200)
    assert np.isclose(ratio, 17500.0 / 40000.0, atol=1e-6)

    # 视角容差换算与带容差命中判定
    px_half_deg = screen_deg_to_px(0.5)
    assert 18.0 < px_half_deg < 21.0
    tol = image_tolerance_px_from_deg(0.5, img_w=1920, img_h=1200)
    assert np.isclose(tol, px_half_deg)
    pts = np.array([[50, 50], [115, 50], [130, 50]], dtype=np.float64)
    hits0 = points_hit_any_box_with_tolerance(pts, boxes[:1], tol_px=0.0)
    hits20 = points_hit_any_box_with_tolerance(pts, boxes[:1], tol_px=20.0)
    assert hits0.tolist() == [True, False, False]
    assert hits20.tolist() == [True, True, False]
