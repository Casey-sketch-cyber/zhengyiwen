"""T1b 垂直偏移诊断模块单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.vertical_offset import (
    apply_vertical_screen_transform,
    compute_top_bottom_oob_asymmetry,
    decide_vertical_offset_verdict,
    run_permutation_null_test,
)


def test_apply_vertical_screen_transform_scaling() -> None:
    """竖屏 1080x1920 图像高度是 1200 的 1.6 倍，屏幕偏移 +50 px 应对应图像 +80 px。"""
    y0 = np.array([100.0, 960.0])
    y_shift = apply_vertical_screen_transform(y0, img_w=1080, img_h=1920, dy_screen=50.0, scale_y=1.0)
    assert np.allclose(y_shift - y0, 80.0)

    # 仿射缩放在原点 (screen_y=0) 处应仅等于 dy_screen 的图像映射值
    y_aff = apply_vertical_screen_transform(np.array([0.0]), img_w=1920, img_h=1200, dy_screen=30.0, scale_y=0.95)
    assert np.isclose(y_aff[0], 30.0)


def test_permutation_null_detects_planted_offset() -> None:
    """在合成数据中植入 +40 px 偏移，置换检验应准确识别出真实偏移。"""
    rng = np.random.default_rng(7)
    recs = []
    for _ in range(12):
        # 每张图随机放置 3 个不同纵坐标的文本框
        ys = rng.uniform(150, 950, size=3)
        xs = rng.uniform(200, 1600, size=3)
        boxes = np.column_stack([xs - 60, ys - 18, xs + 60, ys + 18])
        # 真实注视点系统性偏上 40 px（故 +40 移回框内）
        fix_x = np.repeat(xs, 15) + rng.normal(0, 10, size=45)
        fix_y = np.repeat(ys, 15) - 40.0 + rng.normal(0, 5, size=45)
        recs.append(
            {
                "xs": fix_x,
                "ys": fix_y,
                "nx": fix_x / 1920.0,
                "ny": fix_y / 1200.0,
                "w": 1920,
                "h": 1200,
                "boxes": boxes,
            }
        )
    res = run_permutation_null_test(
        {"web": recs}, dy_grid=(-40, -20, 0, 20, 40, 60), n_permutations=20, seed=42
    )
    assert res["peak_dy_screen_px"] == 40
    assert res["is_real_offset"] is True


def test_top_bottom_oob_asymmetry() -> None:
    """验证上下边缘超界率不对称统计。"""
    meta = pd.DataFrame({"image_name": ["a.png"], "height": [1000]})
    fix = pd.DataFrame(
        {
            "image_name": ["a.png"] * 5,
            "category": ["web"] * 5,
            "fpogy_px": [-10.0, -5.0, 200.0, 500.0, 1050.0],
            "fpogy_norm": [-0.01, -0.005, 0.2, 0.5, 1.05],
        }
    )
    res = compute_top_bottom_oob_asymmetry(fix, meta)
    assert res["overall"]["img_top_oob_count"] == 2
    assert res["overall"]["img_bot_oob_count"] == 1
    assert np.isclose(res["overall"]["img_top_to_bot_ratio"], 2.0)


def test_decide_vertical_offset_verdict_all_three_branches() -> None:
    """验证预定判定树的三个分支完全符合 discussion-gate1 结论。"""
    v1 = decide_vertical_offset_verdict(False, 10, 0.5, 40.0, 0.3, 0.3)
    assert v1["verdict"] == "layout_artifact"
    assert v1["primary_tolerance_deg"] == 0.5

    v2 = decide_vertical_offset_verdict(True, 45, 0.90, 20.0, 0.42, 0.43)
    assert v2["verdict"] == "presentation_geometry_error"
    assert v2["primary_coords"] == "global_affine_corrected_fpog"
    assert v2["primary_tolerance_deg"] == 0.5

    v3 = decide_vertical_offset_verdict(True, 45, 0.65, 55.0, 0.38, 0.44)
    assert v3["verdict"] == "calibration_drift"
    assert v3["primary_coords"] == "raw_fpog"
    assert v3["primary_tolerance_deg"] == 1.0
