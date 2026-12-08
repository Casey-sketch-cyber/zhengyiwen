"""T2 元素层图像特征单元测试（使用合成图像严格验证每个特征的解析理论值与边界行为）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from scripts.run_t2_element_features import build_feature_qc_summary, extract_features_for_elements
from src.data.segmentation import bgr_to_cielab_float, ciede2000_vectorized
from src.features.element_features import (
    add_standardized_salience,
    compute_element_visual_features,
    compute_reading_order_ranks,
)


def test_solid_color_block_on_white_matches_theoretical_lab_values() -> None:
    # 200x200 纯白底，中心 60x60 纯红块 (BGR = (0, 0, 255))
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    img[70:130, 70:130] = (0, 0, 255)
    boxes = np.array([[70.0, 70.0, 130.0, 130.0]], dtype=np.float64)

    df = compute_element_visual_features(img, boxes, ring_ratios=(0.02, 0.04, 0.08))
    assert len(df) == 1

    lab_w = bgr_to_cielab_float(np.array([[[255, 255, 255]]], dtype=np.uint8))[0, 0]
    lab_r = bgr_to_cielab_float(np.array([[[0, 0, 255]]], dtype=np.uint8))[0, 0]
    theo_de = float(ciede2000_vectorized(lab_r[None, :], lab_w[None, :])[0])
    theo_dc = float(np.hypot(lab_r[1], lab_r[2]) - np.hypot(lab_w[1], lab_w[2]))
    theo_lum = float(abs(lab_r[0] - lab_w[0]))

    # 2%、4%、8% 环带全部落在纯白背景内，计算结果必须严格匹配解析理论值
    for tag in ("r02", "r04", "r08"):
        assert np.isclose(df[f"delta_e2000_{tag}"].iloc[0], theo_de, atol=1e-4)
        assert np.isclose(df[f"delta_c_{tag}"].iloc[0], theo_dc, atol=1e-4)
        assert np.isclose(df[f"delta_c_abs_{tag}"].iloc[0], abs(theo_dc), atol=1e-4)
        assert np.isclose(df[f"lum_rms_{tag}"].iloc[0], theo_lum, atol=1e-4)
        assert np.isclose(df[f"lum_mean_diff_{tag}"].iloc[0], theo_lum, atol=1e-4)
        assert df[f"ring_area_px_{tag}"].iloc[0] > 0.0

    # 几何特征理论值
    assert np.isclose(df["size_log"].iloc[0], np.log(3600.0 / 40000.0), atol=1e-6)
    assert np.isclose(df["x_norm"].iloc[0], 0.5, atol=1e-6)
    assert np.isclose(df["y_norm"].iloc[0], 0.5, atol=1e-6)
    assert np.isclose(df["dist_topleft"].iloc[0], np.hypot(0.5, 0.5), atol=1e-6)
    assert df["reading_rank"].iloc[0] == 1
    assert df["reading_rank_norm"].iloc[0] == 0.0


def test_hue_difference_and_checkerboard_rms_luminance() -> None:
    # 1) 蓝背景上的红块：存在明显色相差 ΔH* > 50
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[:, :] = (255, 0, 0)  # BGR 纯蓝
    img[70:130, 70:130] = (0, 0, 255)  # BGR 纯红
    df_hue = compute_element_visual_features(img, np.array([[70, 70, 130, 130]], dtype=np.float64))
    assert df_hue["delta_h_r04"].iloc[0] > 50.0

    # 2) 中灰底上的黑白棋盘格块：均值亮度差近 0，但 RMS 亮度对比显著 > 45
    img2 = np.full((200, 200, 3), 119, dtype=np.uint8)
    patch = np.zeros((60, 60, 3), dtype=np.uint8)
    patch[::2, ::2] = 255
    patch[1::2, 1::2] = 255
    img2[70:130, 70:130] = patch
    df_rms = compute_element_visual_features(img2, np.array([[70, 70, 130, 130]], dtype=np.float64))
    assert df_rms["lum_mean_diff_r04"].iloc[0] < 3.0
    assert df_rms["lum_rms_r04"].iloc[0] > 45.0


def test_ring_width_sensitivity_detects_surrounding_border() -> None:
    # 中心 40x40 黑色块，紧贴一圈 6px 纯黑外框（占 2% 环带 = 4px 内），外侧是纯白底（进入 8% 环带 = 16px）
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    img[74:126, 74:126] = 0
    boxes = np.array([[80.0, 80.0, 120.0, 120.0]], dtype=np.float64)
    df = compute_element_visual_features(img, boxes, ring_ratios=(0.02, 0.04, 0.08))
    # 2% 环带（4px）全在黑框内 -> 对比为 0；8% 环带（16px）包含大量白底 -> 对比显著上升
    assert np.isclose(df["delta_e2000_r02"].iloc[0], 0.0, atol=1e-4)
    assert df["delta_e2000_r08"].iloc[0] > df["delta_e2000_r04"].iloc[0] > 10.0


def test_edge_and_fullscreen_boxes_no_nan() -> None:
    img = np.full((100, 100, 3), 200, dtype=np.uint8)
    img[0:20, 0:20] = (0, 0, 255)
    # 贴左上角元素与覆盖整图元素均不得产生 NaN
    boxes = np.array([[0.0, 0.0, 20.0, 20.0], [0.0, 0.0, 100.0, 100.0]], dtype=np.float64)
    df = compute_element_visual_features(img, boxes)
    assert not df.isna().any().any()
    assert df["delta_e2000_r04"].iloc[0] > 30.0
    assert np.isclose(df["delta_e2000_r04"].iloc[1], 0.0, atol=1e-6)
    assert df["ring_area_px_r04"].iloc[1] == 0.0


def test_reading_order_ranks_and_salience_standardization() -> None:
    boxes = np.array(
        [
            [200, 102, 280, 132],  # 第 2 行右 -> rank 4
            [150, 14, 230, 44],    # 第 1 行右 -> rank 2
            [20, 100, 100, 130],   # 第 2 行左 -> rank 3
            [10, 10, 90, 40],      # 第 1 行左 -> rank 1
        ],
        dtype=np.float64,
    )
    ranks = compute_reading_order_ranks(boxes)
    assert ranks.tolist() == [4, 2, 3, 1]

    # 标准化后 salience_z 应均值 0、标准差 1，且高对比块 > 低对比块
    img = np.full((200, 320, 3), 255, dtype=np.uint8)
    img[10:40, 10:90] = (0, 0, 255)      # 强对比红块
    img[14:44, 150:230] = (230, 230, 230)  # 弱对比浅灰
    img[100:130, 20:100] = (128, 128, 128)
    img[102:132, 200:280] = (0, 0, 0)    # 强对比黑块
    df = add_standardized_salience(compute_element_visual_features(img, boxes))
    assert np.isclose(df["salience_z"].mean(), 0.0, atol=1e-9)
    assert np.isclose(df["salience_z"].std(ddof=0), 1.0, atol=1e-9)
    # 强对比黑块与红块均应显著高于弱对比浅灰块
    assert df["salience_z"].iloc[3] > df["salience_z"].iloc[1]
    assert df["salience_z"].iloc[0] > df["salience_z"].iloc[1]


def test_end_to_end_pipeline_on_synthetic_image(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rgb = np.full((120, 160, 3), 255, dtype=np.uint8)
    rgb[10:40, 10:50] = (255, 0, 0)
    rgb[60:90, 80:130] = (200, 200, 200)
    Image.fromarray(rgb).save(img_dir / "syn_01.png")

    elem_df = pd.DataFrame(
        [
            {"image_name": "syn_01.png", "category": "web", "element_id": 0, "element_type": "non_text", "x1": 10.0, "y1": 10.0, "x2": 50.0, "y2": 40.0},
            {"image_name": "syn_01.png", "category": "web", "element_id": 1, "element_type": "text", "x1": 80.0, "y1": 60.0, "x2": 130.0, "y2": 90.0},
        ]
    )
    out_df = extract_features_for_elements(elem_df, img_dir, ckpt_dir=tmp_path / "ckpt", chunk_size=1)
    assert len(out_df) == 2
    assert "salience_z" in out_df.columns
    assert "salience_p90_z" in out_df.columns
    qc = build_feature_qc_summary(out_df, seed=42)
    assert qc["n_elements"] == 2
    assert qc["n_images"] == 1
    assert (qc["stats_df"]["missing_rate"] == 0.0).all()


def test_salience_p90_loose_box_invariance() -> None:
    """宽松边界框含 80% 留白时，均值 ΔE 被严重稀释，但第 90 百分位 ΔE/亮度差应保持接近满对比理论值。"""
    img = np.full((200, 300, 3), 255, dtype=np.uint8)
    # 黑色笔划块：宽 20 × 高 20（400 像素）
    img[90:110, 100:120] = (0, 0, 0)
    # 框 1：紧贴黑块；框 2：宽松框（宽 100 × 高 20，含 80% 白色留白，黑像素占 20%）
    boxes = np.array(
        [
            [100.0, 90.0, 120.0, 110.0],
            [100.0, 90.0, 200.0, 110.0],
        ],
        dtype=np.float64,
    )
    df = add_standardized_salience(compute_element_visual_features(img, boxes, ring_ratios=(0.04,)))
    # 宽松框的均值 ΔE2000 被白底拉低到不到紧框的一半
    assert df["delta_e2000_r04"].iloc[1] < 0.5 * df["delta_e2000_r04"].iloc[0]
    # 但第 90 百分位（因黑像素占 20% > 10%）应几乎完全不受留白稀释影响（均接近 100）
    assert df["delta_e2000_p90_r04"].iloc[0] > 95.0
    assert df["delta_e2000_p90_r04"].iloc[1] > 95.0
    assert df["lum_diff_p90_r04"].iloc[1] > 95.0
    assert np.isfinite(df["salience_p90_z"]).all()

