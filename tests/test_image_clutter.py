"""T4 整图层视觉拥挤度与复杂度特征单元测试（合成图像验证）。"""

from __future__ import annotations

import numpy as np
import pytest

from src.features.image_clutter import (
    compute_aim_complexity_metrics,
    compute_all_image_clutter_metrics,
    compute_bravo_farid_clutter,
    compute_edge_density,
    compute_feature_congestion,
    compute_subband_entropy,
    resize_max_side,
    resize_to_viewport,
)


def _make_blank(h: int = 128, w: int = 128, val: int = 240) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def _make_checkerboard(h: int = 128, w: int = 128, tile: int = 8) -> np.ndarray:
    yy, xx = np.indices((h, w))
    pat = ((yy // tile) + (xx // tile)) % 2
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[pat == 0] = (230, 50, 40)
    img[pat == 1] = (30, 140, 230)
    return img


def _make_color_noise(h: int = 128, w: int = 128, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_clutter_monotonicity_blank_vs_cluttered() -> None:
    """空白画布的各项拥挤度应显著低于高密度彩色纹理/噪声图，且无 NaN。"""
    blank = _make_blank()
    checker = _make_checkerboard()
    noise = _make_color_noise()

    m_blank = compute_all_image_clutter_metrics(blank)
    m_checker = compute_all_image_clutter_metrics(checker)
    m_noise = compute_all_image_clutter_metrics(noise)

    for metrics in (m_blank, m_checker, m_noise):
        for key, val in metrics.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                assert np.isfinite(val), f"指标 {key} 出现非有限值: {val}"

    # 空白画布的 Feature Congestion 应精确等于 Rosenholtz (2007) 正则噪声下界：
    # (0.0007 * 0.1 * 0.05)^(1/3) / 0.2088 + 0.001^(1/2) / 0.0269 ≈ 1.24828
    expected_fc_floor = ((0.0007 * 0.1 * 0.05) ** (1.0 / 3.0)) / 0.2088 + (0.001**0.5) / 0.0269
    assert m_blank["feature_congestion"] == pytest.approx(expected_fc_floor, rel=1e-4)

    # Feature Congestion、Subband Entropy、Edge Density、Bravo-Farid 与压缩率均应显著上升
    assert m_checker["feature_congestion"] > m_blank["feature_congestion"] + 0.5
    assert m_noise["feature_congestion"] > m_checker["feature_congestion"] + 1.0
    assert m_noise["subband_entropy"] > m_blank["subband_entropy"] + 1.0
    assert m_blank["edge_density"] == pytest.approx(0.0, abs=1e-6)
    assert m_checker["edge_density"] > 0.05
    assert m_noise["bravo_farid_clutter"] > m_blank["bravo_farid_clutter"]
    assert m_noise["jpeg_complexity_ratio"] > m_blank["jpeg_complexity_ratio"] * 3.0
    assert m_noise["png_complexity_ratio"] > m_blank["png_complexity_ratio"] * 3.0

    # 空白画布留白与主背景占比应为 1.0，噪声图显著下降
    assert m_blank["whitespace_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert m_blank["bg_dominant_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert m_noise["whitespace_ratio"] < 0.2


def test_feature_congestion_linear_identity_and_map_shape() -> None:
    """FC 标量应精确等于三通道加权和，且 fc_map 尺寸与输入图像一致。"""
    img = _make_checkerboard(h=96, w=128, tile=8)
    res = compute_feature_congestion(img, return_maps=True)

    fc_map = res["fc_map"]
    assert fc_map.shape == (96, 128)
    expected = (
        res["fc_color"] / 0.2088
        + res["fc_contrast"] / 0.0660
        + res["fc_orientation"] / 0.0269
    )
    assert res["feature_congestion"] == pytest.approx(expected, rel=1e-5)
    assert float(np.mean(fc_map)) == pytest.approx(res["feature_congestion"], rel=1e-5)


def test_colorfulness_grayscale_vs_vivid() -> None:
    """灰度图的色彩丰富度与饱和度必须为 0，彩色高饱和条纹图显著大于 50。"""
    gray_stripe = np.zeros((100, 100, 3), dtype=np.uint8)
    gray_stripe[:, :50] = 50
    gray_stripe[:, 50:] = 200
    m_gray = compute_aim_complexity_metrics(gray_stripe)
    assert m_gray["colorfulness"] == pytest.approx(0.0, abs=1e-6)
    assert m_gray["hsv_saturation_mean"] == pytest.approx(0.0, abs=1e-6)

    vivid = np.zeros((100, 120, 3), dtype=np.uint8)
    vivid[:, :40] = (255, 0, 0)
    vivid[:, 40:80] = (0, 255, 0)
    vivid[:, 80:] = (0, 0, 255)
    m_vivid = compute_aim_complexity_metrics(vivid)
    assert m_vivid["colorfulness"] > 80.0
    assert m_vivid["hsv_saturation_mean"] == pytest.approx(1.0, abs=1e-6)


def test_symmetry_and_visual_balance() -> None:
    """完全对称图应得到对称性 1.0 与平衡度 1.0，偏置左上角黑块应显著降低。"""
    sym = _make_blank(100, 100, val=255)
    sym[30:70, 30:70] = 20
    m_sym = compute_aim_complexity_metrics(sym)
    assert m_sym["symmetry_lr"] == pytest.approx(1.0, abs=1e-6)
    assert m_sym["visual_balance"] == pytest.approx(1.0, abs=1e-6)

    asym = _make_blank(100, 100, val=255)
    asym[5:45, 5:45] = 0
    m_asym = compute_aim_complexity_metrics(asym)
    assert m_asym["symmetry_lr"] < 0.90
    assert m_asym["visual_balance"] < 0.20


def test_resize_helpers_and_sub_functions() -> None:
    """验证等比缩边、视口缩放及独立子函数对 RGBA / 灰度输入的兼容性。"""
    wide = np.zeros((600, 2400, 3), dtype=np.uint8)
    capped = resize_max_side(wide, max_side=1200)
    assert capped.shape == (300, 1200, 3)

    # 小于 max_side 不放大
    small = np.zeros((200, 300, 3), dtype=np.uint8)
    assert resize_max_side(small, max_side=1200).shape == (200, 300, 3)

    # 视口等比缩放（模拟 mobile 1080x1920 放进 960x600 -> 338x600）
    mobile = np.zeros((1920, 1080, 3), dtype=np.uint8)
    vp = resize_to_viewport(mobile, viewport_w=960, viewport_h=600)
    assert vp.shape == (600, 338, 3)

    # 验证单通道与 RGBA 兼容
    rgba = np.full((64, 64, 4), 128, dtype=np.uint8)
    assert np.isfinite(compute_subband_entropy(rgba))
    assert np.isfinite(compute_edge_density(rgba[:, :, 0]))
    bf = compute_bravo_farid_clutter(rgba)
    assert bf["bravo_farid_clutter"] >= 0.0

    # 验证原版 Rosenholtz 金字塔核与旧 binom5 核两种模式均可正常运行且高度接近
    checker = _make_checkerboard(96, 96, tile=8)
    fc_orig = compute_feature_congestion(checker, pyramid_mode="rosenholtz")["feature_congestion"]
    fc_binom = compute_feature_congestion(checker, pyramid_mode="pyrtools_binom5")["feature_congestion"]
    assert abs(fc_orig - fc_binom) / fc_orig < 0.05
