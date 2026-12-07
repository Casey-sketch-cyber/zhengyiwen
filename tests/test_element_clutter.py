"""T4 元素环带拥挤、深度显著性元素聚合与 VIF 单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.element_clutter import (
    aggregate_saliency_to_elements,
    compute_element_ring_clutter,
    compute_vif_table,
)


def test_element_ring_clutter_exact_values() -> None:
    """构造已知分块常数 fc_map，验证框内与环带均值精确等于理论值。"""
    fc_map = np.full((100, 100), 2.0, dtype=np.float64)
    # 中心框 [40:60, 40:60] 设为 10.0，周围 4% 环带（4 px 外扩）仍为 2.0
    fc_map[40:60, 40:60] = 10.0
    boxes = np.array([[40.0, 40.0, 60.0, 60.0]], dtype=np.float64)

    res = compute_element_ring_clutter(fc_map, boxes, orig_w=100, orig_h=100)
    assert res["elem_fc_mean"].iloc[0] == pytest.approx(10.0, rel=1e-6)
    assert res["ring_clutter_r02"].iloc[0] == pytest.approx(2.0, rel=1e-6)
    assert res["ring_clutter_r04"].iloc[0] == pytest.approx(2.0, rel=1e-6)
    assert res["ring_clutter_r08"].iloc[0] == pytest.approx(2.0, rel=1e-6)


def test_aggregate_saliency_uniform_vs_hotspot() -> None:
    """均匀显著图下任意框相对密度为 1.0；热点框应显著高于背景框且总质量守恒。"""
    uniform_logd = np.zeros((100, 100), dtype=np.float64)
    boxes = np.array([[0.0, 0.0, 50.0, 100.0], [50.0, 0.0, 100.0, 100.0]], dtype=np.float64)
    res_u = aggregate_saliency_to_elements(uniform_logd, boxes, orig_w=100, orig_h=100)
    assert res_u["deep_saliency_mean"].iloc[0] == pytest.approx(1.0, rel=1e-6)
    assert res_u["deep_saliency_mass"].sum() == pytest.approx(1.0, rel=1e-6)

    hot_logd = np.zeros((100, 100), dtype=np.float64)
    hot_logd[:, :50] = 2.0  # 左半图密度是右半图的 exp(2) ≈ 7.389 倍
    res_h = aggregate_saliency_to_elements(hot_logd, boxes, orig_w=100, orig_h=100)
    ratio = res_h["deep_saliency_mean"].iloc[0] / res_h["deep_saliency_mean"].iloc[1]
    assert ratio == pytest.approx(np.exp(2.0), rel=1e-5)
    assert res_h["deep_saliency_mass"].sum() == pytest.approx(1.0, rel=1e-6)


def test_compute_vif_table_orthogonal_vs_collinear() -> None:
    """正交随机变量 VIF 应接近 1，强共线性变量 VIF 应显著超过 5。"""
    rng = np.random.default_rng(42)
    n = 2000
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = 0.95 * x1 + 0.1 * rng.normal(size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})

    v_orth = compute_vif_table(df, ["x1", "x2"], model_name="orth")
    assert all(v_orth["vif"] < 1.05)
    assert all(v_orth["pass_lt_5"])

    v_coll = compute_vif_table(df, ["x1", "x2", "x3"], model_name="coll")
    vif_x1 = float(v_coll.loc[v_coll["feature"] == "x1", "vif"].iloc[0])
    assert vif_x1 > 50.0
    assert not bool(v_coll.loc[v_coll["feature"] == "x1", "pass_lt_5"].iloc[0])
