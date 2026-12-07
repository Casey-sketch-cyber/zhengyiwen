"""T3 公开语义标注基准标签映射与评测指标单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.annotation.benchmark_prep import (
    ROLES_7,
    ROLES_RICO_EVAL,
    collapse_role_for_rico_eval,
    compute_classification_metrics,
    evaluate_by_clutter_tertiles,
    load_t3_role_config,
    map_rico_label_to_role,
    map_webui_labels_to_role,
)


def test_rico_25_labels_mapping_complete_and_valid() -> None:
    cfg = load_t3_role_config()
    mapping = cfg["rico_component_label_map"]
    # Rico-Semantics 共 25 个官方组件类
    assert len(mapping) == 25

    for raw_lbl, mapped in mapping.items():
        res = map_rico_label_to_role(raw_lbl, cfg)
        assert res == mapped
        if res is not None:
            assert res in ROLES_7
            collapsed = collapse_role_for_rico_eval(res, cfg)
            assert collapsed in ROLES_RICO_EVAL

    assert map_rico_label_to_role("Text Button", cfg) == "button_cta"
    assert map_rico_label_to_role("Background Image", cfg) is None
    assert collapse_role_for_rico_eval("heading_title", cfg) == "text_content"
    assert collapse_role_for_rico_eval("body_text", cfg) == "text_content"


def test_webui_priority_mapping_and_icon_size_refinement() -> None:
    cfg = load_t3_role_config()
    # 多标签优先级：heading > link；button > StaticText；img 小面积 -> icon，大面积 -> image_media
    assert map_webui_labels_to_role(["heading", "link"], config=cfg) == "heading_title"
    assert map_webui_labels_to_role(["button", "StaticText"], config=cfg) == "button_cta"
    assert map_webui_labels_to_role(["navigation", "link"], config=cfg) == "navigation"
    assert map_webui_labels_to_role(["textbox"], config=cfg) == "input_control"
    assert map_webui_labels_to_role(["img", "link"], area_ratio=0.05, config=cfg) == "image_media"
    assert map_webui_labels_to_role(["svg"], area_ratio=0.001, config=cfg) == "icon"
    assert map_webui_labels_to_role(["StaticText"], config=cfg) == "body_text"
    # 纯结构/不可见标签返回 None
    assert map_webui_labels_to_role(["LineBreak", "generic"], config=cfg) is None


def test_classification_metrics_and_clutter_tertiles() -> None:
    y_true = ["heading_title", "body_text", "button_cta", "icon", "image_media"] * 4
    y_pred = list(y_true)
    # 完美预测应得 kappa == 1.0, accuracy == 1.0, macro_f1 == 1.0
    m_perf = compute_classification_metrics(y_true, y_pred)
    assert np.isclose(m_perf["accuracy"], 1.0)
    assert np.isclose(m_perf["cohens_kappa"], 1.0)
    assert np.isclose(m_perf["macro_f1"], 1.0)

    # 植入 20% 误差测试三分位评估（低/中/高拥挤组）
    rows = []
    for img_i in range(9):
        cl = float(img_i)  # 0..2 low, 3..5 medium, 6..8 high
        for k, lbl in enumerate(["body_text", "button_cta", "icon", "image_media"]):
            # 高拥挤组故意错 1 条，其余全对
            pred = "icon" if (img_i >= 6 and k == 0) else lbl
            rows.append(
                {
                    "image_id": f"im_{img_i}",
                    "clutter_z": cl,
                    "role_true": lbl,
                    "role_pred": pred,
                }
            )
    df = pd.DataFrame(rows)
    t_res = evaluate_by_clutter_tertiles(df, "role_true", "role_pred")
    assert np.isclose(t_res["tertiles"]["low"]["accuracy"], 1.0)
    assert np.isclose(t_res["tertiles"]["medium"]["accuracy"], 1.0)
    assert np.isclose(t_res["tertiles"]["high"]["accuracy"], 0.75)
    assert np.isclose(t_res["high_minus_low_accuracy"], -0.25)
