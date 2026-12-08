"""T3 双图 VLM 标注工具、加权评测指标与 OCR 字号估计单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from src.annotation.benchmark_prep import (
    ROLES_3_VLM,
    ROLES_7,
    collapse_role_to_a3_3class,
    compute_classification_metrics,
    compute_inter_model_agreement,
    stratified_sample_with_weights,
)
from src.annotation.vlm_annotator import (
    build_dual_images,
    build_role_prompt_texts,
    build_role_prompt_texts_a3,
    estimate_ocr_font_sizes,
    parse_role_output,
    parse_role_output_a3,
)


def test_build_dual_images_dimensions_and_red_box() -> None:
    """验证双图构建对大图缩放、小元素放大及红框绘制的正确性。"""
    img = Image.new("RGB", (1440, 2560), color=(240, 240, 240))
    full_img, crop_img = build_dual_images(
        img,
        box=(100.0, 200.0, 140.0, 230.0),
        full_max_side=560,
        crop_max_side=224,
        crop_min_side=96,
    )
    assert max(full_img.size) == 560
    assert min(crop_img.size) >= 96
    assert max(crop_img.size) <= 224
    # 验证图 1 与图 2 均包含纯红像素（红框）
    arr_f = np.asarray(full_img)
    arr_c = np.asarray(crop_img)
    assert np.any((arr_f[:, :, 0] > 230) & (arr_f[:, :, 1] < 30) & (arr_f[:, :, 2] < 30))
    assert np.any((arr_c[:, :, 0] > 230) & (arr_c[:, :, 1] < 30) & (arr_c[:, :, 2] < 30))


def test_parse_role_output_and_prompt() -> None:
    """验证严格 JSON、Markdown 代码块、裸标签、单字母解析及非法文本返回 None。"""
    assert parse_role_output('{"role": "button_cta"}') == "button_cta"
    assert parse_role_output('```json\n{"role": "heading_title"}\n```') == "heading_title"
    assert parse_role_output("The element is clearly an input_control.") == "input_control"
    assert parse_role_output("F") == "icon"
    assert parse_role_output("unknown_gibberish_xyz") is None

    sys_p, usr_p = build_role_prompt_texts((100, 200, 300, 260), img_w=1000, img_h=1000)
    for role in ROLES_7:
        assert role in sys_p
    assert "center=(0.20, 0.23)" in usr_p


def test_stratified_sample_weights_sum_to_population() -> None:
    """验证分层抽样逆概率权重在每个语义类别上的权重和精确等于总体数量。"""
    rng = np.random.default_rng(42)
    rows = []
    counts = {"body_text": 500, "icon": 200, "navigation": 15}
    for role, n in counts.items():
        for i in range(n):
            rows.append(
                {
                    "id": f"{role}_{i}",
                    "role": role,
                    "clutter_tertile": ["low", "medium", "high"][int(rng.integers(0, 3))],
                }
            )
    df = pd.DataFrame(rows)
    sampled, w_summary = stratified_sample_with_weights(
        df, role_col="role", max_per_role=60, seed=42, clutter_tertile_col="clutter_tertile"
    )
    assert len(sampled[sampled["role"] == "body_text"]) == 60
    assert len(sampled[sampled["role"] == "icon"]) == 60
    assert len(sampled[sampled["role"] == "navigation"]) == 15
    for role, n in counts.items():
        w_sum = sampled.loc[sampled["role"] == role, "sample_weight"].sum()
        assert abs(w_sum - n) < 1e-6
    assert abs(w_summary["population_n"].sum() - len(df)) < 1e-6


def test_weighted_metrics_and_inter_model_agreement() -> None:
    """验证加权分类指标精确还原总体准确率与两模型一致性统计。"""
    # 类别 A（权重 10，全部正确），类别 B（权重 1，全部错误）-> 加权准确率 = 20 / 22
    y_true = ["icon", "icon", "button_cta", "button_cta"]
    y_pred = ["icon", "icon", "icon", "icon"]
    weights = [10.0, 10.0, 1.0, 1.0]
    m_unw = compute_classification_metrics(y_true, y_pred, labels=["icon", "button_cta"])
    m_w = compute_classification_metrics(
        y_true, y_pred, labels=["icon", "button_cta"], sample_weight=weights
    )
    assert abs(m_unw["accuracy"] - 0.5) < 1e-9
    assert abs(m_w["accuracy"] - (20.0 / 22.0)) < 1e-9

    agree = compute_inter_model_agreement(
        ["icon", "button_cta", "body_text", "icon"],
        ["icon", "button_cta", "heading_title", "icon"],
        labels=["icon", "button_cta", "body_text", "heading_title"],
    )
    assert abs(agree["agreement_rate"] - 0.75) < 1e-9
    assert agree["cohens_kappa"] > 0.6


def test_estimate_ocr_font_sizes_viewport_scaling() -> None:
    """验证 OCR 字号在横屏/竖屏下按 1920×1200 等比呈现视口精确换算且非文字为 NaN。"""
    df = pd.DataFrame(
        [
            # 1920x1200 原生图：scale = 1.0 -> bh=40 => screen_px=40
            {"element_type": "text", "y1": 100.0, "y2": 140.0, "img_w": 1920, "img_h": 1200},
            # 1080x1920 竖屏手机：scale = 1200/1920 = 0.625 -> bh=40 => screen_px=25
            {"element_type": "text", "y1": 200.0, "y2": 240.0, "img_w": 1080, "img_h": 1920},
            # 非文字元素应返回 NaN
            {"element_type": "non_text", "y1": 10.0, "y2": 90.0, "img_w": 1920, "img_h": 1200},
        ]
    )
    out = estimate_ocr_font_sizes(df, screen_w=1920.0, screen_h=1200.0, px_per_deg=39.4)
    assert out["has_font_size"].tolist() == [True, True, False]
    assert abs(out.loc[0, "font_size_screen_px"] - 40.0) < 1e-6
    assert abs(out.loc[1, "font_size_screen_px"] - 25.0) < 1e-6
    assert abs(out.loc[0, "font_size_deg"] - (40.0 / 39.4)) < 1e-6
    assert np.isnan(out.loc[2, "font_size_screen_px"])
    assert np.isnan(out.loc[2, "font_size_log"])


def test_a3_3class_prompt_collapse_and_parser() -> None:
    """验证冻结版 A3 三类折叠规则、提示词与输出解析器。"""
    assert collapse_role_to_a3_3class("heading_title") == "text"
    assert collapse_role_to_a3_3class("body_text") == "text"
    assert collapse_role_to_a3_3class("button_cta") == "interactive_control"
    assert collapse_role_to_a3_3class("input_control") == "interactive_control"
    assert collapse_role_to_a3_3class("navigation") == "interactive_control"
    assert collapse_role_to_a3_3class("icon") == "visual_media"
    assert collapse_role_to_a3_3class("image_media") == "visual_media"

    sys_p, usr_p = build_role_prompt_texts_a3((50, 100, 250, 160), img_w=1000, img_h=1000)
    for role in ROLES_3_VLM:
        assert role in sys_p
    assert "A, B, or C" in usr_p

    assert parse_role_output_a3("A") == "text"
    assert parse_role_output_a3("B") == "interactive_control"
    assert parse_role_output_a3("C") == "visual_media"
    assert parse_role_output_a3('{"role": "visual_media"}') == "visual_media"
    assert parse_role_output_a3("invalid_token") is None
