"""T6 预注册分析表构建核心规则单元测试（对应 docs/PREREGISTRATION.md §1–§2、§3.6）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.analysis_table import (
    apply_global_affine_screen_y,
    attribute_points_to_elements,
    build_preregistered_analysis_tables,
    compute_grid_shannon_entropy,
    compute_trial_start_points,
)


def test_global_affine_screen_y_matches_prereg() -> None:
    """验证全局纵向仿射校正 y' = 0.970*y + 66.0（屏幕高 1200 px）。"""
    ny = np.array([0.0, 0.5, 1.0])
    ny_corr = apply_global_affine_screen_y(ny)
    expected = np.array([66.0, 0.970 * 600.0 + 66.0, 0.970 * 1200.0 + 66.0]) / 1200.0
    np.testing.assert_allclose(ny_corr, expected, atol=1e-12)


def test_attribute_points_leaf_priority_and_tiebreak() -> None:
    """验证单一归属规则：0.5° 容差、叶节点优先、边界距离最小、中心距离破平局。"""
    # 框 0：大容器 [0, 0, 200, 200]（非叶）；框 1：子叶 [10, 10, 50, 50]；框 2：重叠叶 [30, 10, 90, 50]
    boxes = np.array(
        [
            [0.0, 0.0, 200.0, 200.0],
            [10.0, 10.0, 50.0, 50.0],
            [30.0, 10.0, 90.0, 50.0],
        ]
    )
    is_leaf = np.array([False, True, True])
    pts = np.array(
        [
            [20.0, 30.0],  # 落在框 0 和叶框 1 内 -> 叶优先选框 1
            [40.0, 30.0],  # 同时在叶框 1 (中心 30,30, 距10) 与叶框 2 (中心 60,30, 距20) 内 -> 选框 1
            [48.0, 30.0],  # 同时在叶框 1 (中心 30,30, 距18) 与叶框 2 (中心 60,30, 距12) 内 -> 选框 2
            [150.0, 150.0],  # 只在非叶框 0 内 -> 候选中无叶节点 -> 选框 0
            [205.0, 150.0],  # 距框 0 边界 5 px <= tol 10 px -> 选框 0
            [250.0, 150.0],  # 距所有框 > 10 px -> 无归属 (-1)
        ]
    )
    got = attribute_points_to_elements(pts, boxes, is_leaf, tol_px=10.0)
    assert got.tolist() == [1, 1, 2, 0, 0, -1]


def test_trial_start_three_level_fallback() -> None:
    """验证三级回退起点：本试次 <80 ms 最晚残留 -> 上一试次末次有效 -> 屏幕中心。"""
    trials = pd.DataFrame(
        [
            {"image_name": "img1", "category": "web", "block": "b1", "participant_id": "p1"},
            {"image_name": "img2", "category": "web", "block": "b1", "participant_id": "p1"},
            {"image_name": "img3", "category": "web", "block": "b1", "participant_id": "p1"},
        ]
    )
    fix = pd.DataFrame(
        [
            # img1：无 <80 ms 残留，也无上一试次 -> 回退屏幕中心 (960, 600), has_observed_start=0
            {
                "image_name": "img1",
                "block": "b1",
                "participant_id": "p1",
                "fixation_order": 1,
                "fpogx_norm": 0.25,
                "fpogy_norm": 0.50,
                "onset_sec": 0.20,
            },
            # img2：无 <80 ms 残留 -> 继承 img1 末次有效注视 (0.25*1920=480, 0.97*600+66=648)
            {
                "image_name": "img2",
                "block": "b1",
                "participant_id": "p1",
                "fixation_order": 1,
                "fpogx_norm": 0.80,
                "fpogy_norm": 0.20,
                "onset_sec": 0.30,
            },
            # img3：两条 <80 ms 残留 -> 取最晚一条 (0.06s, x=0.60, y=0.10)
            {
                "image_name": "img3",
                "block": "b1",
                "participant_id": "p1",
                "fixation_order": 1,
                "fpogx_norm": 0.10,
                "fpogy_norm": 0.10,
                "onset_sec": 0.01,
            },
            {
                "image_name": "img3",
                "block": "b1",
                "participant_id": "p1",
                "fixation_order": 2,
                "fpogx_norm": 0.60,
                "fpogy_norm": 0.10,
                "onset_sec": 0.06,
            },
        ]
    )
    out = compute_trial_start_points(trials, fix)
    assert out["has_observed_start"].tolist() == [0, 1, 1]
    assert out["start_source"].tolist() == ["screen_center", "prev_trial_last", "residual_lt80ms"]
    assert abs(out.loc[0, "start_x_scr"] - 960.0) < 1e-6
    assert abs(out.loc[0, "start_y_scr"] - 600.0) < 1e-6
    assert abs(out.loc[1, "start_x_scr"] - 480.0) < 1e-6
    assert abs(out.loc[1, "start_y_scr"] - (0.970 * 600.0 + 66.0)) < 1e-6
    assert abs(out.loc[2, "start_x_scr"] - (0.60 * 1920.0)) < 1e-6
    assert abs(out.loc[2, "start_y_scr"] - (0.970 * 120.0 + 66.0)) < 1e-6


def test_grid_shannon_entropy_theoretical_values() -> None:
    """验证香农熵：全落同一格为 0 bit；均匀落 4 格为 2.0 bit。"""
    pts_one = np.array([[10.0, 10.0], [15.0, 12.0], [18.0, 19.0]])
    assert abs(compute_grid_shannon_entropy(pts_one, 0.0, 0.0, cell_px=50.0) - 0.0) < 1e-12
    pts_four = np.array([[10.0, 10.0], [60.0, 10.0], [10.0, 60.0], [60.0, 60.0]])
    assert abs(compute_grid_shannon_entropy(pts_four, 0.0, 0.0, cell_px=50.0) - 2.0) < 1e-12


def test_build_preregistered_tables_end_to_end(tmp_path) -> None:
    """在合成迷你 UEyes 中间表上端到端验证排除规则、风险集移出、S1=0.42s、font_z=0 与 Cox 关键元素。"""
    interim = tmp_path / "interim"
    out_dir = tmp_path / "processed"
    interim.mkdir()

    # 两张 1920x1200 图像：img_ok 有 4 个保留元素 + 1 个过小碎块；img_lt3 只有 2 个元素（应进熵模型、不进元素层）
    pd.DataFrame(
        [
            {"Image Name": "img_ok", "Category": "web", "Block": "b1", "Train/Test": "Train", "width": 1920, "height": 1200, "n_viewers": 2},
            {"Image Name": "img_lt3", "Category": "poster", "Block": "b1", "Train/Test": "Train", "width": 1920, "height": 1200, "n_viewers": 1},
        ]
    ).to_parquet(interim / "ueyes_images.parquet", index=False)

    # 3 个试次：p1-img_ok 有效(>=2s)，p2-img_ok 追踪失败(<2s 应剔除)，p1-img_lt3 有效(>=2s 进熵不进元素层)
    pd.DataFrame(
        [
            {"image_name": "img_ok", "category": "web", "block": "b1", "participant_id": "p1", "n_valid_fix": 3, "n_in_bounds_fix": 3},
            {"image_name": "img_ok", "category": "web", "block": "b1", "participant_id": "p2", "n_valid_fix": 1, "n_in_bounds_fix": 1},
            {"image_name": "img_lt3", "category": "poster", "block": "b1", "participant_id": "p1", "n_valid_fix": 2, "n_in_bounds_fix": 2},
        ]
    ).to_parquet(interim / "ueyes_trials.parquet", index=False)

    # 注意 y_corr = 0.97*y + 66 -> 若目标校正后 y_corr=200，则原始 y=(200-66)/0.97=138.144
    y_for_200 = (200.0 - 66.0) / 0.970 / 1200.0
    y_for_600 = (600.0 - 66.0) / 0.970 / 1200.0
    pd.DataFrame(
        [
            # p1 img_ok: 0.02s 残留落在元素 0（不应终止风险集！），0.30s(S1) 命中元素 1（时长 1.5s），1.80s(S3) 命中元素 2（时长 1.2s）-> 总有效时长 2.7s >= 2.0s
            {"image_name": "img_ok", "category": "web", "block": "b1", "participant_id": "p1", "fpogid": 1, "fixation_order": 1, "fpogx_norm": 200 / 1920, "fpogy_norm": y_for_200, "fpogx_px": 200.0, "fpogy_px": 138.0, "fpog_in_bounds": True, "bpogx_px": 200.0, "bpogy_px": 138.0, "bpog_in_bounds": True, "onset_sec": 0.02, "duration_sec": 0.05, "end_sec": 0.07},
            {"image_name": "img_ok", "category": "web", "block": "b1", "participant_id": "p1", "fpogid": 2, "fixation_order": 2, "fpogx_norm": 600 / 1920, "fpogy_norm": y_for_200, "fpogx_px": 600.0, "fpogy_px": 138.0, "fpog_in_bounds": True, "bpogx_px": 600.0, "bpogy_px": 138.0, "bpog_in_bounds": True, "onset_sec": 0.30, "duration_sec": 1.50, "end_sec": 1.80},
            {"image_name": "img_ok", "category": "web", "block": "b1", "participant_id": "p1", "fpogid": 3, "fixation_order": 3, "fpogx_norm": 1000 / 1920, "fpogy_norm": y_for_600, "fpogx_px": 1000.0, "fpogy_px": 550.0, "fpog_in_bounds": True, "bpogx_px": 1000.0, "bpogy_px": 550.0, "bpog_in_bounds": True, "onset_sec": 1.80, "duration_sec": 1.20, "end_sec": 3.00},
            # p2 img_ok: 总有效时长仅 0.5s < 2.0s -> 应剔除
            {"image_name": "img_ok", "category": "web", "block": "b1", "participant_id": "p2", "fpogid": 10, "fixation_order": 1, "fpogx_norm": 600 / 1920, "fpogy_norm": y_for_200, "fpogx_px": 600.0, "fpogy_px": 138.0, "fpog_in_bounds": True, "bpogx_px": 600.0, "bpogy_px": 138.0, "bpog_in_bounds": True, "onset_sec": 0.40, "duration_sec": 0.50, "end_sec": 0.90},
            # p1 img_lt3: 总有效时长 2.5s >= 2.0s -> 进熵模型，不进元素层
            {"image_name": "img_lt3", "category": "poster", "block": "b1", "participant_id": "p1", "fpogid": 20, "fixation_order": 1, "fpogx_norm": 500 / 1920, "fpogy_norm": y_for_200, "fpogx_px": 500.0, "fpogy_px": 138.0, "fpog_in_bounds": True, "bpogx_px": 500.0, "bpogy_px": 138.0, "bpog_in_bounds": True, "onset_sec": 0.50, "duration_sec": 2.50, "end_sec": 3.00},
        ]
    ).to_parquet(interim / "ueyes_fixations.parquet", index=False)

    # 元素：img_ok 有 0(text,高40), 1(text,高80->关键元素!), 2(non_text), 3(face), 4(过小碎块 area_ratio=0.0001 应剔除)
    elems_rows = [
        {"image_name": "img_ok", "element_id": 0, "element_type": "text", "x1": 150.0, "y1": 180.0, "x2": 250.0, "y2": 220.0, "area_ratio": 0.01},
        {"image_name": "img_ok", "element_id": 1, "element_type": "text", "x1": 550.0, "y1": 160.0, "x2": 750.0, "y2": 240.0, "area_ratio": 0.02},
        {"image_name": "img_ok", "element_id": 2, "element_type": "non_text", "x1": 950.0, "y1": 550.0, "x2": 1050.0, "y2": 650.0, "area_ratio": 0.015},
        {"image_name": "img_ok", "element_id": 3, "element_type": "face", "x1": 1400.0, "y1": 800.0, "x2": 1500.0, "y2": 900.0, "area_ratio": 0.012},
        {"image_name": "img_ok", "element_id": 4, "element_type": "text", "x1": 10.0, "y1": 10.0, "x2": 20.0, "y2": 20.0, "area_ratio": 0.0001},
        {"image_name": "img_lt3", "element_id": 0, "element_type": "text", "x1": 400.0, "y1": 150.0, "x2": 600.0, "y2": 250.0, "area_ratio": 0.02},
        {"image_name": "img_lt3", "element_id": 1, "element_type": "non_text", "x1": 800.0, "y1": 400.0, "x2": 1000.0, "y2": 600.0, "area_ratio": 0.03},
    ]
    edf = pd.DataFrame(elems_rows)
    edf.to_parquet(interim / "ueyes_elements.parquet", index=False)

    # 配套特征、拥挤、DeepGaze 与 OCR 字号表
    fdf = pd.DataFrame(
        [
            {
                "image_name": r["image_name"],
                "element_id": r["element_id"],
                "salience_z": float(i),
                "salience_p90_z": float(i),
                "size_log": float(np.log(r["area_ratio"])),
                "x_norm": 0.5 * (r["x1"] + r["x2"]) / 1920.0,
                "y_norm": 0.5 * (r["y1"] + r["y2"]) / 1200.0,
                "dist_topleft": float(np.hypot(0.5 * (r["x1"] + r["x2"]) / 1920.0, 0.5 * (r["y1"] + r["y2"]) / 1200.0)),
                "delta_c_abs_r04": float(i + 1),
                "delta_h_r04": float(i + 2),
                "delta_e2000_r04": float(i + 3),
                "lum_rms_r04": float(i + 4),
            }
            for i, r in enumerate(elems_rows)
        ]
    )
    fdf.to_parquet(interim / "ueyes_element_features.parquet", index=False)

    pd.DataFrame(
        [
            {"image_name": "img_ok", "ui_type": "web", "feature_congestion": 3.5},
            {"image_name": "img_lt3", "ui_type": "poster", "feature_congestion": 5.5},
        ]
    ).to_parquet(interim / "ueyes_image_clutter.parquet", index=False)

    pd.DataFrame(
        [
            {
                "image_name": r["image_name"],
                "element_id": r["element_id"],
                "ring_clutter_z": float(i),
                "deep_saliency_log_z": float(i) * 0.5,
                "deep_saliency_z": float(i) * 0.5,
            }
            for i, r in enumerate(elems_rows)
        ]
    ).to_parquet(interim / "ueyes_element_clutter_saliency.parquet", index=False)

    pd.DataFrame(
        [
            {
                "image_name": r["image_name"],
                "element_id": r["element_id"],
                "has_font_size": r["element_type"] == "text",
                "font_size_raw_px": (r["y2"] - r["y1"]) if r["element_type"] == "text" else np.nan,
                "font_size_screen_px": (r["y2"] - r["y1"]) if r["element_type"] == "text" else np.nan,
                "font_size_log": float(np.log(r["y2"] - r["y1"])) if r["element_type"] == "text" else np.nan,
            }
            for r in elems_rows
        ]
    ).to_parquet(interim / "ueyes_ocr_font_sizes.parquet", index=False)

    summary = build_preregistered_analysis_tables(interim, out_dir)
    assert summary["counts"]["n_trials_dropped_lt2s"] == 1
    assert summary["counts"]["n_images_dropped_lt3_elem"] == 1
    assert summary["counts"]["n_images_h5_entropy"] == 2
    assert summary["counts"]["n_images_elem_analysis"] == 1

    risk = pd.read_parquet(out_dir / "analysis_table.parquet")
    # 仅保留 p1-img_ok 的 4 个保留元素：
    # el0 (残留落于此但未在 >=0.08s 命中 -> 4 行全 0，is_start_element=1)
    # el1 (S1 0.30s 命中 -> 仅 1 行 [S1=1]，之后移出风险集！)
    # el2 (S3 1.80s 命中 -> 3 行 [S1=0, S2=0, S3=1])
    # el3 (未命中 -> 4 行全 0)
    assert len(risk) == 4 + 1 + 3 + 4
    el0 = risk[risk["element_id"] == 0]
    assert len(el0) == 4 and el0["first_fix"].sum() == 0 and (el0["is_start_element"] == 1).all()
    el1 = risk[risk["element_id"] == 1]
    assert el1["slice"].tolist() == ["S1"] and el1["first_fix"].tolist() == [1]
    assert abs(float(el1["slice_eff_duration"].iloc[0]) - 0.42) < 1e-6
    el2 = risk[risk["element_id"] == 2]
    assert el2["slice"].tolist() == ["S1", "S2", "S3"] and el2["first_fix"].tolist() == [0, 0, 1]
    # 非文本/人脸 font_z 必须精确为 0
    assert (risk.loc[risk["type"] != "text", "font_z"] == 0.0).all()

    cox = pd.read_parquet(out_dir / "t6_h5_key_element_cox.parquet")
    assert len(cox) == 1
    # el1 行高 80 > el0 行高 40 -> 关键元素必为 1，t = 0.30 - 0.08 = 0.22, event = 1
    assert int(cox.loc[0, "key_element_id"]) == 1
    assert int(cox.loc[0, "event"]) == 1
    assert abs(float(cox.loc[0, "t"]) - 0.22) < 1e-6
