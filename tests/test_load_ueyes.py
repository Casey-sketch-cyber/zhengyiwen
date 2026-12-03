"""T1 数据读取与审计核心逻辑单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data.load_ueyes import (
    assign_time_slice,
    build_ueyes_interim_tables,
    compute_box_nesting_and_overlap,
    compute_ocr_box_iou_audit,
    map_screen_to_image_coords,
    parse_log_filename,
    parse_segmentation_json,
    run_shift_alignment_test,
)


def test_map_screen_to_image_coords_pillarbox_portrait() -> None:
    """竖屏移动端截图在 1920x1200 显示器上应左右居中填充黑边。"""
    # 图像 600x1200，在 1920x1200 上左右各留 (1920-600)/2 = 660 px
    # 屏幕中心 (0.5, 0.5) 必须映射到图像中心 (300, 600)
    res = map_screen_to_image_coords(
        norm_x=np.array([0.5, 0.0, 660 / 1920]),
        norm_y=np.array([0.5, 0.5, 0.0]),
        img_w=600,
        img_h=1200,
        screen_w=1920,
        screen_h=1200,
    )
    assert np.isclose(res["img_x"][0], 300.0)
    assert np.isclose(res["img_y"][0], 600.0)
    assert bool(res["in_bounds"][0]) is True
    # 屏幕最左侧 (0.0, 0.5) 落在左侧黑边区域，应超界
    assert res["img_x"][1] < 0.0
    assert bool(res["in_bounds"][1]) is False
    # 图像左边界对应屏幕归一化坐标 660/1920
    assert np.isclose(res["img_x"][2], 0.0)
    assert bool(res["in_bounds"][2]) is True


def test_map_screen_to_image_coords_letterbox_ultrawide() -> None:
    """超宽截图在 1920x1200 显示器上应上下居中填充黑边。"""
    # 图像 1920x600，上下各留 300 px
    res = map_screen_to_image_coords(
        norm_x=np.array([0.5, 0.5]),
        norm_y=np.array([0.5, 0.0]),
        img_w=1920,
        img_h=600,
    )
    assert np.isclose(res["img_x"][0], 960.0)
    assert np.isclose(res["img_y"][0], 300.0)
    assert bool(res["in_bounds"][0]) is True
    assert res["img_y"][1] < 0.0
    assert bool(res["in_bounds"][1]) is False


def test_assign_time_slice_mutually_exclusive() -> None:
    """按起始时刻应归入唯一互斥时间片并剔除早于最小阈值或超时的注视。"""
    onsets = np.array([-0.1, 0.05, 0.08, 0.499, 0.5, 1.0, 2.99, 3.0, 7.0, 7.2])
    slices = assign_time_slice(onsets, min_onset_sec=0.08)
    expected = [
        None,
        None,
        "0-0.5s",
        "0-0.5s",
        "0.5-1s",
        "1-3s",
        "1-3s",
        "3-7s",
        "3-7s",
        None,
    ]
    assert list(slices) == expected


def test_compute_box_nesting_and_overlap() -> None:
    """父容器包含子元素时，父容器不应为叶节点且子元素嵌套深度为 1。"""
    boxes = np.array(
        [
            [0, 0, 100, 100],  # 父容器
            [10, 10, 50, 50],  # 子元素（完全在父容器内）
            [200, 200, 250, 250],  # 独立元素
        ],
        dtype=np.float64,
    )
    df = compute_box_nesting_and_overlap(boxes, img_w=500, img_h=500)
    assert list(df["nesting_depth"]) == [0, 1, 0]
    assert list(df["is_leaf"]) == [False, True, True]
    assert list(df["overlaps_any"]) == [True, True, False]
    assert np.isclose(df.loc[0, "area_ratio"], 10000 / 250000)


def test_shift_alignment_peaks_at_zero() -> None:
    """对齐良好时，平移检验应在 (0, 0) 取得最高命中率。"""
    boxes = np.array([[100, 100, 200, 200]], dtype=np.float64)
    pts = np.array([[120, 120], [150, 150], [180, 180], [140, 160]], dtype=np.float64)
    res = run_shift_alignment_test([(pts, boxes)], shifts_px=(-100, -50, 0, 50, 100))
    for axis in ("x", "y"):
        sub = res[res["axis"] == axis]
        peak_shift = int(sub.loc[sub["hit_rate"].idxmax(), "shift_px"])
        assert peak_shift == 0
        assert np.isclose(sub.loc[sub["shift_px"] == 0, "hit_rate"].iloc[0], 1.0)


def test_ocr_box_iou_audit_miss_and_overseg() -> None:
    """验证 OCR IoU 自动核对能准确捕捉漏检与过分割。"""
    # OCR 检测到 2 行文字：第 1 行被 UEyes 切成了 2 个子框（过分割），第 2 行完全漏检
    ocr_boxes = np.array([[0, 0, 100, 20], [0, 100, 100, 120]], dtype=np.float64)
    ueyes_boxes = np.array([[0, 0, 48, 20], [52, 0, 100, 20]], dtype=np.float64)
    audit = compute_ocr_box_iou_audit(ueyes_boxes, ocr_boxes, iou_threshold=0.30)
    assert audit["n_ocr_text"] == 2
    assert audit["n_ueyes_text"] == 2
    assert np.isclose(audit["miss_rate_iou30"], 0.5)
    assert np.isclose(audit["overseg_rate"], 0.5)


def test_parse_log_filename_and_segmentation_json(tmp_path: Path) -> None:
    """验证日志文件名解析与 UIED 分割 JSON 解析兼容。"""
    info = parse_log_filename("03_hk014_fixations.csv")
    assert info["block"] == "03"
    assert info["participant_id"] == "P014"

    sample_json = tmp_path / "demo.json"
    sample_json.write_text(
        json.dumps(
            {
                "compos": [
                    {
                        "class": "Text",
                        "position": {"column_min": 10, "row_min": 20, "column_max": 110, "row_max": 50},
                        "text_content": "Hello",
                    },
                    {
                        "class": "Compo",
                        "position": {"column_min": 0, "row_min": 60, "column_max": 200, "row_max": 260},
                    },
                    {
                        "class": "Face",
                        "position": {"column_min": 50, "row_min": 80, "column_max": 120, "row_max": 150},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    elems = parse_segmentation_json(sample_json)
    assert [e["element_type"] for e in elems] == ["text", "image", "face"]
    assert elems[0]["x1"] == 10.0 and elems[0]["y2"] == 50.0


def test_build_ueyes_interim_tables_end_to_end(tmp_path: Path) -> None:
    """用合成的迷你 UEyes 目录验证全流程读取与 Parquet 导出。"""
    import pandas as pd
    from PIL import Image

    raw = tmp_path / "raw" / "UEyes_dataset"
    (raw / "images").mkdir(parents=True)
    (raw / "eyetracker_logs").mkdir(parents=True)
    Image.new("RGB", (600, 1200), color=(255, 255, 255)).save(raw / "images" / "m01.png")
    (raw / "image_types.csv").write_text(
        "Image Name;Category;Block;Train/Test\nm01.png;mobile;0;Train\n",
        encoding="utf-8",
    )
    # 故意放入一个隐藏锁文件验证跳过逻辑
    (raw / "eyetracker_logs" / ".~lock.00_kh000_fixations.csv#").write_text("lock", encoding="utf-8")
    (raw / "eyetracker_logs" / "00_kh000_fixations.csv").write_text(
        "MEDIA_ID,MEDIA_NAME,CNT,TIME(2022/04/13 17:13:25.459),FPOGX,FPOGY,FPOGS,FPOGD,FPOGID,FPOGV,BPOGX,BPOGY,BPOGV\n"
        "1,m01.png,1,0.20,0.50,0.50,0.00,0.20,1,1,0.50,0.50,1\n"
        "1,m01.png,2,0.55,0.50,0.25,0.25,0.30,2,1,0.50,0.25,1\n",
        encoding="utf-8",
    )

    interim = tmp_path / "interim"
    summary = build_ueyes_interim_tables(raw, interim)
    assert summary["n_images"] == 1
    assert summary["n_csv_logs"] == 1
    assert summary["n_trials"] == 1
    assert summary["n_fixations"] == 2

    fix = pd.read_parquet(interim / "ueyes_fixations.parquet")
    assert len(fix) == 2
    assert list(fix["fixation_order"]) == [1, 2]
    assert np.isclose(fix.loc[0, "fpogx_px"], 300.0)
    assert np.isclose(fix.loc[0, "fpogy_px"], 600.0)
    assert bool(fix.loc[0, "fpog_in_bounds"]) is True
