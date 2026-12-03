"""UEyes 数据集读取、坐标映射、时间片重建与自动化数据审计核心模块。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCREEN_WIDTH_DEFAULT = 1920
SCREEN_HEIGHT_DEFAULT = 1200


def map_screen_to_image_coords(
    norm_x: np.ndarray,
    norm_y: np.ndarray,
    img_w: int,
    img_h: int,
    screen_w: int = SCREEN_WIDTH_DEFAULT,
    screen_h: int = SCREEN_HEIGHT_DEFAULT,
) -> dict[str, np.ndarray | float]:
    """将显示器归一化注视坐标（[0, 1]）按等比缩放+居中黑边填充规则映射到截图像素坐标。

    与 UEyes 官方 `generate_heatmaps.py` 一致：
    当显示器长宽比 >= 图像长宽比时（如竖屏移动端/海报），左右填充灰/黑边；
    反之（超宽图），上下填充黑边。
    """
    screen_ratio = screen_w / screen_h
    image_ratio = img_w / img_h
    if screen_ratio >= image_ratio:
        size_x = (img_h / screen_h) * screen_w
        size_y = float(img_h)
    else:
        size_x = float(img_w)
        size_y = (img_w / screen_w) * screen_h

    padx = (size_x - img_w) / 2.0
    pady = (size_y - img_h) / 2.0

    nx = np.asarray(norm_x, dtype=np.float64)
    ny = np.asarray(norm_y, dtype=np.float64)
    img_x = nx * size_x - padx
    img_y = ny * size_y - pady
    in_bounds = (img_x >= 0.0) & (img_x < img_w) & (img_y >= 0.0) & (img_y < img_h)
    return {
        "img_x": img_x,
        "img_y": img_y,
        "in_bounds": in_bounds,
        "padx": float(padx),
        "pady": float(pady),
        "size_x": float(size_x),
        "size_y": float(size_y),
    }


def assign_time_slice(
    onset_sec: np.ndarray,
    edges_sec: tuple[float, ...] = (0.0, 0.5, 1.0, 3.0, 7.0),
    labels: tuple[str, ...] = ("0-0.5s", "0.5-1s", "1-3s", "3-7s"),
    min_onset_sec: float = 0.0,
) -> np.ndarray:
    """按注视起始时刻（秒）将每次注视归入唯一互斥时间片；超出范围或早于最小阈值的标记为 None。"""
    if len(edges_sec) != len(labels) + 1:
        raise ValueError("edges_sec 长度必须等于 len(labels) + 1。")
    onset = np.asarray(onset_sec, dtype=np.float64)
    out = np.full(onset.shape, None, dtype=object)
    valid = np.isfinite(onset) & (onset >= min_onset_sec) & (onset >= edges_sec[0]) & (onset <= edges_sec[-1])
    if not np.any(valid):
        return out
    idx = np.searchsorted(edges_sec[1:], onset[valid], side="left")
    idx = np.clip(idx, 0, len(labels) - 1)
    # 严格处理左闭右开，仅最后一片右闭 [3.0, 7.0]
    for pos, k in zip(np.flatnonzero(valid), idx, strict=True):
        val = onset[pos]
        if k < len(labels) - 1 and val >= edges_sec[k + 1]:
            k = min(k + 1, len(labels) - 1)
        out[pos] = labels[k]
    return out


def compute_box_nesting_and_overlap(
    boxes_xyxy: np.ndarray,
    img_w: int,
    img_h: int,
    containment_threshold: float = 0.90,
) -> pd.DataFrame:
    """计算单张图上所有元素框的面积占比、嵌套深度、是否叶节点及与其他框的最大 IoU。"""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64)
    if boxes.size == 0:
        return pd.DataFrame(
            columns=[
                "area_px",
                "area_ratio",
                "nesting_depth",
                "is_leaf",
                "overlaps_any",
                "max_iou_other",
            ]
        )
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes_xyxy 必须是形状为 (N, 4) 的数组。")

    n = boxes.shape[0]
    widths = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    heights = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    areas = widths * heights
    img_area = float(max(img_w * img_h, 1))
    area_ratio = areas / img_area

    if n == 1:
        return pd.DataFrame(
            {
                "area_px": areas,
                "area_ratio": area_ratio,
                "nesting_depth": np.zeros(1, dtype=np.int32),
                "is_leaf": np.ones(1, dtype=bool),
                "overlaps_any": np.zeros(1, dtype=bool),
                "max_iou_other": np.zeros(1, dtype=np.float64),
            }
        )

    ix1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    iy1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    ix2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    iy2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    np.fill_diagonal(inter, 0.0)

    union = areas[:, None] + areas[None, :] - inter
    iou = np.where(union > 0.0, inter / union, 0.0)
    np.fill_diagonal(iou, 0.0)

    # contained_by[i, j] = True 表示元素 i 被面积更大的元素 j 包含（覆盖率 >= threshold）
    safe_area_i = np.where(areas[:, None] > 0.0, areas[:, None], np.inf)
    cover_i_by_j = inter / safe_area_i
    strictly_larger = (areas[None, :] > areas[:, None]) | (
        (areas[None, :] == areas[:, None]) & (np.arange(n)[None, :] < np.arange(n)[:, None])
    )
    contained_by = (cover_i_by_j >= containment_threshold) & strictly_larger
    nesting_depth = contained_by.sum(axis=1).astype(np.int32)
    contains_child = contained_by.any(axis=0)
    is_leaf = ~contains_child

    max_iou_other = iou.max(axis=1)
    overlaps_any = max_iou_other > 0.0

    return pd.DataFrame(
        {
            "area_px": areas,
            "area_ratio": area_ratio,
            "nesting_depth": nesting_depth,
            "is_leaf": is_leaf,
            "overlaps_any": overlaps_any,
            "max_iou_other": max_iou_other,
        }
    )


def points_hit_any_box(points_xy: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
    """判断每个注视点 (M, 2) 是否落入任意一个元素框 (N, 4) 内。"""
    pts = np.asarray(points_xy, dtype=np.float64)
    boxes = np.asarray(boxes_xyxy, dtype=np.float64)
    if pts.size == 0:
        return np.zeros(0, dtype=bool)
    if boxes.size == 0:
        return np.zeros(pts.shape[0], dtype=bool)
    in_x = (pts[:, None, 0] >= boxes[None, :, 0]) & (pts[:, None, 0] <= boxes[None, :, 2])
    in_y = (pts[:, None, 1] >= boxes[None, :, 1]) & (pts[:, None, 1] <= boxes[None, :, 3])
    return (in_x & in_y).any(axis=1)


def run_shift_alignment_test(
    image_gaze_pairs: list[tuple[np.ndarray, np.ndarray]],
    shifts_px: tuple[int, ...] = (-120, -60, -30, -15, 0, 15, 30, 60, 120),
) -> pd.DataFrame:
    """平移对齐检验（方案 5.3）：沿 X / Y 轴整体平移注视点，检验零偏移是否命中率最高。"""
    rows: list[dict[str, Any]] = []
    for axis in ("x", "y"):
        for shift in shifts_px:
            hits = 0
            total = 0
            for pts, boxes in image_gaze_pairs:
                if pts.size == 0:
                    continue
                shifted = pts.copy()
                if axis == "x":
                    shifted[:, 0] += shift
                else:
                    shifted[:, 1] += shift
                hit_mask = points_hit_any_box(shifted, boxes)
                hits += int(hit_mask.sum())
                total += int(hit_mask.size)
            rows.append(
                {
                    "axis": axis,
                    "shift_px": shift,
                    "hits": hits,
                    "total_fixations": total,
                    "hit_rate": hits / total if total > 0 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def compute_ocr_box_iou_audit(
    ueyes_text_boxes: np.ndarray,
    ocr_boxes: np.ndarray,
    iou_threshold: float = 0.30,
    overseg_cover_threshold: float = 0.30,
) -> dict[str, float | int]:
    """用独立 OCR 文字框与 UEyes 文字框做 IoU 匹配，自动估计漏检率与过分割率。"""
    u_boxes = np.asarray(ueyes_text_boxes, dtype=np.float64).reshape(-1, 4)
    o_boxes = np.asarray(ocr_boxes, dtype=np.float64).reshape(-1, 4)
    n_u = u_boxes.shape[0]
    n_o = o_boxes.shape[0]
    if n_o == 0 and n_u == 0:
        return {
            "n_ueyes_text": 0,
            "n_ocr_text": 0,
            "ocr_matched_iou30": 0,
            "ocr_matched_iou50": 0,
            "miss_rate_iou30": 0.0,
            "overseg_rate": 0.0,
            "precision_iou30": 1.0,
            "recall_iou30": 1.0,
            "f1_iou30": 1.0,
        }
    if n_o == 0:
        return {
            "n_ueyes_text": n_u,
            "n_ocr_text": 0,
            "ocr_matched_iou30": 0,
            "ocr_matched_iou50": 0,
            "miss_rate_iou30": 0.0,
            "overseg_rate": 0.0,
            "precision_iou30": 0.0,
            "recall_iou30": 1.0,
            "f1_iou30": 0.0,
        }
    if n_u == 0:
        return {
            "n_ueyes_text": 0,
            "n_ocr_text": n_o,
            "ocr_matched_iou30": 0,
            "ocr_matched_iou50": 0,
            "miss_rate_iou30": 1.0,
            "overseg_rate": 0.0,
            "precision_iou30": 0.0,
            "recall_iou30": 0.0,
            "f1_iou30": 0.0,
        }

    ix1 = np.maximum(o_boxes[:, None, 0], u_boxes[None, :, 0])
    iy1 = np.maximum(o_boxes[:, None, 1], u_boxes[None, :, 1])
    ix2 = np.minimum(o_boxes[:, None, 2], u_boxes[None, :, 2])
    iy2 = np.minimum(o_boxes[:, None, 3], u_boxes[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

    area_o = np.maximum(0.0, o_boxes[:, 2] - o_boxes[:, 0]) * np.maximum(
        0.0, o_boxes[:, 3] - o_boxes[:, 1]
    )
    area_u = np.maximum(0.0, u_boxes[:, 2] - u_boxes[:, 0]) * np.maximum(
        0.0, u_boxes[:, 3] - u_boxes[:, 1]
    )
    union = area_o[:, None] + area_u[None, :] - inter
    iou = np.where(union > 0.0, inter / union, 0.0)

    # 覆盖率：一个 UEyes 文字框被单个 OCR 框覆盖的比例（用于检测把一行字切碎成多块）
    cover_u_in_o = np.where(area_u[None, :] > 0.0, inter / area_u[None, :], 0.0)
    # 漏检：OCR 文字框与所有 UEyes 文字框的最大 IoU 低于阈值，且被 UEyes 联合覆盖率也低
    max_iou_per_ocr = iou.max(axis=1)
    max_iou_per_ueyes = iou.max(axis=0)
    matched_o_30 = int((max_iou_per_ocr >= iou_threshold).sum())
    matched_o_50 = int((max_iou_per_ocr >= 0.50).sum())
    matched_u_30 = int((max_iou_per_ueyes >= iou_threshold).sum())

    # 过分割：单个 OCR 文字框同时显著覆盖 >= 2 个 UEyes 文字框
    overseg_ocr = int(((cover_u_in_o >= overseg_cover_threshold).sum(axis=1) >= 2).sum())

    recall_30 = matched_o_30 / n_o
    precision_30 = matched_u_30 / n_u
    f1_30 = (
        2.0 * precision_30 * recall_30 / (precision_30 + recall_30)
        if (precision_30 + recall_30) > 0
        else 0.0
    )
    return {
        "n_ueyes_text": n_u,
        "n_ocr_text": n_o,
        "ocr_matched_iou30": matched_o_30,
        "ocr_matched_iou50": matched_o_50,
        "miss_rate_iou30": 1.0 - recall_30,
        "overseg_rate": overseg_ocr / n_o,
        "precision_iou30": precision_30,
        "recall_iou30": recall_30,
        "f1_iou30": f1_30,
    }


def parse_log_filename(filename: str) -> dict[str, str]:
    """从 UEyes 眼动日志文件名（如 `01_hk002_fixations.csv` 或 `12_KH015_fixations.csv`）提取块号与参与者编号。"""
    stem = Path(filename).name
    match = re.match(r"^([^_]+)_([A-Za-z]+)(\d+)_", stem)
    if not match:
        parts = stem.split("_")
        return {
            "block": parts[0] if parts else "",
            "participant_raw": parts[1] if len(parts) > 1 else "",
            "participant_id": parts[1] if len(parts) > 1 else "",
        }
    block, prefix, digits = match.groups()
    return {
        "block": block,
        "participant_raw": f"{prefix}{digits}",
        "participant_id": f"P{int(digits):03d}",
    }


def find_ueyes_root(raw_dir: Path) -> Path:
    """自动定位解压后的 UEyes 根目录（兼容单层嵌套目录及 `image_types.csv` / `info.csv`）。"""
    markers = ("image_types.csv", "info.csv", "images")
    if any((raw_dir / m).exists() for m in markers):
        return raw_dir
    for candidate in sorted(raw_dir.iterdir()):
        if candidate.is_dir() and not candidate.name.startswith("__") and any(
            (candidate / m).exists() for m in markers
        ):
            return candidate
    raise FileNotFoundError(
        f"在 {raw_dir} 下未找到 UEyes 数据目录（缺少 image_types.csv / info.csv / images/）。"
    )


def load_ueyes_metadata(ueyes_root: Path) -> pd.DataFrame:
    """读取 UEyes 图像元数据表（`image_types.csv` 为分号分隔，兼容 `info.csv`）并核对磁盘图像尺寸。"""
    from PIL import Image

    meta_path = ueyes_root / "image_types.csv"
    sep = ";"
    if not meta_path.exists():
        meta_path = ueyes_root / "info.csv"
        sep = ","
    if not meta_path.exists():
        raise FileNotFoundError(f"未找到 image_types.csv 或 info.csv: {ueyes_root}")

    meta = pd.read_csv(meta_path, sep=sep)
    meta.columns = [c.strip() for c in meta.columns]
    rename_map = {
        "Image Name": "image_name",
        "Category": "category",
        "Block": "block_raw",
        "Train/Test": "split",
    }
    meta = meta.rename(columns={k: v for k, v in rename_map.items() if k in meta.columns})

    img_dir = ueyes_root / "images"
    widths: list[int] = []
    heights: list[int] = []
    exists_flags: list[bool] = []
    for name in meta["image_name"]:
        p = img_dir / str(name)
        if p.exists():
            with Image.open(p) as im:
                w, h = im.size
            widths.append(w)
            heights.append(h)
            exists_flags.append(True)
        else:
            widths.append(0)
            heights.append(0)
            exists_flags.append(False)

    meta["width"] = widths
    meta["height"] = heights
    meta["image_exists"] = exists_flags
    return meta


def build_ueyes_interim_tables(
    raw_dir: Path,
    interim_dir: Path,
    screen_w: int = SCREEN_WIDTH_DEFAULT,
    screen_h: int = SCREEN_HEIGHT_DEFAULT,
) -> dict[str, Any]:
    """解析 UEyes 原始注视日志与图像元数据，写出标准化 Parquet 表至 `data/interim/`。"""
    ueyes_root = find_ueyes_root(raw_dir)
    meta = load_ueyes_metadata(ueyes_root)
    size_map = {
        row.image_name: (int(row.width), int(row.height))
        for row in meta.itertuples(index=False)
        if row.image_exists
    }
    cat_map = dict(zip(meta["image_name"], meta["category"], strict=True))

    log_dir = ueyes_root / "eyetracker_logs"
    csv_files = sorted(
        p for p in log_dir.iterdir() if p.is_file() and p.name.endswith(".csv") and not p.name.startswith(".")
    )

    fix_rows: list[tuple[Any, ...]] = []
    trial_rows: list[tuple[Any, ...]] = []
    viewers_per_image: dict[str, set[str]] = {name: set() for name in size_map}

    for csv_path in csv_files:
        file_info = parse_log_filename(csv_path.name)
        block = file_info["block"]
        pid = file_info["participant_id"]
        df = pd.read_csv(csv_path, low_memory=False)
        time_cols = [c for c in df.columns if c.startswith("TIME(")]
        time_col = time_cols[0] if time_cols else None

        for media_name, grp in df.groupby("MEDIA_NAME", sort=False):
            mname = str(media_name)
            if mname not in size_map:
                continue
            w, h = size_map[mname]
            cat = cat_map[mname]
            viewers_per_image[mname].add(pid)

            fpogv = pd.to_numeric(grp["FPOGV"], errors="coerce").fillna(0).to_numpy() == 1
            bpogv = pd.to_numeric(grp["BPOGV"], errors="coerce").fillna(0).to_numpy() == 1
            fx_n = pd.to_numeric(grp["FPOGX"], errors="coerce").to_numpy()
            fy_n = pd.to_numeric(grp["FPOGY"], errors="coerce").to_numpy()
            bx_n = pd.to_numeric(grp["BPOGX"], errors="coerce").to_numpy()
            by_n = pd.to_numeric(grp["BPOGY"], errors="coerce").to_numpy()
            fpogs = pd.to_numeric(grp["FPOGS"], errors="coerce").to_numpy()
            fpogd = pd.to_numeric(grp["FPOGD"], errors="coerce").to_numpy()
            fpogid = pd.to_numeric(grp["FPOGID"], errors="coerce").to_numpy()
            t_end = (
                pd.to_numeric(grp[time_col], errors="coerce").to_numpy()
                if time_col
                else (fpogs + fpogd)
            )

            valid_f = fpogv & np.isfinite(fx_n) & np.isfinite(fy_n)
            f_map = map_screen_to_image_coords(fx_n, fy_n, w, h, screen_w=screen_w, screen_h=screen_h)
            b_map = map_screen_to_image_coords(bx_n, by_n, w, h, screen_w=screen_w, screen_h=screen_h)
            f_in = np.asarray(f_map["in_bounds"], dtype=bool)
            b_in = np.asarray(b_map["in_bounds"], dtype=bool)
            fx_px = np.asarray(f_map["img_x"], dtype=np.float64)
            fy_px = np.asarray(f_map["img_y"], dtype=np.float64)
            bx_px = np.asarray(b_map["img_x"], dtype=np.float64)
            by_px = np.asarray(b_map["img_y"], dtype=np.float64)

            vf_indices = np.flatnonzero(valid_f)
            for ord_idx, idx in enumerate(vf_indices, start=1):
                fix_rows.append(
                    (
                        mname,
                        cat,
                        block,
                        pid,
                        int(fpogid[idx]) if np.isfinite(fpogid[idx]) else -1,
                        ord_idx,
                        float(fx_n[idx]),
                        float(fy_n[idx]),
                        float(fx_px[idx]),
                        float(fy_px[idx]),
                        bool(f_in[idx]),
                        float(bx_px[idx]) if np.isfinite(bx_px[idx]) else np.nan,
                        float(by_px[idx]) if np.isfinite(by_px[idx]) else np.nan,
                        bool(bpogv[idx] and b_in[idx]),
                        float(fpogs[idx]) if np.isfinite(fpogs[idx]) else np.nan,
                        float(fpogd[idx]) if np.isfinite(fpogd[idx]) else np.nan,
                        float(t_end[idx]) if np.isfinite(t_end[idx]) else np.nan,
                    )
                )
            trial_rows.append(
                (mname, cat, block, pid, int(valid_f.sum()), int((valid_f & f_in).sum()))
            )

    interim_dir.mkdir(parents=True, exist_ok=True)
    meta["n_viewers"] = meta["image_name"].map(lambda n: len(viewers_per_image.get(n, set())))
    images_path = interim_dir / "ueyes_images.parquet"
    trials_path = interim_dir / "ueyes_trials.parquet"
    fixations_path = interim_dir / "ueyes_fixations.parquet"

    meta.to_parquet(images_path, index=False)
    trials_df = pd.DataFrame(
        trial_rows,
        columns=["image_name", "category", "block", "participant_id", "n_valid_fix", "n_in_bounds_fix"],
    )
    trials_df.to_parquet(trials_path, index=False)

    fix_df = pd.DataFrame(
        fix_rows,
        columns=[
            "image_name",
            "category",
            "block",
            "participant_id",
            "fpogid",
            "fixation_order",
            "fpogx_norm",
            "fpogy_norm",
            "fpogx_px",
            "fpogy_px",
            "fpog_in_bounds",
            "bpogx_px",
            "bpogy_px",
            "bpog_in_bounds",
            "onset_sec",
            "duration_sec",
            "end_sec",
        ],
    )
    fix_df.to_parquet(fixations_path, index=False)

    # 若存在分割 JSON，则一并解析保存
    json_files = sorted(ueyes_root.rglob("*.json"))
    elements_count = 0
    if json_files:
        elem_records: list[dict[str, Any]] = []
        for jp in json_files:
            stem = jp.stem
            for elem in parse_segmentation_json(jp):
                elem["image_stem"] = stem
                elem_records.append(elem)
        elem_df = pd.DataFrame(elem_records)
        elem_df.to_parquet(interim_dir / "ueyes_elements.parquet", index=False)
        elements_count = len(elem_df)

    return {
        "n_images": len(meta),
        "n_csv_logs": len(csv_files),
        "n_trials": len(trials_df),
        "n_fixations": len(fix_df),
        "n_json_files": len(json_files),
        "n_elements_from_json": elements_count,
    }


def _build_cli() -> Any:
    """构建命令行参数解析器。"""
    import argparse

    parser = argparse.ArgumentParser(description="解析 UEyes 原始数据并导出 Parquet 中间表。")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ueyes"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    return parser


if __name__ == "__main__":
    cli_args = _build_cli().parse_args()
    summary = build_ueyes_interim_tables(cli_args.raw_dir, cli_args.interim_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_segmentation_json(json_path: Path) -> list[dict[str, Any]]:
    """解析单张 UEyes 界面的分割 JSON，兼容 UIED (`compos`) 与通用列表结构。"""
    payload = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    elements: list[dict[str, Any]] = []

    raw_items: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        if "compos" in payload and isinstance(payload["compos"], list):
            raw_items = payload["compos"]
        elif "elements" in payload and isinstance(payload["elements"], list):
            raw_items = payload["elements"]
        elif "objects" in payload and isinstance(payload["objects"], list):
            raw_items = payload["objects"]
    elif isinstance(payload, list):
        raw_items = payload

    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue
        pos = item.get("position")
        if isinstance(pos, dict) and {"column_min", "row_min", "column_max", "row_max"} <= set(pos):
            x1 = float(pos["column_min"])
            y1 = float(pos["row_min"])
            x2 = float(pos["column_max"])
            y2 = float(pos["row_max"])
        elif {"column_min", "row_min", "column_max", "row_max"} <= set(item):
            x1 = float(item["column_min"])
            y1 = float(item["row_min"])
            x2 = float(item["column_max"])
            y2 = float(item["row_max"])
        elif "bbox" in item and isinstance(item["bbox"], (list, tuple)) and len(item["bbox"]) == 4:
            x1, y1, x2, y2 = [float(v) for v in item["bbox"]]
        elif {"x1", "y1", "x2", "y2"} <= set(item):
            x1, y1, x2, y2 = (
                float(item["x1"]),
                float(item["y1"]),
                float(item["x2"]),
                float(item["y2"]),
            )
        elif {"xmin", "ymin", "xmax", "ymax"} <= set(item):
            x1, y1, x2, y2 = (
                float(item["xmin"]),
                float(item["ymin"]),
                float(item["xmax"]),
                float(item["ymax"]),
            )
        else:
            continue

        raw_type = str(item.get("class") or item.get("type") or item.get("category") or "unknown")
        low = raw_type.lower()
        if "text" in low:
            elem_type = "text"
        elif "face" in low:
            elem_type = "face"
        elif any(k in low for k in ("compo", "image", "img", "icon", "graphic")):
            elem_type = "image"
        else:
            elem_type = low

        elements.append(
            {
                "element_idx": idx,
                "raw_class": raw_type,
                "element_type": elem_type,
                "x1": min(x1, x2),
                "y1": min(y1, y2),
                "x2": max(x1, x2),
                "y2": max(y1, y2),
                "text_content": item.get("text_content"),
            }
        )
    return elements
