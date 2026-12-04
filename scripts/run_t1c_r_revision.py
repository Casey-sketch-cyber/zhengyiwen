"""T1c-r 分割选型补做脚本（严格落实 `docs/reviews/claude-gate1b-review.md` 第 2–5 项）。

执行内容：
1. 扩大公开基准至 Rico 测试集全部可用唯一屏（~1,200+ 张）+ WebUI ≥ 1,000 页（默认 1,100 页），分片断点续跑，并缓存全部 GT 元素与 6 项检出标志供 T4 完成后直接重估最终特征选择函数；
2. 报告三种匹配口径（主口径 IoU >= 0.5、敏感性 IoU >= 0.3、覆盖口径 center-in-GT & >= 80% 面积在 GT 内）下的召回率、F1 与聚类稳健选择偏倚逻辑回归；
3. 报告真值过滤敏感性（主口径 `L* std >= 3` vs 不加 `L* std` 过滤，仅保留标签/面积/整图错位过滤）；
4. 按元素大类（text / image / icon_control）在基准上分别报告召回率；
5. 在全量 1,980 张 UEyes 图像上按 4 类界面报告元素框精确并集覆盖面积比，以及落在任何元素框外的主动注视比例（涵盖 T1b 仿射校正 + 0.5° 主口径及 0°/原始坐标/1.0° 敏感性口径）；
6. 按扩大后的基准主口径重新执行预定选型规则并检查结论是否翻转。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_t1c_segmentation import (  # noqa: E402
    RICO_EXCLUDED_LABELS,
    RICO_TEXT_LABELS,
    WEBUI_SKIP_ONLY_LABELS,
    WEBUI_TEXT_LABELS,
    OmniParserDetector,
    UIEDNonTextDetector,
    YuNetFaceDetector,
    _decode_bgr_bytes,
    extract_rapidocr_boxes,
    write_status,
)
from src.data.segmentation import (  # noqa: E402
    compute_element_local_salience,
    compute_image_clutter_proxy,
    compute_union_box_area_ratio,
    fit_selection_bias_logit,
    fuse_pipeline_boxes,
    image_tolerance_px_from_deg,
    match_boxes_coverage,
    match_boxes_iou,
    nms_boxes,
    points_hit_any_box_with_tolerance,
    select_primary_pipeline,
)
from src.data.vertical_offset import apply_vertical_screen_transform  # noqa: E402
from src.utils.repro import set_global_seed  # noqa: E402

RICO_IMAGE_LABELS: set[str] = {"Image", "Video", "Map View", "Advertisement"}
WEBUI_IMAGE_LABELS: set[str] = {"img", "figure", "canvas", "svg", "video", "iframe"}


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制校验和。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_rico_dual(row: dict[str, Any], pixel_std_min: float = 3.0) -> dict[str, Any] | None:
    """解析 Rico 记录，同时保留 `pass_std3` 与 `pass_no_std`（仅排除整图错位屏）及三大元素类别。"""
    img_field = row.get("image") or row.get("screenshot")
    if not isinstance(img_field, dict) or "bytes" not in img_field:
        return None
    img_bgr = _decode_bgr_bytes(img_field["bytes"])
    if img_bgr is None:
        return None
    h, w = img_bgr.shape[:2]
    img_area = float(w * h)

    sem_raw = row.get("semantic_annotations")
    if not sem_raw:
        return None
    try:
        sem = json.loads(sem_raw) if isinstance(sem_raw, str) else sem_raw
    except Exception:
        return None

    rb = sem.get("bounds") or [0, 0, 1440, 2560]
    sx = w / float(max(1, rb[2] - rb[0]))
    sy = h / float(max(1, rb[3] - rb[1]))

    cand_boxes: list[list[float]] = []
    cand_is_text: list[int] = []
    cand_classes: list[str] = []

    def _walk(node: dict[str, Any]) -> None:
        children = node.get("children") or []
        if children:
            for ch in children:
                if isinstance(ch, dict):
                    _walk(ch)
            return
        lbl = str(node.get("componentLabel") or "")
        if lbl in RICO_EXCLUDED_LABELS:
            return
        b = node.get("bounds")
        if not b or len(b) != 4:
            return
        x1 = float(np.clip((b[0] - rb[0]) * sx, 0.0, w))
        y1 = float(np.clip((b[1] - rb[1]) * sy, 0.0, h))
        x2 = float(np.clip((b[2] - rb[0]) * sx, 0.0, w))
        y2 = float(np.clip((b[3] - rb[1]) * sy, 0.0, h))
        bw, bh = x2 - x1, y2 - y1
        if bw < 4.0 or bh < 4.0 or (bw * bh) < 16.0 or (bw * bh) / img_area >= 0.50:
            return
        is_txt = 1 if (lbl in RICO_TEXT_LABELS or bool(node.get("text"))) else 0
        if is_txt:
            ecls = "text"
        elif lbl in RICO_IMAGE_LABELS:
            ecls = "image"
        else:
            ecls = "icon_control"
        cand_boxes.append([x1, y1, x2, y2])
        cand_is_text.append(is_txt)
        cand_classes.append(ecls)

    _walk(sem)
    if len(cand_boxes) < 3:
        return None

    boxes_arr = np.asarray(cand_boxes, dtype=np.float64)
    is_text_arr = np.asarray(cand_is_text, dtype=np.int64)
    classes_arr = np.asarray(cand_classes, dtype=object)
    keep = nms_boxes(boxes_arr, None, iou_threshold=0.85)
    boxes_arr = boxes_arr[keep]
    is_text_arr = is_text_arr[keep]
    classes_arr = classes_arr[keep]

    sal = compute_element_local_salience(img_bgr, boxes_arr, ring_frac=0.04)
    vis = sal["box_pixel_std"] >= pixel_std_min
    # 整图错位过滤：>50% 叶框像素标准差 < 3.0 视为截图与标注错位，两种过滤口径均剔除该整图
    if vis.mean() < 0.50:
        return None

    pass_no_std = np.ones(len(boxes_arr), dtype=bool)
    pass_std3 = vis.copy() if int(vis.sum()) >= 3 else np.zeros(len(boxes_arr), dtype=bool)

    return {
        "img_bgr": img_bgr,
        "img_w": w,
        "img_h": h,
        "boxes": boxes_arr,
        "is_text": is_text_arr,
        "elem_class": classes_arr,
        "delta_e2000": sal["delta_e2000"],
        "lum_contrast": sal["lum_contrast"],
        "box_pixel_std": sal["box_pixel_std"],
        "pass_no_std": pass_no_std,
        "pass_std3": pass_std3,
        "clutter_raw": compute_image_clutter_proxy(img_bgr),
    }


def parse_webui_dual(row: dict[str, Any], pixel_std_min: float = 3.0) -> dict[str, Any] | None:
    """解析 WebUI 记录，同时保留 `pass_std3` 与 `pass_no_std`（剔除视口外/空面积/纯结构标签）及三大元素类别。"""
    img_bgr = _decode_bgr_bytes(row["image"]["bytes"])
    if img_bgr is None:
        return None
    h, w = img_bgr.shape[:2]
    img_area = float(w * h)
    boxes_raw = row.get("borderBoxes") or row.get("contentBoxes") or []
    labels_raw = row.get("labels") or []

    cand_boxes: list[list[float]] = []
    cand_is_text: list[int] = []
    cand_classes: list[str] = []

    for b, lbls in zip(boxes_raw, labels_raw, strict=False):
        if len(b) != 4:
            continue
        lbl_set = set(lbls or [])
        if not lbl_set or lbl_set.issubset(WEBUI_SKIP_ONLY_LABELS):
            continue
        x1 = float(np.clip(b[0], 0.0, w))
        y1 = float(np.clip(b[1], 0.0, h))
        x2 = float(np.clip(b[2], 0.0, w))
        y2 = float(np.clip(b[3], 0.0, h))
        bw, bh = x2 - x1, y2 - y1
        if bw < 4.0 or bh < 4.0 or (bw * bh) < 16.0 or (bw * bh) / img_area >= 0.50:
            continue
        has_img = bool(lbl_set & WEBUI_IMAGE_LABELS)
        has_txt = bool(lbl_set & WEBUI_TEXT_LABELS) or (
            "link" in lbl_set and not has_img and "button" not in lbl_set
        )
        if has_txt:
            ecls = "text"
            is_txt = 1
        elif has_img:
            ecls = "image"
            is_txt = 0
        else:
            ecls = "icon_control"
            is_txt = 0
        cand_boxes.append([x1, y1, x2, y2])
        cand_is_text.append(is_txt)
        cand_classes.append(ecls)

    if len(cand_boxes) < 3:
        return None

    boxes_arr = np.asarray(cand_boxes, dtype=np.float64)
    is_text_arr = np.asarray(cand_is_text, dtype=np.int64)
    classes_arr = np.asarray(cand_classes, dtype=object)
    keep = nms_boxes(boxes_arr, None, iou_threshold=0.85)
    boxes_arr = boxes_arr[keep]
    is_text_arr = is_text_arr[keep]
    classes_arr = classes_arr[keep]

    sal = compute_element_local_salience(img_bgr, boxes_arr, ring_frac=0.04)
    vis = sal["box_pixel_std"] >= pixel_std_min
    # 排除整页近全空/未加载的坏截图（超过 80% 框像素标准差 < 3.0 且有效渲染框 < 3）
    if vis.mean() < 0.20 and int(vis.sum()) < 3:
        return None

    pass_no_std = np.ones(len(boxes_arr), dtype=bool)
    pass_std3 = vis.copy() if int(vis.sum()) >= 3 else np.zeros(len(boxes_arr), dtype=bool)

    return {
        "img_bgr": img_bgr,
        "img_w": w,
        "img_h": h,
        "boxes": boxes_arr,
        "is_text": is_text_arr,
        "elem_class": classes_arr,
        "delta_e2000": sal["delta_e2000"],
        "lum_contrast": sal["lum_contrast"],
        "box_pixel_std": sal["box_pixel_std"],
        "pass_no_std": pass_no_std,
        "pass_std3": pass_std3,
        "clutter_raw": compute_image_clutter_proxy(img_bgr),
    }


def build_benchmark_index(
    base: Path,
    n_webui_target: int,
    seed: int,
) -> tuple[list[tuple[str, int, int, str]], dict[str, int]]:
    """构建流式处理索引清单：Rico 测试集全部唯一屏 + WebUI 抽样候选页。

    返回列表每项为 `(dataset, file_idx, row_idx, image_id)`。
    """
    rng = np.random.default_rng(seed)
    items: list[tuple[str, int, int, str]] = []

    # 1) Rico 测试集全部唯一 screenId
    rico_shards = sorted(
        (base / "prep_t1c/benchmarks/rico_leaf/widget_cap/data").glob("test-*.parquet")
    )
    first_occ: dict[int, tuple[int, int]] = {}
    for p_idx, p in enumerate(rico_shards):
        sids = pq.read_table(p, columns=["screenId"]).column("screenId").to_pylist()
        for r_idx, sid in enumerate(sids):
            if int(sid) not in first_occ:
                first_occ[int(sid)] = (p_idx, r_idx)
    for sid in sorted(first_occ):
        p_idx, r_idx = first_occ[sid]
        items.append(("rico", p_idx, r_idx, f"rico_{sid}"))

    # 2) WebUI 从 train-00000 固定随机抽样 1.25 倍候选页（确保过滤后有效页 >= n_webui_target）
    webui_path = base / "prep_t1c/benchmarks/webui/data/train-00000-of-00004.parquet"
    pf_w = pq.ParquetFile(webui_path)
    total_w = pf_w.metadata.num_rows
    n_cand_w = min(total_w, int(round(n_webui_target * 1.25)))
    chosen_w = sorted(int(i) for i in rng.choice(total_w, size=n_cand_w, replace=False))
    for r_idx in chosen_w:
        items.append(("webui", 0, r_idx, f"webui_{r_idx}"))

    return items, {"rico_unique_screens": len(first_occ), "webui_candidates": n_cand_w}


def fetch_rows_batch(
    base: Path,
    batch_items: list[tuple[str, int, int, str]],
) -> list[tuple[str, str, dict[str, Any]]]:
    """按文件与 row_group 批量从 Parquet 读取当前分片所需的原始行（低内存流式读取）。"""
    rico_shards = sorted(
        (base / "prep_t1c/benchmarks/rico_leaf/widget_cap/data").glob("test-*.parquet")
    )
    webui_path = base / "prep_t1c/benchmarks/webui/data/train-00000-of-00004.parquet"

    grouped: dict[tuple[str, int], dict[int, str]] = {}
    for ds, f_idx, r_idx, img_id in batch_items:
        grouped.setdefault((ds, f_idx), {})[r_idx] = img_id

    out: list[tuple[str, str, dict[str, Any]]] = []
    for (ds, f_idx), row_map in grouped.items():
        path = rico_shards[f_idx] if ds == "rico" else webui_path
        cols = (
            ["screenId", "image", "semantic_annotations"]
            if ds == "rico"
            else ["image", "labels", "borderBoxes", "contentBoxes"]
        )
        pf = pq.ParquetFile(path)
        offset = 0
        for rg in range(pf.num_row_groups):
            rg_n = pf.metadata.row_group(rg).num_rows
            local_pairs = [
                (r - offset, row_map[r])
                for r in range(offset, offset + rg_n)
                if r in row_map
            ]
            if local_pairs:
                idxs = [p[0] for p in local_pairs]
                tbl = pf.read_row_group(rg, columns=cols).take(idxs)
                for row, (_li, img_id) in zip(tbl.to_pylist(), local_pairs, strict=True):
                    out.append((ds, img_id, row))
            offset += rg_n
    return out


_WORKER_UIED: UIEDNonTextDetector | None = None


def _uied_worker_init(uied_root_str: str) -> None:
    """独立 spawn 子进程初始化官方 UIED 非文字检测器（避免 CUDA 上下文 fork 冲突）。"""
    global _WORKER_UIED
    _WORKER_UIED = UIEDNonTextDetector(Path(uied_root_str))


def _uied_worker_detect(img_bgr: np.ndarray) -> np.ndarray:
    assert _WORKER_UIED is not None
    return _WORKER_UIED.detect(img_bgr)


def run_expanded_benchmark_chunks(
    base: Path,
    n_webui_target: int,
    seed: int,
    chunk_size: int,
    status_path: Path,
    max_rico: int | None = None,
    uied_workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """分片流式执行扩大基准评测，缓存全部 GT 元素与 6 项匹配检出标志（支持断点续跑与多核 UIED 并行）。"""
    from rapidocr import EngineType, RapidOCR

    ckpt_dir = base / "data/interim/t1cr_benchmark_cache"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    items, idx_meta = build_benchmark_index(base, n_webui_target=n_webui_target, seed=seed)
    if max_rico is not None:
        rico_items = [x for x in items if x[0] == "rico"][:max_rico]
        webui_items = [x for x in items if x[0] == "webui"]
        items = rico_items + webui_items

    ocr_engine = RapidOCR(
        params={
            "Det.engine_type": EngineType.TORCH,
            "EngineConfig.torch.use_cuda": torch.cuda.is_available(),
            "Global.use_det": True,
            "Global.use_cls": False,
            "Global.use_rec": False,
        }
    )
    omni = OmniParserDetector(
        base / "prep_t1c/weights/omniparser_v2/icon_detect/model.pt", conf=0.15, iou=0.7
    )
    uied_root = base / "prep_t1c/UIED"
    uied_single = UIEDNonTextDetector(uied_root) if uied_workers <= 1 else None
    uied_pool = (
        ProcessPoolExecutor(
            max_workers=uied_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_uied_worker_init,
            initargs=(str(uied_root),),
        )
        if uied_workers > 1
        else None
    )
    yunet = YuNetFaceDetector(
        base / "prep_t1c/weights/yunet/face_detection_yunet_2023mar.onnx",
        score_threshold=0.6,
        max_side=1024,
    )

    n_total = len(items)
    elem_chunks: list[Path] = []
    img_chunks: list[Path] = []
    t0 = time.time()

    try:
        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            fe = ckpt_dir / f"elems_{start:04d}_{end:04d}.parquet"
            fi = ckpt_dir / f"imgs_{start:04d}_{end:04d}.parquet"
            elem_chunks.append(fe)
            img_chunks.append(fi)
            if fe.exists() and fi.exists():
                continue

            batch_rows = fetch_rows_batch(base, items[start:end])
            e_rows: list[dict[str, Any]] = []
            i_rows: list[dict[str, Any]] = []

            # 先解析当前分片的有效图像，若启用多进程则把 UIED 异步派发到多核 CPU，同时主进程跑 GPU 推理
            parsed_valid: list[tuple[str, str, dict[str, Any]]] = []
            for ds, img_id, raw_row in batch_rows:
                parsed = parse_rico_dual(raw_row) if ds == "rico" else parse_webui_dual(raw_row)
                if parsed is None:
                    i_rows.append(
                        {
                            "dataset": ds,
                            "image_id": img_id,
                            "kept_no_std": False,
                            "kept_std3": False,
                            "n_pred_a": 0,
                            "n_pred_b": 0,
                            "n_gt_no_std": 0,
                            "n_gt_std3": 0,
                            "tp_a_iou50_std3": 0,
                            "tp_a_iou30_std3": 0,
                            "tp_b_iou50_std3": 0,
                            "tp_b_iou30_std3": 0,
                            "tp_a_iou50_nostd": 0,
                            "tp_a_iou30_nostd": 0,
                            "tp_b_iou50_nostd": 0,
                            "tp_b_iou30_nostd": 0,
                        }
                    )
                else:
                    parsed_valid.append((ds, img_id, parsed))

            uied_futures = (
                [uied_pool.submit(_uied_worker_detect, p["img_bgr"]) for _, _, p in parsed_valid]
                if uied_pool is not None
                else None
            )

            gpu_outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for _ds, _img_id, parsed in parsed_valid:
                img = parsed["img_bgr"]
                t_boxes = extract_rapidocr_boxes(ocr_engine, img)
                f_boxes, f_scores = yunet.detect(img)
                o_boxes, o_scores = omni.detect(img)
                gpu_outputs.append((t_boxes, f_boxes, f_scores, o_boxes, o_scores))

            for pos_i, (ds, img_id, parsed) in enumerate(parsed_valid):
                w, h = parsed["img_w"], parsed["img_h"]
                img_area = float(w * h)
                gt_all = parsed["boxes"]
                mask_std3 = parsed["pass_std3"]
                kept_std3 = bool(mask_std3.any())
                t_boxes, f_boxes, f_scores, o_boxes, o_scores = gpu_outputs[pos_i]
                u_boxes = (
                    uied_futures[pos_i].result()
                    if uied_futures is not None
                    else uied_single.detect(parsed["img_bgr"])
                )

                df_a = fuse_pipeline_boxes(
                    t_boxes,
                    o_boxes,
                    f_boxes,
                    w,
                    h,
                    "omniparser",
                    non_text_scores=o_scores,
                    face_scores=f_scores,
                )
                df_b = fuse_pipeline_boxes(
                    t_boxes,
                    u_boxes,
                    f_boxes,
                    w,
                    h,
                    "uied",
                    non_text_scores=None,
                    face_scores=f_scores,
                )
                ba = (
                    df_a[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
                    if len(df_a)
                    else np.zeros((0, 4))
                )
                bb = (
                    df_b[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
                    if len(df_b)
                    else np.zeros((0, 4))
                )

                # 1) 无 L* std 过滤口径下的三种匹配
                ma50_ns = match_boxes_iou(gt_all, ba, 0.5)
                ma30_ns = match_boxes_iou(gt_all, ba, 0.3)
                macov_ns = match_boxes_coverage(gt_all, ba, 0.80)
                mb50_ns = match_boxes_iou(gt_all, bb, 0.5)
                mb30_ns = match_boxes_iou(gt_all, bb, 0.3)
                mbcov_ns = match_boxes_coverage(gt_all, bb, 0.80)

                # 2) std >= 3 过滤口径下独立执行一对一 IoU 匹配
                det_a50_s3 = np.zeros(len(gt_all), dtype=bool)
                det_a30_s3 = np.zeros(len(gt_all), dtype=bool)
                det_acov_s3 = np.zeros(len(gt_all), dtype=bool)
                det_b50_s3 = np.zeros(len(gt_all), dtype=bool)
                det_b30_s3 = np.zeros(len(gt_all), dtype=bool)
                det_bcov_s3 = np.zeros(len(gt_all), dtype=bool)
                tp_a50_s3 = tp_a30_s3 = tp_b50_s3 = tp_b30_s3 = 0

                if kept_std3:
                    gt_s3 = gt_all[mask_std3]
                    ma50_s3 = match_boxes_iou(gt_s3, ba, 0.5)
                    ma30_s3 = match_boxes_iou(gt_s3, ba, 0.3)
                    macov_s3 = match_boxes_coverage(gt_s3, ba, 0.80)
                    mb50_s3 = match_boxes_iou(gt_s3, bb, 0.5)
                    mb30_s3 = match_boxes_iou(gt_s3, bb, 0.3)
                    mbcov_s3 = match_boxes_coverage(gt_s3, bb, 0.80)

                    det_a50_s3[mask_std3] = ma50_s3["gt_detected"]
                    det_a30_s3[mask_std3] = ma30_s3["gt_detected"]
                    det_acov_s3[mask_std3] = macov_s3["gt_detected"]
                    det_b50_s3[mask_std3] = mb50_s3["gt_detected"]
                    det_b30_s3[mask_std3] = mb30_s3["gt_detected"]
                    det_bcov_s3[mask_std3] = mbcov_s3["gt_detected"]
                    tp_a50_s3 = ma50_s3["n_tp"]
                    tp_a30_s3 = ma30_s3["n_tp"]
                    tp_b50_s3 = mb50_s3["n_tp"]
                    tp_b30_s3 = mb30_s3["n_tp"]

                i_rows.append(
                    {
                        "dataset": ds,
                        "image_id": img_id,
                        "kept_no_std": True,
                        "kept_std3": kept_std3,
                        "n_pred_a": int(len(ba)),
                        "n_pred_b": int(len(bb)),
                        "n_gt_no_std": int(len(gt_all)),
                        "n_gt_std3": int(mask_std3.sum()),
                        "tp_a_iou50_std3": int(tp_a50_s3),
                        "tp_a_iou30_std3": int(tp_a30_s3),
                        "tp_b_iou50_std3": int(tp_b50_s3),
                        "tp_b_iou30_std3": int(tp_b30_s3),
                        "tp_a_iou50_nostd": int(ma50_ns["n_tp"]),
                        "tp_a_iou30_nostd": int(ma30_ns["n_tp"]),
                        "tp_b_iou50_nostd": int(mb50_ns["n_tp"]),
                        "tp_b_iou30_nostd": int(mb30_ns["n_tp"]),
                    }
                )

                areas = (gt_all[:, 2] - gt_all[:, 0]) * (gt_all[:, 3] - gt_all[:, 1])
                size_log = np.log(np.maximum(areas / img_area, 1e-6))
                for idx_e in range(len(gt_all)):
                    e_rows.append(
                        {
                            "dataset": ds,
                            "image_id": img_id,
                            "elem_class": str(parsed["elem_class"][idx_e]),
                            "is_text": int(parsed["is_text"][idx_e]),
                            "x1": float(gt_all[idx_e, 0]),
                            "y1": float(gt_all[idx_e, 1]),
                            "x2": float(gt_all[idx_e, 2]),
                            "y2": float(gt_all[idx_e, 3]),
                            "img_w": int(w),
                            "img_h": int(h),
                            "area_ratio": float(areas[idx_e] / img_area),
                            "size_log": float(size_log[idx_e]),
                            "delta_e2000": float(parsed["delta_e2000"][idx_e]),
                            "lum_contrast": float(parsed["lum_contrast"][idx_e]),
                            "clutter_raw": float(parsed["clutter_raw"]),
                            "box_pixel_std": float(parsed["box_pixel_std"][idx_e]),
                            "pass_no_std": True,
                            "pass_std3": bool(mask_std3[idx_e]),
                            "det_a_iou50_std3": int(det_a50_s3[idx_e]),
                            "det_a_iou30_std3": int(det_a30_s3[idx_e]),
                            "det_a_cov80_std3": int(det_acov_s3[idx_e]),
                            "det_b_iou50_std3": int(det_b50_s3[idx_e]),
                            "det_b_iou30_std3": int(det_b30_s3[idx_e]),
                            "det_b_cov80_std3": int(det_bcov_s3[idx_e]),
                            "det_a_iou50_nostd": int(ma50_ns["gt_detected"][idx_e]),
                            "det_a_iou30_nostd": int(ma30_ns["gt_detected"][idx_e]),
                            "det_a_cov80_nostd": int(macov_ns["gt_detected"][idx_e]),
                            "det_b_iou50_nostd": int(mb50_ns["gt_detected"][idx_e]),
                            "det_b_iou30_nostd": int(mb30_ns["gt_detected"][idx_e]),
                            "det_b_cov80_nostd": int(mbcov_ns["gt_detected"][idx_e]),
                        }
                    )

            pd.DataFrame(e_rows).to_parquet(fe, index=False)
            pd.DataFrame(i_rows).to_parquet(fi, index=False)

            elapsed = time.time() - t0
            rate = end / max(elapsed, 1e-6)
            write_status(
                status_path,
                {
                    "stage": "t1cr_expanded_benchmark",
                    "state": "running",
                    "done": end,
                    "total": n_total,
                    "uied_workers": uied_workers,
                    "img_per_sec": round(rate, 2),
                    "elapsed_sec": round(elapsed, 1),
                    "eta_sec": round((n_total - end) / max(rate, 1e-6), 1),
                },
            )
    finally:
        if uied_pool is not None:
            uied_pool.shutdown(wait=True)

    df_elems = pd.concat([pd.read_parquet(p) for p in elem_chunks], ignore_index=True)
    df_imgs = pd.concat([pd.read_parquet(p) for p in img_chunks], ignore_index=True)
    return df_elems, df_imgs, idx_meta


def analyze_expanded_benchmark(
    df_elems: pd.DataFrame,
    df_imgs: pd.DataFrame,
    n_webui_cap: int,
) -> dict[str, Any]:
    """按 2 种过滤口径 × 3 种匹配口径 × 3 个范围汇总全部 F1/Recall、按类召回率与选择偏倚逻辑回归。"""
    # 对 WebUI 严格截取前 n_webui_cap 张通过 std3 的有效图（确保两套过滤口径在同一组图像集上可比；Rico 保留全部有效屏）
    rico_kept_ids = set(df_imgs[(df_imgs["dataset"] == "rico") & (df_imgs["kept_std3"])]["image_id"])
    webui_kept_list = df_imgs[(df_imgs["dataset"] == "webui") & (df_imgs["kept_std3"])][
        "image_id"
    ].tolist()[:n_webui_cap]
    webui_kept_ids = set(webui_kept_list)
    kept_ids = rico_kept_ids | webui_kept_ids

    sub_imgs = df_imgs[df_imgs["image_id"].isin(kept_ids)].copy()
    sub_elems = df_elems[df_elems["image_id"].isin(kept_ids)].copy()

    def _std(s: pd.Series) -> pd.Series:
        sd = float(s.std(ddof=0))
        return (s - float(s.mean())) / (sd if sd > 1e-9 else 1.0)

    def _add_z_features(df: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for _ds, grp in df.groupby("dataset", sort=False):
            g = grp.copy()
            sal_comp = 0.5 * _std(g["delta_e2000"]) + 0.5 * _std(g["lum_contrast"])
            g["salience_z"] = _std(sal_comp)
            img_cl = g.groupby("image_id")["clutter_raw"].first()
            g["clutter_z"] = (g["clutter_raw"] - float(img_cl.mean())) / max(
                float(img_cl.std(ddof=0)), 1e-9
            )
            parts.append(g)
        return pd.concat(parts, ignore_index=True)

    results: dict[str, Any] = {
        "sample_counts": {
            "rico_scanned": int((df_imgs["dataset"] == "rico").sum()),
            "rico_kept_images": int(len(rico_kept_ids)),
            "rico_dropped_images": int((df_imgs["dataset"] == "rico").sum() - len(rico_kept_ids)),
            "webui_scanned": int((df_imgs["dataset"] == "webui").sum()),
            "webui_kept_images": int(len(webui_kept_ids)),
            "total_kept_images": int(len(kept_ids)),
            "elements_filtered_std3": int(sub_elems["pass_std3"].sum()),
            "elements_no_std_filter": int(len(sub_elems)),
            "elements_dropped_by_std3": int((~sub_elems["pass_std3"]).sum()),
        },
        "matrix": {},
        "recall_by_class": {},
    }

    for filt_key, filt_suffix in (("filtered_std3", "std3"), ("no_std_filter", "nostd")):
        e_filt = sub_elems[sub_elems["pass_std3"]].copy() if filt_key == "filtered_std3" else sub_elems.copy()
        e_filt = _add_z_features(e_filt)
        results["matrix"][filt_key] = {}

        for match_key in ("iou50", "iou30", "cov80"):
            results["matrix"][filt_key][match_key] = {}
            for scope in ("rico", "webui", "combined"):
                e_sc = e_filt if scope == "combined" else e_filt[e_filt["dataset"] == scope]
                i_sc = sub_imgs if scope == "combined" else sub_imgs[sub_imgs["dataset"] == scope]
                results["matrix"][filt_key][match_key][scope] = {}

                for pname, pcode in (
                    ("candidate_a_omniparser", "a"),
                    ("candidate_b_uied", "b"),
                ):
                    det_col = f"det_{pcode}_{match_key}_{filt_suffix}"
                    n_gt = int(len(e_sc))
                    n_det = int(e_sc[det_col].sum())
                    n_pred = int(i_sc[f"n_pred_{pcode}"].sum())
                    recall = n_det / n_gt if n_gt > 0 else 0.0

                    if match_key in ("iou50", "iou30"):
                        tp_col = f"tp_{pcode}_{match_key}_{filt_suffix}"
                        n_tp = int(i_sc[tp_col].sum())
                        prec = n_tp / n_pred if n_pred > 0 else 0.0
                        f1 = (2.0 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
                    else:
                        n_tp = n_det
                        prec = float("nan")
                        f1 = float("nan")

                    sb = fit_selection_bias_logit(e_sc.rename(columns={det_col: "detected"}))
                    results["matrix"][filt_key][match_key][scope][pname] = {
                        "n_images": int(i_sc["image_id"].nunique()),
                        "n_gt": n_gt,
                        "n_pred": n_pred,
                        "n_detected": n_det,
                        "precision": None if np.isnan(prec) else float(prec),
                        "recall": float(recall),
                        "f1": None if np.isnan(f1) else float(f1),
                        "selection_bias": sb,
                    }

        # 按三大元素类别报告召回率（在主过滤 filtered_std3 与无过滤 no_std_filter 下均记录）
        results["recall_by_class"][filt_key] = {}
        for scope in ("rico", "webui", "combined"):
            e_sc = e_filt if scope == "combined" else e_filt[e_filt["dataset"] == scope]
            results["recall_by_class"][filt_key][scope] = {}
            for ecls in ("text", "image", "icon_control"):
                ec = e_sc[e_sc["elem_class"] == ecls]
                n_c = int(len(ec))
                row_cls: dict[str, Any] = {"n_gt": n_c}
                for match_key in ("iou50", "iou30", "cov80"):
                    row_cls[f"recall_a_{match_key}"] = (
                        float(ec[f"det_a_{match_key}_{filt_suffix}"].mean()) if n_c > 0 else 0.0
                    )
                    row_cls[f"recall_b_{match_key}"] = (
                        float(ec[f"det_b_{match_key}_{filt_suffix}"].mean()) if n_c > 0 else 0.0
                    )
                results["recall_by_class"][filt_key][scope][ecls] = row_cls

    # 按扩大后主口径（filtered_std3 + iou50 + combined）重新执行预定选型规则
    main_comb = results["matrix"]["filtered_std3"]["iou50"]["combined"]
    sel_main = select_primary_pipeline(
        main_comb["candidate_a_omniparser"], main_comb["candidate_b_uied"]
    )
    sel_main["selection_flipped_vs_t1c"] = bool(
        sel_main["primary_pipeline"] != "candidate_a_omniparser"
    )
    results["re_selection_main_iou50"] = sel_main

    # 同时检查无 std 过滤 + iou50 下选型是否一致
    nostd_comb = results["matrix"]["no_std_filter"]["iou50"]["combined"]
    results["re_selection_no_std_iou50"] = select_primary_pipeline(
        nostd_comb["candidate_a_omniparser"], nostd_comb["candidate_b_uied"]
    )

    return results, sub_elems


def compute_ueyes_coverage_and_outside_fixations(base: Path) -> dict[str, Any]:
    """在全量 1,980 张 UEyes 图像上按 4 类界面统计元素框精确并集覆盖面积比与框外主动注视比例。"""
    meta_df = pd.read_parquet(base / "data/interim/ueyes_images.parquet")
    elem_df = pd.read_parquet(base / "data/interim/ueyes_elements.parquet")
    fix_df = pd.read_parquet(base / "data/interim/ueyes_fixations.parquet")

    img_col = "image_name" if "image_name" in meta_df.columns else "Image Name"
    cat_col = "category" if "category" in meta_df.columns else "Category"

    boxes_by_img: dict[str, np.ndarray] = {}
    for img_name, grp in elem_df.groupby("image_name", sort=False):
        boxes_by_img[str(img_name)] = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)

    # 1) 精确像素并集覆盖面积比
    cov_rows: list[dict[str, Any]] = []
    meta_map: dict[str, tuple[str, int, int]] = {}
    for r in meta_df[[img_col, cat_col, "width", "height"]].itertuples(index=False, name=None):
        img_name, cat, w, h = str(r[0]), str(r[1]), int(r[2]), int(r[3])
        meta_map[img_name] = (cat, w, h)
        boxes = boxes_by_img.get(img_name, np.zeros((0, 4), dtype=np.float64))
        ratio = compute_union_box_area_ratio(boxes, w, h)
        cov_rows.append(
            {
                "image_name": img_name,
                "category": cat,
                "n_elements": int(len(boxes)),
                "union_area_coverage": float(ratio),
            }
        )
    cov_df = pd.DataFrame(cov_rows)

    # 2) 落在任何元素框外的主动注视比例（onset_sec >= 0.08）
    fix_active = fix_df[fix_df["onset_sec"] >= 0.08].copy()

    # T1b 确定的全局纵向仿射参数：scale_y = 0.970, dy = +66.0 屏幕像素
    modes = [
        ("affine_tol_0_5deg", True, 0.5),
        ("affine_tol_0_0deg", True, 0.0),
        ("raw_tol_0_5deg", False, 0.5),
        ("raw_tol_0_0deg", False, 0.0),
        ("raw_tol_1_0deg", False, 1.0),
    ]
    accum: dict[str, dict[str, dict[str, int]]] = {
        m[0]: {
            cat: {"n_in_bounds": 0, "n_hit_in_bounds": 0, "n_all_active": 0, "n_hit_all_active": 0}
            for cat in ("overall", "desktop", "mobile", "poster", "web")
        }
        for m in modes
    }

    for img_name, grp in fix_active.groupby("image_name", sort=False):
        key = str(img_name)
        if key not in meta_map:
            continue
        cat, w, h = meta_map[key]
        boxes = boxes_by_img.get(key, np.zeros((0, 4), dtype=np.float64))
        xs = grp["fpogx_px"].to_numpy(dtype=np.float64)
        ys_raw = grp["fpogy_px"].to_numpy(dtype=np.float64)
        ys_aff = apply_vertical_screen_transform(ys_raw, w, h, dy_screen=66.0, scale_y=0.970)

        in_b_raw = (xs >= 0.0) & (xs < w) & (ys_raw >= 0.0) & (ys_raw < h)
        in_b_aff = (xs >= 0.0) & (xs < w) & (ys_aff >= 0.0) & (ys_aff < h)

        for mode_name, use_aff, deg in modes:
            ys_use = ys_aff if use_aff else ys_raw
            in_b = in_b_aff if use_aff else in_b_raw
            tol_px = image_tolerance_px_from_deg(deg, w, h)
            pts = np.column_stack([xs, ys_use])
            hits = points_hit_any_box_with_tolerance(pts, boxes, tol_px=tol_px)
            n_all = int(len(xs))
            h_all = int(hits.sum())
            n_in = int(in_b.sum())
            h_in = int(hits[in_b].sum())
            for scope in ("overall", cat):
                d = accum[mode_name][scope]
                d["n_all_active"] += n_all
                d["n_hit_all_active"] += h_all
                d["n_in_bounds"] += n_in
                d["n_hit_in_bounds"] += h_in

    def _cov_stats(s: pd.Series) -> dict[str, float]:
        arr = s.to_numpy(dtype=np.float64)
        p05, p25, p50, p75, p95 = np.percentile(arr, [5, 25, 50, 75, 95])
        return {
            "n_images": int(len(arr)),
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)),
            "p05": float(p05),
            "p25": float(p25),
            "p50": float(p50),
            "p75": float(p75),
            "p95": float(p95),
            "iqr": float(p75 - p25),
        }

    area_summary = {"overall": _cov_stats(cov_df["union_area_coverage"])}
    for cat, grp in cov_df.groupby("category", sort=True):
        area_summary[str(cat)] = _cov_stats(grp["union_area_coverage"])

    outside_summary: dict[str, Any] = {}
    for mode_name, scopes in accum.items():
        outside_summary[mode_name] = {}
        for scope, d in scopes.items():
            n_in = d["n_in_bounds"]
            n_all = d["n_all_active"]
            outside_summary[mode_name][scope] = {
                "n_in_bounds_active": n_in,
                "hit_rate_in_bounds": float(d["n_hit_in_bounds"] / n_in) if n_in else 0.0,
                "outside_rate_in_bounds": float(1.0 - d["n_hit_in_bounds"] / n_in) if n_in else 1.0,
                "n_all_active": n_all,
                "outside_rate_all_active": float(1.0 - d["n_hit_all_active"] / n_all) if n_all else 1.0,
            }

    return {
        "area_coverage_by_category": area_summary,
        "outside_box_fixations": outside_summary,
        "per_image_coverage_df": cov_df,
    }


def plot_t1cr_diagnostics(
    bench_summary: dict[str, Any],
    ueyes_cov: dict[str, Any],
    out_fig: Path,
) -> None:
    """绘制 T1c-r 补做 4 联综合诊断图。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=160)

    # Panel A: 扩大基准 (Combined, filtered_std3) 三种匹配口径召回率对比
    ax = axes[0, 0]
    mkeys = ["iou50", "iou30", "cov80"]
    mlabels = ["IoU >= 0.5\n(Primary)", "IoU >= 0.3\n(Relaxed)", "Coverage >= 80%\n(Center-in-GT)"]
    x = np.arange(len(mkeys))
    w = 0.34
    ra = [bench_summary["matrix"]["filtered_std3"][k]["combined"]["candidate_a_omniparser"]["recall"] * 100 for k in mkeys]
    rb = [bench_summary["matrix"]["filtered_std3"][k]["combined"]["candidate_b_uied"]["recall"] * 100 for k in mkeys]
    b1 = ax.bar(x - w / 2, ra, width=w, color="#1f77b4", label="A (OmniParser v2)")
    b2 = ax.bar(x + w / 2, rb, width=w, color="#ff7f0e", label="B (UIED)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(mlabels, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Combined Benchmark Recall (%)")
    ax.set_title("(A) Expanded Benchmark Recall Across 3 Matching Definitions", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel B: 6 种 (过滤 × 匹配口径) 组合下 Combined β_sal×clutter 95% 聚类 CI 森林图
    ax = axes[0, 1]
    pos = 0
    y_pos, y_lbl = [], []
    for fkey, flbl in (("filtered_std3", "Std>=3"), ("no_std_filter", "NoStd")):
        for mkey, mlbl in (("iou50", "IoU0.5"), ("iou30", "IoU0.3"), ("cov80", "Cov80")):
            for pname, plbl, col in (
                ("candidate_a_omniparser", "A", "#1f77b4"),
                ("candidate_b_uied", "B", "#ff7f0e"),
            ):
                c = bench_summary["matrix"][fkey][mkey]["combined"][pname]["selection_bias"]["coefficients"]["sal_x_clutter"]
                ax.errorbar(
                    c["coef"],
                    pos,
                    xerr=[[c["coef"] - c["ci95_low"]], [c["ci95_high"] - c["coef"]]],
                    fmt="o",
                    color=col,
                    capsize=3.5,
                    lw=1.8,
                )
                y_pos.append(pos)
                y_lbl.append(f"{flbl} | {mlbl} | {plbl}")
                pos += 1
    ax.axvline(0.0, color="#333333", ls="--", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_lbl, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Log-Odds Interaction beta (salience_z x clutter_z)")
    ax.set_title("(B) Selection Bias Sensitivity (Filter x Matching, 95% CI)", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: 按元素类别（text / image / icon_control）召回率对比（主口径 IoU0.5 与覆盖口径 Cov80）
    ax = axes[1, 0]
    classes = ["text", "image", "icon_control"]
    clabels = ["Text", "Image", "Icon & Control"]
    x = np.arange(len(classes))
    w = 0.2
    rc = bench_summary["recall_by_class"]["filtered_std3"]["combined"]
    ax.bar(x - 1.5 * w, [rc[c]["recall_a_iou50"] * 100 for c in classes], width=w, color="#1f77b4", label="A (IoU>=0.5)")
    ax.bar(x - 0.5 * w, [rc[c]["recall_b_iou50"] * 100 for c in classes], width=w, color="#ff7f0e", label="B (IoU>=0.5)")
    ax.bar(x + 0.5 * w, [rc[c]["recall_a_cov80"] * 100 for c in classes], width=w, color="#aec7e8", label="A (Cov>=80%)")
    ax.bar(x + 1.5 * w, [rc[c]["recall_b_cov80"] * 100 for c in classes], width=w, color="#ffbb78", label="B (Cov>=80%)")
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=9.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Benchmark Recall (%)")
    ax.set_title("(C) Combined Recall by Element Category", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="best")

    # Panel D: UEyes 四类界面元素并集面积覆盖率 vs 框外主动注视比例（主口径仿射+0.5° 与 0°）
    ax = axes[1, 1]
    cats = ["desktop", "mobile", "poster", "web"]
    x = np.arange(len(cats))
    w = 0.26
    cov_mean = [ueyes_cov["area_coverage_by_category"][c]["mean"] * 100 for c in cats]
    out_aff05 = [ueyes_cov["outside_box_fixations"]["affine_tol_0_5deg"][c]["outside_rate_in_bounds"] * 100 for c in cats]
    out_aff00 = [ueyes_cov["outside_box_fixations"]["affine_tol_0_0deg"][c]["outside_rate_in_bounds"] * 100 for c in cats]
    b_cov = ax.bar(x - w, cov_mean, width=w, color="#2ca02c", label="Element Union Area (%)")
    b_o05 = ax.bar(x, out_aff05, width=w, color="#d62728", label="Outside-Box Fix (Affine+0.5 deg)")
    b_o00 = ax.bar(x + w, out_aff00, width=w, color="#ff9896", label="Outside-Box Fix (Affine+0 deg)")
    for bars in (b_cov, b_o05, b_o00):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(D) UEyes Element Area Coverage & Outside-Box Active Fixations", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="best")

    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="执行 T1c-r 扩大基准与敏感性补做")
    parser.add_argument("--base-dir", type=Path, default=Path("/content/zhengyiwen"))
    parser.add_argument("--n-webui", type=int, default=1100)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--max-rico", type=int, default=None)
    parser.add_argument("--uied-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    base = args.base_dir
    status_path = base / "logs/t1cr_status.json"
    out_dir = base / "outputs/t1c_r"
    reports_dir = base / "reports"
    models_dir = base / "outputs/models"
    manifest_dir = base / "outputs/manifest"
    for d in (out_dir, reports_dir, models_dir, manifest_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    write_status(status_path, {"stage": "init", "state": "running"})

    # Stage 1: UEyes 全量 1,980 张图覆盖率与框外注视比例（快速先算）
    write_status(status_path, {"stage": "ueyes_coverage", "state": "running"})
    ueyes_cov = compute_ueyes_coverage_and_outside_fixations(base)
    per_img_cov_df: pd.DataFrame = ueyes_cov.pop("per_image_coverage_df")
    per_img_cov_df.to_csv(reports_dir / "T1c_r_ueyes_coverage_by_image.csv", index=False)

    # Stage 2: 扩大基准（Rico 全部测试唯一屏 + WebUI >= 1,000 页）分片评测
    df_elems, df_imgs, idx_meta = run_expanded_benchmark_chunks(
        base=base,
        n_webui_target=args.n_webui,
        seed=args.seed,
        chunk_size=args.chunk_size,
        status_path=status_path,
        max_rico=args.max_rico,
        uied_workers=args.uied_workers,
    )

    write_status(status_path, {"stage": "analyze_and_export", "state": "running"})
    bench_summary, kept_elems_df = analyze_expanded_benchmark(
        df_elems, df_imgs, n_webui_cap=args.n_webui
    )

    # 持久化扩大基准 GT 元素与 6 项检出缓存（供 T4 完成后直接用最终 salience_z & clutter_z 重估选择函数）
    cache_parquet = base / "data/interim/t1cr_benchmark_elements.parquet"
    kept_elems_df.to_parquet(cache_parquet, index=False)

    # 更新代理版检出概率模型（注明为 T1c-r 扩大基准代理版，待 T4 完成后以最终变量替换）
    ipw_proxy = {
        "status": "proxy_expanded_t1c_r_to_be_replaced_after_T4",
        "selected_primary_pipeline": bench_summary["re_selection_main_iou50"]["primary_pipeline"],
        "selection_flipped_vs_t1c": bench_summary["re_selection_main_iou50"]["selection_flipped_vs_t1c"],
        "models_filtered_std3_iou50": {
            scope: {
                pname: {
                    "predictor_params": bench_summary["matrix"]["filtered_std3"]["iou50"][scope][pname]["selection_bias"]["predictor_params"],
                    "feature_order": bench_summary["matrix"]["filtered_std3"]["iou50"][scope][pname]["selection_bias"]["feature_order"],
                    "detection_rate": bench_summary["matrix"]["filtered_std3"]["iou50"][scope][pname]["selection_bias"]["detection_rate"],
                    "n_elements": bench_summary["matrix"]["filtered_std3"]["iou50"][scope][pname]["selection_bias"]["n_elements"],
                }
                for pname in ("candidate_a_omniparser", "candidate_b_uied")
            }
            for scope in ("rico", "webui", "combined")
        },
    }
    ipw_path = models_dir / "t1cr_detection_prob_model_proxy.json"
    ipw_path.write_text(json.dumps(ipw_proxy, ensure_ascii=False, indent=2), encoding="utf-8")

    # 导出结构化 CSV 汇总表
    sens_rows = []
    for fkey in ("filtered_std3", "no_std_filter"):
        for mkey in ("iou50", "iou30", "cov80"):
            for scope in ("rico", "webui", "combined"):
                for pname in ("candidate_a_omniparser", "candidate_b_uied"):
                    m = bench_summary["matrix"][fkey][mkey][scope][pname]
                    sb = m["selection_bias"]["coefficients"]["sal_x_clutter"]
                    sens_rows.append(
                        {
                            "filter_mode": fkey,
                            "match_mode": mkey,
                            "benchmark": scope,
                            "pipeline": pname,
                            "n_images": m["n_images"],
                            "n_gt": m["n_gt"],
                            "n_pred": m["n_pred"],
                            "n_detected": m["n_detected"],
                            "precision": m["precision"],
                            "recall": m["recall"],
                            "f1": m["f1"],
                            "beta_sal_x_clutter": sb["coef"],
                            "beta_se_cluster": sb["se_cluster"],
                            "beta_ci95_low": sb["ci95_low"],
                            "beta_ci95_high": sb["ci95_high"],
                            "beta_p_value": sb["p_value"],
                        }
                    )
    pd.DataFrame(sens_rows).to_csv(reports_dir / "T1c_r_sensitivity_metrics.csv", index=False)

    cls_rows = []
    for fkey in ("filtered_std3", "no_std_filter"):
        for scope in ("rico", "webui", "combined"):
            for ecls in ("text", "image", "icon_control"):
                row = bench_summary["recall_by_class"][fkey][scope][ecls]
                cls_rows.append({"filter_mode": fkey, "benchmark": scope, "elem_class": ecls, **row})
    pd.DataFrame(cls_rows).to_csv(reports_dir / "T1c_r_recall_by_class.csv", index=False)

    # 绘图
    fig_path = reports_dir / "figures/T1c_r_sensitivity_and_recall.png"
    plot_t1cr_diagnostics(bench_summary, ueyes_cov, fig_path)

    checksums = {
        "t1cr_benchmark_elements.parquet": {
            "bytes": int(cache_parquet.stat().st_size),
            "sha256": sha256_file(cache_parquet),
            "rows": int(len(kept_elems_df)),
        },
        "t1cr_detection_prob_model_proxy.json": {
            "bytes": int(ipw_path.stat().st_size),
            "sha256": sha256_file(ipw_path),
        },
    }
    (manifest_dir / "t1cr_checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    full_summary = {
        "index_meta": idx_meta,
        "benchmark": bench_summary,
        "ueyes_coverage": ueyes_cov,
        "checksums": checksums,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "t1cr_summary.json").write_text(
        json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_status(
        status_path,
        {
            "stage": "done",
            "state": "done",
            "primary_pipeline": bench_summary["re_selection_main_iou50"]["primary_pipeline"],
            "selection_flipped": bench_summary["re_selection_main_iou50"]["selection_flipped_vs_t1c"],
            "total_kept_images": bench_summary["sample_counts"]["total_kept_images"],
            "elements_filtered_std3": bench_summary["sample_counts"]["elements_filtered_std3"],
            "elapsed_sec": round(time.time() - t0, 1),
        },
    )
    print(json.dumps(bench_summary["re_selection_main_iou50"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
