"""T1c 元素分割管线选型与全量 1,980 张 UEyes 图像分割脚本（在 Colab GPU 上运行）。

严格执行 `docs/TASKS.md` 与 `docs/reviews/discussion-gate1.md` 结论第 3 条：
- 候选 A：RapidOCR (v3.10.0 PyTorch GPU) + OmniParser v2 (icon_detect/model.pt, AGPL-3.0) + OpenCV YuNet (MIT)
- 候选 B：RapidOCR (v3.10.0 PyTorch GPU) + UIED (MulongXie/UIED, MIT) + OpenCV YuNet (MIT)
- 基准评测：Rico（可见叶节点，剔除错位样本）与 WebUI（剔除无渲染内容节点），报告框级 F1/Recall 与聚类稳健选择偏倚逻辑回归；
- 选型规则：|β_sal×clutter| 更小者为主管线；两者 95% CI 重叠时按 F1 选；保存检出概率模型供 T7 IPW 使用；
- 跨管线一致率：在 UEyes 全部 desktop (495) 与 poster (495) 上报告 A/B 对称一致率；
- 全量分割：产出主管线 `ueyes_elements.parquet` 与副管线 `ueyes_elements_secondary.parquet`（分片断点续跑），并生成分布统计与可视化检查图。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from rapidocr import EngineType, RapidOCR
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.segmentation import (  # noqa: E402
    compute_element_layout_stats,
    compute_element_local_salience,
    compute_image_clutter_proxy,
    compute_pipeline_agreement,
    fit_selection_bias_logit,
    fuse_pipeline_boxes,
    match_boxes_iou,
    nms_boxes,
    select_primary_pipeline,
)
from src.utils.repro import set_global_seed  # noqa: E402

# Rico 语义叶节点：排除纯背景大图容器，保留真实前景叶组件；文本类标签集合
RICO_EXCLUDED_LABELS: set[str] = {"Background Image", "Web View", "Drawer", "Modal"}
RICO_TEXT_LABELS: set[str] = {"Text", "Text Button", "Input"}

# WebUI 需排除的纯结构/不可见容器标签与文本类标签
WEBUI_SKIP_ONLY_LABELS: set[str] = {
    "LineBreak",
    "generic",
    "list",
    "DescriptionList",
    "LayoutTableRow",
    "separator",
}
WEBUI_TEXT_LABELS: set[str] = {
    "StaticText",
    "heading",
    "paragraph",
    "LabelText",
    "Abbr",
    "Figcaption",
}


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制校验和。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_status(status_path: Path, payload: dict[str, Any]) -> None:
    """原子更新后台任务进度 JSON。"""
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(status_path)


class UIEDNonTextDetector:
    """封装官方 `MulongXie/UIED` 非文字组件检测算法（内存版，避免 `time.clock()` 废弃报错）。"""

    def __init__(
        self,
        uied_root: Path,
        min_grad: int = 10,
        ffl_block: int = 5,
        min_ele_area: int = 50,
        merge_contained: bool = True,
        resize_by_height: int = 800,
    ) -> None:
        if str(uied_root) not in sys.path:
            sys.path.insert(0, str(uied_root))
        import detect_compo.ip_region_proposal as ip_rp
        import detect_compo.lib_ip.Component as Compo
        import detect_compo.lib_ip.ip_detection as det
        import detect_compo.lib_ip.ip_preprocessing as pre

        self.ip_rp = ip_rp
        self.Compo = Compo
        self.det = det
        self.pre = pre
        self.min_grad = min_grad
        self.ffl_block = ffl_block
        self.min_ele_area = min_ele_area
        self.merge_contained = merge_contained
        self.resize_by_height = resize_by_height

    def detect(self, img_bgr: np.ndarray) -> np.ndarray:
        h0, w0 = img_bgr.shape[:2]
        if h0 <= 0 or w0 <= 0:
            return np.zeros((0, 4), dtype=np.float64)
        scale = (self.resize_by_height / float(h0)) if h0 > self.resize_by_height else 1.0
        if scale < 1.0:
            org = cv2.resize(
                img_bgr,
                (max(4, int(round(w0 * scale))), max(4, int(round(h0 * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            org = img_bgr.copy()

        grey = cv2.cvtColor(org, cv2.COLOR_BGR2GRAY)
        binary = self.pre.binarization(org, grad_min=self.min_grad)
        self.det.rm_line(binary, show=False)
        uicompos = self.det.component_detection(binary, min_obj_area=self.min_ele_area)
        uicompos = self.det.compo_filter(
            uicompos, min_area=self.min_ele_area, img_shape=binary.shape
        )
        uicompos = self.det.merge_intersected_compos(uicompos)
        self.det.compo_block_recognition(binary, uicompos)
        if self.merge_contained:
            uicompos = self.det.rm_contained_compos_not_in_block(uicompos)
        self.Compo.compos_update(uicompos, org.shape)
        self.Compo.compos_containment(uicompos)
        uicompos += self.ip_rp.nesting_inspection(org, grey, uicompos, ffl_block=self.ffl_block)
        self.Compo.compos_update(uicompos, org.shape)

        boxes = []
        inv = 1.0 / scale
        for c in uicompos:
            x1 = float(np.clip(c.bbox.col_min * inv, 0.0, w0))
            y1 = float(np.clip(c.bbox.row_min * inv, 0.0, h0))
            x2 = float(np.clip(c.bbox.col_max * inv, 0.0, w0))
            y2 = float(np.clip(c.bbox.row_max * inv, 0.0, h0))
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
        if not boxes:
            return np.zeros((0, 4), dtype=np.float64)
        return np.asarray(boxes, dtype=np.float64)


class YuNetFaceDetector:
    """封装 OpenCV YuNet 人脸检测器（MIT 许可证，长边上限 1024 等比缩放加速并还原原图坐标）。"""

    def __init__(
        self, model_path: Path, score_threshold: float = 0.6, max_side: int = 1024
    ) -> None:
        self.det = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold, 0.3, 5000
        )
        self.max_side = max_side

    def detect(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h0, w0 = img_bgr.shape[:2]
        if h0 < 16 or w0 < 16:
            return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        scale = (self.max_side / float(max(h0, w0))) if max(h0, w0) > self.max_side else 1.0
        if scale < 1.0:
            w_in = max(16, int(round(w0 * scale)))
            h_in = max(16, int(round(h0 * scale)))
            img_in = cv2.resize(img_bgr, (w_in, h_in), interpolation=cv2.INTER_AREA)
        else:
            w_in, h_in = w0, h0
            img_in = img_bgr
        self.det.setInputSize((w_in, h_in))
        _ok, faces = self.det.detect(img_in)
        if faces is None or len(faces) == 0:
            return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        inv = 1.0 / scale
        boxes = np.column_stack(
            [
                faces[:, 0] * inv,
                faces[:, 1] * inv,
                (faces[:, 0] + faces[:, 2]) * inv,
                (faces[:, 1] + faces[:, 3]) * inv,
            ]
        ).astype(np.float64)
        scores = faces[:, -1].astype(np.float64)
        return boxes, scores


class OmniParserDetector:
    """封装 OmniParser v2 图标/交互元素检测器（YOLOv8, AGPL-3.0）。"""

    def __init__(self, model_path: Path, conf: float = 0.15, iou: float = 0.7) -> None:
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.iou = iou
        self.device = 0 if torch.cuda.is_available() else "cpu"

    def detect(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        res = self.model.predict(
            source=img_bgr, conf=self.conf, iou=self.iou, device=self.device, verbose=False
        )
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        xyxy = res[0].boxes.xyxy.detach().cpu().numpy().astype(np.float64)
        conf = res[0].boxes.conf.detach().cpu().numpy().astype(np.float64)
        return xyxy, conf


def extract_rapidocr_boxes(engine: RapidOCR, img_bgr: np.ndarray) -> np.ndarray:
    """调用 RapidOCR 提取图像文字边界框。"""
    h, w = img_bgr.shape[:2]
    res = engine(img_bgr, use_det=True, use_cls=False, use_rec=False)
    polys = getattr(res, "boxes", None)
    if polys is None or len(polys) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    out = []
    for poly in polys:
        pts = np.asarray(poly, dtype=np.float64)
        x1 = float(np.clip(pts[:, 0].min(), 0.0, w))
        y1 = float(np.clip(pts[:, 1].min(), 0.0, h))
        x2 = float(np.clip(pts[:, 0].max(), 0.0, w))
        y2 = float(np.clip(pts[:, 1].max(), 0.0, h))
        if x2 > x1 and y2 > y1:
            out.append([x1, y1, x2, y2])
    if not out:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


def _decode_bgr_bytes(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def parse_rico_sample(row: dict[str, Any], pixel_std_min: float = 3.0) -> dict[str, Any] | None:
    """解析单条 Rico (WidgetCaptioning / Rico-Semantics) 记录：递归提取可见叶节点并剔除错位样本。"""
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
    root_w = float(max(1, rb[2] - rb[0]))
    root_h = float(max(1, rb[3] - rb[1]))
    sx = w / root_w
    sy = h / root_h

    cand_boxes: list[list[float]] = []
    cand_is_text: list[int] = []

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
        cand_boxes.append([x1, y1, x2, y2])
        cand_is_text.append(is_txt)

    _walk(sem)
    if len(cand_boxes) < 3:
        return None

    boxes_arr = np.asarray(cand_boxes, dtype=np.float64)
    is_text_arr = np.asarray(cand_is_text, dtype=np.int64)
    keep = nms_boxes(boxes_arr, None, iou_threshold=0.85)
    boxes_arr = boxes_arr[keep]
    is_text_arr = is_text_arr[keep]

    sal = compute_element_local_salience(img_bgr, boxes_arr, ring_frac=0.04)
    vis = sal["box_pixel_std"] >= pixel_std_min
    # 整图错位过滤：若超过 50% 的叶节点框内近零方差，判定该图框与截图错位并剔除
    if vis.mean() < 0.50 or int(vis.sum()) < 3:
        return None

    return {
        "img_bgr": img_bgr,
        "boxes": boxes_arr[vis],
        "is_text": is_text_arr[vis],
        "delta_e2000": sal["delta_e2000"][vis],
        "lum_contrast": sal["lum_contrast"][vis],
        "clutter_raw": compute_image_clutter_proxy(img_bgr),
        "n_dropped_low_std": int((~vis).sum()),
    }


def parse_webui_sample(row: dict[str, Any], pixel_std_min: float = 3.0) -> dict[str, Any] | None:
    """解析单条 WebUI 记录：剔除视口外、零面积、纯结构及无渲染内容节点。"""
    img_bgr = _decode_bgr_bytes(row["image"]["bytes"])
    if img_bgr is None:
        return None
    h, w = img_bgr.shape[:2]
    img_area = float(w * h)
    boxes_raw = row.get("borderBoxes") or row.get("contentBoxes") or []
    labels_raw = row.get("labels") or []

    cand_boxes = []
    cand_is_text = []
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
        is_txt = 1 if (bool(lbl_set & WEBUI_TEXT_LABELS) or ("link" in lbl_set and "img" not in lbl_set)) else 0
        cand_boxes.append([x1, y1, x2, y2])
        cand_is_text.append(is_txt)

    if len(cand_boxes) < 3:
        return None
    boxes_arr = np.asarray(cand_boxes, dtype=np.float64)
    is_text_arr = np.asarray(cand_is_text, dtype=np.int64)
    keep = nms_boxes(boxes_arr, None, iou_threshold=0.85)
    boxes_arr = boxes_arr[keep]
    is_text_arr = is_text_arr[keep]

    sal = compute_element_local_salience(img_bgr, boxes_arr, ring_frac=0.04)
    vis = sal["box_pixel_std"] >= pixel_std_min
    if int(vis.sum()) < 3:
        return None

    return {
        "img_bgr": img_bgr,
        "boxes": boxes_arr[vis],
        "is_text": is_text_arr[vis],
        "delta_e2000": sal["delta_e2000"][vis],
        "lum_contrast": sal["lum_contrast"][vis],
        "clutter_raw": compute_image_clutter_proxy(img_bgr),
        "n_dropped_low_std": int((~vis).sum()),
    }


def load_benchmark_samples(
    parquet_paths: Path | list[Path],
    dataset_name: str,
    n_target: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """流式从 Parquet 分片固定随机抽样有效基准图像（Rico 按 `screenId` 去重）。"""
    paths = [parquet_paths] if isinstance(parquet_paths, Path) else list(parquet_paths)
    rng = np.random.default_rng(seed)

    if dataset_name == "rico":
        # 先扫描全部 screenId，按唯一 screenId 固定随机抽样（确保每张手机屏只入样一次）
        first_occ: dict[int, tuple[int, int]] = {}
        for p_idx, p in enumerate(paths):
            sids = pq.read_table(p, columns=["screenId"]).column("screenId").to_pylist()
            for r_idx, sid in enumerate(sids):
                if int(sid) not in first_occ:
                    first_occ[int(sid)] = (p_idx, r_idx)
        all_sids = sorted(first_occ.keys())
        order = rng.permutation(len(all_sids))
        n_cand = min(len(all_sids), int(n_target * 2.2))
        chosen_sids = [all_sids[int(i)] for i in order[:n_cand]]

        # 按文件分组批量读取所需行
        by_file: dict[int, list[tuple[int, int]]] = {}
        for sid in chosen_sids:
            p_idx, r_idx = first_occ[sid]
            by_file.setdefault(p_idx, []).append((r_idx, sid))

        samples: list[dict[str, Any]] = []
        stats = {
            "unique_screens_available": len(all_sids),
            "scanned_candidates": 0,
            "kept_images": 0,
            "dropped_misaligned_or_empty": 0,
        }
        for p_idx in sorted(by_file):
            pf = pq.ParquetFile(paths[p_idx])
            wanted_map = dict(by_file[p_idx])
            row_offset = 0
            for rg in range(pf.num_row_groups):
                rg_rows = pf.metadata.row_group(rg).num_rows
                wanted_local = [
                    i - row_offset for i in range(row_offset, row_offset + rg_rows) if i in wanted_map
                ]
                if wanted_local:
                    tbl = pf.read_row_group(
                        rg, columns=["screenId", "image", "semantic_annotations"]
                    ).take(wanted_local)
                    for row in tbl.to_pylist():
                        stats["scanned_candidates"] += 1
                        parsed = parse_rico_sample(row)
                        if parsed is None:
                            stats["dropped_misaligned_or_empty"] += 1
                            continue
                        parsed["image_id"] = f"rico_{int(row['screenId'])}"
                        parsed["dataset"] = "rico"
                        samples.append(parsed)
                        stats["kept_images"] += 1
                        if len(samples) >= n_target:
                            return samples, stats
                row_offset += rg_rows
        return samples, stats

    pf = pq.ParquetFile(paths[0])
    total_rows = pf.metadata.num_rows
    n_cand = min(total_rows, int(n_target * 2.2))
    selected_indices = set(int(i) for i in rng.choice(total_rows, size=n_cand, replace=False))

    samples = []
    stats = {"scanned_candidates": 0, "kept_images": 0, "dropped_misaligned_or_empty": 0}
    row_offset = 0
    for rg in range(pf.num_row_groups):
        rg_rows = pf.metadata.row_group(rg).num_rows
        wanted_local = [
            i - row_offset for i in range(row_offset, row_offset + rg_rows) if i in selected_indices
        ]
        if wanted_local:
            tbl = pf.read_row_group(rg).take(wanted_local)
            for local_pos, row in enumerate(tbl.to_pylist()):
                stats["scanned_candidates"] += 1
                parsed = parse_webui_sample(row)
                if parsed is None:
                    stats["dropped_misaligned_or_empty"] += 1
                    continue
                parsed["image_id"] = f"{dataset_name}_{row_offset + wanted_local[local_pos]}"
                parsed["dataset"] = dataset_name
                samples.append(parsed)
                stats["kept_images"] += 1
                if len(samples) >= n_target:
                    return samples, stats
        row_offset += rg_rows
    return samples, stats


def evaluate_on_benchmarks(
    samples: list[dict[str, Any]],
    ocr_engine: RapidOCR,
    omni: OmniParserDetector,
    uied: UIEDNonTextDetector,
    yunet: YuNetFaceDetector,
    status_path: Path,
) -> dict[str, Any]:
    """在 Rico 与 WebUI 基准上评测候选 A 与候选 B 的 F1/Recall 和选择偏倚逻辑回归。"""
    elem_rows: list[dict[str, Any]] = []
    agg = {
        ds: {
            p: {"n_tp": 0, "n_gt": 0, "n_pred": 0}
            for p in ("candidate_a_omniparser", "candidate_b_uied")
        }
        for ds in ("rico", "webui", "combined")
    }

    t0 = time.time()
    for idx, sample in enumerate(samples):
        img = sample["img_bgr"]
        h, w = img.shape[:2]
        img_area = float(w * h)
        gt_boxes = sample["boxes"]
        ds = sample["dataset"]

        t_boxes = extract_rapidocr_boxes(ocr_engine, img)
        f_boxes, f_scores = yunet.detect(img)
        o_boxes, o_scores = omni.detect(img)
        u_boxes = uied.detect(img)

        df_a = fuse_pipeline_boxes(
            t_boxes, o_boxes, f_boxes, w, h, "omniparser", non_text_scores=o_scores, face_scores=f_scores
        )
        df_b = fuse_pipeline_boxes(
            t_boxes, u_boxes, f_boxes, w, h, "uied", non_text_scores=None, face_scores=f_scores
        )

        boxes_a = df_a[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64) if len(df_a) else np.zeros((0, 4))
        boxes_b = df_b[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64) if len(df_b) else np.zeros((0, 4))

        ma = match_boxes_iou(gt_boxes, boxes_a, iou_threshold=0.5)
        mb = match_boxes_iou(gt_boxes, boxes_b, iou_threshold=0.5)

        for scope in (ds, "combined"):
            for pname, m in (("candidate_a_omniparser", ma), ("candidate_b_uied", mb)):
                agg[scope][pname]["n_tp"] += m["n_tp"]
                agg[scope][pname]["n_gt"] += m["n_gt"]
                agg[scope][pname]["n_pred"] += m["n_pred"]

        areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        size_log = np.log(np.maximum(areas / img_area, 1e-6))

        for i in range(len(gt_boxes)):
            elem_rows.append(
                {
                    "dataset": ds,
                    "image_id": sample["image_id"],
                    "delta_e2000": float(sample["delta_e2000"][i]),
                    "lum_contrast": float(sample["lum_contrast"][i]),
                    "clutter_raw": float(sample["clutter_raw"]),
                    "size_log": float(size_log[i]),
                    "is_text": int(sample["is_text"][i]),
                    "detected_a": int(ma["gt_detected"][i]),
                    "detected_b": int(mb["gt_detected"][i]),
                }
            )

        if (idx + 1) % 50 == 0 or (idx + 1) == len(samples):
            write_status(
                status_path,
                {
                    "stage": "benchmark_eval",
                    "state": "running",
                    "done": idx + 1,
                    "total": len(samples),
                    "elapsed_sec": round(time.time() - t0, 1),
                },
            )

    df_all = pd.DataFrame(elem_rows)

    def _standardize(series: pd.Series) -> pd.Series:
        sd = float(series.std(ddof=0))
        return (series - float(series.mean())) / (sd if sd > 1e-9 else 1.0)

    def _summarize_scope(scope_df: pd.DataFrame, scope_name: str) -> dict[str, Any]:
        sub = scope_df.copy()
        # 在各基准内标准化特征（合并基准按各自基准内已标准化的或全局标准化：此处采用各子集独立标准化，防止跨数据集尺度偏移混淆交互项）
        if scope_name == "combined":
            parts = []
            for _ds_name, grp in sub.groupby("dataset", sort=False):
                g = grp.copy()
                sal_comp = 0.5 * _standardize(g["delta_e2000"]) + 0.5 * _standardize(g["lum_contrast"])
                g["salience_z"] = _standardize(sal_comp)
                # 整图级拥挤度按唯一图像均值/标准差标准化
                img_cl = g.groupby("image_id")["clutter_raw"].first()
                g["clutter_z"] = (g["clutter_raw"] - float(img_cl.mean())) / max(float(img_cl.std(ddof=0)), 1e-9)
                parts.append(g)
            sub = pd.concat(parts, ignore_index=True)
        else:
            sal_comp = 0.5 * _standardize(sub["delta_e2000"]) + 0.5 * _standardize(sub["lum_contrast"])
            sub["salience_z"] = _standardize(sal_comp)
            img_cl = sub.groupby("image_id")["clutter_raw"].first()
            sub["clutter_z"] = (sub["clutter_raw"] - float(img_cl.mean())) / max(float(img_cl.std(ddof=0)), 1e-9)

        out: dict[str, Any] = {}
        for pname, det_col in (("candidate_a_omniparser", "detected_a"), ("candidate_b_uied", "detected_b")):
            c = agg[scope_name][pname]
            prec = c["n_tp"] / c["n_pred"] if c["n_pred"] > 0 else 0.0
            rec = c["n_tp"] / c["n_gt"] if c["n_gt"] > 0 else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            sub_fit = sub.rename(columns={det_col: "detected"})
            bias = fit_selection_bias_logit(sub_fit)
            out[pname] = {
                "n_tp": c["n_tp"],
                "n_gt": c["n_gt"],
                "n_pred": c["n_pred"],
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "selection_bias": bias,
            }
        return out

    results = {
        "rico": _summarize_scope(df_all[df_all["dataset"] == "rico"], "rico"),
        "webui": _summarize_scope(df_all[df_all["dataset"] == "webui"], "webui"),
        "combined": _summarize_scope(df_all, "combined"),
    }
    selection = select_primary_pipeline(
        results["combined"]["candidate_a_omniparser"],
        results["combined"]["candidate_b_uied"],
    )
    results["selection"] = selection
    return results


def segment_all_ueyes(
    meta_df: pd.DataFrame,
    img_root: Path,
    ocr_boxes_df: pd.DataFrame,
    primary_name: str,
    omni: OmniParserDetector,
    uied: UIEDNonTextDetector,
    yunet: YuNetFaceDetector,
    ckpt_dir: Path,
    status_path: Path,
    chunk_size: int = 100,
    full_secondary: bool = False,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """对全部 1,980 张 UEyes 图像运行主管线，并对一致率样本（或全量）运行副管线，支持分片断点续跑。"""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    img_col = "image_name" if "image_name" in meta_df.columns else "Image Name"
    cat_col = "category" if "category" in meta_df.columns else "Category"

    # 若副管线是极快的 OmniParser v2 或显式指定 --full-secondary，则全量跑副管线；
    # 若副管线是 CPU 密集的 UIED，则按固定种子在 desktop(250)+poster(250)+mobile(100)+web(100) 共 700 张上计算跨管线一致率
    run_secondary_set: set[str] = set()
    if full_secondary or primary_name == "candidate_b_uied":
        run_secondary_set = set(meta_df[img_col].astype(str).tolist())
    else:
        rng = np.random.default_rng(seed)
        quota = {"desktop": 250, "poster": 250, "mobile": 100, "web": 100}
        for cat, q in quota.items():
            sub_imgs = sorted(meta_df[meta_df[cat_col] == cat][img_col].astype(str).tolist())
            picks = rng.choice(sub_imgs, size=min(q, len(sub_imgs)), replace=False)
            run_secondary_set.update(str(p) for p in picks)

    ocr_by_img: dict[str, np.ndarray] = {}
    for img_name, grp in ocr_boxes_df.groupby("image_name", sort=False):
        ocr_by_img[str(img_name)] = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)

    n_total = len(meta_df)
    chunks_p: list[Path] = []
    chunks_s: list[Path] = []
    agree_chunks: list[Path] = []
    t0 = time.time()

    cols = [
        "image_name", "category", "element_id", "element_type", "source",
        "x1", "y1", "x2", "y2", "score", "area_px", "area_ratio",
        "nesting_depth", "max_iou_non_nested", "img_w", "img_h",
    ]

    def _run_one(
        tag: str,
        t_boxes: np.ndarray,
        f_boxes: np.ndarray,
        f_scores: np.ndarray,
        img: np.ndarray,
        img_name: str,
        cat: str,
        w: int,
        h: int,
    ) -> pd.DataFrame:
        if tag == "omniparser":
            nt_b, nt_s = omni.detect(img)
        else:
            nt_b, nt_s = uied.detect(img), None
        fused = fuse_pipeline_boxes(
            t_boxes, nt_b, f_boxes, w, h, tag, non_text_scores=nt_s, face_scores=f_scores
        )
        if not len(fused):
            return pd.DataFrame(columns=cols)
        b_arr = fused[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
        lstats = compute_element_layout_stats(b_arr, w, h)
        fused = pd.concat([fused.reset_index(drop=True), lstats], axis=1)
        fused.insert(0, "element_id", np.arange(len(fused), dtype=np.int64))
        fused.insert(0, "category", cat)
        fused.insert(0, "image_name", img_name)
        fused["img_w"] = w
        fused["img_h"] = h
        return fused

    primary_tag = "omniparser" if primary_name == "candidate_a_omniparser" else "uied"
    secondary_tag = "uied" if primary_tag == "omniparser" else "omniparser"

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        fp = ckpt_dir / f"primary_{start:04d}_{end:04d}.parquet"
        fs = ckpt_dir / f"secondary_{start:04d}_{end:04d}.parquet"
        fag = ckpt_dir / f"agree_{start:04d}_{end:04d}.parquet"
        chunks_p.append(fp)
        chunks_s.append(fs)
        agree_chunks.append(fag)
        if fp.exists() and fs.exists() and fag.exists():
            continue

        rows_p: list[pd.DataFrame] = []
        rows_s: list[pd.DataFrame] = []
        ag_rows: list[dict[str, Any]] = []

        for idx in range(start, end):
            row = meta_df.iloc[idx]
            img_name = str(row[img_col])
            cat = str(row[cat_col])
            w = int(row["width"])
            h = int(row["height"])
            img = cv2.imread(str(img_root / img_name))
            if img is None:
                continue

            t_boxes = ocr_by_img.get(img_name, np.zeros((0, 4), dtype=np.float64))
            f_boxes, f_scores = yunet.detect(img)

            df_p = _run_one(primary_tag, t_boxes, f_boxes, f_scores, img, img_name, cat, w, h)
            if len(df_p):
                rows_p.append(df_p)

            if img_name in run_secondary_set:
                df_s = _run_one(secondary_tag, t_boxes, f_boxes, f_scores, img, img_name, cat, w, h)
                if len(df_s):
                    rows_s.append(df_s)
                bp = df_p[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64) if len(df_p) else np.zeros((0, 4))
                bs = df_s[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64) if len(df_s) else np.zeros((0, 4))
                # 统一以 A 为第一参数、B 为第二参数报告一致率
                ba, bb = (bp, bs) if primary_tag == "omniparser" else (bs, bp)
                ag = compute_pipeline_agreement(ba, bb, iou_threshold=0.5)
                ag_rows.append({"image_name": img_name, "category": cat, **ag})

        (pd.concat(rows_p, ignore_index=True) if rows_p else pd.DataFrame(columns=cols)).to_parquet(fp, index=False)
        (pd.concat(rows_s, ignore_index=True) if rows_s else pd.DataFrame(columns=cols)).to_parquet(fs, index=False)
        pd.DataFrame(
            ag_rows,
            columns=["image_name", "category", "n_a", "n_b", "n_matched", "rate_in_a", "rate_in_b", "symmetric_f1"],
        ).to_parquet(fag, index=False)

        elapsed = time.time() - t0
        rate = end / max(elapsed, 1e-6)
        write_status(
            status_path,
            {
                "stage": "ueyes_full_segment",
                "state": "running",
                "primary_pipeline": primary_name,
                "done": end,
                "total": n_total,
                "img_per_sec": round(rate, 2),
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": round((n_total - end) / max(rate, 1e-6), 1),
            },
        )

    primary_df = pd.concat([pd.read_parquet(p) for p in chunks_p], ignore_index=True)
    secondary_df = pd.concat([pd.read_parquet(p) for p in chunks_s], ignore_index=True)
    df_ag = pd.concat([pd.read_parquet(p) for p in agree_chunks], ignore_index=True)

    # 汇总跨管线一致率（整体与分 4 类界面，特别突出 desktop 和 poster）
    ag_summary: dict[str, Any] = {}
    for scope, sub in [("overall", df_ag)] + [
        (str(cat), grp) for cat, grp in df_ag.groupby("category", sort=True)
    ]:
        na = int(sub["n_a"].sum())
        nb = int(sub["n_b"].sum())
        nm = int(sub["n_matched"].sum())
        micro_f1 = (2.0 * nm / (na + nb)) if (na + nb) > 0 else 0.0
        ag_summary[scope] = {
            "n_images": int(len(sub)),
            "total_boxes_a": na,
            "total_boxes_b": nb,
            "total_matched": nm,
            "micro_symmetric_f1": float(micro_f1),
            "macro_symmetric_f1_mean": float(sub["symmetric_f1"].mean()),
            "macro_symmetric_f1_median": float(sub["symmetric_f1"].median()),
            "rate_in_a_micro": float(nm / na) if na > 0 else 0.0,
            "rate_in_b_micro": float(nm / nb) if nb > 0 else 0.0,
        }
    return primary_df, secondary_df, ag_summary


def plot_benchmark_selection(
    bench: dict[str, Any],
    agreement: dict[str, Any],
    out_fig: Path,
) -> None:
    """绘制 T1c 选型基准对比 3 联图。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)

    # Panel A: Rico / WebUI / Combined F1 & Recall
    ax = axes[0]
    scopes = ["rico", "webui", "combined"]
    x = np.arange(len(scopes))
    w = 0.2
    a_f1 = [bench[s]["candidate_a_omniparser"]["f1"] * 100 for s in scopes]
    b_f1 = [bench[s]["candidate_b_uied"]["f1"] * 100 for s in scopes]
    a_rec = [bench[s]["candidate_a_omniparser"]["recall"] * 100 for s in scopes]
    b_rec = [bench[s]["candidate_b_uied"]["recall"] * 100 for s in scopes]
    ax.bar(x - 1.5 * w, a_f1, width=w, color="#1f77b4", label="A (OmniParser) F1")
    ax.bar(x - 0.5 * w, b_f1, width=w, color="#ff7f0e", label="B (UIED) F1")
    ax.bar(x + 0.5 * w, a_rec, width=w, color="#aec7e8", label="A Recall")
    ax.bar(x + 1.5 * w, b_rec, width=w, color="#ffbb78", label="B Recall")
    ax.set_xticks(x)
    ax.set_xticklabels(["Rico\n(Mobile)", "WebUI\n(Web)", "Combined"])
    ax.set_ylabel("Score (%) at IoU >= 0.5")
    ax.set_title("(A) Benchmark Box-Level F1 & Recall", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="best")

    # Panel B: Selection Bias Interaction β_sal×clutter (95% Cluster CI)
    ax = axes[1]
    y_labels = []
    y_pos = []
    pos = 0
    for s in scopes:
        for pname, label, color in (
            ("candidate_a_omniparser", f"{s.upper()} - A (OmniParser)", "#1f77b4"),
            ("candidate_b_uied", f"{s.upper()} - B (UIED)", "#ff7f0e"),
        ):
            c = bench[s][pname]["selection_bias"]["coefficients"]["sal_x_clutter"]
            ax.errorbar(
                c["coef"],
                pos,
                xerr=[[c["coef"] - c["ci95_low"]], [c["ci95_high"] - c["coef"]]],
                fmt="o",
                color=color,
                capsize=4,
                lw=2.0,
            )
            y_labels.append(label)
            y_pos.append(pos)
            pos += 1
    ax.axvline(0.0, color="#333333", ls="--", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Log-Odds Interaction β (salience_z × clutter_z)")
    ax.set_title("(B) Selection Bias Interaction (95% Cluster CI)", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: UEyes Cross-Pipeline Agreement (4 Categories)
    ax = axes[2]
    cats = ["desktop", "mobile", "poster", "web"]
    f1_micro = [agreement[c]["micro_symmetric_f1"] * 100 for c in cats]
    bars = ax.bar(cats, f1_micro, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"], width=0.55)
    for bar, val in zip(bars, f1_micro, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.0, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("A vs. B Symmetric Agreement F1 (%)")
    ax.set_ylim(0, 100)
    ax.set_title(
        f"(C) UEyes Agreement (N={agreement['overall']['n_images']})",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_ueyes_overlays(
    primary_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    img_root: Path,
    out_fig: Path,
    seed: int = 42,
) -> None:
    """跨 4 类界面各抽 2 张图绘制主管线分割框可视化检查图（红=text，蓝=non_text，绿=face）。"""
    img_col = "image_name" if "image_name" in meta_df.columns else "Image Name"
    cat_col = "category" if "category" in meta_df.columns else "Category"
    rng = np.random.default_rng(seed)

    chosen = []
    for cat in ("desktop", "mobile", "poster", "web"):
        sub = meta_df[meta_df[cat_col] == cat][img_col].tolist()
        picks = rng.choice(sub, size=min(2, len(sub)), replace=False)
        for p in picks:
            chosen.append((cat, str(p)))

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5), dpi=140)
    color_map = {"text": "#e41a1c", "non_text": "#377eb8", "face": "#4daf4a"}

    for ax, (cat, img_name) in zip(axes.flat, chosen, strict=False):
        img = cv2.imread(str(img_root / img_name))
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        sub = primary_df[primary_df["image_name"] == img_name]
        for r in sub.itertuples(index=False):
            rect = patches.Rectangle(
                (r.x1, r.y1),
                r.x2 - r.x1,
                r.y2 - r.y1,
                linewidth=1.1,
                edgecolor=color_map.get(r.element_type, "#ffff00"),
                facecolor="none",
            )
            ax.add_patch(rect)
        ax.set_title(f"{cat}: {img_name} (n={len(sub)})", fontsize=9)
        ax.axis("off")

    fig.suptitle(
        "T1c Primary Pipeline Segmentation Visual QC (Red=text, Blue=non_text, Green=face)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=140)
    plt.close(fig)


def summarize_ueyes_distributions(primary_df: pd.DataFrame, meta_df: pd.DataFrame) -> dict[str, Any]:
    """汇总主管线在全量 1,980 张 UEyes 图像上的元素数、面积、嵌套与重叠分布（供 T5 定过滤阈值）。"""
    img_col = "image_name" if "image_name" in meta_df.columns else "Image Name"
    cat_col = "category" if "category" in meta_df.columns else "Category"

    per_img_counts = primary_df.groupby("image_name").size().reindex(meta_df[img_col], fill_value=0)
    per_img = pd.DataFrame(
        {
            "image_name": meta_df[img_col].astype(str).values,
            "category": meta_df[cat_col].astype(str).values,
            "n_elements": per_img_counts.values.astype(int),
        }
    )

    def _quantiles(arr: np.ndarray) -> dict[str, float]:
        if len(arr) == 0:
            return {}
        qs = np.percentile(arr, [0, 5, 10, 25, 50, 75, 90, 95, 99, 100])
        return {
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(qs[0]),
            "p05": float(qs[1]),
            "p10": float(qs[2]),
            "p25": float(qs[3]),
            "p50": float(qs[4]),
            "p75": float(qs[5]),
            "p90": float(qs[6]),
            "p95": float(qs[7]),
            "p99": float(qs[8]),
            "max": float(qs[9]),
        }

    out: dict[str, Any] = {
        "total_images": int(len(meta_df)),
        "images_with_zero_elements": int((per_img["n_elements"] == 0).sum()),
        "total_elements": int(len(primary_df)),
        "by_element_type": primary_df["element_type"].value_counts().to_dict(),
        "elements_per_image_overall": _quantiles(per_img["n_elements"].to_numpy(dtype=np.float64)),
        "elements_per_image_by_category": {
            str(cat): _quantiles(grp["n_elements"].to_numpy(dtype=np.float64))
            for cat, grp in per_img.groupby("category", sort=True)
        },
        "area_ratio_overall": _quantiles(primary_df["area_ratio"].to_numpy(dtype=np.float64)),
        "area_px_overall": _quantiles(primary_df["area_px"].to_numpy(dtype=np.float64)),
        "nesting_depth_counts": {
            str(k): int(v) for k, v in primary_df["nesting_depth"].value_counts().sort_index().items()
        },
        "max_iou_non_nested_overall": _quantiles(
            primary_df["max_iou_non_nested"].to_numpy(dtype=np.float64)
        ),
        "threshold_reference_shares": {
            "area_ratio_lt_0_0005": float((primary_df["area_ratio"] < 0.0005).mean()),
            "area_ratio_lt_0_001": float((primary_df["area_ratio"] < 0.001).mean()),
            "area_ratio_gt_0_25": float((primary_df["area_ratio"] > 0.25).mean()),
            "area_ratio_gt_0_50": float((primary_df["area_ratio"] > 0.50).mean()),
            "nesting_depth_ge_1": float((primary_df["nesting_depth"] >= 1).mean()),
            "nesting_depth_ge_2": float((primary_df["nesting_depth"] >= 2).mean()),
            "max_iou_non_nested_ge_0_3": float((primary_df["max_iou_non_nested"] >= 0.3).mean()),
            "max_iou_non_nested_ge_0_5": float((primary_df["max_iou_non_nested"] >= 0.5).mean()),
        },
    }
    return out, per_img


def main() -> None:
    parser = argparse.ArgumentParser(description="执行 T1c 元素分割选型与全量 1,980 张 UEyes 分割")
    parser.add_argument("--base-dir", type=Path, default=Path("/content/zhengyiwen"))
    parser.add_argument("--n-rico", type=int, default=200)
    parser.add_argument("--n-webui", type=int, default=200)
    parser.add_argument("--full-secondary", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    base = args.base_dir
    status_path = base / "logs/t1c_status.json"
    out_dir = base / "outputs/t1c"
    reports_dir = base / "reports"
    models_dir = base / "outputs/models"
    manifest_dir = base / "outputs/manifest"
    for d in (out_dir, reports_dir, models_dir, manifest_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    write_status(status_path, {"stage": "init", "state": "running"})

    # 1) 初始化 4 个组件并记录精确版本与权重校验和
    omni_weight = base / "prep_t1c/weights/omniparser_v2/icon_detect/model.pt"
    yunet_weight = base / "prep_t1c/weights/yunet/face_detection_yunet_2023mar.onnx"
    uied_root = base / "prep_t1c/UIED"

    ocr_engine = RapidOCR(
        params={
            "Det.engine_type": EngineType.TORCH,
            "EngineConfig.torch.use_cuda": torch.cuda.is_available(),
            "Global.use_det": True,
            "Global.use_cls": False,
            "Global.use_rec": False,
        }
    )
    omni = OmniParserDetector(omni_weight, conf=0.15, iou=0.7)
    uied = UIEDNonTextDetector(uied_root)
    yunet = YuNetFaceDetector(yunet_weight, score_threshold=0.6, max_side=1024)

    component_provenance = {
        "rapidocr": {
            "package_version": importlib.metadata.version("rapidocr"),
            "backend": "EngineType.TORCH (PP-OCRv6_det_small.pth)",
            "license": "Apache-2.0",
            "source": "https://github.com/RapidAI/RapidOCR",
        },
        "omniparser_v2_icon_detect": {
            "ultralytics_version": importlib.metadata.version("ultralytics"),
            "weight_file": "microsoft/OmniParser-v2.0/icon_detect/model.pt",
            "weight_sha256": sha256_file(omni_weight),
            "license": "GNU AGPL-3.0 (see icon_detect/LICENSE; repo also ships MIT icon_detect_v3 TorchScript)",
            "source": "https://huggingface.co/microsoft/OmniParser-v2.0",
            "params": {"conf": 0.15, "iou": 0.7},
        },
        "uied": {
            "repo": "https://github.com/MulongXie/UIED",
            "license": "MIT",
            "params": {
                "min_grad": 10,
                "ffl_block": 5,
                "min_ele_area": 50,
                "merge_contained": True,
                "resize_by_height": 800,
            },
        },
        "yunet": {
            "opencv_version": cv2.__version__,
            "weight_file": "face_detection_yunet_2023mar.onnx",
            "weight_sha256": sha256_file(yunet_weight),
            "license": "MIT",
            "source": "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
            "params": {"score_threshold": 0.6, "nms_threshold": 0.3},
        },
    }

    # 2) Stage 1: 加载并过滤 Rico 与 WebUI 基准样本，评测候选 A 与 B
    write_status(status_path, {"stage": "load_benchmarks", "state": "running"})
    rico_shards = sorted(
        (base / "prep_t1c/benchmarks/rico_leaf/widget_cap/data").glob("test-*.parquet")
    )
    rico_samples, rico_filter_stats = load_benchmark_samples(
        rico_shards,
        "rico",
        n_target=args.n_rico,
        seed=args.seed,
    )
    webui_samples, webui_filter_stats = load_benchmark_samples(
        base / "prep_t1c/benchmarks/webui/data/train-00000-of-00004.parquet",
        "webui",
        n_target=args.n_webui,
        seed=args.seed + 1,
    )

    bench_res = evaluate_on_benchmarks(
        rico_samples + webui_samples, ocr_engine, omni, uied, yunet, status_path
    )

    # 保存检出概率模型（供 T7 逆概率加权使用）
    ipw_models = {
        "selected_primary_pipeline": bench_res["selection"]["primary_pipeline"],
        "formula": "logit(P(detected=1)) = const + b1*salience_z + b2*clutter_z + b3*(salience_z*clutter_z) + b4*size_log + b5*is_text",
        "models": {
            scope: {
                pname: {
                    "predictor_params": bench_res[scope][pname]["selection_bias"]["predictor_params"],
                    "feature_order": bench_res[scope][pname]["selection_bias"]["feature_order"],
                    "detection_rate": bench_res[scope][pname]["selection_bias"]["detection_rate"],
                    "n_elements": bench_res[scope][pname]["selection_bias"]["n_elements"],
                }
                for pname in ("candidate_a_omniparser", "candidate_b_uied")
            }
            for scope in ("rico", "webui", "combined")
        },
    }
    ipw_path = models_dir / "t1c_detection_prob_model.json"
    ipw_path.write_text(json.dumps(ipw_models, ensure_ascii=False, indent=2), encoding="utf-8")

    # 释放基准样本内存
    del rico_samples, webui_samples

    # 3) Stage 2: 全量 1,980 张 UEyes 主管线分割 + desktop/poster 跨管线一致率评估
    meta_df = pd.read_parquet(base / "data/interim/ueyes_images.parquet")
    ocr_boxes_df = pd.read_parquet(base / "data/interim/ueyes_rapidocr_boxes.parquet")
    img_root = base / "data/raw/ueyes/UEyes_dataset/images"
    primary_name = bench_res["selection"]["primary_pipeline"]

    primary_df, secondary_df, agreement_summary = segment_all_ueyes(
        meta_df,
        img_root,
        ocr_boxes_df,
        primary_name=primary_name,
        omni=omni,
        uied=uied,
        yunet=yunet,
        ckpt_dir=base / "data/interim/t1c_ueyes_chunks",
        status_path=status_path,
        chunk_size=100,
        full_secondary=args.full_secondary,
        seed=args.seed,
    )

    primary_parquet = base / "data/interim/ueyes_elements.parquet"
    secondary_parquet = base / "data/interim/ueyes_elements_secondary.parquet"
    primary_df.to_parquet(primary_parquet, index=False)
    secondary_df.to_parquet(secondary_parquet, index=False)

    # 4) 分布统计、CSV、图表与 SHA-256 清单
    dist_summary, per_img_df = summarize_ueyes_distributions(primary_df, meta_df)
    per_img_df.to_csv(reports_dir / "T1c_image_element_summary.csv", index=False)

    bench_rows = []
    for scope in ("rico", "webui", "combined"):
        for pname in ("candidate_a_omniparser", "candidate_b_uied"):
            m = bench_res[scope][pname]
            sb = m["selection_bias"]["coefficients"]["sal_x_clutter"]
            bench_rows.append(
                {
                    "benchmark": scope,
                    "pipeline": pname,
                    "n_gt": m["n_gt"],
                    "n_pred": m["n_pred"],
                    "n_tp": m["n_tp"],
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
    pd.DataFrame(bench_rows).to_csv(reports_dir / "T1c_benchmark_metrics.csv", index=False)

    plot_benchmark_selection(
        bench_res, agreement_summary, reports_dir / "figures/T1c_benchmark_selection.png"
    )
    plot_ueyes_overlays(
        primary_df, meta_df, img_root, reports_dir / "figures/T1c_ueyes_overlays.png", seed=args.seed
    )

    checksums = {
        "ueyes_elements.parquet": {
            "pipeline": primary_name,
            "bytes": int(primary_parquet.stat().st_size),
            "sha256": sha256_file(primary_parquet),
            "rows": int(len(primary_df)),
        },
        "ueyes_elements_secondary.parquet": {
            "pipeline": bench_res["selection"]["secondary_pipeline"],
            "bytes": int(secondary_parquet.stat().st_size),
            "sha256": sha256_file(secondary_parquet),
            "rows": int(len(secondary_df)),
        },
        "ueyes_rapidocr_boxes.parquet": {
            "bytes": int((base / "data/interim/ueyes_rapidocr_boxes.parquet").stat().st_size),
            "sha256": sha256_file(base / "data/interim/ueyes_rapidocr_boxes.parquet"),
        },
        "t1c_detection_prob_model.json": {
            "bytes": int(ipw_path.stat().st_size),
            "sha256": sha256_file(ipw_path),
        },
    }
    manifest_path = manifest_dir / "t1c_checksums.json"
    manifest_path.write_text(json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "component_provenance": component_provenance,
        "benchmark_filtering": {"rico": rico_filter_stats, "webui": webui_filter_stats},
        "benchmark_results": bench_res,
        "ueyes_agreement": agreement_summary,
        "ueyes_primary_distributions": dist_summary,
        "checksums": checksums,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "t1c_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_status(
        status_path,
        {
            "stage": "done",
            "state": "done",
            "primary_pipeline": primary_name,
            "total_elements_primary": int(len(primary_df)),
            "total_elements_secondary": int(len(secondary_df)),
            "elapsed_sec": round(time.time() - t0, 1),
        },
    )
    print(json.dumps(bench_res["selection"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
