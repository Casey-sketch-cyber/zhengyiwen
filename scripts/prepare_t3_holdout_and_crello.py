"""T3 A3 三类冻结版全新 Rico 留出集（val 分片）与 Crello 海报补充集构建脚本。

严格执行以下无泄漏验收协议：
1. 读取 `bevaya/RICO-WidgetCaptioning` 全部 `test` 分片（1,265 屏）的 `screenId` 作为强制排除集，
   从完全未触碰的 `val` 分片（`val-00000`、`val-00001`）提取全部有效屏幕（>=1,200 屏），
   并以硬断言保证 `holdout_screen_ids ∩ test_screen_ids == ∅`；
2. 沿用与 `prepare_t3_benchmarks.py` 完全一致的 Rico 固定 `1440×2560`（横屏 `2560×1440`）画布缩放、
   可见性过滤（`L* std >= 3.0`）与去重 NMS（`IoU = 0.85`），并映射至冻结版 A3 三类
   （`text`、`interactive_control`、`visual_media`）；
3. 对全部留出集屏幕并行计算原版 Rosenholtz 金字塔核特征拥挤度（`final_fc_orig`，960×600），
   划分 `clutter_tertile`（`low / medium / high`），按 `role_a3 × clutter_tertile` 固定种子（42）
   分层抽样（每类 700 个，共 2,100 元素）并记录精确逆概率抽样权重 `sample_weight`；
4. 同步基于 `cyberagent/crello`（`cdla-permissive-2.0`）的 `test-00000` 平面海报分片，
   构建 `text` vs `visual_media` 跨界面类型补充测试集（每类 300 个，共 600 元素，带精确抽样权重）。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotation.benchmark_prep import (  # noqa: E402
    collapse_role_for_rico_eval,
    collapse_role_to_a3_3class,
    load_t3_role_config,
    map_rico_label_to_role,
    stratified_sample_with_weights,
)
from src.data.segmentation import nms_boxes  # noqa: E402
from src.features.image_clutter import (  # noqa: E402
    compute_feature_congestion,
    resize_to_viewport,
)
from src.utils.repro import set_global_seed  # noqa: E402

# Crello ClassLabel 顺序：0=SvgElement, 1=TextElement, 2=ImageElement, 3=ColoredBackground, 4=SvgMaskElement
CRELLO_TYPE_NAMES: tuple[str, ...] = (
    "SvgElement",
    "TextElement",
    "ImageElement",
    "ColoredBackground",
    "SvgMaskElement",
)


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制校验和。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _box_luma_std(rgb_arr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> float:
    """计算元素框内感知亮度（0..100 尺度）标准差，与主基准可见性过滤一致。"""
    h, w = rgb_arr.shape[:2]
    ix1 = max(0, min(w - 1, int(np.floor(x1))))
    iy1 = max(0, min(h - 1, int(np.floor(y1))))
    ix2 = max(ix1 + 1, min(w, int(np.ceil(x2))))
    iy2 = max(iy1 + 1, min(h, int(np.ceil(y2))))
    patch = rgb_arr[iy1:iy2, ix1:ix2].astype(np.float32)
    luma = (0.2126 * patch[:, :, 0] + 0.7152 * patch[:, :, 1] + 0.0722 * patch[:, :, 2]) * (
        100.0 / 255.0
    )
    return float(np.std(luma))


def _fc_worker(task: tuple[str, str]) -> dict[str, Any]:
    """多进程子任务：计算单张缓存图像的原版 Rosenholtz FC（960×600 等比视口）。"""
    img_id, img_path_str = task
    im = Image.open(img_path_str).convert("RGB")
    arr = np.asarray(im, dtype=np.uint8)
    work_img = resize_to_viewport(arr, viewport_w=960, viewport_h=600)
    res = compute_feature_congestion(work_img, return_maps=False)
    return {
        "image_id": img_id,
        "final_fc_orig": float(res["feature_congestion"]),
        "fc_color": float(res["fc_color"]),
        "fc_contrast": float(res["fc_contrast"]),
        "fc_orientation": float(res["fc_orientation"]),
    }


def compute_clutter_table_parallel(
    image_paths: dict[str, Path],
    dataset_name: str,
    max_workers: int = 8,
) -> pd.DataFrame:
    """并行计算全部基准图像的原版 Rosenholtz FC 并划分三分位。"""
    tasks = [(img_id, str(p)) for img_id, p in sorted(image_paths.items())]
    rows: list[dict[str, Any]] = []
    if max_workers > 1 and len(tasks) > 16:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for item in ex.map(_fc_worker, tasks, chunksize=8):
                rows.append(item)
    else:
        for t in tasks:
            rows.append(_fc_worker(t))

    df_c = pd.DataFrame(rows)
    df_c.insert(0, "dataset", dataset_name)
    vals = df_c["final_fc_orig"].to_numpy(dtype=np.float64)
    mean_v = float(np.mean(vals))
    sd_v = float(np.std(vals, ddof=0))
    df_c["clutter_z"] = (df_c["final_fc_orig"] - mean_v) / max(sd_v, 1e-8)
    q33, q67 = np.percentile(vals, [33.333333, 66.666667])

    def _bin(v: float) -> str:
        if v <= q33:
            return "low"
        if v <= q67:
            return "medium"
        return "high"

    df_c["clutter_tertile"] = [_bin(float(v)) for v in vals]
    return df_c


def _collect_rico_leaves_a3(
    node: dict[str, Any],
    sx: float,
    sy: float,
    w: int,
    h: int,
    img_area: float,
    cfg: dict[str, Any],
    cands: list[dict[str, Any]],
) -> None:
    """递归收集 Rico 语义树叶节点，同时保存 7 类、Rico 6 类与冻结版 A3 三类标签。"""
    children = node.get("children") or []
    if children:
        for ch in children:
            if isinstance(ch, dict):
                _collect_rico_leaves_a3(ch, sx, sy, w, h, img_area, cfg, cands)
        return
    raw_lbl = str(node.get("componentLabel") or "")
    role_7 = map_rico_label_to_role(raw_lbl, cfg)
    if role_7 is None:
        return
    b = node.get("bounds")
    if not b or len(b) != 4:
        return
    x1 = float(np.clip(b[0] * sx, 0.0, w))
    y1 = float(np.clip(b[1] * sy, 0.0, h))
    x2 = float(np.clip(b[2] * sx, 0.0, w))
    y2 = float(np.clip(b[3] * sy, 0.0, h))
    bw, bh = x2 - x1, y2 - y1
    area_ratio = (bw * bh) / img_area
    if bw < 4.0 or bh < 4.0 or (bw * bh) < 16.0 or area_ratio >= 0.50:
        return
    cands.append(
        {
            "raw_label": raw_lbl,
            "role_7": role_7,
            "role_rico_eval": collapse_role_for_rico_eval(role_7, cfg),
            "role_a3": collapse_role_to_a3_3class(role_7),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "area_ratio": float(area_ratio),
        }
    )


def build_rico_holdout_unseen(
    rico_dir: Path,
    cfg: dict[str, Any],
    image_cache_dir: Path,
    min_l_std: float = 3.0,
) -> tuple[pd.DataFrame, dict[str, Path], dict[str, Any]]:
    """从 `bevaya/RICO-WidgetCaptioning` 的 `val` 分片构建零重叠留出集。"""
    from huggingface_hub import hf_hub_download

    rico_dir.mkdir(parents=True, exist_ok=True)
    image_cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载全部 test 分片的 screenId 作为强制排除集
    test_sids: set[int] = set()
    for fname in ("data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"):
        p = rico_dir / fname
        if not p.exists():
            p = Path(
                hf_hub_download(
                    "bevaya/RICO-WidgetCaptioning",
                    fname,
                    repo_type="dataset",
                    local_dir=str(rico_dir),
                )
            )
        sids = pq.read_table(p, columns=["screenId"]).column("screenId").to_pylist()
        test_sids.update(int(x) for x in sids)

    # 2. 加载全部 val 分片并记录每个未见 screenId 的首次出现位置
    val_paths: list[Path] = []
    for fname in ("data/val-00000-of-00002.parquet", "data/val-00001-of-00002.parquet"):
        p = rico_dir / fname
        if not p.exists():
            p = Path(
                hf_hub_download(
                    "bevaya/RICO-WidgetCaptioning",
                    fname,
                    repo_type="dataset",
                    local_dir=str(rico_dir),
                )
            )
        val_paths.append(p)

    first_occ: dict[int, tuple[int, int]] = {}
    val_all_sids: set[int] = set()
    for p_idx, p in enumerate(val_paths):
        sids = pq.read_table(p, columns=["screenId"]).column("screenId").to_pylist()
        for r_idx, sid in enumerate(sids):
            sid_i = int(sid)
            val_all_sids.add(sid_i)
            if sid_i not in test_sids and sid_i not in first_occ:
                first_occ[sid_i] = (p_idx, r_idx)

    overlap_n = len(val_all_sids & test_sids)
    by_file: dict[int, dict[int, int]] = {}
    for sid_i, (p_idx, r_idx) in first_occ.items():
        by_file.setdefault(p_idx, {})[r_idx] = sid_i

    rows: list[dict[str, Any]] = []
    img_paths: dict[str, Path] = {}
    kept_screens = 0
    dropped_screens = 0
    invisible_dropped = 0

    for p_idx in sorted(by_file):
        pf = pq.ParquetFile(val_paths[p_idx])
        wanted = by_file[p_idx]
        offset = 0
        for rg in range(pf.num_row_groups):
            rg_n = pf.metadata.row_group(rg).num_rows
            local = [i - offset for i in range(offset, offset + rg_n) if i in wanted]
            if local:
                tbl = pf.read_row_group(
                    rg, columns=["screenId", "image", "semantic_annotations"]
                ).take(local)
                for row in tbl.to_pylist():
                    sid_val = int(row["screenId"])
                    assert sid_val not in test_sids, f"检测到与 test 重叠的 screenId: {sid_val}"
                    try:
                        im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                        w, h = im.size
                        sem = json.loads(row["semantic_annotations"])
                    except Exception:
                        dropped_screens += 1
                        continue

                    canvas_w, canvas_h = (2560.0, 1440.0) if w > h else (1440.0, 2560.0)
                    sx = w / canvas_w
                    sy = h / canvas_h
                    img_area = float(w * h)
                    cands: list[dict[str, Any]] = []
                    _collect_rico_leaves_a3(sem, sx, sy, w, h, img_area, cfg, cands)
                    if not cands:
                        dropped_screens += 1
                        continue

                    rgb_arr = np.asarray(im)
                    vis_cands: list[dict[str, Any]] = []
                    for c in cands:
                        l_std = _box_luma_std(rgb_arr, c["x1"], c["y1"], c["x2"], c["y2"])
                        if l_std < min_l_std:
                            invisible_dropped += 1
                            continue
                        c["box_luma_std"] = l_std
                        vis_cands.append(c)

                    if not vis_cands:
                        dropped_screens += 1
                        continue

                    b_arr = np.asarray([[c["x1"], c["y1"], c["x2"], c["y2"]] for c in vis_cands])
                    keep = nms_boxes(b_arr, None, iou_threshold=0.85)
                    img_id = f"rico_val_{sid_val}"
                    img_path = image_cache_dir / f"{img_id}.jpg"
                    if not img_path.exists():
                        im.save(img_path, format="JPEG", quality=92)
                    img_paths[img_id] = img_path

                    for elem_idx, k_i in enumerate(keep):
                        c = vis_cands[int(k_i)]
                        rows.append(
                            {
                                "dataset": "rico_holdout",
                                "image_id": img_id,
                                "screen_id": sid_val,
                                "element_idx": elem_idx,
                                "img_w": int(w),
                                "img_h": int(h),
                                **c,
                            }
                        )
                    kept_screens += 1
            offset += rg_n

    df = pd.DataFrame(rows)
    # 最终零重叠硬断言
    final_sids = set(int(x) for x in df["screen_id"].unique())
    assert len(final_sids & test_sids) == 0, "留出集与历史 test 集存在 screenId 重叠！"
    stats = {
        "test_excluded_screens": len(test_sids),
        "val_unique_screens": len(val_all_sids),
        "raw_overlap_val_test": overlap_n,
        "kept_unseen_screens": kept_screens,
        "dropped_screens": dropped_screens,
        "invisible_elements_dropped": invisible_dropped,
        "total_elements": int(len(df)),
        "verified_zero_overlap": True,
    }
    return df, img_paths, stats


def build_crello_poster_set(
    crello_dir: Path,
    image_cache_dir: Path,
    min_l_std: float = 3.0,
) -> tuple[pd.DataFrame, dict[str, Path], dict[str, Any]]:
    """从 `cyberagent/crello` (`cdla-permissive-2.0`) test-00000 构建平面海报补充评测集。"""
    from huggingface_hub import hf_hub_download

    crello_dir.mkdir(parents=True, exist_ok=True)
    image_cache_dir.mkdir(parents=True, exist_ok=True)

    p_crello = crello_dir / "data/test-00000-of-00004.parquet"
    if not p_crello.exists():
        p_crello = Path(
            hf_hub_download(
                "cyberagent/crello",
                "data/test-00000-of-00004.parquet",
                repo_type="dataset",
                local_dir=str(crello_dir),
            )
        )

    pf = pq.ParquetFile(p_crello)
    cols = [
        "id",
        "canvas_width",
        "canvas_height",
        "preview",
        "type",
        "left",
        "top",
        "width",
        "height",
        "angle",
        "opacity",
        "text",
    ]
    rows: list[dict[str, Any]] = []
    img_paths: dict[str, Path] = {}
    kept_posters = 0
    dropped_posters = 0
    invisible_dropped = 0

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=cols)
        for rec in tbl.to_pylist():
            try:
                im = Image.open(io.BytesIO(rec["preview"]["bytes"])).convert("RGB")
                w, h = im.size
                cw = float(rec["canvas_width"])
                ch = float(rec["canvas_height"])
                if cw <= 0 or ch <= 0 or w <= 0 or h <= 0:
                    dropped_posters += 1
                    continue
            except Exception:
                dropped_posters += 1
                continue

            sx = w / cw
            sy = h / ch
            img_area = float(w * h)
            rgb_arr = np.asarray(im)

            types = rec["type"] or []
            lefts = rec["left"] or []
            tops = rec["top"] or []
            widths = rec["width"] or []
            heights = rec["height"] or []
            angles = rec["angle"] or []
            opacities = rec["opacity"] or []
            texts = rec["text"] or []

            cands: list[dict[str, Any]] = []
            for idx in range(len(types)):
                t_idx = int(types[idx])
                t_name = CRELLO_TYPE_NAMES[t_idx] if 0 <= t_idx < len(CRELLO_TYPE_NAMES) else "Unknown"
                if t_name == "ColoredBackground":
                    continue
                if t_name == "TextElement":
                    txt = str(texts[idx] or "").strip() if idx < len(texts) else ""
                    if not txt:
                        continue
                    role_a3 = "text"
                elif t_name in ("ImageElement", "SvgElement", "SvgMaskElement"):
                    role_a3 = "visual_media"
                else:
                    continue

                op = float(opacities[idx]) if idx < len(opacities) else 1.0
                ang = float(angles[idx]) if idx < len(angles) else 0.0
                if op < 0.5 or abs(ang) > 5.0:
                    continue

                lx = float(lefts[idx]) * sx
                ty = float(tops[idx]) * sy
                bw_raw = float(widths[idx]) * sx
                bh_raw = float(heights[idx]) * sy
                x1 = float(np.clip(lx, 0.0, w))
                y1 = float(np.clip(ty, 0.0, h))
                x2 = float(np.clip(lx + bw_raw, 0.0, w))
                y2 = float(np.clip(ty + bh_raw, 0.0, h))
                bw, bh = x2 - x1, y2 - y1
                area_ratio = (bw * bh) / img_area
                # 剔除背景级大图（>= 0.45 面积占比）与过小装饰线（< 8px）
                if bw < 8.0 or bh < 8.0 or area_ratio >= 0.45:
                    continue

                l_std = _box_luma_std(rgb_arr, x1, y1, x2, y2)
                if l_std < min_l_std:
                    invisible_dropped += 1
                    continue

                cands.append(
                    {
                        "raw_label": t_name,
                        "role_7": "body_text" if role_a3 == "text" else "image_media",
                        "role_rico_eval": "text_content" if role_a3 == "text" else "image_media",
                        "role_a3": role_a3,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "area_ratio": float(area_ratio),
                        "box_luma_std": l_std,
                    }
                )

            if not cands:
                dropped_posters += 1
                continue

            b_arr = np.asarray([[c["x1"], c["y1"], c["x2"], c["y2"]] for c in cands])
            keep = nms_boxes(b_arr, None, iou_threshold=0.85)
            img_id = f"crello_{rec['id']}"
            img_path = image_cache_dir / f"{img_id}.jpg"
            if not img_path.exists():
                im.save(img_path, format="JPEG", quality=92)
            img_paths[img_id] = img_path

            for elem_idx, k_i in enumerate(keep):
                c = cands[int(k_i)]
                rows.append(
                    {
                        "dataset": "crello_poster",
                        "image_id": img_id,
                        "element_idx": elem_idx,
                        "img_w": int(w),
                        "img_h": int(h),
                        **c,
                    }
                )
            kept_posters += 1

    df = pd.DataFrame(rows)
    stats = {
        "total_rows_scanned": int(pf.metadata.num_rows),
        "kept_posters": kept_posters,
        "dropped_posters": dropped_posters,
        "invisible_elements_dropped": invisible_dropped,
        "total_elements": int(len(df)),
    }
    return df, img_paths, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 T3 A3 全新 Rico 留出集与 Crello 海报补充集")
    parser.add_argument(
        "--rico-dir",
        type=Path,
        default=Path("/content/zhengyiwen/prep_t3/benchmarks/rico_leaf/widget_cap"),
    )
    parser.add_argument(
        "--crello-dir",
        type=Path,
        default=Path("/content/zhengyiwen/bench_cache/crello"),
    )
    parser.add_argument(
        "--holdout-img-dir",
        type=Path,
        default=Path("/content/zhengyiwen/prep_t3/holdout_images"),
    )
    parser.add_argument(
        "--crello-img-dir",
        type=Path,
        default=Path("/content/zhengyiwen/prep_t3/crello_images"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/content/zhengyiwen/data/interim"))
    parser.add_argument("--reports-dir", type=Path, default=Path("/content/zhengyiwen/reports"))
    parser.add_argument(
        "--manifest-dir", type=Path, default=Path("/content/zhengyiwen/outputs/manifest")
    )
    parser.add_argument("--max-per-role-rico", type=int, default=700)
    parser.add_argument("--max-per-role-crello", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    cfg = load_t3_role_config()

    # 1. 全新未见 Rico 留出集（val 分片）
    df_holdout, holdout_imgs, holdout_stats = build_rico_holdout_unseen(
        args.rico_dir, cfg, args.holdout_img_dir
    )
    clutter_holdout = compute_clutter_table_parallel(
        holdout_imgs, dataset_name="rico_holdout", max_workers=args.workers
    )
    df_holdout = df_holdout.merge(
        clutter_holdout[["image_id", "final_fc_orig", "clutter_z", "clutter_tertile"]],
        on="image_id",
        how="inner",
    )
    sample_holdout, w_holdout = stratified_sample_with_weights(
        df_holdout,
        role_col="role_a3",
        max_per_role=args.max_per_role_rico,
        seed=args.seed,
        clutter_tertile_col="clutter_tertile",
    )
    w_holdout.insert(0, "dataset", "rico_holdout")

    # 2. Crello 平面海报补充集
    df_crello, crello_imgs, crello_stats = build_crello_poster_set(
        args.crello_dir, args.crello_img_dir
    )
    clutter_crello = compute_clutter_table_parallel(
        crello_imgs, dataset_name="crello_poster", max_workers=args.workers
    )
    df_crello = df_crello.merge(
        clutter_crello[["image_id", "final_fc_orig", "clutter_z", "clutter_tertile"]],
        on="image_id",
        how="inner",
    )
    sample_crello, w_crello = stratified_sample_with_weights(
        df_crello,
        role_col="role_a3",
        max_per_role=args.max_per_role_crello,
        seed=args.seed + 200,
        clutter_tertile_col="clutter_tertile",
    )
    w_crello.insert(0, "dataset", "crello_poster")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    p_h_full = args.out_dir / "t3_holdout_rico_full.parquet"
    p_h_samp = args.out_dir / "t3_holdout_rico_sample.parquet"
    p_h_clut = args.out_dir / "t3_holdout_rico_clutter.parquet"
    p_c_full = args.out_dir / "t3_crello_poster_full.parquet"
    p_c_samp = args.out_dir / "t3_crello_poster_sample.parquet"

    df_holdout.to_parquet(p_h_full, index=False)
    sample_holdout.to_parquet(p_h_samp, index=False)
    clutter_holdout.to_parquet(p_h_clut, index=False)
    df_crello.to_parquet(p_c_full, index=False)
    sample_crello.to_parquet(p_c_samp, index=False)

    w_all = pd.concat([w_holdout, w_crello], ignore_index=True)
    w_all.to_csv(args.reports_dir / "T3_a3_sampling_weights.csv", index=False)

    checksums = {}
    for p in (p_h_full, p_h_samp, p_h_clut, p_c_full, p_c_samp):
        checksums[p.name] = {
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "rows": int(len(pd.read_parquet(p))),
        }
    (args.manifest_dir / "t3_a3_holdout_bench_checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "seed": args.seed,
        "holdout_stats": holdout_stats,
        "holdout_full_images": int(df_holdout["image_id"].nunique()),
        "holdout_full_elements": int(len(df_holdout)),
        "holdout_sample_images": int(sample_holdout["image_id"].nunique()),
        "holdout_sample_elements": int(len(sample_holdout)),
        "holdout_role_a3_full": df_holdout["role_a3"].value_counts().to_dict(),
        "holdout_role_a3_sample": sample_holdout["role_a3"].value_counts().to_dict(),
        "crello_stats": crello_stats,
        "crello_full_images": int(df_crello["image_id"].nunique()),
        "crello_full_elements": int(len(df_crello)),
        "crello_sample_images": int(sample_crello["image_id"].nunique()),
        "crello_sample_elements": int(len(sample_crello)),
        "crello_role_a3_full": df_crello["role_a3"].value_counts().to_dict(),
        "crello_role_a3_sample": sample_crello["role_a3"].value_counts().to_dict(),
        "sampling_weights": w_all.to_dict(orient="records"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
