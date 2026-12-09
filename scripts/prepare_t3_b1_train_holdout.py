"""T3 B1 第三个全新零重叠 Rico `train` 留出集（真值框口径 + 主管线 A 检测框口径）构建脚本。

严格执行 `docs/reviews/discussion-t3-semantic-taxonomy.md` 第 3–4 轮达成一致的 5 条规则：
1. 读取 `bevaya/RICO-WidgetCaptioning` 全部 `test`（1,265 屏）与 `val`（1,292 屏）的 `screenId` 并集（2,557 屏）
   作为强制排除集，从 `train-00000..00001`（必要时 `train-00002`）中固定种子（42）随机抽取 1,300 个完全未见屏幕，
   硬断言与 `test` 和 `val` 均零重叠；
2. 沿用固定 `1440×2560`（横屏 `2560×1440`）画布缩放、`L* std >= 3.0` 与 NMS `IoU = 0.85` 提取全部可见叶节点，
   并行计算原版 Rosenholtz FC（`960×600`）并划分 `clutter_tertile`，按 `role_a3 × clutter_tertile` 固定种子（42）
   分层抽取真值框口径评测集（每类 700，共 2,100 元素，含精确逆概率权重）；
3. 在同一批 1,300 张留出屏上运行 T1c 主管线 A（RapidOCR + OmniParser v2 + YuNet），每张屏按贪心一对一
   `IoU >= 0.5` 匹配检测框与真值框，匹配成功的检测框继承其真值 `role_a3` 与 `clutter_tertile`，
   保留主管线 A 的原始检测框坐标（供 VLM 标注），按 `role_a3 × clutter_tertile` 固定种子（142）分层抽取
   检测框口径评测集（每类至多 700，至多 2,100 检测框，含精确逆概率权重）。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_t3_holdout_and_crello import (  # noqa: E402
    _box_luma_std,
    _collect_rico_leaves_a3,
    compute_clutter_table_parallel,
)
from src.annotation.benchmark_prep import (  # noqa: E402
    load_t3_role_config,
    stratified_sample_with_weights,
)
from src.data.segmentation import (  # noqa: E402
    compute_iou_matrix,
    fuse_pipeline_boxes,
    nms_boxes,
)
from src.utils.repro import set_global_seed  # noqa: E402

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制校验和。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_pipeline_a_weights(weights_root: Path) -> tuple[Path, Path]:
    """确保 OmniParser v2 与 OpenCV YuNet 权重已下载（与 T1c 完全一致）。"""
    from huggingface_hub import hf_hub_download

    omni_dir = weights_root / "omniparser_v2"
    yunet_dir = weights_root / "yunet"
    omni_dir.mkdir(parents=True, exist_ok=True)
    yunet_dir.mkdir(parents=True, exist_ok=True)

    omni_weight = omni_dir / "icon_detect/model.pt"
    if not omni_weight.exists():
        omni_weight = Path(
            hf_hub_download(
                repo_id="microsoft/OmniParser-v2.0",
                filename="icon_detect/model.pt",
                repo_type="model",
                local_dir=str(omni_dir),
            )
        )

    yunet_weight = yunet_dir / "face_detection_yunet_2023mar.onnx"
    if not yunet_weight.exists():
        urllib.request.urlretrieve(YUNET_URL, str(yunet_weight))
    return omni_weight, yunet_weight


def build_rico_train_holdout(
    rico_dir: Path,
    cfg: dict[str, Any],
    image_cache_dir: Path,
    n_target_screens: int = 1300,
    seed: int = 42,
    min_l_std: float = 3.0,
) -> tuple[pd.DataFrame, dict[str, Path], dict[str, Any]]:
    """从 Rico `train` 分片提取与 `test`、`val` 双零重叠的全新留出屏。"""
    from huggingface_hub import hf_hub_download

    rico_dir.mkdir(parents=True, exist_ok=True)
    image_cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. 汇总全部 test 与 val 分片的 screenId 作为强制排除集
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
        test_sids.update(
            int(x) for x in pq.read_table(p, columns=["screenId"]).column("screenId").to_pylist()
        )

    val_sids: set[int] = set()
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
        val_sids.update(
            int(x) for x in pq.read_table(p, columns=["screenId"]).column("screenId").to_pylist()
        )

    excluded = test_sids | val_sids

    # 2. 按顺序下载 train-00000..00002（足够覆盖 >=1,300 个未见唯一屏）
    train_paths: list[Path] = []
    first_occ: dict[int, tuple[int, int]] = {}
    for shard_idx in range(3):
        fname = f"data/train-{shard_idx:05d}-of-00021.parquet"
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
        train_paths.append(p)
        sids = pq.read_table(p, columns=["screenId"]).column("screenId").to_pylist()
        for r_idx, sid in enumerate(sids):
            sid_i = int(sid)
            if sid_i not in excluded and sid_i not in first_occ:
                first_occ[sid_i] = (shard_idx, r_idx)
        if len(first_occ) >= int(n_target_screens * 1.15):
            break

    cand_sids = sorted(first_occ.keys())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cand_sids))
    n_pick = min(len(cand_sids), int(n_target_screens * 1.10))
    picked_sids = [cand_sids[int(i)] for i in order[:n_pick]]

    by_file: dict[int, dict[int, int]] = {}
    for sid_i in picked_sids:
        p_idx, r_idx = first_occ[sid_i]
        by_file.setdefault(p_idx, {})[r_idx] = sid_i

    rows: list[dict[str, Any]] = []
    img_paths: dict[str, Path] = {}
    kept_screens = 0
    dropped_screens = 0
    invisible_dropped = 0

    for p_idx in sorted(by_file):
        pf = pq.ParquetFile(train_paths[p_idx])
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
                    if kept_screens >= n_target_screens:
                        break
                    sid_val = int(row["screenId"])
                    assert sid_val not in test_sids and sid_val not in val_sids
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
                    img_id = f"rico_train_{sid_val}"
                    img_path = image_cache_dir / f"{img_id}.jpg"
                    if not img_path.exists():
                        im.save(img_path, format="JPEG", quality=92)
                    img_paths[img_id] = img_path

                    for elem_idx, k_i in enumerate(keep):
                        c = vis_cands[int(k_i)]
                        rows.append(
                            {
                                "dataset": "rico_train_holdout",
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
            if kept_screens >= n_target_screens:
                break
        if kept_screens >= n_target_screens:
            break

    df = pd.DataFrame(rows)
    final_sids = set(int(x) for x in df["screen_id"].unique())
    assert len(final_sids & test_sids) == 0, "与 test 分片存在重叠！"
    assert len(final_sids & val_sids) == 0, "与 val 分片存在重叠！"

    stats = {
        "excluded_test_screens": len(test_sids),
        "excluded_val_screens": len(val_sids),
        "excluded_union_screens": len(excluded),
        "train_shards_scanned": len(train_paths),
        "candidate_unseen_screens": len(cand_sids),
        "kept_unseen_screens": kept_screens,
        "dropped_screens": dropped_screens,
        "invisible_elements_dropped": invisible_dropped,
        "total_gt_elements": int(len(df)),
        "verified_zero_overlap_test_and_val": True,
    }
    return df, img_paths, stats


def _greedy_match_pairs_iou(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    iou_threshold: float = 0.50,
) -> list[tuple[int, int, float]]:
    """按 IoU >= 阈值执行贪心一对一匹配（与 T1c `match_boxes_iou` 同构），返回 `(gt_idx, pred_idx, iou)`。"""
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return []
    iou = compute_iou_matrix(gt_boxes, pred_boxes)
    pairs = np.argwhere(iou >= iou_threshold)
    if len(pairs) == 0:
        return []
    vals = iou[pairs[:, 0], pairs[:, 1]]
    order = np.argsort(-vals)
    used_g: set[int] = set()
    used_p: set[int] = set()
    matched: list[tuple[int, int, float]] = []
    for idx in order:
        g_i = int(pairs[idx, 0])
        p_i = int(pairs[idx, 1])
        if g_i not in used_g and p_i not in used_p:
            used_g.add(g_i)
            used_p.add(p_i)
            matched.append((g_i, p_i, float(vals[idx])))
    return matched


def build_pipeline_a_detected_box_table(
    df_gt: pd.DataFrame,
    image_paths: dict[str, Path],
    weights_root: Path,
    iou_threshold: float = 0.50,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """在全部 Rico `train` 留出屏上运行主管线 A，并按 IoU >= 0.5 匹配真值生成检测框口径表。"""
    from rapidocr import EngineType, RapidOCR

    from scripts.run_t1c_segmentation import (
        OmniParserDetector,
        YuNetFaceDetector,
        extract_rapidocr_boxes,
    )

    omni_weight, yunet_weight = ensure_pipeline_a_weights(weights_root)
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
    yunet = YuNetFaceDetector(yunet_weight, score_threshold=0.6, max_side=1024)

    rows: list[dict[str, Any]] = []
    total_gt = 0
    total_pred = 0
    total_matched = 0

    grouped = list(df_gt.groupby("image_id", sort=True))
    for i, (img_id, grp) in enumerate(grouped):
        img_id_s = str(img_id)
        img_bgr = cv2.imread(str(image_paths[img_id_s]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        t_boxes = extract_rapidocr_boxes(ocr_engine, img_bgr)
        nt_boxes, nt_scores = omni.detect(img_bgr)
        f_boxes, f_scores = yunet.detect(img_bgr)
        fused = fuse_pipeline_boxes(
            t_boxes,
            nt_boxes,
            f_boxes,
            w,
            h,
            "omniparser",
            non_text_scores=nt_scores,
            face_scores=f_scores,
        )

        gt_sub = grp.reset_index(drop=True)
        gt_arr = gt_sub[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
        pr_arr = (
            fused[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
            if len(fused)
            else np.zeros((0, 4), dtype=np.float64)
        )
        total_gt += len(gt_arr)
        total_pred += len(pr_arr)

        matches = _greedy_match_pairs_iou(gt_arr, pr_arr, iou_threshold=iou_threshold)
        total_matched += len(matches)
        for m_idx, (g_i, p_i, iou_val) in enumerate(matches):
            g_row = gt_sub.iloc[g_i]
            p_row = fused.iloc[p_i]
            px1, py1, px2, py2 = (
                float(p_row["x1"]),
                float(p_row["y1"]),
                float(p_row["x2"]),
                float(p_row["y2"]),
            )
            rows.append(
                {
                    "dataset": "rico_train_holdout_detbox",
                    "image_id": img_id_s,
                    "screen_id": int(g_row["screen_id"]),
                    "element_idx": m_idx,
                    "img_w": int(w),
                    "img_h": int(h),
                    "det_element_type": str(p_row["element_type"]),
                    "det_source": str(p_row["source"]),
                    "det_score": float(p_row["score"]),
                    "match_iou": float(iou_val),
                    "raw_label": str(g_row["raw_label"]),
                    "role_7": str(g_row["role_7"]),
                    "role_rico_eval": str(g_row["role_rico_eval"]),
                    "role_a3": str(g_row["role_a3"]),
                    # 严格使用主管线 A 检测框坐标喂给 VLM！
                    "x1": px1,
                    "y1": py1,
                    "x2": px2,
                    "y2": py2,
                    "gt_x1": float(g_row["x1"]),
                    "gt_y1": float(g_row["y1"]),
                    "gt_x2": float(g_row["x2"]),
                    "gt_y2": float(g_row["y2"]),
                    "area_ratio": float(((px2 - px1) * (py2 - py1)) / max(1.0, float(w * h))),
                    "final_fc_orig": float(g_row["final_fc_orig"]),
                    "clutter_z": float(g_row["clutter_z"]),
                    "clutter_tertile": str(g_row["clutter_tertile"]),
                }
            )
        if (i + 1) % 200 == 0 or (i + 1) == len(grouped):
            print(
                f"[Pipeline A] {i + 1}/{len(grouped)} screens | "
                f"matched={total_matched}/{total_gt} (recall={total_matched / max(1, total_gt):.3f})",
                flush=True,
            )

    df_det = pd.DataFrame(rows)
    prec = total_matched / max(1, total_pred)
    rec = total_matched / max(1, total_gt)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    stats = {
        "n_screens": len(grouped),
        "total_gt_elements": int(total_gt),
        "total_pred_boxes": int(total_pred),
        "total_matched_iou05": int(total_matched),
        "box_precision": float(prec),
        "box_recall": float(rec),
        "box_f1": float(f1),
        "matched_by_role_a3": df_det["role_a3"].value_counts().to_dict(),
        "matched_by_det_type": df_det["det_element_type"].value_counts().to_dict(),
    }
    return df_det, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="构建 T3 B1 全新零重叠 Rico train 留出集（真值框 + 主管线 A 检测框）"
    )
    parser.add_argument(
        "--rico-dir",
        type=Path,
        default=Path("/content/zhengyiwen/prep_t3/benchmarks/rico_leaf/widget_cap"),
    )
    parser.add_argument(
        "--weights-root",
        type=Path,
        default=Path("/content/zhengyiwen/prep_t1c/weights"),
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("/content/zhengyiwen/prep_t3/b1_train_images"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/content/zhengyiwen/data/interim"))
    parser.add_argument("--reports-dir", type=Path, default=Path("/content/zhengyiwen/reports"))
    parser.add_argument(
        "--manifest-dir", type=Path, default=Path("/content/zhengyiwen/outputs/manifest")
    )
    parser.add_argument("--n-screens", type=int, default=1300)
    parser.add_argument("--max-per-role", type=int, default=700)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    cfg = load_t3_role_config()

    # 1. 构建全新零重叠 train 真值框留出集 + 原版 Rosenholtz FC 三分位
    df_gt, img_paths, gt_stats = build_rico_train_holdout(
        args.rico_dir,
        cfg,
        args.image_dir,
        n_target_screens=args.n_screens,
        seed=args.seed,
    )
    clutter_df = compute_clutter_table_parallel(
        img_paths, dataset_name="rico_train_holdout", max_workers=args.workers
    )
    df_gt = df_gt.merge(
        clutter_df[["image_id", "final_fc_orig", "clutter_z", "clutter_tertile"]],
        on="image_id",
        how="inner",
    )
    sample_gt, w_gt = stratified_sample_with_weights(
        df_gt,
        role_col="role_a3",
        max_per_role=args.max_per_role,
        seed=args.seed,
        clutter_tertile_col="clutter_tertile",
    )
    w_gt.insert(0, "dataset", "rico_train_gt_box")

    # 2. 在同一批留出屏上运行主管线 A 并按 IoU >= 0.5 匹配真值构建检测框口径集
    df_det, det_stats = build_pipeline_a_detected_box_table(
        df_gt, img_paths, args.weights_root, iou_threshold=0.50
    )
    sample_det, w_det = stratified_sample_with_weights(
        df_det,
        role_col="role_a3",
        max_per_role=args.max_per_role,
        seed=args.seed + 100,
        clutter_tertile_col="clutter_tertile",
    )
    w_det.insert(0, "dataset", "rico_train_det_box")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    p_gt_full = args.out_dir / "t3_b1_train_gt_full.parquet"
    p_gt_samp = args.out_dir / "t3_b1_train_gt_sample.parquet"
    p_clut = args.out_dir / "t3_b1_train_clutter.parquet"
    p_det_full = args.out_dir / "t3_b1_train_det_full.parquet"
    p_det_samp = args.out_dir / "t3_b1_train_det_sample.parquet"

    df_gt.to_parquet(p_gt_full, index=False)
    sample_gt.to_parquet(p_gt_samp, index=False)
    clutter_df.to_parquet(p_clut, index=False)
    df_det.to_parquet(p_det_full, index=False)
    sample_det.to_parquet(p_det_samp, index=False)

    w_all = pd.concat([w_gt, w_det], ignore_index=True)
    w_all.to_csv(args.reports_dir / "T3_b1_sampling_weights.csv", index=False)

    checksums = {}
    for p in (p_gt_full, p_gt_samp, p_clut, p_det_full, p_det_samp):
        checksums[p.name] = {
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "rows": int(len(pd.read_parquet(p))),
        }
    (args.manifest_dir / "t3_b1_bench_checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "seed": args.seed,
        "gt_stats": gt_stats,
        "gt_sample_images": int(sample_gt["image_id"].nunique()),
        "gt_sample_elements": int(len(sample_gt)),
        "gt_role_a3_full": df_gt["role_a3"].value_counts().to_dict(),
        "gt_role_a3_sample": sample_gt["role_a3"].value_counts().to_dict(),
        "det_stats": det_stats,
        "det_sample_images": int(sample_det["image_id"].nunique()),
        "det_sample_elements": int(len(sample_det)),
        "det_role_a3_sample": sample_det["role_a3"].value_counts().to_dict(),
        "sampling_weights": w_all.to_dict(orient="records"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
