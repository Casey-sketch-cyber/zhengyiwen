"""T3 公开语义标注基准（Rico 1,234 屏 + WebUI 1,050 页全量与分层抽样）构建脚本。

执行内容：
1. 精确对齐 T1c-r 扩大基准的全部可用图像（Rico 1,234 唯一测试屏 + WebUI 1,050 页），
   并关联 T4-r 原版 Rosenholtz 金字塔核计算的整图拥挤度 `final_fc_orig`、`clutter_z` 与三分位；
2. 按 `configs/t3_semantic_roles.yaml` 将原始组件/ARIA 标签确定性映射到 7 类统一语义角色，
   同时记录 Rico 6 类评测折叠口径（`heading_title` + `body_text` -> `text_content`）；
3. 沿用 T1c-r 主基准的可见性过滤（剔除 `L* std < 3.0` 的纯色不可见/被遮挡 DOM 节点）与去重 NMS；
4. 导出全量基准表 `t3_benchmark_{rico,webui}_full.parquet` 与类别×拥挤三分位分层抽样评测表
   `t3_eval_sample_{rico,webui}.parquet`（含精确逆概率抽样权重 `sample_weight`），
   同时将抽样涉及的基准原图缓存为 PNG 供双 VLM 高速复用。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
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
    load_t3_role_config,
    map_rico_label_to_role,
    map_webui_labels_to_role,
    stratified_sample_with_weights,
)
from src.data.segmentation import nms_boxes  # noqa: E402
from src.utils.repro import set_global_seed  # noqa: E402


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制校验和。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_benchmarks_downloaded(bench_root: Path) -> tuple[list[Path], Path]:
    """确保 Rico-Semantics 与 WebUI 公开基准分片已下载至指定目录。"""
    from huggingface_hub import hf_hub_download

    rico_dir = bench_root / "rico_leaf/widget_cap"
    webui_dir = bench_root / "webui"
    rico_dir.mkdir(parents=True, exist_ok=True)
    webui_dir.mkdir(parents=True, exist_ok=True)

    rico_paths: list[Path] = []
    for fname in ("data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"):
        p = rico_dir / fname
        if not p.exists():
            p = Path(
                hf_hub_download(
                    repo_id="bevaya/RICO-WidgetCaptioning",
                    filename=fname,
                    repo_type="dataset",
                    local_dir=str(rico_dir),
                )
            )
        rico_paths.append(p)

    webui_path = webui_dir / "data/train-00000-of-00004.parquet"
    if not webui_path.exists():
        webui_path = Path(
            hf_hub_download(
                repo_id="biglab/webui-7k-elements",
                filename="data/train-00000-of-00004.parquet",
                repo_type="dataset",
                local_dir=str(webui_dir),
            )
        )
    return rico_paths, webui_path


def _box_luma_std(rgb_arr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> float:
    """计算元素框内感知亮度（近似 L* 0..100 尺度）标准差，与 T1c-r 可见性过滤对齐。"""
    h, w = rgb_arr.shape[:2]
    ix1 = max(0, min(w - 1, int(np.floor(x1))))
    iy1 = max(0, min(h - 1, int(np.floor(y1))))
    ix2 = max(ix1 + 1, min(w, int(np.ceil(x2))))
    iy2 = max(iy1 + 1, min(h, int(np.ceil(y2))))
    patch = rgb_arr[iy1:iy2, ix1:ix2].astype(np.float32)
    # 近似 ITU-R BT.709 相对亮度映射至 0..100（与 CIE L* 高度一致且免逐框转换开销）
    luma = (0.2126 * patch[:, :, 0] + 0.7152 * patch[:, :, 1] + 0.0722 * patch[:, :, 2]) * (
        100.0 / 255.0
    )
    return float(np.std(luma))


def _collect_rico_leaves(
    node: dict[str, Any],
    sx: float,
    sy: float,
    w: int,
    h: int,
    img_area: float,
    cfg: dict[str, Any],
    cands: list[dict[str, Any]],
) -> None:
    """递归收集 Rico 语义树中已映射到 7 类角色的可见叶节点（基于固定 1440×2560 画布坐标）。"""
    children = node.get("children") or []
    if children:
        for ch in children:
            if isinstance(ch, dict):
                _collect_rico_leaves(ch, sx, sy, w, h, img_area, cfg, cands)
        return
    raw_lbl = str(node.get("componentLabel") or "")
    role = map_rico_label_to_role(raw_lbl, cfg)
    if role is None:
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
            "role_7": role,
            "role_rico_eval": collapse_role_for_rico_eval(role, cfg),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "area_ratio": float(area_ratio),
        }
    )


def extract_rico_benchmark_table(
    rico_paths: list[Path],
    cfg: dict[str, Any],
    target_image_ids: set[str] | None = None,
    n_screens: int = 1234,
    seed: int = 42,
    min_l_std: float = 3.0,
    image_cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """提取 Rico-Semantics 基准表；若提供 `target_image_ids`，则精确提取对应全部屏幕。"""
    rng = np.random.default_rng(seed)
    first_occ: dict[int, tuple[int, int]] = {}
    for p_idx, p in enumerate(rico_paths):
        sids = pq.read_table(p, columns=["screenId"]).column("screenId").to_pylist()
        for r_idx, sid in enumerate(sids):
            if int(sid) not in first_occ:
                first_occ[int(sid)] = (p_idx, r_idx)

    all_sids = sorted(first_occ.keys())
    if target_image_ids is not None:
        wanted_sids = sorted(
            sid for sid in all_sids if f"rico_{sid}" in target_image_ids
        )
        max_keep = len(wanted_sids)
    else:
        order = rng.permutation(len(all_sids))
        n_cand = min(len(all_sids), int(n_screens * 1.3))
        wanted_sids = [all_sids[int(i)] for i in order[:n_cand]]
        max_keep = n_screens

    by_file: dict[int, dict[int, int]] = {}
    for sid in wanted_sids:
        p_idx, r_idx = first_occ[sid]
        by_file.setdefault(p_idx, {})[r_idx] = sid

    if image_cache_dir is not None:
        image_cache_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    kept_screens = 0
    scanned = 0
    dropped = 0
    invisible_dropped = 0

    for p_idx in sorted(by_file):
        pf = pq.ParquetFile(rico_paths[p_idx])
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
                    if kept_screens >= max_keep:
                        break
                    scanned += 1
                    try:
                        im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                        w, h = im.size
                        sem = json.loads(row["semantic_annotations"])
                    except Exception:
                        dropped += 1
                        continue

                    # Rico semantic_annotations 全部位于固定 1440×2560（横屏 2560×1440）设备画布坐标系，
                    # 不能用根节点 bounds（如排除底部导航栏的 2392 或弹窗子框）缩放，否则会导致严重偏移
                    canvas_w, canvas_h = (2560.0, 1440.0) if w > h else (1440.0, 2560.0)
                    sx = w / canvas_w
                    sy = h / canvas_h
                    img_area = float(w * h)
                    cands: list[dict[str, Any]] = []
                    _collect_rico_leaves(sem, sx, sy, w, h, img_area, cfg, cands)
                    if not cands:
                        dropped += 1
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

                    if len(vis_cands) < 1:
                        dropped += 1
                        continue

                    b_arr = np.asarray([[c["x1"], c["y1"], c["x2"], c["y2"]] for c in vis_cands])
                    keep = nms_boxes(b_arr, None, iou_threshold=0.85)
                    sid_val = int(row["screenId"])
                    img_id = f"rico_{sid_val}"
                    if image_cache_dir is not None:
                        img_path = image_cache_dir / f"{img_id}.jpg"
                        if not img_path.exists():
                            im.save(img_path, format="JPEG", quality=92)
                    for elem_idx, k_i in enumerate(keep):
                        c = vis_cands[int(k_i)]
                        rows.append(
                            {
                                "dataset": "rico",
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
            if kept_screens >= max_keep:
                break
        if kept_screens >= max_keep:
            break

    return pd.DataFrame(rows), {
        "unique_screens_available": len(all_sids),
        "scanned": scanned,
        "kept_screens": kept_screens,
        "dropped": dropped,
        "invisible_elements_dropped": invisible_dropped,
    }


def extract_webui_benchmark_table(
    webui_path: Path,
    cfg: dict[str, Any],
    target_image_ids: set[str] | None = None,
    n_pages: int = 1050,
    seed: int = 42,
    min_l_std: float = 3.0,
    image_cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """提取 WebUI 基准表；若提供 `target_image_ids`，则精确提取对应全部网页。"""
    rng = np.random.default_rng(seed + 1)
    pf = pq.ParquetFile(webui_path)
    total = pf.metadata.num_rows
    if target_image_ids is not None:
        selected = {
            int(iid.split("_", 1)[1])
            for iid in target_image_ids
            if iid.startswith("webui_") and iid.split("_", 1)[1].isdigit()
        }
        max_keep = len(selected)
    else:
        n_cand = min(total, int(n_pages * 1.4))
        selected = set(int(i) for i in rng.choice(total, size=n_cand, replace=False))
        max_keep = n_pages

    if image_cache_dir is not None:
        image_cache_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    kept_pages = 0
    scanned = 0
    dropped = 0
    invisible_dropped = 0
    offset = 0

    for rg in range(pf.num_row_groups):
        rg_n = pf.metadata.row_group(rg).num_rows
        local = [i - offset for i in range(offset, offset + rg_n) if i in selected]
        if local:
            tbl = pf.read_row_group(
                rg, columns=["image", "labels", "borderBoxes", "contentBoxes", "key_name"]
            ).take(local)
            for pos, row in enumerate(tbl.to_pylist()):
                if kept_pages >= max_keep:
                    break
                scanned += 1
                try:
                    im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                    w, h = im.size
                except Exception:
                    dropped += 1
                    continue

                rgb_arr = np.asarray(im)
                img_area = float(w * h)
                # biglab/webui-7k-elements 的 borderBoxes 为 CSS 逻辑像素，Retina 设备截图需乘以 DPR：
                # iPhone-13 Pro (390×844 -> 1170×2532, dpr=3.0)、iPad-Pro (1024×1366 -> 2048×2732, dpr=2.0)
                kn = str(row.get("key_name") or "")
                if "iPhone" in kn:
                    dpr = 3.0
                elif "iPad" in kn:
                    dpr = 2.0
                else:
                    dpr = 1.0
                boxes_raw = row.get("borderBoxes") or row.get("contentBoxes") or []
                labels_raw = row.get("labels") or []
                cands: list[dict[str, Any]] = []
                for b, lbls in zip(boxes_raw, labels_raw, strict=False):
                    if len(b) != 4:
                        continue
                    bx1 = float(b[0]) * dpr
                    by1 = float(b[1]) * dpr
                    bx2 = float(b[2]) * dpr
                    by2 = float(b[3]) * dpr
                    # 严格剔除首屏视口外的滚屏/不可见 DOM 元素（不再将越界框压扁到边界）
                    if bx2 <= 0.0 or by2 <= 0.0 or bx1 >= w or by1 >= h:
                        continue
                    if bx1 < -2.0 or by1 < -2.0 or bx2 > w + 2.0 or by2 > h + 2.0:
                        continue
                    x1 = float(np.clip(bx1, 0.0, w))
                    y1 = float(np.clip(by1, 0.0, h))
                    x2 = float(np.clip(bx2, 0.0, w))
                    y2 = float(np.clip(by2, 0.0, h))
                    bw, bh = x2 - x1, y2 - y1
                    area_ratio = (bw * bh) / img_area
                    if bw < 4.0 or bh < 4.0 or (bw * bh) < 16.0 or area_ratio >= 0.50:
                        continue
                    role = map_webui_labels_to_role(lbls, area_ratio=area_ratio, config=cfg)
                    if role is None:
                        continue
                    l_std = _box_luma_std(rgb_arr, x1, y1, x2, y2)
                    if l_std < min_l_std:
                        invisible_dropped += 1
                        continue
                    cands.append(
                        {
                            "raw_label": "|".join(sorted(set(lbls or []))),
                            "role_7": role,
                            "role_rico_eval": collapse_role_for_rico_eval(role, cfg),
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "area_ratio": float(area_ratio),
                            "box_luma_std": l_std,
                        }
                    )

                if len(cands) < 1:
                    dropped += 1
                    continue

                b_arr = np.asarray([[c["x1"], c["y1"], c["x2"], c["y2"]] for c in cands])
                keep = nms_boxes(b_arr, None, iou_threshold=0.85)
                row_global_idx = offset + local[pos]
                img_id = f"webui_{row_global_idx}"
                if image_cache_dir is not None:
                    img_path = image_cache_dir / f"{img_id}.jpg"
                    if not img_path.exists():
                        im.save(img_path, format="JPEG", quality=92)
                for elem_idx, k_i in enumerate(keep):
                    c = cands[int(k_i)]
                    rows.append(
                        {
                            "dataset": "webui",
                            "image_id": img_id,
                            "row_idx": int(row_global_idx),
                            "element_idx": elem_idx,
                            "img_w": int(w),
                            "img_h": int(h),
                            **c,
                        }
                    )
                kept_pages += 1
        offset += rg_n
        if kept_pages >= max_keep:
            break

    return pd.DataFrame(rows), {
        "pages_available": int(total),
        "scanned": scanned,
        "kept_pages": kept_pages,
        "dropped": dropped,
        "invisible_elements_dropped": invisible_dropped,
    }


def _attach_clutter_and_tertiles(
    df: pd.DataFrame,
    clutter_df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:
    """将 T4-r 原版 Rosenholtz FC 合并到基准表并按图像级三分位打标。"""
    sub_c = clutter_df[clutter_df["dataset"] == dataset_name][["image_id", "final_fc_orig"]].copy()
    fc_vals = sub_c["final_fc_orig"].to_numpy(dtype=np.float64)
    fc_mean = float(np.mean(fc_vals))
    fc_sd = float(np.std(fc_vals, ddof=0))
    sub_c["clutter_z"] = (sub_c["final_fc_orig"] - fc_mean) / max(fc_sd, 1e-8)
    q33, q67 = np.percentile(fc_vals, [33.333333, 66.666667])

    def _bin(v: float) -> str:
        if v <= q33:
            return "low"
        if v <= q67:
            return "medium"
        return "high"

    sub_c["clutter_tertile"] = [ _bin(float(v)) for v in fc_vals ]
    return df.merge(sub_c, on="image_id", how="inner")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="构建 T3 Rico 1,234 屏 + WebUI 1,050 页全量与分层抽样基准"
    )
    parser.add_argument(
        "--bench-root", type=Path, default=Path("/content/zhengyiwen/prep_t3/benchmarks")
    )
    parser.add_argument(
        "--clutter-table",
        type=Path,
        default=Path("/content/zhengyiwen/prep_t3/t3_bench_image_clutter.parquet"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/content/zhengyiwen/data/interim"))
    parser.add_argument(
        "--image-cache-dir", type=Path, default=Path("/content/zhengyiwen/prep_t3/bench_images")
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("/content/zhengyiwen/reports"))
    parser.add_argument(
        "--manifest-dir", type=Path, default=Path("/content/zhengyiwen/outputs/manifest")
    )
    parser.add_argument("--max-per-role-rico", type=int, default=400)
    parser.add_argument("--max-per-role-webui", type=int, default=400)
    parser.add_argument("--min-l-std", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    cfg = load_t3_role_config()
    rico_paths, webui_path = ensure_benchmarks_downloaded(args.bench_root)

    clutter_df = pd.read_parquet(args.clutter_table) if args.clutter_table.exists() else None
    rico_ids = (
        set(clutter_df.loc[clutter_df["dataset"] == "rico", "image_id"].astype(str))
        if clutter_df is not None
        else None
    )
    webui_ids = (
        set(clutter_df.loc[clutter_df["dataset"] == "webui", "image_id"].astype(str))
        if clutter_df is not None
        else None
    )

    df_rico, rico_stats = extract_rico_benchmark_table(
        rico_paths,
        cfg,
        target_image_ids=rico_ids,
        seed=args.seed,
        min_l_std=args.min_l_std,
        image_cache_dir=args.image_cache_dir,
    )
    df_webui, webui_stats = extract_webui_benchmark_table(
        webui_path,
        cfg,
        target_image_ids=webui_ids,
        seed=args.seed,
        min_l_std=args.min_l_std,
        image_cache_dir=args.image_cache_dir,
    )

    if clutter_df is not None:
        df_rico = _attach_clutter_and_tertiles(df_rico, clutter_df, "rico")
        df_webui = _attach_clutter_and_tertiles(df_webui, clutter_df, "webui")

    # 类别 × 拥挤三分位分层抽样（带精确逆概率权重）
    sample_rico, w_rico = stratified_sample_with_weights(
        df_rico,
        role_col="role_rico_eval",
        max_per_role=args.max_per_role_rico,
        seed=args.seed,
        clutter_tertile_col="clutter_tertile" if clutter_df is not None else None,
    )
    sample_webui, w_webui = stratified_sample_with_weights(
        df_webui,
        role_col="role_7",
        max_per_role=args.max_per_role_webui,
        seed=args.seed + 100,
        clutter_tertile_col="clutter_tertile" if clutter_df is not None else None,
    )
    w_rico.insert(0, "dataset", "rico")
    w_webui.insert(0, "dataset", "webui")
    w_all = pd.concat([w_rico, w_webui], ignore_index=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    p_rico_full = args.out_dir / "t3_benchmark_rico.parquet"
    p_webui_full = args.out_dir / "t3_benchmark_webui.parquet"
    p_rico_samp = args.out_dir / "t3_eval_sample_rico.parquet"
    p_webui_samp = args.out_dir / "t3_eval_sample_webui.parquet"

    df_rico.to_parquet(p_rico_full, index=False)
    df_webui.to_parquet(p_webui_full, index=False)
    sample_rico.to_parquet(p_rico_samp, index=False)
    sample_webui.to_parquet(p_webui_samp, index=False)

    # 类别分布汇总表
    dist_rows = []
    for ds_name, df in (("rico", df_rico), ("webui", df_webui)):
        vc = df["role_7"].value_counts()
        tot = len(df)
        for role, cnt in vc.items():
            dist_rows.append(
                {
                    "dataset": ds_name,
                    "role_7": str(role),
                    "count": int(cnt),
                    "share": float(cnt / tot) if tot else 0.0,
                }
            )
    pd.DataFrame(dist_rows).to_csv(args.reports_dir / "T3_benchmark_label_dist.csv", index=False)
    w_all.to_csv(args.reports_dir / "T3_sampling_weights.csv", index=False)

    checksums = {}
    for p in (p_rico_full, p_webui_full, p_rico_samp, p_webui_samp):
        checksums[p.name] = {
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "rows": int(len(pd.read_parquet(p))),
        }
    (args.manifest_dir / "t3_bench_checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "rico_stats": rico_stats,
        "webui_stats": webui_stats,
        "rico_full_images": int(df_rico["image_id"].nunique()),
        "rico_full_elements": int(len(df_rico)),
        "rico_sample_images": int(sample_rico["image_id"].nunique()),
        "rico_sample_elements": int(len(sample_rico)),
        "webui_full_images": int(df_webui["image_id"].nunique()),
        "webui_full_elements": int(len(df_webui)),
        "webui_sample_images": int(sample_webui["image_id"].nunique()),
        "webui_sample_elements": int(len(sample_webui)),
        "sampling_weights": w_all.to_dict(orient="records"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
