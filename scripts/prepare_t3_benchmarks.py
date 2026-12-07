"""T3 公开语义标注基准（Rico-Semantics 与 WebUI）下载、清洗、标签映射与分层抽样脚本。

执行内容：
1. 从 HuggingFace 下载 `bevaya/RICO-WidgetCaptioning` 测试集（含完整递归 `semantic_annotations`）
   与 `biglab/webui-7k-elements` 首分片（含 WAI-ARIA 无障碍角色）；
2. 按 `configs/t3_semantic_roles.yaml` 将两套原始标签确定性映射到本研究统一 7 类语义角色，
   并同时记录 Rico 评测折叠口径（`heading_title` + `body_text` -> `text_content`）；
3. 剔除容器/纯结构/超界/零面积框与错位屏，分别导出标准化评测基准
   `data/interim/t3_benchmark_rico.parquet` 与 `data/interim/t3_benchmark_webui.parquet`；
4. 导出类别分布汇总表 `reports/T3_benchmark_label_dist.csv` 与 SHA-256 清单 `outputs/manifest/t3_bench_checksums.json`。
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


def _collect_rico_leaves(
    node: dict[str, Any],
    rb: list[int],
    sx: float,
    sy: float,
    w: int,
    h: int,
    img_area: float,
    cfg: dict[str, Any],
    cands: list[dict[str, Any]],
) -> None:
    """递归收集 Rico 语义树中已映射到 7 类角色的可见叶节点。"""
    children = node.get("children") or []
    if children:
        for ch in children:
            if isinstance(ch, dict):
                _collect_rico_leaves(ch, rb, sx, sy, w, h, img_area, cfg, cands)
        return
    raw_lbl = str(node.get("componentLabel") or "")
    role = map_rico_label_to_role(raw_lbl, cfg)
    if role is None:
        return
    b = node.get("bounds")
    if not b or len(b) != 4:
        return
    x1 = float(np.clip((b[0] - rb[0]) * sx, 0.0, w))
    y1 = float(np.clip((b[1] - rb[1]) * sy, 0.0, h))
    x2 = float(np.clip((b[2] - rb[0]) * sx, 0.0, w))
    y2 = float(np.clip((b[3] - rb[1]) * sy, 0.0, h))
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
    n_screens: int = 300,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """从 Rico-Semantics 测试集固定随机抽取唯一屏幕并提取已映射的叶节点语义元素表。"""
    rng = np.random.default_rng(seed)
    first_occ: dict[int, tuple[int, int]] = {}
    for p_idx, p in enumerate(rico_paths):
        sids = pq.read_table(p, columns=["screenId"]).column("screenId").to_pylist()
        for r_idx, sid in enumerate(sids):
            if int(sid) not in first_occ:
                first_occ[int(sid)] = (p_idx, r_idx)

    all_sids = sorted(first_occ.keys())
    order = rng.permutation(len(all_sids))
    n_cand = min(len(all_sids), int(n_screens * 1.3))
    chosen_sids = [all_sids[int(i)] for i in order[:n_cand]]

    by_file: dict[int, dict[int, int]] = {}
    for sid in chosen_sids:
        p_idx, r_idx = first_occ[sid]
        by_file.setdefault(p_idx, {})[r_idx] = sid

    rows: list[dict[str, Any]] = []
    kept_screens = 0
    scanned = 0
    dropped = 0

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
                    if kept_screens >= n_screens:
                        break
                    scanned += 1
                    try:
                        im = Image.open(io.BytesIO(row["image"]["bytes"]))
                        w, h = im.size
                        sem = json.loads(row["semantic_annotations"])
                    except Exception:
                        dropped += 1
                        continue

                    rb = sem.get("bounds") or [0, 0, 1440, 2560]
                    sx = w / float(max(1, rb[2] - rb[0]))
                    sy = h / float(max(1, rb[3] - rb[1]))
                    img_area = float(w * h)
                    cands: list[dict[str, Any]] = []
                    _collect_rico_leaves(sem, rb, sx, sy, w, h, img_area, cfg, cands)
                    if len(cands) < 3:
                        dropped += 1
                        continue

                    b_arr = np.asarray([[c["x1"], c["y1"], c["x2"], c["y2"]] for c in cands])
                    keep = nms_boxes(b_arr, None, iou_threshold=0.85)
                    sid_val = int(row["screenId"])
                    for elem_idx, k_i in enumerate(keep):
                        c = cands[int(k_i)]
                        rows.append(
                            {
                                "dataset": "rico",
                                "image_id": f"rico_{sid_val}",
                                "screen_id": sid_val,
                                "element_idx": elem_idx,
                                "img_w": int(w),
                                "img_h": int(h),
                                **c,
                            }
                        )
                    kept_screens += 1
            offset += rg_n
            if kept_screens >= n_screens:
                break
        if kept_screens >= n_screens:
            break

    return pd.DataFrame(rows), {
        "unique_screens_available": len(all_sids),
        "scanned": scanned,
        "kept_screens": kept_screens,
        "dropped": dropped,
    }


def extract_webui_benchmark_table(
    webui_path: Path,
    cfg: dict[str, Any],
    n_pages: int = 300,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """从 WebUI 分片固定随机抽取网页并提取已映射的可见元素语义表。"""
    rng = np.random.default_rng(seed + 1)
    pf = pq.ParquetFile(webui_path)
    total = pf.metadata.num_rows
    n_cand = min(total, int(n_pages * 1.4))
    selected = set(int(i) for i in rng.choice(total, size=n_cand, replace=False))

    rows: list[dict[str, Any]] = []
    kept_pages = 0
    scanned = 0
    dropped = 0
    offset = 0

    for rg in range(pf.num_row_groups):
        rg_n = pf.metadata.row_group(rg).num_rows
        local = [i - offset for i in range(offset, offset + rg_n) if i in selected]
        if local:
            tbl = pf.read_row_group(
                rg, columns=["image", "labels", "borderBoxes", "contentBoxes", "key_name"]
            ).take(local)
            for pos, row in enumerate(tbl.to_pylist()):
                if kept_pages >= n_pages:
                    break
                scanned += 1
                try:
                    im = Image.open(io.BytesIO(row["image"]["bytes"]))
                    w, h = im.size
                except Exception:
                    dropped += 1
                    continue

                img_area = float(w * h)
                boxes_raw = row.get("borderBoxes") or row.get("contentBoxes") or []
                labels_raw = row.get("labels") or []
                cands: list[dict[str, Any]] = []
                for b, lbls in zip(boxes_raw, labels_raw, strict=False):
                    if len(b) != 4:
                        continue
                    x1 = float(np.clip(b[0], 0.0, w))
                    y1 = float(np.clip(b[1], 0.0, h))
                    x2 = float(np.clip(b[2], 0.0, w))
                    y2 = float(np.clip(b[3], 0.0, h))
                    bw, bh = x2 - x1, y2 - y1
                    area_ratio = (bw * bh) / img_area
                    if bw < 4.0 or bh < 4.0 or (bw * bh) < 16.0 or area_ratio >= 0.50:
                        continue
                    role = map_webui_labels_to_role(lbls, area_ratio=area_ratio, config=cfg)
                    if role is None:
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
                        }
                    )

                if len(cands) < 3:
                    dropped += 1
                    continue

                b_arr = np.asarray([[c["x1"], c["y1"], c["x2"], c["y2"]] for c in cands])
                keep = nms_boxes(b_arr, None, iou_threshold=0.85)
                row_global_idx = offset + local[pos]
                for elem_idx, k_i in enumerate(keep):
                    c = cands[int(k_i)]
                    rows.append(
                        {
                            "dataset": "webui",
                            "image_id": f"webui_{row_global_idx}",
                            "row_idx": int(row_global_idx),
                            "element_idx": elem_idx,
                            "img_w": int(w),
                            "img_h": int(h),
                            **c,
                        }
                    )
                kept_pages += 1
        offset += rg_n
        if kept_pages >= n_pages:
            break

    return pd.DataFrame(rows), {
        "pages_available": int(total),
        "scanned": scanned,
        "kept_pages": kept_pages,
        "dropped": dropped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 T3 Rico-Semantics 与 WebUI 标准化语义评测基准")
    parser.add_argument("--bench-root", type=Path, default=Path("/content/zhengyiwen/prep_t1c/benchmarks"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/zhengyiwen/data/interim"))
    parser.add_argument("--reports-dir", type=Path, default=Path("/content/zhengyiwen/reports"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("/content/zhengyiwen/outputs/manifest"))
    parser.add_argument("--n-rico", type=int, default=300)
    parser.add_argument("--n-webui", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    cfg = load_t3_role_config()
    rico_paths, webui_path = ensure_benchmarks_downloaded(args.bench_root)

    df_rico, rico_stats = extract_rico_benchmark_table(
        rico_paths, cfg, n_screens=args.n_rico, seed=args.seed
    )
    df_webui, webui_stats = extract_webui_benchmark_table(
        webui_path, cfg, n_pages=args.n_webui, seed=args.seed
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    p_rico = args.out_dir / "t3_benchmark_rico.parquet"
    p_webui = args.out_dir / "t3_benchmark_webui.parquet"
    df_rico.to_parquet(p_rico, index=False)
    df_webui.to_parquet(p_webui, index=False)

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

    summary = {
        "rico_stats": rico_stats,
        "webui_stats": webui_stats,
        "rico_elements": int(len(df_rico)),
        "webui_elements": int(len(df_webui)),
        "rico_role_counts": df_rico["role_7"].value_counts().to_dict(),
        "webui_role_counts": df_webui["role_7"].value_counts().to_dict(),
        "checksums": {
            "t3_benchmark_rico.parquet": {
                "bytes": int(p_rico.stat().st_size),
                "sha256": sha256_file(p_rico),
                "rows": int(len(df_rico)),
            },
            "t3_benchmark_webui.parquet": {
                "bytes": int(p_webui.stat().st_size),
                "sha256": sha256_file(p_webui),
                "rows": int(len(df_webui)),
            },
        },
    }
    (args.manifest_dir / "t3_bench_checksums.json").write_text(
        json.dumps(summary["checksums"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
