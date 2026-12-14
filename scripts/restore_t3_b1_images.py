"""从 `bevaya/RICO-WidgetCaptioning` 精确还原 T3 B1 留出样本集所需全部截图。

当第 1 阶段（留出集构建与主管线 A 匹配）与第 2 阶段（双 VLM 推理）在不同算力环境分段执行时，
本脚本依据已校验的 `t3_b1_train_{gt,det}_sample.parquet` 与 `t3_b1_repeat_400.parquet`，
仅提取涉及到的唯一 `screen_id` 对应原图（JPEG `quality=92`，与 `prepare_t3_b1_train_holdout.py` 一致），
并逐张硬断言像素尺寸 `(w, h) == (img_w, img_h)`。
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image


def restore_b1_images(
    interim_dir: Path,
    rico_dir: Path,
    image_dir: Path,
    max_train_shards: int = 3,
) -> dict[str, object]:
    """按 B1 样本表还原全部唯一屏幕原图并校验尺寸。"""
    image_dir.mkdir(parents=True, exist_ok=True)
    rico_dir.mkdir(parents=True, exist_ok=True)

    df_gt = pd.read_parquet(interim_dir / "t3_b1_train_gt_sample.parquet")
    df_det = pd.read_parquet(interim_dir / "t3_b1_train_det_sample.parquet")
    df_rep = pd.read_parquet(interim_dir / "t3_b1_repeat_400.parquet")

    needed: dict[int, tuple[str, int, int]] = {}
    for df in (df_gt, df_det, df_rep):
        cols = df[["screen_id", "image_id", "img_w", "img_h"]].drop_duplicates()
        for row in cols.to_dict("records"):
            needed[int(row["screen_id"])] = (
                str(row["image_id"]),
                int(row["img_w"]),
                int(row["img_h"]),
            )

    found: set[int] = set()
    for sid, (img_id, ew, eh) in needed.items():
        p = image_dir / f"{img_id}.jpg"
        if p.exists():
            with Image.open(p) as im:
                if im.size != (ew, eh):
                    raise ValueError(f"缓存图尺寸不一致 {img_id}: {im.size} != {(ew, eh)}")
            found.add(sid)

    remaining = set(needed.keys()) - found
    print(
        f"Total unique B1 screens needed: {len(needed)} | "
        f"cached: {len(found)} | remaining: {len(remaining)}",
        flush=True,
    )

    if remaining:
        for shard_idx in range(max_train_shards):
            if not remaining:
                break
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
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                if not remaining:
                    break
                sids = pf.read_row_group(rg, columns=["screenId"]).column("screenId").to_pylist()
                pick_local: list[int] = []
                seen_in_rg: set[int] = set()
                for idx, sid in enumerate(sids):
                    sid_i = int(sid)
                    if sid_i in remaining and sid_i not in seen_in_rg:
                        pick_local.append(idx)
                        seen_in_rg.add(sid_i)
                if not pick_local:
                    continue
                tbl = pf.read_row_group(rg, columns=["screenId", "image"]).take(pick_local)
                for rec in tbl.to_pylist():
                    sid_i = int(rec["screenId"])
                    img_id, ew, eh = needed[sid_i]
                    im = Image.open(io.BytesIO(rec["image"]["bytes"])).convert("RGB")
                    if im.size != (ew, eh):
                        raise ValueError(f"原图尺寸不一致 {img_id}: {im.size} != {(ew, eh)}")
                    im.save(image_dir / f"{img_id}.jpg", format="JPEG", quality=92)
                    remaining.discard(sid_i)
                    found.add(sid_i)
            print(f"After shard {shard_idx}: found={len(found)}/{len(needed)}", flush=True)

    if remaining:
        raise RuntimeError(f"仍有 {len(remaining)} 张留出屏未在 train-00000..{max_train_shards - 1:05d} 找到。")

    return {
        "status": "ok",
        "total_images_verified": len(found),
        "image_dir": str(image_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="还原 T3 B1 留出验收所需的全部唯一屏幕原图")
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--rico-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--max-train-shards", type=int, default=3)
    args = parser.parse_args()

    res = restore_b1_images(
        interim_dir=args.interim_dir,
        rico_dir=args.rico_dir,
        image_dir=args.image_dir,
        max_train_shards=args.max_train_shards,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
