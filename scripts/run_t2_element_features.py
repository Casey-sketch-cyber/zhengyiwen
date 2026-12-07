"""T2 元素层图像计算特征批量提取与质量检查脚本（支持分片断点续跑）。

说明：
- 本脚本依据方案 §6.2 与 `src/features/element_features.py` 计算所有元素层视觉对比与几何特征；
- 遵循关口 1b 审查意见，**本脚本在 UEyes 全量数据上的正式执行须在 T1c-r 关口通过、主管线最终确定后运行**；
- 产出：`data/interim/ueyes_element_features.parquet`、`outputs/manifest/t2_checksums.json`、
  `reports/T2_feature_corr.csv`、`reports/T2_sample_20_elements.csv` 与 `reports/T2_feature_qc.md`。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.element_features import (  # noqa: E402
    RING_WIDTH_RATIOS,
    add_standardized_salience,
    compute_element_visual_features,
)
from src.utils.repro import set_global_seed  # noqa: E402


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制校验和。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bgr_image(img_path: Path) -> np.ndarray | None:
    """读取图像并统一转为 uint8 BGR 数组（不强依赖 OpenCV）。"""
    if not img_path.exists():
        return None
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return rgb[:, :, ::-1].copy()


def extract_features_for_elements(
    elements_df: pd.DataFrame,
    img_root: Path,
    ckpt_dir: Path | None = None,
    chunk_size: int = 200,
) -> pd.DataFrame:
    """按图像分组批量计算全部元素视觉特征，支持分片断点续跑并追加标准化 `salience_z`。"""
    unique_imgs = sorted(elements_df["image_name"].astype(str).unique().tolist())
    grouped = {str(k): grp for k, grp in elements_df.groupby("image_name", sort=False)}

    parts: list[pd.DataFrame] = []
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    for start in range(0, len(unique_imgs), chunk_size):
        end = min(start + chunk_size, len(unique_imgs))
        ckpt_file = ckpt_dir / f"t2_chunk_{start:04d}_{end:04d}.parquet" if ckpt_dir else None
        if ckpt_file is not None and ckpt_file.exists():
            parts.append(pd.read_parquet(ckpt_file))
            continue

        chunk_frames: list[pd.DataFrame] = []
        for img_name in unique_imgs[start:end]:
            grp = grouped[img_name].reset_index(drop=True)
            img_bgr = load_bgr_image(img_root / img_name)
            if img_bgr is None or len(grp) == 0:
                continue
            boxes = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
            feats = compute_element_visual_features(img_bgr, boxes, ring_ratios=RING_WIDTH_RATIOS)
            merged = pd.concat([grp, feats], axis=1)
            chunk_frames.append(merged)

        df_chunk = pd.concat(chunk_frames, ignore_index=True) if chunk_frames else pd.DataFrame()
        if ckpt_file is not None:
            df_chunk.to_parquet(ckpt_file, index=False)
        parts.append(df_chunk)

    full_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(full_df) > 0:
        full_df = add_standardized_salience(full_df, ring_ratios=RING_WIDTH_RATIOS, primary_ratio=0.04)
    return full_df


def build_feature_qc_summary(feat_df: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """汇总各特征分布、缺失率、主特征相关矩阵及 20 个分层抽查元素表。"""
    key_cols = [
        "salience_z",
        "delta_e2000_r02",
        "delta_e2000_r04",
        "delta_e2000_r08",
        "delta_c_r04",
        "delta_c_abs_r04",
        "delta_h_r04",
        "lum_rms_r02",
        "lum_rms_r04",
        "lum_rms_r08",
        "size_log",
        "x_norm",
        "y_norm",
        "dist_topleft",
        "reading_rank_norm",
    ]
    present = [c for c in key_cols if c in feat_df.columns]
    stats_rows = []
    for col in present:
        s = feat_df[col]
        valid = s.dropna().to_numpy(dtype=np.float64)
        qs = np.percentile(valid, [0, 5, 25, 50, 75, 95, 100]) if len(valid) else [np.nan] * 7
        stats_rows.append(
            {
                "feature": col,
                "missing_rate": float(s.isna().mean()),
                "mean": float(np.mean(valid)) if len(valid) else float("nan"),
                "sd": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
                "min": float(qs[0]),
                "p05": float(qs[1]),
                "p25": float(qs[2]),
                "p50": float(qs[3]),
                "p75": float(qs[4]),
                "p95": float(qs[5]),
                "max": float(qs[6]),
            }
        )
    corr_df = feat_df[present].corr() if present else pd.DataFrame()

    rng = np.random.default_rng(seed)
    sample_n = min(20, len(feat_df))
    sample_idx = rng.choice(len(feat_df), size=sample_n, replace=False) if sample_n > 0 else []
    sample_cols = [
        c
        for c in (
            "image_name",
            "category",
            "element_id",
            "element_type",
            "x1",
            "y1",
            "x2",
            "y2",
            "delta_e2000_r04",
            "delta_c_r04",
            "delta_h_r04",
            "lum_rms_r04",
            "salience_z",
            "size_log",
            "dist_topleft",
            "reading_rank",
        )
        if c in feat_df.columns
    ]
    sample_20 = feat_df.iloc[sample_idx][sample_cols].reset_index(drop=True)
    return {
        "n_elements": int(len(feat_df)),
        "n_images": int(feat_df["image_name"].nunique()) if len(feat_df) else 0,
        "stats_df": pd.DataFrame(stats_rows),
        "corr_df": corr_df,
        "sample_20_df": sample_20,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="执行 T2 元素层图像特征批量提取与 QC")
    parser.add_argument("--elements-parquet", type=Path, default=Path("data/interim/ueyes_elements.parquet"))
    parser.add_argument("--img-root", type=Path, default=Path("data/raw/ueyes/UEyes_dataset/images"))
    parser.add_argument("--out-parquet", type=Path, default=Path("data/interim/ueyes_element_features.parquet"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("data/interim/t2_chunks"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("outputs/manifest"))
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    elements_df = pd.read_parquet(args.elements_parquet)
    feat_df = extract_features_for_elements(
        elements_df=elements_df,
        img_root=args.img_root,
        ckpt_dir=args.ckpt_dir,
        chunk_size=args.chunk_size,
    )
    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(args.out_parquet, index=False)

    qc = build_feature_qc_summary(feat_df, seed=args.seed)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    qc["stats_df"].to_csv(args.reports_dir / "T2_feature_stats.csv", index=False)
    qc["corr_df"].to_csv(args.reports_dir / "T2_feature_corr.csv")
    qc["sample_20_df"].to_csv(args.reports_dir / "T2_sample_20_elements.csv", index=False)

    manifest = {
        "ueyes_element_features.parquet": {
            "bytes": int(args.out_parquet.stat().st_size),
            "sha256": sha256_file(args.out_parquet),
            "rows": int(len(feat_df)),
            "n_images": qc["n_images"],
        }
    }
    (args.manifest_dir / "t2_checksums.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
