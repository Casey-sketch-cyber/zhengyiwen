"""T4 整图层视觉拥挤度与复杂度批处理脚本（支持分片断点续跑、校验和、参考核对与尺度敏感性）。

默认以 UEyes 呈现视口等比 0.5× 尺度（960×600，约 19.7 px/deg，与 Rosenholtz 2007 原始
视角尺度一致）计算全部 1,980 张 UEyes 图像的整图层拥挤度与 AIM 视觉复杂度指标；同时
在 100 张分层抽样图（每类 25 张，固定种子 42）上运行原始分辨率截断上限（max_side=1280）
的分辨率敏感性对照，并在参考示例图与 4 张真实 UEyes 图上核对与参考实现 visual_clutter
的相对误差（要求 < 5%）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.image_clutter import (  # noqa: E402
    _HAS_CV2,
    _HAS_PYRTOOLS,
    compute_all_image_clutter_metrics,
    compute_feature_congestion,
    compute_subband_entropy,
    resize_to_viewport,
)

SUMMARY_METRICS = [
    "feature_congestion",
    "fc_color",
    "fc_contrast",
    "fc_orientation",
    "subband_entropy",
    "edge_density",
    "bravo_farid_clutter",
    "bf_regions_mean",
    "colorfulness",
    "whitespace_ratio",
    "bg_dominant_ratio",
    "jpeg_complexity_ratio",
    "png_complexity_ratio",
    "symmetry_lr",
    "visual_balance",
    "luminance_mean",
    "luminance_std",
    "hsv_saturation_mean",
    "color_palette_log",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _process_single_image(task: tuple[str, str, str, int, int]) -> dict[str, Any]:
    """多进程 worker：计算单张图像在视口尺度下的全套 T4 整图指标。"""
    image_name, ui_type, img_path_str, vp_w, vp_h = task
    img_path = Path(img_path_str)
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    t0 = time.perf_counter()
    metrics = compute_all_image_clutter_metrics(rgb, viewport=(vp_w, vp_h), return_fc_map=False)
    elapsed = time.perf_counter() - t0
    metrics["image_name"] = image_name
    metrics["ui_type"] = ui_type
    metrics["compute_sec"] = float(elapsed)
    return metrics


def _process_single_native_cap(task: tuple[str, str, str, int]) -> dict[str, Any]:
    """多进程 worker：分辨率敏感性对照（不放大、长边截断上限 max_side）。"""
    image_name, ui_type, img_path_str, max_side = task
    rgb = np.asarray(Image.open(img_path_str).convert("RGB"), dtype=np.uint8)
    metrics = compute_all_image_clutter_metrics(rgb, max_side=max_side, return_fc_map=False)
    metrics["image_name"] = image_name
    metrics["ui_type"] = ui_type
    return metrics


def run_reference_check(
    ref_repo_dir: Path,
    images_df: pd.DataFrame,
    images_dir: Path,
    out_csv: Path,
    vp_w: int,
    vp_h: int,
    seed: int = 42,
) -> pd.DataFrame:
    """与 Aalto AIM2 visual-clutter（Rosenholtz 2007 MATLAB 移植）做数值核对。"""
    if str(ref_repo_dir) not in sys.path:
        sys.path.insert(0, str(ref_repo_dir))
    from visual_clutter import Vlc  # type: ignore[import-not-found]

    samples: list[tuple[str, str, np.ndarray]] = []
    for fname in ("test.jpg", "test2.jpg"):
        p = ref_repo_dir / "tests" / fname
        if p.exists():
            samples.append((f"rosenholtz_{fname}", "reference_example", np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)))

    rng = np.random.default_rng(seed)
    for ui_type in sorted(images_df["ui_type"].unique()):
        sub = images_df[images_df["ui_type"] == ui_type].sort_values("image_name")
        pick = sub.iloc[int(rng.integers(0, len(sub)))]
        p = images_dir / str(pick["image_name"])
        if p.exists():
            rgb = resize_to_viewport(
                np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8),
                viewport_w=vp_w,
                viewport_h=vp_h,
            )
            samples.append((str(pick["image_name"]), f"ueyes_{ui_type}", rgb))

    rows: list[dict[str, Any]] = []
    for name, source, rgb in samples:
        t0 = time.perf_counter()
        ref = Vlc(rgb, numlevels=3, contrast_filt_sigma=1, contrast_pool_sigma=3, color_pool_sigma=3)
        ref_fc, ref_fc_map = ref.getClutter_FC(p=1, pix=0)
        ref_se = ref.getClutter_SE(wlevels=3, wght_chrom=0.0625)
        t_ref = time.perf_counter() - t0

        t1 = time.perf_counter()
        ours_fc_res = compute_feature_congestion(rgb, return_maps=True)
        ours_se = compute_subband_entropy(rgb)
        t_ours = time.perf_counter() - t1

        ours_fc = float(ours_fc_res["feature_congestion"])
        ours_fc_map = ours_fc_res["fc_map"]
        fc_rel_pct = abs(ours_fc - float(ref_fc)) / max(abs(float(ref_fc)), 1e-12) * 100.0
        se_rel_pct = abs(float(ours_se) - float(ref_se)) / max(abs(float(ref_se)), 1e-12) * 100.0
        map_r = float(np.corrcoef(ref_fc_map.ravel(), ours_fc_map.ravel())[0, 1])

        rows.append(
            {
                "image": name,
                "source": source,
                "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]),
                "ref_fc": float(ref_fc),
                "ours_fc": ours_fc,
                "fc_rel_err_pct": fc_rel_pct,
                "ref_se": float(ref_se),
                "ours_se": float(ours_se),
                "se_rel_err_pct": se_rel_pct,
                "fc_map_pearson_r": map_r,
                "ref_time_sec": float(t_ref),
                "ours_time_sec": float(t_ours),
                "speedup_x": float(t_ref / max(t_ours, 1e-6)),
            }
        )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[RefCheck] 已输出 {len(df)} 条参考核对记录至 {out_csv}")
    return df


def build_summary_tables(df: pd.DataFrame, summary_csv: Path, corr_csv: Path) -> None:
    """导出按界面类型与全局的描述性统计表及指标相关矩阵。"""
    summary_rows: list[dict[str, Any]] = []
    groups: list[tuple[str, pd.DataFrame]] = [("overall", df)] + [
        (str(k), g) for k, g in df.groupby("ui_type", sort=True)
    ]
    for grp_name, gdf in groups:
        for col in SUMMARY_METRICS:
            vals = gdf[col].dropna().to_numpy(dtype=np.float64)
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            summary_rows.append(
                {
                    "group": grp_name,
                    "metric": col,
                    "n": int(vals.size),
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)),
                    "median": float(q50),
                    "iqr": float(q75 - q25),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
            )
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    corr_cols = [
        "feature_congestion",
        "fc_color",
        "fc_contrast",
        "fc_orientation",
        "subband_entropy",
        "edge_density",
        "bravo_farid_clutter",
        "colorfulness",
        "whitespace_ratio",
        "bg_dominant_ratio",
        "jpeg_complexity_ratio",
        "png_complexity_ratio",
        "symmetry_lr",
        "visual_balance",
    ]
    pearson = df[corr_cols].corr(method="pearson")
    spearman = df[corr_cols].corr(method="spearman")
    corr_rows: list[dict[str, Any]] = []
    for m1 in corr_cols:
        for m2 in corr_cols:
            corr_rows.append(
                {
                    "metric_1": m1,
                    "metric_2": m2,
                    "pearson_r": float(pearson.loc[m1, m2]),
                    "spearman_rho": float(spearman.loc[m1, m2]),
                }
            )
    corr_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(corr_rows).to_csv(corr_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="计算 UEyes 全量 1,980 张图 T4 整图层拥挤度指标")
    parser.add_argument("--images-parquet", type=Path, default=Path("data/interim/ueyes_images.parquet"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw/ueyes/UEyes_dataset/images"))
    parser.add_argument("--output-parquet", type=Path, default=Path("data/interim/ueyes_image_clutter.parquet"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("data/interim/t4_clutter_chunks"))
    parser.add_argument("--manifest-json", type=Path, default=Path("outputs/manifest/t4_image_clutter_checksums.json"))
    parser.add_argument("--summary-csv", type=Path, default=Path("reports/T4_image_clutter_summary.csv"))
    parser.add_argument("--corr-csv", type=Path, default=Path("reports/T4_image_clutter_corr.csv"))
    parser.add_argument("--sensitivity-csv", type=Path, default=Path("reports/T4_resolution_sensitivity.csv"))
    parser.add_argument("--ref-check-csv", type=Path, default=Path("reports/T4_rosenholtz_reference_check.csv"))
    parser.add_argument("--ref-repo-dir", type=Path, default=None, help="Aalto visual-clutter 仓库路径")
    parser.add_argument("--viewport-w", type=int, default=960)
    parser.add_argument("--viewport-h", type=int, default=600)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sensitivity-n-per-type", type=int, default=25)
    parser.add_argument("--native-cap-max-side", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    img_meta = pd.read_parquet(args.images_parquet)
    name_col = "Image Name" if "Image Name" in img_meta.columns else "image_name"
    type_col = "Category" if "Category" in img_meta.columns else "ui_type"
    images_df = img_meta[[name_col, type_col]].rename(
        columns={name_col: "image_name", type_col: "ui_type"}
    )
    images_df = images_df.sort_values("image_name").reset_index(drop=True)
    n_total = len(images_df)
    print(
        f"[T4] 启动全量整图拥挤度计算：共 {n_total} 张图 | viewport=({args.viewport_w}x{args.viewport_h}) "
        f"| workers={args.workers} | pyrtools={_HAS_PYRTOOLS} | cv2={_HAS_CV2}"
    )

    # 1. 若提供参考仓库，先执行官方参考实现数值核对
    if args.ref_repo_dir is not None and args.ref_repo_dir.exists():
        run_reference_check(
            ref_repo_dir=args.ref_repo_dir,
            images_df=images_df,
            images_dir=args.images_dir,
            out_csv=args.ref_check_csv,
            vp_w=args.viewport_w,
            vp_h=args.viewport_h,
            seed=args.seed,
        )

    # 2. 分片计算全部 1,980 张图（支持断点续跑）
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    chunk_files: list[Path] = []
    t_all = time.perf_counter()

    for start in range(0, n_total, args.chunk_size):
        end = min(start + args.chunk_size, n_total)
        chunk_idx = start // args.chunk_size
        chunk_path = args.checkpoint_dir / f"chunk_{chunk_idx:04d}.parquet"
        chunk_files.append(chunk_path)
        if chunk_path.exists():
            print(f"  [chunk {chunk_idx:02d}] 已存在 ({start}..{end - 1})，跳过。")
            continue

        sub = images_df.iloc[start:end]
        tasks = [
            (
                str(row.image_name),
                str(row.ui_type),
                str(args.images_dir / str(row.image_name)),
                args.viewport_w,
                args.viewport_h,
            )
            for row in sub.itertuples(index=False)
        ]
        t_c = time.perf_counter()
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                records = list(ex.map(_process_single_image, tasks))
        else:
            records = [_process_single_image(t) for t in tasks]

        chunk_df = pd.DataFrame(records)
        chunk_df.to_parquet(chunk_path, index=False)
        elapsed_c = time.perf_counter() - t_c
        print(
            f"  [chunk {chunk_idx:02d}] 完成 {len(chunk_df)} 张 ({end}/{n_total}) "
            f"| 耗时 {elapsed_c:.1f}s ({elapsed_c / max(len(chunk_df), 1):.2f}s/图) "
            f"| 累计 {(time.perf_counter() - t_all) / 60.0:.1f} min"
        )

    # 3. 合并分片并计算全局 z-score（clutter_z 等）
    full_df = pd.concat([pd.read_parquet(p) for p in chunk_files], ignore_index=True)
    full_df = full_df.sort_values("image_name").reset_index(drop=True)
    assert len(full_df) == n_total, f"合并行数不匹配：{len(full_df)} != {n_total}"

    for src_col, z_col in [
        ("feature_congestion", "clutter_z"),
        ("subband_entropy", "subband_entropy_z"),
        ("edge_density", "edge_density_z"),
        ("bravo_farid_clutter", "bravo_farid_z"),
    ]:
        mu = float(full_df[src_col].mean())
        sd = float(full_df[src_col].std(ddof=1))
        full_df[z_col] = (full_df[src_col] - mu) / max(sd, 1e-12)

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(args.output_parquet, index=False)
    print(f"[T4] 全量 parquet 已写出: {args.output_parquet} ({len(full_df)} 行)")

    # 4. 导出描述性统计与相关矩阵
    build_summary_tables(full_df, args.summary_csv, args.corr_csv)

    # 5. 分辨率敏感性检验（100 张分层抽样：viewport_960x600 vs native_cap1280）
    if args.sensitivity_n_per_type > 0:
        rng = np.random.default_rng(args.seed)
        sens_picks = []
        for ui_type in sorted(images_df["ui_type"].unique()):
            sub = images_df[images_df["ui_type"] == ui_type].sort_values("image_name")
            k = min(args.sensitivity_n_per_type, len(sub))
            idx = rng.choice(len(sub), size=k, replace=False)
            sens_picks.append(sub.iloc[np.sort(idx)])
        sens_df_in = pd.concat(sens_picks, ignore_index=True)
        sens_tasks = [
            (
                str(row.image_name),
                str(row.ui_type),
                str(args.images_dir / str(row.image_name)),
                args.native_cap_max_side,
            )
            for row in sens_df_in.itertuples(index=False)
        ]
        t_s = time.perf_counter()
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                sens_records = list(ex.map(_process_single_native_cap, sens_tasks))
        else:
            sens_records = [_process_single_native_cap(t) for t in sens_tasks]
        native_df = pd.DataFrame(sens_records)
        merged_sens = full_df[
            [
                "image_name",
                "ui_type",
                "orig_width",
                "orig_height",
                "feature_congestion",
                "subband_entropy",
                "edge_density",
                "bravo_farid_clutter",
                "colorfulness",
                "whitespace_ratio",
                "jpeg_complexity_ratio",
            ]
        ].merge(
            native_df[
                [
                    "image_name",
                    "eval_width",
                    "eval_height",
                    "feature_congestion",
                    "subband_entropy",
                    "edge_density",
                    "bravo_farid_clutter",
                    "colorfulness",
                    "whitespace_ratio",
                    "jpeg_complexity_ratio",
                ]
            ],
            on="image_name",
            suffixes=("_vp960", "_nat1280"),
        )
        args.sensitivity_csv.parent.mkdir(parents=True, exist_ok=True)
        merged_sens.to_csv(args.sensitivity_csv, index=False)
        print(
            f"[T4] 分辨率敏感性对照完成（{len(merged_sens)} 张，耗时 {time.perf_counter() - t_s:.1f}s）"
            f" -> {args.sensitivity_csv}"
        )

    # 6. 记录校验和与运行配置 manifest
    manifest = {
        "task": "T4_whole_image_clutter",
        "n_images": int(len(full_df)),
        "viewport": [args.viewport_w, args.viewport_h],
        "native_cap_max_side_sensitivity": int(args.native_cap_max_side),
        "seed": int(args.seed),
        "pyrtools_backend": bool(_HAS_PYRTOOLS),
        "cv2_backend": bool(_HAS_CV2),
        "outputs": {
            str(args.output_parquet): {
                "bytes": int(args.output_parquet.stat().st_size),
                "sha256": _sha256_file(args.output_parquet),
            }
        },
        "clutter_z_standardization": {
            "feature_congestion_mean": float(full_df["feature_congestion"].mean()),
            "feature_congestion_sd": float(full_df["feature_congestion"].std(ddof=1)),
        },
    }
    args.manifest_json.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[T4] 全部完成！总耗时 {(time.perf_counter() - t_all) / 60.0:.1f} min")


if __name__ == "__main__":
    main()
