"""T4-r CPU 补做批处理脚本（在专用 8 核运行时执行第 1、3、4 项）。

包含：
1. T4-r 第 1 项：改用 Rosenholtz (2007) 原版高斯金字塔核 [0.05, 0.25, 0.4, 0.25, 0.05]：
   - 重新核对 6 张图与 GNU Octave 原始 MATLAB 输出的相对误差；
   - 重算全量 1,980 张 UEyes 图像的 FC（及三通道分量、clutter_z）与 103,959 元素的 2%/4%/8% 环带拥挤；
   - 报告新旧版本（rosenholtz 原版核 vs 旧 binom5 核）的相关性与差异；
2. T4-r 第 3 项：重跑 T2 全量 103,959 元素特征，新增 `salience_p90_z`（框内像素相对环带均值
   CIELAB ΔE2000 与亮度绝对差的第 90 百分位等权标准化合成），更新 T2 汇总表与 20 元素抽查表；
3. T4-r 第 4 项：在 T1c-r 2,284 图基准上改用原版核 FC，按分基准（Rico → 移动端、WebUI → 网页端）
   分别拟合与保存 3×2 选择函数及分基准 IPW 检出概率模型（含 `by_benchmark` 与 `combined`）。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_t2_element_features import (  # noqa: E402
    build_feature_qc_summary,
    extract_features_for_elements,
)
from scripts.run_t4_image_clutter import build_summary_tables  # noqa: E402
from src.data.segmentation import fit_selection_bias_logit  # noqa: E402
from src.features.element_clutter import compute_element_ring_clutter  # noqa: E402
from src.features.element_features import (  # noqa: E402
    add_standardized_salience,
    compute_element_visual_features,
)
from src.features.image_clutter import (  # noqa: E402
    compute_feature_congestion,
    resize_to_viewport,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fc_and_ring_worker(task: tuple[str, str, pd.DataFrame | None, int, int]) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """单图计算原版金字塔核 FC 及该图所有元素的 2%/4%/8% 环带拥挤。"""
    img_name, img_path_str, grp, vp_w, vp_h = task
    with Image.open(img_path_str) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    orig_h, orig_w = rgb.shape[:2]
    vp_rgb = resize_to_viewport(rgb, viewport_w=vp_w, viewport_h=vp_h)
    fc_res = compute_feature_congestion(vp_rgb, return_maps=True, pyramid_mode="rosenholtz")
    img_row = {
        "image_name": img_name,
        "feature_congestion_orig": float(fc_res["feature_congestion"]),
        "fc_color_orig": float(fc_res["fc_color"]),
        "fc_contrast_orig": float(fc_res["fc_contrast"]),
        "fc_orientation_orig": float(fc_res["fc_orientation"]),
    }
    ring_df = None
    if grp is not None and len(grp) > 0:
        grp_c = grp.reset_index(drop=True)
        boxes = grp_c[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
        rdf = compute_element_ring_clutter(fc_res["fc_map"], boxes, orig_w=orig_w, orig_h=orig_h)
        ring_df = pd.concat([grp_c[["image_name", "element_id"]], rdf], axis=1)
    return img_row, ring_df


def _bench_orig_fc_worker(task: tuple[str, bytes, pd.DataFrame, int, int]) -> pd.DataFrame:
    """单张基准图计算原版金字塔核 FC 及最终 T2 特征（含 p90）。"""
    image_id, img_bytes, grp, vp_w, vp_h = task
    with Image.open(io.BytesIO(img_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    img_bgr = rgb[:, :, ::-1].copy()
    vp_rgb = resize_to_viewport(rgb, viewport_w=vp_w, viewport_h=vp_h)
    fc_val = float(compute_feature_congestion(vp_rgb, return_maps=False, pyramid_mode="rosenholtz")["feature_congestion"])
    grp_c = grp.reset_index(drop=True)
    boxes = grp_c[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
    feats = compute_element_visual_features(img_bgr, boxes, ring_ratios=(0.04,))
    return pd.DataFrame(
        {
            "row_idx_orig": grp_c["row_idx_orig"].to_numpy(dtype=np.int64),
            "final_fc_orig": fc_val,
            "final_delta_e2000_r04": feats["delta_e2000_r04"].to_numpy(dtype=np.float64),
            "final_lum_rms_r04": feats["lum_rms_r04"].to_numpy(dtype=np.float64),
            "final_delta_e2000_p90_r04": feats["delta_e2000_p90_r04"].to_numpy(dtype=np.float64),
            "final_lum_diff_p90_r04": feats["lum_diff_p90_r04"].to_numpy(dtype=np.float64),
        }
    )


def update_octave_check(octave_csv: Path, six_imgs_dir: Path) -> pd.DataFrame:
    """用对齐原版核的 compute_feature_congestion 更新 6 图 GNU Octave 核对表。"""
    df = pd.read_csv(octave_csv)
    new_fcs = []
    new_errs = []
    for row in df.itertuples(index=False):
        name = str(row.image)
        p = six_imgs_dir / (name if name.startswith("rosenholtz_") else f"{Path(name).stem}.png")
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        fc_val = float(compute_feature_congestion(rgb, pyramid_mode="rosenholtz")["feature_congestion"])
        oct_fc = float(row.octave_matlab_fc)
        err_pct = abs(fc_val - oct_fc) / max(abs(oct_fc), 1e-12) * 100.0
        new_fcs.append(fc_val)
        new_errs.append(err_pct)
    df["python_port_fc_prev_binom5"] = df["python_port_fc"]
    df["fc_rel_err_prev_binom5_pct"] = df["fc_rel_err_vs_matlab_pct"]
    df["python_port_fc"] = new_fcs
    df["fc_rel_err_vs_matlab_pct"] = new_errs
    df.to_csv(octave_csv, index=False)
    print("\n=== Updated T4_octave_matlab_check.csv (Original Rosenholtz Kernel) ===")
    print(df[["image", "octave_matlab_fc", "python_port_fc", "fc_rel_err_vs_matlab_pct", "fc_rel_err_prev_binom5_pct", "se_rel_err_vs_matlab_pct"]].to_string(index=False))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="执行 T4-r CPU 补做项（原版核 FC、salience_p90_z、分基准 IPW）")
    parser.add_argument("--base", type=Path, default=Path("/content/zhengyiwen"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all = time.perf_counter()
    base = args.base
    img_root = base / "data/raw/ueyes/UEyes_dataset/images"

    # ------------------------------------------------------------------
    # 1. 更新 6 图 GNU Octave 核对表（原版高斯金字塔核）
    # ------------------------------------------------------------------
    update_octave_check(
        octave_csv=base / "reports/T4_octave_matlab_check.csv",
        six_imgs_dir=base / "prep_t4_octave/six_imgs",
    )

    # ------------------------------------------------------------------
    # 2. 用原版高斯金字塔核重算全量 1,980 张图 FC 与 103,959 元素环带拥挤
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    img_clutter = pd.read_parquet(base / "data/interim/ueyes_image_clutter.parquet")
    elements_df = pd.read_parquet(base / "data/interim/ueyes_elements.parquet")
    grouped = {str(k): g for k, g in elements_df.groupby("image_name", sort=False)}
    all_imgs = sorted(img_clutter["image_name"].astype(str).tolist())

    print(f"\n[T4-r Item 1] 用原版金字塔核重算全量 {len(all_imgs)} 图 FC 与 103,959 元素环带拥挤...")
    tasks = [(nm, str(img_root / nm), grouped.get(nm), 960, 600) for nm in all_imgs]
    img_rows: list[dict[str, Any]] = []
    ring_parts: list[pd.DataFrame] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, (irow, rdf) in enumerate(ex.map(_fc_and_ring_worker, tasks), start=1):
            img_rows.append(irow)
            if rdf is not None:
                ring_parts.append(rdf)
            if idx % 400 == 0 or idx == len(all_imgs):
                print(f"  [Item 1] 进度 {idx}/{len(all_imgs)} ({time.perf_counter() - t1:.1f}s)")

    new_fc_df = pd.DataFrame(img_rows)
    merged_img = img_clutter.merge(new_fc_df, on="image_name", how="inner")
    r_p = float(merged_img["feature_congestion"].corr(merged_img["feature_congestion_orig"]))
    r_s = float(merged_img["feature_congestion"].corr(merged_img["feature_congestion_orig"], method="spearman"))
    rel_diff_mean = float(
        (np.abs(merged_img["feature_congestion_orig"] - merged_img["feature_congestion"]) / merged_img["feature_congestion"]).mean() * 100.0
    )
    print(
        f"[T4-r Item 1] 原版核 vs 旧 binom5 核相关 (N=1,980): Pearson r={r_p:.6f}, Spearman rho={r_s:.6f}, "
        f"mean |rel diff|={rel_diff_mean:.3f}% | mean_old={merged_img['feature_congestion'].mean():.4f} -> mean_new={merged_img['feature_congestion_orig'].mean():.4f}"
    )

    # 保留旧 binom5 版本列作追溯，同时将主列更新为原版 Rosenholtz 核
    merged_img["feature_congestion_binom5"] = merged_img["feature_congestion"]
    merged_img["feature_congestion"] = merged_img["feature_congestion_orig"]
    merged_img["fc_color"] = merged_img["fc_color_orig"]
    merged_img["fc_contrast"] = merged_img["fc_contrast_orig"]
    merged_img["fc_orientation"] = merged_img["fc_orientation_orig"]
    merged_img = merged_img.drop(
        columns=["feature_congestion_orig", "fc_color_orig", "fc_contrast_orig", "fc_orientation_orig"]
    )
    fc_mu = float(merged_img["feature_congestion"].mean())
    fc_sd = float(merged_img["feature_congestion"].std(ddof=1))
    merged_img["clutter_z"] = (merged_img["feature_congestion"] - fc_mu) / max(fc_sd, 1e-12)

    img_clutter_path = base / "data/interim/ueyes_image_clutter.parquet"
    merged_img.to_parquet(img_clutter_path, index=False)
    build_summary_tables(
        merged_img,
        base / "reports/T4_image_clutter_summary.csv",
        base / "reports/T4_image_clutter_corr.csv",
    )

    ring_full = pd.concat(ring_parts, ignore_index=True)
    for col, zcol in [
        ("ring_clutter_r02", "ring_clutter_r02_z"),
        ("ring_clutter_r04", "ring_clutter_z"),
        ("ring_clutter_r08", "ring_clutter_r08_z"),
    ]:
        mu = float(ring_full[col].mean())
        sd = float(ring_full[col].std(ddof=1))
        ring_full[zcol] = (ring_full[col] - mu) / max(sd, 1e-12)
    ring_path = base / "data/interim/ueyes_element_ring_clutter_orig.parquet"
    ring_full.to_parquet(ring_path, index=False)
    print(f"[T4-r Item 1] 完成，环带拥挤保存至 {ring_path} ({len(ring_full)} 行, {time.perf_counter() - t1:.1f}s)")

    # ------------------------------------------------------------------
    # 3. T4-r Item 3: 重跑 T2 全量 103,959 元素（新增 salience_p90_z）
    # ------------------------------------------------------------------
    t3 = time.perf_counter()
    print("\n[T4-r Item 3] 重跑 T2 全量 103,959 元素特征（新增 salience_p90_z）...")
    t2_df = extract_features_for_elements(
        elements_df=elements_df,
        img_root=img_root,
        ckpt_dir=base / "data/interim/t2_chunks_p90",
        chunk_size=200,
        workers=args.workers,
    )
    t2_path = base / "data/interim/ueyes_element_features.parquet"
    t2_df.to_parquet(t2_path, index=False)
    qc = build_feature_qc_summary(t2_df, seed=args.seed)
    qc["stats_df"].to_csv(base / "reports/T2_feature_stats.csv", index=False)
    qc["corr_df"].to_csv(base / "reports/T2_feature_corr.csv")
    qc["sample_20_df"].to_csv(base / "reports/T2_sample_20_elements.csv", index=False)
    t2_manifest = {
        "ueyes_element_features.parquet": {
            "bytes": int(t2_path.stat().st_size),
            "sha256": _sha256(t2_path),
            "rows": int(len(t2_df)),
            "n_images": qc["n_images"],
            "includes_salience_p90_z": True,
        }
    }
    (base / "outputs/manifest/t2_checksums.json").write_text(
        json.dumps(t2_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[T4-r Item 3] T2 salience_p90_z 完成 ({len(t2_df)} 行, 耗时 {time.perf_counter() - t3:.1f}s) | "
        f"corr(salience_z, salience_p90_z)={t2_df['salience_z'].corr(t2_df['salience_p90_z']):.4f} | "
        f"corr(salience_p90_z, size_log)={t2_df['salience_p90_z'].corr(t2_df['size_log']):.4f}"
    )

    # ------------------------------------------------------------------
    # 4. T4-r Item 4: 用原版核 FC 重估 2,284 基准图 3×2 选择函数并按分基准保存 IPW 模型
    # ------------------------------------------------------------------
    t4 = time.perf_counter()
    print("\n[T4-r Item 4] 用原版金字塔核 FC 重估 2,284 基准图并分基准保存 IPW 模型...")
    bench = pd.read_parquet(base / "data/interim/t1cr_benchmark_elements.parquet").reset_index(drop=True)
    bench["row_idx_orig"] = np.arange(len(bench), dtype=np.int64)
    target_ids = set(bench["image_id"].astype(str).unique().tolist())
    b_grouped = {str(k): g for k, g in bench.groupby("image_id", sort=False)}

    bench_orig_pq = base / "data/interim/t4r_t1cr_final_benchmark.parquet"
    if bench_orig_pq.exists():
        bench_full = pd.read_parquet(bench_orig_pq)
    else:
        rico_shards = sorted((base / "prep_t4_bench/rico_leaf/data").glob("test-*.parquet"))
        webui_file = base / "prep_t4_bench/webui/data/train-00000-of-00004.parquet"
        feat_parts: list[pd.DataFrame] = []

        seen_rico: set[str] = set()
        rico_tasks = []
        for sp in rico_shards:
            tbl = pq.read_table(sp, columns=["screenId", "image"])
            for sid, im_obj in zip(tbl.column("screenId").to_pylist(), tbl.column("image").to_pylist(), strict=False):
                iid = f"rico_{int(sid)}"
                if iid in target_ids and iid not in seen_rico:
                    seen_rico.add(iid)
                    rico_tasks.append((iid, im_obj["bytes"], b_grouped[iid], 960, 600))
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            feat_parts.extend(list(ex.map(_bench_orig_fc_worker, rico_tasks)))
        print(f"  [Item 4] Rico {len(rico_tasks)} 屏原版核 FC+p90 完成 ({time.perf_counter() - t4:.1f}s)")

        pf_w = pq.ParquetFile(webui_file)
        w_map = {int(iid.split("_")[1]): iid for iid in target_ids if iid.startswith("webui_")}
        row_base = 0
        for rg_idx in range(pf_w.num_row_groups):
            rg_len = pf_w.metadata.row_group(rg_idx).num_rows
            hits = [(r - row_base, w_map[r]) for r in range(row_base, row_base + rg_len) if r in w_map]
            if hits:
                imgs_col = pf_w.read_row_group(rg_idx, columns=["image"]).column("image").to_pylist()
                w_tasks = [(iid, imgs_col[lr]["bytes"], b_grouped[iid], 960, 600) for lr, iid in hits]
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    feat_parts.extend(list(ex.map(_bench_orig_fc_worker, w_tasks)))
            row_base += rg_len
        print(f"  [Item 4] WebUI 1,050 页原版核 FC+p90 完成 ({time.perf_counter() - t4:.1f}s)")

        bf = pd.concat(feat_parts, ignore_index=True)
        bench_full = bench.merge(bf, on="row_idx_orig", how="inner")
        assert len(bench_full) == len(bench)
        bench_full.to_parquet(bench_orig_pq, index=False)

    # 按分基准（rico -> mobile, webui -> web）及 combined 分别拟合与保存 IPW 模型
    rows: list[dict[str, Any]] = []
    ipw_payload: dict[str, Any] = {
        "meta": {
            "fc_pyramid_mode": "rosenholtz_orig_5tap",
            "fc_kernel": [0.05, 0.25, 0.4, 0.25, 0.05],
            "ipw_policy": "split_by_benchmark (rico->mobile, webui->web; desktop/poster no IPW per discussion-selection-bias.md)",
            "fc_orig_vs_binom5_ueyes_pearson_r": r_p,
            "fc_orig_vs_binom5_ueyes_spearman_rho": r_s,
            "fc_orig_vs_binom5_ueyes_mean_rel_diff_pct": rel_diff_mean,
            "ueyes_fc_orig_mean": fc_mu,
            "ueyes_fc_orig_sd": fc_sd,
        },
        "by_benchmark": {
            "rico_mobile": {},
            "webui_web": {},
        },
        "combined_reference": {},
    }

    filter_defs = [("std3", "pass_std3"), ("nostd", "pass_no_std")]
    match_defs = [("iou50", "IoU>=0.5"), ("iou30", "IoU>=0.3"), ("cov80", "Cov>=80%")]

    for subset_name, target_domain, ds_filter in [
        ("rico", "rico_mobile", "rico"),
        ("webui", "webui_web", "webui"),
        ("combined", "combined", None),
    ]:
        for filt_key, filt_col in filter_defs:
            sub = bench_full[bench_full[filt_col]].copy()
            if ds_filter is not None:
                sub = sub[sub["dataset"] == ds_filter].copy()
            sub = sub.reset_index(drop=True)

            # 在各基准内部独立标准化 salience_z、salience_p90_z 与 clutter_z，确保分基准 IPW 自洽
            sub["delta_e2000_r04"] = sub["final_delta_e2000_r04"]
            sub["lum_rms_r04"] = sub["final_lum_rms_r04"]
            sub["delta_e2000_p90_r04"] = sub["final_delta_e2000_p90_r04"]
            sub["lum_diff_p90_r04"] = sub["final_lum_diff_p90_r04"]
            sub = add_standardized_salience(sub, ring_ratios=(0.04,), primary_ratio=0.04)

            img_fc = sub.drop_duplicates("image_id")["final_fc_orig"]
            b_fc_mu = float(img_fc.mean())
            b_fc_sd = float(img_fc.std(ddof=1))
            sub["clutter_z"] = (sub["final_fc_orig"] - b_fc_mu) / max(b_fc_sd, 1e-12)

            std_info = {
                "fc_mean": b_fc_mu,
                "fc_sd": b_fc_sd,
                "delta_e2000_r04_mean": float(sub["delta_e2000_r04"].mean()),
                "delta_e2000_r04_sd": float(sub["delta_e2000_r04"].std(ddof=0)),
                "lum_rms_r04_mean": float(sub["lum_rms_r04"].mean()),
                "lum_rms_r04_sd": float(sub["lum_rms_r04"].std(ddof=0)),
            }

            for sal_mode, sal_col in [("salience_z", "salience_z"), ("salience_p90_z", "salience_p90_z")]:
                work = sub[["image_id", "clutter_z", "size_log", "is_text"]].copy()
                work["salience_z"] = sub[sal_col].to_numpy(dtype=np.float64)
                for cand in ("a", "b"):
                    for match_key, match_label in match_defs:
                        # salience_p90_z 仅对主候选 A 报告敏感性以保持表简洁
                        if sal_mode == "salience_p90_z" and cand == "b":
                            continue
                        det_col = f"det_{cand}_{match_key}_{filt_key}"
                        work["detected"] = sub[det_col].to_numpy(dtype=np.int64)
                        fit = fit_selection_bias_logit(work)
                        coefs = fit["coefficients"]
                        inter = coefs["sal_x_clutter"]
                        sal_p = coefs["salience_z"]
                        clu_p = coefs["clutter_z"]
                        rows.append(
                            {
                                "subset": subset_name,
                                "salience_spec": sal_mode,
                                "filter": filt_key,
                                "match_key": match_key,
                                "match_label": match_label,
                                "candidate": f"Candidate_{cand.upper()}",
                                "n_elements": int(fit["n_elements"]),
                                "n_images": int(fit["n_images"]),
                                "recall": float(fit["detection_rate"]),
                                "pseudo_r2": float(fit["pseudo_r2"]),
                                "beta_sal": float(sal_p["coef"]),
                                "se_sal": float(sal_p["se_cluster"]),
                                "p_sal": float(sal_p["p_value"]),
                                "beta_clutter": float(clu_p["coef"]),
                                "se_clutter": float(clu_p["se_cluster"]),
                                "p_clutter": float(clu_p["p_value"]),
                                "beta_sal_x_clutter": float(inter["coef"]),
                                "se_sal_x_clutter": float(inter["se_cluster"]),
                                "ci95_low": float(inter["ci95_low"]),
                                "ci95_high": float(inter["ci95_high"]),
                                "p_sal_x_clutter": float(inter["p_value"]),
                                "ci_excludes_zero": bool(inter["ci95_low"] > 0.0 or inter["ci95_high"] < 0.0),
                            }
                        )
                        if sal_mode == "salience_z":
                            mkey = f"candidate_{cand}_{match_key}_{filt_key}"
                            entry = {
                                "benchmark": subset_name,
                                "target_ui_type": "mobile" if subset_name == "rico" else ("web" if subset_name == "webui" else "combined_ref"),
                                "filter": filt_key,
                                "match": match_key,
                                "candidate": cand.upper(),
                                "n_elements": int(fit["n_elements"]),
                                "n_images": int(fit["n_images"]),
                                "base_rate": float(fit["detection_rate"]),
                                "pseudo_r2": float(fit["pseudo_r2"]),
                                "standardization": std_info,
                                "coefficients": coefs,
                                "predictor_params": fit["predictor_params"],
                                "feature_order": fit["feature_order"],
                            }
                            if target_domain in ipw_payload["by_benchmark"]:
                                ipw_payload["by_benchmark"][target_domain][mkey] = entry
                            else:
                                ipw_payload["combined_reference"][mkey] = entry

    reest_df = pd.DataFrame(rows)
    reest_df.to_csv(base / "reports/T4_selection_reestimation_3x2.csv", index=False)
    (base / "outputs/t4/t4_final_ipw_models.json").write_text(
        json.dumps(ipw_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 更新整图校验清单
    img_manifest = {
        "task": "T4_whole_image_clutter_rosenholtz_orig_kernel",
        "n_images": int(len(merged_img)),
        "viewport": [960, 600],
        "fc_pyramid_mode": "rosenholtz",
        "fc_kernel": [0.05, 0.25, 0.4, 0.25, 0.05],
        "fc_orig_vs_binom5": {
            "pearson_r": r_p,
            "spearman_rho": r_s,
            "mean_rel_diff_pct": rel_diff_mean,
        },
        "clutter_z_standardization": {
            "feature_congestion_mean": fc_mu,
            "feature_congestion_sd": fc_sd,
        },
        "outputs": {
            "data/interim/ueyes_image_clutter.parquet": {
                "bytes": int(img_clutter_path.stat().st_size),
                "sha256": _sha256(img_clutter_path),
            }
        },
    }
    (base / "outputs/manifest/t4_image_clutter_checksums.json").write_text(
        json.dumps(img_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== T4-r Item 4 Split-Benchmark Selection Re-estimation (Candidate A, salience_z) ===")
    pv = reest_df[(reest_df["candidate"] == "Candidate_A") & (reest_df["salience_spec"] == "salience_z")]
    print(pv[["subset", "filter", "match_label", "recall", "beta_sal_x_clutter", "ci95_low", "ci95_high", "p_sal_x_clutter"]].to_string(index=False))
    print(f"\n=== T4-r CPU UPDATES ALL DONE ({(time.perf_counter() - t_all)/60.0:.1f} min) ===")


if __name__ == "__main__":
    main()
