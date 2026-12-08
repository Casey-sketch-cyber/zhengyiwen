"""T4 元素耦合项与最终变量 3×2 选择函数重估批处理脚本（支持分阶段分片断点续跑）。

本脚本在本项目专用 Colab 运行时上依次完成 T4 剩余全部 4 项计算（Octave 核对已单独完成）：
1. Stage A：在全部 1,965 张含元素 UEyes 图像（103,959 个元素）上基于 960×600 视口像素级
   ``fc_map`` 计算 2%/4%/8% 矩形环带拥挤与框内拥挤；
2. Stage B：用预训练 ``DeepGaze IIE``（均匀中心偏置、等比适配 320×200 呈现视口）预测全部
   1,980 张 UEyes 图像的深度显著图，并汇总到全部 103,959 个元素（均值相对密度、峰值、质量、对数密度）；
3. Stage C：合并 T2 元素特征 + T4 整图拥挤 + T4 元素环带拥挤与深度显著性，计算全变量 VIF（要求 < 5）；
4. Stage D：在 T1c-r 扩大基准（2,284 图：1,234 Rico + 1,050 WebUI；60,374 元素）上用**最终 T2
   ``salience_z``** 与**最终 T4 ``clutter_z``** 重估候选 A/B 在 3 种匹配口径（IoU≥0.5 / IoU≥0.3 /
   覆盖≥80%）× 2 种过滤（L* std≥3 / 无过滤）下的选择函数与 IPW 检出概率模型。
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

from src.data.segmentation import fit_selection_bias_logit  # noqa: E402
from src.features.element_clutter import (  # noqa: E402
    aggregate_saliency_to_elements,
    compute_element_ring_clutter,
    compute_vif_table,
)
from src.features.element_features import (  # noqa: E402
    add_standardized_salience,
    compute_element_visual_features,
)
from src.features.image_clutter import (  # noqa: E402
    compute_feature_congestion,
    resize_to_viewport,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =====================================================================
# Stage A: UEyes 全量元素环带拥挤（基于 960×600 fc_map）
# =====================================================================
def _ring_clutter_worker(task: tuple[str, pd.DataFrame, str, int, int]) -> pd.DataFrame | None:
    img_name, grp, img_root_str, vp_w, vp_h = task
    img_path = Path(img_root_str) / img_name
    if not img_path.exists() or len(grp) == 0:
        return None
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    orig_h, orig_w = rgb.shape[:2]
    vp_rgb = resize_to_viewport(rgb, viewport_w=vp_w, viewport_h=vp_h)
    fc_map = compute_feature_congestion(vp_rgb, return_maps=True)["fc_map"]

    grp_c = grp.reset_index(drop=True)
    boxes = grp_c[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
    ring_df = compute_element_ring_clutter(fc_map, boxes, orig_w=orig_w, orig_h=orig_h)
    return pd.concat([grp_c[["image_name", "element_id"]], ring_df], axis=1)


def run_stage_a_ring_clutter(
    elements_df: pd.DataFrame,
    img_root: Path,
    ckpt_dir: Path,
    vp_w: int,
    vp_h: int,
    workers: int,
    chunk_size: int = 200,
) -> pd.DataFrame:
    out_file = ckpt_dir / "stage_a_ring_clutter.parquet"
    if out_file.exists():
        print(f"[Stage A] 复用已缓存环带拥挤: {out_file}")
        return pd.read_parquet(out_file)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sub_dir = ckpt_dir / "ring_chunks"
    sub_dir.mkdir(parents=True, exist_ok=True)

    unique_imgs = sorted(elements_df["image_name"].astype(str).unique().tolist())
    grouped = {str(k): g for k, g in elements_df.groupby("image_name", sort=False)}
    parts: list[pd.DataFrame] = []
    t0 = time.perf_counter()

    for start in range(0, len(unique_imgs), chunk_size):
        end = min(start + chunk_size, len(unique_imgs))
        cp = sub_dir / f"ring_{start:04d}_{end:04d}.parquet"
        if cp.exists():
            parts.append(pd.read_parquet(cp))
            continue
        t_c = time.perf_counter()
        tasks = [(nm, grouped[nm], str(img_root), vp_w, vp_h) for nm in unique_imgs[start:end]]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(_ring_clutter_worker, tasks))
        else:
            res = [_ring_clutter_worker(t) for t in tasks]
        df_c = pd.concat([r for r in res if r is not None], ignore_index=True)
        df_c.to_parquet(cp, index=False)
        parts.append(df_c)
        print(
            f"  [Stage A] 分片 {start:04d}..{end:04d} ({len(df_c)} 元素) | "
            f"{time.perf_counter() - t_c:.1f}s | 累计 {time.perf_counter() - t0:.1f}s"
        )

    full = pd.concat(parts, ignore_index=True)
    for col, zcol in [
        ("ring_clutter_r02", "ring_clutter_r02_z"),
        ("ring_clutter_r04", "ring_clutter_z"),
        ("ring_clutter_r08", "ring_clutter_r08_z"),
    ]:
        mu = float(full[col].mean())
        sd = float(full[col].std(ddof=1))
        full[zcol] = (full[col] - mu) / max(sd, 1e-12)
    full.to_parquet(out_file, index=False)
    print(f"[Stage A] 完成环带拥挤 ({len(full)} 元素, 耗时 {time.perf_counter() - t0:.1f}s)")
    return full


# =====================================================================
# Stage B: DeepGaze IIE 全量 1,980 图深度显著性与元素层聚合
# =====================================================================
def run_stage_b_deep_saliency(
    images_df: pd.DataFrame,
    elements_df: pd.DataFrame,
    img_root: Path,
    ckpt_dir: Path,
    dg_w: int = 320,
    dg_h: int = 200,
    num_threads: int = 8,
    chunk_size: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    elem_out = ckpt_dir / "stage_b_elem_saliency.parquet"
    img_out = ckpt_dir / "stage_b_img_saliency.parquet"
    if elem_out.exists() and img_out.exists():
        print(f"[Stage B] 复用已缓存 DeepGaze IIE 结果: {elem_out}")
        return pd.read_parquet(elem_out), pd.read_parquet(img_out)

    import deepgaze_pytorch  # type: ignore[import-not-found]
    import torch

    torch.set_num_threads(num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage B] 加载 DeepGaze IIE (device={device}, threads={num_threads}, viewport={dg_w}x{dg_h})...")
    model = deepgaze_pytorch.DeepGazeIIE(pretrained=True).to(device).eval()

    sub_dir = ckpt_dir / "saliency_chunks"
    sub_dir.mkdir(parents=True, exist_ok=True)
    name_col = "Image Name" if "Image Name" in images_df.columns else "image_name"
    type_col = "Category" if "Category" in images_df.columns else "ui_type"
    all_imgs = sorted(images_df[name_col].astype(str).unique().tolist())
    ui_map = dict(zip(images_df[name_col].astype(str), images_df[type_col].astype(str), strict=False))
    grouped = {str(k): g.reset_index(drop=True) for k, g in elements_df.groupby("image_name", sort=False)}

    elem_parts: list[pd.DataFrame] = []
    img_parts: list[pd.DataFrame] = []
    t0 = time.perf_counter()

    for start in range(0, len(all_imgs), chunk_size):
        end = min(start + chunk_size, len(all_imgs))
        cp_e = sub_dir / f"sal_elem_{start:04d}_{end:04d}.parquet"
        cp_i = sub_dir / f"sal_img_{start:04d}_{end:04d}.parquet"
        if cp_e.exists() and cp_i.exists():
            elem_parts.append(pd.read_parquet(cp_e))
            img_parts.append(pd.read_parquet(cp_i))
            continue

        t_c = time.perf_counter()
        c_elem_frames: list[pd.DataFrame] = []
        c_img_rows: list[dict[str, Any]] = []

        for img_name in all_imgs[start:end]:
            img_path = img_root / img_name
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            orig_h, orig_w = rgb.shape[:2]
            vp_rgb = resize_to_viewport(rgb, viewport_w=dg_w, viewport_h=dg_h)
            vh, vw = vp_rgb.shape[:2]
            # DeepGaze IIE 内含 EfficientNet-B5（32× 下采样 + 5×5 深度卷积），需保证宽高均 >= 160 px
            if min(vh, vw) < 160:
                up_scale = 160.0 / float(min(vh, vw))
                new_w = max(160, int(round(vw * up_scale)))
                new_h = max(160, int(round(vh * up_scale)))
                # 防止极端长条图导致显存/内存膨胀，限制长边上限 640 px
                if max(new_w, new_h) > 640:
                    new_w = min(new_w, 640)
                    new_h = min(new_h, 640)
                vp_rgb = np.asarray(
                    Image.fromarray(vp_rgb).resize((new_w, new_h), Image.Resampling.BICUBIC),
                    dtype=np.uint8,
                )
                vh, vw = vp_rgb.shape[:2]
            img_t = torch.from_numpy(vp_rgb.astype(np.float32).transpose(2, 0, 1)[None, ...]).to(device)
            # 均匀中心偏置（避免强行注入自然图像中央偏置；界面空间坐标已在 Model 1/2 显式控制）
            cb_t = torch.full((1, vh, vw), -np.log(float(vh * vw)), dtype=torch.float32, device=device)

            with torch.no_grad():
                logd = model(img_t, cb_t)[0, 0].cpu().numpy().astype(np.float64)

            shifted = logd - float(np.max(logd))
            prob = np.exp(shifted)
            prob /= max(float(np.sum(prob)), 1e-12)
            # 整图显著图香农熵（归一化至 [0, 1]，衡量显著性集中度）
            p_nz = prob[prob > 0.0]
            ent_norm = float(-np.sum(p_nz * np.log(p_nz)) / np.log(float(vh * vw)))
            c_img_rows.append(
                {
                    "image_name": img_name,
                    "ui_type": ui_map.get(img_name, ""),
                    "dg_eval_w": int(vw),
                    "dg_eval_h": int(vh),
                    "dg_saliency_entropy_norm": ent_norm,
                    "dg_peak_rel_density": float(np.max(prob) * float(vh * vw)),
                }
            )

            grp = grouped.get(img_name)
            if grp is not None and len(grp) > 0:
                boxes = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
                agg = aggregate_saliency_to_elements(logd, boxes, orig_w=orig_w, orig_h=orig_h)
                c_elem_frames.append(pd.concat([grp[["image_name", "element_id"]], agg], axis=1))

        df_e = pd.concat(c_elem_frames, ignore_index=True) if c_elem_frames else pd.DataFrame()
        df_i = pd.DataFrame(c_img_rows)
        df_e.to_parquet(cp_e, index=False)
        df_i.to_parquet(cp_i, index=False)
        elem_parts.append(df_e)
        img_parts.append(df_i)
        print(
            f"  [Stage B] DeepGaze IIE {start:04d}..{end:04d} ({len(df_i)} 图 / {len(df_e)} 元素) | "
            f"{time.perf_counter() - t_c:.1f}s ({(time.perf_counter() - t_c)/max(len(df_i),1):.2f}s/图) | "
            f"累计 {(time.perf_counter() - t0)/60.0:.1f} min"
        )

    full_e = pd.concat(elem_parts, ignore_index=True)
    full_i = pd.concat(img_parts, ignore_index=True)
    # 标准化深度显著性均值与对数均值（供 Model 2 增量效度使用）
    for col, zcol in [
        ("deep_saliency_mean", "deep_saliency_z"),
        ("deep_saliency_log_mean", "deep_saliency_log_z"),
    ]:
        mu = float(full_e[col].mean())
        sd = float(full_e[col].std(ddof=1))
        full_e[zcol] = (full_e[col] - mu) / max(sd, 1e-12)

    full_e.to_parquet(elem_out, index=False)
    full_i.to_parquet(img_out, index=False)
    print(f"[Stage B] DeepGaze IIE 完成 ({len(full_i)} 图 / {len(full_e)} 元素, {(time.perf_counter() - t0)/60.0:.1f} min)")
    return full_e, full_i


# =====================================================================
# Stage C: 全变量 VIF < 5 检验（合并 T2 + T4 整图 + T4 环带与深度显著性）
# =====================================================================
def run_stage_c_full_vif(
    t2_df: pd.DataFrame,
    img_clutter_df: pd.DataFrame,
    elem_t4_df: pd.DataFrame,
    out_csv: Path,
) -> pd.DataFrame:
    merged = t2_df.merge(
        img_clutter_df[
            [
                "image_name",
                "clutter_z",
                "subband_entropy_z",
                "edge_density_z",
                "bravo_farid_z",
                "colorfulness",
                "whitespace_ratio",
                "bg_dominant_ratio",
            ]
        ],
        on="image_name",
        how="inner",
    ).merge(
        elem_t4_df[
            [
                "image_name",
                "element_id",
                "ring_clutter_z",
                "deep_saliency_z",
                "deep_saliency_log_z",
            ]
        ],
        on=["image_name", "element_id"],
        how="inner",
    )
    print(f"[Stage C] 全变量 VIF 合并样本数: {len(merged)} 元素 / {merged['image_name'].nunique()} 图")

    model_sets = [
        (
            "M1_core_FC",
            [
                "salience_z",
                "clutter_z",
                "size_log",
                "x_norm",
                "y_norm",
                "reading_rank_norm",
                "colorfulness",
                "whitespace_ratio",
            ],
        ),
        (
            "M1_plus_ring_clutter",
            [
                "salience_z",
                "clutter_z",
                "ring_clutter_z",
                "size_log",
                "x_norm",
                "y_norm",
                "reading_rank_norm",
                "colorfulness",
                "whitespace_ratio",
            ],
        ),
        (
            "M2_plus_deep_saliency",
            [
                "salience_z",
                "clutter_z",
                "ring_clutter_z",
                "deep_saliency_z",
                "size_log",
                "x_norm",
                "y_norm",
                "reading_rank_norm",
                "colorfulness",
                "whitespace_ratio",
            ],
        ),
        (
            "Alt_subband_entropy",
            [
                "salience_z",
                "subband_entropy_z",
                "ring_clutter_z",
                "size_log",
                "colorfulness",
                "whitespace_ratio",
            ],
        ),
        (
            "Alt_edge_density_with_whitespace",
            [
                "salience_z",
                "edge_density_z",
                "ring_clutter_z",
                "size_log",
                "colorfulness",
                "whitespace_ratio",
            ],
        ),
        (
            "Alt_edge_density_with_bg_dominant",
            [
                "salience_z",
                "edge_density_z",
                "ring_clutter_z",
                "size_log",
                "colorfulness",
                "bg_dominant_ratio",
            ],
        ),
        (
            "Alt_bravo_farid",
            [
                "salience_z",
                "bravo_farid_z",
                "ring_clutter_z",
                "size_log",
                "colorfulness",
                "whitespace_ratio",
            ],
        ),
    ]
    vif_frames = [compute_vif_table(merged, cols, model_name=name) for name, cols in model_sets]
    vif_df = pd.concat(vif_frames, ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    vif_df.to_csv(out_csv, index=False)
    print(f"[Stage C] VIF 检验结果已写出: {out_csv}")
    return vif_df


# =====================================================================
# Stage D: 用最终 T2 salience_z 与 T4 clutter_z 在 2,284 基准图上重估 3×2 选择函数
# =====================================================================
def _bench_final_features_worker(task: tuple[str, bytes, pd.DataFrame, int, int]) -> pd.DataFrame | None:
    """单张基准图计算最终 T2 元素特征（4% 环带）与最终 T4 Feature Congestion（960×600）。"""
    image_id, img_bytes, grp, vp_w, vp_h = task
    with Image.open(io.BytesIO(img_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    img_bgr = rgb[:, :, ::-1].copy()
    vp_rgb = resize_to_viewport(rgb, viewport_w=vp_w, viewport_h=vp_h)
    fc_val = float(compute_feature_congestion(vp_rgb, return_maps=False)["feature_congestion"])

    grp_c = grp.reset_index(drop=True)
    boxes = grp_c[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
    feats = compute_element_visual_features(img_bgr, boxes, ring_ratios=(0.04,))
    out = pd.DataFrame(
        {
            "row_idx_orig": grp_c["row_idx_orig"].to_numpy(dtype=np.int64),
            "image_id": image_id,
            "final_delta_e2000_r04": feats["delta_e2000_r04"].to_numpy(dtype=np.float64),
            "final_lum_rms_r04": feats["lum_rms_r04"].to_numpy(dtype=np.float64),
            "final_fc_raw": fc_val,
        }
    )
    return out


def _download_t1cr_benchmark_shards(bench_cache_dir: Path) -> tuple[list[Path], Path]:
    """下载 T1c-r 所用的 Rico 测试分片与 WebUI train-00000 分片（仅取需用文件）。"""
    from huggingface_hub import snapshot_download

    rico_dir = bench_cache_dir / "rico_leaf"
    webui_dir = bench_cache_dir / "webui"
    rico_shards = sorted((rico_dir / "data").glob("test-*.parquet"))
    if not rico_shards:
        print("[Stage D] 下载 HuggingFace bevaya/RICO-WidgetCaptioning test 分片...")
        snapshot_download(
            repo_id="bevaya/RICO-WidgetCaptioning",
            repo_type="dataset",
            allow_patterns=["data/test-*.parquet"],
            local_dir=str(rico_dir),
        )
        rico_shards = sorted((rico_dir / "data").glob("test-*.parquet"))

    webui_file = webui_dir / "data" / "train-00000-of-00004.parquet"
    if not webui_file.exists():
        print("[Stage D] 下载 HuggingFace biglab/webui-7k-elements train-00000 分片...")
        snapshot_download(
            repo_id="biglab/webui-7k-elements",
            repo_type="dataset",
            allow_patterns=["data/train-00000-of-00004.parquet"],
            local_dir=str(webui_dir),
        )
    return rico_shards, webui_file


def run_stage_d_reestimate_3x2(
    bench_parquet: Path,
    bench_cache_dir: Path,
    ckpt_dir: Path,
    out_csv: Path,
    out_ipw_json: Path,
    out_bench_final_parquet: Path,
    vp_w: int,
    vp_h: int,
    workers: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    bench = pd.read_parquet(bench_parquet).reset_index(drop=True)
    bench["row_idx_orig"] = np.arange(len(bench), dtype=np.int64)

    if out_bench_final_parquet.exists():
        print(f"[Stage D] 复用已计算最终特征的基准表: {out_bench_final_parquet}")
        bench_full = pd.read_parquet(out_bench_final_parquet)
    else:
        rico_shards, webui_file = _download_t1cr_benchmark_shards(bench_cache_dir)
        target_ids = set(bench["image_id"].astype(str).unique().tolist())
        grouped = {str(k): g for k, g in bench.groupby("image_id", sort=False)}
        print(f"[Stage D] 开始为 {len(target_ids)} 张 T1c-r 基准图计算最终 T2 特征与 T4 FC...")

        t0 = time.perf_counter()
        sub_dir = ckpt_dir / "bench_final_chunks"
        sub_dir.mkdir(parents=True, exist_ok=True)
        feat_parts: list[pd.DataFrame] = []

        # 1. 处理 Rico 测试集全部目标唯一屏
        rico_cp = sub_dir / "rico_final_feats.parquet"
        if rico_cp.exists():
            feat_parts.append(pd.read_parquet(rico_cp))
        else:
            seen_rico: set[str] = set()
            rico_tasks: list[tuple[str, bytes, pd.DataFrame, int, int]] = []
            for sp in rico_shards:
                tbl = pq.read_table(sp, columns=["screenId", "image"])
                sids = tbl.column("screenId").to_pylist()
                imgs = tbl.column("image").to_pylist()
                for sid, im_obj in zip(sids, imgs, strict=False):
                    img_id = f"rico_{int(sid)}"
                    if img_id in target_ids and img_id not in seen_rico:
                        seen_rico.add(img_id)
                        rico_tasks.append((img_id, im_obj["bytes"], grouped[img_id], vp_w, vp_h))
            print(f"  [Stage D] Rico 匹配 {len(rico_tasks)} 屏，启动 {workers} 进程计算...")
            t_r = time.perf_counter()
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    res = list(ex.map(_bench_final_features_worker, rico_tasks))
            else:
                res = [_bench_final_features_worker(t) for t in rico_tasks]
            df_rico = pd.concat([r for r in res if r is not None], ignore_index=True)
            df_rico.to_parquet(rico_cp, index=False)
            feat_parts.append(df_rico)
            print(f"  [Stage D] Rico 完成 ({len(df_rico)} 元素, {time.perf_counter() - t_r:.1f}s)")

        # 2. 处理 WebUI 目标页（按行组流式读取节省内存）
        webui_cp = sub_dir / "webui_final_feats.parquet"
        if webui_cp.exists():
            feat_parts.append(pd.read_parquet(webui_cp))
        else:
            pf_w = pq.ParquetFile(webui_file)
            webui_target_rows = {
                int(iid.split("_")[1]): iid for iid in target_ids if iid.startswith("webui_")
            }
            w_parts: list[pd.DataFrame] = []
            row_base = 0
            t_w = time.perf_counter()
            for rg_idx in range(pf_w.num_row_groups):
                rg_len = pf_w.metadata.row_group(rg_idx).num_rows
                hits = [
                    (r - row_base, webui_target_rows[r])
                    for r in range(row_base, row_base + rg_len)
                    if r in webui_target_rows
                ]
                if hits:
                    rg_tbl = pf_w.read_row_group(rg_idx, columns=["image"])
                    imgs_col = rg_tbl.column("image").to_pylist()
                    tasks_rg = [
                        (iid, imgs_col[local_r]["bytes"], grouped[iid], vp_w, vp_h)
                        for local_r, iid in hits
                    ]
                    if workers > 1:
                        with ProcessPoolExecutor(max_workers=workers) as ex:
                            res_rg = list(ex.map(_bench_final_features_worker, tasks_rg))
                    else:
                        res_rg = [_bench_final_features_worker(t) for t in tasks_rg]
                    w_parts.extend([r for r in res_rg if r is not None])
                row_base += rg_len
            df_webui = pd.concat(w_parts, ignore_index=True)
            df_webui.to_parquet(webui_cp, index=False)
            feat_parts.append(df_webui)
            print(f"  [Stage D] WebUI 完成 ({len(df_webui)} 元素, {time.perf_counter() - t_w:.1f}s)")

        final_feats = pd.concat(feat_parts, ignore_index=True)
        bench_full = bench.merge(
            final_feats[["row_idx_orig", "final_delta_e2000_r04", "final_lum_rms_r04", "final_fc_raw"]],
            on="row_idx_orig",
            how="inner",
        )
        assert len(bench_full) == len(bench), f"基准特征合并行数不匹配: {len(bench_full)} != {len(bench)}"
        out_bench_final_parquet.parent.mkdir(parents=True, exist_ok=True)
        bench_full.to_parquet(out_bench_final_parquet, index=False)
        print(f"[Stage D] 基准最终特征表已保存 ({len(bench_full)} 行, 总耗时 {time.perf_counter() - t0:.1f}s)")

    # 3. 3 种匹配口径 × 2 种过滤 × 候选 A/B = 12 组选择函数重估（合并基准 + 分数据集）
    # 同时计算 proxy vs final 变量相关性，以及覆盖独占样本尺寸分布（检验碎片化机制）
    corr_de = float(bench_full["delta_e2000"].corr(bench_full["final_delta_e2000_r04"]))
    corr_fc = float(
        bench_full.drop_duplicates("image_id")["clutter_raw"].corr(
            bench_full.drop_duplicates("image_id")["final_fc_raw"]
        )
    )
    print(f"[Stage D] 基准代理 vs 最终特征相关: dE2000 r={corr_de:.4f} | clutter(FC vs proxy) r={corr_fc:.4f}")

    # 碎片化诊断：比较“仅覆盖命中（IoU<0.3）”与“IoU≥0.5 命中”的真值框面积比与 size_log
    sub_std3 = bench_full[bench_full["pass_std3"]].copy()
    cov_only_mask = (sub_std3["det_a_cov80_std3"] == 1) & (sub_std3["det_a_iou30_std3"] == 0)
    iou50_mask = sub_std3["det_a_iou50_std3"] == 1
    frag_diag = {
        "n_std3_total": int(len(sub_std3)),
        "n_iou50_hit": int(iou50_mask.sum()),
        "n_cov80_only_not_iou30": int(cov_only_mask.sum()),
        "median_area_ratio_iou50": float(sub_std3.loc[iou50_mask, "area_ratio"].median()),
        "median_area_ratio_cov_only": float(sub_std3.loc[cov_only_mask, "area_ratio"].median()),
        "median_size_log_iou50": float(sub_std3.loc[iou50_mask, "size_log"].median()),
        "median_size_log_cov_only": float(sub_std3.loc[cov_only_mask, "size_log"].median()),
        "text_share_iou50": float(sub_std3.loc[iou50_mask, "is_text"].mean()),
        "text_share_cov_only": float(sub_std3.loc[cov_only_mask, "is_text"].mean()),
    }
    print("[Stage D] 覆盖独占碎片化诊断:", json.dumps(frag_diag, indent=2))

    rows: list[dict[str, Any]] = []
    ipw_models: dict[str, Any] = {
        "meta": {
            "n_benchmark_images": int(bench_full["image_id"].nunique()),
            "n_benchmark_elements_nostd": int(len(bench_full)),
            "n_benchmark_elements_std3": int(bench_full["pass_std3"].sum()),
            "proxy_vs_final_de2000_r": corr_de,
            "proxy_vs_final_clutter_r": corr_fc,
            "fragmentation_diagnostic": frag_diag,
        },
        "models": {},
    }

    filter_defs = [("std3", "pass_std3"), ("nostd", "pass_no_std")]
    match_defs = [("iou50", "IoU>=0.5"), ("iou30", "IoU>=0.3"), ("cov80", "Cov>=80%")]

    for filt_key, filt_col in filter_defs:
        df_f = bench_full[bench_full[filt_col]].copy().reset_index(drop=True)
        # 在该过滤子集上按 T2 精确公式标准化 salience_z（4% 环带 dE2000 + lum_rms）
        df_f["delta_e2000_r04"] = df_f["final_delta_e2000_r04"]
        df_f["lum_rms_r04"] = df_f["final_lum_rms_r04"]
        df_f = add_standardized_salience(df_f, ring_ratios=(0.04,), primary_ratio=0.04)

        # 按图像层标准化最终 T4 clutter_z（先对唯一图像取均值与标准差，再映射回元素）
        img_fc = df_f.drop_duplicates("image_id")["final_fc_raw"]
        fc_mu = float(img_fc.mean())
        fc_sd = float(img_fc.std(ddof=1))
        df_f["clutter_z"] = (df_f["final_fc_raw"] - fc_mu) / max(fc_sd, 1e-12)

        for subset_name, sub_df in [
            ("combined", df_f),
            ("rico", df_f[df_f["dataset"] == "rico"]),
            ("webui", df_f[df_f["dataset"] == "webui"]),
        ]:
            sub_work = sub_df[["image_id", "salience_z", "clutter_z", "size_log", "is_text"]].copy()
            for cand in ("a", "b"):
                for match_key, match_label in match_defs:
                    det_col = f"det_{cand}_{match_key}_{filt_key}"
                    sub_work["detected"] = sub_df[det_col].to_numpy(dtype=np.int64)
                    fit = fit_selection_bias_logit(sub_work)
                    coefs = fit["coefficients"]
                    inter = coefs["sal_x_clutter"]
                    sal_p = coefs["salience_z"]
                    clu_p = coefs["clutter_z"]
                    rows.append(
                        {
                            "subset": subset_name,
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
                    if subset_name == "combined":
                        model_key = f"candidate_{cand}_{match_key}_{filt_key}"
                        ipw_models["models"][model_key] = {
                            "filter": filt_key,
                            "match": match_key,
                            "candidate": cand.upper(),
                            "n_elements": int(fit["n_elements"]),
                            "n_images": int(fit["n_images"]),
                            "base_rate": float(fit["detection_rate"]),
                            "pseudo_r2": float(fit["pseudo_r2"]),
                            "standardization": {
                                "fc_mean": fc_mu,
                                "fc_sd": fc_sd,
                            },
                            "coefficients": coefs,
                            "predictor_params": fit["predictor_params"],
                            "feature_order": fit["feature_order"],
                        }

    res_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)
    out_ipw_json.parent.mkdir(parents=True, exist_ok=True)
    out_ipw_json.write_text(json.dumps(ipw_models, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage D] 3×2 重估结果已保存: {out_csv} & {out_ipw_json}")
    return res_df, ipw_models


def main() -> None:
    parser = argparse.ArgumentParser(description="执行 T4 元素耦合项（环带拥挤、深度显著性、全变量 VIF）与最终变量 3×2 选择函数重估")
    parser.add_argument("--images-parquet", type=Path, default=Path("data/interim/ueyes_images.parquet"))
    parser.add_argument("--elements-parquet", type=Path, default=Path("data/interim/ueyes_elements.parquet"))
    parser.add_argument("--t2-parquet", type=Path, default=Path("data/interim/ueyes_element_features.parquet"))
    parser.add_argument("--img-clutter-parquet", type=Path, default=Path("data/interim/ueyes_image_clutter.parquet"))
    parser.add_argument("--t1cr-bench-parquet", type=Path, default=Path("data/interim/t1cr_benchmark_elements.parquet"))
    parser.add_argument("--img-root", type=Path, default=Path("data/raw/ueyes/UEyes_dataset/images"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("data/interim/t4_elem_ckpts"))
    parser.add_argument("--bench-cache-dir", type=Path, default=Path("prep_t4_bench"))
    parser.add_argument("--out-elem-parquet", type=Path, default=Path("data/interim/ueyes_element_clutter_saliency.parquet"))
    parser.add_argument("--out-img-sal-parquet", type=Path, default=Path("data/interim/ueyes_image_deep_saliency.parquet"))
    parser.add_argument("--out-bench-final-parquet", type=Path, default=Path("data/interim/t4_t1cr_final_benchmark.parquet"))
    parser.add_argument("--out-vif-csv", type=Path, default=Path("reports/T4_full_vif.csv"))
    parser.add_argument("--out-reest-csv", type=Path, default=Path("reports/T4_selection_reestimation_3x2.csv"))
    parser.add_argument("--out-ipw-json", type=Path, default=Path("outputs/t4/t4_final_ipw_models.json"))
    parser.add_argument("--manifest-json", type=Path, default=Path("outputs/manifest/t4_element_checksums.json"))
    parser.add_argument("--vp-w", type=int, default=960)
    parser.add_argument("--vp-h", type=int, default=600)
    parser.add_argument("--dg-w", type=int, default=320)
    parser.add_argument("--dg-h", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t_start = time.perf_counter()
    images_df = pd.read_parquet(args.images_parquet)
    elements_df = pd.read_parquet(args.elements_parquet)
    t2_df = pd.read_parquet(args.t2_parquet)
    img_clutter_df = pd.read_parquet(args.img_clutter_parquet)

    # 1. Stage A: 元素环带拥挤
    ring_df = run_stage_a_ring_clutter(
        elements_df=elements_df,
        img_root=args.img_root,
        ckpt_dir=args.ckpt_dir,
        vp_w=args.vp_w,
        vp_h=args.vp_h,
        workers=args.workers,
    )

    # 2. Stage D 先于 Stage B 运行（只需 4-5 分钟），快速拿到 3×2 选择函数重估数据！
    run_stage_d_reestimate_3x2(
        bench_parquet=args.t1cr_bench_parquet,
        bench_cache_dir=args.bench_cache_dir,
        ckpt_dir=args.ckpt_dir,
        out_csv=args.out_reest_csv,
        out_ipw_json=args.out_ipw_json,
        out_bench_final_parquet=args.out_bench_final_parquet,
        vp_w=args.vp_w,
        vp_h=args.vp_h,
        workers=args.workers,
    )

    # 3. Stage B: DeepGaze IIE 全量 1,980 图深度显著性与元素聚合（约 35 分钟，100 图一片断点续跑）
    sal_elem_df, sal_img_df = run_stage_b_deep_saliency(
        images_df=images_df,
        elements_df=elements_df,
        img_root=args.img_root,
        ckpt_dir=args.ckpt_dir,
        dg_w=args.dg_w,
        dg_h=args.dg_h,
        num_threads=args.workers,
    )

    # 4. 合并 Stage A + Stage B 产出统一元素耦合特征表
    elem_t4 = ring_df.merge(sal_elem_df, on=["image_name", "element_id"], how="inner")
    assert len(elem_t4) == len(elements_df), f"合并行数异常: {len(elem_t4)} != {len(elements_df)}"
    args.out_elem_parquet.parent.mkdir(parents=True, exist_ok=True)
    elem_t4.to_parquet(args.out_elem_parquet, index=False)
    args.out_img_sal_parquet.parent.mkdir(parents=True, exist_ok=True)
    sal_img_df.to_parquet(args.out_img_sal_parquet, index=False)

    # 5. Stage C: 全变量 VIF 检验
    run_stage_c_full_vif(
        t2_df=t2_df,
        img_clutter_df=img_clutter_df,
        elem_t4_df=elem_t4,
        out_csv=args.out_vif_csv,
    )

    # 6. 写出校验清单
    manifest = {
        "task": "T4_element_clutter_saliency_vif_reestimation",
        "viewport_fc": [args.vp_w, args.vp_h],
        "deepgaze_model": "DeepGazeIIE (pretrained, uniform centerbias)",
        "deepgaze_viewport": [args.dg_w, args.dg_h],
        "outputs": {
            "data/interim/ueyes_element_clutter_saliency.parquet": {
                "rows": int(len(elem_t4)),
                "bytes": int(args.out_elem_parquet.stat().st_size),
                "sha256": _sha256_file(args.out_elem_parquet),
            },
            "data/interim/ueyes_image_deep_saliency.parquet": {
                "rows": int(len(sal_img_df)),
                "bytes": int(args.out_img_sal_parquet.stat().st_size),
                "sha256": _sha256_file(args.out_img_sal_parquet),
            },
            "data/interim/t4_t1cr_final_benchmark.parquet": {
                "rows": int(len(pd.read_parquet(args.out_bench_final_parquet))),
                "bytes": int(args.out_bench_final_parquet.stat().st_size),
                "sha256": _sha256_file(args.out_bench_final_parquet),
            },
        },
    }
    args.manifest_json.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== T4 ELEMENT PHASE ALL DONE ({(time.perf_counter() - t_start)/60.0:.1f} min) ===")


if __name__ == "__main__":
    main()
