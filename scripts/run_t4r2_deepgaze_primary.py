"""T4-r2 DeepGaze IIE 主尺度重跑脚本：按官方 MIT1003 训练尺度（35 px/°，对应 1728×1080）重跑全量 1,980 图。

按 `docs/reviews/claude-gate-t3-t4r-review.md` 与 `docs/DECISIONS.md`（2026-12-08）决定：
- DeepGaze IIE 在 MIT1003 上按约 35 px/° 训练；UEyes 原生 1920×1200 呈现约 38.8–39.4 px/°，
  缩放 0.9× 至 **1728×1080** 精确对齐 35 px/° 训练尺度，作为 Model 2 主版本；
- 此前计算的 960×600（~19.4 px/°）降为分辨率敏感性检验保留。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_t4r_deepgaze_gpu import _infer_one_image, run_deepgaze_resolution  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="按 DeepGaze IIE 官方 MIT1003 训练尺度（35 px/° -> 1728×1080）重跑全量 1,980 图"
    )
    parser.add_argument("--base", type=Path, default=Path("/content/zhengyiwen"))
    parser.add_argument("--vp-w", type=int, default=1728)
    parser.add_argument("--vp-h", type=int, default=1080)
    parser.add_argument("--chunk-size", type=int, default=200)
    args = parser.parse_args()

    base = args.base
    img_root = base / "data/raw/ueyes/UEyes_dataset/images"
    import deepgaze_pytorch  # type: ignore[import-not-found]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[DeepGaze 1728] device={device}, gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}",
        flush=True,
    )
    model = deepgaze_pytorch.DeepGazeIIE(pretrained=True).to(device).eval()

    images_df = pd.read_parquet(base / "data/interim/ueyes_images.parquet")
    elements_df = pd.read_parquet(base / "data/interim/ueyes_elements.parquet")
    name_col = "Image Name" if "Image Name" in images_df.columns else "image_name"
    type_col = "Category" if "Category" in images_df.columns else "ui_type"
    all_imgs = sorted(images_df[name_col].astype(str).unique().tolist())
    ui_map = dict(
        zip(images_df[name_col].astype(str), images_df[type_col].astype(str), strict=False)
    )
    grouped = {
        str(k): g.reset_index(drop=True) for k, g in elements_df.groupby("image_name", sort=False)
    }

    # 1. 先在 10 张图上核对 bf16 与 fp32 在 1728×1080 下的数值一致性与速度
    bf16_corrs: list[float] = []
    t_bf = 0.0
    t_fp = 0.0
    for nm in all_imgs[:10]:
        rgb = np.asarray(Image.open(img_root / nm).convert("RGB"), dtype=np.uint8)
        t0 = time.perf_counter()
        ld_fp, _, _ = _infer_one_image(model, rgb, args.vp_w, args.vp_h, device, use_bf16=False)
        t_fp += time.perf_counter() - t0
        t0 = time.perf_counter()
        ld_bf, _, _ = _infer_one_image(model, rgb, args.vp_w, args.vp_h, device, use_bf16=True)
        t_bf += time.perf_counter() - t0
        bf16_corrs.append(float(np.corrcoef(ld_fp.ravel(), ld_bf.ravel())[0, 1]))
    min_bf_r = float(min(bf16_corrs))
    use_bf16 = min_bf_r >= 0.9995
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(
        f"[DeepGaze 1728] 10-img fp32 vs bf16 check: min_r={min_bf_r:.6f}, "
        f"fp32={t_fp/10:.2f}s/img, bf16={t_bf/10:.2f}s/img, peak_vram={peak_gb:.2f} GB -> use_bf16={use_bf16}",
        flush=True,
    )

    # 2. 全量 1,980 张 UEyes 图像在 1728×1080 下推理并聚合至 103,959 元素
    elem_1728, img_1728 = run_deepgaze_resolution(
        model=model,
        target_imgs=all_imgs,
        ui_map=ui_map,
        grouped=grouped,
        img_root=img_root,
        ckpt_dir=base / "data/interim/dg_1728_ckpts",
        vp_w=args.vp_w,
        vp_h=args.vp_h,
        tag="dg1728",
        device=device,
        use_bf16=use_bf16,
        chunk_size=args.chunk_size,
    )
    out_e = base / "data/interim/ueyes_element_deepgaze_1728.parquet"
    out_i = base / "data/interim/ueyes_image_deep_saliency_1728.parquet"
    elem_1728.to_parquet(out_e, index=False)
    img_1728.to_parquet(out_i, index=False)

    # 3. 与 960×600（全量敏感性）及 1920×1200（200 图敏感性）核对相关
    cross_corr: dict[str, Any] = {}
    p_960 = base / "data/interim/ueyes_element_deepgaze_960.parquet"
    if p_960.exists():
        e960 = pd.read_parquet(p_960)
        m960 = elem_1728.merge(e960, on=["image_name", "element_id"], suffixes=("_1728", "_960"))
        cross_corr["vs_960x600_full"] = {
            "n_elements": int(len(m960)),
            "mean_pearson_r": float(
                m960["deep_saliency_mean_1728"].corr(m960["deep_saliency_mean_960"])
            ),
            "mean_spearman_rho": float(
                m960["deep_saliency_mean_1728"].corr(
                    m960["deep_saliency_mean_960"], method="spearman"
                )
            ),
            "log_pearson_r": float(
                m960["deep_saliency_log_mean_1728"].corr(m960["deep_saliency_log_mean_960"])
            ),
            "log_spearman_rho": float(
                m960["deep_saliency_log_mean_1728"].corr(
                    m960["deep_saliency_log_mean_960"], method="spearman"
                )
            ),
        }

    p_1920 = base / "data/interim/ueyes_element_deepgaze_1920_sens.parquet"
    if p_1920.exists():
        e1920 = pd.read_parquet(p_1920)[
            ["image_name", "element_id", "deep_saliency_mean_1920", "deep_saliency_log_mean_1920"]
        ]
        m1920 = elem_1728.merge(e1920, on=["image_name", "element_id"])
        cross_corr["vs_1920x1200_200imgs"] = {
            "n_elements": int(len(m1920)),
            "mean_pearson_r": float(
                m1920["deep_saliency_mean"].corr(m1920["deep_saliency_mean_1920"])
            ),
            "mean_spearman_rho": float(
                m1920["deep_saliency_mean"].corr(
                    m1920["deep_saliency_mean_1920"], method="spearman"
                )
            ),
            "log_pearson_r": float(
                m1920["deep_saliency_log_mean"].corr(m1920["deep_saliency_log_mean_1920"])
            ),
            "log_spearman_rho": float(
                m1920["deep_saliency_log_mean"].corr(
                    m1920["deep_saliency_log_mean_1920"], method="spearman"
                )
            ),
        }

    summary = {
        "primary_scale_spec": {
            "viewport": [args.vp_w, args.vp_h],
            "target_ppd": 35.0,
            "scale_vs_ueyes_1920x1200": 0.9,
            "precision": "bf16_autocast" if use_bf16 else "fp32",
            "fp32_vs_bf16_10img_min_r": min_bf_r,
            "peak_vram_gb": float(torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0),
        },
        "primary_1728x1080": {
            "n_images": int(len(img_1728)),
            "n_elements": int(len(elem_1728)),
            "sha256_elem": _sha256(out_e),
            "sha256_img": _sha256(out_i),
            "bytes_elem": int(out_e.stat().st_size),
            "bytes_img": int(out_i.stat().st_size),
        },
        "cross_resolution_corr": cross_corr,
    }
    out_json = base / "outputs/t4/t4r2_deepgaze_1728_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== T4-r2 DEEPGAZE 1728x1080 ALL DONE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
