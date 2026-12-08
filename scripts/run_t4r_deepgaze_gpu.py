"""T4-r GPU 补做脚本：在专用 L4 GPU 上以 960×600（主版本）与 1920×1200（敏感性）重跑 DeepGaze IIE。"""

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

from src.features.element_clutter import aggregate_saliency_to_elements  # noqa: E402
from src.features.image_clutter import resize_to_viewport  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_one_image(
    model: torch.nn.Module,
    rgb: np.ndarray,
    vp_w: int,
    vp_h: int,
    device: torch.device,
    use_bf16: bool = False,
) -> tuple[np.ndarray, int, int]:
    vp_rgb = resize_to_viewport(rgb, viewport_w=vp_w, viewport_h=vp_h)
    vh, vw = vp_rgb.shape[:2]
    if min(vh, vw) < 160:
        up = 160.0 / float(min(vh, vw))
        nw = min(max(160, int(round(vw * up))), vp_w)
        nh = min(max(160, int(round(vh * up))), vp_h)
        vp_rgb = np.asarray(Image.fromarray(vp_rgb).resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.uint8)
        vh, vw = vp_rgb.shape[:2]

    img_t = torch.from_numpy(vp_rgb.astype(np.float32).transpose(2, 0, 1)[None, ...]).to(device, non_blocking=True)
    cb_t = torch.full((1, vh, vw), -np.log(float(vh * vw)), dtype=torch.float32, device=device)
    with torch.no_grad():
        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logd = model(img_t, cb_t)[0, 0].float().cpu().numpy().astype(np.float64)
        else:
            logd = model(img_t, cb_t)[0, 0].float().cpu().numpy().astype(np.float64)
    return logd, vw, vh


def run_deepgaze_resolution(
    model: torch.nn.Module,
    target_imgs: list[str],
    ui_map: dict[str, str],
    grouped: dict[str, pd.DataFrame],
    img_root: Path,
    ckpt_dir: Path,
    vp_w: int,
    vp_h: int,
    tag: str,
    device: torch.device,
    use_bf16: bool = False,
    chunk_size: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    elem_parts: list[pd.DataFrame] = []
    img_parts: list[pd.DataFrame] = []
    t0 = time.perf_counter()

    for start in range(0, len(target_imgs), chunk_size):
        end = min(start + chunk_size, len(target_imgs))
        cp_e = ckpt_dir / f"{tag}_elem_{start:04d}_{end:04d}.parquet"
        cp_i = ckpt_dir / f"{tag}_img_{start:04d}_{end:04d}.parquet"
        if cp_e.exists() and cp_i.exists():
            elem_parts.append(pd.read_parquet(cp_e))
            img_parts.append(pd.read_parquet(cp_i))
            continue

        t_c = time.perf_counter()
        c_elem: list[pd.DataFrame] = []
        c_img: list[dict[str, Any]] = []
        for img_name in target_imgs[start:end]:
            with Image.open(img_root / img_name) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            orig_h, orig_w = rgb.shape[:2]
            logd, vw, vh = _infer_one_image(model, rgb, vp_w, vp_h, device, use_bf16=use_bf16)

            shifted = logd - float(np.max(logd))
            prob = np.exp(shifted)
            prob /= max(float(np.sum(prob)), 1e-12)
            p_nz = prob[prob > 0.0]
            ent_norm = float(-np.sum(p_nz * np.log(p_nz)) / np.log(float(vh * vw)))
            c_img.append(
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
                c_elem.append(pd.concat([grp[["image_name", "element_id"]], agg], axis=1))

        df_e = pd.concat(c_elem, ignore_index=True) if c_elem else pd.DataFrame()
        df_i = pd.DataFrame(c_img)
        df_e.to_parquet(cp_e, index=False)
        df_i.to_parquet(cp_i, index=False)
        elem_parts.append(df_e)
        img_parts.append(df_i)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  [{tag}] {start:04d}..{end:04d} ({len(df_i)} 图 / {len(df_e)} 元素) | "
            f"{time.perf_counter() - t_c:.1f}s ({(time.perf_counter() - t_c)/max(len(df_i),1):.2f}s/图) | "
            f"累计 {(time.perf_counter() - t0)/60.0:.1f} min"
        )

    full_e = pd.concat(elem_parts, ignore_index=True)
    full_i = pd.concat(img_parts, ignore_index=True)
    for col, zcol in [
        ("deep_saliency_mean", "deep_saliency_z"),
        ("deep_saliency_log_mean", "deep_saliency_log_z"),
    ]:
        mu = float(full_e[col].mean())
        sd = float(full_e[col].std(ddof=1))
        full_e[zcol] = (full_e[col] - mu) / max(sd, 1e-12)
    return full_e, full_i


def main() -> None:
    parser = argparse.ArgumentParser(description="在专用 L4 GPU 上以 960×600（主）与 1920×1200（敏感性）重跑 DeepGaze IIE")
    parser.add_argument("--base", type=Path, default=Path("/content/zhengyiwen"))
    parser.add_argument("--sens-n-per-type", type=int, default=50, help="1920×1200 敏感性每类抽样图数（<=0 表示全量 1980）")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base = args.base
    img_root = base / "data/raw/ueyes/UEyes_dataset/images"
    fetch_log = base / "prep_p2/fetch_ueyes.log"

    # 若后台图像提取尚未完成，自动等待其完成
    while True:
        txt = fetch_log.read_text(encoding="utf-8", errors="ignore") if fetch_log.exists() else ""
        n_imgs = len([p for p in img_root.glob("*") if p.is_file() and not p.name.startswith(".")]) if img_root.exists() else 0
        if "DONE: ALL IMAGES READY" in txt or n_imgs >= 1980:
            break
        print(f"[wait images] {n_imgs}/1980 ...")
        time.sleep(15)

    import deepgaze_pytorch  # type: ignore[import-not-found]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DeepGaze GPU] device={device}, gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}")
    model = deepgaze_pytorch.DeepGazeIIE(pretrained=True).to(device).eval()

    images_df = pd.read_parquet(base / "data/interim/ueyes_images.parquet")
    elements_df = pd.read_parquet(base / "data/interim/ueyes_elements.parquet")
    name_col = "Image Name" if "Image Name" in images_df.columns else "image_name"
    type_col = "Category" if "Category" in images_df.columns else "ui_type"
    all_imgs = sorted(images_df[name_col].astype(str).unique().tolist())
    ui_map = dict(zip(images_df[name_col].astype(str), images_df[type_col].astype(str), strict=False))
    grouped = {str(k): g.reset_index(drop=True) for k, g in elements_df.groupby("image_name", sort=False)}

    # 1. 主版本：960×600 全量 1,980 张图（精确 fp32）
    print("[DeepGaze GPU] 开始主版本 960×600 全量 1,980 图推理（fp32）...")
    elem_960, img_960 = run_deepgaze_resolution(
        model=model,
        target_imgs=all_imgs,
        ui_map=ui_map,
        grouped=grouped,
        img_root=img_root,
        ckpt_dir=base / "data/interim/dg_960_ckpts",
        vp_w=960,
        vp_h=600,
        tag="dg960",
        device=device,
        use_bf16=False,
        chunk_size=200,
    )
    out_e960 = base / "data/interim/ueyes_element_deepgaze_960.parquet"
    out_i960 = base / "data/interim/ueyes_image_deep_saliency.parquet"
    elem_960.to_parquet(out_e960, index=False)
    img_960.to_parquet(out_i960, index=False)
    print(f"[DeepGaze GPU] 主版本 960×600 完成: {out_e960} ({len(elem_960)} 元素)")

    # 2. 敏感性版本：1920×1200（先在 1 张图测显存与 fp32/bf16 精度，再跑分层 200 图或全量）
    sens_status: dict[str, Any] = {"attempted": True, "resolution": [1920, 1200]}
    try:
        test_rgb = np.asarray(Image.open(img_root / all_imgs[0]).convert("RGB"), dtype=np.uint8)
        t_test = time.perf_counter()
        use_bf16 = True
        _logd_1920, tw, th = _infer_one_image(model, test_rgb, 1920, 1200, device, use_bf16=use_bf16)
        dt_1 = time.perf_counter() - t_test
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        print(f"[DeepGaze GPU] 1920×1200 (bf16) 单图实测: {tw}x{th}, {dt_1:.2f}s/图, peak VRAM={peak_gb:.2f} GB")

        rng = np.random.default_rng(args.seed)
        if args.sens_n_per_type <= 0:
            sens_imgs = all_imgs
        else:
            picks: list[str] = []
            for cat in sorted(set(ui_map.values())):
                cat_imgs = sorted([nm for nm, c in ui_map.items() if c == cat])
                idx = rng.choice(len(cat_imgs), size=min(args.sens_n_per_type, len(cat_imgs)), replace=False)
                picks.extend([cat_imgs[i] for i in np.sort(idx)])
            sens_imgs = sorted(picks)

        elem_1920, img_1920 = run_deepgaze_resolution(
            model=model,
            target_imgs=sens_imgs,
            ui_map=ui_map,
            grouped=grouped,
            img_root=img_root,
            ckpt_dir=base / "data/interim/dg_1920_ckpts",
            vp_w=1920,
            vp_h=1200,
            tag="dg1920",
            device=device,
            use_bf16=use_bf16,
            chunk_size=100,
        )
        m_sens = elem_960.merge(
            elem_1920,
            on=["image_name", "element_id"],
            suffixes=("_960", "_1920"),
        )
        r_mean = float(m_sens["deep_saliency_mean_960"].corr(m_sens["deep_saliency_mean_1920"]))
        rho_mean = float(m_sens["deep_saliency_mean_960"].corr(m_sens["deep_saliency_mean_1920"], method="spearman"))
        r_log = float(m_sens["deep_saliency_log_mean_960"].corr(m_sens["deep_saliency_log_mean_1920"]))
        rho_log = float(m_sens["deep_saliency_log_mean_960"].corr(m_sens["deep_saliency_log_mean_1920"], method="spearman"))

        sens_status.update(
            {
                "succeeded": True,
                "precision": "bf16_autocast",
                "peak_vram_gb": float(peak_gb),
                "n_images": int(len(sens_imgs)),
                "n_elements": int(len(m_sens)),
                "corr_mean_pearson_r": r_mean,
                "corr_mean_spearman_rho": rho_mean,
                "corr_log_pearson_r": r_log,
                "corr_log_spearman_rho": rho_log,
            }
        )
        m_sens.to_parquet(base / "data/interim/ueyes_element_deepgaze_1920_sens.parquet", index=False)
        print("[DeepGaze GPU] 960×600 vs 1920×1200 敏感性:", json.dumps(sens_status, indent=2))
    except Exception as exc:
        sens_status.update({"succeeded": False, "error": str(exc)})
        print(f"[DeepGaze GPU] 1920×1200 敏感性遇到异常（记录原因）: {exc}")

    summary = {
        "primary_960x600": {
            "n_images": int(len(img_960)),
            "n_elements": int(len(elem_960)),
            "sha256_elem": _sha256(out_e960),
            "sha256_img": _sha256(out_i960),
            "bytes_elem": int(out_e960.stat().st_size),
            "bytes_img": int(out_i960.stat().st_size),
        },
        "sensitivity_1920x1200": sens_status,
    }
    out_json = base / "reports/T4r_deepgaze_gpu_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== T4-r DEEPGAZE GPU ALL DONE ===")


if __name__ == "__main__":
    main()
