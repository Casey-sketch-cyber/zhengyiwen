"""T1 自动化数据审计脚本：生成 UEyes 中间表、平移对齐检验、OCR 分割交叉核对与 20 张叠加图。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_ueyes import (  # noqa: E402
    build_ueyes_interim_tables,
    compute_box_nesting_and_overlap,
    compute_ocr_box_iou_audit,
    find_ueyes_root,
    run_shift_alignment_test,
)
from src.utils.repro import set_global_seed  # noqa: E402


def _nms_boxes(boxes: np.ndarray, iou_thr: float = 0.85) -> np.ndarray:
    """对冗余重叠框做简单面积优先非极大值抑制。"""
    if len(boxes) <= 1:
        return boxes
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-areas)
    keep: list[int] = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        iy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        ix2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        iy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou < iou_thr]
    return boxes[keep]


def detect_proxy_elements_and_ocr(
    image_path: Path,
    ocr_engine: Any,
    max_side_ocr: int = 1600,
    max_side_cv: int = 1200,
) -> dict[str, np.ndarray]:
    """当 UEyes 未随包提供 JSON 分割框时，运行 RapidOCR + OpenCV 组件代理检测用于对齐与分布审计。"""
    import cv2  # type: ignore[import-not-found]

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        empty = np.zeros((0, 4), dtype=np.float64)
        return {"ocr_text": empty, "cv_compo": empty, "cv_text_proxy": empty}

    h, w = img_bgr.shape[:2]
    scale_ocr = min(1.0, max_side_ocr / max(h, w))
    inp_ocr = (
        cv2.resize(img_bgr, (int(w * scale_ocr), int(h * scale_ocr)))
        if scale_ocr < 1.0
        else img_bgr
    )
    res, _ = ocr_engine(inp_ocr)
    ocr_boxes: list[list[float]] = []
    if res:
        for item in res:
            poly = np.asarray(
                item[0]
                if isinstance(item, (list, tuple)) and len(item) == 3 and isinstance(item[1], str)
                else item,
                dtype=np.float64,
            )
            if poly.ndim == 2 and poly.shape[1] == 2:
                x1, y1 = poly[:, 0].min() / scale_ocr, poly[:, 1].min() / scale_ocr
                x2, y2 = poly[:, 0].max() / scale_ocr, poly[:, 1].max() / scale_ocr
                if x2 > x1 + 1 and y2 > y1 + 1:
                    ocr_boxes.append([max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)])

    scale_cv = min(1.0, max_side_cv / max(h, w))
    small = (
        cv2.resize(img_bgr, (int(w * scale_cv), int(h * scale_cv)))
        if scale_cv < 1.0
        else img_bgr
    )
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    grad = cv2.convertScaleAbs(
        cv2.addWeighted(cv2.convertScaleAbs(grad_x), 0.5, cv2.convertScaleAbs(grad_y), 0.5, 0)
    )
    _, bin_edge = cv2.threshold(grad, 30, 255, cv2.THRESH_BINARY)

    closed = cv2.morphologyEx(
        bin_edge, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    compo_boxes: list[list[float]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw >= 12 and bh >= 12 and (bw * bh) / float(sw * sh) <= 0.90:
            compo_boxes.append([x / scale_cv, y / scale_cv, (x + bw) / scale_cv, (y + bh) / scale_cv])
    compo_arr = _nms_boxes(
        np.asarray(compo_boxes, dtype=np.float64) if compo_boxes else np.zeros((0, 4))
    )

    morph_txt = cv2.morphologyEx(
        bin_edge, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
    )
    cnts_t, _ = cv2.findContours(morph_txt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    txt_proxy = [
        [x / scale_cv, y / scale_cv, (x + bw) / scale_cv, (y + bh) / scale_cv]
        for cnt in cnts_t
        for x, y, bw, bh in [cv2.boundingRect(cnt)]
        if 8 <= bh <= int(sh * 0.12) and bw >= 12 and (bw / max(bh, 1)) >= 1.2
    ]

    return {
        "ocr_text": np.asarray(ocr_boxes, dtype=np.float64) if ocr_boxes else np.zeros((0, 4)),
        "cv_compo": compo_arr,
        "cv_text_proxy": np.asarray(txt_proxy, dtype=np.float64) if txt_proxy else np.zeros((0, 4)),
    }


def run_audit(
    raw_dir: Path,
    interim_dir: Path,
    overlay_dir: Path,
    summary_json: Path,
    sample_per_cat: int = 50,
    overlays_per_cat: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """执行完整 T1 数据审计流程并输出 JSON 汇总与叠加验证图。"""
    import cv2  # type: ignore[import-not-found]
    from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

    set_global_seed(seed)
    ueyes_root = find_ueyes_root(raw_dir)
    if not (interim_dir / "ueyes_fixations.parquet").exists():
        build_ueyes_interim_tables(raw_dir, interim_dir)

    meta = pd.read_parquet(interim_dir / "ueyes_images.parquet")
    fix_df = pd.read_parquet(interim_dir / "ueyes_fixations.parquet")

    rng = np.random.default_rng(seed)
    sampled_parts: list[pd.DataFrame] = []
    overlay_names: set[str] = set()
    for cat in sorted(meta["category"].unique()):
        sub = meta[meta["category"] == cat].sort_values("image_name").reset_index(drop=True)
        k = min(sample_per_cat, len(sub))
        chosen = sub.iloc[sorted(rng.choice(len(sub), size=k, replace=False))]
        sampled_parts.append(chosen)
        overlay_names.update(chosen["image_name"].iloc[:overlays_per_cat].tolist())

    sample_meta = pd.concat(sampled_parts, ignore_index=True)
    fix_by_img = {
        k: g for k, g in fix_df[fix_df["image_name"].isin(set(sample_meta["image_name"]))].groupby("image_name")
    }
    ocr_engine = RapidOCR(use_det=True, use_cls=False, use_rec=False)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    align_pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    elem_stats: dict[str, list[pd.DataFrame]] = defaultdict(list)
    ocr_rows: list[dict[str, Any]] = []

    for row in sample_meta.itertuples(index=False):
        name = str(row.image_name)
        cat = str(row.category)
        w, h = int(row.width), int(row.height)
        img_path = ueyes_root / "images" / name
        det = detect_proxy_elements_and_ocr(img_path, ocr_engine)
        all_boxes = (
            np.vstack([b for b in (det["ocr_text"], det["cv_compo"]) if len(b) > 0])
            if (len(det["ocr_text"]) + len(det["cv_compo"])) > 0
            else np.zeros((0, 4), dtype=np.float64)
        )
        elem_stats[cat].append(compute_box_nesting_and_overlap(all_boxes, w, h))

        aud = compute_ocr_box_iou_audit(det["cv_text_proxy"], det["ocr_text"])
        aud["image_name"] = name
        aud["category"] = cat
        ocr_rows.append(aud)

        compact_parts = [det["ocr_text"]] if len(det["ocr_text"]) > 0 else []
        if len(det["cv_compo"]) > 0:
            c_ar = (
                (det["cv_compo"][:, 2] - det["cv_compo"][:, 0])
                * (det["cv_compo"][:, 3] - det["cv_compo"][:, 1])
            ) / float(w * h)
            small_c = det["cv_compo"][(c_ar >= 0.0005) & (c_ar <= 0.12)]
            if len(small_c) > 0:
                compact_parts.append(small_c)
        compact = np.vstack(compact_parts) if compact_parts else np.zeros((0, 4))

        g = fix_by_img.get(name)
        if g is not None and len(compact) > 0:
            gf = g[(g["onset_sec"] >= 0.08) & g["fpog_in_bounds"]]
            if len(gf) > 0:
                align_pairs["fpog_letterbox"].append(
                    (gf[["fpogx_px", "fpogy_px"]].to_numpy(dtype=np.float64), compact)
                )
                align_pairs["fpog_naive"].append(
                    (
                        np.column_stack(
                            [gf["fpogx_norm"].to_numpy() * w, gf["fpogy_norm"].to_numpy() * h]
                        ),
                        compact,
                    )
                )

        if name in overlay_names:
            img_rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            fig, ax = plt.subplots(figsize=(8, 8 * h / max(w, 1)), dpi=110)
            ax.imshow(img_rgb)
            for bx in det["cv_compo"]:
                if (bx[2] - bx[0]) * (bx[3] - bx[1]) / float(w * h) <= 0.40:
                    ax.add_patch(
                        patches.Rectangle(
                            (bx[0], bx[1]),
                            bx[2] - bx[0],
                            bx[3] - bx[1],
                            linewidth=0.8,
                            edgecolor="#1f77b4",
                            facecolor="none",
                            alpha=0.6,
                        )
                    )
            for bx in det["ocr_text"]:
                ax.add_patch(
                    patches.Rectangle(
                        (bx[0], bx[1]),
                        bx[2] - bx[0],
                        bx[3] - bx[1],
                        linewidth=1.0,
                        edgecolor="#2ca02c",
                        facecolor="none",
                        alpha=0.85,
                    )
                )
            if g is not None:
                g_in = g[g["fpog_in_bounds"]]
                g_act = g_in[g_in["onset_sec"] >= 0.08]
                g_pass = g_in[g_in["onset_sec"] < 0.08]
                if len(g_act) > 0:
                    ax.scatter(
                        g_act["fpogx_px"],
                        g_act["fpogy_px"],
                        s=np.clip(g_act["duration_sec"].fillna(0.2).to_numpy() * 80, 12, 70),
                        c="#d62728",
                        alpha=0.65,
                        edgecolors="white",
                        linewidths=0.4,
                    )
                if len(g_pass) > 0:
                    ax.scatter(
                        g_pass["fpogx_px"],
                        g_pass["fpogy_px"],
                        s=32,
                        facecolors="none",
                        edgecolors="#ffdf00",
                        linewidths=1.2,
                    )
            ax.set_title(f"{cat} | {name} ({w}x{h})", fontsize=9)
            ax.axis("off")
            fig.savefig(overlay_dir / f"{cat}_{Path(name).stem}.png", bbox_inches="tight", pad_inches=0.05)
            plt.close(fig)

    shift_summary = {
        mode: run_shift_alignment_test(pairs).to_dict(orient="records")
        for mode, pairs in align_pairs.items()
    }
    nesting_summary = {
        cat: {
            "n_elements_total": int(sum(len(d) for d in dfs)),
            "leaf_ratio": float(pd.concat(dfs)["is_leaf"].mean()) if dfs else 0.0,
            "overlap_ratio": float(pd.concat(dfs)["overlaps_any"].mean()) if dfs else 0.0,
            "depth_counts": dict(Counter(pd.concat(dfs)["nesting_depth"].tolist())) if dfs else {},
        }
        for cat, dfs in elem_stats.items()
    }
    payload = {
        "seed": seed,
        "sample_per_cat": sample_per_cat,
        "shift_alignment": shift_summary,
        "nesting_summary": nesting_summary,
        "ocr_audit_rows": ocr_rows,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    """命令行主入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ueyes"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--overlay-dir", type=Path, default=Path("reports/figures/T1_overlay"))
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/cache/t1_audit_summary.json"))
    parser.add_argument("--sample-per-cat", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_audit(
        raw_dir=args.raw_dir,
        interim_dir=args.interim_dir,
        overlay_dir=args.overlay_dir,
        summary_json=args.summary_json,
        sample_per_cat=args.sample_per_cat,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
