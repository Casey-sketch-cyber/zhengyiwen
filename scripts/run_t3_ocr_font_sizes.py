"""T3 UEyes 全量元素（103,959 条 / 68,572 条文字）OCR 字号估计与汇总导出脚本。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotation.vlm_annotator import estimate_ocr_font_sizes  # noqa: E402


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制校验和。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    el_path = ROOT / "data/interim/ueyes_elements.parquet"
    out_path = ROOT / "data/interim/ueyes_ocr_font_sizes.parquet"
    summary_csv = ROOT / "reports/T3_ocr_font_size_summary.csv"
    manifest_path = ROOT / "outputs/manifest/t3_ocr_checksums.json"

    el = pd.read_parquet(el_path)
    font_df = estimate_ocr_font_sizes(el, screen_w=1920.0, screen_h=1200.0, px_per_deg=39.4)
    out = pd.concat(
        [el[["image_name", "category", "element_id", "element_type"]], font_df],
        axis=1,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    # 按全量与 4 类界面导出文字字号分布统计
    rows = []
    text_only = out[out["has_font_size"]].copy()
    for grp_name, sub in [("overall", text_only)] + [
        (str(k), g) for k, g in text_only.groupby("category", sort=True)
    ]:
        arr = sub["font_size_screen_px"].to_numpy(dtype=np.float64)
        arr_deg = sub["font_size_deg"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "group": grp_name,
                "n_text_elements": int(len(sub)),
                "mean_screen_px": round(float(np.mean(arr)), 2),
                "sd_screen_px": round(float(np.std(arr, ddof=0)), 2),
                "p05_screen_px": round(float(np.percentile(arr, 5)), 2),
                "p25_screen_px": round(float(np.percentile(arr, 25)), 2),
                "median_screen_px": round(float(np.percentile(arr, 50)), 2),
                "p75_screen_px": round(float(np.percentile(arr, 75)), 2),
                "p95_screen_px": round(float(np.percentile(arr, 95)), 2),
                "median_deg": round(float(np.percentile(arr_deg, 50)), 3),
                "mean_font_size_log": round(float(sub["font_size_log"].mean()), 4),
            }
        )
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(summary_csv, index=False)

    manifest = {
        "ueyes_ocr_font_sizes.parquet": {
            "rows": int(len(out)),
            "n_text_elements": int(len(text_only)),
            "bytes": int(out_path.stat().st_size),
            "sha256": sha256_file(out_path),
        }
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
