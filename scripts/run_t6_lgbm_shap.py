"""T6 可解释机器学习（LightGBM + OOF SHAP + LOGO）与 E2 扫描路径聚类入口脚本。"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.lgbm_shap import (  # noqa: E402
    load_lgbm_config,
    run_e2_scanpath_clustering,
    run_grouped_cv_lgbm_shap,
    run_logo_ui_type_lgbm_shap,
    save_lgbm_e2_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 T6 LightGBM + SHAP + LOGO 与 E2 扫描路径聚类")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "t6_lightgbm.yaml",
        help="预注册 LightGBM 配置文件路径",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data" / "processed",
        help="分析表 Parquet 所在目录",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "t6",
        help="JSON 与环境清单输出目录",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=ROOT / "reports",
        help="CSV 汇总表输出目录",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="覆盖配置中的 LightGBM 线程数",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    cfg = load_lgbm_config(args.config)
    if args.n_jobs is not None:
        cfg["fixed_params"]["n_jobs"] = int(args.n_jobs)

    risk_path = args.data_dir / "analysis_table.parquet"
    scan_path = args.data_dir / "t6_scanpath_features.parquet"

    print(f"[T6-ML] Loading {risk_path} ...", flush=True)
    needed_cols = list(
        dict.fromkeys(
            [cfg["group_col"], cfg["target_col"], "ui_type", "slice"]
            + list(cfg["numeric_features"])
            + list(cfg["categorical_features"])
        )
    )
    df = pd.read_parquet(risk_path, columns=needed_cols)
    print(f"[T6-ML] Loaded {len(df):,} rows, {df['image'].nunique()} images", flush=True)

    print("[T6-ML] 1/3 Running 5-fold image-grouped CV + inner tuning + OOF SHAP ...", flush=True)
    t1 = time.time()
    cv_res = run_grouped_cv_lgbm_shap(df, cfg)
    ov = cv_res["overall_oof_metrics"]
    sh = cv_res["oof_shap"]
    print(
        f"  5-fold OOF done in {time.time() - t1:.1f}s | "
        f"ROC-AUC={ov['roc_auc']:.4f}, PR-AUC={ov['pr_auc']:.4f}, LogLoss={ov['log_loss']:.4f}, "
        f"SHAP_OLS_inter={sh['salience_shap_ols_on_sal_clut_inter']['salience_x_clutter']:+.5f}, "
        f"SHAP_inter_slope={sh['shap_interaction_salience_clutter'].get('slope_on_sal_x_clut_product', float('nan')):+.5f}",
        flush=True,
    )

    print("[T6-ML] 2/3 Running 4-fold Leave-One-UI-Type-Out (LOGO) + OOF SHAP ...", flush=True)
    t2 = time.time()
    logo_res = run_logo_ui_type_lgbm_shap(df, cfg)
    for r in logo_res["by_ui_type"]:
        print(
            f"  LOGO held_out={r['held_out_ui_type']:7s} | ROC-AUC={r['roc_auc']:.4f}, "
            f"PR-AUC={r['pr_auc']:.4f}, SHAP_OLS_inter={r['salience_shap_ols_interaction']:+.5f}, "
            f"SHAP_inter_slope={r['shap_interaction_slope']:+.5f}",
            flush=True,
        )
    print(f"  LOGO done in {time.time() - t2:.1f}s", flush=True)

    print(f"[T6-ML] 3/3 Running E2 scanpath clustering on {scan_path} ...", flush=True)
    t3 = time.time()
    scan_df = pd.read_parquet(scan_path)
    e2_res = run_e2_scanpath_clustering(scan_df, seed=int(cfg["seed"]))
    print(
        f"  E2 done in {time.time() - t3:.1f}s | selected_k={e2_res['selected_k']}, "
        f"sil={e2_res['selected_silhouette']:.4f}, "
        f"UI_V={e2_res['ui_type_association']['cramers_v']:.4f} (p={e2_res['ui_type_association']['p_value']:.3g})",
        flush=True,
    )

    paths = save_lgbm_e2_outputs(cv_res, logo_res, e2_res, args.out_dir, args.reports_dir)

    # 持久化 Python 包版本（PREREGISTRATION §4 要求）
    freeze_path = args.out_dir / "python_pip_freeze.txt"
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=False,
    )
    freeze_path.write_text(
        f"# Python {sys.version}\n{proc.stdout}",
        encoding="utf-8",
    )
    print(f"[T6-ML] ALL DONE in {time.time() - t0:.1f}s -> {paths['summary_json']}", flush=True)


if __name__ == "__main__":
    main()
