"""T6 LightGBM + OOF SHAP + LOGO 与 E2 扫描路径聚类单元测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.lgbm_shap import (
    SCANPATH_FEATURE_COLS,
    run_e2_scanpath_clustering,
    run_grouped_cv_lgbm_shap,
    run_logo_ui_type_lgbm_shap,
    save_lgbm_e2_outputs,
)


def _make_synthetic_risk_df(n_images: int = 24, rows_per_img: int = 32) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    ui_types = ["desktop", "mobile", "poster", "web"]
    slices = ["S1", "S2", "S3", "S4"]
    types = ["non_text", "text", "face"]

    rows = []
    for i in range(n_images):
        img = f"img_{i:03d}"
        ut = ui_types[i % 4]
        clut = float(rng.normal(0.0, 1.0))
        for r in range(rows_per_img):
            sal = float(rng.normal(0.0, 1.0))
            sl = slices[r % 4]
            tp = types[r % 3]
            # 植入明确的正显著性主效应与负稀释交互效应
            logit = -1.2 + 0.9 * sal - 0.5 * sal * clut + (0.4 if tp == "text" else 0.0)
            prob = 1.0 / (1.0 + np.exp(-logit))
            y = int(rng.random() < prob)
            rows.append(
                {
                    "image": img,
                    "first_fix": y,
                    "salience_z": sal,
                    "clutter_z": clut,
                    "size_log": float(rng.normal(0.0, 1.0)),
                    "x": float(rng.normal(0.0, 1.0)),
                    "y": float(rng.normal(0.0, 1.0)),
                    "reading_rank": float(rng.normal(0.0, 1.0)),
                    "font_z": float(rng.normal(0.0, 1.0)) if tp == "text" else 0.0,
                    "dist_to_start": float(rng.uniform(0.0, 1.0)),
                    "is_start_element": int(r == 0),
                    "slice_eff_duration": {"S1": 0.42, "S2": 0.5, "S3": 2.0, "S4": 4.0}[sl],
                    "slice": sl,
                    "type": tp,
                    "ui_type": ut,
                }
            )
    return pd.DataFrame(rows)


def _make_mini_cfg() -> dict:
    return {
        "seed": 42,
        "n_outer_folds": 3,
        "n_inner_folds": 2,
        "group_col": "image",
        "target_col": "first_fix",
        "numeric_features": [
            "salience_z",
            "clutter_z",
            "size_log",
            "x",
            "y",
            "reading_rank",
            "font_z",
            "dist_to_start",
            "is_start_element",
            "slice_eff_duration",
        ],
        "categorical_features": ["slice", "type", "ui_type"],
        "param_grid": [
            {"num_leaves": 7, "min_child_samples": 10, "learning_rate": 0.1},
            {"num_leaves": 15, "min_child_samples": 15, "learning_rate": 0.1},
        ],
        "fixed_params": {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "n_estimators": 40,
            "early_stopping_rounds": 10,
            "n_jobs": 2,
            "verbose": -1,
        },
        "shap_eval_per_fold": 120,
        "shap_interaction_per_fold": 80,
        "logo_shap_per_ui_type": 100,
    }


def test_grouped_cv_logo_and_shap_recover_interaction(tmp_path: Path) -> None:
    df = _make_synthetic_risk_df()
    cfg = _make_mini_cfg()

    cv_res = run_grouped_cv_lgbm_shap(df, cfg)
    assert cv_res["overall_oof_metrics"]["roc_auc"] > 0.65
    assert len(cv_res["folds"]) == 3
    # 植入的是负交互（稀释），OOF SHAP OLS 交互斜率应为负
    assert cv_res["oof_shap"]["salience_shap_ols_on_sal_clut_inter"]["salience_x_clutter"] < 0.0
    assert (
        cv_res["oof_shap"]["shap_interaction_salience_clutter"]["slope_on_sal_x_clut_product"]
        < 0.0
    )

    logo_res = run_logo_ui_type_lgbm_shap(df, cfg)
    assert len(logo_res["by_ui_type"]) == 4
    assert all(r["roc_auc"] > 0.55 for r in logo_res["by_ui_type"])

    # E2 合成扫描路径数据
    rng = np.random.default_rng(7)
    n_t = 160
    scan_data = {col: rng.normal(0.0, 1.0, size=n_t) for col in SCANPATH_FEATURE_COLS}
    scan_data["ui_type"] = np.repeat(["desktop", "mobile", "poster", "web"], n_t // 4)
    scan_data["clutter_z"] = rng.normal(0.0, 1.0, size=n_t)
    # 制造两簇分离信号
    scan_data["entropy_2deg"][:80] += 3.0
    scan_data["mean_sacc_deg"][:80] += 3.0
    scan_df = pd.DataFrame(scan_data)

    e2_res = run_e2_scanpath_clustering(scan_df, seed=42, k_range=(2, 3, 4))
    assert e2_res["selected_k"] in (2, 3, 4)
    assert e2_res["n_trials_clustered"] == n_t

    out_paths = save_lgbm_e2_outputs(
        cv_res, logo_res, e2_res, tmp_path / "out", tmp_path / "reports"
    )
    for p in out_paths.values():
        assert Path(p).exists()
