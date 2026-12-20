"""T6 佐证分析：可解释机器学习（LightGBM + OOF SHAP / SHAP 交互 + LOGO）与 E2 扫描路径聚类。

严格遵循 `docs/PREREGISTRATION.md` (prereg-v1) §3.7 与 `AGENTS.md` 硬约束：
1. 外层 5 折交叉验证与内层 3 折调参均按 `image` 分组（硬断言训练/验证图像零重叠）；
2. 4 折按界面类型留一验证（LOGO），同样仅在训练集内部按图像分组调参；
3. SHAP 值与 SHAP 交互值严格在留出折（out-of-fold）上计算；
4. 所有随机过程固定种子，超参数网格来自 `configs/t6_lightgbm.yaml`。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import yaml
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    calinski_harabasz_score,
    davies_bouldin_score,
    log_loss,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

SLICE_ORDER = ("S1", "S2", "S3", "S4")
TYPE_ORDER = ("non_text", "text", "face")
UI_TYPE_ORDER = ("desktop", "mobile", "poster", "web")

SCANPATH_FEATURE_COLS = [
    "n_fix",
    "mean_fix_dur_sec",
    "entropy_2deg",
    "mean_sacc_deg",
    "total_scan_len_deg",
    "horiz_ratio",
    "downward_ratio",
    "mean_x_norm",
    "mean_y_norm",
    "std_x_norm",
    "std_y_norm",
    "first_dist_topleft",
    "prop_elements_fixated",
]


def load_lgbm_config(config_path: Path) -> dict[str, Any]:
    """读取预注册 LightGBM YAML 配置。"""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return dict(cfg)


def prepare_feature_frame(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """按固定类别顺序构建 LightGBM 输入特征矩阵（不含任何 ID 列）。

    类别特征编码为确定性整数编码（int32），同时在拟合时传给 LightGBM 的
    `categorical_feature`，既保留原生类别分裂，又确保 `shap.TreeExplainer.shap_interaction_values`
    数值转换完全兼容且达到机器精度。
    """
    all_cols = list(numeric_features) + list(categorical_features)
    X = df[all_cols].copy()
    for col in numeric_features:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype(np.float32)

    cat_orders = {
        "slice": list(SLICE_ORDER),
        "type": list(TYPE_ORDER),
        "ui_type": list(UI_TYPE_ORDER),
    }
    for col in categorical_features:
        if col in cat_orders:
            codes = pd.Categorical(X[col].astype(str), categories=cat_orders[col]).codes
            if np.any(codes < 0):
                raise ValueError(f"类别列 {col} 含未预注册水平。")
            X[col] = codes.astype(np.int32)
        else:
            X[col] = X[col].astype("category").cat.codes.astype(np.int32)
    return X, all_cols


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """计算二分类概率校准与排序指标。"""
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return {
        "n_rows": int(len(yt)),
        "n_events": int(yt.sum()),
        "event_rate": float(yt.mean()),
        "roc_auc": float(roc_auc_score(yt, yp)),
        "pr_auc": float(average_precision_score(yt, yp)),
        "log_loss": float(log_loss(yt, yp)),
        "brier": float(brier_score_loss(yt, yp)),
    }


def stratified_sample_indices(
    df: pd.DataFrame,
    n_total: int,
    strata_cols: list[str],
    rng: np.random.Generator,
) -> np.ndarray:
    """按指定分层列等比（有界）分层抽取行索引，用于 OOF SHAP 计算。"""
    n_rows = len(df)
    if n_total >= n_rows:
        return np.arange(n_rows, dtype=np.int64)
    if not strata_cols:
        return np.sort(rng.choice(n_rows, size=n_total, replace=False))

    keys = df[strata_cols[0]].astype(str)
    for col in strata_cols[1:]:
        keys = keys + "|" + df[col].astype(str)
    groups = keys.groupby(keys).indices
    picked: list[np.ndarray] = []
    # 先按比例分配每层样本数，保证总计约等于 n_total
    alloc: dict[str, int] = {}
    for g, idxs in groups.items():
        share = max(1, int(round(n_total * len(idxs) / n_rows)))
        alloc[str(g)] = min(len(idxs), share)
    for g, idxs in groups.items():
        k = alloc[str(g)]
        chosen = rng.choice(idxs, size=k, replace=False)
        picked.append(chosen)
    out = np.concatenate(picked)
    if len(out) > n_total:
        out = rng.choice(out, size=n_total, replace=False)
    return np.sort(out.astype(np.int64))


def _fit_inner_cv_and_select(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    categorical_features: list[str],
    param_grid: list[dict[str, Any]],
    fixed_params: dict[str, Any],
    n_inner_folds: int,
    seed: int,
) -> tuple[dict[str, Any], int, list[dict[str, Any]]]:
    """在训练折内部按图像分组执行内层 CV，选出最优超参数与平均最优迭代轮数。"""
    unique_groups = np.unique(groups_tr)
    actual_inner = min(n_inner_folds, len(unique_groups))
    if actual_inner < 2:
        raise ValueError("内层图像分组数不足 2，无法执行 GroupKFold。")
    inner_gkf = GroupKFold(n_splits=actual_inner)

    grid_records: list[dict[str, Any]] = []
    best_score = float("inf")
    best_cfg: dict[str, Any] = dict(param_grid[0])
    best_iters = int(fixed_params.get("n_estimators", 200))

    early_stop = int(fixed_params.get("early_stopping_rounds", 40))
    n_estimators = int(fixed_params.get("n_estimators", 800))
    base_fixed = {
        k: v
        for k, v in fixed_params.items()
        if k not in ("early_stopping_rounds", "n_estimators")
    }

    for g_idx, cand in enumerate(param_grid):
        fold_losses: list[float] = []
        fold_iters: list[int] = []
        for in_fold, (it_idx, iv_idx) in enumerate(inner_gkf.split(X_tr, y_tr, groups_tr)):
            # 硬断言：内层训练与验证图像零重叠
            tr_imgs = set(groups_tr[it_idx])
            va_imgs = set(groups_tr[iv_idx])
            assert len(tr_imgs & va_imgs) == 0, "Inner CV image leakage detected!"

            params = {
                **base_fixed,
                **cand,
                "n_estimators": n_estimators,
                "random_state": seed + 100 * g_idx + in_fold,
            }
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_tr.iloc[it_idx],
                y_tr[it_idx],
                eval_set=[(X_tr.iloc[iv_idx], y_tr[iv_idx])],
                categorical_feature=categorical_features,
                callbacks=[lgb.early_stopping(stopping_rounds=early_stop, verbose=False)],
            )
            preds = model.predict_proba(X_tr.iloc[iv_idx])[:, 1]
            fold_losses.append(float(log_loss(y_tr[iv_idx], np.clip(preds, 1e-7, 1.0 - 1e-7))))
            bi = int(model.best_iteration_ or n_estimators)
            fold_iters.append(max(10, bi))

        mean_loss = float(np.mean(fold_losses))
        mean_iter = max(10, int(round(float(np.mean(fold_iters)))))
        grid_records.append(
            {
                "grid_index": g_idx,
                "params": cand,
                "inner_mean_logloss": mean_loss,
                "inner_mean_best_iter": mean_iter,
            }
        )
        if mean_loss < best_score:
            best_score = mean_loss
            best_cfg = dict(cand)
            best_iters = mean_iter

    return best_cfg, best_iters, grid_records


def _fit_final_fold_model(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    categorical_features: list[str],
    best_cfg: dict[str, Any],
    best_iters: int,
    fixed_params: dict[str, Any],
    seed: int,
) -> lgb.LGBMClassifier:
    """用内层 CV 选定的超参数与迭代轮数在完整外层训练折上拟合最终模型（零验证集泄露）。"""
    base_fixed = {
        k: v
        for k, v in fixed_params.items()
        if k not in ("early_stopping_rounds", "n_estimators")
    }
    params = {
        **base_fixed,
        **best_cfg,
        "n_estimators": int(best_iters),
        "random_state": seed,
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(X_tr, y_tr, categorical_feature=categorical_features)
    return model


def _extract_positive_class_shap(raw_shap: Any) -> np.ndarray:
    """兼容不同 shap 版本对二分类 TreeExplainer 返回的数组形态。"""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        return arr[:, :, 1]
    return arr


def _extract_positive_class_shap_inter(raw_inter: Any) -> np.ndarray:
    """兼容不同 shap 版本对二分类 TreeExplainer shap_interaction_values 的返回形态。"""
    if isinstance(raw_inter, list):
        arr = np.asarray(raw_inter[-1], dtype=np.float64)
    else:
        arr = np.asarray(raw_inter, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[-1] == 2:
        return arr[:, :, :, 1]
    return arr


def summarize_shap_salience_clutter(
    eval_df: pd.DataFrame,
    shap_vals: np.ndarray,
    feature_names: list[str],
    inter_df: pd.DataFrame | None = None,
    inter_pair_total: np.ndarray | None = None,
) -> dict[str, Any]:
    """汇总 OOF SHAP 特征重要性、按拥挤分箱的 salience_z SHAP 斜率及 SHAP 交互统计。"""
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    imp_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    sal_idx = feature_names.index("salience_z")
    clut_idx = feature_names.index("clutter_z")
    sal_shap = shap_vals[:, sal_idx]
    clut_shap = shap_vals[:, clut_idx]
    sal_x = eval_df["salience_z"].to_numpy(dtype=np.float64)
    clut_x = eval_df["clutter_z"].to_numpy(dtype=np.float64)

    # 按拥挤分位箱（Q1..Q5）估计 SHAP(salience_z) 对 salience_z 的线性斜率（近似边际对数优势响应）
    q_edges = np.quantile(clut_x, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    # 去重边界防止小样本退化
    q_edges = np.unique(q_edges)
    bins_rows: list[dict[str, Any]] = []
    if len(q_edges) >= 3:
        bin_ids = np.clip(np.digitize(clut_x, q_edges[1:-1], right=True), 0, len(q_edges) - 2)
        for b in range(len(q_edges) - 1):
            mask = bin_ids == b
            if mask.sum() < 10:
                continue
            sx = sal_x[mask]
            sy = sal_shap[mask]
            var_sx = float(np.var(sx))
            slope = float(np.cov(sx, sy, ddof=0)[0, 1] / var_sx) if var_sx > 1e-12 else 0.0
            bins_rows.append(
                {
                    "clutter_bin": f"Q{b + 1}",
                    "clutter_min": float(q_edges[b]),
                    "clutter_max": float(q_edges[b + 1]),
                    "clutter_mean": float(np.mean(clut_x[mask])),
                    "n_rows": int(mask.sum()),
                    "salience_shap_slope": slope,
                    "salience_mean_abs_shap": float(np.mean(np.abs(sy))),
                }
            )

    # 同样按时间片（S1..S4）× 高低拥挤（clutter_z < 0 vs >= 0）分解 salience_z SHAP 斜率
    slice_clut_rows: list[dict[str, Any]] = []
    if "slice" in eval_df.columns:
        sl_arr = eval_df["slice"].astype(str).to_numpy()
        for sl in SLICE_ORDER:
            for grp_name, mask_c in (("low_clutter", clut_x < 0.0), ("high_clutter", clut_x >= 0.0)):
                m = (sl_arr == sl) & mask_c
                if m.sum() < 10:
                    continue
                sx = sal_x[m]
                sy = sal_shap[m]
                var_sx = float(np.var(sx))
                slope = float(np.cov(sx, sy, ddof=0)[0, 1] / var_sx) if var_sx > 1e-12 else 0.0
                slice_clut_rows.append(
                    {
                        "slice": sl,
                        "clutter_group": grp_name,
                        "n_rows": int(m.sum()),
                        "salience_shap_slope": slope,
                        "salience_mean_abs_shap": float(np.mean(np.abs(sy))),
                    }
                )

    # 整体交互拟合：SHAP(salience_z) ~ a + b1*salience_z + b2*clutter_z + b3*(salience_z*clutter_z)
    X_lin = np.column_stack([np.ones_like(sal_x), sal_x, clut_x, sal_x * clut_x])
    coef_ols, *_ = np.linalg.lstsq(X_lin, sal_shap, rcond=None)

    inter_summary: dict[str, Any] = {}
    if inter_df is not None and inter_pair_total is not None and len(inter_df) > 0:
        isx = inter_df["salience_z"].to_numpy(dtype=np.float64)
        icx = inter_df["clutter_z"].to_numpy(dtype=np.float64)
        prod = isx * icx
        var_p = float(np.var(prod))
        inter_slope_prod = (
            float(np.cov(prod, inter_pair_total, ddof=0)[0, 1] / var_p) if var_p > 1e-12 else 0.0
        )
        # 在高显著性元素（salience_z > +1）上，高拥挤 vs 低拥挤的交互 SHAP 差值
        hi_sal = isx > 1.0
        hi_sal_hi_clut = hi_sal & (icx > 0.5)
        hi_sal_lo_clut = hi_sal & (icx < -0.5)
        hi_sal_diff = (
            float(np.mean(inter_pair_total[hi_sal_hi_clut]) - np.mean(inter_pair_total[hi_sal_lo_clut]))
            if (hi_sal_hi_clut.sum() >= 5 and hi_sal_lo_clut.sum() >= 5)
            else float("nan")
        )
        inter_summary = {
            "n_rows": int(len(inter_df)),
            "mean_abs_total_interaction_2x": float(np.mean(np.abs(inter_pair_total))),
            "mean_abs_single_entry": float(np.mean(np.abs(inter_pair_total)) * 0.5),
            "mean_total_interaction": float(np.mean(inter_pair_total)),
            "slope_on_sal_x_clut_product": inter_slope_prod,
            "pearson_r_with_sal_x_clut": float(
                np.corrcoef(prod, inter_pair_total)[0, 1]
            )
            if (var_p > 1e-12 and np.std(inter_pair_total) > 1e-12)
            else 0.0,
            "high_sal_high_vs_low_clutter_diff": hi_sal_diff,
        }

    return {
        "n_shap_rows": int(len(eval_df)),
        "importance_table": imp_df.to_dict(orient="records"),
        "salience_shap_ols_on_sal_clut_inter": {
            "intercept": float(coef_ols[0]),
            "salience_z": float(coef_ols[1]),
            "clutter_z": float(coef_ols[2]),
            "salience_x_clutter": float(coef_ols[3]),
        },
        "clutter_mean_abs_shap": float(np.mean(np.abs(clut_shap))),
        "clutter_bins": bins_rows,
        "slice_by_clutter_group": slice_clut_rows,
        "shap_interaction_salience_clutter": inter_summary,
    }


def run_grouped_cv_lgbm_shap(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """执行外层按图像分组 5 折 CV + 内层按图像分组调参 + 留出折 SHAP 与 SHAP 交互。"""
    seed = int(cfg["seed"])
    n_outer = int(cfg["n_outer_folds"])
    n_inner = int(cfg["n_inner_folds"])
    group_col = str(cfg["group_col"])
    target_col = str(cfg["target_col"])
    num_feats = list(cfg["numeric_features"])
    cat_feats = list(cfg["categorical_features"])
    param_grid = list(cfg["param_grid"])
    fixed_params = dict(cfg["fixed_params"])
    shap_per_fold = int(cfg.get("shap_eval_per_fold", 10000))
    inter_per_fold = int(cfg.get("shap_interaction_per_fold", 4000))

    X, all_cols = prepare_feature_frame(df, num_feats, cat_feats)
    y = df[target_col].to_numpy(dtype=np.int32)
    groups = df[group_col].astype(str).to_numpy()
    rng = np.random.default_rng(seed)

    outer_gkf = GroupKFold(n_splits=n_outer)
    oof_preds = np.zeros(len(df), dtype=np.float64)
    fold_records: list[dict[str, Any]] = []

    shap_eval_frames: list[pd.DataFrame] = []
    shap_val_chunks: list[np.ndarray] = []
    inter_eval_frames: list[pd.DataFrame] = []
    inter_pair_chunks: list[np.ndarray] = []

    sal_idx = all_cols.index("salience_z")
    clut_idx = all_cols.index("clutter_z")

    for fold_i, (tr_idx, va_idx) in enumerate(outer_gkf.split(X, y, groups), start=1):
        # 硬断言：同一张图绝不同时出现在训练集和测试集
        tr_imgs = set(groups[tr_idx])
        va_imgs = set(groups[va_idx])
        assert len(tr_imgs & va_imgs) == 0, f"Outer fold {fold_i} image leakage!"

        X_tr, y_tr, g_tr = X.iloc[tr_idx], y[tr_idx], groups[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        best_cfg, best_iters, inner_log = _fit_inner_cv_and_select(
            X_tr=X_tr,
            y_tr=y_tr,
            groups_tr=g_tr,
            categorical_features=cat_feats,
            param_grid=param_grid,
            fixed_params=fixed_params,
            n_inner_folds=n_inner,
            seed=seed + fold_i * 1000,
        )
        model = _fit_final_fold_model(
            X_tr=X_tr,
            y_tr=y_tr,
            categorical_features=cat_feats,
            best_cfg=best_cfg,
            best_iters=best_iters,
            fixed_params=fixed_params,
            seed=seed + fold_i * 1000,
        )
        va_prob = model.predict_proba(X_va)[:, 1]
        oof_preds[va_idx] = va_prob
        m_fold = compute_binary_metrics(y_va, va_prob)
        fold_records.append(
            {
                "fold": fold_i,
                "n_train_images": len(tr_imgs),
                "n_val_images": len(va_imgs),
                "best_params": best_cfg,
                "best_iters": best_iters,
                "inner_cv_log": inner_log,
                **m_fold,
            }
        )

        # 留出折 TreeSHAP
        explainer = shap.TreeExplainer(model)
        va_meta = df.iloc[va_idx].reset_index(drop=True)
        strata = [c for c in ("slice", "ui_type") if c in va_meta.columns]
        s_loc = stratified_sample_indices(va_meta, shap_per_fold, strata, rng)
        X_va_s = X_va.iloc[s_loc]
        sv = _extract_positive_class_shap(explainer.shap_values(X_va_s))
        shap_eval_frames.append(va_meta.iloc[s_loc][["salience_z", "clutter_z", "slice", "ui_type"]].copy())
        shap_val_chunks.append(sv)

        # 留出折 TreeSHAP 精确交互矩阵（抽样）
        if inter_per_fold > 0:
            i_loc = stratified_sample_indices(va_meta, inter_per_fold, strata, rng)
            X_va_i = X_va.iloc[i_loc]
            si = _extract_positive_class_shap_inter(explainer.shap_interaction_values(X_va_i))
            # 总交互项 = I[sal, clut] + I[clut, sal]
            pair_tot = si[:, sal_idx, clut_idx] + si[:, clut_idx, sal_idx]
            inter_eval_frames.append(
                va_meta.iloc[i_loc][["salience_z", "clutter_z", "slice", "ui_type"]].copy()
            )
            inter_pair_chunks.append(pair_tot)

    overall_metrics = compute_binary_metrics(y, oof_preds)
    per_slice_metrics: dict[str, Any] = {}
    if "slice" in df.columns:
        sl_arr = df["slice"].astype(str).to_numpy()
        for sl in SLICE_ORDER:
            m = sl_arr == sl
            if m.sum() > 0:
                per_slice_metrics[sl] = compute_binary_metrics(y[m], oof_preds[m])

    all_shap_df = pd.concat(shap_eval_frames, ignore_index=True)
    all_shap_vals = np.vstack(shap_val_chunks)
    all_inter_df = pd.concat(inter_eval_frames, ignore_index=True) if inter_eval_frames else None
    all_inter_pair = np.concatenate(inter_pair_chunks) if inter_pair_chunks else None

    shap_summary = summarize_shap_salience_clutter(
        eval_df=all_shap_df,
        shap_vals=all_shap_vals,
        feature_names=all_cols,
        inter_df=all_inter_df,
        inter_pair_total=all_inter_pair,
    )
    return {
        "n_outer_folds": n_outer,
        "n_inner_folds": n_inner,
        "feature_names": all_cols,
        "overall_oof_metrics": overall_metrics,
        "per_slice_oof_metrics": per_slice_metrics,
        "folds": fold_records,
        "oof_shap": shap_summary,
    }


def run_logo_ui_type_lgbm_shap(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """按界面类型留一验证（LOGO：4 折），并计算留出界面类型上的 OOF SHAP 与交互。"""
    seed = int(cfg["seed"]) + 50000
    n_inner = int(cfg["n_inner_folds"])
    group_col = str(cfg["group_col"])
    target_col = str(cfg["target_col"])
    num_feats = list(cfg["numeric_features"])
    # LOGO 时不含 ui_type 特征（因为留出的界面类型在训练集中从未出现）
    cat_feats = [c for c in cfg["categorical_features"] if c != "ui_type"]
    param_grid = list(cfg["param_grid"])
    fixed_params = dict(cfg["fixed_params"])
    logo_shap_n = int(cfg.get("logo_shap_per_ui_type", 10000))
    logo_inter_n = int(cfg.get("shap_interaction_per_fold", 4000))

    X, all_cols = prepare_feature_frame(df, num_feats, cat_feats)
    y = df[target_col].to_numpy(dtype=np.int32)
    groups = df[group_col].astype(str).to_numpy()
    ui_arr = df["ui_type"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)

    sal_idx = all_cols.index("salience_z")
    clut_idx = all_cols.index("clutter_z")

    logo_records: list[dict[str, Any]] = []
    for u_i, held_ui in enumerate(UI_TYPE_ORDER, start=1):
        va_mask = ui_arr == held_ui
        tr_mask = ~va_mask
        if va_mask.sum() == 0 or tr_mask.sum() == 0:
            continue
        tr_idx = np.flatnonzero(tr_mask)
        va_idx = np.flatnonzero(va_mask)

        # 硬断言：留出界面类型与图像均零重叠
        assert held_ui not in set(ui_arr[tr_idx]), "LOGO ui_type leakage!"
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "LOGO image leakage!"

        best_cfg, best_iters, _ = _fit_inner_cv_and_select(
            X_tr=X.iloc[tr_idx],
            y_tr=y[tr_idx],
            groups_tr=groups[tr_idx],
            categorical_features=cat_feats,
            param_grid=param_grid,
            fixed_params=fixed_params,
            n_inner_folds=n_inner,
            seed=seed + u_i * 1000,
        )
        model = _fit_final_fold_model(
            X_tr=X.iloc[tr_idx],
            y_tr=y[tr_idx],
            categorical_features=cat_feats,
            best_cfg=best_cfg,
            best_iters=best_iters,
            fixed_params=fixed_params,
            seed=seed + u_i * 1000,
        )
        va_prob = model.predict_proba(X.iloc[va_idx])[:, 1]
        metrics = compute_binary_metrics(y[va_idx], va_prob)

        explainer = shap.TreeExplainer(model)
        va_meta = df.iloc[va_idx].reset_index(drop=True)
        strata = ["slice"] if "slice" in va_meta.columns else []
        s_loc = stratified_sample_indices(va_meta, logo_shap_n, strata, rng)
        sv = _extract_positive_class_shap(explainer.shap_values(X.iloc[va_idx].iloc[s_loc]))

        inter_df_u = None
        inter_pair_u = None
        if logo_inter_n > 0:
            i_loc = stratified_sample_indices(va_meta, logo_inter_n, strata, rng)
            si = _extract_positive_class_shap_inter(
                explainer.shap_interaction_values(X.iloc[va_idx].iloc[i_loc])
            )
            inter_pair_u = si[:, sal_idx, clut_idx] + si[:, clut_idx, sal_idx]
            inter_df_u = va_meta.iloc[i_loc][["salience_z", "clutter_z", "slice", "ui_type"]].copy()

        shap_u = summarize_shap_salience_clutter(
            eval_df=va_meta.iloc[s_loc][["salience_z", "clutter_z", "slice", "ui_type"]].copy(),
            shap_vals=sv,
            feature_names=all_cols,
            inter_df=inter_df_u,
            inter_pair_total=inter_pair_u,
        )
        logo_records.append(
            {
                "held_out_ui_type": held_ui,
                "n_val_images": int(len(set(groups[va_idx]))),
                "best_params": best_cfg,
                "best_iters": best_iters,
                **metrics,
                "salience_shap_ols_interaction": shap_u["salience_shap_ols_on_sal_clut_inter"][
                    "salience_x_clutter"
                ],
                "shap_interaction_slope": shap_u["shap_interaction_salience_clutter"].get(
                    "slope_on_sal_x_clut_product", float("nan")
                ),
                "shap_summary": shap_u,
            }
        )

    return {
        "feature_names": all_cols,
        "by_ui_type": logo_records,
    }


def run_e2_scanpath_clustering(
    scan_df: pd.DataFrame,
    seed: int = 42,
    k_range: tuple[int, ...] = (2, 3, 4, 5, 6),
    silhouette_sample_size: int = 6000,
) -> dict[str, Any]:
    """E2 探索性扫描路径聚类（K-Means，按 Silhouette 选优，检验聚类与界面类型/拥挤度的关联）。"""
    feat_cols = [c for c in SCANPATH_FEATURE_COLS if c in scan_df.columns]
    work = scan_df.dropna(subset=feat_cols).copy().reset_index(drop=True)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(work[feat_cols].to_numpy(dtype=np.float64))

    k_evals: list[dict[str, Any]] = []
    best_k = k_range[0]
    best_sil = -2.0
    best_labels: np.ndarray | None = None

    sample_n = min(silhouette_sample_size, len(work))
    for k in k_range:
        if k >= len(work):
            continue
        km = KMeans(n_clusters=k, n_init=20, random_state=seed)
        labels = km.fit_predict(X_std)
        sil = float(
            silhouette_score(
                X_std,
                labels,
                sample_size=sample_n if sample_n < len(work) else None,
                random_state=seed,
            )
        )
        ch = float(calinski_harabasz_score(X_std, labels))
        db = float(davies_bouldin_score(X_std, labels))
        k_evals.append(
            {
                "k": int(k),
                "silhouette": sil,
                "calinski_harabasz": ch,
                "davies_bouldin": db,
                "inertia": float(km.inertia_),
            }
        )
        if sil > best_sil:
            best_sil = sil
            best_k = int(k)
            best_labels = labels

    assert best_labels is not None
    work["cluster"] = best_labels.astype(int)

    # 聚类画像（均值 + 标准差 + 占比 + 拥挤度均值）
    profile_cols = [*feat_cols]
    if "clutter_z" in work.columns:
        profile_cols.append("clutter_z")
    prof = work.groupby("cluster")[profile_cols].mean().reset_index()
    counts = work["cluster"].value_counts().sort_index()
    prof["n_trials"] = prof["cluster"].map(counts).astype(int)
    prof["share"] = prof["n_trials"] / float(len(work))

    # 聚类 × ui_type 卡方与 Cramér's V
    ct_ui = pd.crosstab(work["ui_type"], work["cluster"])
    chi2_ui, p_ui, dof_ui, _ = chi2_contingency(ct_ui.to_numpy())
    n_tot = float(ct_ui.to_numpy().sum())
    min_dim_ui = max(1, min(ct_ui.shape) - 1)
    cramers_v_ui = float(np.sqrt(chi2_ui / (n_tot * min_dim_ui)))
    ui_share_df = (ct_ui.div(ct_ui.sum(axis=1), axis=0)).reset_index()

    # 聚类 × 拥挤四分位卡方与 Cramér's V
    clut_assoc: dict[str, Any] = {}
    if "clutter_z" in work.columns and work["clutter_z"].nunique() >= 4:
        work["clutter_quartile"] = pd.qcut(
            work["clutter_z"], q=4, labels=["Q1_low", "Q2", "Q3", "Q4_high"], duplicates="drop"
        )
        ct_c = pd.crosstab(work["clutter_quartile"], work["cluster"])
        chi2_c, p_c, dof_c, _ = chi2_contingency(ct_c.to_numpy())
        min_dim_c = max(1, min(ct_c.shape) - 1)
        cramers_v_c = float(np.sqrt(chi2_c / (float(ct_c.to_numpy().sum()) * min_dim_c)))
        clut_assoc = {
            "chi2": float(chi2_c),
            "dof": int(dof_c),
            "p_value": float(p_c),
            "cramers_v": cramers_v_c,
            "crosstab_counts": ct_c.reset_index().to_dict(orient="records"),
            "crosstab_row_shares": ct_c.div(ct_c.sum(axis=1), axis=0).reset_index().to_dict(orient="records"),
        }

    return {
        "n_trials_clustered": int(len(work)),
        "features_used": feat_cols,
        "k_selection": k_evals,
        "selected_k": best_k,
        "selected_silhouette": best_sil,
        "cluster_profiles": prof.to_dict(orient="records"),
        "ui_type_association": {
            "chi2": float(chi2_ui),
            "dof": int(dof_ui),
            "p_value": float(p_ui),
            "cramers_v": cramers_v_ui,
            "crosstab_counts": ct_ui.reset_index().to_dict(orient="records"),
            "crosstab_row_shares": ui_share_df.to_dict(orient="records"),
        },
        "clutter_quartile_association": clut_assoc,
    }


def save_lgbm_e2_outputs(
    cv_res: dict[str, Any],
    logo_res: dict[str, Any],
    e2_res: dict[str, Any],
    out_dir: Path,
    reports_dir: Path,
) -> dict[str, str]:
    """持久化 LightGBM + SHAP + LOGO + E2 聚类结果 JSON 与 CSV 汇总表。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "prereg_tag": "prereg-v1",
        "grouped_cv_5fold": cv_res,
        "logo_by_ui_type": logo_res,
        "e2_scanpath_clustering": e2_res,
    }
    p_json = out_dir / "t6_lgbm_shap_e2_summary.json"
    p_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1. 外层 5 折指标表
    cv_rows = [
        {
            "fold": str(f["fold"]),
            "n_val_images": f["n_val_images"],
            "n_rows": f["n_rows"],
            "roc_auc": f["roc_auc"],
            "pr_auc": f["pr_auc"],
            "log_loss": f["log_loss"],
            "brier": f["brier"],
            "best_iters": f["best_iters"],
        }
        for f in cv_res["folds"]
    ]
    cv_rows.append(
        {
            "fold": "OOF_ALL",
            "n_val_images": sum(f["n_val_images"] for f in cv_res["folds"]),
            "n_rows": cv_res["overall_oof_metrics"]["n_rows"],
            "roc_auc": cv_res["overall_oof_metrics"]["roc_auc"],
            "pr_auc": cv_res["overall_oof_metrics"]["pr_auc"],
            "log_loss": cv_res["overall_oof_metrics"]["log_loss"],
            "brier": cv_res["overall_oof_metrics"]["brier"],
            "best_iters": int(round(float(np.mean([f["best_iters"] for f in cv_res["folds"]])))),
        }
    )
    p_cv = reports_dir / "T6_lgbm_cv_metrics.csv"
    pd.DataFrame(cv_rows).to_csv(p_cv, index=False)

    # 2. LOGO 指标表
    logo_rows = [
        {
            "held_out_ui_type": r["held_out_ui_type"],
            "n_val_images": r["n_val_images"],
            "n_rows": r["n_rows"],
            "roc_auc": r["roc_auc"],
            "pr_auc": r["pr_auc"],
            "log_loss": r["log_loss"],
            "brier": r["brier"],
            "salience_shap_ols_interaction": r["salience_shap_ols_interaction"],
            "shap_interaction_slope": r["shap_interaction_slope"],
        }
        for r in logo_res["by_ui_type"]
    ]
    p_logo = reports_dir / "T6_lgbm_logo_metrics.csv"
    pd.DataFrame(logo_rows).to_csv(p_logo, index=False)

    # 3. OOF SHAP 重要性与拥挤分箱斜率表
    p_imp = reports_dir / "T6_shap_importance.csv"
    pd.DataFrame(cv_res["oof_shap"]["importance_table"]).to_csv(p_imp, index=False)

    p_bins = reports_dir / "T6_shap_salience_clutter_bins.csv"
    pd.DataFrame(cv_res["oof_shap"]["clutter_bins"]).to_csv(p_bins, index=False)

    p_sl_bins = reports_dir / "T6_shap_slice_clutter_groups.csv"
    pd.DataFrame(cv_res["oof_shap"]["slice_by_clutter_group"]).to_csv(p_sl_bins, index=False)

    # 4. E2 聚类表
    p_e2 = reports_dir / "T6_e2_scanpath_clusters.csv"
    pd.DataFrame(e2_res["cluster_profiles"]).to_csv(p_e2, index=False)

    p_e2_ui = reports_dir / "T6_e2_cluster_by_ui_type.csv"
    pd.DataFrame(e2_res["ui_type_association"]["crosstab_row_shares"]).to_csv(p_e2_ui, index=False)

    return {
        "summary_json": str(p_json),
        "cv_csv": str(p_cv),
        "logo_csv": str(p_logo),
        "shap_imp_csv": str(p_imp),
        "shap_bins_csv": str(p_bins),
        "e2_clusters_csv": str(p_e2),
        "e2_ui_csv": str(p_e2_ui),
    }
