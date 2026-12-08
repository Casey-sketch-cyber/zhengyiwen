"""T3 语义角色公开基准（Rico-Semantics 与 WebUI）标签映射、分层抽样与评测工具模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROLES_7: tuple[str, ...] = (
    "heading_title",
    "body_text",
    "button_cta",
    "navigation",
    "input_control",
    "icon",
    "image_media",
)

ROLES_RICO_EVAL: tuple[str, ...] = (
    "text_content",
    "button_cta",
    "navigation",
    "input_control",
    "icon",
    "image_media",
)

ROLES_3_VLM: tuple[str, ...] = (
    "text",
    "interactive_control",
    "visual_media",
)

A3_COLLAPSE_MAP: dict[str, str] = {
    "heading_title": "text",
    "body_text": "text",
    "text_content": "text",
    "text": "text",
    "button_cta": "interactive_control",
    "navigation": "interactive_control",
    "input_control": "interactive_control",
    "interactive_control": "interactive_control",
    "icon": "visual_media",
    "image_media": "visual_media",
    "visual_media": "visual_media",
}


def load_t3_role_config(config_path: Path | None = None) -> dict[str, Any]:
    """加载 `configs/t3_semantic_roles.yaml` 语义角色与映射规则配置。"""
    path = config_path or (Path(__file__).resolve().parents[2] / "configs/t3_semantic_roles.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def map_rico_label_to_role(
    component_label: str | None,
    config: dict[str, Any] | None = None,
) -> str | None:
    """将 Rico-Semantics 的 25 类 `componentLabel` 映射为统一 7 类语义角色（容器类返回 None）。"""
    if not component_label:
        return None
    cfg = config or load_t3_role_config()
    mapping: dict[str, str | None] = cfg["rico_component_label_map"]
    return mapping.get(str(component_label).strip())


def collapse_role_for_rico_eval(
    role: str,
    config: dict[str, Any] | None = None,
) -> str:
    """将 7 类角色折叠为 Rico 评测口径（`heading_title` + `body_text` -> `text_content`）。"""
    cfg = config or load_t3_role_config()
    collapse: dict[str, str] = cfg["rico_eval_collapse"]
    return collapse.get(role, role)


def collapse_role_to_a3_3class(role: str) -> str:
    """将原 7 类或 Rico 6 类角色确定性折叠为冻结版 A3 三类（text / interactive_control / visual_media）。"""
    return A3_COLLAPSE_MAP.get(str(role).strip(), str(role).strip())


def map_webui_labels_to_role(
    labels: list[str] | tuple[str, ...] | None,
    area_ratio: float | None = None,
    config: dict[str, Any] | None = None,
) -> str | None:
    """按固定优先级规则将 WebUI 多标签无障碍角色列表映射为统一 7 类语义角色。

    小尺寸（`area_ratio < 0.0025`）且标为 `svg`/`img` 的元素细分为 `icon`，其余媒体归 `image_media`。
    """
    if not labels:
        return None
    cfg = config or load_t3_role_config()
    lbl_set = {str(x).strip() for x in labels if x}
    skip_only = set(cfg["webui_skip_only_labels"])
    if not lbl_set or lbl_set.issubset(skip_only):
        return None

    for rule in cfg["webui_priority_rules"]:
        target_role = str(rule["role"])
        if lbl_set & set(rule["any_of"]):
            if target_role == "image_media" and area_ratio is not None and area_ratio < 0.0025:
                if "svg" in lbl_set or "img" in lbl_set:
                    return "icon"
            return target_role
    return None


def stratified_sample_with_weights(
    df: pd.DataFrame,
    role_col: str,
    max_per_role: int = 400,
    seed: int = 42,
    clutter_tertile_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按语义类别（可选叠加拥挤三分位）固定种子分层抽样，并计算精确逆概率抽样权重 `w = N_stratum / n_stratum`。

    返回 `(sampled_df, weights_summary_df)`。
    """
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    weight_rows: list[dict[str, Any]] = []

    for role, grp in df.groupby(role_col, sort=True):
        n_pop = len(grp)
        if n_pop <= max_per_role:
            sub = grp.copy()
            sub["sampling_prob"] = 1.0
            sub["sample_weight"] = 1.0
            parts.append(sub)
            weight_rows.append(
                {
                    "role": str(role),
                    "population_n": int(n_pop),
                    "sampled_n": int(n_pop),
                    "sampling_prob": 1.0,
                    "sample_weight": 1.0,
                }
            )
            continue

        # 尽量保证低/中/高拥挤三分位均等覆盖（如提供 clutter_tertile_col）
        if clutter_tertile_col and clutter_tertile_col in grp.columns:
            tertile_counts = grp[clutter_tertile_col].value_counts()
            # 按总体各三分位比例分配样本数（无偏恢复总体分布），每层至少保留 1 条
            alloc: dict[str, int] = {}
            t_keys = sorted(tertile_counts.index.tolist())
            for k in t_keys:
                alloc[k] = max(1, int(np.floor(max_per_role * tertile_counts[k] / n_pop)))
            # 微调配额使总和严格等于 max_per_role
            while sum(alloc.values()) < max_per_role:
                for k in t_keys:
                    if sum(alloc.values()) >= max_per_role:
                        break
                    if alloc[k] < int(tertile_counts[k]):
                        alloc[k] += 1
            while sum(alloc.values()) > max_per_role:
                for k in reversed(t_keys):
                    if sum(alloc.values()) <= max_per_role:
                        break
                    if alloc[k] > 1:
                        alloc[k] -= 1
            sub_parts = []
            for k in t_keys:
                tg = grp[grp[clutter_tertile_col] == k]
                take_k = min(len(tg), alloc[k])
                idx = rng.choice(len(tg), size=take_k, replace=False)
                t_sub = tg.iloc[np.sort(idx)].copy()
                # 按类别内三分位精确记录联合逆概率权重，使类别内各三分位无偏
                p_tk = float(take_k / len(tg))
                t_sub["sampling_prob"] = p_tk
                t_sub["sample_weight"] = float(len(tg) / take_k)
                sub_parts.append(t_sub)
            sub = pd.concat(sub_parts, ignore_index=True)
            eff_prob = float(len(sub) / n_pop)
            parts.append(sub)
            weight_rows.append(
                {
                    "role": str(role),
                    "population_n": int(n_pop),
                    "sampled_n": int(len(sub)),
                    "sampling_prob": eff_prob,
                    "sample_weight": float(n_pop / len(sub)),
                }
            )
        else:
            idx = rng.choice(n_pop, size=max_per_role, replace=False)
            sub = grp.iloc[np.sort(idx)].copy()
            p_c = float(max_per_role / n_pop)
            sub["sampling_prob"] = p_c
            sub["sample_weight"] = float(n_pop / max_per_role)
            parts.append(sub)
            weight_rows.append(
                {
                    "role": str(role),
                    "population_n": int(n_pop),
                    "sampled_n": int(max_per_role),
                    "sampling_prob": p_c,
                    "sample_weight": float(n_pop / max_per_role),
                }
            )

    sampled = pd.concat(parts, ignore_index=True)
    return sampled, pd.DataFrame(weight_rows)


def compute_classification_metrics(
    y_true: list[str] | np.ndarray | pd.Series,
    y_pred: list[str] | np.ndarray | pd.Series,
    labels: tuple[str, ...] | list[str] | None = None,
    sample_weight: list[float] | np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    """计算准确率、Cohen's κ、macro-F1、每类 Precision/Recall/F1 与混淆矩阵（支持加权与未加权）。"""
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    if len(yt) != len(yp):
        raise ValueError("y_true 与 y_pred 长度必须一致。")
    n = len(yt)
    if sample_weight is None:
        w = np.ones(n, dtype=np.float64)
        is_weighted = False
    else:
        w = np.asarray(sample_weight, dtype=np.float64)
        if len(w) != n:
            raise ValueError("sample_weight 长度必须与 y_true 一致。")
        is_weighted = True

    if labels is None:
        uniq = sorted(set(yt.tolist()) | set(yp.tolist()))
    else:
        uniq = list(labels)
    idx_map = {lbl: i for i, lbl in enumerate(uniq)}
    k = len(uniq)
    cm = np.zeros((k, k), dtype=np.float64)
    n_valid = 0
    for t_val, p_val, w_val in zip(yt, yp, w, strict=True):
        if t_val in idx_map and p_val in idx_map:
            cm[idx_map[t_val], idx_map[p_val]] += float(w_val)
            n_valid += 1

    total = float(cm.sum())
    acc = float(np.trace(cm) / total) if total > 0 else 0.0

    # Cohen's kappa: (p_o - p_e) / (1 - p_e)
    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)
    p_e = float(np.dot(row_sum, col_sum) / (total * total)) if total > 0 else 0.0
    kappa = float((acc - p_e) / (1.0 - p_e)) if (1.0 - p_e) > 1e-12 else 1.0

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for i, lbl in enumerate(uniq):
        tp = float(cm[i, i])
        sup = float(row_sum[i])
        pred_cnt = float(col_sum[i])
        prec = tp / pred_cnt if pred_cnt > 0 else 0.0
        rec = tp / sup if sup > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "support": float(sup) if is_weighted else int(round(sup)),
            "predicted": float(pred_cnt) if is_weighted else int(round(pred_cnt)),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        }
        if sup > 0:
            f1s.append(f1)

    cm_out = cm.round(2).tolist() if is_weighted else cm.astype(np.int64).tolist()
    return {
        "n_samples": int(n),
        "n_valid_mapped": int(n_valid),
        "weighted": is_weighted,
        "total_weight": float(total),
        "accuracy": acc,
        "cohens_kappa": kappa,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "labels": uniq,
        "per_class": per_class,
        "confusion_matrix": cm_out,
    }


def compute_inter_model_agreement(
    pred_a: list[str] | np.ndarray | pd.Series,
    pred_b: list[str] | np.ndarray | pd.Series,
    labels: tuple[str, ...] | list[str] | None = None,
    sample_weight: list[float] | np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    """计算两套独立 VLM 预测之间的一致率、Cohen's κ 与交叉矩阵。"""
    m = compute_classification_metrics(
        pred_a, pred_b, labels=labels, sample_weight=sample_weight
    )
    return {
        "n_samples": m["n_samples"],
        "weighted": m["weighted"],
        "agreement_rate": m["accuracy"],
        "cohens_kappa": m["cohens_kappa"],
        "labels": m["labels"],
        "cross_tab": m["confusion_matrix"],
    }


def evaluate_by_clutter_tertiles(
    df: pd.DataFrame,
    true_col: str,
    pred_col: str,
    clutter_col: str = "clutter_z",
    image_col: str = "image_id",
    labels: tuple[str, ...] | list[str] | None = None,
    weight_col: str | None = None,
    tertile_col: str | None = None,
) -> dict[str, Any]:
    """按图像级拥挤度三分位分别报告语义标注准确率、Cohen's κ 与 macro-F1（检验高拥挤组无系统性误标）。"""
    work = df.copy()
    cutoffs: dict[str, float] = {}
    if tertile_col and tertile_col in work.columns:
        work["clutter_tertile"] = work[tertile_col].astype(str)
        img_clutter = work.groupby(image_col, sort=False)[clutter_col].first()
        q33, q67 = np.percentile(img_clutter.to_numpy(dtype=np.float64), [33.333333, 66.666667])
        cutoffs = {"q33": float(q33), "q67": float(q67)}
    else:
        img_clutter = work.groupby(image_col, sort=False)[clutter_col].first()
        q33, q67 = np.percentile(img_clutter.to_numpy(dtype=np.float64), [33.333333, 66.666667])
        cutoffs = {"q33": float(q33), "q67": float(q67)}

        def _bin(val: float) -> str:
            if val <= q33:
                return "low"
            if val <= q67:
                return "medium"
            return "high"

        tertile_map = {str(k): _bin(float(v)) for k, v in img_clutter.items()}
        work["clutter_tertile"] = work[image_col].astype(str).map(tertile_map)

    out: dict[str, Any] = {"cutoffs": cutoffs, "weighted": bool(weight_col), "tertiles": {}}
    for tname in ("low", "medium", "high"):
        sub = work[work["clutter_tertile"] == tname]
        sw = sub[weight_col] if (weight_col and weight_col in sub.columns) else None
        m = compute_classification_metrics(
            sub[true_col], sub[pred_col], labels=labels, sample_weight=sw
        )
        out["tertiles"][tname] = {
            "n_images": int(sub[image_col].nunique()),
            "n_samples": m["n_samples"],
            "accuracy": m["accuracy"],
            "cohens_kappa": m["cohens_kappa"],
            "macro_f1": m["macro_f1"],
        }
    out["high_minus_low_accuracy"] = float(
        out["tertiles"]["high"]["accuracy"] - out["tertiles"]["low"]["accuracy"]
    )
    out["high_minus_low_kappa"] = float(
        out["tertiles"]["high"]["cohens_kappa"] - out["tertiles"]["low"]["cohens_kappa"]
    )
    return out
