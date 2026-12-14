"""T3 B1 冻结 7 类提示词 + 确定性 7→3 折叠在全新 Rico `train` 留出集（真值框 + 主管线 A 检测框）的验收评测与出图脚本。

严格执行 `docs/reviews/discussion-t3-semantic-taxonomy.md` 第 3–4 轮达成一致的 5 条规则：
1. 主模型 `Qwen/Qwen3-VL-8B-Instruct` 与次模型 `OpenGVLab/InternVL3-8B-hf` 均使用 `main` 提交 `8ec9f60`
   冻结的 7 类提示词输出 `pred_role`，经确定性映射 `collapse_role_to_a3_3class` 折叠为 A3 三类 `pred_role_a3`；
2. 仅对主模型在真值框口径上执行关口硬门槛核验：未加权 κ >= 0.70、加权 κ >= 0.70、三类未加权 F1 >= 0.75；
3. 同步评估主管线 A 检测框口径（IoU >= 0.5 匹配真值），计算 `Δκ_weighted = κ_w(det) - κ_w(gt)`，
   核验降幅是否超过 0.10（触发回讨论阈值）；
4. 报告拥挤三分位稳定性、双模型跨架构一致率、400 样本重复推理稳定性与原始 7 类锚点行为；
5. 导出 JSON 摘要、3 张 CSV 汇总表、SHA-256 清单与 4 联诊断图。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotation.benchmark_prep import (  # noqa: E402
    ROLES_3_VLM,
    ROLES_7,
    collapse_role_for_rico_eval,
    collapse_role_to_a3_3class,
    compute_classification_metrics,
    compute_inter_model_agreement,
    load_t3_role_config,
)

ROLE_SHORT = {
    "text": "Text",
    "interactive_control": "Interactive\nControl",
    "visual_media": "Visual\nMedia",
}


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制校验和。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collapse_preds_to_a3(df: pd.DataFrame) -> pd.DataFrame:
    """为 7 类原始预测表确定性追加 `pred_role_a3` 列（保留原始 7 类 `pred_role`）。"""
    out = df.copy()
    raw_preds = out["pred_role"].astype(str)
    collapsed = []
    for r in raw_preds:
        if r in ROLES_3_VLM:
            collapsed.append(r)
        elif r in ROLES_7:
            collapsed.append(collapse_role_to_a3_3class(r))
        else:
            collapsed.append("parse_error")
    out["pred_role_a3"] = collapsed
    return out


def _eval_pair(
    df: pd.DataFrame,
    true_col: str = "role_a3",
    pred_col: str = "pred_role_a3",
    weight_col: str = "sample_weight",
    labels: tuple[str, ...] = ROLES_3_VLM,
) -> dict[str, Any]:
    """同时计算未加权与逆概率加权全套分类指标。"""
    y_true = df[true_col].astype(str)
    y_pred = df[pred_col].astype(str)
    unw = compute_classification_metrics(y_true, y_pred, labels=labels)
    w = compute_classification_metrics(
        y_true, y_pred, labels=labels, sample_weight=df[weight_col]
    )
    parse_err = int((y_pred == "parse_error").sum())
    return {
        "n_elements": int(len(df)),
        "n_images": int(df["image_id"].nunique()) if "image_id" in df.columns else 0,
        "parse_error_count": parse_err,
        "parse_error_rate": float(parse_err / max(1, len(df))),
        "pred_7class_counts": df["pred_role"].astype(str).value_counts().to_dict(),
        "pred_a3_counts": y_pred.value_counts().to_dict(),
        "unweighted": unw,
        "weighted": w,
    }


def _eval_clutter_tertiles(
    df: pd.DataFrame,
    dataset_name: str,
    model_name: str,
    true_col: str = "role_a3",
    pred_col: str = "pred_role_a3",
    labels: tuple[str, ...] = ROLES_3_VLM,
) -> list[dict[str, Any]]:
    """按整图原版 Rosenholtz FC 拥挤三分位分层评估分类稳定性。"""
    rows: list[dict[str, Any]] = []
    for tertile in ("low", "medium", "high"):
        sub = df[df["clutter_tertile"] == tertile]
        if len(sub) == 0:
            continue
        unw = compute_classification_metrics(sub[true_col], sub[pred_col], labels=labels)
        w = compute_classification_metrics(
            sub[true_col], sub[pred_col], labels=labels, sample_weight=sub["sample_weight"]
        )
        rows.append(
            {
                "dataset": dataset_name,
                "model": model_name,
                "clutter_tertile": tertile,
                "n_elements": int(len(sub)),
                "n_images": int(sub["image_id"].nunique()),
                "unweighted_acc": float(unw["accuracy"]),
                "unweighted_kappa": float(unw["cohens_kappa"]),
                "unweighted_macro_f1": float(unw["macro_f1"]),
                "weighted_acc": float(w["accuracy"]),
                "weighted_kappa": float(w["cohens_kappa"]),
                "weighted_macro_f1": float(w["macro_f1"]),
                "f1_text": float(unw["per_class"]["text"]["f1"]),
                "f1_interactive_control": float(unw["per_class"]["interactive_control"]["f1"]),
                "f1_visual_media": float(unw["per_class"]["visual_media"]["f1"]),
            }
        )
    return rows


def _eval_detbox_breakdown(df_det: pd.DataFrame) -> dict[str, Any]:
    """按检测器来源类型与匹配 IoU 区间剖析检测框口径误差特征。"""
    out: dict[str, Any] = {"by_det_element_type": {}, "by_match_iou_band": {}}
    if "det_element_type" in df_det.columns:
        for dtype, sub in df_det.groupby("det_element_type", sort=True):
            unw = compute_classification_metrics(
                sub["role_a3"], sub["pred_role_a3"], labels=ROLES_3_VLM
            )
            out["by_det_element_type"][str(dtype)] = {
                "n": int(len(sub)),
                "unweighted_acc": float(unw["accuracy"]),
                "unweighted_kappa": float(unw["cohens_kappa"]),
                "true_counts": sub["role_a3"].value_counts().to_dict(),
                "pred_counts": sub["pred_role_a3"].value_counts().to_dict(),
            }
    if "match_iou" in df_det.columns:
        bands = [
            ("iou_0.50_0.70", (df_det["match_iou"] >= 0.50) & (df_det["match_iou"] < 0.70)),
            ("iou_0.70_0.85", (df_det["match_iou"] >= 0.70) & (df_det["match_iou"] < 0.85)),
            ("iou_ge_0.85", df_det["match_iou"] >= 0.85),
        ]
        for label, mask in bands:
            sub = df_det[mask]
            if len(sub) == 0:
                continue
            unw = compute_classification_metrics(
                sub["role_a3"], sub["pred_role_a3"], labels=ROLES_3_VLM
            )
            w = compute_classification_metrics(
                sub["role_a3"],
                sub["pred_role_a3"],
                labels=ROLES_3_VLM,
                sample_weight=sub["sample_weight"],
            )
            out["by_match_iou_band"][label] = {
                "n": int(len(sub)),
                "unweighted_acc": float(unw["accuracy"]),
                "unweighted_kappa": float(unw["cohens_kappa"]),
                "weighted_kappa": float(w["cohens_kappa"]),
            }
    return out


def _plot_cm(ax: Any, cm: np.ndarray, title: str, xlabel: str, ylabel: str) -> Any:
    """在指定子图上绘制行归一化混淆矩阵（附百分比与样本数）。"""
    labels = list(ROLES_3_VLM)
    tick_lbls = [ROLE_SHORT[k] for k in labels]
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_norm[i, j]
            cnt = int(round(cm[i, j]))
            color = "white" if val > 0.55 else "#111111"
            ax.text(
                j,
                i,
                f"{val * 100:.1f}%\n(n={cnt})",
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
                color=color,
            )
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(tick_lbls)
    ax.set_yticklabels(tick_lbls)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return im


def _plot_diagnostics(
    summary: dict[str, Any],
    tertile_df: pd.DataFrame,
    out_png: Path,
) -> None:
    """绘制 4 联图：真值框混淆矩阵、检测框混淆矩阵、拥挤三分位稳定性、真值框 vs 检测框逐类 F1 与门槛。"""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.6), dpi=220)
    labels = list(ROLES_3_VLM)
    tick_lbls = [ROLE_SHORT[k] for k in labels]

    # Panel A: GT Box Confusion Matrix (Qwen3-VL-8B)
    gt_q = summary["rico_train_gt_box"]["qwen3_vl_8b"]
    cm_gt = np.asarray(gt_q["unweighted"]["confusion_matrix"], dtype=np.float64)
    im_a = _plot_cm(
        axes[0, 0],
        cm_gt,
        title=(
            f"(A) Rico Train Holdout GT Boxes (n={gt_q['n_elements']})\n"
            f"Qwen3-VL-8B 7->3 | Unw kappa={gt_q['unweighted']['cohens_kappa']:.3f}, "
            f"W kappa={gt_q['weighted']['cohens_kappa']:.3f}"
        ),
        xlabel="Predicted (Qwen3-VL-8B, Frozen 7->3)",
        ylabel="Ground Truth (Rico Train Holdout)",
    )
    fig.colorbar(im_a, ax=axes[0, 0], fraction=0.046, pad=0.04)

    # Panel B: Pipeline A Detected Box Confusion Matrix (Qwen3-VL-8B)
    det_q = summary["rico_train_det_box"]["qwen3_vl_8b"]
    cm_det = np.asarray(det_q["unweighted"]["confusion_matrix"], dtype=np.float64)
    dk_w = summary["detected_box_check"]["qwen3_vl_8b"]["delta_weighted_kappa_det_minus_gt"]
    im_b = _plot_cm(
        axes[0, 1],
        cm_det,
        title=(
            f"(B) Pipeline A Detected Boxes (IoU>=0.5, n={det_q['n_elements']})\n"
            f"Unw kappa={det_q['unweighted']['cohens_kappa']:.3f}, "
            f"W kappa={det_q['weighted']['cohens_kappa']:.3f} (Delta W={dk_w:+.3f})"
        ),
        xlabel="Predicted (Qwen3-VL-8B on Pipeline A Boxes)",
        ylabel="Matched Ground Truth Role",
    )
    fig.colorbar(im_b, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # Panel C: Clutter Tertile Stability (GT vs Det Boxes, Primary & Secondary)
    ax = axes[1, 0]
    t_order = ["low", "medium", "high"]
    x = np.arange(len(t_order))
    series = [
        ("rico_train_gt_box", "qwen3_vl_8b", "o-", "#1f77b4", "Qwen3-VL GT (Unw)"),
        ("rico_train_gt_box", "qwen3_vl_8b", "s--", "#6baed6", "Qwen3-VL GT (W)"),
        ("rico_train_det_box", "qwen3_vl_8b", "^-", "#2ca02c", "Qwen3-VL DetBox (W)"),
        ("rico_train_gt_box", "internvl3_8b", "d:", "#ff7f0e", "InternVL3 GT (W)"),
    ]
    for ds_key, m_key, fmt, col, lbl in series:
        sub = tertile_df[
            (tertile_df["dataset"] == ds_key) & (tertile_df["model"] == m_key)
        ].set_index("clutter_tertile")
        y_col = "unweighted_kappa" if "(Unw)" in lbl else "weighted_kappa"
        yv = [sub.loc[t, y_col] for t in t_order]
        ax.plot(x, yv, fmt, color=col, lw=2.1, ms=6.5, label=lbl)
        if lbl in ("Qwen3-VL GT (W)", "Qwen3-VL DetBox (W)"):
            for xi, v in zip(x, yv, strict=True):
                if "GT" in lbl:
                    off = (0, 8)
                else:
                    # 避开上方蓝色曲线与下方橘色曲线，确保 0 叠字
                    off = (0, -15) if xi == 0 else ((24, -4) if xi == 1 else (0, -14))
                ax.annotate(
                    f"{v:.3f}",
                    (xi, v),
                    textcoords="offset points",
                    xytext=off,
                    ha="center",
                    fontsize=8.2,
                    color=col,
                )
    ax.axhline(0.70, color="#d62728", ls=":", lw=1.4, label="Gate threshold (kappa = 0.70)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Low FC\nTertile", "Medium FC\nTertile", "High FC\nTertile"])
    ax.set_ylim(0.45, 0.92)
    ax.set_ylabel("Cohen's kappa")
    ax.set_title("(C) Clutter Tertile Stability (Original Rosenholtz FC)")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Per-Class F1 (GT vs DetBox, Primary & Secondary) vs 0.75 Gate
    ax = axes[1, 1]
    f1_gt_q = [gt_q["unweighted"]["per_class"][r]["f1"] for r in labels]
    f1_det_q = [det_q["unweighted"]["per_class"][r]["f1"] for r in labels]
    f1_gt_i = [
        summary["rico_train_gt_box"]["internvl3_8b"]["unweighted"]["per_class"][r]["f1"]
        for r in labels
    ]
    xr = np.arange(len(labels))
    w_bar = 0.25
    b1 = ax.bar(xr - w_bar, f1_gt_q, width=w_bar, color="#1f77b4", label="Qwen3-VL GT (Primary)")
    b2 = ax.bar(xr, f1_det_q, width=w_bar, color="#2ca02c", label="Qwen3-VL DetBox")
    b3 = ax.bar(xr + w_bar, f1_gt_i, width=w_bar, color="#ff7f0e", label="InternVL3 GT (Secondary)")
    ax.axhline(0.75, color="#d62728", ls="--", lw=1.5, label="Primary F1 gate (0.75)")
    for bars in (b1, b2, b3):
        for rect in bars:
            hv = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                hv + 0.01,
                f"{hv:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.1,
            )
    ax.set_xticks(xr)
    ax.set_xticklabels(tick_lbls)
    ax.set_ylim(0.50, 1.05)
    ax.set_ylabel("Unweighted F1 Score")
    agr = summary["rico_train_gt_box"]["dual_vlm_agreement"]["unweighted"]
    rep = summary["repeat_stability"]["a3_collapsed"]
    gate_str = "PASS" if summary["gate_checks"]["passed"] else "FAIL"
    ax.set_title(
        f"(D) Per-Class F1 & Reliability [Primary Gate: {gate_str}]\n"
        f"Dual-VLM agr={agr['agreement_rate']*100:.1f}% (kappa={agr['cohens_kappa']:.3f}) | "
        f"Rev-bs4={rep['det_reversed_bs4']['agreement_rate']*100:.1f}% | "
        f"Jitter={rep['scale_jitter_720_320']['agreement_rate']*100:.1f}%"
    )
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def evaluate_b1_predictions(
    preds_dir: Path,
    out_json: Path,
    reports_dir: Path,
    manifest_dir: Path,
    prompt_freeze_sha: str = "8ec9f60",
    protocol_freeze_sha: str = "7a94c8ffbea67ff4e998f9d26b1a719f2782aaa4",
) -> dict[str, Any]:
    """执行 B1 全套定量评测、校验和导出与诊断出图。"""
    cfg = load_t3_role_config()
    gate_cfg = cfg["acceptance_thresholds"]

    df_gt_q = collapse_preds_to_a3(pd.read_parquet(preds_dir / "b1_gt_qwen3_vl_8b.parquet"))
    df_gt_i = collapse_preds_to_a3(pd.read_parquet(preds_dir / "b1_gt_internvl3_8b.parquet"))
    df_det_q = collapse_preds_to_a3(pd.read_parquet(preds_dir / "b1_det_qwen3_vl_8b.parquet"))
    df_det_i = collapse_preds_to_a3(pd.read_parquet(preds_dir / "b1_det_internvl3_8b.parquet"))
    df_rep_det = collapse_preds_to_a3(pd.read_parquet(preds_dir / "b1_repeat_det_rev_400.parquet"))
    df_rep_jit = collapse_preds_to_a3(pd.read_parquet(preds_dir / "b1_repeat_jitter_400.parquet"))

    # 1. 真值框口径（主验收）
    gt_q = _eval_pair(df_gt_q)
    gt_i = _eval_pair(df_gt_i)
    gt_agr_unw = compute_inter_model_agreement(
        df_gt_q["pred_role_a3"], df_gt_i["pred_role_a3"], labels=ROLES_3_VLM
    )
    gt_agr_w = compute_inter_model_agreement(
        df_gt_q["pred_role_a3"],
        df_gt_i["pred_role_a3"],
        labels=ROLES_3_VLM,
        sample_weight=df_gt_q["sample_weight"],
    )
    gt_agr_7_unw = compute_inter_model_agreement(
        df_gt_q["pred_role"], df_gt_i["pred_role"], labels=ROLES_7
    )

    # 额外记录原始 Rico 6 类表现（供对比 PR #17）
    df_gt_q_6 = df_gt_q.copy()
    df_gt_q_6["pred_rico_6"] = df_gt_q_6["pred_role"].map(
        lambda r: collapse_role_for_rico_eval(str(r), cfg)
    )
    rico6_labels = tuple(sorted(df_gt_q_6["role_rico_eval"].astype(str).unique()))
    gt_q_rico6 = _eval_pair(
        df_gt_q_6, true_col="role_rico_eval", pred_col="pred_rico_6", labels=rico6_labels
    )

    # 2. 主管线 A 检测框口径（规则 3：只报告与触发讨论）
    det_q = _eval_pair(df_det_q)
    det_i = _eval_pair(df_det_i)
    det_agr_unw = compute_inter_model_agreement(
        df_det_q["pred_role_a3"], df_det_i["pred_role_a3"], labels=ROLES_3_VLM
    )
    det_agr_w = compute_inter_model_agreement(
        df_det_q["pred_role_a3"],
        df_det_i["pred_role_a3"],
        labels=ROLES_3_VLM,
        sample_weight=df_det_q["sample_weight"],
    )

    # 3. 主模型硬门槛核验（只对主模型在真值框口径上）
    min_k_unw = float(gate_cfg["min_cohens_kappa_unweighted"])
    min_k_w = float(gate_cfg["min_cohens_kappa_weighted"])
    min_cls_f1 = float(gate_cfg["min_all_class_unweighted_f1"])
    max_det_drop = float(gate_cfg["detected_box_check"]["max_weighted_kappa_drop_before_discussion"])

    per_cls_f1_unw = {r: float(gt_q["unweighted"]["per_class"][r]["f1"]) for r in ROLES_3_VLM}
    min_obs_f1 = min(per_cls_f1_unw.values())
    gate_passed = bool(
        gt_q["unweighted"]["cohens_kappa"] >= min_k_unw
        and gt_q["weighted"]["cohens_kappa"] >= min_k_w
        and min_obs_f1 >= min_cls_f1
    )
    gate_checks = {
        "primary_model_only_gate": True,
        "primary_model": "Qwen/Qwen3-VL-8B-Instruct",
        "unweighted_kappa_ge_0.70": bool(gt_q["unweighted"]["cohens_kappa"] >= min_k_unw),
        "weighted_kappa_ge_0.70": bool(gt_q["weighted"]["cohens_kappa"] >= min_k_w),
        "all_classes_unweighted_f1_ge_0.75": bool(min_obs_f1 >= min_cls_f1),
        "observed_unweighted_kappa": float(gt_q["unweighted"]["cohens_kappa"]),
        "observed_weighted_kappa": float(gt_q["weighted"]["cohens_kappa"]),
        "observed_per_class_unweighted_f1": per_cls_f1_unw,
        "min_observed_class_f1": float(min_obs_f1),
        "passed": gate_passed,
    }

    delta_q_unw = float(det_q["unweighted"]["cohens_kappa"] - gt_q["unweighted"]["cohens_kappa"])
    delta_q_w = float(det_q["weighted"]["cohens_kappa"] - gt_q["weighted"]["cohens_kappa"])
    delta_i_unw = float(det_i["unweighted"]["cohens_kappa"] - gt_i["unweighted"]["cohens_kappa"])
    delta_i_w = float(det_i["weighted"]["cohens_kappa"] - gt_i["weighted"]["cohens_kappa"])
    det_drop_q = float(gt_q["weighted"]["cohens_kappa"] - det_q["weighted"]["cohens_kappa"])
    triggered_det_discussion = bool(det_drop_q > max_det_drop)

    detected_box_check = {
        "max_allowed_weighted_kappa_drop": max_det_drop,
        "qwen3_vl_8b": {
            "gt_weighted_kappa": float(gt_q["weighted"]["cohens_kappa"]),
            "det_weighted_kappa": float(det_q["weighted"]["cohens_kappa"]),
            "delta_weighted_kappa_det_minus_gt": delta_q_w,
            "weighted_kappa_drop_gt_minus_det": det_drop_q,
            "delta_unweighted_kappa_det_minus_gt": delta_q_unw,
            "triggered_discussion": triggered_det_discussion,
            "breakdown": _eval_detbox_breakdown(df_det_q),
        },
        "internvl3_8b": {
            "gt_weighted_kappa": float(gt_i["weighted"]["cohens_kappa"]),
            "det_weighted_kappa": float(det_i["weighted"]["cohens_kappa"]),
            "delta_weighted_kappa_det_minus_gt": delta_i_w,
            "delta_unweighted_kappa_det_minus_gt": delta_i_unw,
            "breakdown": _eval_detbox_breakdown(df_det_i),
        },
    }

    # 4. 重复推理稳定性（400 个真值框分层元素，同步报 7→3 折叠与原始 7 类）
    df_gt_q_idx = df_gt_q.reset_index(drop=True)
    det_aligned = df_rep_det.sort_values("holdout_row_idx").reset_index(drop=True)
    jit_aligned = df_rep_jit.sort_values("holdout_row_idx").reset_index(drop=True)
    base_400 = df_gt_q_idx.iloc[det_aligned["holdout_row_idx"].to_numpy()].reset_index(drop=True)
    assert (base_400["image_id"].values == det_aligned["image_id"].values).all()
    assert (base_400["image_id"].values == jit_aligned["image_id"].values).all()

    rep_a3_det = compute_inter_model_agreement(
        base_400["pred_role_a3"], det_aligned["pred_role_a3"], labels=ROLES_3_VLM
    )
    rep_a3_jit = compute_inter_model_agreement(
        base_400["pred_role_a3"], jit_aligned["pred_role_a3"], labels=ROLES_3_VLM
    )
    rep_7_det = compute_inter_model_agreement(
        base_400["pred_role"], det_aligned["pred_role"], labels=ROLES_7
    )
    rep_7_jit = compute_inter_model_agreement(
        base_400["pred_role"], jit_aligned["pred_role"], labels=ROLES_7
    )
    rep_a3_det["mean_abs_conf_diff"] = float(
        np.mean(np.abs(base_400["pred_prob"].to_numpy() - det_aligned["pred_prob"].to_numpy()))
    )
    rep_a3_jit["mean_abs_conf_diff"] = float(
        np.mean(np.abs(base_400["pred_prob"].to_numpy() - jit_aligned["pred_prob"].to_numpy()))
    )

    # 5. 拥挤三分位稳定性
    tertile_rows: list[dict[str, Any]] = []
    tertile_rows.extend(_eval_clutter_tertiles(df_gt_q, "rico_train_gt_box", "qwen3_vl_8b"))
    tertile_rows.extend(_eval_clutter_tertiles(df_gt_i, "rico_train_gt_box", "internvl3_8b"))
    tertile_rows.extend(_eval_clutter_tertiles(df_det_q, "rico_train_det_box", "qwen3_vl_8b"))
    tertile_rows.extend(_eval_clutter_tertiles(df_det_i, "rico_train_det_box", "internvl3_8b"))
    tertile_df = pd.DataFrame(tertile_rows)

    summary: dict[str, Any] = {
        "protocol": "B1-frozen-7class-prompt-deterministic-7to3-collapse",
        "prompt_freeze_commit_sha": prompt_freeze_sha,
        "protocol_freeze_commit_sha": protocol_freeze_sha,
        "labels_a3": list(ROLES_3_VLM),
        "gate_checks": gate_checks,
        "detected_box_check": detected_box_check,
        "rico_train_gt_box": {
            "qwen3_vl_8b": gt_q,
            "internvl3_8b": gt_i,
            "qwen3_vl_8b_raw_rico6": gt_q_rico6,
            "dual_vlm_agreement": {
                "unweighted": gt_agr_unw,
                "weighted": gt_agr_w,
                "raw_7class_unweighted": gt_agr_7_unw,
            },
        },
        "rico_train_det_box": {
            "qwen3_vl_8b": det_q,
            "internvl3_8b": det_i,
            "dual_vlm_agreement": {"unweighted": det_agr_unw, "weighted": det_agr_w},
        },
        "repeat_stability": {
            "n_elements": int(len(base_400)),
            "a3_collapsed": {
                "det_reversed_bs4": rep_a3_det,
                "scale_jitter_720_320": rep_a3_jit,
            },
            "raw_7class": {
                "det_reversed_bs4": rep_7_det,
                "scale_jitter_720_320": rep_7_jit,
            },
        },
    }

    # 6. 写 JSON、CSV、SHA-256 与诊断图
    out_json.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    overall_rows = []
    for ds_key, model_key, res in (
        ("rico_train_gt_box_primary_gate", "qwen3_vl_8b", gt_q),
        ("rico_train_gt_box_secondary", "internvl3_8b", gt_i),
        ("rico_train_det_box_pipeline_a", "qwen3_vl_8b", det_q),
        ("rico_train_det_box_pipeline_a", "internvl3_8b", det_i),
    ):
        overall_rows.append(
            {
                "dataset": ds_key,
                "model": model_key,
                "n_images": res["n_images"],
                "n_elements": res["n_elements"],
                "parse_error_rate": res["parse_error_rate"],
                "unweighted_acc": res["unweighted"]["accuracy"],
                "unweighted_kappa": res["unweighted"]["cohens_kappa"],
                "unweighted_macro_f1": res["unweighted"]["macro_f1"],
                "weighted_acc": res["weighted"]["accuracy"],
                "weighted_kappa": res["weighted"]["cohens_kappa"],
                "weighted_macro_f1": res["weighted"]["macro_f1"],
            }
        )
    pd.DataFrame(overall_rows).to_csv(reports_dir / "T3_b1_holdout_overall.csv", index=False)

    pc_rows = []
    for ds_key, model_key, res in (
        ("rico_train_gt_box_primary_gate", "qwen3_vl_8b", gt_q),
        ("rico_train_gt_box_secondary", "internvl3_8b", gt_i),
        ("rico_train_det_box_pipeline_a", "qwen3_vl_8b", det_q),
        ("rico_train_det_box_pipeline_a", "internvl3_8b", det_i),
    ):
        for role in ROLES_3_VLM:
            pu = res["unweighted"]["per_class"][role]
            pw = res["weighted"]["per_class"][role]
            pc_rows.append(
                {
                    "dataset": ds_key,
                    "model": model_key,
                    "role_a3": role,
                    "unw_support": pu["support"],
                    "unw_predicted": pu["predicted"],
                    "unw_precision": pu["precision"],
                    "unw_recall": pu["recall"],
                    "unw_f1": pu["f1"],
                    "w_support": pw["support"],
                    "w_precision": pw["precision"],
                    "w_recall": pw["recall"],
                    "w_f1": pw["f1"],
                }
            )
    pd.DataFrame(pc_rows).to_csv(reports_dir / "T3_b1_holdout_per_class.csv", index=False)
    tertile_df.to_csv(reports_dir / "T3_b1_holdout_clutter_tertiles.csv", index=False)

    cksums: dict[str, Any] = {}
    for p in sorted(preds_dir.glob("*.parquet")):
        cksums[p.name] = {
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "rows": int(len(pd.read_parquet(p))),
        }
    (manifest_dir / "t3_b1_holdout_checksums.json").write_text(
        json.dumps(cksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _plot_diagnostics(
        summary, tertile_df, reports_dir / "figures/T3_b1_holdout_diagnostics.png"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="汇总 T3 B1 冻结 7→3 折叠在 Rico train 留出集（真值框 + 检测框）的验收指标并出图"
    )
    parser.add_argument("--preds-dir", type=Path, default=ROOT / "data/interim/t3_b1_preds")
    parser.add_argument(
        "--out-json", type=Path, default=ROOT / "outputs/t3/t3_b1_holdout_eval_summary.json"
    )
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "outputs/manifest")
    parser.add_argument("--prompt-freeze-sha", type=str, default="8ec9f60")
    parser.add_argument(
        "--protocol-freeze-sha", type=str, default="7a94c8ffbea67ff4e998f9d26b1a719f2782aaa4"
    )
    args = parser.parse_args()

    summary = evaluate_b1_predictions(
        preds_dir=args.preds_dir,
        out_json=args.out_json,
        reports_dir=args.reports_dir,
        manifest_dir=args.manifest_dir,
        prompt_freeze_sha=args.prompt_freeze_sha,
        protocol_freeze_sha=args.protocol_freeze_sha,
    )
    print(
        json.dumps(
            {
                "gate_checks": summary["gate_checks"],
                "detected_box_check_primary": {
                    k: v
                    for k, v in summary["detected_box_check"]["qwen3_vl_8b"].items()
                    if k != "breakdown"
                },
                "repeat_stability_a3": summary["repeat_stability"]["a3_collapsed"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
