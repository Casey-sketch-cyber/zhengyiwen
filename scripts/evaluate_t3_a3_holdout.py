"""T3 冻结版 A3 三类双 VLM 全新 Rico 留出集验收评测与诊断出图脚本。

输入：
- `data/interim/t3_a3_preds/` 下 9 份冻结版 A3 三类推理结果 Parquet；
- `configs/t3_semantic_roles.yaml` 冻结版验收阈值与配置。

输出：
- `outputs/t3/t3_a3_holdout_eval_summary.json`（完整结构化指标与关口判定）
- `reports/T3_a3_holdout_overall.csv`
- `reports/T3_a3_holdout_per_class.csv`
- `reports/T3_a3_holdout_clutter_tertiles.csv`
- `outputs/manifest/t3_a3_holdout_checksums.json`
- `reports/figures/T3_a3_holdout_diagnostics.png`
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


def _eval_pair(
    df: pd.DataFrame,
    true_col: str,
    pred_col: str = "pred_role",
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
    parse_err = int(df["parse_error"].sum()) if "parse_error" in df.columns else 0
    return {
        "n_elements": int(len(df)),
        "n_images": int(df["image_id"].nunique()) if "image_id" in df.columns else 0,
        "parse_error_count": parse_err,
        "parse_error_rate": float(parse_err / max(1, len(df))),
        "unweighted": unw,
        "weighted": w,
    }


def _eval_clutter_tertiles(
    df: pd.DataFrame,
    true_col: str,
    dataset_name: str,
    model_name: str,
    labels: tuple[str, ...] = ROLES_3_VLM,
) -> list[dict[str, Any]]:
    """按整图原版 Rosenholtz FC 拥挤三分位分层评估分类稳定性。"""
    rows: list[dict[str, Any]] = []
    for tertile in ("low", "medium", "high"):
        sub = df[df["clutter_tertile"] == tertile]
        if len(sub) == 0:
            continue
        unw = compute_classification_metrics(sub[true_col], sub["pred_role"], labels=labels)
        w = compute_classification_metrics(
            sub[true_col], sub["pred_role"], labels=labels, sample_weight=sub["sample_weight"]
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


def _eval_crello(df: pd.DataFrame) -> dict[str, Any]:
    """评测 Crello 平面海报（仅有 text / visual_media 真值，检查 interactive_control 误报率）。"""
    base = _eval_pair(df, true_col="role_a3", labels=ROLES_3_VLM)
    fp_mask = df["pred_role"] == "interactive_control"
    w_arr = df["sample_weight"].to_numpy(dtype=np.float64)
    fp_rate_unw = float(fp_mask.mean())
    fp_rate_w = float(w_arr[fp_mask.to_numpy()].sum() / max(w_arr.sum(), 1e-12))

    # 条件二类（排除误报为 interactive_control 的样本后，text vs visual_media 的纯粹分辨能力）
    sub2 = df[~fp_mask]
    cond2_unw = compute_classification_metrics(
        sub2["role_a3"], sub2["pred_role"], labels=("text", "visual_media")
    )
    cond2_w = compute_classification_metrics(
        sub2["role_a3"],
        sub2["pred_role"],
        labels=("text", "visual_media"),
        sample_weight=sub2["sample_weight"],
    )
    # 若在二类海报中直接看 text vs visual_media（基于三类预测中的原始 3×3 混淆矩阵）
    # 整体准确率即为正确归入 text / visual_media 的比例
    return {
        **base,
        "fp_interactive_control_count": int(fp_mask.sum()),
        "fp_interactive_control_rate_unweighted": fp_rate_unw,
        "fp_interactive_control_rate_weighted": fp_rate_w,
        "pred_counts": df["pred_role"].value_counts().to_dict(),
        "conditional_2class_unweighted": cond2_unw,
        "conditional_2class_weighted": cond2_w,
    }


def _plot_diagnostics(
    summary: dict[str, Any],
    tertile_df: pd.DataFrame,
    out_png: Path,
) -> None:
    """绘制 4 联图：留出集混淆矩阵、拥挤三分位稳定性、跨基准对比、双模型一致率与重复稳定性。"""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=220)
    labels = list(ROLES_3_VLM)
    tick_lbls = [ROLE_SHORT[k] for k in labels]

    # Panel A: Brand-New Rico Held-Out Normalized Confusion Matrix (Qwen3-VL-8B)
    ax = axes[0, 0]
    cm = np.asarray(
        summary["rico_holdout"]["qwen3_vl_8b"]["unweighted"]["confusion_matrix"],
        dtype=np.float64,
    )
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
    ax.set_xlabel("Predicted (Qwen3-VL-8B, Frozen A3)")
    ax.set_ylabel("Ground Truth (Rico Held-Out val)")
    hq = summary["rico_holdout"]["qwen3_vl_8b"]
    ax.set_title(
        f"(A) Brand-New Rico Held-Out (n={hq['n_elements']})\n"
        f"Unw kappa={hq['unweighted']['cohens_kappa']:.3f}, "
        f"W kappa={hq['weighted']['cohens_kappa']:.3f}"
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: Clutter Tertile Stability on Rico Held-Out
    ax = axes[0, 1]
    t_order = ["low", "medium", "high"]
    x = np.arange(len(t_order))
    sub_q = tertile_df[
        (tertile_df["dataset"] == "rico_holdout") & (tertile_df["model"] == "qwen3_vl_8b")
    ].set_index("clutter_tertile")
    sub_i = tertile_df[
        (tertile_df["dataset"] == "rico_holdout") & (tertile_df["model"] == "internvl3_8b")
    ].set_index("clutter_tertile")

    q_unw = [sub_q.loc[t, "unweighted_kappa"] for t in t_order]
    q_w = [sub_q.loc[t, "weighted_kappa"] for t in t_order]
    i_unw = [sub_i.loc[t, "unweighted_kappa"] for t in t_order]
    i_w = [sub_i.loc[t, "weighted_kappa"] for t in t_order]
    ax.plot(x, q_unw, "o-", color="#1f77b4", lw=2.2, ms=7, label="Qwen3-VL-8B (Unweighted)")
    ax.plot(x, q_w, "s--", color="#6baed6", lw=1.9, ms=6, label="Qwen3-VL-8B (Weighted)")
    ax.plot(x, i_unw, "^-", color="#ff7f0e", lw=2.2, ms=7, label="InternVL3-8B (Unweighted)")
    ax.plot(x, i_w, "d--", color="#2ca02c", lw=1.9, ms=6, label="InternVL3-8B (Weighted)")
    ax.axhline(0.70, color="#d62728", ls=":", lw=1.4, label="Gate threshold (kappa = 0.70)")
    for xi, yv in zip(x, q_unw, strict=True):
        ax.annotate(f"{yv:.3f}", (xi, yv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3, color="#1f77b4")
    for xi, yv in zip(x, i_unw, strict=True):
        ax.annotate(f"{yv:.3f}", (xi, yv), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.3, color="#d95f02")
    ax.set_xticks(x)
    ax.set_xticklabels(["Low FC\nTertile", "Medium FC\nTertile", "High FC\nTertile"])
    ax.set_ylim(0.32, 0.84)
    ax.set_ylabel("Cohen's kappa")
    ax.set_title("(B) Stability Across Rosenholtz FC Clutter Tertiles\n(Rico Held-Out Unseen Screens)")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Per-Class F1 & Overall Kappa across Benchmarks (Qwen3-VL-8B vs InternVL3-8B)
    ax = axes[1, 0]
    cats = ["Rico Held-Out\n(Primary Gate)", "Rico Dev\n(Ref Only)", "WebUI 3-Class\n(Secondary)", "Crello Poster\n(2-Class Suppl.)"]
    q_kappas = [
        summary["rico_holdout"]["qwen3_vl_8b"]["unweighted"]["cohens_kappa"],
        summary["rico_dev_ref"]["qwen3_vl_8b"]["unweighted"]["cohens_kappa"],
        summary["webui_secondary"]["qwen3_vl_8b"]["unweighted"]["cohens_kappa"],
        summary["crello_poster"]["qwen3_vl_8b"]["conditional_2class_unweighted"]["cohens_kappa"],
    ]
    q_wkappas = [
        summary["rico_holdout"]["qwen3_vl_8b"]["weighted"]["cohens_kappa"],
        summary["rico_dev_ref"]["qwen3_vl_8b"]["weighted"]["cohens_kappa"],
        summary["webui_secondary"]["qwen3_vl_8b"]["weighted"]["cohens_kappa"],
        summary["crello_poster"]["qwen3_vl_8b"]["conditional_2class_weighted"]["cohens_kappa"],
    ]
    i_kappas = [
        summary["rico_holdout"]["internvl3_8b"]["unweighted"]["cohens_kappa"],
        np.nan,
        summary["webui_secondary"]["internvl3_8b"]["unweighted"]["cohens_kappa"],
        summary["crello_poster"]["internvl3_8b"]["conditional_2class_unweighted"]["cohens_kappa"],
    ]
    xb = np.arange(len(cats))
    w_bar = 0.25
    b1 = ax.bar(xb - w_bar, q_kappas, width=w_bar, color="#1f77b4", label="Qwen3-VL-8B (Unw)")
    b2 = ax.bar(xb, q_wkappas, width=w_bar, color="#6baed6", label="Qwen3-VL-8B (Weighted)")
    b3 = ax.bar(xb + w_bar, [0 if np.isnan(v) else v for v in i_kappas], width=w_bar, color="#ff7f0e", label="InternVL3-8B (Unw)")
    ax.axhline(0.70, color="#d62728", ls=":", lw=1.3)
    for bars in (b1, b2, b3):
        for rect in bars:
            h_v = rect.get_height()
            if h_v > 0.01:
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    h_v + 0.012,
                    f"{h_v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Cohen's kappa (Crello: cond. 2-class)")
    ax.set_title("(C) Frozen A3 Performance Across Benchmarks")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Held-Out Per-Class F1 vs Gate Threshold (0.75) + Reliability Summary
    ax = axes[1, 1]
    f1_q = [hq["unweighted"]["per_class"][r]["f1"] for r in labels]
    f1_qw = [hq["weighted"]["per_class"][r]["f1"] for r in labels]
    f1_i = [summary["rico_holdout"]["internvl3_8b"]["unweighted"]["per_class"][r]["f1"] for r in labels]
    xr = np.arange(len(labels))
    rb1 = ax.bar(xr - 0.25, f1_q, width=0.25, color="#1f77b4", label="Qwen3-VL-8B (Unw F1)")
    rb2 = ax.bar(xr, f1_qw, width=0.25, color="#2ca02c", label="Qwen3-VL-8B (Weighted F1)")
    rb3 = ax.bar(xr + 0.25, f1_i, width=0.25, color="#ff7f0e", label="InternVL3-8B (Unw F1)")
    ax.axhline(0.75, color="#d62728", ls="--", lw=1.5, label="Per-class F1 gate (0.75)")
    for bars in (rb1, rb2, rb3):
        for rect in bars:
            h_v = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h_v + 0.01,
                f"{h_v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    ax.set_xticks(xr)
    ax.set_xticklabels(tick_lbls)
    ax.set_ylim(0.45, 1.05)
    ax.set_ylabel("F1 Score (Rico Held-Out)")
    agr = summary["rico_holdout"]["dual_vlm_agreement"]["unweighted"]
    rep = summary["repeat_stability"]
    ax.set_title(
        f"(D) Held-Out Per-Class F1 & Reliability\n"
        f"Dual-VLM agr={agr['agreement_rate']*100:.1f}% (kappa={agr['cohens_kappa']:.3f}) | "
        f"Rev-det={rep['det_reversed_bs4']['agreement_rate']*100:.1f}% | "
        f"Jitter={rep['scale_jitter_720_320']['agreement_rate']*100:.1f}%"
    )
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总 T3 冻结版 A3 三类留出集验收指标并出图")
    parser.add_argument("--preds-dir", type=Path, default=ROOT / "data/interim/t3_a3_preds")
    parser.add_argument("--out-json", type=Path, default=ROOT / "outputs/t3/t3_a3_holdout_eval_summary.json")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "outputs/manifest")
    parser.add_argument("--freeze-sha", type=str, default="8b34632e994aee73abfdc374e7513cb36bc37bf7")
    args = parser.parse_args()

    cfg = load_t3_role_config()
    gate_cfg = cfg["acceptance_thresholds"]
    pdir = args.preds_dir

    # 读取 9 份预测表
    df_h_q = pd.read_parquet(pdir / "holdout_rico_qwen3_vl_8b.parquet")
    df_h_i = pd.read_parquet(pdir / "holdout_rico_internvl3_8b.parquet")
    df_rep_det = pd.read_parquet(pdir / "holdout_repeat_det_rev_400.parquet")
    df_rep_jit = pd.read_parquet(pdir / "holdout_repeat_jitter_400.parquet")
    df_w_q = pd.read_parquet(pdir / "webui_a3_qwen3_vl_8b.parquet")
    df_w_i = pd.read_parquet(pdir / "webui_a3_internvl3_8b.parquet")
    df_dev_q = pd.read_parquet(pdir / "rico_dev_a3_qwen3_vl_8b.parquet")
    df_c_q = pd.read_parquet(pdir / "crello_a3_qwen3_vl_8b.parquet")
    df_c_i = pd.read_parquet(pdir / "crello_a3_internvl3_8b.parquet")

    # 为 WebUI 与 Rico Dev 补充 role_a3 列
    df_w_q["role_a3"] = df_w_q["role_7"].map(collapse_role_to_a3_3class)
    df_w_i["role_a3"] = df_w_i["role_7"].map(collapse_role_to_a3_3class)
    df_dev_q["role_a3"] = df_dev_q["role_rico_eval"].map(collapse_role_to_a3_3class)

    # 1. Brand-New Rico Held-Out (Primary Gate)
    h_q = _eval_pair(df_h_q, true_col="role_a3")
    h_i = _eval_pair(df_h_i, true_col="role_a3")
    h_agr_unw = compute_inter_model_agreement(
        df_h_q["pred_role"], df_h_i["pred_role"], labels=ROLES_3_VLM
    )
    h_agr_w = compute_inter_model_agreement(
        df_h_q["pred_role"],
        df_h_i["pred_role"],
        labels=ROLES_3_VLM,
        sample_weight=df_h_q["sample_weight"],
    )

    # 验收关口严格核验
    min_k_unw = float(gate_cfg["min_cohens_kappa_unweighted"])
    min_k_w = float(gate_cfg["min_cohens_kappa_weighted"])
    min_cls_f1 = float(gate_cfg["min_all_class_unweighted_f1"])
    per_cls_f1_unw = {
        r: float(h_q["unweighted"]["per_class"][r]["f1"]) for r in ROLES_3_VLM
    }
    min_observed_f1 = min(per_cls_f1_unw.values())
    gate_checks = {
        "unweighted_kappa_ge_0.70": bool(h_q["unweighted"]["cohens_kappa"] >= min_k_unw),
        "weighted_kappa_ge_0.70": bool(h_q["weighted"]["cohens_kappa"] >= min_k_w),
        "all_classes_unweighted_f1_ge_0.75": bool(min_observed_f1 >= min_cls_f1),
        "observed_unweighted_kappa": float(h_q["unweighted"]["cohens_kappa"]),
        "observed_weighted_kappa": float(h_q["weighted"]["cohens_kappa"]),
        "observed_per_class_unweighted_f1": per_cls_f1_unw,
        "min_observed_class_f1": float(min_observed_f1),
        "passed": bool(
            h_q["unweighted"]["cohens_kappa"] >= min_k_unw
            and h_q["weighted"]["cohens_kappa"] >= min_k_w
            and min_observed_f1 >= min_cls_f1
        ),
    }

    # 2. Repeat-Inference Stability (400 elements from Rico Held-Out)
    df_h_q_idx = df_h_q.reset_index(drop=True)
    # 按 holdout_row_idx 精确对齐基线与逆序/尺度抖动预测
    det_aligned = df_rep_det.sort_values("holdout_row_idx").reset_index(drop=True)
    jit_aligned = df_rep_jit.sort_values("holdout_row_idx").reset_index(drop=True)
    base_400 = df_h_q_idx.iloc[det_aligned["holdout_row_idx"].to_numpy()].reset_index(drop=True)
    assert (base_400["image_id"].values == det_aligned["image_id"].values).all()
    assert (base_400["image_id"].values == jit_aligned["image_id"].values).all()

    rep_det = compute_inter_model_agreement(
        base_400["pred_role"], det_aligned["pred_role"], labels=ROLES_3_VLM
    )
    rep_jit = compute_inter_model_agreement(
        base_400["pred_role"], jit_aligned["pred_role"], labels=ROLES_3_VLM
    )
    rep_det["mean_abs_conf_diff"] = float(
        np.mean(np.abs(base_400["pred_prob"].to_numpy() - det_aligned["pred_prob"].to_numpy()))
    )
    rep_jit["mean_abs_conf_diff"] = float(
        np.mean(np.abs(base_400["pred_prob"].to_numpy() - jit_aligned["pred_prob"].to_numpy()))
    )

    # 3. WebUI Secondary 3-class
    w_q = _eval_pair(df_w_q, true_col="role_a3")
    w_i = _eval_pair(df_w_i, true_col="role_a3")
    w_agr_unw = compute_inter_model_agreement(
        df_w_q["pred_role"], df_w_i["pred_role"], labels=ROLES_3_VLM
    )
    w_agr_w = compute_inter_model_agreement(
        df_w_q["pred_role"],
        df_w_i["pred_role"],
        labels=ROLES_3_VLM,
        sample_weight=df_w_q["sample_weight"],
    )

    # 4. Rico Dev Reference Only
    dev_q = _eval_pair(df_dev_q, true_col="role_a3")

    # 5. Crello Poster Supplementary
    c_q = _eval_crello(df_c_q)
    c_i = _eval_crello(df_c_i)
    c_agr_unw = compute_inter_model_agreement(
        df_c_q["pred_role"], df_c_i["pred_role"], labels=ROLES_3_VLM
    )

    # 6. Clutter Tertiles
    tertile_rows = []
    tertile_rows.extend(_eval_clutter_tertiles(df_h_q, "role_a3", "rico_holdout", "qwen3_vl_8b"))
    tertile_rows.extend(_eval_clutter_tertiles(df_h_i, "role_a3", "rico_holdout", "internvl3_8b"))
    tertile_rows.extend(_eval_clutter_tertiles(df_w_q, "role_a3", "webui_secondary", "qwen3_vl_8b"))
    tertile_rows.extend(_eval_clutter_tertiles(df_w_i, "role_a3", "webui_secondary", "internvl3_8b"))
    tertile_rows.extend(_eval_clutter_tertiles(df_dev_q, "role_a3", "rico_dev_ref", "qwen3_vl_8b"))
    tertile_df = pd.DataFrame(tertile_rows)

    summary: dict[str, Any] = {
        "freeze_commit_sha": args.freeze_sha,
        "taxonomy": "a3_3class",
        "labels": list(ROLES_3_VLM),
        "gate_checks": gate_checks,
        "rico_holdout": {
            "qwen3_vl_8b": h_q,
            "internvl3_8b": h_i,
            "dual_vlm_agreement": {"unweighted": h_agr_unw, "weighted": h_agr_w},
        },
        "repeat_stability": {
            "n_elements": int(len(base_400)),
            "det_reversed_bs4": rep_det,
            "scale_jitter_720_320": rep_jit,
        },
        "webui_secondary": {
            "qwen3_vl_8b": w_q,
            "internvl3_8b": w_i,
            "dual_vlm_agreement": {"unweighted": w_agr_unw, "weighted": w_agr_w},
        },
        "rico_dev_ref": {
            "note": "开发集参考，不作为验收依据",
            "qwen3_vl_8b": dev_q,
            "delta_holdout_minus_dev_unw_kappa": float(
                h_q["unweighted"]["cohens_kappa"] - dev_q["unweighted"]["cohens_kappa"]
            ),
            "delta_holdout_minus_dev_w_kappa": float(
                h_q["weighted"]["cohens_kappa"] - dev_q["weighted"]["cohens_kappa"]
            ),
        },
        "crello_poster": {
            "license": "cdla-permissive-2.0",
            "qwen3_vl_8b": c_q,
            "internvl3_8b": c_i,
            "dual_vlm_agreement_unweighted": c_agr_unw,
        },
    }

    # 导出 JSON、CSV 与 SHA-256 清单
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Overall CSV
    overall_rows = []
    for ds_key, model_key, res in (
        ("rico_holdout_primary_gate", "qwen3_vl_8b", h_q),
        ("rico_holdout_primary_gate", "internvl3_8b", h_i),
        ("rico_dev_ref_only", "qwen3_vl_8b", dev_q),
        ("webui_secondary_3class", "qwen3_vl_8b", w_q),
        ("webui_secondary_3class", "internvl3_8b", w_i),
        ("crello_poster_suppl", "qwen3_vl_8b", c_q),
        ("crello_poster_suppl", "internvl3_8b", c_i),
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
    pd.DataFrame(overall_rows).to_csv(args.reports_dir / "T3_a3_holdout_overall.csv", index=False)

    # Per-class CSV
    pc_rows = []
    for ds_key, model_key, res in (
        ("rico_holdout_primary_gate", "qwen3_vl_8b", h_q),
        ("rico_holdout_primary_gate", "internvl3_8b", h_i),
        ("rico_dev_ref_only", "qwen3_vl_8b", dev_q),
        ("webui_secondary_3class", "qwen3_vl_8b", w_q),
        ("webui_secondary_3class", "internvl3_8b", w_i),
        ("crello_poster_suppl", "qwen3_vl_8b", c_q),
        ("crello_poster_suppl", "internvl3_8b", c_i),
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
    pd.DataFrame(pc_rows).to_csv(args.reports_dir / "T3_a3_holdout_per_class.csv", index=False)
    tertile_df.to_csv(args.reports_dir / "T3_a3_holdout_clutter_tertiles.csv", index=False)

    # 校验和清单
    cksums: dict[str, Any] = {}
    for p in sorted(pdir.glob("*.parquet")):
        cksums[p.name] = {
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "rows": int(len(pd.read_parquet(p))),
        }
    (args.manifest_dir / "t3_a3_holdout_checksums.json").write_text(
        json.dumps(cksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 出图
    _plot_diagnostics(
        summary, tertile_df, args.reports_dir / "figures/T3_a3_holdout_diagnostics.png"
    )

    print(json.dumps({"gate_checks": gate_checks, "repeat_stability": summary["repeat_stability"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
