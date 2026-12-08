"""绘制 T3 双开源 VLM 公开基准评测四联诊断图（混淆矩阵、拥挤三分位稳定性、粒度剖析与 OCR 字号分布）。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _collapse_kappa(cm: list[list[float]], labels: list[str], merge_map: dict[str, str]) -> float:
    new_labels: list[str] = []
    for lbl in labels:
        nl = merge_map.get(lbl, lbl)
        if nl not in new_labels:
            new_labels.append(nl)
    idx = {lbl: i for i, lbl in enumerate(new_labels)}
    ncm = np.zeros((len(new_labels), len(new_labels)), dtype=np.float64)
    for i, lt in enumerate(labels):
        for j, lp in enumerate(labels):
            ncm[idx[merge_map.get(lt, lt)], idx[merge_map.get(lp, lp)]] += cm[i][j]
    tot = ncm.sum()
    acc = np.trace(ncm) / tot
    pe = float(np.dot(ncm.sum(1), ncm.sum(0)) / (tot * tot))
    return float((acc - pe) / (1.0 - pe))


def main() -> None:
    summ = json.loads(
        (ROOT / "outputs/t3/t3_benchmark_eval_summary.json").read_text(encoding="utf-8")
    )
    tertiles_df = pd.read_csv(ROOT / "reports/T3_benchmark_clutter_tertiles.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.2), dpi=180)

    # Panel A: Rico Primary (Qwen3-VL-8B) 行归一化混淆矩阵 (N=2,072)
    ax = axes[0, 0]
    r_m = summ["rico"]["primary"]["unweighted"]
    r_cm = np.asarray(r_m["confusion_matrix"], dtype=np.float64)
    r_norm = r_cm / np.maximum(1.0, r_cm.sum(axis=1, keepdims=True))
    im_a = ax.imshow(r_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    short_r = ["text", "button", "nav", "input", "icon", "image"]
    ax.set_xticks(range(len(short_r)))
    ax.set_yticks(range(len(short_r)))
    ax.set_xticklabels(short_r, rotation=30, ha="right")
    ax.set_yticklabels(short_r)
    for i in range(len(short_r)):
        for j in range(len(short_r)):
            v = r_norm[i, j]
            cnt = int(r_cm[i, j])
            txt_c = "white" if v > 0.55 else "black"
            ax.text(j, i, f"{v:.2f}\n({cnt})", ha="center", va="center", fontsize=7.5, color=txt_c)
    ax.set_xlabel("Predicted Role (Qwen3-VL-8B)")
    ax.set_ylabel("True Rico Label")
    ax.set_title("A. Rico Primary Confusion Matrix (N=2,072, w-kappa=0.639)")
    fig.colorbar(im_a, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: WebUI Primary (Qwen3-VL-8B) 行归一化混淆矩阵 (N=2,373)
    ax = axes[0, 1]
    w_m = summ["webui"]["primary"]["unweighted"]
    w_cm = np.asarray(w_m["confusion_matrix"], dtype=np.float64)
    w_norm = w_cm / np.maximum(1.0, w_cm.sum(axis=1, keepdims=True))
    im_b = ax.imshow(w_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    short_w = ["head", "body", "button", "nav", "input", "icon", "image"]
    ax.set_xticks(range(len(short_w)))
    ax.set_yticks(range(len(short_w)))
    ax.set_xticklabels(short_w, rotation=30, ha="right")
    ax.set_yticklabels(short_w)
    for i in range(len(short_w)):
        for j in range(len(short_w)):
            v = w_norm[i, j]
            cnt = int(w_cm[i, j])
            txt_c = "white" if v > 0.55 else "black"
            ax.text(j, i, f"{v:.2f}\n({cnt})", ha="center", va="center", fontsize=7.0, color=txt_c)
    ax.set_xlabel("Predicted Role (Qwen3-VL-8B)")
    ax.set_ylabel("True WebUI ARIA Label")
    ax.set_title("B. WebUI Primary Confusion Matrix (N=2,373, unw-kappa=0.523)")
    fig.colorbar(im_b, ax=ax, fraction=0.046, pad=0.04)

    # Panel C: 拥挤度三分位准确率与 κ 稳定性（验证高拥挤组无系统性误标）
    ax = axes[1, 0]
    t_order = ["low", "medium", "high"]
    x = np.arange(3)
    w_bar = 0.19
    series = [
        ("Rico Primary (Weighted Acc)", "rico", "primary", "weighted", "accuracy", "#2b6cb0"),
        ("Rico Primary (Weighted kappa)", "rico", "primary", "weighted", "cohens_kappa", "#63b3ed"),
        ("Rico Secondary (Weighted Acc)", "rico", "secondary", "weighted", "accuracy", "#2f855a"),
        ("WebUI Primary (Unw. Acc)", "webui", "primary", "unweighted", "accuracy", "#dd6b20"),
    ]
    for s_idx, (label, ds, mdl, wt, col, color) in enumerate(series):
        sub = tertiles_df[
            (tertiles_df["dataset"] == ds)
            & (tertiles_df["model"] == mdl)
            & (tertiles_df["weighting"] == wt)
        ].set_index("clutter_tertile")
        vals = [float(sub.loc[t, col]) for t in t_order]
        bars = ax.bar(x + (s_idx - 1.5) * w_bar, vals, width=w_bar, label=label, color=color)
        for b, v in zip(bars, vals, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
    ax.axhline(0.70, color="#c53030", linestyle="--", linewidth=1.2, label="Gate Threshold (0.70)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Low Clutter\n(T1)", "Medium Clutter\n(T2)", "High Clutter\n(T3)"])
    ax.set_ylim(0.0, 0.92)
    ax.set_ylabel("Accuracy / Cohen's kappa")
    ax.set_title("C. Clutter-Tertile Stability Check (No High-Clutter Drop on Rico)")
    ax.legend(fontsize=7.8, loc="lower right", framealpha=0.92)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel D: 分类粒度与模型对比（清晰展示合并 icon+image_media 后跨过 0.70 门槛）
    ax = axes[1, 1]
    r_pw = summ["rico"]["primary"]["weighted"]
    r_pu = summ["rico"]["primary"]["unweighted"]
    r_sw = summ["rico"]["secondary"]["weighted"]
    m_vis = {"icon": "visual_media", "image_media": "visual_media"}
    m_act = {**m_vis, "button_cta": "action_nav", "navigation": "action_nav"}
    m_3c = {
        "text_content": "text",
        "button_cta": "interactive",
        "navigation": "interactive",
        "input_control": "interactive",
        "icon": "visual_media",
        "image_media": "visual_media",
    }
    bars_info = [
        ("InternVL3-8B\n(Orig 7-cls, w)", float(r_sw["cohens_kappa"]), "#718096"),
        ("Qwen3-VL-8B\n(Orig 7-cls, unw)", float(r_pu["cohens_kappa"]), "#4299e1"),
        ("Qwen3-VL-8B\n(Orig 7-cls, w)", float(r_pw["cohens_kappa"]), "#2b6cb0"),
        (
            "Qwen3-VL-8B\n(Merge icon+img, unw)",
            _collapse_kappa(r_pu["confusion_matrix"], r_pu["labels"], m_vis),
            "#38a169",
        ),
        (
            "Qwen3-VL-8B\n(Merge icon+img, w)",
            _collapse_kappa(r_pw["confusion_matrix"], r_pw["labels"], m_vis),
            "#2f855a",
        ),
        (
            "Qwen3-VL-8B\n(5-cls +act_nav, w)",
            _collapse_kappa(r_pw["confusion_matrix"], r_pw["labels"], m_act),
            "#276749",
        ),
        (
            "Qwen3-VL-8B\n(3-Coarse Func, w)",
            _collapse_kappa(r_pw["confusion_matrix"], r_pw["labels"], m_3c),
            "#22543d",
        ),
    ]
    bx = np.arange(len(bars_info))
    bvals = [b[1] for b in bars_info]
    bcols = [b[2] for b in bars_info]
    rects = ax.bar(bx, bvals, color=bcols, width=0.62)
    for rect, val in zip(rects, bvals, strict=True):
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 0.012,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if val >= 0.70 else "normal",
        )
    ax.axhline(0.70, color="#c53030", linestyle="--", linewidth=1.4, label="Gate Threshold (kappa >= 0.70)")
    ax.set_xticks(bx)
    ax.set_xticklabels([b[0] for b in bars_info], fontsize=7.6, rotation=18, ha="right")
    ax.set_ylim(0.45, 0.82)
    ax.set_ylabel("Rico Benchmark Cohen's kappa (N=2,072)")
    ax.set_title("D. Taxonomy Granularity Sensitivity (Rico Primary Benchmark)")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout(pad=1.6)
    out_fig = ROOT / "reports/figures/T3_benchmark_diagnostics.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=180)
    plt.close()
    print(f"Saved diagnostic figure to {out_fig}")


if __name__ == "__main__":
    main()
