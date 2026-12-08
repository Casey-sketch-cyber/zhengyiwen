"""T3 双开源 VLM 公开基准评测、加权指标汇总、拥挤三分位检验与两模型一致性报告生成脚本。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotation.benchmark_prep import (  # noqa: E402
    ROLES_7,
    ROLES_RICO_EVAL,
    collapse_role_for_rico_eval,
    compute_classification_metrics,
    compute_inter_model_agreement,
    evaluate_by_clutter_tertiles,
)


def _eval_one_dataset(
    df_primary: pd.DataFrame,
    df_secondary: pd.DataFrame | None,
    dataset: str,
    true_col: str,
    labels: tuple[str, ...],
    collapse_rico: bool = False,
) -> dict[str, Any]:
    """计算单个基准上主/次模型的未加权与总体加权指标、拥挤三分位与两模型一致性。"""
    p_df = df_primary.copy()
    p_df["pred_eval"] = (
        [collapse_role_for_rico_eval(x) for x in p_df["pred_role"]]
        if collapse_rico
        else p_df["pred_role"].astype(str)
    )

    res: dict[str, Any] = {
        "dataset": dataset,
        "n_samples": int(len(p_df)),
        "n_images": int(p_df["image_id"].nunique()),
        "population_weight_sum": float(p_df["sample_weight"].sum()),
        "primary": {
            "parse_errors": int((p_df["pred_role"] == "parse_error").sum()),
            "unweighted": compute_classification_metrics(
                p_df[true_col], p_df["pred_eval"], labels=labels
            ),
            "weighted": compute_classification_metrics(
                p_df[true_col],
                p_df["pred_eval"],
                labels=labels,
                sample_weight=p_df["sample_weight"],
            ),
            "clutter_tertiles_unweighted": evaluate_by_clutter_tertiles(
                p_df,
                true_col=true_col,
                pred_col="pred_eval",
                clutter_col="clutter_z",
                image_col="image_id",
                labels=labels,
                tertile_col="clutter_tertile",
            ),
            "clutter_tertiles_weighted": evaluate_by_clutter_tertiles(
                p_df,
                true_col=true_col,
                pred_col="pred_eval",
                clutter_col="clutter_z",
                image_col="image_id",
                labels=labels,
                weight_col="sample_weight",
                tertile_col="clutter_tertile",
            ),
        },
    }

    if df_secondary is not None:
        s_df = df_secondary.copy()
        s_df["pred_eval"] = (
            [collapse_role_for_rico_eval(x) for x in s_df["pred_role"]]
            if collapse_rico
            else s_df["pred_role"].astype(str)
        )
        res["secondary"] = {
            "parse_errors": int((s_df["pred_role"] == "parse_error").sum()),
            "unweighted": compute_classification_metrics(
                s_df[true_col], s_df["pred_eval"], labels=labels
            ),
            "weighted": compute_classification_metrics(
                s_df[true_col],
                s_df["pred_eval"],
                labels=labels,
                sample_weight=s_df["sample_weight"],
            ),
            "clutter_tertiles_unweighted": evaluate_by_clutter_tertiles(
                s_df,
                true_col=true_col,
                pred_col="pred_eval",
                clutter_col="clutter_z",
                image_col="image_id",
                labels=labels,
                tertile_col="clutter_tertile",
            ),
            "clutter_tertiles_weighted": evaluate_by_clutter_tertiles(
                s_df,
                true_col=true_col,
                pred_col="pred_eval",
                clutter_col="clutter_z",
                image_col="image_id",
                labels=labels,
                weight_col="sample_weight",
                tertile_col="clutter_tertile",
            ),
        }
        # 两模型一致性（7 类原始口径与评测折叠口径）
        res["inter_model_agreement_7class"] = {
            "unweighted": compute_inter_model_agreement(
                p_df["pred_role"], s_df["pred_role"], labels=ROLES_7
            ),
            "weighted": compute_inter_model_agreement(
                p_df["pred_role"],
                s_df["pred_role"],
                labels=ROLES_7,
                sample_weight=p_df["sample_weight"],
            ),
        }
        res["inter_model_agreement_eval"] = {
            "unweighted": compute_inter_model_agreement(
                p_df["pred_eval"], s_df["pred_eval"], labels=labels
            ),
            "weighted": compute_inter_model_agreement(
                p_df["pred_eval"],
                s_df["pred_eval"],
                labels=labels,
                sample_weight=p_df["sample_weight"],
            ),
        }
    return res


def export_summary_csvs(results: dict[str, Any], reports_dir: Path) -> None:
    """导出简洁规范的 T3 评测汇总表与混淆矩阵 CSV。"""
    reports_dir.mkdir(parents=True, exist_ok=True)
    overall_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    tertile_rows: list[dict[str, Any]] = []

    for ds_name in ("rico", "webui"):
        if ds_name not in results:
            continue
        ds_res = results[ds_name]
        for model_key in ("primary", "secondary"):
            if model_key not in ds_res:
                continue
            m_res = ds_res[model_key]
            for scheme in ("unweighted", "weighted"):
                met = m_res[scheme]
                overall_rows.append(
                    {
                        "dataset": ds_name,
                        "model": model_key,
                        "weighting": scheme,
                        "n_samples": met["n_samples"],
                        "total_weight": round(met["total_weight"], 2),
                        "accuracy": round(met["accuracy"], 4),
                        "cohens_kappa": round(met["cohens_kappa"], 4),
                        "macro_f1": round(met["macro_f1"], 4),
                        "parse_errors": m_res["parse_errors"],
                    }
                )
                for lbl, info in met["per_class"].items():
                    per_class_rows.append(
                        {
                            "dataset": ds_name,
                            "model": model_key,
                            "weighting": scheme,
                            "role": lbl,
                            "support": info["support"],
                            "predicted": info["predicted"],
                            "precision": round(info["precision"], 4),
                            "recall": round(info["recall"], 4),
                            "f1": round(info["f1"], 4),
                        }
                    )
            for t_key, scheme in (
                ("clutter_tertiles_unweighted", "unweighted"),
                ("clutter_tertiles_weighted", "weighted"),
            ):
                t_res = m_res[t_key]
                for tname in ("low", "medium", "high"):
                    ti = t_res["tertiles"][tname]
                    tertile_rows.append(
                        {
                            "dataset": ds_name,
                            "model": model_key,
                            "weighting": scheme,
                            "clutter_tertile": tname,
                            "n_images": ti["n_images"],
                            "n_samples": ti["n_samples"],
                            "accuracy": round(ti["accuracy"], 4),
                            "cohens_kappa": round(ti["cohens_kappa"], 4),
                            "macro_f1": round(ti["macro_f1"], 4),
                            "high_minus_low_acc": round(t_res["high_minus_low_accuracy"], 4),
                            "high_minus_low_kappa": round(t_res["high_minus_low_kappa"], 4),
                        }
                    )

    pd.DataFrame(overall_rows).to_csv(reports_dir / "T3_benchmark_overall.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(reports_dir / "T3_benchmark_per_class.csv", index=False)
    pd.DataFrame(tertile_rows).to_csv(reports_dir / "T3_benchmark_clutter_tertiles.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总 T3 双 VLM 公开基准评测结果")
    parser.add_argument("--rico-primary", type=Path, required=True)
    parser.add_argument("--rico-secondary", type=Path, default=None)
    parser.add_argument("--webui-primary", type=Path, required=True)
    parser.add_argument("--webui-secondary", type=Path, default=None)
    parser.add_argument("--repeat-a", type=Path, default=None)
    parser.add_argument("--repeat-b", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    out: dict[str, Any] = {}
    out["rico"] = _eval_one_dataset(
        pd.read_parquet(args.rico_primary),
        pd.read_parquet(args.rico_secondary) if args.rico_secondary and args.rico_secondary.exists() else None,
        dataset="rico",
        true_col="role_rico_eval",
        labels=ROLES_RICO_EVAL,
        collapse_rico=True,
    )
    out["webui"] = _eval_one_dataset(
        pd.read_parquet(args.webui_primary),
        pd.read_parquet(args.webui_secondary) if args.webui_secondary and args.webui_secondary.exists() else None,
        dataset="webui",
        true_col="role_7",
        labels=ROLES_7,
        collapse_rico=False,
    )
    if args.repeat_a and args.repeat_b and args.repeat_a.exists() and args.repeat_b.exists():
        ra = pd.read_parquet(args.repeat_a)
        rb = pd.read_parquet(args.repeat_b)
        out["repeat_stability"] = compute_inter_model_agreement(
            ra["pred_role"], rb["pred_role"], labels=ROLES_7
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    export_summary_csvs(out, args.reports_dir)
    print(f"Saved T3 evaluation summary to {args.output_json} and CSVs in {args.reports_dir}")


if __name__ == "__main__":
    main()
