"""将 DeepGaze IIE 1728×1080（35 px/°）合入主特征表并保留 960×600 敏感性列，重算 VIF 与诊断统计。"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.element_clutter import compute_vif_table  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    inter = ROOT / "data/interim"
    p_elem_cs = inter / "ueyes_element_clutter_saliency.parquet"
    p_dg1728 = inter / "ueyes_element_deepgaze_1728.parquet"
    p_img_dg = inter / "ueyes_image_deep_saliency.parquet"
    p_img_dg_960 = inter / "ueyes_image_deep_saliency_960_sens.parquet"
    p_img_dg_1728 = inter / "ueyes_image_deep_saliency_1728.parquet"

    # 1. 保留旧 960×600 整图显著性为敏感性文件，提升 1728×1080 为主文件
    if p_img_dg.exists() and not p_img_dg_960.exists():
        shutil.copy2(p_img_dg, p_img_dg_960)
    shutil.copy2(p_img_dg_1728, p_img_dg)

    # 2. 更新元素层表：原 960 列改名 *_960_sens 保留，1728 列升格为主 deep_saliency_*
    cs = pd.read_parquet(p_elem_cs)
    dg1728 = pd.read_parquet(p_dg1728)
    dg_cols = [
        "deep_saliency_mean",
        "deep_saliency_max",
        "deep_saliency_log_mean",
        "deep_saliency_z",
        "deep_saliency_log_z",
    ]
    # 若尚未保存 960 敏感性列，则先把当前 960 列转存为 *_960_sens
    if "deep_saliency_mean_960_sens" not in cs.columns:
        rename_960 = {c: f"{c}_960_sens" for c in dg_cols if c in cs.columns}
        cs = cs.rename(columns=rename_960)
    else:
        cs = cs.drop(columns=[c for c in dg_cols if c in cs.columns])

    merged = cs.merge(
        dg1728[["image_name", "element_id"] + [c for c in dg_cols if c in dg1728.columns]],
        on=["image_name", "element_id"],
        how="left",
        validate="one_to_one",
    )
    assert int(merged["deep_saliency_z"].isna().sum()) == 0, "合并后 deep_saliency_z 存在缺失！"
    merged.to_parquet(p_elem_cs, index=False)

    # 3. 联合 T2 与 T4 整图特征，重算全量统计、相关与 VIF
    t2 = pd.read_parquet(inter / "ueyes_element_features.parquet")
    t4_img = pd.read_parquet(inter / "ueyes_image_clutter.parquet")
    img_col = "image_name" if "image_name" in t4_img.columns else "Image Name"
    t4_img = t4_img.rename(columns={img_col: "image_name"})
    for raw_c, z_c in [
        ("subband_entropy", "subband_entropy_z"),
        ("edge_density", "edge_density_z"),
        ("bravo_farid_clutter", "bravo_farid_z"),
    ]:
        if z_c not in t4_img.columns and raw_c in t4_img.columns:
            t4_img[z_c] = (t4_img[raw_c] - t4_img[raw_c].mean()) / t4_img[raw_c].std(ddof=1)

    full = (
        t2.merge(merged, on=["image_name", "element_id"], how="inner")
        .merge(
            t4_img[
                [
                    "image_name",
                    "clutter_z",
                    "subband_entropy_z",
                    "edge_density_z",
                    "bravo_farid_z",
                    "colorfulness",
                    "whitespace_ratio",
                    "bg_dominant_ratio",
                ]
            ],
            on="image_name",
            how="left",
        )
    )
    assert len(full) == 103959

    # 3a. 元素类型分组统计
    print("=== DeepGaze IIE 1728x1080 by element_type (N=103,959) ===")
    grp = full.groupby("element_type").agg(
        n=("deep_saliency_mean", "size"),
        mean_rel=("deep_saliency_mean", "mean"),
        med_rel=("deep_saliency_mean", "median"),
        mean_log=("deep_saliency_log_mean", "mean"),
        med_log=("deep_saliency_log_mean", "median"),
    )
    print(grp.round(4).to_string())

    # 3b. 与 T2 局部显著性相关
    corr_info = {}
    for a in ("deep_saliency_z", "deep_saliency_log_z"):
        for b in ("salience_z", "salience_p90_z", "deep_saliency_z_960_sens"):
            if b in full.columns:
                r = float(full[a].corr(full[b]))
                rho = float(full[a].corr(full[b], method="spearman"))
                corr_info[f"{a}__vs__{b}"] = {"pearson_r": round(r, 4), "spearman_rho": round(rho, 4)}
    print("\n=== Correlations ===")
    print(json.dumps(corr_info, indent=2))

    # 3c. 重算全变量 VIF
    model_sets = {
        "M1_core_FC": [
            "salience_z", "clutter_z", "size_log", "x_norm", "y_norm",
            "reading_rank_norm", "colorfulness", "whitespace_ratio",
        ],
        "M1_plus_ring_clutter": [
            "salience_z", "clutter_z", "ring_clutter_z", "size_log", "x_norm",
            "y_norm", "reading_rank_norm", "colorfulness", "whitespace_ratio",
        ],
        "M2_plus_deep_saliency": [
            "salience_z", "clutter_z", "ring_clutter_z", "deep_saliency_z",
            "size_log", "x_norm", "y_norm", "reading_rank_norm",
            "colorfulness", "whitespace_ratio",
        ],
        "M2_p90_salience": [
            "salience_p90_z", "clutter_z", "ring_clutter_z", "deep_saliency_z",
            "size_log", "x_norm", "y_norm", "reading_rank_norm",
            "colorfulness", "whitespace_ratio",
        ],
        "Alt_subband_entropy": [
            "salience_z", "subband_entropy_z", "ring_clutter_z",
            "size_log", "colorfulness", "whitespace_ratio",
        ],
        "Alt_edge_density_with_whitespace": [
            "salience_z", "edge_density_z", "ring_clutter_z",
            "size_log", "colorfulness", "whitespace_ratio",
        ],
        "Alt_edge_density_with_bg_dominant": [
            "salience_z", "edge_density_z", "ring_clutter_z",
            "size_log", "colorfulness", "bg_dominant_ratio",
        ],
        "Alt_bravo_farid": [
            "salience_z", "bravo_farid_z", "ring_clutter_z",
            "size_log", "colorfulness", "whitespace_ratio",
        ],
    }
    vif_rows = []
    for mname, cols in model_sets.items():
        vdf = compute_vif_table(full, cols)
        vdf["model_set"] = mname
        vdf["n_obs"] = len(full)
        vif_rows.append(vdf)
    vif_all = pd.concat(vif_rows, ignore_index=True)
    vif_all.to_csv(ROOT / "reports/T4_full_vif.csv", index=False)
    print("\n=== Updated M2_plus_deep_saliency VIF ===")
    print(vif_all[vif_all["model_set"] == "M2_plus_deep_saliency"].to_string(index=False))

    # 4. 更新 outputs/manifest/t4_element_checksums.json
    manifest_p = ROOT / "outputs/manifest/t4_element_checksums.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    dg_summ = json.loads(
        (ROOT / "outputs/t4/t4r2_deepgaze_1728_summary.json").read_text(encoding="utf-8")
    )
    manifest["task"] = "T4r2_element_clutter_deepgaze1728_primary_960_sens"
    manifest["deepgaze_model"] = (
        "DeepGazeIIE (pretrained, uniform centerbias, 1728x1080 ~35ppd primary bf16 [fp32 r=0.99995]; 960x600 & 1920x1200 sens)"
    )
    manifest["deepgaze_viewport_primary"] = [1728, 1080]
    manifest["deepgaze_viewport_sensitivity_full"] = [960, 600]
    manifest["deepgaze_cross_resolution_corr"] = dg_summ["cross_resolution_corr"]
    manifest["outputs"]["data/interim/ueyes_element_clutter_saliency.parquet"] = {
        "rows": int(len(merged)),
        "bytes": int(p_elem_cs.stat().st_size),
        "sha256": _sha256(p_elem_cs),
    }
    manifest["outputs"]["data/interim/ueyes_image_deep_saliency.parquet"] = {
        "rows": int(len(pd.read_parquet(p_img_dg))),
        "bytes": int(p_img_dg.stat().st_size),
        "sha256": _sha256(p_img_dg),
    }
    manifest["outputs"]["data/interim/ueyes_image_deep_saliency_960_sens.parquet"] = {
        "rows": int(len(pd.read_parquet(p_img_dg_960))),
        "bytes": int(p_img_dg_960.stat().st_size),
        "sha256": _sha256(p_img_dg_960),
    }
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # 保存汇总补充字段到 t4r2_deepgaze_1728_summary.json
    dg_summ["by_element_type"] = grp.round(4).to_dict(orient="index")
    dg_summ["correlations_with_t2"] = corr_info
    dg_summ["m2_max_vif"] = float(
        vif_all[vif_all["model_set"] == "M2_plus_deep_saliency"]["vif"].max()
    )
    dg_summ["m2_deep_saliency_vif"] = float(
        vif_all[
            (vif_all["model_set"] == "M2_plus_deep_saliency")
            & (vif_all["feature"] == "deep_saliency_z")
        ]["vif"].iloc[0]
    )
    (ROOT / "outputs/t4/t4r2_deepgaze_1728_summary.json").write_text(
        json.dumps(dg_summ, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nUpdated manifest & summary JSON cleanly!")


if __name__ == "__main__":
    main()
