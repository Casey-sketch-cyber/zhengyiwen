#!/usr/bin/env bash
# T6 主分析一键复现脚本（严格遵循 docs/PREREGISTRATION.md `prereg-v1`）
# 用法示例：
#   bash scripts/run_t6_main.sh
# 可通过环境变量覆盖路径与线程数：
#   PYTHON_BIN=.venv/bin/python RSCRIPT_BIN=Rscript INTERIM_DIR=data/interim \
#   PROCESSED_DIR=data/processed OUT_DIR=outputs/t6 REPORTS_DIR=reports THREADS=24 \
#   bash scripts/run_t6_main.sh

set -euo pipefail

# 防止容器环境下 OpenBLAS 读宿主机核数过度开线程导致自旋锁抖动，并保证 UTF-8 locale
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export LANG="${LANG:-C.UTF-8}"
export LC_ALL="${LC_ALL:-C.UTF-8}"

PYTHON_BIN="${PYTHON_BIN:-python}"
RSCRIPT_BIN="${RSCRIPT_BIN:-Rscript}"
INTERIM_DIR="${INTERIM_DIR:-data/interim}"
PROCESSED_DIR="${PROCESSED_DIR:-data/processed}"
OUT_DIR="${OUT_DIR:-outputs/t6}"
MANIFEST_DIR="${MANIFEST_DIR:-outputs/manifest}"
REPORTS_DIR="${REPORTS_DIR:-reports}"
THREADS="${THREADS:-4}"

mkdir -p "${PROCESSED_DIR}" "${OUT_DIR}" "${MANIFEST_DIR}" "${REPORTS_DIR}/figures"

echo "[1/5] Building preregistered T6 analysis tables..."
"${PYTHON_BIN}" scripts/build_analysis_table.py \
  --interim-dir "${INTERIM_DIR}" \
  --out-dir "${PROCESSED_DIR}" \
  --summary-json "${OUT_DIR}/t6_data_build_summary.json" \
  --manifest-json "${MANIFEST_DIR}/t6_analysis_table_checksums.json"

echo "[2/5] Running R Part 1 (Model 1 RE reduction, AME, Model 2, lme4 check, E1, Endogeneity)..."
"${RSCRIPT_BIN}" R/t6_01_model1_model2.R \
  --data "${PROCESSED_DIR}/analysis_table.parquet" \
  --out-dir "${OUT_DIR}" \
  --reports-dir "${REPORTS_DIR}" \
  --threads "${THREADS}" \
  --run-lme4 true

echo "[3/5] Running R Part 2 (Two-Stage Firth+REML, H5 Entropy & Coxme, GAMM, C1-C9 Holm)..."
"${RSCRIPT_BIN}" R/t6_02_two_stage_h5_gamm.R \
  --data-dir "${PROCESSED_DIR}" \
  --out-dir "${OUT_DIR}" \
  --reports-dir "${REPORTS_DIR}" \
  --threads "${THREADS}"

echo "[4/5] Running Python LightGBM + OOF SHAP + LOGO + E2 scanpath clustering..."
"${PYTHON_BIN}" scripts/run_t6_lgbm_shap.py \
  --config configs/t6_lightgbm.yaml \
  --data-dir "${PROCESSED_DIR}" \
  --out-dir "${OUT_DIR}" \
  --reports-dir "${REPORTS_DIR}" \
  --n-jobs "${THREADS}"

echo "[5/5] Generating T6 figures..."
"${PYTHON_BIN}" scripts/plot_t6_results.py \
  --out-dir "${OUT_DIR}" \
  --reports-dir "${REPORTS_DIR}" \
  --fig-dir "${REPORTS_DIR}/figures"

echo "[DONE] T6 full pipeline finished successfully."
