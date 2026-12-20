"""T3 B1 全部 6 组冻结 `roles_7` 双 VLM 推理与自动评测总控脚本。

严格按 `configs/t3_semantic_roles.yaml`（`version: "2.1-B1-frozen"`，冻结提交 `7a94c8f`）
与 `main` 冻结 7 类提示词（`8ec9f60`）顺序调用 `scripts/run_t3_vlm_inference.py` 执行 6 组推理：
1. `b1_gt_qwen3_vl_8b`：真值框 2,100，主模型 `Qwen/Qwen3-VL-8B-Instruct@0c351dd0...`（`full=768, crop=336, crop_min=112, bs=8`）
2. `b1_det_qwen3_vl_8b`：主管线 A 检测框 2,100，同主模型同参数
3. `b1_repeat_det_rev_400`：真值框 400 逆序重复性，同主模型（`bs=4`）
4. `b1_repeat_jitter_400`：真值框 400 分辨率微扰，同主模型（`full=720, crop=320, crop_min=104, bs=8`）
5. `b1_gt_internvl3_8b`：真值框 2,100，次模型 `OpenGVLab/InternVL3-8B-hf@259a3b64...`（`full=448, crop=224, crop_min=96, bs=8`）
6. `b1_det_internvl3_8b`：主管线 A 检测框 2,100，同次模型同参数

全部 6 组完成后自动调用 `scripts/evaluate_t3_b1_holdout.py` 输出汇总指标、校验和清单与四联诊断图。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

QWEN_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
INTERNVL_MODEL_ID = "OpenGVLab/InternVL3-8B-hf"
INTERNVL_REVISION = "259a3b64a14623c0ec91a045cb43f7c5af5fa6af"


def build_b1_job_specs(
    interim_dir: Path,
    preds_dir: Path,
    ckpts_dir: Path,
) -> list[dict[str, Any]]:
    """构造与冻结协议逐参数一致的 6 组 B1 推理任务定义。"""
    return [
        {
            "name": "b1_gt_qwen3_vl_8b",
            "input": interim_dir / "t3_b1_train_gt_sample.parquet",
            "output": preds_dir / "b1_gt_qwen3_vl_8b.parquet",
            "ckpt": ckpts_dir / "b1_gt_qwen3_vl_8b",
            "model_id": QWEN_MODEL_ID,
            "revision": QWEN_REVISION,
            "bs": 8,
            "chunk": 500,
            "full": 768,
            "crop": 336,
            "crop_min": 112,
        },
        {
            "name": "b1_det_qwen3_vl_8b",
            "input": interim_dir / "t3_b1_train_det_sample.parquet",
            "output": preds_dir / "b1_det_qwen3_vl_8b.parquet",
            "ckpt": ckpts_dir / "b1_det_qwen3_vl_8b",
            "model_id": QWEN_MODEL_ID,
            "revision": QWEN_REVISION,
            "bs": 8,
            "chunk": 500,
            "full": 768,
            "crop": 336,
            "crop_min": 112,
        },
        {
            "name": "b1_repeat_det_rev_400",
            "input": interim_dir / "t3_b1_repeat_400_rev.parquet",
            "output": preds_dir / "b1_repeat_det_rev_400.parquet",
            "ckpt": ckpts_dir / "b1_repeat_det_rev_400",
            "model_id": QWEN_MODEL_ID,
            "revision": QWEN_REVISION,
            "bs": 4,
            "chunk": 400,
            "full": 768,
            "crop": 336,
            "crop_min": 112,
        },
        {
            "name": "b1_repeat_jitter_400",
            "input": interim_dir / "t3_b1_repeat_400.parquet",
            "output": preds_dir / "b1_repeat_jitter_400.parquet",
            "ckpt": ckpts_dir / "b1_repeat_jitter_400",
            "model_id": QWEN_MODEL_ID,
            "revision": QWEN_REVISION,
            "bs": 8,
            "chunk": 400,
            "full": 720,
            "crop": 320,
            "crop_min": 104,
        },
        {
            "name": "b1_gt_internvl3_8b",
            "input": interim_dir / "t3_b1_train_gt_sample.parquet",
            "output": preds_dir / "b1_gt_internvl3_8b.parquet",
            "ckpt": ckpts_dir / "b1_gt_internvl3_8b",
            "model_id": INTERNVL_MODEL_ID,
            "revision": INTERNVL_REVISION,
            "bs": 8,
            "chunk": 500,
            "full": 448,
            "crop": 224,
            "crop_min": 96,
        },
        {
            "name": "b1_det_internvl3_8b",
            "input": interim_dir / "t3_b1_train_det_sample.parquet",
            "output": preds_dir / "b1_det_internvl3_8b.parquet",
            "ckpt": ckpts_dir / "b1_det_internvl3_8b",
            "model_id": INTERNVL_MODEL_ID,
            "revision": INTERNVL_REVISION,
            "bs": 8,
            "chunk": 500,
            "full": 448,
            "crop": 224,
            "crop_min": 96,
        },
    ]


def _save_status(path: Path | None, state: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="顺序运行 T3 B1 全部 6 组冻结双 VLM 推理与评测")
    parser.add_argument("--interim-dir", type=Path, default=ROOT / "data/interim")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--preds-dir", type=Path, default=ROOT / "data/interim/t3_b1_preds")
    parser.add_argument("--ckpts-dir", type=Path, default=ROOT / "outputs/cache/t3_b1_ckpts")
    parser.add_argument(
        "--out-json", type=Path, default=ROOT / "outputs/t3/t3_b1_holdout_eval_summary.json"
    )
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "outputs/manifest")
    parser.add_argument("--status-json", type=Path, default=None)
    parser.add_argument("--prep-workers", type=int, default=8)
    parser.add_argument("--offline", action="store_true", help="强制 HuggingFace 离线读取本地缓存")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.preds_dir.mkdir(parents=True, exist_ok=True)
    args.ckpts_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if args.offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

    jobs = build_b1_job_specs(args.interim_dir, args.preds_dir, args.ckpts_dir)
    t0_all = time.time()
    state: dict[str, Any] = {
        "stage": "starting",
        "started_at": t0_all,
        "completed_jobs": [],
        "current_job": None,
        "job_timings_sec": {},
    }
    _save_status(args.status_json, state)

    for job in jobs:
        name = str(job["name"])
        out_pq = Path(job["output"])
        if out_pq.exists():
            print(f"[SKIP] {name} already exists: {out_pq}", flush=True)
            state["completed_jobs"].append(name)
            _save_status(args.status_json, state)
            continue

        state["stage"] = "inference"
        state["current_job"] = name
        _save_status(args.status_json, state)
        t_j = time.time()
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/run_t3_vlm_inference.py"),
            "--input-parquet",
            str(job["input"]),
            "--image-dir",
            str(args.image_dir),
            "--image-col",
            "image_id",
            "--image-ext",
            ".jpg",
            "--model-id",
            str(job["model_id"]),
            "--revision",
            str(job["revision"]),
            "--mode",
            "logit",
            "--taxonomy",
            "roles_7",
            "--output-parquet",
            str(out_pq),
            "--checkpoint-dir",
            str(job["ckpt"]),
            "--batch-size",
            str(job["bs"]),
            "--chunk-size",
            str(job["chunk"]),
            "--full-max-side",
            str(job["full"]),
            "--crop-max-side",
            str(job["crop"]),
            "--crop-min-side",
            str(job["crop_min"]),
            "--prep-workers",
            str(args.prep_workers),
            "--seed",
            str(args.seed),
        ]
        res = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if res.returncode != 0:
            state["stage"] = "failed"
            state["failed_job"] = name
            state["returncode"] = res.returncode
            _save_status(args.status_json, state)
            sys.exit(res.returncode)
        dt = round(time.time() - t_j, 1)
        state["completed_jobs"].append(name)
        state["job_timings_sec"][name] = dt
        _save_status(args.status_json, state)

    state["stage"] = "evaluate"
    state["current_job"] = "evaluate_t3_b1_holdout"
    _save_status(args.status_json, state)

    eval_cmd = [
        sys.executable,
        "-u",
        str(ROOT / "scripts/evaluate_t3_b1_holdout.py"),
        "--preds-dir",
        str(args.preds_dir),
        "--out-json",
        str(args.out_json),
        "--reports-dir",
        str(args.reports_dir),
        "--manifest-dir",
        str(args.manifest_dir),
        "--prompt-freeze-sha",
        "8ec9f60",
        "--protocol-freeze-sha",
        "7a94c8ffbea67ff4e998f9d26b1a719f2782aaa4",
    ]
    res = subprocess.run(eval_cmd, cwd=str(ROOT), env=env)
    if res.returncode != 0:
        state["stage"] = "failed"
        state["failed_job"] = "evaluate_t3_b1_holdout"
        state["returncode"] = res.returncode
        _save_status(args.status_json, state)
        sys.exit(res.returncode)

    state["stage"] = "completed"
    state["current_job"] = None
    state["total_elapsed_sec"] = round(time.time() - t0_all, 1)
    _save_status(args.status_json, state)
    print(f"ALL_B1_JOBS_AND_EVAL_COMPLETED in {state['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
