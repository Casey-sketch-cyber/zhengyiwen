"""T3 双开源 VLM（Qwen2.5-VL / Qwen3-VL / InternVL3）双图批处理分片推理脚本。

核心特性：
1. 统一支持 `Qwen/Qwen2.5-VL-7B-Instruct`、`Qwen/Qwen3-VL-8B-Instruct` 与
   `OpenGVLab/InternVL3-8B-hf`（原生 `transformers` `AutoModelForImageTextToText` + `bf16` + SDPA）；
2. 支持单次前向精确 logit 打分（`--mode logit`，单字母 A–G 输出，零自回归循环、零解析错误、
   同时输出 7 类校准概率与最高置信度 `pred_prob`）及标准贪婪生成（`--mode generate`）；
3. 按图像排序最大化原图 LRU 缓存命中，多线程并行裁剪，按分片（默认 1,000 条/片）断点续跑。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotation.vlm_annotator import (  # noqa: E402
    ROLE_3_LETTER_MAP,
    ROLE_LETTER_MAP,
    build_dual_images,
    build_role_prompt_texts,
    build_role_prompt_texts_a3,
    parse_role_output,
    parse_role_output_a3,
)
from src.utils.repro import set_global_seed  # noqa: E402

LETTERS_7: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G")
LETTERS_3: tuple[str, ...] = ("A", "B", "C")


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制校验和。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=64)
def _load_rgb_cached(path_str: str) -> Image.Image:
    """LRU 缓存原图 RGB 对象，避免同图数十个元素重复解码磁盘文件。"""
    with Image.open(path_str) as im:
        return im.convert("RGB")


def _resolve_image_path(
    row: dict[str, Any],
    image_dir: Path,
    image_col: str,
    image_ext: str,
) -> Path:
    val = str(row[image_col])
    if image_ext and not val.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        return image_dir / f"{val}{image_ext}"
    return image_dir / val


def _prepare_single_item(
    row: dict[str, Any],
    image_dir: Path,
    image_col: str,
    image_ext: str,
    full_max_side: int,
    crop_max_side: int,
    crop_min_side: int,
    output_format: str,
    taxonomy: str = "a3_3class",
) -> tuple[Image.Image, Image.Image, str, str]:
    img_path = _resolve_image_path(row, image_dir, image_col, image_ext)
    img = _load_rgb_cached(str(img_path))
    box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
    full_img, crop_img = build_dual_images(
        img,
        box=box,
        full_max_side=full_max_side,
        crop_max_side=crop_max_side,
        crop_min_side=crop_min_side,
    )
    prompt_fn = build_role_prompt_texts_a3 if taxonomy == "a3_3class" else build_role_prompt_texts
    sys_p, usr_p = prompt_fn(
        box=box,
        img_w=int(row["img_w"]),
        img_h=int(row["img_h"]),
        output_format=output_format,
    )
    return full_img, crop_img, sys_p, usr_p


def _load_vlm(
    model_id: str,
    revision: str | None = None,
) -> tuple[Any, Any]:
    """以 `bfloat16` + PyTorch SDPA 加载原生 `transformers` 开源 VLM 与处理器。"""
    proc_kwargs: dict[str, Any] = {}
    if revision:
        proc_kwargs["revision"] = revision
    processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None and processor.tokenizer.eos_token is not None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # 限制 InternVL 动态多块切图倍率（每图 1 块 448×448，双图共 512 视觉 token），防止显存爆炸
    if "internvl" in model_id.lower() and hasattr(processor, "image_processor"):
        ip = processor.image_processor
        for attr in ("max_patches", "max_num"):
            if hasattr(ip, attr):
                setattr(ip, attr, 1)
        if hasattr(ip, "crop_to_patches"):
            ip.crop_to_patches = False

    model_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": "cuda",
        "attn_implementation": "sdpa",
    }
    if revision:
        model_kwargs["revision"] = revision
    model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
    model.eval()
    return model, processor


def _resolve_letter_token_ids(tokenizer: Any, letters: tuple[str, ...] = LETTERS_7) -> list[int]:
    """解析选项字母对应的单 token ID。"""
    ids: list[int] = []
    for ch in letters:
        toks = tokenizer.encode(ch, add_special_tokens=False)
        if not toks:
            raise RuntimeError(f"无法编码选项字母 {ch}")
        ids.append(int(toks[-1]))
    return ids


def _build_batch_inputs(
    processor: Any,
    items: list[tuple[Image.Image, Image.Image, str, str]],
) -> tuple[dict[str, torch.Tensor], int]:
    """为一批双图样本构造带左侧填充的张量输入。"""
    texts: list[str] = []
    images_flat: list[Image.Image] = []

    for full_img, crop_img, sys_p, usr_p in items:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_p}]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": usr_p},
                ],
            },
        ]
        prompt_str = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        texts.append(prompt_str)
        images_flat.extend([full_img, crop_img])

    inputs = processor(
        text=texts,
        images=images_flat,
        padding=True,
        return_tensors="pt",
    )
    input_len = int(inputs["input_ids"].shape[1])
    return inputs, input_len


@torch.inference_mode()
def run_inference_on_dataframe(
    df: pd.DataFrame,
    model_id: str,
    revision: str | None,
    image_dir: Path,
    image_col: str,
    image_ext: str,
    output_parquet: Path,
    checkpoint_dir: Path,
    mode: str = "logit",
    taxonomy: str = "a3_3class",
    batch_size: int = 24,
    chunk_size: int = 1000,
    max_new_tokens: int = 20,
    full_max_side: int = 448,
    crop_max_side: int = 224,
    crop_min_side: int = 96,
    prep_workers: int = 6,
) -> dict[str, Any]:
    """按分片执行双图 VLM 推理并支持断点续跑（支持 `a3_3class` 冻结三类与旧版 `roles_7`）。"""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    output_format = "letter" if mode == "logit" else "json"
    letters_use = LETTERS_3 if taxonomy == "a3_3class" else LETTERS_7
    letter_map_use = ROLE_3_LETTER_MAP if taxonomy == "a3_3class" else ROLE_LETTER_MAP
    parse_fn = parse_role_output_a3 if taxonomy == "a3_3class" else parse_role_output

    work = df.copy().reset_index(drop=True)
    work["_orig_row_idx"] = np.arange(len(work), dtype=np.int64)
    work = work.sort_values(by=[image_col, "_orig_row_idx"], kind="mergesort").reset_index(
        drop=True
    )

    n_total = len(work)
    n_chunks = int(np.ceil(n_total / float(chunk_size)))
    pending_chunks = [
        c for c in range(n_chunks) if not (checkpoint_dir / f"chunk_{c:05d}.parquet").exists()
    ]

    t0_all = time.perf_counter()
    if pending_chunks:
        print(
            f"[VLM] Loading {model_id} (tax={taxonomy}, mode={mode}, pending={len(pending_chunks)}/{n_chunks}, "
            f"rows={n_total}, bs={batch_size}, full={full_max_side}, crop={crop_max_side})...",
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats()
        model, processor = _load_vlm(model_id, revision=revision)
        letter_ids = (
            _resolve_letter_token_ids(processor.tokenizer, letters=letters_use)
            if mode == "logit"
            else []
        )
        letter_ids_t = (
            torch.tensor(letter_ids, dtype=torch.long, device="cuda") if letter_ids else None
        )
        t_load = time.perf_counter() - t0_all
        print(
            f"[VLM] Loaded {model_id} in {t_load:.1f}s | VRAM alloc="
            f"{torch.cuda.memory_allocated() / 1e9:.2f} GB",
            flush=True,
        )

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "use_cache": True,
        }
        if hasattr(model, "generation_config"):
            model.generation_config.temperature = None
            model.generation_config.top_p = None
            model.generation_config.top_k = None

        done_in_session = 0
        t_infer_start = time.perf_counter()

        with ThreadPoolExecutor(max_workers=prep_workers) as pool:
            # 异步预取下一批次的图像裁剪与 processor 张量打包，消除 GPU 批次间等待
            def _prepare_batch(
                b_recs: list[dict[str, Any]],
            ) -> tuple[dict[str, torch.Tensor], int]:
                items = list(
                    pool.map(
                        lambda r: _prepare_single_item(
                            r,
                            image_dir=image_dir,
                            image_col=image_col,
                            image_ext=image_ext,
                            full_max_side=full_max_side,
                            crop_max_side=crop_max_side,
                            crop_min_side=crop_min_side,
                            output_format=output_format,
                            taxonomy=taxonomy,
                        ),
                        b_recs,
                    )
                )
                return _build_batch_inputs(processor, items)

            with ThreadPoolExecutor(max_workers=1) as prefetch_exec:
                for c_idx in pending_chunks:
                    s = c_idx * chunk_size
                    e = min(n_total, s + chunk_size)
                    sub_df = work.iloc[s:e]
                    records = sub_df.to_dict(orient="records")

                    raw_outputs: list[str] = []
                    parsed_roles: list[str] = []
                    pred_probs: list[float] = []

                    batches = [
                        records[b_start : b_start + batch_size]
                        for b_start in range(0, len(records), batch_size)
                    ]
                    if not batches:
                        continue
                    next_fut = prefetch_exec.submit(_prepare_batch, batches[0])

                    for bi_idx in range(len(batches)):
                        inputs, in_len = next_fut.result()
                        if bi_idx + 1 < len(batches):
                            next_fut = prefetch_exec.submit(_prepare_batch, batches[bi_idx + 1])

                        inputs = {
                            k: v.to("cuda", non_blocking=True)
                            if isinstance(v, torch.Tensor)
                            else v
                            for k, v in inputs.items()
                        }
                        if "pixel_values" in inputs and inputs["pixel_values"].is_floating_point():
                            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

                        if mode == "logit":
                            # 仅对最后一个位置计算 lm_head（省下 ~4 GB 词表 logits 显存并加速）
                            try:
                                outputs = model(**inputs, use_cache=False, logits_to_keep=1)
                            except TypeError:
                                outputs = model(**inputs, use_cache=False)
                            last_logits = outputs.logits[:, -1, :]
                            sub_logits = last_logits.index_select(
                                dim=-1, index=letter_ids_t
                            ).float()
                            probs = torch.softmax(sub_logits, dim=-1).cpu().numpy()
                            best_idx = np.argmax(probs, axis=-1)
                            for row_i, bi in enumerate(best_idx):
                                let = letters_use[int(bi)]
                                parsed_roles.append(letter_map_use[let])
                                raw_outputs.append(let)
                                pred_probs.append(float(probs[row_i, int(bi)]))
                        else:
                            out_ids = model.generate(**inputs, **gen_kwargs)
                            gen_only = out_ids[:, in_len:]
                            decoded = processor.batch_decode(gen_only, skip_special_tokens=True)
                            for txt in decoded:
                                txt_clean = str(txt).strip()
                                role = parse_fn(txt_clean)
                                raw_outputs.append(txt_clean)
                                parsed_roles.append(role if role is not None else "parse_error")
                                pred_probs.append(float("nan"))

                    chunk_out = pd.DataFrame(
                        {
                            "_orig_row_idx": sub_df["_orig_row_idx"].to_numpy(dtype=np.int64),
                            "pred_role": parsed_roles,
                            "pred_prob": np.asarray(pred_probs, dtype=np.float32),
                            "raw_output": raw_outputs,
                        }
                    )
                    chunk_out.to_parquet(
                        checkpoint_dir / f"chunk_{c_idx:05d}.parquet", index=False
                    )
                    done_in_session += len(records)
                    dt = max(1e-6, time.perf_counter() - t_infer_start)
                    rate = done_in_session / dt
                    rem_rows = sum(
                        min(n_total, (cc + 1) * chunk_size) - cc * chunk_size
                        for cc in pending_chunks
                        if cc > c_idx
                    )
                    eta_min = (rem_rows / rate) / 60.0 if rate > 0 else 0.0
                    err_cnt = sum(1 for r in parsed_roles if r == "parse_error")
                    print(
                        f"[VLM] chunk {c_idx + 1}/{n_chunks} ({e}/{n_total}) | "
                        f"{rate:.1f} elem/s | parse_err={err_cnt}/{len(records)} | "
                        f"ETA={eta_min:.1f} min | peak_vram="
                        f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                        flush=True,
                    )

        del model, processor
        torch.cuda.empty_cache()

    parts = [pd.read_parquet(checkpoint_dir / f"chunk_{c:05d}.parquet") for c in range(n_chunks)]
    pred_df = (
        pd.concat(parts, ignore_index=True)
        .sort_values("_orig_row_idx", kind="mergesort")
        .reset_index(drop=True)
    )
    if len(pred_df) != len(df):
        raise RuntimeError(f"分片合并行数不一致: {len(pred_df)} vs {len(df)}")

    merged = df.reset_index(drop=True).copy()
    merged["pred_role"] = pred_df["pred_role"].astype(str)
    merged["pred_prob"] = pred_df["pred_prob"].astype(np.float32)
    merged["raw_output"] = pred_df["raw_output"].astype(str)
    merged.to_parquet(output_parquet, index=False)

    n_err = int((merged["pred_role"] == "parse_error").sum())
    return {
        "model_id": model_id,
        "revision": revision,
        "mode": mode,
        "n_rows": int(len(merged)),
        "parse_error_count": n_err,
        "parse_error_rate": float(n_err / max(1, len(merged))),
        "pred_role_counts": merged["pred_role"].value_counts().to_dict(),
        "output_parquet": str(output_parquet),
        "bytes": int(output_parquet.stat().st_size),
        "sha256": sha256_file(output_parquet),
        "elapsed_sec": float(time.perf_counter() - t0_all),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T3 双图开源 VLM 批处理分片语义角色推理")
    parser.add_argument("--input-parquet", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--image-col", type=str, default="image_id")
    parser.add_argument("--image-ext", type=str, default=".jpg")
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--mode", choices=("logit", "generate"), default="logit")
    parser.add_argument("--taxonomy", choices=("a3_3class", "roles_7"), default="a3_3class")
    parser.add_argument("--output-parquet", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--full-max-side", type=int, default=448)
    parser.add_argument("--crop-max-side", type=int, default=224)
    parser.add_argument("--crop-min-side", type=int, default=96)
    parser.add_argument("--prep-workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    df = pd.read_parquet(args.input_parquet)
    if args.limit > 0:
        df = df.iloc[: args.limit].copy()

    summary = run_inference_on_dataframe(
        df=df,
        model_id=args.model_id,
        revision=args.revision,
        image_dir=args.image_dir,
        image_col=args.image_col,
        image_ext=args.image_ext,
        output_parquet=args.output_parquet,
        checkpoint_dir=args.checkpoint_dir,
        mode=args.mode,
        taxonomy=args.taxonomy,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        max_new_tokens=args.max_new_tokens,
        full_max_side=args.full_max_side,
        crop_max_side=args.crop_max_side,
        crop_min_side=args.crop_min_side,
        prep_workers=args.prep_workers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
