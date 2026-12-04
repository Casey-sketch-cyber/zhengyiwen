"""复现性工具模块：固定随机种子、加载配置、计算校验和与写出清单。"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def set_global_seed(seed: int = 42) -> int:
    """固定 Python、NumPy 及（若可用）PyTorch 的随机种子。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """加载 YAML 配置文件。"""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件格式无效（期望映射对象）: {path}")
    return data


def compute_file_hash(file_path: Path | str, algorithm: str = "sha256", chunk_size: int = 4 * 1024 * 1024) -> str:
    """流式计算文件的 MD5 或 SHA-256 十六进制摘要。"""
    algo = algorithm.lower()
    if algo not in {"md5", "sha256"}:
        raise ValueError(f"不支持的哈希算法: {algorithm}")
    hasher = hashlib.new(algo)
    path = Path(file_path)
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_checksum_manifest(files: list[Path | str], output_path: Path | str) -> dict[str, dict[str, Any]]:
    """为一组产出文件生成包含字节数与 SHA-256 的校验清单 JSON。"""
    manifest: dict[str, dict[str, Any]] = {}
    for item in files:
        path = Path(item)
        manifest[path.name] = {
            "path": path.as_posix(),
            "bytes": path.stat().st_size,
            "sha256": compute_file_hash(path, algorithm="sha256"),
        }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
