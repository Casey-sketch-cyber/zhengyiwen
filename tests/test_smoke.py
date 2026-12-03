"""T0 冒烟测试：验证项目骨架、配置文件、复现性工具与 Colab 桥接路径校验。"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.colab_bridge import build_parser, validate_remote_content_path
from src.utils.repro import (
    DEFAULT_CONFIG_PATH,
    compute_file_hash,
    load_config,
    set_global_seed,
    write_checksum_manifest,
)


def test_package_modules_importable() -> None:
    """确认所有核心源码子包均可正常导入。"""
    for mod_name in (
        "src",
        "src.data",
        "src.features",
        "src.annotation",
        "src.models",
        "src.viz",
        "src.utils",
    ):
        assert importlib.import_module(mod_name) is not None


def test_default_config_matches_plan_v1() -> None:
    """确认默认配置文件包含方案 v1.0 规定的关键参数。"""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert cfg["project"]["plan_version"] == "1.0"
    assert cfg["project"]["seed"] == 42
    assert cfg["ueyes"]["zenodo_record_id"] == 8010312
    assert cfg["ueyes"]["expected_md5"] == "c2d53e6af0a47e1f459416d6839ec2c1"
    assert cfg["time_slices"]["edges_sec"] == [0.0, 0.5, 1.0, 3.0, 7.0]
    assert cfg["features"]["ring_width_ratios"] == [0.02, 0.04, 0.08]
    assert cfg["stats"]["h3c_equivalence_bound"] == 0.03


def test_set_global_seed_reproducible() -> None:
    """确认固定随机种子后 NumPy 采样完全可复现。"""
    set_global_seed(1234)
    first = np.random.rand(5)
    set_global_seed(1234)
    second = np.random.rand(5)
    assert np.array_equal(first, second)


def test_checksum_and_manifest(tmp_path: Path) -> None:
    """确认 MD5/SHA-256 校验和与清单写出准确无误。"""
    sample = tmp_path / "sample.bin"
    payload = b"ueyes-repro-check"
    sample.write_bytes(payload)

    assert compute_file_hash(sample, "md5") == hashlib.md5(payload).hexdigest()
    assert compute_file_hash(sample, "sha256") == hashlib.sha256(payload).hexdigest()

    manifest_path = tmp_path / "manifest.json"
    manifest = write_checksum_manifest([sample], manifest_path)
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded == manifest
    assert loaded["sample.bin"]["bytes"] == len(payload)


def test_colab_bridge_path_validation_and_cli() -> None:
    """确认 Colab 桥接路径校验阻止目录穿越且 CLI 解析器正常。"""
    assert validate_remote_content_path("content/zhengyiwen/job.py") == [
        "content",
        "zhengyiwen",
        "job.py",
    ]
    with pytest.raises(ValueError):
        validate_remote_content_path("/etc/passwd")
    with pytest.raises(ValueError):
        validate_remote_content_path("content/../secret")

    parser = build_parser()
    parsed = parser.parse_args(["check"])
    assert parsed.op == "check"
