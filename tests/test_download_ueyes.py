"""T1 下载脚本单元测试：MD5 校验、安全解压与 Zip Slip 路径穿越防护。"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest

from scripts.download_ueyes import safe_extract_zip, verify_md5


def test_verify_md5_pass_and_fail(tmp_path: Path) -> None:
    """确认 MD5 匹配通过、不匹配抛出 ValueError。"""
    sample = tmp_path / "dummy.zip"
    payload = b"ueyes-test-bytes"
    sample.write_bytes(payload)
    expected = hashlib.md5(payload).hexdigest()

    assert verify_md5(sample, expected) == expected
    with pytest.raises(ValueError, match="MD5 校验失败"):
        verify_md5(sample, "0" * 32)


def test_safe_extract_zip_blocks_zip_slip(tmp_path: Path) -> None:
    """确认正常压缩包可安全解压，含 `../` 路径穿越的恶意包会被拦截。"""
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("UEyes_dataset/README.md", "ok")
    out_dir = tmp_path / "out"
    assert safe_extract_zip(good_zip, out_dir) == 1
    assert (out_dir / "UEyes_dataset" / "README.md").read_text(encoding="utf-8") == "ok"

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../evil.txt", "boom")
    with pytest.raises(ValueError, match="不安全的压缩包路径"):
        safe_extract_zip(bad_zip, tmp_path / "out_bad")
