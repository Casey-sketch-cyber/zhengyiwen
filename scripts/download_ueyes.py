"""从 Zenodo 8010312 下载 UEyes 数据集、校验 MD5 并安全解压到 data/raw/ueyes/。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.repro import compute_file_hash, load_config  # noqa: E402

ZENODO_FILE_URL_TEMPLATE = (
    "https://zenodo.org/api/records/{record_id}/files/{filename}/content"
)
DEFAULT_FILENAME = "UEyes_dataset.zip"


def download_with_resume(
    url: str,
    dest_path: Path,
    timeout: int = 60,
    chunk_size: int = 4 * 1024 * 1024,
) -> Path:
    """支持 HTTP Range 断点续传的流式文件下载。"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    existing_size = dest_path.stat().st_size if dest_path.exists() else 0
    headers = {"Range": f"bytes={existing_size}-"} if existing_size > 0 else {}

    with requests.get(url, headers=headers, stream=True, timeout=timeout) as response:
        if response.status_code == 416:
            # 远端已完整到达文件末尾
            return dest_path
        response.raise_for_status()

        is_partial = response.status_code == 206
        mode = "ab" if is_partial else "wb"
        initial = existing_size if is_partial else 0
        content_length = int(response.headers.get("Content-Length", "0"))
        total = initial + content_length if content_length > 0 else None

        with (
            dest_path.open(mode) as handle,
            tqdm(
                total=total,
                initial=initial,
                unit="B",
                unit_scale=True,
                desc=dest_path.name,
            ) as pbar,
        ):
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)
                    pbar.update(len(chunk))
    return dest_path


def verify_md5(file_path: Path, expected_md5: str) -> str:
    """校验文件 MD5 摘要，不匹配时抛出 ValueError。"""
    actual = compute_file_hash(file_path, algorithm="md5")
    if actual.lower() != expected_md5.lower():
        raise ValueError(
            f"MD5 校验失败！期望 {expected_md5}，实际 {actual}（文件：{file_path}）"
        )
    return actual


def safe_extract_zip(zip_path: Path, target_dir: Path) -> int:
    """安全解压 ZIP 归档（防止 Zip Slip 路径穿越），返回解压条目数。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = target_dir.resolve()
    count = 0
    with zipfile.ZipFile(zip_path, "r") as archive:
        members = archive.infolist()
        for member in tqdm(members, desc="解压 UEyes", unit="file"):
            member_path = (target_dir / member.filename).resolve()
            if not str(member_path).startswith(str(resolved_root)):
                raise ValueError(f"检测到不安全的压缩包路径: {member.filename}")
            archive.extract(member, target_dir)
            count += 1
    return count


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "ueyes",
        help="解压输出目录（默认 data/raw/ueyes）",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="压缩包保存路径（默认 <output-dir>.parent/UEyes_dataset.zip）",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="跳过下载，直接校验并解压已有压缩包",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="只下载并校验 MD5，不解压",
    )
    parser.add_argument(
        "--remove-zip-after-extract",
        action="store_true",
        help="校验并成功解压后删除原始 zip 以节省磁盘空间（如 Colab 环境）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """命令行主入口。"""
    args = build_parser().parse_args(argv)
    cfg = load_config()
    record_id = cfg["ueyes"]["zenodo_record_id"]
    expected_md5 = cfg["ueyes"]["expected_md5"]

    output_dir: Path = args.output_dir
    zip_path: Path = args.zip_path or (output_dir.parent / DEFAULT_FILENAME)
    url = ZENODO_FILE_URL_TEMPLATE.format(record_id=record_id, filename=DEFAULT_FILENAME)

    if not args.skip_download:
        print(f"[download_ueyes] 开始下载: {url} -> {zip_path}")
        download_with_resume(url, zip_path)

    print(f"[download_ueyes] 正在校验 MD5 ({expected_md5})...")
    actual_md5 = verify_md5(zip_path, expected_md5)
    sha256_hex = hashlib.sha256()
    with zip_path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            sha256_hex.update(chunk)
    actual_sha256 = sha256_hex.hexdigest()
    print(f"[download_ueyes] MD5 校验通过: {actual_md5}")
    print(f"[download_ueyes] SHA-256: {actual_sha256}")

    extracted_count = 0
    if not args.skip_extract:
        extracted_count = safe_extract_zip(zip_path, output_dir)
        print(f"[download_ueyes] 解压完成，共 {extracted_count} 个条目 -> {output_dir}")

    manifest = {
        "zenodo_record_id": record_id,
        "filename": DEFAULT_FILENAME,
        "bytes": zip_path.stat().st_size,
        "md5": actual_md5,
        "sha256": actual_sha256,
        "extracted_count": extracted_count,
        "output_dir": output_dir.as_posix(),
    }
    manifest_path = output_dir.parent / "ueyes_download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[download_ueyes] 清单已写入: {manifest_path}")

    if args.remove_zip_after_extract and not args.skip_extract and zip_path.exists():
        zip_path.unlink()
        print(f"[download_ueyes] 已删除原始压缩包释放空间: {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
